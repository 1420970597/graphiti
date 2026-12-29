import pytest
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import get_business_user_store
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.mark.asyncio
async def test_login_sets_secure_httponly_samesite_session_cookie(tmp_path):
    database_path = str(tmp_path / 'cookie-flags.db')
    from graph_service.business.identity import BusinessUserStore
    from graph_service.business.repository import BusinessRepository

    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='cookie-admin',
        bootstrap_password='a-strong-cookie-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='https://test') as client:
            response = await client.post(
                '/api/v1/auth/login',
                json={'username': 'cookie-admin', 'password': 'a-strong-cookie-admin-password'},
            )
        assert response.status_code == 200
        body = response.json()
        assert 'access_token' in body
        assert 'csrf_token' in body
        set_cookies = response.headers.get_list('set-cookie')
        session_cookie = next(c for c in set_cookies if c.startswith('graphiti_business_session='))
        csrf_cookie = next(c for c in set_cookies if c.startswith('graphiti_business_csrf='))
        assert 'HttpOnly' in session_cookie
        assert 'HttpOnly' not in csrf_cookie
        assert 'Secure' in session_cookie and 'Secure' in csrf_cookie
        assert 'SameSite=lax' in session_cookie and 'SameSite=lax' in csrf_cookie
        assert 'Path=/' in session_cookie and 'Path=/' in csrf_cookie
        assert 'Max-Age=43200' in session_cookie
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


@pytest.mark.asyncio
async def test_cookie_authenticated_request_and_logout(tmp_path):
    database_path = str(tmp_path / 'cookie-flow.db')
    from graph_service.business.identity import BusinessUserStore
    from graph_service.business.repository import BusinessRepository

    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='flow-admin',
        bootstrap_password='a-strong-flow-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='https://test') as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'flow-admin', 'password': 'a-strong-flow-admin-password'},
            )
            assert login.status_code == 200
            csrf_token = login.json()['csrf_token']
            assert (await client.get('/api/v1/me')).status_code == 200

            # Unsafe request without CSRF is rejected.
            rejected = await client.post('/api/v1/auth/logout')
            assert rejected.status_code == 403

            cleared = await client.post('/api/v1/auth/logout', headers={'X-CSRF-Token': csrf_token})
            assert cleared.status_code == 204
            set_cookies = cleared.headers.get_list('set-cookie')
            assert any('Max-Age=0' in c for c in set_cookies)

            # Session is revoked server-side.
            assert (await client.get('/api/v1/me')).status_code == 401
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


@pytest.mark.asyncio
async def test_bearer_clients_remain_supported(tmp_path):
    database_path = str(tmp_path / 'bearer-compat.db')
    from graph_service.business.identity import BusinessUserStore
    from graph_service.business.repository import BusinessRepository

    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='bearer-admin',
        bootstrap_password='a-strong-bearer-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='https://test') as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'bearer-admin', 'password': 'a-strong-bearer-admin-password'},
            )
            assert login.status_code == 200
            token = login.json()['access_token']
            headers = {'Authorization': f'Bearer {token}'}
            assert (await client.get('/api/v1/me', headers=headers)).status_code == 200
            # Bearer-authenticated unsafe request does not require CSRF.
            logout = await client.post('/api/v1/auth/logout', headers=headers)
            assert logout.status_code == 204
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


@pytest.mark.asyncio
async def test_cookie_csrf_origin_mismatch_rejected(tmp_path):
    database_path = str(tmp_path / 'csrf-origin.db')
    from graph_service.business.identity import BusinessUserStore
    from graph_service.business.repository import BusinessRepository

    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='origin-admin',
        bootstrap_password='a-strong-origin-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='https://test') as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'origin-admin', 'password': 'a-strong-origin-admin-password'},
            )
            csrf_token = login.json()['csrf_token']
            rejected = await client.post(
                '/api/v1/auth/logout',
                headers={'X-CSRF-Token': csrf_token, 'Origin': 'https://evil.example'},
            )
            assert rejected.status_code == 403
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()
