import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from httpx import ASGITransport, AsyncClient
from starlette.requests import Request

from graph_service.business.auth import (
    BusinessRole,
    get_business_principal,
    get_business_user_store,
    require_corpus_scope,
    require_graph_scope,
)
from graph_service.business.identity import BusinessLoginThrottled, BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.fixture(autouse=True)
def _isolate_fixed_window_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep these tests on the fixed-window limits.

    The progressive account-plus-source cooldown has dedicated coverage in
    test_business_login_throttle.py; here every attempt must keep reaching the
    15-minute window limits.
    """

    monkeypatch.setattr(
        BusinessUserStore,
        '_LOGIN_COOLDOWN_START_FAILURES',
        BusinessUserStore._LOGIN_ACCOUNT_SOURCE_LIMIT + 1,
    )


def test_user_password_and_session_storage_are_hashed_and_revocable(tmp_path):
    database_path = str(tmp_path / 'identity.db')
    store = BusinessUserStore(
        database_path,
        bootstrap_username='root-admin',
        bootstrap_password='a-strong-bootstrap-password',
    )
    try:
        admin = store.list_users()[0]
        assert admin['roles'] == ['system_admin']
        session = store.create_session('ROOT-ADMIN', 'a-strong-bootstrap-password')
        assert session is not None
        token, _ = session
        raw_user = store._connection.execute(
            'SELECT password_hash FROM business_users WHERE user_id = ?',
            (admin['user_id'],),
        ).fetchone()['password_hash']
        stored_session = store._connection.execute(
            'SELECT token_hash FROM business_sessions'
        ).fetchone()['token_hash']

        assert 'a-strong-bootstrap-password' not in raw_user
        assert token != stored_session
        authenticated = store.get_session_user(token)
        assert authenticated is not None
        assert authenticated['username'] == 'root-admin'
        assert store.create_session('root-admin', 'wrong-password') is None
        assert store.revoke_session(token)
        assert store.get_session_user(token) is None
    finally:
        store.close()

    reopened = BusinessUserStore(
        database_path,
        bootstrap_username='replacement-admin',
        bootstrap_password='a-different-bootstrap-password',
    )
    try:
        assert [user['username'] for user in reopened.list_users()] == ['root-admin']
        assert reopened.create_session('root-admin', 'a-strong-bootstrap-password') is not None
    finally:
        reopened.close()


LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD = 'replace-with-a-unique-password-at-least-12-characters'


def test_legacy_example_bootstrap_password_is_rejected_without_creating_user(tmp_path):
    database_path = str(tmp_path / 'legacy-example.db')
    with pytest.raises(ValueError) as error:
        BusinessUserStore(
            database_path,
            bootstrap_username='business-admin',
            bootstrap_password=LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD,
        )

    message = str(error.value)
    assert 'example bootstrap password' in message
    assert LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD not in message
    assert 'business-admin' not in message

    reopened = BusinessUserStore(database_path)
    try:
        assert not reopened.has_users()
        assert reopened.list_users() == []
        assert reopened.create_session('business-admin', LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD) is None
    finally:
        reopened.close()


def test_partially_configured_bootstrap_is_rejected_without_creating_user(tmp_path):
    database_path = str(tmp_path / 'partial-bootstrap.db')
    for username, password in (
        ('partial-admin', ''),
        ('', 'a-strong-bootstrap-password'),
    ):
        with pytest.raises(ValueError, match='both bootstrap username and password'):
            BusinessUserStore(
                database_path,
                bootstrap_username=username,
                bootstrap_password=password,
            )
        reopened = BusinessUserStore(database_path)
        try:
            assert not reopened.has_users()
        finally:
            reopened.close()


def test_existing_user_database_restarts_without_or_with_legacy_bootstrap(tmp_path):
    database_path = str(tmp_path / 'existing-users.db')
    created = BusinessUserStore(
        database_path,
        bootstrap_username='original-admin',
        bootstrap_password='a-strong-original-password',
    )
    try:
        original_users = created.list_users()
        session = created.create_session('original-admin', 'a-strong-original-password')
        assert session is not None
        token, _ = session
    finally:
        created.close()

    for bootstrap_username, bootstrap_password in (
        (None, None),
        ('business-admin', LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD),
    ):
        reopened = BusinessUserStore(
            database_path,
            bootstrap_username=bootstrap_username,
            bootstrap_password=bootstrap_password,
        )
        try:
            assert reopened.list_users() == original_users
            assert reopened.get_session_user(token) is not None
            assert reopened.create_session('original-admin', 'a-strong-original-password')
        finally:
            reopened.close()


def test_database_user_roles_control_corpus_and_graph_scope(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'scopes.db'))
    user = store.create_user(
        username='analyst',
        password='a-strong-user-password',
        roles=['data_preparer'],
        corpus_ids={'public-books'},
        graph_scopes={'book-graph'},
    )
    session = store.create_session('analyst', 'a-strong-user-password')
    assert session is not None
    token, _ = session
    request = Request({'type': 'http', 'headers': []})
    principal = asyncio.run(
        get_business_principal(
            request,
            HTTPAuthorizationCredentials(scheme='Bearer', credentials=token),
            store,
        )
    )

    assert principal.user_id == user['user_id']
    assert principal.roles == {BusinessRole.DATA_PREPARER}
    require_corpus_scope(principal, 'public-books')
    require_graph_scope(principal, 'book-graph')
    with pytest.raises(HTTPException) as error:
        require_corpus_scope(principal, 'other-corpus')
    assert error.value.status_code == 403
    with pytest.raises(HTTPException) as error:
        require_graph_scope(principal, 'other-graph')
    assert error.value.status_code == 403
    store.close()


def test_user_updates_revoke_sessions_and_preserve_last_admin(tmp_path):
    store = BusinessUserStore(
        str(tmp_path / 'account-state.db'),
        bootstrap_username='admin-one',
        bootstrap_password='a-strong-admin-password',
    )
    try:
        admin_session = store.create_session('admin-one', 'a-strong-admin-password')
        assert admin_session is not None
        token, _ = admin_session
        admin = store.list_users()[0]
        with pytest.raises(ValueError, match='last active system administrator'):
            store.update_user(admin['user_id'], {'is_active': False})

        user = store.create_user(
            username='reader',
            password='a-strong-reader-password',
            roles=['read_only'],
            corpus_ids={'corpus-a'},
            graph_scopes={'graph-a'},
        )
        reader_session = store.create_session('reader', 'a-strong-reader-password')
        assert reader_session is not None
        reader_token, _ = reader_session
        updated = store.update_user(
            user['user_id'], {'roles': ['reviewer'], 'password': 'a-new-strong-password'}
        )

        assert updated is not None
        assert updated['roles'] == ['reviewer']
        assert store.get_session_user(reader_token) is None
        assert store.create_session('reader', 'a-strong-reader-password') is None
        assert store.create_session('reader', 'a-new-strong-password') is not None
        active_admin = store.get_session_user(token)
        assert active_admin is not None
        assert active_admin['username'] == 'admin-one'
    finally:
        store.close()


@pytest.mark.asyncio
async def test_existing_session_immediately_uses_updated_roles_and_scopes(tmp_path):
    database_path = str(tmp_path / 'business-auth-rbac-live.db')
    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='rbac-admin',
        bootstrap_password='a-strong-rbac-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        user = user_store.create_user(
            username='rbac-reader',
            password='a-strong-rbac-reader-password',
            roles=['read_only'],
            corpus_ids={'corpus-a'},
            graph_scopes={'graph-a'},
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            admin_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'rbac-admin', 'password': 'a-strong-rbac-admin-password'},
            )
            reader_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'rbac-reader', 'password': 'a-strong-rbac-reader-password'},
            )
            admin_headers = {'Authorization': f'Bearer {admin_login.json()["access_token"]}'}
            reader_headers = {'Authorization': f'Bearer {reader_login.json()["access_token"]}'}

            before_me = await client.get('/api/v1/me', headers=reader_headers)
            before_users = await client.get('/api/v1/users', headers=reader_headers)
            updated = await client.patch(
                f'/api/v1/users/{user["user_id"]}',
                headers=admin_headers,
                json={
                    'roles': ['system_admin'],
                    'corpus_ids': ['corpus-b'],
                    'graph_scopes': ['graph-b'],
                },
            )
            after_me = await client.get('/api/v1/me', headers=reader_headers)
            after_users = await client.get('/api/v1/users', headers=reader_headers)

        assert admin_login.status_code == 200
        assert reader_login.status_code == 200
        assert before_me.status_code == 200
        assert before_me.json()['roles'] == ['read_only']
        assert before_users.status_code == 403
        assert updated.status_code == 200
        assert after_me.status_code == 200
        assert after_me.json()['roles'] == ['system_admin']
        assert after_me.json()['corpus_ids'] == ['corpus-b']
        assert after_me.json()['graph_scopes'] == ['graph-b']
        assert after_users.status_code == 200
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


def test_password_reset_wins_against_a_login_verifying_an_old_hash(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password-reset-race.db'))
    user = store.create_user(
        username='race-user',
        password='old-password-long-enough',
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )
    verification_started = Event()
    continue_login = Event()
    original_verify = store._verify_password

    def delayed_verify(password, encoded):
        verification_started.set()
        assert continue_login.wait(timeout=10)
        return original_verify(password, encoded)

    store._verify_password = delayed_verify
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            login = executor.submit(store.create_session, 'race-user', 'old-password-long-enough')
            assert verification_started.wait(timeout=10)
            store.update_user(user['user_id'], {'password': 'new-password-long-enough'})
            continue_login.set()
            assert login.result(timeout=10) is None

        store._verify_password = original_verify
        assert store.create_session('race-user', 'old-password-long-enough') is None
        assert store.create_session('race-user', 'new-password-long-enough') is not None
    finally:
        continue_login.set()
        store._verify_password = original_verify
        store.close()


def test_login_attempt_limiter_scopes_to_source_and_account_source(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'login-limits.db'))
    source = '192.0.2.1'

    def fail_attempt(username, address=source):
        reservation = store.begin_login_attempt(username, address)
        store.finish_login_attempt(reservation, succeeded=False)

    try:
        for _ in range(store._LOGIN_ACCOUNT_SOURCE_LIMIT):
            fail_attempt('analyst')
        with pytest.raises(BusinessLoginThrottled) as throttled:
            store.begin_login_attempt('ANALYST', source)
        assert 1 <= throttled.value.retry_after_seconds <= store._LOGIN_RETRY_AFTER_MAX

        # Another account from the same source keeps its own pair budget.
        reservation = store.begin_login_attempt('another-user', source)
        store.finish_login_attempt(reservation, succeeded=True)

        # The same account from another source is not locked by this source.
        reservation = store.begin_login_attempt('analyst', '192.0.2.2')
        store.finish_login_attempt(reservation, succeeded=True)

        # The source budget is shared across usernames and is the outer bound.
        for index in range(store._LOGIN_SOURCE_LIMIT - store._LOGIN_ACCOUNT_SOURCE_LIMIT):
            fail_attempt(f'rotated-{index}')
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('yet-another', source)

        expired_at = (datetime.now(UTC) - store._LOGIN_WINDOW - timedelta(seconds=1)).isoformat()
        with store._lock:
            store._connection.execute(
                'UPDATE business_login_attempts SET window_started_at = ?',
                (expired_at,),
            )
            store._connection.commit()
        reservation = store.begin_login_attempt('another-user', source)
        store.finish_login_attempt(reservation, succeeded=True)

        pair_hash = store._login_bucket_hash('address-user', f'{source}\0another-user')
        row = store._connection.execute(
            'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
            'WHERE bucket_hash = ?',
            (pair_hash,),
        ).fetchone()
        assert row['failed_attempts'] == 0
        assert row['pending_attempts'] == 0
    finally:
        store.close()


def test_login_attempt_failures_survive_store_restart(tmp_path):
    database_path = str(tmp_path / 'persistent-login-limits.db')
    store = BusinessUserStore(database_path)
    limit = store._LOGIN_ACCOUNT_SOURCE_LIMIT
    for _ in range(limit // 2):
        reservation = store.begin_login_attempt('restart-user', '192.0.2.2')
        store.finish_login_attempt(reservation, succeeded=False)
    store.close()

    reopened = BusinessUserStore(database_path)
    try:
        for _ in range(limit // 2):
            reservation = reopened.begin_login_attempt('restart-user', '192.0.2.2')
            reopened.finish_login_attempt(reservation, succeeded=False)
        with pytest.raises(BusinessLoginThrottled):
            reopened.begin_login_attempt('restart-user', '192.0.2.2')
    finally:
        reopened.close()


def test_account_source_limit_persists_but_other_sources_are_not_locked(tmp_path):
    database_path = str(tmp_path / 'account-source-login-limit.db')
    store = BusinessUserStore(database_path)
    source = '192.0.2.5'
    pair_hash = store._login_bucket_hash('address-user', f'{source}\0distributed-user')
    try:
        for _ in range(store._LOGIN_ACCOUNT_SOURCE_LIMIT):
            reservation = store.begin_login_attempt('Distributed-User', source)
            store.finish_login_attempt(reservation, succeeded=False)

        row = store._connection.execute(
            'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
            'WHERE bucket_hash = ?',
            (pair_hash,),
        ).fetchone()
        assert row['failed_attempts'] == store._LOGIN_ACCOUNT_SOURCE_LIMIT
        assert row['pending_attempts'] == 0
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('distributed-user', source)

        # There is no account-only bucket, so this source cannot lock the
        # account for every other source.
        reservation = store.begin_login_attempt('distributed-user', '198.51.100.200')
        store.finish_login_attempt(reservation, succeeded=True)
    finally:
        store.close()

    reopened = BusinessUserStore(database_path)
    try:
        with pytest.raises(BusinessLoginThrottled):
            reopened.begin_login_attempt('distributed-user', source)
        reservation = reopened.begin_login_attempt('distributed-user', '203.0.113.200')
        assert reservation is not None
        reopened.finish_login_attempt(reservation, succeeded=True)
    finally:
        reopened.close()


def test_login_bucket_capacity_preserves_active_limit_state(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'bounded-login-limits.db'))
    store._LOGIN_BUCKET_MAX_ROWS = 2
    store._LOGIN_BUCKET_CLEANUP_INTERVAL = 1
    try:
        reservation = store.begin_login_attempt('locked-user', '192.0.2.8')
        store.finish_login_attempt(reservation, succeeded=False)

        # Existing buckets keep working at the cap; only new rows are refused.
        reservation = store.begin_login_attempt('locked-user', '192.0.2.8')
        store.finish_login_attempt(reservation, succeeded=False)

        with pytest.raises(BusinessLoginThrottled) as throttled:
            store.begin_login_attempt('new-user', '192.0.2.9')
        assert 1 <= throttled.value.retry_after_seconds <= store._LOGIN_RETRY_AFTER_MAX
        assert (
            store._connection.execute('SELECT COUNT(*) FROM business_login_attempts').fetchone()[0]
            == store._LOGIN_BUCKET_MAX_ROWS
        )
    finally:
        store.close()


def test_unicode_equivalent_usernames_share_login_limits(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'unicode-login-limits.db'))
    store._LOGIN_ACCOUNT_SOURCE_LIMIT = 1
    store.create_user(
        username='Straße',
        password='a-long-password-for-sharp-s',
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )
    try:
        first = store.begin_login_attempt('Straße', '192.0.2.9')
        store.finish_login_attempt(first, succeeded=False)

        # NFKC + casefold variants are one account from one source.
        for variant in ('STRAßE', 'STRASSE'):
            with pytest.raises(BusinessLoginThrottled):
                store.begin_login_attempt(variant, '192.0.2.9')

        # The same account from another source is a different pair.
        other = store.begin_login_attempt('STRASSE', '192.0.2.10')
        assert other is not None
        store.finish_login_attempt(other, succeeded=True)
    finally:
        store.close()


def test_aborted_login_attempt_releases_reservations_without_counting_failure(
    tmp_path, monkeypatch
):
    store = BusinessUserStore(str(tmp_path / 'aborted-login.db'))

    def fail_session_creation(*args, **kwargs):
        raise sqlite3.OperationalError('database unavailable')

    monkeypatch.setattr(store, 'create_session', fail_session_creation)
    app.dependency_overrides[get_business_user_store] = lambda: store
    try:

        async def send_login_request():
            async with AsyncClient(
                transport=ASGITransport(app=app, raise_app_exceptions=False),
                base_url='http://test',
            ) as client:
                return await client.post(
                    '/api/v1/auth/login',
                    json={'username': 'interrupted-user', 'password': 'any-password'},
                )

        response = asyncio.run(send_login_request())
        rows = store._connection.execute(
            'SELECT failed_attempts, pending_attempts FROM business_login_attempts'
        ).fetchall()

        assert response.status_code == 500
        assert len(rows) == 2
        assert all(row['pending_attempts'] == 0 for row in rows)
        assert all(row['failed_attempts'] == 0 for row in rows)
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        store.close()


def test_successful_login_resets_only_the_account_source_failure_bucket(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'login-success-reset.db'))
    source = '192.0.2.4'
    store.create_user(
        username='reset-user',
        password='a-successful-login-password',
        roles=['read_only'],
        corpus_ids={'public-books'},
        graph_scopes={'books'},
    )

    def fail_attempt():
        reservation = store.begin_login_attempt('reset-user', source)
        store.finish_login_attempt(reservation, succeeded=False)

    try:
        for _ in range(store._LOGIN_ACCOUNT_SOURCE_LIMIT - 1):
            fail_attempt()

        reservation = store.begin_login_attempt('reset-user', source)
        session = store.create_session('reset-user', 'a-successful-login-password')
        assert session is not None
        store.finish_login_attempt(reservation, succeeded=True)

        pair_hash = store._login_bucket_hash('address-user', f'{source}\0reset-user')
        pair_row = store._connection.execute(
            'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
            'WHERE bucket_hash = ?',
            (pair_hash,),
        ).fetchone()
        assert pair_row['failed_attempts'] == 0
        assert pair_row['pending_attempts'] == 0

        # The source bucket is not cleared by one account's success.
        source_hash = store._login_bucket_hash('address', source)
        source_row = store._connection.execute(
            'SELECT failed_attempts FROM business_login_attempts WHERE bucket_hash = ?',
            (source_hash,),
        ).fetchone()
        assert source_row['failed_attempts'] == store._LOGIN_ACCOUNT_SOURCE_LIMIT - 1

        for _ in range(store._LOGIN_ACCOUNT_SOURCE_LIMIT):
            fail_attempt()
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('reset-user', source)
    finally:
        store.close()


def test_login_attempt_schema_migrates_existing_window_counts(tmp_path):
    database_path = str(tmp_path / 'legacy-login-limits.db')
    bucket_hash = BusinessUserStore._login_bucket_hash('address-user', '192.0.2.3\0legacy-user')
    legacy_connection = sqlite3.connect(database_path)
    legacy_connection.execute(
        'CREATE TABLE business_login_attempts ('
        'bucket_hash TEXT PRIMARY KEY, window_started_at TEXT NOT NULL, '
        'attempts INTEGER NOT NULL CHECK (attempts > 0))'
    )
    legacy_connection.execute(
        'CREATE INDEX business_login_attempts_window ON business_login_attempts(window_started_at)'
    )
    legacy_connection.execute(
        'INSERT INTO business_login_attempts VALUES (?, ?, ?)',
        (bucket_hash, datetime.now(UTC).isoformat(), 10),
    )
    legacy_connection.commit()
    legacy_connection.close()

    store = BusinessUserStore(database_path)
    try:
        row = store._connection.execute(
            'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
            'WHERE bucket_hash = ?',
            (bucket_hash,),
        ).fetchone()
        assert row['failed_attempts'] == 10
        assert row['pending_attempts'] == 0
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('legacy-user', '192.0.2.3')
    finally:
        store.close()


def test_password_hash_format_is_not_recoverable_as_plaintext(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password.db'))
    try:
        store.create_user(
            username='hash-check',
            password='a-strong-password',
            roles=['read_only'],
            corpus_ids=None,
            graph_scopes=None,
        )
        row = store._connection.execute(
            'SELECT password_hash FROM business_users WHERE username = ?', ('hash-check',)
        ).fetchone()
        assert row['password_hash'].startswith('scrypt$')
        assert row['password_hash'] != 'a-strong-password'
    finally:
        store.close()


@pytest.mark.asyncio
async def test_database_auth_api_login_me_user_management_audit_and_logout(tmp_path):
    database_path = str(tmp_path / 'business-auth-api.db')
    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='api-admin',
        bootstrap_password='a-strong-api-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            invalid_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'api-admin', 'password': 'incorrect-password'},
            )
            user_store.create_user(
                username='throttle-target',
                password='a-strong-target-password',
                roles=['read_only'],
                corpus_ids=set(),
                graph_scopes=set(),
            )
            last_failed_login = None
            for _ in range(user_store._LOGIN_ACCOUNT_SOURCE_LIMIT):
                last_failed_login = await client.post(
                    '/api/v1/auth/login',
                    json={'username': 'throttle-target', 'password': 'incorrect-password'},
                )
            throttled_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'throttle-target', 'password': 'incorrect-password'},
            )
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'API-ADMIN', 'password': 'a-strong-api-admin-password'},
            )
            assert invalid_login.status_code == 401
            assert last_failed_login is not None and last_failed_login.status_code == 401
            assert throttled_login.status_code == 429
            assert throttled_login.json() == {'detail': 'too many login attempts'}
            assert (
                1
                <= int(throttled_login.headers['retry-after'])
                <= user_store._LOGIN_RETRY_AFTER_MAX
            )
            assert login.status_code == 200
            token = login.json()['access_token']
            headers = {'Authorization': f'Bearer {token}'}

            identity = await client.get('/api/v1/me', headers=headers)
            created = await client.post(
                '/api/v1/users',
                headers=headers,
                json={
                    'username': 'api-reader',
                    'password': 'a-strong-reader-password',
                    'roles': ['read_only'],
                    'corpus_ids': ['corpus-a'],
                    'graph_scopes': ['graph-a'],
                },
            )
            duplicate = await client.post(
                '/api/v1/users',
                headers=headers,
                json={
                    'username': 'ＡPI-READER',
                    'password': 'a-strong-reader-password',
                    'roles': ['read_only'],
                },
            )
            oversized = await client.post(
                '/api/v1/users',
                headers=headers,
                json={
                    'username': 'oversized-reader',
                    'password': 'a-strong-reader-password',
                    'roles': ['read_only'],
                    'corpus_ids': ['corpus-a'] * 101,
                },
            )
            oversized_update = await client.patch(
                f'/api/v1/users/{created.json()["user_id"]}',
                headers=headers,
                json={'graph_scopes': ['g' * 201]},
            )
            listed = await client.get('/api/v1/users', headers=headers)
            audit = repository._connection.execute(
                'SELECT action, details_json FROM audit_events '
                "WHERE action = 'business_user_created'"
            ).fetchone()
            logged_out = await client.post('/api/v1/auth/logout', headers=headers)
            after_logout = await client.get('/api/v1/me', headers=headers)

        assert identity.status_code == 200
        assert identity.json()['subject'] == 'api-admin'
        assert identity.json()['roles'] == ['system_admin']
        assert identity.json()['user_id']
        assert created.status_code == 201
        assert created.json()['roles'] == ['read_only']
        assert created.json()['corpus_ids'] == ['corpus-a']
        assert created.json()['graph_scopes'] == ['graph-a']
        assert 'password' not in created.json()
        assert duplicate.status_code == 409
        assert oversized.status_code == 422
        assert oversized.json()['detail'] == [
            {
                'type': 'business_request_limit',
                'loc': ['body', 'corpus_ids'],
                'msg': 'corpus_ids must contain at most 100 entries',
            }
        ]
        assert oversized_update.status_code == 422
        assert oversized_update.json()['detail'] == [
            {
                'type': 'business_request_limit',
                'loc': ['body', 'graph_scopes'],
                'msg': 'graph_scopes entries must be at most 200 characters',
            }
        ]
        assert len(listed.json()) == 3
        assert audit is not None
        assert 'api-reader' in audit['details_json']
        assert 'a-strong-reader-password' not in audit['details_json']
        assert logged_out.status_code == 204
        assert after_logout.status_code == 401
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


@pytest.mark.asyncio
async def test_user_mutations_roll_back_when_detailed_audit_fails(tmp_path, monkeypatch):
    database_path = str(tmp_path / 'business-auth-audit-rollback.db')
    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='audit-admin',
        bootstrap_password='a-strong-audit-admin-password',
        audit_repository=repository,
    )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    original_record_audit = repository.record_audit

    def fail_detailed_user_audits(*, action: str, **kwargs):
        if action in {'business_user_created', 'business_user_updated'}:
            original_record_audit(action=action, **kwargs)
            raise sqlite3.OperationalError('audit storage unavailable')
        original_record_audit(action=action, **kwargs)

    monkeypatch.setattr(repository, 'record_audit', fail_detailed_user_audits)
    user = user_store.create_user(
        username='audit-target',
        password='a-strong-target-password',
        roles=['read_only'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url='http://test',
        ) as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'audit-admin', 'password': 'a-strong-audit-admin-password'},
            )
            headers = {'Authorization': f'Bearer {login.json()["access_token"]}'}
            failed_create = await client.post(
                '/api/v1/users',
                headers=headers,
                json={
                    'username': 'audit-create-target',
                    'password': 'a-strong-created-password',
                    'roles': ['read_only'],
                },
            )
            failed_update = await client.patch(
                f'/api/v1/users/{user["user_id"]}',
                headers=headers,
                json={'roles': ['reviewer']},
            )

        assert login.status_code == 200
        assert failed_create.status_code == 500
        assert not any(
            record['username'] == 'audit-create-target' for record in user_store.list_users()
        )
        assert failed_update.status_code == 500
        unchanged = user_store.get_user(user['user_id'])
        assert unchanged is not None
        assert unchanged['roles'] == ['read_only']
        detail_audits = repository._connection.execute(
            'SELECT action FROM audit_events WHERE action IN '
            "('business_user_created', 'business_user_updated')"
        ).fetchall()
        assert detail_audits == []
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()


@pytest.mark.asyncio
async def test_user_list_supports_offset_pagination_and_total_headers(tmp_path):
    database_path = str(tmp_path / 'business-auth-list-page.db')
    repository = BusinessRepository(database_path)
    user_store = BusinessUserStore(
        database_path,
        bootstrap_username='page-admin',
        bootstrap_password='a-strong-page-admin-password',
        audit_repository=repository,
    )
    for username in ('page-a', 'page-b'):
        user_store.create_user(
            username=username,
            password='a-strong-page-reader-password',
            roles=['read_only'],
            corpus_ids={'corpus-a'},
            graph_scopes={'graph-a'},
        )
    app.dependency_overrides[get_business_user_store] = lambda: user_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'page-admin', 'password': 'a-strong-page-admin-password'},
            )
            assert login.status_code == 200
            headers = {'Authorization': f'Bearer {login.json()["access_token"]}'}
            first = await client.get('/api/v1/users', headers=headers, params={'limit': 2})
            second = await client.get(
                '/api/v1/users', headers=headers, params={'limit': 2, 'offset': 2}
            )
            invalid = await client.get('/api/v1/users', headers=headers, params={'limit': 0})
            too_large = await client.get('/api/v1/users', headers=headers, params={'limit': 501})
            full = await client.get('/api/v1/users', headers=headers)
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        repository.close()
        user_store.close()

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers['X-Total-Count'] == '3'
    assert first.headers['X-Limit'] == '2'
    assert first.headers['X-Offset'] == '0'
    assert first.headers['X-Next-Offset'] == '2'
    assert [user['username'] for user in first.json()] == ['page-a', 'page-admin']
    assert [user['username'] for user in second.json()] == ['page-b']
    assert 'X-Next-Offset' not in second.headers
    assert len(full.json()) == 3
    assert full.headers['X-Total-Count'] == '3'
    assert invalid.status_code == 422
    assert too_large.status_code == 422
