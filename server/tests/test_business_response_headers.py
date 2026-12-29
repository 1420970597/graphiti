from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from httpx import Response as HTTPXResponse
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graph_service import business_app as business_app_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
    get_business_user_store,
)
from graph_service.business.health import (
    CHECK_NOT_CONFIGURED,
    CHECK_READY,
    CHECK_UNAVAILABLE,
    ReadinessReport,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.business_app import BusinessAPIResponseHeadersMiddleware, app
from graph_service.main import app as reference_app

AUDIT_ADMIN_USERNAME = 'synthetic-audit-admin'
AUDIT_ADMIN_PASSWORD = 'synthetic-audit-admin-password'
AUDIT_FAILURE_MARKER = 'SENSITIVE-AUDIT-FAILURE-MARKER-7c1d'
UNHANDLED_ERROR_MARKER = 'SENSITIVE-UNHANDLED-ERROR-MARKER-9f2a'
DEGRADED_AUDIT_HEADER = 'x-business-audit'


def _assert_business_security_headers(
    response: HTTPXResponse, *, cache_control: str = 'no-store'
) -> None:
    assert response.headers.get_list('cache-control') == [cache_control]
    assert response.headers.get_list('x-content-type-options') == ['nosniff']
    assert response.headers.get_list('referrer-policy') == ['no-referrer']
    assert response.headers.get_list('x-frame-options') == ['DENY']


@pytest_asyncio.fixture
async def audited_business_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'business-audit-contract.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(
        database_path,
        bootstrap_username=AUDIT_ADMIN_USERNAME,
        bootstrap_password=AUDIT_ADMIN_PASSWORD,
        audit_repository=repository,
    )
    monkeypatch.setitem(app.dependency_overrides, get_business_user_store, lambda: users)
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url='http://business.test',
        ) as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': AUDIT_ADMIN_USERNAME, 'password': AUDIT_ADMIN_PASSWORD},
            )
            assert login.status_code == 200
            yield SimpleNamespace(
                client=client,
                repository=repository,
                users=users,
                headers={'Authorization': f'Bearer {login.json()["access_token"]}'},
            )
    finally:
        users.close()
        repository.close()


def _fail_only_request_audit(
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_record_audit = repository.record_audit

    def fail_request_audit(**kwargs):
        if kwargs.get('action') == 'POST':
            raise RuntimeError(AUDIT_FAILURE_MARKER)
        original_record_audit(**kwargs)

    monkeypatch.setattr(repository, 'record_audit', fail_request_audit)


def _synthetic_business_app() -> FastAPI:
    synthetic = FastAPI()
    synthetic.add_middleware(BusinessAPIResponseHeadersMiddleware)

    @synthetic.get('/api/v1/items')
    async def items() -> dict[str, bool]:
        return {'ok': True}

    @synthetic.get('/api/v1/validate')
    async def validate(limit: int = Query(ge=1)) -> dict[str, int]:
        return {'limit': limit}

    @synthetic.get('/api/v1/auth-error')
    async def auth_error() -> None:
        raise HTTPException(
            status_code=401,
            detail='business login required',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    @synthetic.get('/api/v1/service-error')
    async def service_error() -> JSONResponse:
        return JSONResponse(
            content={'detail': 'business service unavailable'},
            status_code=503,
        )

    @synthetic.get('/api/v1/unhandled-error')
    async def unhandled_error() -> None:
        raise RuntimeError(UNHANDLED_ERROR_MARKER)

    @synthetic.get('/api/v1/download')
    async def download() -> Response:
        return Response(
            content=b'synthetic-export-bytes',
            media_type='application/octet-stream',
            headers={
                'Content-Disposition': 'attachment; filename="export.bin"',
                'Cache-Control': 'private, no-store',
            },
        )

    @synthetic.get('/api/v1/page-image')
    async def page_image() -> Response:
        return Response(
            content=b'\x89PNG\r\n\x1a\nsynthetic-image',
            media_type='image/png',
            headers={'Cache-Control': 'private, no-store'},
        )

    @synthetic.get('/healthcheck')
    async def healthcheck() -> dict[str, str]:
        return {'status': 'healthy'}

    @synthetic.get('/readyz')
    async def readiness() -> JSONResponse:
        return JSONResponse(content={'status': 'ready'}, status_code=200)

    return synthetic


def _header_values(message: Message, name: str) -> list[str]:
    expected = name.lower().encode('latin-1')
    return [
        value.decode('latin-1')
        for header_name, value in message.get('headers', [])
        if header_name.lower() == expected
    ]


async def _run_middleware(
    inner_app: ASGIApp,
    *,
    path: str = '/api/v1/export',
) -> list[Message]:
    sent: list[Message] = []

    async def receive() -> Message:
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': 'GET',
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode(),
        'query_string': b'',
        'headers': [],
        'server': ('test', 80),
    }
    middleware = BusinessAPIResponseHeadersMiddleware(inner_app)
    await middleware(scope, receive, send)
    return sent


@pytest.mark.asyncio
async def test_synthetic_business_http_json_and_error_responses_have_headers() -> None:
    synthetic = _synthetic_business_app()
    async with AsyncClient(
        transport=ASGITransport(app=synthetic),
        base_url='http://synthetic.test',
    ) as client:
        success = await client.get('/api/v1/items')
        validation_error = await client.get('/api/v1/validate?limit=0')
        auth_error = await client.get('/api/v1/auth-error')
        service_error = await client.get('/api/v1/service-error')
        missing = await client.get('/api/v1/missing')
        unhandled_error = await client.get('/api/v1/unhandled-error')
        healthcheck = await client.get('/healthcheck')
        readiness = await client.get('/readyz')

    assert success.status_code == 200
    assert success.json() == {'ok': True}
    assert success.headers['content-type'] == 'application/json'
    _assert_business_security_headers(success)

    assert validation_error.status_code == 422
    assert validation_error.headers['content-type'] == 'application/json'
    _assert_business_security_headers(validation_error)
    assert validation_error.json()['detail']

    assert auth_error.status_code == 401
    assert auth_error.json() == {'detail': 'business login required'}
    assert auth_error.headers['www-authenticate'] == 'Bearer'
    assert auth_error.headers['content-type'] == 'application/json'
    _assert_business_security_headers(auth_error)

    assert service_error.status_code == 503
    assert service_error.json() == {'detail': 'business service unavailable'}
    assert service_error.headers['content-type'] == 'application/json'
    _assert_business_security_headers(service_error)

    assert missing.status_code == 404
    assert missing.headers['content-type'] == 'application/json'
    _assert_business_security_headers(missing)

    assert unhandled_error.status_code == 500
    assert unhandled_error.text == 'Internal Server Error'
    assert UNHANDLED_ERROR_MARKER not in unhandled_error.text
    assert unhandled_error.headers['content-type'].startswith('text/plain')
    _assert_business_security_headers(unhandled_error)

    assert healthcheck.status_code == 200
    assert healthcheck.json() == {'status': 'healthy'}
    assert healthcheck.headers['content-type'] == 'application/json'
    _assert_business_security_headers(healthcheck)

    assert readiness.status_code == 200
    assert readiness.json() == {'status': 'ready'}
    assert readiness.headers['content-type'] == 'application/json'
    _assert_business_security_headers(readiness)

    for response in (
        success,
        validation_error,
        auth_error,
        service_error,
        missing,
        unhandled_error,
        healthcheck,
        readiness,
    ):
        assert 'strict-transport-security' not in response.headers
        assert 'content-security-policy' not in response.headers


@pytest.mark.asyncio
async def test_synthetic_business_download_and_page_image_responses_have_headers() -> None:
    synthetic = _synthetic_business_app()
    async with AsyncClient(
        transport=ASGITransport(app=synthetic),
        base_url='http://synthetic.test',
    ) as client:
        download = await client.get('/api/v1/download')
        image = await client.get('/api/v1/page-image')

    assert download.status_code == 200
    assert download.content == b'synthetic-export-bytes'
    assert download.headers['content-type'] == 'application/octet-stream'
    assert download.headers['content-disposition'] == 'attachment; filename="export.bin"'
    _assert_business_security_headers(download, cache_control='private, no-store')

    assert image.status_code == 200
    assert image.content.startswith(b'\x89PNG\r\n\x1a\n')
    assert image.headers['content-type'] == 'image/png'
    _assert_business_security_headers(image, cache_control='private, no-store')


@pytest.mark.asyncio
async def test_business_api_streaming_binary_response_preserves_chunks_and_headers() -> None:
    chunks = [b'\x89PNG\r\n\x1a\n', b'\x00\x01binary-chunk', b'\xff\xfe']

    async def streaming_app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope['type'] == 'http'
        await send(
            {
                'type': 'http.response.start',
                'status': 200,
                'headers': [
                    (b'content-type', b'application/octet-stream'),
                    (b'content-disposition', b'attachment; filename="export.bin"'),
                    (b'cache-control', b'private, no-store'),
                    (b'www-authenticate', b'Bearer'),
                    (b'access-control-allow-origin', b'https://client.test'),
                ],
            }
        )
        for index, chunk in enumerate(chunks):
            await send(
                {
                    'type': 'http.response.body',
                    'body': chunk,
                    'more_body': index < len(chunks) - 1,
                }
            )

    sent = await _run_middleware(streaming_app)

    start = sent[0]
    assert start['type'] == 'http.response.start'
    assert start['status'] == 200
    assert _header_values(start, 'content-type') == ['application/octet-stream']
    assert _header_values(start, 'content-disposition') == ['attachment; filename="export.bin"']
    assert _header_values(start, 'cache-control') == ['private, no-store']
    assert _header_values(start, 'x-content-type-options') == ['nosniff']
    assert _header_values(start, 'referrer-policy') == ['no-referrer']
    assert _header_values(start, 'x-frame-options') == ['DENY']
    assert _header_values(start, 'www-authenticate') == ['Bearer']
    assert _header_values(start, 'access-control-allow-origin') == ['https://client.test']
    body_messages = sent[1:]
    assert [message['body'] for message in body_messages] == chunks
    assert [message.get('more_body', False) for message in body_messages] == [True, True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('existing_cache_control', 'expected_cache_control'),
    [
        (None, ['no-store']),
        (b'private', ['private, no-store']),
        (b'private, no-store', ['private, no-store']),
        (b'private, no-cache, no-store', ['private, no-cache, no-store']),
    ],
)
async def test_business_api_applies_cache_control_without_downgrading_existing_values(
    existing_cache_control: bytes | None,
    expected_cache_control: list[str],
) -> None:
    async def app_with_cache_control(scope: Scope, receive: Receive, send: Send) -> None:
        headers = [
            (b'content-type', b'text/plain; charset=utf-8'),
            (b'X-Content-Type-Options', b'nosniff'),
            (b'access-control-allow-origin', b'https://client.test'),
        ]
        if existing_cache_control is not None:
            headers.append((b'Cache-Control', existing_cache_control))
        await send({'type': 'http.response.start', 'status': 200, 'headers': headers})
        await send({'type': 'http.response.body', 'body': b'binary\x00body', 'more_body': False})

    sent = await _run_middleware(app_with_cache_control)

    assert _header_values(sent[0], 'cache-control') == expected_cache_control
    assert _header_values(sent[0], 'x-content-type-options') == ['nosniff']
    assert _header_values(sent[0], 'referrer-policy') == ['no-referrer']
    assert _header_values(sent[0], 'x-frame-options') == ['DENY']
    assert _header_values(sent[0], 'content-type') == ['text/plain; charset=utf-8']
    assert _header_values(sent[0], 'access-control-allow-origin') == ['https://client.test']
    assert sent[1]['body'] == b'binary\x00body'


@pytest.mark.asyncio
async def test_business_api_header_middleware_replaces_weaker_values_and_duplicates() -> None:
    async def app_with_weaker_security_headers(scope: Scope, receive: Receive, send: Send) -> None:
        await send(
            {
                'type': 'http.response.start',
                'status': 200,
                'headers': [
                    (b'content-type', b'application/json'),
                    (b'X-Content-Type-Options', b'sniff'),
                    (b'X-Content-Type-Options', b'nosniff'),
                    (b'Referrer-Policy', b'unsafe-url'),
                    (b'Referrer-Policy', b'origin'),
                    (b'X-Frame-Options', b'SAMEORIGIN'),
                    (b'X-Frame-Options', b'ALLOWALL'),
                ],
            }
        )
        await send({'type': 'http.response.body', 'body': b'{}', 'more_body': False})

    sent = await _run_middleware(app_with_weaker_security_headers)

    assert _header_values(sent[0], 'cache-control') == ['no-store']
    assert _header_values(sent[0], 'x-content-type-options') == ['nosniff']
    assert _header_values(sent[0], 'referrer-policy') == ['no-referrer']
    assert _header_values(sent[0], 'x-frame-options') == ['DENY']


@pytest.mark.asyncio
async def test_business_api_header_middleware_matches_api_and_health_path_boundaries() -> None:
    synthetic = FastAPI()
    synthetic.add_middleware(BusinessAPIResponseHeadersMiddleware)

    async def endpoint() -> dict[str, bool]:
        return {'ok': True}

    paths = (
        '/api/v1',
        '/api/v1/items',
        '/api/v1beta/items',
        '/api/v10/items',
        '/healthcheck',
        '/healthcheck/extra',
        '/readyz',
        '/readyz/extra',
        '/outside/api/v1/items',
    )
    for path in paths:
        synthetic.add_api_route(path, endpoint, methods=['GET'])

    headers_by_path: dict[str, dict[str, str]] = {}
    async with AsyncClient(
        transport=ASGITransport(app=synthetic),
        base_url='http://synthetic.test',
    ) as client:
        for path in paths:
            response = await client.get(path)
            assert response.status_code == 200, response.text
            headers_by_path[path] = {
                'cache-control': response.headers.get('cache-control', ''),
                'x-content-type-options': response.headers.get('x-content-type-options', ''),
                'referrer-policy': response.headers.get('referrer-policy', ''),
                'x-frame-options': response.headers.get('x-frame-options', ''),
            }

    for path in ('/api/v1', '/api/v1/items', '/healthcheck', '/readyz'):
        assert headers_by_path[path] == {
            'cache-control': 'no-store',
            'x-content-type-options': 'nosniff',
            'referrer-policy': 'no-referrer',
            'x-frame-options': 'DENY',
        }
    for path in (
        '/api/v1beta/items',
        '/api/v10/items',
        '/healthcheck/extra',
        '/readyz/extra',
        '/outside/api/v1/items',
    ):
        assert headers_by_path[path] == {
            'cache-control': '',
            'x-content-type-options': '',
            'referrer-policy': '',
            'x-frame-options': '',
        }


@pytest.mark.asyncio
async def test_business_api_header_middleware_passes_non_http_scopes_through() -> None:
    seen_scopes: list[Scope] = []

    async def lifespan_app(scope: Scope, receive: Receive, send: Send) -> None:
        seen_scopes.append(scope)
        message = await receive()
        await send({'type': f'lifespan.{message["type"].split(".")[-1]}.complete'})

    sent: list[Message] = []

    async def receive() -> Message:
        return {'type': 'lifespan.startup'}

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {'type': 'lifespan', 'asgi': {'version': '3.0'}}
    await BusinessAPIResponseHeadersMiddleware(lifespan_app)(scope, receive, send)

    assert seen_scopes == [scope]
    assert sent == [{'type': 'lifespan.startup.complete'}]


@pytest.mark.asyncio
async def test_business_app_api_responses_include_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        app.dependency_overrides,
        get_business_principal,
        lambda: BusinessPrincipal(subject='synthetic-reader', roles={BusinessRole.READ_ONLY}),
    )
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        response = await client.get('/api/v1/me')

    assert response.status_code == 200
    assert response.json() == {
        'user_id': None,
        'subject': 'synthetic-reader',
        'roles': ['read_only'],
        'corpus_ids': None,
        'graph_scopes': None,
    }
    assert response.headers['content-type'] == 'application/json'
    _assert_business_security_headers(response)


@pytest.mark.asyncio
async def test_business_app_health_and_readiness_responses_include_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {'ready': True}
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: SimpleNamespace())

    async def fake_check_readiness(_settings: SimpleNamespace) -> ReadinessReport:
        return ReadinessReport(
            checks={
                'sqlite': CHECK_READY if state['ready'] else CHECK_UNAVAILABLE,
                'neo4j': CHECK_READY,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            }
        )

    monkeypatch.setattr(business_app_module, 'check_readiness', fake_check_readiness)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        healthcheck = await client.get('/healthcheck')
        ready = await client.get('/readyz')
        state['ready'] = False
        not_ready = await client.get('/readyz')

    assert healthcheck.status_code == 200
    assert healthcheck.json() == {'status': 'healthy'}
    assert healthcheck.headers['content-type'] == 'application/json'
    _assert_business_security_headers(healthcheck)

    assert ready.status_code == 200
    assert ready.json()['status'] == 'ready'
    assert ready.headers['content-type'] == 'application/json'
    _assert_business_security_headers(ready)

    assert not_ready.status_code == 503
    assert not_ready.json()['status'] == 'not_ready'
    assert not_ready.headers['content-type'] == 'application/json'
    _assert_business_security_headers(not_ready)


@pytest.mark.asyncio
async def test_business_app_unhandled_exception_keeps_security_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_principal() -> BusinessPrincipal:
        raise RuntimeError(UNHANDLED_ERROR_MARKER)

    monkeypatch.setitem(app.dependency_overrides, get_business_principal, fail_principal)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url='http://business.test',
    ) as client:
        response = await client.get('/api/v1/me')

    assert response.status_code == 500
    assert response.text == 'Internal Server Error'
    assert UNHANDLED_ERROR_MARKER not in response.text
    assert response.headers['content-type'].startswith('text/plain')
    _assert_business_security_headers(response)


@pytest.mark.asyncio
async def test_business_app_audit_generated_failure_keeps_headers_and_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    username = 'synthetic-header-admin'
    password = 'synthetic-header-admin-password'
    database_path = str(tmp_path / 'business-header-audit-failure.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(
        database_path,
        bootstrap_username=username,
        bootstrap_password=password,
        audit_repository=repository,
    )
    original_record_audit = repository.record_audit

    def record_audit_then_fail_for_request_audit(**kwargs):
        original_record_audit(**kwargs)
        if kwargs.get('action') == 'GET':
            raise RuntimeError('synthetic audit persistence failure')

    try:
        monkeypatch.setattr(repository, 'record_audit', record_audit_then_fail_for_request_audit)
        monkeypatch.setitem(app.dependency_overrides, get_business_user_store, lambda: users)
        monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url='http://business.test',
        ) as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': username, 'password': password},
            )
            assert login.status_code == 200
            headers = {'Authorization': f'Bearer {login.json()["access_token"]}'}
            response = await client.get('/api/v1/me', headers=headers)

        assert response.status_code == 503
        assert response.json() == {'detail': 'business audit record could not be persisted'}
        assert 'access_token' not in response.text
        assert response.headers['content-type'] == 'application/json'
        _assert_business_security_headers(response)
        # Safe reads keep the previous fail-closed contract: no degraded marker.
        assert DEGRADED_AUDIT_HEADER not in response.headers
    finally:
        users.close()
        repository.close()


@pytest.mark.asyncio
async def test_business_app_ordinary_audited_write_has_no_degraded_header(
    audited_business_stack: SimpleNamespace,
) -> None:
    stack = audited_business_stack
    response = await stack.client.post(
        '/api/v1/users',
        headers=stack.headers,
        json={
            'username': 'synthetic-audited-writer',
            'password': 'a-strong-audited-writer-password',
            'roles': ['read_only'],
        },
    )

    assert response.status_code == 201
    assert response.json()['username'] == 'synthetic-audited-writer'
    assert DEGRADED_AUDIT_HEADER not in response.headers
    rows = stack.repository._connection.execute(
        'SELECT action, status_code FROM audit_events WHERE action IN '
        "('business_user_created', 'POST') ORDER BY event_id"
    ).fetchall()
    assert [(row['action'], row['status_code']) for row in rows] == [
        ('business_user_created', 201),
        ('POST', 201),
    ]


@pytest.mark.asyncio
async def test_business_app_completed_write_keeps_response_when_request_audit_fails(
    audited_business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stack = audited_business_stack
    _fail_only_request_audit(stack.repository, monkeypatch)
    response = await stack.client.post(
        '/api/v1/users',
        headers=stack.headers,
        json={
            'username': 'synthetic-degraded-writer',
            'password': 'a-strong-degraded-writer-password',
            'roles': ['read_only'],
        },
    )

    assert response.status_code == 201
    assert response.json()['username'] == 'synthetic-degraded-writer'
    assert response.headers[DEGRADED_AUDIT_HEADER] == 'degraded'
    _assert_business_security_headers(response)
    assert AUDIT_FAILURE_MARKER not in response.text
    assert AUDIT_FAILURE_MARKER not in caplog.text
    assert AUDIT_ADMIN_USERNAME not in caplog.text
    assert 'business request audit could not be persisted' in caplog.text
    # The committed write and its transactional domain audit survive.
    assert any(user['username'] == 'synthetic-degraded-writer' for user in stack.users.list_users())
    rows = stack.repository._connection.execute(
        "SELECT action FROM audit_events WHERE action IN ('business_user_created', 'POST') "
        'ORDER BY event_id'
    ).fetchall()
    assert [row['action'] for row in rows] == ['business_user_created']


@pytest.mark.asyncio
async def test_business_app_failed_write_keeps_status_when_request_audit_fails(
    audited_business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack = audited_business_stack
    _fail_only_request_audit(stack.repository, monkeypatch)
    response = await stack.client.post(
        '/api/v1/users',
        headers=stack.headers,
        json={
            'username': AUDIT_ADMIN_USERNAME,
            'password': 'a-strong-duplicate-user-password',
            'roles': ['read_only'],
        },
    )

    assert response.status_code == 409
    assert response.json() == {'detail': 'username already exists'}
    assert response.headers[DEGRADED_AUDIT_HEADER] == 'degraded'
    _assert_business_security_headers(response)


@pytest.mark.asyncio
async def test_reference_app_does_not_receive_business_api_headers() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=reference_app),
        base_url='http://reference.test',
    ) as client:
        response = await client.get('/healthcheck')

    assert response.status_code == 200
    assert response.json() == {'status': 'healthy'}
    assert 'cache-control' not in response.headers
    assert 'x-content-type-options' not in response.headers
    assert 'referrer-policy' not in response.headers
    assert 'x-frame-options' not in response.headers
