from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graph_service import business_app as business_app_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
    get_business_user_store,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.business_app import BusinessAPIResponseHeadersMiddleware, app
from graph_service.main import app as reference_app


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

    assert success.status_code == 200
    assert success.json() == {'ok': True}
    assert success.headers['content-type'] == 'application/json'
    assert success.headers['cache-control'] == 'no-store'
    assert success.headers['x-content-type-options'] == 'nosniff'

    assert validation_error.status_code == 422
    assert validation_error.headers['content-type'] == 'application/json'
    assert validation_error.headers['cache-control'] == 'no-store'
    assert validation_error.headers['x-content-type-options'] == 'nosniff'
    assert validation_error.json()['detail']

    assert auth_error.status_code == 401
    assert auth_error.json() == {'detail': 'business login required'}
    assert auth_error.headers['www-authenticate'] == 'Bearer'
    assert auth_error.headers['content-type'] == 'application/json'
    assert auth_error.headers['cache-control'] == 'no-store'
    assert auth_error.headers['x-content-type-options'] == 'nosniff'

    assert service_error.status_code == 503
    assert service_error.json() == {'detail': 'business service unavailable'}
    assert service_error.headers['content-type'] == 'application/json'
    assert service_error.headers['cache-control'] == 'no-store'
    assert service_error.headers['x-content-type-options'] == 'nosniff'

    assert missing.status_code == 404
    assert missing.headers['content-type'] == 'application/json'
    assert missing.headers['cache-control'] == 'no-store'
    assert missing.headers['x-content-type-options'] == 'nosniff'

    for response in (success, validation_error, auth_error, service_error, missing):
        assert 'strict-transport-security' not in response.headers
        assert 'content-security-policy' not in response.headers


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
    assert _header_values(sent[0], 'content-type') == ['text/plain; charset=utf-8']
    assert _header_values(sent[0], 'access-control-allow-origin') == ['https://client.test']
    assert sent[1]['body'] == b'binary\x00body'


@pytest.mark.asyncio
async def test_business_api_header_middleware_only_matches_api_v1_path_boundary() -> None:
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
            }

    for path in ('/api/v1', '/api/v1/items'):
        assert headers_by_path[path] == {
            'cache-control': 'no-store',
            'x-content-type-options': 'nosniff',
        }
    for path in ('/api/v1beta/items', '/api/v10/items', '/healthcheck', '/outside/api/v1/items'):
        assert headers_by_path[path] == {
            'cache-control': '',
            'x-content-type-options': '',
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
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'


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
        assert response.headers['cache-control'] == 'no-store'
        assert response.headers['x-content-type-options'] == 'nosniff'
    finally:
        users.close()
        repository.close()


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
