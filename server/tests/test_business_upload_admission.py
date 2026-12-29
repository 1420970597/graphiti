from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from tempfile import SpooledTemporaryFile
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from starlette import formparsers
from starlette.types import Message, Receive, Scope, Send

from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
    get_business_user_store,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
    _registration_semaphore,
    get_document_store,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_body_limit import (
    DOCUMENT_REGISTRATION_CAPACITY_DETAIL,
    DOCUMENT_REGISTRATION_PATH,
    DOCUMENT_REGISTRATION_RETRY_AFTER_SECONDS,
    REQUEST_BODY_TOO_LARGE_DETAIL,
    BusinessDocumentRegistrationAuthMiddleware,
    BusinessRequestBodyLimitMiddleware,
    DocumentRegistrationAdmissionMiddleware,
)
from graph_service.business.request_limits import MAX_BUSINESS_UPLOAD_BODY_BYTES
from graph_service.business.router import get_business_repository
from graph_service.business_app import BusinessAPIResponseHeadersMiddleware
from graph_service.business_app import app as business_app

MULTIPART_CONTENT_TYPE = b'multipart/form-data; boundary=test-boundary'


class _RawResponse:
    def __init__(self, messages: list[Message]) -> None:
        self.messages = messages
        self.status = 0
        self.headers: dict[str, str] = {}
        self.body = b''
        for message in messages:
            if message['type'] == 'http.response.start':
                self.status = int(message['status'])
                self.headers = {
                    name.decode('latin-1').lower(): value.decode('latin-1')
                    for name, value in message.get('headers', [])
                }
            elif message['type'] == 'http.response.body':
                self.body += message.get('body', b'')

    @property
    def detail(self) -> Any:
        return json.loads(self.body)['detail']


class _EmptyUserStore:
    def get_session_user(self, _token: str) -> None:
        return None


def _scope(
    *,
    path: str = DOCUMENT_REGISTRATION_PATH,
    method: str = 'POST',
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    return {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': method,
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode('ascii'),
        'query_string': b'',
        'root_path': '',
        'headers': headers or [],
        'client': ('127.0.0.1', 1234),
        'server': ('testserver', 80),
        'state': {},
    }


def _upload_scope(
    *,
    content_length: int | None = None,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    upload_headers = list(headers or [(b'content-type', MULTIPART_CONTENT_TYPE)])
    if content_length is not None:
        upload_headers.append((b'content-length', str(content_length).encode('ascii')))
    return _scope(headers=upload_headers)


async def _raw_request(
    app: Any,
    *,
    scope: Scope | None = None,
    receive: Receive | None = None,
) -> tuple[_RawResponse, int]:
    request_scope = scope or _upload_scope()
    sent: list[Message] = []
    reads = 0

    async def default_receive() -> Message:
        nonlocal reads
        reads += 1
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message: Message) -> None:
        sent.append(message)

    await app(request_scope, receive or default_receive, send)
    return _RawResponse(sent), reads


def _unread_receive() -> tuple[Receive, Callable[[], int]]:
    reads = 0

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        raise AssertionError('rejected upload must not read the request body')

    return receive, lambda: reads


@contextmanager
def _track_spools(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[SpooledTemporaryFile[bytes]]]:
    spools: list[SpooledTemporaryFile[bytes]] = []
    with ExitStack() as cleanup:

        def tracking_spool(**kwargs: Any) -> SpooledTemporaryFile[bytes]:
            spool = cleanup.enter_context(SpooledTemporaryFile(**kwargs))
            spools.append(spool)
            return spool

        monkeypatch.setattr(formparsers, 'SpooledTemporaryFile', tracking_spool)
        yield spools


@contextmanager
def _dependency_overrides(
    overrides: dict[Any, Any],
    *,
    remove: tuple[Any, ...] = (),
) -> Iterator[None]:
    keys = set(overrides) | set(remove)
    previous = {
        key: business_app.dependency_overrides[key]
        for key in keys
        if key in business_app.dependency_overrides
    }
    for key in remove:
        business_app.dependency_overrides.pop(key, None)
    business_app.dependency_overrides.update(overrides)
    try:
        yield
    finally:
        for key in keys:
            business_app.dependency_overrides.pop(key, None)
        business_app.dependency_overrides.update(previous)


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    repository = BusinessRepository(store.database_path)
    try:
        yield store, repository
    finally:
        repository.close()
        store.close()


def _store_overrides(document_store: tuple[DocumentStore, BusinessRepository]) -> dict[Any, Any]:
    store, repository = document_store
    return {
        get_document_store: lambda: store,
        get_business_repository: lambda: repository,
    }


@pytest.fixture
def admin_principal() -> BusinessPrincipal:
    return BusinessPrincipal(subject='upload-admin', roles={BusinessRole.SYSTEM_ADMIN})


@pytest.mark.asyncio
async def test_unauthenticated_upload_is_rejected_before_body_read_or_spool(
    document_store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receive, read_count = _unread_receive()
    with (
        _track_spools(monkeypatch) as spools,
        _dependency_overrides(
            {
                **_store_overrides(document_store),
                get_business_user_store: lambda: _EmptyUserStore(),
            },
            remove=(get_business_principal,),
        ),
    ):
        response, _ = await _raw_request(
            business_app,
            scope=_upload_scope(content_length=2 * 1024 * 1024),
            receive=receive,
        )

    assert response.status == 401
    assert response.detail == 'business login required'
    assert response.headers['www-authenticate'] == 'Bearer'
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert read_count() == 0
    assert spools == []


@pytest.mark.asyncio
async def test_unauthorized_role_upload_is_rejected_before_body_read_or_spool(
    document_store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receive, read_count = _unread_receive()
    reviewer = BusinessPrincipal(subject='upload-reviewer', roles={BusinessRole.REVIEWER})
    with (
        _track_spools(monkeypatch) as spools,
        _dependency_overrides(
            {
                **_store_overrides(document_store),
                get_business_principal: lambda: reviewer,
            }
        ),
    ):
        response, _ = await _raw_request(
            business_app,
            scope=_upload_scope(content_length=2 * 1024 * 1024),
            receive=receive,
        )

    assert response.status == 403
    assert response.detail == 'insufficient business role'
    assert response.headers['cache-control'] == 'no-store'
    assert read_count() == 0
    assert spools == []


@pytest.mark.asyncio
async def test_unauthenticated_upload_precedes_saturated_admission(
    document_store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    await semaphore.acquire()
    receive, read_count = _unread_receive()
    try:
        with (
            _track_spools(monkeypatch) as spools,
            _dependency_overrides(
                {
                    **_store_overrides(document_store),
                    get_business_user_store: lambda: _EmptyUserStore(),
                },
                remove=(get_business_principal,),
            ),
        ):
            response, _ = await _raw_request(
                business_app,
                scope=_upload_scope(content_length=2 * 1024 * 1024),
                receive=receive,
            )
    finally:
        semaphore.release()

    assert response.status == 401
    assert response.detail == 'business login required'
    assert read_count() == 0
    assert spools == []


@pytest.mark.asyncio
async def test_saturated_admission_returns_429_with_retry_after_and_no_spool(
    document_store,
    admin_principal: BusinessPrincipal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    await semaphore.acquire()
    receive, read_count = _unread_receive()
    try:
        with (
            _track_spools(monkeypatch) as spools,
            _dependency_overrides(
                {
                    **_store_overrides(document_store),
                    get_business_principal: lambda: admin_principal,
                }
            ),
        ):
            response, _ = await _raw_request(
                business_app,
                scope=_upload_scope(content_length=2 * 1024 * 1024),
                receive=receive,
            )
    finally:
        semaphore.release()

    assert response.status == 429
    assert response.detail == DOCUMENT_REGISTRATION_CAPACITY_DETAIL
    assert response.headers['retry-after'] == str(DOCUMENT_REGISTRATION_RETRY_AFTER_SECONDS)
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert read_count() == 0
    assert spools == []


@pytest.mark.asyncio
async def test_default_single_permit_rejects_second_upload_before_body_read_or_spool(
    document_store,
    admin_principal: BusinessPrincipal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert documents_router_module.MAX_CONCURRENT_DOCUMENT_REGISTRATIONS == 1
    store, _repository = document_store
    original_save = store.save
    started = threading.Event()
    release = threading.Event()

    def blocking_save(document):
        started.set()
        assert release.wait(timeout=5)
        return original_save(document)

    monkeypatch.setattr(store, 'save', blocking_save)
    with _dependency_overrides(
        {
            **_store_overrides(document_store),
            get_business_principal: lambda: admin_principal,
        }
    ):
        async with AsyncClient(
            transport=ASGITransport(app=business_app), base_url='http://test'
        ) as client:
            first_task = asyncio.create_task(
                client.post(
                    '/api/v1/documents',
                    params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
                    files={'file': ('first.txt', b'Synthetic first upload.', 'text/plain')},
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert _registration_semaphore().locked()
                receive, read_count = _unread_receive()
                with _track_spools(monkeypatch) as spools:
                    second_response, _ = await _raw_request(
                        business_app,
                        scope=_upload_scope(content_length=2 * 1024 * 1024),
                        receive=receive,
                    )
            finally:
                release.set()
            first_response = await asyncio.wait_for(first_task, timeout=3)

    assert first_response.status_code == 201, first_response.text
    assert second_response.status == 429
    assert second_response.detail == DOCUMENT_REGISTRATION_CAPACITY_DETAIL
    assert second_response.headers['retry-after'] == str(DOCUMENT_REGISTRATION_RETRY_AFTER_SECONDS)
    assert read_count() == 0
    assert spools == []
    assert len(store.list()) == 1
    assert not _registration_semaphore().locked()


@pytest.mark.asyncio
async def test_declared_oversized_upload_is_413_before_saturated_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    await semaphore.acquire()
    receive, read_count = _unread_receive()
    try:
        response, _ = await _raw_request(
            business_app,
            scope=_upload_scope(content_length=MAX_BUSINESS_UPLOAD_BODY_BYTES + 1),
            receive=receive,
        )
    finally:
        semaphore.release()

    assert response.status == 413
    assert response.detail == REQUEST_BODY_TOO_LARGE_DETAIL
    assert read_count() == 0


@pytest.mark.asyncio
async def test_admission_middleware_zero_wait_and_custom_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    calls: list[Scope] = []

    async def downstream(scope: Scope, _receive: Receive, send: Send) -> None:
        calls.append(scope)
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'ok'})

    middleware = DocumentRegistrationAdmissionMiddleware(
        downstream,
        wait_seconds=0,
        retry_after_seconds=7,
    )
    free_response, free_reads = await _raw_request(middleware, receive=_unread_receive()[0])

    assert free_response.status == 200
    assert free_reads == 0
    assert calls[0]['state']['document_registration_admitted'] is True
    assert not semaphore.locked()

    await semaphore.acquire()
    try:
        receive, read_count = _unread_receive()
        saturated_response, _ = await _raw_request(middleware, receive=receive)
    finally:
        semaphore.release()

    assert saturated_response.status == 429
    assert saturated_response.detail == DOCUMENT_REGISTRATION_CAPACITY_DETAIL
    assert saturated_response.headers['retry-after'] == '7'
    assert read_count() == 0
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_admission_middleware_uses_custom_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    await semaphore.acquire()
    called = False

    async def downstream(_scope: Scope, _receive: Receive, _send: Send) -> None:
        nonlocal called
        called = True

    middleware = DocumentRegistrationAdmissionMiddleware(
        downstream,
        wait_seconds=0.05,
        retry_after_seconds=11,
    )
    receive, read_count = _unread_receive()
    started = time.monotonic()
    try:
        response, _ = await _raw_request(middleware, receive=receive)
    finally:
        semaphore.release()

    assert response.status == 429
    assert response.headers['retry-after'] == '11'
    assert time.monotonic() - started >= 0.03
    assert read_count() == 0
    assert not called


@pytest.mark.asyncio
async def test_admission_middleware_releases_slot_after_downstream_error_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()

    async def failing_downstream(_scope: Scope, _receive: Receive, _send: Send) -> None:
        raise RuntimeError('synthetic downstream failure')

    async def successful_downstream(scope: Scope, _receive: Receive, send: Send) -> None:
        assert scope['state']['document_registration_admitted'] is True
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'ok'})

    with pytest.raises(RuntimeError, match='synthetic downstream failure'):
        await _raw_request(
            DocumentRegistrationAdmissionMiddleware(failing_downstream, wait_seconds=0)
        )
    assert not semaphore.locked()

    short_wait = DocumentRegistrationAdmissionMiddleware(successful_downstream, wait_seconds=0.01)
    await semaphore.acquire()
    try:
        timed_out, _ = await _raw_request(short_wait)
    finally:
        semaphore.release()
    assert timed_out.status == 429
    assert not semaphore.locked()

    zero_wait = DocumentRegistrationAdmissionMiddleware(successful_downstream, wait_seconds=0)
    accepted, _ = await _raw_request(zero_wait)
    assert accepted.status == 200
    assert not semaphore.locked()


@pytest.mark.asyncio
async def test_admission_middleware_releases_slot_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    semaphore = _registration_semaphore()
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_downstream(_scope: Scope, _receive: Receive, _send: Send) -> None:
        started.set()
        await release.wait()

    middleware = DocumentRegistrationAdmissionMiddleware(blocking_downstream, wait_seconds=0)
    request_task = asyncio.create_task(_raw_request(middleware))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert semaphore.locked()
        request_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request_task
        assert not semaphore.locked()
    finally:
        release.set()

    async def successful_downstream(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await send({'type': 'http.response.body', 'body': b'ok'})

    accepted, _ = await _raw_request(
        DocumentRegistrationAdmissionMiddleware(successful_downstream, wait_seconds=0)
    )
    assert accepted.status == 200


@pytest.mark.asyncio
async def test_admission_middleware_rejects_invalid_configuration() -> None:
    async def downstream(_scope: Scope, _receive: Receive, _send: Send) -> None:
        return None

    with pytest.raises(ValueError, match='wait_seconds must be non-negative'):
        DocumentRegistrationAdmissionMiddleware(downstream, wait_seconds=-0.1)
    with pytest.raises(ValueError, match='retry_after_seconds must be positive'):
        DocumentRegistrationAdmissionMiddleware(downstream, retry_after_seconds=0)


@pytest.mark.asyncio
async def test_business_app_asgi_upload_with_capacity_one_does_not_double_acquire(
    document_store,
    admin_principal: BusinessPrincipal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    store, _repository = document_store
    with _dependency_overrides(
        {
            **_store_overrides(document_store),
            get_business_principal: lambda: admin_principal,
        }
    ):
        async with AsyncClient(
            transport=ASGITransport(app=business_app), base_url='http://test'
        ) as client:
            first = await asyncio.wait_for(
                client.post(
                    '/api/v1/documents',
                    params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
                    files={'file': ('first.txt', b'Synthetic capacity one upload.', 'text/plain')},
                ),
                timeout=3,
            )
            second = await asyncio.wait_for(
                client.post(
                    '/api/v1/documents',
                    params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
                    files={'file': ('second.txt', b'Synthetic second upload.', 'text/plain')},
                ),
                timeout=3,
            )

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    assert len(store.list()) == 2
    assert not _registration_semaphore().locked()


@pytest.mark.asyncio
async def test_document_registration_save_runs_off_event_loop(
    document_store,
    admin_principal: BusinessPrincipal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _repository = document_store
    original_save = store.save
    started = threading.Event()
    release = threading.Event()
    save_thread: dict[str, int] = {}

    def blocking_save(document):
        save_thread['ident'] = threading.get_ident()
        started.set()
        assert release.wait(timeout=5)
        return original_save(document)

    monkeypatch.setattr(store, 'save', blocking_save)
    event_loop_thread = threading.get_ident()
    with _dependency_overrides(
        {
            **_store_overrides(document_store),
            get_business_principal: lambda: admin_principal,
        }
    ):
        async with AsyncClient(
            transport=ASGITransport(app=business_app), base_url='http://test'
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    '/api/v1/documents',
                    params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
                    files={'file': ('offloop-save.txt', b'Synthetic save source.', 'text/plain')},
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert save_thread['ident'] != event_loop_thread
                formats = await asyncio.wait_for(client.get('/api/v1/documents/formats'), timeout=1)
                assert formats.status_code == 200
            finally:
                release.set()
            response = await asyncio.wait_for(request_task, timeout=2)

    assert response.status_code == 201, response.text
    assert len(store.list()) == 1


@pytest.mark.asyncio
async def test_cancelled_document_registration_keeps_committed_save_file(
    document_store,
    admin_principal: BusinessPrincipal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    store, _repository = document_store
    original_save = store.save
    started = threading.Event()
    release = threading.Event()
    saved: list[tuple[Any, bool]] = []

    def blocking_save(document):
        started.set()
        assert release.wait(timeout=5)
        result = original_save(document)
        saved.append(result)
        return result

    monkeypatch.setattr(store, 'save', blocking_save)
    content = b'Synthetic cancelled save upload.'
    with _dependency_overrides(
        {
            **_store_overrides(document_store),
            get_business_principal: lambda: admin_principal,
        }
    ):
        async with AsyncClient(
            transport=ASGITransport(app=business_app), base_url='http://test'
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    '/api/v1/documents',
                    params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
                    files={'file': ('cancelled-save.txt', content, 'text/plain')},
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                request_task.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request_task, timeout=2)

    assert len(saved) == 1
    document, created = saved[0]
    assert created is True
    assert [item.document_id for item in store.list()] == [document.document_id]
    assert store.read_original(document.document_id) == content
    assert not list(store.storage_path.glob('.document-upload-*'))
    assert not _registration_semaphore().locked()


def test_business_app_registers_body_limit_before_auth_and_admission() -> None:
    middleware = [entry.cls for entry in business_app.user_middleware]
    header_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessAPIResponseHeadersMiddleware
    )
    body_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessRequestBodyLimitMiddleware
    )
    auth_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessDocumentRegistrationAuthMiddleware
    )
    admission_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is DocumentRegistrationAdmissionMiddleware
    )

    assert header_index < body_index < auth_index < admission_index
