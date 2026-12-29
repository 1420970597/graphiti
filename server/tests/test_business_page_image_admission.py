from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator

import pymupdf as fitz
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
    PAGE_IMAGE_RENDER_CAPACITY_DETAIL,
    PAGE_IMAGE_RENDER_RETRY_AFTER_SECONDS,
    get_document_store,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


@pytest.fixture
def repository(document_store):
    value = BusinessRepository(document_store.database_path)
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(
    document_store: DocumentStore, repository: BusinessRepository
) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
            yield value
    finally:
        for dependency in (
            get_document_store,
            get_business_repository,
            get_business_principal,
        ):
            app.dependency_overrides.pop(dependency, None)


def _text_pdf() -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), 'Synthetic source text for page image admission.')
    content = pdf.tobytes()
    pdf.close()
    return content


async def _upload_pdf(client: AsyncClient) -> str:
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('admission.pdf', _text_pdf(), 'application/pdf')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


class _BlockingParser:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self.render_calls = 0
        self.region_calls = 0

    def _wait(self) -> None:
        with self._lock:
            self.render_calls += 1
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError('test did not release the blocked page render')

    def render_page(self, _pdf_bytes: bytes, _page_number: int) -> tuple[str, bytes, bool]:
        self._wait()
        return '', b'\x89PNG\r\n\x1a\nsynthetic-full-page', True

    def render_page_region(self, _pdf_bytes: bytes, _page_number: int, _region: object) -> bytes:
        with self._lock:
            self.region_calls += 1
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError('test did not release the blocked page region render')
        return b'\x89PNG\r\n\x1a\nsynthetic-region'


def _set_principal(*, corpus_ids: set[str], graph_scopes: set[str]) -> None:
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scoped-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids=corpus_ids,
        graph_scopes=graph_scopes,
    )


def _set_admin_principal() -> None:
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )


def _assert_capacity_rejection(response) -> None:
    assert response.status_code == 503, response.text
    assert response.json()['detail'] == PAGE_IMAGE_RENDER_CAPACITY_DETAIL
    assert response.headers['retry-after'] == str(PAGE_IMAGE_RENDER_RETRY_AFTER_SECONDS)
    assert response.headers['cache-control'] == 'no-store'


@pytest.mark.asyncio
async def test_page_image_capacity_rejects_extra_request_before_file_read(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert documents_router_module.MAX_CONCURRENT_PAGE_IMAGE_RENDERS == 1
    document_id = await _upload_pdf(client)
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    original_read = documents_router_module.read_verified_original
    started = threading.Event()
    release = threading.Event()
    read_calls = 0
    calls_lock = threading.Lock()

    def blocking_read(repository, document):
        nonlocal read_calls
        with calls_lock:
            read_calls += 1
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError('test did not release PDF verification')
        return original_read(repository, document)

    monkeypatch.setattr(documents_router_module, 'read_verified_original', blocking_read)

    first_task = asyncio.create_task(client.get(url))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        rejected = await asyncio.wait_for(client.get(url), timeout=1)
        _assert_capacity_rejection(rejected)
        with calls_lock:
            assert read_calls == 1
    finally:
        release.set()

    first = await asyncio.wait_for(first_task, timeout=3)
    assert first.status_code == 200, first.text
    assert first.headers['content-type'] == 'image/png'
    assert first.headers['cache-control'] == 'private, no-store'
    assert first.content.startswith(b'\x89PNG\r\n\x1a\n')

    with calls_lock:
        assert read_calls == 1
    third = await asyncio.wait_for(client.get(url), timeout=3)
    assert third.status_code == 200, third.text
    with calls_lock:
        assert read_calls == 2


@pytest.mark.asyncio
async def test_page_image_render_rejects_region_and_other_requests_while_busy(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = await _upload_pdf(client)
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    parser = _BlockingParser()
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', lambda: parser)
    original_read = documents_router_module.read_verified_original
    read_calls = 0
    calls_lock = threading.Lock()

    def counting_read(repository, document):
        nonlocal read_calls
        with calls_lock:
            read_calls += 1
        return original_read(repository, document)

    monkeypatch.setattr(documents_router_module, 'read_verified_original', counting_read)

    first_task = asyncio.create_task(client.get(url))
    try:
        assert await asyncio.to_thread(parser.started.wait, 2)
        rejected = await asyncio.wait_for(
            client.get(url, params={'region': '0,0,0.5,0.5'}), timeout=1
        )
        _assert_capacity_rejection(rejected)
        with calls_lock:
            assert read_calls == 1
        assert parser.render_calls == 1
        assert parser.region_calls == 0
    finally:
        parser.release.set()

    first = await asyncio.wait_for(first_task, timeout=3)
    assert first.status_code == 200, first.text
    assert first.content == b'\x89PNG\r\n\x1a\nsynthetic-full-page'

    region = await asyncio.wait_for(
        client.get(url, params={'region': '0,0,0.5,0.5'}), timeout=3
    )
    assert region.status_code == 200, region.text
    assert region.content == b'\x89PNG\r\n\x1a\nsynthetic-region'
    with calls_lock:
        assert read_calls == 2
    assert parser.render_calls == 1
    assert parser.region_calls == 1


@pytest.mark.asyncio
async def test_scope_denied_callers_do_not_occupy_slots_or_read_files(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = await _upload_pdf(client)
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    parser = _BlockingParser()
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', lambda: parser)
    original_read = documents_router_module.read_verified_original
    read_calls = 0
    calls_lock = threading.Lock()

    def counting_read(repository, document):
        nonlocal read_calls
        with calls_lock:
            read_calls += 1
        return original_read(repository, document)

    monkeypatch.setattr(documents_router_module, 'read_verified_original', counting_read)

    _set_principal(corpus_ids={'other-corpus'}, graph_scopes={'public-books-graph'})
    denied_corpus = await client.get(url)
    _set_principal(corpus_ids={'public-books'}, graph_scopes={'other-graph'})
    denied_graph = await client.get(url)
    assert denied_corpus.status_code == 403
    assert denied_graph.status_code == 403
    with calls_lock:
        assert read_calls == 0
    assert parser.render_calls == 0

    _set_admin_principal()
    first_task = asyncio.create_task(client.get(url))
    try:
        assert await asyncio.to_thread(parser.started.wait, 2)
        _set_principal(corpus_ids={'other-corpus'}, graph_scopes={'public-books-graph'})
        denied_corpus_while_busy = await client.get(url)
        _set_principal(corpus_ids={'public-books'}, graph_scopes={'other-graph'})
        denied_graph_while_busy = await client.get(url)
        _set_admin_principal()
        missing_page = await client.get(f'/api/v1/documents/{document_id}/pages/2/image')
        invalid_region = await client.get(url, params={'region': 'invalid'})
        rejected = await asyncio.wait_for(client.get(url), timeout=1)

        assert denied_corpus_while_busy.status_code == 403
        assert denied_graph_while_busy.status_code == 403
        assert missing_page.status_code == 404
        assert invalid_region.status_code == 422
        _assert_capacity_rejection(rejected)
        with calls_lock:
            assert read_calls == 1
        assert parser.render_calls == 1
        assert parser.region_calls == 0
    finally:
        parser.release.set()

    first = await asyncio.wait_for(first_task, timeout=3)
    assert first.status_code == 200, first.text
    follow_up = await asyncio.wait_for(client.get(url), timeout=3)
    assert follow_up.status_code == 200, follow_up.text
    with calls_lock:
        assert read_calls == 2
    assert parser.render_calls == 2


@pytest.mark.asyncio
async def test_page_image_slot_is_released_after_render_failure(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = await _upload_pdf(client)
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    calls = 0

    class FailingOnceParser:
        def render_page(self, _pdf_bytes, _page_number):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('synthetic render failure')
            return '', b'\x89PNG\r\n\x1a\nrecovered-page', True

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', FailingOnceParser)

    failed = await client.get(url)
    assert failed.status_code == 502, failed.text
    assert failed.json()['detail'] == 'PDF page rendering failed'
    recovered = await client.get(url)
    assert recovered.status_code == 200, recovered.text
    assert recovered.content == b'\x89PNG\r\n\x1a\nrecovered-page'


@pytest.mark.asyncio
async def test_page_image_slot_stays_occupied_until_cancelled_render_returns(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = await _upload_pdf(client)
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    parser = _BlockingParser()
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', lambda: parser)

    request_task = asyncio.create_task(client.get(url))
    try:
        assert await asyncio.to_thread(parser.started.wait, 2)
        request_task.cancel()
        for _ in range(3):
            await asyncio.sleep(0)
        assert not request_task.done()

        rejected = await asyncio.wait_for(client.get(url), timeout=1)
        _assert_capacity_rejection(rejected)
    finally:
        parser.release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(request_task, timeout=3)

    recovered = await asyncio.wait_for(client.get(url), timeout=3)
    assert recovered.status_code == 200, recovered.text
    assert recovered.content == b'\x89PNG\r\n\x1a\nsynthetic-full-page'
    assert parser.render_calls == 2
