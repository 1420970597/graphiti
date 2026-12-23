from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from threading import Event, Lock
from zipfile import ZIP_DEFLATED, ZipFile

import anyio
import pytest
import pytest_asyncio
from business_core.document_formats import DocumentParseError
from business_core.documents import PageContent, sha256_bytes
from fastapi import HTTPException, UploadFile
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
    DocumentRegistrationFields,
    DocumentRegistrationForm,
    get_document_store,
    register_document,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.public_errors import DOCUMENT_PARSE_FAILED_DETAIL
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


@pytest.fixture
def job_queue(document_store):
    queue = SQLiteJobQueue(document_store.database_path)
    yield queue
    queue.close()


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='upload-test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _principal() -> BusinessPrincipal:
    return BusinessPrincipal(subject='upload-test-admin', roles={BusinessRole.SYSTEM_ADMIN})


async def _register_document(upload, *, repository, **metadata):
    return await register_document(
        DocumentRegistrationForm(file=upload, **metadata),
        DocumentRegistrationFields(),
        repository=repository,
        principal=_principal(),
    )


def _storage_files(document_store: DocumentStore) -> list[Path]:
    return sorted(document_store.storage_path.iterdir())


def _job_count(job_queue: SQLiteJobQueue) -> int:
    row = job_queue._connection.execute('SELECT COUNT(*) AS count FROM business_jobs').fetchone()
    return int(row['count'])


def _docx_bytes() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:r><w:t>Synthetic DOCX paragraph.</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
    return buffer.getvalue()


class _RecordingUploadFile(UploadFile):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.requested_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.requested_sizes.append(size)
        return await super().read(size)


@pytest.mark.asyncio
async def test_document_registration_streams_bounded_chunks_and_enforces_limit_without_declared_size(
    document_store, monkeypatch
):
    content = b'abcdefghijklmnop'
    assert len(content) == 16
    monkeypatch.setattr(documents_router_module, 'MAX_DOCUMENT_BYTES', 16)
    monkeypatch.setattr(documents_router_module, 'UPLOAD_STAGING_CHUNK_BYTES', 5)
    upload = _RecordingUploadFile(file=BytesIO(content), filename='boundary.txt', size=None)
    assert upload.size is None

    summary = await _register_document(
        upload,
        repository=document_store,
        corpus_id='public-books',
        group_id='public-books-graph',
        authorization_note='Synthetic rights note',
        usage_note='Synthetic usage note',
        title='Synthetic title',
        author='Synthetic author',
        source_url='https://example.invalid/source',
    )

    assert summary.file_name == 'boundary.txt'
    assert summary.corpus_id == 'public-books'
    assert summary.group_id == 'public-books-graph'
    assert summary.title == 'Synthetic title'
    assert summary.author == 'Synthetic author'
    assert summary.source_url == 'https://example.invalid/source'
    assert summary.authorization_note == 'Synthetic rights note'
    assert summary.usage_note == 'Synthetic usage note'
    assert summary.file_sha256 == sha256_bytes(content)
    assert document_store.read_original(summary.document_id) == content
    assert upload.requested_sizes
    assert all(0 < size <= 5 for size in upload.requested_sizes)
    assert len(upload.requested_sizes) >= 4
    assert _storage_files(document_store) == [
        document_store.storage_path / document_store.get(summary.document_id).storage_key
    ]

    oversized = _RecordingUploadFile(
        file=BytesIO(content + b'x'), filename='boundary-over.txt', size=None
    )
    with pytest.raises(HTTPException) as caught:
        await _register_document(
            oversized,
            repository=document_store,
            corpus_id='public-books',
            group_id='public-books-graph',
        )

    assert caught.value.status_code == 413
    assert caught.value.detail == 'document exceeds the 512 MiB upload limit'
    assert oversized.requested_sizes == [5, 5, 5, 2]
    assert len(document_store.list()) == 1
    assert not list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_document_registration_endpoint_enforces_tiny_limit_and_keeps_exact_bytes(
    client, document_store, job_queue, monkeypatch
):
    monkeypatch.setattr(documents_router_module, 'MAX_DOCUMENT_BYTES', 12)
    monkeypatch.setattr(documents_router_module, 'UPLOAD_STAGING_CHUNK_BYTES', 4)
    exact = b'exact twelve'
    assert len(exact) == 12
    accepted = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('exact.txt', exact, 'text/plain')},
    )
    rejected = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('over.txt', exact + b'!', 'text/plain')},
    )

    assert accepted.status_code == 201, accepted.text
    assert rejected.status_code == 413
    assert rejected.json()['detail'] == 'document exceeds the 512 MiB upload limit'
    document = document_store.get(accepted.json()['document_id'])
    assert document is not None
    assert document_store.read_original(document.document_id) == exact
    assert document.file_sha256 == sha256_bytes(exact)
    assert _storage_files(document_store) == [document_store.storage_path / document.storage_key]
    assert len(document_store.list()) == 1
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_cleans_staging_on_validation_and_parser_failures(
    client, document_store, job_queue, monkeypatch
):
    header_mismatch = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('bad.pdf', b'not a pdf', 'application/pdf')},
    )

    class FailingParser:
        def parse_file(self, _path, *, document_id):
            raise ValueError('synthetic PDF parse failure')

        def declared_page_count_file(self, _path):
            raise AssertionError('page count must not run after parse failure')

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', FailingParser)
    parse_failure = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('broken.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
    )

    assert header_mismatch.status_code == 415
    assert parse_failure.status_code == 422
    assert parse_failure.json()['detail'] == (
        'PDF could not be parsed; the PDF may be corrupt or unsupported'
    )
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_reports_pdf_resource_exhaustion_as_unavailable(
    client, document_store, job_queue, monkeypatch
):
    def exhausted(path, *, document_id):
        raise MemoryError(f'synthetic memory exhaustion in {path}')

    monkeypatch.setattr(documents_router_module, '_parse_staged_pdf', exhausted)
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('bounded.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
    )

    assert response.status_code == 503
    assert response.json() == {'detail': 'PDF parsing temporarily unavailable'}
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_accepts_pdf_header_within_leading_bytes(
    client, document_store, job_queue, monkeypatch
):
    class Parser:
        def parse_file(self, _path, *, document_id):
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='Synthetic shifted-header page.',
                )
            ]

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    prefix = b'leading bytes before the PDF header\n' * 8
    accepted = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('shifted.pdf', prefix + b'%PDF-1.4 synthetic', 'application/pdf')},
    )
    rejected = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('too-far.pdf', b'x' * 1100 + b'%PDF-1.4 synthetic', 'application/pdf')},
    )

    assert accepted.status_code == 201, accepted.text
    assert rejected.status_code == 415
    assert len(document_store.list()) == 1
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_cleans_published_file_on_duplicate(
    client, document_store, job_queue
):
    content = b'Duplicate synthetic source text.'
    first = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('first.txt', content, 'text/plain')},
    )
    second = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('second.txt', content, 'text/plain')},
    )

    assert first.status_code == 201, first.text
    assert second.status_code == 409
    first_id = first.json()['document_id']
    assert first_id in second.json()['detail']
    document = document_store.get(first_id)
    assert document is not None
    assert _storage_files(document_store) == [document_store.storage_path / document.storage_key]
    assert document_store.read_original(first_id) == content
    assert len(document_store.list()) == 1
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_cleans_staging_on_cancellation(
    client, document_store, job_queue, monkeypatch
):
    started = Event()
    release = Event()
    parser_finished = Event()

    class BlockingParser:
        def parse_file(self, _path, *, document_id):
            started.set()
            try:
                assert release.wait(timeout=5)
                return [
                    PageContent(
                        document_id=document_id,
                        page_number=1,
                        text='Synthetic cancelled page.',
                    )
                ]
            finally:
                parser_finished.set()

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', BlockingParser)
    request_task = asyncio.create_task(
        client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('cancelled.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        staging_paths = list(document_store.storage_path.glob('.document-upload-*'))
        assert len(staging_paths) == 1
        request_task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not request_task.done()
        assert not parser_finished.is_set()
        assert staging_paths[0].exists()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(request_task, timeout=2)

    assert parser_finished.is_set()
    assert _storage_files(document_store) == []
    assert not list(document_store.storage_path.glob('.document-upload-*'))
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_cancellation_holds_capacity_until_parser_finishes(
    document_store, monkeypatch
):
    active = 0
    maximum_active = 0
    state_lock = Lock()
    started = Event()
    release = Event()
    parser_finished = Event()

    class BlockingParser:
        def parse_file(self, _path, *, document_id):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                if not started.is_set():
                    started.set()
                    assert release.wait(timeout=5)
                return [
                    PageContent(
                        document_id=document_id,
                        page_number=1,
                        text='Synthetic parsed page.',
                    )
                ]
            finally:
                with state_lock:
                    active -= 1
                parser_finished.set()

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', BlockingParser)
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    first_content = b'%PDF-1.4 first cancelled registration'
    second_content = b'%PDF-1.4 second completed registration'
    first_upload = _RecordingUploadFile(
        file=BytesIO(first_content), filename='first.pdf', size=None
    )
    second_upload = _RecordingUploadFile(
        file=BytesIO(second_content), filename='second.pdf', size=None
    )

    async def upload(upload_file: UploadFile):
        return await _register_document(
            upload_file,
            repository=document_store,
            corpus_id='public-books',
            group_id='public-books-graph',
        )

    first_task = asyncio.create_task(upload(first_upload))
    second_task = asyncio.create_task(upload(second_upload))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        for _ in range(5):
            await asyncio.sleep(0)
        assert second_upload.requested_sizes == []
        first_task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not first_task.done()
        assert not parser_finished.is_set()
        assert len(list(document_store.storage_path.glob('.document-upload-*'))) == 1
        assert second_upload.requested_sizes == []
        with state_lock:
            assert active == 1
            assert maximum_active == 1
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first_task, timeout=2)
    second = await asyncio.wait_for(second_task, timeout=2)

    assert parser_finished.is_set()
    assert second.file_name == 'second.pdf'
    assert second_upload.requested_sizes
    assert maximum_active == 1
    assert document_store.read_original(second.document_id) == second_content
    assert len(document_store.list()) == 1
    assert not list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_document_registration_cancellation_waits_for_blocked_write_before_cleanup(
    document_store, monkeypatch
):
    write_started = Event()
    release_write = Event()
    write_finished = Event()
    original_write = documents_router_module._write_staging_chunk

    def blocking_write(stream, chunk):
        write_started.set()
        try:
            assert release_write.wait(timeout=5)
            original_write(stream, chunk)
        finally:
            write_finished.set()

    monkeypatch.setattr(documents_router_module, '_write_staging_chunk', blocking_write)
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    first_content = b'Synthetic blocked write content.'
    second_content = b'Synthetic second registration content.'
    first_upload = _RecordingUploadFile(
        file=BytesIO(first_content), filename='blocked-write.txt', size=None
    )
    second_upload = _RecordingUploadFile(
        file=BytesIO(second_content), filename='second.txt', size=None
    )

    async def upload(upload_file: UploadFile):
        return await _register_document(
            upload_file,
            repository=document_store,
            corpus_id='public-books',
            group_id='public-books-graph',
        )

    first_task = asyncio.create_task(upload(first_upload))
    second_task = asyncio.create_task(upload(second_upload))
    try:
        assert await asyncio.to_thread(write_started.wait, 2)
        for _ in range(5):
            await asyncio.sleep(0)
        staging_paths = list(document_store.storage_path.glob('.document-upload-*'))
        assert len(staging_paths) == 1
        assert second_upload.requested_sizes == []
        first_task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not first_task.done()
        assert not write_finished.is_set()
        assert staging_paths[0].exists()
        assert second_upload.requested_sizes == []
    finally:
        release_write.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first_task, timeout=2)
    second = await asyncio.wait_for(second_task, timeout=2)

    assert write_finished.is_set()
    assert second.file_name == 'second.txt'
    assert second_upload.requested_sizes
    assert document_store.read_original(second.document_id) == second_content
    assert len(document_store.list()) == 1
    assert not list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_document_registration_cancellation_holds_capacity_until_late_parser_failure(
    document_store, monkeypatch
):
    active = 0
    maximum_active = 0
    parse_calls = 0
    state_lock = Lock()
    started = Event()
    release = Event()
    parser_finished = Event()

    class FailingBlockingParser:
        def parse_file(self, _path, *, document_id):
            nonlocal active, maximum_active, parse_calls
            with state_lock:
                parse_calls += 1
                call_number = parse_calls
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                if call_number == 1:
                    started.set()
                    assert release.wait(timeout=5)
                    raise ValueError('synthetic late parser failure')
                return [
                    PageContent(
                        document_id=document_id,
                        page_number=1,
                        text='Synthetic parsed page.',
                    )
                ]
            finally:
                with state_lock:
                    active -= 1
                if call_number == 1:
                    parser_finished.set()

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', FailingBlockingParser)
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)
    first_content = b'%PDF-1.4 first cancelled registration'
    second_content = b'%PDF-1.4 second completed registration'
    first_upload = _RecordingUploadFile(
        file=BytesIO(first_content), filename='first.pdf', size=None
    )
    second_upload = _RecordingUploadFile(
        file=BytesIO(second_content), filename='second.pdf', size=None
    )

    async def upload(upload_file: UploadFile):
        return await _register_document(
            upload_file,
            repository=document_store,
            corpus_id='public-books',
            group_id='public-books-graph',
        )

    first_task = asyncio.create_task(upload(first_upload))
    second_task = asyncio.create_task(upload(second_upload))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        for _ in range(5):
            await asyncio.sleep(0)
        staging_paths = list(document_store.storage_path.glob('.document-upload-*'))
        assert len(staging_paths) == 1
        assert second_upload.requested_sizes == []
        first_task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not first_task.done()
        assert not parser_finished.is_set()
        assert staging_paths[0].exists()
        assert second_upload.requested_sizes == []
        with state_lock:
            assert active == 1
            assert maximum_active == 1
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first_task, timeout=2)
    second = await asyncio.wait_for(second_task, timeout=2)

    assert parser_finished.is_set()
    assert second.file_name == 'second.pdf'
    assert second_upload.requested_sizes
    assert maximum_active == 1
    assert document_store.read_original(second.document_id) == second_content
    assert len(document_store.list()) == 1
    assert not list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_await_owned_work_keeps_cancellation_authoritative_when_worker_fails():
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def failing_work():
        started.set()
        try:
            await release.wait()
            raise ValueError('synthetic late worker failure')
        finally:
            finished.set()

    task = asyncio.create_task(documents_router_module._await_owned_work(failing_work()))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await asyncio.sleep(0)
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        assert not finished.is_set()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_await_owned_work_preserves_uncancelled_worker_exception():
    async def failing_work():
        raise ValueError('synthetic worker failure')

    with pytest.raises(ValueError, match='synthetic worker failure'):
        await documents_router_module._await_owned_work(failing_work())


@pytest.mark.asyncio
async def test_await_owned_work_anyio_cancel_scope_drain_does_not_spin(monkeypatch):
    worker_started = asyncio.Event()
    release = asyncio.Event()
    worker_finished = asyncio.Event()
    outcomes: dict[str, object] = {}
    cancel_scope: anyio.CancelScope | None = None
    real_shield = asyncio.shield
    shield_calls = 0

    async def work():
        worker_started.set()
        try:
            await release.wait()
            return 'synthetic completed work'
        finally:
            worker_finished.set()

    def counting_shield(awaitable, *args, **kwargs):
        nonlocal shield_calls
        shield_calls += 1
        return real_shield(awaitable, *args, **kwargs)

    monkeypatch.setattr(documents_router_module.asyncio, 'shield', counting_shield)

    async def runner():
        nonlocal cancel_scope
        with anyio.CancelScope() as scope:
            cancel_scope = scope
            try:
                outcomes['result'] = await documents_router_module._await_owned_work(work())
            except BaseException as error:
                outcomes['cancelled'] = error
                raise

    runner_task = asyncio.create_task(runner())
    try:
        await asyncio.wait_for(worker_started.wait(), timeout=2)
        assert cancel_scope is not None
        cancel_scope.cancel()
        for _ in range(20):
            await asyncio.sleep(0)
        assert not runner_task.done()
        assert not worker_finished.is_set()
        assert shield_calls == 2
    finally:
        release.set()
    await asyncio.wait_for(runner_task, timeout=2)

    assert worker_finished.is_set()
    assert 'result' not in outcomes
    assert isinstance(outcomes.get('cancelled'), asyncio.CancelledError)
    assert shield_calls == 2


@pytest.mark.asyncio
async def test_document_registration_hides_staged_path_in_parser_errors(
    client, document_store, job_queue, monkeypatch
):
    leaked_paths: list[Path] = []

    class PathLeakingValueErrorParser:
        def parse_file(self, path, *, document_id):
            del document_id
            leaked_paths.append(Path(path))
            raise ValueError(f'cannot read {path}')

        def declared_page_count_file(self, _path):
            raise AssertionError('page count must not run after parse failure')

    class PathLeakingRuntimeErrorParser:
        def parse_file(self, path, *, document_id):
            del document_id
            leaked_paths.append(Path(path))
            raise RuntimeError(f'fallback failed for {path}')

        def declared_page_count_file(self, _path):
            raise AssertionError('page count must not run after parse failure')

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', PathLeakingValueErrorParser)
    value_failure = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('value.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
    )
    assert value_failure.status_code == 422
    value_detail = value_failure.json()['detail']
    value_path = leaked_paths[-1]
    assert value_detail == 'PDF could not be parsed; the PDF may be corrupt or unsupported'
    assert str(value_path) not in value_detail
    assert value_path.name not in value_detail

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', PathLeakingRuntimeErrorParser)
    runtime_failure = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('runtime.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
    )
    assert runtime_failure.status_code == 503
    runtime_detail = runtime_failure.json()['detail']
    runtime_path = leaked_paths[-1]
    assert runtime_detail == 'PDF parsing temporarily unavailable'
    assert str(runtime_path) not in runtime_detail
    assert runtime_path.name not in runtime_detail

    text_leaked_paths: list[Path] = []

    def parse_text_with_path(file_name, path, *, document_id):
        del file_name, document_id
        text_leaked_paths.append(Path(path))
        raise DocumentParseError(f'cannot parse text {path}')

    monkeypatch.setattr(documents_router_module, 'parse_text_document_file', parse_text_with_path)
    text_failure = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('text-leak.txt', b'Synthetic text body.', 'text/plain')},
    )
    assert text_failure.status_code == 422
    text_detail = text_failure.json()['detail']
    text_path = text_leaked_paths[-1]
    assert text_detail == (
        'document could not be parsed; verify the file matches its extension and is not corrupt'
    )
    assert str(text_path) not in text_detail
    assert text_path.name not in text_detail
    assert not value_path.exists()
    assert not runtime_path.exists()
    assert not text_path.exists()
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_maps_pdf_parser_failures_to_fixed_public_errors(
    client, document_store, job_queue, monkeypatch, caplog
):
    from business_core.parsers import PdfEncryptionError

    marker = 'synthetic-parser-marker'
    private_path = Path('/private/synthetic/upload.pdf')

    async def register_after(error):
        def fail(_path, *, document_id):
            del document_id
            raise error

        monkeypatch.setattr(documents_router_module, '_parse_staged_pdf', fail)
        return await client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('bounded.pdf', b'%PDF-1.4 synthetic', 'application/pdf')},
        )

    with caplog.at_level('WARNING'):
        encrypted = await register_after(PdfEncryptionError(f'{marker} at {private_path}'))
        exhausted = await register_after(MemoryError(f'{marker} at {private_path}'))
        fallback_failed = await register_after(RuntimeError(f'{marker} at {private_path}'))
        unexpected = await register_after(TypeError(f'{marker} at {private_path}'))

    assert encrypted.status_code == 422
    assert encrypted.json() == {'detail': 'PDF is encrypted and requires a password'}
    assert exhausted.status_code == 503
    assert exhausted.json() == {'detail': 'PDF parsing temporarily unavailable'}
    assert fallback_failed.status_code == 503
    assert fallback_failed.json() == {'detail': 'PDF parsing temporarily unavailable'}
    assert unexpected.status_code == 422
    assert unexpected.json() == {
        'detail': 'PDF could not be parsed; the PDF may be corrupt or unsupported'
    }
    for response in (encrypted, exhausted, fallback_failed, unexpected):
        assert marker not in response.text
        assert str(private_path) not in response.text
    assert marker not in caplog.text
    assert str(private_path) not in caplog.text
    assert 'error_type=PdfEncryptionError' in caplog.text
    assert 'error_type=MemoryError' in caplog.text
    assert 'error_type=RuntimeError' in caplog.text
    assert 'error_type=TypeError' in caplog.text
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_bounds_text_parser_failures(
    client, document_store, job_queue, monkeypatch, caplog
):
    leaked_paths: list[Path] = []

    def register_with(error_factory):
        def parse(_file_name, path, *, document_id):
            del document_id
            leaked_paths.append(Path(path))
            raise error_factory(Path(path))

        monkeypatch.setattr(documents_router_module, 'parse_text_document_file', parse)
        return client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('source.txt', b'Synthetic text body.', 'text/plain')},
        )

    with caplog.at_level('WARNING'):
        typed = await register_with(
            lambda path: DocumentParseError(f'cannot parse {path} ' + 'x' * 400)
        )
        unexpected = await register_with(lambda path: RuntimeError(f'failed at {path}'))
        exhausted = await register_with(lambda path: MemoryError(f'failed at {path}'))

    typed_path = leaked_paths[0]
    assert typed.status_code == 422
    typed_detail = typed.json()['detail']
    assert typed_detail == (
        'document could not be parsed; verify the file matches its extension and is not corrupt'
    )
    assert len(typed_detail) <= 200
    assert str(typed_path) not in typed_detail
    assert typed_path.name not in typed_detail
    assert unexpected.status_code == 422
    assert unexpected.json() == {
        'detail': 'document could not be parsed; '
        'verify the file matches its extension and is not corrupt'
    }
    assert exhausted.status_code == 503
    assert exhausted.json() == {'detail': 'document parsing temporarily unavailable'}
    for path in leaked_paths:
        assert str(path) not in caplog.text
        assert path.name not in caplog.text
    assert 'error_type=DocumentParseError' in caplog.text
    assert 'error_type=RuntimeError' in caplog.text
    assert 'error_type=MemoryError' in caplog.text
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('message', 'expected_detail'),
    [
        (
            'antiword is required to extract legacy DOC files',
            'antiword is required to extract legacy DOC files',
        ),
        ('DOCX package is invalid', 'DOCX package is invalid'),
        (
            'DOCX main document content is too large',
            'DOCX main document content is too large',
        ),
        ('text cannot be decoded as utf-16-le', 'text cannot be decoded as utf-16-le'),
        (
            'text cannot be decoded as declared HTML charset gb18030',
            'text cannot be decoded as declared HTML charset gb18030',
        ),
        (
            'unsupported document extension: .synthetic',
            'unsupported document extension',
        ),
        ('DOC extraction failed with exit code 3', 'DOC extraction failed with exit code 3'),
    ],
)
async def test_document_registration_keeps_catalogued_text_parser_diagnostics(
    client, document_store, job_queue, monkeypatch, message, expected_detail
):
    def parse(_file_name, _path, *, document_id):
        del document_id
        raise DocumentParseError(message)

    monkeypatch.setattr(documents_router_module, 'parse_text_document_file', parse)
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('source.txt', b'Synthetic text body.', 'text/plain')},
    )

    assert response.status_code == 422
    assert response.json() == {'detail': expected_detail}
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'message',
    [
        'synthetic adapter diagnostic at /private/synthetic/source.synthetic',
        'Cancelled by user',
        'job timed out after exceeding its total time limit',
        'text cannot be decoded as synthetic-codec',
        'Graphiti ingestion failed [INGEST_MODEL_REFUSED] '
        '(stage=extraction; retryable=no): synthetic Guidance: synthetic',
    ],
)
async def test_document_registration_never_publishes_uncatalogued_text_parser_errors(
    client, document_store, job_queue, monkeypatch, caplog, message
):
    def parse(_file_name, _path, *, document_id):
        del document_id
        raise DocumentParseError(message)

    monkeypatch.setattr(documents_router_module, 'parse_text_document_file', parse)
    with caplog.at_level('WARNING'):
        response = await client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('source.txt', b'Synthetic text body.', 'text/plain')},
        )

    assert response.status_code == 422
    assert response.json() == {'detail': DOCUMENT_PARSE_FAILED_DETAIL}
    assert 'synthetic' not in response.text
    assert 'synthetic' not in caplog.text
    assert 'error_type=DocumentParseError' in caplog.text
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_adapter_errors_use_only_catalogued_text(
    client, document_store, job_queue, monkeypatch
):
    from business_core import document_formats as document_formats_module

    marker = 'synthetic-adapter-marker'

    def parse_custom(_content, _document_id):
        raise DocumentParseError(f'{marker} at /private/synthetic/source.synthetic')

    monkeypatch.setattr(
        document_formats_module,
        'DOCUMENT_FORMAT_ADAPTERS',
        {'.synthetic': parse_custom},
    )
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('source.synthetic', b'Synthetic text body.', 'text/plain')},
    )

    assert response.status_code == 422
    assert response.json() == {'detail': DOCUMENT_PARSE_FAILED_DETAIL}
    assert marker not in response.text
    assert _storage_files(document_store) == []
    assert document_store.list() == []
    assert _job_count(job_queue) == 0


@pytest.mark.asyncio
async def test_document_registration_parser_runs_off_event_loop(
    client, document_store, monkeypatch
):
    started = Event()
    release = Event()
    content = b'%PDF-1.4 synthetic off-loop parser'

    class BlockingParser:
        def parse_file(self, _path, *, document_id):
            started.set()
            assert release.wait(timeout=5)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='Synthetic file-backed page.',
                )
            ]

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', BlockingParser)
    request_task = asyncio.create_task(
        client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('offloop.pdf', content, 'application/pdf')},
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        formats = await asyncio.wait_for(client.get('/api/v1/documents/formats'), timeout=1)
        assert formats.status_code == 200
    finally:
        release.set()
    response = await asyncio.wait_for(request_task, timeout=2)

    assert response.status_code == 201, response.text
    document = document_store.get(response.json()['document_id'])
    assert document is not None
    assert document_store.read_original(document.document_id) == content
    assert not list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_document_registration_chunking_runs_off_event_loop(
    client, document_store, monkeypatch
):
    original_chunk_source_blocks = documents_router_module.chunk_source_blocks
    started = Event()
    release = Event()

    def blocking_chunk_source_blocks(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return original_chunk_source_blocks(*args, **kwargs)

    monkeypatch.setattr(
        documents_router_module, 'chunk_source_blocks', blocking_chunk_source_blocks
    )
    request_task = asyncio.create_task(
        client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={'file': ('offloop.txt', b'Synthetic off-loop chunking source.', 'text/plain')},
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        formats = await asyncio.wait_for(client.get('/api/v1/documents/formats'), timeout=1)
        assert formats.status_code == 200
    finally:
        release.set()
    response = await asyncio.wait_for(request_task, timeout=2)

    assert response.status_code == 201, response.text
    assert len(response.json()['document_id']) == 36
    assert len(document_store.list()) == 1


@pytest.mark.asyncio
async def test_document_registration_concurrency_is_bounded_per_process(
    document_store, monkeypatch
):
    active = 0
    maximum_active = 0
    state_lock = Lock()
    started = Event()
    release = Event()

    class BlockingParser:
        def parse_file(self, _path, *, document_id):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
                started.set()
            try:
                assert release.wait(timeout=5)
                return [
                    PageContent(
                        document_id=document_id,
                        page_number=1,
                        text='Synthetic concurrent page.',
                    )
                ]
            finally:
                with state_lock:
                    active -= 1

        def declared_page_count_file(self, _path):
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', BlockingParser)
    monkeypatch.setattr(documents_router_module, 'MAX_CONCURRENT_DOCUMENT_REGISTRATIONS', 1)

    first_upload = _RecordingUploadFile(
        file=BytesIO(b'%PDF-1.4 first concurrent'), filename='first.pdf', size=None
    )
    second_upload = _RecordingUploadFile(
        file=BytesIO(b'%PDF-1.4 second concurrent'), filename='second.pdf', size=None
    )

    async def upload(upload_file: UploadFile):
        return await _register_document(
            upload_file,
            repository=document_store,
            corpus_id='public-books',
            group_id='public-books-graph',
        )

    first_task = asyncio.create_task(upload(first_upload))
    second_task = asyncio.create_task(upload(second_upload))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        for _ in range(5):
            await asyncio.sleep(0)
        assert active == 1
        assert maximum_active == 1
        assert first_upload.requested_sizes
        assert second_upload.requested_sizes == []
    finally:
        release.set()
    first, second = await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=3)

    assert first.file_name == 'first.pdf'
    assert second.file_name == 'second.pdf'
    assert second_upload.requested_sizes
    assert maximum_active == 1
    assert len(document_store.list()) == 2


@pytest.mark.asyncio
async def test_pdf_registration_uses_file_backed_parser_and_preserves_provenance(
    client, document_store, monkeypatch
):
    content = b'%PDF-1.4 synthetic file-backed PDF bytes'
    parsed_paths: list[Path] = []
    page_count_paths: list[Path] = []

    class FileBackedParser:
        def parse(self, *_args, **_kwargs):
            raise AssertionError('registration must use the file-backed parser path')

        def declared_page_count(self, *_args, **_kwargs):
            raise AssertionError('registration must use the file-backed page count path')

        def parse_file(self, path, *, document_id):
            parsed_paths.append(Path(path))
            assert Path(path).read_bytes() == content
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='Synthetic file-backed page evidence.',
                )
            ]

        def declared_page_count_file(self, path):
            page_count_paths.append(Path(path))
            return 1

    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', FileBackedParser)
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'title': 'Synthetic PDF title',
            'author': 'Synthetic PDF author',
            'source_url': 'https://example.invalid/pdf',
            'authorization_note': 'Synthetic rights',
            'usage_note': 'Synthetic usage',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 16,
        },
        files={'file': ('provenance.pdf', content, 'application/pdf')},
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert parsed_paths == page_count_paths
    assert len(parsed_paths) == 1
    assert parsed_paths[0].parent == document_store.storage_path
    assert not parsed_paths[0].exists()
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document_store.read_original(document.document_id) == content
    assert summary['file_sha256'] == sha256_bytes(content)
    assert summary['source_format'] == 'pdf'
    assert summary['content_type'] == 'application/pdf'
    assert summary['page_count'] == 1
    assert summary['corpus_id'] == 'public-books'
    assert summary['group_id'] == 'public-books-graph'
    assert summary['title'] == 'Synthetic PDF title'
    assert summary['author'] == 'Synthetic PDF author'
    assert summary['source_url'] == 'https://example.invalid/pdf'
    assert summary['authorization_note'] == 'Synthetic rights'
    assert summary['usage_note'] == 'Synthetic usage'
    assert summary['chunk_min_characters'] == 0
    assert summary['chunk_max_characters'] == 256
    assert summary['chunk_overlap_characters'] == 16
    assert summary['chunk_count'] == 1
    assert summary['integrity_report']['declared_page_count'] == 1
    assert summary['integrity_report']['declared_page_count_verified'] is True
    assert document.chunks[0].source_locators[0].page_start == 1
    assert document.chunks[0].source_locators[0].page_end == 1
    assert document.parser_version == 'pymupdf-structure-v3'
    assert _storage_files(document_store) == [document_store.storage_path / document.storage_key]


@pytest.mark.asyncio
async def test_docx_registration_uses_file_backed_format_parser(client, document_store):
    content = _docx_bytes()
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic rights',
        },
        files={
            'file': (
                'synthetic.docx',
                content,
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            )
        },
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert summary['source_format'] == 'docx'
    assert summary['content_type'] == (
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
    )
    assert summary['file_sha256'] == sha256_bytes(content)
    assert summary['source_block_count'] == 1
    assert summary['chunk_count'] == 1
    assert document.parser_version == 'docx-structure-v2'
    assert document.source_blocks[0].text == 'Synthetic DOCX paragraph.'
    assert document_store.read_original(document.document_id) == content
