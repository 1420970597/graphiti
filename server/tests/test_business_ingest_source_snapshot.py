from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pymupdf as fitz
import pytest
import pytest_asyncio
from business_core.documents import (
    CorpusScope,
    PageContent,
    sha256_bytes,
)
from httpx import ASGITransport, AsyncClient

from graph_service.business import ingestion_work as ingestion_work_module
from graph_service.business import worker as worker_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import (
    DocumentIngestionPreconditionError,
    DocumentResponse,
    DocumentStore,
    StoredDocument,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.ingestion_diagnostics import (
    INGEST_DOCUMENT_NOT_READY,
    INGEST_SOURCE_SNAPSHOT_MISMATCH,
)
from graph_service.business.ingestion_work import (
    DocumentIngestionResult,
    IngestionWorkError,
    ingest_document_work,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker
from graph_service.business_app import app
from graph_service.zep_graphiti import ZepGraphiti

SCOPE = CorpusScope(
    corpus_id='public-books',
    group_id='public-books-graph',
    display_name='public-books',
)
SOURCE_TEXT = (
    'Public source describes coordinated movement across the northern corridor. '
    'Alpha supports Beta during the simulated exercise. '
) * 20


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
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        embedding_model_id='test-embedding',
        graphiti_embedding_model='test-embedding',
        embedding_base_url='https://embedding.example/v1',
        model_name='test-model',
        openai_api_key='test-provider-secret',
        openai_base_url='https://llm.example/v1',
        business_worker_concurrency=1,
    )


def _text_pdf(page_texts: list[str]) -> bytes:
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


async def _upload_text(client: AsyncClient, content: str = SOURCE_TEXT) -> str:
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': SCOPE.corpus_id,
            'group_id': SCOPE.group_id,
            'authorization_note': 'Open publication',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
        files={'file': ('source.txt', content.encode(), 'text/plain')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


async def _upload_pdf(client: AsyncClient, page_texts: list[str]) -> str:
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': SCOPE.corpus_id,
            'group_id': SCOPE.group_id,
            'authorization_note': 'Open publication',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
        files={'file': ('source.pdf', _text_pdf(page_texts), 'application/pdf')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


def _stored_payload(store: DocumentStore, document_id: str) -> str:
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?',
        (document_id,),
    ).fetchone()
    assert row is not None
    return cast(str, row['payload'])


def _write_payload(store: DocumentStore, document_id: str, document: StoredDocument) -> None:
    store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (document.model_dump_json(), document_id),
    )
    store._connection.commit()


def _misbind_document(store: DocumentStore, document_id: str, other: StoredDocument) -> None:
    _write_payload(store, document_id, other)


async def _patch_ingest_external_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    calls = {'validate_dimension': 0, 'ingest_chunk': 0}

    async def validate_dimension(*_args: Any, **_kwargs: Any) -> None:
        calls['validate_dimension'] += 1

    async def ingest_chunk(*_args: Any, **_kwargs: Any):
        calls['ingest_chunk'] += 1
        return None

    monkeypatch.setattr(
        ingestion_work_module,
        'validate_graph_embedding_dimension',
        validate_dimension,
    )
    monkeypatch.setattr(
        ingestion_work_module,
        'ingest_document_chunk',
        ingest_chunk,
    )
    monkeypatch.setattr(ingestion_work_module, 'get_settings', _settings)
    return calls


def _worker(
    *,
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    store: DocumentStore,
) -> BusinessJobWorker:
    return BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='source-snapshot-worker',
    )


@pytest.mark.asyncio
async def test_ingest_job_pins_stable_non_sensitive_source_snapshot(client, job_queue):
    document_id = await _upload_text(client)
    first = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'snapshot-same-key'},
    )
    replay = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'snapshot-same-key'},
    )

    assert first.status_code == replay.status_code == 202, first.text
    assert first.json()['job_id'] == replay.json()['job_id']
    job = job_queue.get(first.json()['job_id'])
    snapshot = job.payload['source_snapshot_sha256']
    assert isinstance(snapshot, str)
    assert len(snapshot) == 64
    assert all(character in '0123456789abcdef' for character in snapshot)
    serialized = json.dumps(job.payload)
    assert SOURCE_TEXT[:40] not in serialized
    assert 'storage_key' not in job.payload
    assert 'ingest_lease_token' not in job.payload
    assert 'test-provider-secret' not in serialized


@pytest.mark.asyncio
async def test_queued_job_rejects_strategy_or_parameter_change_even_with_same_chunk_text(
    client, document_store, job_queue, repository, monkeypatch
):
    document_id = await _upload_text(client)
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    before = document_store.get(document_id)
    assert before is not None

    after = document_store.update(
        before.model_copy(
            update={
                'chunk_min_characters': 100,
                'chunking_strategy_version': 'recursive-sentence-first-v1',
            }
        )
    )
    assert after.chunk_min_characters == 100
    assert after.chunking_strategy_version == 'recursive-sentence-first-v1'
    assert [chunk.text for chunk in after.chunks] == [chunk.text for chunk in before.chunks]

    calls = await _patch_ingest_external_calls(monkeypatch)
    claimed = job_queue.claim_next('snapshot-worker')
    assert claimed is not None and claimed.lease_token is not None
    with pytest.raises(IngestionWorkError) as error:
        await ingest_document_work(
            document_id,
            document_store,
            cast(ZepGraphiti, SimpleNamespace()),
            allow_unresolved_pages=False,
            expected_source_snapshot_sha256=job.payload['source_snapshot_sha256'],
            ingestion_job_id=str(claimed.job_id),
            ingestion_lease_token=claimed.lease_token,
        )
    assert error.value.ingestion_diagnostic.code == INGEST_SOURCE_SNAPSHOT_MISMATCH
    assert 'snapshot' in error.value.ingestion_diagnostic.public_message()
    assert calls == {'validate_dimension': 0, 'ingest_chunk': 0}
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_status == 'not_started'
    assert stored.ingest_job_id is None
    assert stored.ingest_lease_token is None


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['ocr', 'body', 'locator'])
async def test_queued_job_rejects_mutated_source_before_model_or_graph(
    client, document_store, job_queue, repository, monkeypatch, mutation
):
    document_id = await _upload_pdf(
        client, ['Page one original source.', 'Page two original source.']
    )
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    before = document_store.get(document_id)
    assert before is not None
    if mutation == 'ocr':
        updated_page = before.pages[0].model_copy(
            update={
                'text': 'Page one OCR corrected source.',
                'ocr_status': 'completed',
                'image_status': 'completed',
                'enrichment_model_id': 'vision-model-v1',
            }
        )
        updated, persisted = document_store.update_page(
            document_id=document_id,
            expected_page=before.pages[0],
            page=updated_page,
        )
        assert persisted is True and updated.chunks
    elif mutation == 'body':
        changed = before.chunks[0].model_copy(
            update={
                'text': 'Changed body text.',
                'text_sha256': sha256_bytes(b'Changed body text.'),
            }
        )
        document_store.update(before.model_copy(update={'chunks': [changed, *before.chunks[1:]]}))
    else:
        locator = (
            before.chunks[0].source_locators[0].model_copy(update={'page_start': 2, 'page_end': 2})
        )
        changed = before.chunks[0].model_copy(update={'source_locators': (locator,)})
        document_store.update(before.model_copy(update={'chunks': [changed, *before.chunks[1:]]}))

    graph_calls = {'created': 0}
    graph = SimpleNamespace(clients=None, close=AsyncMock())

    def create_graph(_settings: Any, **_kwargs: Any) -> Any:
        graph_calls['created'] += 1
        return graph

    monkeypatch.setattr(worker_module, '_create_graphiti_client', create_graph)
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True

    failed = job_queue.get(job.job_id)
    assert failed.status.value == 'failed'
    assert 'snapshot' in (failed.error or '')
    assert graph_calls == {'created': 0}
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_status == 'not_started'
    assert stored.ingest_job_id is None
    assert stored.ingest_lease_token is None


@pytest.mark.asyncio
async def test_claim_ingestion_revalidates_snapshot_inside_transaction(
    client, document_store, job_queue
):
    document_id = await _upload_text(client)
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    claimed = job_queue.claim_next('snapshot-worker')
    assert claimed is not None and claimed.lease_token is not None
    before = document_store.get(document_id)
    assert before is not None
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    payload_before = _stored_payload(document_store, document_id)

    with pytest.raises(DocumentIngestionPreconditionError) as error:
        document_store.claim_ingestion(
            document_id,
            allow_unresolved_pages=False,
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
            expected_source_snapshot_sha256=job.payload['source_snapshot_sha256'],
        )

    assert error.value.status_code == 409
    assert _stored_payload(document_store, document_id) == payload_before
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_status == 'not_started'
    assert stored.ingest_job_id is None
    assert stored.ingest_lease_token is None


@pytest.mark.asyncio
async def test_claim_ingestion_rejects_corrupted_chunk_body_without_state_change(
    client, document_store, job_queue
):
    document_id = await _upload_text(client)
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    claimed = job_queue.claim_next('snapshot-worker')
    assert claimed is not None and claimed.lease_token is not None
    document = document_store.get(document_id)
    assert document is not None
    corrupted = document.chunks[0].model_copy(
        update={'text': 'Corrupted body text.', 'text_sha256': '0' * 64}
    )
    document_store.update(document.model_copy(update={'chunks': [corrupted, *document.chunks[1:]]}))
    payload_before = _stored_payload(document_store, document_id)

    with pytest.raises(DocumentIngestionPreconditionError) as error:
        document_store.claim_ingestion(
            document_id,
            allow_unresolved_pages=False,
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
        )

    assert error.value.status_code == 409
    assert _stored_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
async def test_worker_legacy_payload_corrupted_chunks_preserves_state_without_processing(
    client, document_store, job_queue, repository, monkeypatch
):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    corrupted = document.chunks[0].model_copy(update={'text_sha256': '0' * 64})
    document_store.update(document.model_copy(update={'chunks': [corrupted, *document.chunks[1:]]}))
    payload_before = _stored_payload(document_store, document_id)
    job = job_queue.enqueue(
        'document_ingest',
        {
            'document_id': document_id,
            'corpus_id': SCOPE.corpus_id,
            'graph_scope': SCOPE.group_id,
            'allow_unresolved_pages': False,
        },
    )
    calls = await _patch_ingest_external_calls(monkeypatch)
    graph = SimpleNamespace(clients=None, close=AsyncMock())
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True

    failed = job_queue.get(job.job_id)
    assert failed.status.value == 'failed'
    assert calls == {'validate_dimension': 0, 'ingest_chunk': 0}
    assert _stored_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
async def test_preflight_race_between_read_and_claim_rejects_without_state_change(
    client, document_store, job_queue, monkeypatch
):
    document_id = await _upload_text(client)
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    claimed = job_queue.claim_next('snapshot-worker')
    assert claimed is not None and claimed.lease_token is not None
    stale = document_store.get(document_id)
    assert stale is not None
    original_get = document_store.get
    first_read = True

    def return_stale_once(requested_id: str):
        nonlocal first_read
        if first_read:
            first_read = False
            return stale
        return original_get(requested_id)

    calls = await _patch_ingest_external_calls(monkeypatch)
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    payload_before = _stored_payload(document_store, document_id)

    monkeypatch.setattr(document_store, 'get', return_stale_once)
    with pytest.raises(IngestionWorkError) as error:
        await ingest_document_work(
            document_id,
            document_store,
            cast(ZepGraphiti, SimpleNamespace()),
            allow_unresolved_pages=False,
            expected_source_snapshot_sha256=job.payload['source_snapshot_sha256'],
            ingestion_job_id=str(claimed.job_id),
            ingestion_lease_token=claimed.lease_token,
        )

    assert error.value.ingestion_diagnostic.code == INGEST_DOCUMENT_NOT_READY
    claim_error = error.value.__cause__
    assert isinstance(claim_error, DocumentIngestionPreconditionError)
    assert claim_error.status_code == 409
    assert calls == {'validate_dimension': 1, 'ingest_chunk': 0}
    assert _stored_payload(document_store, document_id) == payload_before
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_status == 'not_started'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'corruption',
    [
        'duplicate_chunk_id',
        'chunk_document_id',
        'chunk_corpus_id',
        'chunk_group_id',
        'blank_text',
        'wrong_digest',
        'source_block_document_id',
        'invalid_page_locator',
        'invalid_block_locator',
    ],
)
async def test_ingest_rejects_corrupted_chunks_and_source_attribution_before_queue(
    client, document_store, job_queue, corruption
):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    first, second = document.chunks[0], document.chunks[1]
    if corruption == 'duplicate_chunk_id':
        chunks = [
            first,
            second.model_copy(update={'chunk_id': first.chunk_id}),
            *document.chunks[2:],
        ]
    elif corruption == 'chunk_document_id':
        chunks = [first.model_copy(update={'document_id': 'other-document'}), *document.chunks[1:]]
    elif corruption == 'chunk_corpus_id':
        chunks = [first.model_copy(update={'corpus_id': 'other-corpus'}), *document.chunks[1:]]
    elif corruption == 'chunk_group_id':
        chunks = [first.model_copy(update={'group_id': 'other-graph'}), *document.chunks[1:]]
    elif corruption == 'blank_text':
        chunks = [
            first.model_copy(update={'text': ' \n\t ', 'text_sha256': sha256_bytes(b' \n\t ')}),
            *document.chunks[1:],
        ]
    elif corruption == 'wrong_digest':
        chunks = [first.model_copy(update={'text_sha256': '0' * 64}), *document.chunks[1:]]
    elif corruption == 'source_block_document_id':
        blocks = list(document.source_blocks)
        blocks[0] = blocks[0].model_copy(update={'document_id': 'other-document'})
        document_store.update(document.model_copy(update={'source_blocks': blocks}))
        payload_before = _stored_payload(document_store, document_id)
        response = await client.post(f'/api/v1/documents/{document_id}/ingest')
        assert response.status_code == 409, response.text
        assert job_queue.list_jobs(job_type='document_ingest') == []
        assert _stored_payload(document_store, document_id) == payload_before
        return
    elif corruption == 'invalid_page_locator':
        locator = first.source_locators[0].model_copy(update={'page_start': 999, 'page_end': 999})
        chunks = [first.model_copy(update={'source_locators': (locator,)}), *document.chunks[1:]]
    else:
        locator = first.source_locators[0].model_copy(update={'block_start': 999, 'block_end': 999})
        chunks = [first.model_copy(update={'source_locators': (locator,)}), *document.chunks[1:]]
    document_store.update(document.model_copy(update={'chunks': chunks}))
    payload_before = _stored_payload(document_store, document_id)

    response = await client.post(f'/api/v1/documents/{document_id}/ingest')

    assert response.status_code == 409, response.text
    assert SOURCE_TEXT[:40] not in response.text
    assert job_queue.list_jobs(job_type='document_ingest') == []
    assert _stored_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
@pytest.mark.parametrize('value', ['', '0' * 63, '0' * 64, None, 123])
async def test_explicit_empty_or_malformed_snapshot_is_not_treated_as_legacy(
    client, document_store, job_queue, repository, monkeypatch, value
):
    document_id = await _upload_text(client)
    job = job_queue.enqueue(
        'document_ingest',
        {
            'document_id': document_id,
            'corpus_id': SCOPE.corpus_id,
            'graph_scope': SCOPE.group_id,
            'allow_unresolved_pages': False,
            'source_snapshot_sha256': value,
        },
    )
    calls = await _patch_ingest_external_calls(monkeypatch)
    graph_calls = {'created': 0}

    def create_graph(_settings: Any, **_kwargs: Any) -> Any:
        graph_calls['created'] += 1
        return SimpleNamespace(clients=None, close=AsyncMock())

    monkeypatch.setattr(worker_module, '_create_graphiti_client', create_graph)
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True

    failed = job_queue.get(job.job_id)
    assert failed.status.value == 'failed'
    assert 'snapshot' in (failed.error or '')
    assert graph_calls == {'created': 0}
    assert calls == {'validate_dimension': 0, 'ingest_chunk': 0}
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_status == 'not_started'


@pytest.mark.asyncio
async def test_legacy_payload_without_snapshot_and_historical_page_locator_still_ingest(
    client, document_store, job_queue, monkeypatch
):
    document_id = await _upload_pdf(client, ['Legacy page one source.', 'Legacy page two source.'])
    document = document_store.get(document_id)
    assert document is not None
    legacy_chunks = [chunk.model_copy(update={'source_locators': ()}) for chunk in document.chunks]
    legacy = document.model_copy(update={'source_blocks': [], 'chunks': legacy_chunks})
    document_store.update(legacy)
    calls = await _patch_ingest_external_calls(monkeypatch)
    result = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
    )
    assert isinstance(result, DocumentIngestionResult)
    assert result.ingest_status == 'completed'
    assert calls['ingest_chunk'] == len(legacy.chunks)


@pytest.mark.asyncio
async def test_same_content_and_completed_replay_keep_working(
    client, document_store, job_queue, monkeypatch
):
    document_id = await _upload_text(client)
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    calls = await _patch_ingest_external_calls(monkeypatch)
    first = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
        expected_source_snapshot_sha256=job.payload['source_snapshot_sha256'],
    )
    assert isinstance(first, DocumentIngestionResult)
    assert first.ingest_status == 'completed'
    ingested = calls['ingest_chunk']

    replay = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
        expected_source_snapshot_sha256=job.payload['source_snapshot_sha256'],
    )
    legacy_replay = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
    )
    assert isinstance(replay, DocumentIngestionResult)
    assert replay.chunks_ingested == 0
    assert replay.chunks_skipped == replay.chunk_count
    assert isinstance(legacy_replay, DocumentIngestionResult)
    assert legacy_replay.chunks_ingested == 0
    assert calls['ingest_chunk'] == ingested

    same_content = await client.post(f'/api/v1/documents/{document_id}/ingest')
    assert same_content.status_code == 202, same_content.text
    same_job = job_queue.get(same_content.json()['job_id'])
    assert same_job.payload['source_snapshot_sha256'] == job.payload['source_snapshot_sha256']


@pytest.mark.asyncio
async def test_worker_ingest_rejects_misbound_document_id_without_substituting_other_id(
    client, document_store, job_queue, repository, monkeypatch
):
    requested_id = await _upload_text(client)
    other_id = await _upload_text(client, content='Other restricted source text. ' * 20)
    other = document_store.get(other_id)
    assert other is not None
    _misbind_document(document_store, requested_id, other)
    payload_before = _stored_payload(document_store, requested_id)
    job = job_queue.enqueue(
        'document_ingest',
        {
            'document_id': requested_id,
            'corpus_id': SCOPE.corpus_id,
            'graph_scope': SCOPE.group_id,
            'allow_unresolved_pages': False,
        },
    )
    graph_calls = {'created': 0}

    def create_graph(_settings: Any, **_kwargs: Any) -> Any:
        graph_calls['created'] += 1
        return SimpleNamespace(clients=None, close=AsyncMock())

    monkeypatch.setattr(worker_module, '_create_graphiti_client', create_graph)
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True
    failed = job_queue.get(job.job_id)
    assert failed.status.value == 'failed'
    assert 'Other restricted source text' not in (failed.error or '')
    assert graph_calls == {'created': 0}
    assert _stored_payload(document_store, requested_id) == payload_before


@pytest.mark.asyncio
async def test_worker_page_enrichment_rejects_misbound_document_id_without_substitution(
    client, document_store, job_queue, repository, monkeypatch
):
    requested_id = await _upload_pdf(client, ['Requested page source.'])
    other_id = await _upload_pdf(client, ['Other restricted page source.'])
    other = document_store.get(other_id)
    assert other is not None
    _misbind_document(document_store, requested_id, other)
    payload_before = _stored_payload(document_store, requested_id)
    job = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': requested_id,
            'corpus_id': SCOPE.corpus_id,
            'graph_scope': SCOPE.group_id,
            'page_numbers': [1],
            'model_id': 'test-model',
        },
    )
    work_calls = []

    async def enrich_work(document_id: str, *_args: Any, **_kwargs: Any):
        work_calls.append(document_id)
        return {}

    monkeypatch.setattr(worker_module, 'enrich_document_pages_work', enrich_work)
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True
    failed = job_queue.get(job.job_id)
    assert failed.status.value == 'failed'
    assert work_calls == []
    assert 'Other restricted page source' not in (failed.error or '')
    assert _stored_payload(document_store, requested_id) == payload_before


@pytest.mark.asyncio
async def test_worker_passes_requested_document_id_to_work_and_preserves_guards(
    client, document_store, job_queue, repository, monkeypatch
):
    document_id = await _upload_pdf(client, ['Requested page source.'])
    job = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': SCOPE.corpus_id,
            'graph_scope': SCOPE.group_id,
            'page_numbers': [1],
            'model_id': 'test-model',
            'base_url': 'https://llm.example/v1',
        },
    )
    received = {}

    async def enrich_work(document_id_arg: str, page_numbers, store, **kwargs):
        received['document_id'] = document_id_arg
        received['page_numbers'] = page_numbers
        received['job_id'] = kwargs['job_id']
        received['lease_token'] = kwargs['lease_token']
        return {
            'processed_pages': [1],
            'skipped_pages': [],
            'failed_pages': [],
            'count_scope': 'current_attempt',
        }

    monkeypatch.setattr(worker_module, 'enrich_document_pages_work', enrich_work)
    worker = _worker(queue=job_queue, repository=repository, store=document_store)
    assert await worker.run_once() is True
    completed = job_queue.get(job.job_id)
    assert completed.status.value == 'succeeded'
    assert received['document_id'] == document_id
    assert received['page_numbers'] == [1]
    assert received['job_id'] == str(job.job_id)
    assert received['lease_token'] is not None


@pytest.mark.asyncio
async def test_document_detail_and_chunk_profile_responses_omit_internal_fields(
    client, document_store
):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    internal = document.model_copy(
        update={
            'storage_key': 'internal/secret-storage-key.txt',
            'ingest_lease_token': 'internal-secret-lease-token',
        }
    )
    document_store.update(internal)

    detail = await client.get(f'/api/v1/documents/{document_id}')
    assert detail.status_code == 200, detail.text
    detail_json = detail.json()
    assert 'storage_key' not in detail_json
    assert 'ingest_lease_token' not in detail_json
    assert detail_json['document_id'] == document_id
    assert detail_json['corpus_id'] == SCOPE.corpus_id
    assert detail_json['group_id'] == SCOPE.group_id
    assert detail_json['file_sha256'] == document.file_sha256
    assert detail_json['pages'] == []
    assert detail_json['source_blocks']
    assert detail_json['chunks']
    assert detail_json['integrity_report']['structure_complete'] is True
    assert detail_json['ingest_job_id'] is None
    assert 'internal-secret-lease-token' not in detail.text
    assert 'internal/secret-storage-key.txt' not in detail.text

    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text
    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    adopted_json = adopted.json()
    assert 'storage_key' not in adopted_json
    assert 'ingest_lease_token' not in adopted_json
    assert adopted_json['document_id'] == document_id
    assert adopted_json['chunk_min_characters'] == 100
    assert adopted_json['source_blocks']
    assert adopted_json['chunks']
    assert 'internal-secret-lease-token' not in adopted.text
    assert 'internal/secret-storage-key.txt' not in adopted.text

    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.storage_key == 'internal/secret-storage-key.txt'
    assert stored.ingest_lease_token == 'internal-secret-lease-token'
    stored_json = json.loads(_stored_payload(document_store, document_id))
    assert stored_json['storage_key'] == 'internal/secret-storage-key.txt'
    assert stored_json['ingest_lease_token'] == 'internal-secret-lease-token'
    response_dto = DocumentResponse.from_stored(stored)
    assert 'storage_key' not in response_dto.model_dump()
    assert 'ingest_lease_token' not in response_dto.model_dump()
    assert response_dto.chunks[0] is stored.chunks[0]
    assert response_dto.source_blocks[0] is stored.source_blocks[0]

    schema = app.openapi()['components']['schemas']['DocumentResponse']
    assert 'storage_key' not in schema['properties']
    assert 'ingest_lease_token' not in schema['properties']
    assert 'chunks' in schema['properties']
    assert 'pages' in schema['properties']
    assert 'ingest_job_id' in schema['properties']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'corruption',
    [
        'page_document_id',
        'duplicate_chunk_id',
        'chunk_document_id',
        'wrong_digest',
        'source_block_document_id',
    ],
)
async def test_document_detail_rejects_near_normal_corrupted_storage_after_permission(
    client, document_store, corruption
):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    if corruption == 'page_document_id':
        page = PageContent(document_id='other-document', page_number=1, text='Page source.')
        corrupted = document.model_copy(update={'pages': [page]})
    elif corruption == 'duplicate_chunk_id':
        first, second = document.chunks[0], document.chunks[1]
        corrupted = document.model_copy(
            update={
                'chunks': [
                    first,
                    second.model_copy(update={'chunk_id': first.chunk_id}),
                    *document.chunks[2:],
                ]
            }
        )
    elif corruption == 'chunk_document_id':
        corrupted = document.model_copy(
            update={
                'chunks': [
                    document.chunks[0].model_copy(update={'document_id': 'other-document'}),
                    *document.chunks[1:],
                ]
            }
        )
    elif corruption == 'wrong_digest':
        corrupted = document.model_copy(
            update={
                'chunks': [
                    document.chunks[0].model_copy(update={'text_sha256': '0' * 64}),
                    *document.chunks[1:],
                ]
            }
        )
    else:
        blocks = list(document.source_blocks)
        blocks[0] = blocks[0].model_copy(update={'document_id': 'other-document'})
        corrupted = document.model_copy(update={'source_blocks': blocks})
    _write_payload(document_store, document_id, corrupted)
    payload_before = _stored_payload(document_store, document_id)

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-scope-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'other-corpus'},
        graph_scopes={SCOPE.group_id},
    )
    denied = await client.get(f'/api/v1/documents/{document_id}')
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    response = await client.get(f'/api/v1/documents/{document_id}')

    assert denied.status_code == 403
    assert response.status_code == 409, response.text
    assert SOURCE_TEXT[:40] not in response.text
    assert _stored_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
async def test_chunk_profile_adoption_validates_page_ownership_and_rebuilds_corrupt_chunks(
    client, document_store
):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text
    corrupt_chunks = [
        document.chunks[0].model_copy(update={'text_sha256': '0' * 64}),
        *document.chunks[1:],
    ]
    document_store.update(document.model_copy(update={'chunks': corrupt_chunks}))
    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    rebuilt = document_store.get(document_id)
    assert rebuilt is not None
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in rebuilt.chunks)

    preview_page = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 120,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview_page.status_code == 200, preview_page.text
    misbound = rebuilt.model_copy(
        update={
            'pages': [
                PageContent(document_id='other-document', page_number=1, text='Misbound page.')
            ]
        }
    )
    _write_payload(document_store, document_id, misbound)
    payload_before = _stored_payload(document_store, document_id)
    rejected = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 120,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview_page.json()['source_blocks_sha256'],
            'preview_sha256': preview_page.json()['preview_sha256'],
        },
    )
    assert rejected.status_code == 409, rejected.text
    assert 'Misbound page.' not in rejected.text
    assert _stored_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
async def test_lookup_still_validates_only_requested_chunks(client, document_store):
    document_id = await _upload_text(client)
    document = document_store.get(document_id)
    assert document is not None
    assert len(document.chunks) > 1
    valid_chunk = document.chunks[0]
    corrupted_other = document.chunks[1].model_copy(update={'text_sha256': '0' * 64})
    document_store.update(
        document.model_copy(update={'chunks': [valid_chunk, corrupted_other, *document.chunks[2:]]})
    )

    lookup = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': [valid_chunk.chunk_id]},
    )
    detail = await client.get(f'/api/v1/documents/{document_id}')

    assert lookup.status_code == 200, lookup.text
    assert lookup.json()[0]['chunk_id'] == valid_chunk.chunk_id
    assert detail.status_code == 409, detail.text
