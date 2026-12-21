from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator
from fastapi import HTTPException

from graph_service.business import worker as worker_module
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.jobs import Job, JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)
SECRET = 'terminal-recovery-secret'


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key=SECRET,
        business_worker_concurrency=1,
    )


def _document(
    document_id: str = 'document-1',
    *,
    corpus_id: str = 'books',
    graph_scope: str = 'books-graph',
    text: str = 'A source-backed statement.',
) -> StoredDocument:
    return StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=graph_scope,
        storage_key=f'documents/{document_id}.txt',
        file_name=f'{document_id}.txt',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        parser_version='parser-v1',
        page_count=1,
        pages=[PageContent(document_id=document_id, page_number=1, text=text)],
        chunks=[
            DocumentChunk(
                chunk_id=f'{corpus_id}:{document_id}:0',
                document_id=document_id,
                corpus_id=corpus_id,
                group_id=graph_scope,
                text=text,
                page_start=1,
                page_end=1,
                source_locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
                sequence=0,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                parser_version='parser-v1',
            )
        ],
    )


def _ingest_payload(
    document_id: str = 'document-1',
    *,
    corpus_id: str = 'books',
    graph_scope: str = 'books-graph',
) -> dict[str, object]:
    return {
        'document_id': document_id,
        'corpus_id': corpus_id,
        'graph_scope': graph_scope,
        'allow_unresolved_pages': False,
    }


@contextmanager
def _open_business_db(
    tmp_path: Path,
) -> Iterator[tuple[DocumentStore, SQLiteJobQueue, BusinessRepository, BusinessJobWorker]]:
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='terminal-recovery-worker',
    )
    try:
        yield store, queue, repository, worker
    finally:
        store.close()
        repository.close()
        queue.close()


def _claim_document_for_job(
    store: DocumentStore,
    queue: SQLiteJobQueue,
    document_id: str = 'document-1',
    *,
    payload: dict[str, object] | None = None,
    max_attempts: int = 1,
    lease_seconds: float = 60,
    now: datetime = START,
) -> tuple[Job, Job]:
    enqueued = queue.enqueue(
        'document_ingest',
        payload if payload is not None else _ingest_payload(document_id),
        max_attempts=max_attempts,
        now=now,
    )
    claimed = queue.claim_next('ingest-worker', lease_seconds=lease_seconds, now=now)
    assert claimed is not None
    assert claimed.job_id == enqueued.job_id
    assert claimed.lease_token is not None
    document = store.claim_ingestion(
        document_id,
        allow_unresolved_pages=False,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
    )
    assert document is not None
    assert document.ingest_status == 'processing'
    return enqueued, claimed


def _stored_payload(store: DocumentStore, document_id: str = 'document-1') -> str:
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?',
        (document_id,),
    ).fetchone()
    assert row is not None
    return cast(str, row['payload'])


def test_final_lease_expiry_releases_owned_document_and_allows_retry(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued, _ = _claim_document_for_job(store, queue, lease_seconds=5)

        assert queue.claim_next('reconciler', now=START + timedelta(seconds=6)) is None
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.error == 'worker lease expired after the final attempt'
        assert failed.lease_token is None
        assert failed.domain_reconciled is False

        worker._reconcile_terminal_jobs()

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'worker lease expired after the final attempt'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert stored.pages == original.pages
        assert stored.source_blocks == original.source_blocks
        assert stored.chunks == original.chunks
        assert queue.get(enqueued.job_id).domain_reconciled is True

        retry = queue.enqueue(
            'document_ingest',
            _ingest_payload(),
            now=START + timedelta(seconds=7),
        )
        retry_claim = queue.claim_next(
            'retry-worker',
            lease_seconds=60,
            now=START + timedelta(seconds=7),
        )
        assert retry_claim is not None
        assert retry_claim.job_id == retry.job_id
        assert retry_claim.lease_token is not None
        reclaimed = store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(retry_claim.job_id),
            lease_token=retry_claim.lease_token,
        )
        assert reclaimed is not None
        assert reclaimed.ingest_status == 'processing'
        assert reclaimed.ingest_job_id == str(retry.job_id)
        assert reclaimed.ingest_error is None


def test_failed_owner_reconciliation_redacts_credentials_and_is_idempotent(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued, claimed = _claim_document_for_job(store, queue)
        assert claimed.lease_token is not None
        failed = queue.fail(
            enqueued.job_id,
            claimed.lease_token,
            f'provider failed with {SECRET}',
            retryable=False,
            now=START + timedelta(seconds=1),
        )
        assert failed.status is JobStatus.FAILED

        worker._reconcile_terminal_jobs()

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'provider failed with [redacted]'
        assert SECRET not in stored.ingest_error
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert stored.chunks == original.chunks
        assert queue.get(enqueued.job_id).domain_reconciled is True

        worker._sync_failed_job(failed.model_copy(update={'error': 'different failure'}))
        stored_after_replay = store.get(original.document_id)
        assert stored_after_replay is not None
        assert stored_after_replay.ingest_status == 'failed'
        assert stored_after_replay.ingest_error == 'provider failed with [redacted]'


@pytest.mark.asyncio
async def test_reconcile_preserves_actual_graph_failure_reason(tmp_path, monkeypatch):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued = queue.enqueue(
            'document_ingest',
            _ingest_payload(),
            max_attempts=1,
        )
        graph = SimpleNamespace(clients=None, close=AsyncMock())
        monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _settings: graph)

        async def fail_after_claim(document_id, repository, *args, **kwargs):
            claimed = repository.claim_ingestion(
                document_id,
                allow_unresolved_pages=False,
                job_id=kwargs['ingestion_job_id'],
                lease_token=kwargs['ingestion_lease_token'],
            )
            assert claimed is not None
            repository.set_ingest_status(
                document_id,
                'failed',
                'Graphiti ingestion failed for pages 1-1',
                expected_job_id=kwargs['ingestion_job_id'],
                expected_lease_token=kwargs['ingestion_lease_token'],
            )
            raise HTTPException(
                status_code=502,
                detail='Graphiti ingestion failed for pages 1-1',
            )

        monkeypatch.setattr(worker_module, 'ingest_document_work', fail_after_claim)

        assert await worker.run_once() is True

        failed_job = queue.get(enqueued.job_id)
        assert failed_job.status is JobStatus.FAILED
        assert failed_job.domain_reconciled is True
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Graphiti ingestion failed for pages 1-1'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert stored.chunks == original.chunks


@pytest.mark.parametrize(
    ('status', 'error'),
    [
        ('not_started', None),
        ('failed', 'existing failure reason'),
        ('completed', None),
    ],
)
def test_reconcile_preserves_not_started_failed_and_completed_documents(tmp_path, status, error):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        if status != 'not_started':
            store.set_ingest_status(original.document_id, status, error)
        enqueued = queue.enqueue(
            'document_ingest',
            _ingest_payload(),
            max_attempts=1,
            now=START,
        )
        claimed = queue.claim_next('ingest-worker', now=START)
        assert claimed is not None
        assert claimed.job_id == enqueued.job_id
        assert claimed.lease_token is not None
        failed = queue.fail(
            enqueued.job_id,
            claimed.lease_token,
            'terminal lease failure',
            retryable=False,
            now=START + timedelta(seconds=1),
        )
        payload_before = _stored_payload(store, original.document_id)

        worker._sync_failed_job(failed)

        assert _stored_payload(store, original.document_id) == payload_before


def test_reconcile_ignores_another_job_owner(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        first_job, first_claim = _claim_document_for_job(store, queue)
        second_job = queue.enqueue(
            'document_ingest',
            _ingest_payload(),
            max_attempts=1,
            now=START + timedelta(seconds=1),
        )
        second_claim = queue.claim_next('other-worker', now=START + timedelta(seconds=2))
        assert second_claim is not None
        assert second_claim.job_id == second_job.job_id
        assert second_claim.lease_token is not None
        failed_other = queue.fail(
            second_job.job_id,
            second_claim.lease_token,
            'other job failed',
            retryable=False,
            now=START + timedelta(seconds=3),
        )

        worker._sync_failed_job(failed_other)

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(first_job.job_id)
        assert stored.ingest_lease_token == first_claim.lease_token
        assert stored.ingest_error is None


def test_reconcile_ignores_running_reclaimed_job_until_final_failure(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued, first_claim = _claim_document_for_job(
            store,
            queue,
            max_attempts=2,
            lease_seconds=5,
        )
        replacement = queue.claim_next(
            'replacement-worker',
            lease_seconds=5,
            now=START + timedelta(seconds=6),
        )
        assert replacement is not None
        assert replacement.job_id == enqueued.job_id
        assert replacement.lease_token is not None
        assert replacement.lease_token != first_claim.lease_token
        assert replacement.status is JobStatus.RUNNING
        reclaimed = store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(replacement.job_id),
            lease_token=replacement.lease_token,
        )
        assert reclaimed is not None
        payload_before = _stored_payload(store, original.document_id)

        worker._sync_failed_job(
            replacement.model_copy(update={'status': JobStatus.FAILED, 'error': 'stale failure'})
        )

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(enqueued.job_id)
        assert stored.ingest_lease_token == replacement.lease_token
        assert _stored_payload(store, original.document_id) == payload_before

        assert queue.claim_next('final-expiry', now=START + timedelta(seconds=12)) is None
        worker._reconcile_terminal_jobs()
        recovered = store.get(original.document_id)
        assert recovered is not None
        assert recovered.ingest_status == 'failed'
        assert recovered.ingest_job_id is None
        assert recovered.ingest_lease_token is None
        assert recovered.ingest_error == 'worker lease expired after the final attempt'
        assert recovered.chunks == original.chunks


@pytest.mark.parametrize(
    ('graph_scope', 'corpus_id'),
    [
        ('other-graph', 'books'),
        ('books-graph', 'other-corpus'),
    ],
)
def test_reconcile_ignores_payload_scope_mismatch(tmp_path, graph_scope, corpus_id):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued, claimed = _claim_document_for_job(
            store,
            queue,
            payload=_ingest_payload(graph_scope=graph_scope, corpus_id=corpus_id),
        )
        assert claimed.lease_token is not None
        failed = queue.fail(
            enqueued.job_id,
            claimed.lease_token,
            'scope mismatch failure',
            retryable=False,
            now=START + timedelta(seconds=1),
        )
        payload_before = _stored_payload(store, original.document_id)

        worker._sync_failed_job(failed)

        assert _stored_payload(store, original.document_id) == payload_before
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(enqueued.job_id)


def test_reconcile_ignores_misbound_document_payload(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued, claimed = _claim_document_for_job(store, queue)
        misbound = original.model_copy(
            update={
                'document_id': 'other-document',
                'ingest_status': 'processing',
                'ingest_job_id': str(enqueued.job_id),
                'ingest_lease_token': claimed.lease_token,
            }
        )
        store._connection.execute(
            'UPDATE business_documents SET payload = ? WHERE document_id = ?',
            (misbound.model_dump_json(), original.document_id),
        )
        store._connection.commit()
        assert claimed.lease_token is not None
        failed = queue.fail(
            enqueued.job_id,
            claimed.lease_token,
            'misbound failure',
            retryable=False,
            now=START + timedelta(seconds=1),
        )
        payload_before = _stored_payload(store, original.document_id)

        worker._sync_failed_job(failed)

        assert _stored_payload(store, original.document_id) == payload_before


def test_reconcile_rereads_job_type_instead_of_trusting_worker_job(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        enqueued = queue.enqueue(
            'page_enrichment',
            {
                **_ingest_payload(),
                'page_numbers': [1],
                'model_id': 'test-model',
            },
            max_attempts=1,
            now=START,
        )
        claimed = queue.claim_next('enrichment-worker', now=START)
        assert claimed is not None
        assert claimed.job_id == enqueued.job_id
        assert claimed.lease_token is not None
        document = store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
        )
        assert document is not None
        failed = queue.fail(
            enqueued.job_id,
            claimed.lease_token,
            'other type failure',
            retryable=False,
            now=START + timedelta(seconds=1),
        )
        payload_before = _stored_payload(store, original.document_id)

        worker._sync_failed_job(failed.model_copy(update={'job_type': 'document_ingest'}))

        assert _stored_payload(store, original.document_id) == payload_before
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'


def test_restart_reconciles_failed_document_ingest_job_and_releases_document(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, _):
        original = _document()
        store.save(original)
        enqueued, _ = _claim_document_for_job(store, queue, lease_seconds=5)
        assert queue.claim_next('crash-reconciler', now=START + timedelta(seconds=6)) is None
        assert queue.get(enqueued.job_id).status is JobStatus.FAILED
        processing = store.get(original.document_id)
        assert processing is not None
        assert processing.ingest_status == 'processing'
        job_id = enqueued.job_id

    with _open_business_db(tmp_path) as (store, queue, _, worker):
        worker._reconcile_terminal_jobs()

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'worker lease expired after the final attempt'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert stored.chunks == original.chunks
        assert queue.get(job_id).domain_reconciled is True


def test_unreconciled_old_failed_job_does_not_release_document_owned_by_new_retry(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        first_job, _ = _claim_document_for_job(store, queue, lease_seconds=5)
        assert queue.claim_next('reconciler', now=START + timedelta(seconds=6)) is None
        first_failed = queue.get(first_job.job_id)
        assert first_failed.status is JobStatus.FAILED
        worker._sync_failed_job(first_failed)
        assert queue.get(first_job.job_id).domain_reconciled is False

        retry_job = queue.enqueue(
            'document_ingest',
            _ingest_payload(),
            now=START + timedelta(seconds=7),
        )
        retry_claim = queue.claim_next(
            'retry-worker',
            now=START + timedelta(seconds=7),
        )
        assert retry_claim is not None
        assert retry_claim.job_id == retry_job.job_id
        assert retry_claim.lease_token is not None
        retrying_document = store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(retry_claim.job_id),
            lease_token=retry_claim.lease_token,
        )
        assert retrying_document is not None
        assert retrying_document.ingest_status == 'processing'
        payload_before = _stored_payload(store, original.document_id)

        worker._reconcile_terminal_jobs()

        assert _stored_payload(store, original.document_id) == payload_before
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(retry_job.job_id)
        assert stored.ingest_lease_token == retry_claim.lease_token
        assert stored.ingest_error is None
        assert queue.get(first_job.job_id).domain_reconciled is True


@pytest.mark.asyncio
async def test_snapshot_rejection_does_not_modify_document_or_bypass_reconciliation(
    tmp_path, monkeypatch
):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        payload_before = _stored_payload(store, original.document_id)
        enqueued = queue.enqueue(
            'document_ingest',
            {
                **_ingest_payload(),
                'source_snapshot_sha256': '0' * 64,
            },
            max_attempts=1,
        )
        graph_calls = {'created': 0}

        def create_graph(_settings):
            graph_calls['created'] += 1
            return SimpleNamespace(clients=None, close=AsyncMock())

        monkeypatch.setattr(worker_module, '_create_graphiti_client', create_graph)

        assert await worker.run_once() is True

        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert 'snapshot' in (failed.error or '')
        assert failed.domain_reconciled is True
        assert graph_calls == {'created': 0}
        assert _stored_payload(store, original.document_id) == payload_before
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'not_started'
        assert stored.ingest_error is None
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
