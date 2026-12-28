from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator

from graph_service.business import jobs as jobs_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.document_integrity import validate_document_source
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.jobs import Job, JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import cancel_job
from graph_service.business.public_errors import JOB_PUBLIC_UNVERIFIED_ERROR
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)
PRINCIPAL = BusinessPrincipal(subject='cancel-admin', roles={BusinessRole.SYSTEM_ADMIN})


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='cancel-secret',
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
    document: StoredDocument,
    *,
    include_snapshot: bool = True,
    graph_scope: str | None = None,
    corpus_id: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        'document_id': document.document_id,
        'corpus_id': document.corpus_id if corpus_id is None else corpus_id,
        'graph_scope': document.group_id if graph_scope is None else graph_scope,
        'allow_unresolved_pages': False,
    }
    if include_snapshot:
        payload['source_snapshot_sha256'] = validate_document_source(
            document,
            requested_document_id=document.document_id,
        )
    return payload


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
        worker_id='cancellation-worker',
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
    payload: dict[str, object],
    max_attempts: int = 1,
    lease_seconds: float = 60,
    now: datetime = START,
) -> tuple[Job, Job]:
    enqueued = queue.enqueue(
        'document_ingest',
        payload,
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


def _cancel_running_job(queue: SQLiteJobQueue, job_id, lease_token: str) -> Job:
    queue.request_cancel(job_id)
    with pytest.raises(JobCancelledError):
        queue.check_cancelled(job_id, lease_token)
    cancelled = queue.get(job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is False
    return cancelled


def _cancel_active_job_at_boundary(
    queue: SQLiteJobQueue,
    job_id,
    lease_token: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cancelled_at: datetime,
) -> Job:
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: cancelled_at)
    requested = queue.request_cancel(job_id, now=cancelled_at)
    assert requested.status is JobStatus.RUNNING
    assert requested.cancellation_requested is True
    with pytest.raises(JobCancelledError):
        queue.check_cancelled(job_id, lease_token)
    cancelled = queue.get(job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is False
    return cancelled


def test_restart_reconciliation_releases_processing_document_after_same_job_lease_switch(
    tmp_path, monkeypatch
):
    with _open_business_db(tmp_path) as (store, queue, _, _):
        original = _document()
        store.save(original)
        payload = _ingest_payload(original)
        enqueued = queue.enqueue(
            'document_ingest',
            payload,
            max_attempts=2,
            now=START,
        )
        first = queue.claim_next('first-worker', lease_seconds=5, now=START)
        assert first is not None
        assert first.job_id == enqueued.job_id
        assert first.lease_token is not None
        claimed = store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(enqueued.job_id),
            lease_token=first.lease_token,
        )
        assert claimed is not None
        assert claimed.ingest_lease_token == first.lease_token
        replacement = queue.claim_next(
            'replacement-worker',
            lease_seconds=60,
            now=START + timedelta(seconds=6),
        )
        assert replacement is not None
        assert replacement.job_id == enqueued.job_id
        assert replacement.lease_token is not None
        assert replacement.lease_token != first.lease_token
        assert replacement.status is JobStatus.RUNNING
        unclaimed_processing = store.get(original.document_id)
        assert unclaimed_processing is not None
        assert unclaimed_processing.ingest_lease_token == first.lease_token
        job_id = enqueued.job_id

        _cancel_active_job_at_boundary(
            queue,
            job_id,
            replacement.lease_token,
            monkeypatch,
            cancelled_at=START + timedelta(seconds=7),
        )

    with _open_business_db(tmp_path) as (store, queue, _, worker):
        worker._reconcile_terminal_jobs()

        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Ingestion cancelled by user'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        reconciled = queue.get(job_id)
        assert reconciled.status is JobStatus.CANCELLED
        assert reconciled.domain_reconciled is True


@pytest.mark.asyncio
async def test_api_cancel_releases_processing_document_after_same_job_lease_switch(
    tmp_path, monkeypatch
):
    with _open_business_db(tmp_path) as (store, queue, repository, _):
        original = _document()
        store.save(original)
        payload = _ingest_payload(original)
        enqueued = queue.enqueue(
            'document_ingest',
            payload,
            max_attempts=2,
            now=START,
        )
        first = queue.claim_next('first-worker', lease_seconds=5, now=START)
        assert first is not None and first.lease_token is not None
        store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(enqueued.job_id),
            lease_token=first.lease_token,
        )
        replacement = queue.claim_next(
            'replacement-worker',
            lease_seconds=60,
            now=START + timedelta(seconds=6),
        )
        assert replacement is not None and replacement.lease_token is not None
        assert replacement.job_id == enqueued.job_id
        _cancel_active_job_at_boundary(
            queue,
            enqueued.job_id,
            replacement.lease_token,
            monkeypatch,
            cancelled_at=START + timedelta(seconds=7),
        )

        response = await cancel_job(
            enqueued.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )

        assert response.status == 'cancelled'
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Ingestion cancelled by user'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert queue.get(enqueued.job_id).domain_reconciled is True


@pytest.mark.asyncio
async def test_repeated_cancel_of_cancelled_job_preserves_later_failed_reason(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, repository, worker):
        original = _document()
        store.save(original)
        payload = _ingest_payload(original)
        old_job = queue.enqueue('document_ingest', payload, now=START)
        first_cancel = await cancel_job(
            old_job.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )
        assert first_cancel.status == 'cancelled'
        cancelled_document = store.get(original.document_id)
        assert cancelled_document is not None
        assert cancelled_document.ingest_status == 'failed'
        assert cancelled_document.ingest_error == 'Ingestion cancelled by user'

        later_job, later_claim = _claim_document_for_job(
            store,
            queue,
            original.document_id,
            payload=payload,
            now=START + timedelta(seconds=1),
        )
        assert later_job.job_id != old_job.job_id
        assert later_claim.lease_token is not None
        failed = queue.fail(
            later_job.job_id,
            later_claim.lease_token,
            'later job failed',
            retryable=False,
            now=START + timedelta(seconds=2),
        )
        worker._sync_failed_job(failed)
        failed_document = store.get(original.document_id)
        assert failed_document is not None
        assert failed_document.ingest_status == 'failed'
        assert failed_document.ingest_error == JOB_PUBLIC_UNVERIFIED_ERROR
        assert failed_document.ingest_job_id is None
        assert failed_document.ingest_lease_token is None

        repeated = await cancel_job(
            old_job.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )

        assert repeated.status == 'cancelled'
        after = store.get(original.document_id)
        assert after is not None
        assert after.ingest_status == 'failed'
        assert after.ingest_error == JOB_PUBLIC_UNVERIFIED_ERROR
        assert after.ingest_job_id is None
        assert after.ingest_lease_token is None


@pytest.mark.asyncio
async def test_old_cancel_preserves_source_changed_unclaimed_document_after_queueing(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, repository, worker):
        original = _document()
        store.save(original)
        old_payload = _ingest_payload(original)
        old_job = queue.enqueue('document_ingest', old_payload, now=START)
        old_cancelled = queue.request_cancel(old_job.job_id, now=START)
        assert old_cancelled.status is JobStatus.CANCELLED
        assert old_cancelled.domain_reconciled is False
        new_job = queue.enqueue(
            'document_ingest',
            old_payload,
            now=START + timedelta(seconds=1),
        )
        assert new_job.status is JobStatus.QUEUED
        current = store.get(original.document_id)
        assert current is not None
        store.update(current.model_copy(update={'chunk_min_characters': 32}))
        changed = store.get(original.document_id)
        assert changed is not None
        assert changed.ingest_status == 'not_started'
        assert changed.ingest_job_id is None
        assert changed.ingest_lease_token is None

        worker._record_cancellation(old_cancelled)

        after_worker = store.get(original.document_id)
        assert after_worker is not None
        assert after_worker.ingest_status == 'not_started'
        assert after_worker.ingest_error is None
        assert after_worker.ingest_job_id is None
        assert after_worker.ingest_lease_token is None

        repeated = await cancel_job(
            old_job.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )

        assert repeated.status == 'cancelled'
        after_api = store.get(original.document_id)
        assert after_api is not None
        assert after_api.ingest_status == 'not_started'
        assert after_api.ingest_error is None
        assert after_api.ingest_job_id is None
        assert after_api.ingest_lease_token is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('initial_status', 'initial_error'),
    [
        ('not_started', None),
        ('failed', 'earlier failure'),
    ],
)
async def test_initial_queued_cancel_marks_source_matching_unclaimed_document_failed(
    tmp_path, initial_status, initial_error
):
    with _open_business_db(tmp_path) as (store, queue, repository, _):
        original = _document()
        store.save(original)
        if initial_status != 'not_started':
            store.set_ingest_status(original.document_id, initial_status, initial_error)
        job = queue.enqueue('document_ingest', _ingest_payload(original), now=START)

        cancelled = await cancel_job(
            job.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )

        assert cancelled.status == 'cancelled'
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Ingestion cancelled by user'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert queue.get(job.job_id).domain_reconciled is True


@pytest.mark.asyncio
async def test_initial_queued_cancel_supports_legacy_payload_without_snapshot(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, repository, _):
        original = _document()
        store.save(original)
        job = queue.enqueue(
            'document_ingest',
            _ingest_payload(original, include_snapshot=False),
            now=START,
        )

        cancelled = await cancel_job(
            job.job_id,
            queue,
            PRINCIPAL,
            repository,
            store,
        )

        assert cancelled.status == 'cancelled'
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Ingestion cancelled by user'


@pytest.mark.parametrize(
    ('mutation', 'expected_status', 'expected_error'),
    [
        ('other_scope', 'processing', None),
        ('other_job', 'processing', None),
        ('completed', 'completed', None),
        ('failed', 'failed', 'existing failure'),
    ],
)
def test_cancelled_reconciliation_preserves_unowned_completed_failed_and_scoped_documents(
    tmp_path, mutation, expected_status, expected_error
):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        payload = _ingest_payload(
            original,
            graph_scope='other-graph' if mutation == 'other_scope' else None,
            corpus_id='other-corpus' if mutation == 'other_scope' else None,
        )
        enqueued = queue.enqueue('document_ingest', payload, max_attempts=1, now=START)
        claimed = queue.claim_next('cancel-worker', lease_seconds=60, now=START)
        assert claimed is not None and claimed.lease_token is not None
        expected_owner_job_id: str | None = None
        expected_owner_token: str | None = None
        if mutation == 'other_job':
            other_job = queue.enqueue(
                'document_ingest',
                payload,
                max_attempts=1,
                now=START + timedelta(seconds=1),
            )
            other_claim = queue.claim_next(
                'other-cancel-worker',
                lease_seconds=60,
                now=START + timedelta(seconds=1),
            )
            assert other_claim is not None
            assert other_claim.job_id == other_job.job_id
            assert other_claim.lease_token is not None
            document = store.claim_ingestion(
                original.document_id,
                allow_unresolved_pages=False,
                job_id=str(other_claim.job_id),
                lease_token=other_claim.lease_token,
            )
            assert document is not None
            expected_owner_job_id = str(other_claim.job_id)
            expected_owner_token = other_claim.lease_token
        elif mutation == 'completed':
            document = store.claim_ingestion(
                original.document_id,
                allow_unresolved_pages=False,
                job_id=str(enqueued.job_id),
                lease_token=claimed.lease_token,
            )
            assert document is not None
            store.set_ingest_status(original.document_id, 'completed')
        elif mutation == 'failed':
            store.set_ingest_status(original.document_id, 'failed', 'existing failure')
        else:
            document = store.claim_ingestion(
                original.document_id,
                allow_unresolved_pages=False,
                job_id=str(enqueued.job_id),
                lease_token=claimed.lease_token,
            )
            assert document is not None
        cancelled = _cancel_running_job(queue, enqueued.job_id, claimed.lease_token)

        worker._record_cancellation(cancelled)

        stored = store.get(original.document_id)
        assert stored is not None
        if mutation == 'other_job':
            assert expected_owner_job_id is not None
            assert expected_owner_token is not None
            assert stored.ingest_status == expected_status
            assert stored.ingest_job_id == expected_owner_job_id
            assert stored.ingest_lease_token == expected_owner_token
        else:
            assert stored.ingest_status == expected_status
            assert stored.ingest_error == expected_error
            if expected_status != 'processing':
                assert stored.ingest_job_id is None
                assert stored.ingest_lease_token is None


def test_cancelled_reconciliation_rereads_persistent_job_type_and_status(tmp_path):
    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = _document()
        store.save(original)
        payload = _ingest_payload(original)
        wrong_type_job = queue.enqueue(
            'page_enrichment',
            {**payload, 'page_numbers': [1], 'model_id': 'test-model'},
            now=START,
        )
        wrong_type_claim = queue.claim_next('wrong-type-worker', now=START)
        assert wrong_type_claim is not None and wrong_type_claim.lease_token is not None
        assert wrong_type_claim.job_id == wrong_type_job.job_id
        store.claim_ingestion(
            original.document_id,
            allow_unresolved_pages=False,
            job_id=str(wrong_type_claim.job_id),
            lease_token=wrong_type_claim.lease_token,
        )
        cancelled_wrong_type = _cancel_running_job(
            queue,
            wrong_type_claim.job_id,
            wrong_type_claim.lease_token,
        )
        worker._record_cancellation(
            cancelled_wrong_type.model_copy(update={'job_type': 'document_ingest'})
        )
        stored = store.get(original.document_id)
        assert stored is not None
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(wrong_type_claim.job_id)

    with _open_business_db(tmp_path) as (store, queue, _, worker):
        original = store.get('document-1')
        assert original is not None
        if original.ingest_status == 'processing':
            store.set_ingest_status('document-1', 'not_started')
        payload = _ingest_payload(original)
        running_job = queue.enqueue('document_ingest', payload, max_attempts=1, now=START)
        running_claim = queue.claim_next('running-worker', lease_seconds=60, now=START)
        assert running_claim is not None and running_claim.lease_token is not None
        assert running_claim.job_id == running_job.job_id
        claimed = store.claim_ingestion(
            'document-1',
            allow_unresolved_pages=False,
            job_id=str(running_claim.job_id),
            lease_token=running_claim.lease_token,
        )
        assert claimed is not None
        worker._record_cancellation(
            running_claim.model_copy(
                update={
                    'status': JobStatus.CANCELLED,
                    'cancellation_requested': True,
                }
            )
        )
        stored = cast(StoredDocument, store.get('document-1'))
        assert stored.ingest_status == 'processing'
        assert stored.ingest_job_id == str(running_claim.job_id)
        assert stored.ingest_lease_token == running_claim.lease_token
