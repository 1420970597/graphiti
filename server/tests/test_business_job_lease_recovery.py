from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator

from graph_service.business import jobs as jobs_module
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.jobs import JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)


def _claim(queue: SQLiteJobQueue, worker_id: str, now: datetime):
    job = queue.claim_next(worker_id, lease_seconds=60, now=now)
    assert job is not None
    assert job.lease_token is not None
    return job


def _save_text_document(store: DocumentStore) -> None:
    text = 'A source-backed statement.'
    store.save(
        StoredDocument(
            document_id='document-1',
            corpus_id='books',
            group_id='books-graph',
            storage_key='documents/document-1.pdf',
            file_name='document-1.pdf',
            file_sha256=hashlib.sha256(b'document-1').hexdigest(),
            parser_version='parser-v1',
            page_count=1,
            pages=[
                PageContent(
                    document_id='document-1',
                    page_number=1,
                    text=text,
                )
            ],
            chunks=[
                DocumentChunk(
                    chunk_id='books:document-1:0',
                    document_id='document-1',
                    corpus_id='books',
                    group_id='books-graph',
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
    )


def test_concurrent_idempotent_submission_returns_one_durable_job(tmp_path):
    database = str(tmp_path / 'jobs.db')
    setup_queue = SQLiteJobQueue(database)
    setup_queue.close()
    first_queue = SQLiteJobQueue(database)
    second_queue = SQLiteJobQueue(database)
    barrier = Barrier(2)
    requests = (
        {'task_id': 'task-1', 'options': {'count': 2}},
        {'options': {'count': 2}, 'task_id': 'task-1'},
    )

    def submit(queue: SQLiteJobQueue, payload: dict):
        barrier.wait()
        return queue.enqueue('dataset_generation', payload, idempotency_key='request-1', now=START)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(submit, queue, payload)
                for queue, payload in zip((first_queue, second_queue), requests, strict=True)
            ]
            jobs = [future.result() for future in futures]
    finally:
        first_queue.close()
        second_queue.close()

    assert len({job.job_id for job in jobs}) == 1
    assert all(job.status is JobStatus.QUEUED for job in jobs)
    reader = SQLiteJobQueue(database)
    try:
        events = reader.list_events(jobs[0].job_id)
        assert [event.event_type for event in events] == ['enqueued']
        assert len(reader.list_jobs()) == 1
    finally:
        reader.close()


@pytest.mark.asyncio
async def test_stale_worker_cannot_claim_cancellation_recovery_for_reclaimed_job(
    tmp_path, monkeypatch
):
    database = str(tmp_path / 'business.db')
    repository = BusinessRepository(database)
    queue = SQLiteJobQueue(database)
    store = DocumentStore(database, str(tmp_path / 'documents'))
    try:
        _save_text_document(store)
        enqueued = queue.enqueue(
            'document_ingest',
            {
                'document_id': 'document-1',
                'corpus_id': 'books',
                'graph_scope': 'books-graph',
            },
            max_attempts=3,
            now=START,
        )
        stale = _claim(queue, 'stale-worker', START)
        store.claim_ingestion(
            'document-1',
            allow_unresolved_pages=False,
            job_id=str(stale.job_id),
            lease_token=stale.lease_token,
        )
        replacement_time = START + timedelta(seconds=61)
        replacement = _claim(queue, 'replacement-worker', replacement_time)
        assert replacement.job_id == stale.job_id
        assert replacement.lease_token != stale.lease_token

        store.claim_ingestion(
            'document-1',
            allow_unresolved_pages=False,
            job_id=str(replacement.job_id),
            lease_token=replacement.lease_token,
        )

        cancellation_time = replacement_time + timedelta(seconds=1)
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: cancellation_time)

        async def finish_with_stale_lease(_job, _cancelled, _watch):
            replacement_lease_token = replacement.lease_token
            assert replacement_lease_token is not None
            stale_lease_token = stale.lease_token
            assert stale_lease_token is not None
            queue.request_cancel(enqueued.job_id, now=cancellation_time)
            with pytest.raises(JobCancelledError):
                queue.check_cancelled(replacement.job_id, replacement_lease_token)
            return queue.complete(
                stale.job_id,
                stale_lease_token,
                result={'worker': 'stale'},
                now=cancellation_time,
            )

        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=store,
            settings=SimpleNamespace(business_worker_concurrency=1),
            worker_id='stale-worker',
        )
        monkeypatch.setattr(worker, '_dispatch', finish_with_stale_lease)
        monkeypatch.setattr(queue, 'claim_next', lambda *_args, **_kwargs: stale)

        assert await worker.run_once() is True

        current = queue.get(enqueued.job_id)
        stored = store.get('document-1')
        assert current.status is JobStatus.CANCELLED
        assert current.attempt == 2
        assert current.result is None
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_error == 'Ingestion cancelled by user'
        assert stored.ingest_job_id is None
        assert stored.ingest_lease_token is None
        assert current.domain_reconciled is True
        assert 'succeeded' not in [event.event_type for event in queue.list_events(enqueued.job_id)]
    finally:
        store.close()
        repository.close()
        queue.close()
