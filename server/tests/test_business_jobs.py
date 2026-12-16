from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest

from graph_service.business.jobs import (
    IdempotencyConflictError,
    Job,
    JobCancelledError,
    JobStatus,
    LeaseLostError,
    SQLiteJobQueue,
)


def _claim(
    queue: SQLiteJobQueue,
    worker_id: str,
    *,
    lease_seconds: float = 60,
    now: datetime | None = None,
) -> Job:
    job = queue.claim_next(worker_id, lease_seconds=lease_seconds, now=now)
    assert job is not None
    return job


def _token(job: Job) -> str:
    assert job.lease_token is not None
    return job.lease_token


def test_job_and_events_persist_after_reopening_database(tmp_path):
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    created = queue.enqueue('document_ingest', {'document_id': 'doc-1'})
    claimed = _claim(queue, 'worker-1')
    queue.update_progress(
        claimed.job_id,
        _token(claimed),
        stage='ingesting',
        progress=40,
        detail={'completed_chunks': 2, 'total_chunks': 5},
    )
    queue.close()

    reopened = SQLiteJobQueue(database_path)
    restored = reopened.get(created.job_id)
    events = reopened.list_events(created.job_id)
    reopened.close()

    assert restored.status is JobStatus.RUNNING
    assert restored.stage == 'ingesting'
    assert restored.progress == 40
    assert [event.event_type for event in events] == ['enqueued', 'claimed', 'progress']
    assert events[-1].detail == {'completed_chunks': 2, 'total_chunks': 5}


def test_list_events_returns_latest_bounded_window_in_ascending_order(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'events.db'))
    job = queue.enqueue('document_ingest', {'document_id': 'doc-1', 'graph_scope': 'books'})
    claimed = _claim(queue, 'worker-1')

    for progress in range(1, 13):
        queue.update_progress(
            claimed.job_id,
            _token(claimed),
            stage='ingesting',
            progress=progress,
            detail={'completed_chunks': progress},
        )

    events = queue.list_events(job.job_id, limit=3)

    assert [
        event.detail['completed_chunks']
        for event in events
        if event.detail is not None
    ] == [10, 11, 12]
    assert [event.event_id for event in events] == sorted(event.event_id for event in events)
    with pytest.raises(ValueError, match='limit must be between 1 and 1000'):
        queue.list_events(job.job_id, limit=0)
    queue.close()


def test_list_jobs_returns_recent_jobs_with_status_and_type_filters(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    queue.enqueue('document_ingest', {'document_id': 'doc-2', 'graph_scope': 'books'})
    queued = queue.enqueue(
        'page_enrichment',
        {'document_id': 'doc-1', 'page_numbers': [1, 2], 'graph_scope': 'books'},
    )
    claimed = _claim(queue, 'worker-a')

    assert [job.job_id for job in queue.list_jobs(statuses={JobStatus.QUEUED})] == [queued.job_id]
    assert queue.list_jobs(statuses={JobStatus.RUNNING}, job_type='document_ingest') == [claimed]
    assert queue.list_jobs(statuses={JobStatus.RUNNING}, job_type='page_enrichment') == []
    assert queue.list_jobs(limit=1) == [claimed]
    assert queue.list_jobs(limit=1, offset=1)[0].job_id == queued.job_id


def test_concurrent_connections_atomically_claim_a_job_once(tmp_path):
    database_path = str(tmp_path / 'jobs.db')
    setup_queue = SQLiteJobQueue(database_path)
    job = setup_queue.enqueue('generation', {'task_id': 'task-1'})
    setup_queue.close()
    queue_a = SQLiteJobQueue(database_path)
    queue_b = SQLiteJobQueue(database_path)
    barrier = Barrier(2)

    def claim(queue: SQLiteJobQueue, worker_id: str):
        barrier.wait()
        return queue.claim_next(worker_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda pair: claim(*pair),
                [(queue_a, 'worker-a'), (queue_b, 'worker-b')],
            )
        )
    queue_a.close()
    queue_b.close()

    claims = [result for result in results if result is not None]
    assert len(claims) == 1
    assert claims[0].job_id == job.job_id


def test_expired_lease_is_reclaimed_and_old_worker_is_fenced(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    enqueued = queue.enqueue('document_ingest', {}, max_attempts=2, now=start)
    first = _claim(queue, 'worker-a', lease_seconds=5, now=start)
    reclaimed = _claim(queue, 'worker-b', lease_seconds=5, now=start + timedelta(seconds=6))

    assert first.job_id == enqueued.job_id
    assert reclaimed.job_id == enqueued.job_id
    assert reclaimed.attempt == 2
    assert reclaimed.lease_token != first.lease_token
    with pytest.raises(LeaseLostError):
        queue.update_progress(
            first.job_id,
            _token(first),
            stage='stale-worker',
            progress=50,
            now=start + timedelta(seconds=6),
        )
    assert queue.claim_next('worker-c', now=start + timedelta(seconds=7)) is None


def test_final_expired_lease_becomes_reconcilable_failure(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    job = queue.enqueue('generation', {}, max_attempts=1, now=start)
    first = queue.claim_next('worker-a', lease_seconds=5, now=start)

    assert first is not None
    assert queue.claim_next('worker-b', now=start + timedelta(seconds=6)) is None

    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == 'worker lease expired after the final attempt'
    assert [item.job_id for item in queue.list_unreconciled_terminal_jobs()] == [job.job_id]
    assert queue.mark_domain_reconciled(job.job_id).domain_reconciled is True
    assert queue.list_unreconciled_terminal_jobs() == []


def test_idempotency_key_reuses_same_request_and_rejects_different_payload(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    first = queue.enqueue(
        'generation', {'task_id': 'task-1', 'options': {'count': 2}}, idempotency_key='key-1'
    )
    replay = queue.enqueue(
        'generation', {'options': {'count': 2}, 'task_id': 'task-1'}, idempotency_key='key-1'
    )

    assert replay.job_id == first.job_id
    with pytest.raises(IdempotencyConflictError):
        queue.enqueue(
            'generation', {'task_id': 'task-2', 'options': {'count': 2}}, idempotency_key='key-1'
        )
    with pytest.raises(IdempotencyConflictError):
        queue.enqueue('scoring', first.payload, idempotency_key='key-1')


def test_cancel_request_is_applied_at_worker_boundary(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    queued = queue.enqueue('generation', {'task_id': 'task-1'})
    assert queue.request_cancel(queued.job_id).status is JobStatus.CANCELLED
    assert queue.claim_next('worker-a') is None

    active = queue.enqueue('generation', {'task_id': 'task-2'})
    claimed = _claim(queue, 'worker-a')
    requested = queue.request_cancel(active.job_id)
    assert requested.status is JobStatus.RUNNING
    assert requested.cancellation_requested is True
    with pytest.raises(JobCancelledError):
        queue.check_cancelled(claimed.job_id, _token(claimed))
    assert queue.get(active.job_id).status is JobStatus.CANCELLED
    assert queue.list_events(active.job_id)[-1].event_type == 'cancelled'


def test_delayed_retry_waits_until_available_and_stops_at_attempt_limit(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2026, 2, 1, tzinfo=UTC)
    queue.enqueue('scoring', {}, max_attempts=2, now=start)
    first = _claim(queue, 'worker-a', now=start)
    waiting = queue.fail(
        first.job_id,
        _token(first),
        'temporary provider error',
        retryable=True,
        retry_delay_seconds=30,
        now=start,
    )
    assert waiting.status is JobStatus.RETRY_WAIT
    assert queue.claim_next('worker-b', now=start + timedelta(seconds=29)) is None

    second = _claim(queue, 'worker-b', now=start + timedelta(seconds=30))
    assert second.attempt == 2
    failed = queue.fail(
        second.job_id,
        _token(second),
        'provider still unavailable',
        retryable=True,
        retry_delay_seconds=1,
        now=start + timedelta(seconds=30),
    )
    assert failed.status is JobStatus.FAILED
    assert failed.error == 'provider still unavailable'
    assert queue.claim_next('worker-c', now=start + timedelta(seconds=60)) is None


def test_permanent_failure_and_success_are_terminal(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    failed_job = queue.enqueue('ingest', {}, max_attempts=4)
    failed_claim = _claim(queue, 'worker-a')
    failed = queue.fail(failed_job.job_id, _token(failed_claim), 'invalid source', retryable=False)
    assert failed.status is JobStatus.FAILED
    assert queue.claim_next('worker-b') is None

    successful_job = queue.enqueue('generation', {})
    successful_claim = _claim(queue, 'worker-a')
    succeeded = queue.complete(
        successful_job.job_id,
        _token(successful_claim),
        result={'sample_ids': ['sample-1']},
    )
    assert succeeded.status is JobStatus.SUCCEEDED
    assert succeeded.progress == 100
    assert queue.get(successful_job.job_id).result == {'sample_ids': ['sample-1']}
    assert queue.request_cancel(successful_job.job_id).status is JobStatus.SUCCEEDED


def test_cancel_racing_with_final_stage_does_not_discard_completed_work(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    job = queue.enqueue('document_ingest', {'document_id': 'doc-1'})
    claimed = _claim(queue, 'worker-a')
    requested = queue.request_cancel(job.job_id)
    assert requested.cancellation_requested is True

    finalizing = queue.update_progress(job.job_id, _token(claimed), stage='completed', progress=100)
    completed = queue.complete(job.job_id, _token(claimed), result={'document_id': 'doc-1'})

    assert finalizing.status is JobStatus.RUNNING
    assert finalizing.cancellation_requested is True
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.cancellation_requested is False


def test_heartbeat_and_cancel_check_preserve_job_in_final_stage(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    job = queue.enqueue('document_ingest', {'document_id': 'doc-1'})
    claimed = _claim(queue, 'worker-a')
    requested = queue.request_cancel(job.job_id)
    assert requested.cancellation_requested is True

    queue.update_progress(job.job_id, _token(claimed), stage='completed', progress=100)
    renewed = queue.renew_lease(job.job_id, _token(claimed))
    queue.check_cancelled(job.job_id, _token(claimed))
    completed = queue.complete(job.job_id, _token(claimed), result={'document_id': 'doc-1'})

    assert renewed.status is JobStatus.RUNNING
    assert renewed.cancellation_requested is True
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.cancellation_requested is False


def test_cancel_request_is_ignored_after_final_stage_started(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    job = queue.enqueue('generation', {'task_id': 'task-1'})
    claimed = _claim(queue, 'worker-a')
    queue.update_progress(job.job_id, _token(claimed), stage='review', progress=95)

    requested = queue.request_cancel(job.job_id)
    completed = queue.complete(job.job_id, _token(claimed), result={'sample_ids': ['sample-1']})

    assert requested.status is JobStatus.RUNNING
    assert requested.cancellation_requested is False
    assert completed.status is JobStatus.SUCCEEDED
