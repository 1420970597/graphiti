from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from graph_service.business import jobs as jobs_module
from graph_service.business import worker as worker_module
from graph_service.business.document_store import DocumentStore
from graph_service.business.jobs import Job, JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)


def _worker(queue: SQLiteJobQueue) -> BusinessJobWorker:
    database_path = Path(queue.database_path)
    return BusinessJobWorker(
        queue=queue,
        business_repository=BusinessRepository(queue.database_path),
        document_store=DocumentStore(queue.database_path, str(database_path.parent / 'documents')),
        settings=SimpleNamespace(business_worker_concurrency=1),
        worker_id='test-worker',
    )


def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    current = [START]
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: current[0])
    return current


def _rate_limit_error(retry_after: str) -> httpx.HTTPStatusError:
    request = httpx.Request('POST', 'https://llm.example/v1/chat/completions')
    response = httpx.Response(429, headers={'Retry-After': retry_after}, request=request)
    return httpx.HTTPStatusError('rate limited', request=request, response=response)


@pytest.mark.parametrize('stage', [None, 'ingesting'])
@pytest.mark.asyncio
async def test_cancellation_immediately_before_complete_wins_terminal_arbitration(
    tmp_path, monkeypatch, stage
):
    database = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database)
    cancellation_queue = SQLiteJobQueue(database)
    _freeze_clock(monkeypatch)
    enqueued = queue.enqueue('test_job', {})
    worker = _worker(queue)
    dispatch_lease_tokens = []

    async def dispatch_then_cancel(job, _cancelled, _watch):
        assert job.lease_token is not None
        dispatch_lease_tokens.append(job.lease_token)
        if stage is not None:
            queue.update_progress(
                job.job_id,
                job.lease_token,
                stage=stage,
                progress=25,
                now=START,
            )
        cancellation_queue.request_cancel(job.job_id, now=START)
        return {'must_not_be_committed': True}

    monkeypatch.setattr(worker, '_dispatch', dispatch_then_cancel)

    try:
        assert await worker.run_once() is True

        current = queue.get(enqueued.job_id)
        events = queue.list_events(enqueued.job_id)
        assert current.status is JobStatus.CANCELLED
        assert current.stage == stage
        assert current.progress == (25 if stage is not None else 0)
        assert current.result is None
        assert current.cancellation_requested is True
        assert current.lease_token == dispatch_lease_tokens[0]
        assert current.lease_expires_at is not None
        assert current.domain_reconciled is True
        assert 'cancellation_requested' in [event.event_type for event in events]
        assert events[-1].event_type == 'cancelled'
        assert 'succeeded' not in [event.event_type for event in events]
    finally:
        cancellation_queue.close()
        queue.close()


@pytest.mark.asyncio
async def test_worker_honors_bounded_retry_after_then_succeeds(tmp_path, monkeypatch):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    current_time = _freeze_clock(monkeypatch)
    enqueued = queue.enqueue('test_job', {}, max_attempts=3)
    worker = _worker(queue)
    dispatch_errors = [_rate_limit_error('120'), _rate_limit_error('2.5')]

    async def dispatch_with_two_rate_limits(_job, _cancelled, _watch):
        if dispatch_errors:
            raise dispatch_errors.pop(0)
        return {'completed': True}

    monkeypatch.setattr(worker, '_dispatch', dispatch_with_two_rate_limits)

    try:
        assert await worker.run_once() is True
        first_retry = queue.get(enqueued.job_id)
        assert first_retry.status is JobStatus.RETRY_WAIT
        assert first_retry.attempt == 1
        assert first_retry.error == 'external provider returned HTTP 429'
        assert first_retry.updated_at == START
        assert first_retry.available_at == START + timedelta(seconds=60)
        assert queue.claim_next('early-worker') is None

        current_time[0] = first_retry.available_at
        assert await worker.run_once() is True
        second_retry = queue.get(enqueued.job_id)
        assert second_retry.status is JobStatus.RETRY_WAIT
        assert second_retry.attempt == 2
        assert second_retry.error == 'external provider returned HTTP 429'
        assert second_retry.updated_at == START + timedelta(seconds=60)
        assert second_retry.available_at == START + timedelta(seconds=62.5)
        assert queue.claim_next('early-worker') is None

        current_time[0] = second_retry.available_at
        assert await worker.run_once() is True
        completed = queue.get(enqueued.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.attempt == 3
        assert completed.error is None
        assert completed.result == {'completed': True}
        assert completed.domain_reconciled is True
        events = queue.list_events(enqueued.job_id)
        assert [event.event_type for event in events].count('retry_scheduled') == 2
        assert events[-1].event_type == 'succeeded'
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_stops_rate_limit_retries_at_max_attempts(tmp_path, monkeypatch):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    current_time = _freeze_clock(monkeypatch)
    enqueued = queue.enqueue('test_job', {}, max_attempts=2)
    worker = _worker(queue)
    dispatch_attempts = 0

    async def always_rate_limited(_job, _cancelled, _watch):
        nonlocal dispatch_attempts
        dispatch_attempts += 1
        raise _rate_limit_error('120')

    monkeypatch.setattr(worker, '_dispatch', always_rate_limited)

    try:
        assert await worker.run_once() is True
        first_retry = queue.get(enqueued.job_id)
        assert first_retry.status is JobStatus.RETRY_WAIT
        assert first_retry.attempt == 1
        assert first_retry.available_at == START + timedelta(seconds=60)

        current_time[0] = first_retry.available_at
        assert await worker.run_once() is True
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 2
        assert failed.error == 'external provider returned HTTP 429'
        assert failed.domain_reconciled is True
        assert dispatch_attempts == 2
        assert queue.claim_next('over-limit-worker') is None
        events = queue.list_events(enqueued.job_id)
        assert [event.event_type for event in events].count('retry_scheduled') == 1
        assert events[-1].event_type == 'failed'
    finally:
        queue.close()


@pytest.mark.parametrize(
    ('header', 'expected_delay'),
    [
        ('0', 0.0),
        ('120', 60.0),
        ('invalid', 5.0),
        ('-1', 5.0),
        ('NaN', 5.0),
    ],
)
def test_retry_delay_uses_valid_retry_after_and_bounded_fallback(header, expected_delay):
    assert (
        worker_module._retry_delay_seconds(_rate_limit_error(header), 1, now=START)
        == expected_delay
    )


def test_retry_delay_supports_http_date_retry_after():
    retry_at = START + timedelta(seconds=30)
    header = format_datetime(retry_at, usegmt=True)

    assert worker_module._retry_delay_seconds(_rate_limit_error(header), 1, now=START) == 30.0
    assert (
        worker_module._retry_delay_seconds(
            _rate_limit_error(format_datetime(START - timedelta(seconds=1), usegmt=True)),
            1,
            now=START,
        )
        == 0.0
    )


def _generation_payload(task_id, question_count=1):
    return {
        'task_id': str(task_id),
        'request': {'question_count': question_count},
        'graph_scope': 'books-graph',
    }


def test_active_resource_replays_identical_request_and_rejects_changed_payload(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    task_id = uuid4()
    resource_key = f'dataset-generation:{task_id}'
    payload = _generation_payload(task_id)
    changed_payload = _generation_payload(task_id, question_count=2)

    try:
        first = queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key='client-request-1',
            resource_key=resource_key,
            now=START,
        )
        assert first.resource_key == resource_key

        for idempotency_key in (None, 'client-request-2'):
            replay = queue.enqueue(
                'dataset_generation',
                payload,
                idempotency_key=idempotency_key,
                resource_key=resource_key,
                now=START + timedelta(seconds=1),
            )
            assert replay.job_id == first.job_id
        assert len(queue.list_jobs()) == 1

        with pytest.raises(jobs_module.ActiveResourceConflictError) as caught:
            queue.enqueue(
                'dataset_generation',
                changed_payload,
                idempotency_key='client-request-3',
                resource_key=resource_key,
                now=START + timedelta(seconds=1),
            )
        assert caught.value.job_id == first.job_id
        assert len(queue.list_jobs()) == 1

        claimed = queue.claim_next('worker-1', now=START)
        assert claimed is not None
        assert claimed.lease_token is not None
        waiting = queue.fail(
            first.job_id,
            claimed.lease_token,
            'temporary failure',
            retryable=True,
            retry_delay_seconds=0,
            now=START,
        )
        assert waiting.status is JobStatus.RETRY_WAIT
        replay_during_retry = queue.enqueue(
            'dataset_generation',
            payload,
            resource_key=resource_key,
            now=START + timedelta(seconds=1),
        )
        assert replay_during_retry.job_id == first.job_id

        reclaimed = queue.claim_next('worker-2', now=START + timedelta(seconds=1))
        assert reclaimed is not None
        assert reclaimed.job_id == first.job_id
        assert reclaimed.attempt == 2
        assert reclaimed.lease_token is not None
        completed = queue.complete(
            first.job_id,
            reclaimed.lease_token,
            result={'sample_ids': ['sample-1']},
            now=START + timedelta(seconds=2),
        )
        assert completed.status is JobStatus.SUCCEEDED

        second = queue.enqueue(
            'dataset_generation',
            changed_payload,
            idempotency_key='client-request-4',
            resource_key=resource_key,
            now=START + timedelta(seconds=3),
        )
        assert second.job_id != first.job_id
        assert second.status is JobStatus.QUEUED
        terminal_idempotent_replay = queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key='client-request-1',
            resource_key=resource_key,
            now=START + timedelta(seconds=4),
        )
        assert terminal_idempotent_replay.job_id == first.job_id
        with pytest.raises(jobs_module.IdempotencyConflictError):
            queue.enqueue(
                'dataset_generation',
                changed_payload,
                idempotency_key='client-request-1',
                resource_key=resource_key,
                now=START + timedelta(seconds=4),
            )
    finally:
        queue.close()


def test_legacy_generation_job_is_backfilled_with_resource_key(tmp_path):
    database = str(tmp_path / 'jobs.db')
    task_id = uuid4()
    resource_key = f'dataset-generation:{task_id}'
    payload = _generation_payload(task_id)
    legacy_queue = SQLiteJobQueue(database)
    legacy = legacy_queue.enqueue('dataset_generation', payload, now=START)
    legacy_queue.close()

    queue = SQLiteJobQueue(database)
    try:
        restored = queue.get(legacy.job_id)
        assert restored.resource_key == resource_key
        replay = queue.enqueue(
            'dataset_generation',
            payload,
            resource_key=resource_key,
            now=START + timedelta(seconds=1),
        )
        assert replay.job_id == legacy.job_id
        with pytest.raises(jobs_module.ActiveResourceConflictError):
            queue.enqueue(
                'dataset_generation',
                _generation_payload(task_id, question_count=2),
                resource_key=resource_key,
                now=START + timedelta(seconds=1),
            )
    finally:
        queue.close()


def test_two_workers_share_one_generation_job_and_persist_one_result(tmp_path, monkeypatch):
    database = str(tmp_path / 'jobs.db')
    _freeze_clock(monkeypatch)
    setup_queue = SQLiteJobQueue(database)
    setup_queue.close()
    first_queue = SQLiteJobQueue(database)
    second_queue = SQLiteJobQueue(database)
    task_id = uuid4()
    resource_key = f'dataset-generation:{task_id}'
    payload = _generation_payload(task_id)
    enqueue_barrier = Barrier(2)

    def submit(queue: SQLiteJobQueue, idempotency_key: str):
        enqueue_barrier.wait(timeout=5)
        return queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key=idempotency_key,
            resource_key=resource_key,
            now=START,
        )

    first_worker = _worker(first_queue)
    second_worker = _worker(second_queue)
    generation_started = Event()
    finish_generation = Event()
    persisted_results = []

    async def dispatch_with_barrier(
        job: Job, cancelled: Event, watch: object
    ) -> dict[str, list[str]]:
        generation_started.set()
        assert finish_generation.wait(timeout=5), 'generation barrier timed out'
        persisted_results.append((str(job.job_id), 'sample-1'))
        return {'sample_ids': ['sample-1']}

    first_worker._dispatch = dispatch_with_barrier
    second_worker._dispatch = dispatch_with_barrier

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            submissions = [
                executor.submit(submit, first_queue, 'client-request-a'),
                executor.submit(submit, second_queue, 'client-request-b'),
            ]
            submitted_jobs = [submission.result(timeout=10) for submission in submissions]

        assert submitted_jobs[0].job_id == submitted_jobs[1].job_id
        assert len(first_queue.list_jobs()) == 1

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_run = executor.submit(asyncio.run, first_worker.run_once())
            assert generation_started.wait(timeout=5), 'the first worker never started generation'
            second_run = executor.submit(asyncio.run, second_worker.run_once())
            assert second_run.result(timeout=10) is False
            finish_generation.set()
            assert first_run.result(timeout=10) is True

        completed = first_queue.get(submitted_jobs[0].job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == {'sample_ids': ['sample-1']}
        assert persisted_results == [(str(submitted_jobs[0].job_id), 'sample-1')]
        events = first_queue.list_events(submitted_jobs[0].job_id)
        assert [event.event_type for event in events].count('enqueued') == 1
        assert [event.event_type for event in events].count('claimed') == 1
        assert [event.event_type for event in events].count('succeeded') == 1
    finally:
        finish_generation.set()
        first_queue.close()
        second_queue.close()
