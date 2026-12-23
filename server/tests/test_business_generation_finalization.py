from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from test_business_generation_recovery import (
    _expire_lease,
    _generation_result,
    _initialize_database,
    _sample,
    _worker_settings,
)

from graph_service.business import generation as generation_module
from graph_service.business import worker as worker_module
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import DatasetSampleRepository
from graph_service.business.jobs import JobCancelledError, JobStatus, LeaseLostError, SQLiteJobQueue
from graph_service.business.models import TaskStatus
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


def _forbid_external_services(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_graphiti(_settings: Any, **_kwargs: Any) -> Any:
        raise AssertionError('generation recovery must not create a graph client')

    def fail_generator(**_kwargs: Any) -> Any:
        raise AssertionError('generation recovery must not create a model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', fail_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', fail_generator)


def _recovery_worker(
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    document_store: DocumentStore,
    *,
    worker_id: str = 'recovery-worker',
) -> BusinessJobWorker:
    return BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=document_store,
        settings=_worker_settings(),
        worker_id=worker_id,
    )


def _persisted_final_job(
    tmp_path,
    *,
    max_attempts: int = 1,
    coverage_goals: list[str] | None = None,
    question_count: int | None = None,
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path,
        coverage_goals=coverage_goals,
        question_count=question_count,
        max_attempts=max_attempts,
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    goals = coverage_goals or ['goal-a']
    samples = [
        _sample(task, snapshot, f'sample-{index}') for index in range(question_count or len(goals))
    ]
    original = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=original,
    )
    return queue, repository, snapshot, task, request, claimed, samples, original


def _write_raw_result(queue: SQLiteJobQueue, job_id, raw_result: str) -> None:
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (raw_result, str(job_id)),
        )
        queue._connection.commit()


def test_create_many_marks_review_stage_and_blocks_late_cancellation(tmp_path):
    (
        queue,
        repository,
        _snapshot,
        _task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(tmp_path)
    try:
        running = queue.get(claimed.job_id)
        assert running.status is JobStatus.RUNNING
        assert running.stage == 'review'
        assert running.result == original

        requested = queue.request_cancel(claimed.job_id)
        assert requested.status is JobStatus.RUNNING
        assert requested.cancellation_requested is False
        assert requested.result == original
        events = queue.list_events(claimed.job_id)
        assert 'cancellation_requested' not in [event.event_type for event in events]
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_final_attempt_recovery_uses_committed_result_without_external_calls(
    tmp_path, monkeypatch, document_store
):
    (
        queue,
        repository,
        _snapshot,
        task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(
        tmp_path,
        coverage_goals=['goal-a', 'goal-b'],
        question_count=2,
    )
    database = queue.database_path
    queue.close()
    repository.close()
    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        _expire_lease(reopened_queue, claimed.job_id)
        _forbid_external_services(monkeypatch)
        worker = _recovery_worker(reopened_queue, reopened_repository, document_store)

        assert await worker.run_once() is True

        completed = reopened_queue.get(claimed.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.attempt == 1
        assert completed.stage == 'review'
        assert completed.result == original
        assert completed.result is not None
        assert completed.result['coverage'] == original['coverage']
        assert completed.result['uncovered_goals'] == ['goal-b']
        assert completed.result['stop_reason'] == 'coverage_goals_unresolved'
        assert completed.result['coverage_note'] == 'Original generation coverage report.'
        assert completed.result['retrieved_evidence_count'] == 3
        assert completed.error is None
        assert completed.domain_reconciled is True
        recovered_task = reopened_repository.get_task(task.task_id)
        assert recovered_task is not None
        assert recovered_task.status is TaskStatus.REVIEW
        assert recovered_task.progress == 90
        restored = DatasetSampleRepository(reopened_repository).list(task_id=str(task.task_id))
        assert sorted(sample.sample_id for sample in restored) == ['sample-0', 'sample-1']
        events = reopened_queue.list_events(claimed.job_id)
        event_types = [event.event_type for event in events]
        assert event_types.count('lease_reclaimed') == 1
        assert event_types[-1] == 'succeeded'
        assert {'failed', 'cancelled', 'retry_scheduled'}.isdisjoint(event_types)
        reclaimed_event = next(event for event in events if event.event_type == 'lease_reclaimed')
        assert reclaimed_event.attempt == 1
        assert reclaimed_event.stage == 'review'

        assert reopened_queue.claim_next('duplicate-worker') is None
        assert await worker.run_once() is False
    finally:
        reopened_queue.close()
        reopened_repository.close()


@pytest.mark.asyncio
async def test_late_cancellation_after_persistence_does_not_discard_final_result(
    tmp_path, monkeypatch, document_store
):
    (
        queue,
        repository,
        _snapshot,
        task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(tmp_path)
    requested = queue.request_cancel(claimed.job_id)
    assert requested.status is JobStatus.RUNNING
    assert requested.cancellation_requested is False
    database = queue.database_path
    queue.close()
    repository.close()
    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        _expire_lease(reopened_queue, claimed.job_id)
        _forbid_external_services(monkeypatch)
        worker = _recovery_worker(reopened_queue, reopened_repository, document_store)

        assert await worker.run_once() is True

        completed = reopened_queue.get(claimed.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == original
        assert completed.cancellation_requested is False
        recovered_task = reopened_repository.get_task(task.task_id)
        assert recovered_task is not None
        assert recovered_task.status is TaskStatus.REVIEW
        event_types = [event.event_type for event in reopened_queue.list_events(claimed.job_id)]
        assert 'cancelled' not in event_types
        assert 'cancellation_requested' not in event_types
        assert event_types[-1] == 'succeeded'
    finally:
        reopened_queue.close()
        reopened_repository.close()


def test_final_attempt_recovery_rotates_lease_once_without_incrementing_attempt(tmp_path):
    (
        queue,
        repository,
        _snapshot,
        _task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(tmp_path)
    try:
        _expire_lease(queue, claimed.job_id)
        first = queue.claim_next('recovery-worker-a', lease_seconds=60)
        assert first is not None
        assert first.job_id == claimed.job_id
        assert first.status is JobStatus.RUNNING
        assert first.attempt == 1
        assert first.stage == 'review'
        assert first.result == original
        assert first.lease_token != claimed.lease_token

        assert queue.claim_next('recovery-worker-b', lease_seconds=60) is None

        _expire_lease(queue, claimed.job_id)
        second = queue.claim_next('recovery-worker-b', lease_seconds=60)
        assert second is not None
        assert second.job_id == claimed.job_id
        assert second.attempt == 1
        assert second.lease_token != first.lease_token
        assert second.lease_token != claimed.lease_token

        second_token = second.lease_token
        assert second_token is not None
        completed = queue.complete(second.job_id, second_token, result=original)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.attempt == 1
        assert completed.result == original
        assert queue.claim_next('duplicate-worker', lease_seconds=60) is None
        event_types = [event.event_type for event in queue.list_events(claimed.job_id)]
        assert event_types.count('lease_reclaimed') == 2
        assert event_types[-1] == 'succeeded'
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_cancellation_before_persistence_rejects_final_attempt_samples(
    tmp_path, monkeypatch, document_store
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=1
    )
    claimed = queue.claim_next('worker-a', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    queue.request_cancel(claimed.job_id)
    sample = _sample(task, snapshot, 'sample-a')
    result = _generation_result(task, [sample], coverage_goals=request.coverage_goals)
    sample_repository = DatasetSampleRepository(repository)

    with pytest.raises(JobCancelledError, match='cancellation'):
        sample_repository.create_many(
            [sample],
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
            result=result,
        )

    assert sample_repository.list(task_id=str(task.task_id)) == []
    assert queue.get(claimed.job_id).result is None
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is False
        cancelled = queue.get(claimed.job_id)
        assert cancelled.status is JobStatus.CANCELLED
        assert cancelled.attempt == 1
        assert cancelled.result is None
        assert await worker.run_once() is False
        reconciled = queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        cancelled_task = repository.get_task(task.task_id)
        assert cancelled_task is not None
        assert cancelled_task.status is TaskStatus.CANCELLED
        assert sample_repository.list(task_id=str(task.task_id)) == []
        event_types = [event.event_type for event in queue.list_events(claimed.job_id)]
        assert 'lease_reclaimed' not in event_types
        assert 'succeeded' not in event_types
        assert event_types[-1] == 'cancelled'
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('with_legacy_samples', [False, True])
async def test_final_attempt_expiry_without_archived_result_preserves_failure_semantics(
    tmp_path, monkeypatch, with_legacy_samples, document_store
):
    queue, repository, snapshot, task, _request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=1
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    if with_legacy_samples:
        DatasetSampleRepository(repository).create_many([_sample(task, snapshot, 'legacy-sample')])
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is False
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == 'worker lease expired after the final attempt'
        assert failed.result is None
        assert 'lease_reclaimed' not in [
            event.event_type for event in queue.list_events(claimed.job_id)
        ]
        assert await worker.run_once() is False
        reconciled = queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('corruption', 'error_match'),
    [
        ('task_id', 'task id does not match'),
        ('sample_ids', 'sample ids do not match'),
        ('missing_samples', 'sample ids do not match'),
    ],
)
async def test_final_attempt_expiry_rejects_unmatched_result_or_missing_samples_before_recovery(
    tmp_path, monkeypatch, corruption, error_match, document_store
):
    (
        queue,
        repository,
        _snapshot,
        task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(tmp_path)
    if corruption == 'missing_samples':
        with queue._lock:
            queue._connection.execute(
                'DELETE FROM dataset_samples WHERE task_id = ?',
                (str(task.task_id),),
            )
            queue._connection.commit()
    elif corruption != 'none':
        corrupted = dict(original)
        if corruption == 'task_id':
            corrupted['task_id'] = str(uuid4())
        elif corruption == 'sample_ids':
            corrupted['sample_ids'] = ['different-sample']
        _write_raw_result(queue, claimed.job_id, json.dumps(corrupted))
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is False
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error is not None
        assert error_match in failed.error
        event_types = [event.event_type for event in queue.list_events(claimed.job_id)]
        assert event_types[-1] == 'failed'
        assert 'lease_reclaimed' not in event_types
        assert 'succeeded' not in event_types
        assert await worker.run_once() is False
        reconciled = queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('corruption', 'error_match'),
    [
        ('missing_field', 'stored generation result is invalid'),
        ('status', 'status must be review'),
        ('question_count', 'question_count does not match sample_ids'),
    ],
)
async def test_final_attempt_recovery_fast_fails_corrupted_generation_result(
    tmp_path, monkeypatch, corruption, error_match, document_store
):
    (
        queue,
        repository,
        _snapshot,
        task,
        _request,
        claimed,
        _samples,
        original,
    ) = _persisted_final_job(tmp_path)
    corrupted = dict(original)
    if corruption == 'missing_field':
        corrupted.pop('coverage_note')
    elif corruption == 'status':
        corrupted['status'] = TaskStatus.FAILED.value
    elif corruption == 'question_count':
        corrupted['question_count'] = original['question_count'] + 1
    _write_raw_result(queue, claimed.job_id, json.dumps(corrupted))
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is True
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error is not None
        assert error_match in failed.error
        assert failed.domain_reconciled is True
        event_types = [event.event_type for event in queue.list_events(claimed.job_id)]
        assert 'lease_reclaimed' in event_types
        assert event_types[-1] == 'failed'
        assert 'succeeded' not in event_types
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('with_samples', [False, True])
async def test_non_final_expired_malformed_result_fails_without_generation(
    tmp_path, monkeypatch, with_samples, document_store
):
    queue, repository, snapshot, task, request, _job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    sample = _sample(task, snapshot, 'sample-a')
    result = _generation_result(task, [sample], coverage_goals=request.coverage_goals)
    if with_samples:
        DatasetSampleRepository(repository).create_many(
            [sample],
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
            result=result,
        )
    _write_raw_result(queue, claimed.job_id, '{not-json')
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is False
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == 'stored generation result is invalid'
        assert 'lease_reclaimed' not in [
            event.event_type for event in queue.list_events(claimed.job_id)
        ]
        assert await worker.run_once() is False
        reconciled = queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_stored_result_without_samples_without_model_calls(
    tmp_path, monkeypatch, document_store
):
    queue, repository, snapshot, task, request, _job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    sample = _sample(task, snapshot, 'unpersisted-sample')
    original = _generation_result(task, [sample], coverage_goals=request.coverage_goals)
    _write_raw_result(queue, claimed.job_id, json.dumps(original))
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    try:
        assert await worker.run_once() is True
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 2
        assert failed.error is not None
        assert 'without persisted samples' in failed.error
        assert DatasetSampleRepository(repository).list(task_id=str(task.task_id)) == []
        event_types = [event.event_type for event in queue.list_events(claimed.job_id)]
        assert event_types[-1] == 'failed'
        assert 'succeeded' not in event_types
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('raw_result', ['{not-json', '[]', '"not-an-object"'])
async def test_failed_job_with_invalid_raw_result_is_queryable_and_queue_continues(
    tmp_path, monkeypatch, raw_result, document_store
):
    (
        queue,
        repository,
        _snapshot,
        task,
        _request,
        claimed,
        _samples,
        _original,
    ) = _persisted_final_job(tmp_path)
    _write_raw_result(queue, claimed.job_id, raw_result)
    follow_up = queue.enqueue('follow_up', {'value': 7}, max_attempts=1)
    _expire_lease(queue, claimed.job_id)
    _forbid_external_services(monkeypatch)
    worker = _recovery_worker(queue, repository, document_store)
    original_dispatch = worker._dispatch

    async def dispatch(job, cancelled, watch):
        if job.job_type == 'follow_up':
            return {'value': job.payload['value']}
        return await original_dispatch(job, cancelled, watch)

    monkeypatch.setattr(worker, '_dispatch', dispatch)
    try:
        assert await worker.run_once() is True
        failed = queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.result is None
        assert failed.error == 'stored generation result is invalid'
        assert [item.job_id for item in queue.list_unreconciled_terminal_jobs()] == [claimed.job_id]
        assert len(queue.list_jobs()) == 2
        completed_follow_up = queue.get(follow_up.job_id)
        assert completed_follow_up.status is JobStatus.SUCCEEDED
        assert completed_follow_up.result == {'value': 7}

        assert await worker.run_once() is False
        reconciled = queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
        assert queue.list_unreconciled_terminal_jobs() == []
    finally:
        queue.close()
        repository.close()


def test_create_many_takes_clock_after_acquiring_write_lock(tmp_path, monkeypatch):
    queue, repository, snapshot, task, request, _job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=1
    )
    start = datetime(2100, 1, 1, tzinfo=UTC)
    claimed = queue.claim_next('worker-a', lease_seconds=60, now=start)
    assert claimed is not None
    assert claimed.lease_token is not None
    current = [start + timedelta(seconds=30)]
    monkeypatch.setattr(generation_module, 'utc_now', lambda: current[0])
    sample = _sample(task, snapshot, 'sample-a')
    result = _generation_result(task, [sample], coverage_goals=request.coverage_goals)
    sample_repository = DatasetSampleRepository(repository)
    locker = sqlite3.connect(queue.database_path, isolation_level=None)
    locker.execute('BEGIN IMMEDIATE')
    errors: list[BaseException] = []
    started = threading.Event()

    def persist() -> None:
        started.set()
        try:
            sample_repository.create_many(
                [sample],
                job_id=str(claimed.job_id),
                lease_token=claimed.lease_token,
                result=result,
            )
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=persist)
    try:
        thread.start()
        assert started.wait(timeout=5)
        time.sleep(0.3)
        current[0] = start + timedelta(seconds=61)
        locker.execute('ROLLBACK')
    finally:
        locker.close()
    thread.join(timeout=10)
    try:
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], LeaseLostError)
        assert sample_repository.list(task_id=str(task.task_id)) == []
        running = queue.get(claimed.job_id)
        assert running.status is JobStatus.RUNNING
        assert running.result is None
        assert running.stage is None
    finally:
        queue.close()
        repository.close()
