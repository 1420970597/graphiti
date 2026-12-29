from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from threading import Event as ThreadEvent
from types import SimpleNamespace

import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator

from graph_service.business import page_enrichment_work as page_enrichment_work_module
from graph_service.business import worker as worker_module
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)


class FakeSettings:
    openai_api_key = 'test-key'
    openai_base_url = None
    model_name = 'test-model'
    business_worker_concurrency = 2


class FakeGraph:
    async def close(self) -> None:
        return None


def _stored_document(document_id: str = 'document-1') -> StoredDocument:
    text = 'A source-backed statement.'
    return StoredDocument(
        document_id=document_id,
        corpus_id='books',
        group_id='books-graph',
        storage_key=f'documents/{document_id}.pdf',
        file_name=f'{document_id}.pdf',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        parser_version='parser-v1',
        page_count=1,
        pages=[PageContent(document_id=document_id, page_number=1, text=text)],
        chunks=[
            DocumentChunk(
                chunk_id=f'books:{document_id}:0',
                document_id=document_id,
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


@pytest.fixture
def worker_env(tmp_path):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    store = DocumentStore(database, str(tmp_path / 'documents'))
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=FakeSettings(),
        worker_id='timeout-worker',
    )
    try:
        yield queue, repository, store, worker
    finally:
        store.close()
        repository.close()
        queue.close()


def _use_limit(monkeypatch, job_type: str, *, total: float, idle: float) -> None:
    monkeypatch.setitem(
        worker_module.JOB_TIME_LIMITS,
        job_type,
        worker_module.JobTimeLimit(total_seconds=total, idle_seconds=idle),
    )


# ---------------------------------------------------------------------------
# Monotonic progress watch
# ---------------------------------------------------------------------------


def test_progress_watch_resets_idle_deadline_only_on_real_progress():
    clock = [0.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=60.0, idle_seconds=5.0),
        clock=lambda: clock[0],
    )

    clock[0] = 3.0
    assert watch.note_progress('stage-a', 10) is True
    assert watch.expired_reason() is None

    clock[0] = 7.0
    assert watch.note_progress('stage-a', 10) is False
    assert watch.expired_reason() is None

    clock[0] = 7.5
    # A new stage starts a new progress domain even at the same value.
    assert watch.note_progress('stage-b', 10) is True

    clock[0] = 12.5
    assert watch.expired_reason() == 'idle'

    clock[0] = 12.6
    # Expiration is irreversible: neither a new stage nor a higher value can
    # resurrect an attempt whose idle deadline already passed.
    assert watch.note_progress('stage-c', 50) is False
    assert watch.expired_reason() == 'idle'


def test_progress_watch_rejects_stage_round_trip_at_unchanged_progress():
    clock = [0.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=60.0, idle_seconds=5.0),
        clock=lambda: clock[0],
    )

    assert watch.note_progress('parse', 40) is True
    clock[0] = 1.0
    assert watch.note_progress('embed', 40) is True
    clock[0] = 2.0
    # A -> B -> A at an unchanged value is a repeated report, not progress.
    assert watch.note_progress('parse', 40) is False
    clock[0] = 3.0
    assert watch.note_progress('parse', 41) is True


@pytest.mark.asyncio
async def test_progress_watch_late_report_does_not_extend_real_deadline():
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=5.0, idle_seconds=0.05)
    )
    waiting = asyncio.create_task(watch.wait())
    await asyncio.sleep(0.08)
    assert watch.note_progress('late-stage', 100) is False
    assert await asyncio.wait_for(waiting, timeout=1) == 'idle'


def test_progress_watch_reports_total_deadline_before_idle_deadline():
    clock = [0.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=10.0, idle_seconds=2.0),
        clock=lambda: clock[0],
    )

    clock[0] = 2.5
    assert watch.expired_reason() == 'idle'

    clock[0] = 10.0
    assert watch.expired_reason() == 'total'


@pytest.mark.asyncio
async def test_progress_watch_wait_wakes_on_progress_and_expires_without_it():
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=5.0, idle_seconds=0.08)
    )
    waiting = asyncio.create_task(watch.wait())
    for index in range(3):
        await asyncio.sleep(0.03)
        watch.note_progress('working', index)
        assert not waiting.done()
    assert await asyncio.wait_for(waiting, timeout=1) == 'idle'


# ---------------------------------------------------------------------------
# run_once deadline enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hung_job_times_out_with_fixed_diagnostic(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=0.5, idle=0.05)
    job = queue.enqueue('test_job', {}, max_attempts=1)
    release = asyncio.Event()

    async def hanging(_job, _cancelled, _watch):
        await release.wait()

    monkeypatch.setattr(worker, '_dispatch', hanging)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True

    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == worker_module.JOB_TIMEOUT_ERRORS['idle']
    assert 'hanging' not in (failed.error or '')
    release.set()


@pytest.mark.asyncio
async def test_progress_extends_idle_deadline_and_job_succeeds(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=2.0, idle=0.05)
    job = queue.enqueue('test_job', {})

    async def progressing(_job, _cancelled, watch):
        for index in range(8):
            await asyncio.sleep(0.02)
            watch.note_progress('working', index)
        return {'ok': True}

    monkeypatch.setattr(worker, '_dispatch', progressing)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.result == {'ok': True}


@pytest.mark.asyncio
async def test_total_deadline_wins_even_while_progress_continues(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=0.15, idle=0.05)
    job = queue.enqueue('test_job', {}, max_attempts=1)

    async def always_progressing(_job, _cancelled, watch):
        index = 0
        while True:
            await asyncio.sleep(0.02)
            index += 1
            watch.note_progress('working', index)

    monkeypatch.setattr(worker, '_dispatch', always_progressing)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == worker_module.JOB_TIMEOUT_ERRORS['total']


@pytest.mark.asyncio
async def test_user_cancel_proactively_cancels_hung_dispatch(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.03)
    job = queue.enqueue('test_job', {})
    dispatch_cancelled = asyncio.Event()

    async def hanging(_job, _cancelled, _watch):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            dispatch_cancelled.set()
            raise

    async def request_cancel_soon() -> None:
        await asyncio.sleep(0.02)
        queue.request_cancel(job.job_id)

    monkeypatch.setattr(worker, '_dispatch', hanging)
    cancelling = asyncio.create_task(request_cancel_soon())

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    await cancelling

    assert dispatch_cancelled.is_set()
    cancelled = queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is True


@pytest.mark.asyncio
async def test_lease_loss_proactively_cancels_stale_dispatch(worker_env, monkeypatch, tmp_path):
    queue, _, _, worker = worker_env
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.05)
    job = queue.enqueue('test_job', {}, max_attempts=2)
    dispatch_cancelled = asyncio.Event()
    competitor = SQLiteJobQueue(str(tmp_path / 'business.db'))

    async def hanging(_job, _cancelled, _watch):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            dispatch_cancelled.set()
            raise

    async def reclaim_after_expiry() -> None:
        await asyncio.sleep(0.03)
        replacement = competitor.claim_next(
            'replacement-worker',
            lease_seconds=60,
            now=datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=5),
        )
        assert replacement is not None
        assert replacement.job_id == job.job_id

    monkeypatch.setattr(worker, '_dispatch', hanging)
    reclaiming = asyncio.create_task(reclaim_after_expiry())
    try:
        assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
        await reclaiming
    finally:
        competitor.close()

    assert dispatch_cancelled.is_set()
    current = queue.get(job.job_id)
    assert current.status is JobStatus.RUNNING
    assert current.lease_owner == 'replacement-worker'
    assert current.attempt == 2


@pytest.mark.asyncio
async def test_lease_loss_with_absorbed_cancellation_returns_without_waiting_for_watchdog(
    worker_env, monkeypatch, tmp_path
):
    queue, _, _, worker = worker_env
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.05)
    monkeypatch.setattr(worker_module, 'CANCEL_DRAIN_SECONDS', 0.05)
    _use_limit(monkeypatch, 'test_job', total=600.0, idle=600.0)
    job = queue.enqueue('test_job', {}, max_attempts=2)
    competitor = SQLiteJobQueue(str(tmp_path / 'business.db'))
    release = asyncio.Event()

    async def stubborn(_job, _cancelled, _watch):
        while not release.is_set():
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                continue
        return {'released': True}

    async def reclaim_after_expiry() -> None:
        await asyncio.sleep(0.03)
        replacement = competitor.claim_next(
            'replacement-worker',
            lease_seconds=60,
            now=datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=5),
        )
        assert replacement is not None and replacement.job_id == job.job_id

    monkeypatch.setattr(worker, '_dispatch', stubborn)
    reclaiming = asyncio.create_task(reclaim_after_expiry())
    try:
        # The idle watchdog is 600 seconds away; the stopped lease heartbeat must
        # end the attempt promptly on its own.
        assert await asyncio.wait_for(worker.run_once(), timeout=3) is True
        await reclaiming
        assert len(worker._undrained_tasks) == 1
    finally:
        release.set()
        for task in list(worker._undrained_tasks):
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(*list(worker._undrained_tasks), return_exceptions=True), timeout=2
        )
        competitor.close()

    current = queue.get(job.job_id)
    assert current.status is JobStatus.RUNNING
    assert current.lease_owner == 'replacement-worker'
    assert current.error is None
    await asyncio.sleep(0)
    assert worker._undrained_tasks == set()


@pytest.mark.asyncio
async def test_late_completion_during_timeout_drain_is_committed(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=1.0, idle=0.03)
    job = queue.enqueue('test_job', {}, max_attempts=1)

    async def completes_when_cancelled(_job, _cancelled, _watch):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return {'late': True}
        raise AssertionError('the deadline must cancel this dispatch')

    monkeypatch.setattr(worker, '_dispatch', completes_when_cancelled)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.result == {'late': True}


@pytest.mark.asyncio
async def test_drained_timeout_stays_retryable_within_max_attempts(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=1.0, idle=0.03)
    monkeypatch.setattr(worker_module, 'BASE_RETRY_DELAY_SECONDS', 0.0)
    job = queue.enqueue('test_job', {}, max_attempts=2)

    async def hanging(_job, _cancelled, _watch):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, '_dispatch', hanging)
    assert await worker.run_once() is True
    retrying = queue.get(job.job_id)
    assert retrying.status is JobStatus.RETRY_WAIT
    assert retrying.error == worker_module.JOB_TIMEOUT_ERRORS['idle']

    async def succeeding(_job, _cancelled, _watch):
        return {'recovered': True}

    monkeypatch.setattr(worker, '_dispatch', succeeding)
    assert await worker.run_once() is True
    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.attempt == 2
    assert completed.result == {'recovered': True}


@pytest.mark.asyncio
async def test_undrained_timeout_is_terminal_and_task_is_retained(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=1.0, idle=0.03)
    monkeypatch.setattr(worker_module, 'CANCEL_DRAIN_SECONDS', 0.02)
    job = queue.enqueue('test_job', {}, max_attempts=3)
    release = asyncio.Event()

    async def stubborn(_job, _cancelled, _watch):
        while not release.is_set():
            try:
                await asyncio.sleep(0.005)
            except asyncio.CancelledError:
                continue
        return {'released': True}

    monkeypatch.setattr(worker, '_dispatch', stubborn)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == worker_module.JOB_TIMEOUT_ERRORS['idle']
    assert len(worker._undrained_tasks) == 1

    release.set()
    await asyncio.wait_for(asyncio.gather(*list(worker._undrained_tasks)), timeout=1)
    await asyncio.sleep(0)
    assert worker._undrained_tasks == set()


@pytest.mark.asyncio
async def test_worker_continues_with_another_job_after_a_timeout(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=1.0, idle=0.03)
    first = queue.enqueue('test_job', {}, max_attempts=2)
    second = queue.enqueue('test_job', {})

    async def dispatch(job, _cancelled, _watch):
        if job.job_id == first.job_id:
            await asyncio.Event().wait()
        return {'job': str(job.job_id)}

    monkeypatch.setattr(worker, '_dispatch', dispatch)

    assert await worker.run_once() is True
    assert queue.get(first.job_id).status is JobStatus.RETRY_WAIT
    assert await worker.run_once() is True
    assert queue.get(second.job_id).status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_lease_renewal_does_not_extend_the_idle_deadline(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.1)
    _use_limit(monkeypatch, 'test_job', total=2.0, idle=0.25)
    job = queue.enqueue('test_job', {}, max_attempts=1)
    renewals = 0
    original_renew = queue.renew_lease

    def counting_renew(*args, **kwargs):
        nonlocal renewals
        renewals += 1
        return original_renew(*args, **kwargs)

    async def hanging(_job, _cancelled, _watch):
        await asyncio.Event().wait()

    monkeypatch.setattr(queue, 'renew_lease', counting_renew)
    monkeypatch.setattr(worker, '_dispatch', hanging)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    assert renewals >= 2
    assert queue.get(job.job_id).status is JobStatus.FAILED


@pytest.mark.asyncio
async def test_timeout_does_not_fail_a_job_with_a_persisted_result(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=1.0, idle=0.03)
    job = queue.enqueue('test_job', {}, max_attempts=2)
    queue._connection.execute(
        'UPDATE business_jobs SET result = ? WHERE job_id = ?',
        ('{"task_id":"task-1","sample_ids":[]}', str(job.job_id)),
    )

    async def hanging(_job, _cancelled, _watch):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, '_dispatch', hanging)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    current = queue.get(job.job_id)
    assert current.status is JobStatus.RUNNING
    assert current.result == {'task_id': 'task-1', 'sample_ids': []}

    queue.request_cancel(job.job_id)
    with pytest.raises(worker_module.JobCancelledError):
        queue.check_cancelled(job.job_id, current.lease_token)


def test_page_persistence_is_fenced_after_cancellation(worker_env):
    queue, _, store, _ = worker_env
    document = store.save(_stored_document())[0]
    job = queue.enqueue(
        'page_enrichment',
        {
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'graph_scope': document.group_id,
            'page_numbers': [1],
            'model_id': 'test-model',
        },
    )
    claimed = queue.claim_next('page-worker')
    assert claimed is not None and claimed.lease_token is not None
    queue.request_cancel(job.job_id)

    enriched = document.pages[0].model_copy(update={'text': 'Late enrichment write.'})
    with pytest.raises(worker_module.JobCancelledError):
        store.update_pages_for_job(
            document_id=document.document_id,
            updates=[(document.pages[0], enriched)],
            job_id=str(job.job_id),
            lease_token=claimed.lease_token,
        )

    with pytest.raises(worker_module.JobCancelledError):
        queue.check_cancelled(job.job_id, claimed.lease_token)
    with pytest.raises(worker_module.LeaseLostError):
        store.update_pages_for_job(
            document_id=document.document_id,
            updates=[(document.pages[0], enriched)],
            job_id=str(job.job_id),
            lease_token=claimed.lease_token,
        )

    persisted = store.get(document.document_id)
    assert persisted is not None
    assert persisted.pages[0].text == 'A source-backed statement.'


@pytest.mark.asyncio
async def test_shutdown_cancels_dispatch_without_recording_job_failure(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    job = queue.enqueue('test_job', {})
    dispatch_cancelled = asyncio.Event()

    async def hanging(_job, _cancelled, _watch):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            dispatch_cancelled.set()
            raise

    monkeypatch.setattr(worker, '_dispatch', hanging)
    running = asyncio.create_task(worker.run_once())
    await asyncio.sleep(0.02)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert dispatch_cancelled.is_set()
    current = queue.get(job.job_id)
    assert current.status is JobStatus.RUNNING
    assert current.lease_token is not None


@pytest.mark.asyncio
async def test_undrained_capacity_blocks_further_claims(worker_env):
    _, _, _, worker = worker_env
    first = asyncio.create_task(asyncio.Event().wait())
    second = asyncio.create_task(asyncio.Event().wait())
    worker._retain_undrained(first)
    worker._retain_undrained(second)
    reserving = asyncio.create_task(worker._reserve_dispatch_capacity('timeout-worker-1'))
    await asyncio.sleep(0.02)
    assert not reserving.done()

    second.cancel()
    await asyncio.gather(second, return_exceptions=True)
    await asyncio.wait_for(reserving, timeout=1)

    first.cancel()
    await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_capacity_counts_retained_work_plus_a_normal_dispatch(worker_env):
    _, _, _, worker = worker_env
    retained = asyncio.create_task(asyncio.Event().wait())
    worker._retain_undrained(retained)
    # One retained task alone leaves room in a two-slot worker...
    await asyncio.wait_for(worker._reserve_dispatch_capacity('timeout-worker-1'), timeout=1)

    active = asyncio.create_task(asyncio.Event().wait())
    worker._track_dispatch(active)
    # ...but a normal dispatch on top of it fills the worker, so a second
    # orphaned slot cannot start another job.
    reserving = asyncio.create_task(worker._reserve_dispatch_capacity('timeout-worker-2'))
    await asyncio.sleep(0.02)
    assert not reserving.done()

    active.cancel()
    await asyncio.gather(active, return_exceptions=True)
    await asyncio.wait_for(reserving, timeout=1)

    retained.cancel()
    await asyncio.gather(retained, return_exceptions=True)


@pytest.mark.asyncio
async def test_blocked_reservation_keeps_slot_heartbeat_alive(worker_env, monkeypatch):
    _, _, _, worker = worker_env
    monkeypatch.setattr(worker_module, 'WORKER_HEARTBEAT_INTERVAL_SECONDS', 0.01)
    beats = 0
    original = worker.health_tracker.record_heartbeat

    def counting(worker_id):
        nonlocal beats
        beats += 1
        original(worker_id)

    monkeypatch.setattr(worker.health_tracker, 'record_heartbeat', counting)
    tasks = [asyncio.create_task(asyncio.Event().wait()) for _ in range(2)]
    for task in tasks:
        worker._track_dispatch(task)
    reserving = asyncio.create_task(worker._reserve_dispatch_capacity('timeout-worker-1'))
    await asyncio.sleep(0.05)
    assert not reserving.done()
    assert beats >= 2

    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.wait_for(reserving, timeout=1)


@pytest.mark.asyncio
async def test_concurrent_slots_bound_dispatch_overlap(worker_env, monkeypatch):
    queue, _, _, worker = worker_env
    _use_limit(monkeypatch, 'test_job', total=10.0, idle=0.05)
    monkeypatch.setattr(worker_module, 'CANCEL_DRAIN_SECONDS', 0.05)
    for _ in range(3):
        queue.enqueue('test_job', {})
    release = asyncio.Event()
    active = 0
    maximum_active = 0
    started: list[str] = []

    async def dispatch(job, _cancelled, watch):
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        started.append(str(job.job_id))
        try:
            if len(started) == 1:
                # The first dispatch absorbs cancellation like blocked native
                # work, so its slot retains it and later loops for capacity.
                while not release.is_set():
                    try:
                        await asyncio.sleep(3600)
                    except asyncio.CancelledError:
                        continue
                return {'released': True}
            for index in range(10):
                await asyncio.sleep(0.02)
                watch.note_progress('working', index)
            return {'job': str(job.job_id)}
        finally:
            active -= 1

    monkeypatch.setattr(worker, '_dispatch', dispatch)
    slots = [asyncio.create_task(worker._run_slot(slot)) for slot in range(2)]
    try:
        # The retained dispatch plus the other slot fill both slots, so the
        # third queued job must not start while either is still running.
        for _ in range(300):
            if len(started) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(started) == 2
        await asyncio.sleep(0.1)
        assert len(started) == 2
        assert maximum_active == 2
    finally:
        release.set()
        for slot in slots:
            slot.cancel()
        await asyncio.gather(*slots, return_exceptions=True)
        for task in list(worker._undrained_tasks):
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(*list(worker._undrained_tasks), return_exceptions=True), timeout=2
        )


# ---------------------------------------------------------------------------
# Progress wiring per production job type
# ---------------------------------------------------------------------------


def test_update_progress_records_real_progress_on_watch(worker_env):
    queue, _, _, worker = worker_env
    queue.enqueue('test_job', {})
    claimed = queue.claim_next('progress-worker')
    assert claimed is not None
    clock = [0.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=10.0, idle_seconds=5.0),
        clock=lambda: clock[0],
    )

    worker._update_progress(claimed, stage='working', progress=10, detail=None, watch=watch)
    clock[0] = 4.9
    assert watch.expired_reason() is None
    clock[0] = 5.0
    assert watch.expired_reason() == 'idle'


@pytest.mark.parametrize(
    ('stage', 'unit_key'),
    [
        ('ingesting', 'completed_chunks'),
        ('page_enrichment', 'page_index'),
        ('generating_questions', 'question_generation_calls'),
        ('generating_answers', 'completed_samples'),
    ],
)
def test_stage_work_extends_idle_deadline_at_the_same_percent(worker_env, stage, unit_key):
    queue, _, _, worker = worker_env
    queue.enqueue('test_job', {})
    claimed = queue.claim_next('progress-worker')
    assert claimed is not None
    clock = [1.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=20.0, idle_seconds=5.0),
        clock=lambda: clock[0],
    )

    def report(completed_units):
        worker._update_progress(
            claimed, stage=stage, progress=20, detail={unit_key: completed_units}, watch=watch
        )

    report(1)
    clock[0] = 4.0
    report(2)
    clock[0] = 7.0
    assert watch.expired_reason() is None
    report(2)
    report(1)
    clock[0] = 9.0
    assert watch.expired_reason() == 'idle'
    report(3)
    assert watch.expired_reason() == 'idle'


def test_retry_watch_uses_attempt_progress_while_reported_percent_stays_monotonic(worker_env):
    queue, _, _, worker = worker_env
    job = queue.enqueue('test_job', {}, max_attempts=2)
    first = queue.claim_next('first-worker')
    assert first is not None
    token = worker._token(first)
    queue.update_progress(job.job_id, token, stage='working', progress=80)
    assert queue.fail(job.job_id, token, 'first attempt timed out').status is JobStatus.RETRY_WAIT
    retry = queue.claim_next('retry-worker')
    assert retry is not None
    assert retry.progress == 80
    clock = [1.0]
    watch = worker_module._JobProgressWatch(
        worker_module.JobTimeLimit(total_seconds=20.0, idle_seconds=5.0),
        clock=lambda: clock[0],
    )

    worker._update_progress(retry, stage='working', progress=10, detail=None, watch=watch)
    clock[0] = 4.0
    worker._update_progress(retry, stage='working', progress=11, detail=None, watch=watch)
    clock[0] = 7.0
    assert watch.expired_reason() is None
    assert queue.get(job.job_id).progress == 80


@pytest.mark.asyncio
async def test_document_ingest_progress_extends_idle_deadline(worker_env, monkeypatch):
    queue, _, store, worker = worker_env
    document = store.save(_stored_document())[0]
    _use_limit(monkeypatch, 'document_ingest', total=2.0, idle=0.2)
    job = queue.enqueue(
        'document_ingest',
        {
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'graph_scope': document.group_id,
            'allow_unresolved_pages': False,
            'base_url': None,
            'model_id': 'test-model',
        },
    )

    async def fake_ingest(document_id, _store, _graph, *, on_progress, **_kwargs):
        for index in range(8):
            await asyncio.sleep(0.05)
            on_progress('ingesting', index + 1, {'completed_chunks': index})
        return SimpleNamespace(model_dump=lambda mode: {'document_id': document_id})

    monkeypatch.setattr(worker_module, 'ingest_document_work', fake_ingest)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda *_args, **_kwargs: FakeGraph()
    )

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    assert queue.get(job.job_id).status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_page_enrichment_progress_extends_idle_deadline(worker_env, monkeypatch):
    queue, _, store, worker = worker_env
    document = store.save(_stored_document())[0]
    _use_limit(monkeypatch, 'page_enrichment', total=2.0, idle=0.2)
    job = queue.enqueue(
        'page_enrichment',
        {
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'graph_scope': document.group_id,
            'page_numbers': [1],
            'model_id': 'test-model',
            'base_url': None,
        },
    )

    async def fake_enrich(document_id, _page_numbers, _store, *, on_progress, **_kwargs):
        for index in range(8):
            await asyncio.sleep(0.05)
            on_progress('page_enrichment', index + 1, {'page_number': index + 1})
        return {'processed_pages': [1]}

    monkeypatch.setattr(worker_module, 'enrich_document_pages_work', fake_enrich)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    assert queue.get(job.job_id).status is JobStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# Queued page enrichment keeps ownership of blocked native work
# ---------------------------------------------------------------------------


def _enrichable_document(document_id: str = 'document-1') -> StoredDocument:
    document = _stored_document(document_id)
    page = document.pages[0].model_copy(update={'image_status': 'unresolved'})
    return document.model_copy(update={'pages': [page]})


def _install_blocked_page_work(
    monkeypatch,
    *,
    render_started: ThreadEvent,
    release_render: ThreadEvent,
    render_finished: ThreadEvent,
    enrich_calls: list[int],
) -> None:
    class BlockingParser:
        def render_page(self, _pdf_bytes, _page_number):
            render_started.set()
            release_render.wait(timeout=10)
            render_finished.set()
            return 'page text', b'rendered-page', True

    class RecordingEnricher:
        def __init__(self, **_kwargs):
            pass

        def enrich(self, **kwargs):
            enrich_calls.append(kwargs['page_number'])
            raise AssertionError('a cancelled page must not call the model')

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', BlockingParser)
    monkeypatch.setattr(
        page_enrichment_work_module, 'OpenAICompatiblePageEnricher', RecordingEnricher
    )
    monkeypatch.setattr(
        page_enrichment_work_module,
        'read_verified_original',
        lambda _repository, _document: b'%PDF-1.4 synthetic',
    )


def _enqueue_page_enrichment(queue, document: StoredDocument, *, max_attempts: int = 2):
    return queue.enqueue(
        'page_enrichment',
        {
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'graph_scope': document.group_id,
            'page_numbers': [1],
            'model_id': 'test-model',
            'base_url': None,
        },
        max_attempts=max_attempts,
    )


@pytest.mark.asyncio
async def test_cancelled_page_enrichment_keeps_ownership_of_blocked_render_thread(
    worker_env, monkeypatch
):
    queue, _, store, worker = worker_env
    document = store.save(_enrichable_document())[0]
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.05)
    monkeypatch.setattr(worker_module, 'CANCEL_DRAIN_SECONDS', 0.05)
    render_started = ThreadEvent()
    release_render = ThreadEvent()
    render_finished = ThreadEvent()
    enrich_calls: list[int] = []
    _install_blocked_page_work(
        monkeypatch,
        render_started=render_started,
        release_render=release_render,
        render_finished=render_finished,
        enrich_calls=enrich_calls,
    )
    job = _enqueue_page_enrichment(queue, document)
    running = asyncio.create_task(worker.run_once())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(render_started.wait, 5), timeout=6)
        queue.request_cancel(job.job_id)
        assert await asyncio.wait_for(running, timeout=3) is True
        # Cancelling the asyncio child must not release the blocked native
        # render: the dispatch stays retained until the thread really returns.
        assert not render_finished.is_set()
        assert len(worker._undrained_tasks) == 1
        cancelled = queue.get(job.job_id)
        assert cancelled.status is JobStatus.CANCELLED
        assert cancelled.domain_reconciled is True
        assert enrich_calls == []
        assert store.get(document.document_id).pages == document.pages
    finally:
        release_render.set()
        await asyncio.wait_for(
            asyncio.gather(*list(worker._undrained_tasks), return_exceptions=True), timeout=5
        )
    assert render_finished.is_set()


@pytest.mark.asyncio
async def test_timed_out_page_enrichment_retains_ownership_of_blocked_render_thread(
    worker_env, monkeypatch
):
    queue, _, store, worker = worker_env
    document = store.save(_enrichable_document())[0]
    _use_limit(monkeypatch, 'page_enrichment', total=10.0, idle=0.1)
    monkeypatch.setattr(worker_module, 'CANCEL_DRAIN_SECONDS', 0.05)
    render_started = ThreadEvent()
    release_render = ThreadEvent()
    render_finished = ThreadEvent()
    enrich_calls: list[int] = []
    _install_blocked_page_work(
        monkeypatch,
        render_started=render_started,
        release_render=release_render,
        render_finished=render_finished,
        enrich_calls=enrich_calls,
    )
    job = _enqueue_page_enrichment(queue, document, max_attempts=3)
    running = asyncio.create_task(worker.run_once())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(render_started.wait, 5), timeout=6)
        assert await asyncio.wait_for(running, timeout=3) is True
        assert not render_finished.is_set()
        assert len(worker._undrained_tasks) == 1
        failed = queue.get(job.job_id)
        # Undrained native work is terminal, never a concurrent retry.
        assert failed.status is JobStatus.FAILED
        assert failed.error == worker_module.JOB_TIMEOUT_ERRORS['idle']
        assert enrich_calls == []
        assert store.get(document.document_id).pages == document.pages
    finally:
        release_render.set()
        await asyncio.wait_for(
            asyncio.gather(*list(worker._undrained_tasks), return_exceptions=True), timeout=5
        )
    assert render_finished.is_set()
