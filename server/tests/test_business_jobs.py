import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest

from graph_service.business import jobs as jobs_module
from graph_service.business.jobs import (
    ActiveResourceConflictError,
    IdempotencyConflictError,
    Job,
    JobCancelledError,
    JobStatus,
    LeaseLostError,
    MALFORMED_JOB_QUARANTINE_ERROR,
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

    assert [event.detail['completed_chunks'] for event in events if event.detail is not None] == [
        10,
        11,
        12,
    ]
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


def test_updated_at_is_the_record_version_for_every_write(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'versions.db'))
    start = datetime(2026, 1, 1, 12, 0, 0, 100000, tzinfo=UTC)
    job = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-versioned', 'graph_scope': 'books'},
        now=start,
    )
    assert job.updated_at == start

    # Each write advances the version with microsecond resolution, so clients
    # can distinguish records written inside the same millisecond.
    claimed_at = start + timedelta(microseconds=1)
    claimed = _claim(queue, 'worker-versioned', now=claimed_at)
    assert claimed.updated_at == claimed_at

    progressed_at = start + timedelta(microseconds=2)
    progressed = queue.update_progress(
        claimed.job_id,
        _token(claimed),
        stage='ingesting',
        progress=10,
        now=progressed_at,
    )
    assert progressed.updated_at == progressed_at

    completed_at = start + timedelta(microseconds=3)
    completed = queue.complete(
        claimed.job_id,
        _token(claimed),
        result={'document_id': 'doc-versioned'},
        now=completed_at,
    )
    assert completed.updated_at == completed_at
    queue.close()


def test_resource_key_migration_handles_existing_unique_index_and_runs_once(tmp_path):
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    existing = queue.enqueue(
        'dataset_generation',
        {'task_id': 'same-task', 'variant': 'existing'},
        now=datetime(2100, 1, 1, tzinfo=UTC),
    )
    queue.close()
    legacy_job_id = '33333333-3333-3333-3333-333333333333'
    legacy_timestamp = '2099-01-01T00:00:00.000000+00:00'
    with sqlite3.connect(database_path) as legacy_database:
        legacy_database.execute(
            "DELETE FROM business_job_queue_migrations WHERE migration = 'resource_key_backfill_v1'"
        )
        legacy_database.execute(
            'INSERT INTO business_jobs '
            '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
            'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
            'lease_owner, lease_token, lease_expires_at, cancellation_requested, available_at, '
            'created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                legacy_job_id,
                'dataset_generation',
                '{"task_id":"same-task","variant":"legacy"}',
                'legacy-hash',
                'queued',
                0,
                3,
                0,
                None,
                None,
                None,
                0,
                None,
                None,
                None,
                None,
                None,
                0,
                legacy_timestamp,
                legacy_timestamp,
                legacy_timestamp,
            ),
        )
        legacy_database.commit()

    migrated = SQLiteJobQueue(database_path)
    try:
        canonical = migrated.get(legacy_job_id)
        retired = migrated.get(existing.job_id)
        assert canonical.status is JobStatus.QUEUED
        assert canonical.resource_key == 'dataset-generation:same-task'
        assert retired.status is JobStatus.FAILED
        assert retired.domain_reconciled is True
        assert migrated.list_events(existing.job_id)[-1].event_type == ('legacy_duplicate_retired')
        assert 'resource_key_backfill_v1' in {
            row['migration']
            for row in migrated._connection.execute(
                'SELECT migration FROM business_job_queue_migrations'
            ).fetchall()
        }
        event_count = len(migrated.list_events(existing.job_id))
    finally:
        migrated.close()

    reopened = SQLiteJobQueue(database_path)
    try:
        assert reopened.get(legacy_job_id).resource_key == 'dataset-generation:same-task'
        assert len(reopened.list_events(existing.job_id)) == event_count
    finally:
        reopened.close()


def test_concurrent_queue_initialization_serializes_schema_migrations(tmp_path):
    database_path = str(tmp_path / 'legacy-jobs.db')
    timestamp = '2100-01-01T00:00:00.000000+00:00'
    with sqlite3.connect(database_path) as legacy_database:
        legacy_database.executescript(
            f"""
            CREATE TABLE business_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                progress INTEGER NOT NULL,
                stage TEXT,
                error TEXT,
                idempotency_key TEXT UNIQUE,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TEXT,
                cancellation_requested INTEGER NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            INSERT INTO business_jobs VALUES
                ('11111111-1111-1111-1111-111111111111', 'dataset_generation',
                 '{{"task_id":"legacy-task"}}', 'hash-1', 'queued', 0, 3, 0, NULL, NULL,
                 NULL, NULL, NULL, NULL, 0, '{timestamp}', '{timestamp}', '{timestamp}'),
                ('22222222-2222-2222-2222-222222222222', 'dataset_generation',
                 '{{"task_id":"legacy-task","variant":2}}', 'hash-2', 'running', 1, 3, 0,
                 NULL, NULL, NULL, 'worker', 'token', '{timestamp}', 0, '{timestamp}',
                 '{timestamp}', '{timestamp}');
            """
        )
    barrier = Barrier(2)

    def open_queue():
        barrier.wait()
        return SQLiteJobQueue(database_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(open_queue) for _ in range(2)]
        queues = [future.result(timeout=10) for future in futures]
    try:
        columns = [
            row['name'] for row in queues[0]._connection.execute('PRAGMA table_info(business_jobs)')
        ]
        assert len(columns) == len(set(columns))
        assert {'result', 'domain_reconciled', 'resource_key', 'resource_identity'} <= set(columns)
        jobs = {str(job.job_id): job for job in queues[1].list_jobs()}
        canonical = jobs['11111111-1111-1111-1111-111111111111']
        duplicate = jobs['22222222-2222-2222-2222-222222222222']
        assert canonical.status is JobStatus.QUEUED
        assert canonical.resource_key == 'dataset-generation:legacy-task'
        assert duplicate.status is JobStatus.FAILED
        assert duplicate.domain_reconciled is True
        assert duplicate.resource_key == 'dataset-generation:legacy-task'
        assert duplicate.error is not None
        assert 'canonical job' in duplicate.error
        duplicate_events = queues[0].list_events(duplicate.job_id)
        assert duplicate_events[-1].event_type == 'legacy_duplicate_retired'
        assert duplicate_events[-1].status is JobStatus.FAILED
        assert duplicate_events[-1].detail == {
            'canonical_job_id': str(canonical.job_id),
            'resource_key': 'dataset-generation:legacy-task',
        }
        claimed = queues[1].claim_next(
            'migration-worker', now=datetime(2100, 1, 1, 0, 0, 1, tzinfo=UTC)
        )
        assert claimed is not None
        assert claimed.job_id == canonical.job_id
        assert (
            queues[1].claim_next(
                'migration-worker-2', now=datetime(2100, 1, 1, 0, 0, 2, tzinfo=UTC)
            )
            is None
        )
        indexes = {
            row['name'] for row in queues[0]._connection.execute('PRAGMA index_list(business_jobs)')
        }
        assert 'business_jobs_active_resource' in indexes
    finally:
        for queue in queues:
            queue.close()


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


def _insert_stored_terminal_job(
    queue: SQLiteJobQueue,
    *,
    job_id: str | None,
    payload: str,
    updated_at: str = '2000-01-01T00:00:00.000000+00:00',
    created_at: str | None = None,
    progress: int = 0,
) -> None:
    timestamp = created_at or updated_at
    queue._connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
        'lease_owner, lease_token, lease_expires_at, cancellation_requested, available_at, '
        'created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            job_id,
            'document_ingest',
            payload,
            'malformed-hash',
            'failed',
            0,
            1,
            progress,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            timestamp,
            timestamp,
            updated_at,
        ),
    )
    queue._connection.commit()


def test_list_unreconciled_terminal_jobs_isolates_malformed_rows_across_limits(tmp_path, caplog):
    caplog.set_level('WARNING')
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    secret = 'malformed-secret-value'
    stop = datetime(2100, 1, 1, tzinfo=UTC)
    try:
        _insert_stored_terminal_job(
            queue,
            job_id='11111111-1111-1111-1111-111111111111',
            payload=f'{{"secret":"{secret}"',
        )
        _insert_stored_terminal_job(
            queue,
            job_id='22222222-2222-2222-2222-222222222222',
            payload=f'["{secret}"]',
        )
        _insert_stored_terminal_job(
            queue,
            job_id=f'not-a-uuid-{secret}',
            payload=f'{{"secret":"{secret}"}}',
        )
        _insert_stored_terminal_job(
            queue,
            job_id='44444444-4444-4444-4444-444444444444',
            payload=f'{{"secret":"{secret}"}}',
            created_at=f'not-a-timestamp-{secret}',
        )
        _insert_stored_terminal_job(
            queue,
            job_id='55555555-5555-5555-5555-555555555555',
            payload=f'{{"secret":"{secret}"}}',
            progress=150,
        )
        for index in range(105):
            _insert_stored_terminal_job(
                queue,
                job_id=f'00000000-0000-0000-0000-{index:012d}',
                payload=f'{{"secret":"{secret}"',
            )

        failed = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-failed'},
            max_attempts=1,
            now=stop,
        )
        failed_claim = _claim(queue, 'failed-worker', now=stop)
        queue.fail(
            failed.job_id,
            _token(failed_claim),
            'ingestion failed',
            retryable=False,
            now=stop + timedelta(seconds=1),
        )
        cancelled = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-cancelled'},
            now=stop + timedelta(seconds=2),
        )
        queue.request_cancel(cancelled.job_id, now=stop + timedelta(seconds=3))

        first_page = queue.list_unreconciled_terminal_jobs(limit=1)
        assert [job.job_id for job in first_page] == [failed.job_id]
        both = queue.list_unreconciled_terminal_jobs(limit=2)
        assert [job.job_id for job in both] == [failed.job_id, cancelled.job_id]
        assert queue.list_unreconciled_terminal_jobs(limit=3) == both

        malformed_rows = queue._connection.execute(
            'SELECT domain_reconciled, updated_at FROM business_jobs '
            "WHERE job_id LIKE '%secret%' OR job_id LIKE '00000000-%' "
            'OR job_id IN (?, ?, ?, ?) ORDER BY job_id',
            (
                '11111111-1111-1111-1111-111111111111',
                '22222222-2222-2222-2222-222222222222',
                '44444444-4444-4444-4444-444444444444',
                '55555555-5555-5555-5555-555555555555',
            ),
        ).fetchall()
        assert len(malformed_rows) == 110
        assert all(row['domain_reconciled'] == 0 for row in malformed_rows)
        assert all(
            row['updated_at'] == '2000-01-01T00:00:00.000000+00:00' for row in malformed_rows
        )
        assert secret not in caplog.text
        assert 'skipping malformed unreconciled terminal job row' in caplog.text
    finally:
        queue.close()


def test_list_unreconciled_terminal_jobs_paginates_null_ids_at_same_timestamp(tmp_path, caplog):
    caplog.set_level('WARNING')
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    timestamp = '2100-01-01T00:00:00.000000+00:00'
    stop = datetime(2100, 1, 1, tzinfo=UTC)
    secret = 'null-id-pagination-secret'
    try:
        for _ in range(100):
            _insert_stored_terminal_job(
                queue,
                job_id=None,
                payload=f'{{"secret":"{secret}"}}',
                updated_at=timestamp,
            )

        failed = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-failed'},
            max_attempts=1,
            now=stop,
        )
        failed_claim = _claim(queue, 'failed-worker', now=stop)
        queue.fail(
            failed.job_id,
            _token(failed_claim),
            'ingestion failed',
            retryable=False,
            now=stop,
        )
        cancelled = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-cancelled'},
            now=stop,
        )
        queue.request_cancel(cancelled.job_id, now=stop)

        expected = sorted((failed.job_id, cancelled.job_id), key=str)
        first_page = queue.list_unreconciled_terminal_jobs(limit=1)
        assert [job.job_id for job in first_page] == [expected[0]]
        both = queue.list_unreconciled_terminal_jobs(limit=2)
        assert [job.job_id for job in both] == expected
        assert [job.job_id for job in queue.list_unreconciled_terminal_jobs(limit=3)] == expected

        null_rows = queue._connection.execute(
            'SELECT domain_reconciled FROM business_jobs WHERE job_id IS NULL'
        ).fetchall()
        assert len(null_rows) == 100
        assert all(row['domain_reconciled'] == 0 for row in null_rows)
        assert secret not in caplog.text
    finally:
        queue.close()


def test_list_unreconciled_terminal_jobs_bounds_malformed_row_logging(
    tmp_path, caplog, monkeypatch
):
    caplog.set_level('WARNING')
    clock = [1000.0]
    monkeypatch.setattr(jobs_module, '_monotonic', lambda: clock[0])
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    secret = 'bounded-log-secret'
    try:
        _insert_stored_terminal_job(
            queue,
            job_id='11111111-1111-1111-1111-111111111111',
            payload=f'{{"secret":"{secret}"',
        )
        _insert_stored_terminal_job(
            queue,
            job_id=f'not-a-uuid-{secret}',
            payload=f'{{"secret":"{secret}"}}',
        )

        def summary_warnings() -> list[str]:
            return [
                record.getMessage()
                for record in caplog.records
                if 'skipping malformed unreconciled terminal job row' in record.getMessage()
            ]

        queue.list_unreconciled_terminal_jobs()
        warnings = summary_warnings()
        assert len(warnings) == 1
        assert '2 row(s)' in warnings[0]
        assert 'JSONDecodeError=1, ValueError=1' in warnings[0]

        for _ in range(5):
            assert queue.list_unreconciled_terminal_jobs() == []
        assert len(summary_warnings()) == 1

        clock[0] += jobs_module._MALFORMED_RECONCILIATION_LOG_INTERVAL_SECONDS - 1
        queue.list_unreconciled_terminal_jobs()
        assert len(summary_warnings()) == 1

        _insert_stored_terminal_job(
            queue,
            job_id='22222222-2222-2222-2222-222222222222',
            payload=f'{{"secret":"{secret}"',
        )
        queue.list_unreconciled_terminal_jobs()
        assert len(summary_warnings()) == 1

        clock[0] += 1
        queue.list_unreconciled_terminal_jobs()
        warnings = summary_warnings()
        assert len(warnings) == 2
        assert '3 row(s)' in warnings[1]
        assert secret not in caplog.text
    finally:
        queue.close()


def test_list_unreconciled_terminal_jobs_preserves_sqlite_failure_paths(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        queue._connection.execute('DROP TABLE business_jobs')
        with pytest.raises(sqlite3.OperationalError, match='no such table: business_jobs'):
            queue.list_unreconciled_terminal_jobs()
    finally:
        queue.close()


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


def test_dataset_generation_defaults_resource_key_to_task_and_conflicts(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    first = queue.enqueue(
        'dataset_generation',
        {'task_id': 'task-1', 'options': {'count': 2}},
        now=datetime(2100, 1, 1, tzinfo=UTC),
    )
    assert first.resource_key == 'dataset-generation:task-1'
    replay = queue.enqueue(
        'dataset_generation',
        {'options': {'count': 2}, 'task_id': 'task-1'},
        now=datetime(2100, 1, 1, tzinfo=UTC),
    )
    assert replay.job_id == first.job_id
    with pytest.raises(ActiveResourceConflictError) as caught:
        queue.enqueue(
            'dataset_generation',
            {'task_id': 'task-1', 'options': {'count': 3}},
            now=datetime(2100, 1, 1, tzinfo=UTC),
        )
    assert caught.value.job_id == first.job_id
    queue.close()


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


def test_idempotency_key_is_scoped_by_actor(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    first = queue.enqueue(
        'generation', {'task_id': 'task-1'}, idempotency_key='shared-key', quota_actor='alice'
    )
    second = queue.enqueue(
        'generation', {'task_id': 'task-1'}, idempotency_key='shared-key', quota_actor='bob'
    )
    assert first.job_id != second.job_id

    replay = queue.enqueue(
        'generation', {'task_id': 'task-1'}, idempotency_key='shared-key', quota_actor='alice'
    )
    assert replay.job_id == first.job_id
    queue.close()


def test_idempotency_key_legacy_record_replays(tmp_path):
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    legacy_job_id = '44444444-4444-4444-4444-444444444444'
    timestamp = '2099-01-01T00:00:00.000000+00:00'
    with __import__('sqlite3').connect(database_path) as legacy_database:
        legacy_database.execute(
            'INSERT INTO business_jobs '
            '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
            'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
            'actor_subject, lease_owner, lease_token, lease_expires_at, cancellation_requested, '
            'available_at, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                legacy_job_id,
                'generation',
                '{"task_id":"task-1"}',
                __import__('hashlib').sha256(b'generation\n{"task_id":"task-1"}').hexdigest(),
                'queued',
                0,
                3,
                0,
                None,
                None,
                None,
                0,
                'legacy-shared-key',
                None,
                None,
                None,
                None,
                None,
                0,
                timestamp,
                timestamp,
                timestamp,
            ),
        )
        legacy_database.commit()
    queue.close()

    reopened = SQLiteJobQueue(database_path)
    try:
        # An explicitly unscoped (direct) caller preserves legacy replay.
        replay = reopened.enqueue(
            'generation', {'task_id': 'task-1'}, idempotency_key='legacy-shared-key'
        )
        assert str(replay.job_id) == legacy_job_id
        # An authenticated caller does not replay the unattributed legacy row.
        isolated = reopened.enqueue(
            'generation', {'task_id': 'task-1'}, idempotency_key='legacy-shared-key', quota_actor='carol'
        )
        assert str(isolated.job_id) != legacy_job_id
    finally:
        reopened.close()


def test_legacy_idempotency_schema_migrates_and_allows_actor_reuse(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'legacy-jobs.db')
    timestamp = '2099-01-01T00:00:00.000000+00:00'
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            f"""
            CREATE TABLE business_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                progress INTEGER NOT NULL,
                stage TEXT,
                error TEXT,
                result TEXT,
                domain_reconciled INTEGER NOT NULL DEFAULT 0,
                idempotency_key TEXT UNIQUE,
                resource_key TEXT,
                actor_subject TEXT,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TEXT,
                cancellation_requested INTEGER NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE business_job_queue_migrations (
                migration TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE business_job_idempotency_aliases (
                idempotency_key TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO business_jobs VALUES
                ('55555555-5555-5555-5555-555555555555', 'generation',
                 '{{"task_id":"task-1"}}', 'legacy-hash', 'queued', 0, 3, 0, NULL, NULL,
                 NULL, 0, 'legacy-key', NULL, NULL, NULL, NULL, NULL, 0,
                 '{timestamp}', '{timestamp}', '{timestamp}');
            """
        )
        legacy.commit()

    queue = SQLiteJobQueue(database_path)
    try:
        # Migration applied.
        assert queue._connection.execute(
            "SELECT 1 FROM business_job_queue_migrations WHERE migration='idempotency_actor_scope_v1'"
        ).fetchone() is not None
        # Legacy row preserved.
        job = queue.get('55555555-5555-5555-5555-555555555555')
        assert job is not None
        # The legacy global UNIQUE constraint is gone: a second row with the
        # same key but a different actor can be inserted at the SQL level.
        queue._connection.execute(
            'INSERT INTO business_jobs '
            '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
            'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
            'actor_subject, lease_owner, lease_token, lease_expires_at, cancellation_requested, '
            'available_at, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                '66666666-6666-6666-6666-666666666666', 'generation',
                '{"task_id":"task-2"}', 'other-hash', 'queued', 0, 3, 0, None, None,
                None, 0, 'legacy-key', None, 'alice', None, None, None, 0,
                timestamp, timestamp, timestamp,
            ),
        )
        queue._connection.commit()
    finally:
        queue.close()


def _insert_stored_queued_job(
    queue: SQLiteJobQueue,
    *,
    job_id: str | None,
    payload: str,
    updated_at: str = '2000-01-01T00:00:00.000000+00:00',
    created_at: str | None = None,
    status: str = 'queued',
) -> None:
    timestamp = created_at or updated_at
    queue._connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
        'lease_owner, lease_token, lease_expires_at, cancellation_requested, available_at, '
        'created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            job_id,
            'document_ingest',
            payload,
            'malformed-hash',
            status,
            0,
            1,
            0,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            timestamp,
            timestamp,
            updated_at,
        ),
    )
    queue._connection.commit()


def test_claim_next_quarantines_malformed_uuid_queued_row(tmp_path, caplog):
    caplog.set_level('WARNING')
    secret = 'malformed-uuid-secret'
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        _insert_stored_queued_job(
            queue,
            job_id=f'not-a-uuid-{secret}',
            payload='{"document_id": "doc-1"}',
        )
        valid = queue.enqueue('document_ingest', {'document_id': 'doc-valid'})
        claimed = queue.claim_next('worker-a')
        assert claimed is not None
        assert claimed.job_id == valid.job_id

        malformed_row = queue._connection.execute(
            "SELECT status, error, domain_reconciled FROM business_jobs WHERE job_id = ?",
            (f'not-a-uuid-{secret}',),
        ).fetchone()
        assert malformed_row['status'] == 'failed'
        assert malformed_row['error'] == MALFORMED_JOB_QUARANTINE_ERROR
        assert malformed_row['domain_reconciled'] == 0
        assert secret not in caplog.text
        assert 'quarantined malformed queued job rows during claim' in caplog.text

        events = queue._connection.execute(
            "SELECT event_type, detail FROM business_job_events WHERE job_id = ?",
            (f'not-a-uuid-{secret}',),
        ).fetchall()
        assert len(events) == 1
        assert events[0]['event_type'] == 'quarantined'
        assert secret not in (events[0]['detail'] or '')
    finally:
        queue.close()


def test_claim_next_quarantines_malformed_payload_queued_row(tmp_path, caplog):
    caplog.set_level('WARNING')
    secret = 'malformed-payload-secret'
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        job_id = '11111111-1111-1111-1111-111111111111'
        _insert_stored_queued_job(
            queue,
            job_id=job_id,
            payload=f'{{"secret":"{secret}"',
        )
        valid = queue.enqueue('document_ingest', {'document_id': 'doc-valid'})
        claimed = queue.claim_next('worker-a')
        assert claimed is not None
        assert claimed.job_id == valid.job_id

        row = queue._connection.execute(
            'SELECT status, error FROM business_jobs WHERE job_id = ?', (job_id,)
        ).fetchone()
        assert row['status'] == 'failed'
        assert row['error'] == MALFORMED_JOB_QUARANTINE_ERROR
        assert secret not in caplog.text

        events = queue._connection.execute(
            'SELECT event_type, detail FROM business_job_events WHERE job_id = ?', (job_id,)
        ).fetchall()
        assert len(events) == 1
        assert events[0]['event_type'] == 'quarantined'
        assert secret not in (events[0]['detail'] or '')
        assert 'JSONDecodeError' in (events[0]['detail'] or '')
    finally:
        queue.close()


def test_list_jobs_skips_malformed_uuid_and_payload_rows(tmp_path, caplog):
    caplog.set_level('WARNING')
    secret = 'list-malformed-secret'
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        _insert_stored_queued_job(
            queue,
            job_id=f'not-a-uuid-{secret}',
            payload='{"document_id": "doc-1"}',
        )
        _insert_stored_queued_job(
            queue,
            job_id='22222222-2222-2222-2222-222222222222',
            payload=f'{{"secret":"{secret}"',
        )
        valid = queue.enqueue('document_ingest', {'document_id': 'doc-valid'})

        jobs = queue.list_jobs()
        assert [job.job_id for job in jobs] == [valid.job_id]
        assert secret not in caplog.text
        assert 'skipping malformed job rows during list_jobs' in caplog.text
    finally:
        queue.close()
