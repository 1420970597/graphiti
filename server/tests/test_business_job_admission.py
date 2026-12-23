from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from typing import Any

import pytest

from graph_service.business.jobs import (
    ACTOR_QUOTA_EXCEEDED_ERROR,
    MAX_IDEMPOTENCY_ALIASES_PER_JOB,
    QUEUE_CAPACITY_EXCEEDED_ERROR,
    ActiveResourceConflictError,
    ActiveResourceOverlapError,
    ActorQuotaExceededError,
    IdempotencyConflictError,
    JobStatus,
    QueueCapacityExceededError,
    SQLiteJobQueue,
    document_ingest_resource_key,
    page_enrichment_resource_key,
)

ACTIVE_STATUSES = ('queued', 'running', 'retry_wait')
LEGACY_TIMESTAMP = '2099-01-01T00:00:00.000000+00:00'
LEGACY_COLUMNS = (
    'job_id, job_type, payload, request_hash, status, attempt, max_attempts, progress, '
    'stage, error, result, domain_reconciled, idempotency_key, resource_key, lease_owner, '
    'lease_token, lease_expires_at, cancellation_requested, available_at, created_at, updated_at'
)


def _insert_legacy_job(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    job_type: str,
    payload: dict[str, Any],
    request_hash: str,
    status: str = 'queued',
    created_at: str = LEGACY_TIMESTAMP,
    lease_owner: str | None = None,
    lease_token: str | None = None,
    lease_expires_at: str | None = None,
) -> None:
    connection.execute(
        f'INSERT INTO business_jobs ({LEGACY_COLUMNS}) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            job_id,
            job_type,
            json.dumps(payload, sort_keys=True, separators=(',', ':')),
            request_hash,
            status,
            0,
            3,
            0,
            None,
            None,
            None,
            0,
            None,
            None,
            lease_owner,
            lease_token,
            lease_expires_at,
            0,
            created_at,
            created_at,
            created_at,
        ),
    )


def _drop_v2_migration(connection: sqlite3.Connection) -> None:
    connection.execute(
        "DELETE FROM business_job_queue_migrations WHERE migration = 'resource_key_backfill_v2'"
    )


def _drop_v3_migration(connection: sqlite3.Connection) -> None:
    connection.execute(
        'DELETE FROM business_job_queue_migrations '
        "WHERE migration = 'resource_identity_backfill_v3'"
    )


def _request_hash(job_type: str, identity: dict[str, Any]) -> str:
    identity_json = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(f'{job_type}\n{identity_json}'.encode()).hexdigest()


def _job_snapshot(queue: SQLiteJobQueue, job_id: str) -> tuple[object, ...]:
    row = queue._connection.execute(
        'SELECT status, attempt, stage, error, result, domain_reconciled, resource_key, '
        'lease_owner, lease_token, lease_expires_at, cancellation_requested, available_at, '
        'updated_at FROM business_jobs WHERE job_id = ?',
        (job_id,),
    ).fetchone()
    assert row is not None
    return tuple(row)


def test_resource_key_helpers_are_stable_and_page_order_insensitive() -> None:
    assert document_ingest_resource_key('doc-1') == document_ingest_resource_key('doc-1')
    assert document_ingest_resource_key('doc-1') != document_ingest_resource_key('doc-2')
    assert page_enrichment_resource_key('doc-1', [3, 1, 2]) == page_enrichment_resource_key(
        'doc-1', [1, 2, 3]
    )
    assert page_enrichment_resource_key('doc-1', [1, 2]) != page_enrichment_resource_key(
        'doc-1', [3, 4]
    )
    assert page_enrichment_resource_key('doc-1', []) != page_enrichment_resource_key('doc-1', [1])


def test_identical_active_resource_request_replays_before_quota(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'), active_limit=1, actor_active_limit=1)
    try:
        payload = {'document_id': 'doc-1', 'graph_scope': 'scope', 'corpus_id': 'corpus'}
        first = queue.enqueue(
            'document_ingest',
            payload,
            resource_key=document_ingest_resource_key('doc-1'),
            quota_actor='alice',
        )
        replay = queue.enqueue(
            'document_ingest',
            payload,
            resource_key=document_ingest_resource_key('doc-1'),
            quota_actor='alice',
        )

        assert replay.job_id == first.job_id
        assert len(queue.list_jobs()) == 1
        assert [event.event_type for event in queue.list_events(first.job_id)] == ['enqueued']
        with pytest.raises(QueueCapacityExceededError) as capacity_error:
            queue.enqueue(
                'document_ingest',
                {'document_id': 'doc-2'},
                resource_key=document_ingest_resource_key('doc-2'),
                quota_actor='alice',
            )
        assert str(capacity_error.value) == QUEUE_CAPACITY_EXCEEDED_ERROR
        assert not isinstance(capacity_error.value, ActorQuotaExceededError)
    finally:
        queue.close()


def test_conflicting_active_resource_is_rejected_without_side_effects(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    hook_calls: list[str] = []
    try:
        first = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-1', 'allow_unresolved_pages': False},
            resource_key=document_ingest_resource_key('doc-1'),
        )
        with pytest.raises(ActiveResourceConflictError) as caught:
            queue.enqueue(
                'document_ingest',
                {'document_id': 'doc-1', 'allow_unresolved_pages': True},
                resource_key=document_ingest_resource_key('doc-1'),
                transaction_hook=lambda _connection: hook_calls.append('hook'),
            )

        assert caught.value.job_id == first.job_id
        assert hook_calls == []
        assert len(queue.list_jobs()) == 1
        assert [event.event_type for event in queue.list_events(first.job_id)] == ['enqueued']
    finally:
        queue.close()


def test_global_active_limit_is_atomic_across_connections(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    setup = SQLiteJobQueue(database_path)
    setup.close()
    queue_a = SQLiteJobQueue(database_path, active_limit=1)
    queue_b = SQLiteJobQueue(database_path, active_limit=1)
    barrier = Barrier(2)

    def enqueue(queue: SQLiteJobQueue, document_id: str):
        barrier.wait(timeout=10)
        try:
            return queue.enqueue(
                'document_ingest',
                {'document_id': document_id},
                resource_key=document_ingest_resource_key(document_id),
            )
        except BaseException as error:  # noqa: BLE001 - returned for assertion
            return error

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(lambda pair: enqueue(*pair), [(queue_a, 'doc-a'), (queue_b, 'doc-b')])
            )
        successes = [result for result in results if not isinstance(result, BaseException)]
        failures = [result for result in results if isinstance(result, BaseException)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert isinstance(failures[0], QueueCapacityExceededError)
        assert queue_a.active_job_count() == 1
    finally:
        queue_a.close()
        queue_b.close()


def test_actor_active_limit_is_atomic_across_connections(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    setup = SQLiteJobQueue(database_path)
    setup.close()
    queue_a = SQLiteJobQueue(database_path, actor_active_limit=1)
    queue_b = SQLiteJobQueue(database_path, actor_active_limit=1)
    barrier = Barrier(2)

    def enqueue(queue: SQLiteJobQueue, document_id: str, actor: str):
        barrier.wait(timeout=10)
        try:
            return queue.enqueue(
                'document_ingest',
                {'document_id': document_id},
                resource_key=document_ingest_resource_key(document_id),
                quota_actor=actor,
            )
        except BaseException as error:  # noqa: BLE001 - returned for assertion
            return error

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda pair: enqueue(*pair),
                    [(queue_a, 'doc-a', 'alice'), (queue_b, 'doc-b', 'alice')],
                )
            )
        assert sum(not isinstance(result, BaseException) for result in results) == 1
        failure = next(result for result in results if isinstance(result, BaseException))
        assert isinstance(failure, ActorQuotaExceededError)
        assert str(failure) == ACTOR_QUOTA_EXCEEDED_ERROR
        assert queue_a.active_job_count(actor_subject='alice') == 1

        other_actor = queue_a.enqueue(
            'document_ingest',
            {'document_id': 'doc-c'},
            resource_key=document_ingest_resource_key('doc-c'),
            quota_actor='bob',
        )
        assert other_actor.actor_subject == 'bob'
    finally:
        queue_a.close()
        queue_b.close()


def test_legacy_unattributed_active_rows_count_only_towards_global_limit(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'), active_limit=3, actor_active_limit=1)
    try:
        legacy = queue.enqueue('document_ingest', {'document_id': 'legacy'})
        assert legacy.actor_subject is None
        alice = queue.enqueue(
            'document_ingest',
            {'document_id': 'alice-doc'},
            resource_key=document_ingest_resource_key('alice-doc'),
            quota_actor='alice',
        )
        assert alice.actor_subject == 'alice'
        with pytest.raises(ActorQuotaExceededError):
            queue.enqueue(
                'document_ingest',
                {'document_id': 'alice-doc-2'},
                resource_key=document_ingest_resource_key('alice-doc-2'),
                quota_actor='alice',
            )
        bob = queue.enqueue(
            'document_ingest',
            {'document_id': 'bob-doc'},
            resource_key=document_ingest_resource_key('bob-doc'),
            quota_actor='bob',
        )
        assert bob.actor_subject == 'bob'
        with pytest.raises(QueueCapacityExceededError):
            queue.enqueue(
                'document_ingest',
                {'document_id': 'carol-doc'},
                resource_key=document_ingest_resource_key('carol-doc'),
                quota_actor='carol',
            )
    finally:
        queue.close()


def test_quota_rejection_does_not_run_hooks_or_write_events(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'), active_limit=1)
    hook_calls: list[str] = []
    try:
        first = queue.enqueue('document_ingest', {'document_id': 'doc-1'})
        with pytest.raises(QueueCapacityExceededError):
            queue.enqueue(
                'document_ingest',
                {'document_id': 'doc-2'},
                transaction_hook=lambda _connection: hook_calls.append('hook'),
            )
        assert hook_calls == []
        assert len(queue.list_jobs()) == 1
        assert len(queue.list_events(first.job_id)) == 1
    finally:
        queue.close()


def test_pre_insert_guard_receives_transaction_and_rolls_back(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    observed: list[tuple[int, str]] = []
    try:

        def guard(connection: sqlite3.Connection, request_hash: str) -> None:
            count = connection.execute('SELECT COUNT(*) FROM business_jobs').fetchone()[0]
            observed.append((count, request_hash))
            raise ActiveResourceOverlapError()

        with pytest.raises(ActiveResourceOverlapError):
            queue.enqueue(
                'page_enrichment',
                {'document_id': 'doc-1', 'page_numbers': [1]},
                pre_insert_guard=guard,
            )
        assert len(observed) == 1
        assert observed[0][0] == 0
        assert len(observed[0][1]) == 64
        assert queue.list_jobs() == []
    finally:
        queue.close()


def test_concurrent_identical_enqueues_create_one_job(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    setup = SQLiteJobQueue(database_path)
    setup.close()
    queue_a = SQLiteJobQueue(database_path)
    queue_b = SQLiteJobQueue(database_path)
    barrier = Barrier(2)
    payload = {'document_id': 'doc-1', 'graph_scope': 'scope'}

    def enqueue(queue: SQLiteJobQueue):
        barrier.wait(timeout=10)
        return queue.enqueue(
            'document_ingest',
            payload,
            resource_key=document_ingest_resource_key('doc-1'),
            quota_actor='alice',
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(enqueue, queue) for queue in (queue_a, queue_b)]
            jobs = [future.result(timeout=15) for future in futures]
        assert jobs[0].job_id == jobs[1].job_id
        assert len(queue_a.list_jobs()) == 1
        assert [event.event_type for event in queue_a.list_events(jobs[0].job_id)] == ['enqueued']
    finally:
        queue_a.close()
        queue_b.close()


def test_retry_wait_resource_replays_and_blocks_new_work(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    payload = {'document_id': 'doc-1', 'page_numbers': [1, 2]}
    resource_key = page_enrichment_resource_key('doc-1', [1, 2])
    try:
        first = queue.enqueue('page_enrichment', payload, resource_key=resource_key)
        claimed = queue.claim_next('worker-1')
        assert claimed is not None and claimed.job_id == first.job_id
        assert claimed.lease_token is not None
        queue.fail(first.job_id, claimed.lease_token, 'transient failure', retryable=True)
        assert queue.get(first.job_id).status is JobStatus.RETRY_WAIT

        replay = queue.enqueue('page_enrichment', payload, resource_key=resource_key)
        assert replay.job_id == first.job_id
        with pytest.raises(ActiveResourceConflictError):
            queue.enqueue(
                'page_enrichment',
                {**payload, 'model_id': 'other-model'},
                resource_key=resource_key,
            )
        assert len(queue.list_jobs()) == 1
    finally:
        queue.close()


def test_expired_lease_is_reclaimed_without_a_new_active_duplicate(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    past = datetime(2000, 1, 1, tzinfo=UTC)
    try:
        job = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-1'},
            resource_key=document_ingest_resource_key('doc-1'),
            now=past,
        )
        claimed = queue.claim_next('worker-1', lease_seconds=1, now=past)
        assert claimed is not None and claimed.job_id == job.job_id
        reclaimed = queue.claim_next('worker-2')
        assert reclaimed is not None and reclaimed.job_id == job.job_id
        assert reclaimed.lease_owner == 'worker-2'
        assert len(queue.list_jobs()) == 1
    finally:
        queue.close()


def test_queue_depth_aggregates_statuses_and_actor_usage(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        running = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, quota_actor='alice')
        retrying = queue.enqueue('document_ingest', {'document_id': 'doc-2'}, quota_actor='alice')
        queue.enqueue('document_ingest', {'document_id': 'doc-3'}, quota_actor='bob')
        claimed_running = queue.claim_next('worker-1')
        assert claimed_running is not None and claimed_running.job_id == running.job_id
        claimed_retrying = queue.claim_next('worker-2')
        assert claimed_retrying is not None and claimed_retrying.job_id == retrying.job_id
        assert claimed_retrying.lease_token is not None
        queue.fail(
            retrying.job_id,
            claimed_retrying.lease_token,
            'transient provider failure',
            retryable=True,
        )
        depth = queue.queue_depth()
        assert (depth.active, depth.queued, depth.running, depth.retry_wait) == (3, 1, 1, 1)
        assert queue.active_job_count(actor_subject='alice') == 2
        assert queue.active_job_count(actor_subject='bob') == 1
        assert queue.active_job_count() == 3
        assert queue.active_job_count(actor_subject='carol') == 0

        assert claimed_running.lease_token is not None
        queue.complete(running.job_id, claimed_running.lease_token)
        depth = queue.queue_depth()
        assert (depth.active, depth.queued, depth.running, depth.retry_wait) == (2, 1, 0, 1)
    finally:
        queue.close()


def _insert_raw_terminal_job(
    queue: SQLiteJobQueue,
    *,
    job_id: str,
    status: str = 'failed',
    payload: str = '{"malformed":',
    domain_reconciled: int = 0,
    available_at: str = '2000-01-01T00:00:00.000000+00:00',
) -> None:
    timestamp = '2000-01-01T00:00:00.000000+00:00'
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
            'raw-hash',
            status,
            0,
            1,
            0,
            None,
            None,
            None,
            domain_reconciled,
            None,
            None,
            None,
            None,
            None,
            0,
            available_at,
            timestamp,
            timestamp,
        ),
    )
    queue._connection.commit()


def test_queue_depth_oldest_claimable_waiting_age_uses_availability_boundary(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2100, 1, 1, tzinfo=UTC)
    try:
        job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=start)
        claimed = queue.claim_next('worker-1', lease_seconds=60, now=start)
        assert claimed is not None and claimed.lease_token is not None
        retrying = queue.fail(
            job.job_id,
            claimed.lease_token,
            'transient provider failure',
            retry_delay_seconds=30,
            now=start,
        )
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.available_at == start + timedelta(seconds=30)

        # Waiting work is claimable at exactly available_at, matching claim_next.
        edge = start + timedelta(seconds=30)
        assert (
            queue.queue_depth(
                now=edge - timedelta(microseconds=1)
            ).oldest_claimable_waiting_age_seconds
            is None
        )
        assert queue.queue_depth(now=edge).oldest_claimable_waiting_age_seconds == 0.0
        assert (
            queue.queue_depth(now=edge + timedelta(seconds=45)).oldest_claimable_waiting_age_seconds
            == 45.0
        )

        # A ready queued job is older than the delayed retry and becomes the minimum.
        ready = queue.enqueue(
            'document_ingest', {'document_id': 'doc-2'}, now=start + timedelta(seconds=10)
        )
        assert ready.available_at == start + timedelta(seconds=10)
        assert (
            queue.queue_depth(now=edge + timedelta(seconds=45)).oldest_claimable_waiting_age_seconds
            == 65.0
        )

        # Terminal and running work never contribute to the waiting age.
        for _ in range(2):
            claimed = queue.claim_next('worker-2', now=edge)
            assert claimed is not None and claimed.lease_token is not None
            queue.complete(claimed.job_id, claimed.lease_token, now=edge)
        assert (
            queue.queue_depth(now=edge + timedelta(seconds=45)).oldest_claimable_waiting_age_seconds
            is None
        )
    finally:
        queue.close()


def test_queue_depth_expired_running_leases_uses_claim_boundary(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2100, 1, 1, tzinfo=UTC)
    try:
        job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=start)
        claimed = queue.claim_next('worker-1', lease_seconds=60, now=start)
        assert claimed is not None and claimed.job_id == job.job_id

        before = start + timedelta(seconds=60) - timedelta(microseconds=1)
        assert queue.queue_depth(now=before).expired_running_leases == 0
        # At the exact expiry the lease is expired, the same boundary claim_next uses.
        at_boundary = start + timedelta(seconds=60)
        depth = queue.queue_depth(now=at_boundary)
        assert depth.expired_running_leases == 1
        assert depth.running == 1
        reclaimed = queue.claim_next('worker-2', lease_seconds=60, now=at_boundary)
        assert reclaimed is not None and reclaimed.job_id == job.job_id
    finally:
        queue.close()


def test_queue_depth_counts_unreconciled_terminal_rows_without_decoding_payloads(
    tmp_path,
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2100, 1, 1, tzinfo=UTC)
    try:
        job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=start)
        claimed = queue.claim_next('worker-1', lease_seconds=60, now=start)
        assert claimed is not None and claimed.lease_token is not None
        terminal = queue.complete(job.job_id, claimed.lease_token, result={'ok': True}, now=start)
        assert terminal.status is JobStatus.SUCCEEDED
        assert queue.queue_depth(now=start).unreconciled_terminal == 1

        queue.mark_domain_reconciled(job.job_id)
        assert queue.queue_depth(now=start).unreconciled_terminal == 0

        # Matching rows with malformed stored data are still counted; nothing decodes them.
        _insert_raw_terminal_job(queue, job_id='not-a-uuid')
        _insert_raw_terminal_job(
            queue, job_id='33333333-3333-3333-3333-333333333333', status='cancelled'
        )
        assert queue.queue_depth(now=start).unreconciled_terminal == 2

        # Retained reconciled terminal history stays out of the count.
        for index in range(200):
            _insert_raw_terminal_job(
                queue,
                job_id=f'00000000-0000-0000-0000-{index:012d}',
                status='succeeded',
                domain_reconciled=1,
            )
        assert queue.queue_depth(now=start).unreconciled_terminal == 2
    finally:
        queue.close()


def _query_plan(queue: SQLiteJobQueue, sql: str, parameters: tuple[Any, ...]) -> str:
    rows = queue._connection.execute(f'EXPLAIN QUERY PLAN {sql}', parameters).fetchall()
    return ' '.join(row['detail'] for row in rows)


def test_queue_depth_reads_use_active_scope_and_unreconciled_index(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    start = datetime(2100, 1, 1, tzinfo=UTC)
    try:
        statements: list[str] = []
        queue._connection.set_trace_callback(statements.append)
        try:
            queue.queue_depth(now=start)
        finally:
            queue._connection.set_trace_callback(None)

        active_sql = next(statement for statement in statements if 'GROUP BY status' in statement)
        assert 'WHERE status IN' in active_sql

        signals_sql = next(
            statement for statement in statements if 'unreconciled_terminal' in statement
        )
        assert 'payload' not in signals_sql

        current = '2100-01-01T00:00:00.000000+00:00'
        assert 'business_jobs_ready' in _query_plan(
            queue,
            'SELECT MIN(available_at) FROM business_jobs '
            'WHERE status IN (?, ?) AND available_at <= ?',
            ('queued', 'retry_wait', current),
        )
        assert 'business_jobs_expired_lease' in _query_plan(
            queue,
            'SELECT COUNT(*) FROM business_jobs WHERE status = ? AND lease_expires_at <= ?',
            ('running', current),
        )
        assert 'business_jobs_unreconciled' in _query_plan(
            queue,
            'SELECT COUNT(*) FROM business_jobs '
            'WHERE domain_reconciled = 0 AND status IN (?, ?, ?)',
            ('succeeded', 'failed', 'cancelled'),
        )
    finally:
        queue.close()


def test_existing_database_gains_unreconciled_index_on_reopen(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    start = datetime(2100, 1, 1, tzinfo=UTC)
    queue = SQLiteJobQueue(database_path)
    queued = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=start)
    queue._connection.execute('DROP INDEX business_jobs_unreconciled')
    queue._connection.commit()
    queue.close()

    reopened = SQLiteJobQueue(database_path)
    try:
        indexes = {
            row['name'] for row in reopened._connection.execute('PRAGMA index_list(business_jobs)')
        }
        assert 'business_jobs_unreconciled' in indexes
        depth = reopened.queue_depth(now=start)
        assert (depth.active, depth.queued, depth.unreconciled_terminal) == (1, 1, 0)
        assert reopened.get(queued.job_id).status is JobStatus.QUEUED
    finally:
        reopened.close()


def test_migration_backfills_document_resource_keys_without_destructive_changes(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    ingest_payload = {'document_id': 'doc-1', 'graph_scope': 'scope', 'corpus_id': 'corpus'}
    page_payload = {'document_id': 'doc-1', 'page_numbers': [2, 1]}
    terminal = queue.enqueue('page_enrichment', {'document_id': 'doc-1', 'page_numbers': [9]})
    terminal_claim = queue.claim_next('terminal-worker')
    assert terminal_claim is not None and terminal_claim.job_id == terminal.job_id
    assert terminal_claim.lease_token is not None
    queue.complete(terminal.job_id, terminal_claim.lease_token, result={'ok': True})
    ingest = queue.enqueue('document_ingest', ingest_payload)
    page = queue.enqueue('page_enrichment', page_payload)
    queue.close()

    duplicate_id = '44444444-4444-4444-4444-444444444444'
    with sqlite3.connect(database_path) as connection:
        _drop_v2_migration(connection)
        _insert_legacy_job(
            connection,
            job_id=duplicate_id,
            job_type='document_ingest',
            payload=ingest_payload,
            request_hash='legacy-duplicate-hash',
            status='running',
            created_at='2099-01-02T00:00:00.000000+00:00',
            lease_owner='legacy-worker',
            lease_token='legacy-token',
            lease_expires_at='2099-01-02T01:00:00.000000+00:00',
        )
        connection.commit()

    reopened = SQLiteJobQueue(database_path)
    try:
        canonical = reopened.get(ingest.job_id)
        duplicate = reopened.get(duplicate_id)
        page_job = reopened.get(page.job_id)
        terminal_job = reopened.get(terminal.job_id)
        assert canonical.resource_key == document_ingest_resource_key('doc-1')
        assert duplicate.resource_key is not None
        assert duplicate.resource_key != canonical.resource_key
        assert duplicate.resource_key.startswith(document_ingest_resource_key('doc-1'))
        assert page_job.resource_key == page_enrichment_resource_key('doc-1', [1, 2])
        assert terminal_job.resource_key == page_enrichment_resource_key('doc-1', [9])

        assert duplicate.status is JobStatus.RUNNING
        assert duplicate.lease_owner == 'legacy-worker'
        assert duplicate.lease_token == 'legacy-token'
        assert duplicate.lease_expires_at is not None
        assert duplicate.error is None and duplicate.result is None
        assert duplicate.domain_reconciled is False

        replay = reopened.enqueue(
            'document_ingest',
            ingest_payload,
            resource_key=document_ingest_resource_key('doc-1'),
        )
        assert replay.job_id == ingest.job_id
        page_replay = reopened.enqueue(
            'page_enrichment',
            page_payload,
            resource_key=page_enrichment_resource_key('doc-1', [1, 2]),
        )
        assert page_replay.job_id == page.job_id
        with pytest.raises(ActiveResourceConflictError):
            reopened.enqueue(
                'document_ingest',
                {**ingest_payload, 'allow_unresolved_pages': True},
                resource_key=document_ingest_resource_key('doc-1'),
            )
        with pytest.raises(ActiveResourceConflictError):
            reopened.enqueue(
                'page_enrichment',
                {'document_id': 'doc-1', 'page_numbers': [1, 2], 'model_id': 'other-model'},
                resource_key=page_enrichment_resource_key('doc-1', [1, 2]),
            )
        assert len(reopened.list_jobs()) == 4
        assert (
            reopened._connection.execute(
                'SELECT COUNT(*) FROM business_job_queue_migrations '
                "WHERE migration = 'resource_key_backfill_v2'"
            ).fetchone()[0]
            == 1
        )
    finally:
        reopened.close()


def test_migration_respects_existing_resource_keys_and_runs_once(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    existing = queue.enqueue(
        'page_enrichment',
        {'document_id': 'doc-1', 'page_numbers': [1]},
        resource_key=page_enrichment_resource_key('doc-1', [1]),
    )
    queue.close()
    legacy_id = '55555555-5555-5555-5555-555555555555'
    with sqlite3.connect(database_path) as connection:
        _drop_v2_migration(connection)
        _insert_legacy_job(
            connection,
            job_id=legacy_id,
            job_type='page_enrichment',
            payload={'document_id': 'doc-1', 'page_numbers': [1]},
            request_hash='legacy-hash',
            status='queued',
            created_at='2099-01-01T00:00:00.000000+00:00',
        )
        connection.commit()

    reopened = SQLiteJobQueue(database_path)
    try:
        assert reopened.get(existing.job_id).resource_key == page_enrichment_resource_key(
            'doc-1', [1]
        )
        legacy = reopened.get(legacy_id)
        assert legacy.resource_key is not None
        assert legacy.resource_key != page_enrichment_resource_key('doc-1', [1])
        assert legacy.status is JobStatus.QUEUED
        snapshot = _job_snapshot(reopened, legacy_id)
    finally:
        reopened.close()

    second_open = SQLiteJobQueue(database_path)
    try:
        assert _job_snapshot(second_open, legacy_id) == snapshot
    finally:
        second_open.close()


def test_legacy_duplicate_activity_survives_canonical_terminal_transition(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    setup = SQLiteJobQueue(database_path)
    setup.close()
    payload = {'document_id': 'doc-1', 'graph_scope': 'scope', 'corpus_id': 'corpus'}
    canonical_id = '66666666-6666-6666-6666-666666666666'
    duplicate_id = '77777777-7777-7777-7777-777777777777'
    with sqlite3.connect(database_path) as connection:
        _drop_v2_migration(connection)
        _drop_v3_migration(connection)
        _insert_legacy_job(
            connection,
            job_id=canonical_id,
            job_type='document_ingest',
            payload=payload,
            request_hash='canonical-different-request',
            status='queued',
            created_at='2099-01-01T00:00:00.000000+00:00',
        )
        _insert_legacy_job(
            connection,
            job_id=duplicate_id,
            job_type='document_ingest',
            payload=payload,
            request_hash=_request_hash('document_ingest', payload),
            status='running',
            created_at='2099-01-02T00:00:00.000000+00:00',
            lease_owner='legacy-worker',
            lease_token='legacy-token',
            lease_expires_at='2099-01-03T00:00:00.000000+00:00',
        )
        connection.commit()

    queue = SQLiteJobQueue(database_path)
    try:
        native_key = document_ingest_resource_key('doc-1')
        assert queue.get(canonical_id).resource_key == native_key
        duplicate = queue.get(duplicate_id)
        assert duplicate.resource_key is not None
        assert duplicate.resource_key != native_key
        assert (
            queue._connection.execute(
                'SELECT resource_identity FROM business_jobs WHERE job_id = ?', (duplicate_id,)
            ).fetchone()[0]
            == native_key
        )
        duplicate_snapshot = _job_snapshot(queue, duplicate_id)

        queue.request_cancel(canonical_id)
        assert queue.get(canonical_id).status is JobStatus.CANCELLED

        replay = queue.enqueue('document_ingest', payload, resource_key=native_key)
        assert str(replay.job_id) == duplicate_id
        assert _job_snapshot(queue, duplicate_id) == duplicate_snapshot

        with pytest.raises(ActiveResourceConflictError) as caught:
            queue.enqueue(
                'document_ingest',
                {**payload, 'allow_unresolved_pages': True},
                resource_key=native_key,
            )
        assert str(caught.value.job_id) == duplicate_id
        assert len(queue.list_jobs()) == 2

        queue.fail(duplicate_id, 'legacy-token', 'legacy duplicate finished', retryable=False)
        fresh = queue.enqueue('document_ingest', payload, resource_key=native_key)
        assert str(fresh.job_id) != duplicate_id
        assert len(queue.list_jobs()) == 3
    finally:
        queue.close()


def test_explicit_keys_bind_to_active_job_and_replay_after_terminal(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        payload = {'document_id': 'doc-1', 'graph_scope': 'scope'}
        resource_key = document_ingest_resource_key('doc-1')
        first = queue.enqueue('document_ingest', payload, resource_key=resource_key)
        assert first.idempotency_key is None

        bound = queue.enqueue(
            'document_ingest',
            payload,
            resource_key=resource_key,
            idempotency_key='retry-key',
        )
        assert bound.job_id == first.job_id
        assert queue.get(first.job_id).idempotency_key == 'retry-key'

        aliased = queue.enqueue(
            'document_ingest',
            payload,
            resource_key=resource_key,
            idempotency_key='other-key',
        )
        assert aliased.job_id == first.job_id
        assert len(queue.list_jobs()) == 1

        queue.request_cancel(first.job_id)
        assert queue.get(first.job_id).status is JobStatus.CANCELLED
        for key in ('retry-key', 'other-key'):
            replay = queue.enqueue(
                'document_ingest',
                payload,
                resource_key=resource_key,
                idempotency_key=key,
            )
            assert replay.job_id == first.job_id
        assert len(queue.list_jobs()) == 1
    finally:
        queue.close()


def test_extra_idempotency_aliases_are_bounded_and_never_evicted(tmp_path) -> None:
    database_path = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database_path)
    payload = {'document_id': 'doc-1', 'graph_scope': 'scope'}
    resource_key = document_ingest_resource_key('doc-1')
    try:
        first = queue.enqueue(
            'document_ingest', payload, resource_key=resource_key, idempotency_key='key-0'
        )
        bound_keys = ['key-0']
        for index in range(1, MAX_IDEMPOTENCY_ALIASES_PER_JOB + 1):
            key = f'key-{index}'
            replay = queue.enqueue(
                'document_ingest', payload, resource_key=resource_key, idempotency_key=key
            )
            assert replay.job_id == first.job_id
            bound_keys.append(key)

        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'document_ingest',
                payload,
                resource_key=resource_key,
                idempotency_key='overflow-key',
            )
        with pytest.raises(IdempotencyConflictError):
            # An alias is a global key binding, not a per-resource hint.
            queue.enqueue('document_ingest', {'document_id': 'doc-2'}, idempotency_key='key-1')
        assert len(queue.list_jobs()) == 1
    finally:
        queue.close()

    reopened = SQLiteJobQueue(database_path)
    try:
        reopened.request_cancel(first.job_id)
        for key in bound_keys:
            assert (
                reopened.enqueue(
                    'document_ingest', payload, resource_key=resource_key, idempotency_key=key
                ).job_id
                == first.job_id
            )
        assert len(reopened.list_jobs()) == 1
    finally:
        reopened.close()


def test_legacy_page_order_request_hash_replays_when_pinned_fields_match(tmp_path) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    payload = {
        'document_id': 'doc-1',
        'graph_scope': 'scope',
        'corpus_id': 'corpus',
        'page_numbers': [2, 1],
        'base_url': 'https://provider.example/v1',
        'model_id': 'model-1',
        'provider_config_fingerprint': 'f' * 64,
    }
    legacy_identity = {
        'document_id': 'doc-1',
        'graph_scope': 'scope',
        'corpus_id': 'corpus',
        'page_numbers': [2, 1],
        'model_id': 'model-1',
        'base_url': 'https://provider.example/v1',
    }
    normalized_identity = {**legacy_identity, 'page_numbers': [1, 2]}
    normalized_payload = {**payload, 'page_numbers': [1, 2]}
    resource_key = page_enrichment_resource_key('doc-1', [1, 2])
    try:
        legacy = queue.enqueue(
            'page_enrichment',
            payload,
            idempotency_key='legacy-key',
            resource_key=resource_key,
            request_identity_payload=legacy_identity,
        )
        replay = queue.enqueue(
            'page_enrichment',
            normalized_payload,
            idempotency_key='legacy-key',
            resource_key=resource_key,
            request_identity_payload=normalized_identity,
        )
        assert replay.job_id == legacy.job_id

        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'other_job_type',
                normalized_payload,
                idempotency_key='legacy-key',
                request_identity_payload=normalized_identity,
            )

        with pytest.raises(ActiveResourceConflictError):
            # An unkeyed retry has no request identity to verify the historical
            # page order, so it keeps the fixed conflict instead of guessing.
            queue.enqueue('page_enrichment', normalized_payload, resource_key=resource_key)

        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'page_enrichment',
                {**normalized_payload, 'model_id': 'other-model'},
                idempotency_key='legacy-key',
                resource_key=resource_key,
                request_identity_payload={**normalized_identity, 'model_id': 'other-model'},
            )
        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'page_enrichment',
                normalized_payload,
                idempotency_key='legacy-key',
                resource_key=resource_key,
                request_identity_payload={
                    **normalized_identity,
                    'base_url': 'https://other.example/v1',
                },
            )
        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'page_enrichment',
                {**normalized_payload, 'page_numbers': [1, 3]},
                idempotency_key='legacy-key',
                resource_key=page_enrichment_resource_key('doc-1', [1, 3]),
                request_identity_payload={**normalized_identity, 'page_numbers': [1, 3]},
            )
        with pytest.raises(ActiveResourceConflictError):
            queue.enqueue(
                'page_enrichment',
                {**normalized_payload, 'model_id': 'other-model'},
                resource_key=resource_key,
                request_identity_payload={**normalized_identity, 'model_id': 'other-model'},
            )
        assert len(queue.list_jobs()) == 1
    finally:
        queue.close()
