from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from graph_service.business.jobs import (
    JobStatus,
    SQLiteJobQueue,
    StageArtifactRef,
)
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)


def _claim(
    queue: SQLiteJobQueue,
    worker_id: str,
    *,
    lease_seconds: float = 60,
    now: datetime | None = None,
):
    job = queue.claim_next(worker_id, lease_seconds=lease_seconds, now=now)
    assert job is not None
    assert job.lease_token is not None
    return job


def _token(job) -> str:
    assert job.lease_token is not None
    return job.lease_token


def _refs():
    input_ref = StageArtifactRef.for_json(
        name='input_snapshot',
        kind='job_input_snapshot',
        uri='artifact://inputs/snapshot-1.json',
        value={'document_id': 'doc-1', 'chunking_version': 'v1'},
    )
    output_ref = StageArtifactRef.for_bytes(
        name='chunk_summary',
        kind='stage_output',
        uri='artifact://outputs/summary-1.json',
        content=b'{"chunks":1}',
        media_type='application/json',
    )
    return input_ref, output_ref


def test_stage_artifacts_and_reproducibility_hashes_survive_reopen(tmp_path):
    database = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database)
    job = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-1', 'graph_scope': 'books'},
        now=START,
    )
    claimed = _claim(queue, 'worker-1', now=START)
    input_ref, output_ref = _refs()
    queue.update_progress(
        claimed.job_id,
        _token(claimed),
        stage='ingesting',
        progress=40,
        detail={'completed_chunks': 1},
        input_artifacts=[input_ref],
        output_artifacts=[output_ref],
        now=START + timedelta(seconds=1),
    )
    event = queue.list_events(job.job_id)[-1]
    assert event.input_artifacts == (input_ref,)
    assert event.output_artifacts == (output_ref,)
    assert event.input_snapshot_sha256 is not None
    assert event.output_snapshot_sha256 is not None
    assert event.reproducibility_sha256 is not None
    assert len(event.reproducibility_sha256) == 64
    assert queue.verify_stage_reproducibility(job.job_id, event.event_id) is True
    queue.close()

    reopened = SQLiteJobQueue(database)
    try:
        restored = reopened.list_events(job.job_id)[-1]
        assert restored == event
        assert reopened.verify_stage_reproducibility(job.job_id, restored.event_id) is True
    finally:
        reopened.close()


def test_stage_artifact_columns_are_immutable_and_tampering_is_detected(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        job = queue.enqueue(
            'page_enrichment',
            {'document_id': 'doc-1', 'graph_scope': 'books'},
            now=START,
        )
        claimed = _claim(queue, 'worker-1', now=START)
        input_ref, output_ref = _refs()
        queue.update_progress(
            claimed.job_id,
            _token(claimed),
            stage='page_enrichment',
            progress=25,
            detail={'page_number': 1},
            input_artifacts=[input_ref],
            output_artifacts=[output_ref],
            now=START + timedelta(seconds=1),
        )
        event = queue.list_events(job.job_id)[-1]
        assert queue.verify_stage_reproducibility(job.job_id, event.event_id) is True
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            queue._connection.execute(
                'UPDATE business_job_events SET output_artifacts = NULL WHERE event_id = ?',
                (event.event_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            queue._connection.execute(
                'UPDATE business_job_events SET reproducibility_sha256 = ? WHERE event_id = ?',
                ('0' * 64, event.event_id),
            )
        queue._connection.execute(
            'UPDATE business_job_events SET detail = ? WHERE event_id = ?',
            ('{"page_number":2}', event.event_id),
        )
        assert queue.verify_stage_reproducibility(job.job_id, event.event_id) is False
    finally:
        queue.close()


def test_legacy_job_event_rows_migrate_without_stage_artifacts(tmp_path):
    database = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database)
    job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=START)
    claimed = _claim(queue, 'worker-1', now=START)
    queue.close()
    timestamp = START.isoformat(timespec='microseconds')
    with sqlite3.connect(database) as legacy:
        legacy.execute('DROP TABLE business_job_events')
        legacy.execute(
            'CREATE TABLE business_job_events ('
            'event_id INTEGER PRIMARY KEY AUTOINCREMENT, '
            'job_id TEXT NOT NULL REFERENCES business_jobs(job_id), '
            'event_type TEXT NOT NULL, status TEXT NOT NULL, stage TEXT, '
            'progress INTEGER NOT NULL, attempt INTEGER NOT NULL, detail TEXT, '
            'occurred_at TEXT NOT NULL)'
        )
        legacy.execute(
            'DELETE FROM business_job_queue_migrations WHERE migration = ?',
            ('stage_artifact_columns_v1',),
        )
        legacy.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(job.job_id),
                'progress',
                'running',
                'ingesting',
                20,
                1,
                '{"legacy":true}',
                timestamp,
            ),
        )
        legacy.commit()
    migrated = SQLiteJobQueue(database)
    try:
        columns = {
            row['name']
            for row in migrated._connection.execute('PRAGMA table_info(business_job_events)')
        }
        assert {
            'input_artifacts',
            'output_artifacts',
            'input_snapshot_sha256',
            'output_snapshot_sha256',
            'reproducibility_sha256',
        } <= columns
        assert (
            migrated._connection.execute(
                'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
                ('stage_artifact_columns_v1',),
            ).fetchone()
            is not None
        )
        legacy_event = migrated.list_events(job.job_id)[0]
        assert legacy_event.event_type == 'progress'
        assert legacy_event.input_artifacts == ()
        assert legacy_event.output_artifacts == ()
        assert legacy_event.input_snapshot_sha256 is None
        assert legacy_event.output_snapshot_sha256 is None
        assert legacy_event.reproducibility_sha256 is None
        assert migrated.verify_stage_reproducibility(job.job_id, legacy_event.event_id) is False
        input_ref, output_ref = _refs()
        migrated.update_progress(
            claimed.job_id,
            _token(claimed),
            stage='ingesting',
            progress=40,
            detail={'completed_chunks': 1},
            input_artifacts=[input_ref],
            output_artifacts=[output_ref],
            now=START + timedelta(seconds=1),
        )
        new_event = migrated.list_events(job.job_id)[-1]
        assert new_event.reproducibility_sha256 is not None
        assert migrated.verify_stage_reproducibility(job.job_id, new_event.event_id) is True
    finally:
        migrated.close()
    reopened = SQLiteJobQueue(database)
    try:
        assert reopened.verify_stage_reproducibility(job.job_id, new_event.event_id) is True
        assert reopened.list_events(job.job_id)[0].reproducibility_sha256 is None
    finally:
        reopened.close()


def test_lease_recovery_preserves_attempt_artifacts_and_verification(tmp_path):
    database = str(tmp_path / 'jobs.db')
    queue = SQLiteJobQueue(database)
    job = queue.enqueue(
        'dataset_generation',
        {'task_id': 'task-1', 'graph_scope': 'books'},
        max_attempts=2,
        now=START,
    )
    first = _claim(queue, 'worker-1', lease_seconds=60, now=START)
    input_ref, output_ref = _refs()
    queue.update_progress(
        first.job_id,
        _token(first),
        stage='generating_questions',
        progress=30,
        detail={'completed_goals': 1},
        input_artifacts=[input_ref],
        output_artifacts=[output_ref],
        now=START + timedelta(seconds=1),
    )
    first_event = queue.list_events(job.job_id)[-1]
    assert queue.verify_stage_reproducibility(job.job_id, first_event.event_id) is True

    second = _claim(queue, 'worker-2', lease_seconds=60, now=START + timedelta(seconds=61))
    assert second.job_id == job.job_id
    assert second.attempt == 2
    assert second.lease_token != first.lease_token
    assert [event.event_type for event in queue.list_events(job.job_id)] == [
        'enqueued',
        'claimed',
        'progress',
        'lease_reclaimed',
    ]
    assert queue.verify_stage_reproducibility(job.job_id, first_event.event_id) is True

    queue.update_progress(
        second.job_id,
        _token(second),
        stage='generating_questions',
        progress=30,
        detail={'completed_goals': 1},
        input_artifacts=[input_ref],
        output_artifacts=[output_ref],
        now=START + timedelta(seconds=62),
    )
    second_event = queue.list_events(job.job_id)[-1]
    assert second_event.attempt == 2
    assert second_event.input_snapshot_sha256 == first_event.input_snapshot_sha256
    assert second_event.output_snapshot_sha256 == first_event.output_snapshot_sha256
    assert second_event.reproducibility_sha256 != first_event.reproducibility_sha256

    completed = queue.complete(
        second.job_id,
        _token(second),
        result={'task_id': 'task-1'},
        output_artifacts=[output_ref],
        now=START + timedelta(seconds=63),
    )
    assert completed.status is JobStatus.SUCCEEDED
    succeeded = queue.list_events(job.job_id)[-1]
    assert succeeded.output_artifacts == (output_ref,)
    assert queue.verify_stage_reproducibility(job.job_id, succeeded.event_id) is True
    queue.close()

    reopened = SQLiteJobQueue(database)
    try:
        for event in reopened.list_events(job.job_id):
            assert reopened.verify_stage_reproducibility(job.job_id, event.event_id) is True
    finally:
        reopened.close()


def test_retry_boundary_and_worker_progress_preserve_stage_artifacts(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, max_attempts=2, now=START)
    claimed = _claim(queue, 'worker-1', now=START)
    input_ref, output_ref = _refs()
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=SimpleNamespace(),
        document_store=SimpleNamespace(),
        settings=SimpleNamespace(business_worker_concurrency=1),
        worker_id='worker-1',
    )
    worker._update_progress(
        claimed,
        stage='ingesting',
        progress=10,
        detail={'completed_chunks': 0},
        input_artifacts=[input_ref],
        output_artifacts=[output_ref],
    )
    progress_event = queue.list_events(job.job_id)[-1]
    assert progress_event.input_artifacts == (input_ref,)
    assert progress_event.output_artifacts == (output_ref,)
    assert queue.verify_stage_reproducibility(job.job_id, progress_event.event_id) is True

    queue.fail(
        claimed.job_id,
        _token(claimed),
        'temporary provider failure',
        retryable=True,
        detail={'error_code': 'temporary'},
        input_artifacts=[input_ref],
        output_artifacts=[output_ref],
        now=START + timedelta(seconds=2),
    )
    retry_event = queue.list_events(job.job_id)[-1]
    assert retry_event.event_type == 'retry_scheduled'
    assert retry_event.input_artifacts == (input_ref,)
    assert retry_event.output_artifacts == (output_ref,)
    assert queue.verify_stage_reproducibility(job.job_id, retry_event.event_id) is True
    queue.close()


def test_stage_artifact_refs_validate_shape_and_unique_names(tmp_path):
    with pytest.raises(ValueError):
        StageArtifactRef(
            name='bad',
            kind='input',
            uri='artifact://bad',
            sha256='not-a-sha256',
        )
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        job = queue.enqueue('document_ingest', {'document_id': 'doc-1'}, now=START)
        claimed = _claim(queue, 'worker-1', now=START)
        input_ref, _ = _refs()
        with pytest.raises(ValueError, match='unique names'):
            queue.update_progress(
                claimed.job_id,
                _token(claimed),
                stage='ingesting',
                progress=10,
                input_artifacts=[input_ref, input_ref],
            )
        with pytest.raises(ValueError, match='sequence'):
            queue.update_progress(
                claimed.job_id,
                _token(claimed),
                stage='ingesting',
                progress=10,
                input_artifacts=input_ref,
            )
        assert [event.event_type for event in queue.list_events(job.job_id)] == [
            'enqueued',
            'claimed',
        ]
    finally:
        queue.close()
