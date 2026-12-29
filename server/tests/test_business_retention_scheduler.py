"""Scheduled retention and export-artifact cleanup in the business API owner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest

import graph_service.business_app as business_app_module
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.retention import (
    BusinessRetention,
    RetentionPolicy,
    available_retention_kinds,
)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=180)


def _iso(value: datetime) -> str:
    return value.isoformat()


def _insert_terminal_job(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    status: str = 'succeeded',
    reconciled: int = 1,
    updated_at: datetime = OLD,
    idempotency_key: str | None = None,
    job_type: str = 'document_ingest',
    payload: dict[str, object] | None = None,
) -> str:
    timestamp = _iso(updated_at)
    connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, '
        'resource_key, actor_subject, lease_owner, lease_token, lease_expires_at, '
        'cancellation_requested, available_at, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, 0, 3, 100, NULL, NULL, NULL, ?, ?, NULL, NULL, '
        'NULL, NULL, NULL, 0, ?, ?, ?)',
        (
            job_id,
            job_type,
            json.dumps(payload or {'document_id': 'scheduled-doc'}),
            'request-hash',
            status,
            reconciled,
            idempotency_key,
            timestamp,
            timestamp,
            timestamp,
        ),
    )
    return job_id


def _insert_alias(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    key: str,
    created_at: datetime = OLD,
    actor_subject: str | None = None,
    job_type: str = 'document_ingest',
) -> None:
    connection.execute(
        'INSERT INTO business_job_idempotency_aliases '
        '(idempotency_key, actor_subject, job_type, job_id, created_at) '
        'VALUES (?, ?, ?, ?, ?)',
        (key, actor_subject, job_type, job_id, _iso(created_at)),
    )


def _manifest_kwargs(**overrides):
    kwargs = {
        'actor': 'scheduled-exporter',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v4',
        'sample_ids': ['sample-1'],
        'filters': {},
        'graph_scopes': {'graph-a'},
        'corpus_ids': {'corpus-a'},
        'source_document_ids': {'document-a'},
        'source_document_versions': [],
        'scenario_snapshot_versions': {'scenario-a:1'},
        'scenario_snapshot_hashes': [],
        'template_versions': {'template-a:1'},
        'code_version': 'test-version',
        'validation': {'passed': True},
        'file_name': 'dataset.jsonl',
        'media_type': 'application/x-ndjson',
        'content': b'{"instruction":"q","output":"a"}\n',
    }
    kwargs.update(overrides)
    return kwargs


def _create_expired_export(repository: BusinessRepository) -> DatasetExportManifest:
    exports = DatasetExportRepository(repository)
    kwargs = _manifest_kwargs()
    manifest = new_export_manifest(**kwargs).model_copy(
        update={'expires_at': datetime.now(UTC) - timedelta(seconds=1)}
    )
    return exports.create(manifest, kwargs['content'])


def _create_old_archived_export(repository: BusinessRepository) -> DatasetExportManifest:
    exports = DatasetExportRepository(repository)
    kwargs = _manifest_kwargs(sample_ids=['sample-archived'])
    manifest = new_export_manifest(**kwargs).model_copy(
        update={'expires_at': datetime.now(UTC) - timedelta(seconds=1)}
    )
    stored = exports.create(manifest, kwargs['content'])
    exports.purge_expired()
    repository._connection.execute(
        'UPDATE dataset_exports SET archived_at = ? WHERE export_id = ?',
        (_iso(datetime.now(UTC) - timedelta(days=400)), str(stored.export_id)),
    )
    repository._connection.commit()
    return stored


async def _wait_until(predicate, *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError('condition was not met before timeout')
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_scheduled_loop_sweeps_terminal_jobs_and_export_artifacts_until_cancelled(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'scheduled-retention.db')
    queue = SQLiteJobQueue(database_path)
    repository = BusinessRepository(database_path)
    archive_dir = tmp_path / 'retention-archive'
    settings = SimpleNamespace(
        business_retention_archive_path=str(archive_dir),
        business_job_retention_days=90,
        business_job_event_retention_days=90,
        business_export_manifest_retention_days=365,
        business_session_retention_days=30,
        business_retention_batch_size=50,
        business_retention_max_batches=5,
    )
    try:
        connection = queue._connection
        old_job = _insert_terminal_job(connection, job_id='scheduled-old-job')
        _insert_alias(connection, job_id=old_job, key='scheduled-old-alias')
        connection.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
            "VALUES (?, 'enqueued', 'succeeded', NULL, 0, 0, NULL, ?)",
            (old_job, _iso(OLD)),
        )
        connection.commit()
        expired = _create_expired_export(repository)
        archived = _create_old_archived_export(repository)

        task = asyncio.create_task(
            business_app_module._export_expiry_cleanup_loop(
                repository,
                interval_seconds=0.01,
                settings=settings,
            )
        )
        try:
            await _wait_until(
                lambda: repository._connection.execute(
                    'SELECT 1 FROM business_jobs WHERE job_id = ?', (old_job,)
                ).fetchone()
                is None
            )
            await _wait_until(
                lambda: repository._connection.execute(
                    'SELECT 1 FROM dataset_exports WHERE export_id = ?',
                    (str(archived.export_id),),
                ).fetchone()
                is None
            )
            assert not task.done()
            expired_row = repository._connection.execute(
                'SELECT content, payload FROM dataset_exports WHERE export_id = ?',
                (str(expired.export_id),),
            ).fetchone()
            assert expired_row is not None
            assert bytes(expired_row['content']) == b''
            assert (
                DatasetExportManifest.model_validate_json(expired_row['payload']).archived_at
                is not None
            )
            assert list(archive_dir.glob('*.jsonl'))
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_scheduled_loop_retries_both_purge_and_retention_after_transient_failure(
    tmp_path, monkeypatch
) -> None:
    database_path = str(tmp_path / 'scheduled-retry.db')
    queue = SQLiteJobQueue(database_path)
    repository = BusinessRepository(database_path)
    settings = SimpleNamespace(business_retention_archive_path=str(tmp_path / 'archive'))
    purge_calls: list[int] = []
    retention_calls: list[int] = []
    real_exports = business_app_module.DatasetExportRepository
    real_retention = business_app_module.BusinessRetention

    class FlakyExports:
        def __init__(self, repository_argument):
            self.inner = real_exports(repository_argument)

        def purge_expired(self):
            purge_calls.append(1)
            if len(purge_calls) == 1:
                raise RuntimeError('transient export purge failure')
            return self.inner.purge_expired()

    class FlakyRetention:
        def __init__(self, repository_argument, **kwargs):
            self.inner = real_retention(repository_argument, **kwargs)

        def run(self, **kwargs):
            retention_calls.append(1)
            if len(retention_calls) == 1:
                raise RuntimeError('transient retention failure')
            return self.inner.run(**kwargs)

    try:
        connection = queue._connection
        old_job = _insert_terminal_job(connection, job_id='retry-old-job')
        _insert_alias(connection, job_id=old_job, key='retry-old-alias')
        connection.commit()
        monkeypatch.setattr(business_app_module, 'DatasetExportRepository', FlakyExports)
        monkeypatch.setattr(business_app_module, 'BusinessRetention', FlakyRetention)

        task = asyncio.create_task(
            business_app_module._export_expiry_cleanup_loop(
                repository, interval_seconds=0.01, settings=settings
            )
        )
        try:
            await _wait_until(
                lambda: len(purge_calls) >= 2
                and len(retention_calls) >= 2
                and repository._connection.execute(
                    'SELECT 1 FROM business_jobs WHERE job_id = ?', (old_job,)
                ).fetchone()
                is None
            )
            assert not task.done()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        repository.close()
        queue.close()


def test_scheduled_retention_keeps_queue_inflight_unreconciled_and_active_keys(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'scheduled-active.db')
    queue = SQLiteJobQueue(database_path)
    repository = BusinessRepository(database_path)
    try:
        active = queue.enqueue(
            'document_ingest',
            {'document_id': 'active-doc'},
            idempotency_key='active-key',
            resource_key='active-resource',
            now=OLD,
        )
        bound = queue.enqueue(
            'document_ingest',
            {'document_id': 'active-doc'},
            idempotency_key='active-alias',
            resource_key='active-resource',
            now=OLD,
        )
        assert bound.job_id == active.job_id
        connection = queue._connection
        connection.execute(
            'UPDATE business_jobs SET created_at = ?, updated_at = ?, available_at = ? '
            'WHERE job_id = ?',
            (_iso(OLD), _iso(OLD), _iso(OLD), str(active.job_id)),
        )
        connection.execute(
            'UPDATE business_job_idempotency_aliases SET created_at = ? WHERE job_id = ?',
            (_iso(OLD), str(active.job_id)),
        )
        unreconciled = _insert_terminal_job(
            connection,
            job_id=str(uuid5(NAMESPACE_URL, 'unreconciled-old-job')),
            status='failed',
            reconciled=0,
        )
        reconciled = _insert_terminal_job(
            connection,
            job_id=str(uuid5(NAMESPACE_URL, 'reconciled-old-job')),
            status='cancelled',
            reconciled=1,
        )
        connection.commit()

        report = business_app_module._run_scheduled_retention(
            repository,
            policy=RetentionPolicy(batch_size=10, max_batches=2),
            archive_dir=tmp_path / 'archive',
        )
        assert report is not None
        assert report.results['terminal_jobs'].cleared == 1
        connection = queue._connection
        assert (
            connection.execute(
                'SELECT 1 FROM business_jobs WHERE job_id = ?', (reconciled,)
            ).fetchone()
            is None
        )
        assert connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (unreconciled,)
        ).fetchone()
        assert connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (str(active.job_id),)
        ).fetchone()

        assert (
            queue.enqueue(
                'document_ingest',
                {'document_id': 'active-doc'},
                idempotency_key='active-key',
                resource_key='active-resource',
                now=OLD,
            ).job_id
            == active.job_id
        )
        assert (
            queue.enqueue(
                'document_ingest',
                {'document_id': 'active-doc'},
                idempotency_key='active-alias',
                resource_key='active-resource',
                now=OLD,
            ).job_id
            == active.job_id
        )
        claimed = queue.claim_next('restarted-worker', lease_seconds=60, now=OLD)
        assert claimed is not None and claimed.job_id == active.job_id
        assert claimed.status is JobStatus.RUNNING
        # Worker reconciliation after restart still owns the unreconciled row.
        reconciled_after = queue.mark_domain_reconciled(unreconciled)
        assert reconciled_after.domain_reconciled is True
    finally:
        repository.close()
        queue.close()


def test_scheduled_retention_concurrent_replicas_archive_each_job_once(tmp_path) -> None:
    database_path = str(tmp_path / 'scheduled-concurrent.db')
    setup_queue = SQLiteJobQueue(database_path)
    first_repository = BusinessRepository(database_path)
    second_repository = BusinessRepository(database_path)
    archive_dir = tmp_path / 'archive'
    try:
        connection = setup_queue._connection
        job_ids = []
        for index in range(6):
            job_id = _insert_terminal_job(
                connection,
                job_id=f'scheduled-concurrent-{index}',
                updated_at=OLD + timedelta(seconds=index),
                idempotency_key=f'scheduled-concurrent-key-{index}',
            )
            _insert_alias(connection, job_id=job_id, key=f'scheduled-concurrent-alias-{index}')
            job_ids.append(job_id)
        connection.commit()
        barrier = Barrier(2)
        policy = RetentionPolicy(batch_size=2, max_batches=2)

        def run(repository: BusinessRepository):
            barrier.wait()
            return business_app_module._run_scheduled_retention(
                repository, policy=policy, archive_dir=str(archive_dir)
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            reports = list(executor.map(run, (first_repository, second_repository)))

        cleared = 0
        archived_ids = []
        for report in reports:
            assert report is not None
            cleared += report.results['terminal_jobs'].cleared
            for archive_id in report.results['terminal_jobs'].archive_ids:
                archived_ids.extend(
                    record['job']['job_id']
                    for record in BusinessRetention(
                        first_repository, archive_dir=archive_dir
                    ).read_archive(archive_id)
                )
        assert cleared == len(job_ids)
        assert sorted(archived_ids) == sorted(job_ids)
        assert (
            first_repository._connection.execute('SELECT COUNT(*) FROM business_jobs').fetchone()[0]
            == 0
        )
    finally:
        second_repository.close()
        first_repository.close()
        setup_queue.close()


def test_scheduled_retention_skips_tables_not_created_yet(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'partial-schema.db'))
    archive_dir = tmp_path / 'not-created'
    try:
        assert available_retention_kinds(repository) == ('export_manifests',)
        report = business_app_module._run_scheduled_retention(
            repository,
            settings=SimpleNamespace(business_retention_archive_path=str(archive_dir)),
        )
        assert report is not None
        assert tuple(report.results) == ('export_manifests',)
        assert not archive_dir.exists()
    finally:
        repository.close()


def test_scheduled_maintenance_keeps_append_only_audit_chain(tmp_path) -> None:
    database_path = str(tmp_path / 'scheduled-audit.db')
    queue = SQLiteJobQueue(database_path)
    repository = BusinessRepository(database_path)
    try:
        repository.record_audit(
            actor='synthetic',
            action='synthetic_read',
            object_ref='/api/v1/objects/scheduled',
            method='GET',
            status_code=200,
        )
        connection = queue._connection
        _insert_terminal_job(connection, job_id='audit-scheduled-old')
        connection.commit()
        business_app_module._run_scheduled_retention(
            repository,
            policy=RetentionPolicy(),
            archive_dir=tmp_path / 'archive',
        )
        rows = repository._connection.execute(
            'SELECT * FROM audit_events ORDER BY event_id'
        ).fetchall()
        assert rows[0]['action'] == 'synthetic_read'
        previous_hash = ''
        for row in rows:
            assert row['previous_hash'] == previous_hash
            event = {
                'actor': row['actor'],
                'action': row['action'],
                'object_ref': row['object_ref'],
                'method': row['method'],
                'status_code': row['status_code'],
                'created_at': row['created_at'],
                'previous_hash': row['previous_hash'],
                'details': json.loads(row['details_json']),
            }
            assert (
                row['event_hash']
                == hashlib.sha256(
                    json.dumps(event, sort_keys=True, separators=(',', ':')).encode()
                ).hexdigest()
            )
            previous_hash = row['event_hash']
        assert any(row['action'] == 'business_retention_archived' for row in rows)
    finally:
        repository.close()
        queue.close()


def test_scheduled_retention_policy_uses_documented_settings() -> None:
    from graph_service.business.retention import policy_from_settings
    from graph_service.config import Settings

    settings = Settings(
        _env_file=None,
        LLM_API_KEY='test-key',
        business_job_retention_days=17,
        business_session_retention_days=5,
        business_job_event_retention_days=11,
        business_export_manifest_retention_days=23,
        business_retention_batch_size=7,
        business_retention_max_batches=2,
        business_retention_sweep_interval_seconds=42,
    )
    policy = policy_from_settings(settings)
    assert policy.job_retention == timedelta(days=17)
    assert policy.session_retention == timedelta(days=5)
    assert policy.job_event_retention == timedelta(days=11)
    assert policy.export_manifest_retention == timedelta(days=23)
    assert policy.batch_size == 7
    assert policy.max_batches == 2
    assert settings.business_retention_sweep_interval_seconds == 42
