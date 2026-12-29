"""Bounded retention, verified archival and restore for business operational data."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

import graph_service.business.retention as retention_module
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.retention import (
    BusinessRetention,
    RetentionPolicy,
    parse_timestamp,
)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
CUTOFF_30D = NOW - timedelta(days=30)
USER_ID = 'synthetic-retention-user'


def _iso(value: datetime) -> str:
    return value.isoformat()


def _session_store(repository: BusinessRepository) -> BusinessUserStore:
    """Create the account/session schema on the repository connection."""

    return BusinessUserStore(repository.database_path, audit_repository=repository)


def _insert_user(connection: sqlite3.Connection, user_id: str = USER_ID) -> None:
    now = _iso(NOW - timedelta(days=400))
    connection.execute(
        'INSERT INTO business_users '
        '(user_id, username, username_key, password_hash, roles_json, corpus_ids_json, '
        'graph_scopes_json, is_active, created_at, updated_at) '
        "VALUES (?, ?, ?, 'synthetic-hash', '[\"read_only\"]', NULL, NULL, 1, ?, ?)",
        (user_id, f'user-{user_id}', f'user-{user_id}', now, now),
    )


def _insert_session(
    connection: sqlite3.Connection,
    *,
    expires_at: str,
    revoked_at: str | None = None,
    user_id: str = USER_ID,
    token_hash: str | None = None,
) -> str:
    token_hash = token_hash or uuid4().hex
    connection.execute(
        'INSERT INTO business_sessions '
        '(token_hash, session_id, user_id, created_at, expires_at, revoked_at) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (
            token_hash,
            uuid4().hex,
            user_id,
            _iso(NOW - timedelta(days=60)),
            expires_at,
            revoked_at,
        ),
    )
    return token_hash


def _session_hashes(connection: sqlite3.Connection) -> set[str]:
    return {
        row['token_hash']
        for row in connection.execute('SELECT token_hash FROM business_sessions').fetchall()
    }


_JOB_UUIDS: dict[str, str] = {}


def _job_id(label: str) -> str:
    if label not in _JOB_UUIDS:
        _JOB_UUIDS[label] = str(uuid5(NAMESPACE_URL, label))
    return _JOB_UUIDS[label]


def _insert_job(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    status: str,
    reconciled: int,
    updated_at: datetime,
) -> None:
    job_id = _job_id(job_id)
    timestamp = _iso(updated_at)
    connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, '
        'resource_key, actor_subject, lease_owner, lease_token, lease_expires_at, '
        'cancellation_requested, available_at, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, 0, 3, 100, NULL, NULL, ?, ?, NULL, NULL, NULL, '
        'NULL, NULL, NULL, 0, ?, ?, ?)',
        (
            job_id,
            'dataset_generation',
            json.dumps({'task_id': job_id}),
            'request-hash',
            status,
            json.dumps({'task_id': job_id}),
            reconciled,
            timestamp,
            timestamp,
            timestamp,
        ),
    )


def _insert_event(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    occurred_at: datetime,
    event_type: str = 'progress',
    status: str = 'succeeded',
) -> int:
    job_id = _job_id(job_id)
    cursor = connection.execute(
        'INSERT INTO business_job_events '
        '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
        'VALUES (?, ?, ?, NULL, 100, 1, NULL, ?)',
        (job_id, event_type, status, _iso(occurred_at)),
    )
    return int(cursor.lastrowid or 0)


def _event_ids(connection: sqlite3.Connection, job_id: str) -> list[int]:
    job_id = _job_id(job_id)
    return [
        row['event_id']
        for row in connection.execute(
            'SELECT event_id FROM business_job_events WHERE job_id = ? ORDER BY event_id',
            (job_id,),
        ).fetchall()
    ]


def _manifest_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'actor': 'exporter-a',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v1',
        'sample_ids': ['sample-1'],
        'filters': {'task_id': 'task-1'},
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
        'content': b'{"instruction":"question","output":"answer"}\n',
    }
    kwargs.update(overrides)
    return kwargs


def _create_export(exports: DatasetExportRepository, **overrides: Any) -> DatasetExportManifest:
    kwargs = _manifest_kwargs(**overrides)
    manifest = new_export_manifest(**kwargs)
    return exports.create(manifest, kwargs['content'])


def _export_row(repository: BusinessRepository, export_id: Any) -> sqlite3.Row:
    row = repository._connection.execute(
        'SELECT export_id, created_at, payload, content, archived_at '
        'FROM dataset_exports WHERE export_id = ?',
        (str(export_id),),
    ).fetchone()
    assert row is not None
    return row


def _age_export(repository: BusinessRepository, export_id: Any, *, archived_days: int) -> None:
    repository._connection.execute(
        'UPDATE dataset_exports SET archived_at = ?, content = zeroblob(0) WHERE export_id = ?',
        (_iso(NOW - timedelta(days=archived_days)), str(export_id)),
    )
    repository._connection.commit()


def _audit_rows(repository: BusinessRepository) -> list[sqlite3.Row]:
    return repository._connection.execute('SELECT * FROM audit_events ORDER BY event_id').fetchall()


def _assert_hash_chain(repository: BusinessRepository) -> list[sqlite3.Row]:
    rows = _audit_rows(repository)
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
        expected_hash = hashlib.sha256(
            json.dumps(event, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
        assert row['event_hash'] == expected_hash
        previous_hash = row['event_hash']
    return rows


# ----------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------


def test_session_retention_uses_exact_cutoff_and_keeps_usable_sessions(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'sessions.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        expired_at_cutoff = _insert_session(connection, expires_at=_iso(CUTOFF_30D))
        expired_just_after = _insert_session(
            connection, expires_at=_iso(CUTOFF_30D + timedelta(seconds=1))
        )
        active = _insert_session(connection, expires_at=_iso(NOW + timedelta(hours=1)))
        revoked_at_cutoff = _insert_session(
            connection,
            expires_at=_iso(NOW + timedelta(hours=1)),
            revoked_at=_iso(CUTOFF_30D),
        )
        revoked_just_after = _insert_session(
            connection,
            expires_at=_iso(NOW + timedelta(hours=1)),
            revoked_at=_iso(CUTOFF_30D + timedelta(seconds=1)),
        )
        connection.commit()

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        report = retention.run(now=NOW, kinds=('sessions',))

        assert report.results['sessions'].cleared == 2
        assert report.results['sessions'].archive_ids == []
        remaining = _session_hashes(connection)
        assert expired_at_cutoff not in remaining
        assert revoked_at_cutoff not in remaining
        assert {expired_just_after, active, revoked_just_after} <= remaining
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


def test_session_retention_is_batched_repeatable_and_bounded(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'sessions-batched.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        for _ in range(5):
            _insert_session(connection, expires_at=_iso(CUTOFF_30D - timedelta(days=1)))
        connection.commit()
        policy = RetentionPolicy(batch_size=2, max_batches=2)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        first = retention.run(now=NOW, kinds=('sessions',)).results['sessions']
        assert first.cleared == 4
        assert first.has_more is True
        assert len(_session_hashes(connection)) == 1

        second = retention.run(now=NOW, kinds=('sessions',)).results['sessions']
        assert second.cleared == 1
        assert second.has_more is False
        assert _session_hashes(connection) == set()

        third = retention.run(now=NOW, kinds=('sessions',)).results['sessions']
        assert third.cleared == 0
        assert third.batches == 1
    finally:
        repository.close()


def test_session_retention_handles_legacy_timestamp_formats(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'sessions-legacy.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        legacy_old = _insert_session(connection, expires_at='2020-01-01T00:00:00Z')
        naive_old = _insert_session(connection, expires_at='2020-06-01T00:00:00')
        offset_old = _insert_session(connection, expires_at='2020-06-01T01:00:00+14:00')
        offset_future = _insert_session(connection, expires_at='2030-01-01T00:00:00+14:00')
        # Text order selects it, but the parsed instant is after the cutoff.
        offset_selected_but_future = _insert_session(
            connection, expires_at='2026-11-22T23:00:00-12:00'
        )
        malformed = _insert_session(connection, expires_at='not-a-timestamp')
        connection.commit()

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('sessions',)).results['sessions']

        remaining = _session_hashes(connection)
        # 'Z', naive and offset timestamps are parsed as UTC instants. The old
        # rows are removed; future and malformed rows are only ever skipped.
        assert legacy_old not in remaining
        assert naive_old not in remaining
        assert offset_old not in remaining
        assert offset_future in remaining
        assert offset_selected_but_future in remaining
        assert malformed in remaining
        assert result.cleared == 3
        assert result.skipped >= 1
    finally:
        repository.close()


# ----------------------------------------------------------------------
# Job events
# ----------------------------------------------------------------------


@pytest.fixture
def queue_database(tmp_path):
    database_path = str(tmp_path / 'queue.db')
    queue = SQLiteJobQueue(database_path)
    repository = BusinessRepository(database_path)
    try:
        yield queue, repository
    finally:
        repository.close()
        queue._connection.close()


def test_job_event_retention_protects_active_unreconciled_and_latest_events(
    queue_database,
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(
        connection,
        job_id='job-succeeded',
        status='succeeded',
        reconciled=1,
        updated_at=old,
    )
    succeeded_events = [
        _insert_event(connection, job_id='job-succeeded', occurred_at=old + timedelta(minutes=i))
        for i in range(3)
    ]
    _insert_job(connection, job_id='job-running', status='running', reconciled=0, updated_at=old)
    running_event = _insert_event(
        connection, job_id='job-running', occurred_at=old, status='running'
    )
    _insert_job(
        connection, job_id='job-unreconciled', status='failed', reconciled=0, updated_at=old
    )
    unreconciled_event = _insert_event(
        connection, job_id='job-unreconciled', occurred_at=old, status='failed'
    )
    _insert_job(
        connection,
        job_id='job-single-event',
        status='cancelled',
        reconciled=1,
        updated_at=old,
    )
    single_event = _insert_event(
        connection, job_id='job-single-event', occurred_at=old, status='cancelled'
    )
    _insert_job(
        connection,
        job_id='job-recent',
        status='succeeded',
        reconciled=1,
        updated_at=NOW,
    )
    recent_event = _insert_event(
        connection, job_id='job-recent', occurred_at=NOW - timedelta(days=1)
    )
    connection.commit()

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    report = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert report.cleared == 2
    assert report.archived == 2
    assert _event_ids(connection, 'job-succeeded') == [succeeded_events[-1]]
    assert _event_ids(connection, 'job-running') == [running_event]
    assert _event_ids(connection, 'job-unreconciled') == [unreconciled_event]
    assert _event_ids(connection, 'job-single-event') == [single_event]
    assert _event_ids(connection, 'job-recent') == [recent_event]
    stored_job = queue.get(_job_id('job-succeeded'))
    assert stored_job.status.value == 'succeeded'
    assert stored_job.result == {'task_id': _job_id('job-succeeded')}
    assert len(queue.list_events(_job_id('job-succeeded'))) == 1


def repository_archive_dir(database_path: str) -> Path:
    return Path(database_path).parent / 'archive'


def test_job_event_retention_archives_and_restores_verified_history(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-a', status='succeeded', reconciled=1, updated_at=old)
    archived_events = [
        _insert_event(connection, job_id='job-a', occurred_at=old + timedelta(minutes=i))
        for i in range(3)
    ]
    connection.commit()

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    planned = retention.run(now=NOW, kinds=('job_events',), dry_run=True).results['job_events']
    assert (planned.archived, planned.cleared) == (2, 2)
    assert planned.archive_ids == []
    assert not retention.archive_dir.exists()
    assert _event_ids(connection, 'job-a') == archived_events
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert result.archived == 2
    assert len(result.archive_ids) == 1
    archive_id = result.archive_ids[0]
    records = retention.read_archive(archive_id)
    assert [record['event_id'] for record in records] == archived_events[:2]
    assert len(queue.list_events(_job_id('job-a'))) == 1

    restored = retention.restore(archive_id)
    assert restored.restored == 2
    assert _event_ids(connection, 'job-a') == archived_events

    again = retention.restore(archive_id)
    assert again.restored == 0
    assert again.skipped_existing == 2
    assert _event_ids(connection, 'job-a') == archived_events


# ----------------------------------------------------------------------
# Export manifests
# ----------------------------------------------------------------------


def test_export_manifest_retention_preserves_replay_and_revocation_contracts(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports.db'))
    try:
        exports = DatasetExportRepository(repository)
        active = _create_export(exports, sample_ids=['sample-active'], content=b'active-content')
        expired = exports.create(
            new_export_manifest(
                **_manifest_kwargs(sample_ids=['sample-expired'], content=b'expired-content')
            ).model_copy(update={'expires_at': NOW - timedelta(seconds=1)}),
            b'expired-content',
        )
        revoked = _create_export(exports, sample_ids=['sample-revoked'], content=b'revoked-content')
        assert exports.revoke(revoked.export_id, actor='admin', reason='withdrawn') is not None
        exports.purge_expired(now=NOW)
        _age_export(repository, expired.export_id, archived_days=400)
        _age_export(repository, revoked.export_id, archived_days=400)

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']

        assert result.archived == 2
        assert _export_row(repository, active.export_id)['archived_at'] is None
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0]
            == 1
        )
        tombstones = repository._connection.execute(
            'SELECT export_id, revoked_at FROM dataset_export_manifest_tombstones '
            'ORDER BY export_id'
        ).fetchall()
        assert {row['export_id'] for row in tombstones} == {
            str(expired.export_id),
            str(revoked.export_id),
        }
        assert {row['export_id'] for row in tombstones if row['revoked_at'] is not None} == {
            str(revoked.export_id)
        }

        # Stable export-id replay never resurrects the archived manifest.
        replay = exports.create(
            new_export_manifest(
                **_manifest_kwargs(sample_ids=['sample-expired'], content=b'expired-content')
            ),
            b'expired-content',
        )
        assert replay.export_id != expired.export_id
        # Revoked replay stays blocked after the row left dataset_exports.
        with pytest.raises(ValueError, match='revoked'):
            exports.create(
                new_export_manifest(
                    **_manifest_kwargs(sample_ids=['sample-revoked'], content=b'revoked-content')
                ),
                b'revoked-content',
            )
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


def test_export_manifest_retention_skips_active_and_recent_archives(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-recent.db'))
    try:
        exports = DatasetExportRepository(repository)
        active = _create_export(exports, sample_ids=['sample-active'])
        archived = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-archived'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _age_export(repository, archived.export_id, archived_days=10)

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']

        assert result.archived == 0
        assert _export_row(repository, active.export_id)['archived_at'] is None
        assert _export_row(repository, archived.export_id)['archived_at'] is not None
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM dataset_export_manifest_tombstones'
            ).fetchone()[0]
            == 0
        )
    finally:
        repository.close()


def test_export_manifest_archive_restore_returns_history(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-restore.db'))
    try:
        exports = DatasetExportRepository(repository)
        export = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-restore'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _age_export(repository, export.export_id, archived_days=400)
        before = _export_row(repository, export.export_id)

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        planned = retention.run(now=NOW, kinds=('export_manifests',), dry_run=True).results[
            'export_manifests'
        ]
        assert (planned.archived, planned.cleared) == (1, 1)
        assert planned.archive_ids == []
        assert not retention.archive_dir.exists()
        assert _export_row(repository, export.export_id) == before
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']
        assert result.archived == 1
        restore = retention.restore(result.archive_ids[0])

        assert restore.restored == 1
        after = _export_row(repository, export.export_id)
        assert after['payload'] == before['payload']
        assert after['created_at'] == before['created_at']
        assert after['archived_at'] == before['archived_at']
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM dataset_export_manifest_tombstones'
            ).fetchone()[0]
            == 0
        )
        again = retention.restore(result.archive_ids[0])
        assert again.skipped_existing == 1
    finally:
        repository.close()


# ----------------------------------------------------------------------
# Failure, audit and concurrency
# ----------------------------------------------------------------------


def test_retention_rolls_back_when_archive_publication_fails(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-fail', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-fail', occurred_at=old)
    latest_event = _insert_event(
        connection, job_id='job-fail', occurred_at=old + timedelta(minutes=1)
    )
    connection.commit()
    audit_before = len(_audit_rows(repository))
    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )

    def fail_publication(*_args, **_kwargs):
        raise OSError('synthetic archive publication failure')

    monkeypatch.setattr(retention, '_publish_archive', fail_publication)
    with pytest.raises(OSError, match='synthetic archive publication failure'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-fail') == [event, latest_event]
    assert repository._connection.in_transaction is False
    assert len(_audit_rows(repository)) == audit_before
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM business_retention_archives'
        ).fetchone()[0]
        == 0
    )


def test_retention_rolls_back_clear_when_metadata_insert_fails(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-meta', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-meta', occurred_at=old)
    latest_event = _insert_event(
        connection, job_id='job-meta', occurred_at=old + timedelta(minutes=1)
    )
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    archive_dir.mkdir(parents=True, exist_ok=True)
    unrelated = archive_dir / 'unrelated.jsonl'
    unrelated.write_text('keep me', encoding='utf-8')
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    def fail_metadata(*_args, **_kwargs):
        raise RuntimeError('synthetic metadata failure')

    monkeypatch.setattr(retention, '_insert_archive_record', fail_metadata)
    with pytest.raises(RuntimeError, match='synthetic metadata failure'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-meta') == [event, latest_event]
    assert repository._connection.in_transaction is False
    # A known rollback removes the files published by this attempt and only
    # those; unrelated files are never touched.
    assert [path.name for path in archive_dir.glob('*')] == [unrelated.name]
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM business_retention_archives'
        ).fetchone()[0]
        == 0
    )


def test_retention_audit_chain_stays_valid_and_append_only(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-audit', status='succeeded', reconciled=1, updated_at=old)
    _insert_event(connection, job_id='job-audit', occurred_at=old)
    _insert_event(connection, job_id='job-audit', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    before = _assert_hash_chain(repository)

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    after = _assert_hash_chain(repository)
    assert len(after) == len(before) + 1
    assert [row['event_id'] for row in after[: len(before)]] == [row['event_id'] for row in before]
    maintenance = after[-1]
    assert maintenance['action'] == 'business_retention_archived'
    assert maintenance['actor'] == 'system'
    assert maintenance['object_ref'] == result.archive_ids[0]
    details = json.loads(maintenance['details_json'])
    assert details['kind'] == 'job_events'
    assert details['row_count'] == 1
    with pytest.raises(sqlite3.IntegrityError, match='append-only'):
        repository._connection.execute(
            'DELETE FROM audit_events WHERE event_id = ?', (maintenance['event_id'],)
        )


def test_audit_archive_is_read_only_verified_and_bounded(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit.db'))
    try:
        for index in range(3):
            repository.record_audit(
                actor='synthetic',
                action='synthetic_read',
                object_ref=f'/api/v1/objects/{index}',
                method='GET',
                status_code=200,
            )
        audit_before = [dict(row) for row in _audit_rows(repository)]
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')

        result = retention.archive_audit_events(limit=2)

        assert result.archived == 2
        assert result.has_more is True
        assert [dict(row) for row in _audit_rows(repository)] == audit_before
        records = retention.read_archive(result.archive_ids[0])
        assert [record['event_id'] for record in records] == [
            row['event_id'] for row in audit_before[:2]
        ]
        with pytest.raises(ValueError, match='read-only'):
            retention.restore(result.archive_ids[0])
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


def test_concurrent_retention_runs_clear_each_row_once(tmp_path) -> None:
    database_path = str(tmp_path / 'concurrent.db')
    first_repository = BusinessRepository(database_path)
    second_repository = BusinessRepository(database_path)
    try:
        first_store = _session_store(first_repository)
        second_store = _session_store(second_repository)
        _insert_user(first_store._connection)
        for _ in range(6):
            _insert_session(
                first_store._connection,
                expires_at=_iso(CUTOFF_30D - timedelta(days=1)),
            )
        first_store._connection.commit()
        policy = RetentionPolicy(batch_size=3, max_batches=2)
        first = BusinessRetention(first_repository, archive_dir=tmp_path / 'archive', policy=policy)
        second = BusinessRetention(
            second_repository, archive_dir=tmp_path / 'archive', policy=policy
        )
        barrier = Barrier(2)

        def run(retention: BusinessRetention):
            barrier.wait()
            return retention.run(now=NOW, kinds=('sessions',)).results['sessions'].cleared

        with ThreadPoolExecutor(max_workers=2) as executor:
            cleared = list(executor.map(run, (first, second)))

        assert sum(cleared) == 6
        for store in (first_store, second_store):
            assert (
                store._connection.execute('SELECT COUNT(*) FROM business_sessions').fetchone()[0]
                == 0
            )
            assert store._connection.in_transaction is False
    finally:
        first_repository.close()
        second_repository.close()


def test_parse_timestamp_normalizes_offsets_and_rejects_garbage() -> None:
    assert parse_timestamp('2026-01-01T00:00:00Z') == datetime(2026, 1, 1, tzinfo=UTC)
    assert parse_timestamp('2026-01-01T01:00:00+14:00') == datetime(2025, 12, 31, 11, tzinfo=UTC)
    assert parse_timestamp('2026-01-01T00:00:00') == datetime(2026, 1, 1, tzinfo=UTC)
    assert parse_timestamp('not-a-timestamp') is None
    assert parse_timestamp(None) is None


def test_job_event_retention_honors_cutoff_boundary_and_batch_bound(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    cutoff = NOW - timedelta(days=90)
    _insert_job(
        connection, job_id='job-boundary', status='succeeded', reconciled=1, updated_at=cutoff
    )
    at_cutoff = _insert_event(connection, job_id='job-boundary', occurred_at=cutoff)
    after_cutoff = _insert_event(
        connection, job_id='job-boundary', occurred_at=cutoff + timedelta(seconds=1)
    )
    latest = _insert_event(
        connection, job_id='job-boundary', occurred_at=cutoff + timedelta(minutes=1)
    )
    connection.commit()
    policy = RetentionPolicy(batch_size=1, max_batches=1)
    retention = BusinessRetention(
        repository,
        archive_dir=repository_archive_dir(queue.database_path),
        policy=policy,
    )

    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert result.cleared == 1
    assert result.has_more is True
    assert _event_ids(connection, 'job-boundary') == [after_cutoff, latest]
    assert at_cutoff not in _event_ids(connection, 'job-boundary')


def _set_export_archived_at(
    repository: BusinessRepository, export_id: Any, value: datetime
) -> None:
    repository._connection.execute(
        'UPDATE dataset_exports SET archived_at = ?, content = zeroblob(0) WHERE export_id = ?',
        (_iso(value), str(export_id)),
    )
    repository._connection.commit()


def test_export_manifest_retention_honors_cutoff_boundary(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-boundary.db'))
    try:
        exports = DatasetExportRepository(repository)
        cutoff = NOW - timedelta(days=365)
        at_cutoff = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-at'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        after_cutoff = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-after'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _set_export_archived_at(repository, at_cutoff.export_id, cutoff)
        _set_export_archived_at(repository, after_cutoff.export_id, cutoff + timedelta(seconds=1))

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']

        assert result.archived == 1
        remaining = repository._connection.execute(
            'SELECT export_id FROM dataset_exports'
        ).fetchall()
        assert [row['export_id'] for row in remaining] == [str(after_cutoff.export_id)]
    finally:
        repository.close()


def test_retention_cli_plan_is_read_only(tmp_path, monkeypatch, capsys) -> None:
    from types import SimpleNamespace

    from graph_service.business import retention as retention_module

    database_path = str(tmp_path / 'cli.db')
    repository = BusinessRepository(database_path)
    try:
        store = _session_store(repository)
        _insert_user(store._connection)
        _insert_session(
            store._connection,
            expires_at=_iso(NOW - timedelta(days=60)),
        )
        store._connection.commit()
    finally:
        repository.close()
    monkeypatch.setattr(
        'graph_service.config.get_settings',
        lambda: SimpleNamespace(
            business_database_path=database_path,
            business_retention_archive_path=str(tmp_path / 'archive'),
        ),
    )

    exit_code = retention_module.main(
        [
            'plan',
            '--kind',
            'sessions',
            '--database',
            database_path,
            '--archive-dir',
            str(tmp_path / 'archive'),
        ]
    )

    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output['dry_run'] is True
    assert output['results']['sessions']['cleared'] == 1
    check = BusinessRepository(database_path)
    try:
        assert (
            check._connection.execute('SELECT COUNT(*) FROM business_sessions').fetchone()[0] == 1
        )
    finally:
        check.close()


def test_export_manifest_retention_skips_unparseable_legacy_payload(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-legacy.db'))
    try:
        legacy_id = str(uuid4())
        repository._connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content, archived_at) '
            'VALUES (?, ?, ?, ?, ?)',
            (
                legacy_id,
                _iso(NOW - timedelta(days=800)),
                '{"legacy": true}',
                b'legacy bytes',
                _iso(NOW - timedelta(days=700)),
            ),
        )
        repository._connection.commit()

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']

        # Inconsistent archived rows keep their BLOB and are never selected:
        # only already-purged artifacts enter the archive scan.
        assert result.archived == 0
        assert result.skipped == 0
        row = repository._connection.execute(
            'SELECT payload, content FROM dataset_exports WHERE export_id = ?',
            (legacy_id,),
        ).fetchone()
        assert row['payload'] == '{"legacy": true}'
        assert bytes(row['content']) == b'legacy bytes'
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM dataset_export_manifest_tombstones'
            ).fetchone()[0]
            == 0
        )
    finally:
        repository.close()


def test_export_manifest_retention_skips_purged_unparseable_payload(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-legacy-purged.db'))
    try:
        legacy_id = str(uuid4())
        repository._connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content, archived_at) '
            'VALUES (?, ?, ?, zeroblob(0), ?)',
            (
                legacy_id,
                _iso(NOW - timedelta(days=800)),
                '{"legacy": true}',
                _iso(NOW - timedelta(days=700)),
            ),
        )
        repository._connection.commit()

        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']

        assert result.archived == 0
        assert result.skipped == 1
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM dataset_exports WHERE export_id = ?', (legacy_id,)
            ).fetchone()[0]
            == 1
        )
    finally:
        repository.close()


# ----------------------------------------------------------------------
# Review follow-up: bounded progression, read-only plan, durability, CLI
# ----------------------------------------------------------------------


def test_plan_counts_each_row_once_instead_of_repeating_the_first_batch(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'plan.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        for _ in range(5):
            _insert_session(connection, expires_at=_iso(CUTOFF_30D - timedelta(days=1)))
        connection.commit()
        policy = RetentionPolicy(batch_size=2, max_batches=3)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        planned = retention.run(now=NOW, kinds=('sessions',), dry_run=True).results['sessions']

        assert planned.cleared == 5
        assert planned.has_more is False
        assert len(_session_hashes(connection)) == 5
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


def test_retention_progresses_past_malformed_rows_at_the_head(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'starvation.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        for _ in range(8):
            _insert_session(connection, expires_at='0000-00-00')
        eligible = _insert_session(connection, expires_at=_iso(CUTOFF_30D - timedelta(days=1)))
        connection.commit()
        policy = RetentionPolicy(batch_size=1, max_batches=2)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        result = retention.run(now=NOW, kinds=('sessions',)).results['sessions']

        assert result.cleared == 1
        assert result.skipped == 8
        assert eligible not in _session_hashes(connection)
    finally:
        repository.close()


def test_future_now_cursor_keeps_its_cutoff_and_protects_usable_sessions(
    tmp_path, monkeypatch
) -> None:
    repository = BusinessRepository(str(tmp_path / 'future-now.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        usable = _insert_session(connection, expires_at=_iso(NOW + timedelta(days=1)))
        for _ in range(2):
            _insert_session(connection, expires_at=_iso(NOW - timedelta(days=1)))
        connection.commit()
        retention = BusinessRetention(
            repository,
            archive_dir=tmp_path / 'archive',
            policy=RetentionPolicy(batch_size=1, max_batches=1),
        )
        future_now = NOW + timedelta(days=365)
        monkeypatch.setattr(retention_module, 'utc_now', lambda: NOW)
        first = retention.run(now=future_now, kinds=('sessions',)).results['sessions']
        assert first.cleared == 1
        assert first.next_cursor is not None

        monkeypatch.setattr(retention_module, 'utc_now', lambda: NOW + timedelta(seconds=1))
        resumed = retention.run(
            now=future_now, kinds=('sessions',), cursors={'sessions': first.next_cursor}
        ).results['sessions']
        assert resumed.cleared == 1
        assert resumed.cutoff == first.cutoff
        assert _session_hashes(connection) == {usable}
    finally:
        repository.close()


def test_parse_timestamp_guards_extreme_historical_values(tmp_path) -> None:
    assert parse_timestamp('0001-01-01T00:00:00+14:00') is None
    assert parse_timestamp('9999-12-31T23:59:59-12:00') is None

    repository = BusinessRepository(str(tmp_path / 'extreme.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        extreme = _insert_session(connection, expires_at='0001-01-01T00:00:00+14:00')
        connection.commit()
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')

        result = retention.run(now=NOW, kinds=('sessions',)).results['sessions']

        assert extreme in _session_hashes(connection)
        assert result.skipped == 1
    finally:
        repository.close()


def test_retention_cli_read_and_restore_share_location_flags(tmp_path, monkeypatch, capsys) -> None:
    from types import SimpleNamespace

    from graph_service.business import retention as retention_module

    database_path = str(tmp_path / 'cli-read.db')
    repository = BusinessRepository(database_path)
    try:
        exports = DatasetExportRepository(repository)
        export = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-cli'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _age_export(repository, export.export_id, archived_days=400)
        result = (
            BusinessRetention(repository, archive_dir=tmp_path / 'archive')
            .run(now=NOW, kinds=('export_manifests',))
            .results['export_manifests']
        )
        archive_id = result.archive_ids[0]
    finally:
        repository.close()
    monkeypatch.setattr(
        'graph_service.config.get_settings',
        lambda: SimpleNamespace(
            business_database_path=database_path,
            business_retention_archive_path=str(tmp_path / 'archive'),
        ),
    )

    assert (
        retention_module.main(['read', '--database', database_path, '--archive-id', archive_id])
        == 0
    )
    records = json.loads(capsys.readouterr().out)
    assert [record['export_id'] for record in records] == [str(export.export_id)]
    assert (
        retention_module.main(['restore', '--database', database_path, '--archive-id', archive_id])
        == 0
    )
    restored = json.loads(capsys.readouterr().out)
    assert restored['restored'] == 1
    check = BusinessRepository(database_path)
    try:
        assert (
            check._connection.execute(
                'SELECT COUNT(*) FROM dataset_exports WHERE export_id = ?',
                (str(export.export_id),),
            ).fetchone()[0]
            == 1
        )
    finally:
        check.close()


def test_retention_cli_plan_does_not_create_a_missing_database(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from graph_service.business import retention as retention_module

    missing = tmp_path / 'missing' / 'business.db'
    monkeypatch.setattr(
        'graph_service.config.get_settings',
        lambda: SimpleNamespace(
            business_database_path=str(missing),
            business_retention_archive_path=str(tmp_path / 'archive'),
        ),
    )

    with pytest.raises(SystemExit) as exit_info:
        retention_module.main(['plan', '--database', str(missing)])

    assert exit_info.value.code == 2
    assert not missing.exists()
    assert not missing.parent.exists()


def test_archive_files_are_owner_only(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-mode', status='succeeded', reconciled=1, updated_at=old)
    _insert_event(connection, job_id='job-mode', occurred_at=old)
    _insert_event(connection, job_id='job-mode', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert result.archived == 1
    files = [path for path in archive_dir.iterdir() if path.is_file()]
    assert files
    for path in files:
        assert os.stat(path).st_mode & 0o777 == 0o600


def test_publication_fsync_failure_rolls_back(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-fsync', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-fsync', occurred_at=old)
    latest = _insert_event(connection, job_id='job-fsync', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    def fail_fsync(_directory):
        raise OSError('synthetic directory fsync failure')

    monkeypatch.setattr(retention_module, '_fsync_directory', fail_fsync)
    with pytest.raises(OSError, match='synthetic directory fsync failure'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-fsync') == [event, latest]
    assert repository._connection.in_transaction is False
    assert not archive_dir.exists() or not list(archive_dir.glob('*'))
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM business_retention_archives'
        ).fetchone()[0]
        == 0
    )


def test_sidecar_corruption_before_clear_rolls_back(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-sidecar', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-sidecar', occurred_at=old)
    latest = _insert_event(connection, job_id='job-sidecar', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    real_write = retention_module._write_atomic

    def corrupt_sidecar(path, data):
        real_write(path, data)
        if str(path).endswith('.manifest.json'):
            path.write_bytes(b'{"archive_id":"tampered"}')

    monkeypatch.setattr(retention_module, '_write_atomic', corrupt_sidecar)
    with pytest.raises(ValueError, match='read-back mismatch'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-sidecar') == [event, latest]
    assert repository._connection.in_transaction is False
    assert not list(archive_dir.glob('*'))
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM business_retention_archives'
        ).fetchone()[0]
        == 0
    )


def test_data_corruption_before_clear_rolls_back(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-data', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-data', occurred_at=old)
    latest = _insert_event(connection, job_id='job-data', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    real_write = retention_module._write_atomic

    def corrupt_data(path, data):
        real_write(path, data)
        if str(path).endswith('.manifest.json'):
            data_path = Path(str(path)[: -len('.manifest.json')])
            original = data_path.read_bytes()
            tampered = original.replace(b'"status":"succeeded"', b'"status":"succeedeD"', 1)
            assert tampered != original
            data_path.write_bytes(tampered)

    monkeypatch.setattr(retention_module, '_write_atomic', corrupt_data)
    with pytest.raises(ValueError, match='checksum mismatch'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-data') == [event, latest]
    assert not list(archive_dir.glob('*'))


def test_archive_record_and_row_bounds_defer_without_failing(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-bounds', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-bounds', occurred_at=old)
    latest = _insert_event(connection, job_id='job-bounds', occurred_at=old + timedelta(minutes=1))
    connection.execute(
        'UPDATE business_job_events SET detail = ? WHERE event_id = ?',
        ('x' * 2000, event),
    )
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    # An individually oversized record is left intact and reported; it must not
    # fail the whole run forever or pin the rows behind it.
    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 512)
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']
    assert result.archived == 0
    assert result.deferred == 1
    assert _event_ids(connection, 'job-bounds') == [event, latest]
    assert not list(archive_dir.glob('*'))

    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 8 * 1024 * 1024)
    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_ROWS', 0)
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']
    assert result.archived == 0
    assert result.deferred == 1
    assert _event_ids(connection, 'job-bounds') == [event, latest]
    assert not list(archive_dir.glob('*'))


def test_read_archive_rejects_an_archive_over_current_bounds(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-read', status='succeeded', reconciled=1, updated_at=old)
    _insert_event(connection, job_id='job-read', occurred_at=old)
    _insert_event(connection, job_id='job-read', occurred_at=old + timedelta(minutes=1))
    _insert_event(connection, job_id='job-read', occurred_at=old + timedelta(minutes=2))
    connection.commit()
    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']
    assert result.archived == 2

    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_ROWS', 1)
    with pytest.raises(ValueError, match='row count is out of bounds'):
        retention.read_archive(result.archive_ids[0])


def test_restore_rejects_archive_superseded_by_newer_tombstone(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-stale.db'))
    try:
        exports = DatasetExportRepository(repository)
        export = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-stale'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _age_export(repository, export.export_id, archived_days=400)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        first = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']
        archive_a = first.archive_ids[0]
        assert retention.restore(archive_a).restored == 1
        second = retention.run(now=NOW + timedelta(days=1), kinds=('export_manifests',)).results[
            'export_manifests'
        ]
        archive_b = second.archive_ids[0]
        assert archive_b != archive_a

        with pytest.raises(ValueError, match='newer retention archive'):
            retention.restore(archive_a)

        assert retention.restore(archive_b).restored == 1
    finally:
        repository.close()


def test_restore_preserves_archived_status_and_newer_revocation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-revocation.db'))
    try:
        exports = DatasetExportRepository(repository)
        export = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['sample-revive'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        _age_export(repository, export.export_id, archived_days=400)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        result = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']
        archive_id = result.archive_ids[0]
        repository._connection.execute(
            'UPDATE dataset_export_manifest_tombstones '
            'SET revoked_at = ?, revoked_by = ?, revocation_reason = ?, archived_at = ? '
            'WHERE export_id = ?',
            (
                (NOW + timedelta(days=2)).isoformat(),
                'admin',
                'withdrawn',
                (NOW + timedelta(days=2)).isoformat(),
                str(export.export_id),
            ),
        )
        repository._connection.commit()

        restored = retention.restore(archive_id)

        assert restored.restored == 1
        row = _export_row(repository, export.export_id)
        assert row['archived_at'] is not None
        payload = DatasetExportManifest.model_validate_json(row['payload'])
        assert payload.revoked_at is not None
        assert payload.revoked_by == 'admin'
        assert payload.revocation_reason == 'withdrawn'
        assert exports.get(export.export_id) is None
        again = retention.restore(archive_id)
        assert again.restored == 0
        assert again.skipped_existing == 1
    finally:
        repository.close()


def test_audit_archive_progresses_beyond_the_first_prefix(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-continuation.db'))
    try:
        for index in range(3):
            repository.record_audit(
                actor='synthetic',
                action='synthetic_read',
                object_ref=f'/api/v1/objects/{index}',
                method='GET',
                status_code=200,
            )
        event_ids = [row['event_id'] for row in _audit_rows(repository)]
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')

        first = retention.archive_audit_events(limit=2)

        assert first.archived == 2
        assert first.has_more is True
        assert first.next_after_event_id == event_ids[1]
        second = retention.archive_audit_events(limit=2, after_event_id=first.next_after_event_id)
        assert second.archived == 1
        assert second.has_more is False
        assert second.next_after_event_id == event_ids[2]
        assert [record['event_id'] for record in retention.read_archive(second.archive_ids[0])] == [
            event_ids[2]
        ]
        assert [row['event_id'] for row in _audit_rows(repository)] == event_ids
    finally:
        repository.close()


# ----------------------------------------------------------------------
# Review follow-up: exact counts, resumable cursors, byte-bounded archives,
# durable first-use publication
# ----------------------------------------------------------------------


def _insert_malformed_event(connection: sqlite3.Connection, *, job_id: str) -> int:
    cursor = connection.execute(
        'INSERT INTO business_job_events '
        '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
        "VALUES (?, 'progress', 'succeeded', NULL, 100, 1, NULL, '0000-00-00')",
        (_job_id(job_id),),
    )
    return int(cursor.lastrowid or 0)


def test_session_plan_counts_a_dual_timestamp_row_once(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'dual-timestamp.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        token = _insert_session(
            connection,
            expires_at=_iso(CUTOFF_30D - timedelta(days=1)),
            revoked_at=_iso(CUTOFF_30D - timedelta(hours=1)),
        )
        connection.commit()
        policy = RetentionPolicy(batch_size=1, max_batches=3)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        planned = retention.run(now=NOW, kinds=('sessions',), dry_run=True).results['sessions']

        assert planned.cleared == 1
        assert planned.has_more is False
        assert _session_hashes(connection) == {token}

        executed = retention.run(now=NOW, kinds=('sessions',)).results['sessions']
        assert executed.cleared == 1
        assert _session_hashes(connection) == set()
    finally:
        repository.close()


def test_session_scan_continues_across_bounded_invocations(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'session-cursor.db'))
    try:
        store = _session_store(repository)
        connection = store._connection
        _insert_user(connection)
        for _ in range(16):
            _insert_session(connection, expires_at='0000-00-00')
        eligible = _insert_session(connection, expires_at=_iso(CUTOFF_30D - timedelta(days=1)))
        connection.commit()
        policy = RetentionPolicy(batch_size=1, max_batches=2)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        planned = retention.run(now=NOW, kinds=('sessions',), dry_run=True).results['sessions']
        assert planned.cleared == 0
        assert planned.has_more is True
        assert planned.next_cursor is not None
        resumed = retention.run(
            now=NOW,
            kinds=('sessions',),
            dry_run=True,
            cursors={'sessions': planned.next_cursor},
        ).results['sessions']
        assert resumed.cleared == 1
        # plan never deletes or writes, even when it consumes a cursor
        assert len(_session_hashes(connection)) == 17

        first = retention.run(now=NOW, kinds=('sessions',)).results['sessions']
        assert first.cleared == 0
        assert first.has_more is True
        second = retention.run(
            now=NOW, kinds=('sessions',), cursors={'sessions': first.next_cursor}
        ).results['sessions']
        assert second.cleared == 1
        assert eligible not in _session_hashes(connection)

        with pytest.raises(ValueError, match='cursor cutoff'):
            retention.run(
                now=NOW - timedelta(days=1),
                kinds=('sessions',),
                cursors={'sessions': first.next_cursor},
            )
    finally:
        repository.close()


def test_job_event_scan_continues_across_bounded_invocations(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-cursor', status='succeeded', reconciled=1, updated_at=old)
    for _ in range(3):
        _insert_malformed_event(connection, job_id='job-cursor')
    eligible = _insert_event(connection, job_id='job-cursor', occurred_at=old)
    latest = _insert_event(connection, job_id='job-cursor', occurred_at=NOW)
    connection.commit()
    policy = RetentionPolicy(batch_size=1, max_batches=2)
    retention = BusinessRetention(
        repository,
        archive_dir=repository_archive_dir(queue.database_path),
        policy=policy,
    )

    first = retention.run(now=NOW, kinds=('job_events',)).results['job_events']
    assert first.archived == 0
    assert first.has_more is True
    assert first.next_cursor is not None
    second = retention.run(
        now=NOW, kinds=('job_events',), cursors={'job_events': first.next_cursor}
    ).results['job_events']

    assert second.archived == 1
    assert eligible not in _event_ids(connection, 'job-cursor')
    assert latest in _event_ids(connection, 'job-cursor')


def test_export_manifest_scan_continues_across_bounded_invocations(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports-cursor.db'))
    try:
        exports = DatasetExportRepository(repository)
        connection = repository._connection
        bad_ids = []
        for index in range(3):
            export = exports.create(
                new_export_manifest(**_manifest_kwargs(sample_ids=[f'bad-{index}'])).model_copy(
                    update={'expires_at': NOW - timedelta(seconds=1)}
                ),
                _manifest_kwargs()['content'],
            )
            bad_ids.append(export.export_id)
        eligible = exports.create(
            new_export_manifest(**_manifest_kwargs(sample_ids=['good'])).model_copy(
                update={'expires_at': NOW - timedelta(seconds=1)}
            ),
            _manifest_kwargs()['content'],
        )
        exports.purge_expired(now=NOW)
        for export_id in bad_ids:
            connection.execute(
                'UPDATE dataset_exports SET archived_at = ? WHERE export_id = ?',
                ('0000-00-00', str(export_id)),
            )
        _age_export(repository, eligible.export_id, archived_days=400)
        connection.commit()
        policy = RetentionPolicy(batch_size=1, max_batches=2)
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive', policy=policy)

        first = retention.run(now=NOW, kinds=('export_manifests',)).results['export_manifests']
        assert first.archived == 0
        assert first.has_more is True
        assert first.next_cursor is not None
        second = retention.run(
            now=NOW,
            kinds=('export_manifests',),
            cursors={'export_manifests': first.next_cursor},
        ).results['export_manifests']

        assert second.archived == 1
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM dataset_exports WHERE export_id = ?',
                (str(eligible.export_id),),
            ).fetchone()[0]
            == 0
        )
    finally:
        repository.close()


def test_archive_budget_defers_unfittable_records_and_stops_fitting_rows(
    monkeypatch,
) -> None:
    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_BYTES', 100)
    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_ROWS', 10)
    budget = retention_module._ArchiveBudget(archive_id='0' * 32, used=40)

    assert budget.classify(b'a' * 70) == 'defer'
    assert budget.classify(b'a' * 30) == 'fit'
    budget.take(b'a' * 30)
    assert budget.rows == 1
    assert budget.classify(b'a' * 40) == 'stop'

    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_ROWS', 0)
    empty = retention_module._ArchiveBudget(archive_id='0' * 32, used=40)
    assert empty.classify(b'a') == 'defer'


def test_job_event_archive_shrinks_to_a_fitting_prefix(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-cap', status='succeeded', reconciled=1, updated_at=old)
    events = []
    for index in range(4):
        event = _insert_event(
            connection, job_id='job-cap', occurred_at=old + timedelta(minutes=index)
        )
        connection.execute(
            'UPDATE business_job_events SET detail = ? WHERE event_id = ?',
            ('x' * 200, event),
        )
        events.append(event)
    latest = _insert_event(connection, job_id='job-cap', occurred_at=NOW)
    connection.commit()
    retention = BusinessRetention(
        repository,
        archive_dir=repository_archive_dir(queue.database_path),
        policy=RetentionPolicy(max_batches=1),
    )

    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_BYTES', 1024)
    outcomes = []
    for _ in range(10):
        outcome = retention.run(now=NOW, kinds=('job_events',)).results['job_events']
        outcomes.append(outcome)
        if sum(item.cleared for item in outcomes) == len(events):
            break

    assert sum(item.cleared for item in outcomes) == len(events)
    # The cap forces several verified archives instead of one failing run.
    assert len(outcomes) > 1
    assert all(item.cleared >= 1 for item in outcomes)
    assert all(item.has_more for item in outcomes[:-1])
    assert outcomes[-1].has_more is False
    for outcome in outcomes:
        for archive_id in outcome.archive_ids:
            assert retention.read_archive(archive_id)
    assert _event_ids(connection, 'job-cap') == [latest]
    assert connection.execute('SELECT COUNT(*) FROM business_retention_archives').fetchone()[
        0
    ] == len(outcomes)


def test_job_event_oversized_record_does_not_pin_later_rows(queue_database, monkeypatch) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-huge', status='succeeded', reconciled=1, updated_at=old)
    oversized = _insert_event(connection, job_id='job-huge', occurred_at=old)
    connection.execute(
        'UPDATE business_job_events SET detail = ? WHERE event_id = ?',
        ('x' * 2000, oversized),
    )
    normal = _insert_event(connection, job_id='job-huge', occurred_at=old + timedelta(minutes=1))
    latest = _insert_event(connection, job_id='job-huge', occurred_at=NOW)
    connection.commit()
    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )

    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 512)
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert result.deferred == 1
    assert result.archived == 1
    remaining = _event_ids(connection, 'job-huge')
    assert oversized in remaining
    assert normal not in remaining
    assert latest in remaining
    assert [record['event_id'] for record in retention.read_archive(result.archive_ids[0])] == [
        normal
    ]


def test_audit_archive_reports_oversized_event_and_continues(tmp_path, monkeypatch) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-oversized.db'))
    try:
        for index in range(2):
            repository.record_audit(
                actor='synthetic',
                action='synthetic_read',
                object_ref=f'/api/v1/objects/{index}',
                method='GET',
                status_code=200,
            )
        repository.record_audit(
            actor='synthetic',
            action='synthetic_read',
            object_ref='/api/v1/objects/huge',
            method='GET',
            status_code=200,
            details={'blob': 'x' * 5000},
        )
        repository.record_audit(
            actor='synthetic',
            action='synthetic_read',
            object_ref='/api/v1/objects/last',
            method='GET',
            status_code=200,
        )
        rows = _audit_rows(repository)
        event_ids = [row['event_id'] for row in rows]
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')

        monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 1024)
        result = retention.archive_audit_events(limit=10)

        assert result.archived == 3
        assert result.deferred == 1
        assert result.deferred_event_ids == [event_ids[2]]
        assert result.next_after_event_id == event_ids[3]
        assert [row['event_id'] for row in _audit_rows(repository)] == event_ids
        assert [record['event_id'] for record in retention.read_archive(result.archive_ids[0])] == [
            event_ids[0],
            event_ids[1],
            event_ids[3],
        ]
    finally:
        repository.close()


def test_archive_publication_fsyncs_new_ancestor_entries(
    queue_database, monkeypatch, tmp_path
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-nested', status='succeeded', reconciled=1, updated_at=old)
    _insert_event(connection, job_id='job-nested', occurred_at=old)
    _insert_event(connection, job_id='job-nested', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = tmp_path / 'nested' / 'deeper' / 'archive'
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    synced: list[Path] = []
    real = retention_module._fsync_directory

    def record(directory):
        synced.append(Path(directory))
        real(directory)

    monkeypatch.setattr(retention_module, '_fsync_directory', record)
    result = retention.run(now=NOW, kinds=('job_events',)).results['job_events']

    assert result.archived == 1
    for created in (tmp_path / 'nested', tmp_path / 'nested' / 'deeper', archive_dir):
        assert created in synced
        assert created.parent in synced


def test_audit_archive_byte_boundary_does_not_repeat_deferred_events(tmp_path, monkeypatch) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-resume.db'))
    try:
        for index, size in enumerate((0, 5000, 0)):
            repository.record_audit(
                actor='synthetic',
                action='synthetic_read',
                object_ref=f'/api/v1/objects/{index}',
                method='GET',
                status_code=200,
                details={'text': 'x' * size},
            )
        event_ids = [row['event_id'] for row in _audit_rows(repository)]
        retention = BusinessRetention(repository, archive_dir=tmp_path / 'archive')
        monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_BYTES', 800)
        monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 1024)

        first = retention.archive_audit_events()
        assert first.archived == 1
        assert first.has_more is True
        assert first.deferred_event_ids == [event_ids[1]]
        assert first.next_after_event_id == event_ids[1]

        second = retention.archive_audit_events(after_event_id=first.next_after_event_id)
        assert second.archived == 1
        assert second.next_after_event_id == event_ids[2]
        assert second.deferred_event_ids == []
    finally:
        repository.close()


def test_ancestor_directory_fsync_failure_rolls_back_before_clear(
    queue_database, monkeypatch, tmp_path
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-ancestor', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-ancestor', occurred_at=old)
    latest = _insert_event(
        connection, job_id='job-ancestor', occurred_at=old + timedelta(minutes=1)
    )
    connection.commit()
    audit_before = len(_audit_rows(repository))
    archive_dir = tmp_path / 'fresh-parent' / 'archive'
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    real = retention_module._fsync_directory
    target = tmp_path

    def fail_ancestor(directory):
        if Path(directory) == target:
            raise OSError('synthetic ancestor fsync failure')
        real(directory)

    monkeypatch.setattr(retention_module, '_fsync_directory', fail_ancestor)
    for _ in range(2):
        with pytest.raises(OSError, match='synthetic ancestor fsync failure'):
            retention.run(now=NOW, kinds=('job_events',))
        assert _event_ids(connection, 'job-ancestor') == [event, latest]

    assert len(_audit_rows(repository)) == audit_before
    assert repository._connection.in_transaction is False
    assert not list(archive_dir.glob('*'))
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM business_retention_archives'
        ).fetchone()[0]
        == 0
    )
    monkeypatch.setattr(retention_module, '_fsync_directory', real)
    assert retention.run(now=NOW, kinds=('job_events',)).results['job_events'].cleared == 1


def test_audit_archive_metadata_failure_removes_published_files(tmp_path, monkeypatch) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-rollback.db'))
    try:
        repository.record_audit(
            actor='synthetic',
            action='synthetic_read',
            object_ref='/api/v1/objects/rollback',
            method='GET',
            status_code=200,
        )
        archive_dir = tmp_path / 'archive'
        retention = BusinessRetention(repository, archive_dir=archive_dir)

        def fail_metadata(*_args, **_kwargs):
            raise RuntimeError('synthetic metadata failure')

        monkeypatch.setattr(retention, '_insert_archive_record', fail_metadata)
        with pytest.raises(RuntimeError, match='synthetic metadata failure'):
            retention.archive_audit_events(limit=5)

        assert not list(archive_dir.glob('*'))
        assert len(_audit_rows(repository)) == 1
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


class _FailingCommit:
    """Connection proxy whose commit fails before reaching SQLite."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def __getattr__(self, name):
        return getattr(self._connection, name)

    def commit(self) -> None:
        raise RuntimeError('synthetic commit failure')


def test_uncertain_commit_keeps_published_files(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    _insert_job(connection, job_id='job-commit', status='succeeded', reconciled=1, updated_at=old)
    event = _insert_event(connection, job_id='job-commit', occurred_at=old)
    latest = _insert_event(connection, job_id='job-commit', occurred_at=old + timedelta(minutes=1))
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    retention.connection = cast(sqlite3.Connection, _FailingCommit(repository._connection))

    with pytest.raises(RuntimeError, match='synthetic commit failure'):
        retention.run(now=NOW, kinds=('job_events',))

    # The rollback succeeded but the commit outcome is unknown, so the verified
    # files stay for an operator instead of being deleted.
    assert list(archive_dir.glob('*.jsonl'))
    assert _event_ids(connection, 'job-commit') == [event, latest]
    assert repository._connection.in_transaction is False


# ----------------------------------------------------------------------
# Terminal job rows, payloads and idempotency aliases
# ----------------------------------------------------------------------


def _insert_terminal_job(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    status: str = 'succeeded',
    reconciled: int = 1,
    updated_at: datetime = NOW - timedelta(days=120),
    created_at: datetime | None = None,
    job_type: str = 'document_ingest',
    payload: object | None = None,
    idempotency_key: str | None = None,
    resource_key: str | None = None,
    result: object | None = None,
) -> str:
    resolved_id = _job_id(job_id)
    timestamp = _iso(updated_at)
    created = _iso(created_at or updated_at)
    payload_text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload or {'document_id': 'synthetic-doc'})
    )
    result_text = None if result is None else json.dumps(result)
    connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, '
        'resource_key, actor_subject, lease_owner, lease_token, lease_expires_at, '
        'cancellation_requested, available_at, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, 0, 3, 100, NULL, NULL, ?, ?, ?, ?, NULL, '
        'NULL, NULL, NULL, 0, ?, ?, ?)',
        (
            resolved_id,
            job_type,
            payload_text,
            'request-hash',
            status,
            result_text,
            reconciled,
            idempotency_key,
            resource_key,
            timestamp,
            created,
            timestamp,
        ),
    )
    return resolved_id


def _insert_job_events(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    occurred_at: datetime = NOW - timedelta(days=120),
    count: int = 2,
) -> list[int]:
    event_ids = []
    for index in range(count):
        cursor = connection.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
            'VALUES (?, ?, ?, NULL, 100, 1, NULL, ?)',
            (
                job_id,
                'progress' if index + 1 < count else 'succeeded',
                'succeeded',
                _iso(occurred_at + timedelta(minutes=index)),
            ),
        )
        event_ids.append(int(cursor.lastrowid or 0))
    return event_ids


def _insert_job_alias(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    alias: str,
    created_at: datetime = NOW - timedelta(days=120),
    actor_subject: str | None = None,
    job_type: str = 'document_ingest',
) -> None:
    connection.execute(
        'INSERT INTO business_job_idempotency_aliases '
        '(idempotency_key, actor_subject, job_type, job_id, created_at) '
        'VALUES (?, ?, ?, ?, ?)',
        (alias, actor_subject, job_type, job_id, _iso(created_at)),
    )


def test_terminal_job_retention_archives_reconciled_rows_and_preserves_active_work(
    queue_database,
) -> None:
    queue, repository = queue_database
    connection = queue._connection

    # An active queued job with primary and alias keys must never be retired,
    # even when every timestamp is old; both keys keep replaying the same row.
    active = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-active'},
        idempotency_key='active-key',
        resource_key='active-resource',
    )
    bound = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-active'},
        idempotency_key='active-alias',
        resource_key='active-resource',
    )
    assert bound.job_id == active.job_id
    old = NOW - timedelta(days=120)
    connection.execute(
        'UPDATE business_jobs SET created_at = ?, updated_at = ?, available_at = ? '
        'WHERE job_id = ?',
        (_iso(old), _iso(old), _iso(old), str(active.job_id)),
    )
    connection.execute(
        'UPDATE business_job_idempotency_aliases SET created_at = ? WHERE job_id = ?',
        (_iso(old), str(active.job_id)),
    )
    connection.commit()

    # A retained recent terminal job keeps its exact replay behavior.
    recent = _insert_terminal_job(
        connection,
        job_id='job-recent-terminal',
        updated_at=NOW - timedelta(days=10),
        idempotency_key='recent-key',
    )
    _insert_job_alias(connection, job_id=recent, alias='recent-alias', created_at=NOW)

    old_job = _insert_terminal_job(
        connection,
        job_id='job-old-terminal',
        updated_at=old,
        idempotency_key='old-key',
        result={'task_id': _job_id('job-old-terminal')},
    )
    _insert_job_alias(connection, job_id=old_job, alias='old-alias', created_at=old)
    old_events = _insert_job_events(connection, job_id=old_job, occurred_at=old)

    # Queue, in-flight and unreconciled terminal rows stay untouched.
    _insert_terminal_job(
        connection, job_id='job-queued', status='queued', reconciled=0, updated_at=old
    )
    _insert_terminal_job(
        connection, job_id='job-running', status='running', reconciled=0, updated_at=old
    )
    _insert_terminal_job(
        connection, job_id='job-retry', status='retry_wait', reconciled=0, updated_at=old
    )
    unreconciled = _insert_terminal_job(
        connection, job_id='job-unreconciled', status='failed', reconciled=0, updated_at=old
    )
    _insert_job_events(connection, job_id=unreconciled, occurred_at=old)
    connection.commit()

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    result = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']

    assert result.cleared == result.archived == 1
    assert result.skipped == 0
    assert not connection.execute(
        'SELECT 1 FROM business_jobs WHERE job_id = ?', (old_job,)
    ).fetchone()
    assert not connection.execute(
        'SELECT 1 FROM business_job_idempotency_aliases WHERE job_id = ?', (old_job,)
    ).fetchone()
    assert [
        row[0]
        for row in connection.execute(
            'SELECT event_id FROM business_job_events WHERE job_id = ?', (old_job,)
        ).fetchall()
    ] == []
    for preserved in (
        str(active.job_id),
        recent,
        _job_id('job-queued'),
        _job_id('job-running'),
        _job_id('job-retry'),
        unreconciled,
    ):
        assert connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (preserved,)
        ).fetchone()

    # Active and retained-terminal idempotency keys replay the original job.
    assert (
        queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-active'},
            idempotency_key='active-key',
            resource_key='active-resource',
        ).job_id
        == active.job_id
    )
    assert (
        queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-active'},
            idempotency_key='active-alias',
            resource_key='active-resource',
        ).job_id
        == active.job_id
    )
    # The archived job's keys are released only after its bounded window ended.
    replacement = _insert_terminal_job(
        connection,
        job_id='job-old-key-reuse',
        status='succeeded',
        reconciled=1,
        updated_at=NOW,
        idempotency_key='old-key',
    )
    connection.commit()
    assert replacement == _job_id('job-old-key-reuse')

    records = retention.read_archive(result.archive_ids[0])
    assert len(records) == 1
    record = records[0]
    assert record['job']['job_id'] == old_job
    assert record['job']['payload']
    assert record['job']['result'] == json.dumps({'task_id': old_job})
    assert [event['event_id'] for event in record['events']] == old_events
    assert record['idempotency_aliases'] == [
        {
            'idempotency_key': 'old-alias',
            'actor_subject': None,
            'job_type': 'document_ingest',
            'job_id': old_job,
            'created_at': _iso(old),
        }
    ]


def test_terminal_job_retention_restores_job_events_and_aliases_idempotently(
    queue_database,
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    start = NOW - timedelta(days=130)
    job = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-restore'},
        idempotency_key='restore-primary',
        resource_key='restore-resource',
        quota_actor='restore-actor',
        now=start,
    )
    bound = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-restore'},
        idempotency_key='restore-alias',
        resource_key='restore-resource',
        quota_actor='restore-actor',
        now=start,
    )
    assert bound.job_id == job.job_id
    claimed = queue.claim_next('worker-restore', lease_seconds=60, now=start)
    assert claimed is not None and claimed.job_id == job.job_id
    completed = queue.complete(
        job.job_id,
        claimed.lease_token,
        result={'task_id': _job_id('job-restore')},
        now=start,
    )
    assert completed.status is JobStatus.SUCCEEDED
    queue.mark_domain_reconciled(job.job_id)
    # make_reconciled stamps wall clock; move the terminal job back past every cutoff.
    connection.execute(
        'UPDATE business_jobs SET created_at = ?, updated_at = ?, available_at = ? '
        'WHERE job_id = ?',
        (_iso(start), _iso(start), _iso(start), str(job.job_id)),
    )
    connection.execute(
        'UPDATE business_job_idempotency_aliases SET created_at = ? WHERE job_id = ?',
        (_iso(start), str(job.job_id)),
    )
    connection.commit()
    event_ids = [
        row[0]
        for row in connection.execute(
            'SELECT event_id FROM business_job_events WHERE job_id = ? ORDER BY event_id',
            (str(job.job_id),),
        ).fetchall()
    ]
    assert len(event_ids) >= 2

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    result = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']
    assert result.archived == 1
    archive_id = result.archive_ids[0]
    assert (
        connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (str(job.job_id),)
        ).fetchone()
        is None
    )
    assert (
        connection.execute(
            'SELECT 1 FROM business_job_events WHERE job_id = ?', (str(job.job_id),)
        ).fetchone()
        is None
    )
    assert (
        connection.execute(
            'SELECT 1 FROM business_job_idempotency_aliases WHERE job_id = ?',
            (str(job.job_id),),
        ).fetchone()
        is None
    )

    restored = retention.restore(archive_id)
    assert restored.restored == 1
    assert (
        connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (str(job.job_id),)
        ).fetchone()
        is not None
    )
    assert [
        row[0]
        for row in connection.execute(
            'SELECT event_id FROM business_job_events WHERE job_id = ? ORDER BY event_id',
            (str(job.job_id),),
        ).fetchall()
    ] == event_ids
    for key in ('restore-primary', 'restore-alias'):
        replayed = queue.enqueue(
            'document_ingest',
            {'document_id': 'doc-restore'},
            idempotency_key=key,
            resource_key='restore-resource',
            quota_actor='restore-actor',
            now=start,
        )
        assert replayed.job_id == job.job_id

    again = retention.restore(archive_id)
    assert again.restored == 0
    assert again.skipped_existing == 1
    assert [
        row[0]
        for row in connection.execute(
            'SELECT event_id FROM business_job_events WHERE job_id = ? ORDER BY event_id',
            (str(job.job_id),),
        ).fetchall()
    ] == event_ids


def test_terminal_job_retention_protects_latest_generation_owner_for_live_samples(
    queue_database,
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    connection.execute(
        'INSERT INTO dataset_tasks '
        '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, status, '
        'progress, error, idempotency_key, created_at, updated_at) '
        "VALUES ('task-owner', 'dataset_generation', 'scenario-1', 1, 'graph-a', 'review', "
        '100, NULL, NULL, ?, ?)',
        (_iso(old), _iso(old)),
    )
    connection.execute(
        'INSERT INTO dataset_samples '
        '(sample_id, task_id, status, payload, created_at, updated_at) '
        "VALUES ('sample-owner', 'task-owner', 'approved', '{}', ?, ?)",
        (_iso(old), _iso(old)),
    )
    owner = _insert_terminal_job(
        connection,
        job_id='job-owner-latest',
        job_type='dataset_generation',
        payload={'task_id': 'task-owner'},
        created_at=old,
        updated_at=old,
        result={'task_id': 'task-owner', 'sample_ids': ['sample-owner']},
    )
    older = _insert_terminal_job(
        connection,
        job_id='job-owner-older',
        job_type='dataset_generation',
        payload={'task_id': 'task-owner'},
        created_at=old - timedelta(days=2),
        updated_at=old - timedelta(days=2),
    )
    connection.commit()

    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    result = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']

    assert result.cleared == 1
    assert connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (owner,)).fetchone()
    assert (
        connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (older,)).fetchone()
        is None
    )


def test_terminal_job_retention_cutoff_batch_dry_run_and_resume(queue_database) -> None:
    queue, repository = queue_database
    connection = queue._connection
    cutoff = NOW - timedelta(days=90)
    at_cutoff = _insert_terminal_job(
        connection, job_id='job-cutoff', updated_at=cutoff, idempotency_key='cutoff-key'
    )
    _insert_job_alias(connection, job_id=at_cutoff, alias='cutoff-alias', created_at=cutoff)
    after_cutoff = _insert_terminal_job(
        connection,
        job_id='job-after-cutoff',
        updated_at=cutoff + timedelta(seconds=1),
    )
    _insert_terminal_job(connection, job_id='job-cutoff-2', updated_at=cutoff - timedelta(days=1))
    _insert_terminal_job(connection, job_id='job-cutoff-3', updated_at=cutoff - timedelta(days=2))
    malformed = _insert_terminal_job(connection, job_id='job-malformed')
    connection.execute(
        "UPDATE business_jobs SET updated_at = '0000-00-00' WHERE job_id = ?", (malformed,)
    )
    connection.commit()
    policy = RetentionPolicy(batch_size=1, max_batches=2)
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir, policy=policy)

    planned = retention.run(now=NOW, kinds=('terminal_jobs',), dry_run=True).results[
        'terminal_jobs'
    ]
    assert planned.cleared == planned.archived == 1
    assert planned.has_more is True
    assert planned.archive_ids == []
    assert not archive_dir.exists()
    assert connection.execute('SELECT COUNT(*) FROM business_jobs').fetchone()[0] == 5

    first = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']
    assert first.cleared == 1
    assert first.has_more is True
    assert first.next_cursor is not None
    assert first.archive_ids
    second = retention.run(
        now=NOW,
        kinds=('terminal_jobs',),
        cursors={'terminal_jobs': first.next_cursor},
    ).results['terminal_jobs']
    assert second.cleared == 2
    assert second.next_cursor is not None
    third = retention.run(
        now=NOW,
        kinds=('terminal_jobs',),
        cursors={'terminal_jobs': second.next_cursor},
    ).results['terminal_jobs']
    assert third.cleared == 0
    assert third.has_more is False
    assert (
        connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (at_cutoff,)).fetchone()
        is None
    )
    assert connection.execute(
        'SELECT 1 FROM business_jobs WHERE job_id = ?', (after_cutoff,)
    ).fetchone()
    assert connection.execute(
        'SELECT 1 FROM business_jobs WHERE job_id = ?', (malformed,)
    ).fetchone()
    with pytest.raises(ValueError, match='cursor cutoff'):
        retention.run(
            now=NOW - timedelta(seconds=1),
            kinds=('terminal_jobs',),
            cursors={'terminal_jobs': first.next_cursor},
        )


def test_terminal_job_retention_failure_rolls_back_and_retry_succeeds(
    queue_database, monkeypatch
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    job = _insert_terminal_job(
        connection, job_id='job-rollback', updated_at=old, idempotency_key='rollback-key'
    )
    _insert_job_alias(connection, job_id=job, alias='rollback-alias', created_at=old)
    event_ids = _insert_job_events(connection, job_id=job, occurred_at=old)
    connection.commit()
    archive_dir = repository_archive_dir(queue.database_path)
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    audit_before = len(_audit_rows(repository))

    def fail_metadata(*_args, **_kwargs):
        raise RuntimeError('synthetic terminal job metadata failure')

    monkeypatch.setattr(retention, '_insert_archive_record', fail_metadata)
    with pytest.raises(RuntimeError, match='metadata failure'):
        retention.run(now=NOW, kinds=('terminal_jobs',))

    assert connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (job,)).fetchone()
    assert connection.execute(
        'SELECT 1 FROM business_job_idempotency_aliases WHERE job_id = ?', (job,)
    ).fetchone()
    assert _event_ids(connection, 'job-rollback') == event_ids
    assert len(_audit_rows(repository)) == audit_before
    assert not list(archive_dir.glob('*'))
    assert repository._connection.in_transaction is False

    monkeypatch.undo()
    retried = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']
    assert retried.cleared == 1
    assert (
        connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (job,)).fetchone()
        is None
    )


def test_terminal_job_retention_oversized_record_is_deferred_and_advances(
    queue_database, monkeypatch
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    old = NOW - timedelta(days=120)
    oversized = _insert_terminal_job(
        connection,
        job_id='job-oversized',
        updated_at=old,
        payload={'document_id': 'doc-huge', 'blob': 'x' * 5000},
    )
    normal = _insert_terminal_job(
        connection, job_id='job-normal', updated_at=old + timedelta(minutes=1)
    )
    connection.commit()
    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )
    monkeypatch.setattr(retention_module, 'MAX_ARCHIVE_RECORD_BYTES', 2048)

    result = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']

    assert result.deferred == 1
    assert result.archived == result.cleared == 1
    assert connection.execute(
        'SELECT 1 FROM business_jobs WHERE job_id = ?', (oversized,)
    ).fetchone()
    assert (
        connection.execute('SELECT 1 FROM business_jobs WHERE job_id = ?', (normal,)).fetchone()
        is None
    )


def test_concurrent_terminal_job_retention_archives_each_job_once(tmp_path) -> None:
    database_path = str(tmp_path / 'concurrent-terminal-jobs.db')
    queue = SQLiteJobQueue(database_path)
    first_repository = BusinessRepository(database_path)
    second_repository = BusinessRepository(database_path)
    try:
        connection = queue._connection
        old = NOW - timedelta(days=120)
        job_ids = []
        for index in range(6):
            job_id = _insert_terminal_job(
                connection,
                job_id=f'concurrent-job-{index}',
                updated_at=old + timedelta(seconds=index),
                idempotency_key=f'concurrent-key-{index}',
            )
            _insert_job_alias(
                connection,
                job_id=job_id,
                alias=f'concurrent-alias-{index}',
                created_at=old,
            )
            _insert_job_events(connection, job_id=job_id, occurred_at=old, count=1)
            job_ids.append(job_id)
        connection.commit()
        policy = RetentionPolicy(batch_size=2, max_batches=2)
        archive_dir = tmp_path / 'archive'
        first = BusinessRetention(first_repository, archive_dir=archive_dir, policy=policy)
        second = BusinessRetention(second_repository, archive_dir=archive_dir, policy=policy)
        barrier = Barrier(2)

        def run(retention: BusinessRetention):
            barrier.wait()
            return retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(run, (first, second)))

        assert sum(outcome.cleared for outcome in outcomes) == len(job_ids)
        assert sum(outcome.archived for outcome in outcomes) == len(job_ids)
        archived_ids = []
        for outcome in outcomes:
            for archive_id in outcome.archive_ids:
                archived_ids.extend(
                    record['job']['job_id'] for record in first.read_archive(archive_id)
                )
        assert sorted(archived_ids) == sorted(job_ids)
        assert connection.execute('SELECT COUNT(*) FROM business_jobs').fetchone()[0] == 0
        assert (
            connection.execute('SELECT COUNT(*) FROM business_job_idempotency_aliases').fetchone()[
                0
            ]
            == 0
        )
        assert connection.execute('SELECT COUNT(*) FROM business_job_events').fetchone()[0] == 0
    finally:
        second_repository.close()
        first_repository.close()
        queue.close()


def test_terminal_job_retention_does_not_delete_or_rewrite_audit_chain(
    queue_database,
) -> None:
    queue, repository = queue_database
    connection = queue._connection
    repository.record_audit(
        actor='synthetic',
        action='synthetic_read',
        object_ref='/api/v1/objects/0',
        method='GET',
        status_code=200,
    )
    old = NOW - timedelta(days=120)
    _insert_terminal_job(connection, job_id='job-audit', updated_at=old)
    connection.commit()
    retention = BusinessRetention(
        repository, archive_dir=repository_archive_dir(queue.database_path)
    )

    result = retention.run(now=NOW, kinds=('terminal_jobs',)).results['terminal_jobs']
    assert result.cleared == 1

    rows = _audit_rows(repository)
    assert rows[0]['action'] == 'synthetic_read'
    assert rows[-1]['action'] == 'business_retention_archived'
    _assert_hash_chain(repository)
    with pytest.raises(sqlite3.DatabaseError, match='append-only'):
        repository._connection.execute(
            'DELETE FROM audit_events WHERE event_id = ?', (rows[0]['event_id'],)
        )
