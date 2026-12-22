"""Bounded retention, verified archival and restore for business operational data."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import SQLiteJobQueue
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
    retention = BusinessRetention(repository, archive_dir=archive_dir)

    def fail_metadata(*_args, **_kwargs):
        raise RuntimeError('synthetic metadata failure')

    monkeypatch.setattr(retention, '_insert_archive_record', fail_metadata)
    with pytest.raises(RuntimeError, match='synthetic metadata failure'):
        retention.run(now=NOW, kinds=('job_events',))

    assert _event_ids(connection, 'job-meta') == [event, latest_event]
    assert repository._connection.in_transaction is False
    # The verified file is an unreferenced orphan, never a committed archive.
    assert list(archive_dir.glob('*.jsonl'))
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

        assert result.archived == 0
        assert result.skipped == 1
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
