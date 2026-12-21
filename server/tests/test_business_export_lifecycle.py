from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from typing import Any
from uuid import uuid4

import pytest

from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository


def _manifest_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'actor': 'exporter-a',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v1',
        'sample_ids': ['sample-1'],
        'filters': {'task_id': 'task-1', 'status': 'approved'},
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


def _archive_row(repository: BusinessRepository, export_id) -> sqlite3.Row:
    row = repository._connection.execute(
        'SELECT export_id, payload, content, archived_at FROM dataset_exports WHERE export_id = ?',
        (str(export_id),),
    ).fetchone()
    assert row is not None
    return row


def test_equivalent_exports_share_an_actor_and_scope_bound_archive(tmp_path) -> None:
    database_path = str(tmp_path / 'exports.db')
    first_repository = BusinessRepository(database_path)
    second_repository = BusinessRepository(database_path)
    first_exports = DatasetExportRepository(first_repository)
    second_exports = DatasetExportRepository(second_repository)
    first = new_export_manifest(**_manifest_kwargs())
    retry = new_export_manifest(**_manifest_kwargs())
    barrier = Barrier(2)

    assert retry.export_id == first.export_id
    assert new_export_manifest(**{**_manifest_kwargs(), 'actor': 'exporter-b'}).export_id != (
        first.export_id
    )
    assert new_export_manifest(**{**_manifest_kwargs(), 'graph_scopes': {'graph-b'}}).export_id != (
        first.export_id
    )
    assert new_export_manifest(**{**_manifest_kwargs(), 'corpus_ids': {'corpus-b'}}).export_id != (
        first.export_id
    )

    def create(repository: DatasetExportRepository, manifest):
        barrier.wait()
        return repository.create(manifest, _manifest_kwargs()['content'])

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda args: create(*args),
                ((first_exports, first), (second_exports, retry)),
            )
        )

    assert [manifest.export_id for manifest in results] == [first.export_id, first.export_id]
    assert len(first_exports.list()) == 1
    stored = first_exports.get(first.export_id)
    assert stored is not None
    assert stored[1] == _manifest_kwargs()['content']
    assert first_exports.get(first.export_id) is not None
    audit_actions = [
        (row['action'], row['method'])
        for row in first_repository._connection.execute(
            'SELECT action, method FROM audit_events WHERE object_ref = ? ORDER BY event_id',
            (str(first.export_id),),
        ).fetchall()
    ]
    assert audit_actions == [
        ('dataset_export_created', 'POST'),
        ('dataset_export_downloaded', 'POST'),
    ]
    first_repository.close()
    second_repository.close()


def test_export_id_cannot_be_reused_for_another_actor_or_scope() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    original = new_export_manifest(**_manifest_kwargs())
    exports.create(original, _manifest_kwargs()['content'])

    for updates in (
        {'actor': 'exporter-b'},
        {'graph_scopes': ['graph-b']},
        {'corpus_ids': ['corpus-b']},
    ):
        colliding = original.model_copy(update=updates)
        with pytest.raises(ValueError, match='different export request'):
            exports.create(colliding, _manifest_kwargs()['content'])

    stored = exports.get(original.export_id)
    assert stored is not None
    assert stored[0].actor == 'exporter-a'
    assert stored[0].graph_scopes == ['graph-a']
    assert stored[0].corpus_ids == ['corpus-a']
    assert stored[1] == _manifest_kwargs()['content']


def test_export_and_initial_audits_roll_back_together_before_retry() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    manifest = new_export_manifest(**_manifest_kwargs())
    repository._connection.executescript(
        """
        CREATE TRIGGER fail_initial_export_download_audit
        BEFORE INSERT ON audit_events
        WHEN NEW.action = 'dataset_export_downloaded' AND NEW.method = 'POST'
        BEGIN
            SELECT RAISE(ABORT, 'injected initial audit failure');
        END;
        """
    )

    with pytest.raises(sqlite3.IntegrityError, match='injected initial audit failure'):
        exports.create(manifest, _manifest_kwargs()['content'])

    assert repository._connection.in_transaction is False
    assert repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0] == 0
    assert repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 0

    repository._connection.execute('DROP TRIGGER fail_initial_export_download_audit')
    created = exports.create(manifest, _manifest_kwargs()['content'])
    exports.create(new_export_manifest(**_manifest_kwargs()), _manifest_kwargs()['content'])

    assert repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0] == 1
    audit_actions = [
        row['action']
        for row in repository._connection.execute(
            'SELECT action FROM audit_events ORDER BY event_id'
        ).fetchall()
    ]
    assert audit_actions == ['dataset_export_created', 'dataset_export_downloaded']
    assert created.export_id == manifest.export_id


def test_revoke_removes_bytes_immediately_and_purge_preserves_history() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    active = new_export_manifest(**_manifest_kwargs(content=b'active'))
    expired = new_export_manifest(
        **_manifest_kwargs(content=b'expired', sample_ids=['sample-expired'])
    ).model_copy(
        update={
            'export_id': uuid4(),
            'expires_at': datetime.now(UTC) - timedelta(seconds=1),
        }
    )
    revoked = new_export_manifest(
        **_manifest_kwargs(content=b'revoked', sample_ids=['sample-revoked'])
    ).model_copy(update={'export_id': uuid4()})
    exports.create(active, b'active')
    exports.create(revoked, b'revoked')
    exports.create(expired, b'expired')

    revoked_manifest = exports.revoke(revoked.export_id, actor='admin', reason='scope revoked')
    assert revoked_manifest is not None
    revoked_row = _archive_row(repository, revoked.export_id)
    assert bytes(revoked_row['content']) == b''
    assert revoked_row['archived_at'] is None
    revocation_audit = repository._connection.execute(
        "SELECT details_json FROM audit_events WHERE action = 'dataset_export_revoked'"
    ).fetchone()
    assert revocation_audit is not None
    assert json.loads(revocation_audit['details_json']) == {'reason': 'scope revoked'}

    assert exports.purge_expired() == 2
    assert exports.purge_expired() == 0
    assert exports.get(expired.export_id) is None
    assert exports.get(revoked.export_id) is None
    assert bytes(_archive_row(repository, expired.export_id)['content']) == b''
    assert bytes(_archive_row(repository, revoked.export_id)['content']) == b''
    assert _archive_row(repository, expired.export_id)['archived_at'] is not None
    assert _archive_row(repository, revoked.export_id)['archived_at'] is not None

    history = {manifest.export_id: manifest for manifest in exports.list()}
    assert set(history) == {active.export_id, expired.export_id, revoked.export_id}
    assert history[revoked.export_id].revoked_by == 'admin'
    assert history[revoked.export_id].revocation_reason == 'scope revoked'
    expired_archived_at = history[expired.export_id].archived_at
    assert expired_archived_at is not None
    assert history[revoked.export_id].archived_at is not None
    cleanup_audit = repository._connection.execute(
        'SELECT actor, action, object_ref, method, details_json FROM audit_events '
        "WHERE action = 'dataset_export_payload_purged'"
    ).fetchone()
    assert cleanup_audit is not None
    assert cleanup_audit['actor'] == 'system'
    assert cleanup_audit['object_ref'] == str(expired.export_id)
    assert cleanup_audit['method'] == 'SYSTEM'
    assert json.loads(cleanup_audit['details_json']) == {
        'archived_at': expired_archived_at.isoformat(),
        'expires_at': expired.expires_at.isoformat(),
        'file_sha256': expired.file_sha256,
        'reason': 'expired',
    }
    assert exports.get(active.export_id) == (active, b'active')
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'dataset_export_revoked'"
        ).fetchone()[0]
        == 1
    )


def test_expired_access_purges_bytes_but_returns_manifest_for_expiry_check() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    manifest = new_export_manifest(**_manifest_kwargs(content=b'expiring-content')).model_copy(
        update={'expires_at': utc_now() - timedelta(seconds=1)}
    )
    exports.create(manifest, b'expiring-content')

    stored = exports.get(manifest.export_id)

    assert stored is not None
    assert stored[0].expires_at < utc_now()
    assert stored[0].archived_at is not None
    assert stored[1] == b''
    row = _archive_row(repository, manifest.export_id)
    assert bytes(row['content']) == b''
    assert row['archived_at'] is not None
    assert exports.get(manifest.export_id) is None
    assert [item.export_id for item in exports.list()] == [manifest.export_id]


def test_equivalent_replay_returns_stored_manifest_without_writing_audits(monkeypatch) -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    content = _manifest_kwargs()['content']
    manifest = new_export_manifest(**_manifest_kwargs())
    created = exports.create(manifest, content)
    audits_before = [
        tuple(row)
        for row in repository._connection.execute(
            'SELECT event_id, event_hash FROM audit_events ORDER BY event_id'
        ).fetchall()
    ]

    def fail_record_audit(**_kwargs: Any) -> None:
        raise AssertionError('equivalent replay must not write initial audits')

    monkeypatch.setattr(repository, 'record_audit', fail_record_audit)
    replayed = exports.create(new_export_manifest(**_manifest_kwargs()), content)

    assert replayed == created
    assert exports.get(created.export_id) == (created, content)
    assert [
        tuple(row)
        for row in repository._connection.execute(
            'SELECT event_id, event_hash FROM audit_events ORDER BY event_id'
        ).fetchall()
    ] == audits_before


def test_create_rejects_content_that_does_not_match_manifest_hash() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    manifest = new_export_manifest(**_manifest_kwargs(content=b'expected-content'))

    with pytest.raises(ValueError, match='file_sha256'):
        exports.create(manifest, b'other-content')
    with pytest.raises(ValueError, match='file_sha256'):
        exports.create(
            manifest.model_copy(update={'file_sha256': '0' * 64}),
            b'expected-content',
        )

    assert repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0] == 0
    assert repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 0
    assert repository._connection.in_transaction is False

    created = exports.create(manifest, b'expected-content')
    assert exports.get(created.export_id) == (manifest, b'expected-content')


def test_create_runs_before_persist_on_insert_and_retry_and_rolls_back_failures() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    content = _manifest_kwargs()['content']
    manifest = new_export_manifest(**_manifest_kwargs())
    calls: list[bool] = []

    def before_persist() -> None:
        calls.append(repository._connection.in_transaction)

    created = exports.create(manifest, content, before_persist=before_persist)
    retried = exports.create(
        new_export_manifest(**_manifest_kwargs()), content, before_persist=before_persist
    )

    assert calls == [True, True]
    assert retried.export_id == created.export_id
    assert exports.get(created.export_id) == (created, content)
    assert repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 2

    failed_manifest = new_export_manifest(**_manifest_kwargs(sample_ids=['sample-failed']))

    def fail_after_write() -> None:
        repository.record_audit(
            actor='callback',
            action='callback_event',
            object_ref=str(failed_manifest.export_id),
            method='TEST',
            status_code=500,
            commit=False,
        )
        raise RuntimeError('before persist failed')

    with pytest.raises(RuntimeError, match='before persist failed'):
        exports.create(failed_manifest, content, before_persist=fail_after_write)

    assert repository._connection.in_transaction is False
    failed_row = repository._connection.execute(
        'SELECT 1 FROM dataset_exports WHERE export_id = ?', (str(failed_manifest.export_id),)
    ).fetchone()
    assert failed_row is None
    assert repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 2

    def fail_retry() -> None:
        raise RuntimeError('retry before persist failed')

    with pytest.raises(RuntimeError, match='retry before persist failed'):
        exports.create(manifest, content, before_persist=fail_retry)

    assert repository._connection.in_transaction is False
    assert exports.get(created.export_id) == (created, content)
    assert repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 2


def test_expired_archive_collision_creates_fresh_export_without_lockout() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    content = b'first-export-content'
    expired = new_export_manifest(**_manifest_kwargs(content=content)).model_copy(
        update={'expires_at': utc_now() - timedelta(seconds=1)}
    )
    exports.create(expired, content)

    fresh_manifest = new_export_manifest(**_manifest_kwargs(content=content))
    fresh = exports.create(fresh_manifest, content)

    assert fresh.export_id != expired.export_id
    assert fresh.expires_at > utc_now()
    expired_row = _archive_row(repository, expired.export_id)
    assert expired_row['archived_at'] is not None
    assert bytes(expired_row['content']) == b''
    assert exports.get(expired.export_id) is None
    assert exports.get(fresh.export_id) == (fresh, content)
    cleanup_audit = repository._connection.execute(
        'SELECT object_ref FROM audit_events WHERE action = ?', ('dataset_export_payload_purged',)
    ).fetchone()
    assert cleanup_audit is not None
    assert cleanup_audit['object_ref'] == str(expired.export_id)
    assert {manifest.export_id for manifest in exports.list()} == {
        expired.export_id,
        fresh.export_id,
    }

    retry_manifest = new_export_manifest(**_manifest_kwargs(content=content))
    assert retry_manifest.export_id == expired.export_id
    retried = exports.create(retry_manifest, content)

    assert retried.export_id == fresh.export_id
    assert exports.get(fresh.export_id) == (fresh, content)
    assert len(exports.list()) == 2
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'dataset_export_payload_purged'"
        ).fetchone()[0]
        == 1
    )
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?', (str(expired.export_id),)
        ).fetchone()[0]
        == 3
    )
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?', (str(fresh.export_id),)
        ).fetchone()[0]
        == 2
    )


def test_revoked_archive_collision_does_not_resurrect_or_clear_revocation() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    content = b'secret-export-content'
    manifest = new_export_manifest(**_manifest_kwargs(content=content))
    exports.create(manifest, content)
    revoked = exports.revoke(manifest.export_id, actor='admin', reason='permission withdrawn')
    assert revoked is not None

    fresh_manifest = new_export_manifest(**_manifest_kwargs(content=content))
    assert fresh_manifest.export_id == manifest.export_id
    with pytest.raises(ValueError, match='revoked'):
        exports.create(fresh_manifest, content)

    row = _archive_row(repository, manifest.export_id)
    stored = DatasetExportManifest.model_validate_json(row['payload'])
    assert row['archived_at'] is None
    assert bytes(row['content']) == b''
    assert stored.revoked_at is not None
    assert stored.revoked_by == 'admin'
    assert stored.revocation_reason == 'permission withdrawn'
    assert repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0] == 1

    fetched = exports.get(manifest.export_id)
    assert fetched is not None
    assert fetched[0].revoked_at == stored.revoked_at
    assert fetched[0].revoked_by == 'admin'
    assert fetched[1] == b''
    with pytest.raises(ValueError, match='revoked'):
        exports.create(fresh_manifest, content)
    assert repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0] == 1
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'dataset_export_revoked'"
        ).fetchone()[0]
        == 1
    )


def test_revoked_replacement_blocks_replay_of_expired_request(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'exports.db'))
    try:
        exports = DatasetExportRepository(repository)
        content = b'revoked-replacement-content'
        expired = new_export_manifest(**_manifest_kwargs(content=content)).model_copy(
            update={'expires_at': utc_now() - timedelta(seconds=1)}
        )
        exports.create(expired, content)
        replacement = exports.create(
            new_export_manifest(**_manifest_kwargs(content=content)), content
        )

        assert replacement.export_id != expired.export_id
        assert _archive_row(repository, expired.export_id)['archived_at'] is not None
        revoked = exports.revoke(
            replacement.export_id, actor='admin', reason='permission withdrawn'
        )
        assert revoked is not None
        audits_before = repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events'
        ).fetchone()[0]

        replay_manifest = new_export_manifest(**_manifest_kwargs(content=content))
        assert replay_manifest.export_id == expired.export_id
        with pytest.raises(ValueError, match='revoked'):
            exports.create(replay_manifest, content)

        assert repository._connection.in_transaction is False
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0]
            == 2
        )
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]
            == audits_before
        )
        original_row = _archive_row(repository, expired.export_id)
        assert original_row['archived_at'] is not None
        assert bytes(original_row['content']) == b''
        stored = DatasetExportManifest.model_validate_json(
            _archive_row(repository, replacement.export_id)['payload']
        )
        assert stored.revoked_at is not None
        assert stored.revoked_by == 'admin'
        assert stored.revocation_reason == 'permission withdrawn'

        assert exports.purge_expired() == 1
        assert _archive_row(repository, replacement.export_id)['archived_at'] is not None
        with pytest.raises(ValueError, match='revoked'):
            exports.create(new_export_manifest(**_manifest_kwargs(content=content)), content)
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM dataset_exports').fetchone()[0]
            == 2
        )
        assert repository._connection.in_transaction is False

        other_requests = (
            _manifest_kwargs(content=b'other-sample-content', sample_ids=['sample-2']),
            _manifest_kwargs(content=b'other-actor-content', actor='exporter-b'),
            _manifest_kwargs(content=b'other-scope-content', graph_scopes={'graph-b'}),
        )
        for kwargs in other_requests:
            other = new_export_manifest(**kwargs)
            created = exports.create(other, kwargs['content'])
            assert created.export_id == other.export_id
            assert exports.get(other.export_id) == (other, kwargs['content'])
    finally:
        repository.close()


def test_stored_content_tampering_is_detected_on_retry() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    content = b'valid-export-content'
    manifest = new_export_manifest(**_manifest_kwargs(content=content))
    exports.create(manifest, content)
    repository._connection.execute(
        'UPDATE dataset_exports SET content = ? WHERE export_id = ?',
        (b'tampered-content', str(manifest.export_id)),
    )
    repository._connection.commit()

    retry_manifest = new_export_manifest(**_manifest_kwargs(content=content))
    with pytest.raises(ValueError, match='content differs'):
        exports.create(retry_manifest, content)

    assert repository._connection.in_transaction is False
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?', (str(manifest.export_id),)
        ).fetchone()[0]
        == 2
    )
