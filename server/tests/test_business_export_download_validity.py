from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest

from graph_service.business.exports import (
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository


def _kwargs(**overrides):
    kwargs = {
        'actor': 'exporter-a',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v1',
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
        'content': b'{"instruction":"question","output":"answer"}\n',
    }
    kwargs.update(overrides)
    return kwargs


def test_default_download_validity_is_seven_days() -> None:
    repository = BusinessRepository(':memory:')
    try:
        manifest = new_export_manifest(**_kwargs(), business_repository=repository)
        assert (manifest.expires_at - manifest.created_at).days == 7
        assert int(repository.export_download_validity_days()) == 7
    finally:
        repository.close()


def test_boundary_download_validity_one_day() -> None:
    repository = BusinessRepository(':memory:', export_download_validity_days=1)
    try:
        manifest = new_export_manifest(**_kwargs(), business_repository=repository)
        assert (manifest.expires_at - manifest.created_at).days == 1
    finally:
        repository.close()


def test_settings_change_applies_to_new_exports_only() -> None:
    repository = BusinessRepository(':memory:')
    try:
        first = new_export_manifest(**_kwargs(), business_repository=repository)
        repository.update_system_settings({'export_download_validity_days': 14}, actor='admin')
        second = new_export_manifest(
            **_kwargs(sample_ids=['sample-2']), business_repository=repository
        )
        assert (first.expires_at - first.created_at).days == 7
        assert (second.expires_at - second.created_at).days == 14
    finally:
        repository.close()


def test_replay_does_not_extend_existing_archive() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    try:
        content = _kwargs()['content']
        manifest = new_export_manifest(**_kwargs(), business_repository=repository)
        created = exports.create(manifest, content)
        original_expiry = created.expires_at
        replayed = exports.create(
            new_export_manifest(**_kwargs(), business_repository=repository), content
        )
        assert replayed.export_id == created.export_id
        assert replayed.expires_at == original_expiry
        assert exports.get(created.export_id)[0].expires_at == original_expiry
    finally:
        repository.close()


def test_revoke_is_irreversible() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    try:
        content = _kwargs()['content']
        manifest = new_export_manifest(**_kwargs(), business_repository=repository)
        created = exports.create(manifest, content)
        revoked = exports.revoke(created.export_id, actor='admin', reason='test')
        assert revoked is not None
        assert revoked.revoked_at is not None
        with pytest.raises(ValueError, match='already revoked'):
            exports.revoke(created.export_id, actor='admin', reason='again')
    finally:
        repository.close()


def test_invalid_settings_update_rolls_back() -> None:
    repository = BusinessRepository(':memory:')
    try:
        with pytest.raises(ValueError):
            repository.update_system_settings({'export_download_validity_days': 0}, actor='admin')
        assert int(repository.export_download_validity_days()) == 7
        audits = repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'business_system_settings_updated'"
        ).fetchone()[0]
        assert audits == 0
    finally:
        repository.close()


def test_disabled_source_clears_archive() -> None:
    from graph_service.business.source_policy import set_source_export_policy

    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    try:
        content = _kwargs()['content']
        manifest = new_export_manifest(**_kwargs(), business_repository=repository)
        created = exports.create(manifest, content)
        set_source_export_policy(
            repository,
            'document-a',
            export_enabled=False,
            reason='disabled',
            actor='admin',
        )
        stored = exports.get(created.export_id)
        assert stored is not None
        assert stored[0].revoked_at is not None
        assert stored[1] == b''
    finally:
        repository.close()
