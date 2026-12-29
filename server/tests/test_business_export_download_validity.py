from __future__ import annotations

import json
from datetime import timedelta

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.exports import (
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.system_settings_router import router as system_settings_router

LEGACY_SETTING_KEYS = (
    'dataset_export_download_validity_days',
    'download_validity_days',
    'export_retention_days',
    'dataset_export_retention_days',
    'export_download_validity',
)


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


def _settings_audit_count(repository: BusinessRepository) -> int:
    row = repository._connection.execute(
        'SELECT COUNT(*) AS total FROM audit_events '
        "WHERE action = 'business_system_settings_updated'"
    ).fetchone()
    return int(row['total'])


def test_default_download_validity_is_seven_days() -> None:
    repository = BusinessRepository(':memory:')
    try:
        assert repository.export_download_validity_days == 7
        manifest = new_export_manifest(**_kwargs())
        assert manifest.expires_at - manifest.created_at == timedelta(days=7)
    finally:
        repository.close()


@pytest.mark.parametrize('days', [1, 3650])
def test_boundary_download_validity(days: int) -> None:
    repository = BusinessRepository(':memory:', export_download_validity_days=days)
    try:
        assert repository.export_download_validity_days == days
        manifest = new_export_manifest(
            **_kwargs(), export_download_validity_days=repository.export_download_validity_days
        )
        assert manifest.expires_at - manifest.created_at == timedelta(days=days)
    finally:
        repository.close()


@pytest.mark.parametrize('value', [0, -1, 3651, True, False, '7', 7.0, None])
def test_constructor_rejects_invalid_download_validity(value: object) -> None:
    with pytest.raises(ValueError, match='between 1 and 3650'):
        BusinessRepository(':memory:', export_download_validity_days=value)  # type: ignore[arg-type]


@pytest.mark.parametrize('value', [0, -1, 3651, True, False, '7', 7.0, None])
def test_manifest_rejects_invalid_download_validity(value: object) -> None:
    with pytest.raises(ValueError, match='between 1 and 3650'):
        new_export_manifest(**_kwargs(), export_download_validity_days=value)  # type: ignore[arg-type]


def test_settings_change_applies_to_new_exports_only() -> None:
    repository = BusinessRepository(':memory:')
    try:
        first = new_export_manifest(
            **_kwargs(), export_download_validity_days=repository.export_download_validity_days
        )
        repository.update_system_settings({'export_download_validity_days': 14}, actor='admin')
        second = new_export_manifest(
            **_kwargs(sample_ids=['sample-2']),
            export_download_validity_days=repository.export_download_validity_days,
        )
        assert repository.export_download_validity_days == 14
        assert first.expires_at - first.created_at == timedelta(days=7)
        assert second.expires_at - second.created_at == timedelta(days=14)
    finally:
        repository.close()


def test_stored_setting_persists_and_overrides_deployment_default(tmp_path) -> None:
    database_path = str(tmp_path / 'export-validity.db')
    repository = BusinessRepository(database_path)
    try:
        repository.update_system_settings(
            {'export_download_validity_days': 14}, actor='synthetic-admin'
        )
        stored = repository.get_system_settings()['export_download_validity_days']
        assert stored['value'] == '14'
        assert stored['updated_by'] == 'synthetic-admin'
        assert stored['updated_at']
        assert _settings_audit_count(repository) == 1
        event = repository._connection.execute(
            'SELECT actor, object_ref, details_json FROM audit_events '
            "WHERE action = 'business_system_settings_updated' ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
        assert event is not None
        assert event['actor'] == 'synthetic-admin'
        assert event['object_ref'] == '/api/v1/system-settings'
        assert json.loads(event['details_json']) == {
            'changed': {'export_download_validity_days': {'from': None, 'to': '14'}}
        }
    finally:
        repository.close()

    reopened = BusinessRepository(database_path, export_download_validity_days=30)
    try:
        assert reopened.export_download_validity_days == 14
        manifest = new_export_manifest(
            **_kwargs(), export_download_validity_days=reopened.export_download_validity_days
        )
        assert manifest.expires_at - manifest.created_at == timedelta(days=14)
    finally:
        reopened.close()


def test_replay_does_not_extend_existing_archive() -> None:
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    try:
        content = _kwargs()['content']
        manifest = new_export_manifest(
            **_kwargs(), export_download_validity_days=repository.export_download_validity_days
        )
        created = exports.create(manifest, content)
        original_expiry = created.expires_at
        repository.update_system_settings({'export_download_validity_days': 14}, actor='admin')
        replayed = exports.create(
            new_export_manifest(
                **_kwargs(),
                export_download_validity_days=repository.export_download_validity_days,
            ),
            content,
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
        manifest = new_export_manifest(
            **_kwargs(), export_download_validity_days=repository.export_download_validity_days
        )
        created = exports.create(manifest, content)
        revoked = exports.revoke(created.export_id, actor='admin', reason='test')
        assert revoked is not None
        assert revoked.revoked_at is not None
        with pytest.raises(ValueError, match='already revoked'):
            exports.revoke(created.export_id, actor='admin', reason='again')
    finally:
        repository.close()


@pytest.mark.parametrize('value', [0, -1, 3651, True, False, '7', 7.0, None])
def test_invalid_settings_update_is_rejected_without_write(value: object) -> None:
    repository = BusinessRepository(':memory:')
    try:
        with pytest.raises(ValueError, match='between 1 and 3650'):
            repository.update_system_settings(
                {'export_download_validity_days': value},
                actor='admin',
            )
        assert repository.export_download_validity_days == 7
        assert repository.get_system_settings() == {}
        assert _settings_audit_count(repository) == 0
    finally:
        repository.close()


@pytest.mark.parametrize('key', LEGACY_SETTING_KEYS)
def test_alias_setting_keys_are_rejected(key: str) -> None:
    repository = BusinessRepository(':memory:')
    try:
        with pytest.raises(ValueError, match='unknown system setting'):
            repository.update_system_settings({key: 14}, actor='admin')
        assert repository.get_system_settings() == {}
        assert repository.export_download_validity_days == 7
        assert _settings_audit_count(repository) == 0
    finally:
        repository.close()


def test_disabled_source_clears_archive() -> None:
    from graph_service.business.source_policy import set_source_export_policy

    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    try:
        content = _kwargs()['content']
        manifest = new_export_manifest(
            **_kwargs(), export_download_validity_days=repository.export_download_validity_days
        )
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


@pytest.mark.asyncio
async def test_system_settings_api_exposes_and_validates_canonical_export_validity() -> None:
    repository = BusinessRepository(':memory:', export_download_validity_days=9)
    api = FastAPI()
    api.include_router(system_settings_router)
    admin = BusinessPrincipal(
        subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    reviewer = BusinessPrincipal(subject='synthetic-reviewer', roles={BusinessRole.REVIEWER})
    current = {'principal': admin}
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_business_principal] = lambda: current['principal']
    expected_keys = {
        'scenario_review_separation',
        'scenario_review_separation_override',
        'scenario_review_separation_updated_at',
        'scenario_review_separation_updated_by',
        'export_download_validity_days',
        'export_download_validity_days_override',
        'export_download_validity_days_updated_at',
        'export_download_validity_days_updated_by',
    }
    try:
        async with AsyncClient(
            transport=ASGITransport(app=api), base_url='http://settings.test'
        ) as client:
            initial = await client.get('/api/v1/system-settings')
            assert initial.status_code == 200
            assert set(initial.json()) == expected_keys
            assert initial.json()['export_download_validity_days'] == 9
            assert initial.json()['export_download_validity_days_override'] is None
            assert initial.json()['export_download_validity_days_updated_at'] is None
            assert initial.json()['export_download_validity_days_updated_by'] is None

            current['principal'] = reviewer
            denied = await client.patch(
                '/api/v1/system-settings', json={'export_download_validity_days': 14}
            )
            assert denied.status_code == 403

            current['principal'] = admin
            invalid_payloads = [
                {'export_download_validity_days': value}
                for value in (0, 3651, '14', 14.0, True, None)
            ] + [{key: 14} for key in LEGACY_SETTING_KEYS]
            for payload in invalid_payloads:
                rejected = await client.patch('/api/v1/system-settings', json=payload)
                assert rejected.status_code == 422, payload
            assert repository.get_system_settings() == {}
            assert repository.export_download_validity_days == 9
            assert _settings_audit_count(repository) == 0

            updated = await client.patch(
                '/api/v1/system-settings', json={'export_download_validity_days': 14}
            )
            assert updated.status_code == 200
            assert set(updated.json()) == expected_keys
            assert updated.json()['export_download_validity_days'] == 14
            assert updated.json()['export_download_validity_days_override'] == 14
            assert updated.json()['export_download_validity_days_updated_by'] == 'synthetic-admin'
            assert updated.json()['export_download_validity_days_updated_at']
            assert repository.export_download_validity_days == 14
            assert repository.get_system_settings()['export_download_validity_days']['value'] == '14'
            assert _settings_audit_count(repository) == 1
            event = repository._connection.execute(
                'SELECT details_json FROM audit_events '
                "WHERE action = 'business_system_settings_updated' "
                'ORDER BY event_id DESC LIMIT 1'
            ).fetchone()
            assert event is not None
            assert json.loads(event['details_json']) == {
                'changed': {'export_download_validity_days': {'from': None, 'to': '14'}}
            }

            unchanged = await client.patch(
                '/api/v1/system-settings', json={'export_download_validity_days': 14}
            )
            assert unchanged.status_code == 200
            assert _settings_audit_count(repository) == 1
    finally:
        repository.close()
