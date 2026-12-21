from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from business_core.documents import DocumentChunk, PageContent, SourceLocator
from httpx import ASGITransport, AsyncClient

import graph_service.business_app as business_app_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import get_document_store
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.models import ScenarioTemplateCreate, utc_now
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.source_policy import (
    SOURCE_EXPORT_POLICY_TABLE,
    disabled_export_sources,
    ensure_source_policy_schema,
    get_source_export_policy,
    set_source_export_policy,
)
from graph_service.business_app import app


def _save_document(
    store: DocumentStore,
    *,
    document_id: str = 'document-a',
    corpus_id: str = 'corpus-a',
    group_id: str = 'graph-a',
    authorization_note: str = 'Public status and rights wording must not gate admission.',
) -> StoredDocument:
    text = f'Source text for {document_id}.'
    document = StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=f'{document_id}.md',
        file_name=f'{document_id}.md',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        title=f'Title for {document_id}',
        authorization_note=authorization_note,
        parser_version='parser-v1',
        page_count=1,
        status='parsed',
        pages=[PageContent(document_id=document_id, page_number=1, text=text)],
        chunks=[
            DocumentChunk(
                chunk_id=f'{corpus_id}:{document_id}:0',
                document_id=document_id,
                corpus_id=corpus_id,
                group_id=group_id,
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
    saved, created = store.save(document)
    assert created
    return saved


def _manifest(
    source_document_ids: set[str],
    *,
    sample_id: str = 'sample-a',
    content: bytes = b'{"instruction":"q","output":"a"}\n',
    source_document_versions: list[dict[str, str]] | None = None,
) -> DatasetExportManifest:
    return new_export_manifest(
        actor='export-owner',
        format='alpaca',
        schema_version='alpaca.single-turn.v1',
        sample_ids=[sample_id],
        filters={'status': 'approved', 'sample_id': sample_id},
        graph_scopes={'graph-a'},
        corpus_ids={'corpus-a'},
        source_document_ids=source_document_ids,
        source_document_versions=(
            source_document_versions
            if source_document_versions is not None
            else [{'document_id': item} for item in sorted(source_document_ids)]
        ),
        scenario_snapshot_versions=set(),
        scenario_snapshot_hashes=[],
        template_versions=set(),
        code_version='test-version',
        validation={'passed': True},
        file_name=f'{sample_id}.jsonl',
        media_type='application/x-ndjson',
        content=content,
    )


def _create_export(
    repository: BusinessRepository,
    sources: set[str],
    *,
    sample_id: str,
    content: bytes,
) -> DatasetExportManifest:
    manifest = _manifest(sources, sample_id=sample_id, content=content)
    DatasetExportRepository(repository).create(manifest, content)
    return manifest


def _export_row(repository: BusinessRepository, export_id) -> sqlite3.Row:
    row = repository._connection.execute(
        'SELECT export_id, created_at, payload, content, archived_at '
        'FROM dataset_exports WHERE export_id = ?',
        (str(export_id),),
    ).fetchone()
    assert row is not None
    return row


def test_default_policy_and_read_only_helper_work_on_fresh_and_existing_databases(tmp_path):
    database_path = str(tmp_path / 'fresh-policy.db')
    repository = BusinessRepository(database_path)
    try:
        table = repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (SOURCE_EXPORT_POLICY_TABLE,),
        ).fetchone()
        assert table is None

        assert disabled_export_sources(repository, {'document-a'}) == set()
        assert repository._connection.in_transaction is False
        default_policy = get_source_export_policy(repository, 'document-a')
        assert default_policy.export_enabled is True
        assert default_policy.reason.strip()
        assert default_policy.updated_at is None
        assert repository._connection.in_transaction is False

        table = repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (SOURCE_EXPORT_POLICY_TABLE,),
        ).fetchone()
        assert table is None

        template = repository.create_template(ScenarioTemplateCreate(name='Existing data'))
        ensure_source_policy_schema(repository)
        ensure_source_policy_schema(repository)
        assert repository.get_template(template.template_id) is not None
        assert repository._connection.in_transaction is False
    finally:
        repository.close()

    reopened = BusinessRepository(database_path)
    try:
        ensure_source_policy_schema(reopened)
        set_source_export_policy(
            reopened,
            'document-a',
            export_enabled=False,
            reason='  Rights withdrawal  ',
            actor='policy-admin',
        )
        assert reopened._connection.in_transaction is False
    finally:
        reopened.close()

    verified = BusinessRepository(database_path)
    try:
        ensure_source_policy_schema(verified)
        policy = get_source_export_policy(verified, 'document-a')
        assert policy.export_enabled is False
        assert policy.reason == 'Rights withdrawal'
        assert policy.updated_by == 'policy-admin'
        assert disabled_export_sources(verified, {'document-a', 'document-b'}) == {'document-a'}
    finally:
        verified.close()


def test_disabled_export_sources_is_read_only_inside_existing_transaction(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'transaction.db'))
    try:
        ensure_source_policy_schema(repository)
        set_source_export_policy(
            repository,
            'document-a',
            export_enabled=False,
            reason='local policy',
            actor='policy-admin',
        )
        repository._connection.execute('BEGIN IMMEDIATE')
        repository._connection.execute(
            f'UPDATE {SOURCE_EXPORT_POLICY_TABLE} SET reason = ? WHERE document_id = ?',
            ('uncommitted reason', 'document-a'),
        )

        assert disabled_export_sources(repository, {'document-a', 'document-b'}) == {'document-a'}
        assert repository._connection.in_transaction is True
        assert get_source_export_policy(repository, 'document-a').reason == 'uncommitted reason'

        repository._connection.rollback()
        assert repository._connection.in_transaction is False
        assert get_source_export_policy(repository, 'document-a').reason == 'local policy'
    finally:
        repository.close()


def test_disable_revokes_and_zeroes_matching_exports_including_secondary_sources(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'policy.db'))
    try:
        ensure_source_policy_schema(repository)
        primary = _create_export(
            repository,
            {'document-b'},
            sample_id='sample-primary',
            content=b'primary payload bytes',
        )
        secondary = _create_export(
            repository,
            {'document-a', 'document-b'},
            sample_id='sample-secondary',
            content=b'secondary payload bytes',
        )
        version_only = _manifest(
            {'document-a'},
            sample_id='sample-version-only',
            content=b'version-only payload bytes',
            source_document_versions=[{'document_id': 'document-b'}],
        )
        DatasetExportRepository(repository).create(version_only, b'version-only payload bytes')
        unrelated = _create_export(
            repository,
            {'document-c'},
            sample_id='sample-unrelated',
            content=b'unrelated payload bytes',
        )
        archived = _create_export(
            repository,
            {'document-a', 'document-b'},
            sample_id='sample-archived',
            content=b'archived payload bytes',
        )
        archived_at = (utc_now() - timedelta(days=30)).isoformat()
        repository._connection.execute(
            'UPDATE dataset_exports SET archived_at = ? WHERE export_id = ?',
            (archived_at, str(archived.export_id)),
        )
        repository._connection.commit()

        before_rows = {
            manifest.export_id: _export_row(repository, manifest.export_id)
            for manifest in (primary, secondary, version_only, unrelated, archived)
        }
        before_audit_count = repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events'
        ).fetchone()[0]

        policy = set_source_export_policy(
            repository,
            'document-b',
            export_enabled=False,
            reason='  Rights holder export hold  ',
            actor='policy-admin',
        )

        assert policy.export_enabled is False
        assert policy.reason == 'Rights holder export hold'
        assert policy.updated_by == 'policy-admin'
        assert disabled_export_sources(repository, {'document-a', 'document-b'}) == {'document-b'}

        for manifest in (primary, secondary, version_only):
            row = _export_row(repository, manifest.export_id)
            assert bytes(row['content']) == b''
            stored = DatasetExportManifest.model_validate_json(row['payload'])
            expected = DatasetExportManifest.model_validate_json(
                before_rows[manifest.export_id]['payload']
            )
            assert stored.model_dump(exclude={'revoked_at', 'revoked_by', 'revocation_reason'}) == (
                expected.model_dump(exclude={'revoked_at', 'revoked_by', 'revocation_reason'})
            )
            assert stored.revoked_at is not None
            assert stored.revoked_by == 'policy-admin'
            assert stored.revocation_reason == 'Rights holder export hold'
            assert row['created_at'] == before_rows[manifest.export_id]['created_at']
            assert row['archived_at'] == before_rows[manifest.export_id]['archived_at']

        unrelated_row = _export_row(repository, unrelated.export_id)
        assert bytes(unrelated_row['content']) == b'unrelated payload bytes'
        assert unrelated_row['payload'] == before_rows[unrelated.export_id]['payload']
        assert unrelated_row['archived_at'] is None

        archived_row = _export_row(repository, archived.export_id)
        assert bytes(archived_row['content']) == b''
        assert archived_row['payload'] == before_rows[archived.export_id]['payload']
        assert archived_row['archived_at'] == before_rows[archived.export_id]['archived_at']
        assert archived_row['created_at'] == before_rows[archived.export_id]['created_at']

        revoked_events = repository._connection.execute(
            'SELECT actor, method, object_ref, details_json FROM audit_events '
            "WHERE action = 'dataset_export_revoked' ORDER BY event_id"
        ).fetchall()
        assert {row['object_ref'] for row in revoked_events} == {
            str(primary.export_id),
            str(secondary.export_id),
            str(version_only.export_id),
        }
        for event in revoked_events:
            assert event['actor'] == 'policy-admin'
            assert event['method'] == 'PUT'
            assert json.loads(event['details_json']) == {'reason': 'Rights holder export hold'}

        policy_events = repository._connection.execute(
            'SELECT actor, method, object_ref, details_json FROM audit_events '
            "WHERE action = 'source_export_policy_updated' ORDER BY event_id"
        ).fetchall()
        assert len(policy_events) == 1
        assert policy_events[0]['actor'] == 'policy-admin'
        assert policy_events[0]['method'] == 'PUT'
        assert policy_events[0]['object_ref'] == 'document-b'
        policy_details = json.loads(policy_events[0]['details_json'])
        assert policy_details['document_id'] == 'document-b'
        assert policy_details['export_enabled'] is False
        assert policy_details['reason'] == 'Rights holder export hold'
        assert set(policy_details['revoked_export_ids']) == {
            str(primary.export_id),
            str(secondary.export_id),
            str(version_only.export_id),
        }
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]
            >= before_audit_count + 4
        )

        reenabled = set_source_export_policy(
            repository,
            'document-b',
            export_enabled=True,
            reason='Hold released',
            actor='policy-admin',
        )
        assert reenabled.export_enabled is True
        assert disabled_export_sources(repository, {'document-a', 'document-b'}) == set()
        assert reenabled.reason == 'Hold released'

        for manifest in (primary, secondary, version_only):
            row = _export_row(repository, manifest.export_id)
            assert bytes(row['content']) == b''
            stored = DatasetExportManifest.model_validate_json(row['payload'])
            assert stored.revoked_at is not None
            assert stored.revoked_by == 'policy-admin'
            assert stored.revocation_reason == 'Rights holder export hold'

        assert bytes(_export_row(repository, archived.export_id)['content']) == b''
        assert bytes(_export_row(repository, unrelated.export_id)['content']) == (
            b'unrelated payload bytes'
        )
    finally:
        repository.close()


@pytest.mark.parametrize(
    'failing_action',
    ['dataset_export_revoked', 'source_export_policy_updated'],
)
def test_disable_rolls_back_policy_payloads_and_audit_together(tmp_path, failing_action):
    repository = BusinessRepository(str(tmp_path / f'{failing_action}.db'))
    try:
        ensure_source_policy_schema(repository)
        export = _create_export(
            repository,
            {'document-a'},
            sample_id='sample-atomic',
            content=b'atomic payload',
        )
        before = _export_row(repository, export.export_id)
        before_audit_count = repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events'
        ).fetchone()[0]
        repository._connection.execute(
            f"""CREATE TRIGGER reject_policy_audit
                BEFORE INSERT ON audit_events
                WHEN NEW.action = '{failing_action}'
                BEGIN
                    SELECT RAISE(ABORT, 'injected audit failure');
                END"""
        )

        with pytest.raises(sqlite3.IntegrityError, match='injected audit failure'):
            set_source_export_policy(
                repository,
                'document-a',
                export_enabled=False,
                reason='atomic failure test',
                actor='policy-admin',
            )

        assert repository._connection.in_transaction is False
        assert get_source_export_policy(repository, 'document-a').export_enabled is True
        assert disabled_export_sources(repository, {'document-a'}) == set()
        after = _export_row(repository, export.export_id)
        assert bytes(after['content']) == b'atomic payload'
        assert after['payload'] == before['payload']
        assert after['archived_at'] is None
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]
            == before_audit_count
        )
    finally:
        repository.close()


@pytest_asyncio.fixture
async def policy_harness(tmp_path, monkeypatch) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'api-policy.db')
    repository = BusinessRepository(database_path)
    ensure_source_policy_schema(repository)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    users = BusinessUserStore(database_path, audit_repository=repository)
    document = _save_document(documents)

    def add_user(username: str, roles: list[str], corpus_ids=None, graph_scopes=None):
        user = users.create_user(
            username=username,
            password='policy-test-password',
            roles=roles,
            corpus_ids=set(corpus_ids) if corpus_ids is not None else None,
            graph_scopes=set(graph_scopes) if graph_scopes is not None else None,
        )
        token = users.create_session(username, 'policy-test-password')
        assert token is not None
        return user, {'Authorization': f'Bearer {token[0]}'}

    admin, admin_headers = add_user('policy-admin', ['system_admin'])
    preparer, preparer_headers = add_user(
        'policy-preparer',
        ['data_preparer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    wrong_corpus, wrong_corpus_headers = add_user(
        'wrong-corpus',
        ['data_preparer'],
        corpus_ids={'corpus-b'},
        graph_scopes={'graph-a'},
    )
    wrong_graph, wrong_graph_headers = add_user(
        'wrong-graph',
        ['data_preparer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-b'},
    )

    overrides = {
        get_business_user_store: lambda: users,
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://policy.test'
        ) as client:
            yield SimpleNamespace(
                client=client,
                repository=repository,
                documents=documents,
                users=users,
                document=document,
                admin=admin,
                admin_headers=admin_headers,
                preparer=preparer,
                preparer_headers=preparer_headers,
                wrong_corpus_headers=wrong_corpus_headers,
                wrong_graph_headers=wrong_graph_headers,
            )
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        users.close()
        documents.close()
        repository.close()


@pytest.mark.asyncio
async def test_export_policy_api_requires_authentication_admin_and_scopes(policy_harness):
    harness = policy_harness
    url = f'/api/v1/documents/{harness.document.document_id}/export-policy'

    assert (await harness.client.get(url)).status_code == 401
    assert (
        await harness.client.put(url, json={'export_enabled': False, 'reason': 'unauth'})
    ).status_code == 401

    default = await harness.client.get(url, headers=harness.preparer_headers)
    assert default.status_code == 200, default.text
    default_body = default.json()
    assert default_body['document_id'] == harness.document.document_id
    assert default_body['export_enabled'] is True
    assert default_body['reason'].strip()

    assert (await harness.client.get(url, headers=harness.wrong_corpus_headers)).status_code == 403
    assert (await harness.client.get(url, headers=harness.wrong_graph_headers)).status_code == 403
    assert (
        await harness.client.get(
            '/api/v1/documents/missing-document/export-policy',
            headers=harness.admin_headers,
        )
    ).status_code == 404

    denied = await harness.client.put(
        url,
        headers=harness.preparer_headers,
        json={'export_enabled': False, 'reason': 'not an admin'},
    )
    assert denied.status_code == 403

    for invalid in (
        {'export_enabled': False},
        {'export_enabled': False, 'reason': ''},
        {'export_enabled': False, 'reason': '   '},
        {'export_enabled': 'false', 'reason': 'wrong type'},
        {'export_enabled': False, 'reason': 'ok', 'unexpected': True},
    ):
        response = await harness.client.put(url, headers=harness.admin_headers, json=invalid)
        assert response.status_code == 422, (invalid, response.text)
        assert (
            get_source_export_policy(
                harness.repository, harness.document.document_id
            ).export_enabled
            is True
        )

    disabled = await harness.client.put(
        url,
        headers=harness.admin_headers,
        json={'export_enabled': False, 'reason': '  Rights request  '},
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()['export_enabled'] is False
    assert disabled.json()['reason'] == 'Rights request'
    assert disabled.json()['document_id'] == harness.document.document_id
    assert disabled_export_sources(harness.repository, {harness.document.document_id}) == {
        harness.document.document_id
    }

    scoped_read = await harness.client.get(url, headers=harness.preparer_headers)
    assert scoped_read.status_code == 200
    assert scoped_read.json()['export_enabled'] is False
    assert scoped_read.json()['reason'] == 'Rights request'

    enabled = await harness.client.put(
        url,
        headers=harness.admin_headers,
        json={'export_enabled': True, 'reason': 'Cleared for export'},
    )
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()['export_enabled'] is True
    assert enabled.json()['reason'] == 'Cleared for export'
    assert disabled_export_sources(harness.repository, {harness.document.document_id}) == set()

    policy_events = harness.repository._connection.execute(
        'SELECT actor, object_ref, details_json FROM audit_events '
        "WHERE action = 'source_export_policy_updated' ORDER BY event_id"
    ).fetchall()
    assert [(event['actor'], event['object_ref']) for event in policy_events] == [
        ('policy-admin', harness.document.document_id),
        ('policy-admin', harness.document.document_id),
    ]
    assert json.loads(policy_events[0]['details_json'])['reason'] == 'Rights request'
    assert json.loads(policy_events[1]['details_json'])['reason'] == 'Cleared for export'


@pytest.mark.asyncio
async def test_api_disable_revokes_payloads_and_reenable_keeps_them_revoked(policy_harness):
    harness = policy_harness
    document_id = harness.document.document_id
    export = _create_export(
        harness.repository,
        {document_id},
        sample_id='sample-api-policy',
        content=b'api policy payload',
    )
    url = f'/api/v1/documents/{document_id}/export-policy'

    disabled = await harness.client.put(
        url,
        headers=harness.admin_headers,
        json={'export_enabled': False, 'reason': 'API rights hold'},
    )
    assert disabled.status_code == 200, disabled.text
    row = _export_row(harness.repository, export.export_id)
    assert bytes(row['content']) == b''
    manifest = DatasetExportManifest.model_validate_json(row['payload'])
    assert manifest.revoked_by == harness.admin['username']
    assert manifest.revocation_reason == 'API rights hold'

    enabled = await harness.client.put(
        url,
        headers=harness.admin_headers,
        json={'export_enabled': True, 'reason': 'API hold released'},
    )
    assert enabled.status_code == 200, enabled.text
    still_baseline = _export_row(harness.repository, export.export_id)
    assert bytes(still_baseline['content']) == b''
    stored_manifest = DatasetExportManifest.model_validate_json(still_baseline['payload'])
    assert stored_manifest.revoked_at is not None
    assert stored_manifest.revocation_reason == 'API rights hold'
    assert disabled_export_sources(harness.repository, {document_id}) == set()
    assert (await harness.client.get(url, headers=harness.admin_headers)).json()[
        'export_enabled'
    ] is True


async def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError('condition was not met before timeout')
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_scheduled_cleanup_loop_purges_expired_exports_until_cancelled(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'scheduled-cleanup.db'))
    try:
        content = b'scheduled expiry payload'
        manifest = _manifest(
            {'document-a'}, sample_id='sample-scheduled', content=content
        ).model_copy(update={'expires_at': utc_now() - timedelta(seconds=1)})
        DatasetExportRepository(repository).create(manifest, content)
        task = asyncio.create_task(
            business_app_module._export_expiry_cleanup_loop(repository, interval_seconds=0.01)
        )
        try:
            await _wait_until(
                lambda: _export_row(repository, manifest.export_id)['archived_at'] is not None
            )
            row = _export_row(repository, manifest.export_id)
            assert bytes(row['content']) == b''
            assert DatasetExportManifest.model_validate_json(row['payload']).archived_at is not None
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_scheduled_cleanup_loop_continues_after_purge_failure(tmp_path, monkeypatch):
    calls: list[int] = []

    class FlakyExports:
        def __init__(self, _repository):
            pass

        def purge_expired(self):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError('transient purge failure')
            return 0

    repository = BusinessRepository(str(tmp_path / 'cleanup-failure.db'))
    monkeypatch.setattr(business_app_module, 'DatasetExportRepository', FlakyExports)
    task = asyncio.create_task(
        business_app_module._export_expiry_cleanup_loop(repository, interval_seconds=0.01)
    )
    try:
        await _wait_until(lambda: len(calls) >= 2)
        assert not task.done()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        repository.close()


@pytest.mark.asyncio
async def test_lifespan_schedules_export_cleanup_and_cancels_on_shutdown(tmp_path, monkeypatch):
    repository = BusinessRepository(str(tmp_path / 'lifespan-cleanup.db'))
    content = b'lifespan scheduled payload'
    manifest = _manifest({'document-a'}, sample_id='sample-lifespan', content=content)
    DatasetExportRepository(repository).create(manifest, content)

    async def fake_initialize_graphiti(_settings):
        return None

    monkeypatch.setattr(
        business_app_module,
        'get_business_user_store',
        lambda: SimpleNamespace(has_users=lambda: True),
    )
    monkeypatch.setattr(business_app_module, 'get_document_store', lambda: object())
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: SimpleNamespace())
    monkeypatch.setattr(business_app_module, 'initialize_graphiti', fake_initialize_graphiti)
    monkeypatch.setattr(business_app_module, 'EXPORT_CLEANUP_INTERVAL_SECONDS', 0.01)

    baseline_tasks = set(asyncio.all_tasks())
    cleanup_task = None
    try:
        async with business_app_module.lifespan(app):
            scheduled_tasks = set(asyncio.all_tasks()) - baseline_tasks - {asyncio.current_task()}
            assert len(scheduled_tasks) == 1
            cleanup_task = scheduled_tasks.pop()
            assert (
                repository._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (SOURCE_EXPORT_POLICY_TABLE,),
                ).fetchone()
                is not None
            )
            assert bytes(_export_row(repository, manifest.export_id)['content']) == content
            expired = DatasetExportManifest.model_validate_json(
                _export_row(repository, manifest.export_id)['payload']
            ).model_copy(update={'expires_at': utc_now() - timedelta(seconds=1)})
            repository._connection.execute(
                'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
                (expired.model_dump_json(), str(manifest.export_id)),
            )
            repository._connection.commit()
            await _wait_until(
                lambda: _export_row(repository, manifest.export_id)['archived_at'] is not None
            )
            purged_row = _export_row(repository, manifest.export_id)
            assert bytes(purged_row['content']) == b''
            assert DatasetExportManifest.model_validate_json(purged_row['payload']).archived_at
        assert cleanup_task is not None
        assert cleanup_task.cancelled()
    finally:
        if cleanup_task is not None and not cleanup_task.done():
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
        repository.close()
