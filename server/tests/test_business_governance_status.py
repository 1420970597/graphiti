from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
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
from graph_service.business.exports import DatasetExportRepository, new_export_manifest
from graph_service.business.identity import BusinessUserStore
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TemplateStatus,
    utc_now,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.source_deletion import (
    DOCUMENT_DELETION_REQUEST_TABLE,
    create_document_deletion_request,
    current_source_snapshot,
    ensure_source_deletion_schema,
)
from graph_service.business.source_policy import (
    SOURCE_EXPORT_POLICY_TABLE,
    ensure_source_policy_schema,
    set_source_export_policy,
)
from graph_service.business_app import app

ADMIN_PASSWORD = 'governance-test-password-123'
PRIVATE_DELETION_REASON = 'PRIVATE-DELETION-REASON-MARKER'
PRIVATE_REQUESTER = 'PRIVATE-REQUESTER-MARKER'
PRIVATE_REQUESTER_ID = 'PRIVATE-REQUESTER-ID-MARKER'
PRIVATE_POLICY_REASON = 'PRIVATE-POLICY-REASON-MARKER'
PRIVATE_POLICY_ACTOR = 'PRIVATE-POLICY-ACTOR-MARKER'
PRIVATE_EXPORT_ACTOR = 'PRIVATE-EXPORT-ACTOR-MARKER'
PRIVATE_REVOKER = 'PRIVATE-REVOKER-MARKER'
PRIVATE_REVOCATION_REASON = 'PRIVATE-REVOCATION-REASON-MARKER'
PRIVATE_NESTED_SOURCE_SECRET = 'PRIVATE-NESTED-SOURCE-SECRET-MARKER'
PRIVATE_EXPORT_PROVENANCE_SECRET = 'PRIVATE-EXPORT-PROVENANCE-SECRET-MARKER'


def _save_document(
    store: DocumentStore,
    *,
    document_id: str,
    corpus_id: str,
    group_id: str,
    usage_note: str,
) -> StoredDocument:
    text = f'Private full text for {document_id}.'
    document = StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=f'private-storage/{document_id}.md',
        file_name=f'{document_id}.md',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        title=f'Title for {document_id}',
        source_url=f'https://example.test/{document_id}',
        authorization_note=f'Authorization declaration for {document_id}.',
        usage_note=usage_note,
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


def _publish_template(
    repository: BusinessRepository,
    *,
    name: str,
    source: dict[str, object],
    source_reference: str,
):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name=name,
            source=source,
            source_reference=source_reference,
        )
    )
    repository.submit_template_for_review(
        template.template_id,
        template.version,
        actor='template-submitter',
        actor_id='template-submitter-id',
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='template-reviewer',
        actor_id='template-reviewer-id',
    )
    return repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='template-admin',
    )


def _create_export(
    repository: BusinessRepository,
    *,
    sample_id: str,
    source_document_ids: set[str],
    graph_scopes: set[str],
    corpus_ids: set[str],
    content: bytes,
    scenario_snapshot_versions: set[str] | None = None,
    scenario_snapshot_hashes: list[dict[str, str]] | None = None,
):
    manifest = new_export_manifest(
        actor=PRIVATE_EXPORT_ACTOR,
        format='alpaca',
        schema_version='alpaca.single-turn.v1',
        sample_ids=[sample_id],
        filters={'status': 'approved', 'sample_id': sample_id},
        graph_scopes=graph_scopes,
        corpus_ids=corpus_ids,
        source_document_ids=source_document_ids,
        source_document_versions=[
            {
                'document_id': document_id,
                'file_sha256': hashlib.sha256(document_id.encode()).hexdigest(),
                'title': f'Title for {document_id}',
                'usage_note': 'Manifest version usage declaration.',
                'api_token': PRIVATE_EXPORT_PROVENANCE_SECRET,
                'nested': PRIVATE_EXPORT_PROVENANCE_SECRET,
            }
            for document_id in sorted(source_document_ids)
        ],
        scenario_snapshot_versions=scenario_snapshot_versions or set(),
        scenario_snapshot_hashes=scenario_snapshot_hashes or [],
        template_versions=set(),
        code_version='test-version',
        validation={'passed': True},
        file_name=f'{sample_id}.jsonl',
        media_type='application/x-ndjson',
        content=content,
    )
    DatasetExportRepository(repository).create(manifest, content)
    return manifest


def _items_by_type(body: dict[str, object], resource_type: str) -> list[dict[str, object]]:
    return [item for item in body['items'] if item['resource_type'] == resource_type]


def _ids(body: dict[str, object], resource_type: str) -> list[str]:
    return [item['resource_id'] for item in _items_by_type(body, resource_type)]


def _assert_no_private_fields(value: object) -> None:
    forbidden_keys = {
        'actor',
        'reason',
        'revocation_reason',
        'revoked_by',
        'requested_by',
        'requested_by_user_id',
        'updated_by',
        'storage_key',
        'file_name',
        'pages',
        'chunks',
        'source_blocks',
        'text',
        'review_note',
        'submitted_by_user_id',
        'reviewed_by',
        'api_token',
        'credential',
        'nested',
        'headers',
        'password',
    }
    if isinstance(value, dict):
        assert not forbidden_keys.intersection(value), value.keys()
        for child in value.values():
            _assert_no_private_fields(child)
    elif isinstance(value, list):
        for child in value:
            _assert_no_private_fields(child)


@pytest_asyncio.fixture
async def governance_harness(
    tmp_path, monkeypatch, request
) -> AsyncIterator[SimpleNamespace]:
    initialize_schemas = getattr(request, 'param', True)
    database_path = str(tmp_path / 'governance.db')
    repository = BusinessRepository(database_path)
    if initialize_schemas:
        ensure_source_policy_schema(repository)
        ensure_source_deletion_schema(repository)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    users = BusinessUserStore(database_path, audit_repository=repository)

    document_a = _save_document(
        documents,
        document_id='document-a',
        corpus_id='corpus-a',
        group_id='graph-a',
        usage_note='Initial synthetic usage declaration.',
    )
    document_c = _save_document(
        documents,
        document_id='document-c',
        corpus_id='corpus-a',
        group_id='graph-a',
        usage_note='Restricted synthetic usage declaration.',
    )
    document_b = _save_document(
        documents,
        document_id='document-b',
        corpus_id='corpus-b',
        group_id='graph-b',
        usage_note='Other corpus usage declaration.',
    )

    published_template = _publish_template(
        repository,
        name='Published synthetic scenario',
        source={
            'url': 'https://example.test/scenario-source',
            'license': 'Synthetic scenario licence',
            'usage_note': 'Synthetic scenario usage declaration.',
            'source_reference': 'Embedded scenario source reference.',
            'api_token': PRIVATE_NESTED_SOURCE_SECRET,
            'nested': {
                'password': PRIVATE_NESTED_SOURCE_SECRET,
                'headers': {'Authorization': f'Bearer {PRIVATE_NESTED_SOURCE_SECRET}'},
            },
        },
        source_reference='Scenario source reference A.',
    )
    snapshot_a = repository.create_instance(
        ScenarioInstanceCreate(
            template_id=published_template.template_id,
            template_version=published_template.version,
            graph_scope='graph-a',
        )
    ).snapshot
    snapshot_b = repository.create_instance(
        ScenarioInstanceCreate(
            template_id=published_template.template_id,
            template_version=published_template.version,
            graph_scope='graph-b',
        )
    ).snapshot
    review_template = repository.create_template(
        ScenarioTemplateCreate(
            name='In review synthetic scenario',
            source={'usage_note': 'Review-only usage declaration.'},
            source_reference='Scenario source reference review.',
        )
    )
    repository.submit_template_for_review(
        review_template.template_id,
        review_template.version,
        actor='template-submitter',
        actor_id='template-submitter-id',
    )

    if initialize_schemas:
        set_source_export_policy(
            repository,
            'document-c',
            export_enabled=False,
            reason=PRIVATE_POLICY_REASON,
            actor=PRIVATE_POLICY_ACTOR,
        )

        snapshot_a_hash = current_source_snapshot(
            documents.get('document-a'), document_id='document-a'
        )
        create_document_deletion_request(
            repository,
            document_id='document-a',
            expected_source_snapshot_sha256=snapshot_a_hash,
            reason=PRIVATE_DELETION_REASON,
            requested_by=PRIVATE_REQUESTER,
            requested_by_user_id=PRIVATE_REQUESTER_ID,
        )
        # The pending request is retained as historical intent even after the
        # source changes, so the disclosure must flag the mismatch.
        updated_text = 'Updated synthetic source text for document-a.'
        documents.update(
            document_a.model_copy(
                update={
                    'usage_note': 'Updated synthetic usage declaration.',
                    'pages': [
                        document_a.pages[0].model_copy(update={'text': updated_text})
                    ],
                    'chunks': [
                        document_a.chunks[0].model_copy(
                            update={
                                'text': updated_text,
                                'text_sha256': hashlib.sha256(
                                    updated_text.encode()
                                ).hexdigest(),
                            }
                        )
                    ],
                }
            )
        )
        snapshot_c_hash = current_source_snapshot(
            documents.get('document-c'), document_id='document-c'
        )
        create_document_deletion_request(
            repository,
            document_id='document-c',
            expected_source_snapshot_sha256=snapshot_c_hash,
            reason='Matched synthetic deletion reason.',
            requested_by='matched-requester',
            requested_by_user_id='matched-requester-id',
        )

    active_export = _create_export(
        repository,
        sample_id='sample-active',
        source_document_ids={'document-a'},
        graph_scopes={'graph-a'},
        corpus_ids={'corpus-a'},
        content=b'active export content',
        scenario_snapshot_versions={
            f'{snapshot_a.scenario_id}:{snapshot_a.snapshot_version}'
        },
        scenario_snapshot_hashes=[
            {
                'snapshot': f'{snapshot_a.scenario_id}:{snapshot_a.snapshot_version}',
                'sha256': 'a' * 64,
                'credential': PRIVATE_EXPORT_PROVENANCE_SECRET,
                'nested': PRIVATE_EXPORT_PROVENANCE_SECRET,
            }
        ],
    )
    revoked_export = _create_export(
        repository,
        sample_id='sample-revoked',
        source_document_ids={'document-a'},
        graph_scopes={'graph-a'},
        corpus_ids={'corpus-a'},
        content=b'revoked export content',
    )
    DatasetExportRepository(repository).revoke(
        revoked_export.export_id,
        actor=PRIVATE_REVOKER,
        reason=PRIVATE_REVOCATION_REASON,
    )
    archived_candidate = _create_export(
        repository,
        sample_id='sample-archived',
        source_document_ids={'document-a'},
        graph_scopes={'graph-a'},
        corpus_ids={'corpus-a'},
        content=b'archived export content',
    )
    archived_at = utc_now() - timedelta(hours=1)
    DatasetExportRepository(repository).connection.execute(
        'UPDATE dataset_exports SET payload = ?, archived_at = ?, content = zeroblob(0) '
        'WHERE export_id = ?',
        (
            archived_candidate.model_copy(
                update={
                    'expires_at': utc_now() - timedelta(days=1),
                    'archived_at': archived_at,
                }
            ).model_dump_json(),
            archived_at.isoformat(),
            str(archived_candidate.export_id),
        ),
    )
    DatasetExportRepository(repository).connection.commit()
    expired_export = _create_export(
        repository,
        sample_id='sample-expired',
        source_document_ids={'document-a'},
        graph_scopes={'graph-a'},
        corpus_ids={'corpus-a'},
        content=b'expired export content',
    )
    expired_manifest = DatasetExportRepository(repository).get(expired_export.export_id)
    assert expired_manifest is not None
    expired_stored = expired_manifest[0].model_copy(
        update={'expires_at': utc_now() - timedelta(days=1)}
    )
    DatasetExportRepository(repository).connection.execute(
        'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
        (expired_stored.model_dump_json(), str(expired_export.export_id)),
    )
    DatasetExportRepository(repository).connection.commit()
    export_b = _create_export(
        repository,
        sample_id='sample-other-corpus',
        source_document_ids={'document-b'},
        graph_scopes={'graph-b'},
        corpus_ids={'corpus-b'},
        content=b'other corpus export content',
    )

    def add_user(username: str, roles: list[str], corpus_ids=None, graph_scopes=None):
        users.create_user(
            username=username,
            password=ADMIN_PASSWORD,
            roles=roles,
            corpus_ids=set(corpus_ids) if corpus_ids is not None else None,
            graph_scopes=set(graph_scopes) if graph_scopes is not None else None,
        )
        session = users.create_session(username, ADMIN_PASSWORD)
        assert session is not None
        return {'Authorization': f'Bearer {session[0]}'}

    admin_headers = add_user('governance-admin', ['system_admin'])
    preparer_headers = add_user(
        'governance-preparer',
        ['data_preparer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    reviewer_headers = add_user(
        'governance-reviewer',
        ['reviewer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    read_only_headers = add_user(
        'governance-reader',
        ['read_only'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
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
            transport=ASGITransport(app=app), base_url='http://governance.test'
        ) as client:
            yield SimpleNamespace(
                client=client,
                repository=repository,
                documents=documents,
                document_a=document_a,
                document_b=document_b,
                document_c=document_c,
                published_template=published_template,
                review_template=review_template,
                snapshot_a=snapshot_a,
                snapshot_b=snapshot_b,
                active_export=active_export,
                revoked_export=revoked_export,
                expired_export=expired_export,
                archived_export=archived_candidate,
                export_b=export_b,
                admin_headers=admin_headers,
                preparer_headers=preparer_headers,
                reviewer_headers=reviewer_headers,
                read_only_headers=read_only_headers,
            )
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        users.close()
        documents.close()
        repository.close()


@pytest.mark.asyncio
async def test_governance_status_requires_authentication_and_enforces_scope(
    governance_harness,
):
    harness = governance_harness
    url = '/api/v1/governance/status'

    assert (await harness.client.get(url)).status_code == 401

    response = await harness.client.get(url, headers=harness.preparer_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['total'] == len(body['items'])
    assert body['limit'] == 100
    assert body['offset'] == 0

    assert _ids(body, 'document') == ['document-a', 'document-c']
    assert _ids(body, 'graph_scope') == ['graph-a']
    export_ids = set(_ids(body, 'export'))
    assert {
        str(harness.active_export.export_id),
        str(harness.revoked_export.export_id),
        str(harness.expired_export.export_id),
        str(harness.archived_export.export_id),
    } == export_ids
    assert str(harness.export_b.export_id) not in export_ids

    scenarios = _items_by_type(body, 'scenario')
    assert {
        (item['scenario_kind'], item['resource_id'], item['resource_version'])
        for item in scenarios
    } == {
        ('template', str(harness.published_template.template_id), 1),
        ('snapshot', str(harness.snapshot_a.scenario_id), 1),
    }

    assert (
        await harness.client.get(
            url, headers=harness.preparer_headers, params={'corpus_id': 'corpus-b'}
        )
    ).status_code == 403
    assert (
        await harness.client.get(
            url, headers=harness.preparer_headers, params={'graph_scope': 'graph-b'}
        )
    ).status_code == 403

    admin = await harness.client.get(url, headers=harness.admin_headers)
    assert admin.status_code == 200, admin.text
    admin_body = admin.json()
    assert set(_ids(admin_body, 'document')) == {'document-a', 'document-b', 'document-c'}
    assert set(_ids(admin_body, 'graph_scope')) == {'graph-a', 'graph-b'}
    assert str(harness.export_b.export_id) in _ids(admin_body, 'export')
    admin_scenarios = _items_by_type(admin_body, 'scenario')
    assert any(
        item['scenario_kind'] == 'snapshot'
        and item['resource_id'] == str(harness.snapshot_b.scenario_id)
        for item in admin_scenarios
    )


@pytest.mark.asyncio
async def test_governance_status_filters_scenarios_and_resources_by_role(
    governance_harness,
):
    harness = governance_harness
    url = '/api/v1/governance/status'

    read_only = await harness.client.get(url, headers=harness.read_only_headers)
    assert read_only.status_code == 200, read_only.text
    read_only_body = read_only.json()
    assert _items_by_type(read_only_body, 'scenario') == []
    assert _ids(read_only_body, 'document') == ['document-a', 'document-c']
    assert _ids(read_only_body, 'graph_scope') == ['graph-a']
    assert str(harness.active_export.export_id) in _ids(read_only_body, 'export')

    reviewer = await harness.client.get(url, headers=harness.reviewer_headers)
    assert reviewer.status_code == 200, reviewer.text
    reviewer_scenarios = _items_by_type(reviewer.json(), 'scenario')
    assert {
        (item['scenario_kind'], item['resource_id'], item['lifecycle_status'])
        for item in reviewer_scenarios
    } == {('template', str(harness.review_template.template_id), 'in_review')}

    filtered = await harness.client.get(
        url,
        headers=harness.preparer_headers,
        params={'resource_type': 'scenario'},
    )
    assert filtered.status_code == 200
    filtered_body = filtered.json()
    assert set(item['resource_type'] for item in filtered_body['items']) == {'scenario'}
    assert filtered_body['total'] == 2


@pytest.mark.asyncio
async def test_governance_status_projects_declarations_and_tracked_deletion_state(
    governance_harness,
):
    harness = governance_harness
    response = await harness.client.get(
        '/api/v1/governance/status',
        headers=harness.preparer_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    _assert_no_private_fields(body)

    serialized = response.text
    for marker in (
        PRIVATE_DELETION_REASON,
        PRIVATE_REQUESTER,
        PRIVATE_REQUESTER_ID,
        PRIVATE_POLICY_REASON,
        PRIVATE_POLICY_ACTOR,
        PRIVATE_EXPORT_ACTOR,
        PRIVATE_REVOKER,
        PRIVATE_REVOCATION_REASON,
        PRIVATE_NESTED_SOURCE_SECRET,
        PRIVATE_EXPORT_PROVENANCE_SECRET,
        'private-storage/',
        'Private full text for',
    ):
        assert marker not in serialized, marker

    documents = {item['resource_id']: item for item in _items_by_type(body, 'document')}
    document_a = documents['document-a']
    assert document_a['title'] == 'Title for document-a'
    assert document_a['export_enabled'] is True
    assert document_a['declaration']['source_url'] == 'https://example.test/document-a'
    assert document_a['declaration']['authorization_note'] == (
        'Authorization declaration for document-a.'
    )
    assert document_a['declaration']['usage_note'] == 'Updated synthetic usage declaration.'
    assert document_a['deletion']['status'] == 'pending_review'
    assert document_a['deletion']['downstream_impact'] == 'unassessed'
    assert document_a['deletion']['source_matches_current'] is False
    assert document_a['deletion']['request_id']
    assert document_a['deletion']['requested_at']

    document_c = documents['document-c']
    assert document_c['export_enabled'] is False
    assert document_c['deletion']['status'] == 'pending_review'
    assert document_c['deletion']['source_matches_current'] is True

    scenarios = _items_by_type(body, 'scenario')
    template_item = next(
        item
        for item in scenarios
        if item['resource_id'] == str(harness.published_template.template_id)
    )
    assert template_item['lifecycle_status'] == 'published'
    assert template_item['template_id'] == str(harness.published_template.template_id)
    assert template_item['template_version'] == 1
    assert template_item['declaration']['source_reference'] == 'Scenario source reference A.'
    assert template_item['declaration']['source_url'] == 'https://example.test/scenario-source'
    assert template_item['declaration']['authorization_note'] == 'Synthetic scenario licence'
    assert template_item['declaration']['usage_note'] == 'Synthetic scenario usage declaration.'
    assert template_item['declaration']['source'] == {
        'url': 'https://example.test/scenario-source',
        'license': 'Synthetic scenario licence',
        'usage_note': 'Synthetic scenario usage declaration.',
        'source_reference': 'Embedded scenario source reference.',
    }
    assert template_item['deletion']['status'] == 'not_tracked'

    snapshot_item = next(
        item
        for item in scenarios
        if item['resource_id'] == str(harness.snapshot_a.scenario_id)
    )
    assert snapshot_item['scenario_kind'] == 'snapshot'
    assert snapshot_item['template_id'] == str(harness.published_template.template_id)
    assert snapshot_item['template_version'] == 1
    assert snapshot_item['graph_scopes'] == ['graph-a']
    assert snapshot_item['declaration']['usage_note'] == 'Synthetic scenario usage declaration.'
    assert snapshot_item['declaration']['source'] == {
        'url': 'https://example.test/scenario-source',
        'license': 'Synthetic scenario licence',
        'usage_note': 'Synthetic scenario usage declaration.',
        'source_reference': 'Embedded scenario source reference.',
    }
    assert snapshot_item['deletion']['status'] == 'not_tracked'

    graph_scope = _items_by_type(body, 'graph_scope')[0]
    assert graph_scope['resource_id'] == 'graph-a'
    assert graph_scope['corpus_ids'] == ['corpus-a']
    assert graph_scope['declaration']['source_document_ids'] == ['document-a', 'document-c']
    assert {
        document['document_id'] for document in graph_scope['declaration']['source_documents']
    } == {'document-a', 'document-c'}
    assert graph_scope['deletion']['status'] == 'not_tracked'
    assert graph_scope['deletion']['downstream_impact'] == 'unassessed'

    exports = {item['resource_id']: item for item in _items_by_type(body, 'export')}
    active = exports[str(harness.active_export.export_id)]
    assert active['corpus_ids'] == ['corpus-a']
    assert active['graph_scopes'] == ['graph-a']
    assert active['declaration']['source_document_ids'] == ['document-a']
    assert active['declaration']['source_document_versions'] == [
        {
            'document_id': 'document-a',
            'file_sha256': hashlib.sha256(b'document-a').hexdigest(),
            'title': 'Title for document-a',
            'usage_note': 'Manifest version usage declaration.',
        }
    ]
    assert active['declaration']['scenario_snapshot_versions'] == [
        f'{harness.snapshot_a.scenario_id}:1'
    ]
    assert active['declaration']['scenario_snapshot_hashes'] == [
        {
            'snapshot': f'{harness.snapshot_a.scenario_id}:1',
            'sha256': 'a' * 64,
        }
    ]
    assert active['declaration']['source_documents'] == [
        {
            'document_id': 'document-a',
            'title': 'Title for document-a',
            'source_url': 'https://example.test/document-a',
            'authorization_note': 'Authorization declaration for document-a.',
            'usage_note': 'Updated synthetic usage declaration.',
        }
    ]
    assert active['deletion']['status'] == 'active'
    assert active['deletion']['payload_available'] is True
    assert active['deletion']['expires_at']
    assert active['deletion']['revoked_at'] is None
    assert active['deletion']['archived_at'] is None

    revoked = exports[str(harness.revoked_export.export_id)]
    assert revoked['deletion']['status'] == 'revoked'
    assert revoked['deletion']['revoked_at']
    assert revoked['deletion']['payload_available'] is False

    expired = exports[str(harness.expired_export.export_id)]
    assert expired['deletion']['status'] == 'expired'
    assert expired['deletion']['payload_available'] is False
    assert expired['deletion']['expires_at']

    archived = exports[str(harness.archived_export.export_id)]
    assert archived['deletion']['status'] == 'expired'
    assert archived['deletion']['archived_at']
    assert archived['deletion']['payload_available'] is False


@pytest.mark.asyncio
async def test_governance_status_narrows_by_scope_and_paginates_deterministically(
    governance_harness,
):
    harness = governance_harness
    url = '/api/v1/governance/status'

    narrowed = await harness.client.get(
        url,
        headers=harness.admin_headers,
        params={
            'resource_type': 'document',
            'corpus_id': 'corpus-b',
            'graph_scope': 'graph-b',
        },
    )
    assert narrowed.status_code == 200, narrowed.text
    narrowed_body = narrowed.json()
    assert _ids(narrowed_body, 'document') == ['document-b']
    assert all(item['resource_type'] == 'document' for item in narrowed_body['items'])

    first = await harness.client.get(
        url,
        headers=harness.preparer_headers,
        params={'resource_type': 'document', 'limit': 1, 'offset': 0},
    )
    second = await harness.client.get(
        url,
        headers=harness.preparer_headers,
        params={'resource_type': 'document', 'limit': 1, 'offset': 1},
    )
    assert first.status_code == second.status_code == 200
    assert first.json()['total'] == second.json()['total'] == 2
    assert first.json()['limit'] == 1 and first.json()['offset'] == 0
    assert second.json()['limit'] == 1 and second.json()['offset'] == 1
    assert _ids(first.json(), 'document') == ['document-a']
    assert _ids(second.json(), 'document') == ['document-c']

    assert (
        await harness.client.get(
            url, headers=harness.preparer_headers, params={'limit': 0}
        )
    ).status_code == 422
    assert (
        await harness.client.get(
            url, headers=harness.preparer_headers, params={'resource_type': 'unknown'}
        )
    ).status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize('governance_harness', [False], indirect=True)
async def test_legacy_database_governance_status_is_read_only(governance_harness):
    harness = governance_harness
    connection = harness.repository._connection
    for table in (SOURCE_EXPORT_POLICY_TABLE, DOCUMENT_DELETION_REQUEST_TABLE):
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is None
        )

    response = await harness.client.get(
        '/api/v1/governance/status',
        headers=harness.admin_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    document = next(
        item for item in _items_by_type(body, 'document') if item['resource_id'] == 'document-a'
    )
    assert document['deletion']['status'] == 'none'
    assert document['export_enabled'] is True
    for table in (SOURCE_EXPORT_POLICY_TABLE, DOCUMENT_DELETION_REQUEST_TABLE):
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is None
        )
