from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from test_business_generation_api import (
    EDGE_NAME,
    EPISODE_ID,
    FakeDocumentStore,
    FakeGraphiti,
    _unexpected_llm_call,
    approved_sample,
    create_snapshot_and_task,
    save_supported_reviews_for_sample,
)
from test_business_graph_ingestion_recovery import (
    FaultInjectionGraphiti,
    _chunk,
    _document,
    _GROUP_ID,
)

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.exports import DatasetExportRepository
from graph_service.business.generation import (
    DatasetSampleRepository,
    ExportRequest,
    GenerationService,
)
from graph_service.business.generation_router import preview_dataset_export
from graph_service.business.graph_fact_retirements import (
    get_fact_retirement_history,
    get_fact_retirements,
    is_fact_retired,
    save_fact_retirement,
)
from graph_service.business.graph_ingestion import ingest_document_chunk
from graph_service.business.graph_router import router as graph_router
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository

GRAPH_SCOPE = 'books-graph'
EDGE_UUID = 'edge-1'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _retire(repository: BusinessRepository, fact_kind: str, fact_uuid: str, **overrides):
    values: dict[str, Any] = {
        'graph_scope': GRAPH_SCOPE,
        'fact_kind': fact_kind,
        'fact_uuid': fact_uuid,
        'expected_revision': 0,
        'action': 'retire',
        'actor': 'graph-admin',
        'reason': 'retire reviewed graph fact',
    }
    values.update(overrides)
    return save_fact_retirement(repository, **values)


@pytest.fixture
def business_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    state = SimpleNamespace(
        repository=repository,
        samples=DatasetSampleRepository(repository),
        exports=DatasetExportRepository(repository),
        snapshot=snapshot,
        task=task,
        principal=BusinessPrincipal(
            subject='reviewer-1',
            roles={
                BusinessRole.REVIEWER,
                BusinessRole.DATA_PREPARER,
                BusinessRole.DATA_ADMIN,
            },
            graph_scopes={GRAPH_SCOPE},
            corpus_ids={'books'},
        ),
        documents=FakeDocumentStore(),
        graphiti=FakeGraphiti(),
    )
    try:
        yield state
    finally:
        repository.close()


def _service(state: SimpleNamespace) -> GenerationService:
    return GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=state.graphiti,
        document_store=state.documents,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )


@pytest.mark.asyncio
async def test_retired_episode_allows_explicit_replacement_replay_and_retires_old_relations(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        graphiti = FaultInjectionGraphiti()
        first = await ingest_document_chunk(
            graphiti, _document(), _chunk(), business_repository=repository
        )
        assert first is not None
        episode_uuid = first[0]
        assert graphiti.add_episode_attempts == 1
        assert graphiti.relations['relation-1'].episodes == [episode_uuid]
        episode = graphiti.episode_store.episodes[episode_uuid]
        assert episode.entity_edges == ['relation-1']

        changed_text = 'The corrected source has a different relationship.'
        changed = _chunk(
            text=changed_text,
            text_sha256=sha256(changed_text.encode()).hexdigest(),
        )
        with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
            await ingest_document_chunk(
                graphiti, _document(), changed, business_repository=repository
            )
        assert graphiti.add_episode_attempts == 1

        retired = save_fact_retirement(
            repository,
            graph_scope=_GROUP_ID,
            fact_kind='episode',
            fact_uuid=episode_uuid,
            expected_revision=0,
            action='retire',
            actor='graph-admin',
            reason='replace outdated chunk episode',
        )
        replaced = await ingest_document_chunk(
            graphiti, _document(), changed, business_repository=repository
        )
        assert replaced is not None
        assert replaced[0] == episode_uuid
        assert graphiti.add_episode_attempts == 2
        new_episode = graphiti.episode_store.episodes[episode_uuid]
        assert new_episode.content == changed_text
        assert new_episode.entity_edges == ['relation-2']
        assert (new_episode.episode_metadata or {})['business_ingestion_status'] == 'completed'
        assert 'business_ingestion_replacement_pending' not in (
            new_episode.episode_metadata or {}
        )
        assert graphiti.relations['relation-1'].episodes == [episode_uuid]

        records = get_fact_retirements(
            repository,
            _GROUP_ID,
            [
                ('episode', episode_uuid),
                ('relation', 'relation-1'),
                ('relation', 'relation-2'),
            ],
        )
        assert is_fact_retired(records[('episode', episode_uuid)]) is False
        assert is_fact_retired(records[('relation', 'relation-1')]) is True
        assert is_fact_retired(records.get(('relation', 'relation-2'))) is False
        history = get_fact_retirement_history(
            repository, _GROUP_ID, 'episode', episode_uuid
        )
        assert [item.revision for item in history] == [2, 1]
        assert [item.action for item in history] == ['restore', 'retire']
        assert retired.revision == 1

        replay = await ingest_document_chunk(
            graphiti, _document(), changed, business_repository=repository
        )
        assert replay is None
        assert graphiti.add_episode_attempts == 2

        with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
            await ingest_document_chunk(
                graphiti,
                _document(),
                _chunk(
                    text='A third revision.',
                    text_sha256=sha256(b'A third revision.').hexdigest(),
                ),
                business_repository=repository,
            )
        assert graphiti.add_episode_attempts == 2
    finally:
        repository.close()


def _save_live_generation_review(state: SimpleNamespace) -> None:
    from graph_service.business.graph_review import relation_evidence_hash
    from graph_service.business.provenance import verified_episode_reference

    reference = verified_episode_reference(
        state.graphiti.episode_nodes[EPISODE_ID],
        document_store=state.documents,
        graph_scope=GRAPH_SCOPE,
        allowed_corpus_ids={'books'},
    )
    assert reference is not None
    state.repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        status='supported',
        reviewer='test-reviewer',
        note='Live relation evidence is supported.',
        evidence_sha256=relation_evidence_hash(
            '实体甲与实体乙存在关系。',
            [reference],
            graph_scope=GRAPH_SCOPE,
            edge_uuid=EDGE_UUID,
            edge_name=EDGE_NAME,
            source_node_uuid='entity-alpha',
            target_node_uuid='entity-beta',
        ),
    )


@pytest.mark.asyncio
async def test_generation_retrieval_skips_retired_relation_and_episode_facts(
    business_state,
) -> None:
    state = business_state
    _save_live_generation_review(state)
    service = _service(state)

    baseline = await service._retrieve(GRAPH_SCOPE, 'relation evidence', limit=10)
    assert {reference.source_id for reference in baseline if reference.kind != 'scenario_field'} == {
        EDGE_UUID,
        EPISODE_ID,
    }

    _retire(state.repository, 'relation', EDGE_UUID)
    retired_relation = await service._retrieve(GRAPH_SCOPE, 'relation evidence', limit=10)
    assert not any(reference.kind == 'graph_edge' for reference in retired_relation)
    assert {reference.source_id for reference in retired_relation} == {EPISODE_ID}

    _retire(
        state.repository,
        'relation',
        EDGE_UUID,
        expected_revision=1,
        action='restore',
        reason='restore relation for episode test',
    )
    _retire(state.repository, 'episode', EPISODE_ID)
    retired_episode = await service._retrieve(GRAPH_SCOPE, 'relation evidence', limit=10)
    assert retired_episode == []


@pytest.mark.asyncio
async def test_sample_read_preview_and_export_reject_retired_facts(business_state) -> None:
    state = business_state
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])

    request = ExportRequest(format='alpaca', task_id=str(state.task.task_id))
    baseline = await preview_dataset_export(
        request,
        state.samples,
        state.repository,
        state.documents,
        state.principal,
        state.graphiti,
    )
    assert baseline.eligible_sample_count == 1
    assert baseline.invalid_sample_count == 0

    _retire(state.repository, 'relation', EDGE_UUID)
    preview = await preview_dataset_export(
        request,
        state.samples,
        state.repository,
        state.documents,
        state.principal,
        state.graphiti,
    )
    assert preview.matching_approved_sample_count == 1
    assert preview.eligible_sample_count == 0
    assert preview.invalid_sample_count == 1
    assert any(
        'retired or superseded graph relation' in error
        for error in preview.sample_issues[0].errors
    )
    assert state.exports.list() == []

    from graph_service.business.generation_router import export_dataset

    with pytest.raises(HTTPException) as error:
        await export_dataset(
            request,
            state.samples,
            state.repository,
            state.documents,
            state.exports,
            state.principal,
            state.graphiti,
        )
    assert error.value.status_code == 422
    assert 'retired or superseded graph relation' in error.value.detail
    assert state.exports.list() == []

    # Restore the relation but retire the episode: the episode citation is blocked too.
    _retire(
        state.repository,
        'relation',
        EDGE_UUID,
        expected_revision=1,
        action='restore',
        reason='restore relation',
    )
    _retire(state.repository, 'episode', EPISODE_ID)
    preview_episode = await preview_dataset_export(
        request,
        state.samples,
        state.repository,
        state.documents,
        state.principal,
        state.graphiti,
    )
    assert preview_episode.eligible_sample_count == 0
    assert any(
        'retired or superseded graph episode' in error
        for error in preview_episode.sample_issues[0].errors
    )


@pytest.mark.asyncio
async def test_retirement_api_requires_admin_and_enforces_revision_conflict(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'api.db'))
    api = FastAPI()
    api.include_router(graph_router)
    principal = BusinessPrincipal(
        subject='graph-admin',
        roles={BusinessRole.DATA_ADMIN},
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={'books'},
    )
    api.dependency_overrides[get_business_principal] = lambda: principal
    api.dependency_overrides[get_business_repository] = lambda: repository
    try:
        async with AsyncClient(transport=ASGITransport(app=api), base_url='http://test') as client:
            url = f'/api/v1/graph/facts/relation/{EDGE_UUID}/retirement'
            initial = await client.get(url, params={'graph_scope': GRAPH_SCOPE})
            assert initial.status_code == 200, initial.text
            assert initial.json()['revision'] == 0
            assert initial.json()['lifecycle_status'] == 'active'
            assert initial.json()['history'] == []

            body = {
                'expected_revision': 0,
                'action': 'retire',
                'reason': 'retire relation',
            }
            retired = await client.put(
                url, params={'graph_scope': GRAPH_SCOPE}, json=body
            )
            assert retired.status_code == 200, retired.text
            assert retired.json()['revision'] == 1
            assert retired.json()['lifecycle_status'] == 'retired'
            assert retired.json()['history'][0]['version'] == 1

            conflict = await client.put(
                url, params={'graph_scope': GRAPH_SCOPE}, json=body
            )
            assert conflict.status_code == 409

            restored = await client.put(
                url,
                params={'graph_scope': GRAPH_SCOPE},
                json={
                    'expected_revision': 1,
                    'action': 'restore',
                    'reason': 'restore relation',
                },
            )
            assert restored.status_code == 200, restored.text
            assert restored.json()['revision'] == 2
            assert restored.json()['lifecycle_status'] == 'active'

            api.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
                subject='reader',
                roles={BusinessRole.READ_ONLY},
                graph_scopes={GRAPH_SCOPE},
            )
            forbidden = await client.get(url, params={'graph_scope': GRAPH_SCOPE})
            assert forbidden.status_code == 403

    finally:
        repository.close()
