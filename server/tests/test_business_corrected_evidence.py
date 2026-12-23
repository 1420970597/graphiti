from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus
from business_core.documents import EvidenceRef
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from test_business_generation_api import (
    CHUNK_TEXT,
    EDGE_NAME,
    EPISODE_ID,
    SOURCE_NODE_UUID,
    TARGET_NODE_UUID,
    FakeDocumentStore,
    FakeGraphiti,
    FakeSettings,
    _evidence_sha256,
    _unexpected_llm_call,
    approved_sample,
    create_snapshot_and_task,
    generation_request,
    save_supported_reviews_for_sample,
)

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.exports import DatasetExportRepository
from graph_service.business.generation import (
    DatasetSampleRepository,
    ExportRequest,
    GenerationRequest,
    GenerationService,
)
from graph_service.business.generation_router import (
    export_dataset,
    get_dataset_sample_repository,
    preview_dataset_export,
    router,
)
from graph_service.business.graph_corrections import (
    CorrectionConflict,
    effective_endpoints,
    get_corrections,
    save_correction,
)
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.models import TaskStatus
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.source_policy import (
    ensure_source_policy_schema,
    set_source_export_policy,
)
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

GRAPH_SCOPE = 'books-graph'
EDGE_UUID = 'edge-1'
FACT = '实体甲与实体乙存在关系。'
CORRECTED_SOURCE = 'entity-gamma'
SECOND_CORRECTED_SOURCE = 'entity-delta'
RESTRICTED_SOURCE = 'entity-restricted-source'
DEPENDENCY_DOCUMENT_ID = 'restricted-book'
DEPENDENCY_CORPUS_ID = 'restricted-books'
CORRECTION_DOCUMENT_IDS_KEY = 'correction_document_ids'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _episode_reference(document_store: Any | None = None) -> EvidenceRef:
    store = document_store or FakeDocumentStore()
    reference = verified_episode_reference(
        FakeGraphiti._episode(EPISODE_ID, 'book-1', CHUNK_TEXT),
        document_store=store,
        graph_scope=GRAPH_SCOPE,
        allowed_corpus_ids={'books'},
    )
    assert reference is not None
    return reference


def _raw_evidence_sha256(document_store: Any | None = None) -> str:
    return relation_evidence_hash(
        FACT,
        [_episode_reference(document_store)],
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        edge_name=EDGE_NAME,
        source_node_uuid=SOURCE_NODE_UUID,
        target_node_uuid=TARGET_NODE_UUID,
    )


def _save_review(
    repository: BusinessRepository,
    *,
    source_node_uuid: str = SOURCE_NODE_UUID,
    target_node_uuid: str = TARGET_NODE_UUID,
    status: str = 'supported',
    reviewer: str = 'test-reviewer',
) -> None:
    repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        status=status,
        reviewer=reviewer,
        note='Reviewed against the current effective relation endpoints.',
        evidence_sha256=relation_evidence_hash(
            FACT,
            [_episode_reference()],
            graph_scope=GRAPH_SCOPE,
            edge_uuid=EDGE_UUID,
            edge_name=EDGE_NAME,
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
        ),
    )


def _save_source_correction(
    repository: BusinessRepository,
    *,
    expected_revision: int = 0,
    target_uuid: str = CORRECTED_SOURCE,
    raw_evidence_sha256: str | None = None,
    merge_document_ids: tuple[str, ...] = (),
):
    extra_kwargs: dict[str, Any] = {}
    if merge_document_ids:
        extra_kwargs['merge_document_ids'] = merge_document_ids
    return save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=expected_revision,
        raw_evidence_sha256=raw_evidence_sha256 or _raw_evidence_sha256(),
        source_node_uuid=SOURCE_NODE_UUID,
        target_node_uuid=TARGET_NODE_UUID,
        action='merge',
        endpoint='source',
        target_uuid=target_uuid,
        actor='test-reviewer',
        reason='Correct the relation source endpoint.',
        **extra_kwargs,
    )


def _sample_with_endpoints(
    sample: DatasetSample,
    *,
    source_node_uuid: str,
    target_node_uuid: str = TARGET_NODE_UUID,
    correction_document_ids: tuple[str, ...] | None = None,
) -> DatasetSample:
    source_locators = _episode_reference().source_locators
    evidence: list[EvidenceRef] = []
    for reference in sample.evidence:
        if reference.kind == 'graph_edge':
            evidence.append(
                reference.model_copy(
                    update={
                        'source_node_uuid': source_node_uuid,
                        'target_node_uuid': target_node_uuid,
                        'source_locators': source_locators,
                    }
                )
            )
        elif reference.kind == 'episode':
            evidence.append(reference.model_copy(update={'source_locators': source_locators}))
        else:
            evidence.append(reference)
    metadata = dict(sample.metadata)
    if correction_document_ids is not None:
        if correction_document_ids:
            metadata[CORRECTION_DOCUMENT_IDS_KEY] = list(correction_document_ids)
        else:
            metadata.pop(CORRECTION_DOCUMENT_IDS_KEY, None)
    return sample.model_copy(
        update={
            'evidence': evidence,
            'metadata': metadata,
            'provenance': sample.provenance.model_copy(
                update={'graph_version': f'evidence-sha256:{_evidence_sha256(evidence)}'}
            ),
        }
    )


def _document_store_with_dependency(
    *,
    document_id: str = DEPENDENCY_DOCUMENT_ID,
    corpus_id: str = DEPENDENCY_CORPUS_ID,
    group_id: str = GRAPH_SCOPE,
    include: bool = True,
) -> tuple[Any, SimpleNamespace]:
    store = FakeDocumentStore()
    original_get = store.get
    book = original_get('book-1')
    assert book is not None
    dependency = SimpleNamespace(
        **(
            vars(book)
            | {
                'document_id': document_id,
                'group_id': group_id,
                'corpus_id': corpus_id,
                'title': 'Restricted dependency book',
                'file_name': 'restricted-dependency.pdf',
                'file_sha256': 'e' * 64,
                'chunks': [],
            }
        )
    )

    target_document_id = document_id

    def get(document_id: str) -> Any | None:
        if document_id == target_document_id:
            return dependency if include else None
        return original_get(document_id)

    store.get = get
    return store, dependency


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


@pytest.fixture
def api_app(business_state):
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_business_principal] = lambda: business_state.principal
    api.dependency_overrides[get_business_repository] = lambda: business_state.repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: business_state.samples
    api.dependency_overrides[get_document_store] = lambda: business_state.documents
    api.dependency_overrides[get_graphiti] = lambda: business_state.graphiti
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    return api


@pytest_asyncio.fixture
async def client(api_app):
    async with AsyncClient(transport=ASGITransport(app=api_app), base_url='http://test') as value:
        yield value


def _generation_service(
    state: SimpleNamespace,
    *,
    document_store: Any | None = None,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: Any | None = None,
) -> GenerationService:
    return GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=state.graphiti,
        document_store=document_store or state.documents,
        allowed_corpus_ids={'books'} if allowed_corpus_ids is None else allowed_corpus_ids,
        llm_call=llm_call or _unexpected_llm_call,
        model_id='test-model',
    )


def _export_request(state: SimpleNamespace, **updates: Any) -> ExportRequest:
    return ExportRequest(
        format='alpaca',
        task_id=str(state.task.task_id),
        **updates,
    )


@pytest.mark.asyncio
async def test_corrected_endpoint_requires_fresh_review_and_keeps_original_relation_identity(
    business_state,
):
    state = business_state
    _save_review(state.repository)
    correction = _save_source_correction(state.repository)
    service = _generation_service(state)

    blocked = await service._retrieve(GRAPH_SCOPE, 'corrected relation', limit=10)

    assert correction.revision == 1
    assert correction.source_node_uuid == CORRECTED_SOURCE
    assert blocked == []

    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
    evidence = await service._retrieve(GRAPH_SCOPE, 'corrected relation', limit=10)
    relations = [reference for reference in evidence if reference.kind == 'graph_edge']
    episodes = [reference for reference in evidence if reference.kind == 'episode']

    assert len(relations) == 1
    assert relations[0].source_id == EDGE_UUID
    assert relations[0].excerpt == FACT
    assert relations[0].relation_name == EDGE_NAME
    assert relations[0].episode_source_ids == (EPISODE_ID,)
    assert relations[0].document_id == 'book-1'
    assert relations[0].source_node_uuid == CORRECTED_SOURCE
    assert relations[0].target_node_uuid == TARGET_NODE_UUID
    assert [(episode.source_id, episode.document_id) for episode in episodes] == [
        (EPISODE_ID, 'book-1')
    ]
    assert get_corrections(state.repository, GRAPH_SCOPE, [EDGE_UUID])[EDGE_UUID] == correction


@pytest.mark.asyncio
async def test_generation_skips_conflicting_correction_and_its_associated_sources(business_state):
    state = business_state
    _save_review(state.repository)
    drifted = _save_source_correction(
        state.repository,
        raw_evidence_sha256='0' * 64,
    )
    service = _generation_service(state)

    with pytest.raises(CorrectionConflict):
        effective_endpoints(
            drifted,
            raw_evidence_sha256=_raw_evidence_sha256(),
            source_node_uuid=SOURCE_NODE_UUID,
            target_node_uuid=TARGET_NODE_UUID,
        )
    evidence = await service._retrieve(GRAPH_SCOPE, 'drifted relation', limit=10)

    assert evidence == []


@pytest.mark.asyncio
async def test_generation_coverage_inventory_respects_correction_review_gate(business_state):
    state = business_state
    _save_review(state.repository)
    _save_source_correction(state.repository)
    service = _generation_service(state)

    result = await service.generate(
        str(state.task.task_id),
        generation_request(state.snapshot),
    )

    assert result.status is TaskStatus.FAILED
    assert result.stop_reason == 'no_verified_graph_evidence'
    assert result.candidate_coverage_units == []
    assert result.relation_type_coverage == []
    assert result.source_coverage == []


@pytest.mark.asyncio
async def test_sample_read_review_score_preview_and_export_reject_stale_endpoint_samples(
    client, business_state
):
    state = business_state
    stale = approved_sample(str(state.task.task_id), snapshot=state.snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(state.repository, stale)
    state.samples.create_many([stale])
    _save_source_correction(state.repository)
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    fetched = await client.get(f'/api/v1/samples/{stale.sample_id}')
    listed = await client.get('/api/v1/samples')
    scored = await client.post(
        f'/api/v1/samples/{stale.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )
    reviewed = await client.patch(
        f'/api/v1/samples/{stale.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert fetched.status_code == 403
    assert fetched.json()['detail'] == 'sample graph edge verification failed'
    assert listed.json() == []
    assert scored.status_code == 403
    assert reviewed.status_code == 403

    state.samples.update_review(stale.model_copy(update={'status': DatasetStatus.APPROVED}))
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    rejected = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert preview.status_code == 200
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert any(
        'current supporting review' in error
        for error in preview.json()['sample_issues'][0]['errors']
    )
    assert rejected.status_code == 422
    assert 'current supporting review' in rejected.json()['detail']

    current = _sample_with_endpoints(
        approved_sample(str(state.task.task_id), snapshot=state.snapshot),
        source_node_uuid=CORRECTED_SOURCE,
    )
    save_supported_reviews_for_sample(state.repository, current)
    state.samples.create_many([current])

    fetched_current = await client.get(f'/api/v1/samples/{current.sample_id}')
    current_preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': str(state.task.task_id),
            'sample_ids': [current.sample_id],
        },
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={
            'format': 'alpaca',
            'task_id': str(state.task.task_id),
            'sample_ids': [current.sample_id],
        },
    )

    assert fetched_current.status_code == 200
    assert current_preview.json()['eligible_sample_count'] == 1
    assert current_preview.json()['invalid_sample_count'] == 0
    assert exported.status_code == 200
    record = json.loads(bytes(exported.content))
    relation = next(
        item for item in record['metadata']['evidence_refs'] if item['kind'] == 'graph_edge'
    )
    assert relation['source_id'] == EDGE_UUID
    assert relation['source_node_uuid'] == CORRECTED_SOURCE
    assert relation['target_node_uuid'] == TARGET_NODE_UUID


@pytest.mark.asyncio
async def test_drifted_correction_raw_summary_is_rejected_by_read_preview_and_export(
    client, business_state
):
    state = business_state
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    _save_source_correction(state.repository, raw_evidence_sha256='1' * 64)

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert fetched.status_code == 403
    assert preview.status_code == 200
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert any(
        'current supporting review' in error
        for error in preview.json()['sample_issues'][0]['errors']
    )
    assert exported.status_code == 422
    assert state.exports.list() == []


@pytest.mark.asyncio
async def test_export_before_persist_rechecks_switched_revision_under_sqlite_lock(
    business_state, monkeypatch
):
    state = business_state
    _save_source_correction(state.repository)
    sample = _sample_with_endpoints(
        approved_sample(str(state.task.task_id), snapshot=state.snapshot),
        source_node_uuid=CORRECTED_SOURCE,
    )
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    raw = _raw_evidence_sha256()
    original_create = state.exports.create
    observed: list[bool] = []

    def create_with_switched_revision(manifest, content, *, before_persist=None):
        _save_source_correction(
            state.repository,
            expected_revision=1,
            target_uuid=SECOND_CORRECTED_SOURCE,
            raw_evidence_sha256=raw,
        )

        def wrapped_before_persist():
            assert before_persist is not None
            observed.append(state.repository._connection.in_transaction)
            return before_persist()

        return original_create(manifest, content, before_persist=wrapped_before_persist)

    monkeypatch.setattr(state.exports, 'create', create_with_switched_revision)

    with pytest.raises(HTTPException) as error:
        await export_dataset(
            _export_request(state),
            state.samples,
            state.repository,
            state.documents,
            state.exports,
            state.principal,
            state.graphiti,
        )

    assert error.value.status_code == 409
    assert 'current supporting review' in error.value.detail
    assert observed == [True]
    assert state.exports.list() == []
    assert state.repository._connection.in_transaction is False
    stored = state.samples.get(sample.sample_id)
    assert stored is not None
    relation = next(ref for ref in stored.evidence if ref.kind == 'graph_edge')
    assert relation.source_node_uuid == CORRECTED_SOURCE


@pytest.mark.asyncio
async def test_unrevised_generation_and_export_regression(client, business_state):
    state = business_state
    service = _generation_service(state)

    unreviewed = await service._retrieve(GRAPH_SCOPE, 'unrevised relation', limit=10)
    assert unreviewed == []

    _save_review(state.repository)
    evidence = await service._retrieve(GRAPH_SCOPE, 'unrevised relation', limit=10)
    relations = [reference for reference in evidence if reference.kind == 'graph_edge']
    assert len(relations) == 1
    assert relations[0].source_node_uuid == SOURCE_NODE_UUID
    assert relations[0].target_node_uuid == TARGET_NODE_UUID
    assert get_corrections(state.repository, GRAPH_SCOPE, [EDGE_UUID]) == {}

    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])

    preview = await preview_dataset_export(
        _export_request(state),
        state.samples,
        state.repository,
        state.documents,
        state.principal,
        state.graphiti,
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert preview.eligible_sample_count == 1
    assert preview.invalid_sample_count == 0
    assert exported.status_code == 200


def _persist_corrected_dependency_sample(
    state: SimpleNamespace,
    *,
    source_node_uuid: str = RESTRICTED_SOURCE,
    pin_dependencies: bool = True,
) -> DatasetSample:
    _save_source_correction(
        state.repository,
        target_uuid=source_node_uuid,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    sample = _sample_with_endpoints(
        approved_sample(str(state.task.task_id), snapshot=state.snapshot),
        source_node_uuid=source_node_uuid,
        correction_document_ids=(DEPENDENCY_DOCUMENT_ID,) if pin_dependencies else None,
    )
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    return sample


def _principal_for_corpora(*, subject: str, corpus_ids: set[str], all_scopes: bool = False):
    roles = {BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER}
    if all_scopes:
        roles.add(BusinessRole.DATA_ADMIN)
    return BusinessPrincipal(
        subject=subject,
        roles=roles,
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=corpus_ids,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('dependency_case', ['missing', 'cross_graph', 'restricted'])
async def test_generation_rejects_corrected_relation_and_associated_sources_without_valid_dependency(
    business_state, dependency_case
):
    state = business_state
    store_kwargs = {
        'missing': {'include': False},
        'cross_graph': {'group_id': 'other-graph', 'corpus_id': 'books'},
        'restricted': {
            'group_id': GRAPH_SCOPE,
            'corpus_id': DEPENDENCY_CORPUS_ID,
        },
    }[dependency_case]
    documents, _ = _document_store_with_dependency(**store_kwargs)
    _save_source_correction(
        state.repository,
        target_uuid=RESTRICTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=RESTRICTED_SOURCE)
    service = _generation_service(state, document_store=documents)

    evidence = await service._retrieve(GRAPH_SCOPE, 'restricted dependency relation', limit=10)

    assert evidence == []


@pytest.mark.asyncio
async def test_generation_accepts_authorized_dependency_and_pins_metadata_without_fabricating_evidence(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=RESTRICTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=RESTRICTED_SOURCE)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(_prompt: str) -> str:
        return next(outputs)

    service = _generation_service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )
    result = await service.generate(
        str(state.task.task_id),
        GenerationRequest(
            scenario_id=state.snapshot.scenario_id,
            scenario_snapshot_version=state.snapshot.snapshot_version,
            question_count=1,
            coverage_goals=['关系识别'],
            think_template_version='think-v1',
            think_template='按步骤整理证据依据。',
            answer_template_version='answer-v1',
            answer_template='按训练公文结构生成答案。',
            instruction='仅使用给定图谱与场景信息。',
        ),
    )
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.metadata[CORRECTION_DOCUMENT_IDS_KEY] == [DEPENDENCY_DOCUMENT_ID]
    graph_evidence = [ref for ref in sample.evidence if ref.kind != 'scenario_field']
    relation = next(ref for ref in graph_evidence if ref.kind == 'graph_edge')
    assert relation.source_node_uuid == RESTRICTED_SOURCE
    assert relation.document_id == 'book-1'
    assert all(ref.document_id != DEPENDENCY_DOCUMENT_ID for ref in graph_evidence)
    assert [ref.source_id for ref in graph_evidence if ref.kind == 'episode'] == [EPISODE_ID]


@pytest.mark.asyncio
async def test_corrected_dependency_sample_scope_export_manifest_and_archive_permissions(
    client, business_state
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    state.documents = documents
    sample = _persist_corrected_dependency_sample(state)
    state.principal = _principal_for_corpora(subject='corpus-a-reviewer', corpus_ids={'books'})

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    scored = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.REJECTED.value, 'reason': 'scope check'},
    )
    restricted_preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    restricted_export = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert fetched.status_code == 403
    assert listed.json() == []
    assert scored.status_code == 403
    assert reviewed.status_code == 403
    assert restricted_preview.status_code == 200
    restricted_payload = restricted_preview.json()
    assert restricted_payload['matching_approved_sample_count'] == 0
    assert restricted_payload['eligible_sample_count'] == 0
    assert restricted_payload['sample_issues'] == []
    for forbidden in (sample.sample_id, DEPENDENCY_DOCUMENT_ID, RESTRICTED_SOURCE):
        assert forbidden not in restricted_preview.text
    assert restricted_export.status_code == 422
    assert state.exports.list() == []

    state.principal = _principal_for_corpora(
        subject='all-corpora-reviewer',
        corpus_ids={'books', DEPENDENCY_CORPUS_ID},
    )
    allowed_fetch = await client.get(f'/api/v1/samples/{sample.sample_id}')
    allowed_list = await client.get('/api/v1/samples')
    allowed_preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert allowed_fetch.status_code == 200
    assert [item['sample_id'] for item in allowed_list.json()] == [sample.sample_id]
    assert allowed_preview.status_code == 200
    assert allowed_preview.json()['matching_approved_sample_count'] == 1
    assert allowed_preview.json()['eligible_sample_count'] == 1
    assert allowed_preview.json()['invalid_sample_count'] == 0
    assert exported.status_code == 200, exported.text
    export_id = exported.headers['x-dataset-export-id']
    record = json.loads(bytes(exported.content))
    evidence_refs = record['metadata']['evidence_refs']
    assert {
        item['document_id'] for item in evidence_refs if item.get('document_id') is not None
    } == {'book-1'}
    assert DEPENDENCY_DOCUMENT_ID not in {item.get('document_id') for item in evidence_refs}
    manifest = state.exports.list()[0]
    assert manifest.source_document_ids == sorted(['book-1', DEPENDENCY_DOCUMENT_ID])
    assert manifest.corpus_ids == sorted(['books', DEPENDENCY_CORPUS_ID])
    assert any(
        item['document_id'] == DEPENDENCY_DOCUMENT_ID
        and item['corpus_id'] == DEPENDENCY_CORPUS_ID
        and item['graph_scope'] == GRAPH_SCOPE
        for item in manifest.source_document_versions
    )
    assert export_id in {str(item.export_id) for item in state.exports.list()}

    state.principal = _principal_for_corpora(
        subject='corpus-a-archive-reader', corpus_ids={'books'}
    )
    archive_list = await client.get('/api/v1/datasets/exports')
    archive_download = await client.get(f'/api/v1/datasets/exports/{export_id}/download')

    assert archive_list.json() == []
    assert archive_download.status_code == 404


@pytest.mark.asyncio
async def test_disabled_dependency_document_rejects_export_and_revokes_archive(
    client, business_state
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    state.documents = documents
    _persist_corrected_dependency_sample(state)
    state.principal = _principal_for_corpora(
        subject='dependency-policy-admin',
        corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        all_scopes=True,
    )
    created = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    assert created.status_code == 200, created.text
    export_id = created.headers['x-dataset-export-id']

    ensure_source_policy_schema(state.repository)
    set_source_export_policy(
        state.repository,
        DEPENDENCY_DOCUMENT_ID,
        export_enabled=False,
        reason='Rights holder export hold',
        actor='policy-admin',
    )
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    rejected = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert preview.status_code == 200
    assert preview.json()['matching_approved_sample_count'] == 1
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert any(
        DEPENDENCY_DOCUMENT_ID in error and 'disabled export source documents' in error
        for error in preview.json()['sample_issues'][0]['errors']
    )
    assert rejected.status_code == 422
    assert 'disabled export source documents' in rejected.json()['detail']
    assert DEPENDENCY_DOCUMENT_ID in rejected.json()['detail']
    download = await client.get(f'/api/v1/datasets/exports/{export_id}/download')
    manifests = state.exports.list()
    assert len(manifests) == 1
    assert manifests[0].revoked_at is not None
    assert download.status_code == 409


@pytest.mark.asyncio
async def test_removed_dependency_pin_is_rejected_by_read_preview_and_export(
    client, business_state
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    state.documents = documents
    sample = _persist_corrected_dependency_sample(state)
    tampered = sample.model_copy(
        update={
            'metadata': {
                key: value
                for key, value in sample.metadata.items()
                if key != CORRECTION_DOCUMENT_IDS_KEY
            }
        }
    )
    state.samples.update_review(tampered)
    state.principal = _principal_for_corpora(
        subject='all-corpora-tamper-reviewer',
        corpus_ids={'books', DEPENDENCY_CORPUS_ID},
    )

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert fetched.status_code == 403
    assert listed.json() == []
    assert preview.status_code == 200
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert any(
        'correction dependencies' in error for error in preview.json()['sample_issues'][0]['errors']
    )
    assert exported.status_code == 422
    assert state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['missing_status', 'processing_status', 'corrupt_pin'])
async def test_dependency_status_and_corrupt_pin_field_are_rejected(client, business_state, fault):
    state = business_state
    documents, dependency = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    state.documents = documents
    if fault in {'missing_status', 'processing_status'}:
        if fault == 'missing_status':
            del dependency.ingest_status
        else:
            dependency.ingest_status = 'processing'

    sample = _persist_corrected_dependency_sample(state)
    if fault in {'missing_status', 'processing_status'}:
        service = _generation_service(
            state,
            document_store=documents,
            allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        )
        assert await service._retrieve(GRAPH_SCOPE, 'incomplete dependency', limit=10) == []
    elif fault == 'corrupt_pin':
        tampered = sample.model_copy(
            update={
                'metadata': {
                    **sample.metadata,
                    CORRECTION_DOCUMENT_IDS_KEY: [DEPENDENCY_DOCUMENT_ID, 123],
                }
            }
        )
        state.samples.update_review(tampered)
    state.principal = _principal_for_corpora(
        subject='dependency-fault-reviewer',
        corpus_ids={'books', DEPENDENCY_CORPUS_ID},
    )

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert fetched.status_code == 403
    assert listed.json() == []
    assert preview.status_code == 200
    assert preview.json()['eligible_sample_count'] == 0
    if fault == 'corrupt_pin':
        assert preview.json()['matching_approved_sample_count'] == 0
        assert preview.json()['sample_issues'] == []
    else:
        assert preview.json()['matching_approved_sample_count'] == 1
        assert preview.json()['invalid_sample_count'] == 1
    assert exported.status_code == 422
    assert state.exports.list() == []


@pytest.mark.asyncio
async def test_restore_clears_dependency_and_allows_legacy_unpinned_sample_again(
    client, business_state
):
    state = business_state
    sample = _sample_with_endpoints(
        approved_sample(str(state.task.task_id), snapshot=state.snapshot),
        source_node_uuid=SOURCE_NODE_UUID,
    )
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    _save_source_correction(
        state.repository,
        target_uuid=RESTRICTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    state.principal = _principal_for_corpora(subject='legacy-reviewer', corpus_ids={'books'})

    blocked = await client.get(f'/api/v1/samples/{sample.sample_id}')
    restored = save_correction(
        state.repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=1,
        raw_evidence_sha256=_raw_evidence_sha256(),
        source_node_uuid=SOURCE_NODE_UUID,
        target_node_uuid=TARGET_NODE_UUID,
        action='restore',
        endpoint='source',
        target_uuid=None,
        actor='test-reviewer',
        reason='Restore original relation source endpoint.',
    )
    _save_review(state.repository)
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(state.task.task_id)},
    )

    assert blocked.status_code == 403
    assert restored.source_document_ids == ()
    assert restored.target_document_ids == ()
    assert fetched.status_code == 200
    assert preview.status_code == 200
    assert preview.json()['eligible_sample_count'] == 1
    assert preview.json()['invalid_sample_count'] == 0
