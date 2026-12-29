from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from business_core.documents import EvidenceRef, SourceLocator
from httpx import ASGITransport, AsyncClient

import graph_service.business.chain_rubric_router as chain_rubric_router
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.decision_chains import (
    DecisionChainCreate,
    DecisionChainStatus,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_evidence_fingerprint,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_corrections import save_correction
from graph_service.business.models import (
    GenerationTemplateCreate,
    GenerationTemplateKind,
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

GRAPH_SCOPE = 'graph-chain-rubric'
OTHER_SCOPE = 'graph-other'
CORPUS_ID = 'corpus-chain-rubric'
OTHER_CORPUS = 'corpus-other'


def _locator() -> SourceLocator:
    return SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10)


def _evidence(document_id: str, source_id: str) -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id=source_id,
        document_id=document_id,
        page_start=1,
        page_end=1,
        source_locators=(_locator(),),
    )


def _chain_payload(*, graph_scope: str = GRAPH_SCOPE, title: str = 'Chain', **overrides) -> dict:
    evidence_one = _evidence('doc-1', 'chunk-1')
    evidence_two = _evidence('doc-2', 'chunk-2')
    payload = {
        'graph_scope': graph_scope,
        'title': title,
        'description': 'Decision chain description',
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'Establish facts',
                'description': 'Collect verified facts for the scenario.',
                'evidence': [evidence_one],
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Derive decision',
                'description': 'Derive the recommended action from the facts.',
                'prerequisite_step_ids': ['s1'],
                'evidence': [evidence_two],
            },
        ],
        'step_relations': [
            {
                'source_step_id': 's1',
                'target_step_id': 's2',
                'relation_type': 'prerequisite',
                'required': True,
            }
        ],
        'evidence': [evidence_one, evidence_two],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }
    payload.update(overrides)
    return payload


def _accepted_chain(repository: BusinessRepository, *, title: str = 'Chain', **overrides):
    payload = _chain_payload(title=title, **overrides)
    draft = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(payload),
        actor='tester',
    )
    return create_decision_chain_version(
        repository,
        draft.chain_id,
        DecisionChainCreate.model_validate(
            {
                **payload,
                'status': DecisionChainStatus.ACCEPTED.value,
                'reviewer': 'reviewer-1',
                'reviewed_at': datetime.now(UTC).isoformat(),
                'reviewed_evidence_sha256': decision_chain_evidence_fingerprint(draft),
            }
        ),
        expected_version=draft.version,
        actor='reviewer-1',
    )


def _set_principal(
    roles: set[BusinessRole],
    *,
    subject: str = 'preparer-1',
    graph_scopes: set[str] | None = None,
    corpus_ids: set[str] | None = None,
) -> None:
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject=subject,
        roles=roles,
        graph_scopes={GRAPH_SCOPE} if graph_scopes is None else graph_scopes,
        corpus_ids={CORPUS_ID} if corpus_ids is None else corpus_ids,
    )


class FakeDocumentStore:
    def __init__(self, documents: dict[str, SimpleNamespace]) -> None:
        self.documents = documents

    def get(self, document_id: str) -> SimpleNamespace | None:
        return self.documents.get(document_id)


def _document(
    document_id: str,
    *,
    corpus_id: str = CORPUS_ID,
    group_id: str = GRAPH_SCOPE,
    ingest_status: str = 'completed',
) -> SimpleNamespace:
    return SimpleNamespace(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        ingest_status=ingest_status,
    )


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest.fixture
def document_store() -> FakeDocumentStore:
    return FakeDocumentStore(
        {
            'doc-1': _document('doc-1'),
            'doc-2': _document('doc-2'),
        }
    )


@pytest_asyncio.fixture
async def client(repository: BusinessRepository, document_store: FakeDocumentStore):
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_document_store] = lambda: document_store
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
            yield value
    finally:
        app.dependency_overrides.pop(get_business_repository, None)
        app.dependency_overrides.pop(get_document_store, None)
        app.dependency_overrides.pop(get_business_principal, None)


def _publish_template(repository: BusinessRepository, template_id) -> None:
    template = repository.get_template(template_id)
    assert template is not None
    repository.submit_template_for_review(template_id, template.version, actor='admin-1')
    repository.review_template(template_id, template.version, approved=True, actor='reviewer-1')
    repository.set_template_status(
        template_id, template.version, TemplateStatus.PUBLISHED, actor='admin-1'
    )


def _publish_generation_template(repository: BusinessRepository, template):
    repository.submit_generation_template_for_review(
        template.template_id, template.version, actor='submitter-1'
    )
    repository.review_generation_template(
        template.template_id, template.version, approved=True, actor='reviewer-1'
    )
    repository.set_generation_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='admin-1',
    )
    published = repository.get_generation_template(template.template_id, template.version)
    assert published is not None
    return published


def _reject_generation_template(repository: BusinessRepository, template) -> None:
    repository.submit_generation_template_for_review(
        template.template_id, template.version, actor='submitter-1'
    )
    repository.review_generation_template(
        template.template_id,
        template.version,
        approved=False,
        actor='reviewer-1',
        note='rejected template',
    )


@pytest.mark.asyncio
async def test_chain_rubric_api_derives_reviews_versions_and_isolates_scope(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    answer_template = repository.create_generation_template(
        GenerationTemplateCreate(
            template_kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按证据给出结论。',
        )
    )
    think_template = repository.create_generation_template(
        GenerationTemplateCreate(
            template_kind=GenerationTemplateKind.THINK,
            name='Think template',
            content='逐项检查证据。',
        )
    )
    _publish_generation_template(repository, answer_template)
    _publish_generation_template(repository, think_template)

    scenario_template = repository.create_template(
        ScenarioTemplateCreate(
            name='Scenario template',
            initial_situation={'area': 'north'},
            constraints=['保持引用完整'],
        )
    )
    _publish_template(repository, scenario_template.template_id)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=scenario_template.template_id,
            template_version=1,
            graph_scope=GRAPH_SCOPE,
        )
    )

    draft = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(_chain_payload(title='Draft chain')),
        actor='tester',
    )
    _set_principal({BusinessRole.DATA_PREPARER})
    ineligible = await client.post(
        f'/api/v1/decision-chains/{draft.chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert ineligible.status_code == 409

    chain = _accepted_chain(repository)
    wrong_corpus = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': [OTHER_CORPUS]},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert wrong_corpus.status_code == 403

    derived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'task_goals': ['给出可执行建议'],
            'corpus_scope': [CORPUS_ID],
            'scenario_snapshot': {
                'scenario_id': str(snapshot.scenario_id),
                'snapshot_version': snapshot.snapshot_version,
            },
            'answer_template': {
                'template_id': str(answer_template.template_id),
                'version': answer_template.version,
            },
            'think_template': {
                'template_id': str(think_template.template_id),
                'version': think_template.version,
            },
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    body = derived.json()
    rubric_id = body['rubric_id']
    assert body['status'] == 'needs_review'
    assert body['version'] == 1
    assert body['graph_scope'] == GRAPH_SCOPE
    assert body['corpus_scope'] == [CORPUS_ID]
    assert body['decision_chain_evidence_sha256'] == chain.reviewed_evidence_sha256
    assert body['provenance']['policy_status'] == 'provisional_default'
    assert body['provenance']['task_goals'] == ['给出可执行建议']
    source_inputs = body['provenance']['source_inputs']
    assert source_inputs['scenario_snapshot']['scenario_id'] == str(snapshot.scenario_id)
    assert source_inputs['scenario_snapshot']['snapshot_version'] == snapshot.snapshot_version
    assert source_inputs['scenario_snapshot']['template_id'] == str(scenario_template.template_id)
    assert source_inputs['scenario_snapshot']['template_version'] == 1
    assert source_inputs['answer_template']['template_id'] == str(answer_template.template_id)
    assert source_inputs['answer_template']['version'] == answer_template.version
    assert source_inputs['answer_template']['template_kind'] == 'answer'
    assert (
        source_inputs['answer_template']['content_sha256']
        == hashlib.sha256(answer_template.content.encode('utf-8')).hexdigest()
    )
    assert source_inputs['think_template']['template_kind'] == 'think'

    dimension_names = {dimension['name'] for dimension in body['dimensions']}
    assert {
        'step:s1',
        'step:s2',
        'dependency:1',
        'evidence_support',
        'scenario_constraint_consistency',
        'answer_completeness',
        'template_adherence',
        'task_goal:1',
    } <= dimension_names
    assert all(
        dimension['version_source'] == 'chain-rubric.v1'
        and dimension['chain_step_ids']
        and dimension['evidence']
        for dimension in body['dimensions']
    )
    assert body['scoring_rubric']['dimensions'].keys() == dimension_names
    assert body['scoring_rubric']['minimum_score'] == 0.7
    assert body['scoring_rubric']['rubric_id'] == rubric_id

    unknown_config = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'config_version': 'chain-rubric.v999'},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert unknown_config.status_code == 422
    assert unknown_config.json() == {'detail': 'chain rubric derivation request is invalid'}

    missing_snapshot = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'scenario_snapshot': {
                'scenario_id': str(uuid4()),
                'snapshot_version': 1,
            }
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert missing_snapshot.status_code == 404

    wrong_template_kind = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'answer_template': {
                'template_id': str(think_template.template_id),
                'version': 1,
            }
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert wrong_template_kind.status_code == 422

    fetched = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert fetched.status_code == 200
    assert fetched.json()['version'] == 1

    _set_principal(
        {BusinessRole.REVIEWER},
        subject='limited-reviewer',
        corpus_ids={OTHER_CORPUS},
    )
    hidden = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert hidden.status_code == 404
    hidden_list = await client.get(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_list.status_code == 404

    _set_principal(
        {BusinessRole.REVIEWER},
        subject='wrong-scope',
        graph_scopes={OTHER_SCOPE},
    )
    denied = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert denied.status_code == 403

    _set_principal({BusinessRole.REVIEWER}, subject='reviewer-1')
    stale_review = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 99},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale_review.status_code == 409
    assert stale_review.json() == {'detail': 'chain rubric changed; reload before reviewing'}
    accepted = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()['version'] == 2
    assert accepted.json()['status'] == 'accepted'
    reviewer_invalidate = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
        json={'reason': 'change', 'expected_version': 2},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewer_invalidate.status_code == 403

    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids=None)
    stale_invalidate = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
        json={'reason': 'chain revised', 'expected_version': 99},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale_invalidate.status_code == 409
    assert stale_invalidate.json() == {'detail': 'chain rubric changed; reload before invalidating'}
    invalidated = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
        json={'reason': 'chain revised', 'expected_version': 2},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert invalidated.status_code == 200, invalidated.text
    assert invalidated.json()['version'] == 3
    assert invalidated.json()['status'] == 'needs_review'

    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids=None)
    rederived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'task_goals': ['更新后的目标'],
            'corpus_scope': [CORPUS_ID],
            'rubric_id': rubric_id,
            'expected_version': 3,
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert rederived.status_code == 200, rederived.text
    assert rederived.json()['version'] == 4
    assert rederived.json()['provenance']['task_goals'] == ['更新后的目标']
    assert rederived.json()['provenance']['source_inputs'] == {
        'scenario_snapshot': None,
        'answer_template': None,
        'think_template': None,
    }

    versions = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions.status_code == 200
    assert [item['version'] for item in versions.json()] == [1, 2, 3, 4]

    malformed_scope = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': '   '}
    )
    assert malformed_scope.status_code == 422
    assert 'graph_scope' in malformed_scope.json()['detail']


def _rubric_state(repository: BusinessRepository) -> tuple[int, int, list[tuple[str, int, str]]]:
    rubric_count = repository._connection.execute(
        'SELECT COUNT(*) FROM decision_chain_rubrics'
    ).fetchone()[0]
    audit_count = repository._connection.execute(
        "SELECT COUNT(*) FROM audit_events WHERE action = 'decision_chain_rubric_version_created'"
    ).fetchone()[0]
    rows = repository._connection.execute(
        'SELECT rubric_id, version, status FROM decision_chain_rubrics ORDER BY rubric_id, version'
    ).fetchall()
    return rubric_count, audit_count, [(row[0], row[1], row[2]) for row in rows]


@pytest.mark.asyncio
async def test_hidden_chain_evidence_routes_hide_rubric_and_do_not_mutate(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    document_store.documents['doc-1'] = _document('doc-1', corpus_id=OTHER_CORPUS)
    document_store.documents['doc-2'] = _document('doc-2', corpus_id=OTHER_CORPUS)
    chain = _accepted_chain(repository, title='Hidden corpus chain')
    initial_state = _rubric_state(repository)

    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        corpus_ids={CORPUS_ID},
    )
    hidden_derive = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_derive.status_code == 404
    assert _rubric_state(repository) == initial_state

    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids=None)
    derived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    rubric_id = derived.json()['rubric_id']
    before = _rubric_state(repository)

    _set_principal(
        {BusinessRole.REVIEWER},
        subject='restricted-reviewer',
        corpus_ids={CORPUS_ID},
    )
    hidden_list = await client.get(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_list.status_code == 404
    hidden_get = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert hidden_get.status_code == 404
    hidden_version = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}',
        params={'graph_scope': GRAPH_SCOPE, 'version': 1},
    )
    assert hidden_version.status_code == 404
    hidden_versions = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}/versions',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_versions.status_code == 404
    hidden_review = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'hidden', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_review.status_code == 404
    hidden_reject = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'reject', 'note': 'hidden', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_reject.status_code == 404

    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        corpus_ids={CORPUS_ID},
    )
    hidden_rederive = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'corpus_scope': [],
            'rubric_id': rubric_id,
            'expected_version': 1,
            'task_goals': ['hidden goal'],
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_rederive.status_code == 404
    fresh_hidden_derive = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert fresh_hidden_derive.status_code == 404
    assert _rubric_state(repository) == before

    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids=None)
    document_store.documents.pop('doc-1')
    hidden_invalidate = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
        json={'reason': 'hidden evidence', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_invalidate.status_code == 404
    assert _rubric_state(repository) == before


@pytest.mark.asyncio
async def test_hidden_correction_dependency_document_hides_rubric(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-1',
        expected_revision=0,
        raw_evidence_sha256='b' * 64,
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        action='merge',
        endpoint='source',
        target_uuid='entity-1-merged',
        merge_document_ids=('hidden-correction-document',),
        actor='admin-1',
        reason='hidden correction dependency',
    )
    document_store.documents['hidden-correction-document'] = _document(
        'hidden-correction-document', corpus_id=OTHER_CORPUS
    )
    chain = _accepted_chain(
        repository,
        title='Correction dependency chain',
        correction_dependencies=[
            {
                'graph_scope': GRAPH_SCOPE,
                'edge_uuid': 'edge-1',
                'revision': 1,
            }
        ],
    )
    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids=None)
    derived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    rubric_id = derived.json()['rubric_id']
    before = _rubric_state(repository)

    _set_principal(
        {BusinessRole.REVIEWER},
        subject='restricted-reviewer',
        corpus_ids={CORPUS_ID},
    )
    hidden_get = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert hidden_get.status_code == 404
    hidden_list = await client.get(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_list.status_code == 404
    hidden_review = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'hidden', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_review.status_code == 404

    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        corpus_ids={CORPUS_ID},
    )
    hidden_derive = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_derive.status_code == 404
    assert _rubric_state(repository) == before


@pytest.mark.asyncio
async def test_unverifiable_evidence_fails_closed_for_all_principals(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    graph_node_ref = EvidenceRef(kind='graph_node', source_id='entity-1')
    scenario_field_ref = EvidenceRef(kind='scenario_field', source_id='field-1')
    payload = _chain_payload(title='No document evidence')
    payload['steps'][0]['evidence'] = [graph_node_ref]
    payload['steps'][1]['evidence'] = [scenario_field_ref]
    payload['evidence'] = [graph_node_ref, scenario_field_ref]
    chain = _accepted_chain(
        repository,
        title='No document evidence',
        steps=payload['steps'],
        evidence=payload['evidence'],
    )
    initial_state = _rubric_state(repository)

    for roles, subject in (
        ({BusinessRole.DATA_PREPARER}, 'restricted-preparer'),
        ({BusinessRole.DATA_ADMIN}, 'admin-1'),
    ):
        _set_principal(roles, subject=subject, corpus_ids={CORPUS_ID})
        response = await client.post(
            f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
            json={'corpus_scope': []},
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert response.status_code == 404
        assert _rubric_state(repository) == initial_state

    graph_edge_ref = EvidenceRef(kind='graph_edge', source_id='edge-without-document')
    episode_ref = EvidenceRef(kind='episode', source_id='episode-without-document')
    document_chunk_ref = EvidenceRef(kind='document_chunk', source_id='chunk-without-document')
    mixed_payload = _chain_payload(title='Mixed document provenance')
    mixed_payload['steps'][1]['evidence'] = [
        graph_edge_ref,
        episode_ref,
        document_chunk_ref,
        scenario_field_ref,
    ]
    mixed_payload['evidence'] = [
        mixed_payload['steps'][0]['evidence'][0],
        graph_edge_ref,
        episode_ref,
        document_chunk_ref,
        scenario_field_ref,
    ]
    mixed_chain = _accepted_chain(
        repository,
        title='Mixed document provenance',
        steps=mixed_payload['steps'],
        evidence=mixed_payload['evidence'],
    )
    for roles, subject in (
        ({BusinessRole.DATA_PREPARER}, 'restricted-preparer'),
        ({BusinessRole.DATA_ADMIN}, 'admin-1'),
    ):
        _set_principal(roles, subject=subject, corpus_ids={CORPUS_ID})
        mixed_response = await client.post(
            f'/api/v1/decision-chains/{mixed_chain.chain_id}/rubrics',
            json={'corpus_scope': []},
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert mixed_response.status_code == 404
        assert _rubric_state(repository) == initial_state

    normal_chain = _accepted_chain(repository, title='Empty store chain')
    document_store.documents.clear()
    _set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', corpus_ids={CORPUS_ID})
    empty_store_response = await client.post(
        f'/api/v1/decision-chains/{normal_chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert empty_store_response.status_code == 404
    assert _rubric_state(repository) == initial_state


@pytest.mark.asyncio
async def test_overflowing_evidence_derivation_fails_closed_without_mutation(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    step_one = [_evidence('doc-1', f'overflow-step-one-{index}') for index in range(256)]
    step_two = [_evidence('doc-1', f'overflow-step-two-{index}') for index in range(256)]
    extra_ref = _evidence('doc-1', 'overflow-extra-top-level')
    payload = _chain_payload(title='Overflow evidence chain')
    payload['steps'][0]['evidence'] = step_one
    payload['steps'][1]['evidence'] = step_two
    payload['evidence'] = [extra_ref]
    overflow_chain = _accepted_chain(
        repository,
        title='Overflow evidence chain',
        steps=payload['steps'],
        evidence=[extra_ref],
    )
    initial_state = _rubric_state(repository)
    _set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=None,
    )
    response = await client.post(
        f'/api/v1/decision-chains/{overflow_chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert response.status_code == 422
    assert response.json() == {'detail': 'chain rubric derivation request is invalid'}
    assert _rubric_state(repository) == initial_state


@pytest.mark.asyncio
async def test_hidden_snapshot_and_generation_template_lifecycle(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    draft_template = repository.create_generation_template(
        GenerationTemplateCreate(
            template_kind=GenerationTemplateKind.ANSWER,
            name='Draft answer template',
            content='尚未发布的模板正文。',
        )
    )
    rejected_template = repository.create_generation_template(
        GenerationTemplateCreate(
            template_kind=GenerationTemplateKind.ANSWER,
            name='Rejected answer template',
            content='已拒绝的模板正文。',
        )
    )
    _reject_generation_template(repository, rejected_template)
    published_template = _publish_generation_template(
        repository,
        repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.ANSWER,
                name='Published answer template',
                content='已发布的模板正文。',
            )
        ),
    )
    inactive_template = _publish_generation_template(
        repository,
        repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.ANSWER,
                name='Inactive answer template',
                content='已停用的模板正文。',
            )
        ),
    )
    repository.disable_generation_template(
        inactive_template.template_id, inactive_template.version, actor='admin-1'
    )
    scenario_template = repository.create_template(
        ScenarioTemplateCreate(name='Scoped scenario template')
    )
    _publish_template(repository, scenario_template.template_id)
    scoped_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=scenario_template.template_id,
            template_version=1,
            graph_scope=GRAPH_SCOPE,
        )
    )
    other_scope_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=scenario_template.template_id,
            template_version=1,
            graph_scope=OTHER_SCOPE,
        )
    )
    source_row = repository._connection.execute(
        'SELECT payload, input_parameters, overrides, instantiation_diff, created_at '
        'FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
        (str(scoped_snapshot.scenario_id), scoped_snapshot.snapshot_version),
    ).fetchone()
    legacy_scenario_id = uuid4()
    repository._connection.execute(
        'INSERT INTO scenario_snapshots '
        '(scenario_id, snapshot_version, template_id, template_version, graph_scope, payload, '
        'input_parameters, overrides, instantiation_diff, created_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            str(legacy_scenario_id),
            1,
            str(scenario_template.template_id),
            1,
            None,
            source_row['payload'],
            source_row['input_parameters'],
            source_row['overrides'],
            source_row['instantiation_diff'],
            source_row['created_at'],
        ),
    )
    repository._connection.commit()
    chain = _accepted_chain(repository, title='Source visibility chain')
    initial_state = _rubric_state(repository)

    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    for template in (draft_template, rejected_template, inactive_template):
        hidden_template = await client.post(
            f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
            json={
                'corpus_scope': [],
                'answer_template': {
                    'template_id': str(template.template_id),
                    'version': template.version,
                },
            },
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert hidden_template.status_code == 404
    for scenario_id in (legacy_scenario_id, other_scope_snapshot.scenario_id):
        hidden_snapshot = await client.post(
            f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
            json={
                'corpus_scope': [],
                'scenario_snapshot': {
                    'scenario_id': str(scenario_id),
                    'snapshot_version': 1,
                },
            },
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert hidden_snapshot.status_code == 404
    assert _rubric_state(repository) == initial_state

    _set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=None,
    )
    for template in (draft_template, rejected_template, inactive_template):
        rejected_template_source = await client.post(
            f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
            json={
                'corpus_scope': [],
                'answer_template': {
                    'template_id': str(template.template_id),
                    'version': template.version,
                },
            },
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert rejected_template_source.status_code == 422
    unscoped_snapshot = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'corpus_scope': [],
            'scenario_snapshot': {
                'scenario_id': str(legacy_scenario_id),
                'snapshot_version': 1,
            },
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert unscoped_snapshot.status_code == 404
    assert _rubric_state(repository) == initial_state

    admin_derived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={
            'corpus_scope': [],
            'answer_template': {
                'template_id': str(published_template.template_id),
                'version': published_template.version,
            },
            'scenario_snapshot': {
                'scenario_id': str(scoped_snapshot.scenario_id),
                'snapshot_version': scoped_snapshot.snapshot_version,
            },
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert admin_derived.status_code == 200, admin_derived.text
    rubric_id = admin_derived.json()['rubric_id']

    repository.disable_generation_template(
        published_template.template_id, published_template.version, actor='admin-1'
    )
    before_lifecycle_read = _rubric_state(repository)
    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    assert (
        await client.get(f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE})
    ).status_code == 404
    _set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=None,
    )
    assert (
        await client.get(f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE})
    ).status_code == 200
    disabled_review = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'disabled source', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert disabled_review.status_code == 422
    assert _rubric_state(repository) == before_lifecycle_read


@pytest.mark.asyncio
async def test_stale_correction_revision_blocks_rubric_derivation_and_visibility(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-1',
        expected_revision=0,
        raw_evidence_sha256='b' * 64,
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        action='merge',
        endpoint='source',
        target_uuid='entity-1-merged',
        merge_document_ids=('doc-1',),
        actor='admin-1',
        reason='first correction',
    )
    chain = _accepted_chain(
        repository,
        title='Pinned correction chain',
        correction_dependencies=[
            {'graph_scope': GRAPH_SCOPE, 'edge_uuid': 'edge-1', 'revision': 1}
        ],
    )
    _set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=None,
    )
    derived = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    rubric_id = derived.json()['rubric_id']
    before = _rubric_state(repository)

    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-1',
        expected_revision=1,
        raw_evidence_sha256='b' * 64,
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        action='split',
        endpoint='target',
        target_uuid=None,
        actor='admin-1',
        reason='second correction',
    )
    assert (
        await client.get(f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE})
    ).status_code == 404
    assert (
        await client.get(
            f'/api/v1/chain-rubrics/{rubric_id}/versions', params={'graph_scope': GRAPH_SCOPE}
        )
    ).status_code == 404
    assert (
        await client.get(
            f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.post(
            f'/api/v1/chain-rubrics/{rubric_id}/review',
            json={'action': 'accept', 'note': 'stale', 'expected_version': 1},
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    stale_derive = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale_derive.status_code == 404
    stale_chain = _accepted_chain(
        repository,
        title='Stale pinned chain',
        correction_dependencies=[
            {'graph_scope': GRAPH_SCOPE, 'edge_uuid': 'edge-1', 'revision': 0}
        ],
    )
    stale_chain_derive = await client.post(
        f'/api/v1/decision-chains/{stale_chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale_chain_derive.status_code == 404
    assert _rubric_state(repository) == before


@pytest.mark.asyncio
async def test_persistence_revalidates_document_visibility_race(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chain = _accepted_chain(repository, title='Visibility race chain')
    initial_state = _rubric_state(repository)
    original_derive = chain_rubric_router.derive_chain_rubric

    def mutate_after_derive(*args, **kwargs):
        result = original_derive(*args, **kwargs)
        document_store.documents['doc-1'].corpus_id = OTHER_CORPUS
        return result

    monkeypatch.setattr(chain_rubric_router, 'derive_chain_rubric', mutate_after_derive)
    _set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='restricted-preparer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    raced = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert raced.status_code == 409
    assert _rubric_state(repository) == initial_state


@pytest.mark.asyncio
async def test_persistence_revalidates_stale_correction_race(
    client: AsyncClient,
    repository: BusinessRepository,
    document_store: FakeDocumentStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-1',
        expected_revision=0,
        raw_evidence_sha256='b' * 64,
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        action='merge',
        endpoint='source',
        target_uuid='entity-1-merged',
        merge_document_ids=('doc-1',),
        actor='admin-1',
        reason='first correction',
    )
    chain = _accepted_chain(
        repository,
        title='Correction race chain',
        correction_dependencies=[
            {'graph_scope': GRAPH_SCOPE, 'edge_uuid': 'edge-1', 'revision': 1}
        ],
    )
    initial_state = _rubric_state(repository)
    original_derive = chain_rubric_router.derive_chain_rubric

    def mutate_correction_after_derive(*args, **kwargs):
        result = original_derive(*args, **kwargs)
        save_correction(
            repository,
            graph_scope=GRAPH_SCOPE,
            edge_uuid='edge-1',
            expected_revision=1,
            raw_evidence_sha256='b' * 64,
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            action='split',
            endpoint='target',
            target_uuid=None,
            actor='admin-1',
            reason='race correction',
        )
        return result

    monkeypatch.setattr(chain_rubric_router, 'derive_chain_rubric', mutate_correction_after_derive)
    _set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=None,
    )
    raced = await client.post(
        f'/api/v1/decision-chains/{chain.chain_id}/rubrics',
        json={'corpus_scope': []},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert raced.status_code == 409
    assert _rubric_state(repository) == initial_state
