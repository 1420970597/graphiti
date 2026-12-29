from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Iterator
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from test_business_graph_correction_api import (
    CORPUS_ID,
    GRAPH_SCOPE,
    configure_api,
    make_source_fixture,
    set_principal,
)

import graph_service.business.chain_rubrics as chain_rubrics_module
from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_corrections import save_correction
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

OTHER_SCOPE = 'restricted-graph'
OTHER_CORPUS = 'restricted-books'


@pytest.fixture
def repository() -> Iterator[BusinessRepository]:
    value = BusinessRepository(':memory:')
    try:
        yield value
    finally:
        value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (get_business_repository, get_business_principal, get_document_store):
        app.dependency_overrides.pop(dependency, None)


def _evidence(document_id: str, source_id: str) -> dict:
    return {
        'kind': 'document_chunk',
        'source_id': source_id,
        'document_id': document_id,
        'page_start': 1,
        'page_end': 1,
    }


def _chain_body() -> dict:
    evidence_one = _evidence('doc-1', 'chunk-1')
    evidence_two = _evidence('doc-2', 'chunk-2')
    return {
        'graph_scope': GRAPH_SCOPE,
        'title': 'Chain',
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'Step one',
                'entity_uuids': ['entity-1'],
                'edge_uuids': ['edge-1'],
                'evidence': [evidence_one],
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Step two',
                'entity_uuids': ['entity-2'],
                'edge_uuids': ['edge-2'],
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
        'entity_uuids': ['entity-1', 'entity-2'],
        'edge_uuids': ['edge-1', 'edge-2'],
        'evidence': [evidence_one, evidence_two],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }


def _graph_edge_evidence(source_id: str) -> dict:
    return {
        'kind': 'graph_edge',
        'source_id': source_id,
        'document_id': 'doc-1',
        'relation_name': 'relates_to',
        'source_node_uuid': 'entity-1',
        'target_node_uuid': 'entity-2',
    }


def _large_chain_body(refs_per_step: int = 140) -> dict:
    evidence_one = [
        _graph_edge_evidence(f'step-one-edge-{index}') for index in range(refs_per_step)
    ]
    evidence_two = [
        _graph_edge_evidence(f'step-two-edge-{index}') for index in range(refs_per_step)
    ]
    return {
        'graph_scope': GRAPH_SCOPE,
        'title': 'Large chain',
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'Step one',
                'evidence': evidence_one,
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Step two',
                'prerequisite_step_ids': ['s1'],
                'evidence': evidence_two,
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
        'evidence': [*evidence_one, *evidence_two],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }


@pytest.mark.asyncio
async def test_chain_rubric_api_generation_review_scope_and_invalidation(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    doc_one, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'first text')
    doc_two, _ = make_source_fixture('doc-2', f'{CORPUS_ID}:doc-2:0', 'second text')
    configure_api(
        edges=[], episodes=[], documents=[doc_one, doc_two], roles={BusinessRole.DATA_ADMIN}
    )
    created = await client.post(
        '/api/v1/decision-chains', json=_chain_body(), params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']

    ineligible = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert ineligible.status_code == 409

    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    reviewed = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text

    set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    derived = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={'task_goals': ['给出可执行建议']},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    body = derived.json()
    rubric_id = body['rubric_id']
    assert body['status'] == 'needs_review'
    assert body['version'] == 1
    assert body['graph_scope'] == GRAPH_SCOPE
    assert body['corpus_scope'] == [CORPUS_ID]
    dimension_names = {dimension['name'] for dimension in body['dimensions']}
    assert {'step:s1', 'step:s2', 'dependency:1', 'evidence_support'} <= dimension_names
    assert body['scoring_rubric']['dimensions'].keys() == {
        dimension['name'] for dimension in body['dimensions']
    }
    assert body['scoring_rubric']['minimum_score'] == 0.7
    assert body['provenance']['task_goals'] == ['给出可执行建议']

    unknown_config = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={'config_version': 'chain-rubric.v999'},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert unknown_config.status_code == 422
    invalid_id = await client.get(
        '/api/v1/chain-rubrics/not-a-uuid', params={'graph_scope': GRAPH_SCOPE}
    )
    assert invalid_id.status_code == 422

    fetched = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert fetched.status_code == 200
    assert fetched.json()['version'] == 1

    set_principal(
        {BusinessRole.REVIEWER},
        subject='limited-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={OTHER_CORPUS},
    )
    hidden = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert hidden.status_code == 404
    hidden_list = await client.get(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert hidden_list.status_code == 200
    assert hidden_list.json() == []

    set_principal(
        {BusinessRole.REVIEWER},
        subject='wrong-scope',
        graph_scopes={OTHER_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    denied = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert denied.status_code == 403

    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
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

    set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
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

    rederived = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={
            'task_goals': ['更新后的目标'],
            'rubric_id': rubric_id,
            'expected_version': 3,
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert rederived.status_code == 200, rederived.text
    assert rederived.json()['version'] == 4
    assert rederived.json()['provenance']['task_goals'] == ['更新后的目标']

    versions = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions.status_code == 200
    assert [item['version'] for item in versions.json()] == [1, 2, 3, 4]
    assert (
        len(
            repository._connection.execute(
                'SELECT version FROM decision_chain_rubrics WHERE rubric_id = ?',
                (rubric_id,),
            ).fetchall()
        )
        == 4
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('endpoint', 'payload'),
    [
        ('review', {'action': 'accept', 'note': 'ok', 'expected_version': 1}),
        ('invalidate', {'reason': 'chain revised', 'expected_version': 1}),
    ],
)
async def test_chain_rubric_review_and_invalidate_sanitize_persistence_failures(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    payload: dict,
) -> None:
    doc_one, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'first text')
    doc_two, _ = make_source_fixture('doc-2', f'{CORPUS_ID}:doc-2:0', 'second text')
    configure_api(
        edges=[],
        episodes=[],
        documents=[doc_one, doc_two],
        roles={BusinessRole.DATA_ADMIN},
    )
    created = await client.post(
        '/api/v1/decision-chains', json=_chain_body(), params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    reviewed = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text
    set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    derived = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    rubric_id = derived.json()['rubric_id']

    original_record_audit = repository.record_audit

    def fail_rubric_audit(*args, **kwargs):
        if kwargs.get('action') == 'decision_chain_rubric_version_created':
            raise sqlite3.OperationalError('RAW_PERSISTENCE_MARKER')
        return original_record_audit(*args, **kwargs)

    monkeypatch.setattr(repository, 'record_audit', fail_rubric_audit)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url='http://test',
    ) as failure_client:
        response = await failure_client.post(
            f'/api/v1/chain-rubrics/{rubric_id}/{endpoint}',
            json=payload,
            params={'graph_scope': GRAPH_SCOPE},
        )
    assert response.status_code == 500
    assert 'RAW_PERSISTENCE_MARKER' not in response.text
    assert 'OperationalError' not in response.text
    assert 'Traceback' not in response.text

    versions = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions.status_code == 200
    assert [item['version'] for item in versions.json()] == [1]


@pytest.mark.asyncio
async def test_chain_rubric_derivation_accepts_valid_large_evidence_chain(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    created = await client.post(
        '/api/v1/decision-chains',
        json=_large_chain_body(140),
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    reviewed = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text
    set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    derived = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    body = derived.json()
    by_name = {dimension['name']: dimension for dimension in body['dimensions']}
    assert len(by_name['step:s1']['evidence']) == 140
    assert len(by_name['step:s2']['evidence']) == 140
    assert len(by_name['dependency:1']['evidence']) == 280
    assert len(by_name['evidence_support']['evidence']) == 280
    assert all(len(dimension['evidence']) <= 512 for dimension in body['dimensions'])
    assert body['decision_chain_evidence_sha256'] == reviewed.json()['reviewed_evidence_sha256']

    monkeypatch.setattr(chain_rubrics_module, 'MAX_CHAIN_RUBRIC_DIMENSIONS', 1)
    controlled = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert controlled.status_code == 422
    assert controlled.json() == {'detail': 'chain rubric derivation request is invalid'}


@pytest.mark.asyncio
async def test_chain_rubric_routes_accept_visible_correction_dependency_chain(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    doc_one, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'first text')
    doc_two, _ = make_source_fixture('doc-2', f'{CORPUS_ID}:doc-2:0', 'second text')
    configure_api(
        edges=[], episodes=[], documents=[doc_one, doc_two], roles={BusinessRole.DATA_ADMIN}
    )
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
        reason='merge correction dependency',
    )
    body = _chain_body()
    dependency = {
        'graph_scope': GRAPH_SCOPE,
        'edge_uuid': 'edge-1',
        'revision': 1,
    }
    body['correction_dependencies'] = [dependency]
    body['steps'][0]['correction_dependencies'] = [dependency]
    created = await client.post(
        '/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']

    detail = await client.get(
        f'/api/v1/decision-chains/{chain_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert detail.status_code == 200, detail.text
    reviewed_chain = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed_chain.status_code == 200, reviewed_chain.text
    eligible = await client.get(
        f'/api/v1/decision-chains/{chain_id}/eligible',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert eligible.status_code == 200
    assert eligible.json()['eligible'] is True

    derived = await client.post(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        json={},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert derived.status_code == 200, derived.text
    rubric_id = derived.json()['rubric_id']
    listed = await client.get(
        f'/api/v1/decision-chains/{chain_id}/rubrics',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert listed.status_code == 200
    assert [item['rubric_id'] for item in listed.json()] == [rubric_id]
    fetched = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert fetched.status_code == 200, fetched.text
    versions = await client.get(
        f'/api/v1/chain-rubrics/{rubric_id}/versions',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert versions.status_code == 200
    assert [item['version'] for item in versions.json()] == [1]
    reviewed = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()['version'] == 2
    invalidated = await client.post(
        f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
        json={'reason': 'changed', 'expected_version': 2},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert invalidated.status_code == 200, invalidated.text
    assert invalidated.json()['version'] == 3


@pytest.mark.asyncio
async def test_chain_rubric_routes_reject_malformed_graph_scope(client: AsyncClient) -> None:
    configure_api(edges=[], episodes=[], documents=[], roles={BusinessRole.DATA_ADMIN})
    chain_id = uuid4()
    rubric_id = uuid4()
    routes = [
        ('post', f'/api/v1/decision-chains/{chain_id}/rubrics', {}),
        ('get', f'/api/v1/decision-chains/{chain_id}/rubrics', None),
        ('get', f'/api/v1/chain-rubrics/{rubric_id}', None),
        ('get', f'/api/v1/chain-rubrics/{rubric_id}/versions', None),
        (
            'post',
            f'/api/v1/chain-rubrics/{rubric_id}/review',
            {'action': 'accept', 'note': 'ok', 'expected_version': 1},
        ),
        (
            'post',
            f'/api/v1/chain-rubrics/{rubric_id}/invalidate',
            {'reason': 'changed', 'expected_version': 1},
        ),
    ]
    malformed_scopes = [
        ('   ', 'graph_scope must be a non-blank string'),
        ('bad\x7fscope', 'graph_scope contains invalid characters'),
    ]
    for scope, expected_detail in malformed_scopes:
        for method, path, body in routes:
            kwargs: dict = {'params': {'graph_scope': scope}}
            if body is not None:
                kwargs['json'] = body
            response = await getattr(client, method)(path, **kwargs)
            assert response.status_code == 422, (path, scope, response.text)
            assert response.json() == {'detail': expected_detail}
            assert 'Traceback' not in response.text


@pytest.mark.asyncio
async def test_chain_rubric_derive_sanitizes_audit_integrity_failure(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_one, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'first text')
    doc_two, _ = make_source_fixture('doc-2', f'{CORPUS_ID}:doc-2:0', 'second text')
    configure_api(
        edges=[], episodes=[], documents=[doc_one, doc_two], roles={BusinessRole.DATA_ADMIN}
    )
    created = await client.post(
        '/api/v1/decision-chains', json=_chain_body(), params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    reviewed = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text

    original_record_audit = repository.record_audit

    def fail_after_audit(*args, **kwargs):
        if kwargs.get('action') == 'decision_chain_rubric_version_created':
            original_record_audit(*args, **kwargs)
            raise sqlite3.IntegrityError('RAW_AUDIT_INTEGRITY_MARKER')
        return original_record_audit(*args, **kwargs)

    monkeypatch.setattr(repository, 'record_audit', fail_after_audit)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url='http://test',
    ) as failure_client:
        response = await failure_client.post(
            f'/api/v1/decision-chains/{chain_id}/rubrics',
            json={},
            params={'graph_scope': GRAPH_SCOPE},
        )
    assert response.status_code == 500
    assert 'RAW_AUDIT_INTEGRITY_MARKER' not in response.text
    assert 'IntegrityError' not in response.text
    assert 'Traceback' not in response.text
    assert (
        repository._connection.execute('SELECT COUNT(*) FROM decision_chain_rubrics').fetchone()[0]
        == 0
    )
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events '
            "WHERE action = 'decision_chain_rubric_version_created'"
        ).fetchone()[0]
        == 0
    )
