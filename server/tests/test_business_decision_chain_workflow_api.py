from __future__ import annotations

import json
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

from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.decision_chains import (
    DecisionChainCreate,
    create_decision_chain,
    decision_chain_evidence_fingerprint,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_corrections import save_correction
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

RESTRICTED_CORPUS = 'restricted-books'


def _decision_body_with_steps(graph_scope: str = GRAPH_SCOPE, document_id: str = 'doc-1'):
    body = _decision_body(graph_scope=graph_scope, document_id=document_id)
    body['steps'] = [
        {
            'step_id': 's1',
            'order_index': 0,
            'title': 'Step one',
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
            'evidence': body['evidence'],
        },
        {
            'step_id': 's2',
            'order_index': 1,
            'title': 'Step two',
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
            'evidence': body['evidence'],
            'prerequisite_step_ids': ['s1'],
        },
    ]
    return body


@pytest.fixture
def repository() -> Iterator[BusinessRepository]:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (get_business_repository, get_business_principal, get_document_store):
        app.dependency_overrides.pop(dependency, None)


def _decision_body(graph_scope: str = GRAPH_SCOPE, document_id: str = 'doc-1'):
    return {
        'graph_scope': graph_scope,
        'title': 'Chain',
        'entity_uuids': ['entity-1'],
        'edge_uuids': ['edge-1'],
        'evidence': [
            {
                'kind': 'document_chunk',
                'source_id': 'chunk-1',
                'document_id': document_id,
                'page_start': 1,
                'page_end': 1,
            }
        ],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }


@pytest.mark.asyncio
async def test_create_rejects_accepted_forgery(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    payload = _decision_body()
    dc = DecisionChainCreate.model_validate(payload)
    payload['status'] = 'accepted'
    payload['reviewer'] = 'attacker'
    payload['reviewed_at'] = '2026-01-01T00:00:00+00:00'
    payload['reviewed_evidence_sha256'] = decision_chain_evidence_fingerprint(dc)
    response = await client.post('/api/v1/decision-chains', json=payload, params={'graph_scope': GRAPH_SCOPE})
    assert response.status_code == 409


@pytest.mark.asyncio
async def test_history_hides_restricted_document_versions(client: AsyncClient, repository: BusinessRepository):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted', f'{RESTRICTED_CORPUS}:doc-restricted:0', 'restricted text', corpus_id=RESTRICTED_CORPUS
    )
    configure_api(edges=[], episodes=[], documents=[public_doc, restricted_doc], roles={BusinessRole.DATA_ADMIN})
    # create chain referencing restricted doc
    payload = _decision_body(document_id='doc-restricted')
    created = await client.post('/api/v1/decision-chains', json=payload, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']

    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    history = await client.get(f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE})
    assert history.status_code == 200
    assert history.json() == []

    set_principal({BusinessRole.REVIEWER}, subject='full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    history2 = await client.get(f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE})
    assert history2.status_code == 200
    assert len(history2.json()) >= 1


@pytest.mark.asyncio
async def test_decision_chain_role_gates(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body_with_steps()
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    # reviewer cannot split
    set_principal({BusinessRole.REVIEWER}, subject='reviewer-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    split_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/split',
        json={'step_id': 's2', 'reason': 'split', 'expected_version': version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert split_resp.status_code == 403

    # reviewer can review
    review_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert review_resp.status_code == 200, review_resp.text


@pytest.mark.asyncio
async def test_decision_chain_graph_scope_denial(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body()
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']

    set_principal({BusinessRole.REVIEWER}, subject='reviewer-2', graph_scopes={'other-scope'}, corpus_ids={CORPUS_ID})
    get_resp = await client.get(
        f'/api/v1/decision-chains/{chain_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert get_resp.status_code == 403

    mutation_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert mutation_resp.status_code == 403


@pytest.mark.asyncio
async def test_decision_chain_stale_conflict_no_persist(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body()
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    # stale expected_version on review
    set_principal({BusinessRole.REVIEWER}, subject='reviewer-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    stale = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'reject', 'note': 'bad', 'expected_version': version + 5},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale.status_code == 409

    # versions count unchanged
    versions = await client.get(
        f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions.status_code == 200
    assert len(versions.json()) == 1


@pytest.mark.asyncio
async def test_decision_chain_hidden_evidence_mutation_paths(client: AsyncClient, repository: BusinessRepository):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted', f'{RESTRICTED_CORPUS}:doc-restricted:0', 'restricted text', corpus_id=RESTRICTED_CORPUS
    )
    configure_api(edges=[], episodes=[], documents=[public_doc, restricted_doc], roles={BusinessRole.DATA_ADMIN})
    # create chain referencing restricted doc
    payload = _decision_body(document_id='doc-restricted')
    payload['steps'] = [
        {
            'step_id': 's1',
            'order_index': 0,
            'title': 'Step',
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
            'evidence': payload['evidence'],
        }
    ]
    created = await client.post('/api/v1/decision-chains', json=payload, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    # limited user cannot see -> 404 on mutations
    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    review_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert review_resp.status_code == 404

    # Ensure no new version persisted
    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    versions_after = await client.get(
        f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions_after.status_code == 200
    assert len(versions_after.json()) == 1


@pytest.mark.asyncio
async def test_decision_chain_review_split_merge_restore_success(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body_with_steps()
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    # review accept
    set_principal({BusinessRole.REVIEWER}, subject='reviewer-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    review_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert review_resp.status_code == 200, review_resp.text
    version = review_resp.json()['version']

    # split
    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    split_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/split',
        json={'step_id': 's2', 'reason': 'split', 'expected_version': version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert split_resp.status_code == 200, split_resp.text
    assert isinstance(split_resp.json(), list)
    primary = split_resp.json()[0]
    split_chain = split_resp.json()[1]
    primary_id = primary['chain_id']
    primary_version = primary['version']

    # merge back
    merge_resp = await client.post(
        f'/api/v1/decision-chains/{primary_id}/merge',
        json={
            'other_chain_id': split_chain['chain_id'],
            'reason': 'merge',
            'expected_version': primary_version,
            'other_expected_version': split_chain['version'],
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert merge_resp.status_code == 200, merge_resp.text
    merged_version = merge_resp.json()['version']

    # restore to previous version
    restore_resp = await client.post(
        f'/api/v1/decision-chains/{primary_id}/restore',
        json={'target_version': 1, 'reason': 'restore', 'expected_version': merged_version},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert restore_resp.status_code == 200, restore_resp.text


@pytest.mark.asyncio
async def test_create_restricted_evidence_rejected_no_persist(client: AsyncClient, repository: BusinessRepository):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted', f'{RESTRICTED_CORPUS}:doc-restricted:0', 'restricted text', corpus_id=RESTRICTED_CORPUS
    )
    configure_api(edges=[], episodes=[], documents=[public_doc, restricted_doc], roles={BusinessRole.DATA_ADMIN})
    baseline = await client.get('/api/v1/decision-chains', params={'graph_scope': GRAPH_SCOPE})
    assert baseline.status_code == 200
    baseline_count = len(baseline.json())

    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    payload = _decision_body(document_id='doc-restricted')
    resp = await client.post('/api/v1/decision-chains', json=payload, params={'graph_scope': GRAPH_SCOPE})
    assert resp.status_code == 404

    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    after = await client.get('/api/v1/decision-chains', params={'graph_scope': GRAPH_SCOPE})
    assert after.status_code == 200
    assert len(after.json()) == baseline_count


@pytest.mark.asyncio
async def test_version_edit_restricted_evidence_rejected_no_persist(client: AsyncClient, repository: BusinessRepository):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted', f'{RESTRICTED_CORPUS}:doc-restricted:0', 'restricted text', corpus_id=RESTRICTED_CORPUS
    )
    configure_api(edges=[], episodes=[], documents=[public_doc, restricted_doc], roles={BusinessRole.DATA_ADMIN})
    payload = _decision_body(document_id='doc-public')
    created = await client.post('/api/v1/decision-chains', json=payload, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    versions_before = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_before.status_code == 200
    count_before = len(versions_before.json())

    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    restricted_payload = _decision_body(document_id='doc-restricted')
    resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/versions',
        json=restricted_payload,
        params={'graph_scope': GRAPH_SCOPE, 'expected_version': version},
    )
    assert resp.status_code == 404

    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    versions_after = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_after.status_code == 200
    assert len(versions_after.json()) == count_before


@pytest.mark.asyncio
async def test_restore_hidden_historical_version_returns_404_no_persist(client: AsyncClient, repository: BusinessRepository):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted', f'{RESTRICTED_CORPUS}:doc-restricted:0', 'restricted text', corpus_id=RESTRICTED_CORPUS
    )
    configure_api(edges=[], episodes=[], documents=[public_doc, restricted_doc], roles={BusinessRole.DATA_ADMIN})
    restricted_payload = _decision_body(document_id='doc-restricted')
    created = await client.post('/api/v1/decision-chains', json=restricted_payload, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version_one = created.json()['version']

    public_payload = _decision_body(document_id='doc-public')
    public_payload['title'] = 'v2'
    version_two_resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/versions',
        json=public_payload,
        params={'graph_scope': GRAPH_SCOPE, 'expected_version': version_one},
    )
    assert version_two_resp.status_code == 200, version_two_resp.text
    version_two = version_two_resp.json()['version']

    versions_before = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_before.status_code == 200
    count_before = len(versions_before.json())

    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/restore',
        json={'target_version': 1, 'reason': 'restore', 'expected_version': version_two},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert resp.status_code == 404

    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    versions_after = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_after.status_code == 200
    assert len(versions_after.json()) == count_before


@pytest.mark.asyncio
async def test_versions_missing_expected_version_validation(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body(document_id='doc-1')
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']

    resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/versions',
        json=body,
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_stale_version_edit_conflicts_no_persist(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body(document_id='doc-1')
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']

    versions_before = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_before.status_code == 200
    count_before = len(versions_before.json())

    resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/versions',
        json=body,
        params={'graph_scope': GRAPH_SCOPE, 'expected_version': version + 5},
    )
    assert resp.status_code == 409

    versions_after = await client.get(f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert versions_after.status_code == 200
    assert len(versions_after.json()) == count_before


@pytest.mark.asyncio
async def test_decision_chain_merge_atomic_donor_and_stale_expected_version(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN, BusinessRole.REVIEWER})
    body = _decision_body_with_steps()
    first = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert first.status_code == 200, first.text
    second = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert second.status_code == 200, second.text
    primary_id = first.json()['chain_id']
    donor_id = second.json()['chain_id']
    primary_version = first.json()['version']
    donor_version = second.json()['version']

    # accept both
    set_principal({BusinessRole.REVIEWER}, subject='reviewer-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    for cid, ver in ((primary_id, primary_version), (donor_id, donor_version)):
        resp = await client.post(
            f'/api/v1/decision-chains/{cid}/review',
            json={'action': 'accept', 'note': 'ok', 'expected_version': ver},
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert resp.status_code == 200, resp.text

    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    # refresh versions after accept
    primary_versions = await client.get(f'/api/v1/decision-chains/{primary_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    donor_versions = await client.get(f'/api/v1/decision-chains/{donor_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    primary_version = primary_versions.json()[-1]['version']
    donor_version = donor_versions.json()[-1]['version']

    merge_resp = await client.post(
        f'/api/v1/decision-chains/{primary_id}/merge',
        json={
            'other_chain_id': donor_id,
            'reason': 'merge',
            'expected_version': primary_version,
            'other_expected_version': donor_version,
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert merge_resp.status_code == 200, merge_resp.text

    # donor latest should be non-eligible needs_review with merged_into metadata
    donor_latest_versions = await client.get(f'/api/v1/decision-chains/{donor_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert donor_latest_versions.status_code == 200
    donor_latest = donor_latest_versions.json()[-1]
    assert donor_latest['status'] == 'needs_review'
    assert donor_latest['metadata'].get('merged_into') == primary_id
    assert len(donor_latest_versions.json()) == 3

    # capture state before stale donor expected version conflict
    primary_before_stale_versions = await client.get(f'/api/v1/decision-chains/{primary_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    donor_before_stale_versions = await client.get(f'/api/v1/decision-chains/{donor_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    primary_before_stale_status = primary_before_stale_versions.json()[-1]['status']
    donor_before_stale_status = donor_before_stale_versions.json()[-1]['status']
    primary_before_stale_version = primary_before_stale_versions.json()[-1]['version']
    donor_before_stale_version = donor_before_stale_versions.json()[-1]['version']

    # stale donor expected version conflict
    primary_latest_versions = await client.get(f'/api/v1/decision-chains/{primary_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    primary_latest_version = primary_latest_versions.json()[-1]['version']
    stale_resp = await client.post(
        f'/api/v1/decision-chains/{primary_id}/merge',
        json={
            'other_chain_id': donor_id,
            'reason': 'merge',
            'expected_version': primary_latest_version,
            'other_expected_version': donor_version,  # stale donor version
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale_resp.status_code == 409, stale_resp.text

    primary_after_stale_versions = await client.get(f'/api/v1/decision-chains/{primary_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    donor_after_stale_versions = await client.get(f'/api/v1/decision-chains/{donor_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    assert len(primary_after_stale_versions.json()) == len(primary_before_stale_versions.json())
    assert len(donor_after_stale_versions.json()) == len(donor_before_stale_versions.json())
    assert primary_after_stale_versions.json()[-1]['version'] == primary_before_stale_version
    assert donor_after_stale_versions.json()[-1]['version'] == donor_before_stale_version
    assert primary_after_stale_versions.json()[-1]['status'] == primary_before_stale_status
    assert donor_after_stale_versions.json()[-1]['status'] == donor_before_stale_status


@pytest.mark.asyncio
async def test_decision_chain_merge_requires_other_expected_version(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN, BusinessRole.REVIEWER})
    body = _decision_body_with_steps()
    first = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert first.status_code == 200, first.text
    second = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert second.status_code == 200, second.text
    primary_id = first.json()['chain_id']
    donor_id = second.json()['chain_id']
    primary_version = first.json()['version']
    donor_version = second.json()['version']

    set_principal({BusinessRole.REVIEWER}, subject='reviewer-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    for cid, ver in ((primary_id, primary_version), (donor_id, donor_version)):
        resp = await client.post(
            f'/api/v1/decision-chains/{cid}/review',
            json={'action': 'accept', 'note': 'ok', 'expected_version': ver},
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert resp.status_code == 200, resp.text

    set_principal({BusinessRole.DATA_ADMIN}, subject='admin-1', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    primary_versions = await client.get(f'/api/v1/decision-chains/{primary_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    donor_versions = await client.get(f'/api/v1/decision-chains/{donor_id}/versions', params={'graph_scope': GRAPH_SCOPE})
    primary_version = primary_versions.json()[-1]['version']
    donor_version = donor_versions.json()[-1]['version']

    missing_resp = await client.post(
        f'/api/v1/decision-chains/{primary_id}/merge',
        json={
            'other_chain_id': donor_id,
            'reason': 'merge',
            'expected_version': primary_version,
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert missing_resp.status_code == 422, missing_resp.text


@pytest.mark.asyncio
async def test_malformed_chain_id_path_returns_422(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    resp = await client.get('/api/v1/decision-chains/not-a-uuid', params={'graph_scope': GRAPH_SCOPE})
    assert resp.status_code == 422, resp.text


@pytest.mark.asyncio
async def test_malformed_merge_donor_id_returns_422(client: AsyncClient, repository: BusinessRepository):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body_with_steps()
    created = await client.post('/api/v1/decision-chains', json=body, params={'graph_scope': GRAPH_SCOPE})
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    version = created.json()['version']
    resp = await client.post(
        f'/api/v1/decision-chains/{chain_id}/merge',
        json={
            'other_chain_id': 'not-a-uuid',
            'reason': 'merge',
            'expected_version': version,
            'other_expected_version': 1,
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert resp.status_code == 422, resp.text


@pytest.mark.asyncio
async def test_unexpected_persistence_failure_returns_sanitized_500(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    marker = 'sqlite failure at /private/business.db'

    def failing_record_audit(*_args, **_kwargs):
        raise sqlite3.OperationalError(marker)

    monkeypatch.setattr(repository, 'record_audit', failing_record_audit)
    response = await client.post(
        '/api/v1/decision-chains',
        json=_decision_body_with_steps(),
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert response.status_code == 500
    assert response.json() == {'detail': 'decision chain could not be persisted'}
    assert marker not in response.text
    assert (
        repository._connection.execute('SELECT COUNT(*) AS total FROM decision_chains').fetchone()[
            'total'
        ]
        == 0
    )


@pytest.mark.asyncio
async def test_hidden_correction_dependency_documents_are_not_exposed(
    client: AsyncClient, repository: BusinessRepository
):
    public_doc, _ = make_source_fixture('doc-public', f'{CORPUS_ID}:doc-public:0', 'public text')
    restricted_doc, _ = make_source_fixture(
        'doc-restricted',
        f'{RESTRICTED_CORPUS}:doc-restricted:0',
        'restricted text',
        corpus_id=RESTRICTED_CORPUS,
    )
    configure_api(
        edges=[],
        episodes=[],
        documents=[public_doc, restricted_doc],
        roles={BusinessRole.DATA_ADMIN},
    )
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-restricted',
        expected_revision=0,
        raw_evidence_sha256='b' * 64,
        source_node_uuid='node-source',
        target_node_uuid='node-target',
        action='merge',
        endpoint='source',
        target_uuid='node-merged',
        merge_document_ids=('doc-restricted',),
        actor='admin',
        reason='restricted merge',
    )
    note = 'RESTRICTED_CORRECTION_NOTE'
    hidden_body = _decision_body(document_id='doc-public')
    hidden_body['edge_uuids'] = ['edge-restricted']
    hidden_body['correction_dependencies'] = [
        {
            'graph_scope': GRAPH_SCOPE,
            'edge_uuid': 'edge-restricted',
            'revision': 1,
            'note': note,
        }
    ]
    hidden_body['steps'] = [
        {
            'step_id': 'step-1',
            'order_index': 0,
            'title': 'Step',
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-restricted'],
            'evidence': hidden_body['evidence'],
            'correction_dependencies': [
                {
                    'graph_scope': GRAPH_SCOPE,
                    'edge_uuid': 'edge-restricted',
                    'revision': 1,
                    'note': f'{note}_STEP',
                }
            ],
        }
    ]
    created = await client.post('/api/v1/decision-chains', json=hidden_body)
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    assert note in created.text
    assert f'{note}_STEP' in created.text

    public_created = await client.post(
        '/api/v1/decision-chains', json=_decision_body(document_id='doc-public')
    )
    assert public_created.status_code == 200, public_created.text
    public_chain_id = public_created.json()['chain_id']

    set_principal(
        {BusinessRole.REVIEWER},
        subject='limited',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    responses = []
    listed = await client.get('/api/v1/decision-chains', params={'graph_scope': GRAPH_SCOPE})
    assert listed.status_code == 200
    listed_ids = {item['chain_id'] for item in listed.json()}
    assert chain_id not in listed_ids
    assert public_chain_id in listed_ids
    responses.append(listed)

    detail = await client.get(
        f'/api/v1/decision-chains/{chain_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert detail.status_code == 404
    responses.append(detail)

    versions = await client.get(
        f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE}
    )
    assert versions.status_code == 200
    assert versions.json() == []
    responses.append(versions)

    history = await client.get(
        f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE}
    )
    assert history.status_code == 200
    assert history.json() == []
    responses.append(history)

    eligible = await client.get(
        f'/api/v1/decision-chains/{chain_id}/eligible', params={'graph_scope': GRAPH_SCOPE}
    )
    assert eligible.status_code == 404
    responses.append(eligible)

    review = await client.post(
        f'/api/v1/decision-chains/{chain_id}/review',
        json={'action': 'accept', 'note': 'ok', 'expected_version': 1},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert review.status_code == 404
    responses.append(review)

    hidden_create = await client.post('/api/v1/decision-chains', json=hidden_body)
    assert hidden_create.status_code == 404
    responses.append(hidden_create)

    hidden_version = await client.post(
        f'/api/v1/decision-chains/{public_chain_id}/versions',
        json=hidden_body,
        params={'graph_scope': GRAPH_SCOPE, 'expected_version': 1},
    )
    assert hidden_version.status_code == 404
    responses.append(hidden_version)

    for response in responses:
        assert note not in response.text
        assert f'{note}_STEP' not in response.text
    assert (
        repository._connection.execute('SELECT COUNT(*) AS total FROM decision_chains').fetchone()[
            'total'
        ]
        == 2
    )


@pytest.mark.asyncio
async def test_missing_or_stale_correction_dependency_revisions_fail_closed(
    client: AsyncClient, repository: BusinessRepository
):
    public_doc, _ = make_source_fixture(
        'doc-public', f'{CORPUS_ID}:doc-public:0', 'public text'
    )
    configure_api(
        edges=[],
        episodes=[],
        documents=[public_doc],
        roles={BusinessRole.DATA_ADMIN},
    )
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-public-corrected',
        expected_revision=0,
        raw_evidence_sha256='c' * 64,
        source_node_uuid='node-source',
        target_node_uuid='node-target',
        action='merge',
        endpoint='source',
        target_uuid='node-merged',
        merge_document_ids=('doc-public',),
        actor='admin',
        reason='public merge',
    )

    stale_revision_note = 'STALE_REVISION_NOTE'
    stale_body = _decision_body(document_id='doc-public')
    stale_body['edge_uuids'] = ['edge-public-corrected']
    stale_body['correction_dependencies'] = [
        {
            'graph_scope': GRAPH_SCOPE,
            'edge_uuid': 'edge-public-corrected',
            'revision': 2,
            'note': stale_revision_note,
        }
    ]
    missing_history_note = 'MISSING_HISTORY_NOTE'
    missing_body = _decision_body(document_id='doc-public')
    missing_body['edge_uuids'] = ['edge-no-history']
    missing_body['steps'] = [
        {
            'step_id': 'step-1',
            'order_index': 0,
            'title': 'Step',
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-no-history'],
            'evidence': missing_body['evidence'],
            'correction_dependencies': [
                {
                    'graph_scope': GRAPH_SCOPE,
                    'edge_uuid': 'edge-no-history',
                    'revision': 1,
                    'note': missing_history_note,
                }
            ],
        }
    ]
    stored_chain_ids = set()
    for body in (stale_body, missing_body):
        stored = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(body),
            actor='admin',
        )
        stored_chain_ids.add(str(stored.chain_id))
        create_response = await client.post('/api/v1/decision-chains', json=body)
        assert create_response.status_code == 404, create_response.text

    set_principal(
        {BusinessRole.REVIEWER},
        subject='limited',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    responses = []
    listed = await client.get('/api/v1/decision-chains', params={'graph_scope': GRAPH_SCOPE})
    assert listed.status_code == 200
    assert listed.json() == []
    responses.append(listed)
    for chain_id in stored_chain_ids:
        detail = await client.get(
            f'/api/v1/decision-chains/{chain_id}', params={'graph_scope': GRAPH_SCOPE}
        )
        assert detail.status_code == 404
        responses.append(detail)
        versions = await client.get(
            f'/api/v1/decision-chains/{chain_id}/versions', params={'graph_scope': GRAPH_SCOPE}
        )
        assert versions.status_code == 200
        assert versions.json() == []
        responses.append(versions)
        history = await client.get(
            f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE}
        )
        assert history.status_code == 200
        assert history.json() == []
        responses.append(history)
    for response in responses:
        assert stale_revision_note not in response.text
        assert missing_history_note not in response.text


@pytest.mark.asyncio
async def test_create_decision_chain_rejects_read_only_user(
    client: AsyncClient, repository: BusinessRepository
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.READ_ONLY})
    response = await client.post('/api/v1/decision-chains', json=_decision_body_with_steps())
    assert response.status_code == 403
    assert (
        repository._connection.execute('SELECT COUNT(*) AS total FROM decision_chains').fetchone()[
            'total'
        ]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        ValueError('INTERNAL_VALUE_MARKER /private/business.db'),
        json.JSONDecodeError('INTERNAL_JSON_MARKER', '', 0),
    ],
)
async def test_internal_value_errors_return_sanitized_500(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})

    def failing_create(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(
        'graph_service.business.decision_chain_router.create_decision_chain',
        failing_create,
    )
    response = await client.post('/api/v1/decision-chains', json=_decision_body_with_steps())
    assert response.status_code == 500
    assert response.json() == {'detail': 'decision chain could not be persisted'}
    assert str(error) not in response.text
    assert 'INTERNAL_' not in response.text


@pytest.mark.asyncio
async def test_known_decision_chain_conflict_still_returns_409(
    client: AsyncClient, repository: BusinessRepository
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body_with_steps()
    body['chain_id'] = str(uuid4())
    created = await client.post('/api/v1/decision-chains', json=body)
    assert created.status_code == 200, created.text
    duplicate = await client.post('/api/v1/decision-chains', json=body)
    assert duplicate.status_code == 409, duplicate.text
    assert duplicate.json() == {'detail': 'decision chain version already exists'}


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid_scope', ['   ', ' graph-a ', 'bad\nscope'])
async def test_create_decision_chain_rejects_invalid_graph_scope(
    client: AsyncClient, repository: BusinessRepository, invalid_scope: str
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    body = _decision_body()
    body['graph_scope'] = invalid_scope
    response = await client.post('/api/v1/decision-chains', json=body)
    assert response.status_code == 422, response.text
    assert (
        repository._connection.execute('SELECT COUNT(*) AS total FROM decision_chains').fetchone()[
            'total'
        ]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid_scope', ['   ', ' graph-a ', 'bad\nscope'])
async def test_read_decision_chains_rejects_invalid_graph_scope(
    client: AsyncClient, repository: BusinessRepository, invalid_scope: str
):
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    created = await client.post('/api/v1/decision-chains', json=_decision_body())
    assert created.status_code == 200, created.text
    chain_id = created.json()['chain_id']
    for path in (
        '/api/v1/decision-chains',
        f'/api/v1/decision-chains/{chain_id}',
        f'/api/v1/decision-chains/{chain_id}/versions',
    ):
        response = await client.get(path, params={'graph_scope': invalid_scope})
        assert response.status_code == 422, (path, response.text)
