from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from test_business_graph_correction_api import (
    CORPUS_ID,
    GRAPH_SCOPE,
    OTHER_SCOPE,
    configure_api,
    make_source_fixture,
    set_principal,
)
from test_business_scenario_chain_combinations import _make_accepted_chain, _make_snapshot

from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.fixture
def repository() -> BusinessRepository:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (get_business_repository, get_business_principal):
        app.dependency_overrides.pop(dependency, None)


def _plan_body(chain, snapshot, graph_scope: str = GRAPH_SCOPE) -> dict:
    return {
        'graph_scope': graph_scope,
        'chains': [{'chain_id': str(chain.chain_id), 'version': chain.version}],
        'scenarios': [
            {
                'scenario_id': str(snapshot.scenario_id),
                'snapshot_version': snapshot.snapshot_version,
            }
        ],
    }


@pytest.mark.asyncio
async def test_combination_plan_api_scope_omission_rejected(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    body = _plan_body(chain, snapshot)
    created = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    plan_id = created.json()['plan_id']
    pair_id = created.json()['entries'][0]['pair_id']

    assert (await client.get('/api/v1/combination-plans')).status_code == 422
    assert (await client.get(f'/api/v1/combination-plans/{plan_id}')).status_code == 422
    assert (await client.get(f'/api/v1/scenario-chain-pairs/{pair_id}')).status_code == 422


@pytest.mark.asyncio
async def test_combination_plan_api_scope_denial(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    body = _plan_body(chain, snapshot)
    created = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert created.status_code == 200, created.text
    plan_id = created.json()['plan_id']
    pair_id = created.json()['entries'][0]['pair_id']

    set_principal(
        {BusinessRole.REVIEWER},
        subject='limited',
        graph_scopes={OTHER_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    # The caller may read their own (empty) scope, but cannot enumerate the
    # scope that owns the plan, nor fetch the plan or pair across scopes.
    own_scope = await client.get(
        '/api/v1/combination-plans', params={'graph_scope': OTHER_SCOPE}
    )
    assert own_scope.status_code == 200
    assert own_scope.json() == []
    assert (
        await client.get('/api/v1/combination-plans', params={'graph_scope': GRAPH_SCOPE})
    ).status_code == 403
    assert (
        await client.get(
            f'/api/v1/combination-plans/{plan_id}', params={'graph_scope': GRAPH_SCOPE}
        )
    ).status_code == 403
    assert (
        await client.get(
            f'/api/v1/scenario-chain-pairs/{pair_id}', params={'graph_scope': GRAPH_SCOPE}
        )
    ).status_code == 403


@pytest.mark.asyncio
async def test_combination_plan_api_corpus_visibility(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)

    # A non-admin caller with no assigned corpora cannot treat the chain's
    # correction/evidence document as visible.
    set_principal(
        {BusinessRole.REVIEWER},
        subject='limited',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=set(),
    )
    body = _plan_body(chain, snapshot)
    response = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert response.status_code == 200, response.text
    assert response.json()['schedulable_count'] == 0
    assert response.json()['entries'][0]['status'] == 'ineligible'
    assert 'correction dependencies are not visible' in response.json()['entries'][0]['blocked_reason']

@pytest.mark.asyncio
async def test_combination_plan_corpus_visibility_duplicate_and_get(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(edges=[], episodes=[], documents=[document], roles={BusinessRole.DATA_ADMIN})
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    body = _plan_body(chain, snapshot)

    set_principal(
        {BusinessRole.REVIEWER},
        subject='broad',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    broad_response = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert broad_response.status_code == 200, broad_response.text
    broad_plan_id = broad_response.json()['plan_id']
    broad_pair_id = broad_response.json()['entries'][0]['pair_id']
    assert broad_response.json()['schedulable_count'] == 1

    set_principal(
        {BusinessRole.REVIEWER},
        subject='narrow',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=set(),
    )
    narrow_response = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert narrow_response.status_code == 200, narrow_response.text
    narrow_plan_id = narrow_response.json()['plan_id']
    narrow_pair_id = narrow_response.json()['entries'][0]['pair_id']
    assert narrow_plan_id != broad_plan_id
    assert narrow_response.json()['schedulable_count'] == 0
    assert narrow_response.json()['entries'][0]['status'] == 'ineligible'

    # A duplicate POST by the narrower caller reuses the narrower plan, not the
    # broader caller's eligible plan.
    duplicate_response = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': GRAPH_SCOPE}
    )
    assert duplicate_response.status_code == 200, duplicate_response.text
    assert duplicate_response.json()['plan_id'] == narrow_plan_id

    # Corpus/evidence visibility is enforced on GET endpoints.
    assert (
        await client.get(
            f'/api/v1/combination-plans/{broad_plan_id}',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.get(
            f'/api/v1/scenario-chain-pairs/{broad_pair_id}',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404

    set_principal(
        {BusinessRole.REVIEWER},
        subject='broad',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    broad_plan_get = await client.get(
        f'/api/v1/combination-plans/{narrow_plan_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert broad_plan_get.status_code == 200, broad_plan_get.text
    broad_pair_get = await client.get(
        f'/api/v1/scenario-chain-pairs/{narrow_pair_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert broad_pair_get.status_code == 200, broad_pair_get.text
