from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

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
from graph_service.business.decision_chains import DecisionChainCreate, create_decision_chain, decision_chain_evidence_fingerprint
from graph_service.business.documents_router import get_document_store
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

RESTRICTED_CORPUS = 'restricted-books'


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
    from graph_service.business.decision_chains import DecisionChainCreate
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
    version = created.json()['version']

    set_principal({BusinessRole.REVIEWER}, subject='limited', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID})
    history = await client.get(f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE})
    assert history.status_code == 200
    assert history.json() == []

    set_principal({BusinessRole.REVIEWER}, subject='full', graph_scopes={GRAPH_SCOPE}, corpus_ids={CORPUS_ID, RESTRICTED_CORPUS})
    history2 = await client.get(f'/api/v1/decision-chains/{chain_id}/history', params={'graph_scope': GRAPH_SCOPE})
    assert history2.status_code == 200
    assert len(history2.json()) >= 1
