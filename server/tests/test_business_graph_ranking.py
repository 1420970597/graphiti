from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from test_business_graph_correction_api import (
    CORPUS_ID,
    GRAPH_SCOPE,
    FakeGraphiti,
    configure_api,
    make_edge,
    make_entity,
    make_source_fixture,
)

from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti


class RankingGraphiti(FakeGraphiti):
    def __init__(self, *, responses: Any, **kwargs: Any):
        super().__init__(**kwargs)
        self.responses = responses

    async def search(self, **kwargs: Any) -> Any:
        self.search_calls.append(kwargs)
        return self.responses(kwargs, len(self.search_calls))


@pytest.fixture
def repository() -> Any:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_business_repository,
        get_business_principal,
        get_document_store,
        get_graphiti,
    ):
        app.dependency_overrides.pop(dependency, None)


def _public_fixture() -> tuple[SimpleNamespace, SimpleNamespace, list[SimpleNamespace]]:
    document, episode = make_source_fixture(
        'document-ranking', f'{CORPUS_ID}:document-ranking:0', 'Ranking source excerpt'
    )
    entities = [
        make_entity('entity-1', 'Alpha'),
        make_entity('entity-2', 'Beta'),
        make_entity('entity-3', 'Gamma'),
        make_entity('entity-4', 'Delta'),
    ]
    return document, episode, entities


async def _search(client: AsyncClient, *, limit: int = 10) -> dict[str, Any]:
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'ranking query', 'limit': limit},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_graph_search_ranks_filtered_visible_relations_and_aligns_scores(client):
    document, episode, entities = _public_fixture()
    missing_edge = make_edge(
        'missing-source-edge',
        ['missing-episode'],
        source_node_uuid='entity-3',
        target_node_uuid='entity-4',
        fact='Unverified fact',
    )
    foreign_edge = make_edge(
        'foreign-scope-edge',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Foreign scope fact',
        group_id='restricted-graph',
    )
    edge_one = make_edge(
        'edge-one',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='First public fact',
    )
    edge_two = make_edge(
        'edge-two',
        [episode.uuid],
        source_node_uuid='entity-3',
        target_node_uuid='entity-4',
        fact='Second public fact',
    )
    raw_edges = [missing_edge, foreign_edge, edge_one, edge_two]
    graphiti = RankingGraphiti(
        edges=raw_edges,
        episodes=[episode],
        entities=entities,
        responses=lambda _kwargs, _call: SimpleNamespace(
            nodes=[],
            edges=raw_edges,
            edge_reranker_scores=[0.9, 0.8, 0.5, 0.25],
        ),
    )
    configure_api(
        edges=[],
        episodes=[],
        documents=[document],
        graphiti=graphiti,
    )

    payload = await _search(client)
    relations = payload['relations']
    assert [relation['uuid'] for relation in relations] == ['edge-one', 'edge-two']
    assert [relation['retrieval_rank'] for relation in relations] == [1, 2]
    assert [relation['rrf_score'] for relation in relations] == [0.5, 0.25]
    assert payload['unverified_source_count'] == 1


@pytest.mark.asyncio
async def test_graph_search_expansion_uses_final_round_rank_and_score(client):
    document, episode, entities = _public_fixture()
    missing_edges = [
        make_edge(
            f'missing-edge-{index}',
            [f'missing-episode-{index}'],
            source_node_uuid='entity-3',
            target_node_uuid='entity-4',
            fact=f'Unverified fact {index}',
        )
        for index in range(4)
    ]
    authorized_edge = make_edge(
        'authorized-edge',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Authorized expanded fact',
    )
    graphiti = RankingGraphiti(
        edges=[*missing_edges, authorized_edge],
        episodes=[episode],
        entities=entities,
        responses=lambda kwargs, _call: SimpleNamespace(
            nodes=[],
            edges=(
                list(missing_edges) if kwargs['limit'] == 4 else [*missing_edges, authorized_edge]
            ),
            edge_reranker_scores=(
                [0.9, 0.8, 0.7, 0.6] if kwargs['limit'] == 4 else [0.1, 0.2, 0.3, 0.4, 0.42]
            ),
        ),
    )
    configure_api(
        edges=[],
        episodes=[],
        documents=[document],
        graphiti=graphiti,
    )

    payload = await _search(client, limit=1)
    relation = payload['relations'][0]
    assert relation['uuid'] == 'authorized-edge'
    assert relation['retrieval_rank'] == 1
    assert relation['rrf_score'] == 0.42
    assert [call['limit'] for call in graphiti.search_calls] == [4, 8]


@pytest.mark.asyncio
async def test_graph_search_marks_invalid_rrf_scores_null(client):
    document, episode, entities = _public_fixture()
    edges = [
        make_edge(
            f'edge-{index}',
            [episode.uuid],
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            fact=f'Fact {index}',
        )
        for index in range(8)
    ]
    scores = [True, float('nan'), float('inf'), -0.1, '0.5', None, 0.0, 2]
    graphiti = RankingGraphiti(
        edges=edges,
        episodes=[episode],
        entities=entities,
        responses=lambda _kwargs, _call: SimpleNamespace(
            nodes=[], edges=edges, edge_reranker_scores=scores
        ),
    )
    configure_api(edges=[], episodes=[], documents=[document], graphiti=graphiti)

    payload = await _search(client)
    relations = payload['relations']
    assert [relation['retrieval_rank'] for relation in relations] == list(range(1, 9))
    assert [relation['rrf_score'] for relation in relations] == [
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        2.0,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('scores', [None, [], [0.9, 0.8]])
async def test_graph_search_marks_missing_or_misaligned_rrf_scores_null(client, scores):
    document, episode, entities = _public_fixture()
    edge = make_edge(
        'edge-one',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Misaligned score fact',
    )

    def respond(_kwargs: Any, _call: int) -> SimpleNamespace:
        result = SimpleNamespace(nodes=[], edges=[edge])
        if scores is not None:
            result.edge_reranker_scores = scores
        return result

    graphiti = RankingGraphiti(
        edges=[edge], episodes=[episode], entities=entities, responses=respond
    )
    configure_api(edges=[], episodes=[], documents=[document], graphiti=graphiti)

    payload = await _search(client)
    relation = payload['relations'][0]
    assert relation['retrieval_rank'] == 1
    assert relation['rrf_score'] is None


@pytest.mark.asyncio
async def test_graph_search_marks_ambiguous_duplicate_uuid_score_null(client):
    document, episode, entities = _public_fixture()
    edge_a = make_edge(
        'edge-a',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Fact A',
    )
    edge_b = make_edge(
        'edge-b',
        [episode.uuid],
        source_node_uuid='entity-3',
        target_node_uuid='entity-4',
        fact='Fact B',
    )
    foreign_copy = make_edge(
        'edge-a',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Fact A',
        group_id='restricted-graph',
    )
    raw_edges = [edge_a, foreign_copy, edge_b]
    graphiti = RankingGraphiti(
        edges=[edge_a, edge_b],
        episodes=[episode],
        entities=entities,
        responses=lambda _kwargs, _call: SimpleNamespace(
            nodes=[],
            edges=raw_edges,
            edge_reranker_scores=[0.9, 0.8, 0.7],
        ),
    )
    configure_api(edges=[], episodes=[], documents=[document], graphiti=graphiti)

    payload = await _search(client)
    relations = payload['relations']
    assert [relation['uuid'] for relation in relations] == ['edge-a', 'edge-b']
    assert [relation['retrieval_rank'] for relation in relations] == [1, 2]
    assert [relation['rrf_score'] for relation in relations] == [None, 0.7]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('role', 'expected_scores'),
    [
        (BusinessRole.DATA_ADMIN, [0.6, 0.3]),
        (BusinessRole.SYSTEM_ADMIN, [0.6, 0.3]),
        (BusinessRole.REVIEWER, [None, None]),
        (BusinessRole.READ_ONLY, [None, None]),
        (BusinessRole.DATA_PREPARER, [None, None]),
    ],
)
async def test_graph_search_exposes_rrf_scores_only_to_admins(
    client, role: BusinessRole, expected_scores: list[float | None]
):
    document, episode, entities = _public_fixture()
    edges = [
        make_edge(
            'edge-one',
            [episode.uuid],
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            fact='First permission fact',
        ),
        make_edge(
            'edge-two',
            [episode.uuid],
            source_node_uuid='entity-3',
            target_node_uuid='entity-4',
            fact='Second permission fact',
        ),
    ]
    graphiti = RankingGraphiti(
        edges=edges,
        episodes=[episode],
        entities=entities,
        responses=lambda _kwargs, _call: SimpleNamespace(
            nodes=[],
            edges=edges,
            edge_reranker_scores=[0.6, 0.3],
        ),
    )
    configure_api(
        edges=[],
        episodes=[],
        documents=[document],
        graphiti=graphiti,
        roles={role},
        subject=f'{role.value}-user',
    )

    payload = await _search(client)
    relations = payload['relations']
    assert [relation['uuid'] for relation in relations] == ['edge-one', 'edge-two']
    assert [relation['retrieval_rank'] for relation in relations] == [1, 2]
    assert [relation['rrf_score'] for relation in relations] == expected_scores


@pytest.mark.asyncio
async def test_graph_search_keeps_same_fact_edges_with_distinct_uuids_and_scores(client):
    document, episode, entities = _public_fixture()
    edge_a = make_edge(
        'edge-a',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Identical relation fact',
    )
    edge_b = make_edge(
        'edge-b',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Identical relation fact',
    )
    graphiti = RankingGraphiti(
        edges=[edge_a, edge_b],
        episodes=[episode],
        entities=entities,
        responses=lambda _kwargs, _call: SimpleNamespace(
            nodes=[],
            edges=[edge_a, edge_b],
            edge_reranker_scores=[0.75, 0.25],
        ),
    )
    configure_api(edges=[], episodes=[], documents=[document], graphiti=graphiti)

    payload = await _search(client)
    relations = payload['relations']
    assert [relation['uuid'] for relation in relations] == ['edge-a', 'edge-b']
    assert [relation['fact'] for relation in relations] == [
        'Identical relation fact',
        'Identical relation fact',
    ]
    assert [relation['retrieval_rank'] for relation in relations] == [1, 2]
    assert [relation['rrf_score'] for relation in relations] == [0.75, 0.25]
