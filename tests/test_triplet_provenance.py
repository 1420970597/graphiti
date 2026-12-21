"""Regression tests for add_triplet edge episode provenance."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_config import SearchResults
from tests.llm_runtime_helpers import make_llm_runtime

GROUP_ID = 'triplet-provenance-group'


def _build_graphiti():
    graph_driver = MagicMock(spec=GraphDriver)
    graph_driver._database = GROUP_ID
    llm_client = MagicMock()
    llm_client.generate_response = AsyncMock()
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(llm_client),
        embedder=MagicMock(spec=EmbedderClient),
        cross_encoder=MagicMock(spec=CrossEncoderClient),
    )
    return graphiti, graph_driver, llm_client


def _make_triplet(*, edge_episodes=None, stored_episodes=None):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    source = EntityNode(
        name='Alice',
        group_id=GROUP_ID,
        labels=['Person'],
        created_at=now,
        summary='',
        attributes={},
        name_embedding=[0.1],
    )
    target = EntityNode(
        name='Bob',
        group_id=GROUP_ID,
        labels=['Person'],
        created_at=now,
        summary='',
        attributes={},
        name_embedding=[0.1],
    )
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=GROUP_ID,
        created_at=now,
        valid_at=now,
        fact_embedding=[0.1],
        episodes=list(edge_episodes or []),
    )
    stored_edge = EntityEdge(
        uuid='stored-edge',
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='WORKS_WITH',
        fact='Alice works with Bob',
        group_id=GROUP_ID,
        created_at=now - timedelta(days=1),
        valid_at=now,
        fact_embedding=[0.1],
        episodes=list(stored_episodes or ['existing-episode']),
    )
    return source, edge, target, stored_edge


async def _run_add_triplet(
    *,
    exact_match: bool,
    edge_episodes=None,
    stored_episodes=None,
    caller_episode=None,
):
    graphiti, graph_driver, llm_client = _build_graphiti()
    source, edge, target, stored_edge = _make_triplet(
        edge_episodes=edge_episodes,
        stored_episodes=stored_episodes,
    )
    if not exact_match:
        edge.fact = 'Alice collaborates with Bob'
    llm_client.generate_response.return_value = {
        'duplicate_facts': [0],
        'contradicted_facts': [],
    }

    async def fake_search(
        clients,
        query,
        group_ids=None,
        config=None,
        search_filter=None,
        query_vector=None,
        **kwargs,
    ):
        if getattr(search_filter, 'edge_source_node_uuids', None):
            return SearchResults(edges=[stored_edge])
        return SearchResults()

    with (
        patch.object(
            graph_driver.entity_node_ops,
            'get_by_uuid',
            new=AsyncMock(side_effect=[source, target]),
        ),
        patch.object(
            graph_driver.entity_edge_ops,
            'get_by_uuid',
            new=AsyncMock(side_effect=EdgeNotFoundError(edge.uuid)),
        ),
        patch(
            'graphiti_core.graphiti.get_episodes_by_uuids',
            new=AsyncMock(return_value=[]),
        ),
        patch(
            'graphiti_core.utils.maintenance.edge_operations.search',
            new=AsyncMock(side_effect=fake_search),
        ),
        patch(
            'graphiti_core.graphiti.create_entity_edge_embeddings',
            new=AsyncMock(),
        ),
        patch(
            'graphiti_core.graphiti.create_entity_node_embeddings',
            new=AsyncMock(),
        ),
        patch(
            'graphiti_core.graphiti.add_nodes_and_edges_bulk',
            new=AsyncMock(),
        ),
    ):
        result = await graphiti.add_triplet(source, edge, target, episode=caller_episode)

    if exact_match:
        llm_client.generate_response.assert_not_called()
    else:
        llm_client.generate_response.assert_awaited_once()
    return result, stored_edge


@pytest.mark.asyncio
@pytest.mark.parametrize('exact_match', [True, False], ids=['exact', 'llm-duplicate'])
async def test_add_triplet_synthetic_context_is_not_persisted_as_provenance(exact_match):
    result, stored_edge = await _run_add_triplet(exact_match=exact_match)

    assert result.edges[0] is stored_edge
    assert stored_edge.episodes == ['existing-episode']


@pytest.mark.asyncio
@pytest.mark.parametrize('exact_match', [True, False], ids=['exact', 'llm-duplicate'])
async def test_add_triplet_keeps_caller_edge_episodes_without_synthetic_context(exact_match):
    result, stored_edge = await _run_add_triplet(
        exact_match=exact_match,
        edge_episodes=['caller-edge-episode'],
    )

    assert result.edges[0] is stored_edge
    assert stored_edge.episodes == ['existing-episode', 'caller-edge-episode']


@pytest.mark.asyncio
@pytest.mark.parametrize('exact_match', [True, False], ids=['exact', 'llm-duplicate'])
async def test_add_triplet_explicit_caller_episode_remains_provenance(exact_match):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    caller_episode = EpisodicNode(
        uuid='caller-episode',
        name='',
        group_id=GROUP_ID,
        source=EpisodeType.text,
        source_description='',
        content='',
        valid_at=now,
        created_at=now,
    )

    result, stored_edge = await _run_add_triplet(
        exact_match=exact_match,
        edge_episodes=['caller-edge-episode'],
        caller_episode=caller_episode,
    )

    assert result.edges[0] is stored_edge
    assert stored_edge.episodes == [
        'existing-episode',
        'caller-edge-episode',
        'caller-episode',
    ]
