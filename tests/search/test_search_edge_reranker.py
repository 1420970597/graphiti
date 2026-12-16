from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest

import graphiti_core.search.search as search_module
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge
from graphiti_core.search.search import edge_search
from graphiti_core.search.search_config import EdgeSearchConfig, Reranker, SearchMethod
from graphiti_core.search.search_filters import SearchFilters


@pytest.mark.asyncio
async def test_cross_encoder_keeps_edges_with_duplicate_facts(monkeypatch):
    fact = 'The same fact appears on two distinct graph edges.'
    edges = [
        EntityEdge(
            uuid='edge-1',
            source_node_uuid='source-1',
            target_node_uuid='target-1',
            name='RELATED_TO',
            fact=fact,
            group_id='test-group',
            created_at=datetime.now(),
        ),
        EntityEdge(
            uuid='edge-2',
            source_node_uuid='source-2',
            target_node_uuid='target-2',
            name='RELATED_TO',
            fact=fact,
            group_id='test-group',
            created_at=datetime.now(),
        ),
    ]
    monkeypatch.setattr(search_module, 'edge_fulltext_search', AsyncMock(return_value=edges))
    cross_encoder = Mock(spec=CrossEncoderClient)
    cross_encoder.rank = AsyncMock(return_value=[(fact, 0.9)])

    results, scores = await edge_search(
        driver=Mock(),
        cross_encoder=cross_encoder,
        query='query',
        query_vector=[],
        group_ids=['test-group'],
        config=EdgeSearchConfig(
            search_methods=[SearchMethod.bm25],
            reranker=Reranker.cross_encoder,
        ),
        search_filter=SearchFilters(),
        limit=10,
    )

    assert [edge.uuid for edge in results] == ['edge-1', 'edge-2']
    assert scores == [0.9, 0.9]
    cross_encoder.rank.assert_awaited_once_with('query', [fact])
