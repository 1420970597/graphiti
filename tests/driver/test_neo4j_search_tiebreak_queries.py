"""Neo4j search query tie-break contract without a live database.

Every Neo4j fulltext and cosine query must filter first, sort by score
descending and then by the result's unique UUID ascending, and apply the final
LIMIT in the database. Neo4j fulltext queries must use the node, relationship,
and endpoints yielded by the index directly instead of pre-limiting the index
or re-matching by UUID. Other providers keep their existing query shape.
"""

import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.graph_queries import get_nodes_query, get_relationships_query
from graphiti_core.search.search_filters import SearchFilters


class RecordingExecutor:
    def __init__(self, provider: GraphProvider = GraphProvider.NEO4J):
        self.provider = provider
        self.cypher_query = ''
        self.params: dict[str, Any] = {}

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = 128,
    ) -> str:
        return query

    async def execute_query(self, cypher_query_: str, **kwargs: Any):
        self.cypher_query = cypher_query_
        self.params = kwargs
        return [], None, None


SEARCH_CASES = (
    ('node_fulltext', 'n', 'fulltext'),
    ('node_similarity', 'n', 'cosine'),
    ('edge_fulltext', 'e', 'fulltext'),
    ('edge_similarity', 'e', 'cosine'),
    ('episode_fulltext', 'e', 'fulltext'),
    ('community_fulltext', 'c', 'fulltext'),
    ('community_similarity', 'c', 'cosine'),
)


async def run_search_case(
    executor: RecordingExecutor,
    search_kind: str,
    limit: int = 7,
) -> None:
    ops = SearchOperations()
    node_filter = SearchFilters(node_labels=['Entity'])
    edge_filter = SearchFilters(edge_types=['WORKS_AT'])
    group_ids = ['group-a']

    if search_kind == 'node_fulltext':
        await ops.node_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            node_filter,
            group_ids=group_ids,
            limit=limit,
        )
    elif search_kind == 'node_similarity':
        await ops.node_similarity_search(
            executor,  # type: ignore[arg-type]
            [0.1, 0.2],
            node_filter,
            group_ids=group_ids,
            limit=limit,
            min_score=0.5,
        )
    elif search_kind == 'edge_fulltext':
        await ops.edge_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            edge_filter,
            group_ids=group_ids,
            limit=limit,
        )
    elif search_kind == 'edge_similarity':
        await ops.edge_similarity_search(
            executor,  # type: ignore[arg-type]
            [0.1, 0.2],
            edge_filter,
            group_ids=group_ids,
            limit=limit,
            min_score=0.5,
        )
    elif search_kind == 'episode_fulltext':
        await ops.episode_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            group_ids=group_ids,
            limit=limit,
        )
    elif search_kind == 'community_fulltext':
        await ops.community_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            group_ids=group_ids,
            limit=limit,
        )
    elif search_kind == 'community_similarity':
        await ops.community_similarity_search(
            executor,  # type: ignore[arg-type]
            [0.1, 0.2],
            group_ids=group_ids,
            limit=limit,
            min_score=0.5,
        )
    else:
        raise AssertionError(f'unknown search kind: {search_kind}')


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable', 'method'), SEARCH_CASES)
async def test_neo4j_search_orders_score_then_uuid_before_limit(
    search_kind: str,
    uuid_variable: str,
    method: str,
):
    executor = RecordingExecutor()
    limit = 7

    await run_search_case(executor, search_kind, limit=limit)

    query = executor.cypher_query
    assert re.search(
        rf'ORDER BY score DESC, {uuid_variable}\.uuid ASC\s+LIMIT \$limit',
        query,
    )
    assert query.count('LIMIT $limit') == 1
    assert executor.params['limit'] == limit

    if method == 'fulltext':
        # The index procedure must not cut off hits before filtering/sorting.
        assert query.count('{limit: $limit}') == 0
        assert re.search(
            r'CALL db\.index\.fulltext\.query(?:Nodes|Relationships)\("[^"]+", \$query\)',
            query,
        )
    else:
        assert query.count('vector.similarity.cosine') == 1
        assert 'WHERE score > $min_score' in query
        assert executor.params['min_score'] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable', 'method'), SEARCH_CASES)
async def test_neo4j_search_tie_break_preserves_group_and_search_filters(
    search_kind: str,
    uuid_variable: str,
    method: str,
):
    del uuid_variable
    executor = RecordingExecutor()

    await run_search_case(executor, search_kind)

    query = executor.cypher_query
    assert executor.params['group_ids'] == ['group-a']
    if search_kind.startswith('node_'):
        filters = ['n.group_id IN $group_ids', 'n:Entity']
    elif search_kind.startswith('edge_'):
        filters = [
            'n:Entity',
            'm:Entity',
            'e.name in $edge_types',
            'e.group_id IN $group_ids',
        ]
    elif search_kind.startswith('episode_'):
        filters = ['e.group_id IN $group_ids']
        if method == 'fulltext':
            filters.append('e:Episodic')
    else:
        filters = ['c.group_id IN $group_ids']
    order_position = query.index('ORDER BY score DESC')
    limit_position = query.index('LIMIT $limit')
    for marker in filters:
        assert marker in query
        assert query.index(marker) < order_position
    assert order_position < limit_position
    if method == 'fulltext':
        assert 'db.index.fulltext.query' in query
    else:
        assert 'vector.similarity.cosine' in query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('search_kind', 'yield_clause'),
    (
        ('node_fulltext', 'YIELD node AS n, score'),
        ('edge_fulltext', 'YIELD relationship AS e, score'),
        ('episode_fulltext', 'YIELD node AS e, score'),
        ('community_fulltext', 'YIELD node AS c, score'),
    ),
)
async def test_neo4j_fulltext_uses_index_yield_without_rematch_or_index_limit(
    search_kind: str,
    yield_clause: str,
):
    executor = RecordingExecutor()

    await run_search_case(executor, search_kind, limit=10)

    query = executor.cypher_query
    assert yield_clause in query
    assert '{limit: $limit}' not in query
    # No UUID re-match or full graph scan by uuid is needed; the index already
    # yielded the exact node or relationship.
    assert 'MATCH' not in query
    assert 'RELATES_TO {uuid:' not in query
    assert 'e.uuid = episode.uuid' not in query
    if search_kind == 'edge_fulltext':
        assert 'startNode(e) AS n' in query
        assert 'endNode(e) AS m' in query
        assert 'n:Entity' in query
        assert 'm:Entity' in query
    if search_kind == 'episode_fulltext':
        assert 'e:Episodic' in query
    assert query.count('LIMIT $limit') == 1
    assert executor.params['limit'] == 10


def test_neo4j_fulltext_helpers_omit_index_limit_only_for_neo4j():
    assert (
        get_nodes_query('node_name_and_summary', '$query', GraphProvider.NEO4J)
        == 'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query)'
    )
    assert (
        get_relationships_query('edge_name_and_fact', GraphProvider.NEO4J)
        == 'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query)'
    )

    # Other providers retain their existing procedure arguments.
    assert (
        get_nodes_query('node_name_and_summary', '$query', GraphProvider.FALKORDB)
        == "CALL db.idx.fulltext.queryNodes('Entity', $query)"
    )
    assert (
        get_nodes_query('node_name_and_summary', '$query', GraphProvider.RELATE)
        == 'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query)\n'
    )
    assert get_nodes_query('node_name_and_summary', '$query', GraphProvider.NEPTUNE) == (
        'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query, {limit: $limit})'
    )
    assert (
        get_relationships_query('edge_name_and_fact', GraphProvider.FALKORDB)
        == "CALL db.idx.fulltext.queryRelationships('RELATES_TO', $query)"
    )
    assert (
        get_relationships_query('edge_name_and_fact', GraphProvider.RELATE)
        == 'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query)\n'
    )
    assert get_relationships_query('edge_name_and_fact', GraphProvider.NEPTUNE) == (
        'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query, {limit: $limit})'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable', 'method'), SEARCH_CASES)
async def test_falkordb_search_keeps_existing_score_only_order(
    search_kind: str,
    uuid_variable: str,
    method: str,
):
    del uuid_variable, method
    executor = RecordingExecutor(provider=GraphProvider.FALKORDB)

    await run_search_case(executor, search_kind)

    query = executor.cypher_query
    assert re.search(r'ORDER BY score DESC\s+LIMIT \$limit', query)
    assert '.uuid ASC' not in query


@pytest.mark.asyncio
async def test_neo4j_driver_search_ops_uses_deterministic_query():
    mock_client = MagicMock()
    mock_client.execute_query = AsyncMock(return_value=([], None, None))
    mock_client.close = AsyncMock()

    with (
        patch(
            'graphiti_core.driver.neo4j_driver.AsyncGraphDatabase.driver',
            return_value=mock_client,
        ),
        patch.object(Neo4jDriver, 'build_indices_and_constraints', new_callable=AsyncMock),
    ):
        driver = Neo4jDriver(uri='bolt://x', user='u', password='p')

    if driver._init_task is not None:
        driver._init_task.cancel()

    try:
        await driver.search_ops.edge_fulltext_search(
            driver,
            'anything',
            SearchFilters(),
            group_ids=['group-a'],
            limit=4,
        )
    finally:
        await driver.close()

    cypher = mock_client.execute_query.await_args.args[0]
    assert re.search(
        r'ORDER BY score DESC, e\.uuid ASC\s+LIMIT \$limit',
        cypher,
    )
    assert '{limit: $limit}' not in cypher
    assert 'RELATES_TO {uuid:' not in cypher
