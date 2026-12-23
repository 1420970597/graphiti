"""Neo4j fulltext candidate-limit contract without a live database.

The default is unbounded: every index hit stays available to the Cypher-level
scope/search filters and the deterministic score/UUID ordering. An explicit
``GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT`` opts into an index-level cap, and
only Neo4j queries change. Other providers keep their existing call shape.
"""

from typing import Any

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.graph_queries import get_nodes_query, get_relationships_query
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import (
    NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV,
    neo4j_fulltext_candidate_limit,
)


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


FULLTEXT_CASES = (
    ('node_fulltext', 'n'),
    ('edge_fulltext', 'e'),
    ('episode_fulltext', 'e'),
    ('community_fulltext', 'c'),
)


async def run_fulltext_case(
    executor: RecordingExecutor,
    search_kind: str,
    limit: int = 7,
) -> None:
    ops = SearchOperations()
    group_ids = ['group-a']

    if search_kind == 'node_fulltext':
        await ops.node_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            SearchFilters(node_labels=['Entity']),
            group_ids=group_ids,
            limit=limit,
        )
    elif search_kind == 'edge_fulltext':
        await ops.edge_fulltext_search(
            executor,  # type: ignore[arg-type]
            'query',
            SearchFilters(edge_types=['WORKS_AT']),
            group_ids=group_ids,
            limit=limit,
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
    else:
        raise AssertionError(f'unknown fulltext kind: {search_kind}')


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable'), FULLTEXT_CASES)
async def test_neo4j_fulltext_is_unbounded_by_default(
    search_kind: str,
    uuid_variable: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, raising=False)
    executor = RecordingExecutor()

    await run_fulltext_case(executor, search_kind)

    query = executor.cypher_query
    assert '{limit:' not in query
    assert 'fulltext_candidate_limit' not in executor.params
    # The exact post-filter contract is unchanged: filter, order, then limit.
    assert f'ORDER BY score DESC, {uuid_variable}.uuid ASC' in query
    assert query.count('LIMIT $limit') == 1
    assert executor.params['limit'] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable'), FULLTEXT_CASES)
async def test_neo4j_fulltext_uses_explicit_candidate_limit(
    search_kind: str,
    uuid_variable: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, '500')
    executor = RecordingExecutor()

    await run_fulltext_case(executor, search_kind)

    query = executor.cypher_query
    assert '{limit: $fulltext_candidate_limit}' in query
    assert executor.params['fulltext_candidate_limit'] == 500
    # The cap bounds index hits only; the final result limit is unchanged.
    assert f'ORDER BY score DESC, {uuid_variable}.uuid ASC' in query
    assert query.count('LIMIT $limit') == 1
    assert executor.params['limit'] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable'), FULLTEXT_CASES)
async def test_candidate_limit_does_not_change_falkordb_queries(
    search_kind: str,
    uuid_variable: str,
    monkeypatch: pytest.MonkeyPatch,
):
    del uuid_variable
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, '500')
    executor = RecordingExecutor(provider=GraphProvider.FALKORDB)

    await run_fulltext_case(executor, search_kind)

    query = executor.cypher_query
    assert 'fulltext_candidate_limit' not in query
    assert 'fulltext_candidate_limit' not in executor.params
    assert 'db.idx.fulltext' in query


@pytest.mark.asyncio
async def test_candidate_limit_does_not_change_relate_queries(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, '500')
    executor = RecordingExecutor(provider=GraphProvider.RELATE)

    await run_fulltext_case(executor, 'node_fulltext')

    assert 'fulltext_candidate_limit' not in executor.cypher_query
    assert 'fulltext_candidate_limit' not in executor.params


@pytest.mark.parametrize('raw', ('', '0', '-1', 'many', '2147483647', '9223372036854775808'))
def test_invalid_candidate_limit_keeps_exact_default(
    raw: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, raw)

    assert neo4j_fulltext_candidate_limit() is None


@pytest.mark.parametrize('limit', (1, 2500, 2_147_483_646))
def test_candidate_limit_reads_positive_integer(limit: int, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, str(limit))

    assert neo4j_fulltext_candidate_limit() == limit


@pytest.mark.asyncio
@pytest.mark.parametrize(('search_kind', 'uuid_variable'), FULLTEXT_CASES)
async def test_group_scope_stays_in_the_index_query_with_a_cap(
    search_kind: str,
    uuid_variable: str,
    monkeypatch: pytest.MonkeyPatch,
):
    del uuid_variable
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, '500')
    executor = RecordingExecutor()

    await run_fulltext_case(executor, search_kind)

    # The cap applies inside the authorized group, because the group clause is
    # part of the Lucene query rather than a post-YIELD filter.
    assert executor.params['query'].startswith('(group_id:"group-a") AND')
    assert executor.params['group_ids'] == ['group-a']


def test_fulltext_query_builders_only_add_the_index_limit_on_opt_in():
    assert (
        get_nodes_query('node_name_and_summary', '$query', GraphProvider.NEO4J)
        == 'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query)'
    )
    assert (
        get_nodes_query(
            'node_name_and_summary',
            '$query',
            GraphProvider.NEO4J,
            index_limit='$fulltext_candidate_limit',
        )
        == 'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query, '
        '{limit: $fulltext_candidate_limit})'
    )
    assert (
        get_relationships_query('edge_name_and_fact', GraphProvider.NEO4J)
        == 'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query)'
    )
    assert (
        get_relationships_query(
            'edge_name_and_fact',
            GraphProvider.NEO4J,
            index_limit='$fulltext_candidate_limit',
        )
        == 'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query, '
        '{limit: $fulltext_candidate_limit})'
    )
    # Other providers ignore the Neo4j-only index limit argument.
    assert (
        get_nodes_query(
            'node_name_and_summary',
            '$query',
            GraphProvider.FALKORDB,
            index_limit='$fulltext_candidate_limit',
        )
        == "CALL db.idx.fulltext.queryNodes('Entity', $query)"
    )
    assert (
        get_nodes_query(
            'node_name_and_summary',
            '$query',
            GraphProvider.NEPTUNE,
            index_limit='$fulltext_candidate_limit',
        )
        == 'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query, {limit: $limit})'
    )
