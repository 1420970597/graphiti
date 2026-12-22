"""Real Neo4j behavior for the opt-in fulltext candidate limit.

The default (no cap) must keep every legal hit after scope/search filtering and
must keep the deterministic score/UUID ordering. An explicit cap may truncate
hits, but it is applied inside the Lucene query, so it can never widen the
authorized group scope.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any, LiteralString
from uuid import uuid4

import pytest

from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv('DISABLE_NEO4J') is not None, reason='Neo4j is disabled'),
]

TERM = 'candidatelimittestterm'
NOISE_TERM = ' '.join([TERM] * 25)
FOREIGN_TERM = ' '.join([TERM] * 50)
NOISE_COUNT = 20
LEGAL_COUNT = 5
INSERTION_ORDER = (4, 1, 5, 2, 3)


def _prefix() -> str:
    return f'{uuid4().hex[:8]}-2222-4222-8222-'


def _uu(prefix: str, i: int) -> str:
    return f'{prefix}{i:012d}'


async def _run(driver: Neo4jDriver, cypher: LiteralString, **params: Any) -> list[dict[str, Any]]:
    result = await driver.execute_query(cypher, **params)
    return [record.data() for record in result.records]


async def _cleanup(driver: Neo4jDriver, groups: list[str]) -> None:
    await _run(
        driver,
        """
        MATCH ()-[r]->()
        WHERE r.group_id IN $groups
        DELETE r
        """,
        groups=groups,
    )
    await _run(
        driver,
        """
        MATCH (n)
        WHERE n.group_id IN $groups
        DETACH DELETE n
        """,
        groups=groups,
    )


@pytest.fixture
async def neo4j_candidate_data() -> AsyncIterator[dict[str, Any]]:
    driver = Neo4jDriver(
        uri=os.getenv('NEO4J_URI', 'bolt://localhost:7687'),
        user=os.getenv('NEO4J_USER', 'neo4j'),
        password=os.getenv('NEO4J_PASSWORD', 'test'),
    )
    group = f'candidate-int-{uuid4().hex}'
    other_group = f'{group}-other'
    groups = [group, other_group]
    try:
        init_task = getattr(driver, '_init_task', None)
        if init_task is not None:
            await init_task
        for _ in range(120):
            pending = await _run(
                driver,
                "SHOW INDEXES YIELD state WHERE state <> 'ONLINE' RETURN count(*) AS c",
            )
            if pending[0]['c'] == 0:
                break
            await asyncio.sleep(0.25)
        else:
            raise RuntimeError('indexes did not become ONLINE')

        ent_noise = _prefix()
        ent_legal = _prefix()
        ent_other = _prefix()
        edge_noise = _prefix()
        edge_legal = _prefix()
        edge_other = _prefix()

        # Higher-scoring noise nodes that the node-label filter removes.
        for i in range(1, NOISE_COUNT + 1):
            await _run(
                driver,
                """
                MERGE (n:Entity {uuid: $uuid})
                SET n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                """,
                uuid=_uu(ent_noise, i),
                term=NOISE_TERM,
                group=group,
            )

        # Even higher-scoring foreign nodes in another group. They are legal
        # for the label filter, so a leaked index query would return them.
        for i in range(1, NOISE_COUNT + 1):
            await _run(
                driver,
                """
                MERGE (n:Entity {uuid: $uuid})
                SET n:Allowed,
                    n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                """,
                uuid=_uu(ent_other, i),
                term=FOREIGN_TERM,
                group=other_group,
            )

        # Legal target nodes with lower, equal scores, inserted out of order.
        for i in INSERTION_ORDER:
            await _run(
                driver,
                """
                MERGE (n:Entity {uuid: $uuid})
                SET n:Allowed,
                    n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                """,
                uuid=_uu(ent_legal, i),
                term=TERM,
                group=group,
            )

        # Two entity endpoints so the edge index has RELATES_TO endpoints.
        for endpoint in ('src', 'dst'):
            for endpoint_group in groups:
                await _run(
                    driver,
                    """
                    MERGE (n:Entity {uuid: $uuid})
                    SET n.name = $uuid,
                        n.summary = $uuid,
                        n.group_id = $group,
                        n.created_at = datetime('2026-01-01T00:00:00Z')
                    """,
                    uuid=f'{endpoint}-{endpoint_group}',
                    group=endpoint_group,
                )
        src = f'src-{group}'
        dst = f'dst-{group}'

        # Higher-scoring noise edges removed by the edge-type filter.
        for i in range(1, NOISE_COUNT + 1):
            await _run(
                driver,
                """
                MATCH (n:Entity {uuid: $src}), (m:Entity {uuid: $dst})
                MERGE (n)-[e:RELATES_TO {uuid: $uuid}]->(m)
                SET e.group_id = $group,
                    e.name = 'NOISE_TYPE',
                    e.fact = $term,
                    e.episodes = [],
                    e.created_at = datetime('2026-01-01T00:00:00Z'),
                    e.valid_at = datetime('2026-01-01T00:00:00Z'),
                    e.expired_at = datetime('2026-01-01T00:00:00Z'),
                    e.invalid_at = datetime('2026-01-01T00:00:00Z'),
                    e.reference_time = datetime('2026-01-01T00:00:00Z')
                """,
                src=src,
                dst=dst,
                uuid=_uu(edge_noise, i),
                term=NOISE_TERM,
                group=group,
            )

        # Even higher-scoring foreign edges in another group, of the legal type
        # so that a leaked index query would return them.
        for i in range(1, NOISE_COUNT + 1):
            await _run(
                driver,
                """
                MATCH (n:Entity {uuid: $src}), (m:Entity {uuid: $dst})
                MERGE (n)-[e:RELATES_TO {uuid: $uuid}]->(m)
                SET e.group_id = $group,
                    e.name = 'LEGAL_TYPE',
                    e.fact = $term,
                    e.episodes = [],
                    e.created_at = datetime('2026-01-01T00:00:00Z'),
                    e.valid_at = datetime('2026-01-01T00:00:00Z'),
                    e.expired_at = datetime('2026-01-01T00:00:00Z'),
                    e.invalid_at = datetime('2026-01-01T00:00:00Z'),
                    e.reference_time = datetime('2026-01-01T00:00:00Z')
                """,
                src=f'src-{other_group}',
                dst=f'dst-{other_group}',
                uuid=_uu(edge_other, i),
                term=FOREIGN_TERM,
                group=other_group,
            )

        # Legal target edges with lower, equal scores, inserted out of order.
        for i in INSERTION_ORDER:
            await _run(
                driver,
                """
                MATCH (n:Entity {uuid: $src}), (m:Entity {uuid: $dst})
                MERGE (n)-[e:RELATES_TO {uuid: $uuid}]->(m)
                SET e.group_id = $group,
                    e.name = 'LEGAL_TYPE',
                    e.fact = $term,
                    e.episodes = [],
                    e.created_at = datetime('2026-01-01T00:00:00Z'),
                    e.valid_at = datetime('2026-01-01T00:00:00Z'),
                    e.expired_at = datetime('2026-01-01T00:00:00Z'),
                    e.invalid_at = datetime('2026-01-01T00:00:00Z'),
                    e.reference_time = datetime('2026-01-01T00:00:00Z')
                """,
                src=src,
                dst=dst,
                uuid=_uu(edge_legal, i),
                term=TERM,
                group=group,
            )

        yield {
            'driver': driver,
            'group': group,
            'other_group': other_group,
            'expected': {
                'node_fulltext': [_uu(ent_legal, i) for i in sorted(INSERTION_ORDER)],
                'edge_fulltext': [_uu(edge_legal, i) for i in sorted(INSERTION_ORDER)],
            },
        }
    finally:
        try:
            await _cleanup(driver, groups)
        finally:
            await driver.close()


async def _node_search(
    driver: Neo4jDriver,
    group: str,
    limit: int,
) -> list[Any]:
    return await driver.search_ops.node_fulltext_search(
        driver,
        TERM,
        SearchFilters(node_labels=['Allowed']),
        group_ids=[group],
        limit=limit,
    )


async def _edge_search(
    driver: Neo4jDriver,
    group: str,
    limit: int,
) -> list[Any]:
    return await driver.search_ops.edge_fulltext_search(
        driver,
        TERM,
        SearchFilters(edge_types=['LEGAL_TYPE']),
        group_ids=[group],
        limit=limit,
    )


async def test_default_keeps_all_filtered_hits_and_ordering(
    neo4j_candidate_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, raising=False)
    driver: Neo4jDriver = neo4j_candidate_data['driver']
    group: str = neo4j_candidate_data['group']
    expected: dict[str, list[str]] = neo4j_candidate_data['expected']

    assert [n.uuid for n in await _node_search(driver, group, LEGAL_COUNT)] == expected[
        'node_fulltext'
    ]
    assert [e.uuid for e in await _edge_search(driver, group, LEGAL_COUNT)] == expected[
        'edge_fulltext'
    ]

    # The boundary limit keeps the first UUID-ordered legal hits.
    assert [n.uuid for n in await _node_search(driver, group, 2)] == expected['node_fulltext'][:2]
    assert [e.uuid for e in await _edge_search(driver, group, 2)] == expected['edge_fulltext'][:2]


async def test_explicit_candidate_limit_is_lossy_on_purpose(
    neo4j_candidate_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    driver: Neo4jDriver = neo4j_candidate_data['driver']
    group: str = neo4j_candidate_data['group']

    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, str(NOISE_COUNT // 2))
    # Every top hit is filtered out, so the documented tradeoff returns fewer
    # legal results even though the default search finds them all.
    assert await _node_search(driver, group, LEGAL_COUNT) == []
    assert await _edge_search(driver, group, LEGAL_COUNT) == []

    # A cap above the noise floor restores the exact default result.
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, '1000')
    expected: dict[str, list[str]] = neo4j_candidate_data['expected']
    assert [n.uuid for n in await _node_search(driver, group, LEGAL_COUNT)] == expected[
        'node_fulltext'
    ]
    assert [e.uuid for e in await _edge_search(driver, group, LEGAL_COUNT)] == expected[
        'edge_fulltext'
    ]


async def test_candidate_limit_stays_inside_the_authorized_group(
    neo4j_candidate_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    driver: Neo4jDriver = neo4j_candidate_data['driver']
    group: str = neo4j_candidate_data['group']
    other_group: str = neo4j_candidate_data['other_group']

    # Foreign hits outscore every authorized hit. With a tiny cap, a leaked
    # group scope would return foreign records instead of nothing.
    monkeypatch.setenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, str(LEGAL_COUNT))
    assert await _node_search(driver, group, LEGAL_COUNT) == []
    assert await _edge_search(driver, group, LEGAL_COUNT) == []

    # The same cap applies to the other group's own hits.
    foreign_nodes = await _node_search(driver, other_group, LEGAL_COUNT)
    assert len(foreign_nodes) == LEGAL_COUNT
    assert all(n.group_id == other_group for n in foreign_nodes)
    foreign_edges = await _edge_search(driver, other_group, LEGAL_COUNT)
    assert len(foreign_edges) == LEGAL_COUNT
    assert all(e.group_id == other_group for e in foreign_edges)

    # Without a cap the authorized group still returns all legal hits.
    monkeypatch.delenv(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, raising=False)
    expected: dict[str, list[str]] = neo4j_candidate_data['expected']
    assert [n.uuid for n in await _node_search(driver, group, LEGAL_COUNT)] == expected[
        'node_fulltext'
    ]
    assert [e.uuid for e in await _edge_search(driver, group, LEGAL_COUNT)] == expected[
        'edge_fulltext'
    ]
