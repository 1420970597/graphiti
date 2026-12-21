"""Real Neo4j tie-break and filtering regression for search operations.

Equal-score fulltext hits must be filtered before ordering and the final
database-side LIMIT. Higher-scoring records from another group or removed by
a search filter must not consume top-k slots that belong to legal records.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest

from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import fulltext_query

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv('DISABLE_NEO4J') is not None, reason='Neo4j is disabled'),
]

TERM = 'filtertiebreakterm'
NOISE_TERM = ' '.join([TERM] * 25)
VEC_LEGAL = [0.8, 0.6, 0.0, 0.0]
VEC_NOISE = [1.0, 0.0, 0.0, 0.0]
INSERTION_ORDER = (4, 1, 3, 2)


def _prefix() -> str:
    return f'{uuid4().hex[:8]}-1111-4111-8111-'


def _uu(prefix: str, i: int) -> str:
    return f'{prefix}{i:012d}'


async def _run(driver: Neo4jDriver, cypher: str, **params: Any) -> list[dict[str, Any]]:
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
async def neo4j_tiebreak_data() -> AsyncIterator[dict[str, Any]]:
    driver = Neo4jDriver(
        uri=os.getenv('NEO4J_URI', 'bolt://localhost:7687'),
        user=os.getenv('NEO4J_USER', 'neo4j'),
        password=os.getenv('NEO4J_PASSWORD', 'test'),
    )
    group = f'tiebreak-int-{uuid4().hex}'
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

        ent_target = _prefix()
        ent_noise = _prefix()
        ent_other = _prefix()
        comm_target = _prefix()
        comm_other = _prefix()
        ep_target = _prefix()
        ep_other = _prefix()
        edge_target = _prefix()
        edge_noise = _prefix()
        edge_other = _prefix()

        # Higher-scoring records that the search filter removes, inserted first.
        for i in (1, 2, 3, 4):
            await _run(
                driver,
                """
                MERGE (n:Entity {uuid: $uuid})
                SET n:Filtered,
                    n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                WITH n CALL db.create.setNodeVectorProperty(n, 'name_embedding', $vec)
                """,
                uuid=_uu(ent_noise, i),
                term=NOISE_TERM,
                group=group,
                vec=VEC_NOISE,
            )

        # Higher-scoring equal records in another group, inserted first.
        for i in (1, 2, 3, 4):
            await _run(
                driver,
                """
                MERGE (n:Entity {uuid: $uuid})
                SET n:Allowed,
                    n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                WITH n CALL db.create.setNodeVectorProperty(n, 'name_embedding', $vec)
                """,
                uuid=_uu(ent_other, i),
                term=NOISE_TERM,
                group=other_group,
                vec=VEC_NOISE,
            )
            await _run(
                driver,
                """
                MERGE (n:Community {uuid: $uuid})
                SET n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                WITH n CALL db.create.setNodeVectorProperty(n, 'name_embedding', $vec)
                """,
                uuid=_uu(comm_other, i),
                term=NOISE_TERM,
                group=other_group,
                vec=VEC_NOISE,
            )
            await _run(
                driver,
                """
                MERGE (e:Episodic {uuid: $uuid})
                SET e.name = $term,
                    e.group_id = $group,
                    e.content = $term,
                    e.source = 'text',
                    e.source_description = $term,
                    e.created_at = datetime('2026-01-01T00:00:00Z'),
                    e.valid_at = datetime('2026-01-01T00:00:00Z'),
                    e.entity_edges = [],
                    e.episode_metadata = '{}'
                """,
                uuid=_uu(ep_other, i),
                term=NOISE_TERM,
                group=other_group,
            )

        # Legal target records with lower, equal scores, inserted non-sorted.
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
                WITH n CALL db.create.setNodeVectorProperty(n, 'name_embedding', $vec)
                """,
                uuid=_uu(ent_target, i),
                term=TERM,
                group=group,
                vec=VEC_LEGAL,
            )
            await _run(
                driver,
                """
                MERGE (n:Community {uuid: $uuid})
                SET n.name = $term,
                    n.summary = $term,
                    n.group_id = $group,
                    n.created_at = datetime('2026-01-01T00:00:00Z')
                WITH n CALL db.create.setNodeVectorProperty(n, 'name_embedding', $vec)
                """,
                uuid=_uu(comm_target, i),
                term=TERM,
                group=group,
                vec=VEC_LEGAL,
            )
            await _run(
                driver,
                """
                MERGE (e:Episodic {uuid: $uuid})
                SET e.name = $term,
                    e.group_id = $group,
                    e.content = $term,
                    e.source = 'text',
                    e.source_description = $term,
                    e.created_at = datetime('2026-01-01T00:00:00Z'),
                    e.valid_at = datetime('2026-01-01T00:00:00Z'),
                    e.entity_edges = [],
                    e.episode_metadata = '{}'
                """,
                uuid=_uu(ep_target, i),
                term=TERM,
                group=group,
            )

        # Higher-scoring filtered noise edges and foreign edges, inserted first.
        for i in (1, 2, 3, 4):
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
                WITH e CALL db.create.setRelationshipVectorProperty(e, 'fact_embedding', $vec)
                """,
                src=_uu(ent_target, 1),
                dst=_uu(ent_target, 2),
                uuid=_uu(edge_noise, i),
                group=group,
                term=NOISE_TERM,
                vec=VEC_NOISE,
            )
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
                WITH e CALL db.create.setRelationshipVectorProperty(e, 'fact_embedding', $vec)
                """,
                src=_uu(ent_target, 1),
                dst=_uu(ent_target, 2),
                uuid=_uu(edge_other, i),
                group=other_group,
                term=NOISE_TERM,
                vec=VEC_NOISE,
            )

        # Legal target edges inserted in non-sorted UUID order.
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
                    e.valid_at = datetime('2026-06-01T00:00:00Z'),
                    e.expired_at = datetime('2026-01-01T00:00:00Z'),
                    e.invalid_at = datetime('2026-01-01T00:00:00Z'),
                    e.reference_time = datetime('2026-01-01T00:00:00Z')
                WITH e CALL db.create.setRelationshipVectorProperty(e, 'fact_embedding', $vec)
                """,
                src=_uu(ent_target, 1),
                dst=_uu(ent_target, 2),
                uuid=_uu(edge_target, i),
                group=group,
                term=TERM,
                vec=VEC_LEGAL,
            )

        yield {
            'driver': driver,
            'group': group,
            'expected': {
                'node_fulltext': [_uu(ent_target, i) for i in (1, 2, 3, 4)],
                'node_cosine': [_uu(ent_target, i) for i in (1, 2, 3, 4)],
                'edge_fulltext': [_uu(edge_target, i) for i in (1, 2, 3, 4)],
                'edge_cosine': [_uu(edge_target, i) for i in (1, 2, 3, 4)],
                'episode_fulltext': [_uu(ep_target, i) for i in (1, 2, 3, 4)],
                'community_fulltext': [_uu(comm_target, i) for i in (1, 2, 3, 4)],
                'community_cosine': [_uu(comm_target, i) for i in (1, 2, 3, 4)],
            },
        }
    finally:
        try:
            await _cleanup(driver, groups)
        finally:
            await driver.close()


async def _call_search(
    driver: Neo4jDriver,
    group: str,
    kind: str,
    limit: int,
) -> list[Any]:
    ops = driver.search_ops
    node_filter = SearchFilters(node_labels=['Allowed'])
    edge_filter = SearchFilters(edge_types=['LEGAL_TYPE'])
    if kind == 'node_fulltext':
        return await ops.node_fulltext_search(
            driver, TERM, node_filter, group_ids=[group], limit=limit
        )
    if kind == 'node_cosine':
        return await ops.node_similarity_search(
            driver,
            VEC_LEGAL,
            node_filter,
            group_ids=[group],
            limit=limit,
            min_score=0.5,
        )
    if kind == 'edge_fulltext':
        return await ops.edge_fulltext_search(
            driver, TERM, edge_filter, group_ids=[group], limit=limit
        )
    if kind == 'edge_cosine':
        return await ops.edge_similarity_search(
            driver,
            VEC_LEGAL,
            edge_filter,
            group_ids=[group],
            limit=limit,
            min_score=0.5,
        )
    if kind == 'episode_fulltext':
        return await ops.episode_fulltext_search(driver, TERM, group_ids=[group], limit=limit)
    if kind == 'community_fulltext':
        return await ops.community_fulltext_search(driver, TERM, group_ids=[group], limit=limit)
    if kind == 'community_cosine':
        return await ops.community_similarity_search(
            driver,
            VEC_LEGAL,
            group_ids=[group],
            limit=limit,
            min_score=0.5,
        )
    raise AssertionError(f'unknown search kind: {kind}')


async def test_neo4j_search_filters_before_tie_break_and_limit(
    neo4j_tiebreak_data: dict[str, Any],
):
    driver: Neo4jDriver = neo4j_tiebreak_data['driver']
    group: str = neo4j_tiebreak_data['group']
    expected_by_kind: dict[str, list[str]] = neo4j_tiebreak_data['expected']

    # The Lucene query also stays scoped to the requested group.
    assert fulltext_query(TERM, [group], driver).startswith(f'(group_id:"{group}")')

    for kind, expected in expected_by_kind.items():
        for _ in range(3):
            full = [obj.uuid for obj in await _call_search(driver, group, kind, 4)]
            assert full == expected, kind
            boundary = [obj.uuid for obj in await _call_search(driver, group, kind, 2)]
            assert boundary == expected[:2], kind
