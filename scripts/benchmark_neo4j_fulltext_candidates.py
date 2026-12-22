"""Reproducible synthetic benchmark for Neo4j fulltext candidate limits.

The benchmark builds an isolated synthetic graph (unique group ids, cleaned up
afterwards), then measures the production search path
(``SearchOperations.node_fulltext_search`` / ``edge_fulltext_search``) with and
without ``GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT``. It also profiles the exact
Cypher that the production path executed to report database hits.

Example (inside the development container, against a disposable Neo4j)::

    python scripts/benchmark_neo4j_fulltext_candidates.py \
        --uri bolt://neo4j:7687 --user neo4j --password testpass

The dataset is deterministic for a given set of arguments: UUIDs and group ids
are derived from a seed, and counts and text shapes are fixed. Run it against a
dedicated Neo4j instance; the generated groups are removed at the end unless
``--keep`` is passed.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any, LiteralString, cast
from uuid import uuid4

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import (
    NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV,
    fulltext_query,
)

TERM = 'benchmarkhotterm'
NOISE_TERM = ' '.join([TERM] * 5)


@dataclass(frozen=True)
class Measurement:
    label: str
    median_ms: float
    min_ms: float
    max_ms: float
    returned: int
    index_hits: int
    rows: int


def _uuid(run_id: str, kind: str, i: int) -> str:
    return f'{run_id}-{kind}-{i:08d}'


async def _insert_dataset(
    driver: Neo4jDriver,
    run_id: str,
    groups: list[str],
    entities: int,
    edges: int,
    noise_ratio: float,
) -> str:
    authorized_group = groups[0]
    noise_entities = int(entities * noise_ratio)
    node_rows = []
    for i in range(entities):
        group = groups[i % len(groups)]
        noisy = i < noise_entities
        node_rows.append(
            {
                'uuid': _uuid(run_id, 'node', i),
                'term': NOISE_TERM if noisy else TERM,
                'group': group,
                'allowed': not noisy,
            }
        )

    for start in range(0, len(node_rows), 2000):
        await driver.execute_query(
            """
            UNWIND $rows AS row
            MERGE (n:Entity {uuid: row.uuid})
            SET n.name = row.term,
                n.summary = row.term,
                n.group_id = row.group,
                n.created_at = datetime('2026-01-01T00:00:00Z')
            FOREACH (_ IN CASE WHEN row.allowed THEN [1] ELSE [] END |
                SET n:Allowed)
            """,
            rows=node_rows[start : start + 2000],
        )

    # Two endpoints per group so the relationship index has RELATES_TO edges.
    endpoint_rows = [
        {
            'uuid': _uuid(run_id, f'endpoint{side}', groups.index(group)),
            'group': group,
        }
        for group in groups
        for side in (0, 1)
    ]
    await driver.execute_query(
        """
        UNWIND $rows AS row
        MERGE (n:Entity {uuid: row.uuid})
        SET n.name = row.uuid,
            n.summary = row.uuid,
            n.group_id = row.group,
            n.created_at = datetime('2026-01-01T00:00:00Z')
        """,
        rows=endpoint_rows,
    )

    edge_rows = []
    for i in range(edges):
        group = groups[i % len(groups)]
        noisy = i < int(edges * noise_ratio)
        edge_rows.append(
            {
                'uuid': _uuid(run_id, 'edge', i),
                'src': _uuid(run_id, 'endpoint0', groups.index(group)),
                'dst': _uuid(run_id, 'endpoint1', groups.index(group)),
                'term': NOISE_TERM if noisy else TERM,
                'group': group,
                'type': 'NOISE_TYPE' if noisy else 'LEGAL_TYPE',
            }
        )

    for start in range(0, len(edge_rows), 1000):
        batch = edge_rows[start : start + 1000]
        await driver.execute_query(
            """
            UNWIND $rows AS row
            MATCH (n:Entity {uuid: row.src}), (m:Entity {uuid: row.dst})
            MERGE (n)-[e:RELATES_TO {uuid: row.uuid}]->(m)
            SET e.group_id = row.group,
                e.name = row.type,
                e.fact = row.term,
                e.episodes = [],
                e.created_at = datetime('2026-01-01T00:00:00Z'),
                e.valid_at = datetime('2026-01-01T00:00:00Z'),
                e.expired_at = datetime('2026-01-01T00:00:00Z'),
                e.invalid_at = datetime('2026-01-01T00:00:00Z'),
                e.reference_time = datetime('2026-01-01T00:00:00Z')
            """,
            rows=batch,
        )

    return authorized_group


async def _wait_for_indexes(driver: Neo4jDriver) -> None:
    for _ in range(240):
        result = await driver.execute_query(
            "SHOW INDEXES YIELD state WHERE state <> 'ONLINE' RETURN count(*) AS c"
        )
        if result.records[0]['c'] == 0:
            return
        await asyncio.sleep(0.25)
    raise RuntimeError('indexes did not become ONLINE')


def _set_cap(cap: int | None) -> None:
    if cap is None:
        os.environ.pop(NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV, None)
    else:
        os.environ[NEO4J_FULLTEXT_CANDIDATE_LIMIT_ENV] = str(cap)


async def _count_index_hits(
    driver: Neo4jDriver,
    procedure: str,
    index: str,
    lucene_query: str,
) -> int:
    yielded = 'node' if procedure == 'queryNodes' else 'relationship'
    count_query = cast(
        LiteralString,
        f'CALL db.index.fulltext.{procedure}("{index}", $query) YIELD {yielded} '
        f'RETURN count({yielded}) AS c',
    )
    result = await driver.execute_query(count_query, query=lucene_query)
    return int(result.records[0]['c'])


async def _measure(
    driver: Neo4jDriver,
    label: str,
    cap: int | None,
    search,
    runs: int,
    index_hits: int,
) -> Measurement:
    _set_cap(cap)
    # Warm up the plan cache and the Lucene segments.
    await search()

    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        result = await search()
        timings.append((time.perf_counter() - started) * 1000)
        returned = len(result)

    # Capture the exact production query and profile it once.
    captured_query: LiteralString = ''
    captured_params: dict[str, Any] = {}
    original = driver.execute_query

    async def capture(cypher_query_: LiteralString, **kwargs: Any):
        nonlocal captured_query, captured_params
        captured_query = cypher_query_
        captured_params = kwargs
        return await original(cypher_query_, **kwargs)

    driver.execute_query = capture  # type: ignore[method-assign]
    try:
        await search()
    finally:
        driver.execute_query = original  # type: ignore[method-assign]

    profiled = await original(cast(LiteralString, 'PROFILE ' + captured_query), **captured_params)
    profile = profiled.summary.profile or {}
    _set_cap(None)

    return Measurement(
        label=label,
        median_ms=statistics.median(timings),
        min_ms=min(timings),
        max_ms=max(timings),
        returned=returned,
        index_hits=index_hits,
        rows=int(profile.get('rows', 0)),
    )


def _print_measurements(title: str, measurements: list[Measurement]) -> None:
    print(f'\n### {title}\n')
    print('| Configuration | Median ms | Min ms | Max ms | Returned | Index hits | Rows |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for m in measurements:
        print(
            f'| {m.label} | {m.median_ms:.1f} | {m.min_ms:.1f} | {m.max_ms:.1f} | '
            f'{m.returned} | {m.index_hits} | {m.rows} |'
        )


async def _cleanup(driver: Neo4jDriver, groups: list[str]) -> None:
    await driver.execute_query(
        """
        MATCH ()-[r]->()
        WHERE r.group_id IN $groups
        DELETE r
        """,
        groups=groups,
    )
    await driver.execute_query(
        """
        MATCH (n)
        WHERE n.group_id IN $groups
        DETACH DELETE n
        """,
        groups=groups,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', default=os.getenv('NEO4J_URI', 'bolt://localhost:7687'))
    parser.add_argument('--user', default=os.getenv('NEO4J_USER', 'neo4j'))
    parser.add_argument('--password', default=os.getenv('NEO4J_PASSWORD', 'test'))
    parser.add_argument('--database', default='neo4j')
    parser.add_argument('--entities', type=int, default=40000)
    parser.add_argument('--edges', type=int, default=20000)
    parser.add_argument('--groups', type=int, default=4)
    parser.add_argument('--noise-ratio', type=float, default=0.9)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--cap', type=int, nargs='+', default=[100, 1000, 10000])
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--keep', action='store_true')
    args = parser.parse_args()

    run_id = uuid4().hex[:8]
    group_prefix = f'benchmark-fulltext-{run_id}'
    groups = [f'{group_prefix}-{i}' for i in range(args.groups)]

    driver = Neo4jDriver(
        uri=args.uri, user=args.user, password=args.password, database=args.database
    )
    try:
        init_task = getattr(driver, '_init_task', None)
        if init_task is not None:
            await init_task
        await _wait_for_indexes(driver)

        version = await driver.execute_query(
            'CALL dbms.components() YIELD name, versions, edition RETURN name, versions, edition'
        )
        record = version.records[0]
        print(
            f'Neo4j {record["name"]} {record["versions"]} ({record["edition"]}); '
            f'driver-provider={GraphProvider.NEO4J.value}'
        )
        print(
            f'entities={args.entities} edges={args.edges} groups={args.groups} '
            f'noise_ratio={args.noise_ratio} limit={args.limit} runs={args.runs} '
            f'seed={run_id}'
        )

        started = time.perf_counter()
        authorized_group = await _insert_dataset(
            driver,
            run_id,
            groups,
            args.entities,
            args.edges,
            args.noise_ratio,
        )
        await _wait_for_indexes(driver)
        print(f'inserted synthetic dataset in {time.perf_counter() - started:.1f}s')

        node_filter = SearchFilters(node_labels=['Allowed'])
        edge_filter = SearchFilters(edge_types=['LEGAL_TYPE'])
        ops = driver.search_ops

        node_hits = await _count_index_hits(
            driver,
            'queryNodes',
            'node_name_and_summary',
            fulltext_query(TERM, [authorized_group], driver),
        )
        edge_hits = await _count_index_hits(
            driver,
            'queryRelationships',
            'edge_name_and_fact',
            fulltext_query(TERM, [authorized_group], driver),
        )

        node_measurements = []
        for cap in [None, *args.cap]:
            node_measurements.append(
                await _measure(
                    driver,
                    'default (no cap)' if cap is None else f'cap={cap}',
                    cap,
                    lambda: ops.node_fulltext_search(
                        driver,
                        TERM,
                        node_filter,
                        group_ids=[authorized_group],
                        limit=args.limit,
                    ),
                    args.runs,
                    node_hits,
                )
            )
        _print_measurements(
            'Entity node fulltext (hot term, one group, Allowed filter)', node_measurements
        )

        edge_measurements = []
        for cap in [None, *args.cap]:
            edge_measurements.append(
                await _measure(
                    driver,
                    'default (no cap)' if cap is None else f'cap={cap}',
                    cap,
                    lambda: ops.edge_fulltext_search(
                        driver,
                        TERM,
                        edge_filter,
                        group_ids=[authorized_group],
                        limit=args.limit,
                    ),
                    args.runs,
                    edge_hits,
                )
            )
        _print_measurements(
            'RELATES_TO edge fulltext (hot term, one group, LEGAL_TYPE filter)', edge_measurements
        )
    finally:
        if not args.keep:
            await _cleanup(driver, groups)
        await driver.close()


if __name__ == '__main__':
    asyncio.run(main())
