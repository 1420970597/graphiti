"""Tests for cancellation-safe Neo4j index initialization.

``Neo4jDriver.close()`` cancels the scheduled index-init task. Index queries must
not be created until a concurrency slot is available, so cancelling queued work
never leaves unawaited coroutine objects behind.
"""

import asyncio
import gc
import warnings
from typing import Any

import pytest
from neo4j.exceptions import ClientError

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j.operations.graph_ops import Neo4jGraphMaintenanceOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.graph_queries import get_fulltext_indices, get_range_indices
from graphiti_core.helpers import DEFAULT_SEMAPHORE_LIMIT

pytestmark = pytest.mark.asyncio

INDEX_QUERIES = [
    *get_range_indices(GraphProvider.NEO4J),
    *get_fulltext_indices(GraphProvider.NEO4J),
]
DELETE_QUERY = 'CALL db.indexes() YIELD name DROP INDEX name'


class ControlledExecutor(QueryExecutor):
    def __init__(
        self,
        *,
        released: bool = False,
        duplicate_on_query: str | None = None,
        fail_on_query: str | None = None,
        fail_with: Exception | None = None,
    ) -> None:
        self.queries: list[str] = []
        self.started = 0
        self.active = 0
        self.max_active = 0
        self.cancel_seen = False
        self.release = asyncio.Event()
        self.first_started = asyncio.Event()
        self.limit_reached = asyncio.Event()
        self.duplicate_on_query = duplicate_on_query
        self.fail_on_query = fail_on_query
        self.fail_with = fail_with or RuntimeError('index query failed')
        if released:
            self.release.set()

    async def execute_query(self, cypher_query_: str, **kwargs: Any) -> Any:
        self.queries.append(cypher_query_)
        self.started += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.first_started.set()
        if self.started >= DEFAULT_SEMAPHORE_LIMIT:
            self.limit_reached.set()

        try:
            if cypher_query_ == self.duplicate_on_query:
                raise ClientError('EquivalentSchemaRuleAlreadyExists')
            if cypher_query_ == self.fail_on_query:
                raise self.fail_with
            await self.release.wait()
            return None
        except asyncio.CancelledError:
            self.cancel_seen = True
            raise
        finally:
            self.active -= 1


async def _settle_new_tasks(baseline: set[asyncio.Task[Any]]) -> None:
    current = asyncio.current_task()
    while True:
        new_tasks = [
            task for task in asyncio.all_tasks() if task not in baseline and task is not current
        ]
        if not new_tasks:
            return
        await asyncio.wait_for(asyncio.gather(*new_tasks, return_exceptions=True), timeout=2)


def _unawaited_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, RuntimeWarning) and 'was never awaited' in str(w.message)
    ]


async def _flush_gc_warnings() -> None:
    for _ in range(3):
        gc.collect()
        await asyncio.sleep(0)
    gc.collect()
    await asyncio.sleep(0)


async def test_build_indices_runs_exact_index_list():
    executor = ControlledExecutor(released=True)
    ops = Neo4jGraphMaintenanceOperations()

    await ops.build_indices_and_constraints(executor)

    assert executor.queries == INDEX_QUERIES
    assert executor.active == 0
    assert executor.max_active <= DEFAULT_SEMAPHORE_LIMIT


async def test_build_indices_delete_existing_runs_delete_first():
    executor = ControlledExecutor(released=True)
    ops = Neo4jGraphMaintenanceOperations()

    await ops.build_indices_and_constraints(executor, delete_existing=True)

    assert executor.queries[0] == DELETE_QUERY
    assert executor.queries[1:] == INDEX_QUERIES
    assert executor.active == 0


async def test_build_indices_bounds_concurrency_and_completes():
    executor = ControlledExecutor()
    ops = Neo4jGraphMaintenanceOperations()
    baseline = asyncio.all_tasks()

    task = asyncio.create_task(ops.build_indices_and_constraints(executor))
    await asyncio.wait_for(executor.limit_reached.wait(), timeout=2)
    await asyncio.sleep(0)

    assert executor.started == DEFAULT_SEMAPHORE_LIMIT
    assert executor.active == DEFAULT_SEMAPHORE_LIMIT
    assert executor.max_active == DEFAULT_SEMAPHORE_LIMIT
    assert len(INDEX_QUERIES) > DEFAULT_SEMAPHORE_LIMIT

    executor.release.set()
    await asyncio.wait_for(task, timeout=2)
    await _settle_new_tasks(baseline)

    assert executor.active == 0
    assert executor.max_active <= DEFAULT_SEMAPHORE_LIMIT
    assert len(executor.queries) == len(INDEX_QUERIES)
    assert sorted(executor.queries) == sorted(INDEX_QUERIES)


async def test_build_indices_ignores_equivalent_schema_rule_already_exists():
    duplicate_query = INDEX_QUERIES[0]
    executor = ControlledExecutor(released=True, duplicate_on_query=duplicate_query)
    ops = Neo4jGraphMaintenanceOperations()

    await ops.build_indices_and_constraints(executor)

    assert executor.queries == INDEX_QUERIES
    assert executor.active == 0


@pytest.mark.parametrize(
    'failure',
    [
        RuntimeError('index query failed'),
        ClientError('Neo.ClientError.Schema.ConstraintAlreadyExists'),
    ],
    ids=['runtime_error', 'other_client_error'],
)
async def test_build_indices_propagates_other_exceptions(failure: Exception):
    failing_query = INDEX_QUERIES[-1]
    executor = ControlledExecutor(released=True, fail_on_query=failing_query, fail_with=failure)
    ops = Neo4jGraphMaintenanceOperations()
    baseline = asyncio.all_tasks()

    with pytest.raises(type(failure), match=str(failure)):
        await ops.build_indices_and_constraints(executor)

    await _settle_new_tasks(baseline)
    assert executor.active == 0


async def test_cancel_while_queued_leaves_no_unawaited_coroutines_or_pending_tasks():
    executor = ControlledExecutor()
    ops = Neo4jGraphMaintenanceOperations()
    baseline = asyncio.all_tasks()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        task = asyncio.create_task(ops.build_indices_and_constraints(executor))
        await asyncio.wait_for(executor.limit_reached.wait(), timeout=2)
        await asyncio.sleep(0)
        assert executor.started == DEFAULT_SEMAPHORE_LIMIT

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        await _settle_new_tasks(baseline)
        del task
        await _flush_gc_warnings()

    assert executor.started == DEFAULT_SEMAPHORE_LIMIT
    assert executor.active == 0
    assert _unawaited_warnings(caught) == []


async def test_cancel_while_running_leaves_no_unawaited_coroutines_or_pending_tasks():
    executor = ControlledExecutor()
    ops = Neo4jGraphMaintenanceOperations()
    baseline = asyncio.all_tasks()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        task = asyncio.create_task(ops.build_indices_and_constraints(executor))
        await asyncio.wait_for(executor.first_started.wait(), timeout=2)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        await _settle_new_tasks(baseline)
        del task
        await _flush_gc_warnings()

    assert executor.cancel_seen
    assert executor.active == 0
    assert executor.max_active <= DEFAULT_SEMAPHORE_LIMIT
    assert _unawaited_warnings(caught) == []
