"""Bounded readiness checks shared by the business API and worker."""

from __future__ import annotations

import asyncio
import sqlite3
import time
import weakref
from collections.abc import Callable, Coroutine, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_service.business.credential_validation import (
    is_published_placeholder,
    provider_placeholder_setting_names,
)

SQLITE_READINESS_TIMEOUT_SECONDS = 1.0
NEO4J_READINESS_TIMEOUT_SECONDS = 2.0
WORKER_HEARTBEAT_INTERVAL_SECONDS = 10.0
WORKER_HEARTBEAT_STALE_SECONDS = 30.0
MAX_OUTSTANDING_PROBES_PER_DEPENDENCY = 1

CHECK_READY = 'ready'
CHECK_UNAVAILABLE = 'unavailable'
CHECK_NOT_CONFIGURED = 'not_configured'


@dataclass(frozen=True)
class ReadinessReport:
    checks: dict[str, str]

    @property
    def ready(self) -> bool:
        return all(status in {CHECK_READY, CHECK_NOT_CONFIGURED} for status in self.checks.values())

    @property
    def status_code(self) -> int:
        return 200 if self.ready else 503

    def as_dict(self) -> dict[str, Any]:
        return {
            'status': 'ready' if self.ready else 'not_ready',
            'checks': dict(self.checks),
        }


class WorkerHeartbeatTracker:
    """Track heartbeats from each configured worker slot."""

    def __init__(
        self,
        worker_ids: Iterable[str],
        *,
        stale_after_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        ids = tuple(dict.fromkeys(str(worker_id) for worker_id in worker_ids if worker_id))
        if not ids:
            raise ValueError('at least one worker id is required')
        stale_after = (
            WORKER_HEARTBEAT_STALE_SECONDS
            if stale_after_seconds is None
            else float(stale_after_seconds)
        )
        if stale_after <= 0:
            raise ValueError('heartbeat stale threshold must be positive')
        self._worker_ids = frozenset(ids)
        self._stale_after_seconds = stale_after
        self._clock = clock
        self._last_heartbeat: dict[str, float] = {}

    @property
    def expected_worker_ids(self) -> frozenset[str]:
        return self._worker_ids

    @property
    def stale_after_seconds(self) -> float:
        return self._stale_after_seconds

    def record_heartbeat(self, worker_id: str | None) -> None:
        if worker_id is None or worker_id not in self._worker_ids:
            return
        self._last_heartbeat[worker_id] = self._clock()

    def ready(self) -> bool:
        now = self._clock()
        for worker_id in self._worker_ids:
            last_seen = self._last_heartbeat.get(worker_id)
            if last_seen is None:
                return False
            age = now - last_seen
            if age < 0 or age > self._stale_after_seconds:
                return False
        return True


class _ProbeGate:
    """Run bounded dependency probes without holding callers past their deadline."""

    def __init__(self) -> None:
        self._slots = asyncio.Semaphore(MAX_OUTSTANDING_PROBES_PER_DEPENDENCY)
        self._tasks: set[asyncio.Task[bool]] = set()

    async def run(
        self,
        probe: Callable[[], Coroutine[Any, Any, bool]],
        *,
        timeout_seconds: float,
        cancel_probe: bool,
    ) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        acquired = False

        async def acquire_slot() -> None:
            nonlocal acquired
            await self._slots.acquire()
            acquired = True

        try:
            await asyncio.wait_for(acquire_slot(), timeout=remaining)
        except TimeoutError:
            if acquired:
                self._slots.release()
            return False
        except asyncio.CancelledError:
            if acquired:
                self._slots.release()
            raise
        remaining = deadline - loop.time()
        if remaining <= 0:
            self._slots.release()
            return False
        try:
            task = loop.create_task(probe())
        except BaseException:
            self._slots.release()
            raise
        self._tasks.add(task)

        def _release(done_task: asyncio.Task[bool]) -> None:
            self._tasks.discard(done_task)
            try:
                done_task.result()
            except (asyncio.CancelledError, Exception):
                pass
            finally:
                self._slots.release()

        task.add_done_callback(_release)
        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            if cancel_probe:
                task.cancel()
            raise
        if task not in done:
            if cancel_probe:
                task.cancel()
            return False
        try:
            return bool(task.result())
        except (asyncio.CancelledError, Exception):
            return False


_PROBE_GATES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, _ProbeGate]] = (
    weakref.WeakKeyDictionary()
)


def _probe_gate(name: str) -> _ProbeGate:
    loop = asyncio.get_running_loop()
    gates = _PROBE_GATES.get(loop)
    if gates is None:
        gates = {}
        _PROBE_GATES[loop] = gates
    gate = gates.get(name)
    if gate is None:
        gate = _ProbeGate()
        gates[name] = gate
    return gate


def _check_sqlite_sync(database_path: str, timeout_seconds: float) -> bool:
    if not database_path:
        return False
    timeout = max(0.05, float(timeout_seconds))
    if database_path == ':memory:':
        connection = sqlite3.connect(':memory:', timeout=timeout)
        try:
            connection.execute('SELECT 1').fetchone()
            return True
        except sqlite3.Error:
            return False
        finally:
            connection.close()
    path = Path(database_path)
    if not path.is_file():
        return False
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(path), timeout=timeout)
        connection.execute(f'PRAGMA busy_timeout = {max(1, int(timeout * 1000))}')
        connection.execute('SELECT 1 FROM schema_migrations LIMIT 1').fetchone()
        return True
    except (OSError, sqlite3.Error):
        return False
    finally:
        if connection is not None:
            with suppress(sqlite3.Error):
                connection.close()


async def check_sqlite_call_readiness(
    check: Callable[[], bool],
    *,
    timeout_seconds: float = SQLITE_READINESS_TIMEOUT_SECONDS,
) -> bool:
    if timeout_seconds <= 0:
        return False

    async def probe() -> bool:
        try:
            return bool(await asyncio.to_thread(check))
        except Exception:
            return False

    return await _probe_gate('sqlite').run(
        probe,
        timeout_seconds=timeout_seconds,
        cancel_probe=False,
    )


async def check_sqlite_readiness(
    database_path: str,
    *,
    timeout_seconds: float = SQLITE_READINESS_TIMEOUT_SECONDS,
) -> bool:
    return await check_sqlite_call_readiness(
        lambda: _check_sqlite_sync(database_path, timeout_seconds),
        timeout_seconds=timeout_seconds,
    )


def _neo4j_required(settings: Any) -> bool:
    return getattr(settings, 'db_backend', 'neo4j') != 'falkordb'


def _neo4j_connection_args(settings: Any) -> tuple[str, str, str] | None:
    uri = getattr(settings, 'neo4j_uri', None)
    user = getattr(settings, 'neo4j_user', None)
    password = getattr(settings, 'neo4j_password', None)
    if not isinstance(uri, str) or not uri.strip():
        return None
    if not isinstance(user, str) or not user.strip():
        return None
    if not isinstance(password, str) or not password:
        return None
    if is_published_placeholder(password):
        return None
    return uri, user, password


def _create_neo4j_driver(settings: Any, timeout_seconds: float) -> Any:
    from neo4j import AsyncGraphDatabase

    args = _neo4j_connection_args(settings)
    if args is None:
        raise ValueError('Neo4j connection settings are incomplete')
    uri, user, password = args
    return AsyncGraphDatabase.driver(
        uri,
        auth=(user, password),
        connection_timeout=timeout_seconds,
        connection_acquisition_timeout=timeout_seconds,
        max_connection_pool_size=1,
    )


async def _probe_neo4j(settings: Any, timeout_seconds: float) -> bool:
    driver: Any = None
    try:
        driver = _create_neo4j_driver(settings, timeout_seconds)
        result = await driver.execute_query('RETURN 1 AS ok', database_='neo4j')
        records = getattr(result, 'records', None)
        if records is None:
            return False
        rows = list(records)
        if not rows:
            return False
        first = rows[0]
        if hasattr(first, 'get'):
            return first.get('ok') == 1
        return False
    except Exception:
        return False
    finally:
        if driver is not None:
            with suppress(Exception):
                await driver.close()


async def check_neo4j_readiness(
    settings: Any,
    *,
    timeout_seconds: float = NEO4J_READINESS_TIMEOUT_SECONDS,
) -> bool:
    if timeout_seconds <= 0 or _neo4j_connection_args(settings) is None:
        return False
    return await _probe_gate('neo4j').run(
        lambda: _probe_neo4j(settings, timeout_seconds),
        timeout_seconds=timeout_seconds,
        cancel_probe=True,
    )


async def _neo4j_status(settings: Any) -> str:
    if not _neo4j_required(settings):
        return CHECK_NOT_CONFIGURED
    return CHECK_READY if await check_neo4j_readiness(settings) else CHECK_UNAVAILABLE


def _llm_status(settings: Any) -> str:
    api_key = getattr(settings, 'openai_api_key', None)
    if not isinstance(api_key, str) or not api_key.strip():
        return CHECK_UNAVAILABLE
    if any(name.startswith('LLM_') for name in provider_placeholder_setting_names(settings)):
        return CHECK_UNAVAILABLE
    return CHECK_READY


def _embedding_status(settings: Any) -> str:
    model_id = getattr(settings, 'embedding_model_id', None)
    if not isinstance(model_id, str) or not model_id.strip():
        # No remote embedding model: the local FastEmbed model is used.
        return CHECK_NOT_CONFIGURED
    if any(name.startswith('EMBEDDING_') for name in provider_placeholder_setting_names(settings)):
        return CHECK_UNAVAILABLE
    api_key = getattr(settings, 'embedding_api_key', None)
    base_url = getattr(settings, 'embedding_base_url', None)
    if not isinstance(api_key, str) or not api_key.strip():
        return CHECK_UNAVAILABLE
    if not isinstance(base_url, str) or not base_url.strip():
        return CHECK_UNAVAILABLE
    return CHECK_READY


async def check_readiness(
    settings: Any,
    *,
    worker_heartbeats: WorkerHeartbeatTracker | None = None,
    include_worker: bool = False,
) -> ReadinessReport:
    database_path = getattr(settings, 'business_database_path', '')
    if not isinstance(database_path, str):
        database_path = ''
    sqlite_ready, neo4j_status = await asyncio.gather(
        check_sqlite_readiness(database_path),
        _neo4j_status(settings),
    )
    checks = {
        'sqlite': CHECK_READY if sqlite_ready else CHECK_UNAVAILABLE,
        'neo4j': neo4j_status,
        'llm': _llm_status(settings),
        'embedding': _embedding_status(settings),
    }
    if include_worker:
        checks['worker'] = (
            CHECK_READY
            if worker_heartbeats is not None and worker_heartbeats.ready()
            else CHECK_UNAVAILABLE
        )
    return ReadinessReport(checks=checks)
