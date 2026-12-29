"""Bounded readiness checks shared by the business API and worker."""

from __future__ import annotations

import asyncio
import hashlib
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
from graph_service.business.secret_provider import environment_secret_provider

SQLITE_READINESS_TIMEOUT_SECONDS = 1.0
NEO4J_READINESS_TIMEOUT_SECONDS = 2.0
FALKORDB_READINESS_TIMEOUT_SECONDS = 2.0
READINESS_CACHE_TTL_SECONDS = 1.0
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


def _uses_falkordb(settings: Any) -> bool:
    return getattr(settings, 'db_backend', 'neo4j') == 'falkordb'


def _neo4j_required(settings: Any) -> bool:
    return not _uses_falkordb(settings)


def _neo4j_connection_args(settings: Any) -> tuple[str, str, str] | None:
    uri = getattr(settings, 'neo4j_uri', None)
    user = getattr(settings, 'neo4j_user', None)
    password = environment_secret_provider(settings).neo4j_password()
    if not isinstance(uri, str) or not uri.strip():
        return None
    if not isinstance(user, str) or not user.strip():
        return None
    if not isinstance(password, str) or not password:
        return None
    if is_published_placeholder(password):
        return None
    return uri, user, password


def _falkordb_connection_args(settings: Any) -> tuple[str, int, str] | None:
    host_value = getattr(settings, 'falkordb_host', None)
    if host_value is None or host_value == '':
        host = 'localhost'
    elif isinstance(host_value, str):
        host = host_value.strip() or 'localhost'
    else:
        return None

    port_value = getattr(settings, 'falkordb_port', None)
    if port_value is None or port_value == '':
        port = 6379
    elif (
        isinstance(port_value, bool)
        or not isinstance(port_value, int)
        or not 1 <= port_value <= 65535
    ):
        return None
    else:
        port = port_value

    database_value = getattr(settings, 'falkordb_database', None)
    if database_value is None or database_value == '':
        database = 'default_db'
    elif not isinstance(database_value, str):
        return None
    else:
        database = database_value.strip() or 'default_db'
    return host, port, database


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


class _FalkorQueryResult:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records


class _FalkorReadinessDriver:
    """Lightweight FalkorDB query driver that avoids index-creation side effects."""

    def __init__(self, client: Any, database: str) -> None:
        self._client = client
        self._database = database

    async def execute_query(self, query: str, **kwargs: Any) -> _FalkorQueryResult:
        graph = self._client.select_graph(self._database)
        result = await graph.query(query)
        header = getattr(result, 'header', None)
        rows = getattr(result, 'result_set', None)
        records: list[dict[str, Any]] = []
        if isinstance(header, list | tuple) and isinstance(rows, list | tuple):
            columns: list[str] = []
            for column in header:
                if (
                    isinstance(column, list | tuple)
                    and len(column) >= 2
                    and isinstance(column[1], str)
                ):
                    columns.append(column[1])
            for row in rows:
                if not isinstance(row, list | tuple):
                    continue
                records.append(
                    {
                        name: row[index] if index < len(row) else None
                        for index, name in enumerate(columns)
                    }
                )
        return _FalkorQueryResult(records=records)

    async def close(self) -> None:
        aclose = getattr(self._client, 'aclose', None)
        if aclose is not None:
            await aclose()
            return
        connection = getattr(self._client, 'connection', None)
        for name in ('aclose', 'close'):
            close = getattr(connection, name, None)
            if close is None:
                continue
            close_result = close()
            if hasattr(close_result, '__await__'):
                await close_result
            return


def _create_falkordb_driver(settings: Any, timeout_seconds: float) -> Any:
    from falkordb.asyncio import FalkorDB

    args = _falkordb_connection_args(settings)
    if args is None:
        raise ValueError('FalkorDB connection settings are incomplete')
    host, port, database = args
    client = FalkorDB(
        host=host,
        port=port,
        socket_timeout=timeout_seconds,
        socket_connect_timeout=timeout_seconds,
    )
    return _FalkorReadinessDriver(client, database)


async def _probe_falkordb(settings: Any, timeout_seconds: float) -> bool:
    driver: Any = None
    try:
        if _falkordb_connection_args(settings) is None:
            return False
        driver = _create_falkordb_driver(settings, timeout_seconds)
        result = await driver.execute_query('RETURN 1 AS ok')
        records = getattr(result, 'records', None)
        if records is None and isinstance(result, tuple) and result:
            records = result[0]
        elif records is None and isinstance(result, list):
            records = result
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


async def check_falkordb_readiness(
    settings: Any,
    *,
    timeout_seconds: float = FALKORDB_READINESS_TIMEOUT_SECONDS,
) -> bool:
    if timeout_seconds <= 0 or _falkordb_connection_args(settings) is None:
        return False
    return await _probe_gate('falkordb').run(
        lambda: _probe_falkordb(settings, timeout_seconds),
        timeout_seconds=timeout_seconds,
        cancel_probe=True,
    )


async def _neo4j_status(settings: Any) -> str:
    if not _neo4j_required(settings):
        return CHECK_NOT_CONFIGURED
    return CHECK_READY if await check_neo4j_readiness(settings) else CHECK_UNAVAILABLE


async def _falkordb_status(settings: Any) -> str:
    if not _uses_falkordb(settings):
        return CHECK_NOT_CONFIGURED
    return CHECK_READY if await check_falkordb_readiness(settings) else CHECK_UNAVAILABLE


@dataclass(frozen=True)
class _DependencyReadiness:
    sqlite_ready: bool
    graph_status: str


@dataclass(frozen=True)
class _ReadinessCacheEntry:
    value: _DependencyReadiness
    expires_at: float


class _ReadinessCache:
    def __init__(self) -> None:
        self.entries: dict[tuple[Any, ...], _ReadinessCacheEntry] = {}
        self.locks: dict[tuple[Any, ...], asyncio.Lock] = {}


_READINESS_CACHES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _ReadinessCache] = (
    weakref.WeakKeyDictionary()
)


def _readiness_clock() -> float:
    return time.monotonic()


def _readiness_cache() -> _ReadinessCache:
    loop = asyncio.get_running_loop()
    cache = _READINESS_CACHES.get(loop)
    if cache is None:
        cache = _ReadinessCache()
        _READINESS_CACHES[loop] = cache
    return cache


def clear_readiness_cache() -> None:
    """Invalidate cached dependency probe results for tests and configuration changes."""
    for cache in list(_READINESS_CACHES.values()):
        cache.entries.clear()
        cache.locks.clear()


def _readiness_cache_key(
    settings: Any,
    database_path: str,
    backend: str,
) -> tuple[Any, ...]:
    if backend == 'falkordb':
        graph_key: Any = _falkordb_connection_args(settings)
    else:
        neo4j_args = _neo4j_connection_args(settings)
        if neo4j_args is None:
            graph_key = None
        else:
            uri, user, password = neo4j_args
            graph_key = (
                uri,
                user,
                hashlib.sha256(password.encode('utf-8')).digest(),
            )
    return database_path, backend, graph_key


async def _probe_dependency_readiness(
    settings: Any,
    database_path: str,
    backend: str,
) -> _DependencyReadiness:
    sqlite_ready, graph_status = await asyncio.gather(
        check_sqlite_readiness(database_path),
        _falkordb_status(settings) if backend == 'falkordb' else _neo4j_status(settings),
    )
    return _DependencyReadiness(sqlite_ready=sqlite_ready, graph_status=graph_status)


async def _cached_dependency_readiness(
    settings: Any,
    database_path: str,
    backend: str,
) -> _DependencyReadiness:
    cache = _readiness_cache()
    key = _readiness_cache_key(settings, database_path, backend)
    entry = cache.entries.get(key)
    now = _readiness_clock()
    if entry is not None and now < entry.expires_at:
        return entry.value

    lock = cache.locks.setdefault(key, asyncio.Lock())
    async with lock:
        entry = cache.entries.get(key)
        now = _readiness_clock()
        if entry is not None and now < entry.expires_at:
            return entry.value
        stale_keys = [stale for stale, item in cache.entries.items() if item.expires_at <= now]
        for stale in stale_keys:
            cache.entries.pop(stale, None)
        value = await _probe_dependency_readiness(settings, database_path, backend)
        ttl = float(READINESS_CACHE_TTL_SECONDS)
        if ttl > 0:
            cache.entries[key] = _ReadinessCacheEntry(
                value=value,
                expires_at=_readiness_clock() + ttl,
            )
        else:
            cache.entries.pop(key, None)
        return value


def _llm_status(settings: Any) -> str:
    api_key = environment_secret_provider(settings).openai_api_key()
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
    api_key = environment_secret_provider(settings).embedding_api_key()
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
    backend = 'falkordb' if _uses_falkordb(settings) else 'neo4j'
    dependency = await _cached_dependency_readiness(settings, database_path, backend)
    if backend == 'falkordb':
        graph_checks = {
            'neo4j': CHECK_NOT_CONFIGURED,
            'falkordb': dependency.graph_status,
        }
    else:
        graph_checks = {'neo4j': dependency.graph_status}
    checks = {
        'sqlite': CHECK_READY if dependency.sqlite_ready else CHECK_UNAVAILABLE,
        **graph_checks,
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
