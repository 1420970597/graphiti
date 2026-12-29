from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from httpx import ASGITransport, AsyncClient

from graph_service import business_app as business_app_module
from graph_service.business import health as health_module
from graph_service.business import health_probe as health_probe_module
from graph_service.business import worker as worker_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.health import (
    CHECK_NOT_CONFIGURED,
    CHECK_READY,
    CHECK_UNAVAILABLE,
    WorkerHeartbeatTracker,
    check_falkordb_readiness,
    check_neo4j_readiness,
    check_readiness,
    check_sqlite_readiness,
)
from graph_service.business.health_probe import (
    API_READINESS_URL,
    WORKER_READINESS_URL,
    probe_url,
    resolve_probe_url,
)
from graph_service.business.health_probe import (
    main as probe_main,
)
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker, _start_worker_health_server
from graph_service.business_app import app

ROOT = Path(__file__).resolve().parents[2]


class HealthSettings:
    def __init__(
        self,
        database_path: str,
        *,
        db_backend: str = 'neo4j',
        neo4j_uri: str | None = 'bolt://synthetic.test:7687',
        neo4j_user: str | None = 'neo4j',
        neo4j_password: str | None = 'synthetic-secret-password',
        falkordb_host: str | None = 'synthetic-falkordb.test',
        falkordb_port: int | None = 6379,
        falkordb_database: str | None = 'synthetic_graph',
        worker_concurrency: int = 1,
        openai_api_key: str | None = 'synthetic-llm-key',
        openai_base_url: str | None = 'https://synthetic-llm.test/v1',
        model_name: str | None = 'synthetic-model',
        embedding_model_id: str | None = None,
        embedding_api_key: str | None = None,
        embedding_base_url: str | None = None,
    ) -> None:
        self.business_database_path = database_path
        self.business_worker_concurrency = worker_concurrency
        self.db_backend = db_backend
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.falkordb_host = falkordb_host
        self.falkordb_port = falkordb_port
        self.falkordb_database = falkordb_database
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url
        self.model_name = model_name
        self.embedding_model_id = embedding_model_id
        self.embedding_api_key = embedding_api_key
        self.embedding_base_url = embedding_base_url


class FakeNeo4jResult:
    def __init__(self, records: list[Any]) -> None:
        self.records = records


class FakeNeo4jDriver:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.closed = False
        self.closed_event = asyncio.Event()
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def execute_query(self, query: str, **kwargs: Any) -> Any:
        self.queries.append((query, kwargs))
        return await self._handler(query, kwargs)

    async def close(self) -> None:
        self.closed = True
        self.closed_event.set()


def _install_fake_neo4j(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[FakeNeo4jDriver]:
    drivers: list[FakeNeo4jDriver] = []

    def factory(_settings: Any, _timeout_seconds: float) -> FakeNeo4jDriver:
        driver = FakeNeo4jDriver(handler)
        drivers.append(driver)
        return driver

    monkeypatch.setattr(health_module, '_create_neo4j_driver', factory)
    return drivers


@pytest.fixture(autouse=True)
def _reset_readiness_cache() -> Iterator[None]:
    health_module.clear_readiness_cache()
    yield
    health_module.clear_readiness_cache()


class FakeFalkorResult:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        rows = [[1]] if records is None else [[record.get('ok')] for record in records]
        self.header = [[1, 'ok']]
        self.result_set = rows


class FakeFalkorClient:
    def __init__(
        self,
        handler: Any,
        *,
        host: str = '',
        port: int = 0,
        timeout_seconds: float = 0.0,
    ) -> None:
        self._handler = handler
        self.host = host
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.selected_graphs: list[str] = []
        self.queries: list[str] = []
        self.closed = False
        self.closed_event = asyncio.Event()

    def select_graph(self, database: str) -> Any:
        self.selected_graphs.append(database)
        client = self

        class FakeGraph:
            async def query(self, query: str, **_kwargs: Any) -> Any:
                client.queries.append(query)
                result = client._handler(query)
                if hasattr(result, '__await__'):
                    return await result
                return result

        return FakeGraph()

    async def aclose(self) -> None:
        self.closed = True
        self.closed_event.set()


def _install_fake_falkor(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[FakeFalkorClient]:
    clients: list[FakeFalkorClient] = []

    def factory(settings: Any, timeout_seconds: float) -> Any:
        args = health_module._falkordb_connection_args(settings)
        assert args is not None
        host, port, database = args
        client = FakeFalkorClient(
            handler,
            host=host,
            port=port,
            timeout_seconds=timeout_seconds,
        )
        clients.append(client)
        return health_module._FalkorReadinessDriver(client, database)

    monkeypatch.setattr(health_module, '_create_falkordb_driver', factory)
    return clients


class GatedNeo4jDriver:
    def __init__(
        self,
        *,
        query_gate: asyncio.Event | None,
        close_gate: asyncio.Event,
        close_error: Exception | None = None,
    ) -> None:
        self._query_gate = query_gate
        self._close_gate = close_gate
        self._close_error = close_error
        self.query_started = asyncio.Event()
        self.close_started = asyncio.Event()
        self.close_finished = asyncio.Event()
        self.queries = 0
        self.closed = False

    async def execute_query(self, query: str, **kwargs: Any) -> Any:
        self.queries += 1
        self.query_started.set()
        if self._query_gate is not None:
            await self._query_gate.wait()
        return FakeNeo4jResult([{'ok': 1}])

    async def close(self) -> None:
        self.close_started.set()
        await self._close_gate.wait()
        self.closed = True
        self.close_finished.set()
        if self._close_error is not None:
            raise self._close_error


@pytest.mark.asyncio
async def test_sqlite_readiness_reports_healthy_and_failed_file_transitions(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()

    assert await check_sqlite_readiness(str(database_path)) is True

    database_path.write_bytes(b'not a sqlite database' + b'\x00' * 128)
    assert await check_sqlite_readiness(str(database_path)) is False

    database_path.unlink()
    assert await check_sqlite_readiness(str(database_path)) is False

    repository = BusinessRepository(str(database_path))
    repository.close()
    assert await check_sqlite_readiness(str(database_path)) is True


@pytest.mark.asyncio
async def test_sqlite_readiness_timeout_is_bounded(monkeypatch):
    release = threading.Event()
    finished = threading.Event()

    def slow_check(_path: str, _timeout: float) -> bool:
        release.wait(1)
        finished.set()
        return True

    monkeypatch.setattr(health_module, '_check_sqlite_sync', slow_check)
    started = time.monotonic()
    try:
        assert await check_sqlite_readiness('ignored.db', timeout_seconds=0.05) is False
        assert time.monotonic() - started < 0.3
    finally:
        release.set()

    await asyncio.wait_for(asyncio.to_thread(finished.wait, 1), timeout=1)
    monkeypatch.setattr(health_module, '_check_sqlite_sync', lambda _path, _timeout: True)
    assert await check_sqlite_readiness('ignored.db', timeout_seconds=0.5) is True


@pytest.mark.asyncio
async def test_sqlite_readiness_bounds_outstanding_thread_probes_until_settled(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls: list[str] = []

    def gated_check(path: str, _timeout: float) -> bool:
        calls.append(path)
        started.set()
        try:
            release.wait(1)
        finally:
            finished.set()
        return True

    monkeypatch.setattr(health_module, '_check_sqlite_sync', gated_check)
    tasks = [
        asyncio.create_task(check_sqlite_readiness('synthetic.db', timeout_seconds=0.05))
        for _ in range(3)
    ]
    try:
        await asyncio.wait_for(asyncio.to_thread(started.wait, 1), timeout=1)
        assert await asyncio.gather(*tasks) == [False, False, False]
        assert calls == ['synthetic.db']
        assert finished.is_set() is False
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    await asyncio.wait_for(asyncio.to_thread(finished.wait, 1), timeout=1)
    monkeypatch.setattr(health_module, '_check_sqlite_sync', lambda _path, _timeout: True)
    assert await check_sqlite_readiness('synthetic.db', timeout_seconds=0.5) is True


@pytest.mark.asyncio
async def test_neo4j_readiness_reports_healthy_failed_and_timed_out_without_details(monkeypatch):
    settings = HealthSettings('/tmp/synthetic-business.db')
    state = {'mode': 'healthy'}

    async def handler(_query: str, _kwargs: dict[str, Any]) -> Any:
        if state['mode'] == 'slow':
            await asyncio.sleep(10)
        if state['mode'] == 'failed':
            raise RuntimeError(
                'synthetic-secret-password bolt://synthetic.test:7687 connection traceback'
            )
        return FakeNeo4jResult([{'ok': 1}])

    drivers = _install_fake_neo4j(monkeypatch, handler)

    assert await check_neo4j_readiness(settings) is True
    assert drivers[-1].queries == [('RETURN 1 AS ok', {'database_': 'neo4j'})]
    assert drivers[-1].closed is True

    state['mode'] = 'failed'
    assert await check_neo4j_readiness(settings) is False
    assert drivers[-1].closed is True

    state['mode'] = 'slow'
    started = time.monotonic()
    assert await check_neo4j_readiness(settings, timeout_seconds=0.05) is False
    assert time.monotonic() - started < 0.3
    await asyncio.wait_for(drivers[-1].closed_event.wait(), timeout=1)
    assert drivers[-1].closed is True


@pytest.mark.asyncio
async def test_neo4j_readiness_rejects_missing_settings_or_malformed_result(monkeypatch):
    settings = HealthSettings(
        '/tmp/synthetic-business.db',
        neo4j_uri=None,
        neo4j_user=None,
        neo4j_password=None,
    )
    drivers = _install_fake_neo4j(monkeypatch, lambda *_: None)
    assert await check_neo4j_readiness(settings) is False
    assert drivers == []

    settings = HealthSettings('/tmp/synthetic-business.db')

    async def malformed(_query: str, _kwargs: dict[str, Any]) -> Any:
        return FakeNeo4jResult([{'ok': 2}])

    _install_fake_neo4j(monkeypatch, malformed)
    assert await check_neo4j_readiness(settings) is False


@pytest.mark.asyncio
async def test_neo4j_readiness_honors_deadline_bounds_cleanup_and_recovers(monkeypatch):
    settings = HealthSettings('/tmp/synthetic-business.db')
    state: dict[str, Any] = {'healthy': False}
    close_gate = asyncio.Event()
    driver_created = asyncio.Event()
    drivers: list[GatedNeo4jDriver] = []

    def create_driver(_settings: Any, _timeout_seconds: float) -> GatedNeo4jDriver:
        driver = GatedNeo4jDriver(
            query_gate=None if state['healthy'] else asyncio.Event(),
            close_gate=close_gate,
            close_error=(
                RuntimeError('synthetic delayed cleanup failure') if not drivers else None
            ),
        )
        drivers.append(driver)
        driver_created.set()
        return driver

    monkeypatch.setattr(health_module, '_create_neo4j_driver', create_driver)
    first = asyncio.create_task(check_neo4j_readiness(settings, timeout_seconds=0.05))
    try:
        await asyncio.wait_for(driver_created.wait(), timeout=1)
        await asyncio.wait_for(drivers[0].query_started.wait(), timeout=1)
        concurrent = await asyncio.gather(
            *(check_neo4j_readiness(settings, timeout_seconds=0.05) for _ in range(3))
        )
        assert concurrent == [False, False, False]
        assert await asyncio.wait_for(first, timeout=0.2) is False
        await asyncio.wait_for(drivers[0].close_started.wait(), timeout=1)
        assert drivers[0].closed is False
        assert len(drivers) == 1
        assert drivers[0].queries == 1
    finally:
        close_gate.set()
        if not first.done():
            first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        if drivers:
            await asyncio.wait_for(drivers[0].close_finished.wait(), timeout=1)

    assert drivers[0].closed is True
    state['healthy'] = True
    assert await check_neo4j_readiness(settings, timeout_seconds=0.5) is True
    assert len(drivers) == 2
    assert drivers[1].queries == 1
    assert drivers[1].closed is True


@pytest.mark.asyncio
async def test_neo4j_readiness_propagates_caller_cancellation_and_tracks_cleanup(monkeypatch):
    settings = HealthSettings('/tmp/synthetic-business.db')
    state: dict[str, Any] = {'healthy': False}
    close_gate = asyncio.Event()
    driver_created = asyncio.Event()
    drivers: list[GatedNeo4jDriver] = []

    def create_driver(_settings: Any, _timeout_seconds: float) -> GatedNeo4jDriver:
        driver = GatedNeo4jDriver(
            query_gate=None if state['healthy'] else asyncio.Event(),
            close_gate=close_gate,
        )
        drivers.append(driver)
        driver_created.set()
        return driver

    monkeypatch.setattr(health_module, '_create_neo4j_driver', create_driver)
    cancelled_check = asyncio.create_task(check_neo4j_readiness(settings, timeout_seconds=5))
    try:
        await asyncio.wait_for(driver_created.wait(), timeout=1)
        await asyncio.wait_for(drivers[0].query_started.wait(), timeout=1)
        cancelled_check.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cancelled_check, timeout=0.2)
        await asyncio.wait_for(drivers[0].close_started.wait(), timeout=1)
        assert await check_neo4j_readiness(settings, timeout_seconds=0.05) is False
        assert len(drivers) == 1
        assert drivers[0].closed is False
    finally:
        close_gate.set()
        if not cancelled_check.done():
            cancelled_check.cancel()
        await asyncio.gather(cancelled_check, return_exceptions=True)
        if drivers:
            await asyncio.wait_for(drivers[0].close_finished.wait(), timeout=1)

    assert drivers[0].closed is True
    state['healthy'] = True
    assert await check_neo4j_readiness(settings, timeout_seconds=0.5) is True
    assert len(drivers) == 2
    assert drivers[1].closed is True


@pytest.mark.asyncio
async def test_falkordb_readiness_reports_healthy_failed_and_timed_out_without_details(monkeypatch):
    settings = HealthSettings('/tmp/synthetic-business.db', db_backend='falkordb')
    state = {'mode': 'healthy'}

    async def handler(_query: str) -> Any:
        if state['mode'] == 'slow':
            await asyncio.sleep(10)
        if state['mode'] == 'failed':
            raise RuntimeError(
                'synthetic-secret-password falkor://synthetic-falkordb.test:6379 '
                'synthetic-falkordb-detail'
            )
        return FakeFalkorResult()

    clients = _install_fake_falkor(monkeypatch, handler)

    assert await check_falkordb_readiness(settings) is True
    assert clients[-1].host == 'synthetic-falkordb.test'
    assert clients[-1].port == 6379
    assert clients[-1].timeout_seconds == health_module.FALKORDB_READINESS_TIMEOUT_SECONDS
    assert clients[-1].selected_graphs == ['synthetic_graph']
    assert clients[-1].queries == ['RETURN 1 AS ok']
    assert clients[-1].closed is True

    state['mode'] = 'failed'
    assert await check_falkordb_readiness(settings) is False
    assert clients[-1].closed is True

    state['mode'] = 'slow'
    started = time.monotonic()
    assert await check_falkordb_readiness(settings, timeout_seconds=0.05) is False
    assert time.monotonic() - started < 0.3
    await asyncio.wait_for(clients[-1].closed_event.wait(), timeout=1)
    assert clients[-1].closed is True


@pytest.mark.asyncio
async def test_falkordb_readiness_rejects_malformed_settings_and_results(monkeypatch):
    settings = HealthSettings('/tmp/synthetic-business.db', db_backend='falkordb')
    state = {'result': FakeFalkorResult([{'ok': 2}])}
    clients = _install_fake_falkor(monkeypatch, lambda _query: state['result'])

    for field, value in (
        ('falkordb_host', 123),
        ('falkordb_port', '6379'),
        ('falkordb_port', 0),
        ('falkordb_database', []),
    ):
        invalid = HealthSettings('/tmp/synthetic-business.db', db_backend='falkordb')
        setattr(invalid, field, value)
        assert await check_falkordb_readiness(invalid) is False
    assert clients == []

    assert await check_falkordb_readiness(settings) is False
    state['result'] = FakeFalkorResult([])
    assert await check_falkordb_readiness(settings) is False

    defaults = HealthSettings(
        '/tmp/synthetic-business.db',
        db_backend='falkordb',
        falkordb_host=None,
        falkordb_port=None,
        falkordb_database=None,
    )
    state['result'] = FakeFalkorResult()
    assert await check_falkordb_readiness(defaults) is True
    assert clients[-1].host == 'localhost'
    assert clients[-1].port == 6379
    assert clients[-1].selected_graphs == ['default_db']
    assert clients[-1].closed is True


@pytest.mark.asyncio
async def test_readiness_probes_falkordb_and_skips_neo4j_when_backend_is_falkordb(
    tmp_path, monkeypatch
):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    settings = HealthSettings(str(database_path), db_backend='falkordb')
    neo4j_drivers = _install_fake_neo4j(monkeypatch, lambda *_: None)
    falkor_clients = _install_fake_falkor(monkeypatch, lambda _: FakeFalkorResult())

    report = await check_readiness(settings)

    assert report.ready is True
    assert report.status_code == 200
    assert report.as_dict() == {
        'status': 'ready',
        'checks': {
            'sqlite': CHECK_READY,
            'neo4j': CHECK_NOT_CONFIGURED,
            'falkordb': CHECK_READY,
            'llm': CHECK_READY,
            'embedding': CHECK_NOT_CONFIGURED,
        },
    }
    assert neo4j_drivers == []
    assert len(falkor_clients) == 1


@pytest.mark.asyncio
async def test_api_liveness_and_readiness_transitions_without_leaking_error_details(
    tmp_path, monkeypatch
):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    settings = HealthSettings(str(database_path))
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)
    state = {'neo4j_healthy': True}

    async def handler(_query: str, _kwargs: dict[str, Any]) -> Any:
        if not state['neo4j_healthy']:
            raise RuntimeError(
                'synthetic-secret-password bolt://synthetic.test:7687 synthetic-error-detail'
            )
        return FakeNeo4jResult([{'ok': 1}])

    _install_fake_neo4j(monkeypatch, handler)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        liveness = await client.get('/healthcheck')
        assert liveness.status_code == 200
        assert liveness.json() == {'status': 'healthy'}

        ready = await client.get('/readyz')
        assert ready.status_code == 200
        assert ready.json() == {
            'status': 'ready',
            'checks': {
                'sqlite': CHECK_READY,
                'neo4j': CHECK_READY,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            },
        }

        database_path.write_bytes(b'corrupt synthetic database' + b'\x00' * 128)
        health_module.clear_readiness_cache()
        sqlite_failed = await client.get('/readyz')
        assert sqlite_failed.status_code == 503
        assert sqlite_failed.json() == {
            'status': 'not_ready',
            'checks': {
                'sqlite': CHECK_UNAVAILABLE,
                'neo4j': CHECK_READY,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            },
        }
        assert 'synthetic-secret' not in sqlite_failed.text
        assert str(database_path) not in sqlite_failed.text

        liveness_during_failure = await client.get('/healthcheck')
        assert liveness_during_failure.status_code == 200
        assert liveness_during_failure.json() == {'status': 'healthy'}

        database_path.unlink()
        repository = BusinessRepository(str(database_path))
        repository.close()
        state['neo4j_healthy'] = False
        health_module.clear_readiness_cache()
        neo4j_failed = await client.get('/readyz')
        assert neo4j_failed.status_code == 503
        assert neo4j_failed.json() == {
            'status': 'not_ready',
            'checks': {
                'sqlite': CHECK_READY,
                'neo4j': CHECK_UNAVAILABLE,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            },
        }
        assert 'synthetic-secret' not in neo4j_failed.text
        assert 'synthetic-error-detail' not in neo4j_failed.text
        assert 'bolt://' not in neo4j_failed.text

        state['neo4j_healthy'] = True
        health_module.clear_readiness_cache()
        recovered = await client.get('/readyz')
        assert recovered.status_code == 200
        assert recovered.json()['status'] == 'ready'

        monkeypatch.setattr(
            business_app_module,
            'get_settings',
            lambda: (_ for _ in ()).throw(
                RuntimeError('synthetic-secret-settings synthetic-settings-detail')
            ),
        )
        config_failed = await client.get('/readyz')
        assert config_failed.status_code == 503
        assert config_failed.json() == {
            'status': 'not_ready',
            'checks': {
                'sqlite': CHECK_UNAVAILABLE,
                'neo4j': CHECK_UNAVAILABLE,
                'llm': CHECK_UNAVAILABLE,
                'embedding': CHECK_UNAVAILABLE,
            },
        }
        assert 'synthetic-secret' not in config_failed.text
        assert 'synthetic-settings-detail' not in config_failed.text

        liveness_with_broken_config = await client.get('/healthcheck')
        assert liveness_with_broken_config.status_code == 200
        assert liveness_with_broken_config.json() == {'status': 'healthy'}


@pytest.mark.asyncio
async def test_api_readyz_checks_falkordb_health_and_sanitizes_failures(tmp_path, monkeypatch):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    settings = HealthSettings(str(database_path), db_backend='falkordb')
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)
    state = {'healthy': True}

    async def handler(_query: str) -> Any:
        if not state['healthy']:
            raise RuntimeError(
                'synthetic-secret-password falkor://synthetic-falkordb.test:6379 '
                'synthetic-falkordb-detail'
            )
        return FakeFalkorResult()

    _install_fake_falkor(monkeypatch, handler)
    neo4j_drivers = _install_fake_neo4j(monkeypatch, lambda *_: None)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        ready = await client.get('/readyz')
        assert ready.status_code == 200
        assert ready.json() == {
            'status': 'ready',
            'checks': {
                'sqlite': CHECK_READY,
                'neo4j': CHECK_NOT_CONFIGURED,
                'falkordb': CHECK_READY,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            },
        }
        assert neo4j_drivers == []
        liveness = await client.get('/healthcheck')
        assert liveness.status_code == 200
        assert liveness.json() == {'status': 'healthy'}

        state['healthy'] = False
        health_module.clear_readiness_cache()
        failed = await client.get('/readyz')
        assert failed.status_code == 503
        assert failed.json() == {
            'status': 'not_ready',
            'checks': {
                'sqlite': CHECK_READY,
                'neo4j': CHECK_NOT_CONFIGURED,
                'falkordb': CHECK_UNAVAILABLE,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            },
        }
        assert 'synthetic-falkordb-detail' not in failed.text
        assert 'synthetic-secret' not in failed.text
        assert 'falkor://' not in failed.text
        assert 'synthetic-falkordb.test' not in failed.text

        state['healthy'] = True
        health_module.clear_readiness_cache()
        recovered = await client.get('/readyz')
        assert recovered.status_code == 200
        assert recovered.json()['checks']['falkordb'] == CHECK_READY


@pytest.mark.asyncio
async def test_api_readyz_caches_probe_results_until_ttl_and_invalidates_on_change(
    tmp_path, monkeypatch
):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    settings = HealthSettings(str(database_path), db_backend='falkordb')
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)
    clock = [100.0]
    monkeypatch.setattr(health_module, '_readiness_clock', lambda: clock[0])
    state = {'healthy': True}

    async def handler(_query: str) -> Any:
        if not state['healthy']:
            raise RuntimeError('synthetic-falkordb-detail')
        return FakeFalkorResult()

    clients = _install_fake_falkor(monkeypatch, handler)
    sqlite_calls: list[str] = []
    real_sqlite_check = health_module._check_sqlite_sync

    def tracked_sqlite_check(path: str, timeout: float) -> bool:
        sqlite_calls.append(path)
        return real_sqlite_check(path, timeout)

    monkeypatch.setattr(health_module, '_check_sqlite_sync', tracked_sqlite_check)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        first = await client.get('/readyz')
        second = await client.get('/readyz')
        assert first.status_code == 200
        assert second.status_code == 200
        assert len(clients) == 1
        assert len(sqlite_calls) == 1

        clock[0] += health_module.READINESS_CACHE_TTL_SECONDS - 0.01
        cached = await client.get('/readyz')
        assert cached.status_code == 200
        assert len(clients) == 1
        assert len(sqlite_calls) == 1

        settings.falkordb_database = 'other_synthetic_graph'
        changed = await client.get('/readyz')
        assert changed.status_code == 200
        assert len(clients) == 2
        assert clients[-1].selected_graphs == ['other_synthetic_graph']
        assert len(sqlite_calls) == 2

        state['healthy'] = False
        clock[0] += health_module.READINESS_CACHE_TTL_SECONDS + 0.01
        down = await client.get('/readyz')
        assert down.status_code == 503
        assert down.json()['checks']['falkordb'] == CHECK_UNAVAILABLE
        assert len(clients) == 3

        state['healthy'] = True
        still_down = await client.get('/readyz')
        assert still_down.status_code == 503
        assert len(clients) == 3

        clock[0] += health_module.READINESS_CACHE_TTL_SECONDS + 0.01
        recovered = await client.get('/readyz')
        assert recovered.status_code == 200
        assert recovered.json()['checks']['falkordb'] == CHECK_READY
        assert len(clients) == 4


@pytest.mark.asyncio
async def test_api_readyz_coalesces_concurrent_probe_requests(tmp_path, monkeypatch):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    settings = HealthSettings(str(database_path), db_backend='falkordb')
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)
    query_started = asyncio.Event()
    query_gate = asyncio.Event()

    async def handler(_query: str) -> Any:
        query_started.set()
        await query_gate.wait()
        return FakeFalkorResult()

    clients = _install_fake_falkor(monkeypatch, handler)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url='http://business.test',
    ) as client:
        requests = [asyncio.create_task(client.get('/readyz')) for _ in range(4)]
        await asyncio.wait_for(query_started.wait(), timeout=1)
        await asyncio.sleep(0.05)
        query_gate.set()
        responses = await asyncio.gather(*requests)

    assert [response.status_code for response in responses] == [200, 200, 200, 200]
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_authenticated_api_health_reports_database_readiness_transitions(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    overrides = {
        get_business_repository: lambda: repository,
        get_business_principal: lambda: BusinessPrincipal(
            subject='synthetic-health-reader',
            roles={BusinessRole.READ_ONLY},
        ),
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    closed = False
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url='http://business.test',
        ) as client:
            healthy = await client.get('/api/v1/health')
            assert healthy.status_code == 200
            assert healthy.json() == {'status': 'healthy', 'database': 'ready'}

            repository.close()
            closed = True
            failed = await client.get('/api/v1/health')
            assert failed.status_code == 503
            assert failed.json() == {'status': 'unhealthy', 'database': 'unavailable'}
            assert str(database_path) not in failed.text
            assert 'sqlite' not in failed.text.lower()
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        if not closed:
            repository.close()


def test_worker_heartbeat_tracker_requires_all_slots_and_fresh_beats():
    now = [100.0]
    tracker = WorkerHeartbeatTracker(
        ['worker-1', 'worker-2'],
        stale_after_seconds=30,
        clock=lambda: now[0],
    )

    assert tracker.expected_worker_ids == frozenset({'worker-1', 'worker-2'})
    assert tracker.stale_after_seconds == 30
    assert tracker.ready() is False

    tracker.record_heartbeat('worker-1')
    tracker.record_heartbeat('unknown-worker')
    assert tracker.ready() is False

    tracker.record_heartbeat('worker-2')
    assert tracker.ready() is True

    now[0] = 130.0
    assert tracker.ready() is True
    now[0] = 130.1
    assert tracker.ready() is False

    tracker.record_heartbeat('worker-1')
    assert tracker.ready() is False
    tracker.record_heartbeat('worker-2')
    assert tracker.ready() is True

    with pytest.raises(ValueError, match='worker id'):
        WorkerHeartbeatTracker([])
    with pytest.raises(ValueError, match='positive'):
        WorkerHeartbeatTracker(['worker-1'], stale_after_seconds=0)


@pytest.mark.asyncio
async def test_worker_health_server_liveness_readiness_and_probe_transitions(tmp_path, monkeypatch):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    queue = SQLiteJobQueue(str(database_path))
    settings = HealthSettings(str(database_path))
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=object(),  # type: ignore[arg-type]
        settings=settings,
        worker_id='health-worker',
    )
    state = {'neo4j_healthy': True}

    async def handler(_query: str, _kwargs: dict[str, Any]) -> Any:
        if not state['neo4j_healthy']:
            raise RuntimeError('synthetic-secret-password synthetic-worker-detail')
        return FakeNeo4jResult([{'ok': 1}])

    _install_fake_neo4j(monkeypatch, handler)
    server = await _start_worker_health_server(
        worker,
        settings,
        host='127.0.0.1',
        port=0,
    )
    port = server.sockets[0].getsockname()[1]
    base_url = f'http://127.0.0.1:{port}'
    try:
        async with httpx.AsyncClient() as client:
            liveness = await client.get(f'{base_url}/healthcheck')
            assert liveness.status_code == 200
            assert liveness.json() == {'status': 'healthy'}
            assert await asyncio.to_thread(probe_url, f'{base_url}/healthcheck') is True

            no_heartbeat = await client.get(f'{base_url}/readyz')
            assert no_heartbeat.status_code == 503
            assert no_heartbeat.json() == {
                'status': 'not_ready',
                'checks': {
                    'sqlite': CHECK_READY,
                    'neo4j': CHECK_READY,
                    'llm': CHECK_READY,
                    'embedding': CHECK_NOT_CONFIGURED,
                    'worker': CHECK_UNAVAILABLE,
                },
            }
            assert await asyncio.to_thread(probe_url, f'{base_url}/readyz') is False

            worker.health_tracker.record_heartbeat('health-worker-1')
            ready = await client.get(f'{base_url}/readyz')
            assert ready.status_code == 200
            assert ready.json() == {
                'status': 'ready',
                'checks': {
                    'sqlite': CHECK_READY,
                    'neo4j': CHECK_READY,
                    'llm': CHECK_READY,
                    'embedding': CHECK_NOT_CONFIGURED,
                    'worker': CHECK_READY,
                },
            }
            assert await asyncio.to_thread(probe_url, f'{base_url}/readyz') is True

            state['neo4j_healthy'] = False
            health_module.clear_readiness_cache()
            neo4j_failed = await client.get(f'{base_url}/readyz')
            assert neo4j_failed.status_code == 503
            assert neo4j_failed.json() == {
                'status': 'not_ready',
                'checks': {
                    'sqlite': CHECK_READY,
                    'neo4j': CHECK_UNAVAILABLE,
                    'llm': CHECK_READY,
                    'embedding': CHECK_NOT_CONFIGURED,
                    'worker': CHECK_READY,
                },
            }
            assert 'synthetic-secret' not in neo4j_failed.text
            assert 'synthetic-worker-detail' not in neo4j_failed.text

            state['neo4j_healthy'] = True
            settings.business_database_path = str(tmp_path / 'missing-business.db')
            health_module.clear_readiness_cache()
            sqlite_failed = await client.get(f'{base_url}/readyz')
            assert sqlite_failed.status_code == 503
            assert sqlite_failed.json() == {
                'status': 'not_ready',
                'checks': {
                    'sqlite': CHECK_UNAVAILABLE,
                    'neo4j': CHECK_READY,
                    'llm': CHECK_READY,
                    'embedding': CHECK_NOT_CONFIGURED,
                    'worker': CHECK_READY,
                },
            }
            assert 'missing-business.db' not in sqlite_failed.text
            assert (await client.get(f'{base_url}/healthcheck')).json() == {'status': 'healthy'}

            settings.business_database_path = str(database_path)
            health_module.clear_readiness_cache()
            recovered = await client.get(f'{base_url}/readyz')
            assert recovered.status_code == 200
            assert recovered.json()['status'] == 'ready'

            missing = await client.get(f'{base_url}/missing')
            assert missing.status_code == 404
            assert missing.json() == {'status': 'not_found'}

            method_not_allowed = await client.post(f'{base_url}/readyz')
            assert method_not_allowed.status_code == 405
            assert method_not_allowed.json() == {'status': 'method_not_allowed'}

            for response in (
                liveness,
                no_heartbeat,
                ready,
                neo4j_failed,
                sqlite_failed,
                recovered,
                missing,
                method_not_allowed,
            ):
                assert response.headers['cache-control'] == 'no-store'
                assert response.headers['x-content-type-options'] == 'nosniff'
                assert response.headers['referrer-policy'] == 'no-referrer'
                assert response.headers['x-frame-options'] == 'DENY'
    finally:
        server.close()
        await server.wait_closed()
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_health_server_hides_readiness_exception_details():
    async def readiness_check() -> Any:
        raise RuntimeError('synthetic-secret-readiness synthetic-readiness-detail')

    async def handle_request(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await worker_module._health_probe(reader, writer, readiness_check)

    server = await asyncio.start_server(
        handle_request,
        '127.0.0.1',
        0,
    )
    port = server.sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f'http://127.0.0.1:{port}/readyz')
        assert response.status_code == 503
        assert response.json() == {
            'status': 'not_ready',
            'checks': {'worker': CHECK_UNAVAILABLE},
        }
        assert 'synthetic-secret' not in response.text
        assert 'synthetic-readiness-detail' not in response.text
        assert response.headers['cache-control'] == 'no-store'
        assert response.headers['x-content-type-options'] == 'nosniff'
        assert response.headers['referrer-policy'] == 'no-referrer'
        assert response.headers['x-frame-options'] == 'DENY'
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_worker_loop_heartbeats_keep_idle_and_long_running_slots_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(health_module, 'WORKER_HEARTBEAT_STALE_SECONDS', 0.2)
    monkeypatch.setattr(worker_module, 'WORKER_HEARTBEAT_INTERVAL_SECONDS', 0.02)
    monkeypatch.setattr(worker_module, 'POLL_SECONDS', 0.02)
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 1.0)

    async def initialize(_settings: Any) -> None:
        return None

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)

    database_path = tmp_path / 'business.db'
    queue = SQLiteJobQueue(str(database_path))
    repository = BusinessRepository(str(database_path))
    settings = HealthSettings(str(database_path))
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=object(),  # type: ignore[arg-type]
        settings=settings,
        worker_id='loop-health-worker',
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def dispatch(_job: Any, _cancelled: Any, _watch: Any) -> dict[str, bool]:
        started.set()
        await release.wait()
        return {'ok': True}

    monkeypatch.setattr(worker, '_dispatch', dispatch)
    job = queue.enqueue('synthetic_health_job', {}, max_attempts=1)
    run_task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert worker.health_tracker.ready() is True

        await asyncio.sleep(0.5)
        assert worker.health_tracker.ready() is True

        release.set()
        for _ in range(100):
            if queue.get(job.job_id).status is JobStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.02)
        assert queue.get(job.job_id).status is JobStatus.SUCCEEDED

        await asyncio.sleep(0.5)
        assert worker.health_tracker.ready() is True
    finally:
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_main_starts_health_server_around_run_forever(tmp_path, monkeypatch):
    database_path = tmp_path / 'business.db'
    settings = HealthSettings(str(database_path))
    monkeypatch.setattr(worker_module, 'get_settings', lambda: settings)
    monkeypatch.setattr(worker_module, 'get_document_store', lambda: object())
    events: list[str] = []

    class FakeServer:
        async def __aenter__(self) -> FakeServer:
            events.append('enter_health_server')
            return self

        async def __aexit__(self, *_args: Any) -> None:
            events.append('exit_health_server')

    async def start_server(worker: BusinessJobWorker, server_settings: Any) -> FakeServer:
        assert server_settings is settings
        expected_worker_id = f'business-worker-{worker_module.os.getpid()}-1'
        assert worker.health_tracker.expected_worker_ids == frozenset({expected_worker_id})
        events.append('start_health_server')
        return FakeServer()

    async def run_forever(self: BusinessJobWorker) -> None:
        events.append('run_forever')

    monkeypatch.setattr(worker_module, '_start_worker_health_server', start_server)
    monkeypatch.setattr(worker_module.BusinessJobWorker, 'run_forever', run_forever)

    await worker_module.main()

    assert events == [
        'start_health_server',
        'enter_health_server',
        'run_forever',
        'exit_health_server',
    ]


@pytest.mark.asyncio
async def test_probe_cli_exit_codes_and_role_detection(monkeypatch, capsys):
    assert API_READINESS_URL == 'http://127.0.0.1:8000/readyz'
    assert WORKER_READINESS_URL == 'http://127.0.0.1:8081/readyz'
    assert (
        resolve_probe_url(
            ['python', '-m', 'uvicorn', 'graph_service.business_app:app', '--port', '8000']
        )
        == API_READINESS_URL
    )
    assert (
        resolve_probe_url(['/opt/server-venv/bin/python', '-m', 'graph_service.business.worker'])
        == WORKER_READINESS_URL
    )
    assert resolve_probe_url(['python', '-c', 'pass']) == API_READINESS_URL

    async def handle_ready(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await _write_probe_response(reader, writer, 200)

    server = await asyncio.start_server(
        handle_ready,
        '127.0.0.1',
        0,
    )
    port = server.sockets[0].getsockname()[1]
    ready_url = f'http://127.0.0.1:{port}/readyz'
    try:
        assert await asyncio.to_thread(probe_url, ready_url, timeout_seconds=0.5) is True
        assert await asyncio.to_thread(probe_main, ['--url', ready_url]) == 0
        assert probe_main(['--role', 'worker', '--url', ready_url]) == 2
        assert probe_main(['--role', 'invalid']) == 2
        assert probe_main(['--unknown']) == 2
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err == ''

        monkeypatch.setattr(health_probe_module, 'WORKER_READINESS_URL', ready_url)
        monkeypatch.setattr(
            health_probe_module,
            'read_process_cmdline',
            lambda: ['python', '-m', 'graph_service.business.worker'],
        )
        assert await asyncio.to_thread(probe_main, []) == 0
        monkeypatch.setattr(health_probe_module, 'API_READINESS_URL', ready_url)
        monkeypatch.setattr(
            health_probe_module,
            'read_process_cmdline',
            lambda: ['python', '-m', 'uvicorn', 'graph_service.business_app:app'],
        )
        assert await asyncio.to_thread(probe_main, []) == 0
    finally:
        server.close()
        await server.wait_closed()

    async def handle_failing(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await _write_probe_response(reader, writer, 503)

    failing_server = await asyncio.start_server(
        handle_failing,
        '127.0.0.1',
        0,
    )
    failing_port = failing_server.sockets[0].getsockname()[1]
    failing_url = f'http://127.0.0.1:{failing_port}/readyz'
    try:
        assert await asyncio.to_thread(probe_url, failing_url, timeout_seconds=0.5) is False
        assert await asyncio.to_thread(probe_main, ['--url', failing_url]) == 1
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err == ''
    finally:
        failing_server.close()
        await failing_server.wait_closed()


async def _write_probe_response(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    status_code: int,
) -> None:
    try:
        await reader.readuntil(b'\r\n\r\n')
        body = b'{"status":"ready"}' if status_code == 200 else b'{"status":"not_ready"}'
        reason = 'OK' if status_code == 200 else 'Service Unavailable'
        response = (
            f'HTTP/1.1 {status_code} {reason}\r\n'
            'Content-Type: application/json\r\n'
            f'Content-Length: {len(body)}\r\n'
            'Connection: close\r\n'
            '\r\n'
        ).encode('ascii') + body
        writer.write(response)
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


def test_business_image_and_compose_probes_use_readiness_without_new_ports():
    business_compose = yaml.safe_load((ROOT / 'docker-compose.business.yml').read_text())
    dev_compose = yaml.safe_load((ROOT / 'docker-compose.dev.yml').read_text())
    dockerfile = (ROOT / 'server' / 'Dockerfile.business').read_text()

    business_services = business_compose['services']
    dev_services = dev_compose['services']
    for compose_services, python in (
        (business_services, 'python'),
        (dev_services, '/opt/server-venv/bin/python'),
    ):
        for service, url in (
            ('business-api', 'http://127.0.0.1:8000/readyz'),
            ('business-worker', 'http://127.0.0.1:8081/readyz'),
        ):
            healthcheck = compose_services[service]['healthcheck']
            test = healthcheck['test']
            assert test[:4] == ['CMD', python, '-m', 'graph_service.business.health_probe']
            assert test[-2:] == ['--url', url]
            assert healthcheck['interval'] == '30s'
            assert healthcheck['timeout'] == '5s'
            assert healthcheck['retries'] == 3
            assert healthcheck['start_period'] == '20s'
    assert 'ports' not in business_services['business-api']
    assert 'ports' not in business_services['business-worker']
    assert 'ports' not in business_services['neo4j']
    assert dev_services['business-api']['ports'] == ['127.0.0.1:8010:8000']
    assert 'ports' not in dev_services['business-worker']
    assert 'HEALTHCHECK' in dockerfile
    assert 'graph_service.business.health_probe' in dockerfile
    assert 'socket.create_connection' not in dockerfile
    assert 'urllib.request.urlopen' not in dockerfile
    assert 'socket.create_connection' not in (ROOT / 'docker-compose.business.yml').read_text()
    assert 'socket.create_connection' not in (ROOT / 'docker-compose.dev.yml').read_text()
