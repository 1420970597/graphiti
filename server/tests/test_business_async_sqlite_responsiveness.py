"""Regression coverage for SQLite work blocking the business API event loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service import business_app as business_app_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.health import (
    CHECK_NOT_CONFIGURED,
    CHECK_READY,
    ReadinessReport,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business_app import app

USERNAME = 'synthetic-offload-admin'
PASSWORD = 'synthetic-offload-admin-password'
BLOCKED_CALL_LIMIT_SECONDS = 0.5
UNBLOCK_WATCHDOG_SECONDS = 2.0


def _start_watchdog(release: threading.Event) -> threading.Timer:
    """Release a blocked worker eventually so a regression cannot hang the suite."""

    def stop_waiting() -> None:
        release.set()

    timer = threading.Timer(UNBLOCK_WATCHDOG_SECONDS, stop_waiting)
    timer.daemon = True
    timer.start()
    return timer


def _stub_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: SimpleNamespace())

    async def fake_check_readiness(_settings: object) -> ReadinessReport:
        return ReadinessReport(
            checks={
                'sqlite': CHECK_READY,
                'neo4j': CHECK_READY,
                'llm': CHECK_READY,
                'embedding': CHECK_NOT_CONFIGURED,
            }
        )

    monkeypatch.setattr(business_app_module, 'check_readiness', fake_check_readiness)


@pytest_asyncio.fixture
async def business_stack(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'business-async-sqlite.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(
        database_path,
        bootstrap_username=USERNAME,
        bootstrap_password=PASSWORD,
        audit_repository=repository,
    )
    monkeypatch.setitem(app.dependency_overrides, get_business_user_store, lambda: users)
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url='http://business.test',
        ) as client:
            login = await client.post(
                '/api/v1/auth/login',
                json={'username': USERNAME, 'password': PASSWORD},
            )
            assert login.status_code == 200, login.text
            yield SimpleNamespace(
                client=client,
                repository=repository,
                users=users,
                headers={'Authorization': f'Bearer {login.json()["access_token"]}'},
            )
    finally:
        users.close()
        repository.close()


async def _assert_health_endpoints_responsive(
    client: AsyncClient,
) -> None:
    healthcheck = await asyncio.wait_for(client.get('/healthcheck'), timeout=0.5)
    readiness = await asyncio.wait_for(client.get('/readyz'), timeout=0.5)
    assert healthcheck.status_code == 200
    assert healthcheck.json() == {'status': 'healthy'}
    assert readiness.status_code == 200
    assert readiness.json()['status'] == 'ready'


@pytest.mark.asyncio
async def test_blocked_auth_session_lookup_keeps_health_endpoints_responsive(
    business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_readiness(monkeypatch)
    started = threading.Event()
    release = threading.Event()
    original_get_session_user = business_stack.users.get_session_user

    def blocking_get_session_user(token: str):
        started.set()
        if not release.wait(3):
            raise RuntimeError('synthetic auth release timed out')
        return original_get_session_user(token)

    monkeypatch.setattr(business_stack.users, 'get_session_user', blocking_get_session_user)
    watchdog = _start_watchdog(release)
    loop = asyncio.get_running_loop()
    launched = loop.time()
    request = asyncio.create_task(
        business_stack.client.get('/api/v1/me', headers=business_stack.headers)
    )
    try:
        assert await asyncio.to_thread(started.wait, 1.0)
        blocked_seconds = loop.time() - launched
        assert blocked_seconds < BLOCKED_CALL_LIMIT_SECONDS, (
            f'event loop was blocked for {blocked_seconds:.3f}s during auth lookup'
        )
        await _assert_health_endpoints_responsive(business_stack.client)
        assert not request.done()
    finally:
        watchdog.cancel()
        release.set()
        response = await request

    assert response.status_code == 200
    assert response.json()['subject'] == USERNAME


@pytest.mark.asyncio
async def test_blocked_request_audit_with_shared_lock_keeps_health_responsive(
    business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_readiness(monkeypatch)
    repository = business_stack.repository
    started = threading.Event()
    release = threading.Event()
    original_record_audit = repository.record_audit

    def blocking_record_audit(**kwargs):
        if kwargs.get('action') == 'GET':
            with repository._lock:
                started.set()
                if not release.wait(3):
                    raise RuntimeError('synthetic audit release timed out')
                return original_record_audit(**kwargs)
        return original_record_audit(**kwargs)

    monkeypatch.setattr(repository, 'record_audit', blocking_record_audit)
    watchdog = _start_watchdog(release)
    loop = asyncio.get_running_loop()
    launched = loop.time()
    first_request = asyncio.create_task(
        business_stack.client.get('/api/v1/me', headers=business_stack.headers)
    )
    second_request: asyncio.Task | None = None
    try:
        assert await asyncio.to_thread(started.wait, 1.0)
        blocked_seconds = loop.time() - launched
        assert blocked_seconds < BLOCKED_CALL_LIMIT_SECONDS, (
            f'event loop was blocked for {blocked_seconds:.3f}s during request audit'
        )
        # The blocked audit holds the repository/user-store shared lock; the
        # second request's session lookup waits on it in the threadpool.
        second_request = asyncio.create_task(
            business_stack.client.get('/api/v1/me', headers=business_stack.headers)
        )
        await asyncio.sleep(0.05)
        await _assert_health_endpoints_responsive(business_stack.client)
        assert not first_request.done()
        assert not second_request.done()
    finally:
        watchdog.cancel()
        release.set()
        pending = [task for task in (first_request, second_request) if task is not None]
        results = await asyncio.gather(*pending)

    first, second = results
    assert first.status_code == 200
    assert second.status_code == 200


@pytest.mark.asyncio
async def test_scheduled_maintenance_keeps_health_responsive(
    business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_readiness(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def blocking_maintenance(*_args, **_kwargs) -> None:
        started.set()
        if not release.wait(3):
            raise RuntimeError('synthetic maintenance release timed out')

    monkeypatch.setattr(
        business_app_module,
        '_run_scheduled_maintenance_once',
        blocking_maintenance,
    )
    watchdog = _start_watchdog(release)
    loop = asyncio.get_running_loop()
    launched = loop.time()
    task = asyncio.create_task(
        business_app_module._export_expiry_cleanup_loop(
            business_stack.repository,
            interval_seconds=0.01,
            settings=SimpleNamespace(),
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 1.0)
        blocked_seconds = loop.time() - launched
        assert blocked_seconds < BLOCKED_CALL_LIMIT_SECONDS, (
            f'event loop was blocked for {blocked_seconds:.3f}s during maintenance'
        )
        await _assert_health_endpoints_responsive(business_stack.client)
        assert not task.done()
    finally:
        watchdog.cancel()
        release.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_blocked_job_listing_keeps_health_endpoints_responsive(
    business_stack: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    _stub_readiness(monkeypatch)
    queue = SQLiteJobQueue(str(tmp_path / 'business-async-jobs.db'))
    monkeypatch.setitem(app.dependency_overrides, get_job_queue, lambda: queue)
    started = threading.Event()
    release = threading.Event()
    original_list_jobs_page = queue.list_jobs_page

    def blocking_list_jobs_page(*args, **kwargs):
        started.set()
        if not release.wait(3):
            raise RuntimeError('synthetic job listing release timed out')
        return original_list_jobs_page(*args, **kwargs)

    monkeypatch.setattr(queue, 'list_jobs_page', blocking_list_jobs_page)
    watchdog = _start_watchdog(release)
    loop = asyncio.get_running_loop()
    launched = loop.time()
    request = asyncio.create_task(
        business_stack.client.get('/api/v1/jobs', headers=business_stack.headers)
    )
    try:
        assert await asyncio.to_thread(started.wait, 1.0)
        blocked_seconds = loop.time() - launched
        assert blocked_seconds < BLOCKED_CALL_LIMIT_SECONDS, (
            f'event loop was blocked for {blocked_seconds:.3f}s during job listing'
        )
        await _assert_health_endpoints_responsive(business_stack.client)
        assert not request.done()
    finally:
        watchdog.cancel()
        release.set()
        response = await request
        queue.close()

    assert response.status_code == 200
    assert response.json() == []
