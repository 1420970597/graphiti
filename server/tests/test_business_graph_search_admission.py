from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.graph_router import (
    GRAPH_SEARCH_CAPACITY_DETAIL,
    GRAPH_SEARCH_TIMEOUT_DETAIL,
    admit_graph_search,
)
from graph_service.business.repository import BusinessRepository
from graph_service.zep_graphiti import get_graphiti
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti as real_get_graphiti


GRAPH_SCOPE = 'public-books-graph'


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'public-books'},
        graph_scopes={GRAPH_SCOPE},
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_business_repository,
        get_business_principal,
        get_graphiti,
        real_get_graphiti,
    ):
        app.dependency_overrides.pop(dependency, None)


class BlockingGraph:
    def __init__(self) -> None:
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
            entity=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
        )
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuid=lambda *a, **k: None))
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def search(self, **kwargs: Any) -> SimpleNamespace:
        self.started.set()
        await self.release.wait()
        return SimpleNamespace(nodes=[], edges=[])


@pytest.mark.asyncio
async def test_graph_search_concurrency_rejection(client, monkeypatch):
    import graph_service.business.graph_router as graph_router_module

    monkeypatch.setattr(graph_router_module, 'MAX_CONCURRENT_GRAPH_SEARCHES', 1)

    blocking = BlockingGraph()
    app.dependency_overrides[get_graphiti] = lambda: blocking

    first = asyncio.create_task(
        client.get(
            '/api/v1/graph/search',
            params={'graph_scope': GRAPH_SCOPE, 'query': 'Alpha relation'},
        )
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=2)

    second = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'Alpha relation'},
    )
    assert second.status_code == 503
    assert second.json()['detail'] == GRAPH_SEARCH_CAPACITY_DETAIL
    assert second.headers.get('retry-after') == '5'

    blocking.release.set()
    first_response = await asyncio.wait_for(first, timeout=2)
    assert first_response.status_code == 200


@pytest.mark.asyncio
async def test_graph_search_timeout(client, monkeypatch):
    import graph_service.business.graph_router as graph_router_module

    monkeypatch.setattr(graph_router_module, 'GRAPH_SEARCH_TIMEOUT_SECONDS', 0.05)

    class SlowGraph:
        def __init__(self) -> None:
            self.nodes = SimpleNamespace(
                episode=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
                entity=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
            )
            self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuid=lambda *a, **k: None))

        async def search(self, **kwargs: Any) -> SimpleNamespace:
            await asyncio.sleep(1)
            return SimpleNamespace(nodes=[], edges=[])

    slow = SlowGraph()
    app.dependency_overrides[get_graphiti] = lambda: slow

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'Alpha relation'},
    )
    assert response.status_code == 504
    assert response.json()['detail'] == GRAPH_SEARCH_TIMEOUT_DETAIL


@pytest.mark.asyncio
async def test_graph_search_does_not_leak_client_on_timeout(client, monkeypatch):
    import graph_service.business.graph_router as graph_router_module

    monkeypatch.setattr(graph_router_module, 'GRAPH_SEARCH_TIMEOUT_SECONDS', 0.05)

    closed = {'value': False}

    class ClosingGraph:
        def __init__(self) -> None:
            self.nodes = SimpleNamespace(
                episode=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
                entity=SimpleNamespace(get_by_uuids=lambda *a, **k: []),
            )
            self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuid=lambda *a, **k: None))

        async def search(self, **kwargs: Any) -> SimpleNamespace:
            await asyncio.sleep(1)
            return SimpleNamespace(nodes=[], edges=[])

        async def close(self) -> None:
            closed['value'] = True

    instances: list[ClosingGraph] = []

    async def override() -> AsyncIterator[Any]:
        graph = ClosingGraph()
        instances.append(graph)
        try:
            yield graph
        finally:
            await graph.close()

    app.dependency_overrides[get_graphiti] = override

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'Alpha relation'},
    )
    assert response.status_code == 504
    assert instances
    assert closed['value'] is True


def test_graph_search_candidate_amplification_is_bounded():
    from graph_service.business.retrieval import authorization_search_candidate_limits

    limits = authorization_search_candidate_limits(25)
    assert limits[-1] <= 1000
    assert len(limits) <= 5
    assert all(isinstance(item, int) and item >= 1 for item in limits)