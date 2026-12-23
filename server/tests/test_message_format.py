import asyncio
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from graph_service.config import get_settings
from graph_service.main import app
from graph_service.routers import ingest
from graph_service.zep_graphiti import get_graphiti_factory


@pytest.fixture
def client():
    async def override_get_settings():
        return object()

    app.dependency_overrides[get_settings] = override_get_settings
    yield AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
    app.dependency_overrides.pop(get_settings, None)


@pytest.mark.asyncio
async def test_ingestion_stores_messages_as_role_parenthesized_role_type(client, monkeypatch):
    stored_bodies = []
    completed = asyncio.Event()

    class FakeGraphitiClient:
        async def add_episode(self, **kwargs):
            stored_bodies.append(kwargs['episode_body'])
            if len(stored_bodies) == 3:
                completed.set()

        async def close(self):
            pass

    monkeypatch.setattr(ingest, '_create_graphiti_client', lambda settings: FakeGraphitiClient())
    worker = ingest.AsyncWorker()
    monkeypatch.setattr(ingest, 'async_worker', worker)

    await worker.start()
    try:
        async with client as test_client:
            response = await test_client.post(
                '/messages',
                json={
                    'group_id': 'message-format-group',
                    'messages': [
                        {
                            'uuid': 'message-format-1',
                            'content': 'first',
                            'role_type': 'user',
                            'role': 'Alice',
                        },
                        {
                            'uuid': 'message-format-2',
                            'content': 'second',
                            'role_type': 'assistant',
                            'role': None,
                        },
                        {
                            'uuid': 'message-format-3',
                            'content': 'third\nline',
                            'role_type': 'system',
                            'role': 'Bob',
                        },
                    ],
                },
            )

        assert response.status_code == 202
        await asyncio.wait_for(completed.wait(), timeout=2)
    finally:
        await worker.stop()

    assert stored_bodies == [
        'Alice(user): first',
        '(assistant): second',
        'Bob(system): third\nline',
    ]


@pytest.mark.asyncio
async def test_get_memory_composes_query_with_shared_message_format(client):
    captured_queries = []

    class FakeGraphiti:
        async def search(self, **kwargs):
            captured_queries.append(kwargs['query'])

            class SearchResult:
                edges = []

            return SearchResult()

    class FakeGraphitiFactory:
        @asynccontextmanager
        async def __call__(self):
            yield FakeGraphiti()

    async def override_get_graphiti_factory():
        return FakeGraphitiFactory()

    app.dependency_overrides[get_graphiti_factory] = override_get_graphiti_factory
    try:
        async with client as test_client:
            response = await test_client.post(
                '/get-memory',
                json={
                    'group_id': 'message-format-group',
                    'center_node_uuid': None,
                    'messages': [
                        {'content': 'first', 'role_type': 'user', 'role': 'Alice'},
                        {'content': 'second', 'role_type': 'assistant', 'role': None},
                        {'content': 'third\nline', 'role_type': 'system', 'role': 'Bob'},
                    ],
                },
            )
    finally:
        app.dependency_overrides.pop(get_graphiti_factory, None)

    assert response.status_code == 200
    assert captured_queries == [
        'Alice(user): first\n(assistant): second\nBob(system): third\nline\n'
    ]
