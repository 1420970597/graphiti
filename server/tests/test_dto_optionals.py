import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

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

    async def override_get_graphiti_factory():
        return _FakeGraphitiFactory(_FakeGraphiti([]))

    app.dependency_overrides[get_settings] = override_get_settings
    app.dependency_overrides[get_graphiti_factory] = override_get_graphiti_factory
    yield AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_graphiti_factory, None)


class _FakeGraphiti:
    def __init__(self, queries):
        self.queries = queries

    async def search(self, **kwargs):
        self.queries.append(kwargs)
        return SimpleNamespace(edges=[])


class _FakeGraphitiFactory:
    def __init__(self, graphiti):
        self.graphiti = graphiti

    @asynccontextmanager
    async def __call__(self):
        yield self.graphiti


def test_openapi_distinguishes_optional_request_fields_from_required_fields():
    schemas = app.openapi()['components']['schemas']

    message_required = set(schemas['Message'].get('required', []))
    memory_required = set(schemas['GetMemoryRequest'].get('required', []))

    # Confirmed optional request fields are omittable.
    assert 'role' not in message_required
    assert 'center_node_uuid' not in memory_required
    # Fields that already had a default stay omittable.
    assert 'uuid' not in message_required
    # Fields whose omission is invalid stay required.
    assert {'content', 'role_type'} <= message_required
    assert {'group_id', 'messages'} <= memory_required


@pytest.mark.asyncio
async def test_add_messages_accepts_omitted_null_and_explicit_role(client, monkeypatch):
    recorded = []
    completed = asyncio.Event()

    class FakeGraphitiClient:
        async def add_episode(self, **kwargs):
            recorded.append(kwargs)
            if len(recorded) == 3:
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
                    'group_id': 'dto-optionals',
                    'messages': [
                        {'content': 'omitted', 'role_type': 'user'},
                        {'content': 'explicit null', 'role_type': 'assistant', 'role': None},
                        {'content': 'explicit role', 'role_type': 'user', 'role': 'Custom Bot'},
                    ],
                },
            )
        assert response.status_code == 202
        await asyncio.wait_for(completed.wait(), timeout=5)
    finally:
        await worker.stop()

    assert [call['episode_body'] for call in recorded] == [
        '(user): omitted',
        '(assistant): explicit null',
        'Custom Bot(user): explicit role',
    ]


@pytest.mark.asyncio
async def test_get_memory_accepts_omitted_null_and_explicit_center_node_uuid(client):
    queries = []
    async def override_get_graphiti_factory():
        return _FakeGraphitiFactory(_FakeGraphiti(queries))

    app.dependency_overrides[get_graphiti_factory] = override_get_graphiti_factory

    payload = {
        'group_id': 'dto-optionals',
        'messages': [{'content': 'hello', 'role_type': 'user', 'role': None}],
    }
    async with client as test_client:
        responses = [
            await test_client.post('/get-memory', json=payload),
            await test_client.post('/get-memory', json={**payload, 'center_node_uuid': None}),
            await test_client.post('/get-memory', json={**payload, 'center_node_uuid': 'node-1'}),
        ]

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert len(queries) == 3


@pytest.mark.asyncio
async def test_existing_required_fields_are_still_rejected_when_omitted(client):
    async with client as test_client:
        missing_message_fields = await test_client.post(
            '/messages', json={'group_id': 'g', 'messages': [{'content': 'x'}]}
        )
        missing_memory_fields = await test_client.post('/get-memory', json={})

    assert missing_message_fields.status_code == 422
    assert missing_memory_fields.status_code == 422
