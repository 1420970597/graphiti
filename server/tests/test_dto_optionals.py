import asyncio
from types import SimpleNamespace

import pytest
from graphiti_core.errors import NodeNotFoundError
from httpx import ASGITransport, AsyncClient

from graph_service.config import get_settings
from graph_service.main import app
from graph_service.routers import ingest
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture
def client():
    async def override_get_settings():
        return object()

    async def override_get_graphiti():
        return _FakeGraphiti([])

    app.dependency_overrides[get_settings] = override_get_settings
    app.dependency_overrides[get_graphiti] = override_get_graphiti
    yield AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_graphiti, None)


class _FakeGraphiti:
    """Fake Graphiti whose entity lookups are scoped to a group, like the real namespace."""

    def __init__(self, queries, node_groups=None, lookup_errors=None):
        self.queries = queries
        self.lookups = []
        self._node_groups = node_groups or {}
        self._lookup_errors = lookup_errors or {}
        self.nodes = SimpleNamespace(entity=SimpleNamespace(get_by_uuid=self.get_entity_by_uuid))

    async def get_entity_by_uuid(self, uuid, group_id):
        self.lookups.append((uuid, group_id))
        if uuid in self._lookup_errors:
            raise self._lookup_errors[uuid]
        if self._node_groups.get(uuid) != group_id:
            raise NodeNotFoundError(uuid)
        return SimpleNamespace(uuid=uuid, group_id=group_id)

    async def search(self, **kwargs):
        self.queries.append(kwargs)
        return SimpleNamespace(edges=[])


def _memory_payload(**overrides):
    payload = {
        'group_id': 'group-1',
        'messages': [{'content': 'hello', 'role_type': 'user', 'role': 'user'}],
    }
    payload.update(overrides)
    return payload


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
async def test_get_memory_omitted_or_null_center_skips_lookup_and_keeps_default_reranker(client):
    queries = []
    fake = _FakeGraphiti(queries)
    app.dependency_overrides[get_graphiti] = lambda: fake

    payload = _memory_payload()
    async with client as test_client:
        responses = [
            await test_client.post('/get-memory', json=payload),
            await test_client.post('/get-memory', json={**payload, 'center_node_uuid': None}),
        ]

    assert [response.status_code for response in responses] == [200, 200]
    assert fake.lookups == []
    assert queries == [
        {'group_ids': ['group-1'], 'query': 'user(user): hello\n', 'limit': 10},
        {'group_ids': ['group-1'], 'query': 'user(user): hello\n', 'limit': 10},
    ]


@pytest.mark.asyncio
async def test_get_memory_forwards_scoped_center_with_node_distance_reranker(client):
    queries = []
    fake = _FakeGraphiti(queries, node_groups={'node-1': 'group-1'})
    app.dependency_overrides[get_graphiti] = lambda: fake

    async with client as test_client:
        response = await test_client.post(
            '/get-memory',
            json=_memory_payload(center_node_uuid='node-1', max_facts=3),
        )

    assert response.status_code == 200
    assert fake.lookups == [('node-1', 'group-1')]
    assert queries == [
        {
            'group_ids': ['group-1'],
            'query': 'user(user): hello\n',
            'limit': 3,
            'center_node_uuid': 'node-1',
            'reranker': 'node_distance',
        }
    ]


@pytest.mark.asyncio
async def test_get_memory_rejects_missing_and_other_group_centers_with_same_404(client):
    queries = []
    fake = _FakeGraphiti(queries, node_groups={'node-2': 'other-group'})
    app.dependency_overrides[get_graphiti] = lambda: fake

    async with client as test_client:
        responses = [
            await test_client.post('/get-memory', json=_memory_payload(center_node_uuid='node-1')),
            await test_client.post('/get-memory', json=_memory_payload(center_node_uuid='node-2')),
        ]

    assert [response.status_code for response in responses] == [404, 404]
    assert [response.json() for response in responses] == [
        {'detail': 'center node not found'},
        {'detail': 'center node not found'},
    ]
    assert fake.lookups == [('node-1', 'group-1'), ('node-2', 'group-1')]
    assert queries == []


@pytest.mark.asyncio
@pytest.mark.parametrize('center_node_uuid', ['', '   '])
async def test_get_memory_rejects_blank_center_without_lookup_or_search(client, center_node_uuid):
    queries = []
    fake = _FakeGraphiti(queries)
    app.dependency_overrides[get_graphiti] = lambda: fake

    async with client as test_client:
        response = await test_client.post(
            '/get-memory', json=_memory_payload(center_node_uuid=center_node_uuid)
        )

    assert response.status_code == 404
    assert response.json() == {'detail': 'center node not found'}
    assert fake.lookups == []
    assert queries == []


@pytest.mark.asyncio
async def test_get_memory_does_not_translate_unexpected_lookup_errors(client):
    queries = []
    fake = _FakeGraphiti(queries, lookup_errors={'node-1': RuntimeError('backend unavailable')})
    app.dependency_overrides[get_graphiti] = lambda: fake

    async with client as test_client:
        with pytest.raises(RuntimeError, match='backend unavailable'):
            await test_client.post('/get-memory', json=_memory_payload(center_node_uuid='node-1'))

    assert queries == []


@pytest.mark.asyncio
async def test_existing_required_fields_are_still_rejected_when_omitted(client):
    async with client as test_client:
        missing_message_fields = await test_client.post(
            '/messages', json={'group_id': 'g', 'messages': [{'content': 'x'}]}
        )
        missing_memory_fields = await test_client.post('/get-memory', json={})

    assert missing_message_fields.status_code == 422
    assert missing_memory_fields.status_code == 422
