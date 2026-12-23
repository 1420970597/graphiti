"""Entry-point group ID validation for the reference REST service.

The tests drive the ASGI app directly and use stub graph clients, so no
database, model provider, or real deletion path is ever executed.
"""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from httpx import ASGITransport, AsyncClient

from graph_service import zep_graphiti
from graph_service.config import get_settings
from graph_service.main import app
from graph_service.routers import ingest

pytestmark = pytest.mark.asyncio

GROUP_ID_PATTERN = r'^[A-Za-z0-9_-]+$'
GROUP_ID_MAX_LENGTH = 256

INVALID_GROUP_IDS = [
    '',
    ' ',
    ' leading',
    'trailing ',
    'two words',
    'user@example.com',
    'group.id',
    'group/id',
    '用户',
    'line\nbreak',
    'trailing\n',
    'x' * (GROUP_ID_MAX_LENGTH + 1),
]

VALID_GROUP_IDS = ['g', 'Group_1-test', '0', '_-', 'a' * GROUP_ID_MAX_LENGTH]

# A slash cannot be represented inside one path segment, and an empty segment
# does not match the route at all.
INVALID_PATH_GROUP_IDS = [value for value in INVALID_GROUP_IDS if value and '/' not in value]


class StubGraphiti:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.closed = 0

    async def close(self):
        self.closed += 1

    async def save_entity_node(self, **kwargs):
        self.calls.append(('save_entity_node', kwargs))
        return kwargs

    async def delete_entity_edge(self, uuid: str, group_id: str):
        self.calls.append(('delete_entity_edge', uuid, group_id))

    async def delete_group(self, group_id: str):
        self.calls.append(('delete_group', group_id))

    async def delete_episodic_node(self, uuid: str, group_id: str):
        self.calls.append(('delete_episodic_node', uuid, group_id))

    async def get_entity_edge(self, uuid: str, group_id: str):
        self.calls.append(('get_entity_edge', uuid, group_id))
        now = datetime.now(UTC)
        return SimpleNamespace(
            uuid=uuid,
            name='edge',
            fact='fact',
            valid_at=now,
            invalid_at=None,
            created_at=now,
            expired_at=None,
            source_node_uuid='source-node',
            target_node_uuid='target-node',
            episodes=[],
        )

    async def retrieve_episodes(self, **kwargs):
        self.calls.append(('retrieve_episodes', kwargs))
        return []

    async def search(self, **kwargs):
        self.calls.append(('search', kwargs))
        return SimpleNamespace(edges=[])


class RecordingQueue:
    def __init__(self) -> None:
        self.items: list = []

    async def put(self, item):
        self.items.append(item)


class RecordingWorker:
    def __init__(self) -> None:
        self.queue = RecordingQueue()


@pytest.fixture
def graphiti_stub(monkeypatch):
    stub = StubGraphiti()
    monkeypatch.setattr(zep_graphiti, '_create_graphiti_client', lambda settings: stub)
    return stub


@pytest.fixture
def client():
    async def override_get_settings():
        return object()

    app.dependency_overrides[get_settings] = override_get_settings
    yield AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False), base_url='http://test'
    )
    app.dependency_overrides.pop(get_settings, None)


def message() -> dict:
    return {'content': 'hello', 'role_type': 'user', 'role': 'user'}


def messages_payload(group_id):
    return {'group_id': group_id, 'messages': [message()]}


INVALID_GROUP_ROUTES = [
    ('delete', '/group/bad.id', {}),
    ('get', '/entity-edge/edge-1', {'params': {'group_id': 'bad.id'}}),
    ('delete', '/entity-edge/edge-1', {'params': {'group_id': 'bad.id'}}),
    ('delete', '/episode/episode-1', {'params': {'group_id': 'bad.id'}}),
    ('get', '/episodes/bad.id', {'params': {'last_n': 1}}),
    ('post', '/entity-node', {'json': {'uuid': 'node-1', 'group_id': 'bad.id', 'name': 'node'}}),
    ('post', '/search', {'json': {'group_ids': ['bad.id'], 'query': 'x'}}),
    (
        'post',
        '/get-memory',
        {'json': {'group_id': 'bad.id', 'center_node_uuid': None, 'messages': [message()]}},
    ),
]


@pytest.mark.parametrize(('method', 'path', 'kwargs'), INVALID_GROUP_ROUTES)
async def test_invalid_group_ids_are_rejected_before_client_construction(
    client, monkeypatch, method, path, kwargs
):
    """Drive the real routes and fail the client-construction seam if it is reached.

    The fake constructor raises, so a response other than 422 also proves that a
    construction failure cannot mask the validation error.
    """
    constructions = []

    def create_client(settings):
        constructions.append(settings)
        raise RuntimeError('graph client construction failed')

    monkeypatch.setattr(zep_graphiti, '_create_graphiti_client', create_client)

    async with client as test_client:
        response = await getattr(test_client, method)(path, **kwargs)

    assert response.status_code == 422
    assert constructions == []


@pytest.mark.parametrize('group_id', INVALID_GROUP_IDS)
async def test_invalid_messages_group_id_is_rejected_before_enqueue(client, monkeypatch, group_id):
    worker = RecordingWorker()
    monkeypatch.setattr(ingest, 'async_worker', worker)

    def create_client(settings):
        raise AssertionError('invalid group_id must not create a graph client')

    monkeypatch.setattr(ingest, '_create_graphiti_client', create_client)

    async with client as test_client:
        response = await test_client.post('/messages', json=messages_payload(group_id))

    assert response.status_code == 422
    assert 'group_id' in response.json()['detail'][0]['loc']
    assert worker.queue.items == []


@pytest.mark.parametrize('group_id', VALID_GROUP_IDS)
async def test_valid_messages_group_id_is_accepted_and_enqueued(client, monkeypatch, group_id):
    worker = RecordingWorker()
    monkeypatch.setattr(ingest, 'async_worker', worker)

    async with client as test_client:
        response = await test_client.post('/messages', json=messages_payload(group_id))

    assert response.status_code == 202
    assert len(worker.queue.items) == 1


@pytest.mark.parametrize('group_id', INVALID_GROUP_IDS)
async def test_invalid_body_group_ids_are_rejected(client, graphiti_stub, group_id):
    payloads = [
        ('/entity-node', {'uuid': 'node-1', 'group_id': group_id, 'name': 'node'}),
        ('/search', {'group_ids': [group_id], 'query': 'x'}),
        (
            '/get-memory',
            {'group_id': group_id, 'center_node_uuid': None, 'messages': [message()]},
        ),
    ]

    async with client as test_client:
        responses = [await test_client.post(path, json=payload) for path, payload in payloads]

    assert [response.status_code for response in responses] == [422, 422, 422]
    assert graphiti_stub.calls == []
    assert graphiti_stub.closed == 0


async def test_valid_body_group_ids_reach_handlers(client, graphiti_stub):
    async with client as test_client:
        entity = await test_client.post(
            '/entity-node', json={'uuid': 'node-1', 'group_id': 'Group_1', 'name': 'node'}
        )
        search = await test_client.post('/search', json={'group_ids': ['Group_1'], 'query': ''})
        memory = await test_client.post(
            '/get-memory',
            json={'group_id': 'Group_1', 'center_node_uuid': None, 'messages': [message()]},
        )

    assert [entity.status_code, search.status_code, memory.status_code] == [201, 200, 200]
    assert [call[0] for call in graphiti_stub.calls] == [
        'save_entity_node',
        'search',
        'search',
    ]
    assert graphiti_stub.closed == 3
    # The empty query stays valid as long as the group list is non-empty.
    assert graphiti_stub.calls[1][1]['query'] == ''


@pytest.mark.parametrize('group_ids', [[], ['valid', ''], ['valid', 'bad@id'], [123]])
async def test_search_group_ids_keep_min_length_and_item_validation(
    client, graphiti_stub, group_ids
):
    async with client as test_client:
        response = await test_client.post('/search', json={'group_ids': group_ids, 'query': 'x'})

    assert response.status_code == 422
    assert graphiti_stub.calls == []
    assert graphiti_stub.closed == 0


@pytest.mark.parametrize('group_id', INVALID_GROUP_IDS)
async def test_invalid_query_group_ids_are_rejected(client, graphiti_stub, group_id):
    async with client as test_client:
        get_edge = await test_client.get('/entity-edge/edge-1', params={'group_id': group_id})
        delete_edge = await test_client.delete('/entity-edge/edge-1', params={'group_id': group_id})
        delete_episode = await test_client.delete(
            '/episode/episode-1', params={'group_id': group_id}
        )

    assert [
        get_edge.status_code,
        delete_edge.status_code,
        delete_episode.status_code,
    ] == [422, 422, 422]
    assert graphiti_stub.calls == []
    assert graphiti_stub.closed == 0


@pytest.mark.parametrize('group_id', INVALID_PATH_GROUP_IDS)
async def test_invalid_path_group_ids_are_rejected(client, graphiti_stub, group_id):
    encoded = quote(group_id, safe='')
    async with client as test_client:
        episodes = await test_client.get(f'/episodes/{encoded}', params={'last_n': 1})
        delete_group = await test_client.delete(f'/group/{encoded}')

    assert episodes.status_code == 422
    assert delete_group.status_code == 422
    assert graphiti_stub.calls == []
    assert graphiti_stub.closed == 0


async def test_valid_query_and_path_group_ids_reach_stubbed_handlers(client, graphiti_stub):
    async with client as test_client:
        edge = await test_client.get('/entity-edge/edge-1', params={'group_id': 'Group_1'})
        delete_edge = await test_client.delete(
            '/entity-edge/edge-1', params={'group_id': 'Group_1'}
        )
        delete_episode = await test_client.delete(
            '/episode/episode-1', params={'group_id': 'Group_1'}
        )
        episodes = await test_client.get('/episodes/Group_1', params={'last_n': 2})
        delete_group = await test_client.delete('/group/Group_1')

    assert [
        edge.status_code,
        delete_edge.status_code,
        delete_episode.status_code,
        episodes.status_code,
        delete_group.status_code,
    ] == [200, 200, 200, 200, 200]
    assert [call[0] for call in graphiti_stub.calls] == [
        'get_entity_edge',
        'delete_entity_edge',
        'delete_episodic_node',
        'retrieve_episodes',
        'delete_group',
    ]
    assert graphiti_stub.closed == 5


@pytest.mark.parametrize(
    'payload',
    [
        {'group_id': 123, 'messages': [message()]},
        {'group_id': ['g'], 'messages': [message()]},
    ],
)
async def test_messages_group_id_is_not_coerced(client, monkeypatch, payload):
    worker = RecordingWorker()
    monkeypatch.setattr(ingest, 'async_worker', worker)

    async with client as test_client:
        response = await test_client.post('/messages', json=payload)

    assert response.status_code == 422
    assert worker.queue.items == []


def resolve_schema(schema: dict, document: dict) -> dict:
    if '$ref' in schema:
        name = schema['$ref'].rsplit('/', 1)[-1]
        return document['components']['schemas'][name]
    return schema


def assert_group_id_contract(schema: dict) -> None:
    assert schema['pattern'] == GROUP_ID_PATTERN
    assert schema['minLength'] == 1
    assert schema['maxLength'] == GROUP_ID_MAX_LENGTH
    assert schema['examples']


async def test_openapi_documents_the_group_id_contract(client):
    async with client as test_client:
        response = await test_client.get('/openapi.json')

    assert response.status_code == 200
    document = response.json()

    expected_group_inputs = {
        ('/messages', 'post', 'body', 'group_id'),
        ('/entity-node', 'post', 'body', 'group_id'),
        ('/search', 'post', 'body', 'group_ids'),
        ('/get-memory', 'post', 'body', 'group_id'),
        ('/entity-edge/{uuid}', 'get', 'query', 'group_id'),
        ('/entity-edge/{uuid}', 'delete', 'query', 'group_id'),
        ('/episode/{uuid}', 'delete', 'query', 'group_id'),
        ('/episodes/{group_id}', 'get', 'path', 'group_id'),
        ('/group/{group_id}', 'delete', 'path', 'group_id'),
    }

    seen_group_inputs = set()
    for path, operations in document['paths'].items():
        for method, operation in operations.items():
            if method not in {'get', 'post', 'put', 'patch', 'delete'}:
                continue
            for media in operation.get('requestBody', {}).get('content', {}).values():
                schema = resolve_schema(media['schema'], document)
                for name, field_schema in schema.get('properties', {}).items():
                    if name == 'group_id':
                        assert_group_id_contract(resolve_schema(field_schema, document))
                        seen_group_inputs.add((path, method, 'body', name))
                    elif name == 'group_ids':
                        assert field_schema['minItems'] == 1
                        assert_group_id_contract(resolve_schema(field_schema['items'], document))
                        seen_group_inputs.add((path, method, 'body', name))
            for parameter in operation.get('parameters', []):
                if parameter['name'] == 'group_id':
                    assert_group_id_contract(resolve_schema(parameter['schema'], document))
                    seen_group_inputs.add((path, method, parameter['in'], 'group_id'))

    assert seen_group_inputs == expected_group_inputs


async def test_unmatched_group_paths_return_404(client):
    async with client as test_client:
        missing_segment = await test_client.delete('/group/')
        decoded_slash = await test_client.delete('/group/group%2Fid')

    assert missing_segment.status_code == 404
    assert decoded_slash.status_code == 404


async def test_client_is_closed_when_the_handler_fails(client, graphiti_stub, monkeypatch):
    async def fail(group_id):
        raise RuntimeError('handler failed')

    monkeypatch.setattr(graphiti_stub, 'delete_group', fail)

    async with client as test_client:
        response = await test_client.delete('/group/Group_1')

    assert response.status_code == 500
    assert graphiti_stub.closed == 1


async def test_client_is_closed_when_the_request_is_cancelled(client, graphiti_stub, monkeypatch):
    started = asyncio.Event()

    async def block(**kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(graphiti_stub, 'search', block)

    async with client as test_client:
        task = asyncio.create_task(
            test_client.post('/search', json={'group_ids': ['Group_1'], 'query': 'x'})
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert graphiti_stub.closed == 1
