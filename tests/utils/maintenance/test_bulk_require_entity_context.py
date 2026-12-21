"""Tests for require_entity_context in batch node deduplication."""

from unittest.mock import MagicMock

import pytest

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils import bulk_utils
from graphiti_core.utils.datetime_utils import utc_now
from tests.llm_runtime_helpers import make_llm_runtime


def _make_episode(uuid_suffix: str, *, group_id: str = 'group') -> EpisodicNode:
    return EpisodicNode(
        name=f'episode-{uuid_suffix}',
        group_id=group_id,
        labels=[],
        source=EpisodeType.message,
        content='content',
        source_description='test',
        created_at=utc_now(),
        valid_at=utc_now(),
    )


def _make_clients(*, require_entity_context: bool = True) -> GraphitiClients:
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    clients = GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        llm_runtime=make_llm_runtime(llm_client),
        max_coroutines=None,
    )
    clients.require_entity_context = require_entity_context
    return clients


async def _fake_bulk_first_pass(
    clients_arg,
    nodes_arg,
    episode_arg,
    previous_episodes_arg,
    entity_types_arg,
    **kwargs,
):
    return nodes_arg, {node.uuid: node.uuid for node in nodes_arg}, []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('first_name', 'second_name'),
    [
        ('Alice Smith', 'Alice Smith'),
        ('Charlie Parker', 'Charley Parker'),
    ],
)
async def test_dedupe_nodes_bulk_strict_keeps_name_matches_separate(
    monkeypatch, first_name, second_name
):
    clients = _make_clients(require_entity_context=True)
    episode_one = _make_episode('one')
    episode_two = _make_episode('two')
    first = EntityNode(
        uuid='first',
        name=first_name,
        group_id='group',
        summary='First entity context.',
        attributes={'role': 'first'},
    )
    second = EntityNode(
        uuid='second',
        name=second_name,
        group_id='group',
        summary='Second entity context.',
        attributes={'role': 'second'},
    )
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', _fake_bulk_first_pass)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[first], [second]],
        [(episode_one, []), (episode_two, [])],
    )

    assert nodes_by_episode[episode_one.uuid] == [first]
    assert nodes_by_episode[episode_two.uuid] == [second]
    assert uuid_map[second.uuid] == second.uuid
    assert first.attributes == {'role': 'first'}
    assert second.attributes == {'role': 'second'}


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_strict_merges_same_uuid(monkeypatch):
    clients = _make_clients(require_entity_context=True)
    episode_one = _make_episode('uuid-one')
    episode_two = _make_episode('uuid-two')
    first = EntityNode(
        uuid='shared-uuid',
        name='Alice Smith',
        group_id='group',
        labels=['Entity'],
    )
    second = EntityNode(
        uuid='shared-uuid',
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
    )
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', _fake_bulk_first_pass)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[first], [second]],
        [(episode_one, []), (episode_two, [])],
    )

    assert nodes_by_episode[episode_one.uuid] == [first]
    assert nodes_by_episode[episode_two.uuid] == [first]
    assert first.labels == ['Entity', 'Person']
    assert uuid_map[second.uuid] == first.uuid


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_strict_merges_unique_identity_match(monkeypatch):
    clients = _make_clients(require_entity_context=True)
    episode_one = _make_episode('identity-one')
    episode_two = _make_episode('identity-two')
    first = EntityNode(
        uuid='first',
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alice@example.com'},
    )
    second = EntityNode(
        uuid='second',
        name='Alicia Jones',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': ' alice@example.com ', 'title': 'engineer'},
    )
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', _fake_bulk_first_pass)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[first], [second]],
        [(episode_one, []), (episode_two, [])],
        identity_properties={'Person': ['email']},
    )

    assert nodes_by_episode[episode_one.uuid] == [first]
    assert nodes_by_episode[episode_two.uuid] == [first]
    assert uuid_map[second.uuid] == first.uuid
    assert first.attributes['title'] == 'engineer'


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_default_still_merges_exact_name(monkeypatch):
    clients = _make_clients(require_entity_context=False)
    episode_one = _make_episode('default-one')
    episode_two = _make_episode('default-two')
    first = EntityNode(uuid='first', name='Alice Smith', group_id='group')
    second = EntityNode(uuid='second', name='Alice Smith', group_id='group')
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', _fake_bulk_first_pass)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[first], [second]],
        [(episode_one, []), (episode_two, [])],
    )

    assert nodes_by_episode[episode_one.uuid] == [first]
    assert nodes_by_episode[episode_two.uuid] == [first]
    assert uuid_map[second.uuid] == first.uuid
