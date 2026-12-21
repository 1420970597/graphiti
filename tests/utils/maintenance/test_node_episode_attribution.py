from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.prompts.extract_nodes import ExtractedEntity
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.node_operations import (
    _build_entity_types_context,
    _create_entity_nodes,
    extract_nodes,
)
from tests.llm_runtime_helpers import make_llm_runtime


def _make_clients():
    driver = MagicMock()
    embedder = MagicMock()
    cross_encoder = MagicMock()
    llm_client = MagicMock()
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate

    clients = GraphitiClients.model_construct(  # bypass validation to allow test doubles
        driver=driver,
        embedder=embedder,
        cross_encoder=cross_encoder,
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
    )

    return clients, llm_generate


def _make_episode(name: str = 'episode', group_id: str = 'group') -> EpisodicNode:
    return EpisodicNode(
        name=name,
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test',
        content='content',
        valid_at=utc_now(),
    )


def test_create_entity_nodes_multi_episode_drops_invalid_attribution_and_keeps_siblings():
    episodes = [_make_episode('one'), _make_episode('two')]
    entities = [
        ExtractedEntity(name='Missing', entity_type_id=0),
        ExtractedEntity(name='Empty', entity_type_id=0, episode_indices=[]),
        ExtractedEntity(name='OutOfRange', entity_type_id=0, episode_indices=[2]),
        ExtractedEntity(name='Negative', entity_type_id=0, episode_indices=[-1]),
        ExtractedEntity(name='MixedRange', entity_type_id=0, episode_indices=[0, 2]),
        ExtractedEntity(name='Valid', entity_type_id=0, episode_indices=[1, 1, 0]),
        ExtractedEntity(name='ValidZero', entity_type_id=0, episode_indices=[0]),
    ]

    nodes, node_episode_index_map = _create_entity_nodes(
        entities,
        _build_entity_types_context(None),
        None,
        episodes,
    )

    assert [node.name for node in nodes] == ['Valid', 'ValidZero']
    assert node_episode_index_map[nodes[0].uuid] == [1, 0]
    assert node_episode_index_map[nodes[1].uuid] == [0]


def test_create_entity_nodes_single_episode_distinguishes_default_from_invalid():
    episodes = [_make_episode()]
    entities = [
        ExtractedEntity(name='Default', entity_type_id=0),
        ExtractedEntity(name='Explicit', entity_type_id=0, episode_indices=[0, 0]),
        ExtractedEntity(name='Empty', entity_type_id=0, episode_indices=[]),
        ExtractedEntity(name='OutOfRange', entity_type_id=0, episode_indices=[1]),
    ]

    nodes, node_episode_index_map = _create_entity_nodes(
        entities,
        _build_entity_types_context(None),
        None,
        episodes,
    )

    assert [node.name for node in nodes] == ['Default', 'Explicit']
    assert node_episode_index_map[nodes[0].uuid] == [0]
    assert node_episode_index_map[nodes[1].uuid] == [0]


def test_create_entity_nodes_rejects_raw_non_integer_episode_indices():
    episodes = [_make_episode('one'), _make_episode('two')]
    entities = [
        ExtractedEntity.model_construct(name='Bool', entity_type_id=0, episode_indices=[True]),
        ExtractedEntity.model_construct(name='Str', entity_type_id=0, episode_indices=['1']),
        ExtractedEntity.model_construct(name='Float', entity_type_id=0, episode_indices=[1.0]),
        ExtractedEntity.model_construct(name='Mixed', entity_type_id=0, episode_indices=[0, '1']),
        ExtractedEntity.model_construct(name='Valid', entity_type_id=0, episode_indices=[1, 1, 0]),
    ]

    nodes, node_episode_index_map = _create_entity_nodes(
        entities,
        _build_entity_types_context(None),
        None,
        episodes,
    )

    assert [node.name for node in nodes] == ['Valid']
    assert node_episode_index_map[nodes[0].uuid] == [1, 0]


@pytest.mark.asyncio
async def test_extract_nodes_multi_episode_rejects_raw_invalid_provenance_and_keeps_siblings():
    clients, llm_generate = _make_clients()
    episodes = [_make_episode('one'), _make_episode('two')]
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Missing', 'entity_type_id': 0},
            {'name': 'Empty', 'entity_type_id': 0, 'episode_indices': []},
            {'name': 'OutOfRange', 'entity_type_id': 0, 'episode_indices': [2]},
            {'name': 'MixedRange', 'entity_type_id': 0, 'episode_indices': [0, 2]},
            {'name': 'Bool', 'entity_type_id': 0, 'episode_indices': [True]},
            {'name': 'Str', 'entity_type_id': 0, 'episode_indices': ['1']},
            {'name': 'Float', 'entity_type_id': 0, 'episode_indices': [1.0]},
            {'name': 'MixedType', 'entity_type_id': 0, 'episode_indices': [0, '1']},
            {'name': 'Valid', 'entity_type_id': 0, 'episode_indices': [1, 1, 0]},
            {'name': 'ValidZero', 'entity_type_id': 0, 'episode_indices': [0, 0]},
        ]
    }

    nodes, node_episode_index_map = await extract_nodes(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert [node.name for node in nodes] == ['Valid', 'ValidZero']
    assert node_episode_index_map[nodes[0].uuid] == [1, 0]
    assert node_episode_index_map[nodes[1].uuid] == [0]


@pytest.mark.asyncio
async def test_extract_nodes_single_episode_omitted_defaults_but_invalid_dropped():
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Omitted', 'entity_type_id': 0},
            {'name': 'ExplicitZero', 'entity_type_id': 0, 'episode_indices': [0, 0]},
            {'name': 'Empty', 'entity_type_id': 0, 'episode_indices': []},
            {'name': 'OutOfRange', 'entity_type_id': 0, 'episode_indices': [1]},
            {'name': 'Bool', 'entity_type_id': 0, 'episode_indices': [True]},
            {'name': 'Str', 'entity_type_id': 0, 'episode_indices': ['0']},
            {'name': 'Float', 'entity_type_id': 0, 'episode_indices': [0.0]},
            {'name': 'MixedType', 'entity_type_id': 0, 'episode_indices': [0, '0']},
        ]
    }

    nodes, node_episode_index_map = await extract_nodes(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert [node.name for node in nodes] == ['Omitted', 'ExplicitZero']
    assert node_episode_index_map[nodes[0].uuid] == [0]
    assert node_episode_index_map[nodes[1].uuid] == [0]


@pytest.mark.asyncio
async def test_extract_nodes_collapses_duplicate_entities_with_ordered_episode_indices():
    clients, llm_generate = _make_clients()
    episodes = [_make_episode('one'), _make_episode('two')]
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Alice', 'entity_type_id': 0, 'episode_indices': [1, 1, 0]},
            {'name': 'Alice', 'entity_type_id': 0, 'episode_indices': [0, 1]},
        ]
    }

    nodes, node_episode_index_map = await extract_nodes(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert [node.name for node in nodes] == ['Alice']
    assert node_episode_index_map[nodes[0].uuid] == [1, 0]


@pytest.mark.asyncio
async def test_extract_nodes_strict_keeps_same_name_records_separate_with_provenance():
    clients, llm_generate = _make_clients()
    clients.require_entity_context = True
    episodes = [_make_episode('one'), _make_episode('two')]
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Alice', 'entity_type_id': 0, 'episode_indices': [0]},
            {'name': ' alice ', 'entity_type_id': 0, 'episode_indices': [1]},
        ]
    }

    nodes, node_episode_index_map = await extract_nodes(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert [node.name for node in nodes] == ['Alice', ' alice ']
    assert len({node.uuid for node in nodes}) == 2
    assert node_episode_index_map == {
        nodes[0].uuid: [0],
        nodes[1].uuid: [1],
    }


@pytest.mark.asyncio
async def test_extract_nodes_skips_malformed_raw_rows_and_keeps_valid_siblings():
    clients, llm_generate = _make_clients()
    episodes = [_make_episode('one'), _make_episode('two')]
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'NullIndices', 'entity_type_id': 0, 'episode_indices': None},
            {'name': 'DictIndices', 'entity_type_id': 0, 'episode_indices': {'index': 1}},
            {'name': 'TextIndices', 'entity_type_id': 0, 'episode_indices': '1'},
            {'name': 'NonIntegerList', 'entity_type_id': 0, 'episode_indices': ['nope']},
            {'name': 'MissingType'},
            'not-an-entity',
            {'name': 'MissingName', 'entity_type_id': 0},
            {'name': 'Valid', 'entity_type_id': 0, 'episode_indices': [1, 1, 0]},
            {'name': 'ValidZero', 'entity_type_id': 0, 'episode_indices': [0]},
        ]
    }

    nodes, node_episode_index_map = await extract_nodes(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert [node.name for node in nodes] == ['Valid', 'ValidZero']
    assert node_episode_index_map[nodes[0].uuid] == [1, 0]
    assert node_episode_index_map[nodes[1].uuid] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'payload',
    [
        {'unexpected': []},
        {'extracted_entities': 'not-a-list'},
        {'extracted_entities': None},
    ],
)
async def test_extract_nodes_preserves_response_top_level_validation(payload):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = payload

    with pytest.raises(ValidationError):
        await extract_nodes(clients, _make_episode(), previous_episodes=[])
