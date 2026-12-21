from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.prompts.extract_nodes_and_edges import (
    CombinedFact,
    _build_extract_user_prompt,
    extract_message,
)
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance import combined_extraction
from graphiti_core.utils.maintenance.combined_extraction import (
    TIMESTAMP_BATCH_SIZE,
    extract_nodes_and_edges,
)
from tests.llm_runtime_helpers import make_llm_runtime


def _make_clients():
    driver = MagicMock()
    embedder = MagicMock()
    cross_encoder = MagicMock()
    llm_client = MagicMock()
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate

    clients = GraphitiClients.model_construct(
        driver=driver,
        embedder=embedder,
        cross_encoder=cross_encoder,
        llm_runtime=make_llm_runtime(llm_client),
    )

    return clients, llm_generate


def _make_episode() -> EpisodicNode:
    return EpisodicNode(
        name='test_episode',
        group_id='group',
        source=EpisodeType.text,
        source_description='test',
        content='Acme Robotics announced the Atlas launch.',
        valid_at=utc_now(),
    )


def _make_fact(episode_indices: list[int]) -> CombinedFact:
    return CombinedFact(
        source_entity_name='Alice',
        target_entity_name='Bob',
        relation_type='KNOWS',
        fact='Alice knows Bob.',
        episode_indices=episode_indices,
    )


@pytest.mark.asyncio
async def test_combined_extraction_excluding_default_entity_remaps_custom_type_to_zero():
    class Company(BaseModel):
        """A named business or organization."""

        pass

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Acme Robotics', 'entity_type_id': 0},
                {'name': 'Atlas launch', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Acme Robotics',
                    'target_entity_name': 'Atlas launch',
                    'relation_type': 'ANNOUNCED',
                    'fact': 'Acme Robotics announced the Atlas launch.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Company': Company},
        excluded_entity_types=['Entity'],
    )

    assert {node.name for node in nodes} == {'Acme Robotics', 'Atlas launch'}
    assert all(set(node.labels) == {'Entity', 'Company'} for node in nodes)
    assert len(edges) == 1
    assert len(node_episode_index_map) == len(nodes)
    assert all(episode_indices == [0] for episode_indices in node_episode_index_map.values())

    prompt_text = '\n'.join(message.content for message in llm_generate.call_args_list[0].args[0])
    assert "'entity_type_name': 'Entity'" not in prompt_text
    assert "'entity_type_id': 0" in prompt_text
    assert "'entity_type_name': 'Company'" in prompt_text


@pytest.mark.asyncio
async def test_combined_extraction_preserves_same_name_entities_of_distinct_types(monkeypatch):
    class Person(BaseModel):
        """A named person."""

    class Organization(BaseModel):
        """A named organization."""

    original_collapse = combined_extraction._collapse_exact_duplicate_extracted_nodes
    collapse_results = []

    def capture_collapse(extracted_nodes, node_episode_index_map=None, entity_types=None):
        result = original_collapse(extracted_nodes, node_episode_index_map, entity_types)
        collapse_results.append((entity_types, result))
        return result

    monkeypatch.setattr(
        combined_extraction,
        '_collapse_exact_duplicate_extracted_nodes',
        capture_collapse,
    )
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Meridian', 'entity_type_id': 1},
            {'name': 'Meridian', 'entity_type_id': 2},
        ],
        'edges': [],
    }

    await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Person': Person, 'Organization': Organization},
    )

    collapsed_entity_types, collapsed_nodes = collapse_results[0]
    assert collapsed_entity_types == {'Person': Person, 'Organization': Organization}
    assert {frozenset(node.labels) for node in collapsed_nodes} == {
        frozenset({'Entity', 'Person'}),
        frozenset({'Entity', 'Organization'}),
    }


@pytest.mark.asyncio
async def test_combined_extraction_default_collapses_same_name_records():
    clients, llm_generate = _make_clients()
    episodes = [_make_episode(), _make_episode()]
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': ' alice ', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob across both episodes.',
                    'episode_indices': [0, 1],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert len(nodes) == 2
    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert len(edges) == 1
    nodes_by_name = {node.name: node for node in nodes}
    assert edges[0].source_node_uuid == nodes_by_name['Alice'].uuid
    assert edges[0].target_node_uuid == nodes_by_name['Bob'].uuid
    assert node_episode_index_map == {
        nodes_by_name['Alice'].uuid: [0, 1],
        nodes_by_name['Bob'].uuid: [0, 1],
    }


@pytest.mark.asyncio
async def test_combined_extraction_strict_keeps_same_name_records_and_rejects_ambiguity(
    monkeypatch,
):
    clients, llm_generate = _make_clients()
    clients.require_entity_context = True
    collapse_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    original_collapse = combined_extraction._collapse_exact_duplicate_extracted_nodes

    def capture_collapse(*args, **kwargs):
        collapse_calls.append((args, kwargs))
        return original_collapse(*args, **kwargs)

    monkeypatch.setattr(
        combined_extraction,
        '_collapse_exact_duplicate_extracted_nodes',
        capture_collapse,
    )
    episodes = [_make_episode(), _make_episode()]
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': ' alice ', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob in episode zero.',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': 'alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob in episode one.',
                    'episode_indices': [1],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}] * 2},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert collapse_calls == []
    assert nodes == []
    assert edges == []
    assert node_episode_index_map == {}
    assert llm_generate.call_count == 1


@pytest.mark.asyncio
async def test_combined_extraction_strict_edge_types_filters_derived_relations():
    class Product(BaseModel):
        """A named commercial product."""

        pass

    class INTEGRATES_WITH(BaseModel):
        """One product integrates with another product."""

        pass

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Atlas Home Robot', 'entity_type_id': 0},
                {'name': 'Acme Smart Hub', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Atlas Home Robot',
                    'target_entity_name': 'Acme Smart Hub',
                    'relation_type': 'INTEGRATES_WITH',
                    'fact': 'Atlas Home Robot integrates with Acme Smart Hub.',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': 'Atlas Home Robot',
                    'target_entity_name': 'Acme Smart Hub',
                    'relation_type': 'SOLD_WITH',
                    'fact': 'Atlas Home Robot is sold with Acme Smart Hub.',
                    'episode_indices': [0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Product': Product},
        excluded_entity_types=['Entity'],
        edge_types={'INTEGRATES_WITH': INTEGRATES_WITH},
        edge_type_map={('Product', 'Product'): ['INTEGRATES_WITH']},
        strict_edge_types=True,
    )

    assert {node.name for node in nodes} == {'Atlas Home Robot', 'Acme Smart Hub'}
    assert [edge.name for edge in edges] == ['INTEGRATES_WITH']
    prompt_text = '\n'.join(message.content for message in llm_generate.call_args_list[0].args[0])
    assert 'If a relationship does not match any FACT TYPE, skip it' in prompt_text
    assert 'derive a new relation_type' in prompt_text


@pytest.mark.asyncio
async def test_combined_extraction_materializes_missing_target_endpoint():
    """Dangling target names become EntityNodes; the edge is kept, not dropped."""
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'AMI', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'AMI',
                    'target_entity_name': 'version 2.18.1',
                    'relation_type': 'PINNED_AT',
                    'fact': 'AMI is pinned at version 2.18.1.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'AMI', 'version 2.18.1'}
    assert len(edges) == 1
    assert edges[0].name == 'PINNED_AT'
    assert edges[0].fact == 'AMI is pinned at version 2.18.1.'

    name_to_uuid = {node.name: node.uuid for node in nodes}
    assert edges[0].source_node_uuid == name_to_uuid['AMI']
    assert edges[0].target_node_uuid == name_to_uuid['version 2.18.1']
    assert edges[0].source_node_uuid != edges[0].target_node_uuid
    assert set(node_episode_index_map) == set(name_to_uuid.values())


@pytest.mark.asyncio
async def test_combined_extraction_materializes_missing_source_endpoint():
    """Dangling source names become EntityNodes; the edge is kept, not dropped."""
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'production cluster', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'version 6.8.6',
                    'target_entity_name': 'production cluster',
                    'relation_type': 'DEPLOYED_ON',
                    'fact': 'version 6.8.6 is deployed on the production cluster.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'version 6.8.6', 'production cluster'}
    assert len(edges) == 1
    name_to_uuid = {node.name: node.uuid for node in nodes}
    assert edges[0].source_node_uuid == name_to_uuid['version 6.8.6']
    assert edges[0].target_node_uuid == name_to_uuid['production cluster']


@pytest.mark.asyncio
async def test_combined_extraction_keeps_edge_when_both_endpoints_present():
    """Happy path: both endpoints already extracted — no materialization needed."""
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'AMI', 'entity_type_id': 0},
                {'name': 'version 2.18.1', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'AMI',
                    'target_entity_name': 'version 2.18.1',
                    'relation_type': 'PINNED_AT',
                    'fact': 'AMI is pinned at version 2.18.1.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'AMI', 'version 2.18.1'}
    assert len(edges) == 1
    assert all(set(node.labels) == {'Entity'} for node in nodes)

    prompt_text = '\n'.join(message.content for message in llm_generate.call_args_list[0].args[0])
    assert (
        'source_entity_name and target_entity_name must be names from extracted_entities'
        in prompt_text
    )
    assert 'If an endpoint is a value such as a version, add it as an entity.' in prompt_text


def test_episode_uuids_for_fact_deduplicates_valid_indices() -> None:
    episodes = [_make_episode() for _ in range(3)]

    assert combined_extraction._episode_uuids_for_fact(_make_fact([2, 0, 2, 0]), episodes) == [
        episodes[2].uuid,
        episodes[0].uuid,
    ]


def test_episode_uuids_for_fact_rejects_empty_and_invalid_indices() -> None:
    episodes = [_make_episode(), _make_episode()]

    for episode_indices in ([], [2], [-1], [0, 2]):
        assert (
            combined_extraction._episode_uuids_for_fact(_make_fact(episode_indices), episodes) == []
        )


def test_episode_uuids_for_fact_single_episode_requires_valid_reference() -> None:
    episode = _make_episode()

    assert combined_extraction._episode_uuids_for_fact(_make_fact([0]), [episode]) == [episode.uuid]
    assert combined_extraction._episode_uuids_for_fact(_make_fact([]), [episode]) == []
    assert combined_extraction._episode_uuids_for_fact(_make_fact([1]), [episode]) == []


def test_episode_uuids_for_fact_rejects_omitted_indices_for_multiple_episodes() -> None:
    episodes = [_make_episode(), _make_episode()]
    fact = CombinedFact(
        source_entity_name='Alice',
        target_entity_name='Bob',
        relation_type='KNOWS',
        fact='Alice knows Bob.',
    )

    assert 'episode_indices' not in fact.model_fields_set
    assert combined_extraction._episode_uuids_for_fact(fact, episodes) == []
    assert combined_extraction._episode_uuids_for_fact(fact, episodes[:1]) == [episodes[0].uuid]


@pytest.mark.asyncio
async def test_combined_extraction_drops_edges_without_valid_episode_references():
    episodes = [_make_episode(), _make_episode()]
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Alice', 'entity_type_id': 0},
            {'name': 'Bob', 'entity_type_id': 0},
        ],
        'edges': [
            {
                'source_entity_name': 'Alice',
                'target_entity_name': 'Bob',
                'relation_type': 'KNOWS',
                'fact': 'Alice knows Bob.',
                'episode_indices': [],
            },
            {
                'source_entity_name': 'Alice',
                'target_entity_name': 'Bob',
                'relation_type': 'KNOWS',
                'fact': 'Alice knows Bob.',
                'episode_indices': [2],
            },
            {
                'source_entity_name': 'Alice',
                'target_entity_name': 'Bob',
                'relation_type': 'KNOWS',
                'fact': 'Alice knows Bob.',
                'episode_indices': [0, 2],
            },
        ],
    }

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert nodes == []
    assert edges == []
    assert node_episode_index_map == {}
    assert llm_generate.call_count == 1


@pytest.mark.asyncio
async def test_combined_extraction_single_episode_preserves_default_reference_and_drops_empty():
    episode = _make_episode()
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                },
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob from an episode.',
                    'episode_indices': [],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episode,
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert len(edges) == 1
    assert edges[0].fact == 'Alice knows Bob.'
    assert edges[0].episodes == [episode.uuid]
    assert all(indices == [0] for indices in node_episode_index_map.values())


@pytest.mark.asyncio
async def test_combined_extraction_deduplicates_episode_references():
    episodes = [_make_episode(), _make_episode()]
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [1, 1, 0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert len(edges) == 1
    assert edges[0].episodes == [episodes[1].uuid, episodes[0].uuid]
    assert all(sorted(indices) == [0, 1] for indices in node_episode_index_map.values())


@pytest.mark.asyncio
async def test_combined_extraction_drops_omitted_episode_indices_for_multiple_episodes():
    episodes = [_make_episode(), _make_episode()]
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob without an episode reference.',
                },
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob from episode zero.',
                    'episode_indices': [0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert [edge.fact for edge in edges] == ['Alice knows Bob from episode zero.']
    assert edges[0].episodes == [episodes[0].uuid]


@pytest.mark.asyncio
async def test_combined_extraction_rejects_non_integer_episode_offsets():
    episodes = [_make_episode(), _make_episode()]
    clients, llm_generate = _make_clients()
    base_edge = {
        'source_entity_name': 'Alice',
        'target_entity_name': 'Bob',
        'relation_type': 'KNOWS',
    }
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {**base_edge, 'fact': 'Boolean offset.', 'episode_indices': [True]},
                {**base_edge, 'fact': 'String offset.', 'episode_indices': ['1']},
                {**base_edge, 'fact': 'Mixed offsets.', 'episode_indices': [0, '1']},
                {**base_edge, 'fact': 'Float offset.', 'episode_indices': [1.0]},
                {**base_edge, 'fact': 'Valid offset.', 'episode_indices': [1]},
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        episodes,
        previous_episodes=[],
    )

    assert [edge.fact for edge in edges] == ['Valid offset.']
    assert edges[0].episodes == [episodes[1].uuid]


@pytest.mark.asyncio
async def test_combined_extraction_skips_malformed_edges_without_losing_siblings():
    episode = _make_episode()
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {'source_entity_name': 'Alice', 'target_entity_name': 'Bob'},
                'not-an-edge',
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Malformed offset container.',
                    'episode_indices': '0',
                },
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Missing offset value.',
                    'episode_indices': None,
                },
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        episode,
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert [edge.fact for edge in edges] == ['Alice knows Bob.']
    assert all(indices == [0] for indices in node_episode_index_map.values())


@pytest.mark.asyncio
async def test_combined_extraction_drops_self_edge_that_mentions_another_extracted_entity():
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'extracted_entities': [
            {'name': 'Alice', 'entity_type_id': 0},
            {'name': 'Bob', 'entity_type_id': 0},
        ],
        'edges': [
            {
                'source_entity_name': 'Alice',
                'target_entity_name': 'Alice',
                'relation_type': 'GAVE_BOOK_TO',
                'fact': 'ALICE gave the book to BOB.',
                'episode_indices': [0],
            }
        ],
    }

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert edges == []
    assert nodes == []
    assert llm_generate.call_count == 1


@pytest.mark.asyncio
async def test_combined_extraction_keeps_self_edge_for_own_state():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Alice',
                    'relation_type': 'FEELS',
                    'fact': 'Alice feels tired today.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert {node.name for node in nodes} == {'Alice'}
    assert len(edges) == 1
    assert edges[0].source_node_uuid == edges[0].target_node_uuid
    assert edges[0].fact == 'Alice feels tired today.'


@pytest.mark.asyncio
async def test_combined_extraction_keeps_self_edge_for_comparison_context_mention():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Alice',
                    'relation_type': 'FEELS',
                    'fact': 'Alice feels more confident than Bob.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == 1
    assert edges[0].source_node_uuid == edges[0].target_node_uuid
    assert edges[0].fact == 'Alice feels more confident than Bob.'


@pytest.mark.asyncio
async def test_combined_extraction_keeps_self_edge_when_other_name_is_part_of_self_name():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Acme Robotics', 'entity_type_id': 0},
                {'name': 'Acme', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Acme Robotics',
                    'target_entity_name': 'Acme Robotics',
                    'relation_type': 'BUILDS',
                    'fact': 'Acme Robotics builds warehouse robots.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == 1
    assert edges[0].fact == 'Acme Robotics builds warehouse robots.'


@pytest.mark.asyncio
async def test_combined_extraction_self_edge_validation_supports_chinese_names():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': '小明', 'entity_type_id': 0},
                {'name': '小红', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': '小明',
                    'target_entity_name': '小明',
                    'relation_type': 'GAVE_BOOK_TO',
                    'fact': '小明把书送给了小红。',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': '小明',
                    'target_entity_name': '小明',
                    'relation_type': 'FEELS',
                    'fact': '小明今天很开心。',
                    'episode_indices': [0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert [edge.fact for edge in edges] == ['小明今天很开心。']


@pytest.mark.asyncio
async def test_combined_extraction_keeps_self_edge_for_chinese_comparison_context():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': '小明', 'entity_type_id': 0},
                {'name': '小红', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': '小明',
                    'target_entity_name': '小明',
                    'relation_type': 'FEELS',
                    'fact': '与小红相比，小明今天很开心。',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == 1
    assert edges[0].source_node_uuid == edges[0].target_node_uuid
    assert edges[0].fact == '与小红相比，小明今天很开心。'


@pytest.mark.asyncio
async def test_combined_extraction_resolves_dangling_endpoint_case_insensitively():
    """Case/whitespace differences still match existing nodes; no duplicate materialization."""
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'AMI', 'entity_type_id': 0},
                {'name': 'Version 2.18.1', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'ami',
                    'target_entity_name': 'version 2.18.1',
                    'relation_type': 'PINNED_AT',
                    'fact': 'AMI is pinned at version 2.18.1.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(nodes) == 2
    assert len(edges) == 1
    name_to_uuid = {node.name: node.uuid for node in nodes}
    assert edges[0].source_node_uuid == name_to_uuid['AMI']
    assert edges[0].target_node_uuid == name_to_uuid['Version 2.18.1']


@pytest.mark.asyncio
async def test_combined_extraction_skips_ambiguous_same_name_endpoints_without_materializing():
    class Person(BaseModel):
        """A person."""

        pass

    class Organization(BaseModel):
        """An organization."""

        pass

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 1},
                {'name': 'Bob', 'entity_type_id': 1},
                {'name': 'Meridian', 'entity_type_id': 1},
                {'name': ' meridian ', 'entity_type_id': 2},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': 'Meridian',
                    'target_entity_name': 'Alice',
                    'relation_type': 'KNOWS',
                    'fact': 'Meridian knows Alice.',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'meridian',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Meridian.',
                    'episode_indices': [0],
                },
                {
                    'source_entity_name': 'Unknown',
                    'target_entity_name': 'Meridian',
                    'relation_type': 'KNOWS',
                    'fact': 'Unknown knows Meridian.',
                    'episode_indices': [0],
                },
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, node_episode_index_map = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Person': Person, 'Organization': Organization},
    )

    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert [edge.fact for edge in edges] == ['Alice knows Bob.']
    name_to_uuid = {node.name: node.uuid for node in nodes}
    assert edges[0].source_node_uuid == name_to_uuid['Alice']
    assert edges[0].target_node_uuid == name_to_uuid['Bob']
    assert all(node.name != 'Unknown' for node in nodes)
    assert set(node_episode_index_map) == set(name_to_uuid.values())


@pytest.mark.asyncio
async def test_combined_extraction_tolerates_same_uuid_duplicate_endpoint_names(monkeypatch):
    original_collapse = combined_extraction._collapse_exact_duplicate_extracted_nodes

    def duplicate_first_collapsed(extracted_nodes, map=None, entity_types=None):
        collapsed = original_collapse(extracted_nodes, map, entity_types)
        if collapsed:
            return [*collapsed, collapsed[0].model_copy(deep=True)]
        return collapsed

    monkeypatch.setattr(
        combined_extraction,
        '_collapse_exact_duplicate_extracted_nodes',
        duplicate_first_collapsed,
    )
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert [edge.fact for edge in edges] == ['Alice knows Bob.']
    alice_uuids = {node.uuid for node in nodes if node.name == 'Alice'}
    assert len(alice_uuids) == 1
    assert edges[0].source_node_uuid in alice_uuids
    assert {node.name for node in nodes} == {'Alice', 'Bob'}
    assert len({node.uuid for node in nodes}) == 2


@pytest.mark.asyncio
async def test_combined_extraction_does_not_resurrect_excluded_entity_endpoint():
    """Excluded entity types stay out of the graph even if used as edge endpoints."""

    class Person(BaseModel):
        """A person."""

        pass

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'secret value', 'entity_type_id': 1},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'secret value',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows secret value.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Person': Person},
        excluded_entity_types=['Entity'],
    )

    assert 'secret value' not in {node.name for node in nodes}
    assert edges == []


@pytest.mark.asyncio
async def test_combined_extraction_pairwise_null_batch_does_not_retry():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': None, 'invalid_at': None}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == 1
    assert edges[0].valid_at is None
    assert llm_generate.call_count == 2
    assert llm_generate.call_args_list[1].kwargs['prompt_name'] == (
        'extract_edges.extract_timestamps_batch'
    )


@pytest.mark.asyncio
async def test_combined_extraction_pairwise_keeps_an_end_before_its_start():
    """A pairwise edge keeps the extracted end time even when it precedes its start."""
    clients, llm_generate = _make_clients()
    start = '2024-02-01T00:00:00+00:00'
    end_before_start = '2024-01-01T00:00:00+00:00'
    llm_generate.side_effect = [
        {
            'extracted_entities': [
                {'name': 'Alice', 'entity_type_id': 0},
                {'name': 'Bob', 'entity_type_id': 0},
            ],
            'edges': [
                {
                    'source_entity_name': 'Alice',
                    'target_entity_name': 'Bob',
                    'relation_type': 'KNOWS',
                    'fact': 'Alice knows Bob.',
                    'episode_indices': [0],
                }
            ],
        },
        {'timestamps': [{'valid_at': start, 'invalid_at': end_before_start}]},
    ]

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == 1
    assert edges[0].valid_at is not None
    assert edges[0].invalid_at is not None
    assert edges[0].valid_at.isoformat() == start
    assert edges[0].invalid_at.isoformat() == end_before_start


@pytest.mark.asyncio
async def test_combined_extraction_renders_custom_instructions_after_fact_types():
    class Product(BaseModel):
        """A named product."""

        pass

    class SOLD(BaseModel):
        """One entity sold another entity."""

        pass

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {'extracted_entities': [], 'edges': []},
        {'timestamps': []},
    ]

    await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
        entity_types={'Product': Product},
        edge_types={'SOLD': SOLD},
        edge_type_map={('Product', 'Product'): ['SOLD']},
        custom_extraction_instructions='Only extract products launched after 2020.',
    )

    prompt_text = '\n'.join(message.content for message in llm_generate.call_args_list[0].args[0])
    assert '<CUSTOM INSTRUCTIONS>' in prompt_text
    assert 'Only extract products launched after 2020.' in prompt_text
    assert 'cannot override these requirements' in prompt_text
    assert prompt_text.index('</FACT TYPES>') < prompt_text.index('<CUSTOM INSTRUCTIONS>')
    assert prompt_text.index('<CUSTOM INSTRUCTIONS>') < prompt_text.index('<PREVIOUS MESSAGES>')


def test_combined_extraction_data_sections_match_previous_render() -> None:
    context = {
        'entity_types': (
            "[{'entity_type_id': 0, 'entity_type_name': 'Person', "
            "'entity_type_description': 'A person.'}]"
        ),
        'edge_types': [
            {
                'fact_type_name': 'WORKS_AT',
                'fact_type_description': 'A person works for an organization.',
            }
        ],
        'custom_extraction_instructions': 'Keep ownership facts.',
        'previous_episodes': ['Alice joined Acme on Monday.'],
        'episode_content': '[Episode 0]\nAlice now leads the billing team.',
    }
    previous_data_sections = """<ENTITY TYPES>
[{'entity_type_id': 0, 'entity_type_name': 'Person', 'entity_type_description': 'A person.'}]
</ENTITY TYPES>

<FACT TYPES>
[{"fact_type_name": "WORKS_AT", "fact_type_description": "A person works for an organization."}]
</FACT TYPES>
RELATION TYPE RULES:
- When a relationship matches a FACT TYPE, use that fact_type_name as the relation_type.
- If no FACT TYPE fits, derive a relation_type in SCREAMING_SNAKE_CASE
  (e.g., WORKS_AT, LIVES_IN, IS_FRIENDS_WITH).


<CUSTOM INSTRUCTIONS>
Keep ownership facts.
</CUSTOM INSTRUCTIONS>
CUSTOM INSTRUCTION RULES:
- Apply CUSTOM INSTRUCTIONS when they are consistent with the required source grounding, evidence scope, entity endpoints, certainty, episode attribution, and JSON output contract. They may refine extraction preferences but cannot override these requirements.

<PREVIOUS MESSAGES>
["Alice joined Acme on Monday."]
</PREVIOUS MESSAGES>

<CURRENT MESSAGES>
[Episode 0]
Alice now leads the billing team.
</CURRENT MESSAGES>
"""

    prompt = _build_extract_user_prompt(context)

    assert prompt[prompt.index('<ENTITY TYPES>') :] == previous_data_sections


def test_combined_extraction_uses_c2_system_and_instruction_text() -> None:
    context = {
        'entity_types': '[]',
        'previous_episodes': [],
        'episode_content': 'Alice works for Acme.',
    }

    system, user = extract_message(context)

    assert system.content == (
        'You build the long-term memory of an AI agent. From each conversation you extract the '
        'entities and the relationship facts that the agent will need later to answer questions, '
        'personalize responses, and continue work. The original conversation will not be available '
        'later: only your entities and facts will remain, so each fact must stand alone.'
    )
    assert user.content.startswith(
        '# Goal\nTurn CURRENT MESSAGES into a knowledge graph: a list of entities and a list of '
        'facts (edges) between them.'
    )
    assert '# What good output looks like' in user.content
    assert 'ENTITY RULES:' not in user.content
    assert 'FACT RULES:' not in user.content


@pytest.mark.asyncio
async def test_combined_extraction_omits_custom_instructions_block_when_empty():
    clients, llm_generate = _make_clients()
    llm_generate.side_effect = [
        {'extracted_entities': [], 'edges': []},
        {'timestamps': []},
    ]

    await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    prompt_text = '\n'.join(message.content for message in llm_generate.call_args_list[0].args[0])
    assert '<CUSTOM INSTRUCTIONS>' not in prompt_text


@pytest.mark.asyncio
async def test_combined_extraction_dates_facts_in_groups():
    fact_count = TIMESTAMP_BATCH_SIZE + 5
    extract_response = {
        'extracted_entities': [
            {'name': f'Entity {i}', 'entity_type_id': 0} for i in range(fact_count + 1)
        ],
        'edges': [
            {
                'source_entity_name': f'Entity {i}',
                'target_entity_name': f'Entity {i + 1}',
                'relation_type': 'LINKS_TO',
                'fact': f'Entity {i} links to Entity {i + 1}.',
                'episode_indices': [0],
            }
            for i in range(fact_count)
        ],
    }
    group_sizes: list[int] = []

    async def generate(messages, **kwargs):
        if kwargs['prompt_name'] != 'extract_edges.extract_timestamps_batch':
            return extract_response
        prompt = '\n'.join(message.content for message in messages)
        size = sum(f'Entity {i} links to Entity' in prompt for i in range(fact_count))
        group_sizes.append(size)
        if len(group_sizes) == 1:
            raise RuntimeError('batch timestamps failed')
        return {'timestamps': [{'valid_at': '2024-01-01T00:00:00Z', 'invalid_at': None}] * size}

    clients, llm_generate = _make_clients()
    llm_generate.side_effect = generate

    _nodes, edges, _ = await extract_nodes_and_edges(
        clients,
        _make_episode(),
        previous_episodes=[],
    )

    assert len(edges) == fact_count
    assert sorted(group_sizes) == sorted([TIMESTAMP_BATCH_SIZE, TIMESTAMP_BATCH_SIZE, 5])
    assert all(edge.valid_at is not None for edge in edges)
