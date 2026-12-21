"""Tests for context-gated entity deduplication on GraphitiClients."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import create_model

from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.ingestion.change_set import ResolutionTrace
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import (
    ChatPrompt,
    SystemMessage,
    UserMessage,
    default_chat_prompt_library,
)
from graphiti_core.prompts.dedupe_nodes import nodes as dedupe_nodes_prompt
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.node_operations import resolve_nodes_with_candidates
from tests.llm_runtime_helpers import make_llm_runtime


def _make_episode(content: str = 'The fragment mentions an entity.') -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='group',
        source=EpisodeType.message,
        source_description='test',
        content=content,
        valid_at=utc_now(),
    )


def _make_clients(*, require_entity_context: bool = False):
    driver = MagicMock()
    driver.execute_query = AsyncMock(return_value=([], None, None))
    driver.entity_node_ops = MagicMock()
    driver.entity_node_ops.get_by_attribute_values = AsyncMock(return_value=[])
    driver.entity_node_ops.get_by_names = AsyncMock(return_value=[])
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate
    clients = GraphitiClients.model_construct(
        driver=driver,
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
        max_coroutines=None,
    )
    clients.require_entity_context = require_entity_context
    return clients, llm_generate


def test_graphiti_clients_require_entity_context_defaults_false():
    clients = GraphitiClients.model_construct(driver=MagicMock())

    assert clients.require_entity_context is False


def test_clients_model_copy_and_request_scope_preserve_require_entity_context():
    clients, _ = _make_clients(require_entity_context=True)
    copied = clients.model_copy(update={'driver': MagicMock()})
    assert copied.require_entity_context is True

    driver = MagicMock()
    driver._database = 'default'
    cloned_driver = MagicMock()
    driver.clone = MagicMock(return_value=cloned_driver)
    graphiti_like = SimpleNamespace(driver=driver, clients=clients)

    group_id, scoped_driver, scoped_clients = Graphiti._resolve_request_scope(
        cast(Any, graphiti_like), 'other-group'
    )

    assert group_id == 'other-group'
    assert scoped_driver is cloned_driver
    assert scoped_clients is not clients
    assert scoped_clients.require_entity_context is True


@pytest.mark.asyncio
async def test_default_behavior_ignores_truthy_mock_flag_and_merges_exact_name():
    clients, llm_generate = _make_clients()
    cast(Any, clients).require_entity_context = MagicMock()
    candidate = EntityNode(uuid='candidate', name='Alice Smith', group_id='group')
    extracted = EntityNode(uuid='extracted', name='Alice Smith', group_id='group')

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode(),
        [],
    )

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map == {extracted.uuid: candidate.uuid}
    assert duplicates == [(extracted, candidate)]
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_require_entity_context_rejects_same_name_with_model_context(monkeypatch):
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate = EntityNode(
        uuid='candidate',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Alex Morgan leads the design team at Acme.',
        attributes={'role': 'designer'},
    )
    extracted = EntityNode(
        uuid='extracted', name='Alex Morgan', group_id='group', labels=['Entity', 'Person']
    )
    episode = _make_episode('Alex Morgan joined Beta Corp as an engineer.')
    captured_context: dict = {}

    def fake_prompt_nodes(context):
        captured_context.update(context)
        return ChatPrompt(system=SystemMessage(content='s'), user=UserMessage(content='u'))

    monkeypatch.setattr(default_chat_prompt_library.dedupe_nodes, 'nodes', fake_prompt_nodes)
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Alex Morgan', 'duplicate_candidate_id': -1}]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        episode,
        [],
    )

    assert resolved[0] is extracted
    assert uuid_map == {extracted.uuid: extracted.uuid}
    assert duplicates == []
    assert llm_generate.await_count == 1
    assert captured_context['episode_content'] == episode.content
    assert captured_context['existing_nodes'][0]['summary'] == candidate.summary[:120]
    assert captured_context['existing_nodes'][0]['role'] == 'designer'
    assert captured_context['require_entity_context'] is True
    assert captured_context['extracted_nodes'][0]['candidate_ids'] == [0]


@pytest.mark.asyncio
async def test_require_entity_context_accepts_model_confirmation_with_candidate_context():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate = EntityNode(
        uuid='candidate',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity'],
        summary='Alex Morgan works at Acme as a designer.',
        attributes={'role': 'designer'},
    )
    extracted = EntityNode(
        uuid='extracted', name='Alex Morgan', group_id='group', labels=['Entity', 'Person']
    )
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Alex Morgan', 'duplicate_candidate_id': 0}]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode('Alex Morgan is a designer at Acme.'),
        [],
    )

    assert resolved[0].uuid == candidate.uuid
    assert 'Person' in resolved[0].labels
    assert uuid_map == {extracted.uuid: candidate.uuid}
    assert duplicates == [(extracted, candidate)]
    assert llm_generate.await_count == 1


@pytest.mark.asyncio
async def test_require_entity_context_keeps_bare_name_candidate_separate_without_llm():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate = EntityNode(uuid='candidate', name='Alex Morgan', group_id='group')
    extracted = EntityNode(uuid='extracted', name='Alex Morgan', group_id='group')
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Alex Morgan', 'duplicate_candidate_id': 0}]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode('Alex Morgan appears in the fragment.'),
        [],
    )

    assert resolved[0] is extracted
    assert uuid_map == {extracted.uuid: extracted.uuid}
    assert duplicates == []
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_require_entity_context_rejects_fuzzy_name_without_confirmation():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate = EntityNode(
        uuid='candidate',
        name='Charlie Parker',
        group_id='group',
        summary='Charlie Parker is a jazz saxophonist.',
    )
    extracted = EntityNode(uuid='extracted', name='Charley Parker', group_id='group')
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Charley Parker', 'duplicate_candidate_id': -1}]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode('Charley Parker joined a local band.'),
        [],
    )

    assert resolved[0] is extracted
    assert uuid_map == {extracted.uuid: extracted.uuid}
    assert duplicates == []
    assert llm_generate.await_count == 1


@pytest.mark.asyncio
async def test_require_entity_context_identity_match_is_unique_and_deterministic():
    clients, llm_generate = _make_clients(require_entity_context=True)
    entity_types = {'Person': create_model('Person')}
    candidate = EntityNode(
        uuid='candidate',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )
    extracted = EntityNode(
        uuid='extracted',
        name='Alex M.',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode(),
        [],
        entity_types=entity_types,
        identity_properties={'Person': ['email']},
    )

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map == {extracted.uuid: candidate.uuid}
    assert duplicates == [(extracted, candidate)]
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_require_entity_context_identity_conflict_still_blocks_merge():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate = EntityNode(
        uuid='candidate',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'other@example.com'},
    )
    extracted = EntityNode(
        uuid='extracted',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate]],
        _make_episode(),
        [],
        identity_properties={'Person': ['email']},
    )

    assert resolved[0] is extracted
    assert uuid_map == {extracted.uuid: extracted.uuid}
    assert duplicates == []
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_require_entity_context_ambiguous_identity_matches_defer_to_model():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate_one = EntityNode(
        uuid='candidate-1',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Alex Morgan is a designer.',
        attributes={'email': 'alex@example.com'},
    )
    candidate_two = EntityNode(
        uuid='candidate-2',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Alex Morgan is a software engineer.',
        attributes={'email': 'alex@example.com'},
    )
    extracted = EntityNode(
        uuid='extracted',
        name='Alex Morgan',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )
    llm_generate.return_value = {
        'entity_resolutions': [{'id': 0, 'name': 'Alex Morgan', 'duplicate_candidate_id': -1}]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted],
        [[candidate_one, candidate_two]],
        _make_episode('Alex Morgan is a designer.'),
        [],
        identity_properties={'Person': ['email']},
    )

    assert resolved[0] is extracted
    assert uuid_map == {extracted.uuid: extracted.uuid}
    assert duplicates == []
    assert llm_generate.await_count == 1


@pytest.mark.asyncio
async def test_require_entity_context_batches_and_rejects_neighbor_candidate(monkeypatch):
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate_one = EntityNode(
        uuid='candidate-1',
        name='Alice Smith',
        group_id='group',
        summary='Alice Smith is an architect at Northwind.',
        attributes={'role': 'architect'},
    )
    candidate_two = EntityNode(
        uuid='candidate-2',
        name='Bob Jones',
        group_id='group',
        summary='Bob Jones is a pilot at Southwind.',
        attributes={'role': 'pilot'},
    )
    extracted_one = EntityNode(uuid='extracted-1', name='Alice Smith', group_id='group')
    extracted_two = EntityNode(uuid='extracted-2', name='Bob Jones', group_id='group')
    captured_context: dict = {}

    def fake_prompt_nodes(context):
        captured_context.update(context)
        return ChatPrompt(system=SystemMessage(content='s'), user=UserMessage(content='u'))

    monkeypatch.setattr(default_chat_prompt_library.dedupe_nodes, 'nodes', fake_prompt_nodes)
    llm_generate.return_value = {
        'entity_resolutions': [
            {'id': 0, 'name': 'Alice Smith', 'duplicate_candidate_id': 1},
            {'id': 1, 'name': 'Bob Jones', 'duplicate_candidate_id': 1},
        ]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted_one, extracted_two],
        [[candidate_one], [candidate_two]],
        _make_episode('Alice Smith and Bob Jones appear in the fragment.'),
        [],
    )

    assert resolved[0] is extracted_one
    assert resolved[1].uuid == candidate_two.uuid
    assert uuid_map == {
        extracted_one.uuid: extracted_one.uuid,
        extracted_two.uuid: candidate_two.uuid,
    }
    assert duplicates == [(extracted_two, candidate_two)]
    assert llm_generate.await_count == 1
    assert captured_context['extracted_nodes'][0]['candidate_ids'] == [0]
    assert captured_context['extracted_nodes'][1]['candidate_ids'] == [1]


@pytest.mark.asyncio
async def test_require_entity_context_trace_keeps_candidates_per_entity():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate_one = EntityNode(
        uuid='candidate-1',
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Alice Smith is an architect at Northwind.',
    )
    candidate_two = EntityNode(
        uuid='candidate-2',
        name='Bob Jones',
        group_id='group',
        labels=['Entity', 'Organization'],
        summary='Bob Jones is a studio at Southwind.',
    )
    extracted_one = EntityNode(
        uuid='extracted-1', name='Alice Smith', group_id='group', labels=['Entity', 'Person']
    )
    extracted_two = EntityNode(
        uuid='extracted-2', name='Bob Jones', group_id='group', labels=['Entity', 'Organization']
    )
    trace = ResolutionTrace()
    llm_generate.return_value = {
        'entity_resolutions': [
            {'id': 0, 'name': 'Alice Smith', 'duplicate_candidate_id': 0},
            {'id': 1, 'name': 'Bob Jones', 'duplicate_candidate_id': 1},
        ]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted_one, extracted_two],
        [[candidate_one], [candidate_two]],
        _make_episode(),
        [],
        trace=trace,
    )

    assert resolved[0].uuid == candidate_one.uuid
    assert resolved[1].uuid == candidate_two.uuid
    assert uuid_map == {
        extracted_one.uuid: candidate_one.uuid,
        extracted_two.uuid: candidate_two.uuid,
    }
    assert duplicates == [(extracted_one, candidate_one), (extracted_two, candidate_two)]
    assert trace.seen_node_candidates == {
        extracted_one.uuid: [candidate_one.uuid],
        extracted_two.uuid: [candidate_two.uuid],
    }
    assert trace.node_llm_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('bad_candidate_id', [True, '1', 1.0])
async def test_require_entity_context_rejects_coerced_candidate_id_and_keeps_sibling(
    bad_candidate_id,
):
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate_one = EntityNode(
        uuid='candidate-1',
        name='Alice Smith',
        group_id='group',
        summary='Alice Smith is an architect at Northwind.',
    )
    candidate_two = EntityNode(
        uuid='candidate-2',
        name='Alice Smith',
        group_id='group',
        summary='Alice Smith is a pilot at Southwind.',
    )
    candidate_three = EntityNode(
        uuid='candidate-3',
        name='Bob Jones',
        group_id='group',
        summary='Bob Jones is a designer at Eastwind.',
    )
    extracted_one = EntityNode(uuid='extracted-1', name='Alice Smith', group_id='group')
    extracted_two = EntityNode(uuid='extracted-2', name='Bob Jones', group_id='group')
    llm_generate.return_value = {
        'entity_resolutions': [
            {'id': 0, 'name': 'Alice Smith', 'duplicate_candidate_id': bad_candidate_id},
            {'id': 1, 'name': 'Bob Jones', 'duplicate_candidate_id': 2},
        ]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted_one, extracted_two],
        [[candidate_one, candidate_two], [candidate_three]],
        _make_episode(),
        [],
    )

    assert resolved[0] is extracted_one
    assert resolved[1].uuid == candidate_three.uuid
    assert uuid_map == {
        extracted_one.uuid: extracted_one.uuid,
        extracted_two.uuid: candidate_three.uuid,
    }
    assert duplicates == [(extracted_two, candidate_three)]
    assert llm_generate.await_count == 1


@pytest.mark.asyncio
async def test_require_entity_context_ignores_malformed_row_and_keeps_sibling():
    clients, llm_generate = _make_clients(require_entity_context=True)
    candidate_one = EntityNode(
        uuid='candidate-1',
        name='Alice Smith',
        group_id='group',
        summary='Alice Smith is an architect at Northwind.',
    )
    candidate_two = EntityNode(
        uuid='candidate-2',
        name='Bob Jones',
        group_id='group',
        summary='Bob Jones is a designer at Eastwind.',
    )
    extracted_one = EntityNode(uuid='extracted-1', name='Alice Smith', group_id='group')
    extracted_two = EntityNode(uuid='extracted-2', name='Bob Jones', group_id='group')
    llm_generate.return_value = {
        'entity_resolutions': [
            {'id': 0, 'name': 'Alice Smith'},
            {'id': 1, 'name': 'Bob Jones', 'duplicate_candidate_id': 1},
        ]
    }

    resolved, uuid_map, duplicates = await resolve_nodes_with_candidates(
        clients,
        [extracted_one, extracted_two],
        [[candidate_one], [candidate_two]],
        _make_episode(),
        [],
    )

    assert resolved[0] is extracted_one
    assert resolved[1].uuid == candidate_two.uuid
    assert uuid_map == {
        extracted_one.uuid: extracted_one.uuid,
        extracted_two.uuid: candidate_two.uuid,
    }
    assert duplicates == [(extracted_two, candidate_two)]


def test_dedupe_nodes_prompt_default_unchanged_and_strict_adds_evidence_rules():
    base_context = {
        'previous_episodes': [],
        'episode_content': 'A fragment.',
        'extracted_nodes': [],
        'existing_nodes': [],
    }

    default_messages = dedupe_nodes_prompt(base_context)
    strict_messages = dedupe_nodes_prompt({**base_context, 'require_entity_context': True})

    assert default_messages[0].content == strict_messages[0].content
    assert 'candidate_ids' not in default_messages[1].content
    assert strict_messages[1].content.startswith(default_messages[1].content)
    assert 'candidate_ids' in strict_messages[1].content
    assert 'name alone' in strict_messages[1].content
    assert 'Do not invent facts' in strict_messages[1].content
