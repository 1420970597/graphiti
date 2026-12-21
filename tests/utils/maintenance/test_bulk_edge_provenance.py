"""Regression tests for batch edge deduplication provenance isolation."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.utils import bulk_utils
from tests.llm_runtime_helpers import make_llm_runtime

BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


class _StubEmbedder:
    async def create_batch(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _StubLLM:
    def __init__(self, response: dict[str, object] | None = None) -> None:
        self.response = response or {'duplicate_facts': [], 'contradicted_facts': []}
        self.calls: list[tuple[object, object]] = []

    async def generate_response(
        self,
        messages: object,
        **kwargs: object,
    ) -> dict[str, object]:
        self.calls.append((kwargs.get('prompt_name'), messages))
        return dict(self.response)


def _make_clients(
    *,
    require_entity_context: bool = False,
    llm_response: dict[str, object] | None = None,
) -> tuple[GraphitiClients, _StubLLM]:
    llm = _StubLLM(llm_response)
    clients = GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=_StubEmbedder(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
        llm_runtime=make_llm_runtime(llm),
    )
    clients.require_entity_context = require_entity_context
    return clients, llm


def _make_episode(uuid: str, group_id: str = 'group-a') -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name=f'Episode {uuid}',
        group_id=group_id,
        labels=[],
        source=EpisodeType.message,
        source_description='test source',
        content=f'content {uuid}',
        created_at=BASE_TIME,
        valid_at=BASE_TIME,
    )


def _make_edge(
    uuid: str,
    *,
    episodes: list[str],
    group_id: str = 'group-a',
    fact: str = 'Alice works at Acme',
    source: str = 'alice',
    target: str = 'acme',
    name: str = 'WORKS_AT',
) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        name=name,
        fact=fact,
        group_id=group_id,
        source_node_uuid=source,
        target_node_uuid=target,
        created_at=BASE_TIME,
        valid_at=BASE_TIME,
        episodes=list(episodes),
    )


@pytest.mark.asyncio
async def test_exact_duplicates_across_two_episodes_merge_same_group_provenance():
    clients, llm = _make_clients()
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    edge_one = _make_edge('edge-a', episodes=[episode_one.uuid])
    edge_two = _make_edge(
        'edge-b',
        episodes=[episode_two.uuid],
        fact='  ALICE   works at acme  ',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_one], [edge_two]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    canonical = edges_by_episode[episode_one.uuid][0]
    assert canonical is edges_by_episode[episode_two.uuid][0]
    assert canonical.uuid == 'edge-a'
    assert canonical.episodes == [episode_one.uuid, episode_two.uuid]
    assert edge_two.episodes == [episode_two.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_exact_duplicates_across_three_episodes_choose_lexical_canonical():
    clients, llm = _make_clients()
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    episode_three = _make_episode('ep-3')
    edge_mid = _make_edge('edge-mid', episodes=[episode_one.uuid, episode_one.uuid])
    edge_z = _make_edge(
        'edge-z',
        episodes=[episode_two.uuid, episode_one.uuid, episode_two.uuid],
    )
    edge_a = _make_edge(
        'edge-a',
        episodes=[episode_three.uuid, episode_two.uuid, episode_three.uuid],
        fact='alice works at ACME',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_mid], [edge_z], [edge_a]],
        [(episode_one, []), (episode_two, []), (episode_three, [])],
        {},
    )

    canonical = edges_by_episode[episode_one.uuid][0]
    assert canonical is edges_by_episode[episode_two.uuid][0]
    assert canonical is edges_by_episode[episode_three.uuid][0]
    assert canonical.uuid == 'edge-a'
    assert canonical.episodes == [episode_three.uuid, episode_two.uuid, episode_one.uuid]
    assert edge_mid.episodes == [episode_one.uuid]
    assert edge_z.episodes == [episode_two.uuid, episode_one.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_same_exact_fact_across_groups_keeps_edges_and_provenance_separate():
    clients, llm = _make_clients()
    episode_a = _make_episode('ep-a', group_id='group-a')
    episode_b = _make_episode('ep-b', group_id='group-b')
    edge_a = _make_edge('edge-a', episodes=[episode_a.uuid], group_id='group-a')
    edge_b = _make_edge('edge-b', episodes=[episode_b.uuid], group_id='group-b')

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_a], [edge_b]],
        [(episode_a, []), (episode_b, [])],
        {},
    )

    assert edges_by_episode[episode_a.uuid] == [edge_a]
    assert edges_by_episode[episode_b.uuid] == [edge_b]
    assert edge_a is not edge_b
    assert edge_a.group_id == 'group-a'
    assert edge_b.group_id == 'group-b'
    assert edge_a.episodes == [episode_a.uuid]
    assert edge_b.episodes == [episode_b.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_group_scoped_duplicates_do_not_mix_across_groups():
    clients, _llm = _make_clients()
    episode_a_one = _make_episode('ep-a-1', group_id='group-a')
    episode_a_two = _make_episode('ep-a-2', group_id='group-a')
    episode_b_one = _make_episode('ep-b-1', group_id='group-b')
    episode_b_two = _make_episode('ep-b-2', group_id='group-b')
    edge_a_one = _make_edge('edge-a-1', episodes=[episode_a_one.uuid], group_id='group-a')
    edge_a_two = _make_edge('edge-a-2', episodes=[episode_a_two.uuid], group_id='group-a')
    edge_b_one = _make_edge('edge-b-1', episodes=[episode_b_one.uuid], group_id='group-b')
    edge_b_two = _make_edge('edge-b-2', episodes=[episode_b_two.uuid], group_id='group-b')

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_a_one], [edge_b_one], [edge_a_two], [edge_b_two]],
        [
            (episode_a_one, []),
            (episode_b_one, []),
            (episode_a_two, []),
            (episode_b_two, []),
        ],
        {},
    )

    canonical_a = edges_by_episode[episode_a_one.uuid][0]
    canonical_b = edges_by_episode[episode_b_one.uuid][0]
    assert canonical_a is edges_by_episode[episode_a_two.uuid][0]
    assert canonical_b is edges_by_episode[episode_b_two.uuid][0]
    assert canonical_a is not canonical_b
    assert canonical_a.uuid == 'edge-a-1'
    assert canonical_b.uuid == 'edge-b-1'
    assert canonical_a.group_id == 'group-a'
    assert canonical_b.group_id == 'group-b'
    assert canonical_a.episodes == [episode_a_one.uuid, episode_a_two.uuid]
    assert canonical_b.episodes == [episode_b_one.uuid, episode_b_two.uuid]


@pytest.mark.asyncio
async def test_duplicate_edges_within_one_episode_collapse_to_one_canonical():
    clients, llm = _make_clients()
    episode = _make_episode('ep-1')
    edge_first = _make_edge('edge-b', episodes=[episode.uuid])
    edge_canonical = _make_edge('edge-a', episodes=[episode.uuid])

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_first, edge_canonical]],
        [(episode, [])],
        {},
    )

    assert edges_by_episode[episode.uuid] == [edge_canonical]
    assert edge_canonical.episodes == [episode.uuid]
    assert edge_first.episodes == [episode.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_exact_duplicate_does_not_inject_unattributed_or_context_episodes():
    clients, llm = _make_clients()
    episode_without_source = _make_episode('ep-without-source')
    context_episode = _make_episode('ep-context')
    source_episode = _make_episode('ep-source')
    unattributed_edge = _make_edge('edge-a', episodes=[])
    attributed_edge = _make_edge('edge-b', episodes=[source_episode.uuid])

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[unattributed_edge], [attributed_edge]],
        [
            (episode_without_source, [context_episode]),
            (source_episode, []),
        ],
        {},
    )

    canonical = edges_by_episode[episode_without_source.uuid][0]
    assert canonical is edges_by_episode[source_episode.uuid][0]
    assert canonical.uuid == 'edge-a'
    assert canonical.episodes == [source_episode.uuid]
    assert episode_without_source.uuid not in canonical.episodes
    assert context_episode.uuid not in canonical.episodes
    assert unattributed_edge is canonical
    assert unattributed_edge.episodes == [source_episode.uuid]
    assert attributed_edge.episodes == [source_episode.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_non_duplicate_same_pair_edges_remain_separate():
    clients, llm = _make_clients()
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    edge_one = _make_edge(
        'edge-one',
        episodes=[episode_one.uuid],
        fact='Alice works at Acme',
    )
    edge_two = _make_edge(
        'edge-two',
        episodes=[episode_two.uuid],
        fact='Acme hires Bob',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_one], [edge_two]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    assert edges_by_episode[episode_one.uuid] == [edge_one]
    assert edges_by_episode[episode_two.uuid] == [edge_two]
    assert edge_one is not edge_two
    assert edge_one.episodes == [episode_one.uuid]
    assert edge_two.episodes == [episode_two.uuid]
    assert [prompt_name for prompt_name, _ in llm.calls] == [
        'dedupe_edges.resolve_edge',
        'dedupe_edges.resolve_edge',
    ]


@pytest.mark.asyncio
async def test_reverse_direction_same_fact_edges_remain_separate():
    clients, llm = _make_clients()
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    forward = _make_edge(
        'edge-forward',
        episodes=[episode_one.uuid],
        source='alice',
        target='acme',
    )
    reverse = _make_edge(
        'edge-reverse',
        episodes=[episode_two.uuid],
        source='acme',
        target='alice',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[forward], [reverse]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    assert edges_by_episode[episode_one.uuid] == [forward]
    assert edges_by_episode[episode_two.uuid] == [reverse]
    assert forward is not reverse
    assert forward.episodes == [episode_one.uuid]
    assert reverse.episodes == [episode_two.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_strict_exact_duplicates_merge_all_episodes_and_keep_canonical_uuid():
    clients, llm = _make_clients(require_entity_context=True)
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    edge_one = _make_edge('edge-a', episodes=[episode_one.uuid])
    edge_two = _make_edge(
        'edge-b',
        episodes=[episode_two.uuid],
        fact='  ALICE   works at acme  ',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_one], [edge_two]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    canonical = edges_by_episode[episode_one.uuid][0]
    assert canonical is edges_by_episode[episode_two.uuid][0]
    assert canonical.uuid == 'edge-a'
    assert canonical.episodes == [episode_one.uuid, episode_two.uuid]
    assert edge_two.episodes == [episode_two.uuid]
    assert llm.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize('duplicate_index', [0, False, 0.0, '0'])
async def test_strict_bulk_keeps_different_name_edges_separate_and_rejects_model_duplicate(
    duplicate_index,
):
    clients, llm = _make_clients(
        require_entity_context=True,
        llm_response={'duplicate_facts': [duplicate_index], 'contradicted_facts': []},
    )
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    edge_one = _make_edge(
        'edge-a',
        episodes=[episode_one.uuid],
        name='WORKS_AT',
    )
    edge_two = _make_edge(
        'edge-b',
        episodes=[episode_two.uuid],
        name='EMPLOYS',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_one], [edge_two]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    assert edges_by_episode[episode_one.uuid] == [edge_one]
    assert edges_by_episode[episode_two.uuid] == [edge_two]
    assert edge_one is not edge_two
    assert edge_one.uuid == 'edge-a'
    assert edge_two.uuid == 'edge-b'
    assert edge_one.episodes == [episode_one.uuid]
    assert edge_two.episodes == [episode_two.uuid]
    assert [prompt_name for prompt_name, _ in llm.calls] == [
        'dedupe_edges.resolve_edge',
        'dedupe_edges.resolve_edge',
    ]


@pytest.mark.asyncio
async def test_strict_reverse_direction_same_fact_edges_remain_independent():
    clients, llm = _make_clients(require_entity_context=True)
    episode_one = _make_episode('ep-1')
    episode_two = _make_episode('ep-2')
    forward = _make_edge(
        'edge-forward',
        episodes=[episode_one.uuid],
        source='alice',
        target='acme',
        name='WORKS_AT',
    )
    reverse = _make_edge(
        'edge-reverse',
        episodes=[episode_two.uuid],
        source='acme',
        target='alice',
        name='WORKS_AT',
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[forward], [reverse]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    assert edges_by_episode[episode_one.uuid] == [forward]
    assert edges_by_episode[episode_two.uuid] == [reverse]
    assert forward is not reverse
    assert forward.episodes == [episode_one.uuid]
    assert reverse.episodes == [episode_two.uuid]
    assert llm.calls == []
