"""Concurrent analyze and repair tests for require_entity_context propagation."""

from typing import cast
from unittest.mock import AsyncMock

import pytest

from graphiti_core import graphiti as graphiti_module
from graphiti_core.graphiti import Graphiti
from graphiti_core.ingestion import phases
from graphiti_core.ingestion.phases import AdmittedUnit, analyze_bulk
from graphiti_core.utils.maintenance import node_operations as node_ops
from tests.ingestion.ingestion_fixtures import GROUP, T0, Harness, make_episode, make_node


async def _admit_bulk_unit(h: Harness, episode_uuids: list[str]) -> AdmittedUnit:
    admission = await h.store.begin_admit(GROUP, 'bulk', h.config.lease_seconds)
    assert admission is not None
    await h.store.end_admit(GROUP, admission.seq)
    return AdmittedUnit(
        group_id=GROUP,
        unit_id='bulk',
        seq=admission.seq,
        created_at=T0,
        bulk=True,
        episodes=[make_episode(uuid) for uuid in episode_uuids],
        previous_episodes=[[] for _ in episode_uuids],
    )


@pytest.mark.asyncio
async def test_concurrent_analyze_uses_copied_clients_require_entity_context(monkeypatch):
    h = Harness(monkeypatch)
    h.clients.require_entity_context = True
    h.graphiti._extract_and_dedupe_nodes_bulk = Graphiti._extract_and_dedupe_nodes_bulk.__get__(
        h.graphiti
    )
    h.graphiti._resolve_nodes_and_edges_bulk = Graphiti._resolve_nodes_and_edges_bulk.__get__(
        h.graphiti
    )
    stored = make_node('stored', 'Ana Lopez')
    extracted = [
        [make_node('x1', 'Ana Lopez')],
        [make_node('x2', 'Other entity')],
    ]

    async def collect_candidates(clients, nodes, *args, **kwargs):
        return [[stored] if node.name == 'Ana Lopez' else [] for node in nodes]

    monkeypatch.setattr(node_ops, 'collect_candidate_nodes', collect_candidates)
    monkeypatch.setattr(
        graphiti_module,
        'extract_nodes_and_edges_bulk',
        AsyncMock(return_value=(extracted, [[], []])),
    )
    monkeypatch.setattr(phases, 'dedupe_edges_bulk', AsyncMock(return_value={'ep1': [], 'ep2': []}))
    monkeypatch.setattr(
        graphiti_module, 'resolve_extracted_edges', AsyncMock(return_value=([], [], []))
    )
    unit = await _admit_bulk_unit(h, ['ep1', 'ep2'])
    unit.clients = h.clients.model_copy(update={'driver': h.clients.driver})

    change_set = await analyze_bulk(cast(Graphiti, h.graphiti), h.store, unit)

    assert {node.uuid for node in change_set.create_nodes} == {'x1', 'x2'}
    assert change_set.node_resolutions['x1'] == 'x1'
    assert set(change_set.node_uuids) == {'x1', 'x2'}
    h.llm.assert_not_awaited()


@pytest.mark.asyncio
async def test_repair_uses_copied_clients_require_entity_context(monkeypatch):
    h = Harness(monkeypatch)
    h.clients.require_entity_context = True
    h.graph.add(make_node('s1', 'Acme'))
    unit = await h.admit('u1')
    unit.clients = h.clients.model_copy(update={'driver': h.clients.driver})
    change_set = await h.analyze(
        unit,
        create_nodes=[make_node('a2', 'Acme')],
        node_resolutions={'a2': 'a2'},
        seen_node_candidates={'a2': []},
    )

    result = await h.commit(unit, change_set)

    assert result.change_set.uuid_map == {}
    assert result.change_set.node_resolutions == {'a2': 'a2'}
    assert result.change_set.seen_node_candidates == {'a2': ['s1']}
    assert set(h.graph.nodes) == {'s1', 'a2'}
    h.llm.assert_not_awaited()
