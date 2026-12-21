from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import create_model

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti import Graphiti
from graphiti_core.ingestion.change_set import PatchNode, ResolutionTrace
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance import node_operations as node_ops
from tests.graphiti_test_helpers import make_bare_graphiti


def _make_graphiti() -> Graphiti:
    graphiti = make_bare_graphiti()
    graphiti.clients = SimpleNamespace(
        driver=MagicMock(),
        llm_client=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
    )
    return graphiti


def _make_episode() -> EpisodicNode:
    return EpisodicNode(
        uuid='ep_uuid',
        name='Episode',
        group_id='group_1',
        source='message',
        source_description='desc',
        content='AMI is pinned at version 2.18.1.',
        valid_at=utc_now(),
    )


@pytest.mark.asyncio
async def test_extract_and_resolve_edges_preserves_dedup_uuid_map(monkeypatch):
    """Materialized endpoint merge must not clobber dedup remaps on extracted_nodes."""
    graphiti = _make_graphiti()

    extracted_ami = EntityNode(
        uuid='extracted-ami',
        name='AMI',
        group_id='group_1',
        labels=['Entity'],
    )
    canonical_ami = EntityNode(
        uuid='canonical-ami',
        name='AMI',
        group_id='group_1',
        labels=['Entity'],
    )
    version = EntityNode(
        uuid='version-uuid',
        name='version 2.18.1',
        group_id='group_1',
        labels=['Entity'],
    )

    extracted_nodes = [extracted_ami]
    nodes = [canonical_ami]
    uuid_map = {'extracted-ami': 'canonical-ami'}

    async def fake_extract_edges(
        _clients,
        _episode,
        nodes_arg,
        _previous_episodes,
        _edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        nodes_arg.append(version)
        edge = EntityEdge(
            source_node_uuid='extracted-ami',
            target_node_uuid='version-uuid',
            name='PINNED_AT',
            group_id=group_id or 'group_1',
            fact='AMI is pinned at version 2.18.1.',
            episodes=['ep_uuid'],
            created_at=utc_now(),
        )
        return [edge], [version]

    async def fake_resolve_extracted_edges(
        _clients,
        edges,
        _episode,
        resolved_nodes,
        _edge_types,
        _edge_type_map,
        **_kwargs,
    ):
        assert {n.uuid for n in resolved_nodes} == {'canonical-ami', 'version-uuid'}
        assert 'extracted-ami' not in {n.uuid for n in resolved_nodes}
        return edges, [], edges

    async def fake_resolve_extracted_nodes(
        _clients,
        extracted,
        _episode=None,
        _previous_episodes=None,
        _entity_types=None,
        identity_properties=None,
    ):
        return list(extracted), {node.uuid: node.uuid for node in extracted}, []

    monkeypatch.setattr(
        'graphiti_core.graphiti.extract_edges',
        fake_extract_edges,
    )
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_edges',
        fake_resolve_extracted_edges,
    )
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_nodes',
        fake_resolve_extracted_nodes,
    )

    resolved, invalidated, new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        extracted_nodes,
        [],
        {},
        'group_1',
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
    )

    assert uuid_map['extracted-ami'] == 'canonical-ami'
    assert uuid_map['version-uuid'] == 'version-uuid'
    assert {n.uuid for n in nodes} == {'canonical-ami', 'version-uuid'}
    assert len(resolved) == 1
    assert resolved[0].source_node_uuid == 'canonical-ami'
    assert resolved[0].target_node_uuid == 'version-uuid'
    assert invalidated == []
    assert new_edges == resolved


@pytest.mark.asyncio
async def test_materialized_endpoint_resolves_onto_existing_graph_node(monkeypatch):
    """A repeated value endpoint must dedup onto the canonical node already in the graph."""
    graphiti = _make_graphiti()

    ami = EntityNode(uuid='ami-uuid', name='AMI', group_id='group_1', labels=['Entity'])
    # Same name as the endpoint the LLM omitted from extracted entities on a prior episode.
    canonical_version = EntityNode(
        uuid='canonical-version',
        name='version 2.18.1',
        group_id='group_1',
        labels=['Entity'],
    )
    materialized_version = EntityNode(
        uuid='materialized-version',
        name='version 2.18.1',
        group_id='group_1',
        labels=['Entity'],
    )

    nodes = [ami]
    uuid_map = {'ami-uuid': 'ami-uuid'}
    resolve_calls: list[list[EntityNode]] = []

    async def fake_extract_edges(
        _clients,
        _episode,
        _nodes,
        _previous_episodes,
        _edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        edge = EntityEdge(
            source_node_uuid='ami-uuid',
            target_node_uuid='materialized-version',
            name='PINNED_AT',
            group_id=group_id or 'group_1',
            fact='AMI is pinned at version 2.18.1.',
            episodes=['ep_uuid'],
            created_at=utc_now(),
        )
        return [edge], [materialized_version]

    async def fake_resolve_extracted_nodes(
        _clients,
        extracted,
        _episode=None,
        _previous_episodes=None,
        _entity_types=None,
        identity_properties=None,
    ):
        resolve_calls.append(list(extracted))
        return (
            [canonical_version],
            {node.uuid: canonical_version.uuid for node in extracted},
            [],
        )

    async def fake_resolve_extracted_edges(
        _clients,
        edges,
        _episode,
        _resolved_nodes,
        _edge_types,
        _edge_type_map,
        **_kwargs,
    ):
        return edges, [], edges

    monkeypatch.setattr('graphiti_core.graphiti.extract_edges', fake_extract_edges)
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_nodes', fake_resolve_extracted_nodes
    )
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_edges', fake_resolve_extracted_edges
    )

    resolved, _invalidated, _new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        [ami],
        [],
        {},
        'group_1',
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
    )

    assert [node.uuid for node in resolve_calls[0]] == ['materialized-version']
    assert uuid_map['materialized-version'] == 'canonical-version'
    assert {node.uuid for node in nodes} == {'ami-uuid', 'canonical-version'}
    assert resolved[0].target_node_uuid == 'canonical-version'


@pytest.mark.asyncio
async def test_materialized_endpoint_resolving_onto_source_drops_self_edge(monkeypatch):
    """Dedup collapsing both endpoints onto one node must not yield a self-edge."""
    graphiti = _make_graphiti()

    postgres = EntityNode(
        uuid='postgres-uuid', name='Postgres', group_id='group_1', labels=['Entity']
    )
    materialized = EntityNode(
        uuid='materialized-pg16', name='Postgres 16', group_id='group_1', labels=['Entity']
    )

    nodes = [postgres]
    uuid_map = {'postgres-uuid': 'postgres-uuid'}

    async def fake_extract_edges(
        _clients,
        _episode,
        _nodes,
        _previous_episodes,
        _edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        edge = EntityEdge(
            source_node_uuid='postgres-uuid',
            target_node_uuid='materialized-pg16',
            name='PINNED_AT',
            group_id=group_id or 'group_1',
            fact='Postgres is pinned at Postgres 16.',
            episodes=['ep_uuid'],
            created_at=utc_now(),
        )
        return [edge], [materialized]

    async def fake_resolve_extracted_nodes(
        _clients,
        extracted,
        _episode=None,
        _previous_episodes=None,
        _entity_types=None,
        identity_properties=None,
    ):
        return [postgres], {node.uuid: postgres.uuid for node in extracted}, []

    async def fake_resolve_extracted_edges(
        _clients,
        edges,
        _episode,
        _resolved_nodes,
        _edge_types,
        _edge_type_map,
        **_kwargs,
    ):
        assert edges == []
        return edges, [], edges

    monkeypatch.setattr('graphiti_core.graphiti.extract_edges', fake_extract_edges)
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_nodes', fake_resolve_extracted_nodes
    )
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_edges', fake_resolve_extracted_edges
    )

    resolved, _invalidated, _new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        [postgres],
        [],
        {},
        'group_1',
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
    )

    assert resolved == []
    assert [node.uuid for node in nodes] == ['postgres-uuid']


@pytest.mark.asyncio
async def test_materialized_endpoint_reuses_same_name_node_from_this_episode(monkeypatch):
    """An endpoint matching a node already resolved for this episode must not be duplicated."""
    graphiti = _make_graphiti()

    ami = EntityNode(uuid='ami-uuid', name='AMI', group_id='group_1', labels=['Entity'])
    resolved_version = EntityNode(
        uuid='resolved-version',
        name='version 2.18.1',
        group_id='group_1',
        labels=['Entity'],
    )
    materialized_version = EntityNode(
        uuid='materialized-version',
        name='Version 2.18.1 ',
        group_id='group_1',
        labels=['Entity'],
    )

    nodes = [ami, resolved_version]
    uuid_map = {'ami-uuid': 'ami-uuid', 'resolved-version': 'resolved-version'}

    async def fake_extract_edges(
        _clients,
        _episode,
        _nodes,
        _previous_episodes,
        _edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        edge = EntityEdge(
            source_node_uuid='ami-uuid',
            target_node_uuid='materialized-version',
            name='PINNED_AT',
            group_id=group_id or 'group_1',
            fact='AMI is pinned at version 2.18.1.',
            episodes=['ep_uuid'],
            created_at=utc_now(),
        )
        return [edge], [materialized_version]

    async def fail_resolve_extracted_nodes(*_args, **_kwargs):
        raise AssertionError('endpoint already present in this episode should not be re-resolved')

    async def fake_resolve_extracted_edges(
        _clients,
        edges,
        _episode,
        _resolved_nodes,
        _edge_types,
        _edge_type_map,
        **_kwargs,
    ):
        return edges, [], edges

    monkeypatch.setattr('graphiti_core.graphiti.extract_edges', fake_extract_edges)
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_nodes', fail_resolve_extracted_nodes
    )
    monkeypatch.setattr(
        'graphiti_core.graphiti.resolve_extracted_edges', fake_resolve_extracted_edges
    )

    resolved, _invalidated, _new_edges = await graphiti._extract_and_resolve_edges(
        _make_episode(),
        [ami],
        [],
        {},
        'group_1',
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
    )

    assert uuid_map['materialized-version'] == 'resolved-version'
    assert [node.uuid for node in nodes] == ['ami-uuid', 'resolved-version']
    assert resolved[0].target_node_uuid == 'resolved-version'


@pytest.mark.asyncio
async def test_strict_materialized_endpoint_does_not_merge_by_name_and_records_trace(monkeypatch):
    """Strict mode must resolve materialized endpoints instead of merging normalized names."""
    graphiti = _make_graphiti()
    graphiti.clients.require_entity_context = True
    existing = EntityNode(
        uuid='existing-node', name='Acme Robotics', group_id='group_1', labels=['Entity']
    )
    materialized = EntityNode(
        uuid='materialized-node',
        name=' acme robotics ',
        group_id='group_1',
        labels=['Entity'],
    )
    nodes = [existing]
    uuid_map = {'existing-node': 'existing-node'}
    trace = ResolutionTrace()
    collect = AsyncMock(return_value=[[]])
    monkeypatch.setattr(node_ops, 'collect_candidate_nodes', collect)

    await graphiti._merge_materialized_endpoint_nodes(
        [materialized],
        _make_episode(),
        [],
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
        trace=trace,
    )

    assert collect.await_count == 1
    assert [node.uuid for node in nodes] == ['existing-node', 'materialized-node']
    assert uuid_map == {
        'existing-node': 'existing-node',
        'materialized-node': 'materialized-node',
    }
    assert trace.seen_node_candidates == {'materialized-node': []}
    assert trace.node_resolutions == {'materialized-node': 'materialized-node'}


@pytest.mark.asyncio
async def test_strict_materialized_endpoint_reuses_known_same_uuid(monkeypatch):
    graphiti = _make_graphiti()
    graphiti.clients.require_entity_context = True
    existing = EntityNode(
        uuid='shared-node', name='Acme Robotics', group_id='group_1', labels=['Entity']
    )
    materialized = EntityNode(
        uuid='shared-node', name='Acme Robotics Inc.', group_id='group_1', labels=['Entity']
    )
    nodes = [existing]
    uuid_map = {'shared-node': 'shared-node'}
    trace = ResolutionTrace()
    collect = AsyncMock(side_effect=AssertionError('known UUID should not be resolved again'))
    monkeypatch.setattr(node_ops, 'collect_candidate_nodes', collect)

    await graphiti._merge_materialized_endpoint_nodes(
        [materialized],
        _make_episode(),
        [],
        None,
        nodes,
        uuid_map,
        clients=graphiti.clients,
        trace=trace,
    )

    assert collect.await_count == 0
    assert [node.uuid for node in nodes] == ['shared-node']
    assert uuid_map == {'shared-node': 'shared-node'}
    assert trace.node_resolutions == {}


@pytest.mark.asyncio
async def test_strict_materialized_endpoint_still_matches_unique_identity_key(monkeypatch):
    graphiti = _make_graphiti()
    graphiti.clients.require_entity_context = True
    entity_types = {'Person': create_model('Person')}
    candidate = EntityNode(
        uuid='stored-alex',
        name='Alex Morgan',
        group_id='group_1',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )
    materialized = EntityNode(
        uuid='materialized-alex',
        name='Alex M.',
        group_id='group_1',
        labels=['Entity', 'Person'],
        attributes={'email': 'alex@example.com'},
    )
    nodes: list[EntityNode] = []
    uuid_map: dict[str, str] = {}
    trace = ResolutionTrace()
    collect = AsyncMock(return_value=[[candidate]])
    monkeypatch.setattr(node_ops, 'collect_candidate_nodes', collect)

    await graphiti._merge_materialized_endpoint_nodes(
        [materialized],
        _make_episode(),
        [],
        entity_types,
        nodes,
        uuid_map,
        identity_properties={'Person': ['email']},
        clients=graphiti.clients,
        trace=trace,
    )

    assert collect.await_args is not None
    assert collect.await_args.kwargs['identity_properties'] == {'Person': ['email']}
    assert [node.uuid for node in nodes] == ['stored-alex']
    assert uuid_map == {'materialized-alex': 'stored-alex'}
    assert trace.seen_node_candidates == {'materialized-alex': ['stored-alex']}
    assert trace.node_resolutions == {'materialized-alex': 'stored-alex'}
    assert trace.stored_node_uuids == {'stored-alex'}
    assert any(
        isinstance(operation, PatchNode) and operation.node_uuid == 'stored-alex'
        for operation in trace.operations
    )
