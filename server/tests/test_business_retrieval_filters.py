from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from test_business_graph_search_filters import (
    CORPUS_ID,
    GRAPH_SCOPE,
    QUERY,
    FakeDocumentStore,
    FakeGraphiti,
    make_edge,
    make_entity,
    make_source_fixture,
    search,
    set_principal,
)

from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_search_filters import (
    MAX_GRAPH_SEARCH_SCENARIO_TERMS,
    GraphSearchFilters,
    graph_search_scenario_terms,
    graph_search_subgraph_distances,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture
def repository() -> Any:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_business_repository,
        get_business_principal,
        get_document_store,
        get_graphiti,
    ):
        app.dependency_overrides.pop(dependency, None)


def configure(
    *,
    edges: list[SimpleNamespace],
    episodes: list[SimpleNamespace],
    documents: list[SimpleNamespace],
    entities: list[SimpleNamespace],
    roles: set[BusinessRole] | None = None,
) -> FakeGraphiti:
    graphiti = FakeGraphiti(
        edges=edges,
        episodes=episodes,
        entities=entities,
    )
    store = FakeDocumentStore(documents)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_graphiti] = lambda: graphiti
    set_principal(roles or {BusinessRole.DATA_ADMIN})
    return graphiti


def publish_scenario_snapshot(
    repository: BusinessRepository,
    *,
    name: str,
    objectives: list[str],
    constraints: list[str],
    graph_scope: str = GRAPH_SCOPE,
) -> ScenarioSnapshot:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name=name,
            description='Baseline',
            objectives=objectives,
            constraints=constraints,
        )
    )
    repository.submit_template_for_review(template.template_id, template.version, actor='admin')
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='reviewer',
    )
    repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='admin',
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope=graph_scope,
        )
    )
    assert repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version) is not None
    return snapshot


def test_scenario_terms_and_subgraph_helpers_are_bounded_and_deterministic() -> None:
    data = {
        'schema_version': 'scenario.template.v1',
        'name': 'Harbor Defense',
        'description': 'Protect naval logistics and harbor logistics.',
        'objectives': ['Preserve harbor access'],
        'constraints': ['Avoid civilian disruption'],
        'ignored_field_name': 'irrelevantkey',
        'parameters': {'a': {'b': {'c': {'d': {'e': {'f': 'depthseven'}}}}}},
    }
    reordered = {key: data[key] for key in reversed(list(data))}
    first = graph_search_scenario_terms(data)
    second = graph_search_scenario_terms(reordered)
    assert first == second
    assert len(first) <= MAX_GRAPH_SEARCH_SCENARIO_TERMS
    assert first.index('harbor') < first.index('naval')
    assert 'and' not in first
    assert 'scenario' not in first
    assert 'template' not in first
    assert 'ignored_field_name' not in first
    assert 'depthseven' not in first

    huge = graph_search_scenario_terms(
        {'name': ' '.join(f'term{index}' for index in range(500))}
    )
    assert len(huge) <= MAX_GRAPH_SEARCH_SCENARIO_TERMS
    assert len(set(huge)) == len(huge)

    distances = graph_search_subgraph_distances(
        'root',
        [
            ('root', 'one'),
            ('one', 'two'),
            ('two', 'three'),
            ('other', 'isolated'),
        ],
        max_depth=2,
    )
    assert distances == {'root': 0, 'one': 1, 'two': 2}

    filters = GraphSearchFilters(
        entity_uuid='one',
        relation_type='connects',
        topic='NAVAL   LOGISTICS',
        subgraph_root_uuid='root',
        subgraph_depth=2,
        scenario_active=True,
        scenario_terms=('harbor',),
    )
    assert filters.active_names == (
        'entity_uuid',
        'relation_type',
        'topic',
        'subgraph',
        'scenario',
    )
    assert filters.matches(
        source_uuid='one',
        target_uuid='two',
        relation_name='connects',
        fact='Naval logistics keeps harbor access open',
        subgraph_distance=1,
    )
    assert not filters.matches(
        source_uuid='one',
        target_uuid='two',
        relation_name='connects',
        fact='Naval logistics support port traffic',
        subgraph_distance=1,
    )
    scenario_only = GraphSearchFilters(scenario_active=True, scenario_terms=('port',))
    assert not scenario_only.matches(
        source_uuid='one',
        target_uuid='two',
        relation_name='connects',
        fact='Support traffic remains available',
    )
    assert not filters.matches(
        source_uuid='one',
        target_uuid='two',
        relation_name='connects',
        fact='Naval logistics keeps harbor access open',
        subgraph_distance=2,
    )


@pytest.mark.asyncio
async def test_topic_filter_matches_normalized_authorized_text_and_reports_diagnostics(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture(
        'document-topic',
        'Harbor source excerpt for domain review',
    )
    evidence_document, evidence_episode = make_source_fixture(
        'document-topic-evidence',
        'Harbor source excerpt with naval logistics operations',
    )
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    fact_match = make_edge(
        'edge-fact',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Naval Logistics coordinates Harbor access',
    )
    evidence_match = make_edge(
        'edge-evidence',
        [evidence_episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Unrelated short fact',
    )
    nonmatch = make_edge(
        'edge-other',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Alpha coordinates Beta',
    )
    graphiti = configure(
        edges=[nonmatch, fact_match, evidence_match],
        episodes=[episode, evidence_episode],
        documents=[document, evidence_document],
        entities=entities,
    )

    payload = await search(client, topic='  NAVAL   logistics ', limit=10)
    assert [relation['uuid'] for relation in payload['relations']] == [
        'edge-fact',
        'edge-evidence',
    ]
    assert [relation['retrieval_rank'] for relation in payload['relations']] == [1, 2]
    assert all(
        relation['matched_filters'] == ['topic'] for relation in payload['relations']
    )
    assert payload['relations'][0]['evidence'][0]['page_start'] == 7
    locators = payload['relations'][0]['evidence'][0]['source_locators']
    assert len(locators) == 1
    assert locators[0]['kind'] == 'pdf_page'
    assert (locators[0]['page_start'], locators[0]['page_end']) == (7, 7)
    diagnostics = payload['diagnostics']
    assert diagnostics == {
        'active_filters': ['topic'],
        'authorized_candidates_considered': 3,
        'matched_candidates': 2,
        'filtered_out_candidates': 1,
        'returned_relations': 2,
        'filter_truncated': True,
    }
    assert [call['limit'] for call in graphiti.search_calls] == [40]
    assert len(graphiti.search_calls) == 1

    empty = await search(client, topic='missing topic phrase')
    assert empty['relations'] == []
    assert empty['diagnostics']['filtered_out_candidates'] == 3
    assert empty['diagnostics']['filter_truncated'] is True


@pytest.mark.asyncio
async def test_subgraph_filter_is_bounded_to_authorized_candidate_window_and_depth(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture('document-subgraph', 'Subgraph source')
    entities = [
        make_entity('root', 'Root'),
        make_entity('one', 'One'),
        make_entity('two', 'Two'),
        make_entity('three', 'Three'),
        make_entity('other', 'Other'),
    ]
    root_one = make_edge(
        'edge-root-one',
        [episode.uuid],
        source_node_uuid='root',
        target_node_uuid='one',
        fact='Root links to One',
    )
    one_two = make_edge(
        'edge-one-two',
        [episode.uuid],
        source_node_uuid='one',
        target_node_uuid='two',
        fact='One links to Two',
    )
    two_three = make_edge(
        'edge-two-three',
        [episode.uuid],
        source_node_uuid='two',
        target_node_uuid='three',
        fact='Two links to Three',
    )
    disconnected = make_edge(
        'edge-disconnected',
        [episode.uuid],
        source_node_uuid='other',
        target_node_uuid='other',
        fact='Other links to itself',
    )
    graphiti = configure(
        edges=[root_one, one_two, two_three, disconnected],
        episodes=[episode],
        documents=[document],
        entities=entities,
    )

    depth_one = await search(client, subgraph_root_uuid='root', subgraph_depth=1, limit=10)
    assert [relation['uuid'] for relation in depth_one['relations']] == ['edge-root-one']
    assert depth_one['relations'][0]['subgraph_distance'] == 0
    assert depth_one['relations'][0]['matched_filters'] == ['subgraph']
    assert depth_one['diagnostics'] == {
        'active_filters': ['subgraph'],
        'authorized_candidates_considered': 4,
        'matched_candidates': 1,
        'filtered_out_candidates': 3,
        'returned_relations': 1,
        'filter_truncated': True,
    }

    depth_two = await search(client, subgraph_root_uuid='root', subgraph_depth=2, limit=10)
    assert [relation['uuid'] for relation in depth_two['relations']] == [
        'edge-root-one',
        'edge-one-two',
    ]
    assert [relation['subgraph_distance'] for relation in depth_two['relations']] == [0, 1]

    depth_three = await search(
        client, subgraph_root_uuid='root', subgraph_depth=3, limit=10
    )
    assert [relation['uuid'] for relation in depth_three['relations']] == [
        'edge-root-one',
        'edge-one-two',
        'edge-two-three',
    ]
    assert [relation['retrieval_rank'] for relation in depth_three['relations']] == [1, 2, 3]

    missing = await search(client, subgraph_root_uuid='never-exists', subgraph_depth=3)
    assert missing['relations'] == []
    assert missing['diagnostics']['authorized_candidates_considered'] == 4
    assert missing['diagnostics']['filtered_out_candidates'] == 4
    assert [call['limit'] for call in graphiti.search_calls] == [40, 40, 40, 40]

    for params in (
        {'subgraph_depth': 1},
        {'subgraph_root_uuid': 'root', 'subgraph_depth': 4},
        {'subgraph_root_uuid': '  '},
    ):
        response = await client.get(
            '/api/v1/graph/search',
            params={'graph_scope': GRAPH_SCOPE, 'query': QUERY, **params},
        )
        assert response.status_code == 422, (params, response.text)


@pytest.mark.asyncio
async def test_scenario_filter_requires_role_snapshot_scope_and_combines_with_topic(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    document, episode = make_source_fixture(
        'document-scenario',
        'Evidence excerpt for context review',
    )
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    naval = make_edge(
        'edge-naval',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Naval logistics protects harbor access',
    )
    harbor = make_edge(
        'edge-harbor',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Harbor access remains open for civilians',
    )
    unrelated = make_edge(
        'edge-unrelated',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Army training continues inland',
    )
    configure(
        edges=[unrelated, naval, harbor],
        episodes=[episode],
        documents=[document],
        entities=entities,
    )
    snapshot = publish_scenario_snapshot(
        repository,
        name='Harbor Defense',
        objectives=['Protect naval logistics'],
        constraints=['Preserve harbor access'],
    )
    params = {
        'scenario_id': str(snapshot.scenario_id),
        'scenario_snapshot_version': snapshot.snapshot_version,
    }

    scenario = await search(client, **params)
    assert [relation['uuid'] for relation in scenario['relations']] == [
        'edge-naval',
        'edge-harbor',
    ]
    assert all(
        relation['matched_filters'] == ['scenario'] for relation in scenario['relations']
    )
    assert scenario['diagnostics']['active_filters'] == ['scenario']
    assert scenario['diagnostics']['authorized_candidates_considered'] == 3
    assert scenario['diagnostics']['filtered_out_candidates'] == 1
    assert str(snapshot.scenario_id) not in str(scenario['diagnostics'])
    assert 'naval' not in str(scenario['diagnostics']).casefold()

    combined = await search(client, topic='naval logistics', **params)
    assert [relation['uuid'] for relation in combined['relations']] == ['edge-naval']
    assert combined['relations'][0]['matched_filters'] == ['topic', 'scenario']
    assert combined['diagnostics']['active_filters'] == ['topic', 'scenario']

    missing = await search(
        client,
        scenario_id=str(uuid4()),
        scenario_snapshot_version=1,
    )
    assert missing['relations'] == []
    assert missing['diagnostics']['active_filters'] == ['scenario']
    assert missing['diagnostics']['filtered_out_candidates'] == 3

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='scenario-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    denied = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': QUERY, **params},
    )
    assert denied.status_code == 403

    set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='scenario-preparer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    other_scope_snapshot = publish_scenario_snapshot(
        repository,
        name='Other Scope Scenario',
        objectives=['Other naval objective'],
        constraints=[],
        graph_scope='other-graph',
    )
    cross_scope = await search(
        client,
        scenario_id=str(other_scope_snapshot.scenario_id),
        scenario_snapshot_version=other_scope_snapshot.snapshot_version,
    )
    assert cross_scope['relations'] == []
    assert cross_scope['diagnostics']['filtered_out_candidates'] == 3

    for bad_params in (
        {'scenario_id': str(snapshot.scenario_id)},
        {'scenario_snapshot_version': 1},
        {'scenario_id': 'not-a-uuid', 'scenario_snapshot_version': 1},
        {'scenario_id': str(snapshot.scenario_id), 'scenario_snapshot_version': 0},
    ):
        response = await client.get(
            '/api/v1/graph/search',
            params={'graph_scope': GRAPH_SCOPE, 'query': QUERY, **bad_params},
        )
        assert response.status_code == 422, (bad_params, response.text)


@pytest.mark.asyncio
async def test_filters_do_not_expose_restricted_candidates_or_change_locators(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture(
        'document-public-filter',
        'Public naval logistics evidence',
    )
    restricted_document, restricted_episode = make_source_fixture(
        'document-restricted-filter',
        'Restricted naval logistics evidence',
        corpus_id='restricted-books',
    )
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    public_edge = make_edge(
        'edge-public-filter',
        [public_episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Public naval logistics fact',
    )
    restricted_edge = make_edge(
        'edge-restricted-filter',
        [restricted_episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Restricted naval logistics fact',
    )
    graphiti = configure(
        edges=[restricted_edge, public_edge],
        episodes=[public_episode, restricted_episode],
        documents=[public_document, restricted_document],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    payload = await search(client, topic='naval logistics', subgraph_root_uuid='entity-1')
    assert [relation['uuid'] for relation in payload['relations']] == ['edge-public-filter']
    assert payload['relations'][0]['matched_filters'] == ['topic', 'subgraph']
    assert payload['relations'][0]['subgraph_distance'] == 0
    assert payload['diagnostics'] == {
        'active_filters': ['topic', 'subgraph'],
        'authorized_candidates_considered': 1,
        'matched_candidates': 1,
        'filtered_out_candidates': 0,
        'returned_relations': 1,
        'filter_truncated': True,
    }
    serialized = str(payload)
    for hidden in (
        'edge-restricted-filter',
        'document-restricted-filter',
        'Restricted naval logistics fact',
        restricted_episode.uuid,
    ):
        assert hidden not in serialized
    assert [call['limit'] for call in graphiti.search_calls] == [40]


@pytest.mark.asyncio
async def test_graph_search_extended_filter_parameters_are_optional_and_bounded() -> None:
    operation = app.openapi()['paths']['/api/v1/graph/search']['get']
    parameters = {parameter['name']: parameter for parameter in operation['parameters']}
    for name in (
        'topic',
        'subgraph_root_uuid',
        'subgraph_depth',
        'scenario_id',
        'scenario_snapshot_version',
    ):
        assert parameters[name]['required'] is False
    for name in ('topic', 'subgraph_root_uuid'):
        schema = parameters[name]['schema']
        string_schema = next(
            (item for item in schema.get('anyOf', []) if item.get('type') == 'string'),
            schema,
        )
        assert string_schema['maxLength'] == 500
    depth_schema = parameters['subgraph_depth']['schema']
    depth_schema = next(
        (item for item in depth_schema.get('anyOf', []) if item.get('type') == 'integer'),
        depth_schema,
    )
    assert (depth_schema['minimum'], depth_schema['maximum']) == (1, 3)
    version_schema = parameters['scenario_snapshot_version']['schema']
    version_schema = next(
        (item for item in version_schema.get('anyOf', []) if item.get('type') == 'integer'),
        version_schema,
    )
    assert version_schema['minimum'] == 1
