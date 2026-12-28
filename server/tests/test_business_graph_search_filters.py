from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.documents import SourceLocator
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti

GRAPH_SCOPE = 'public-books-graph'
OTHER_SCOPE = 'restricted-graph'
CORPUS_ID = 'public-books'
RESTRICTED_CORPUS_ID = 'restricted-books'
QUERY = 'evidence filter query'
PARSER = 'test-parser-v1'


def make_source_fixture(
    document_id: str,
    text: str,
    *,
    corpus_id: str = CORPUS_ID,
    group_id: str = GRAPH_SCOPE,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    chunk_id = f'{corpus_id}:{document_id}:0'
    file_hash = hashlib.sha256(f'file:{document_id}'.encode()).hexdigest()
    chunk_hash = hashlib.sha256(text.encode()).hexdigest()
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        text=text,
        text_sha256=chunk_hash,
        page_start=7,
        page_end=7,
        source_locators=(
            SourceLocator(kind='pdf_page', block_start=0, block_end=1, page_start=7, page_end=7),
        ),
        parser_version=PARSER,
        enrichment_model_ids=(),
    )
    document = SimpleNamespace(
        document_id=document_id,
        group_id=group_id,
        corpus_id=corpus_id,
        title=f'Title {document_id}',
        file_name=f'{document_id}.pdf',
        file_sha256=file_hash,
        source_format='pdf',
        page_count=8,
        ingest_status='completed',
        chunks=[chunk],
    )
    episode = SimpleNamespace(
        uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk_id}')),
        group_id=group_id,
        episode_metadata={
            'document_id': document_id,
            'file_sha256': file_hash,
            'chunk_id': chunk_id,
            'page_start': 7,
            'page_end': 7,
            'parser_version': PARSER,
            'enrichment_model_ids': [],
            'business_ingestion_status': 'completed',
            'ingest_job_id': 'ingest-job-1',
        },
        content=text,
    )
    return document, episode


def make_edge(
    uuid: str,
    episodes: list[str],
    *,
    source_node_uuid: str,
    target_node_uuid: str,
    fact: str = 'Alpha connects to Beta',
    name: str = 'connected_to',
    group_id: str = GRAPH_SCOPE,
) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=uuid,
        group_id=group_id,
        name=name,
        fact=fact,
        source_node_uuid=source_node_uuid,
        target_node_uuid=target_node_uuid,
        episodes=list(episodes),
    )


def make_entity(uuid: str, name: str, *, group_id: str = GRAPH_SCOPE) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=uuid,
        group_id=group_id,
        name=name,
        summary='Entity summary',
        labels=['Entity'],
    )


class FakeDocumentStore:
    def __init__(self, documents: list[SimpleNamespace]):
        self.documents = {document.document_id: document for document in documents}

    def get(self, document_id: str) -> SimpleNamespace | None:
        return self.documents.get(document_id)


class FakeGraphiti:
    def __init__(
        self,
        *,
        edges: list[SimpleNamespace],
        episodes: list[SimpleNamespace],
        entities: list[SimpleNamespace],
        search_edges: list[SimpleNamespace] | None = None,
        search_nodes: list[SimpleNamespace] | None = None,
    ):
        self.edge_records = {edge.uuid: edge for edge in edges}
        self.episode_records = {episode.uuid: episode for episode in episodes}
        self.entity_records = {entity.uuid: entity for entity in entities}
        self.search_edges = list(edges if search_edges is None else search_edges)
        self.search_nodes = list(entities if search_nodes is None else search_nodes)
        self.search_calls: list[dict[str, Any]] = []
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(
                get_by_uuid=self.get_episode,
                get_by_uuids=self.get_episodes,
            ),
            entity=SimpleNamespace(
                get_by_uuid=self.get_entity,
                get_by_uuids=self.get_entities,
            ),
        )
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuid=self.get_edge))

    async def get_edge(self, edge_id: str, graph_scope: str) -> SimpleNamespace:
        edge = self.edge_records.get(edge_id)
        if edge is None or edge.group_id != graph_scope:
            raise EdgeNotFoundError(edge_id)
        return edge

    async def get_episode(self, episode_id: str, graph_scope: str) -> SimpleNamespace:
        episode = self.episode_records.get(episode_id)
        if episode is None or episode.group_id != graph_scope:
            raise NodeNotFoundError(episode_id)
        return episode

    async def get_episodes(
        self,
        episode_ids: list[str],
        group_id: str,
        *,
        require_all: bool = False,
    ) -> list[SimpleNamespace]:
        episodes: list[SimpleNamespace] = []
        for episode_id in episode_ids:
            episode = self.episode_records.get(episode_id)
            if episode is not None and episode.group_id == group_id:
                episodes.append(episode)
            elif require_all:
                raise NodeNotFoundError(episode_id)
        return episodes

    async def get_entity(self, entity_id: str, graph_scope: str) -> SimpleNamespace:
        entity = self.entity_records.get(entity_id)
        if entity is None or entity.group_id != graph_scope:
            raise NodeNotFoundError(entity_id)
        return entity

    async def get_entities(self, entity_ids: list[str], group_id: str) -> list[SimpleNamespace]:
        return [
            entity
            for entity_id in entity_ids
            if (entity := self.entity_records.get(entity_id)) is not None
            and entity.group_id == group_id
        ]

    async def search(self, **kwargs: Any) -> SimpleNamespace:
        self.search_calls.append(dict(kwargs))
        return SimpleNamespace(
            nodes=list(self.search_nodes),
            edges=list(self.search_edges[: kwargs['limit']]),
            edge_reranker_scores=[
                1.0 / (index + 1) for index, _edge in enumerate(self.search_edges)
            ][: kwargs['limit']],
        )


def relation_hash(
    graphiti: FakeGraphiti,
    store: FakeDocumentStore,
    edge: SimpleNamespace,
) -> str:
    references = []
    for episode_id in edge.episodes:
        episode = graphiti.episode_records[episode_id]
        reference = verified_episode_reference(
            episode,
            document_store=store,
            graph_scope=edge.group_id,
        )
        assert reference is not None
        references.append(reference)
    return relation_evidence_hash(
        edge.fact,
        references,
        graph_scope=edge.group_id,
        edge_uuid=edge.uuid,
        edge_name=edge.name,
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
    )


def set_principal(
    roles: set[BusinessRole],
    *,
    subject: str = 'graph-admin',
    graph_scopes: set[str] | None = None,
    corpus_ids: set[str] | None = None,
) -> None:
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject=subject,
        roles=roles,
        corpus_ids={CORPUS_ID} if corpus_ids is None else corpus_ids,
        graph_scopes={GRAPH_SCOPE} if graph_scopes is None else graph_scopes,
    )


def configure_api(
    *,
    edges: list[SimpleNamespace],
    episodes: list[SimpleNamespace],
    documents: list[SimpleNamespace],
    entities: list[SimpleNamespace],
    search_edges: list[SimpleNamespace] | None = None,
    search_nodes: list[SimpleNamespace] | None = None,
    roles: set[BusinessRole] | None = None,
) -> tuple[FakeGraphiti, FakeDocumentStore]:
    graphiti = FakeGraphiti(
        edges=edges,
        episodes=episodes,
        entities=entities,
        search_edges=search_edges,
        search_nodes=search_nodes,
    )
    store = FakeDocumentStore(documents)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_graphiti] = lambda: graphiti
    set_principal(roles or {BusinessRole.DATA_ADMIN})
    return graphiti, store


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


async def search(client: AsyncClient, **params: Any) -> dict[str, Any]:
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': QUERY, **params},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_graph_search_filters_are_optional_bounded_and_backward_compatible(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture('document-defaults', 'Defaults source')
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    first = make_edge('edge-1', [episode.uuid], source_node_uuid='entity-1', target_node_uuid='entity-2')
    second = make_edge(
        'edge-2',
        [episode.uuid],
        source_node_uuid='entity-2',
        target_node_uuid='entity-1',
        name='mentions',
    )
    configure_api(edges=[first, second], episodes=[episode], documents=[document], entities=entities)

    payload = await search(client)
    assert [relation['uuid'] for relation in payload['relations']] == ['edge-1', 'edge-2']

    operation = app.openapi()['paths']['/api/v1/graph/search']['get']
    parameters = {parameter['name']: parameter for parameter in operation['parameters']}
    for name in ('entity_uuid', 'relation_type'):
        assert parameters[name]['required'] is False
        schema = parameters[name]['schema']
        string_schema = next(
            (item for item in schema.get('anyOf', []) if item.get('type') == 'string'), schema
        )
        assert string_schema['maxLength'] == 500

    for params in ({'entity_uuid': ''}, {'relation_type': 'x' * 501}):
        response = await client.get(
            '/api/v1/graph/search',
            params={'graph_scope': GRAPH_SCOPE, 'query': QUERY, **params},
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_filter_backfills_later_authorized_edge_and_starts_rank_at_one(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture('document-backfill', 'Backfill source')
    entities = [
        make_entity('entity-other-1', 'Other One'),
        make_entity('entity-other-2', 'Other Two'),
        make_entity('entity-match', 'Match'),
        make_entity('entity-match-target', 'Match Target'),
    ]
    nonmatching = [
        make_edge(
            f'leading-edge-{index}',
            [episode.uuid],
            source_node_uuid='entity-other-1',
            target_node_uuid='entity-other-2',
        )
        for index in range(4)
    ]
    matching = make_edge(
        'matching-edge',
        [episode.uuid],
        source_node_uuid='entity-match',
        target_node_uuid='entity-match-target',
    )
    graphiti, _store = configure_api(
        edges=[*nonmatching, matching],
        episodes=[episode],
        documents=[document],
        entities=entities,
    )

    payload = await search(client, entity_uuid='entity-match', limit=1)
    assert [relation['uuid'] for relation in payload['relations']] == ['matching-edge']
    relation = payload['relations'][0]
    assert relation['retrieval_rank'] == 1
    assert relation['source_node_uuid'] == 'entity-match'
    assert relation['target_node_uuid'] == 'entity-match-target'
    assert [entity['uuid'] for entity in payload['entities']] == [
        'entity-match',
        'entity-match-target',
    ]
    assert [call['limit'] for call in graphiti.search_calls] == [4, 8]
    assert [call['query'] for call in graphiti.search_calls] == [QUERY, QUERY]
    assert relation['rrf_score'] is not None
    assert relation['raw_evidence_sha256'] is not None

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='normal-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    reader_payload = await search(client, entity_uuid='entity-match', limit=1)
    assert [item['uuid'] for item in reader_payload['relations']] == ['matching-edge']
    reader_relation = reader_payload['relations'][0]
    assert reader_relation['retrieval_rank'] == 1
    assert reader_relation['rrf_score'] is None
    assert reader_relation['raw_evidence_sha256'] is None


@pytest.mark.asyncio
async def test_relation_type_filter_is_exact_and_keeps_query_semantics(client: AsyncClient) -> None:
    document, episode = make_source_fixture('document-types', 'Types source')
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    edges = [
        make_edge('edge-connected', [episode.uuid], source_node_uuid='entity-1', target_node_uuid='entity-2'),
        make_edge(
            'edge-upper',
            [episode.uuid],
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            name='CONNECTED_TO',
        ),
        make_edge(
            'edge-mentions',
            [episode.uuid],
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            name='mentions',
        ),
    ]
    graphiti, _store = configure_api(
        edges=edges, episodes=[episode], documents=[document], entities=entities
    )

    payload = await search(client, relation_type='connected_to')
    assert [relation['uuid'] for relation in payload['relations']] == ['edge-connected']
    assert [relation['retrieval_rank'] for relation in payload['relations']] == [1]

    for selector in ('CONNECTED', 'connect', 'connected_to '):
        empty_payload = await search(client, relation_type=selector)
        assert empty_payload['relations'] == []

    assert {call['query'] for call in graphiti.search_calls} == {QUERY}


@pytest.mark.asyncio
async def test_entity_filter_uses_effective_correction_and_restore_identity(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture('document-correction', 'Correction source')
    entities = [
        make_entity('entity-original', 'Original Name'),
        make_entity('entity-target', 'Target Name'),
    ]
    edge = make_edge(
        'edge-corrected',
        [episode.uuid],
        source_node_uuid='entity-original',
        target_node_uuid='entity-target',
        fact='Corrected fact',
    )
    graphiti, store = configure_api(
        edges=[edge], episodes=[episode], documents=[document], entities=entities
    )
    raw_hash = relation_hash(graphiti, store, edge)
    correction_url = f'/api/v1/graph/relations/{edge.uuid}/corrections'

    split = await client.put(
        correction_url,
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'split',
            'endpoint': 'source',
            'reason': 'split the source endpoint',
        },
    )
    assert split.status_code == 200, split.text
    alias_uuid = split.json()['history'][0]['source_node_uuid']
    assert alias_uuid != 'entity-original'

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='normal-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    corrected = await search(client, entity_uuid=alias_uuid)
    assert [relation['uuid'] for relation in corrected['relations']] == ['edge-corrected']
    assert corrected['relations'][0]['source_node_uuid'] == alias_uuid
    assert corrected['relations'][0]['correction_revision'] == 1

    assert (await search(client, entity_uuid='entity-original'))['relations'] == []
    assert (await search(client, entity_uuid='Original Name'))['relations'] == []

    set_principal({BusinessRole.DATA_ADMIN}, subject='graph-admin')
    restore = await client.put(
        correction_url,
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore the source endpoint',
        },
    )
    assert restore.status_code == 200, restore.text

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='normal-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    restored = await search(client, entity_uuid='entity-original')
    assert [relation['uuid'] for relation in restored['relations']] == ['edge-corrected']
    assert restored['relations'][0]['source_node_uuid'] == 'entity-original'
    assert (await search(client, entity_uuid=alias_uuid))['relations'] == []


@pytest.mark.asyncio
async def test_filter_cannot_bypass_cross_corpus_sources_or_correction_dependencies(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture('document-public', 'Public source')
    restricted_document, restricted_episode = make_source_fixture(
        'document-restricted', 'Restricted source', corpus_id=RESTRICTED_CORPUS_ID
    )
    entities = [
        make_entity('entity-public-1', 'Public One'),
        make_entity('entity-public-2', 'Public Two'),
        make_entity('entity-restricted-1', 'Restricted One'),
        make_entity('entity-restricted-2', 'Restricted Two'),
    ]
    multi_source_edge = make_edge(
        'edge-multi-source',
        [public_episode.uuid, restricted_episode.uuid],
        source_node_uuid='entity-public-1',
        target_node_uuid='entity-public-2',
    )
    public_edge = make_edge(
        'edge-public',
        [public_episode.uuid],
        source_node_uuid='entity-public-1',
        target_node_uuid='entity-public-2',
        fact='Public fact',
    )
    restricted_edge = make_edge(
        'edge-restricted',
        [restricted_episode.uuid],
        source_node_uuid='entity-restricted-1',
        target_node_uuid='entity-restricted-2',
        fact='Restricted fact',
    )
    graphiti, store = configure_api(
        edges=[multi_source_edge, public_edge, restricted_edge],
        episodes=[public_episode, restricted_episode],
        documents=[public_document, restricted_document],
        entities=entities,
    )
    public_raw_hash = relation_hash(graphiti, store, public_edge)

    merge = await client.put(
        f'/api/v1/graph/relations/{public_edge.uuid}/corrections',
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': public_raw_hash,
            'action': 'merge',
            'endpoint': 'source',
            'target_uuid': 'entity-restricted-1',
            'target_edge_uuid': restricted_edge.uuid,
            'reason': 'merge into a restricted source',
        },
    )
    assert merge.status_code == 200, merge.text
    merged_source = merge.json()['history'][0]['source_node_uuid']
    assert merged_source == 'entity-restricted-1'

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='normal-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    assert (await search(client, entity_uuid='entity-public-1'))['relations'] == []
    assert (await search(client, entity_uuid=merged_source))['relations'] == []
    assert (await search(client, entity_uuid='entity-public-2'))['relations'] == []

    set_principal({BusinessRole.DATA_ADMIN}, subject='graph-admin')
    admin_payload = await search(client, entity_uuid=merged_source)
    admin_relations = {relation['uuid']: relation for relation in admin_payload['relations']}
    assert set(admin_relations) == {'edge-public', 'edge-restricted'}
    assert admin_relations['edge-public']['source_node_uuid'] == merged_source
    assert admin_relations['edge-public']['correction_revision'] == 1


@pytest.mark.asyncio
async def test_filter_expansion_is_bounded_to_one_thousand_candidates(client: AsyncClient) -> None:
    document, episode = make_source_fixture('document-bounded', 'Bounded source')
    entities = [make_entity('entity-a', 'Alpha'), make_entity('entity-b', 'Beta')]
    edges = [
        make_edge(
            f'edge-{index}',
            [episode.uuid],
            source_node_uuid='entity-a',
            target_node_uuid='entity-b',
        )
        for index in range(1000)
    ]
    graphiti, _store = configure_api(
        edges=edges, episodes=[episode], documents=[document], entities=entities
    )

    payload = await search(client, entity_uuid='entity-never-exists', limit=1)
    assert payload['relations'] == []
    assert payload['candidate_limit'] == 1000
    assert payload['candidate_limit_reached'] is True
    assert [call['limit'] for call in graphiti.search_calls] == [
        4, 8, 16, 32, 64, 128, 256, 512, 1000,
    ]


@pytest.mark.asyncio
async def test_filter_does_not_observe_hidden_sources_beyond_unfiltered_window(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture('document-window', 'Window source')
    restricted_document, restricted_episode = make_source_fixture(
        'document-beyond', 'Beyond source', corpus_id=RESTRICTED_CORPUS_ID
    )
    entities = [
        make_entity('entity-leading', 'Leading'),
        make_entity('entity-leading-target', 'Leading Target'),
        make_entity('entity-match', 'Match'),
        make_entity('entity-match-target', 'Match Target'),
        make_entity('entity-hidden', 'Hidden'),
        make_entity('entity-hidden-target', 'Hidden Target'),
    ]
    leading_edge = make_edge(
        'edge-leading',
        [public_episode.uuid],
        source_node_uuid='entity-leading',
        target_node_uuid='entity-leading-target',
    )
    hidden_edge = make_edge(
        'edge-beyond',
        [restricted_episode.uuid],
        source_node_uuid='entity-hidden',
        target_node_uuid='entity-hidden-target',
    )
    matching_edge = make_edge(
        'edge-matching',
        [public_episode.uuid],
        source_node_uuid='entity-match',
        target_node_uuid='entity-match-target',
    )
    configure_api(
        edges=[leading_edge, hidden_edge, matching_edge],
        episodes=[public_episode, restricted_episode],
        documents=[public_document, restricted_document],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    unfiltered = await search(client, limit=1)
    assert [relation['uuid'] for relation in unfiltered['relations']] == ['edge-leading']
    assert unfiltered['unverified_source_count'] == 0

    filtered = await search(client, entity_uuid='entity-match', limit=1)
    assert [relation['uuid'] for relation in filtered['relations']] == ['edge-matching']
    assert filtered['unverified_source_count'] == unfiltered['unverified_source_count']


@pytest.mark.asyncio
async def test_missing_and_invisible_selectors_are_indistinguishable(client: AsyncClient) -> None:
    public_document, public_episode = make_source_fixture('document-visible', 'Visible source')
    restricted_document, restricted_episode = make_source_fixture(
        'document-hidden', 'Hidden source', corpus_id=RESTRICTED_CORPUS_ID
    )
    entities = [
        make_entity('entity-visible-1', 'Visible One'),
        make_entity('entity-visible-2', 'Visible Two'),
        make_entity('entity-hidden-1', 'Hidden One'),
        make_entity('entity-hidden-2', 'Hidden Two'),
    ]
    visible_edge = make_edge(
        'edge-visible',
        [public_episode.uuid],
        source_node_uuid='entity-visible-1',
        target_node_uuid='entity-visible-2',
        name='visible_relation',
    )
    hidden_edge = make_edge(
        'edge-hidden',
        [restricted_episode.uuid],
        source_node_uuid='entity-hidden-1',
        target_node_uuid='entity-hidden-2',
        name='hidden_relation',
    )
    configure_api(
        edges=[visible_edge, hidden_edge],
        episodes=[public_episode, restricted_episode],
        documents=[public_document, restricted_document],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    invisible_entity = await search(client, entity_uuid='entity-hidden-1')
    missing_entity = await search(client, entity_uuid='entity-never-exists')
    assert invisible_entity == missing_entity
    assert invisible_entity['relations'] == []
    assert invisible_entity['unverified_source_count'] == 1

    invisible_type = await search(client, relation_type='hidden_relation')
    missing_type = await search(client, relation_type='never_relation')
    assert invisible_type == missing_type
    assert invisible_type['relations'] == []

    for payload in (invisible_entity, invisible_type):
        serialized = str(payload)
        for hidden_value in (
            'entity-hidden-1',
            'entity-hidden-2',
            'edge-hidden',
            'hidden_relation',
            'document-hidden',
            restricted_episode.uuid,
        ):
            assert hidden_value not in serialized
        assert payload['relations'] == []


def make_restricted_source(document_id: str, text: str) -> tuple[SimpleNamespace, SimpleNamespace]:
    return make_source_fixture(document_id, text, corpus_id=RESTRICTED_CORPUS_ID)


@pytest.mark.asyncio
async def test_filter_matches_unfiltered_disclosure_after_partial_authorization_window(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture(
        'document-window-public', 'Window public source'
    )
    hidden_document_one, hidden_episode_one = make_restricted_source(
        'document-window-hidden-one', 'Window hidden one'
    )
    hidden_document_two, hidden_episode_two = make_restricted_source(
        'document-window-hidden-two', 'Window hidden two'
    )
    entities = [make_entity('entity-a', 'Alpha'), make_entity('entity-b', 'Beta')]
    edges = [
        make_edge(
            'edge-visible-a',
            [public_episode.uuid],
            source_node_uuid='entity-a',
            target_node_uuid='entity-b',
        ),
        make_edge(
            'edge-hidden-one',
            [hidden_episode_one.uuid],
            source_node_uuid='entity-hidden-1',
            target_node_uuid='entity-hidden-2',
        ),
        make_edge(
            'edge-visible-b',
            [public_episode.uuid],
            source_node_uuid='entity-b',
            target_node_uuid='entity-a',
        ),
        make_edge(
            'edge-hidden-two',
            [hidden_episode_two.uuid],
            source_node_uuid='entity-hidden-3',
            target_node_uuid='entity-hidden-4',
        ),
    ]
    configure_api(
        edges=edges,
        episodes=[public_episode, hidden_episode_one, hidden_episode_two],
        documents=[public_document, hidden_document_one, hidden_document_two],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    unfiltered = await search(client, limit=2)
    assert [relation['uuid'] for relation in unfiltered['relations']] == [
        'edge-visible-a',
        'edge-visible-b',
    ]
    assert unfiltered['unverified_source_count'] == 1

    filtered = await search(client, entity_uuid='entity-never-exists', limit=2)
    assert filtered['relations'] == []
    assert filtered['unverified_source_count'] == unfiltered['unverified_source_count']


@pytest.mark.asyncio
async def test_filter_backfills_after_baseline_stop_without_extra_disclosure(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture(
        'document-backfill-public', 'Backfill public source'
    )
    hidden_document_one, hidden_episode_one = make_restricted_source(
        'document-backfill-hidden-one', 'Backfill hidden one'
    )
    hidden_document_two, hidden_episode_two = make_restricted_source(
        'document-backfill-hidden-two', 'Backfill hidden two'
    )
    entities = [
        make_entity('entity-a', 'Alpha'),
        make_entity('entity-b', 'Beta'),
        make_entity('entity-match', 'Match'),
        make_entity('entity-match-target', 'Match Target'),
    ]
    edges = [
        make_edge(
            'edge-visible-a',
            [public_episode.uuid],
            source_node_uuid='entity-a',
            target_node_uuid='entity-b',
        ),
        make_edge(
            'edge-hidden-one',
            [hidden_episode_one.uuid],
            source_node_uuid='entity-hidden-1',
            target_node_uuid='entity-hidden-2',
        ),
        make_edge(
            'edge-visible-b',
            [public_episode.uuid],
            source_node_uuid='entity-b',
            target_node_uuid='entity-a',
        ),
        make_edge(
            'edge-hidden-two',
            [hidden_episode_two.uuid],
            source_node_uuid='entity-hidden-3',
            target_node_uuid='entity-hidden-4',
        ),
        make_edge(
            'edge-matching',
            [public_episode.uuid],
            source_node_uuid='entity-match',
            target_node_uuid='entity-match-target',
        ),
    ]
    configure_api(
        edges=edges,
        episodes=[public_episode, hidden_episode_one, hidden_episode_two],
        documents=[public_document, hidden_document_one, hidden_document_two],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    unfiltered = await search(client, limit=2)
    assert [relation['uuid'] for relation in unfiltered['relations']] == [
        'edge-visible-a',
        'edge-visible-b',
    ]
    assert unfiltered['unverified_source_count'] == 1

    filtered = await search(client, entity_uuid='entity-match', limit=2)
    assert [relation['uuid'] for relation in filtered['relations']] == ['edge-matching']
    assert filtered['unverified_source_count'] == unfiltered['unverified_source_count']


@pytest.mark.asyncio
async def test_filter_holds_baseline_disclosure_across_candidate_rounds(
    client: AsyncClient,
) -> None:
    public_document, public_episode = make_source_fixture(
        'document-rounds-public', 'Rounds public source'
    )
    hidden_documents: list[SimpleNamespace] = []
    hidden_episodes: list[SimpleNamespace] = []
    for index in range(3):
        document, episode = make_restricted_source(
            f'document-rounds-hidden-{index}', f'Rounds hidden {index}'
        )
        hidden_documents.append(document)
        hidden_episodes.append(episode)
    entities = [
        make_entity('entity-a', 'Alpha'),
        make_entity('entity-b', 'Beta'),
        make_entity('entity-n', 'Neutral'),
        make_entity('entity-match', 'Match'),
        make_entity('entity-match-target', 'Match Target'),
    ]
    edges = [
        make_edge(
            'edge-visible-a',
            [public_episode.uuid],
            source_node_uuid='entity-a',
            target_node_uuid='entity-b',
        ),
        make_edge(
            'edge-hidden-one',
            [hidden_episodes[0].uuid],
            source_node_uuid='entity-hidden-1',
            target_node_uuid='entity-hidden-2',
        ),
        make_edge(
            'edge-visible-b',
            [public_episode.uuid],
            source_node_uuid='entity-b',
            target_node_uuid='entity-a',
        ),
        make_edge(
            'edge-hidden-two',
            [hidden_episodes[1].uuid],
            source_node_uuid='entity-hidden-3',
            target_node_uuid='entity-hidden-4',
        ),
        *[
            make_edge(
                f'edge-neutral-{index}',
                [public_episode.uuid],
                source_node_uuid='entity-n',
                target_node_uuid='entity-a',
            )
            for index in range(4)
        ],
        make_edge(
            'edge-hidden-three',
            [hidden_episodes[2].uuid],
            source_node_uuid='entity-hidden-5',
            target_node_uuid='entity-hidden-6',
        ),
        make_edge(
            'edge-matching',
            [public_episode.uuid],
            source_node_uuid='entity-match',
            target_node_uuid='entity-match-target',
        ),
    ]
    graphiti, _store = configure_api(
        edges=edges,
        episodes=[public_episode, *hidden_episodes],
        documents=[public_document, *hidden_documents],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
    )

    unfiltered = await search(client, limit=2)
    assert [relation['uuid'] for relation in unfiltered['relations']] == [
        'edge-visible-a',
        'edge-visible-b',
    ]
    assert unfiltered['unverified_source_count'] == 1

    filtered = await search(client, entity_uuid='entity-match', limit=2)
    assert [relation['uuid'] for relation in filtered['relations']] == ['edge-matching']
    assert filtered['unverified_source_count'] == unfiltered['unverified_source_count']
    # The unfiltered search saturates in one round; the filtered backfill
    # expands once more and must keep the first round's baseline disclosure.
    assert [call['limit'] for call in graphiti.search_calls] == [8, 8, 16]
