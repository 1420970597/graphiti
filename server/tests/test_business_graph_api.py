import hashlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.documents import SourceLocator
from graphiti_core.errors import NodeNotFoundError
from httpx import ASGITransport, AsyncClient

import graph_service.business.graph_router as graph_router_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti

DOCUMENT_ID = 'document-1'
CHUNK_ID = 'public-books:document-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'a' * 64
CHUNK_TEXT = 'Verified source excerpt'
CHUNK_HASH = hashlib.sha256(CHUNK_TEXT.encode()).hexdigest()
GRAPH_SCOPE = 'public-books-graph'


def graph_node(
    uuid: str,
    name: str,
    *,
    group_id: str = GRAPH_SCOPE,
) -> SimpleNamespace:
    return SimpleNamespace(uuid=uuid, group_id=group_id, name=name, summary='', labels=[])


def graph_edge(
    uuid: str,
    episodes: list[str],
    *,
    fact: str = 'Alpha connects to Beta',
    source_node_uuid: str = 'entity-1',
    target_node_uuid: str = 'entity-2',
    group_id: str = GRAPH_SCOPE,
) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=uuid,
        group_id=group_id,
        name='connected_to',
        fact=fact,
        source_node_uuid=source_node_uuid,
        target_node_uuid=target_node_uuid,
        episodes=list(episodes),
    )


def make_source_fixture(
    document_id: str,
    chunk_id: str,
    text: str,
    *,
    group_id: str = GRAPH_SCOPE,
    corpus_id: str = 'public-books',
    page: int = 7,
    parser_version: str = 'test-parser-v1',
    ingest_job_id: str = 'ingest-job-1',
    author: str = '',
    source_url: str = '',
    authorization_note: str = '',
    usage_note: str = '',
) -> tuple[SimpleNamespace, SimpleNamespace]:
    file_hash = hashlib.sha256(f'file:{document_id}'.encode()).hexdigest()
    chunk_hash = hashlib.sha256(text.encode()).hexdigest()
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        text=text,
        text_sha256=chunk_hash,
        page_start=page,
        page_end=page,
        source_locators=(
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=page,
                page_end=page,
            ),
        ),
        parser_version=parser_version,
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
        page_count=page,
        ingest_status='completed',
        author=author,
        source_url=source_url,
        authorization_note=authorization_note,
        usage_note=usage_note,
        chunks=[chunk],
    )
    episode = SimpleNamespace(
        uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk_id}')),
        group_id=group_id,
        episode_metadata={
            'document_id': document_id,
            'file_sha256': file_hash,
            'chunk_id': chunk_id,
            'page_start': page,
            'page_end': page,
            'parser_version': parser_version,
            'enrichment_model_ids': [],
            'business_ingestion_status': 'completed',
            'ingest_job_id': ingest_job_id,
        },
        content=text,
    )
    return document, episode


class MultiDocumentStore:
    graph_scope = GRAPH_SCOPE

    def __init__(self, documents: list[SimpleNamespace]):
        self.documents = {document.document_id: document for document in documents}

    def get(self, document_id: str) -> SimpleNamespace | None:
        return self.documents.get(document_id)


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest.fixture
def document_store():
    return FakeDocumentStore()


@pytest_asyncio.fixture
async def client(repository, document_store) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'public-books'},
        graph_scopes={'public-books-graph'},
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)
    app.dependency_overrides.pop(get_graphiti, None)


class FakeGraphiti:
    def __init__(self):
        self.search_args = None
        self.edge_fact = 'Alpha connects to Beta'
        self.edge_name = 'connected_to'
        self.source_node_uuid = 'entity-1'
        self.target_node_uuid = 'entity-2'
        self.parser_version = 'test-parser-v1'
        self.page_start = 7
        self.episode_batches: list[list[str]] = []
        self.episode_get_calls: list[str] = []
        self.entity_batches: list[list[str]] = []
        self.entity_get_calls: list[str] = []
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

    async def get_edge(self, edge_id, graph_scope):
        assert edge_id == 'edge-1'
        assert graph_scope == 'public-books-graph'
        return SimpleNamespace(
            uuid=edge_id,
            group_id=graph_scope,
            name=self.edge_name,
            fact=self.edge_fact,
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=[EPISODE_ID],
        )

    async def search(self, **kwargs):
        self.search_args = kwargs
        return SimpleNamespace(
            nodes=[
                SimpleNamespace(
                    uuid='entity-1',
                    group_id='public-books-graph',
                    name='Alpha',
                    summary='A node',
                    labels=[],
                )
            ],
            edges=[
                SimpleNamespace(
                    uuid='edge-1',
                    group_id='public-books-graph',
                    name=self.edge_name,
                    fact=self.edge_fact,
                    source_node_uuid=self.source_node_uuid,
                    target_node_uuid=self.target_node_uuid,
                    episodes=[EPISODE_ID],
                )
            ],
        )

    def _episode_for(self, episode_id, graph_scope):
        if episode_id == 'private-episode':
            return SimpleNamespace(
                uuid=episode_id,
                group_id=graph_scope,
                episode_metadata={
                    'document_id': 'private-document',
                    'page_start': 2,
                    'page_end': 2,
                },
                content='Restricted source excerpt',
            )
        if episode_id == EPISODE_ID:
            return SimpleNamespace(
                uuid=episode_id,
                group_id=graph_scope,
                episode_metadata={
                    'document_id': 'document-1',
                    'file_sha256': FILE_HASH,
                    'chunk_id': CHUNK_ID,
                    'page_start': self.page_start,
                    'page_end': self.page_start + 1,
                    'parser_version': self.parser_version,
                    'enrichment_model_ids': [],
                    'business_ingestion_status': 'completed',
                    'ingest_job_id': 'ingest-job-1',
                },
                content=CHUNK_TEXT,
            )
        return None

    async def get_episode(self, episode_id, graph_scope):
        assert graph_scope == 'public-books-graph'
        self.episode_get_calls.append(episode_id)
        episode = self._episode_for(episode_id, graph_scope)
        if episode is None:
            raise NodeNotFoundError(episode_id)
        return episode

    async def get_episodes(self, episode_ids, group_id, *, require_all=False):
        assert group_id == 'public-books-graph'
        self.episode_batches.append(list(episode_ids))
        episodes = []
        for episode_id in episode_ids:
            episode = self._episode_for(episode_id, group_id)
            if episode is not None and episode.group_id == group_id:
                episodes.append(episode)
            elif require_all:
                raise NodeNotFoundError(episode_id)
        return list(reversed(episodes))

    async def get_entity(self, entity_id, graph_scope):
        assert graph_scope == 'public-books-graph'
        self.entity_get_calls.append(entity_id)
        names = {'entity-2': 'Beta', 'entity-3': 'Gamma'}
        if entity_id not in names:
            raise NodeNotFoundError(entity_id)
        return SimpleNamespace(uuid=entity_id, group_id=graph_scope, name=names[entity_id])

    async def get_entities(self, entity_ids, group_id):
        assert group_id == 'public-books-graph'
        self.entity_batches.append(list(entity_ids))
        names = {'entity-2': 'Beta', 'entity-3': 'Gamma'}
        entities = [
            SimpleNamespace(uuid=entity_id, group_id=group_id, name=names[entity_id])
            for entity_id in entity_ids
            if entity_id in names
        ]
        return list(reversed(entities))


class FakeDocumentStore:
    graph_scope = 'public-books-graph'

    def __init__(self):
        self.corpus_id = 'public-books'
        self.parser_version = 'test-parser-v1'
        self.page_start = 7

    def get(self, document_id):
        if document_id == 'document-1':
            chunk = SimpleNamespace(
                chunk_id=CHUNK_ID,
                document_id=DOCUMENT_ID,
                corpus_id=self.corpus_id,
                group_id=self.graph_scope,
                text=CHUNK_TEXT,
                text_sha256=CHUNK_HASH,
                page_start=self.page_start,
                page_end=self.page_start + 1,
                source_locators=(
                    SourceLocator(
                        kind='pdf_page',
                        block_start=0,
                        block_end=1,
                        page_start=self.page_start,
                        page_end=self.page_start + 1,
                    ),
                ),
                parser_version=self.parser_version,
                enrichment_model_ids=(),
            )
            return SimpleNamespace(
                document_id=DOCUMENT_ID,
                group_id=self.graph_scope,
                corpus_id=self.corpus_id,
                title='Public fleet manual',
                file_name='fleet-manual.pdf',
                file_sha256=FILE_HASH,
                source_format='pdf',
                page_count=8,
                ingest_status='completed',
                chunks=[chunk],
            )
        if document_id == 'private-document':
            return SimpleNamespace(
                document_id=document_id,
                group_id=self.graph_scope,
                corpus_id='restricted-books',
                title='Restricted manual',
                file_name='restricted.pdf',
                file_sha256='b' * 64,
                ingest_status='completed',
                chunks=[],
            )
        return None


class BatchFakeGraphiti(FakeGraphiti):
    def __init__(
        self,
        *,
        nodes: list[SimpleNamespace],
        edges: list[SimpleNamespace],
        episodes: dict[str, SimpleNamespace],
        slice_edges: bool = True,
    ):
        super().__init__()
        self.result_nodes = nodes
        self.result_edges = edges
        self.episodes = episodes
        self.slice_edges = slice_edges
        self.search_limits: list[int] = []

    def _episode_for(self, episode_id, graph_scope):
        return self.episodes.get(episode_id)

    async def get_episodes(self, episode_ids, group_id, *, require_all=False):
        assert group_id == 'public-books-graph'
        self.episode_batches.append(list(episode_ids))
        episodes = []
        for episode_id in episode_ids:
            episode = self._episode_for(episode_id, group_id)
            if episode is not None and episode.group_id == group_id:
                episodes.append(episode)
            elif require_all:
                raise NodeNotFoundError(episode_id)
        return list(reversed(episodes))

    async def search(self, **kwargs):
        self.search_args = kwargs
        self.search_limits.append(kwargs['limit'])
        edges = list(self.result_edges)
        if self.slice_edges:
            edges = edges[: kwargs['limit']]
        return SimpleNamespace(nodes=list(self.result_nodes), edges=edges)


@pytest.mark.asyncio
async def test_graph_search_returns_relation_provenance(client):
    fake_graphiti = FakeGraphiti()
    app.dependency_overrides[get_graphiti] = lambda: fake_graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload['entities'][0]['name'] == 'Alpha'
    assert payload['entities'][0]['summary'] == ''
    assert payload['relations'][0]['fact'] == 'Alpha connects to Beta'
    assert payload['relations'][0]['evidence_sha256']
    assert payload['relations'][0]['fact_truncated'] is False
    assert payload['relations'][0]['source_name'] == 'Alpha'
    assert payload['relations'][0]['target_name'] == 'Beta'
    assert payload['relations'][0]['evidence'][0] == {
        'episode_id': EPISODE_ID,
        'document_id': 'document-1',
        'chunk_id': CHUNK_ID,
        'file_sha256': FILE_HASH,
        'chunk_sha256': CHUNK_HASH,
        'source_title': 'Public fleet manual',
        'page_start': 7,
        'page_end': 8,
        'source_locators': [
            {
                'kind': 'pdf_page',
                'block_start': 0,
                'block_end': 1,
                'char_start': None,
                'char_end': None,
                'page_start': 7,
                'page_end': 8,
                'section_path': [],
                'table_index': None,
                'row_index': None,
                'enrichment_model_ids': [],
            }
        ],
        'parser_version': 'test-parser-v1',
        'chunking_strategy_version': 'unversioned-legacy',
        'enrichment_model_ids': [],
        'ingest_job_id': 'ingest-job-1',
        'author': '',
        'source_url': '',
        'authorization_note': '',
        'usage_note': '',
        'excerpt': 'Verified source excerpt',
    }
    assert fake_graphiti.search_args is not None
    assert fake_graphiti.search_args['group_ids'] == ['public-books-graph']
    assert fake_graphiti.episode_get_calls == []


@pytest.mark.asyncio
async def test_graph_search_marks_long_relation_facts_as_truncated(client):
    fake_graphiti = FakeGraphiti()
    fake_graphiti.edge_fact = 'A' * 20_001
    app.dependency_overrides[get_graphiti] = lambda: fake_graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    relation = response.json()['relations'][0]
    assert len(relation['fact']) == 20_000
    assert relation['fact_truncated'] is True


@pytest.mark.asyncio
async def test_graph_relation_review_is_persisted_and_bound_to_source_snapshot(
    client, repository, document_store
):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-reviewer',
        roles={BusinessRole.REVIEWER},
        corpus_ids={'public-books'},
        graph_scopes={'public-books-graph'},
    )
    fake_graphiti = FakeGraphiti()
    fake_graphiti.edge_fact = 'Alpha connects to Beta ' + ('extended fact ' * 180)
    app.dependency_overrides[get_graphiti] = lambda: fake_graphiti
    initial_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )
    expected_fingerprint = initial_search.json()['relations'][0]['evidence_sha256']

    response = await client.put(
        '/api/v1/graph/relations/edge-1/review',
        params={'graph_scope': 'public-books-graph'},
        json={
            'status': 'partially_supported',
            'note': 'The citation omits the stated intent.',
            'expected_evidence_sha256': expected_fingerprint,
            'expected_correction_revision': 0,
        },
    )

    assert response.status_code == 200
    saved = response.json()
    assert saved['status'] == 'partially_supported'
    assert saved['reviewer'] == 'test-reviewer'
    assert saved['stale'] is False
    audit_count = repository._connection.execute(
        "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
    ).fetchone()[0]
    assert audit_count == 1

    search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert search.status_code == 200
    review = search.json()['relations'][0]['evidence_review']
    assert review['status'] == 'partially_supported'
    assert review['note'] == 'The citation omits the stated intent.'
    assert review['stale'] is False
    assert review['history'][0]['note'] == 'The citation omits the stated intent.'

    fake_graphiti.target_node_uuid = 'entity-3'
    retargeted = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )
    assert retargeted.status_code == 200
    assert retargeted.json()['relations'][0]['evidence_review']['stale'] is True
    stale_endpoint_review = await client.put(
        '/api/v1/graph/relations/edge-1/review',
        params={'graph_scope': 'public-books-graph'},
        json={
            'status': 'supported',
            'note': 'The old review cannot authorize a changed endpoint.',
            'expected_evidence_sha256': expected_fingerprint,
            'expected_correction_revision': 0,
        },
    )
    assert stale_endpoint_review.status_code == 409
    fake_graphiti.target_node_uuid = 'entity-2'

    document_store.page_start = 9
    fake_graphiti.page_start = 9
    document_store.parser_version = 'test-parser-v2'
    fake_graphiti.parser_version = 'test-parser-v2'
    stale = await client.put(
        '/api/v1/graph/relations/edge-1/review',
        params={'graph_scope': 'public-books-graph'},
        json={
            'status': 'supported',
            'note': 'This stale source cannot support a new review.',
            'expected_evidence_sha256': expected_fingerprint,
            'expected_correction_revision': 0,
        },
    )
    assert stale.status_code == 409

    moved = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )
    assert moved.status_code == 200
    assert moved.json()['relations'][0]['evidence_review']['stale'] is True
    moved_fingerprint = moved.json()['relations'][0]['evidence_sha256']

    second_review = await client.put(
        '/api/v1/graph/relations/edge-1/review',
        params={'graph_scope': 'public-books-graph'},
        json={
            'status': 'supported',
            'note': 'The updated source excerpt supports the relation.',
            'expected_evidence_sha256': moved_fingerprint,
            'expected_correction_revision': 0,
        },
    )
    assert second_review.status_code == 200
    assert [item['note'] for item in second_review.json()['history']] == [
        'The updated source excerpt supports the relation.',
        'The citation omits the stated intent.',
    ]
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
        ).fetchone()[0]
        == 2
    )

    fake_graphiti.edge_fact = 'Gamma connects to Beta'
    changed = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert changed.status_code == 200
    assert changed.json()['relations'][0]['evidence_review']['stale'] is True


@pytest.mark.asyncio
async def test_graph_relation_review_requires_note_when_evidence_is_not_full(client):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-reviewer',
        roles={BusinessRole.REVIEWER},
        corpus_ids={'public-books'},
        graph_scopes={'public-books-graph'},
    )
    app.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()

    response = await client.put(
        '/api/v1/graph/relations/edge-1/review',
        params={'graph_scope': 'public-books-graph'},
        json={
            'status': 'unsupported',
            'expected_evidence_sha256': '0' * 64,
            'expected_correction_revision': 0,
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_graph_search_omits_source_from_another_scope(client, document_store):
    document_store.graph_scope = 'different-graph'
    app.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['evidence_count'] == 0
    assert payload['unverified_source_count'] == 1


@pytest.mark.asyncio
async def test_graph_search_omits_relation_from_another_scope_with_accessible_episode(client):
    class ForeignScopeGraph(FakeGraphiti):
        async def search(self, **kwargs):
            result = await super().search(**kwargs)
            result.edges[0].group_id = 'restricted-graph'
            return result

    app.dependency_overrides[get_graphiti] = lambda: ForeignScopeGraph()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['evidence_count'] == 0


@pytest.mark.asyncio
async def test_graph_search_does_not_return_facts_from_unauthorized_corpus(client, document_store):
    document_store.corpus_id = 'restricted-books'
    app.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['unverified_source_count'] == 1


@pytest.mark.asyncio
async def test_graph_search_recovers_authorized_result_after_restricted_top_candidate(
    client,
):
    class RankedGraph(FakeGraphiti):
        async def search(self, **kwargs):
            self.search_args = kwargs
            return SimpleNamespace(
                nodes=[
                    SimpleNamespace(
                        uuid='entity-1',
                        group_id='public-books-graph',
                        name='Alpha',
                        summary='',
                        labels=[],
                    ),
                    SimpleNamespace(
                        uuid='entity-2',
                        group_id='public-books-graph',
                        name='Beta',
                        summary='',
                        labels=[],
                    ),
                    SimpleNamespace(
                        uuid='entity-3',
                        group_id='public-books-graph',
                        name='Restricted entity',
                        summary='',
                        labels=[],
                    ),
                ],
                edges=[
                    SimpleNamespace(
                        uuid='restricted-edge',
                        group_id='public-books-graph',
                        name='restricted_relation',
                        fact='Restricted corpus fact',
                        source_node_uuid='entity-3',
                        target_node_uuid='entity-2',
                        episodes=['private-episode'],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='public-books-graph',
                        name=self.edge_name,
                        fact='Alpha connects to Beta',
                        source_node_uuid='entity-1',
                        target_node_uuid='entity-2',
                        episodes=[EPISODE_ID],
                    ),
                ],
            )

    graphiti = RankedGraph()
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation', 'limit': 1},
    )

    assert response.status_code == 200
    payload = response.json()
    assert graphiti.search_args['limit'] == 4
    assert [relation['fact'] for relation in payload['relations']] == ['Alpha connects to Beta']
    assert [entity['name'] for entity in payload['entities']] == ['Alpha', 'Beta']
    assert payload['unverified_source_count'] == 1
    assert 'Restricted corpus fact' not in response.text


@pytest.mark.asyncio
async def test_graph_search_expands_saturated_candidates_until_authorized_result(client):
    class SaturatedGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, **kwargs):
            candidate_limit = kwargs['limit']
            self.search_limits.append(candidate_limit)
            restricted_edges = [
                SimpleNamespace(
                    uuid=f'restricted-edge-{index}',
                    group_id='public-books-graph',
                    name='restricted_relation',
                    fact=f'Restricted fact {index}',
                    source_node_uuid=f'restricted-entity-{index}',
                    target_node_uuid='entity-2',
                    episodes=[f'private-episode-{index}'],
                )
                for index in range(100)
            ]
            authorized_edge = SimpleNamespace(
                uuid='authorized-edge',
                group_id='public-books-graph',
                name=self.edge_name,
                fact='Alpha connects to Beta',
                source_node_uuid='entity-1',
                target_node_uuid='entity-2',
                episodes=[EPISODE_ID],
            )
            edges = (restricted_edges + [authorized_edge])[:candidate_limit]
            return SimpleNamespace(
                nodes=[
                    SimpleNamespace(
                        uuid='entity-1',
                        group_id='public-books-graph',
                        name='Alpha',
                        summary='',
                        labels=[],
                    ),
                    SimpleNamespace(
                        uuid='entity-2',
                        group_id='public-books-graph',
                        name='Beta',
                        summary='',
                        labels=[],
                    ),
                ],
                edges=edges,
            )

        def _episode_for(self, episode_id, graph_scope):
            if episode_id.startswith('private-episode-'):
                return SimpleNamespace(
                    uuid=episode_id,
                    group_id=graph_scope,
                    episode_metadata={
                        'document_id': 'private-document',
                        'page_start': 2,
                        'page_end': 2,
                    },
                    content='Restricted source excerpt',
                )
            return super()._episode_for(episode_id, graph_scope)

    graphiti = SaturatedGraph()
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation', 'limit': 1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == ['authorized-edge']
    assert graphiti.search_limits == [4, 8, 16, 32, 64, 128]
    assert payload['candidate_limit_reached'] is False
    assert 'Restricted fact' not in response.text


@pytest.mark.asyncio
async def test_graph_search_omits_relation_with_any_unauthorized_source(client):
    class MixedSourceGraph(FakeGraphiti):
        async def search(self, **kwargs):
            result = await super().search(**kwargs)
            result.edges[0].episodes.append('private-episode')
            return result

    app.dependency_overrides[get_graphiti] = lambda: MixedSourceGraph()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['unverified_source_count'] == 1


@pytest.mark.asyncio
async def test_graph_search_omits_relation_with_conflicting_ingestion_declarations(client):
    document, episode = make_source_fixture(
        'document-declared',
        'chunks:declared:0',
        'Verified source excerpt',
        author='Ada Lovelace',
        source_url='https://example.test/source',
        authorization_note='Approved for internal research',
        usage_note='Quote with attribution',
    )
    episode.episode_metadata.update(
        {
            'author': 'Ada Lovelace',
            'source_url': 'https://example.test/source',
            'authorization_note': 'Approved for internal research',
            'usage_note': 'A conflicting declaration.',
        }
    )
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    app.dependency_overrides[get_graphiti] = lambda: BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[graph_edge('edge-conflicting', [episode.uuid], fact='Conflicting relation fact')],
        episodes={episode.uuid: episode},
    )

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'conflicting relation'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['unverified_source_count'] == 1
    assert 'Conflicting relation fact' not in response.text
    assert 'A conflicting declaration.' not in response.text
    assert 'Verified source excerpt' not in response.text


@pytest.mark.asyncio
async def test_graph_search_batches_episode_lookups_preserves_order_and_caches_repeated_sources(
    client,
):
    documents = [
        make_source_fixture(
            'document-a',
            'chunks:a:0',
            'Alpha source A',
            author='Ada Lovelace',
            source_url='https://example.test/source-a',
            authorization_note='Approved for internal research',
            usage_note='Quote with attribution',
        ),
        make_source_fixture('document-b', 'chunks:b:0', 'Beta source B'),
        make_source_fixture('document-c', 'chunks:c:0', 'Gamma source C'),
    ]
    document_records = [document for document, _ in documents]
    episode_a = documents[0][1]
    episode_b = documents[1][1]
    episode_c = documents[2][1]
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore(document_records)
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[
            graph_edge(
                'edge-a',
                [episode_a.uuid, episode_b.uuid],
                fact='First ranked fact',
            ),
            graph_edge('edge-b', [episode_b.uuid], fact='Second ranked fact'),
            graph_edge('edge-c', [episode_c.uuid], fact='Third ranked fact'),
        ],
        episodes={
            episode_a.uuid: episode_a,
            episode_b.uuid: episode_b,
            episode_c.uuid: episode_c,
        },
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'ranked query'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == [
        'edge-a',
        'edge-b',
        'edge-c',
    ]
    assert [relation['fact'] for relation in payload['relations']] == [
        'First ranked fact',
        'Second ranked fact',
        'Third ranked fact',
    ]
    assert [item['episode_id'] for item in payload['relations'][0]['evidence']] == [
        episode_a.uuid,
        episode_b.uuid,
    ]
    assert [item['episode_id'] for item in payload['relations'][1]['evidence']] == [episode_b.uuid]
    assert [item['episode_id'] for item in payload['relations'][2]['evidence']] == [episode_c.uuid]
    source_a = payload['relations'][0]['evidence'][0]
    assert source_a['document_id'] == 'document-a'
    assert source_a['chunk_id'] == 'chunks:a:0'
    assert source_a['source_title'] == 'Title document-a'
    assert source_a['file_sha256'] == documents[0][0].file_sha256
    assert source_a['chunk_sha256'] == documents[0][0].chunks[0].text_sha256
    assert source_a['parser_version'] == 'test-parser-v1'
    assert source_a['page_start'] == 7
    assert source_a['page_end'] == 7
    assert source_a['source_locators'][0]['kind'] == 'pdf_page'
    assert source_a['author'] == 'Ada Lovelace'
    assert source_a['source_url'] == 'https://example.test/source-a'
    assert source_a['authorization_note'] == 'Approved for internal research'
    assert source_a['usage_note'] == 'Quote with attribution'
    assert payload['relations'][1]['evidence'][0]['document_id'] == 'document-b'
    assert payload['evidence_count'] == 4
    assert graphiti.episode_batches == [[episode_a.uuid, episode_b.uuid, episode_c.uuid]]
    assert graphiti.episode_get_calls == []


@pytest.mark.asyncio
async def test_graph_search_batches_authorized_endpoint_names_without_leaking_lookups(client):
    document, episode = make_source_fixture(
        'document-authorized', 'chunks:authorized:0', 'Authorized source'
    )
    private_episode = SimpleNamespace(
        uuid='private-episode',
        group_id='public-books-graph',
        episode_metadata={'document_id': 'private-document', 'page_start': 2, 'page_end': 2},
        content='Restricted source excerpt',
    )
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha')],
        edges=[
            graph_edge(
                'edge-first',
                [episode.uuid],
                fact='First authorized fact',
                source_node_uuid='entity-1',
                target_node_uuid='entity-2',
            ),
            graph_edge(
                'edge-hidden',
                ['private-episode'],
                fact='Restricted fact',
                source_node_uuid='hidden-source',
                target_node_uuid='hidden-target',
            ),
            graph_edge(
                'edge-second',
                [episode.uuid],
                fact='Second authorized fact',
                source_node_uuid='entity-3',
                target_node_uuid='entity-4',
            ),
        ],
        episodes={episode.uuid: episode, 'private-episode': private_episode},
    )
    names = {
        'entity-2': 'Beta',
        'entity-3': 'Gamma',
        'entity-4': 'Delta',
        'hidden-source': 'Hidden Source',
        'hidden-target': 'Hidden Target',
    }

    async def get_entities(entity_ids, group_id):
        assert group_id == 'public-books-graph'
        graphiti.entity_batches.append(list(entity_ids))
        entities = [
            SimpleNamespace(
                uuid=entity_id,
                group_id=group_id,
                name=names[entity_id],
                summary=f'Private summary {entity_id}',
            )
            for entity_id in entity_ids
            if entity_id in names
        ]
        entities.append(
            SimpleNamespace(
                uuid='entity-unrequested',
                group_id=group_id,
                name='Unrequested Entity',
                summary='Unrequested summary',
            )
        )
        entities.reverse()
        return entities

    graphiti.nodes.entity.get_by_uuids = get_entities
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'endpoint batch'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == [
        'edge-first',
        'edge-second',
    ]
    assert [relation['source_name'] for relation in payload['relations']] == ['Alpha', 'Gamma']
    assert [relation['target_name'] for relation in payload['relations']] == ['Beta', 'Delta']
    assert [entity['name'] for entity in payload['entities']] == ['Alpha']
    assert payload['entities'][0]['summary'] == ''
    assert payload['unverified_source_count'] == 1
    assert graphiti.entity_batches == [['entity-2', 'entity-3', 'entity-4']]
    assert graphiti.entity_get_calls == []
    for hidden in (
        'hidden-source',
        'hidden-target',
        'Hidden Source',
        'Hidden Target',
        'entity-unrequested',
        'Unrequested Entity',
        'Private summary',
        'Unrequested summary',
        'Restricted fact',
    ):
        assert hidden not in response.text


@pytest.mark.asyncio
async def test_graph_search_batch_lookup_excludes_cross_scope_sources(client):
    document, episode = make_source_fixture('document-a', 'chunks:a:0', 'Alpha source A')
    foreign_document, foreign_episode = make_source_fixture(
        'document-foreign',
        'chunks:foreign:0',
        'Foreign source',
        group_id='restricted-graph',
        corpus_id='restricted-books',
    )
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore(
        [document, foreign_document]
    )

    class CrossScopeBatchGraphiti(BatchFakeGraphiti):
        async def get_episodes(self, episode_ids, group_id, *, require_all=False):
            assert group_id == 'public-books-graph'
            self.episode_batches.append(list(episode_ids))
            episodes = [
                episode
                for episode_id in episode_ids
                if (episode := self._episode_for(episode_id, group_id)) is not None
            ]
            return list(reversed(episodes))

    graphiti = CrossScopeBatchGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[
            graph_edge(
                'edge-foreign-scope',
                [foreign_episode.uuid],
                fact='Foreign scope fact',
            ),
            graph_edge(
                'edge-valid',
                [episode.uuid],
                fact='Alpha connects to Beta',
            ),
        ],
        episodes={
            foreign_episode.uuid: foreign_episode,
            episode.uuid: episode,
        },
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'scope query'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == ['edge-valid']
    assert payload['unverified_source_count'] == 1
    assert graphiti.episode_batches == [[foreign_episode.uuid, episode.uuid]]
    assert 'Foreign scope fact' not in response.text
    assert 'restricted-books' not in response.text


@pytest.mark.asyncio
async def test_graph_search_caches_episode_batches_across_candidate_expansion(client):
    document, valid_episode = make_source_fixture(
        'document-authorized', 'chunks:authorized:0', 'Authorized source'
    )
    private_episode = SimpleNamespace(
        uuid='private-episode',
        group_id='public-books-graph',
        episode_metadata={'document_id': 'private-document', 'page_start': 2, 'page_end': 2},
        content='Restricted source excerpt',
    )
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[
            graph_edge(f'restricted-{index}', ['private-episode'], fact=f'Restricted fact {index}')
            for index in range(4)
        ]
        + [
            graph_edge(
                'authorized-edge',
                [valid_episode.uuid],
                fact='Alpha connects to Beta',
                source_node_uuid='entity-1',
                target_node_uuid='entity-2',
            )
        ],
        episodes={'private-episode': private_episode, valid_episode.uuid: valid_episode},
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'expand query', 'limit': 1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == ['authorized-edge']
    assert payload['unverified_source_count'] == 1
    assert graphiti.search_limits == [4, 8]
    assert graphiti.episode_batches == [['private-episode'], [valid_episode.uuid]]
    assert graphiti.episode_get_calls == []
    assert 'private-episode' not in response.text
    assert 'private-document' not in response.text
    assert 'Restricted fact' not in response.text
    assert 'Restricted source excerpt' not in response.text


@pytest.mark.asyncio
async def test_graph_search_counts_unique_cached_unverified_sources_in_final_window(client):
    document, valid_episode = make_source_fixture(
        'document-authorized', 'chunks:authorized:0', 'Authorized source'
    )
    private_episode_a = SimpleNamespace(
        uuid='private-episode-a',
        group_id='public-books-graph',
        episode_metadata={'document_id': 'private-document-a', 'page_start': 2, 'page_end': 2},
        content='Restricted source excerpt A',
    )
    private_episode_b = SimpleNamespace(
        uuid='private-episode-b',
        group_id='public-books-graph',
        episode_metadata={'document_id': 'private-document-b', 'page_start': 3, 'page_end': 3},
        content='Restricted source excerpt B',
    )
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[
            graph_edge(
                'restricted-a-1',
                ['private-episode-a', 'private-episode-a'],
                fact='Restricted fact A1',
            ),
            graph_edge(
                'restricted-b',
                ['private-episode-b'],
                fact='Restricted fact B',
            ),
            graph_edge(
                'restricted-missing',
                ['missing-episode'],
                fact='Restricted missing fact',
            ),
            graph_edge(
                'restricted-a-2',
                ['private-episode-a'],
                fact='Restricted fact A2',
            ),
            graph_edge(
                'authorized-edge',
                [valid_episode.uuid],
                fact='Alpha connects to Beta',
            ),
        ],
        episodes={
            'private-episode-a': private_episode_a,
            'private-episode-b': private_episode_b,
            valid_episode.uuid: valid_episode,
        },
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'unique misses query', 'limit': 1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == ['authorized-edge']
    assert payload['unverified_source_count'] == 3
    assert graphiti.search_limits == [4, 8]
    assert graphiti.episode_batches == [
        ['private-episode-a'],
        ['private-episode-b', 'missing-episode'],
        [valid_episode.uuid],
    ]
    assert graphiti.episode_get_calls == []
    for unauthorized in (
        'private-episode-a',
        'private-episode-b',
        'private-document-a',
        'private-document-b',
        'missing-episode',
        'Restricted fact',
        'Restricted source excerpt',
        'Restricted missing fact',
    ):
        assert unauthorized not in response.text


@pytest.mark.asyncio
async def test_graph_search_omits_relation_with_missing_episode_reference(client):
    class MissingReferenceGraph(FakeGraphiti):
        async def search(self, **kwargs):
            self.search_args = kwargs
            return SimpleNamespace(
                nodes=[graph_node('entity-1', 'Alpha')],
                edges=[
                    graph_edge(
                        'edge-missing-one',
                        [EPISODE_ID, 'missing-episode'],
                        fact='Source list is incomplete',
                    ),
                    graph_edge(
                        'edge-missing-only',
                        ['missing-episode'],
                        fact='Missing source only',
                    ),
                ],
            )

    graphiti = MissingReferenceGraph()
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'missing reference'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'] == []
    assert payload['entities'] == []
    assert payload['evidence_count'] == 0
    assert payload['unverified_source_count'] == 1
    assert graphiti.episode_batches == [[EPISODE_ID, 'missing-episode']]
    assert graphiti.episode_get_calls == []


@pytest.mark.asyncio
async def test_graph_search_does_not_prefetch_episode_batches_beyond_needed(client):
    document, episode = make_source_fixture('document-one', 'chunks:one:0', 'One valid source')
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    edges = [graph_edge('edge-0', [episode.uuid], fact='First authorized fact')]
    edges.extend(graph_edge(f'edge-{index}', [f'missing-{index}']) for index in range(1, 1000))
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=edges,
        episodes={episode.uuid: episode},
        slice_edges=False,
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'lazy query', 'limit': 1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == ['edge-0']
    assert graphiti.episode_batches == [[episode.uuid]]
    assert [episode_id for batch in graphiti.episode_batches for episode_id in batch] == [
        episode.uuid
    ]
    assert graphiti.episode_get_calls == []


@pytest.mark.asyncio
async def test_graph_search_bounds_episode_batch_size_for_large_source_lists(client):
    missing_ids = [f'missing-{index}' for index in range(130)]
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([])
    graphiti = BatchFakeGraphiti(
        nodes=[graph_node('entity-1', 'Alpha'), graph_node('entity-2', 'Beta')],
        edges=[graph_edge('edge-large', missing_ids, fact='Large missing source list')],
        episodes={},
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'large source list'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'] == []
    assert payload['unverified_source_count'] == 130
    assert [len(batch) for batch in graphiti.episode_batches] == [64, 64, 2]
    assert sum(len(batch) for batch in graphiti.episode_batches) == 130
    assert graphiti.episode_get_calls == []


@pytest.mark.asyncio
async def test_graph_search_scopes_visible_entities_and_endpoint_names(client):
    class ScopedNamesGraph(FakeGraphiti):
        async def search(self, **kwargs):
            self.search_args = kwargs
            return SimpleNamespace(
                nodes=[
                    graph_node('entity-1', 'Alpha'),
                    graph_node('entity-2', 'Foreign Beta', group_id='restricted-graph'),
                    graph_node('foreign-only', 'Secret Foreign', group_id='restricted-graph'),
                ],
                edges=[graph_edge('edge-1', [EPISODE_ID])],
            )

    app.dependency_overrides[get_graphiti] = lambda: ScopedNamesGraph()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'scoped names'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'][0]['source_name'] == 'Alpha'
    assert payload['relations'][0]['target_name'] == 'Beta'
    assert [entity['name'] for entity in payload['entities']] == ['Alpha']
    assert 'Foreign Beta' not in response.text
    assert 'Secret Foreign' not in response.text


@pytest.mark.asyncio
async def test_graph_search_ignores_cross_scope_endpoint_lookup(client):
    class ForeignEndpointGraph(FakeGraphiti):
        async def search(self, **kwargs):
            self.search_args = kwargs
            return SimpleNamespace(
                nodes=[
                    graph_node('entity-1', 'Alpha'),
                    graph_node('foreign-only', 'Secret Foreign', group_id='restricted-graph'),
                ],
                edges=[graph_edge('edge-1', [EPISODE_ID])],
            )

        async def get_entities(self, entity_ids, group_id):
            assert group_id == 'public-books-graph'
            self.entity_batches.append(list(entity_ids))
            return [
                SimpleNamespace(
                    uuid=entity_id,
                    group_id='restricted-graph',
                    name='Foreign Endpoint',
                )
                for entity_id in entity_ids
            ]

    app.dependency_overrides[get_graphiti] = lambda: ForeignEndpointGraph()

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'public-books-graph', 'query': 'foreign endpoint'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'][0]['source_name'] == 'Alpha'
    assert payload['relations'][0]['target_name'] is None
    assert [entity['name'] for entity in payload['entities']] == ['Alpha']
    assert 'Secret Foreign' not in response.text
    assert 'Foreign Endpoint' not in response.text


@pytest.mark.asyncio
async def test_graph_search_passes_reference_provenance_fields_without_changing_review_hash(
    client, monkeypatch
):
    app.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()
    params = {'graph_scope': 'public-books-graph', 'query': 'Alpha relation'}
    baseline_response = await client.get('/api/v1/graph/search', params=params)
    assert baseline_response.status_code == 200, baseline_response.text
    baseline = baseline_response.json()['relations'][0]
    assert baseline['evidence'][0]['author'] == ''
    assert baseline['evidence'][0]['source_url'] == ''
    assert baseline['evidence'][0]['authorization_note'] == ''
    assert baseline['evidence'][0]['usage_note'] == ''

    original_verified_episode_reference = graph_router_module.verified_episode_reference

    def verified_episode_reference_with_provenance(episode, **kwargs):
        reference = original_verified_episode_reference(episode, **kwargs)
        if reference is None:
            return None
        return SimpleNamespace(
            document_id=reference.document_id,
            chunk_id=reference.chunk_id,
            file_sha256=reference.file_sha256,
            chunk_sha256=reference.chunk_sha256,
            source_title=reference.source_title,
            page_start=reference.page_start,
            page_end=reference.page_end,
            source_locators=reference.source_locators,
            parser_version=reference.parser_version,
            chunking_strategy_version=reference.chunking_strategy_version,
            enrichment_model_ids=reference.enrichment_model_ids,
            excerpt=reference.excerpt,
            author='Ada Lovelace',
            source_url='https://example.test/source',
            authorization_note='Approved for internal research',
            usage_note='Quote with attribution',
        )

    monkeypatch.setattr(
        graph_router_module,
        'verified_episode_reference',
        verified_episode_reference_with_provenance,
    )
    enriched_response = await client.get('/api/v1/graph/search', params=params)

    assert enriched_response.status_code == 200, enriched_response.text
    enriched = enriched_response.json()['relations'][0]
    assert enriched['evidence_sha256'] == baseline['evidence_sha256']
    evidence = enriched['evidence'][0]
    assert evidence['author'] == 'Ada Lovelace'
    assert evidence['source_url'] == 'https://example.test/source'
    assert evidence['authorization_note'] == 'Approved for internal research'
    assert evidence['usage_note'] == 'Quote with attribution'


@pytest.mark.asyncio
async def test_graph_search_rejects_unassigned_scope(client):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='limited-reader',
        roles={BusinessRole.READ_ONLY},
        graph_scopes={'allowed-graph'},
    )

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': 'other-graph', 'query': 'Alpha relation'},
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_graph_extraction_profile_versions_are_scope_authorized(
    client, monkeypatch, tmp_path
):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    monkeypatch.setitem(app.dependency_overrides, get_document_store, lambda: store)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_business_principal,
        lambda: BusinessPrincipal(
            subject='profile-admin',
            roles={BusinessRole.DATA_ADMIN},
            graph_scopes={'public-books-graph'},
        ),
    )
    profile = {
        'schema_version': 1,
        'entities': [{'name': 'Person', 'description': 'A named person.'}],
        'edges': [{'name': 'KNOWS', 'description': 'A direct acquaintance relation.'}],
        'edge_type_map': [
            {'source_type': 'Person', 'target_type': 'Person', 'edge_types': ['KNOWS']}
        ],
        'custom_extraction_instructions': 'Extract explicitly stated relationships.',
    }

    created = await client.post(
        '/api/v1/graph/extraction-profile',
        json={'graph_scope': 'public-books-graph', 'profile': profile},
    )
    loaded = await client.get(
        '/api/v1/graph/extraction-profile', params={'graph_scope': 'public-books-graph'}
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_business_principal,
        lambda: BusinessPrincipal(
            subject='profile-reader',
            roles={BusinessRole.READ_ONLY},
            graph_scopes={'another-graph'},
        ),
    )
    forbidden = await client.get(
        '/api/v1/graph/extraction-profile', params={'graph_scope': 'other-graph'}
    )

    assert created.status_code == 200
    assert created.json()['version'] == 1
    assert created.json()['sha256']
    assert created.json()['profile']['entities'][0]['name'] == 'Person'
    assert created.json()['profile']['entities'][0]['properties'] == []
    assert created.json()['profile']['edges'][0]['name'] == 'KNOWS'
    assert created.json()['profile']['edges'][0]['properties'] == []
    assert loaded.status_code == 200
    assert loaded.json()['profile'] == created.json()['profile']
    assert loaded.json()['history'][0]['version'] == 1
    assert forbidden.status_code == 403
    store.close()


@pytest.mark.asyncio
async def test_graph_extraction_profile_creation_requires_admin(client):
    response = await client.post(
        '/api/v1/graph/extraction-profile',
        json={
            'graph_scope': 'public-books-graph',
            'profile': {'custom_extraction_instructions': 'Extract named relations.'},
        },
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_graph_search_normalizes_legacy_multi_source_episode_provenance(client):
    documents = [
        make_source_fixture('document-a', 'chunks:a:0', 'Alpha source', page=7),
        make_source_fixture('document-b', 'chunks:b:0', 'Beta source', page=2),
    ]
    document_a, episode_a = documents[0]
    document_b, episode_b = documents[1]
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore(
        [document_a, document_b]
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='admin-reader',
        roles={BusinessRole.DATA_ADMIN},
        graph_scopes={GRAPH_SCOPE},
    )

    def legacy_edge(episodes):
        return SimpleNamespace(
            uuid='edge-multi',
            group_id=GRAPH_SCOPE,
            name='connected_to',
            fact='Shared multi-source fact',
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            episodes=episodes,
        )

    graphiti = BatchFakeGraphiti(
        nodes=[
            graph_node('entity-1', 'Alpha'),
            graph_node('entity-2', 'Beta'),
        ],
        edges=[legacy_edge(f'{episode_b.uuid}, {episode_a.uuid}, {episode_b.uuid}')],
        episodes={episode_a.uuid: episode_a, episode_b.uuid: episode_b},
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'shared fact'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    relation = payload['relations'][0]
    assert [item['episode_id'] for item in relation['evidence']] == [
        episode_b.uuid,
        episode_a.uuid,
    ]
    assert payload['evidence_count'] == 2
    provenance = relation['provenance']
    assert provenance['version'] == 1
    assert provenance['source_count'] == 2
    assert [source['episode_id'] for source in provenance['sources']] == [
        episode_a.uuid,
        episode_b.uuid,
    ]
    assert [source['document_id'] for source in provenance['sources']] == [
        'document-a',
        'document-b',
    ]
    assert [source['chunk_id'] for source in provenance['sources']] == [
        'chunks:a:0',
        'chunks:b:0',
    ]
    assert [(source['page_start'], source['page_end']) for source in provenance['sources']] == [
        (7, 7),
        (2, 2),
    ]
    assert relation['evidence_sha256']

    first_hash = relation['evidence_sha256']
    first_provenance = provenance
    canonical_graphiti = BatchFakeGraphiti(
        nodes=[
            graph_node('entity-1', 'Alpha'),
            graph_node('entity-2', 'Beta'),
        ],
        edges=[legacy_edge([episode_a.uuid, episode_b.uuid])],
        episodes={episode_a.uuid: episode_a, episode_b.uuid: episode_b},
    )
    app.dependency_overrides[get_graphiti] = lambda: canonical_graphiti
    canonical_response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'shared fact'},
    )

    assert canonical_response.status_code == 200, canonical_response.text
    canonical_relation = canonical_response.json()['relations'][0]
    assert canonical_relation['evidence_sha256'] == first_hash
    assert canonical_relation['provenance'] == first_provenance


@pytest.mark.asyncio
async def test_graph_search_reads_single_legacy_episode_string(client):
    document, episode = make_source_fixture('document-a', 'chunks:a:0', 'Alpha source', page=7)
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore([document])
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='admin-reader',
        roles={BusinessRole.DATA_ADMIN},
        graph_scopes={GRAPH_SCOPE},
    )
    graphiti = BatchFakeGraphiti(
        nodes=[
            graph_node('entity-1', 'Alpha'),
            graph_node('entity-2', 'Beta'),
        ],
        edges=[
            SimpleNamespace(
                uuid='edge-single',
                group_id=GRAPH_SCOPE,
                name='connected_to',
                fact='Single legacy source fact',
                source_node_uuid='entity-1',
                target_node_uuid='entity-2',
                episodes=episode.uuid,
            )
        ],
        episodes={episode.uuid: episode},
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'legacy fact'},
    )

    assert response.status_code == 200, response.text
    relation = response.json()['relations'][0]
    assert [item['episode_id'] for item in relation['evidence']] == [episode.uuid]
    assert relation['provenance']['source_count'] == 1
    assert relation['provenance']['sources'][0]['episode_id'] == episode.uuid


@pytest.mark.asyncio
async def test_graph_search_hides_multi_source_relation_when_any_source_is_unauthorized(client):
    documents = [
        make_source_fixture(
            'document-a', 'chunks:a:0', 'Alpha source', page=7, corpus_id='public-books'
        ),
        make_source_fixture(
            'document-b', 'chunks:b:0', 'Beta source', page=2, corpus_id='restricted-books'
        ),
    ]
    document_a, episode_a = documents[0]
    document_b, episode_b = documents[1]
    app.dependency_overrides[get_document_store] = lambda: MultiDocumentStore(
        [document_a, document_b]
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='restricted-reader',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'public-books'},
        graph_scopes={GRAPH_SCOPE},
    )
    graphiti = BatchFakeGraphiti(
        nodes=[
            graph_node('entity-1', 'Alpha'),
            graph_node('entity-2', 'Beta'),
        ],
        edges=[graph_edge('edge-multi', [episode_a.uuid, episode_b.uuid])],
        episodes={episode_a.uuid: episode_a, episode_b.uuid: episode_b},
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'shared fact'},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['relations'] == []
    assert payload['unverified_source_count'] == 1
    for inaccessible in (
        document_b.document_id,
        document_b.title,
        'chunks:b:0',
        episode_b.uuid,
    ):
        assert inaccessible not in response.text
