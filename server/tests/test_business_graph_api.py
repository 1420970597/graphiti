import hashlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from business_core.documents import SourceLocator

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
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
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(get_by_uuid=self.get_episode),
            entity=SimpleNamespace(get_by_uuid=self.get_entity),
        )

    async def search(self, **kwargs):
        self.search_args = kwargs
        return SimpleNamespace(
            nodes=[SimpleNamespace(uuid='entity-1', name='Alpha', summary='A node', labels=[])],
            edges=[
                SimpleNamespace(
                    uuid='edge-1',
                    name='connected_to',
                    fact='Alpha connects to Beta',
                    source_node_uuid='entity-1',
                    target_node_uuid='entity-2',
                    episodes=[EPISODE_ID],
                )
            ],
        )

    async def get_episode(self, episode_id, graph_scope):
        assert graph_scope == 'public-books-graph'
        if episode_id == 'private-episode':
            return SimpleNamespace(
                uuid=episode_id,
                episode_metadata={
                    'document_id': 'private-document',
                    'page_start': 2,
                    'page_end': 2,
                },
                content='Restricted source excerpt',
            )
        assert episode_id == EPISODE_ID
        return SimpleNamespace(
            uuid=episode_id,
            group_id='public-books-graph',
            episode_metadata={
                'document_id': 'document-1',
                'file_sha256': FILE_HASH,
                'chunk_id': CHUNK_ID,
                'page_start': 7,
                'page_end': 8,
                'parser_version': 'test-parser-v1',
                'enrichment_model_ids': [],
                'business_ingestion_status': 'completed',
                'ingest_job_id': 'ingest-job-1',
            },
            content=CHUNK_TEXT,
        )

    async def get_entity(self, entity_id, graph_scope):
        assert entity_id == 'entity-2'
        assert graph_scope == 'public-books-graph'
        return SimpleNamespace(name='Beta')


class FakeDocumentStore:
    graph_scope = 'public-books-graph'

    def __init__(self):
        self.corpus_id = 'public-books'

    def get(self, document_id):
        if document_id == 'document-1':
            chunk = SimpleNamespace(
                chunk_id=CHUNK_ID,
                document_id=DOCUMENT_ID,
                corpus_id=self.corpus_id,
                group_id=self.graph_scope,
                text=CHUNK_TEXT,
                text_sha256=CHUNK_HASH,
                page_start=7,
                page_end=8,
                source_locators=(
                    SourceLocator(
                        kind='pdf_page',
                        block_start=0,
                        block_end=1,
                        page_start=7,
                        page_end=8,
                    ),
                ),
                parser_version='test-parser-v1',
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
        'enrichment_model_ids': [],
        'ingest_job_id': 'ingest-job-1',
        'excerpt': 'Verified source excerpt',
    }
    assert fake_graphiti.search_args is not None
    assert fake_graphiti.search_args['group_ids'] == ['public-books-graph']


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
