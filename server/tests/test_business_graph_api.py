import hashlib
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.documents import SourceLocator
from httpx import ASGITransport, AsyncClient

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
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(get_by_uuid=self.get_episode),
            entity=SimpleNamespace(get_by_uuid=self.get_entity),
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
            nodes=[SimpleNamespace(uuid='entity-1', name='Alpha', summary='A node', labels=[])],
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
                'page_start': self.page_start,
                'page_end': self.page_start + 1,
                'parser_version': self.parser_version,
                'enrichment_model_ids': [],
                'business_ingestion_status': 'completed',
                'ingest_job_id': 'ingest-job-1',
            },
            content=CHUNK_TEXT,
        )

    async def get_entity(self, entity_id, graph_scope):
        assert graph_scope == 'public-books-graph'
        names = {'entity-2': 'Beta', 'entity-3': 'Gamma'}
        return SimpleNamespace(name=names[entity_id])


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
        'excerpt': 'Verified source excerpt',
    }
    assert fake_graphiti.search_args is not None
    assert fake_graphiti.search_args['group_ids'] == ['public-books-graph']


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
        json={'status': 'unsupported', 'expected_evidence_sha256': '0' * 64},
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
                    SimpleNamespace(uuid='entity-1', name='Alpha', summary='', labels=[]),
                    SimpleNamespace(uuid='entity-2', name='Beta', summary='', labels=[]),
                    SimpleNamespace(
                        uuid='entity-3', name='Restricted entity', summary='', labels=[]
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
                    SimpleNamespace(uuid='entity-1', name='Alpha', summary='', labels=[]),
                    SimpleNamespace(uuid='entity-2', name='Beta', summary='', labels=[]),
                ],
                edges=edges,
            )

        async def get_episode(self, episode_id, graph_scope):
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
            return await super().get_episode(episode_id, graph_scope)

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
