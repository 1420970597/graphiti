from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.documents import SourceLocator
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from httpx import ASGITransport, AsyncClient

import graph_service.business.graph_router as graph_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_corrections import get_correction_history
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti

GRAPH_SCOPE = 'public-books-graph'
OTHER_SCOPE = 'restricted-graph'
CORPUS_ID = 'public-books'
DEFAULT_PARSER = 'test-parser-v1'


def make_source_fixture(
    document_id: str,
    chunk_id: str,
    text: str,
    *,
    group_id: str = GRAPH_SCOPE,
    corpus_id: str = CORPUS_ID,
    page: int = 7,
    parser_version: str = DEFAULT_PARSER,
    ingest_job_id: str = 'ingest-job-1',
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
        page_count=max(page, 8),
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


def make_two_chunk_fixture(
    document_id: str = 'document-two',
    *,
    group_id: str = GRAPH_SCOPE,
) -> tuple[SimpleNamespace, list[SimpleNamespace]]:
    file_hash = hashlib.sha256(f'file:{document_id}'.encode()).hexdigest()
    chunks: list[SimpleNamespace] = []
    episodes: list[SimpleNamespace] = []
    for index, (text, page) in enumerate(
        (('First verified chunk text', 3), ('Second verified chunk text', 4))
    ):
        chunk_id = f'{CORPUS_ID}:{document_id}:{index}'
        chunk_hash = hashlib.sha256(text.encode()).hexdigest()
        chunks.append(
            SimpleNamespace(
                chunk_id=chunk_id,
                document_id=document_id,
                corpus_id=CORPUS_ID,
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
                parser_version=DEFAULT_PARSER,
                enrichment_model_ids=(),
            )
        )
        episodes.append(
            SimpleNamespace(
                uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk_id}')),
                group_id=group_id,
                episode_metadata={
                    'document_id': document_id,
                    'file_sha256': file_hash,
                    'chunk_id': chunk_id,
                    'page_start': page,
                    'page_end': page,
                    'parser_version': DEFAULT_PARSER,
                    'enrichment_model_ids': [],
                    'business_ingestion_status': 'completed',
                    'ingest_job_id': 'ingest-job-1',
                },
                content=text,
            )
        )
    document = SimpleNamespace(
        document_id=document_id,
        group_id=group_id,
        corpus_id=CORPUS_ID,
        title=f'Title {document_id}',
        file_name=f'{document_id}.pdf',
        file_sha256=file_hash,
        source_format='pdf',
        page_count=8,
        ingest_status='completed',
        chunks=chunks,
    )
    return document, episodes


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


def make_entity(
    uuid: str,
    name: str,
    *,
    group_id: str = GRAPH_SCOPE,
    summary: str = 'Entity summary',
    labels: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=uuid,
        group_id=group_id,
        name=name,
        summary=summary,
        labels=list(labels or ['Entity']),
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
        edges: list[SimpleNamespace] | None = None,
        episodes: list[SimpleNamespace] | None = None,
        entities: list[SimpleNamespace] | None = None,
        search_edges: list[SimpleNamespace] | None = None,
        search_nodes: list[SimpleNamespace] | None = None,
    ):
        edge_list = list(edges or [])
        episode_list = list(episodes or [])
        entity_list = list(entities or [])
        self.edge_records = {edge.uuid: edge for edge in edge_list}
        self.episode_records = {episode.uuid: episode for episode in episode_list}
        self.entity_records = {entity.uuid: entity for entity in entity_list}
        self.search_edges = list(edge_list if search_edges is None else search_edges)
        self.search_nodes = list(entity_list if search_nodes is None else search_nodes)
        self.episode_batches: list[list[str]] = []
        self.entity_batches: list[list[str]] = []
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
        self.episode_batches.append(list(episode_ids))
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
        self.entity_batches.append(list(entity_ids))
        return [
            entity
            for entity_id in entity_ids
            if (entity := self.entity_records.get(entity_id)) is not None
            and entity.group_id == group_id
        ]

    async def search(self, **kwargs: Any) -> SimpleNamespace:
        self.search_calls.append(kwargs)
        return SimpleNamespace(nodes=list(self.search_nodes), edges=list(self.search_edges))


def relation_hash(
    graphiti: FakeGraphiti,
    store: FakeDocumentStore,
    edge: SimpleNamespace,
    *,
    source_node_uuid: str | None = None,
    target_node_uuid: str | None = None,
    fact: str | None = None,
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
        edge.fact if fact is None else fact,
        references,
        graph_scope=edge.group_id,
        edge_uuid=edge.uuid,
        edge_name=edge.name,
        source_node_uuid=(edge.source_node_uuid if source_node_uuid is None else source_node_uuid),
        target_node_uuid=(edge.target_node_uuid if target_node_uuid is None else target_node_uuid),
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
    entities: list[SimpleNamespace] | None = None,
    search_nodes: list[SimpleNamespace] | None = None,
    graphiti: FakeGraphiti | None = None,
    roles: set[BusinessRole] | None = None,
    subject: str = 'graph-admin',
) -> tuple[FakeGraphiti, FakeDocumentStore]:
    graphiti = graphiti or FakeGraphiti(
        edges=edges,
        episodes=episodes,
        entities=entities or [],
        search_nodes=search_nodes,
    )
    store = FakeDocumentStore(documents)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_graphiti] = lambda: graphiti
    set_principal(roles or {BusinessRole.DATA_ADMIN}, subject=subject)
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


def correction_url(edge_uuid: str) -> str:
    return f'/api/v1/graph/relations/{edge_uuid}/corrections'


def review_url(edge_uuid: str) -> str:
    return f'/api/v1/graph/relations/{edge_uuid}/review'


def split_payload(
    raw_evidence_sha256: str,
    *,
    expected_revision: int = 0,
    endpoint: str = 'source',
    reason: str = 'split relation endpoint',
) -> dict[str, Any]:
    return {
        'expected_revision': expected_revision,
        'expected_raw_evidence_sha256': raw_evidence_sha256,
        'action': 'split',
        'endpoint': endpoint,
        'reason': reason,
    }


def merge_payload(
    raw_evidence_sha256: str,
    *,
    target_uuid: str,
    target_edge_uuid: str,
    expected_revision: int = 0,
    endpoint: str = 'source',
    reason: str = 'merge relation endpoint',
) -> dict[str, Any]:
    return {
        'expected_revision': expected_revision,
        'expected_raw_evidence_sha256': raw_evidence_sha256,
        'action': 'merge',
        'endpoint': endpoint,
        'reason': reason,
        'target_uuid': target_uuid,
        'target_edge_uuid': target_edge_uuid,
    }


@pytest.mark.asyncio
async def test_correction_routes_require_admin_roles(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, episode = make_source_fixture(
        'document-roles', f'{CORPUS_ID}:document-roles:0', 'Role source text'
    )
    edge = make_edge(
        'edge-roles',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        entities=[make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')],
    )
    raw_hash = relation_hash(graphiti, store, edge)

    for role in (BusinessRole.READ_ONLY, BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER):
        set_principal(
            {role},
            subject=f'{role.value}-user',
            graph_scopes={GRAPH_SCOPE},
            corpus_ids={CORPUS_ID},
        )
        get_response = await client.get(
            correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE}
        )
        put_response = await client.put(
            correction_url(edge.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json=split_payload(raw_hash),
        )
        assert get_response.status_code == 403
        assert put_response.status_code == 403

    assert get_correction_history(repository, GRAPH_SCOPE, edge.uuid) == []

    for role in (BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN):
        set_principal({role}, subject=f'{role.value}-admin', graph_scopes={GRAPH_SCOPE})
        response = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
        assert response.status_code == 200, response.text
        assert response.json()['revision'] == 0


@pytest.mark.asyncio
async def test_correction_get_exposes_raw_digest_history_and_preserves_graph(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, episode = make_source_fixture(
        'document-get', f'{CORPUS_ID}:document-get:0', 'GET source text'
    )
    edge = make_edge(
        'edge-get',
        [episode.uuid],
        source_node_uuid='entity-source',
        target_node_uuid='entity-target',
    )
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        entities=[
            make_entity('entity-source', 'Source Name'),
            make_entity('entity-target', 'Target Name'),
        ],
    )
    raw_hash = relation_hash(graphiti, store, edge)

    initial = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert initial.status_code == 200, initial.text
    assert initial.json() == {
        'edge_uuid': edge.uuid,
        'revision': 0,
        'raw_evidence_sha256': raw_hash,
        'history': [],
    }

    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='split get source'),
    )
    assert split.status_code == 200, split.text
    payload = split.json()
    assert payload['edge_uuid'] == edge.uuid
    assert payload['revision'] == 1
    assert payload['raw_evidence_sha256'] == raw_hash
    assert len(payload['history']) == 1
    correction = payload['history'][0]
    assert correction['graph_scope'] == GRAPH_SCOPE
    assert correction['edge_uuid'] == edge.uuid
    assert correction['revision'] == 1
    assert correction['action'] == 'split'
    assert correction['endpoint'] == 'source'
    assert correction['original_source_node_uuid'] == 'entity-source'
    assert correction['original_target_node_uuid'] == 'entity-target'
    assert correction['target_node_uuid'] == 'entity-target'
    assert correction['source_node_uuid'] != 'entity-source'
    assert correction['source_node_uuid'] != 'entity-target'
    assert correction['raw_evidence_sha256'] == raw_hash
    assert correction['actor'] == 'graph-admin'
    assert correction['reason'] == 'split get source'
    assert datetime.fromisoformat(correction['created_at']).tzinfo is not None

    loaded = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert loaded.status_code == 200, loaded.text
    assert loaded.json() == payload
    assert edge.source_node_uuid == 'entity-source'
    assert edge.target_node_uuid == 'entity-target'

    audit_rows = repository._connection.execute(
        "SELECT details_json FROM audit_events WHERE action = 'graph_relation_endpoint_corrected'"
    ).fetchall()
    assert len(audit_rows) == 1
    details = json.loads(audit_rows[0]['details_json'])
    assert details['revision'] == 1
    assert details['action'] == 'split'
    assert 'GET source text' not in audit_rows[0]['details_json']

    original_episode_uuid = episode.uuid
    original_episode_group = episode.group_id
    episode.uuid = 'different-episode-uuid'
    mismatched = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert mismatched.status_code == 409
    episode.uuid = original_episode_uuid
    episode.group_id = OTHER_SCOPE
    wrong_group = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert wrong_group.status_code == 409
    episode.group_id = original_episode_group

    removed = graphiti.episode_records.pop(original_episode_uuid)
    missing_episode = await client.get(
        correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE}
    )
    assert missing_episode.status_code == 409
    graphiti.episode_records[original_episode_uuid] = removed
    document.ingest_status = 'processing'
    unverified = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore should require verified source',
        },
    )
    assert unverified.status_code == 409
    document.ingest_status = 'completed'
    assert edge.source_node_uuid == 'entity-source'
    assert edge.target_node_uuid == 'entity-target'


@pytest.mark.asyncio
async def test_correction_put_request_validation(client: AsyncClient) -> None:
    document, episode = make_source_fixture(
        'document-validation', f'{CORPUS_ID}:document-validation:0', 'Validation source'
    )
    edge = make_edge(
        'edge-validation',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    configure_api(edges=[edge], episodes=[episode], documents=[document])
    raw_hash = relation_hash(
        FakeGraphiti(edges=[edge], episodes=[episode]),
        FakeDocumentStore([document]),
        edge,
    )
    base = split_payload(raw_hash)
    invalid_payloads: list[dict[str, Any]] = [
        {key: value for key, value in base.items() if key != 'reason'},
        {**base, 'reason': ''},
        {**base, 'reason': '   '},
        {**base, 'reason': 'x' * 2_001},
        {**base, 'expected_revision': -1},
        {**base, 'expected_revision': '0'},
        {**base, 'expected_raw_evidence_sha256': 'a' * 63},
        {**base, 'expected_raw_evidence_sha256': 'A' * 64},
        {**base, 'expected_raw_evidence_sha256': 'g' * 64},
        {**base, 'action': 'replace'},
        {**base, 'endpoint': 'both'},
        {**base, 'action': 'merge'},
        {**base, 'action': 'merge', 'target_uuid': 'entity-2'},
        {**base, 'action': 'merge', 'target_edge_uuid': 'edge-other'},
        {
            **base,
            'action': 'merge',
            'target_uuid': ' ',
            'target_edge_uuid': 'edge-other',
        },
        {**base, 'target_uuid': 'entity-2'},
        {**base, 'target_edge_uuid': 'edge-other'},
        {**base, 'action': 'restore', 'target_uuid': 'entity-2'},
        {**base, 'action': 'restore', 'target_edge_uuid': 'edge-other'},
        {
            **base,
            'action': 'restore',
            'target_uuid': 'entity-2',
            'target_edge_uuid': 'edge-other',
        },
        {**base, 'unexpected': 'field'},
    ]
    for payload in invalid_payloads:
        response = await client.put(
            correction_url(edge.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json=payload,
        )
        assert response.status_code == 422, (payload, response.text)


@pytest.mark.asyncio
async def test_correction_split_merge_into_split_and_restore_history(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-a', f'{CORPUS_ID}:document-a:0', 'Alpha source excerpt'
    )
    document_b, episode_b = make_source_fixture(
        'document-b', f'{CORPUS_ID}:document-b:0', 'Beta source excerpt'
    )
    edge_a = make_edge(
        'edge-a',
        [episode_a.uuid],
        source_node_uuid='entity-a1',
        target_node_uuid='entity-a2',
        fact='Alpha source links beta target',
    )
    edge_b = make_edge(
        'edge-b',
        [episode_b.uuid],
        source_node_uuid='entity-b1',
        target_node_uuid='entity-b2',
        fact='Beta source links delta target',
    )
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=[
            make_entity('entity-a1', 'Alpha One'),
            make_entity('entity-a2', 'Beta Two'),
            make_entity('entity-b1', 'Gamma One'),
            make_entity('entity-b2', 'Delta Two'),
        ],
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    raw_b = relation_hash(graphiti, store, edge_b)

    split_b = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_b, reason='detach Edge B source'),
    )
    assert split_b.status_code == 200, split_b.text
    split_source = split_b.json()['history'][0]['source_node_uuid']
    assert split_source != 'entity-b1'
    assert split_b.json()['history'][0]['target_node_uuid'] == 'entity-b2'
    assert edge_b.source_node_uuid == 'entity-b1'
    assert edge_b.target_node_uuid == 'entity-b2'

    merge_a = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'align Edge A source with split endpoint',
            'target_uuid': split_source,
            'target_edge_uuid': edge_b.uuid,
        },
    )
    assert merge_a.status_code == 200, merge_a.text
    merged = merge_a.json()
    assert merged['revision'] == 1
    assert merged['raw_evidence_sha256'] == raw_a
    merged_correction = merged['history'][0]
    assert merged_correction['action'] == 'merge'
    assert merged_correction['endpoint'] == 'source'
    assert merged_correction['original_source_node_uuid'] == 'entity-a1'
    assert merged_correction['original_target_node_uuid'] == 'entity-a2'
    assert merged_correction['source_node_uuid'] == split_source
    assert merged_correction['target_node_uuid'] == 'entity-a2'
    assert edge_a.source_node_uuid == 'entity-a1'
    assert edge_a.target_node_uuid == 'entity-a2'

    invalid_merge_payloads: list[dict[str, Any]] = [
        {
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'raw target no longer effective',
            'target_uuid': 'entity-b1',
            'target_edge_uuid': edge_b.uuid,
        },
        {
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'unsourced uuid must fail',
            'target_uuid': 'unsourced-node',
            'target_edge_uuid': edge_b.uuid,
        },
        {
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'self merge must fail',
            'target_uuid': split_source,
            'target_edge_uuid': edge_a.uuid,
        },
        {
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'missing target edge must fail',
            'target_uuid': split_source,
            'target_edge_uuid': 'edge-missing',
        },
    ]
    for payload in invalid_merge_payloads:
        response = await client.put(
            correction_url(edge_a.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json=payload,
        )
        assert response.status_code == 409, (payload, response.text)
    assert len(get_correction_history(repository, GRAPH_SCOPE, edge_a.uuid)) == 1

    restore_a = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore Edge A source',
        },
    )
    assert restore_a.status_code == 200, restore_a.text
    restored_a = restore_a.json()
    assert restored_a['revision'] == 2
    assert [item['action'] for item in restored_a['history']] == ['restore', 'merge']
    assert [item['revision'] for item in restored_a['history']] == [2, 1]
    assert restored_a['history'][0]['source_node_uuid'] == 'entity-a1'
    assert restored_a['history'][0]['target_node_uuid'] == 'entity-a2'
    assert restored_a['raw_evidence_sha256'] == raw_a

    restore_b = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_b,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore Edge B source',
        },
    )
    assert restore_b.status_code == 200, restore_b.text
    restored_b = restore_b.json()
    assert restored_b['revision'] == 2
    assert [item['action'] for item in restored_b['history']] == ['restore', 'split']
    assert restored_b['history'][0]['source_node_uuid'] == 'entity-b1'
    assert restored_b['history'][0]['target_node_uuid'] == 'entity-b2'

    stale_restore = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_a,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'stale restore revision',
        },
    )
    assert stale_restore.status_code == 409
    assert edge_a.source_node_uuid == 'entity-a1'
    assert edge_b.source_node_uuid == 'entity-b1'
    assert len(get_correction_history(repository, GRAPH_SCOPE, edge_a.uuid)) == 2
    assert len(get_correction_history(repository, GRAPH_SCOPE, edge_b.uuid)) == 2


@pytest.mark.asyncio
async def test_correction_put_rejects_stale_digest_and_old_revision(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document, episode = make_source_fixture(
        'document-conflict', f'{CORPUS_ID}:document-conflict:0', 'Conflict source'
    )
    edge = make_edge(
        'edge-conflict',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    graphiti, store = configure_api(edges=[edge], episodes=[episode], documents=[document])
    raw_hash = relation_hash(graphiti, store, edge)

    stale_digest = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload('b' * 64),
    )
    assert stale_digest.status_code == 409

    stale_revision = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, expected_revision=1),
    )
    assert stale_revision.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, edge.uuid) == []

    accepted = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash),
    )
    assert accepted.status_code == 200
    old_revision = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'old revision cannot write',
        },
    )
    assert old_revision.status_code == 409
    assert len(get_correction_history(repository, GRAPH_SCOPE, edge.uuid)) == 1


@pytest.mark.asyncio
async def test_graph_search_applies_corrections_in_batch_without_leaking_history(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document, episode = make_source_fixture(
        'document-search', f'{CORPUS_ID}:document-search:0', 'Shared verified source'
    )
    entities = [
        make_entity('entity-a1', 'Alpha One'),
        make_entity('entity-a2', 'Beta Two'),
        make_entity('entity-b1', 'Gamma One'),
        make_entity('entity-b2', 'Delta Two'),
        make_entity('entity-c1', 'Epsilon'),
        make_entity('entity-c2', 'Zeta'),
    ]
    edges = [
        make_edge(
            'edge-a',
            [episode.uuid],
            source_node_uuid='entity-a1',
            target_node_uuid='entity-a2',
            fact='Edge A fact',
        ),
        make_edge(
            'edge-b',
            [episode.uuid],
            source_node_uuid='entity-b1',
            target_node_uuid='entity-b2',
            fact='Edge B fact',
        ),
        make_edge(
            'edge-c',
            [episode.uuid],
            source_node_uuid='entity-c1',
            target_node_uuid='entity-c2',
            fact='Edge C fact',
        ),
    ]
    graphiti, store = configure_api(
        edges=edges,
        episodes=[episode],
        documents=[document],
        entities=entities,
        search_nodes=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_a = relation_hash(graphiti, store, edges[0])
    raw_b = relation_hash(graphiti, store, edges[1])
    raw_c = relation_hash(graphiti, store, edges[2])

    split_a = await client.put(
        correction_url('edge-a'),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_a, reason='secret split reason must not leak'),
    )
    assert split_a.status_code == 200, split_a.text
    split_source = split_a.json()['history'][0]['source_node_uuid']
    merge_b = await client.put(
        correction_url('edge-b'),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': raw_b,
            'action': 'merge',
            'endpoint': 'source',
            'reason': 'secret merge reason must not leak',
            'target_uuid': split_source,
            'target_edge_uuid': 'edge-a',
        },
    )
    assert merge_b.status_code == 200, merge_b.text

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='normal-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    original_get_corrections = graph_router_module.get_corrections
    correction_calls: list[tuple[str, list[str]]] = []

    def recording_get_corrections(
        repository_arg: BusinessRepository, graph_scope: str, edge_uuids: list[str]
    ) -> dict[str, Any]:
        correction_calls.append((graph_scope, list(edge_uuids)))
        return original_get_corrections(repository_arg, graph_scope, edge_uuids)

    monkeypatch.setattr(graph_router_module, 'get_corrections', recording_get_corrections)
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'corrected relations'},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert correction_calls == [(GRAPH_SCOPE, ['edge-a', 'edge-b', 'edge-c'])]
    relations = {relation['uuid']: relation for relation in payload['relations']}
    assert set(relations) == {'edge-a', 'edge-b', 'edge-c'}

    relation_a = relations['edge-a']
    assert relation_a['source_node_uuid'] == split_source
    assert relation_a['target_node_uuid'] == 'entity-a2'
    assert relation_a['source_name'] == 'Alpha One'
    assert relation_a['target_name'] == 'Beta Two'
    assert relation_a['correction_revision'] == 1
    assert relation_a['correction_stale'] is False
    assert relation_a['evidence_sha256'] == relation_hash(
        graphiti,
        store,
        edges[0],
        source_node_uuid=split_source,
    )
    assert relation_a['evidence_sha256'] != raw_a
    assert relation_a['evidence'][0]['document_id'] == 'document-search'

    relation_b = relations['edge-b']
    assert relation_b['source_node_uuid'] == split_source
    assert relation_b['target_node_uuid'] == 'entity-b2'
    assert relation_b['source_name'] == 'Alpha One'
    assert relation_b['target_name'] == 'Delta Two'
    assert relation_b['correction_revision'] == 1
    assert relation_b['correction_stale'] is False
    assert relation_b['evidence_sha256'] == relation_hash(
        graphiti,
        store,
        edges[1],
        source_node_uuid=split_source,
    )

    relation_c = relations['edge-c']
    assert relation_c['source_node_uuid'] == 'entity-c1'
    assert relation_c['target_node_uuid'] == 'entity-c2'
    assert relation_c['source_name'] == 'Epsilon'
    assert relation_c['target_name'] == 'Zeta'
    assert relation_c['correction_revision'] == 0
    assert relation_c['correction_stale'] is False
    assert relation_c['evidence_sha256'] == raw_c

    assert {entity['uuid'] for entity in payload['entities']} == {
        'entity-a2',
        'entity-b2',
        'entity-c1',
        'entity-c2',
    }
    assert 'secret split reason' not in response.text
    assert 'secret merge reason' not in response.text
    assert 'correction_history' not in relation_a
    assert 'reason' not in relation_a


@pytest.mark.asyncio
async def test_graph_search_split_names_use_scoped_lookup_without_foreign_leak(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture(
        'document-names', f'{CORPUS_ID}:document-names:0', 'Name source'
    )
    edge = make_edge(
        'edge-names',
        [episode.uuid],
        source_node_uuid='source-original',
        target_node_uuid='entity-target',
        fact='Name fact',
    )
    source_entity = make_entity('source-original', 'Scoped Original Name')
    target_entity = make_entity('entity-target', 'Target Name')
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        entities=[source_entity, target_entity],
        search_nodes=[target_entity],
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_hash = relation_hash(graphiti, store, edge)
    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='split for name resolution'),
    )
    assert split.status_code == 200, split.text
    split_source = split.json()['history'][0]['source_node_uuid']

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='name-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'name lookup'},
    )
    assert response.status_code == 200, response.text
    relation = response.json()['relations'][0]
    assert relation['source_node_uuid'] == split_source
    assert relation['source_name'] == 'Scoped Original Name'
    assert relation['target_name'] == 'Target Name'
    assert [entity['uuid'] for entity in response.json()['entities']] == ['entity-target']
    assert 'source-original' in [
        entity_id for batch in graphiti.entity_batches for entity_id in batch
    ]

    class ForeignEntitiesGraphiti(FakeGraphiti):
        async def get_entities(self, entity_ids: list[str], group_id: str) -> list[SimpleNamespace]:
            self.entity_batches.append(list(entity_ids))
            return [
                SimpleNamespace(
                    uuid=entity_id,
                    group_id=OTHER_SCOPE,
                    name='Secret Foreign Entity Name',
                    summary='Secret Foreign Summary',
                    labels=['Entity'],
                )
                for entity_id in entity_ids
            ]

    foreign_document, foreign_episode = make_source_fixture(
        'document-foreign-name',
        f'{CORPUS_ID}:document-foreign-name:0',
        'Foreign name source',
    )
    foreign_edge = make_edge(
        'edge-foreign-name',
        [foreign_episode.uuid],
        source_node_uuid='foreign-original',
        target_node_uuid='entity-target',
        fact='Foreign name fact',
    )
    foreign_graphiti = ForeignEntitiesGraphiti(
        edges=[foreign_edge],
        episodes=[foreign_episode],
        entities=[],
        search_nodes=[target_entity],
    )
    configure_api(
        edges=[foreign_edge],
        episodes=[foreign_episode],
        documents=[foreign_document],
        entities=[],
        search_nodes=[target_entity],
        graphiti=foreign_graphiti,
        roles={BusinessRole.DATA_ADMIN},
    )
    foreign_raw = relation_hash(
        FakeGraphiti(edges=[foreign_edge], episodes=[foreign_episode]),
        FakeDocumentStore([foreign_document]),
        foreign_edge,
    )
    foreign_split = await client.put(
        correction_url(foreign_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(foreign_raw, reason='split foreign source'),
    )
    assert foreign_split.status_code == 200, foreign_split.text

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='foreign-name-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    foreign_response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'foreign name lookup'},
    )
    assert foreign_response.status_code == 200, foreign_response.text
    foreign_relation = foreign_response.json()['relations'][0]
    assert foreign_relation['source_node_uuid'] != 'foreign-original'
    assert foreign_relation['source_name'] is None
    assert foreign_relation['target_name'] == 'Target Name'
    assert 'Secret Foreign Entity Name' not in foreign_response.text
    assert 'Secret Foreign Summary' not in foreign_response.text


@pytest.mark.asyncio
async def test_raw_drift_marks_correction_stale_blocks_review_and_restore_recovers(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    document, episode = make_source_fixture(
        'document-drift', f'{CORPUS_ID}:document-drift:0', 'Drift source excerpt'
    )
    edge = make_edge(
        'edge-drift',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
        fact='Original raw fact',
    )
    entities = [make_entity('entity-1', 'Alpha'), make_entity('entity-2', 'Beta')]
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        entities=entities,
        search_nodes=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_hash = relation_hash(graphiti, store, edge)
    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='initial split'),
    )
    assert split.status_code == 200, split.text
    split_source = split.json()['history'][0]['source_node_uuid']
    effective_hash = relation_hash(graphiti, store, edge, source_node_uuid=split_source)

    set_principal(
        {BusinessRole.REVIEWER},
        subject='source-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    initial_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'drift relation'},
    )
    assert initial_search.status_code == 200, initial_search.text
    initial_relation = initial_search.json()['relations'][0]
    assert initial_relation['source_node_uuid'] == split_source
    assert initial_relation['evidence_sha256'] == effective_hash
    review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': effective_hash,
            'expected_correction_revision': 1,
        },
    )
    assert review.status_code == 200, review.text
    assert review.json()['evidence_sha256'] == effective_hash

    edge.fact = 'Drifted raw fact'
    new_raw_hash = relation_hash(graphiti, store, edge)
    assert new_raw_hash != raw_hash
    drifted_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'drift relation'},
    )
    assert drifted_search.status_code == 200, drifted_search.text
    drifted_relation = drifted_search.json()['relations'][0]
    assert drifted_relation['source_node_uuid'] == 'entity-1'
    assert drifted_relation['target_node_uuid'] == 'entity-2'
    assert drifted_relation['source_name'] == 'Alpha'
    assert drifted_relation['target_name'] == 'Beta'
    assert drifted_relation['correction_revision'] == 1
    assert drifted_relation['correction_stale'] is True
    assert drifted_relation['evidence_sha256'] == new_raw_hash
    assert drifted_relation['evidence_review'] is not None
    assert drifted_relation['evidence_review']['stale'] is True

    blocked_raw_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': new_raw_hash,
            'expected_correction_revision': 1,
        },
    )
    assert blocked_raw_review.status_code == 409
    blocked_effective_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': effective_hash,
            'expected_correction_revision': 1,
        },
    )
    assert blocked_effective_review.status_code == 409

    set_principal({BusinessRole.DATA_ADMIN}, subject='restore-admin')
    stale_restore = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'stale digest cannot restore drifted edge',
        },
    )
    assert stale_restore.status_code == 409
    restore = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': new_raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore after raw evidence drift',
        },
    )
    assert restore.status_code == 200, restore.text
    restored = restore.json()
    assert restored['revision'] == 2
    assert restored['raw_evidence_sha256'] == new_raw_hash
    assert [item['action'] for item in restored['history']] == ['restore', 'split']
    assert restored['history'][0]['source_node_uuid'] == 'entity-1'
    assert restored['history'][0]['target_node_uuid'] == 'entity-2'
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid]) == {}

    set_principal(
        {BusinessRole.REVIEWER},
        subject='source-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    recovered_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'drift relation'},
    )
    assert recovered_search.status_code == 200, recovered_search.text
    recovered_relation = recovered_search.json()['relations'][0]
    assert recovered_relation['source_node_uuid'] == 'entity-1'
    assert recovered_relation['target_node_uuid'] == 'entity-2'
    assert recovered_relation['correction_revision'] == 2
    assert recovered_relation['correction_stale'] is False
    assert recovered_relation['evidence_sha256'] == new_raw_hash
    assert recovered_relation['evidence_review'] is None
    fresh_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': new_raw_hash,
            'expected_correction_revision': 2,
        },
    )
    assert fresh_review.status_code == 200, fresh_review.text


@pytest.mark.asyncio
async def test_review_uses_effective_digest_and_revision_and_maps_conflicts(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document, episode = make_source_fixture(
        'document-review', f'{CORPUS_ID}:document-review:0', 'Review source excerpt'
    )
    edge = make_edge(
        'edge-review',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        roles={BusinessRole.REVIEWER},
        subject='reviewer-1',
    )
    raw_hash = relation_hash(graphiti, store, edge)
    baseline_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 0,
        },
    )
    assert baseline_review.status_code == 200, baseline_review.text
    assert (
        repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid])[edge.uuid]['status']
        == 'supported'
    )

    set_principal({BusinessRole.DATA_ADMIN}, subject='correction-admin')
    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='split before review'),
    )
    assert split.status_code == 200, split.text
    split_source = split.json()['history'][0]['source_node_uuid']
    effective_hash = relation_hash(graphiti, store, edge, source_node_uuid=split_source)
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid]) == {}

    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    stale_raw_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'old raw digest',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 1,
        },
    )
    assert stale_raw_review.status_code == 409

    original_save = repository.save_graph_relation_review
    save_calls: list[dict[str, Any]] = []

    def recording_save(**kwargs: Any) -> dict[str, Any]:
        save_calls.append(dict(kwargs))
        return original_save(**kwargs)

    monkeypatch.setattr(repository, 'save_graph_relation_review', recording_save)
    effective_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'review uses effective endpoints',
            'expected_evidence_sha256': effective_hash,
            'expected_correction_revision': 1,
        },
    )
    assert effective_review.status_code == 200, effective_review.text
    assert effective_review.json()['evidence_sha256'] == effective_hash
    assert save_calls[-1]['expected_correction_revision'] == 1
    assert save_calls[-1]['evidence_sha256'] == effective_hash
    history = effective_review.json()['history']
    assert len(history) == 2
    assert history[0]['note'] == 'review uses effective endpoints'
    assert history[0]['stale'] is False
    assert history[1]['stale'] is True

    search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'review effective'},
    )
    assert search.status_code == 200, search.text
    relation = search.json()['relations'][0]
    assert relation['source_node_uuid'] == split_source
    assert relation['evidence_review']['status'] == 'supported'
    assert relation['evidence_review']['stale'] is False

    set_principal({BusinessRole.DATA_ADMIN}, subject='correction-admin')
    restored = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore before fresh review',
        },
    )
    assert restored.status_code == 200, restored.text
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid]) == {}

    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    old_effective_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'old effective digest after restore',
            'expected_evidence_sha256': effective_hash,
            'expected_correction_revision': 2,
        },
    )
    assert old_effective_review.status_code == 409
    fresh_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'fresh review after restore',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 2,
        },
    )
    assert fresh_review.status_code == 200, fresh_review.text
    assert save_calls[-1]['expected_correction_revision'] == 2

    def racing_save(**kwargs: Any) -> dict[str, Any]:
        kwargs['expected_correction_revision'] = 0
        return original_save(**kwargs)

    monkeypatch.setattr(repository, 'save_graph_relation_review', racing_save)
    review_events_before = repository._connection.execute(
        "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
    ).fetchone()[0]
    conflicted = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'partially_supported',
            'note': 'concurrent correction change',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 2,
        },
    )
    assert conflicted.status_code == 409
    assert (
        repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid])[edge.uuid]['note']
        == 'fresh review after restore'
    )
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
        ).fetchone()[0]
        == review_events_before
    )


@pytest.mark.asyncio
async def test_merge_target_requires_fully_verified_current_same_scope_relation(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    main_document, main_episode = make_source_fixture(
        'document-main', f'{CORPUS_ID}:document-main:0', 'Main merge source'
    )
    target_document, target_episode = make_source_fixture(
        'document-target', f'{CORPUS_ID}:document-target:0', 'Target merge source'
    )
    foreign_document, foreign_episode = make_source_fixture(
        'document-foreign',
        f'{CORPUS_ID}:document-foreign:0',
        'Foreign merge source',
        group_id=OTHER_SCOPE,
        corpus_id='restricted-books',
    )
    main_edge = make_edge(
        'edge-main',
        [main_episode.uuid],
        source_node_uuid='main-source',
        target_node_uuid='main-target',
        fact='Main relation fact',
    )
    target_edge = make_edge(
        'edge-target',
        [target_episode.uuid],
        source_node_uuid='target-source',
        target_node_uuid='target-target',
        fact='Target relation fact',
    )
    foreign_edge = make_edge(
        'edge-foreign',
        [foreign_episode.uuid],
        source_node_uuid='foreign-source',
        target_node_uuid='foreign-target',
        group_id=OTHER_SCOPE,
        fact='Foreign relation fact',
    )
    graphiti, store = configure_api(
        edges=[main_edge, target_edge, foreign_edge],
        episodes=[main_episode, target_episode, foreign_episode],
        documents=[main_document, target_document, foreign_document],
        roles={BusinessRole.DATA_ADMIN},
    )
    main_raw = relation_hash(graphiti, store, main_edge)
    target_raw = relation_hash(graphiti, store, target_edge)

    base_merge = {
        'expected_revision': 0,
        'expected_raw_evidence_sha256': main_raw,
        'action': 'merge',
        'endpoint': 'source',
        'reason': 'merge target validation',
    }
    for overrides in (
        {'target_uuid': 'target-source', 'target_edge_uuid': 'edge-missing'},
        {'target_uuid': 'foreign-source', 'target_edge_uuid': 'edge-foreign'},
        {'target_uuid': 'not-an-endpoint', 'target_edge_uuid': 'edge-target'},
        {'target_uuid': 'main-target', 'target_edge_uuid': 'edge-main'},
    ):
        response = await client.put(
            correction_url(main_edge.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json={**base_merge, **overrides},
        )
        assert response.status_code == 409, (overrides, response.text)
    assert get_correction_history(repository, GRAPH_SCOPE, main_edge.uuid) == []

    target_document.ingest_status = 'processing'
    unverified_target = await client.put(
        correction_url(main_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            **base_merge,
            'target_uuid': 'target-source',
            'target_edge_uuid': 'edge-target',
        },
    )
    assert unverified_target.status_code == 409
    target_document.ingest_status = 'completed'

    split_target = await client.put(
        correction_url(target_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(target_raw, reason='split merge target source'),
    )
    assert split_target.status_code == 200, split_target.text
    split_target_source = split_target.json()['history'][0]['source_node_uuid']

    original_target_merge = await client.put(
        correction_url(main_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            **base_merge,
            'target_uuid': 'target-source',
            'target_edge_uuid': 'edge-target',
        },
    )
    assert original_target_merge.status_code == 409

    target_edge.fact = 'Target relation drifted fact'
    drifted_target_merge = await client.put(
        correction_url(main_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            **base_merge,
            'target_uuid': split_target_source,
            'target_edge_uuid': 'edge-target',
        },
    )
    assert drifted_target_merge.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, main_edge.uuid) == []
    assert len(get_correction_history(repository, GRAPH_SCOPE, target_edge.uuid)) == 1


@pytest.mark.asyncio
async def test_review_and_corrections_revalidate_returned_identifiers_and_sources(
    client: AsyncClient,
) -> None:
    document, episodes = make_two_chunk_fixture()
    first_episode, second_episode = episodes
    edge = make_edge(
        'edge-validation-id',
        [first_episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )

    class WrongEpisodeGraphiti(FakeGraphiti):
        async def get_episode(self, episode_id: str, graph_scope: str) -> SimpleNamespace:
            if graph_scope != GRAPH_SCOPE:
                raise NodeNotFoundError(episode_id)
            return self.episode_records[second_episode.uuid]

    wrong_episode_graphiti = WrongEpisodeGraphiti(
        edges=[edge],
        episodes=[first_episode, second_episode],
    )
    configure_api(
        edges=[edge],
        episodes=[first_episode, second_episode],
        documents=[document],
        graphiti=wrong_episode_graphiti,
        roles={BusinessRole.DATA_ADMIN},
    )
    wrong_episode_get = await client.get(
        correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE}
    )
    wrong_episode_put = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload('a' * 64),
    )
    wrong_episode_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': 'a' * 64,
            'expected_correction_revision': 0,
        },
    )
    assert wrong_episode_get.status_code == 409
    assert wrong_episode_put.status_code == 409
    assert wrong_episode_review.status_code == 409

    class WrongEdgeGraphiti(FakeGraphiti):
        async def get_edge(self, edge_id: str, graph_scope: str) -> SimpleNamespace:
            source_edge = await super().get_edge(edge_id, graph_scope)
            return SimpleNamespace(
                uuid='different-edge-uuid',
                group_id=source_edge.group_id,
                name=source_edge.name,
                fact=source_edge.fact,
                source_node_uuid=source_edge.source_node_uuid,
                target_node_uuid=source_edge.target_node_uuid,
                episodes=list(source_edge.episodes),
            )

    wrong_edge_graphiti = WrongEdgeGraphiti(edges=[edge], episodes=[first_episode])
    configure_api(
        edges=[edge],
        episodes=[first_episode],
        documents=[document],
        graphiti=wrong_edge_graphiti,
        roles={BusinessRole.DATA_ADMIN},
    )
    wrong_edge_get = await client.get(
        correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE}
    )
    wrong_edge_put = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload('a' * 64),
    )
    wrong_edge_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': 'a' * 64,
            'expected_correction_revision': 0,
        },
    )
    assert wrong_edge_get.status_code == 404
    assert wrong_edge_put.status_code == 404
    assert wrong_edge_review.status_code == 404

    missing_episode_edge = make_edge(
        'edge-missing-episode',
        [first_episode.uuid, 'missing-episode'],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    configure_api(
        edges=[missing_episode_edge],
        episodes=[first_episode],
        documents=[document],
        roles={BusinessRole.DATA_ADMIN},
    )
    incomplete = await client.get(
        correction_url(missing_episode_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert incomplete.status_code == 409

    empty_episode_edge = make_edge(
        'edge-empty-episode',
        [],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    configure_api(
        edges=[empty_episode_edge],
        episodes=[first_episode],
        documents=[document],
        roles={BusinessRole.DATA_ADMIN},
    )
    empty = await client.get(
        correction_url(empty_episode_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert empty.status_code == 409


@pytest.mark.asyncio
async def test_correction_routes_reject_foreign_edge_and_scope_mismatch(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture(
        'document-scope', f'{CORPUS_ID}:document-scope:0', 'Scope source'
    )
    edge = make_edge(
        'edge-scope',
        [episode.uuid],
        source_node_uuid='entity-1',
        target_node_uuid='entity-2',
    )
    configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        roles={BusinessRole.DATA_ADMIN},
    )
    wrong_scope = await client.get(correction_url(edge.uuid), params={'graph_scope': OTHER_SCOPE})
    assert wrong_scope.status_code == 404

    second_document, scope_episode = make_source_fixture(
        'document-scope-2', f'{CORPUS_ID}:document-scope-2:0', 'Scope source 2'
    )

    class ForeignEdgeGraphiti(FakeGraphiti):
        async def get_edge(self, edge_id: str, graph_scope: str) -> SimpleNamespace:
            if graph_scope != GRAPH_SCOPE:
                raise EdgeNotFoundError(edge_id)
            return SimpleNamespace(
                uuid=edge_id,
                group_id=OTHER_SCOPE,
                name='foreign_relation',
                fact='Foreign fact',
                source_node_uuid='foreign-source',
                target_node_uuid='foreign-target',
                episodes=[scope_episode.uuid],
            )

    foreign_graphiti = ForeignEdgeGraphiti(edges=[], episodes=[scope_episode])
    configure_api(
        edges=[],
        episodes=[scope_episode],
        documents=[second_document],
        graphiti=foreign_graphiti,
        roles={BusinessRole.DATA_ADMIN},
    )
    foreign = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert foreign.status_code == 404
    foreign_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': 'a' * 64,
            'expected_correction_revision': 0,
        },
    )
    assert foreign_review.status_code == 404

    set_principal(
        {BusinessRole.REVIEWER},
        subject='scope-reviewer',
        graph_scopes={OTHER_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    unauthorized = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': 'a' * 64,
            'expected_correction_revision': 0,
        },
    )
    assert unauthorized.status_code == 403


@pytest.mark.asyncio
async def test_merge_passes_target_revision_guard_and_maps_concurrent_conflict(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_document, main_episode = make_source_fixture(
        'document-guard-main', f'{CORPUS_ID}:document-guard-main:0', 'Guard main source'
    )
    target_document, target_episode = make_source_fixture(
        'document-guard-target',
        f'{CORPUS_ID}:document-guard-target:0',
        'Guard target source',
    )
    main_edge = make_edge(
        'edge-guard-main',
        [main_episode.uuid],
        source_node_uuid='guard-main-source',
        target_node_uuid='guard-main-target',
        fact='Guard main fact',
    )
    target_edge = make_edge(
        'edge-guard-target',
        [target_episode.uuid],
        source_node_uuid='guard-target-source',
        target_node_uuid='guard-target-target',
        fact='Guard target fact',
    )
    graphiti, store = configure_api(
        edges=[main_edge, target_edge],
        episodes=[main_episode, target_episode],
        documents=[main_document, target_document],
        roles={BusinessRole.DATA_ADMIN},
    )
    main_raw = relation_hash(graphiti, store, main_edge)
    target_raw = relation_hash(graphiti, store, target_edge)
    split_target = await client.put(
        correction_url(target_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(target_raw, reason='target split before guarded merge'),
    )
    assert split_target.status_code == 200, split_target.text
    split_source = split_target.json()['history'][0]['source_node_uuid']

    merge_body = {
        'expected_revision': 0,
        'expected_raw_evidence_sha256': main_raw,
        'action': 'merge',
        'endpoint': 'source',
        'reason': 'guarded merge into split endpoint',
        'target_uuid': split_source,
        'target_edge_uuid': target_edge.uuid,
    }
    original_save_correction = graph_router_module.save_correction
    recorded_calls: list[dict[str, Any]] = []

    def racing_save_correction(repository_arg: Any, **kwargs: Any) -> Any:
        recorded_calls.append(dict(kwargs))
        kwargs['expected_target_revision'] = 0
        return original_save_correction(repository_arg, **kwargs)

    monkeypatch.setattr(graph_router_module, 'save_correction', racing_save_correction)
    conflicted = await client.put(
        correction_url(main_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_body,
    )
    assert conflicted.status_code == 409
    assert recorded_calls[-1]['target_edge_uuid'] == target_edge.uuid
    assert recorded_calls[-1]['expected_target_revision'] == 1
    assert recorded_calls[-1]['target_uuid'] == split_source
    assert get_correction_history(repository, GRAPH_SCOPE, main_edge.uuid) == []
    assert [
        item.revision for item in get_correction_history(repository, GRAPH_SCOPE, target_edge.uuid)
    ] == [1]

    def recording_save_correction(repository_arg: Any, **kwargs: Any) -> Any:
        recorded_calls.append(dict(kwargs))
        return original_save_correction(repository_arg, **kwargs)

    monkeypatch.setattr(graph_router_module, 'save_correction', recording_save_correction)
    accepted = await client.put(
        correction_url(main_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_body,
    )
    assert accepted.status_code == 200, accepted.text
    assert recorded_calls[-1]['target_edge_uuid'] == target_edge.uuid
    assert recorded_calls[-1]['expected_target_revision'] == 1
    assert accepted.json()['history'][0]['source_node_uuid'] == split_source


@pytest.mark.asyncio
async def test_cross_corpus_merge_hides_corrected_relation_from_restricted_roles(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-cross-a', f'{CORPUS_ID}:document-cross-a:0', 'Cross corpus A source'
    )
    document_b, episode_b = make_source_fixture(
        'document-cross-b',
        f'{CORPUS_ID}:document-cross-b:0',
        'Cross corpus B source',
        corpus_id='restricted-books',
    )
    edge_a = make_edge(
        'edge-cross-a',
        [episode_a.uuid],
        source_node_uuid='entity-a1',
        target_node_uuid='entity-a2',
        fact='Cross A relation fact',
    )
    edge_b = make_edge(
        'edge-cross-b',
        [episode_b.uuid],
        source_node_uuid='entity-b1',
        target_node_uuid='entity-b2',
        fact='Cross B relation fact',
    )
    entities = [
        make_entity('entity-a1', 'Alpha One'),
        make_entity('entity-a2', 'Beta Two'),
        make_entity('entity-b1', 'Gamma B One'),
        make_entity('entity-b2', 'Delta B Two'),
    ]
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    raw_b = relation_hash(graphiti, store, edge_b)

    merged = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_a,
            target_uuid='entity-b1',
            target_edge_uuid=edge_b.uuid,
            reason='cross corpus admin merge',
        ),
    )
    assert merged.status_code == 200, merged.text
    assert merged.json()['history'][0]['source_node_uuid'] == 'entity-b1'
    for internal_field in (
        'source_document_ids',
        'target_document_ids',
        'source_alias_uuid',
        'target_alias_uuid',
        'document-cross-b',
    ):
        assert internal_field not in merged.text

    corrections = await client.get(correction_url(edge_a.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert corrections.status_code == 200, corrections.text
    raw_digest = corrections.json()['raw_evidence_sha256']
    assert raw_digest == raw_a
    assert 'source_document_ids' not in corrections.text
    assert 'source_alias_uuid' not in corrections.text

    admin_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'cross corpus relations'},
    )
    assert admin_search.status_code == 200, admin_search.text
    admin_relations = {relation['uuid']: relation for relation in admin_search.json()['relations']}
    assert set(admin_relations) == {edge_a.uuid, edge_b.uuid}
    effective_a = relation_hash(graphiti, store, edge_a, source_node_uuid='entity-b1')
    assert admin_relations[edge_a.uuid]['source_node_uuid'] == 'entity-b1'
    assert admin_relations[edge_a.uuid]['source_name'] == 'Gamma B One'
    assert admin_relations[edge_a.uuid]['target_name'] == 'Beta Two'
    assert admin_relations[edge_a.uuid]['evidence_sha256'] == effective_a
    assert admin_relations[edge_a.uuid]['raw_evidence_sha256'] == raw_digest
    assert admin_relations[edge_b.uuid]['evidence_sha256'] == raw_b
    assert admin_relations[edge_b.uuid]['raw_evidence_sha256'] == raw_b
    assert 'source_document_ids' not in admin_search.text
    assert 'source_alias_uuid' not in admin_search.text

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='cross-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    restricted_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'cross corpus relations'},
    )
    assert restricted_search.status_code == 200, restricted_search.text
    assert restricted_search.json()['relations'] == []
    assert restricted_search.json()['entities'] == []
    for forbidden in (
        'Gamma B One',
        'Delta B Two',
        'entity-b1',
        'entity-b2',
        edge_b.uuid,
        'Cross A relation fact',
        'Cross B relation fact',
    ):
        assert forbidden not in restricted_search.text

    set_principal(
        {BusinessRole.REVIEWER},
        subject='cross-reviewer-restricted',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    blocked_raw_review = await client.put(
        review_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'must not fall back to the original relation',
            'expected_evidence_sha256': raw_a,
            'expected_correction_revision': 1,
        },
    )
    assert blocked_raw_review.status_code == 409
    blocked_effective_review = await client.put(
        review_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'must not review a hidden correction',
            'expected_evidence_sha256': effective_a,
            'expected_correction_revision': 1,
        },
    )
    assert blocked_effective_review.status_code == 409
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge_a.uuid]) == {}
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
        ).fetchone()[0]
        == 0
    )

    set_principal(
        {BusinessRole.REVIEWER},
        subject='cross-reviewer-allowed',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID, 'restricted-books'},
    )
    allowed_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'cross corpus relations'},
    )
    assert allowed_search.status_code == 200, allowed_search.text
    allowed_relation = next(
        relation
        for relation in allowed_search.json()['relations']
        if relation['uuid'] == edge_a.uuid
    )
    assert allowed_relation['source_node_uuid'] == 'entity-b1'
    assert allowed_relation['source_name'] == 'Gamma B One'
    assert allowed_relation['evidence_sha256'] == effective_a
    assert allowed_relation['raw_evidence_sha256'] is None
    allowed_review = await client.put(
        review_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'reviewer with both corpora can review the correction',
            'expected_evidence_sha256': effective_a,
            'expected_correction_revision': 1,
        },
    )
    assert allowed_review.status_code == 200, allowed_review.text
    assert allowed_review.json()['evidence_sha256'] == effective_a
    assert (
        repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge_a.uuid])[edge_a.uuid]['status']
        == 'supported'
    )


@pytest.mark.asyncio
async def test_split_alias_names_survive_both_endpoint_splits_and_merges(
    client: AsyncClient,
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-alias-a', f'{CORPUS_ID}:document-alias-a:0', 'Alias A source'
    )
    document_b, episode_b = make_source_fixture(
        'document-alias-b',
        f'{CORPUS_ID}:document-alias-b:0',
        'Alias B source',
        corpus_id='restricted-books',
    )
    edge_a = make_edge(
        'edge-alias-a',
        [episode_a.uuid],
        source_node_uuid='alias-a1',
        target_node_uuid='alias-a2',
        fact='Alias A relation fact',
    )
    edge_b = make_edge(
        'edge-alias-b',
        [episode_b.uuid],
        source_node_uuid='alias-b1',
        target_node_uuid='alias-b2',
        fact='Alias B relation fact',
    )
    entities = [
        make_entity('alias-a1', 'Alpha Alias'),
        make_entity('alias-a2', 'Beta Alias'),
        make_entity('alias-b1', 'Gamma Alias'),
        make_entity('alias-b2', 'Delta Alias'),
    ]
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    raw_b = relation_hash(graphiti, store, edge_b)

    split_a_source = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_a, reason='split A source'),
    )
    assert split_a_source.status_code == 200, split_a_source.text
    split_a_target = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_a, expected_revision=1, endpoint='target', reason='split A target'),
    )
    assert split_a_target.status_code == 200, split_a_target.text
    split_a_history = split_a_target.json()['history'][0]
    a_source_uuid = split_a_history['source_node_uuid']
    a_target_uuid = split_a_history['target_node_uuid']
    assert a_source_uuid != 'alias-a1'
    assert a_target_uuid != 'alias-a2'

    split_b_source = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_b, reason='split B source'),
    )
    assert split_b_source.status_code == 200, split_b_source.text
    split_b_target = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_b, expected_revision=1, endpoint='target', reason='split B target'),
    )
    assert split_b_target.status_code == 200, split_b_target.text
    b_source_uuid = split_b_target.json()['history'][0]['source_node_uuid']
    b_target_uuid = split_b_target.json()['history'][0]['target_node_uuid']

    split_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'alias split names'},
    )
    assert split_search.status_code == 200, split_search.text
    split_relations = {relation['uuid']: relation for relation in split_search.json()['relations']}
    assert split_relations[edge_a.uuid]['source_node_uuid'] == a_source_uuid
    assert split_relations[edge_a.uuid]['target_node_uuid'] == a_target_uuid
    assert split_relations[edge_a.uuid]['source_name'] == 'Alpha Alias'
    assert split_relations[edge_a.uuid]['target_name'] == 'Beta Alias'
    assert split_relations[edge_b.uuid]['source_name'] == 'Gamma Alias'
    assert split_relations[edge_b.uuid]['target_name'] == 'Delta Alias'

    merge_a = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_a,
            target_uuid=b_source_uuid,
            target_edge_uuid=edge_b.uuid,
            expected_revision=2,
            reason='merge A source into revised B source',
        ),
    )
    assert merge_a.status_code == 200, merge_a.text
    assert merge_a.json()['revision'] == 3
    assert merge_a.json()['history'][0]['source_node_uuid'] == b_source_uuid
    assert merge_a.json()['history'][0]['target_node_uuid'] == a_target_uuid

    merged_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'alias merged names'},
    )
    assert merged_search.status_code == 200, merged_search.text
    merged_relations = {
        relation['uuid']: relation for relation in merged_search.json()['relations']
    }
    assert merged_relations[edge_a.uuid]['source_node_uuid'] == b_source_uuid
    assert merged_relations[edge_a.uuid]['target_node_uuid'] == a_target_uuid
    assert merged_relations[edge_a.uuid]['source_name'] == 'Gamma Alias'
    assert merged_relations[edge_a.uuid]['target_name'] == 'Beta Alias'
    assert merged_relations[edge_b.uuid]['source_node_uuid'] == b_source_uuid
    assert merged_relations[edge_b.uuid]['target_node_uuid'] == b_target_uuid


@pytest.mark.asyncio
async def test_merge_inherits_target_dependency_documents_and_validates_them(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-inherit-a', f'{CORPUS_ID}:document-inherit-a:0', 'Inherit A source'
    )
    document_b, episode_b = make_source_fixture(
        'document-inherit-b',
        f'{CORPUS_ID}:document-inherit-b:0',
        'Inherit B source',
        corpus_id='restricted-books',
    )
    document_c, episode_c = make_source_fixture(
        'document-inherit-c',
        f'{CORPUS_ID}:document-inherit-c:0',
        'Inherit C source',
        corpus_id='third-corpus',
    )
    edge_a = make_edge(
        'edge-inherit-a',
        [episode_a.uuid],
        source_node_uuid='inherit-a1',
        target_node_uuid='inherit-a2',
        fact='Inherit A relation fact',
    )
    edge_b = make_edge(
        'edge-inherit-b',
        [episode_b.uuid],
        source_node_uuid='inherit-b1',
        target_node_uuid='inherit-b2',
        fact='Inherit B relation fact',
    )
    edge_c = make_edge(
        'edge-inherit-c',
        [episode_c.uuid],
        source_node_uuid='inherit-c1',
        target_node_uuid='inherit-c2',
        fact='Inherit C relation fact',
    )
    edge_d = make_edge(
        'edge-inherit-d',
        [episode_a.uuid],
        source_node_uuid='inherit-d1',
        target_node_uuid='inherit-d2',
        fact='Inherit D relation fact',
    )
    entities = [
        make_entity('inherit-a1', 'Alpha Inherit'),
        make_entity('inherit-a2', 'Beta Inherit'),
        make_entity('inherit-b1', 'Gamma Inherit'),
        make_entity('inherit-b2', 'Delta Inherit'),
        make_entity('inherit-c1', 'Epsilon Inherit'),
        make_entity('inherit-c2', 'Zeta Inherit'),
        make_entity('inherit-d1', 'Eta Inherit'),
        make_entity('inherit-d2', 'Theta Inherit'),
    ]
    graphiti, store = configure_api(
        edges=[edge_a, edge_b, edge_c, edge_d],
        episodes=[episode_a, episode_b, episode_c],
        documents=[document_a, document_b, document_c],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    raw_b = relation_hash(graphiti, store, edge_b)

    merge_b = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_b,
            target_uuid='inherit-c1',
            target_edge_uuid=edge_c.uuid,
            reason='merge B source into C',
        ),
    )
    assert merge_b.status_code == 200, merge_b.text
    split_b = await client.put(
        correction_url(edge_b.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_b, expected_revision=1, endpoint='target', reason='split B target'),
    )
    assert split_b.status_code == 200, split_b.text
    assert split_b.json()['revision'] == 2
    assert split_b.json()['history'][0]['source_node_uuid'] == 'inherit-c1'

    original_save_correction = graph_router_module.save_correction
    recorded_calls: list[dict[str, Any]] = []

    def recording_save_correction(repository_arg: Any, **kwargs: Any) -> Any:
        recorded_calls.append(dict(kwargs))
        return original_save_correction(repository_arg, **kwargs)

    monkeypatch.setattr(graph_router_module, 'save_correction', recording_save_correction)
    merge_a = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_a,
            target_uuid='inherit-c1',
            target_edge_uuid=edge_b.uuid,
            reason='merge A source into revised B',
        ),
    )
    assert merge_a.status_code == 200, merge_a.text
    assert recorded_calls[-1]['expected_target_revision'] == 2
    assert recorded_calls[-1]['target_edge_uuid'] == edge_b.uuid
    assert recorded_calls[-1]['merge_document_ids'] == (
        'document-inherit-b',
        'document-inherit-c',
    )
    assert recorded_calls[-1]['merge_alias_uuid'] is None

    admin_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'inherit dependencies'},
    )
    assert admin_search.status_code == 200, admin_search.text
    admin_relations = {relation['uuid']: relation for relation in admin_search.json()['relations']}
    assert admin_relations[edge_a.uuid]['source_node_uuid'] == 'inherit-c1'
    assert admin_relations[edge_a.uuid]['source_name'] == 'Epsilon Inherit'
    assert admin_relations[edge_a.uuid]['raw_evidence_sha256'] == raw_a

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='inherit-reader-ab',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID, 'restricted-books'},
    )
    ab_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'inherit dependencies'},
    )
    assert ab_search.status_code == 200, ab_search.text
    assert {relation['uuid'] for relation in ab_search.json()['relations']} == {edge_d.uuid}
    for forbidden in (
        'Epsilon Inherit',
        'inherit-c1',
        'Gamma Inherit',
        'inherit-b1',
        'Inherit A relation fact',
        'Inherit B relation fact',
    ):
        assert forbidden not in ab_search.text

    set_principal(
        {BusinessRole.REVIEWER},
        subject='inherit-reviewer-abc',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID, 'restricted-books', 'third-corpus'},
    )
    abc_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'inherit dependencies'},
    )
    assert abc_search.status_code == 200, abc_search.text
    abc_relations = {relation['uuid']: relation for relation in abc_search.json()['relations']}
    assert abc_relations[edge_a.uuid]['source_name'] == 'Epsilon Inherit'
    assert abc_relations[edge_a.uuid]['raw_evidence_sha256'] is None
    effective_a = relation_hash(graphiti, store, edge_a, source_node_uuid='inherit-c1')
    assert abc_relations[edge_a.uuid]['evidence_sha256'] == effective_a

    set_principal({BusinessRole.DATA_ADMIN}, subject='inherit-admin')
    document_c.ingest_status = 'processing'
    processing_merge = await client.put(
        correction_url(edge_d.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            relation_hash(graphiti, store, edge_d),
            target_uuid='inherit-c1',
            target_edge_uuid=edge_b.uuid,
            reason='non-completed inherited document must fail',
        ),
    )
    assert processing_merge.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, edge_d.uuid) == []
    document_c.ingest_status = 'completed'
    document_c.corpus_id = ''
    empty_corpus_merge = await client.put(
        correction_url(edge_d.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            relation_hash(graphiti, store, edge_d),
            target_uuid='inherit-c1',
            target_edge_uuid=edge_b.uuid,
            reason='empty corpus inherited document must fail',
        ),
    )
    assert empty_corpus_merge.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, edge_d.uuid) == []
    document_c.corpus_id = 'third-corpus'
    document_c.group_id = OTHER_SCOPE
    wrong_scope_merge = await client.put(
        correction_url(edge_d.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            relation_hash(graphiti, store, edge_d),
            target_uuid='inherit-c1',
            target_edge_uuid=edge_b.uuid,
            reason='inherited document outside graph scope must fail',
        ),
    )
    assert wrong_scope_merge.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, edge_d.uuid) == []

    store.documents.pop('document-inherit-c')
    missing_merge = await client.put(
        correction_url(edge_d.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            relation_hash(graphiti, store, edge_d),
            target_uuid='inherit-c1',
            target_edge_uuid=edge_b.uuid,
            reason='missing inherited document must fail',
        ),
    )
    assert missing_merge.status_code == 409
    assert get_correction_history(repository, GRAPH_SCOPE, edge_d.uuid) == []

    hidden_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'inherit dependencies'},
    )
    assert hidden_search.status_code == 200, hidden_search.text
    hidden_relations = {relation['uuid'] for relation in hidden_search.json()['relations']}
    assert edge_a.uuid not in hidden_relations
    assert edge_b.uuid not in hidden_relations
    assert edge_c.uuid not in hidden_relations
    assert edge_d.uuid in hidden_relations
    assert 'Epsilon Inherit' not in hidden_search.text
    assert 'inherit-c1' not in hidden_search.text
    assert 'Inherit B relation fact' not in hidden_search.text

    set_principal({BusinessRole.REVIEWER}, subject='inherit-missing-reviewer')
    for digest in (raw_b, relation_hash(graphiti, store, edge_b, source_node_uuid='inherit-c1')):
        blocked_review = await client.put(
            review_url(edge_b.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json={
                'status': 'supported',
                'note': 'missing correction dependency must not fall back to raw review',
                'expected_evidence_sha256': digest,
                'expected_correction_revision': 2,
            },
        )
        assert blocked_review.status_code == 409
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge_b.uuid]) == {}


@pytest.mark.asyncio
async def test_restricted_corrected_relation_expands_to_single_visible_candidate(
    client: AsyncClient,
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-visible-a', f'{CORPUS_ID}:document-visible-a:0', 'Visible A source'
    )
    document_b, episode_b = make_source_fixture(
        'document-visible-b',
        f'{CORPUS_ID}:document-visible-b:0',
        'Visible B source',
        corpus_id='restricted-books',
    )
    hidden_edge = make_edge(
        'edge-hidden-candidate',
        [episode_a.uuid],
        source_node_uuid='hidden-a1',
        target_node_uuid='hidden-a2',
        fact='Hidden candidate fact',
    )
    legal_edge = make_edge(
        'edge-legal-candidate',
        [episode_a.uuid],
        source_node_uuid='legal-a1',
        target_node_uuid='legal-a2',
        fact='Legal candidate fact',
    )
    target_edge = make_edge(
        'edge-target-candidate',
        [episode_b.uuid],
        source_node_uuid='target-b1',
        target_node_uuid='target-b2',
        fact='Target candidate fact',
    )
    entities = [
        make_entity('hidden-a1', 'Hidden Alpha'),
        make_entity('hidden-a2', 'Hidden Beta'),
        make_entity('legal-a1', 'Legal Alpha'),
        make_entity('legal-a2', 'Legal Beta'),
        make_entity('target-b1', 'Secret Gamma'),
        make_entity('target-b2', 'Secret Delta'),
    ]
    graphiti, store = configure_api(
        edges=[hidden_edge, legal_edge, target_edge],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    hidden_raw = relation_hash(graphiti, store, hidden_edge)
    merged = await client.put(
        correction_url(hidden_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            hidden_raw,
            target_uuid='target-b1',
            target_edge_uuid=target_edge.uuid,
            reason='hidden cross corpus correction',
        ),
    )
    assert merged.status_code == 200, merged.text

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='single-visible-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'candidate expansion', 'limit': 1},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert [relation['uuid'] for relation in payload['relations']] == [legal_edge.uuid]
    assert payload['relations'][0]['source_name'] == 'Legal Alpha'
    assert payload['relations'][0]['target_name'] == 'Legal Beta'
    assert payload['relations'][0]['raw_evidence_sha256'] is None
    assert {entity['uuid'] for entity in payload['entities']} == {'legal-a1', 'legal-a2'}
    for forbidden in (
        hidden_edge.uuid,
        'Hidden candidate fact',
        'Hidden Alpha',
        'Hidden Beta',
        'Secret Gamma',
        'Secret Delta',
        'target-b1',
        'target-b2',
        target_edge.uuid,
    ):
        assert forbidden not in response.text


@pytest.mark.asyncio
async def test_admin_search_raw_digest_matches_corrections_get_including_stale(
    client: AsyncClient,
) -> None:
    document, episode = make_source_fixture(
        'document-stale-raw', f'{CORPUS_ID}:document-stale-raw:0', 'Stale raw source'
    )
    edge = make_edge(
        'edge-stale-raw',
        [episode.uuid],
        source_node_uuid='stale-entity-1',
        target_node_uuid='stale-entity-2',
        fact='Original stale fact',
    )
    entities = [
        make_entity('stale-entity-1', 'Stale Alpha'),
        make_entity('stale-entity-2', 'Stale Beta'),
    ]
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_hash = relation_hash(graphiti, store, edge)
    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='split before raw digest drift'),
    )
    assert split.status_code == 200, split.text
    effective_hash = relation_hash(
        graphiti, store, edge, source_node_uuid=split.json()['history'][0]['source_node_uuid']
    )

    fresh_get = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    fresh_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'stale raw digest'},
    )
    assert fresh_get.status_code == 200, fresh_get.text
    assert fresh_search.status_code == 200, fresh_search.text
    fresh_relation = fresh_search.json()['relations'][0]
    assert fresh_relation['evidence_sha256'] == effective_hash
    assert fresh_relation['raw_evidence_sha256'] == fresh_get.json()['raw_evidence_sha256']
    assert fresh_relation['raw_evidence_sha256'] == raw_hash

    edge.fact = 'Drifted stale raw fact'
    drifted_raw_hash = relation_hash(graphiti, store, edge)
    drifted_get = await client.get(correction_url(edge.uuid), params={'graph_scope': GRAPH_SCOPE})
    drifted_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'stale raw digest'},
    )
    assert drifted_get.status_code == 200, drifted_get.text
    assert drifted_search.status_code == 200, drifted_search.text
    drifted_relation = drifted_search.json()['relations'][0]
    assert drifted_relation['correction_stale'] is True
    assert drifted_relation['evidence_sha256'] == drifted_raw_hash
    assert drifted_relation['raw_evidence_sha256'] == drifted_get.json()['raw_evidence_sha256']
    assert drifted_relation['raw_evidence_sha256'] == drifted_raw_hash

    set_principal(
        {BusinessRole.REVIEWER},
        subject='stale-raw-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    reviewer_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'stale raw digest'},
    )
    assert reviewer_search.status_code == 200, reviewer_search.text
    assert reviewer_search.json()['relations'][0]['raw_evidence_sha256'] is None


@pytest.mark.asyncio
async def test_non_completed_dependency_blocks_use_but_allows_admin_recovery(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-recovery-a', f'{CORPUS_ID}:document-recovery-a:0', 'Recovery A source'
    )
    document_b, episode_b = make_source_fixture(
        'document-recovery-b',
        f'{CORPUS_ID}:document-recovery-b:0',
        'Recovery B source',
        corpus_id='restricted-books',
    )
    edge_a = make_edge(
        'edge-recovery-a',
        [episode_a.uuid],
        source_node_uuid='recovery-a1',
        target_node_uuid='recovery-a2',
        fact='Recovery A relation fact',
    )
    edge_b = make_edge(
        'edge-recovery-b',
        [episode_b.uuid],
        source_node_uuid='recovery-b1',
        target_node_uuid='recovery-b2',
        fact='Recovery B relation fact',
    )
    entities = [
        make_entity('recovery-a1', 'Recovery Alpha'),
        make_entity('recovery-a2', 'Recovery Beta'),
        make_entity('recovery-b1', 'Recovery Gamma'),
        make_entity('recovery-b2', 'Recovery Delta'),
    ]
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    merged = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_a,
            target_uuid='recovery-b1',
            target_edge_uuid=edge_b.uuid,
            reason='merge before dependency withdrawal',
        ),
    )
    assert merged.status_code == 200, merged.text
    effective_a = relation_hash(graphiti, store, edge_a, source_node_uuid='recovery-b1')

    for status in ('processing', None, 'failed'):
        document_b.ingest_status = status
        hidden_search = await client.get(
            '/api/v1/graph/search',
            params={'graph_scope': GRAPH_SCOPE, 'query': 'recovery dependency'},
        )
        assert hidden_search.status_code == 200, hidden_search.text
        assert hidden_search.json()['relations'] == []
        assert hidden_search.json()['entities'] == []
        for forbidden in ('Recovery Gamma', 'recovery-b1', edge_b.uuid):
            assert forbidden not in hidden_search.text

    document_b.ingest_status = 'processing'
    history_get = await client.get(correction_url(edge_a.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert history_get.status_code == 200, history_get.text
    assert history_get.json()['revision'] == 1
    assert len(history_get.json()['history']) == 1
    assert history_get.json()['raw_evidence_sha256'] == raw_a
    assert 'source_document_ids' not in history_get.text

    for digest in (raw_a, effective_a):
        blocked_review = await client.put(
            review_url(edge_a.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json={
                'status': 'supported',
                'note': 'non-completed dependency cannot be reviewed',
                'expected_evidence_sha256': digest,
                'expected_correction_revision': 1,
            },
        )
        assert blocked_review.status_code == 409
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge_a.uuid]) == {}

    edge_a.fact = 'Drifted recovery A fact'
    drifted_raw_a = relation_hash(graphiti, store, edge_a)
    stale_get = await client.get(correction_url(edge_a.uuid), params={'graph_scope': GRAPH_SCOPE})
    assert stale_get.status_code == 200, stale_get.text
    assert stale_get.json()['raw_evidence_sha256'] == drifted_raw_a
    restore = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': drifted_raw_a,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'stale restore remains reachable for admin recovery',
        },
    )
    assert restore.status_code == 200, restore.text
    assert restore.json()['revision'] == 2
    assert [item['action'] for item in restore.json()['history']] == ['restore', 'merge']
    assert restore.json()['history'][0]['source_node_uuid'] == 'recovery-a1'
    recovered_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'recovery dependency'},
    )
    assert recovered_search.status_code == 200, recovered_search.text
    recovered_relations = {
        relation['uuid']: relation for relation in recovered_search.json()['relations']
    }
    assert recovered_relations[edge_a.uuid]['source_node_uuid'] == 'recovery-a1'
    assert recovered_relations[edge_a.uuid]['source_name'] == 'Recovery Alpha'
    assert recovered_relations[edge_a.uuid]['raw_evidence_sha256'] == drifted_raw_a


@pytest.mark.asyncio
async def test_review_requires_current_correction_revision_after_digest_round_trip(
    client: AsyncClient,
    repository: BusinessRepository,
) -> None:
    document, episode = make_source_fixture(
        'document-review-roundtrip',
        f'{CORPUS_ID}:document-review-roundtrip:0',
        'Round trip review source excerpt',
    )
    edge = make_edge(
        'edge-review-roundtrip',
        [episode.uuid],
        source_node_uuid='roundtrip-source',
        target_node_uuid='roundtrip-target',
    )
    graphiti, store = configure_api(
        edges=[edge],
        episodes=[episode],
        documents=[document],
        roles={BusinessRole.REVIEWER},
        subject='roundtrip-reviewer',
    )
    raw_hash = relation_hash(graphiti, store, edge)
    baseline = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'review at revision zero',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 0,
        },
    )
    assert baseline.status_code == 200, baseline.text
    assert baseline.json()['correction_revision'] == 0

    invalid_payloads: list[dict[str, Any]] = [
        {
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': raw_hash,
        },
        {
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': -1,
        },
        {
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': '0',
        },
        {
            'status': 'supported',
            'note': '',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': True,
        },
    ]
    for payload in invalid_payloads:
        response = await client.put(
            review_url(edge.uuid),
            params={'graph_scope': GRAPH_SCOPE},
            json=payload,
        )
        assert response.status_code == 422, (payload, response.text)

    set_principal({BusinessRole.DATA_ADMIN}, subject='roundtrip-admin')
    split = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=split_payload(raw_hash, reason='split before digest round trip'),
    )
    assert split.status_code == 200, split.text
    restored = await client.put(
        correction_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 1,
            'expected_raw_evidence_sha256': raw_hash,
            'action': 'restore',
            'endpoint': 'source',
            'reason': 'restore digest and revision round trip',
        },
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()['revision'] == 2
    assert [item['action'] for item in restored.json()['history']] == ['restore', 'split']
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid]) == {}

    set_principal(
        {BusinessRole.REVIEWER},
        subject='roundtrip-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'round trip review'},
    )
    assert search.status_code == 200, search.text
    relation = search.json()['relations'][0]
    assert relation['correction_revision'] == 2
    assert relation['evidence_sha256'] == raw_hash
    assert relation['evidence_review'] is None

    review_events_before = repository._connection.execute(
        "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
    ).fetchone()[0]
    stale_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'stale revision must not reuse restored digest',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 0,
        },
    )
    assert stale_review.status_code == 409
    assert 'correction changed' in stale_review.json()['detail']
    assert repository.get_graph_relation_reviews(GRAPH_SCOPE, [edge.uuid]) == {}
    assert (
        repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'graph_relation_reviewed'"
        ).fetchone()[0]
        == review_events_before
    )

    fresh_review = await client.put(
        review_url(edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'status': 'supported',
            'note': 'review at restored revision',
            'expected_evidence_sha256': raw_hash,
            'expected_correction_revision': 2,
        },
    )
    assert fresh_review.status_code == 200, fresh_review.text
    fresh = fresh_review.json()
    assert fresh['correction_revision'] == 2
    assert fresh['stale'] is False
    assert [item['note'] for item in fresh['history']] == [
        'review at restored revision',
        'review at revision zero',
    ]
    assert [item['correction_revision'] for item in fresh['history']] == [2, 0]
    assert fresh['history'][0]['stale'] is False
    assert fresh['history'][1]['stale'] is True
    assert fresh['history'][1]['evidence_sha256'] == raw_hash

    refreshed_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'round trip review'},
    )
    assert refreshed_search.status_code == 200, refreshed_search.text
    evidence_review = refreshed_search.json()['relations'][0]['evidence_review']
    assert evidence_review['correction_revision'] == 2
    assert evidence_review['stale'] is False
    assert evidence_review['history'][1]['correction_revision'] == 0
    assert evidence_review['history'][1]['stale'] is True
    review_audit = repository._connection.execute(
        "SELECT details_json FROM audit_events WHERE action = 'graph_relation_reviewed' "
        'ORDER BY event_id DESC LIMIT 1'
    ).fetchone()
    assert json.loads(review_audit['details_json'])['correction_revision'] == 2
