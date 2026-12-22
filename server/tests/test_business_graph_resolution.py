from __future__ import annotations

import hashlib
import sys
import types
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.documents import SourceLocator
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.graphiti import AddEpisodeResults
from graphiti_core.ingestion.change_set import (
    AddEpisodesToEdge,
    ChangeSet,
    EndEdge,
    SetEdgeAttributes,
)
from graphiti_core.ingestion.config import ConcurrentIngestionConfig
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from httpx import ASGITransport, AsyncClient

from graph_service import zep_graphiti
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_resolution import (
    BUSINESS_GRAPH_ENDED_EDGES_KEY,
    BUSINESS_GRAPH_RESOLUTION_KEY,
    GraphEndedEdgesRecord,
    read_business_graph_ended_edges,
    read_business_graph_resolution,
    record_business_graph_resolution,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import Settings
from graph_service.zep_graphiti import get_graphiti

T0 = datetime(2026, 1, 1, tzinfo=UTC)
GRAPH_SCOPE = 'public-books-graph'
DOCUMENT_ID = 'document-1'
CHUNK_ID = 'public-books:document-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'a' * 64
CHUNK_TEXT = 'SECRET SOURCE TEXT that must never be persisted in a decision record'
CHUNK_HASH = hashlib.sha256(CHUNK_TEXT.encode()).hexdigest()
PAGE_START = 7
PAGE_END = 8
SECRET = 'SECRET_VALUE_DO_NOT_LEAK'


def business_metadata(**changes: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        'document_id': DOCUMENT_ID,
        'chunk_id': CHUNK_ID,
        'business_ingestion_status': 'processing',
        'parser_version': 'test-parser-v1',
        'chunking_strategy_version': 'test-chunker-v1',
        'ingest_job_id': 'ingest-job-1',
        'unrelated_note': SECRET,
    }
    metadata.update(changes)
    return metadata


def make_episode(
    *,
    uuid: str = 'episode-1',
    group_id: str = GRAPH_SCOPE,
    metadata: dict[str, Any] | None = None,
) -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name=f'{SECRET} episode name',
        group_id=group_id,
        source=EpisodeType.text,
        source_description='test',
        content=CHUNK_TEXT,
        valid_at=T0,
        created_at=T0,
        episode_metadata=metadata,
    )


def make_entity(uuid: str, *, group_id: str = GRAPH_SCOPE) -> EntityNode:
    return EntityNode(
        uuid=uuid,
        name=f'{SECRET} entity name',
        group_id=group_id,
        labels=['Entity'],
        attributes={'secret_attribute': SECRET},
        created_at=T0,
    )


def make_created_edge(
    uuid: str,
    episodes: list[str],
    *,
    group_id: str = GRAPH_SCOPE,
) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        group_id=group_id,
        source_node_uuid='node-a',
        target_node_uuid='node-b',
        name='CONNECTS_TO',
        fact=f'{SECRET} relation fact',
        episodes=episodes,
        created_at=T0,
    )


def make_change_set(
    *,
    episodes: list[EpisodicNode],
    group_id: str = GRAPH_SCOPE,
    create_nodes: list[EntityNode] | None = None,
    create_edges: list[EntityEdge] | None = None,
    operations: list[Any] | None = None,
    node_uuids: list[str] | None = None,
    seen_node_candidates: dict[str, list[str]] | None = None,
    node_resolutions: dict[str, str] | None = None,
) -> ChangeSet:
    return ChangeSet(
        group_id=group_id,
        unit_id='unit-1',
        seq=1,
        snapshot_seq=0,
        analysis_started_at=1.0,
        episodes=episodes,
        create_nodes=create_nodes or [],
        create_edges=create_edges or [],
        operations=operations or [],
        node_uuids=node_uuids or [],
        seen_node_candidates=seen_node_candidates or {},
        node_resolutions=node_resolutions or {},
    )


def metadata_without_resolution(episode: EpisodicNode) -> dict[str, Any]:
    return {
        key: value
        for key, value in (episode.episode_metadata or {}).items()
        if key != BUSINESS_GRAPH_RESOLUTION_KEY
    }


@pytest.mark.asyncio
async def test_before_commit_write_records_compact_business_resolution_decisions() -> None:
    episode = make_episode(metadata=business_metadata())
    created = make_created_edge('edge-created', [episode.uuid])
    change_set = make_change_set(
        episodes=[episode],
        create_nodes=[
            make_entity('final-retained'),
            make_entity('final-merged'),
        ],
        create_edges=[
            created,
            make_created_edge('edge-other-episode', ['episode-other']),
            make_created_edge('edge-foreign-scope', [episode.uuid], group_id='other-graph'),
        ],
        operations=[
            AddEpisodesToEdge(
                edge_uuid='edge-reused',
                episode_uuids=[episode.uuid, 'episode-other'],
            ),
            AddEpisodesToEdge(edge_uuid='edge-reused-other', episode_uuids=['episode-other']),
            AddEpisodesToEdge(edge_uuid='edge-created', episode_uuids=[episode.uuid]),
            EndEdge(edge_uuid='edge-ended', invalid_at=T0, expired_at=T0),
            SetEdgeAttributes(
                edge_uuid='edge-attributes',
                base_attributes={'k': 'old'},
                attributes={'k': 'new'},
            ),
        ],
        node_uuids=['final-retained', 'final-merged'],
        node_resolutions={
            'extracted-retained': 'final-retained',
            'extracted-merged': 'final-merged',
        },
        seen_node_candidates={
            'extracted-retained': [],
            'extracted-merged': ['candidate-b', 'candidate-a', 'candidate-b', 'candidate-a'],
        },
    )

    updated = await record_business_graph_resolution(change_set)

    assert updated is not change_set
    assert BUSINESS_GRAPH_RESOLUTION_KEY not in (episode.episode_metadata or {})
    metadata = updated.episodes[0].episode_metadata
    assert metadata is not None
    assert {
        key: value for key, value in metadata.items() if key != BUSINESS_GRAPH_RESOLUTION_KEY
    } == business_metadata()
    assert metadata['business_ingestion_status'] == 'processing'
    record = metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
    assert record == {
        'version': 1,
        'entities': [
            {
                'extracted_uuid': 'extracted-retained',
                'resolved_uuid': 'final-retained',
                'candidate_uuids': [],
            },
            {
                'extracted_uuid': 'extracted-merged',
                'resolved_uuid': 'final-merged',
                'candidate_uuids': ['candidate-b', 'candidate-a'],
            },
        ],
        'relations': [
            {'edge_uuid': 'edge-created', 'action': 'created'},
            {'edge_uuid': 'edge-reused', 'action': 'reused'},
        ],
    }
    serialized_record = str(record)
    assert SECRET not in serialized_record
    assert 'entity name' not in serialized_record
    assert 'relation fact' not in serialized_record


@pytest.mark.asyncio
async def test_before_commit_write_keeps_only_final_valid_entity_decisions() -> None:
    episode = make_episode(metadata=business_metadata())
    change_set = make_change_set(
        episodes=[episode],
        create_nodes=[
            make_entity('final-valid'),
            make_entity('foreign-node', group_id='other-graph'),
        ],
        node_uuids=['final-valid'],
        node_resolutions={
            'extracted-valid': 'final-valid',
            'extracted-stale': 'final-missing',
            'extracted-foreign': 'foreign-node',
        },
        seen_node_candidates={'extracted-valid': ['candidate-1', 'candidate-1']},
    )

    updated = await record_business_graph_resolution(change_set)

    record = (updated.episodes[0].episode_metadata or {})[BUSINESS_GRAPH_RESOLUTION_KEY]
    assert record['entities'] == [
        {
            'extracted_uuid': 'extracted-valid',
            'resolved_uuid': 'final-valid',
            'candidate_uuids': ['candidate-1'],
        }
    ]


@pytest.mark.asyncio
async def test_before_commit_write_skips_batch_cross_scope_and_non_business_episodes() -> None:
    first = make_episode(uuid='episode-1', metadata=business_metadata())
    second = make_episode(
        uuid='episode-2',
        metadata=business_metadata(chunk_id='public-books:document-1:1'),
    )
    cases = [
        make_change_set(episodes=[first, second]),
        make_change_set(
            episodes=[make_episode(metadata=business_metadata(document_id=None))],
        ),
        make_change_set(
            episodes=[make_episode(metadata=business_metadata(chunk_id=''))],
        ),
        make_change_set(
            episodes=[
                make_episode(metadata=business_metadata(business_ingestion_status='completed'))
            ]
        ),
        make_change_set(episodes=[make_episode(metadata=None)]),
        make_change_set(
            episodes=[make_episode(metadata=business_metadata(), group_id='other-graph')],
            group_id=GRAPH_SCOPE,
        ),
    ]

    for change_set in cases:
        updated = await record_business_graph_resolution(change_set)

        assert updated is change_set
        assert all(
            BUSINESS_GRAPH_RESOLUTION_KEY not in (episode.episode_metadata or {})
            for episode in updated.episodes
        )


@pytest.mark.asyncio
async def test_before_commit_write_round_trip_is_idempotent_and_survives_final_save() -> None:
    episode = make_episode(metadata=business_metadata())
    change_set = make_change_set(
        episodes=[episode],
        create_edges=[make_created_edge('edge-created', [episode.uuid])],
        node_uuids=['final-valid'],
        node_resolutions={'extracted-valid': 'final-valid'},
        seen_node_candidates={'extracted-valid': ['candidate-1']},
    )

    first = await record_business_graph_resolution(change_set)
    second = await record_business_graph_resolution(first)
    first_metadata = first.episodes[0].episode_metadata
    assert first_metadata is not None
    first_record = first_metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
    second_metadata = second.episodes[0].episode_metadata
    assert second_metadata is not None
    assert second_metadata[BUSINESS_GRAPH_RESOLUTION_KEY] == first_record

    restored = ChangeSet.from_bytes(first.to_bytes())
    assert restored.node_resolutions == {'extracted-valid': 'final-valid'}
    restored_metadata = restored.episodes[0].episode_metadata
    assert restored_metadata is not None
    restored_record = restored_metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
    assert restored_record == first_record
    assert read_business_graph_resolution(restored_metadata) is not None

    final_results = AddEpisodeResults(
        episode=restored.episodes[0],
        episodic_edges=[],
        nodes=[],
        edges=[],
        communities=[],
        community_edges=[],
    )
    completion_metadata = {
        **(final_results.episode.episode_metadata or {}),
        'document_id': DOCUMENT_ID,
        'chunk_id': CHUNK_ID,
        'business_ingestion_status': 'completed',
    }
    assert completion_metadata[BUSINESS_GRAPH_RESOLUTION_KEY] == first_record


@pytest.mark.asyncio
async def test_before_commit_write_records_minimal_internal_end_marker_only_for_unowned_ends() -> (
    None
):
    episode = make_episode(metadata=business_metadata())
    episode.entity_edges = [
        'edge-ended',
        'edge-ended-no-invalid',
        'edge-created',
        'edge-reused',
    ]
    invalid_at = datetime(2026, 1, 2, tzinfo=UTC)
    expired_at = datetime(2026, 1, 3, tzinfo=UTC)
    change_set = make_change_set(
        episodes=[episode],
        create_edges=[make_created_edge('edge-created', [episode.uuid])],
        operations=[
            EndEdge(
                edge_uuid='edge-ended',
                invalid_at=invalid_at,
                expired_at=expired_at,
                only_if_open=False,
            ),
            EndEdge(
                edge_uuid='edge-ended-no-invalid',
                invalid_at=None,
                expired_at=expired_at,
                only_if_open=False,
            ),
            EndEdge(edge_uuid='edge-created', invalid_at=invalid_at, expired_at=expired_at),
            EndEdge(edge_uuid='edge-reused', invalid_at=invalid_at, expired_at=expired_at),
            AddEpisodesToEdge(edge_uuid='edge-reused', episode_uuids=[episode.uuid]),
            EndEdge(edge_uuid='edge-not-listed', invalid_at=invalid_at, expired_at=expired_at),
        ],
    )

    updated = await record_business_graph_resolution(change_set)

    metadata = updated.episodes[0].episode_metadata
    assert metadata is not None
    assert set(metadata) == set(business_metadata()) | {
        BUSINESS_GRAPH_RESOLUTION_KEY,
        BUSINESS_GRAPH_ENDED_EDGES_KEY,
    }
    marker = metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY]
    assert set(marker) == {'version', 'ended_edges'}
    assert marker['version'] == 1
    assert [entry['edge_uuid'] for entry in marker['ended_edges']] == [
        'edge-ended',
        'edge-ended-no-invalid',
    ]
    assert all(
        set(entry) == {'edge_uuid', 'invalid_at', 'expired_at'} for entry in marker['ended_edges']
    )
    parsed = read_business_graph_ended_edges(metadata)
    assert isinstance(parsed, GraphEndedEdgesRecord)
    assert parsed.ended_edges[0].invalid_at == invalid_at
    assert parsed.ended_edges[0].expired_at == expired_at
    assert parsed.ended_edges[1].invalid_at is None
    serialized = str(marker)
    assert SECRET not in serialized
    assert CHUNK_TEXT not in serialized
    assert 'entity name' not in serialized
    assert 'relation fact' not in serialized
    resolution = read_business_graph_resolution(metadata)
    assert resolution is not None
    assert [(relation.edge_uuid, relation.action) for relation in resolution.relations] == [
        ('edge-created', 'created'),
        ('edge-reused', 'reused'),
    ]


@pytest.mark.asyncio
async def test_before_commit_write_omits_internal_end_marker_without_unowned_end() -> None:
    expired_at = datetime(2026, 1, 3, tzinfo=UTC)
    episode = make_episode(uuid='episode-no-end', metadata=business_metadata())
    no_end = make_change_set(episodes=[episode])
    unlisted_episode = make_episode(
        uuid='episode-unlisted', metadata=business_metadata(chunk_id='chunk-unlisted')
    )
    unlisted = make_change_set(
        episodes=[unlisted_episode],
        operations=[EndEdge(edge_uuid='edge-not-listed', expired_at=expired_at)],
    )
    created_episode = make_episode(
        uuid='episode-created', metadata=business_metadata(chunk_id='chunk-created')
    )
    created_episode.entity_edges = ['edge-created']
    created = make_change_set(
        episodes=[created_episode],
        create_edges=[make_created_edge('edge-created', [created_episode.uuid])],
        operations=[EndEdge(edge_uuid='edge-created', expired_at=expired_at)],
    )
    reused_episode = make_episode(
        uuid='episode-reused', metadata=business_metadata(chunk_id='chunk-reused')
    )
    reused_episode.entity_edges = ['edge-reused']
    reused = make_change_set(
        episodes=[reused_episode],
        operations=[
            EndEdge(edge_uuid='edge-reused', expired_at=expired_at),
            AddEpisodesToEdge(edge_uuid='edge-reused', episode_uuids=[reused_episode.uuid]),
        ],
    )

    for change_set in (no_end, unlisted, created, reused):
        updated = await record_business_graph_resolution(change_set)
        metadata = updated.episodes[0].episode_metadata
        assert metadata is not None
        assert BUSINESS_GRAPH_RESOLUTION_KEY in metadata
        assert BUSINESS_GRAPH_ENDED_EDGES_KEY not in metadata

    other_episode_return = make_episode(
        uuid='episode-other-return', metadata=business_metadata(chunk_id='chunk-other-return')
    )
    other_episode_return.entity_edges = ['edge-ended-other']
    other_reused = make_change_set(
        episodes=[other_episode_return],
        operations=[
            AddEpisodesToEdge(edge_uuid='edge-ended-other', episode_uuids=['another-episode']),
            EndEdge(edge_uuid='edge-ended-other', expired_at=expired_at),
        ],
    )
    updated_other = await record_business_graph_resolution(other_reused)
    marker = (updated_other.episodes[0].episode_metadata or {})[BUSINESS_GRAPH_ENDED_EDGES_KEY]
    assert [entry['edge_uuid'] for entry in marker['ended_edges']] == ['edge-ended-other']


@pytest.mark.asyncio
async def test_before_commit_write_internal_end_marker_round_trip_is_idempotent() -> None:
    episode = make_episode(metadata=business_metadata())
    episode.entity_edges = ['edge-ended']
    invalid_at = datetime(2026, 1, 2, tzinfo=UTC)
    expired_at = datetime(2026, 1, 3, tzinfo=UTC)
    change_set = make_change_set(
        episodes=[episode],
        operations=[
            EndEdge(
                edge_uuid='edge-ended',
                invalid_at=invalid_at,
                expired_at=expired_at,
                only_if_open=False,
            )
        ],
    )

    first = await record_business_graph_resolution(change_set)
    second = await record_business_graph_resolution(first)
    first_metadata = first.episodes[0].episode_metadata
    second_metadata = second.episodes[0].episode_metadata
    assert first_metadata is not None
    assert second_metadata is not None
    assert (
        second_metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY]
        == first_metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY]
    )
    restored = ChangeSet.from_bytes(first.to_bytes())
    restored_metadata = restored.episodes[0].episode_metadata
    assert restored_metadata is not None
    assert (
        restored_metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
        == first_metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
    )
    assert (
        restored_metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY]
        == first_metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY]
    )
    assert read_business_graph_ended_edges(restored_metadata) is not None


def _make_settings(tmp_path: Path, backend: str) -> Settings:
    return Settings.model_construct(
        embedding_model_id='embed-model',
        embedding_api_key='test-key',
        embedding_base_url='https://embedding.example/v1',
        graphiti_embedding_model='unused',
        graphiti_embedding_cache_path=str(tmp_path),
        db_backend=backend,
        business_database_path=str(tmp_path / 'business.db'),
        business_graph_ingestion_state_path=None,
        business_graph_ingestion_window=3,
        neo4j_uri='bolt://neo4j.example:7687',
        neo4j_user='neo4j',
        neo4j_password='test-password',
        falkordb_host='falkordb.example',
        falkordb_port=6379,
        falkordb_database='default_db',
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        model_name='test-model',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['neo4j', 'falkordb'])
async def test_both_graphite_backends_install_resolution_before_commit_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    class CapturingGraphiti:
        def __init__(self, **kwargs: Any) -> None:
            self.concurrent_ingestion = kwargs['concurrent_ingestion']

    if backend == 'falkordb':
        fake_module = types.ModuleType('graphiti_core.driver.falkordb_driver')
        fake_module.FalkorDriver = lambda **_kwargs: object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, 'graphiti_core.driver.falkordb_driver', fake_module)

    monkeypatch.setattr(zep_graphiti, 'OpenAICompatibleEmbedder', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'OpenAIRerankerClient', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, '_create_llm_runtime', lambda _settings, **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'ZepGraphiti', CapturingGraphiti)

    client = zep_graphiti._create_graphiti_client(_make_settings(tmp_path, backend))
    config = client.concurrent_ingestion
    assert isinstance(config, ConcurrentIngestionConfig)
    assert config.before_commit_write is record_business_graph_resolution
    await config.get_state_store().close()


class FakeResolutionDocumentStore:
    def __init__(self) -> None:
        self.graph_scope = GRAPH_SCOPE
        self.corpus_id = 'public-books'
        self.document_overrides: dict[str, Any] = {}
        self.chunk_overrides: dict[str, Any] = {}
        self.document_present = True

    def get(self, document_id: str) -> SimpleNamespace | None:
        if not self.document_present or document_id != DOCUMENT_ID:
            return None
        chunk = SimpleNamespace(
            chunk_id=CHUNK_ID,
            document_id=DOCUMENT_ID,
            corpus_id=self.corpus_id,
            group_id=self.graph_scope,
            text=CHUNK_TEXT,
            text_sha256=CHUNK_HASH,
            page_start=PAGE_START,
            page_end=PAGE_END,
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=1,
                    page_start=PAGE_START,
                    page_end=PAGE_END,
                ),
            ),
            parser_version='test-parser-v1',
            enrichment_model_ids=(),
            **self.chunk_overrides,
        )
        document: dict[str, Any] = {
            'document_id': DOCUMENT_ID,
            'group_id': self.graph_scope,
            'corpus_id': self.corpus_id,
            'title': f'{SECRET} document title',
            'file_name': f'{SECRET}-manual.pdf',
            'file_sha256': FILE_HASH,
            'source_format': 'pdf',
            'page_count': PAGE_END,
            'ingest_status': 'completed',
            'chunks': [chunk],
        }
        document.update(self.document_overrides)
        return SimpleNamespace(**document)


class FakeResolutionGraphiti:
    def __init__(
        self,
        episode: SimpleNamespace | None,
        *,
        fail: bool = False,
    ) -> None:
        self.episode = episode
        self.fail = fail
        self.get_calls: list[tuple[str, str]] = []
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(get_by_uuid=self.get_episode),
        )

    async def get_episode(self, episode_id: str, graph_scope: str) -> SimpleNamespace:
        self.get_calls.append((episode_id, graph_scope))
        if self.fail:
            raise RuntimeError(f'{SECRET} graph failure')
        if self.episode is None:
            raise NodeNotFoundError(episode_id)
        return self.episode


_DEFAULT = object()


def make_verified_episode(
    *,
    resolution: Any = _DEFAULT,
    metadata_changes: dict[str, Any] | None = None,
    include_resolution: bool = True,
) -> SimpleNamespace:
    metadata: dict[str, Any] = {
        'document_id': DOCUMENT_ID,
        'file_sha256': FILE_HASH,
        'chunk_id': CHUNK_ID,
        'page_start': PAGE_START,
        'page_end': PAGE_END,
        'parser_version': 'test-parser-v1',
        'enrichment_model_ids': [],
        'business_ingestion_status': 'completed',
        'ingest_job_id': 'ingest-job-1',
        'unrelated_metadata': SECRET,
    }
    if metadata_changes:
        metadata.update(metadata_changes)
    if include_resolution:
        metadata[BUSINESS_GRAPH_RESOLUTION_KEY] = (
            {
                'version': 1,
                'entities': [
                    {
                        'extracted_uuid': 'extracted-1',
                        'resolved_uuid': 'resolved-1',
                        'candidate_uuids': ['candidate-b', 'candidate-a'],
                    }
                ],
                'relations': [
                    {'edge_uuid': 'edge-created', 'action': 'created'},
                    {'edge_uuid': 'edge-reused', 'action': 'reused'},
                ],
            }
            if resolution is _DEFAULT
            else resolution
        )
    return SimpleNamespace(
        uuid=EPISODE_ID,
        group_id=GRAPH_SCOPE,
        episode_metadata=metadata,
        content=CHUNK_TEXT,
    )


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def api_client(repository) -> AsyncIterator[AsyncClient]:
    document_store = FakeResolutionDocumentStore()
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin',
        roles={BusinessRole.DATA_ADMIN},
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        yield client
    for dependency in (
        get_business_repository,
        get_document_store,
        get_business_principal,
        get_graphiti,
    ):
        app.dependency_overrides.pop(dependency, None)


@pytest.mark.asyncio
async def test_resolution_endpoint_returns_whitelisted_record_without_source_text(
    api_client: AsyncClient,
) -> None:
    graphiti = FakeResolutionGraphiti(make_verified_episode())
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        'episode_id': EPISODE_ID,
        'document_id': DOCUMENT_ID,
        'chunk_id': CHUNK_ID,
        'available': True,
        'entities': [
            {
                'extracted_uuid': 'extracted-1',
                'resolved_uuid': 'resolved-1',
                'candidate_uuids': ['candidate-b', 'candidate-a'],
            }
        ],
        'relations': [
            {'edge_uuid': 'edge-created', 'action': 'created'},
            {'edge_uuid': 'edge-reused', 'action': 'reused'},
        ],
    }
    assert graphiti.get_calls == [(EPISODE_ID, GRAPH_SCOPE)]
    assert SECRET not in response.text
    assert 'SECRET SOURCE TEXT' not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_keeps_public_contract_with_internal_end_marker(
    api_client: AsyncClient,
) -> None:
    graphiti = FakeResolutionGraphiti(
        make_verified_episode(
            metadata_changes={
                BUSINESS_GRAPH_ENDED_EDGES_KEY: {
                    'version': 1,
                    'ended_edges': [
                        {
                            'edge_uuid': 'SECRET-INTERNAL-END-EDGE',
                            'invalid_at': '2026-01-02T00:00:00Z',
                            'expired_at': '2026-01-03T00:00:00Z',
                        }
                    ],
                }
            }
        )
    )
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['available'] is True
    assert payload['relations'] == [
        {'edge_uuid': 'edge-created', 'action': 'created'},
        {'edge_uuid': 'edge-reused', 'action': 'reused'},
    ]
    assert BUSINESS_GRAPH_ENDED_EDGES_KEY not in response.text
    assert 'SECRET-INTERNAL-END-EDGE' not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_returns_unavailable_for_legacy_episode(
    api_client: AsyncClient,
) -> None:
    graphiti = FakeResolutionGraphiti(make_verified_episode(include_resolution=False))
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        'episode_id': EPISODE_ID,
        'document_id': DOCUMENT_ID,
        'chunk_id': CHUNK_ID,
        'available': False,
        'entities': [],
        'relations': [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'role',
    [BusinessRole.READ_ONLY, BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER],
)
async def test_resolution_endpoint_requires_admin_before_graph_access(
    api_client: AsyncClient, role: BusinessRole
) -> None:
    graphiti = FakeResolutionGraphiti(make_verified_episode())

    def fail_graph_access() -> Any:
        raise AssertionError('graph dependency must not be resolved before the role check')

    app.dependency_overrides[get_graphiti] = fail_graph_access
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='limited-user',
        roles={role},
        graph_scopes={GRAPH_SCOPE},
    )

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 403
    assert graphiti.get_calls == []
    assert SECRET not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_rejects_episode_outside_requested_scope(
    api_client: AsyncClient,
) -> None:
    episode = make_verified_episode()
    episode.group_id = 'other-graph'
    graphiti = FakeResolutionGraphiti(episode)
    app.dependency_overrides[get_graphiti] = lambda: graphiti

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 404
    assert response.json() == {'detail': 'graph episode not found'}
    assert SECRET not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_rejects_uuid_mismatch_and_unavailable_source(
    api_client: AsyncClient,
) -> None:
    mismatched = make_verified_episode()
    mismatched.uuid = 'different-episode'
    graphiti = FakeResolutionGraphiti(mismatched)
    app.dependency_overrides[get_graphiti] = lambda: graphiti
    mismatch = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert mismatch.status_code == 404

    cases = [
        make_verified_episode(metadata_changes={'business_ingestion_status': 'processing'}),
        make_verified_episode(metadata_changes={'document_id': None}),
        make_verified_episode(metadata_changes={'chunk_id': 'missing-chunk'}),
    ]
    for episode in cases:
        graphiti = FakeResolutionGraphiti(episode)
        app.dependency_overrides[get_graphiti] = lambda current=graphiti: current
        response = await api_client.get(
            f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
            params={'graph_scope': GRAPH_SCOPE},
        )
        assert response.status_code == 409
        assert response.json() == {'detail': 'graph episode source is unavailable'}
        assert SECRET not in response.text
        assert DOCUMENT_ID not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_rejects_source_in_another_graph_scope(
    api_client: AsyncClient,
) -> None:
    store = FakeResolutionDocumentStore()
    store.document_overrides['group_id'] = 'other-graph'
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_graphiti] = lambda: FakeResolutionGraphiti(make_verified_episode())

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 409
    assert response.json() == {'detail': 'graph episode source is unavailable'}
    assert SECRET not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'resolution',
    [
        'corrupt',
        None,
        {},
        {'entities': [], 'relations': []},
        {'version': 1, 'relations': []},
        {'version': 1, 'entities': []},
        {'version': 2, 'entities': [], 'relations': []},
        {'version': True, 'entities': [], 'relations': []},
        {'version': 1.0, 'entities': [], 'relations': []},
        {'schema_version': 1, 'entities': [], 'relations': []},
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': 'SECRET-EXTRACTED',
                    'resolved_uuid': 'SECRET-RESOLVED',
                    'candidate_uuids': [],
                    'extra': 'SECRET-EXTRA',
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [],
            'relations': [{'edge_uuid': 'SECRET-EDGE', 'action': 'deleted'}],
        },
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': 'SECRET-EXTRACTED',
                    'resolved_uuid': 'SECRET-RESOLVED',
                    'candidate_uuids': ['SECRET-CANDIDATE', 'SECRET-CANDIDATE'],
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': 'SECRET-EXTRACTED',
                    'resolved_uuid': 'SECRET-RESOLVED',
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': '   ',
                    'resolved_uuid': 'SECRET-RESOLVED',
                    'candidate_uuids': [],
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': 'SECRET-EXTRACTED',
                    'resolved_uuid': '   ',
                    'candidate_uuids': [],
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [
                {
                    'extracted_uuid': 'SECRET-EXTRACTED',
                    'resolved_uuid': 'SECRET-RESOLVED',
                    'candidate_uuids': ['   '],
                }
            ],
            'relations': [],
        },
        {
            'version': 1,
            'entities': [],
            'relations': [{'edge_uuid': '   ', 'action': 'created'}],
        },
    ],
)
async def test_resolution_endpoint_fails_closed_without_leaking_corrupt_records(
    api_client: AsyncClient, resolution: Any
) -> None:
    app.dependency_overrides[get_graphiti] = lambda: FakeResolutionGraphiti(
        make_verified_episode(resolution=resolution)
    )

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 409
    assert response.json() == {'detail': 'graph episode resolution record is invalid'}
    for value in (
        SECRET,
        'SECRET-EXTRACTED',
        'SECRET-RESOLVED',
        'SECRET-CANDIDATE',
        'SECRET-EDGE',
        'SECRET-EXTRA',
        DOCUMENT_ID,
        CHUNK_ID,
        EPISODE_ID,
    ):
        assert value not in response.text


@pytest.mark.asyncio
async def test_resolution_endpoint_does_not_mutate_review_or_sample_records(
    api_client: AsyncClient, repository: BusinessRepository
) -> None:
    app.dependency_overrides[get_graphiti] = lambda: FakeResolutionGraphiti(make_verified_episode())
    before = {
        table: repository._connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        for table in ('graph_relation_reviews', 'dataset_samples')
    }

    response = await api_client.get(
        f'/api/v1/graph/episodes/{EPISODE_ID}/resolution',
        params={'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 200
    after = {
        table: repository._connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        for table in ('graph_relation_reviews', 'dataset_samples')
    }
    assert after == before
