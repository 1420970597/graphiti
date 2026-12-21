from __future__ import annotations

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from typing import cast

import pytest
from business_core.documents import DocumentChunk, SourceLocator
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.ingestion.change_set import ChangeSet, EndEdge
from graphiti_core.nodes import EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.business.graph_ingestion import (
    GraphIngestionStateAmbiguousError,
    ingest_document_chunk,
)
from graph_service.business.graph_resolution import (
    BUSINESS_GRAPH_ENDED_EDGES_KEY,
    BUSINESS_GRAPH_RESOLUTION_KEY,
    read_business_graph_ended_edges,
    record_business_graph_resolution,
)
from graph_service.zep_graphiti import ZepGraphiti

GROUP_ID = 'public-books-graph'
CHUNK_ID = 'public-books:public-book-1:0'
T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(days=1)
T2 = T0 + timedelta(days=2)


class HookEpisodeStore:
    def __init__(self) -> None:
        self.episodes: dict[str, EpisodicNode] = {}

    async def get_by_uuid(self, episode_id: str, group_id: str) -> EpisodicNode:
        episode = self.episodes.get(episode_id)
        if episode is None or episode.group_id != group_id:
            raise NodeNotFoundError(episode_id)
        return episode.model_copy(deep=True)

    async def save(self, episode: EpisodicNode) -> None:
        self.episodes[episode.uuid] = episode.model_copy(deep=True)


class HookFaultDriver:
    def __init__(self, graphiti: HookFaultGraphiti) -> None:
        self.graphiti = graphiti

    async def execute_query(self, query: str, **parameters):
        if self.graphiti.fail_reads:
            raise RuntimeError('durable fact probe unavailable')
        if 'MENTIONS' in query:
            episode_uuid = parameters['episode_uuid']
            group_id = parameters['group_id']
            records = []
            for edge in self.graphiti.mentions.values():
                if edge.source_node_uuid != episode_uuid or edge.group_id != group_id:
                    continue
                records.append(
                    {
                        'entity_uuid': edge.target_node_uuid,
                        'mention_group_id': edge.group_id,
                        'entity_group_id': self.graphiti.entities[edge.target_node_uuid].group_id,
                    }
                )
            return records[:1], None, None
        if 'RELATES_TO' in query:
            edge_uuids = set(parameters['edge_uuids'])
            group_id = parameters['group_id']
            enforce_group = 'edge.group_id = $group_id' in query
            enforce_episode = '$episode_uuid IN edge.episodes' in query
            episode_uuid = parameters.get('episode_uuid')
            if 'edge.expired_at AS expired_at' in query:
                records = []
                for edge in self.graphiti.relations.values():
                    if edge.uuid not in edge_uuids:
                        continue
                    if enforce_group and edge.group_id != group_id:
                        continue
                    records.append(
                        {
                            'edge_uuid': edge.uuid,
                            'edge_group_id': edge.group_id,
                            'invalid_at': edge.invalid_at,
                            'expired_at': edge.expired_at,
                        }
                    )
                return records, None, None
            records = [
                {'edge_uuid': edge.uuid}
                for edge in self.graphiti.relations.values()
                if edge.uuid in edge_uuids
                and (not enforce_group or edge.group_id == group_id)
                and (not enforce_episode or episode_uuid in edge.episodes)
            ]
            return records, None, None
        raise AssertionError(f'unexpected query: {query}')


class HookFaultGraphiti:
    """Run the real business ChangeSet hook and inject faults around the graph writes."""

    def __init__(
        self,
        *,
        ended_state: str = 'committed',
        crash_after_commit: bool = True,
        fail_reads: bool = False,
        include_created: bool = True,
        corrupt_marker: bool = False,
    ) -> None:
        self.episode_store = HookEpisodeStore()
        self.nodes = SimpleNamespace(episode=self.episode_store)
        self.entities: dict[str, SimpleNamespace] = {}
        self.mentions: dict[str, SimpleNamespace] = {}
        self.relations: dict[str, EntityEdge] = {}
        self.driver = HookFaultDriver(self)
        self.ended_state = ended_state
        self.crash_after_commit = crash_after_commit
        self.fail_reads = fail_reads
        self.include_created = include_created
        self.corrupt_marker = corrupt_marker
        self.add_episode_attempts = 0

    async def retrieve_episodes(self, *_args, **_kwargs) -> list[EpisodicNode]:
        return []

    async def _apply_episode(self, uuid: str) -> EpisodicNode:
        episode = await self.episode_store.get_by_uuid(uuid, GROUP_ID)
        episode.entity_edges = (
            ['relation-created', 'edge-ended'] if self.include_created else ['edge-ended']
        )
        created = EntityEdge(
            uuid='relation-created',
            group_id=GROUP_ID,
            source_node_uuid='node-a',
            target_node_uuid='node-b',
            name='RELATES_TO',
            fact='A source relates to a target.',
            episodes=[uuid],
            created_at=T0,
            fact_embedding=[1.0, 0.0],
        )
        change_set = ChangeSet(
            group_id=GROUP_ID,
            unit_id='unit-1',
            seq=1,
            snapshot_seq=0,
            analysis_started_at=1.0,
            episodes=[episode],
            create_edges=[created] if self.include_created else [],
            operations=[
                EndEdge(
                    edge_uuid='edge-ended',
                    invalid_at=T1,
                    expired_at=T2,
                    only_if_open=False,
                )
            ],
        )
        final = await record_business_graph_resolution(change_set)
        final_episode = final.episodes[0]
        if self.corrupt_marker:
            metadata = dict(final_episode.episode_metadata or {})
            metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY] = {'version': 1, 'ended_edges': []}
            final_episode = final_episode.model_copy(update={'episode_metadata': metadata})
        await self.episode_store.save(final_episode)
        if self.include_created:
            self.relations['relation-created'] = created

        ended = EntityEdge(
            uuid='edge-ended',
            group_id=GROUP_ID,
            source_node_uuid='node-a',
            target_node_uuid='node-b',
            name='RELATES_TO',
            fact='An older source relates to an older target.',
            episodes=['source-episode'],
            created_at=T0,
            fact_embedding=[0.0, 1.0],
        )
        if self.ended_state == 'committed':
            ended.invalid_at = T1
            ended.expired_at = T2
        elif self.ended_state == 'earlier':
            ended.invalid_at = T0
            ended.expired_at = T1
        elif self.ended_state == 'late-invalid':
            ended.invalid_at = T2
            ended.expired_at = T2
        elif self.ended_state == 'late-expired':
            ended.invalid_at = T1
            ended.expired_at = T2 + timedelta(days=1)
        elif self.ended_state == 'missing-invalid-at':
            ended.invalid_at = None
            ended.expired_at = T2
        elif self.ended_state == 'active':
            pass
        elif self.ended_state == 'wrong-group':
            ended.group_id = 'other-graph-scope'
            ended.invalid_at = T1
            ended.expired_at = T2
        elif self.ended_state == 'missing':
            ended = None
        else:
            raise AssertionError(f'unknown ended_state: {self.ended_state}')
        if ended is not None:
            self.relations[ended.uuid] = ended
        return final_episode

    async def add_episode(self, *, uuid: str, **_kwargs):
        self.add_episode_attempts += 1
        final_episode = await self._apply_episode(uuid)
        if self.crash_after_commit:
            raise RuntimeError('interrupted after graph commit')
        return SimpleNamespace(episode=final_episode, nodes=[], edges=[])


def document() -> StoredDocument:
    return cast(
        StoredDocument,
        SimpleNamespace(
            document_id='public-book-1',
            file_name='public-book.pdf',
            title='Public book',
            file_sha256='a' * 64,
        ),
    )


def chunk() -> DocumentChunk:
    text = 'A source has a durable relationship with a target.'
    return cast(
        DocumentChunk,
        SimpleNamespace(
            chunk_id=CHUNK_ID,
            sequence=0,
            page_start=4,
            page_end=4,
            parser_version='pymupdf-text-v1',
            chunking_strategy_version='recursive-boundaries-v2',
            enrichment_model_ids=(),
            group_id=GROUP_ID,
            text=text,
            text_sha256=sha256(text.encode()).hexdigest(),
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=1,
                    page_start=4,
                    page_end=4,
                ),
            ),
        ),
    )


@pytest.mark.asyncio
async def test_interrupted_invalidation_commit_recovers_without_reextracting() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed')
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-first'
        )

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
    )

    assert result is None
    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    metadata = episode.episode_metadata or {}
    assert metadata['business_ingestion_status'] == 'completed'
    assert BUSINESS_GRAPH_RESOLUTION_KEY in metadata
    assert BUSINESS_GRAPH_ENDED_EDGES_KEY in metadata
    assert read_business_graph_ended_edges(metadata) is not None
    assert graphiti.relations['edge-ended'].episodes == ['source-episode']


async def crash_after_hook(graphiti: HookFaultGraphiti) -> EpisodicNode:
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-first'
        )
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'
    return episode


def update_stored_episode_metadata(
    graphiti: HookFaultGraphiti, episode: EpisodicNode, metadata: dict
) -> None:
    graphiti.episode_store.episodes[episode.uuid] = episode.model_copy(
        update={'episode_metadata': metadata}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('ended_state', ['committed', 'earlier'])
async def test_ended_edge_time_bounds_recover_or_are_earlier(ended_state: str) -> None:
    graphiti = HookFaultGraphiti(ended_state=ended_state)
    episode = await crash_after_hook(graphiti)

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
    )

    assert result is None
    assert graphiti.add_episode_attempts == 1
    stored = graphiti.episode_store.episodes[episode.uuid]
    assert (stored.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ended_state', 'detail'),
    [
        ('active', 'still active'),
        ('missing', 'missing from the graph'),
        ('wrong-group', 'missing from the graph'),
        ('late-invalid', 'expected invalidation boundary'),
        ('late-expired', 'expected invalidation boundary'),
        ('missing-invalid-at', 'missing its expected invalidation time'),
    ],
)
async def test_unfinished_or_inconsistent_end_action_is_ambiguous_not_completed(
    ended_state: str, detail: str
) -> None:
    graphiti = HookFaultGraphiti(ended_state=ended_state)
    episode = await crash_after_hook(graphiti)

    with pytest.raises(GraphIngestionStateAmbiguousError, match=detail):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1
    stored = graphiti.episode_store.episodes[episode.uuid]
    assert (stored.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_ended_edge_without_created_relation_recovers_from_marker() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed', include_created=False)
    await crash_after_hook(graphiti)

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
    )

    assert result is None
    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
async def test_legacy_missing_end_marker_keeps_strict_episode_ownership_contract() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed')
    episode = await crash_after_hook(graphiti)
    metadata = dict(episode.episode_metadata or {})
    metadata.pop(BUSINESS_GRAPH_ENDED_EDGES_KEY, None)
    update_stored_episode_metadata(graphiti, episode, metadata)

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='referenced graph edge\\(s\\) are missing from the graph',
    ):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1
    stored = graphiti.episode_store.episodes[episode.uuid]
    assert (stored.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'marker_payload',
    [
        'not-a-mapping',
        {},
        {'version': 1, 'ended_edges': []},
        {'version': 1},
        {'version': 2, 'ended_edges': []},
        {'version': True, 'ended_edges': []},
        {'version': 1.0, 'ended_edges': []},
        {'version': 1, 'ended_edges': [], 'extra': 'secret'},
        {
            'version': 1,
            'ended_edges': [
                {
                    'edge_uuid': 'edge-ended',
                    'invalid_at': '2026-01-02T00:00:00Z',
                    'expired_at': '2026-01-03T00:00:00Z',
                    'extra': 'secret',
                }
            ],
        },
        {
            'version': 1,
            'ended_edges': [
                {
                    'edge_uuid': 'edge-ended',
                    'invalid_at': 'not-a-time',
                    'expired_at': '2026-01-03T00:00:00Z',
                }
            ],
        },
        {
            'version': 1,
            'ended_edges': [
                {
                    'edge_uuid': 'edge-ended',
                    'invalid_at': '2026-01-02T00:00:00',
                    'expired_at': '2026-01-03T00:00:00',
                }
            ],
        },
        {
            'version': 1,
            'ended_edges': [
                {
                    'edge_uuid': 'edge-ended',
                    'invalid_at': None,
                    'expired_at': '2026-01-03T00:00:00Z',
                },
                {
                    'edge_uuid': 'edge-ended',
                    'invalid_at': None,
                    'expired_at': '2026-01-03T00:00:00Z',
                },
            ],
        },
        {
            'version': 1,
            'ended_edges': [
                {
                    'edge_uuid': 'edge-unlisted',
                    'invalid_at': None,
                    'expired_at': '2026-01-03T00:00:00Z',
                }
            ],
        },
    ],
)
async def test_corrupt_end_marker_is_ambiguous_not_completed(marker_payload: object) -> None:
    graphiti = HookFaultGraphiti(ended_state='committed')
    episode = await crash_after_hook(graphiti)
    metadata = dict(episode.episode_metadata or {})
    metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY] = marker_payload
    update_stored_episode_metadata(graphiti, episode, metadata)

    with pytest.raises(GraphIngestionStateAmbiguousError, match='ambiguous'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1
    stored = graphiti.episode_store.episodes[episode.uuid]
    assert (stored.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_marker_for_referenced_edge_missing_from_episode_is_ambiguous() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed')
    episode = await crash_after_hook(graphiti)
    metadata = dict(episode.episode_metadata or {})
    marker = dict(metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY])
    marker['ended_edges'] = [
        {
            'edge_uuid': 'edge-unlisted',
            'invalid_at': '2026-01-02T00:00:00Z',
            'expired_at': '2026-01-03T00:00:00Z',
        }
    ]
    metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY] = marker
    update_stored_episode_metadata(graphiti, episode, metadata)
    stored = graphiti.episode_store.episodes[episode.uuid]
    stored.entity_edges = ['relation-created', 'edge-ended']

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='does not match referenced graph edges',
    ):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['created', 'reused'])
async def test_marker_overlapping_created_or_reused_relation_still_checks_source(
    action: str,
) -> None:
    graphiti = HookFaultGraphiti(ended_state='committed')
    episode = await crash_after_hook(graphiti)
    metadata = dict(episode.episode_metadata or {})
    resolution = dict(metadata[BUSINESS_GRAPH_RESOLUTION_KEY])
    resolution['relations'] = [{'edge_uuid': 'relation-created', 'action': action}]
    metadata[BUSINESS_GRAPH_RESOLUTION_KEY] = resolution
    marker = dict(metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY])
    marker['ended_edges'] = [
        *marker['ended_edges'],
        {
            'edge_uuid': 'relation-created',
            'invalid_at': '2026-01-02T00:00:00Z',
            'expired_at': '2026-01-03T00:00:00Z',
        },
    ]
    metadata[BUSINESS_GRAPH_ENDED_EDGES_KEY] = marker
    update_stored_episode_metadata(graphiti, episode, metadata)
    created = graphiti.relations['relation-created']
    created.invalid_at = T1
    created.expired_at = T2
    created.episodes = ['another-episode']

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='referenced graph edge\\(s\\) are missing from the graph',
    ):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1


@pytest.mark.asyncio
async def test_ended_edge_marker_requires_graph_driver_and_successful_probe() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed', include_created=False)
    episode = await crash_after_hook(graphiti)
    graphiti.driver = None  # type: ignore[assignment]

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='without a graph driver',
    ):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_ended_edge_marker_probe_failure_is_ambiguous() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed', include_created=False, fail_reads=True)
    await crash_after_hook(graphiti)

    with pytest.raises(GraphIngestionStateAmbiguousError, match='could not verify ended'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-retry'
        )

    assert graphiti.add_episode_attempts == 1


@pytest.mark.asyncio
async def test_successful_commit_verifies_marker_before_writing_completed() -> None:
    graphiti = HookFaultGraphiti(ended_state='committed', crash_after_commit=False)

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-success'
    )

    assert result is not None
    episode_uuid, node_count, edge_count = result
    assert (node_count, edge_count) == (0, 0)
    assert graphiti.add_episode_attempts == 1
    metadata = graphiti.episode_store.episodes[episode_uuid].episode_metadata or {}
    assert metadata['business_ingestion_status'] == 'completed'
    assert BUSINESS_GRAPH_ENDED_EDGES_KEY in metadata
    assert metadata['ingest_job_id'] == 'job-success'
    replay = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-replay'
    )
    assert replay is None
    assert graphiti.add_episode_attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ended_state', 'detail'),
    [
        ('active', 'still active'),
        ('missing', 'missing from the graph'),
        ('wrong-group', 'missing from the graph'),
        ('late-invalid', 'expected invalidation boundary'),
        ('late-expired', 'expected invalidation boundary'),
        ('missing-invalid-at', 'missing its expected invalidation time'),
    ],
)
async def test_incomplete_end_action_prevents_writing_completed(
    ended_state: str, detail: str
) -> None:
    graphiti = HookFaultGraphiti(ended_state=ended_state, crash_after_commit=False)

    with pytest.raises(GraphIngestionStateAmbiguousError, match=detail):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-incomplete'
        )

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_corrupt_marker_prevents_writing_completed() -> None:
    graphiti = HookFaultGraphiti(
        ended_state='committed', crash_after_commit=False, corrupt_marker=True
    )

    with pytest.raises(GraphIngestionStateAmbiguousError, match='marker is invalid'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), document(), chunk(), ingestion_job_id='job-corrupt'
        )

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'
