from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from typing import cast

import pytest
from business_core.documents import DocumentChunk, DocumentManifest, SourceLocator
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EntityNode, EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.business.graph_ingestion import (
    GraphIngestionStateAmbiguousError,
    ingest_document_chunk,
)
from graph_service.zep_graphiti import ZepGraphiti


class FakeEpisodeStore:
    def __init__(self, *, fail_completion_once: bool = False) -> None:
        self.episodes: dict[str, EpisodicNode] = {}
        self.fail_completion_once = fail_completion_once

    async def get_by_uuid(self, episode_id: str, _group_id: str) -> EpisodicNode:
        episode = self.episodes.get(episode_id)
        if episode is None:
            raise NodeNotFoundError(episode_id)
        return episode.model_copy(deep=True)

    async def save(self, episode: EpisodicNode) -> None:
        status = (episode.episode_metadata or {}).get('business_ingestion_status')
        if status == 'completed' and self.fail_completion_once:
            self.fail_completion_once = False
            raise RuntimeError('interrupted before business completion')
        self.episodes[episode.uuid] = episode.model_copy(deep=True)


class FakeDriver:
    def __init__(
        self,
        mentions: dict[str, EpisodicEdge],
        relations: dict[str, EntityEdge],
        entities: dict[str, EntityNode],
        episodes: dict[str, EpisodicNode] | None = None,
        *,
        fail_reads: bool = False,
    ) -> None:
        self.mentions = mentions
        self.relations = relations
        self.entities = entities
        self.episodes = episodes if episodes is not None else {}
        self.fail_reads = fail_reads

    async def execute_query(self, query: str, **parameters):
        if self.fail_reads:
            raise RuntimeError('durable fact probe unavailable')
        if 'MENTIONS' in query:
            episode_uuid = parameters['episode_uuid']
            group_id = parameters['group_id']
            episode = self.episodes.get(episode_uuid)
            if episode is None or ('group_id: $group_id' in query and episode.group_id != group_id):
                return [], None, None
            records = []
            for edge in self.mentions.values():
                if edge.source_node_uuid != episode_uuid:
                    continue
                target = self.entities.get(edge.target_node_uuid)
                record: dict[str, object] = {}
                if 'entity.uuid AS entity_uuid' in query:
                    record['entity_uuid'] = target.uuid if target is not None else None
                if 'mention.group_id AS mention_group_id' in query:
                    record['mention_group_id'] = edge.group_id
                if 'entity.group_id AS entity_group_id' in query:
                    record['entity_group_id'] = target.group_id if target is not None else None
                records.append(record)
            return records[:1], None, None
        if 'RELATES_TO' in query:
            edge_uuids = set(parameters['edge_uuids'])
            group_id = parameters['group_id']
            enforce_group = 'edge.group_id = $group_id' in query
            enforce_episode = '$episode_uuid IN edge.episodes' in query
            episode_uuid = parameters.get('episode_uuid')
            if enforce_episode and episode_uuid is None:
                raise AssertionError('episode binding query must pass episode_uuid')
            records = [
                {'edge_uuid': edge.uuid}
                for edge in self.relations.values()
                if edge.uuid in edge_uuids
                and (not enforce_group or edge.group_id == group_id)
                and (not enforce_episode or episode_uuid in edge.episodes)
            ]
            return records, None, None
        raise AssertionError(f'unexpected query: {query}')


class FaultInjectionGraphiti:
    def __init__(
        self,
        *,
        fail_before_commit: bool = False,
        fail_after_commit: bool = False,
        persist_relation_uuids: bool = True,
        empty_extraction: bool = False,
        fail_completion_once: bool = False,
        fail_probe_reads: bool = False,
    ) -> None:
        self.episode_store = FakeEpisodeStore(fail_completion_once=fail_completion_once)
        self.nodes = SimpleNamespace(episode=self.episode_store)
        self.entities: dict[str, EntityNode] = {}
        self.relations: dict[str, EntityEdge] = {}
        self.mentions: dict[str, EpisodicEdge] = {}
        self.driver = FakeDriver(
            self.mentions,
            self.relations,
            self.entities,
            self.episode_store.episodes,
            fail_reads=fail_probe_reads,
        )
        self.fail_before_commit = fail_before_commit
        self.fail_after_commit = fail_after_commit
        self.persist_relation_uuids = persist_relation_uuids
        self.empty_extraction = empty_extraction
        self.add_episode_attempts = 0

    async def retrieve_episodes(self, *_args, **_kwargs) -> list[EpisodicNode]:
        return [episode.model_copy(deep=True) for episode in self.episode_store.episodes.values()]

    async def add_episode(self, *, uuid: str, **_kwargs):
        self.add_episode_attempts += 1
        attempt = self.add_episode_attempts
        if self.fail_before_commit and attempt == 1:
            raise RuntimeError('interrupted before graph commit')

        created_nodes: list[EntityNode] = []
        created_edges: list[EntityEdge] = []
        if not self.empty_extraction:
            source = EntityNode(
                uuid=f'entity-source-{attempt}',
                name=f'Source {attempt}',
                group_id=_GROUP_ID,
            )
            target = EntityNode(
                uuid=f'entity-target-{attempt}',
                name=f'Target {attempt}',
                group_id=_GROUP_ID,
            )
            relation = EntityEdge(
                uuid=f'relation-{attempt}',
                source_node_uuid=source.uuid,
                target_node_uuid=target.uuid,
                name='RELATES_TO',
                fact=f'Source {attempt} relates to Target {attempt}.',
                group_id=_GROUP_ID,
                episodes=[uuid],
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
            mention = EpisodicEdge(
                uuid=f'mention-{attempt}',
                source_node_uuid=uuid,
                target_node_uuid=source.uuid,
                group_id=_GROUP_ID,
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
            self.entities[source.uuid] = source
            self.entities[target.uuid] = target
            self.relations[relation.uuid] = relation
            self.mentions[mention.uuid] = mention
            created_nodes = [source, target]
            created_edges = [relation]

            episode = await self.episode_store.get_by_uuid(uuid, _GROUP_ID)
            if self.persist_relation_uuids:
                episode.entity_edges = [*episode.entity_edges, relation.uuid]
            await self.episode_store.save(episode)

        if self.fail_after_commit and attempt == 1:
            raise RuntimeError('interrupted after graph commit')

        episode = await self.episode_store.get_by_uuid(uuid, _GROUP_ID)
        return SimpleNamespace(episode=episode, nodes=created_nodes, edges=created_edges)

    def graph_snapshot(self) -> dict[str, object]:
        return {
            'entities': sorted(self.entities),
            'relations': {
                uuid: list(relation.episodes) for uuid, relation in sorted(self.relations.items())
            },
            'mentions': sorted(self.mentions),
        }


_GROUP_ID = 'public-books-graph'


def _document(**changes: object) -> StoredDocument:
    fields: dict[str, object] = {
        'document_id': 'public-book-1',
        'file_name': 'public-book.pdf',
        'title': 'Public book',
        'file_sha256': 'a' * 64,
        'author': 'Public book author',
        'source_url': 'https://sources.example/public-book',
        'authorization_note': 'Open publication',
        'usage_note': 'Internal training use.',
    }
    fields.update(changes)
    return cast(StoredDocument, SimpleNamespace(**fields))


def _chunk(**changes: object) -> DocumentChunk:
    fields: dict[str, object] = {
        'chunk_id': 'public-books:public-book-1:0',
        'sequence': 0,
        'page_start': 4,
        'page_end': 4,
        'parser_version': 'pymupdf-text-v1',
        'chunking_strategy_version': 'recursive-boundaries-v2',
        'enrichment_model_ids': (),
        'group_id': _GROUP_ID,
        'text': 'A source has a durable relationship with a target.',
        'text_sha256': sha256(b'A source has a durable relationship with a target.').hexdigest(),
        'source_locators': (
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=4,
                page_end=4,
            ),
        ),
    }
    fields.update(changes)
    return cast(DocumentChunk, SimpleNamespace(**fields))


@pytest.mark.asyncio
@pytest.mark.parametrize('proof', ['relation_uuids', 'mentions'])
async def test_post_commit_crash_reconciles_without_creating_graph_facts(proof: str) -> None:
    graphiti = FaultInjectionGraphiti(
        fail_after_commit=True,
        persist_relation_uuids=proof == 'relation_uuids',
    )
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti), _document(), _chunk(), ingestion_job_id='job-first'
        )

    committed_snapshot = graphiti.graph_snapshot()
    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti), _document(), _chunk(), ingestion_job_id='job-retry'
    )

    assert result is None
    assert graphiti.graph_snapshot() == committed_snapshot
    assert graphiti.add_episode_attempts == 1
    episode_uuid = next(iter(graphiti.episode_store.episodes))
    episode = graphiti.episode_store.episodes[episode_uuid]
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'
    assert (episode.episode_metadata or {})['ingest_job_id'] == 'job-retry'
    assert graphiti.relations['relation-1'].episodes == [episode_uuid]


@pytest.mark.asyncio
async def test_pre_commit_failure_retries_extraction() -> None:
    graphiti = FaultInjectionGraphiti(fail_before_commit=True)
    with pytest.raises(RuntimeError, match='interrupted before graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())
    assert graphiti.graph_snapshot() == {'entities': [], 'relations': {}, 'mentions': []}

    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert result is not None
    episode_uuid, node_count, edge_count = result
    assert (node_count, edge_count) == (2, 1)
    assert graphiti.add_episode_attempts == 2
    assert graphiti.relations['relation-2'].episodes == [episode_uuid]
    episode = graphiti.episode_store.episodes[episode_uuid]
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
async def test_pre_commit_failure_allows_changed_content_before_graph_commit() -> None:
    graphiti = FaultInjectionGraphiti(fail_before_commit=True)
    with pytest.raises(RuntimeError, match='interrupted before graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    corrected_text = 'The corrected source has a different relationship.'
    corrected_chunk = _chunk(
        text=corrected_text,
        text_sha256=sha256(corrected_text.encode()).hexdigest(),
        chunking_strategy_version='recursive-boundaries-v3',
    )
    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), corrected_chunk)

    assert result is not None
    episode = graphiti.episode_store.episodes[result[0]]
    assert episode.content == corrected_text
    assert (episode.episode_metadata or {})['chunking_strategy_version'] == (
        'recursive-boundaries-v3'
    )
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
async def test_empty_extraction_can_be_retried_after_completion_failure() -> None:
    graphiti = FaultInjectionGraphiti(empty_extraction=True, fail_completion_once=True)
    with pytest.raises(RuntimeError, match='interrupted before business completion'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert result is not None
    episode_uuid, node_count, edge_count = result
    assert (node_count, edge_count) == (0, 0)
    assert graphiti.add_episode_attempts == 2
    assert graphiti.graph_snapshot() == {'entities': [], 'relations': {}, 'mentions': []}
    episode = graphiti.episode_store.episodes[episode_uuid]
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changes',
    [
        {
            'text': 'The corrected source has a different relationship.',
            'text_sha256': sha256(
                b'The corrected source has a different relationship.'
            ).hexdigest(),
        },
        {'chunking_strategy_version': 'recursive-boundaries-v3'},
        {'parser_version': 'pymupdf-text-v2'},
        {'page_start': 5, 'page_end': 5},
        {
            'source_locators': (
                SourceLocator(
                    kind='pdf_page',
                    block_start=2,
                    block_end=3,
                    page_start=4,
                    page_end=4,
                ),
            )
        },
        {'enrichment_model_ids': ('vision-model-v2',)},
        {'text_sha256': 'b' * 64},
    ],
    ids=[
        'changed-content',
        'changed-chunking-version',
        'changed-parser-version',
        'changed-page-range',
        'changed-source-locators',
        'changed-enrichment-models',
        'invalid-text-checksum',
    ],
)
async def test_completed_episode_rejects_changed_chunk_without_supersession(
    changes: dict[str, object],
) -> None:
    graphiti = FaultInjectionGraphiti()
    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())
    assert result is not None
    episode_uuid = result[0]
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk(**changes))

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot
    episode = graphiti.episode_store.episodes[episode_uuid]
    assert episode.content == 'A source has a durable relationship with a target.'
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'completed'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'document_changes',
    [
        {'file_sha256': 'b' * 64},
        {'author': 'Different author'},
        {'source_url': 'https://sources.example/other'},
        {'authorization_note': 'Restricted use only'},
        {'usage_note': 'Changed usage terms'},
    ],
    ids=[
        'changed-file-sha',
        'changed-author',
        'changed-source-url',
        'changed-authorization-note',
        'changed-usage-note',
    ],
)
async def test_completed_episode_rejects_changed_document_metadata(
    document_changes: dict[str, object],
) -> None:
    graphiti = FaultInjectionGraphiti()
    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())
    assert result is not None
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti),
            _document(**document_changes),
            _chunk(),
        )

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot


@pytest.mark.asyncio
async def test_completed_episode_rejects_changed_extraction_profile() -> None:
    graphiti = FaultInjectionGraphiti()
    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti),
        _document(),
        _chunk(),
        extraction_profile_version=1,
        extraction_profile_hash='profile-hash-v1',
    )
    assert result is not None
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti),
            _document(),
            _chunk(),
            extraction_profile_version=2,
            extraction_profile_hash='profile-hash-v2',
        )

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot


@pytest.mark.asyncio
async def test_committed_episode_with_changed_input_is_rejected_without_reextracting() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    committed_snapshot = graphiti.graph_snapshot()
    changed_text = 'The revised source contradicts the committed relationship.'
    changed_chunk = _chunk(
        text=changed_text,
        text_sha256=sha256(changed_text.encode()).hexdigest(),
    )
    with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), changed_chunk)

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert episode.content == 'A source has a durable relationship with a target.'
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_missing_referenced_graph_edges_are_ambiguous_not_completed() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    del graphiti.relations['relation-1']

    with pytest.raises(GraphIngestionStateAmbiguousError, match='ambiguous'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_failed_durable_fact_probe_does_not_rerun_extraction() -> None:
    graphiti = FaultInjectionGraphiti(fail_before_commit=True, fail_probe_reads=True)
    with pytest.raises(RuntimeError, match='interrupted before graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='ambiguous.*durable fact probe unavailable',
    ):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_new_episode_metadata_preserves_document_usage_fields() -> None:
    graphiti = FaultInjectionGraphiti()
    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())
    assert result is not None
    episode = graphiti.episode_store.episodes[result[0]]
    metadata = episode.episode_metadata or {}
    assert metadata['author'] == 'Public book author'
    assert metadata['source_url'] == 'https://sources.example/public-book'
    assert metadata['authorization_note'] == 'Open publication'
    assert metadata['usage_note'] == 'Internal training use.'


@pytest.mark.asyncio
async def test_legacy_registered_document_metadata_defaults_empty() -> None:
    graphiti = FaultInjectionGraphiti()
    legacy_document = DocumentManifest(
        document_id='public-book-1',
        file_name='public-book.pdf',
        file_sha256='a' * 64,
        parser_version='pymupdf-text-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        page_count=4,
    )
    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti),
        cast(StoredDocument, legacy_document),
        _chunk(),
    )
    assert result is not None
    episode = graphiti.episode_store.episodes[result[0]]
    metadata = episode.episode_metadata or {}
    assert metadata['author'] == ''
    assert metadata['source_url'] == ''
    assert metadata['authorization_note'] == ''
    assert metadata['usage_note'] == ''


@pytest.mark.asyncio
async def test_legacy_document_stub_gets_empty_usage_metadata_defaults() -> None:
    graphiti = FaultInjectionGraphiti()
    legacy_stub = cast(
        StoredDocument,
        SimpleNamespace(
            document_id='public-book-1',
            file_name='public-book.pdf',
            title='Public book',
            file_sha256='a' * 64,
        ),
    )
    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), legacy_stub, _chunk())
    assert result is not None
    episode = graphiti.episode_store.episodes[result[0]]
    metadata = episode.episode_metadata or {}
    assert metadata['author'] == ''
    assert metadata['source_url'] == ''
    assert metadata['authorization_note'] == ''
    assert metadata['usage_note'] == ''


@pytest.mark.asyncio
async def test_rejected_changed_chunk_preserves_other_episodes() -> None:
    graphiti = FaultInjectionGraphiti()
    first = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())
    other_text = 'Another source chunk has its own separate relationship.'
    other_chunk = _chunk(
        chunk_id='public-books:public-book-1:1',
        sequence=1,
        page_start=5,
        page_end=5,
        text=other_text,
        text_sha256=sha256(other_text.encode()).hexdigest(),
        source_locators=(
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=5,
                page_end=5,
            ),
        ),
    )
    second = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), other_chunk)
    assert first is not None and second is not None
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(ValueError, match='requires explicit supersession or retirement'):
        await ingest_document_chunk(
            cast(ZepGraphiti, graphiti),
            _document(author='Changed author'),
            _chunk(),
        )

    assert graphiti.graph_snapshot() == committed_snapshot
    assert graphiti.episode_store.episodes[second[0]].content == other_text
    assert graphiti.add_episode_attempts == 2


@pytest.mark.asyncio
async def test_referenced_edge_bound_to_another_episode_is_ambiguous() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    graphiti.relations['relation-1'].episodes = ['another-episode']
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(GraphIngestionStateAmbiguousError, match='missing from the graph'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_referenced_edge_in_another_group_is_ambiguous() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    graphiti.relations['relation-1'].group_id = 'other-graph-scope'
    committed_snapshot = graphiti.graph_snapshot()

    with pytest.raises(GraphIngestionStateAmbiguousError, match='missing from the graph'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    assert graphiti.graph_snapshot() == committed_snapshot


@pytest.mark.asyncio
async def test_referenced_edges_without_driver_are_ambiguous() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    graphiti.driver = None  # type: ignore[assignment]

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='without a graph driver',
    ):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_post_commit_mention_in_another_group_is_ambiguous() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True, persist_relation_uuids=False)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    graphiti.mentions['mention-1'].group_id = 'other-graph-scope'

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='not bound to this episode and graph scope',
    ):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    assert (episode.episode_metadata or {})['business_ingestion_status'] == 'processing'


@pytest.mark.asyncio
async def test_post_commit_mentioned_entity_in_another_group_is_ambiguous() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True, persist_relation_uuids=False)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    graphiti.entities['entity-source-1'].group_id = 'other-graph-scope'

    with pytest.raises(
        GraphIngestionStateAmbiguousError,
        match='not bound to this episode and graph scope',
    ):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert graphiti.add_episode_attempts == 1


@pytest.mark.asyncio
async def test_durable_recovery_preserves_registered_declarations() -> None:
    graphiti = FaultInjectionGraphiti(fail_after_commit=True)
    with pytest.raises(RuntimeError, match='interrupted after graph commit'):
        await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    result = await ingest_document_chunk(cast(ZepGraphiti, graphiti), _document(), _chunk())

    assert result is None
    assert graphiti.add_episode_attempts == 1
    episode = next(iter(graphiti.episode_store.episodes.values()))
    metadata = episode.episode_metadata or {}
    assert metadata['author'] == 'Public book author'
    assert metadata['source_url'] == 'https://sources.example/public-book'
    assert metadata['authorization_note'] == 'Open publication'
    assert metadata['usage_note'] == 'Internal training use.'
    assert metadata['business_ingestion_status'] == 'completed'
