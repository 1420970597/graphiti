from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
from business_core.document_formats import parse_text_document
from business_core.documents import CorpusScope, DocumentChunk, SourceLocator, chunk_source_blocks
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.business.graph_extraction_profiles import GraphExtractionProfile, profile_sha256
from graph_service.business.graph_ingestion import ingest_document_chunk
from graph_service.zep_graphiti import ZepGraphiti


class FakeEpisodeStore:
    def __init__(self) -> None:
        self.episodes: dict[str, EpisodicNode] = {}

    async def get_by_uuid(self, episode_id: str, _group_id: str) -> EpisodicNode:
        episode = self.episodes.get(episode_id)
        if episode is None:
            raise NodeNotFoundError(episode_id)
        return episode

    async def save(self, episode: EpisodicNode) -> None:
        self.episodes[episode.uuid] = episode


class FakeGraphiti:
    def __init__(self) -> None:
        self.episode_store = FakeEpisodeStore()
        self.nodes = SimpleNamespace(episode=self.episode_store)
        self.fail_next_add = True
        self.add_episode_arguments = {}

    async def retrieve_episodes(self, *_args, **_kwargs):
        return []

    async def add_episode(self, *, uuid: str, **_kwargs):
        self.add_episode_arguments = _kwargs
        if self.fail_next_add:
            self.fail_next_add = False
            raise RuntimeError('interrupted graph write')
        return SimpleNamespace(episode=self.episode_store.episodes[uuid], nodes=[], edges=[])


@pytest.mark.asyncio
async def test_ingestion_retry_persists_job_and_source_provenance() -> None:
    graphiti = FakeGraphiti()
    document = SimpleNamespace(
        document_id='public-book-1',
        file_name='public-book.pdf',
        title='Public book',
        file_sha256='a' * 64,
    )
    chunk = SimpleNamespace(
        chunk_id='public-books:public-book-1:0',
        page_start=4,
        page_end=5,
        parser_version='pymupdf-text-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        enrichment_model_ids=('vision-model-v2',),
        group_id='public-books-graph',
        text='A relationship described across two pages.',
        source_locators=(
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=4,
                page_end=5,
            ),
        ),
    )

    typed_graphiti = cast(ZepGraphiti, graphiti)
    typed_document = cast(StoredDocument, document)
    typed_chunk = cast(DocumentChunk, chunk)
    with pytest.raises(RuntimeError, match='interrupted graph write'):
        await ingest_document_chunk(
            typed_graphiti,
            typed_document,
            typed_chunk,
            ingestion_job_id='ingest-job-first-attempt',
        )

    result = await ingest_document_chunk(
        typed_graphiti, typed_document, typed_chunk, ingestion_job_id='ingest-job-retry'
    )
    assert result is not None
    episode_id, node_count, edge_count = result

    episode = graphiti.episode_store.episodes[episode_id]
    assert node_count == 0
    assert edge_count == 0
    assert episode.episode_metadata == {
        'document_id': 'public-book-1',
        'file_sha256': 'a' * 64,
        'chunk_id': 'public-books:public-book-1:0',
        'page_start': 4,
        'page_end': 5,
        'source_locators': [
            {
                'kind': 'pdf_page',
                'block_start': 0,
                'block_end': 1,
                'char_start': None,
                'char_end': None,
                'page_start': 4,
                'page_end': 5,
                'section_path': [],
                'table_index': None,
                'row_index': None,
                'enrichment_model_ids': [],
            }
        ],
        'parser_version': 'pymupdf-text-v1',
        'chunking_strategy_version': 'recursive-boundaries-v2',
        'enrichment_model_ids': ['vision-model-v2'],
        'business_ingestion_status': 'completed',
        'ingest_job_id': 'ingest-job-retry',
    }


@pytest.mark.asyncio
async def test_ingestion_source_description_uses_effective_source_block_span() -> None:
    graphiti = FakeGraphiti()
    graphiti.fail_next_add = False
    scope = CorpusScope(
        corpus_id='public-books',
        group_id='public-books-graph',
        display_name='Public books',
    )
    source = '# Fleet\n\n| A | B |\n| - | - |\n| x | y |\n| z | ' + 't' * 400 + ' |'
    parsed = parse_text_document('table.md', source.encode(), document_id='public-book-1')
    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=0,
        min_characters=0,
    )
    assert len(chunks) == 2
    continuation = chunks[1]
    assert continuation.page_start is None and continuation.page_end is None
    assert continuation.source_locators[0].row_index == 0
    assert continuation.source_locators[-1].kind == 'heading'
    document = SimpleNamespace(
        document_id='public-book-1',
        file_name='table.md',
        title='Public book',
        file_sha256='a' * 64,
    )

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti),
        cast(StoredDocument, document),
        continuation,
    )

    assert result is not None
    episode = graphiti.episode_store.episodes[result[0]]
    assert 'blocks=0-3;' in episode.source_description
    assert 'blocks=1-0' not in episode.source_description
    assert graphiti.add_episode_arguments['source_description'] == episode.source_description


@pytest.mark.asyncio
async def test_ingestion_passes_pinned_profile_to_graphiti() -> None:
    graphiti = FakeGraphiti()
    graphiti.fail_next_add = False
    profile = GraphExtractionProfile.model_validate(
        {
            'entities': [{'name': 'Person', 'description': 'A named person.'}],
            'edges': [{'name': 'KNOWS', 'description': 'A direct acquaintance relation.'}],
            'edge_type_map': [
                {'source_type': 'Person', 'target_type': 'Person', 'edge_types': ['KNOWS']}
            ],
            'custom_extraction_instructions': 'Extract explicitly stated relationships.',
        }
    )
    document = SimpleNamespace(
        document_id='public-book-1',
        file_name='public-book.pdf',
        title='Public book',
        file_sha256='a' * 64,
    )
    chunk = SimpleNamespace(
        chunk_id='public-books:public-book-1:0',
        page_start=4,
        page_end=5,
        parser_version='pymupdf-text-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        enrichment_model_ids=(),
        group_id='public-books-graph',
        text='A relationship described across two pages.',
        source_locators=(
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=4,
                page_end=5,
            ),
        ),
    )

    result = await ingest_document_chunk(
        cast(ZepGraphiti, graphiti),
        cast(StoredDocument, document),
        cast(DocumentChunk, chunk),
        extraction_profile=profile,
        extraction_profile_version=3,
        extraction_profile_hash=profile_sha256(profile),
    )

    assert result is not None
    assert graphiti.add_episode_arguments['entity_types']['Person'].__doc__ == 'A named person.'
    assert graphiti.add_episode_arguments['edge_types']['KNOWS'].__doc__ == (
        'A direct acquaintance relation.'
    )
    assert graphiti.add_episode_arguments['edge_type_map'] == {('Person', 'Person'): ['KNOWS']}
    assert graphiti.add_episode_arguments['strict_edge_types'] is True
    assert graphiti.add_episode_arguments['custom_extraction_instructions'] == (
        'Extract explicitly stated relationships.'
    )
    episode = graphiti.episode_store.episodes[result[0]]
    metadata = episode.episode_metadata
    assert metadata is not None
    assert metadata['graph_extraction_profile_version'] == 3
    assert metadata['graph_extraction_profile_hash'] == profile_sha256(profile)
