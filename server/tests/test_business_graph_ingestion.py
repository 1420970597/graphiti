from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
from business_core.documents import SourceLocator
from business_core.documents import DocumentChunk
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodicNode

from graph_service.business.document_store import StoredDocument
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

    async def retrieve_episodes(self, *_args, **_kwargs):
        return []

    async def add_episode(self, *, uuid: str, **_kwargs):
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
        'enrichment_model_ids': ['vision-model-v2'],
        'business_ingestion_status': 'completed',
        'ingest_job_id': 'ingest-job-retry',
    }
