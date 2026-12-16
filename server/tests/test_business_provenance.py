from __future__ import annotations

import hashlib
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.documents import SourceLocator

from graph_service.business.provenance import verified_episode_reference

CHUNK_ID = 'corpus:document:0'
FILE_HASH = 'd' * 64
TEXT = 'A registered source chunk.'
TEXT_HASH = hashlib.sha256(TEXT.encode()).hexdigest()


def provenance_fixture():
    chunk = SimpleNamespace(
        chunk_id=CHUNK_ID,
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        text=TEXT,
        text_sha256=TEXT_HASH,
        page_start=3,
        page_end=4,
        source_locators=(
            SourceLocator(
                kind='pdf_page',
                block_start=0,
                block_end=1,
                page_start=3,
                page_end=4,
            ),
        ),
        parser_version='parser-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        enrichment_model_ids=('vision-v1',),
    )
    document = SimpleNamespace(
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        file_sha256=FILE_HASH,
        title='Public document',
        file_name='source.pdf',
        source_format='pdf',
        page_count=4,
        ingest_status='completed',
        chunks=[chunk],
    )
    store = SimpleNamespace(get=lambda document_id: document if document_id == 'document' else None)
    episode = SimpleNamespace(
        uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}')),
        group_id='graph',
        content=TEXT,
        episode_metadata={
            'document_id': 'document',
            'file_sha256': FILE_HASH,
            'chunk_id': CHUNK_ID,
            'page_start': 3,
            'page_end': 4,
            'parser_version': 'parser-v1',
            'chunking_strategy_version': 'recursive-boundaries-v2',
            'enrichment_model_ids': ['vision-v1'],
            'business_ingestion_status': 'completed',
        },
    )
    return episode, store, document


def test_verified_episode_reference_requires_exact_registered_chunk():
    episode, store, _ = provenance_fixture()

    reference = verified_episode_reference(
        episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )

    assert reference is not None
    assert reference.document_id == 'document'
    assert reference.page_start == 3
    assert reference.page_end == 4
    assert reference.excerpt == TEXT
    assert reference.chunking_strategy_version == 'recursive-boundaries-v2'


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('file_sha256', 'e' * 64),
        ('chunk_id', 'corpus:document:missing'),
        ('page_start', 2),
        ('page_end', 5),
        ('parser_version', 'other-parser'),
        ('chunking_strategy_version', 'different-chunker'),
        ('enrichment_model_ids', ['other-vision']),
        ('business_ingestion_status', 'processing'),
    ],
)
def test_verified_episode_reference_rejects_mismatched_metadata(field, value):
    episode, store, _ = provenance_fixture()
    episode.episode_metadata[field] = value

    assert verified_episode_reference(episode, document_store=store, graph_scope='graph') is None


def test_verified_episode_reference_rejects_mismatched_episode_identity_or_content():
    episode, store, _ = provenance_fixture()
    episode.uuid = 'different-episode'
    assert verified_episode_reference(episode, document_store=store, graph_scope='graph') is None

    episode, store, _ = provenance_fixture()
    episode.content = 'Unregistered graph content.'
    assert verified_episode_reference(episode, document_store=store, graph_scope='graph') is None


def test_verified_episode_reference_rejects_incomplete_or_unauthorized_documents():
    episode, store, document = provenance_fixture()
    document.ingest_status = 'processing'
    assert verified_episode_reference(episode, document_store=store, graph_scope='graph') is None

    episode, store, _ = provenance_fixture()
    assert (
        verified_episode_reference(
            episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'other'}
        )
        is None
    )


def test_verified_episode_reference_rejects_modified_stored_chunk():
    episode, store, document = provenance_fixture()
    document.chunks[0].text = 'Modified database text.'

    assert verified_episode_reference(episode, document_store=store, graph_scope='graph') is None
