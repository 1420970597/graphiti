from __future__ import annotations

import hashlib
import json
import sqlite3
from types import SimpleNamespace
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.documents import (
    CorpusScope,
    DocumentChunk,
    DocumentManifest,
    EvidenceRef,
    PageContent,
    SourceLocator,
    chunk_pages,
)

from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.provenance import (
    EVIDENCE_DECLARATION_FIELDS,
    episode_source_provenance,
    normalize_episode_ids,
    relation_provenance_from_references,
    verified_episode_reference,
    verified_relation_source_references,
    verified_stored_episode_reference,
)

CHUNK_ID = 'corpus:document:0'
FILE_HASH = 'd' * 64
TEXT = 'A registered source chunk.'
TEXT_HASH = hashlib.sha256(TEXT.encode()).hexdigest()


class DocumentDeclarations(TypedDict):
    author: str
    source_url: str
    authorization_note: str
    usage_note: str


class DocumentDeclarationsWithoutUsage(TypedDict):
    author: str
    source_url: str
    authorization_note: str


DECLARATIONS: DocumentDeclarations = {
    'author': 'Example Author',
    'source_url': 'https://sources.example/document',
    'authorization_note': 'Authorized for offline training.',
    'usage_note': 'Evaluation and training use only.',
}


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


def _stored_reference(document, chunk) -> EvidenceRef:
    return EvidenceRef(
        kind='episode',
        source_id=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}')),
        document_id=document.document_id,
        source_title=document.title or document.file_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        source_locators=chunk.source_locators,
        excerpt=chunk.text[:10_000],
        file_sha256=document.file_sha256,
        chunk_id=chunk.chunk_id,
        chunk_sha256=chunk.text_sha256,
        parser_version=chunk.parser_version,
        chunking_strategy_version=chunk.chunking_strategy_version,
        enrichment_model_ids=chunk.enrichment_model_ids,
    )


PROVENANCE_CORRUPTIONS = (
    'duplicate_chunk',
    'misbound_document',
    'misbound_chunk_document',
    'misbound_chunk_corpus',
    'misbound_chunk_group',
    'blank_text',
    'unencodable_text',
    'bad_digest',
)


def _corrupted_provenance_fixture(corruption: str):
    episode, store, document = provenance_fixture()
    chunk = document.chunks[0]
    reference = _stored_reference(document, chunk)
    if corruption == 'duplicate_chunk':
        document.chunks.append(SimpleNamespace(**vars(chunk)))
    elif corruption == 'misbound_document':
        document.document_id = 'other-document'
        chunk.document_id = 'other-document'
    elif corruption == 'misbound_chunk_document':
        chunk.document_id = 'other-document'
    elif corruption == 'misbound_chunk_corpus':
        chunk.corpus_id = 'other-corpus'
    elif corruption == 'misbound_chunk_group':
        chunk.group_id = 'other-graph'
    elif corruption == 'blank_text':
        chunk.text = ' \n\t '
        chunk.text_sha256 = hashlib.sha256(chunk.text.encode('utf-8')).hexdigest()
        episode.content = chunk.text
        reference = reference.model_copy(
            update={'excerpt': chunk.text[:10_000], 'chunk_sha256': chunk.text_sha256}
        )
    elif corruption == 'unencodable_text':
        chunk.text = '\ud800'
        chunk.text_sha256 = 'a' * 64
        episode.content = chunk.text
        reference = reference.model_copy(
            update={'excerpt': '\ud800', 'chunk_sha256': chunk.text_sha256}
        )
    elif corruption == 'bad_digest':
        chunk.text_sha256 = 'a' * 64
        reference = reference.model_copy(update={'chunk_sha256': chunk.text_sha256})
    else:
        raise AssertionError(corruption)
    return episode, store, document, reference


@pytest.mark.parametrize('corruption', PROVENANCE_CORRUPTIONS)
def test_verified_episode_reference_rejects_corrupted_stored_chunks(corruption):
    episode, store, document, _ = _corrupted_provenance_fixture(corruption)
    chunks_before = list(document.chunks)

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert document.chunks == chunks_before


@pytest.mark.parametrize('corruption', PROVENANCE_CORRUPTIONS)
def test_verified_stored_episode_reference_rejects_corrupted_stored_chunks(corruption):
    _, store, document, reference = _corrupted_provenance_fixture(corruption)
    chunks_before = list(document.chunks)

    assert not verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert document.chunks == chunks_before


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


def _episode_for_persisted_document(document):
    chunk = document.chunks[0]
    return SimpleNamespace(
        uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}')),
        group_id='graph',
        content=chunk.text,
        episode_metadata={
            'document_id': document.document_id,
            'file_sha256': document.file_sha256,
            'chunk_id': chunk.chunk_id,
            'page_start': chunk.page_start,
            'page_end': chunk.page_end,
            'source_locators': [
                locator.model_dump(mode='json') for locator in chunk.source_locators
            ],
            'parser_version': chunk.parser_version,
            'chunking_strategy_version': chunk.chunking_strategy_version,
            'enrichment_model_ids': list(chunk.enrichment_model_ids),
            'business_ingestion_status': 'completed',
        },
    )


@pytest.fixture
def persisted_document_factory(tmp_path):
    stores = []
    builds = 0

    def build(
        *,
        author: str = '',
        source_url: str = '',
        authorization_note: str = '',
        usage_note: str = '',
    ):
        nonlocal builds
        builds += 1
        root = tmp_path / f'document-{builds}'
        store = DocumentStore(str(root / 'business.db'), str(root / 'documents'))
        stores.append(store)
        page = PageContent(document_id='document', page_number=1, text=TEXT)
        scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
        chunks = chunk_pages([page], scope=scope, parser_version='parser-v1')
        manifest = DocumentManifest(
            document_id='document',
            file_name='source.pdf',
            file_sha256=FILE_HASH,
            title='Public document',
            author=author,
            source_url=source_url,
            authorization_note=authorization_note,
            usage_note=usage_note,
            parser_version='parser-v1',
            chunking_strategy_version=chunks[0].chunking_strategy_version,
            page_count=1,
            status='parsed',
        )
        store.save(
            StoredDocument(
                **manifest.model_dump(),
                corpus_id=scope.corpus_id,
                group_id=scope.group_id,
                storage_key='document.pdf',
                pages=[page],
                chunks=chunks,
                ingest_status='completed',
            )
        )
        document = store.get('document')
        assert document is not None
        return _episode_for_persisted_document(document), store, document

    yield build
    for store in stores:
        store.close()


def _legacy_reference_without_declarations(reference: EvidenceRef) -> EvidenceRef:
    payload = json.loads(reference.model_dump_json())
    for field in EVIDENCE_DECLARATION_FIELDS:
        payload.pop(field)
    legacy = EvidenceRef.model_validate_json(json.dumps(payload))
    assert all(getattr(legacy, field) == '' for field in EVIDENCE_DECLARATION_FIELDS)
    return legacy


def test_verified_episode_reference_populates_declarations_from_persisted_document(
    persisted_document_factory,
):
    episode, store, document = persisted_document_factory(**DECLARATIONS)

    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    for field, expected in DECLARATIONS.items():
        assert getattr(reference, field) == expected
    chunk = document.chunks[0]
    assert reference.page_start == chunk.page_start
    assert reference.page_end == chunk.page_end
    assert reference.source_locators == chunk.source_locators
    assert verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )


@pytest.mark.parametrize('field', EVIDENCE_DECLARATION_FIELDS)
def test_verified_stored_episode_reference_rejects_mismatched_declarations(
    persisted_document_factory, field
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    reference = verified_episode_reference(
        episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert reference is not None

    tampered = reference.model_copy(update={field: 'Unregistered declaration.'})

    assert not verified_stored_episode_reference(
        tampered, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )


@pytest.mark.parametrize('field', EVIDENCE_DECLARATION_FIELDS)
def test_verified_stored_episode_reference_rejects_blanked_declarations_as_bypass(
    persisted_document_factory, field
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    reference = verified_episode_reference(
        episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert reference is not None

    blanked = reference.model_copy(update={field: ''})

    assert not verified_stored_episode_reference(
        blanked, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )


def test_verified_stored_episode_reference_rejects_declarations_on_blank_document(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory()
    reference = verified_episode_reference(
        episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert reference is not None
    assert all(getattr(reference, field) == '' for field in EVIDENCE_DECLARATION_FIELDS)

    with_declaration = reference.model_copy(update={'usage_note': 'Added after evidence creation.'})

    assert not verified_stored_episode_reference(
        with_declaration, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )


def test_legacy_reference_without_declaration_fields_remains_empty_and_explicit(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory()
    reference = verified_episode_reference(
        episode, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert reference is not None
    legacy = _legacy_reference_without_declarations(reference)

    assert verified_stored_episode_reference(
        legacy, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert legacy.model_fields_set.isdisjoint(EVIDENCE_DECLARATION_FIELDS)

    declared_episode, declared_store, declared_document = persisted_document_factory(**DECLARATIONS)
    declared_reference = verified_episode_reference(
        declared_episode,
        document_store=declared_store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert declared_reference is not None
    legacy_for_declared_document = _legacy_reference_without_declarations(declared_reference)

    assert not verified_stored_episode_reference(
        legacy_for_declared_document,
        document_store=declared_store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert all(
        getattr(legacy_for_declared_document, field) == '' for field in EVIDENCE_DECLARATION_FIELDS
    )
    assert declared_document.usage_note == DECLARATIONS['usage_note']


def test_document_store_defaults_missing_legacy_usage_note_on_persisted_document(
    persisted_document_factory,
):
    declarations_without_usage: DocumentDeclarationsWithoutUsage = {
        'author': DECLARATIONS['author'],
        'source_url': DECLARATIONS['source_url'],
        'authorization_note': DECLARATIONS['authorization_note'],
    }
    episode, store, _ = persisted_document_factory(**declarations_without_usage)
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', ('document',)
    ).fetchone()
    legacy_payload = json.loads(row['payload'])
    legacy_payload.pop('usage_note')
    store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(legacy_payload), 'document'),
    )
    store._connection.commit()

    document = store.get('document')
    assert document is not None
    assert document.usage_note == ''
    reference = verified_episode_reference(
        _episode_for_persisted_document(document),
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    assert reference.author == DECLARATIONS['author']
    assert reference.usage_note == ''
    assert verified_stored_episode_reference(
        reference, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )


def _stored_document_payload(store: DocumentStore) -> str:
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', ('document',)
    ).fetchone()
    assert row is not None
    return row['payload']


def test_verified_episode_reference_accepts_matching_declaration_metadata(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata.update(DECLARATIONS)
    metadata_before = dict(episode.episode_metadata)
    payload_before = _stored_document_payload(store)

    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    for field, expected in DECLARATIONS.items():
        assert getattr(reference, field) == expected
    assert episode.episode_metadata == metadata_before
    assert _stored_document_payload(store) == payload_before
    assert verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )


@pytest.mark.parametrize('field', EVIDENCE_DECLARATION_FIELDS)
def test_verified_episode_reference_rejects_conflicting_declaration_metadata(
    persisted_document_factory, field
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata.update(DECLARATIONS)
    episode.episode_metadata[field] = 'A conflicting declaration.'
    metadata_before = dict(episode.episode_metadata)
    payload_before = _stored_document_payload(store)

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert episode.episode_metadata == metadata_before
    assert _stored_document_payload(store) == payload_before


@pytest.mark.parametrize('field', EVIDENCE_DECLARATION_FIELDS)
@pytest.mark.parametrize('value', ['', None, 1, True, ['value'], {'value': 'value'}])
def test_verified_episode_reference_rejects_invalid_declaration_metadata_values(
    persisted_document_factory, field, value
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata.update(DECLARATIONS)
    episode.episode_metadata[field] = value
    metadata_before = dict(episode.episode_metadata)

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert episode.episode_metadata == metadata_before


@pytest.mark.parametrize('field', EVIDENCE_DECLARATION_FIELDS)
def test_verified_episode_reference_rejects_missing_declaration_field_for_registered_value(
    persisted_document_factory, field
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    partial_declarations = dict(DECLARATIONS)
    partial_declarations.pop(field)
    episode.episode_metadata.update(partial_declarations)
    metadata_before = dict(episode.episode_metadata)

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert episode.episode_metadata == metadata_before
    assert field not in episode.episode_metadata


def test_verified_episode_reference_requires_exact_declaration_values(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata.update(DECLARATIONS)
    episode.episode_metadata['author'] = f' {DECLARATIONS["author"]} '

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )


def test_verified_episode_reference_rejects_empty_metadata_declarations_for_registered_values(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata.update({field: '' for field in EVIDENCE_DECLARATION_FIELDS})

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )


def test_verified_episode_reference_accepts_partial_declarations_for_empty_registration(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory(author=DECLARATIONS['author'])
    episode.episode_metadata.update({'author': DECLARATIONS['author']})
    metadata_before = dict(episode.episode_metadata)

    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    assert reference.author == DECLARATIONS['author']
    for field in EVIDENCE_DECLARATION_FIELDS:
        if field != 'author':
            assert getattr(reference, field) == ''
    assert episode.episode_metadata == metadata_before
    assert all(
        field not in episode.episode_metadata
        for field in EVIDENCE_DECLARATION_FIELDS
        if field != 'author'
    )


def test_verified_episode_reference_accepts_empty_declarations_for_empty_registration(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory()
    episode.episode_metadata.update({field: '' for field in EVIDENCE_DECLARATION_FIELDS})
    metadata_before = dict(episode.episode_metadata)

    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    assert all(getattr(reference, field) == '' for field in EVIDENCE_DECLARATION_FIELDS)
    assert episode.episode_metadata == metadata_before


@pytest.mark.parametrize('metadata', [None, [], 'metadata', 1, ['author']])
def test_verified_episode_reference_rejects_non_object_metadata(
    persisted_document_factory, metadata
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    episode.episode_metadata = metadata

    assert (
        verified_episode_reference(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert episode.episode_metadata == metadata


def test_verified_episode_reference_keeps_historical_metadata_unchanged(
    persisted_document_factory,
):
    episode, store, _ = persisted_document_factory(**DECLARATIONS)
    metadata_before = dict(episode.episode_metadata)
    payload_before = _stored_document_payload(store)

    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert reference is not None
    for field, expected in DECLARATIONS.items():
        assert getattr(reference, field) == expected
    assert episode.episode_metadata == metadata_before
    assert set(EVIDENCE_DECLARATION_FIELDS).isdisjoint(episode.episode_metadata)
    assert _stored_document_payload(store) == payload_before


@pytest.fixture
def persisted_docx_factory(tmp_path):
    """Write a real DOCX document whose chunk carries an auxiliary part locator."""
    stores = []
    builds = 0

    def build(*, part_locator: SourceLocator | None = None):
        nonlocal builds
        builds += 1
        root = tmp_path / f'docx-{builds}'
        store = DocumentStore(str(root / 'business.db'), str(root / 'documents'))
        stores.append(store)
        locator = part_locator or SourceLocator(
            kind='paragraph',
            block_start=0,
            block_end=0,
            char_start=0,
            char_end=len(TEXT),
            part_path='word/header1.xml',
            part_role='header',
        )
        chunk = DocumentChunk(
            chunk_id=CHUNK_ID,
            document_id='document',
            corpus_id='corpus',
            group_id='graph',
            text=TEXT,
            source_locators=(locator,),
            sequence=0,
            text_sha256=TEXT_HASH,
            parser_version='parser-v1',
            chunking_strategy_version='recursive-boundaries-v2',
        )
        manifest = DocumentManifest(
            document_id='document',
            file_name='source.docx',
            file_sha256=FILE_HASH,
            title='Public document',
            parser_version='parser-v1',
            chunking_strategy_version='recursive-boundaries-v2',
            page_count=0,
            status='parsed',
            source_format='docx',
            content_type=(
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            ),
        )
        store.save(
            StoredDocument(
                **manifest.model_dump(),
                corpus_id='corpus',
                group_id='graph',
                storage_key='document.docx',
                pages=[],
                chunks=[chunk],
                ingest_status='completed',
            )
        )
        document = store.get('document')
        assert document is not None
        return _episode_for_persisted_document(document), store, document

    yield build
    for store in stores:
        store.close()


def _rewrite_stored_chunks(
    store: DocumentStore, chunks: list[DocumentChunk], *, document_id: str = 'document'
) -> None:
    """Apply stored chunk drift through a second SQLite connection."""
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
    ).fetchone()
    assert row is not None
    payload = json.loads(row['payload'])
    payload['chunks'] = [chunk.model_dump(mode='json') for chunk in chunks]
    connection = sqlite3.connect(store.database_path)
    try:
        connection.execute(
            'UPDATE business_documents SET payload = ? WHERE document_id = ?',
            (json.dumps(payload), document_id),
        )
        connection.commit()
    finally:
        connection.close()


def test_strict_stored_reference_verification_rejects_pdf_locator_drift(
    persisted_document_factory,
):
    episode, store, document = persisted_document_factory()
    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert reference is not None
    assert reference.source_locators
    legacy = reference.model_copy(update={'source_locators': ()})

    assert verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
        strict_locators=True,
    )
    assert verified_stored_episode_reference(
        legacy, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )

    chunk = document.chunks[0]
    _rewrite_stored_chunks(
        store,
        [
            chunk.model_copy(
                update={
                    'source_locators': chunk.source_locators
                    + (
                        SourceLocator(
                            kind='pdf_page', block_start=1, block_end=1, page_start=1, page_end=1
                        ),
                    )
                }
            )
        ],
    )

    assert not verified_stored_episode_reference(
        legacy,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
        strict_locators=True,
    )
    # The legacy read contract is unchanged for persisted references.
    assert verified_stored_episode_reference(
        legacy, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )


def test_strict_stored_reference_verification_compares_docx_pages_and_parts(
    persisted_docx_factory,
):
    episode, store, document = persisted_docx_factory()
    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert reference is not None
    assert reference.page_start is None
    assert reference.source_locators

    # A stable auxiliary part locator stays valid in strict mode.
    assert verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
        strict_locators=True,
    )

    chunk = document.chunks[0]
    _rewrite_stored_chunks(store, [chunk.model_copy(update={'page_start': 2, 'page_end': 2})])

    # Legacy reads only check the nullable reference page, so page drift passes.
    assert verified_stored_episode_reference(
        reference, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert not verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
        strict_locators=True,
    )

    _rewrite_stored_chunks(
        store,
        [
            chunk.model_copy(
                update={
                    'page_start': None,
                    'page_end': None,
                    'source_locators': (
                        SourceLocator(
                            kind='paragraph',
                            block_start=0,
                            block_end=0,
                            char_start=0,
                            char_end=len(TEXT),
                            part_path='word/footer1.xml',
                            part_role='footer',
                        ),
                    ),
                }
            )
        ],
    )

    assert not verified_stored_episode_reference(
        reference, document_store=store, graph_scope='graph', allowed_corpus_ids={'corpus'}
    )
    assert not verified_stored_episode_reference(
        reference,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
        strict_locators=True,
    )


def test_normalize_episode_ids_accepts_legacy_shapes_and_is_deterministic():
    assert normalize_episode_ids(None) == ()
    assert normalize_episode_ids('episode-a') == ('episode-a',)
    assert normalize_episode_ids(' episode-a, episode-b, episode-a ,, ') == (
        'episode-a',
        'episode-b',
    )
    assert normalize_episode_ids(['episode-b', 'episode-a', 'episode-b', '', None]) == (
        'episode-b',
        'episode-a',
    )
    assert normalize_episode_ids(['episode-a,episode-b']) == ('episode-a', 'episode-b')
    assert normalize_episode_ids({'episode-b', 'episode-a'}) == ('episode-a', 'episode-b')
    assert normalize_episode_ids({'episode-b': True}) == ()
    assert normalize_episode_ids(42) == ()


def test_relation_provenance_canonicalizes_multiple_sources_deterministically():
    episode, store, document = provenance_fixture()
    first = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert first is not None
    second = first.model_copy(
        update={
            'source_id': 'episode-b',
            'document_id': 'document-b',
            'source_title': 'Second document',
            'chunk_id': 'corpus:document-b:1',
            'page_start': 1,
            'page_end': 2,
            'file_sha256': 'e' * 64,
            'chunk_sha256': 'c' * 64,
            'excerpt': 'Second source excerpt.',
        }
    )

    forward = relation_provenance_from_references([first, second, first])
    reverse = relation_provenance_from_references([second, first, second])

    assert forward == reverse
    assert forward.version == 1
    assert forward.source_count == 2
    assert [source.episode_id for source in forward.sources] == [
        episode.uuid,
        'episode-b',
    ]
    assert [source.document_id for source in forward.sources] == ['document', 'document-b']
    assert [source.chunk_id for source in forward.sources] == [
        CHUNK_ID,
        'corpus:document-b:1',
    ]
    assert [(source.page_start, source.page_end) for source in forward.sources] == [
        (3, 4),
        (1, 2),
    ]
    assert forward.sources[0].source_locators == document.chunks[0].source_locators


def test_relation_provenance_deduplicates_legacy_sources_without_episode_ids():
    episode, store, document = provenance_fixture()
    reference = verified_episode_reference(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )
    assert reference is not None
    legacy = reference.model_copy(update={'source_id': 'chunk-only', 'kind': 'document_chunk'})
    legacy_without_episode_id = SimpleNamespace(
        kind='document_chunk',
        source_id='chunk-only',
        document_id=legacy.document_id,
        chunk_id=legacy.chunk_id,
        source_title=legacy.source_title,
        file_sha256=legacy.file_sha256,
        chunk_sha256=legacy.chunk_sha256,
        page_start=legacy.page_start,
        page_end=legacy.page_end,
        source_locators=legacy.source_locators,
        parser_version=legacy.parser_version,
        chunking_strategy_version=legacy.chunking_strategy_version,
        enrichment_model_ids=legacy.enrichment_model_ids,
        excerpt=legacy.excerpt,
    )

    provenance = relation_provenance_from_references(
        [legacy_without_episode_id, legacy_without_episode_id]
    )

    assert provenance.source_count == 1
    assert provenance.sources[0].document_id == document.document_id
    assert provenance.sources[0].chunk_id == document.chunks[0].chunk_id


def test_episode_source_provenance_lifts_verified_episode_and_rejects_unauthorized():
    episode, store, _document = provenance_fixture()

    source = episode_source_provenance(
        episode,
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert source is not None
    assert source.episode_id == episode.uuid
    assert source.document_id == 'document'
    assert source.chunk_id == CHUNK_ID
    assert source.chunk_sha256 == TEXT_HASH
    assert (
        episode_source_provenance(
            episode,
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'other'},
        )
        is None
    )


def test_verified_relation_source_references_requires_all_sources_visible_and_in_scope():
    episode, store, _document = provenance_fixture()

    references = verified_relation_source_references(
        [episode, episode],
        document_store=store,
        graph_scope='graph',
        allowed_corpus_ids={'corpus'},
    )

    assert references is not None
    assert [reference.source_id for reference in references] == [episode.uuid]
    assert (
        verified_relation_source_references(
            [episode],
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'other'},
        )
        is None
    )
    assert (
        verified_relation_source_references(
            [episode],
            document_store=store,
            graph_scope='other-graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
    assert (
        verified_relation_source_references(
            [],
            document_store=store,
            graph_scope='graph',
            allowed_corpus_ids={'corpus'},
        )
        is None
    )
