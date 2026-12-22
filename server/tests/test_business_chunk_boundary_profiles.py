from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import pymupdf as fitz
import pytest
import pytest_asyncio
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    LEGACY_CHUNKING_STRATEGY_VERSION,
    SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    ChunkingStrategyVersion,
    CorpusScope,
    DocumentChunk,
    DocumentManifest,
    DocumentSourceBlock,
    SourceLocator,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    effective_chunk_overlap,
    sha256_bytes,
    source_blocks_sha256,
)
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_integrity import validate_document_source
from graph_service.business.document_store import (
    DocumentChunkProfilePreconditionError,
    DocumentStore,
    StoredDocument,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

DIFFERENTIATING_TEXT = ('甲' * 30 + '\n' + '乙' * 30 + '。') * 12
SCOPE = CorpusScope(
    corpus_id='public-books',
    group_id='public-books-graph',
    display_name='public-books',
)


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


@pytest.fixture
def repository(document_store):
    value = BusinessRepository(document_store.database_path)
    yield value
    value.close()


@pytest.fixture
def job_queue(document_store):
    queue = SQLiteJobQueue(document_store.database_path)
    yield queue
    queue.close()


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)


async def _upload_text(
    client: AsyncClient,
    *,
    content: str = DIFFERENTIATING_TEXT,
    file_name: str = 'book.txt',
    **extra_params: str | int,
):
    return await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            **extra_params,
        },
        files={'file': (file_name, content.encode(), 'text/plain')},
    )


def _text_pdf(page_texts: list[str]) -> bytes:
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def _profile(**extra: object) -> dict[str, object]:
    return {
        'chunk_min_characters': 0,
        'chunk_max_characters': 256,
        'chunk_overlap_characters': 32,
        **extra,
    }


def _write_corrupted_document(
    store: DocumentStore,
    document_id: str,
    mutate: Callable[[StoredDocument], StoredDocument],
) -> tuple[StoredDocument, str]:
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
    ).fetchone()
    assert row is not None
    document = StoredDocument.model_validate_json(row['payload'])
    mutated = mutate(document)
    corrupted_payload = mutated.model_dump_json()
    store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (corrupted_payload, document_id),
    )
    store._connection.commit()
    return mutated, corrupted_payload


def _stored_payload(store: DocumentStore, document_id: str) -> str:
    row = store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
    ).fetchone()
    assert row is not None
    return row['payload']


def _stored_document(document_id: str, strategy: ChunkingStrategyVersion) -> StoredDocument:
    scope = SCOPE
    text = DIFFERENTIATING_TEXT
    blocks = [
        DocumentSourceBlock(
            block_id=f'{document_id}:txt:0',
            document_id=document_id,
            block_type='paragraph',
            text=text,
            sequence=0,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=len(text),
            ),
        )
    ]
    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=strategy,
    )
    manifest = DocumentManifest(
        document_id=document_id,
        file_name=f'{document_id}.txt',
        file_sha256=sha256_bytes(document_id.encode()),
        parser_version='plain-text-structure-v1',
        chunking_strategy_version=strategy,
        source_format='txt',
        content_type='text/plain',
        page_count=0,
        status='parsed',
    )
    return StoredDocument(
        **manifest.model_dump(),
        corpus_id=scope.corpus_id,
        group_id=scope.group_id,
        storage_key=f'{document_id}.txt',
        pages=[],
        source_blocks=blocks,
        chunks=chunks,
    )


def test_registration_persists_strategy_and_survives_restart(tmp_path):
    database_path = str(tmp_path / 'business.db')
    storage_path = str(tmp_path / 'documents')
    store = DocumentStore(database_path, storage_path)
    try:
        default_document = _stored_document('default-doc', CHUNKING_STRATEGY_VERSION)
        sentence_document = _stored_document(
            'sentence-doc', SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
        )
        store.save(default_document)
        store.save(sentence_document)
    finally:
        store.close()

    reopened = DocumentStore(database_path, storage_path)
    try:
        default_read = reopened.get('default-doc')
        sentence_read = reopened.get('sentence-doc')
        assert default_read is not None
        assert sentence_read is not None
        assert default_read.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
        assert {chunk.chunking_strategy_version for chunk in default_read.chunks} == {
            CHUNKING_STRATEGY_VERSION
        }
        assert sentence_read.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
        assert {chunk.chunking_strategy_version for chunk in sentence_read.chunks} == {
            SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
        }
        assert [chunk.text for chunk in sentence_read.chunks] != [
            chunk.text for chunk in default_read.chunks
        ]
        assert (
            sentence_read.chunks
            == _stored_document('sentence-doc', SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION).chunks
        )
    finally:
        reopened.close()


def test_unknown_future_strategy_remains_readable_without_rewrite(tmp_path):
    database_path = str(tmp_path / 'business.db')
    storage_path = str(tmp_path / 'documents')
    future_version = 'recursive-boundaries-v9'
    store = DocumentStore(database_path, storage_path)
    try:
        current = _stored_document('future-doc', CHUNKING_STRATEGY_VERSION)
        future = current.model_copy(
            update={
                'chunking_strategy_version': future_version,
                'chunks': [
                    chunk.model_copy(update={'chunking_strategy_version': future_version})
                    for chunk in current.chunks
                ],
            }
        )
        store.save(future)
    finally:
        store.close()

    reopened = DocumentStore(database_path, storage_path)
    try:
        stored = reopened.get('future-doc')
        assert stored is not None
        assert stored.chunking_strategy_version == future_version
        assert {chunk.chunking_strategy_version for chunk in stored.chunks} == {future_version}
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_misbound_document_payload_is_rejected_without_leaking_or_writing(
    client, document_store
):
    secret = 'Secret payload source text.'
    uploaded = await _upload_text(
        client, content=(secret + ' Alpha. ') * 20, file_name='payload-identity.txt'
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    preview = await client.post(f'/api/v1/documents/{document_id}/chunk-preview', json=_profile())
    assert preview.status_code == 200, preview.text
    source_digest = preview.json()['source_blocks_sha256']
    preview_digest = preview.json()['preview_sha256']
    _, corrupted_payload = _write_corrupted_document(
        document_store,
        document_id,
        lambda document: document.model_copy(update={'document_id': 'other-document'}),
    )

    detail = await client.get(f'/api/v1/documents/{document_id}')
    rejected_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=_profile()
    )
    rejected_adopt = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(),
            'source_blocks_sha256': source_digest,
            'preview_sha256': preview_digest,
        },
    )
    with pytest.raises(DocumentChunkProfilePreconditionError):
        document_store.adopt_chunk_profile(
            document_id,
            chunk_min_characters=0,
            chunk_max_characters=256,
            chunk_overlap_characters=32,
            expected_source_blocks_sha256=source_digest,
            expected_preview_sha256=preview_digest,
        )

    for response in (detail, rejected_preview, rejected_adopt):
        assert response.status_code == 409, response.text
        assert secret not in response.text
    assert _stored_payload(document_store, document_id) == corrupted_payload


@pytest.mark.asyncio
async def test_misbound_source_block_is_rejected_without_rechunking_or_writing(
    client, document_store
):
    secret = 'Secret source block text.'
    uploaded = await _upload_text(
        client, content=(secret + ' Beta. ') * 20, file_name='block-identity.txt'
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']

    def misbind_source_block(document: StoredDocument) -> StoredDocument:
        blocks = list(document.source_blocks)
        assert blocks
        blocks[0] = blocks[0].model_copy(update={'document_id': 'other-document'})
        return document.model_copy(update={'source_blocks': blocks})

    corrupted, corrupted_payload = _write_corrupted_document(
        document_store, document_id, misbind_source_block
    )
    source_digest = source_blocks_sha256(corrupted.source_blocks)
    preview_digest = chunk_profile_preview_sha256(
        source_digest,
        chunk_min_characters=0,
        chunk_max_characters=256,
        chunk_overlap_characters=32,
        current_chunk_min_characters=corrupted.chunk_min_characters,
        current_chunk_max_characters=corrupted.chunk_max_characters,
        current_chunk_overlap_characters=corrupted.chunk_overlap_characters,
        current_chunking_strategy_version=corrupted.chunking_strategy_version,
        proposed_chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )

    detail = await client.get(f'/api/v1/documents/{document_id}')
    rejected_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=_profile()
    )
    rejected_adopt = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(),
            'source_blocks_sha256': source_digest,
            'preview_sha256': preview_digest,
        },
    )
    with pytest.raises(DocumentChunkProfilePreconditionError):
        document_store.adopt_chunk_profile(
            document_id,
            chunk_min_characters=0,
            chunk_max_characters=256,
            chunk_overlap_characters=32,
            expected_source_blocks_sha256=source_digest,
            expected_preview_sha256=preview_digest,
        )

    for response in (detail, rejected_preview, rejected_adopt):
        assert response.status_code == 409, response.text
        assert secret not in response.text
    assert _stored_payload(document_store, document_id) == corrupted_payload


@pytest.mark.asyncio
async def test_registration_default_and_sentence_first_produce_different_chunks(client):
    default_response = await _upload_text(client)
    sentence_response = await _upload_text(
        client,
        content=DIFFERENTIATING_TEXT + 'End.',
        file_name='sentence.txt',
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )

    assert default_response.status_code == 201, default_response.text
    assert sentence_response.status_code == 201, sentence_response.text
    assert default_response.json()['chunking_strategy_version'] == CHUNKING_STRATEGY_VERSION
    assert sentence_response.json()['chunking_strategy_version'] == (
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    )
    default_detail = await client.get(f'/api/v1/documents/{default_response.json()["document_id"]}')
    sentence_detail = await client.get(
        f'/api/v1/documents/{sentence_response.json()["document_id"]}'
    )
    assert default_detail.status_code == 200
    assert sentence_detail.status_code == 200
    assert default_detail.json()['chunking_strategy_version'] == CHUNKING_STRATEGY_VERSION
    assert sentence_detail.json()['chunking_strategy_version'] == (
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    )
    assert {chunk['chunking_strategy_version'] for chunk in default_detail.json()['chunks']} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert {chunk['chunking_strategy_version'] for chunk in sentence_detail.json()['chunks']} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }

    document_id = default_response.json()['document_id']
    default_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=_profile()
    )
    sentence_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json=_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
    )
    assert default_preview.status_code == 200, default_preview.text
    assert sentence_preview.status_code == 200, sentence_preview.text
    assert default_preview.json()['chunking_strategy_version'] == CHUNKING_STRATEGY_VERSION
    assert sentence_preview.json()['chunking_strategy_version'] == (
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    )
    assert [chunk['text'] for chunk in default_preview.json()['chunks']] != [
        chunk['text'] for chunk in sentence_preview.json()['chunks']
    ]
    assert {chunk['chunking_strategy_version'] for chunk in sentence_preview.json()['chunks']} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }
    assert default_preview.json()['preview_sha256'] != sentence_preview.json()['preview_sha256']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'invalid_version',
    [LEGACY_CHUNKING_STRATEGY_VERSION, 'recursive-boundaries-v3', 'unknown-strategy'],
)
async def test_registration_rejects_invalid_strategy(client, invalid_version):
    response = await _upload_text(client, chunking_strategy_version=invalid_version)

    assert response.status_code == 422, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'invalid_version',
    [None, LEGACY_CHUNKING_STRATEGY_VERSION, 'recursive-boundaries-v3', 'unknown-strategy'],
)
async def test_preview_and_adopt_reject_invalid_or_explicit_null_strategy(client, invalid_version):
    uploaded = await _upload_text(client)
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    valid_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=_profile()
    )
    assert valid_preview.status_code == 200, valid_preview.text

    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json=_profile(chunking_strategy_version=invalid_version),
    )
    adopt = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(chunking_strategy_version=invalid_version),
            'source_blocks_sha256': valid_preview.json()['source_blocks_sha256'],
            'preview_sha256': valid_preview.json()['preview_sha256'],
        },
    )

    assert preview.status_code == 422, preview.text
    assert adopt.status_code == 422, adopt.text


@pytest.mark.asyncio
async def test_adopt_binds_current_and_proposed_strategy_to_preview_signature(
    client, document_store
):
    uploaded = await _upload_text(client)
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    before = document_store.get(document_id)
    assert before is not None

    default_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=_profile()
    )
    sentence_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json=_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
    )
    assert default_preview.status_code == 200
    assert sentence_preview.status_code == 200

    mismatched = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
            'source_blocks_sha256': default_preview.json()['source_blocks_sha256'],
            'preview_sha256': default_preview.json()['preview_sha256'],
        },
    )
    assert mismatched.status_code == 409, mismatched.text
    unchanged = document_store.get(document_id)
    assert unchanged is not None
    assert unchanged.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert unchanged.chunks == before.chunks

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
            'source_blocks_sha256': sentence_preview.json()['source_blocks_sha256'],
            'preview_sha256': sentence_preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    assert {chunk.chunking_strategy_version for chunk in stored.chunks} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }

    stale_default = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(chunking_strategy_version=CHUNKING_STRATEGY_VERSION),
            'source_blocks_sha256': default_preview.json()['source_blocks_sha256'],
            'preview_sha256': default_preview.json()['preview_sha256'],
        },
    )
    assert stale_default.status_code == 409, stale_default.text
    still_stored = document_store.get(document_id)
    assert still_stored is not None
    assert still_stored.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)


@pytest.mark.asyncio
async def test_old_clients_inherit_stored_strategy_and_upgrade_legacy_to_default(
    client, document_store
):
    uploaded = await _upload_text(
        client,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    preview = await client.post(f'/api/v1/documents/{document_id}/chunk-preview', json=_profile())
    assert preview.status_code == 200, preview.text
    assert preview.json()['chunking_strategy_version'] == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(),
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    assert {chunk.chunking_strategy_version for chunk in stored.chunks} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }

    legacy_upload = await _upload_text(
        client,
        content=DIFFERENTIATING_TEXT + 'Legacy.',
        file_name='legacy.txt',
    )
    assert legacy_upload.status_code == 201, legacy_upload.text
    legacy_id = legacy_upload.json()['document_id']
    legacy_current = document_store.get(legacy_id)
    assert legacy_current is not None
    legacy_document = legacy_current.model_copy(
        update={
            'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION,
            'chunks': [
                chunk.model_copy(
                    update={'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION}
                )
                for chunk in legacy_current.chunks
            ],
        }
    )
    document_store.update(legacy_document)
    legacy_preview = await client.post(
        f'/api/v1/documents/{legacy_id}/chunk-preview', json=_profile()
    )
    assert legacy_preview.status_code == 200, legacy_preview.text
    assert legacy_preview.json()['chunking_strategy_version'] == CHUNKING_STRATEGY_VERSION
    legacy_adopted = await client.put(
        f'/api/v1/documents/{legacy_id}/chunk-profile',
        json={
            **_profile(),
            'source_blocks_sha256': legacy_preview.json()['source_blocks_sha256'],
            'preview_sha256': legacy_preview.json()['preview_sha256'],
        },
    )
    assert legacy_adopted.status_code == 200, legacy_adopted.text
    migrated = document_store.get(legacy_id)
    assert migrated is not None
    assert migrated.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert {chunk.chunking_strategy_version for chunk in migrated.chunks} == {
        CHUNKING_STRATEGY_VERSION
    }


@pytest.mark.asyncio
async def test_adopt_is_blocked_after_ingestion_lock(client, document_store):
    uploaded = await _upload_text(
        client,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json=_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
    )
    assert preview.status_code == 200, preview.text
    before = document_store.get(document_id)
    assert before is not None
    claimed = document_store.claim_ingestion(document_id, allow_unresolved_pages=True)
    assert claimed is not None
    assert claimed.ingest_status == 'processing'

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **_profile(chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )

    assert adopted.status_code == 409, adopted.text
    current = document_store.get(document_id)
    assert current is not None
    assert current.ingest_status == 'processing'
    assert current.chunking_strategy_version == before.chunking_strategy_version
    assert current.chunks == before.chunks


@pytest.mark.asyncio
async def test_ocr_single_and_batch_rebuilds_preserve_sentence_first_strategy(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'chunking_strategy_version': SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
        },
        files={'file': ('ocr.pdf', _text_pdf(['Page one.', 'Page two.']), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    current = document_store.get(document_id)
    assert current is not None
    assert current.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION

    updated_page = current.pages[0].model_copy(update={'text': 'Updated page one with more text.'})
    single_updated, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=current.pages[0],
        page=updated_page,
    )
    assert persisted is True
    assert single_updated.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
    assert {chunk.chunking_strategy_version for chunk in single_updated.chunks} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }

    enqueued = job_queue.enqueue('page_enrichment', {'document_id': document_id})
    claimed = job_queue.claim_next('test-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.job_id == enqueued.job_id
    assert claimed.lease_token is not None
    before_batch = document_store.get(document_id)
    assert before_batch is not None
    updates = [
        (page, page.model_copy(update={'text': f'Batch updated page {page.page_number}.'}))
        for page in before_batch.pages
    ]
    batch_updated, applied_pages = document_store.update_pages_for_job(
        document_id=document_id,
        updates=updates,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
    )
    assert applied_pages == [1, 2]
    assert batch_updated.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
    assert {chunk.chunking_strategy_version for chunk in batch_updated.chunks} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION


@pytest.mark.asyncio
async def test_ocr_rebuild_migrates_legacy_strategy_to_default(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('legacy-ocr.pdf', _text_pdf(['Legacy page.']), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    current = document_store.get(document_id)
    assert current is not None
    legacy = current.model_copy(
        update={
            'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION,
            'chunks': [
                chunk.model_copy(
                    update={'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION}
                )
                for chunk in current.chunks
            ],
        }
    )
    document_store.update(legacy)

    updated, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=current.pages[0],
        page=current.pages[0].model_copy(update={'text': 'Updated legacy page.'}),
    )

    assert persisted is True
    assert updated.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert {chunk.chunking_strategy_version for chunk in updated.chunks} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert document_store.get(document_id).chunking_strategy_version == CHUNKING_STRATEGY_VERSION


@pytest.mark.asyncio
async def test_chunk_preview_reports_reasons_retains_header_context_and_drops_headings(
    client, document_store
):
    source = (
        '# Fleet\n\n'
        '| Name | Value |\n'
        '| --- | --- |\n'
        + '\n'.join(f'| Row{index} | {"x" * 250} |' for index in range(8))
        + '\n\n# Short\n\nTiny.\n\n# Orphan\n'
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'chunk_min_characters': 300,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 32,
        },
        files={'file': ('tables.md', source.encode(), 'text/markdown')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    stored_before = document_store.get(document_id)
    assert stored_before is not None
    payload_before = _stored_payload(document_store, document_id)
    profile = {
        'chunk_min_characters': 300,
        'chunk_max_characters': 512,
        'chunk_overlap_characters': 32,
    }

    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile
    )

    assert preview.status_code == 200, preview.text
    body = preview.json()
    chunks = body['chunks']
    diagnostics = body['diagnostics']
    assert _stored_payload(document_store, document_id) == payload_before
    assert chunks
    assert all(len(chunk['text']) <= 512 for chunk in chunks)
    assert all(
        chunk['text_sha256'] == sha256_bytes(chunk['text'].encode()) for chunk in chunks
    )
    assert all(
        not all(locator['kind'] == 'heading' for locator in chunk['source_locators'])
        for chunk in chunks
    )
    table_chunks = [
        chunk
        for chunk in chunks
        if any(locator['kind'] == 'table_row' for locator in chunk['source_locators'])
    ]
    assert len(table_chunks) > 1
    assert all('Name | Value' in chunk['text'] for chunk in table_chunks)
    assert table_chunks[0]['text'].startswith('Fleet\nName | Value\n')
    assert all(
        chunk['text'].startswith('Fleet\nName | Value\n') for chunk in table_chunks[1:]
    )

    blocks_by_start = {
        block.locator.block_start: block for block in stored_before.source_blocks
    }
    header_block = next(
        block
        for block in stored_before.source_blocks
        if block.locator.kind == 'table_row'
        and block.locator.table_index == 0
        and block.locator.row_index == 0
    )
    for chunk in chunks:
        table_locators = [
            locator for locator in chunk['source_locators'] if locator['kind'] == 'table_row'
        ]
        if table_locators:
            assert any(
                locator['block_start'] == header_block.locator.block_start
                and locator['table_index'] == 0
                and locator['row_index'] == 0
                and locator['char_start'] == header_block.locator.char_start
                and locator['char_end'] == header_block.locator.char_end
                for locator in table_locators
            )
        for locator in chunk['source_locators']:
            assert locator['block_start'] is not None
            block = blocks_by_start[locator['block_start']]
            origin = block.locator.char_start if block.locator.char_start is not None else 0
            recovered = block.text[
                locator['char_start'] - origin : locator['char_end'] - origin
            ]
            assert recovered
            if locator['kind'] == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk['text']

    chunks_by_sequence = {chunk['sequence']: chunk for chunk in chunks}
    assert diagnostics['min_characters'] == 300
    assert diagnostics['max_characters'] == 512
    assert diagnostics['overlap_characters'] == 32
    assert diagnostics['chunk_count'] == len(chunks)
    assert diagnostics['below_min_chunk_count'] == len(diagnostics['below_min_chunks'])
    assert diagnostics['below_min_chunk_count'] == sum(
        len(chunk['text']) < 300 for chunk in chunks
    )
    for item in diagnostics['below_min_chunks']:
        chunk = chunks_by_sequence[item['sequence']]
        assert item['length'] == len(chunk['text']) < 300
        assert item['min_characters'] == 300
        assert item['overlap_characters'] == chunk['overlap_characters']
        assert item['reason'] in {
            'source_shorter_than_min',
            'section_boundary',
            'structure_boundary',
            'max_characters_budget',
        }
    short_chunk = next(
        chunk for chunk in chunks if chunk['section_path'] == ['Short']
    )
    assert any(
        item['sequence'] == short_chunk['sequence'] and item['reason'] == 'section_boundary'
        for item in diagnostics['below_min_chunks']
    )
    assert diagnostics['dropped_header_only_block_count'] == 1
    dropped = diagnostics['dropped_header_only_blocks'][0]
    dropped_block = blocks_by_start[dropped['block_start']]
    assert dropped_block.text == 'Orphan'
    assert dropped['document_id'] == document_id
    assert dropped['sequence'] == dropped_block.sequence
    assert dropped['kind'] == 'heading'
    assert dropped['char_start'] == dropped_block.locator.char_start
    assert dropped['char_end'] == dropped_block.locator.char_end
    assert dropped['length'] == len('Orphan')
    assert dropped['reason'] == 'no_adjacent_content'
    assert all(
        locator['block_start'] != dropped['block_start']
        for chunk in chunks
        for locator in chunk['source_locators']
    )

    repeat = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile
    )
    assert repeat.status_code == 200, repeat.text
    assert repeat.json() == body

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **profile,
            'source_blocks_sha256': body['source_blocks_sha256'],
            'preview_sha256': body['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    stored_after = document_store.get(document_id)
    assert stored_after is not None
    assert validate_document_source(stored_after)
    detail = await client.get(f'/api/v1/documents/{document_id}')
    assert detail.status_code == 200, detail.text
    assert detail.json()['chunks'] == adopted.json()['chunks']


@pytest.mark.asyncio
async def test_historical_heading_only_snapshot_remains_readable_without_rewrite(
    client, document_store
):
    legacy = _stored_document('legacy-heading-doc', CHUNKING_STRATEGY_VERSION)
    heading_text = 'Legacy heading'
    heading_locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(heading_text),
        section_path=(heading_text,),
    )
    heading_block = DocumentSourceBlock(
        block_id='legacy-heading-doc:txt:0',
        document_id='legacy-heading-doc',
        block_type='heading',
        text=heading_text,
        sequence=0,
        section_path=(heading_text,),
        locator=heading_locator,
    )
    legacy_chunk_text = f'{heading_text}\n'
    legacy_chunk = DocumentChunk(
        chunk_id=f'{SCOPE.corpus_id}:legacy-heading-doc:0',
        document_id='legacy-heading-doc',
        corpus_id=SCOPE.corpus_id,
        group_id=SCOPE.group_id,
        text=legacy_chunk_text,
        section_path=(heading_text,),
        source_locators=(heading_locator,),
        overlap_characters=0,
        sequence=0,
        text_sha256=sha256_bytes(legacy_chunk_text.encode()),
        parser_version='plain-text-structure-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    legacy_document = legacy.model_copy(
        update={
            'source_blocks': [heading_block],
            'chunks': [legacy_chunk],
            'ingest_status': 'not_started',
        }
    )
    document_store.save(legacy_document)
    payload_before = _stored_payload(document_store, 'legacy-heading-doc')

    detail = await client.get('/api/v1/documents/legacy-heading-doc')
    preview = await client.post(
        '/api/v1/documents/legacy-heading-doc/chunk-preview', json=_profile()
    )

    assert detail.status_code == 200, detail.text
    assert detail.json()['chunks'] == [legacy_chunk.model_dump(mode='json')]
    assert preview.status_code == 200, preview.text
    assert preview.json()['chunks'] == []
    assert preview.json()['diagnostics']['dropped_header_only_block_count'] == 1
    assert preview.json()['diagnostics']['dropped_header_only_blocks'][0][
        'block_start'
    ] == heading_block.locator.block_start
    assert _stored_payload(document_store, 'legacy-heading-doc') == payload_before
    stored = document_store.get('legacy-heading-doc')
    assert stored is not None
    assert stored.chunks == [legacy_chunk]
    assert validate_document_source(stored)


@pytest.mark.asyncio
async def test_high_overlap_profile_reports_target_effective_overlap_and_replays_source(
    client, document_store
):
    source = (
        '# Fleet\n\n'
        'Short alpha.\n\n'
        '| Name | Value |\n'
        '| --- | --- |\n'
        + '\n'.join(f'| Row{index} | {"word " * 12} |' for index in range(5))
        + '\n\nCafe\u0301 ' + 'e\u0301' * 30 + ' ' + '👨‍👩‍👧‍👦' * 3
        + '\n\n' + 'Supercalifragilistic' * 8 + '\n'
    )
    uploaded = await _upload_text(
        client,
        content=source,
        file_name='profile.md',
        chunk_min_characters=0,
        chunk_max_characters=256,
        chunk_overlap_characters=200,
    )
    assert uploaded.status_code == 201, uploaded.text
    summary = uploaded.json()
    document_id = summary['document_id']
    assert summary['chunk_overlap_characters'] == 200
    stored_before = document_store.get(document_id)
    assert stored_before is not None
    assert stored_before.chunk_overlap_characters == 200
    assert validate_document_source(stored_before)
    payload_before = _stored_payload(document_store, document_id)
    stored_chunks = stored_before.chunks
    assert len(stored_chunks) > 1
    assert all(chunk.text for chunk in stored_chunks)
    assert all(len(chunk.text) <= 256 for chunk in stored_chunks)
    assert all(
        chunk.overlap_characters <= effective_chunk_overlap(200, 256) == 85
        for chunk in stored_chunks
    )
    assert 0 < max(chunk.overlap_characters for chunk in stored_chunks) <= 85
    assert all(
        chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in stored_chunks
    )
    for chunk in stored_chunks:
        if any(locator.kind == 'table_row' for locator in chunk.source_locators):
            assert chunk.text.count('Name | Value') == 1

    profile = {
        'chunk_min_characters': 0,
        'chunk_max_characters': 256,
        'chunk_overlap_characters': 200,
    }
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body['chunk_overlap_characters'] == 200
    assert body['effective_overlap_characters'] == 85
    assert body['diagnostics']['overlap_characters'] == 200
    assert body['diagnostics']['effective_overlap_characters'] == 85
    assert body['chunks'] == [chunk.model_dump(mode='json') for chunk in stored_chunks]
    assert not any(
        key in body for key in ('storage_key', 'ingest_lease_token', 'source_blocks')
    )
    assert _stored_payload(document_store, document_id) == payload_before

    repeat = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile
    )
    assert repeat.status_code == 200
    assert repeat.json() == body

    sentence_first = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={**profile, 'chunking_strategy_version': SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION},
    )
    assert sentence_first.status_code == 200, sentence_first.text
    sentence_body = sentence_first.json()
    assert sentence_body['chunking_strategy_version'] == (
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    )
    assert sentence_body['diagnostics']['overlap_characters'] == 200
    assert sentence_body['diagnostics']['effective_overlap_characters'] == 85
    assert all(len(chunk['text']) <= 256 for chunk in sentence_body['chunks'])
    assert all(chunk['overlap_characters'] <= 85 for chunk in sentence_body['chunks'])
    assert all(
        chunk['chunking_strategy_version'] == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
        for chunk in sentence_body['chunks']
    )
    assert _stored_payload(document_store, document_id) == payload_before

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **profile,
            'source_blocks_sha256': body['source_blocks_sha256'],
            'preview_sha256': body['preview_sha256'],
        },
    )
    assert adopted.status_code == 200, adopted.text
    stored_after = document_store.get(document_id)
    assert stored_after is not None
    assert stored_after.chunk_overlap_characters == 200
    assert stored_after.chunks == stored_chunks
    assert validate_document_source(stored_after)
