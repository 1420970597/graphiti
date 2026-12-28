import json
import sqlite3
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any, cast

import pytest
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    CorpusScope,
    DocumentManifest,
    PageContent,
    build_document_integrity_report,
    chunk_source_blocks,
    sha256_bytes,
    source_blocks_from_pages,
)
from business_core.parsers import (
    PAGE_RENDER_TOO_LARGE_ERROR,
    PageRenderTooLargeError,
)

from graph_service.business import document_store as document_store_module
from graph_service.business import page_enrichment_work as page_enrichment_work_module
from graph_service.business.document_store import (
    DocumentStore,
    StoredDocument,
    page_needs_enrichment,
)
from graph_service.business.documents_router import _summary
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.page_enrichment import OpenAICompatiblePageEnricher
from graph_service.business.page_enrichment_work import enrich_document_pages_work


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


@pytest.fixture
def job_queue(document_store):
    queue = SQLiteJobQueue(document_store.database_path)
    yield queue
    queue.close()


class _FakeCompletions:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def create(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(self.payload)),
                )
            ]
        )


class _FakeClient:
    def __init__(self, payload: dict[str, object]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payload))


def _enrich_page(
    *,
    extracted_text: str,
    ocr_text: str,
    image_description: str,
    has_embedded_images: bool = True,
    document_id: str = 'visual-document',
    page_number: int = 1,
) -> PageContent:
    enricher = OpenAICompatiblePageEnricher(
        api_key='test-key',
        base_url=None,
        model_id='vision-test-model',
    )
    cast(Any, enricher).client = _FakeClient(
        {
            'ocr_text': ocr_text,
            'image_description': image_description,
            'confidence': 0.93,
        }
    )
    return enricher.enrich(
        document_id=document_id,
        page_number=page_number,
        extracted_text=extracted_text,
        page_png=b'rendered-page',
        has_embedded_images=has_embedded_images,
    )


_ORIGINAL_PDF_BYTES = b'original-pdf'


def _new_document(document_id: str, pages: list[PageContent]) -> StoredDocument:
    scope = CorpusScope(
        corpus_id='public-books',
        group_id='public-books-graph',
        display_name='Public books',
    )
    source_blocks = source_blocks_from_pages(pages)
    manifest = DocumentManifest(
        document_id=document_id,
        file_name=f'{document_id}.pdf',
        file_sha256=sha256_bytes(_ORIGINAL_PDF_BYTES),
        parser_version='page-enrichment-test-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        page_count=len(pages),
        status='parsed',
    )
    return StoredDocument(
        **manifest.model_dump(),
        corpus_id=scope.corpus_id,
        group_id=scope.group_id,
        storage_key=f'{document_id}.pdf',
        pages=pages,
        source_blocks=source_blocks,
        chunks=chunk_source_blocks(
            source_blocks,
            scope=scope,
            parser_version=manifest.parser_version,
            max_characters=manifest.chunk_max_characters,
            overlap_characters=manifest.chunk_overlap_characters,
            min_characters=manifest.chunk_min_characters,
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        ),
        integrity_report=build_document_integrity_report(len(pages), pages),
    )


def _save_document(store: DocumentStore, document: StoredDocument) -> None:
    saved, created = store.save(document)
    assert created is True
    assert saved.document_id == document.document_id
    (store.storage_path / document.storage_key).write_bytes(_ORIGINAL_PDF_BYTES)


def test_concurrent_document_store_initialization_serializes_legacy_migration(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = str(tmp_path / 'concurrent-business.db')
    connection = sqlite3.connect(database_path)
    connection.execute(
        """CREATE TABLE business_graph_extraction_profiles (
            group_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            profile_hash TEXT NOT NULL UNIQUE,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(group_id, version)
        )"""
    )
    connection.execute(
        'INSERT INTO business_graph_extraction_profiles VALUES (?, ?, ?, ?, ?)',
        ('public-books-graph', 1, 'profile-hash', '{}', '2026-01-01T00:00:00+00:00'),
    )
    connection.commit()
    connection.close()

    migration_check = Barrier(2)
    real_connect = sqlite3.connect

    class SynchronizedCursor:
        def __init__(self, cursor: sqlite3.Cursor) -> None:
            self.cursor = cursor

        def fetchall(self):
            rows = self.cursor.fetchall()
            migration_check.wait(timeout=5)
            return rows

        def __getattr__(self, name: str):
            return getattr(self.cursor, name)

    class SynchronizedConnection:
        def __init__(self, wrapped: sqlite3.Connection) -> None:
            self.wrapped = wrapped

        def execute(
            self,
            sql: str,
            parameters: Sequence[object] | Mapping[str, object] = (),
            /,
        ):
            cursor = self.wrapped.execute(sql, parameters)
            if sql == "PRAGMA index_list('business_graph_extraction_profiles')":
                return SynchronizedCursor(cursor)
            return cursor

        def __setattr__(self, name: str, value: object) -> None:
            if name == 'wrapped':
                object.__setattr__(self, name, value)
            else:
                setattr(self.wrapped, name, value)

        def __getattr__(self, name: str):
            return getattr(self.wrapped, name)

    def synchronized_connect(*args: Any, **kwargs: Any):
        return SynchronizedConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(document_store_module.sqlite3, 'connect', synchronized_connect)

    def initialize_store() -> DocumentStore:
        return DocumentStore(database_path, str(tmp_path / 'documents'))

    stores: list[DocumentStore] = []
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            stores = list(executor.map(lambda _index: initialize_store(), range(2)))

        inspector = real_connect(database_path)
        table_names = {
            row[0]
            for row in inspector.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        profile_indexes = inspector.execute(
            "PRAGMA index_list('business_graph_extraction_profiles')"
        ).fetchall()
        inspector.close()
        assert 'business_graph_extraction_profiles_legacy' not in table_names
        assert not any(index[2] and index[3] == 'u' for index in profile_indexes)
        for store in stores:
            profile = store.get_graph_extraction_profile('public-books-graph')
            assert profile['profile_version'] == 1
            assert profile['profile_hash'] == 'profile-hash'
    finally:
        for store in stores:
            store.close()


def test_page_enrichment_merges_partially_overlapping_ocr_sentences() -> None:
    page = _enrich_page(
        extracted_text='Alpha fleet sailed at dawn. Bravo held the northern line.',
        ocr_text='Bravo held the northern line. Charlie changed course at noon.',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == (
        'Alpha fleet sailed at dawn. Bravo held the northern line.\nCharlie changed course at noon.'
    )
    assert page.text.count('Bravo held the northern line.') == 1
    assert page.ocr_status == 'completed'


def test_page_enrichment_dedupes_ocr_prefix_extension() -> None:
    page = _enrich_page(
        extracted_text='Alpha fleet sailed at dawn.',
        ocr_text='Alpha fleet sailed at dawn. Bravo held the northern line.',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == ('Alpha fleet sailed at dawn.\nBravo held the northern line.')
    assert page.text.count('Alpha fleet sailed at dawn.') == 1
    assert page.ocr_status == 'completed'


def test_page_enrichment_keeps_identical_text_once() -> None:
    page = _enrich_page(
        extracted_text='Height 120 cm.',
        ocr_text='Height 120 cm.',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == 'Height 120 cm.'


def test_page_enrichment_preserves_ocr_label_around_nested_selectable_digits() -> None:
    page = _enrich_page(
        extracted_text='12',
        ocr_text='Height 120 cm.',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == '12\nHeight 120 cm.'
    assert '120 cm.' in page.text


def test_page_enrichment_keeps_ocr_label_nested_in_selectable_measurement() -> None:
    page = _enrich_page(
        extracted_text='Height 120 cm.',
        ocr_text='12',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == 'Height 120 cm.\n12'
    assert 'Height 120 cm.' in page.text


@pytest.mark.parametrize(
    ('selectable', 'ocr'),
    [
        ('12', 'Height 12.5 cm.'),
        ('Height 12.5 cm.', '12'),
        ('Height 12.5 cm.', '5 cm.'),
        ('The stated depth is 12', '12.5 cm on the scale.'),
        ('12', 'Distance 12,500 km.'),
        ('Temperature -12 °C.', '12 °C.'),
        ('12', 'Humidity 12%.'),
        ('i', 'İ'),
    ],
)
def test_page_enrichment_preserves_numeric_and_unicode_boundaries(
    selectable: str,
    ocr: str,
) -> None:
    page = _enrich_page(
        extracted_text=selectable,
        ocr_text=ocr,
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == f'{selectable}\n{ocr}'


def test_page_enrichment_dedupes_ocr_contained_at_word_boundary() -> None:
    page = _enrich_page(
        extracted_text='Diameter 12 mm at the rim.',
        ocr_text='12 mm',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == 'Diameter 12 mm at the rim.'


def test_page_enrichment_keeps_ocr_context_around_boundary_contained_selectable_text() -> None:
    page = _enrich_page(
        extracted_text='12 mm',
        ocr_text='Rim 12 mm wide',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == '12 mm\nRim\nwide'


def test_page_enrichment_preserves_measurement_across_partial_overlap() -> None:
    page = _enrich_page(
        extracted_text='Shaft depth 120 cm',
        ocr_text='120 cm below grade',
        image_description='',
        has_embedded_images=False,
    )

    assert page.text == 'Shaft depth 120 cm\nbelow grade'


def test_page_enrichment_rejects_empty_vision_response() -> None:
    with pytest.raises(ValueError, match='empty response'):
        _enrich_page(
            extracted_text='',
            ocr_text='   ',
            image_description='',
            has_embedded_images=True,
        )


def test_document_summary_exposes_source_declarations() -> None:
    document = _new_document(
        'metadata-document',
        [
            PageContent(
                document_id='metadata-document',
                page_number=1,
                text='A registered source page.',
            )
        ],
    ).model_copy(
        update={
            'author': 'Example Author',
            'source_url': 'https://sources.example/document',
            'authorization_note': 'Authorized for offline training.',
            'usage_note': 'Evaluation and training use only.',
        }
    )

    summary = _summary(document)

    assert summary.author == 'Example Author'
    assert summary.source_url == 'https://sources.example/document'
    assert summary.authorization_note == 'Authorized for offline training.'
    assert summary.usage_note == 'Evaluation and training use only.'


def test_visual_description_resolves_empty_ocr_without_ingestion_override(
    document_store: DocumentStore,
) -> None:
    original_page = PageContent(
        document_id='visual-document',
        page_number=1,
        ocr_status='pending',
        image_status='unresolved',
    )
    _save_document(document_store, _new_document('visual-document', [original_page]))

    enriched_page = _enrich_page(
        extracted_text='',
        ocr_text='',
        image_description='A map shows two fleets approaching the northern strait.',
    )
    updated, persisted = document_store.update_page(
        document_id='visual-document',
        expected_page=original_page,
        page=enriched_page,
    )

    assert persisted is True
    assert enriched_page.text == ''
    assert enriched_page.ocr_status == 'completed'
    assert enriched_page.image_status == 'completed'
    assert enriched_page.image_description == (
        'A map shows two fleets approaching the northern strait.'
    )
    assert not page_needs_enrichment(enriched_page)
    assert _summary(updated).unresolved_pages == []
    assert [chunk.text for chunk in updated.chunks] == [
        'A map shows two fleets approaching the northern strait.'
    ]

    claimed = document_store.claim_ingestion(
        'visual-document',
        allow_unresolved_pages=False,
    )
    assert claimed is not None
    assert claimed.ingest_status == 'processing'


def test_enriched_measurement_survives_source_blocks_chunks_and_ingestion_claim(
    document_store: DocumentStore,
) -> None:
    document_id = 'measurement-document'
    original_page = PageContent(
        document_id=document_id,
        page_number=1,
        ocr_status='pending',
        image_status='unresolved',
    )
    _save_document(document_store, _new_document(document_id, [original_page]))

    enriched_page = _enrich_page(
        extracted_text='12',
        ocr_text='Height 120 cm.',
        image_description='',
        has_embedded_images=False,
        document_id=document_id,
    )
    assert enriched_page.text == '12\nHeight 120 cm.'
    assert enriched_page.document_id == document_id
    assert enriched_page.page_number == 1
    assert enriched_page.enrichment_model_id == 'vision-test-model'

    updated, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=original_page,
        page=enriched_page,
    )

    assert persisted is True
    assert updated.pages[0].text == '12\nHeight 120 cm.'
    assert updated.pages[0].enrichment_model_id == 'vision-test-model'
    assert [block.text for block in updated.source_blocks] == ['12\nHeight 120 cm.']
    assert [block.locator.enrichment_model_ids for block in updated.source_blocks] == [
        ('vision-test-model',)
    ]
    assert [chunk.text for chunk in updated.chunks] == ['12\nHeight 120 cm.']
    assert [chunk.enrichment_model_ids for chunk in updated.chunks] == [('vision-test-model',)]

    claimed = document_store.claim_ingestion(document_id, allow_unresolved_pages=False)
    assert claimed is not None
    assert claimed.ingest_status == 'processing'


@pytest.mark.asyncio
async def test_page_enrichment_attempt_rebuilds_and_persists_document_once(
    document_store: DocumentStore,
    job_queue: SQLiteJobQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = 'batch-document'
    pages = [
        PageContent(
            document_id=document_id,
            page_number=page_number,
            ocr_status='pending',
            image_status='unresolved',
        )
        for page_number in range(1, 4)
    ]
    _save_document(document_store, _new_document(document_id, pages))
    calls = {1: 0, 2: 0, 3: 0}

    class Parser:
        def render_page(self, _pdf_bytes: bytes, _page_number: int):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs: Any) -> None:
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs: Any) -> PageContent:
            page_number = kwargs['page_number']
            calls[page_number] += 1
            if page_number == 2 and calls[page_number] == 1:
                raise RuntimeError('temporary vision service failure')
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=page_number,
                text=f'Recognized page {page_number}.',
                ocr_status='completed',
                image_status='completed',
                image_description=f'Diagram on page {page_number}.',
                enrichment_model_id=self.model_id,
            )

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    rebuild_counts = {'source_blocks': 0, 'chunks': 0}
    real_source_blocks = document_store_module.source_blocks_from_pages
    real_chunk_source_blocks = document_store_module.chunk_source_blocks

    def count_source_blocks(page_values: list[PageContent]):
        rebuild_counts['source_blocks'] += 1
        return real_source_blocks(page_values)

    def count_chunk_source_blocks(*args: Any, **kwargs: Any):
        rebuild_counts['chunks'] += 1
        return real_chunk_source_blocks(*args, **kwargs)

    monkeypatch.setattr(
        document_store_module,
        'source_blocks_from_pages',
        count_source_blocks,
    )
    monkeypatch.setattr(
        document_store_module,
        'chunk_source_blocks',
        count_chunk_source_blocks,
    )
    statements: list[str] = []
    document_store._connection.set_trace_callback(statements.append)
    queued = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'public-books',
            'graph_scope': 'public-books-graph',
            'page_numbers': [1, 2, 3],
        },
    )
    claimed = job_queue.claim_next('page-enrichment-test-worker')
    assert claimed is not None
    assert claimed.lease_token is not None
    lease_token = claimed.lease_token

    async def run_attempt() -> dict[str, Any]:
        return await enrich_document_pages_work(
            document_id,
            [1, 2, 3],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id=str(claimed.job_id),
            lease_token=lease_token,
            page_concurrency=2,
            check_cancelled=lambda: job_queue.check_cancelled(claimed.job_id, lease_token),
            on_progress=lambda _stage, _value, _detail: None,
        )

    with pytest.raises(RuntimeError, match='page enrichment failed for pages 2'):
        await run_attempt()

    partially_enriched = document_store.get(document_id)
    assert partially_enriched is not None
    assert [page.ocr_status for page in partially_enriched.pages] == [
        'completed',
        'failed',
        'completed',
    ]
    assert [page.image_status for page in partially_enriched.pages] == [
        'completed',
        'failed',
        'completed',
    ]
    assert rebuild_counts == {'source_blocks': 1, 'chunks': 1}
    assert (
        len(
            [
                statement
                for statement in statements
                if statement.startswith('UPDATE business_documents')
            ]
        )
        == 1
    )

    statements.clear()
    rebuild_counts = {'source_blocks': 0, 'chunks': 0}
    result = await run_attempt()

    assert result == {
        'processed_pages': [2],
        'skipped_pages': [1, 3],
        'failed_pages': [],
        'count_scope': 'current_attempt',
    }
    assert calls == {1: 1, 2: 2, 3: 1}
    assert rebuild_counts == {'source_blocks': 1, 'chunks': 1}
    assert (
        len(
            [
                statement
                for statement in statements
                if statement.startswith('UPDATE business_documents')
            ]
        )
        == 1
    )
    completed = document_store.get(document_id)
    assert completed is not None
    assert [page.ocr_status for page in completed.pages] == ['completed'] * 3
    assert [page.image_status for page in completed.pages] == ['completed'] * 3
    assert [page.enrichment_model_id for page in completed.pages] == ['vision-test-model'] * 3
    assert [page.page_number for page in completed.pages] == [1, 2, 3]
    assert queued.job_id == claimed.job_id


@pytest.mark.asyncio
async def test_page_enrichment_worker_marks_an_oversized_render_failed(
    document_store: DocumentStore,
    job_queue: SQLiteJobQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = 'oversized-render-document'
    _save_document(
        document_store,
        _new_document(
            document_id,
            [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    ocr_status='pending',
                    image_status='unresolved',
                )
            ],
        ),
    )
    renders: list[int] = []
    enrichments: list[int] = []

    class Parser:
        def render_page(self, _pdf_bytes: bytes, page_number: int):
            renders.append(page_number)
            raise PageRenderTooLargeError(PAGE_RENDER_TOO_LARGE_ERROR)

    class Enricher:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def enrich(self, **kwargs: Any) -> PageContent:
            enrichments.append(kwargs['page_number'])
            raise AssertionError('an oversized page must not reach the enricher')

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'public-books',
            'graph_scope': 'public-books-graph',
            'page_numbers': [1],
        },
    )
    claimed = job_queue.claim_next('oversized-render-worker')
    assert claimed is not None
    assert claimed.lease_token is not None

    with pytest.raises(RuntimeError, match='page enrichment failed for pages 1'):
        await enrich_document_pages_work(
            document_id,
            [1],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
            page_concurrency=1,
            check_cancelled=lambda: job_queue.check_cancelled(claimed.job_id, claimed.lease_token),
            on_progress=lambda _stage, _value, _detail: None,
        )

    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.pages[0].ocr_status == 'failed'
    assert stored.pages[0].image_status == 'failed'
    assert renders == [1]
    assert enrichments == []


@pytest.mark.asyncio
async def test_page_enrichment_worker_rejects_mismatched_stored_pdf_without_page_changes(
    document_store: DocumentStore,
    job_queue: SQLiteJobQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = 'mismatched-source-document'
    pages = [
        PageContent(
            document_id=document_id,
            page_number=1,
            ocr_status='pending',
            image_status='unresolved',
        )
    ]
    document = _new_document(document_id, pages)
    _save_document(document_store, document)
    (document_store.storage_path / document.storage_key).write_bytes(b'other-book-pdf')
    calls = {'parser': 0, 'enricher': 0}

    class Parser:
        def __init__(self) -> None:
            calls['parser'] += 1

    class Enricher:
        def __init__(self, **kwargs: Any) -> None:
            calls['enricher'] += 1

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    queued = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'public-books',
            'graph_scope': 'public-books-graph',
            'page_numbers': [1],
        },
    )
    claimed = job_queue.claim_next('mismatch-test-worker')
    assert claimed is not None
    lease_token = claimed.lease_token
    assert lease_token is not None
    before = document_store.get(document_id)
    assert before is not None

    with pytest.raises(ValueError) as error:
        await enrich_document_pages_work(
            document_id,
            [1],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id=str(claimed.job_id),
            lease_token=lease_token,
            page_concurrency=1,
            check_cancelled=lambda: job_queue.check_cancelled(claimed.job_id, lease_token),
            on_progress=lambda _stage, _value, _detail: None,
        )

    assert document_store.get(document_id) == before
    assert calls == {'parser': 0, 'enricher': 0}
    message = str(error.value)
    assert 'stored PDF' in message
    assert document.file_sha256 not in message
    assert 'other-book-pdf' not in message
    assert 'original-pdf' not in message
    assert queued.job_id == claimed.job_id
