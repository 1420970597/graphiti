import pytest

from business_core.documents import (
    CorpusScope,
    PageContent,
    build_document_integrity_report,
    chunk_pages,
    sha256_bytes,
)
from business_core.parsers import CallbackPageEnricher, DefaultPageEnricher


def test_chunk_pages_preserves_document_scope_and_source_pages() -> None:
    scope = CorpusScope(corpus_id='corpus-a', group_id='graph-a', display_name='Corpus A')
    pages = [
        PageContent(document_id='book-b', page_number=1, text='B' * 80),
        PageContent(document_id='book-a', page_number=2, text='second page text'),
        PageContent(document_id='book-a', page_number=1, text='first page text'),
    ]

    chunks = chunk_pages(
        pages,
        scope=scope,
        parser_version='parser-1',
        max_characters=256,
        overlap_characters=32,
    )

    assert {chunk.document_id for chunk in chunks} == {'book-a', 'book-b'}
    book_a = next(chunk for chunk in chunks if chunk.document_id == 'book-a')
    assert (book_a.page_start, book_a.page_end) == (1, 2)
    assert book_a.group_id == scope.group_id
    assert book_a.text_sha256 == sha256_bytes(book_a.text.encode())


def test_chunk_pages_splits_long_pages_with_bounded_chunks() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    pages = [PageContent(document_id='book', page_number=1, text='word ' * 500)]

    chunks = chunk_pages(
        pages,
        scope=scope,
        parser_version='parser-1',
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert [chunk.sequence for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.page_start == chunk.page_end == 1 for chunk in chunks)


def test_chunk_pages_rejects_invalid_limits() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    with pytest.raises(ValueError, match='at least 256'):
        chunk_pages([], scope=scope, parser_version='parser-1', max_characters=32)


def test_default_enricher_exposes_ocr_and_image_gaps() -> None:
    result = DefaultPageEnricher().enrich(
        document_id='book',
        page_number=3,
        extracted_text='',
        page_png=b'page image',
        has_embedded_images=True,
    )
    assert result.ocr_status == 'pending'
    assert result.image_status == 'unresolved'


def test_callback_enricher_attaches_ocr_and_visual_results() -> None:
    enricher = CallbackPageEnricher(
        ocr=lambda _image: ('scanned page', 0.94),
        describe_images=lambda _image: 'chart with a labeled axis',
    )
    result = enricher.enrich(
        document_id='book',
        page_number=4,
        extracted_text='',
        page_png=b'page image',
        has_embedded_images=True,
    )
    assert result.text == 'scanned page'
    assert result.ocr_status == 'completed'
    assert result.ocr_confidence == 0.94
    assert result.image_description == 'chart with a labeled axis'


def test_document_integrity_reports_gaps_duplicates_and_visual_work_separately() -> None:
    pages = [
        PageContent(document_id='book', page_number=1, text='Repeated   text'),
        PageContent(document_id='book', page_number=2, text='', ocr_status='pending'),
        PageContent(
            document_id='book',
            page_number=4,
            text='repeated text',
            image_status='unresolved',
        ),
    ]

    report = build_document_integrity_report(4, pages)

    assert report.declared_page_count == 4
    assert report.declared_page_count_verified is True
    assert report.parsed_page_count == 3
    assert report.missing_pages == [3]
    assert report.duplicate_text_pages == [1, 4]
    assert report.empty_text_pages == [2]
    assert report.visual_pages == [4]
    assert report.unresolved_visual_pages == [4]
    assert report.structure_complete is False


def test_blank_pages_do_not_make_complete_page_structure_incomplete() -> None:
    pages = [
        PageContent(document_id='blank-book', page_number=1, ocr_status='pending'),
        PageContent(document_id='blank-book', page_number=2, ocr_status='pending'),
    ]

    report = build_document_integrity_report(2, pages)

    assert report.empty_text_pages == [1, 2]
    assert report.visual_pages == []
    assert report.unresolved_visual_pages == []
    assert report.structure_complete is True
