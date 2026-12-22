from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
from business_core.documents import (
    DocumentChunk,
    DocumentSourceBlock,
    PageContent,
    SourceLocator,
    sha256_bytes,
)

from graph_service.business.document_integrity import (
    DocumentIntegrityError,
    validate_document_pages,
    validate_document_source,
)

TEXT = 'Alpha supports Beta.'
STABLE_SNAPSHOT = '38dab235cdfce40419d9716e2ddc86b3ab772a9225b718593d2a70b4c4bd62bb'
BlockType = Literal['paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block']
LocatorKind = Literal[
    'pdf_page', 'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
]


def _block(
    text: str = TEXT,
    *,
    sequence: int = 0,
    block_type: BlockType = 'paragraph',
    kind: LocatorKind = 'paragraph',
    char_start: int | None = 0,
    char_end: int | None = None,
) -> DocumentSourceBlock:
    if char_start is not None and char_end is None:
        char_end = char_start + len(text)
    return DocumentSourceBlock(
        block_id=f'document:txt:{sequence}',
        document_id='document',
        block_type=block_type,
        text=text,
        sequence=sequence,
        locator=SourceLocator(
            kind=kind,
            block_start=sequence,
            block_end=sequence,
            char_start=char_start,
            char_end=char_end,
        ),
    )


def _chunk(
    text: str = TEXT,
    *,
    locators: tuple[SourceLocator, ...] = (),
    sequence: int = 0,
    chunk_id: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id or f'corpus:document:{sequence}',
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        text=text,
        page_start=page_start,
        page_end=page_end,
        source_locators=locators,
        sequence=sequence,
        text_sha256=sha256_bytes(text.encode()),
        parser_version='parser-v1',
        chunking_strategy_version='recursive-boundaries-v2',
    )


def _document(
    *,
    pages: tuple[PageContent, ...] = (),
    source_blocks: tuple[DocumentSourceBlock, ...] = (),
    chunks: tuple[DocumentChunk, ...] = (),
    page_count: int | None = None,
) -> SimpleNamespace:
    if page_count is None:
        page_count = max((page.page_number for page in pages), default=0)
    return SimpleNamespace(
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        file_sha256='a' * 64,
        parser_version='parser-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        chunk_min_characters=0,
        chunk_max_characters=4_000,
        chunk_overlap_characters=400,
        page_count=page_count,
        pages=pages,
        source_blocks=source_blocks,
        chunks=chunks,
    )


def test_validate_document_source_keeps_valid_snapshot_stable() -> None:
    block = _block()
    locator = SourceLocator(
        kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(TEXT)
    )
    page = PageContent(document_id='document', page_number=1, text=TEXT)
    chunk = _chunk(locators=(locator,), page_start=1, page_end=1)
    document = _document(pages=(page,), source_blocks=(block,), chunks=(chunk,))

    first = validate_document_source(document, requested_document_id='document')
    second = validate_document_source(document, requested_document_id='document')

    assert first == second == STABLE_SNAPSHOT


def test_validate_document_source_accepts_legacy_page_only_sources() -> None:
    page = PageContent(document_id='document', page_number=1, text='Legacy page text.')
    without_locators = _chunk(
        'Legacy page text.',
        page_start=1,
        page_end=1,
        chunk_id='corpus:document:legacy-no-locator',
    )
    with_page_locator = _chunk(
        'Legacy page text.',
        locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
        sequence=1,
        chunk_id='corpus:document:legacy-page-locator',
        page_start=1,
        page_end=1,
    )
    document = _document(
        pages=(page,),
        chunks=(without_locators, with_page_locator),
    )

    snapshot = validate_document_source(document)

    assert snapshot is not None and len(snapshot) == 64


def test_validate_document_source_accepts_block_locator_without_character_offsets() -> None:
    block = _block(char_start=None, char_end=None)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=0)
    document = _document(source_blocks=(block,), chunks=(_chunk(locators=(locator,)),))

    assert validate_document_source(document) is not None


def test_validate_document_source_accepts_block_local_offsets_without_block_char_bounds() -> None:
    block = _block(char_start=None, char_end=None)
    locator = SourceLocator(
        kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(TEXT)
    )
    document = _document(source_blocks=(block,), chunks=(_chunk(locators=(locator,)),))

    assert validate_document_source(document) is not None


def test_validate_document_source_accepts_heading_context_region_bounds() -> None:
    heading = _block('第一章', sequence=0, block_type='heading', kind='pdf_page', char_end=5)
    paragraph = _block('正文段落。', sequence=1, kind='pdf_page', char_start=5, char_end=10)
    locators = (
        SourceLocator(
            kind='pdf_page',
            block_start=1,
            block_end=1,
            page_start=1,
            page_end=1,
            char_start=5,
            char_end=10,
        ),
        SourceLocator(
            kind='pdf_page',
            block_start=0,
            block_end=0,
            page_start=1,
            page_end=1,
            char_start=0,
            char_end=5,
        ),
    )
    page = PageContent(document_id='document', page_number=1, text_blocks=('第一章', '正文段落。'))
    chunk = _chunk(
        '第一章\n正文段落。',
        locators=locators,
        page_start=1,
        page_end=1,
    )
    document = _document(
        pages=(page,),
        source_blocks=(heading, paragraph),
        chunks=(chunk,),
    )

    assert validate_document_source(document) is not None


@pytest.mark.parametrize(('block_start', 'block_end'), [(0, 0), (999, 999), (0, 999)])
def test_validate_document_source_rejects_dangling_block_locator_with_no_blocks(
    block_start: int, block_end: int
) -> None:
    locator = SourceLocator(kind='paragraph', block_start=block_start, block_end=block_end)
    document = _document(chunks=(_chunk(locators=(locator,)),))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


@pytest.mark.parametrize(
    ('block_char_start', 'locator_char_start', 'locator_char_end'),
    [
        (0, 0, len(TEXT) + 1),
        (0, len(TEXT), len(TEXT) + 1),
        (10, 9, 10 + len(TEXT)),
    ],
)
def test_validate_document_source_rejects_locator_range_outside_referenced_block(
    block_char_start: int,
    locator_char_start: int,
    locator_char_end: int,
) -> None:
    block = _block(char_start=block_char_start)
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=0,
        char_start=locator_char_start,
        char_end=locator_char_end,
    )
    document = _document(source_blocks=(block,), chunks=(_chunk(locators=(locator,)),))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


@pytest.mark.parametrize(
    ('chunk_text', 'char_start', 'char_end'),
    [
        ('Unrelated synthetic chunk body.', 0, len(TEXT)),
        (TEXT, 2, 2),
    ],
)
def test_validate_document_source_rejects_unrecoverable_source_fragment(
    chunk_text: str,
    char_start: int,
    char_end: int,
) -> None:
    block = _block()
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=0,
        char_start=char_start,
        char_end=char_end,
    )
    document = _document(
        source_blocks=(block,),
        chunks=(_chunk(chunk_text, locators=(locator,)),),
    )

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_duplicate_page_numbers() -> None:
    first = PageContent(document_id='document', page_number=1, text='First page.')
    duplicate = PageContent(document_id='document', page_number=1, text='Duplicate page.')
    document = _document(pages=(first, duplicate), page_count=1)

    with pytest.raises(DocumentIntegrityError):
        validate_document_pages(document)
    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_duplicate_chunk_sequences() -> None:
    block = _block()
    locator = SourceLocator(
        kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(TEXT)
    )
    first = _chunk(locators=(locator,), sequence=0, chunk_id='corpus:document:first')
    duplicate = _chunk(locators=(locator,), sequence=0, chunk_id='corpus:document:duplicate')
    document = _document(source_blocks=(block,), chunks=(first, duplicate))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)
