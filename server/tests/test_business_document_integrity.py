from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace
from typing import Any, Literal
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from business_core.document_formats import parse_text_document
from business_core.documents import (
    CorpusScope,
    DocumentChunk,
    DocumentSourceBlock,
    PageContent,
    PdfLayoutItem,
    SourceLocator,
    chunk_source_blocks,
    sha256_bytes,
    source_blocks_from_pages,
)

from graph_service.business.document_integrity import (
    DocumentIntegrityError,
    DocumentSourceSnapshotMismatchError,
    validate_document_pages,
    validate_document_source,
)

TEXT = 'Alpha supports Beta.'
STABLE_SNAPSHOT = '38dab235cdfce40419d9716e2ddc86b3ab772a9225b718593d2a70b4c4bd62bb'
BlockType = Literal['paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block']
LocatorKind = Literal[
    'pdf_page', 'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
]
PartRole = Literal['header', 'footer', 'footnote', 'endnote', 'comment']


def _block(
    text: str = TEXT,
    *,
    sequence: int = 0,
    block_type: BlockType = 'paragraph',
    kind: LocatorKind = 'paragraph',
    char_start: int | None = 0,
    char_end: int | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    part_path: str | None = None,
    part_role: PartRole | None = None,
    section_path: tuple[str, ...] = (),
    table_index: int | None = None,
    row_index: int | None = None,
    block_id: str | None = None,
) -> DocumentSourceBlock:
    if char_start is not None and char_end is None:
        char_end = char_start + len(text)
    return DocumentSourceBlock(
        block_id=block_id or f'document:txt:{sequence}',
        document_id='document',
        block_type=block_type,
        text=text,
        sequence=sequence,
        section_path=section_path,
        locator=SourceLocator(
            kind=kind,
            block_start=sequence,
            block_end=sequence,
            char_start=char_start,
            char_end=char_end,
            page_start=page_start,
            page_end=page_end,
            part_path=part_path,
            part_role=part_role,
            section_path=section_path,
            table_index=table_index,
            row_index=row_index,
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
    parser_version: str = 'parser-v1',
    section_path: tuple[str, ...] = (),
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id or f'corpus:document:{sequence}',
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        text=text,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
        source_locators=locators,
        sequence=sequence,
        text_sha256=sha256_bytes(text.encode()),
        parser_version=parser_version,
        chunking_strategy_version='recursive-boundaries-v2',
    )


def _document(
    *,
    pages: tuple[PageContent, ...] = (),
    source_blocks: tuple[DocumentSourceBlock, ...] = (),
    chunks: tuple[DocumentChunk, ...] = (),
    page_count: int | None = None,
    parser_version: str = 'parser-v1',
    chunking_strategy_version: str = 'recursive-boundaries-v2',
) -> SimpleNamespace:
    if page_count is None:
        page_count = max((page.page_number for page in pages), default=0)
    return SimpleNamespace(
        document_id='document',
        corpus_id='corpus',
        group_id='graph',
        file_sha256='a' * 64,
        parser_version=parser_version,
        chunking_strategy_version=chunking_strategy_version,
        chunk_min_characters=0,
        chunk_max_characters=4_000,
        chunk_overlap_characters=400,
        page_count=page_count,
        pages=pages,
        source_blocks=source_blocks,
        chunks=chunks,
    )


def _docx_source() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Fleet Operations</w:t></w:r></w:p>
        <w:p><w:r><w:t>Alpha supports Beta during the exercise.</w:t></w:r></w:p>
        <w:tbl>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Unit</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Alpha</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Screening</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
      </w:body>
    </w:document>"""
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
    return buffer.getvalue()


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


def test_validate_document_source_rejects_page_locator_fragment_outside_page_text() -> None:
    page = PageContent(document_id='document', page_number=1, text='Page body text.')
    locator = SourceLocator(
        kind='pdf_page', page_start=1, page_end=1, char_start=0, char_end=99_999
    )
    chunk = _chunk('Unrelated chunk body.', locators=(locator,), page_start=1, page_end=1)
    document = _document(pages=(page,), chunks=(chunk,), page_count=1)

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_page_locator_fragment_from_page_text() -> None:
    page = PageContent(document_id='document', page_number=1, text='Page body text.')
    locator = SourceLocator(
        kind='pdf_page',
        page_start=1,
        page_end=1,
        char_start=0,
        char_end=len(page.text),
    )
    chunk = _chunk(page.text, locators=(locator,), page_start=1, page_end=1)
    document = _document(pages=(page,), chunks=(chunk,), page_count=1)

    assert validate_document_source(document) is not None


def test_validate_document_source_rejects_page_locator_with_oversized_range() -> None:
    page = PageContent(document_id='document', page_number=1, text='Page body text.')
    locator = SourceLocator(
        kind='pdf_page', page_start=1, page_end=10**12, char_start=0, char_end=1
    )
    chunk = _chunk('P', locators=(locator,), page_start=1, page_end=1)
    document = _document(pages=(page,), chunks=(chunk,), page_count=1)

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_page_locator_char_end_past_page_text() -> None:
    page = PageContent(document_id='document', page_number=1, text='Page body text.')
    locator = SourceLocator(
        kind='pdf_page', page_start=1, page_end=1, char_start=0, char_end=len(page.text) + 1
    )
    chunk = _chunk(page.text, locators=(locator,), page_start=1, page_end=1)
    document = _document(pages=(page,), chunks=(chunk,), page_count=1)

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_block_locator_with_oversized_range() -> None:
    block = _block()
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=10**12)
    document = _document(source_blocks=(block,), chunks=(_chunk(locators=(locator,)),))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_block_level_claim_with_unrelated_text() -> None:
    block = _block(char_start=None, char_end=None)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=0)
    chunk = _chunk('Arbitrary unrelated body.', locators=(locator,))
    document = _document(source_blocks=(block,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


@pytest.mark.parametrize(
    'locator_fields',
    [
        {'kind': 'table_row'},
        {'table_index': 7},
        {'row_index': 3},
        {'table_index': 7, 'row_index': 3},
        {'section_path': ('Fabricated', 'Section')},
    ],
)
def test_validate_document_source_rejects_locator_fields_not_matching_block(
    locator_fields: dict[str, Any],
) -> None:
    block = _block(TEXT, sequence=0, block_type='paragraph', kind='paragraph')
    locator_fields = {'kind': 'paragraph', **locator_fields}
    locator = SourceLocator(
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(TEXT),
        **locator_fields,
    )
    chunk = _chunk(TEXT, locators=(locator,))
    document = _document(source_blocks=(block,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_matching_table_row_locator() -> None:
    block = _block(
        'Alpha | Screening',
        block_type='table_row',
        kind='table_row',
        table_index=0,
        row_index=1,
    )
    locator = SourceLocator(
        kind='table_row',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(block.text),
        table_index=0,
        row_index=1,
    )
    chunk = _chunk(block.text, locators=(locator,))
    document = _document(source_blocks=(block,), chunks=(chunk,))

    assert validate_document_source(document) is not None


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


def test_validate_document_source_rejects_duplicate_source_block_ids() -> None:
    first = _block('First block.', sequence=0, block_id='document:duplicate')
    second = _block('Second block.', sequence=1, block_id='document:duplicate')
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=1)
    chunk = _chunk('First block.\nSecond block.', locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_source_block_sequence_gap() -> None:
    first = _block('First block.', sequence=0)
    third = _block('Third block.', sequence=2)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=0)
    chunk = _chunk('First block.', locators=(locator,))
    document = _document(source_blocks=(first, third), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_chunk_sequence_gap() -> None:
    block = _block()
    locator = SourceLocator(
        kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(TEXT)
    )
    chunk = _chunk(locators=(locator,), sequence=1)
    document = _document(source_blocks=(block,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_block_locator_sequence_mismatch() -> None:
    block = _block('Alpha supports Beta.', sequence=0)
    mismatched = block.model_copy(
        update={'locator': block.locator.model_copy(update={'block_start': 1, 'block_end': 1})}
    )
    chunk = _chunk(
        block.text,
        locators=(SourceLocator(kind='paragraph', block_start=0, block_end=0),),
    )
    document = _document(source_blocks=(mismatched,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_empty_chunks_for_body_blocks() -> None:
    document = _document(source_blocks=(_block(),), chunks=())

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_empty_chunks_without_body_blocks() -> None:
    blank_page = PageContent(document_id='document', page_number=1, text='')
    document = _document(pages=(blank_page,), chunks=(), page_count=1)

    assert validate_document_source(document) is not None


def test_validate_document_source_rejects_heading_kind_locator_on_non_heading_block() -> None:
    block = _block(TEXT, sequence=0, block_type='paragraph', kind='paragraph')
    locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(TEXT),
    )
    chunk = _chunk('Unrelated synthetic chunk body.', locators=(locator,))
    document = _document(source_blocks=(block,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_pdf_heading_context_not_in_chunk_text() -> None:
    heading = _block(
        '第一章',
        sequence=0,
        block_type='heading',
        kind='pdf_page',
        char_end=5,
        page_start=1,
        page_end=1,
        section_path=('第一章',),
    )
    paragraph = _block(
        '正文段落。',
        sequence=1,
        kind='pdf_page',
        char_start=5,
        char_end=10,
        page_start=1,
        page_end=1,
    )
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
            section_path=('第一章',),
        ),
    )
    page = PageContent(document_id='document', page_number=1, text_blocks=('第一章', '正文段落。'))
    chunk = _chunk(
        '正文段落。',
        locators=locators,
        page_start=1,
        page_end=1,
        section_path=('第一章',),
    )
    document = _document(pages=(page,), source_blocks=(heading, paragraph), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_rejects_heading_context_not_recoverable() -> None:
    heading = _block(
        'Chapter One',
        block_type='heading',
        kind='heading',
        section_path=('Chapter One',),
    )
    locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(heading.text),
        section_path=('Chapter One',),
    )
    chunk = _chunk('Unrelated body text.', locators=(locator,))
    document = _document(source_blocks=(heading,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_heading_context_from_section_path() -> None:
    heading = _block(
        'Chapter One',
        block_type='heading',
        kind='heading',
        section_path=('Chapter One',),
    )
    locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(heading.text),
        section_path=('Chapter One',),
    )
    chunk = _chunk(
        'Unrelated body text.',
        locators=(locator,),
        section_path=('Chapter One',),
    )
    document = _document(source_blocks=(heading,), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_rejects_heading_middle_fragment_as_context() -> None:
    heading = _block(
        'Chapter One',
        block_type='heading',
        kind='heading',
        section_path=('Chapter One',),
    )
    locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=8,
        char_end=11,
        section_path=('Chapter One',),
    )
    chunk = _chunk(
        'Unrelated body text.',
        locators=(locator,),
        section_path=('Chapter One',),
    )
    document = _document(source_blocks=(heading,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_block_range_with_missing_intermediate_sequence() -> None:
    first = _block('First source block.', sequence=0)
    third = _block('Third source block.', sequence=2)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=2)
    chunk = _chunk('First source block.\nThird source block.', locators=(locator,))
    document = _document(source_blocks=(first, third), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_contiguous_paired_block_range() -> None:
    first = _block('First source block.', sequence=0)
    second = _block('Second source block.', sequence=1)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=1)
    chunk = _chunk('First source block.\nSecond source block.', locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_uses_single_block_offsets_for_paired_block_range() -> None:
    first = _block(TEXT, sequence=0)
    second = _block('Gamma supports Delta.', sequence=1)
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=1,
        char_start=0,
        char_end=len(TEXT),
    )
    chunk = _chunk(locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_accepts_same_part_multi_block_locator() -> None:
    first = _block(
        'Header one.',
        sequence=0,
        part_path='word/header1.xml',
        part_role='header',
    )
    second = _block(
        'Header two.',
        sequence=1,
        part_path='word/header1.xml',
        part_role='header',
    )
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=1,
        char_start=0,
        char_end=len(first.text),
        part_path='word/header1.xml',
        part_role='header',
    )
    chunk = _chunk(f'{first.text}\n{second.text}', locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_accepts_legacy_multi_block_locator_without_parts() -> None:
    first = _block('Legacy one.', sequence=0, char_start=None, char_end=None)
    second = _block('Legacy two.', sequence=1, char_start=None, char_end=None)
    locator = SourceLocator(kind='paragraph', block_start=0, block_end=1)
    chunk = _chunk(f'{first.text}\n{second.text}', locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    assert validate_document_source(document) is not None


def test_validate_document_source_keeps_stored_markdown_v2_snapshots_compatible() -> None:
    block = _block('Historical markdown table row.', sequence=0)
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(block.text),
    )
    chunk = _chunk(block.text, locators=(locator,), parser_version='markdown-structure-v2')
    document = _document(
        source_blocks=(block,),
        chunks=(chunk,),
        parser_version='markdown-structure-v2',
    )

    snapshot = validate_document_source(document)
    assert snapshot is not None and len(snapshot) == 64
    assert validate_document_source(document, expected_source_snapshot_sha256=snapshot) == snapshot


@pytest.mark.parametrize(
    ('block_parts', 'locator_part'),
    [
        ((None, ('word/header1.xml', 'header')), None),
        (
            (
                ('word/header1.xml', 'header'),
                ('word/header2.xml', 'header'),
            ),
            ('word/header1.xml', 'header'),
        ),
        (
            (
                ('word/header1.xml', 'header'),
                ('word/footer1.xml', 'footer'),
            ),
            ('word/header1.xml', 'header'),
        ),
        ((None, None), ('word/header1.xml', 'header')),
    ],
)
def test_validate_document_source_rejects_part_locator_not_matching_full_block_range(
    block_parts: tuple[tuple[str, PartRole] | None, ...],
    locator_part: tuple[str, PartRole] | None,
) -> None:
    blocks = tuple(
        _block(
            f'Block {index}.',
            sequence=index,
            char_start=None,
            char_end=None,
            part_path=part[0] if part is not None else None,
            part_role=part[1] if part is not None else None,
        )
        for index, part in enumerate(block_parts)
    )
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=len(blocks) - 1,
        part_path=locator_part[0] if locator_part is not None else None,
        part_role=locator_part[1] if locator_part is not None else None,
    )
    chunk = _chunk('\n'.join(block.text for block in blocks), locators=(locator,))
    document = _document(source_blocks=blocks, chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_rejects_paired_block_offsets_outside_start_block() -> None:
    first = _block('Alpha.', sequence=0)
    second = _block('Gamma supports Delta.', sequence=1)
    locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=1,
        char_start=0,
        char_end=len(second.text),
    )
    chunk = _chunk(second.text, locators=(locator,))
    document = _document(source_blocks=(first, second), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_accepts_locator_page_matching_resolved_block_range() -> None:
    first = _block('第一页正文。', sequence=0, kind='pdf_page', page_start=1, page_end=1)
    second = _block('第二页正文。', sequence=1, kind='pdf_page', page_start=2, page_end=2)
    locator = SourceLocator(
        kind='pdf_page',
        block_start=0,
        block_end=1,
        page_start=1,
        page_end=2,
    )
    chunk = _chunk('第一页正文。\n第二页正文。', locators=(locator,), page_start=1, page_end=2)
    pages = (
        PageContent(document_id='document', page_number=1, text='第一页正文。'),
        PageContent(document_id='document', page_number=2, text='第二页正文。'),
    )
    document = _document(pages=pages, source_blocks=(first, second), chunks=(chunk,))

    assert validate_document_source(document) is not None


@pytest.mark.parametrize(
    ('block_pages', 'locator_pages'),
    [
        (((1, 1),), (2, 2)),
        (((1, 1), (2, 2)), (1, 1)),
        (((1, 1), (2, 2)), (2, 3)),
    ],
)
def test_validate_document_source_rejects_locator_page_mismatching_resolved_blocks(
    block_pages: tuple[tuple[int, int], ...],
    locator_pages: tuple[int, int],
) -> None:
    blocks = tuple(
        _block(
            f'第{page_start}页正文。',
            sequence=sequence,
            kind='pdf_page',
            page_start=page_start,
            page_end=page_end,
        )
        for sequence, (page_start, page_end) in enumerate(block_pages)
    )
    locator = SourceLocator(
        kind='pdf_page',
        block_start=0,
        block_end=len(blocks) - 1,
        page_start=locator_pages[0],
        page_end=locator_pages[1],
    )
    chunk = _chunk(
        '\n'.join(block.text for block in blocks),
        locators=(locator,),
        page_start=locator_pages[0],
        page_end=locator_pages[1],
    )
    pages = tuple(
        PageContent(
            document_id='document', page_number=page_number, text=f'第{page_number}页正文。'
        )
        for page_number in (1, 2, 3)
    )
    document = _document(pages=pages, source_blocks=blocks, chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError):
        validate_document_source(document)


def test_validate_document_source_keeps_snapshot_mismatch_before_locator_attribution() -> None:
    block = _block(TEXT, sequence=0, block_type='paragraph', kind='paragraph')
    locator = SourceLocator(
        kind='heading',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(TEXT),
    )
    chunk = _chunk('Unrelated synthetic chunk body.', locators=(locator,))
    document = _document(source_blocks=(block,), chunks=(chunk,))

    with pytest.raises(DocumentIntegrityError) as attribution_error:
        validate_document_source(document)
    assert not isinstance(attribution_error.value, DocumentSourceSnapshotMismatchError)
    with pytest.raises(DocumentSourceSnapshotMismatchError):
        validate_document_source(document, expected_source_snapshot_sha256='0' * 64)


@pytest.mark.parametrize(
    ('file_name', 'content', 'source_format'),
    [
        (
            'source.txt',
            b'Chapter One\n\nAlpha supports Beta.\n\nGamma supports Delta.',
            'txt',
        ),
        (
            'source.md',
            (
                '# Fleet Doctrine\n\n'
                '## Operations\n\n'
                '- Alpha supports Beta with communications.\n'
                '1. Gamma escorts Delta.\n\n'
                '| Unit | Role |\n'
                '| --- | --- |\n'
                '| Alpha | Screening |\n\n'
                '```text\n'
                'node_a -> node_b\n'
                'node_b -> node_c\n'
                '```\n\n' + ('Operation paragraph sentence. ' * 30)
            ).encode(),
            'md',
        ),
        (
            'source.html',
            (
                b'<h1>Fleet Doctrine</h1>'
                b'<h2>Operations</h2>'
                b'<p>Alpha supports Beta during the exercise.</p>'
                b'<ul><li>Gamma escorts Delta.</li></ul>'
            ),
            'html',
        ),
        ('source.docx', _docx_source(), 'docx'),
    ],
)
def test_validate_document_source_accepts_parsed_text_document_chunks(
    file_name: str,
    content: bytes,
    source_format: str,
) -> None:
    parsed = parse_text_document(file_name, content, document_id='document')
    assert parsed.source_format == source_format
    source_blocks = tuple(parsed.source_blocks)
    chunks = tuple(
        chunk_source_blocks(
            list(source_blocks),
            scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
            parser_version=parsed.parser_version,
            max_characters=256,
            overlap_characters=32,
        )
    )
    assert chunks
    document = _document(
        source_blocks=source_blocks,
        chunks=chunks,
        page_count=0,
        parser_version=parsed.parser_version,
        chunking_strategy_version=chunks[0].chunking_strategy_version,
    )

    snapshot = validate_document_source(document)
    assert snapshot is not None and len(snapshot) == 64
    assert validate_document_source(document, expected_source_snapshot_sha256=snapshot) == snapshot


def test_validate_document_source_accepts_docx_part_locators_and_legacy_locator_payloads() -> None:
    document_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>Body paragraph.</w:t></w:r></w:p></w:body>'
        b'</w:document>'
    )
    header_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:p><w:r><w:t>Header paragraph.</w:t></w:r></w:p></w:hdr>'
    )
    footer_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:p><w:r><w:t>Footer paragraph.</w:t></w:r></w:p></w:ftr>'
    )
    footnotes_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:footnote w:id="1"><w:p><w:r><w:t>Footnote paragraph.</w:t></w:r></w:p>'
        b'</w:footnote></w:footnotes>'
    )
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
        archive.writestr('word/header1.xml', header_xml)
        archive.writestr('word/footer1.xml', footer_xml)
        archive.writestr('word/footnotes.xml', footnotes_xml)
    parsed = parse_text_document('source.docx', buffer.getvalue(), document_id='document')

    assert parsed.source_format == 'docx'
    source_blocks = tuple(parsed.source_blocks)
    chunks = tuple(
        chunk_source_blocks(
            list(source_blocks),
            scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
            parser_version=parsed.parser_version,
            max_characters=256,
            overlap_characters=32,
        )
    )
    assert [block.locator.part_role for block in source_blocks] == [
        None,
        'header',
        'footer',
        'footnote',
    ]
    assert all(chunk.page_start is None and chunk.page_end is None for chunk in chunks)
    assert {locator.part_path for chunk in chunks for locator in chunk.source_locators} == {
        None,
        'word/header1.xml',
        'word/footer1.xml',
        'word/footnotes.xml',
    }
    document = _document(
        source_blocks=source_blocks,
        chunks=chunks,
        page_count=0,
        parser_version=parsed.parser_version,
        chunking_strategy_version=chunks[0].chunking_strategy_version,
    )

    snapshot = validate_document_source(document)
    assert snapshot is not None and len(snapshot) == 64
    assert validate_document_source(document, expected_source_snapshot_sha256=snapshot) == snapshot

    mismatched_chunk = next(
        chunk
        for chunk in chunks
        if any(locator.part_role == 'header' for locator in chunk.source_locators)
    )
    mismatched_locators = tuple(
        locator.model_copy(update={'part_role': 'footer'})
        if locator.part_role == 'header'
        else locator
        for locator in mismatched_chunk.source_locators
    )
    mismatched_chunks = tuple(
        chunk.model_copy(update={'source_locators': mismatched_locators})
        if chunk.chunk_id == mismatched_chunk.chunk_id
        else chunk
        for chunk in chunks
    )
    mismatched_document = _document(
        source_blocks=source_blocks,
        chunks=mismatched_chunks,
        page_count=0,
        parser_version=parsed.parser_version,
        chunking_strategy_version=chunks[0].chunking_strategy_version,
    )
    with pytest.raises(DocumentIntegrityError):
        validate_document_source(mismatched_document)

    legacy_payload = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len(TEXT),
    ).model_dump(mode='json')
    assert 'part_path' not in legacy_payload and 'part_role' not in legacy_payload
    assert SourceLocator.model_validate(legacy_payload).model_dump(mode='json') == legacy_payload
    header_locator = SourceLocator(
        kind='paragraph',
        block_start=0,
        block_end=0,
        char_start=0,
        char_end=len('Header'),
        part_path='word/header1.xml',
        part_role='header',
    )
    assert header_locator.model_dump(mode='json')['part_path'] == 'word/header1.xml'
    assert header_locator.model_dump(mode='json')['part_role'] == 'header'
    with pytest.raises(ValueError):
        SourceLocator(
            kind='paragraph',
            block_start=0,
            block_end=0,
            part_path='word/header1.xml',
        )
    with pytest.raises(ValueError):
        SourceLocator(
            kind='paragraph',
            block_start=0,
            block_end=0,
            part_path='word/header1.xml',
            part_role='footer',
        )


def test_legacy_source_locator_serialization_remains_byte_stable() -> None:
    locator = SourceLocator(
        kind='pdf_page',
        block_start=0,
        block_end=1,
        char_start=2,
        char_end=9,
        page_start=4,
        page_end=5,
        section_path=('Fleet', 'Ops'),
        table_index=1,
        row_index=2,
        enrichment_model_ids=('vision-v1',),
    )
    expected = (
        '{"kind":"pdf_page","block_start":0,"block_end":1,"char_start":2,'
        '"char_end":9,"page_start":4,"page_end":5,"section_path":["Fleet","Ops"],'
        '"table_index":1,"row_index":2,"enrichment_model_ids":["vision-v1"]}'
    )

    assert locator.model_dump_json() == expected
    assert SourceLocator.model_validate_json(expected).model_dump_json() == expected
    dumped = locator.model_dump(mode='json')
    assert 'part_path' not in dumped and 'part_role' not in dumped
    assert json.dumps(dumped, ensure_ascii=False, separators=(',', ':')) == expected


def test_validate_document_source_accepts_modern_parsed_docx_multi_block_auxiliary_range() -> None:
    document_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>Body paragraph.</w:t></w:r></w:p></w:body>'
        b'</w:document>'
    )
    header_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:p><w:r><w:t>Header one.</w:t></w:r></w:p>'
        b'<w:p><w:r><w:t>Header two.</w:t></w:r></w:p>'
        b'</w:hdr>'
    )
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
        archive.writestr('word/header1.xml', header_xml)
    parsed = parse_text_document('source.docx', buffer.getvalue(), document_id='document')
    source_blocks = tuple(parsed.source_blocks)
    header_blocks = tuple(
        block for block in source_blocks if block.locator.part_path == 'word/header1.xml'
    )
    assert [block.text for block in header_blocks] == ['Header one.', 'Header two.']
    locator = SourceLocator(
        kind='paragraph',
        block_start=header_blocks[0].sequence,
        block_end=header_blocks[1].sequence,
        char_start=0,
        char_end=len(header_blocks[0].text),
        part_path='word/header1.xml',
        part_role='header',
    )
    chunk = _chunk(
        '\n'.join(block.text for block in header_blocks),
        locators=(locator,),
    )
    document = _document(
        source_blocks=source_blocks,
        chunks=(chunk,),
        page_count=0,
        parser_version=parsed.parser_version,
        chunking_strategy_version=chunk.chunking_strategy_version,
    )

    assert validate_document_source(document) is not None


def test_validate_document_source_accepts_parsed_pdf_heading_chunks() -> None:
    pages = (
        PageContent(
            document_id='document',
            page_number=1,
            layout_items=(PdfLayoutItem(kind='text', text='第一章\n\n正文段落。'),),
        ),
        PageContent(
            document_id='document',
            page_number=2,
            text_blocks=('第二页正文。',),
        ),
    )
    source_blocks = tuple(source_blocks_from_pages(list(pages)))
    assert any(
        block.block_type == 'heading' and block.locator.kind == 'pdf_page'
        for block in source_blocks
    )
    chunks = tuple(
        chunk_source_blocks(
            list(source_blocks),
            scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
            parser_version='pymupdf-structure-v3',
            max_characters=256,
            overlap_characters=32,
        )
    )
    assert chunks
    document = _document(
        pages=pages,
        source_blocks=source_blocks,
        chunks=chunks,
        parser_version='pymupdf-structure-v3',
        chunking_strategy_version=chunks[0].chunking_strategy_version,
    )

    snapshot = validate_document_source(document)
    assert snapshot is not None and len(snapshot) == 64
    assert validate_document_source(document, expected_source_snapshot_sha256=snapshot) == snapshot
