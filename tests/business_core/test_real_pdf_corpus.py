from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from pypdf import PdfReader

from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    CorpusScope,
    build_document_integrity_report,
    chunk_pages,
    rendered_section_prefix,
    sha256_bytes,
    source_blocks_from_pages,
)
from business_core.parsers import PyMuPdfPageParser

CORPUS_ROOT = Path(__file__).parents[2] / 'spec' / '舰队战术合集'
PDF_PATHS = sorted(CORPUS_ROOT.glob('*.pdf'))

if not PDF_PATHS:
    pytest.skip(
        'No local PDF files found in '
        f'{CORPUS_ROOT}; place the user-provided PDF corpus in spec/舰队战术合集 '
        'to run the real PDF corpus tests.',
        allow_module_level=True,
    )


@pytest.mark.real_data
@pytest.mark.parametrize('pdf_path', PDF_PATHS, ids=lambda path: path.name)
def test_user_pdf_is_fully_readable_with_page_and_hash_provenance(pdf_path: Path) -> None:
    pdf_bytes = pdf_path.read_bytes()
    expected_reader = PdfReader(stream=BytesIO(pdf_bytes), strict=False)
    expected_pages = len(expected_reader.pages)
    document_id = sha256_bytes(pdf_bytes)

    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=document_id)
    declared_page_count = PyMuPdfPageParser().declared_page_count(pdf_bytes)
    integrity = build_document_integrity_report(declared_page_count, pages)
    source = pymupdf.open(stream=pdf_bytes, filetype='pdf')
    visual_pages = [bool(page.get_images(full=True) or page.get_drawings()) for page in source]
    source.close()

    assert expected_pages > 0
    assert declared_page_count == expected_pages
    assert integrity.structure_complete is True
    assert integrity.missing_pages == []
    assert integrity.parsed_page_count == expected_pages
    assert len(pages) == expected_pages
    assert {page.document_id for page in pages} == {document_id}
    assert [page.page_number for page in pages] == list(range(1, expected_pages + 1))
    assert all(
        not has_visual_content or pages[index].image_status == 'unresolved'
        for index, has_visual_content in enumerate(visual_pages)
    )
    assert any(page.text or page.image_status == 'unresolved' for page in pages)


@pytest.mark.real_data
def test_user_pdf_corpus_chunks_retain_cross_document_scope() -> None:
    scope = CorpusScope(
        corpus_id='fleet-tactics-real',
        group_id='fleet-tactics-real',
        display_name='User-provided fleet tactics corpus',
    )
    chunks = []
    parsed_document_ids = set()
    for pdf_path in PDF_PATHS:
        pdf_bytes = pdf_path.read_bytes()
        pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
        parsed_document_ids.update(page.document_id for page in pages)
        chunks.extend(
            chunk_pages(
                pages,
                scope=scope,
                parser_version='pymupdf-text-v1',
                max_characters=4_000,
                overlap_characters=400,
            )
        )

    assert len(parsed_document_ids) == len(PDF_PATHS)
    assert chunks
    assert len({chunk.document_id for chunk in chunks}) < len(PDF_PATHS)
    assert all(chunk.group_id == scope.group_id for chunk in chunks)
    assert all(chunk.page_start <= chunk.page_end for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    assert {chunk.chunking_strategy_version for chunk in chunks} == {CHUNKING_STRATEGY_VERSION}
    assert all(0 < len(chunk.text) <= 4_000 for chunk in chunks)
    assert all(chunk.source_locators for chunk in chunks)
    assert all(0 <= chunk.overlap_characters <= 400 for chunk in chunks)
    for chunk in chunks:
        if not chunk.overlap_characters:
            continue
        section_prefix = rendered_section_prefix(
            chunk.section_path, 4_000, chunk.chunking_strategy_version
        )
        prefix_length = len(section_prefix) + 1 if section_prefix else 0
        separator_length = 1
        core_length = len(chunk.text) - prefix_length - chunk.overlap_characters - separator_length
        assert chunk.overlap_characters <= core_length // 2
    assert {chunk.document_id for chunk in chunks}.issubset(parsed_document_ids)


@pytest.mark.real_data
def test_real_pdf_outline_separates_cover_front_matter_and_chapters() -> None:
    pdf_path = CORPUS_ROOT / '海军作战指南.pdf'
    pdf_bytes = pdf_path.read_bytes()
    document_id = sha256_bytes(pdf_bytes)
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=document_id)
    blocks = source_blocks_from_pages(pages)
    chunks = chunk_pages(
        pages,
        scope=CorpusScope(
            corpus_id='fleet-outline-eval',
            group_id='fleet-outline-eval',
            display_name='Fleet outline evaluation',
        ),
        parser_version='real-outline-eval',
        max_characters=1_200,
        overlap_characters=120,
        min_characters=400,
    )
    headings = [block for block in blocks if block.block_type == 'heading']
    chapter_title = '第一章 任务计划的制订'
    chapter = next(
        block for block in headings if block.text == chapter_title and block.locator.page_start == 5
    )
    body_excerpt = '战争中所有的问题以及原则'
    body = next(
        block
        for block in blocks
        if block.block_type == 'paragraph'
        and block.locator.page_start == 5
        and body_excerpt in block.text
    )
    toc_entry = next(
        block
        for block in blocks
        if block.locator.page_start == 4 and block.text.startswith('第一章：任务计划的制订')
    )

    assert all(
        block.block_type == 'boilerplate' for block in blocks if block.locator.page_start == 1
    )
    assert any(block.text == '目  录' and block.block_type == 'boilerplate' for block in blocks)
    assert toc_entry.block_type == 'boilerplate'
    assert any(
        block.text == '第一章 任务计划的制订' and block.section_path == ('第一章 任务计划的制订',)
        for block in headings
    )
    assert not any(
        block.block_type == 'heading'
        and (block.text.startswith('Kilorocky') or block.text.startswith('www.'))
        for block in blocks
    )
    assert chunks
    assert all(len(chunk.text) <= 1_200 for chunk in chunks)
    assert sum(len(chunk.text) < 400 for chunk in chunks) <= 4
    assert not any('译序···' in chunk.text or '目录' in chunk.text for chunk in chunks)
    assert all(chunk.page_start != 1 for chunk in chunks)
    assert all(
        not (chunk.page_start <= 4 <= chunk.page_end)
        for chunk in chunks
        if chunk.page_start is not None and chunk.page_end is not None
    )

    chapter_chunk = next(
        chunk for chunk in chunks if chapter_title in chunk.text and body_excerpt in chunk.text
    )
    assert chapter_chunk.page_start <= 5 <= chapter_chunk.page_end
    assert chapter_chunk.section_path == chapter.section_path
    assert toc_entry.text not in chapter_chunk.text
    title_locators = [
        locator
        for locator in chapter_chunk.source_locators
        if locator.block_start == chapter.sequence
    ]
    body_locators = [
        locator for locator in chapter_chunk.source_locators if locator.block_start == body.sequence
    ]
    assert title_locators
    assert body_locators
    assert all(
        locator.page_start == locator.page_end == 5 and locator.block_end == locator.block_start
        for locator in (*title_locators, *body_locators)
    )
    assert body_excerpt in body.text


@pytest.mark.real_data
def test_real_pdf_chapter_and_section_headings_keep_hierarchy() -> None:
    pdf_path = CORPUS_ROOT / '《舰队与近岸战斗：从理论到实践》.pdf'
    pdf_bytes = pdf_path.read_bytes()
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
    blocks = source_blocks_from_pages(pages)
    headings = [block for block in blocks if block.block_type == 'heading']

    chapter = next(
        block for block in headings if block.text == '第一章舰队与近岸战斗基础理论与演进'
    )
    section = next(block for block in headings if block.text == '第一节舰队与近岸战斗核心作战逻辑')

    assert chapter.section_path == ('第一章舰队与近岸战斗基础理论与演进',)
    assert section.section_path == (
        '第一章舰队与近岸战斗基础理论与演进',
        '第一节舰队与近岸战斗核心作战逻辑',
    )


@pytest.mark.real_data
def test_real_pdf_body_sentence_starting_with_chapter_number_is_not_heading() -> None:
    pdf_path = CORPUS_ROOT / '《水面舰艇编队作战运筹分析》.pdf'
    pdf_bytes = pdf_path.read_bytes()
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
    blocks = source_blocks_from_pages(pages)
    page_31_blocks = [block for block in blocks if block.locator.page_start == 31]
    assert any('第三章“水面舰艇编队编成模式运筹分析”' in block.text for block in page_31_blocks)
    assert all(block.block_type != 'heading' for block in page_31_blocks)
    assert any(
        block.block_type == 'heading'
        and block.text == '第三章水面舰艇编队编成模式运筹分析'
        and block.locator.page_start == 32
        for block in blocks
    )


@pytest.mark.real_data
def test_real_pdf_toc_entries_with_chinese_page_numbers_are_excluded_from_chunks() -> None:
    pdf_path = CORPUS_ROOT / '《水面舰艇编队作战运筹分析》.pdf'
    pdf_bytes = pdf_path.read_bytes()
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
    blocks = source_blocks_from_pages(pages)
    toc_blocks = [
        block
        for block in blocks
        if block.locator.page_start in {2, 3, 4} and ('……' in block.text or '...' in block.text)
    ]
    chunks = chunk_pages(
        pages,
        scope=CorpusScope(
            corpus_id='fleet-toc-eval',
            group_id='fleet-toc-eval',
            display_name='Fleet table of contents evaluation',
        ),
        parser_version='real-toc-eval',
    )

    assert len(toc_blocks) >= 20
    assert all(block.block_type == 'boilerplate' for block in toc_blocks)
    assert all(not any(block.text in chunk.text for block in toc_blocks) for chunk in chunks)


@pytest.mark.real_data
def test_recursive_chunking_preserves_real_sheffield_evidence_and_physical_page_numbers() -> None:
    pdf_path = CORPUS_ROOT / '《水面舰艇编队作战运筹分析》.pdf'
    pdf_bytes = pdf_path.read_bytes()
    assert (
        sha256_bytes(pdf_bytes)
        == 'b2cef01f96403defed82ec4e861b3f86687f448d6ad08f22bbdb1dd08dc04bbf'
    )
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
    page_text = {page.page_number: ''.join(page.text.split()) for page in pages}
    chunks = chunk_pages(
        pages,
        scope=CorpusScope(
            corpus_id='sheffield-chunking-real-data',
            group_id='sheffield-chunking-real-data',
            display_name='Real PDF chunking validation',
        ),
        parser_version='pymupdf-structure-v3',
        max_characters=4_000,
        overlap_characters=400,
    )

    assert len(pages) == 170
    assert len(chunks) == 42
    assert {chunk.chunking_strategy_version for chunk in chunks} == {CHUNKING_STRATEGY_VERSION}
    assert '谢菲尔德' not in page_text[67]
    assert '空中目标是友军直升机' in page_text[72]
    assert '未及时启动防空系统' in page_text[72]
    assert '飞鱼' in page_text[72]
    assert '10小时后沉没' in page_text[93]

    for physical_page, evidence_text in {
        72: '空中目标是友军直升机',
        93: '10小时后沉没',
    }.items():
        supporting_chunks = [
            chunk
            for chunk in chunks
            if evidence_text in ''.join(chunk.text.split())
            and any(
                locator.kind == 'pdf_page'
                and locator.page_start is not None
                and locator.page_end is not None
                and locator.page_start <= physical_page <= locator.page_end
                for locator in chunk.source_locators
            )
        ]
        assert supporting_chunks
        assert any(
            chunk.page_end - chunk.page_start <= 5 and len(chunk.text) <= 4_000
            for chunk in supporting_chunks
        )


@pytest.mark.real_data
def test_real_pdf_table_rows_keep_cells_together_with_table_provenance() -> None:
    pdf_path = CORPUS_ROOT / '《水面舰艇编队作战运筹分析》.pdf'
    pdf_bytes = pdf_path.read_bytes()
    assert (
        sha256_bytes(pdf_bytes)
        == 'b2cef01f96403defed82ec4e861b3f86687f448d6ad08f22bbdb1dd08dc04bbf'
    )
    pages = PyMuPdfPageParser().parse(pdf_bytes, document_id=sha256_bytes(pdf_bytes))
    page = pages[162]
    table_items = [item for item in page.layout_items if item.kind == 'table_row']
    target_row = next(item for item in table_items if 'P_{s}' in item.text)

    assert len(table_items) == 6
    assert (
        '含义说明: 对潜搜索概率，即水面舰艇编队通过声呐、声呐浮标等手段发现潜艇的概率'
        in target_row.text
    )
    assert '对应章节参考: 第八章 8.2 对潜搜索方法（如被动声呐搜索概率模型）' in target_row.text
    assert not any('P_{s}' in text for text in page.text_blocks)

    blocks = source_blocks_from_pages(pages)
    source_row = next(
        block for block in blocks if block.locator.page_start == 163 and 'P_{s}' in block.text
    )
    assert source_row.block_type == 'table_row'
    assert source_row.locator.kind == 'table_row'
    assert source_row.locator.table_index is not None
    assert source_row.locator.row_index == 0

    chunks = chunk_pages(
        pages,
        scope=CorpusScope(
            corpus_id='fleet-table-real-data',
            group_id='fleet-table-real-data',
            display_name='Real PDF table validation',
        ),
        parser_version='pymupdf-structure-v3',
    )
    table_chunk = next(chunk for chunk in chunks if 'P_{s}' in chunk.text)
    assert source_row.text in table_chunk.text
    assert source_row.locator in table_chunk.source_locators
    assert all(
        locator.page_start == 163
        for locator in table_chunk.source_locators
        if locator.kind == 'table_row'
    )
