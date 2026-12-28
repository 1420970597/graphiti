import json
import sys
from pathlib import Path

import pytest

from business_core import documents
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
from scripts import compare_chunk_profiles as comparison

DOC_ID = 'a' * 64
OTHER_DOC_ID = 'b' * 64
PARSER_VERSION = 'test-parser-v1'
STRATEGY = documents.CHUNKING_STRATEGY_VERSION
BASELINE_STRATEGY = documents.CHUNKING_STRATEGY_VERSION
CANDIDATE_STRATEGY = documents.SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION


def _block(
    text: str,
    *,
    block_type: str = 'paragraph',
    sequence: int = 0,
    locator_kind: str = 'paragraph',
    char_start: int | None = 0,
    block_start: int | None = None,
    page_start: int = 1,
    page_end: int = 1,
    section_path: tuple[str, ...] = (),
    table_index: int | None = None,
    row_index: int | None = None,
    document_id: str = DOC_ID,
) -> DocumentSourceBlock:
    if block_start is None:
        block_start = sequence
    char_end = None if char_start is None else char_start + len(text)
    return DocumentSourceBlock(
        block_id=f'{document_id}:block:{sequence}',
        document_id=document_id,
        block_type=block_type,
        text=text,
        sequence=sequence,
        section_path=section_path,
        locator=SourceLocator(
            kind=locator_kind,
            block_start=block_start,
            block_end=block_start,
            char_start=char_start,
            char_end=char_end,
            page_start=page_start,
            page_end=page_end,
            section_path=section_path,
            table_index=table_index,
            row_index=row_index,
        ),
    )


def _body_locator(
    block: DocumentSourceBlock, relative_start: int, relative_end: int | None = None
) -> SourceLocator:
    if relative_end is None:
        relative_end = len(block.text)
    base = block.locator.char_start if block.locator.char_start is not None else 0
    return block.locator.model_copy(
        update={
            'char_start': base + relative_start,
            'char_end': base + relative_end,
        }
    )


def _chunk(
    text: str,
    locators: tuple[SourceLocator, ...] = (),
    *,
    sequence: int = 0,
    document_id: str = DOC_ID,
    overlap_characters: int = 0,
    page_start: int = 1,
    page_end: int = 1,
    section_path: tuple[str, ...] = (),
    strategy_version: str = STRATEGY,
    chunk_id: str | None = None,
    text_sha256: str | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id or f'{comparison.DEFAULT_CORPUS_ID}:{document_id}:{sequence}',
        document_id=document_id,
        corpus_id=comparison.DEFAULT_CORPUS_ID,
        group_id=comparison.DEFAULT_GROUP_ID,
        text=text,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
        source_locators=locators,
        overlap_characters=overlap_characters,
        sequence=sequence,
        text_sha256=text_sha256 or sha256_bytes(text.encode()),
        parser_version=PARSER_VERSION,
        chunking_strategy_version=strategy_version,
    )


def _analyze(
    blocks: list[DocumentSourceBlock],
    chunks: list[DocumentChunk],
    *,
    min_characters: int = 0,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
    declared_page_count: int = 1,
    strategy_version: str = STRATEGY,
) -> dict:
    return comparison.analyze_chunk_strategy(
        blocks,
        chunks,
        document_id=DOC_ID,
        declared_page_count=declared_page_count,
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        strategy_version=strategy_version,
        corpus_id=comparison.DEFAULT_CORPUS_ID,
    )


def test_analyze_chunk_strategy_detects_real_gaps_but_ignores_whitespace_gaps() -> None:
    block = _block('甲 乙\n丙', sequence=4, char_start=50)
    partial = _chunk('甲 乙', (_body_locator(block, 0, 3),), sequence=0)

    stats = _analyze([block], [partial])

    assert stats['integrity']['locator_char_bounds_invalid'] == 0
    assert stats['coverage']['target_block_count'] == 1
    assert stats['coverage']['uncovered_nonwhitespace_characters'] == 1
    assert stats['coverage']['blocks_with_uncovered_nonwhitespace_count'] == 1
    assert stats['coverage']['nonwhitespace_coverage_complete'] is False
    assert stats['coverage']['uncovered_block_examples'][0]['sequence'] == 4

    whitespace_block = _block('甲 乙', sequence=5, char_start=100)
    chunks = [
        _chunk('甲', (_body_locator(whitespace_block, 0, 1),), sequence=0),
        _chunk('乙', (_body_locator(whitespace_block, 2, 3),), sequence=1),
    ]

    whitespace_stats = _analyze([whitespace_block], chunks)

    assert whitespace_stats['coverage']['uncovered_nonwhitespace_characters'] == 0
    assert whitespace_stats['coverage']['nonwhitespace_coverage_complete'] is True
    assert whitespace_stats['integrity']['total_anomalies'] == 0


def test_analyze_chunk_strategy_union_coverage_avoids_overlap_double_counting() -> None:
    text = '甲乙丙丁戊己庚辛壬癸。' * 60
    block = _block(text, sequence=0, char_start=0)
    scope = CorpusScope(
        corpus_id=comparison.DEFAULT_CORPUS_ID,
        group_id=comparison.DEFAULT_GROUP_ID,
        display_name='test',
    )
    chunks = chunk_source_blocks(
        [block],
        scope=scope,
        parser_version=PARSER_VERSION,
        max_characters=256,
        overlap_characters=32,
        min_characters=0,
    )

    stats = _analyze(
        [block],
        chunks,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    assert stats['chunk_count'] == len(chunks)
    assert stats['overlap']['max'] > 0
    assert stats['overlap']['bound_violation_count'] == 0
    assert stats['integrity']['total_anomalies'] == 0
    assert stats['coverage']['nonwhitespace_characters_total'] == len(text)
    assert stats['coverage']['covered_nonwhitespace_characters'] == len(text)
    assert stats['coverage']['uncovered_nonwhitespace_characters'] == 0
    assert stats['coverage']['nonwhitespace_coverage_complete'] is True


def test_analyze_chunk_strategy_handles_missing_char_start_without_silent_coverage() -> None:
    positionless = _block('无基址', sequence=2, locator_kind='pdf_page', char_start=None)
    missing_offsets = SourceLocator(
        kind='pdf_page',
        block_start=2,
        block_end=2,
        page_start=1,
        page_end=1,
    )

    missing_stats = _analyze(
        [positionless],
        [_chunk('无基址', (missing_offsets,), sequence=0)],
    )

    assert missing_stats['coverage']['blocks_without_source_char_start_count'] == 1
    assert missing_stats['integrity']['locator_char_bounds_missing'] == 1
    assert missing_stats['coverage']['uncovered_nonwhitespace_characters'] == 3
    assert missing_stats['coverage']['nonwhitespace_coverage_complete'] is False

    local_offsets = positionless.locator.model_copy(update={'char_start': 0, 'char_end': 3})
    local_stats = _analyze(
        [positionless],
        [_chunk('无基址', (local_offsets,), sequence=0)],
    )

    assert local_stats['coverage']['blocks_without_source_char_start_count'] == 1
    assert local_stats['integrity']['locator_char_bounds_missing'] == 0
    assert local_stats['coverage']['uncovered_nonwhitespace_characters'] == 0
    assert local_stats['coverage']['nonwhitespace_coverage_complete'] is True

    based = _block('甲乙丙', sequence=3, char_start=20)
    invalid = based.locator.model_copy(update={'char_start': 19, 'char_end': 22})
    invalid_stats = _analyze([based], [_chunk('甲乙', (invalid,), sequence=0)])

    assert invalid_stats['integrity']['locator_char_bounds_invalid'] == 1
    assert invalid_stats['coverage']['uncovered_nonwhitespace_characters'] == 3
    assert invalid_stats['coverage']['nonwhitespace_coverage_complete'] is False

    missing_for_based = based.locator.model_copy(update={'char_start': None, 'char_end': None})
    missing_based_stats = _analyze(
        [based],
        [_chunk('甲乙丙', (missing_for_based,), sequence=0)],
    )

    assert missing_based_stats['integrity']['locator_char_bounds_missing'] == 1
    assert missing_based_stats['coverage']['uncovered_nonwhitespace_characters'] == 3


def test_analyze_chunk_strategy_counts_duplicate_block_starts_and_invalidates_coverage() -> None:
    boilerplate = _block(
        '页眉',
        block_type='boilerplate',
        sequence=0,
        block_start=7,
        char_start=0,
    )
    body = _block('正文', sequence=1, block_start=7, char_start=0)
    chunk = _chunk('正文', (_body_locator(body, 0, 2),), sequence=0)

    stats = _analyze([boilerplate, body], [chunk])

    assert stats['integrity']['duplicate_block_starts'] == 1
    assert stats['integrity']['locator_invalid_block_references'] == 1
    assert stats['integrity']['total_anomalies'] == 2
    assert stats['coverage']['uncovered_nonwhitespace_characters'] == 2
    assert stats['coverage']['nonwhitespace_coverage_complete'] is False

    whitespace_first = _block(' ', sequence=2, block_start=9, char_start=0)
    whitespace_second = _block(' ', sequence=3, block_start=9, char_start=0)
    whitespace_stats = _analyze([whitespace_first, whitespace_second], [])

    assert whitespace_stats['integrity']['duplicate_block_starts'] == 1
    assert whitespace_stats['coverage']['nonwhitespace_characters_total'] == 0
    assert whitespace_stats['coverage']['nonwhitespace_coverage_complete'] is False


def test_pdf_layout_header_boilerplate_table_row_and_heading_boundaries() -> None:
    pages = []
    expected_versions = {'baseline': BASELINE_STRATEGY, 'candidate': CANDIDATE_STRATEGY}
    for page_number in (1, 2, 3):
        header = PdfLayoutItem(kind='text', text='内部资料')
        page_number_item = PdfLayoutItem(kind='text', text=str(page_number))
        if page_number == 1:
            heading = PdfLayoutItem(kind='text', text='第一章 总则')
            content = PdfLayoutItem(kind='text', text='正文第一页。' + '甲' * 80 + '。')
            table = PdfLayoutItem(
                kind='table_row',
                text='列A: 甲 | 列B: 乙',
                table_index=0,
                row_index=0,
            )
            items = (header, heading, content, table, page_number_item)
            text_blocks = ('内部资料', '第一章 总则', content.text, '1')
        else:
            content = PdfLayoutItem(
                kind='text',
                text=('第二页正文。' if page_number == 2 else '第三页正文。')
                + ('乙' if page_number == 2 else '丙') * 80
                + '。',
            )
            items = (header, content, page_number_item)
            text_blocks = ('内部资料', content.text, str(page_number))
        pages.append(
            PageContent(
                document_id=DOC_ID,
                page_number=page_number,
                text='\n\n'.join(text_blocks),
                text_blocks=text_blocks,
                layout_items=items,
                image_status='unresolved' if page_number == 2 else 'not_applicable',
            )
        )

    report = comparison.compare_document_pages(
        document_id=DOC_ID,
        declared_page_count=3,
        pages=pages,
        min_characters=0,
        max_characters=4_000,
        overlap_characters=0,
        parser_version=PARSER_VERSION,
        baseline_version=BASELINE_STRATEGY,
        candidate_version=CANDIDATE_STRATEGY,
    )

    assert report['parsed_page_count'] == 3
    assert report['pending_visual_page_count'] == 1
    assert report['pending_visual_pages'] == [2]
    assert report['has_extractable_text'] is True
    assert report['source_block_count'] == 11
    assert report['effective_block_count'] == 5
    for role in ('baseline', 'candidate'):
        stats = report['strategies'][role]
        assert stats['integrity']['total_anomalies'] == 0
        assert stats['coverage']['target_block_count'] == 4
        assert stats['coverage']['uncovered_nonwhitespace_characters'] == 0
        assert stats['coverage']['nonwhitespace_coverage_complete'] is True
        assert stats['chunking_strategy_version'] == expected_versions[role]

    source_blocks = source_blocks_from_pages(pages)
    table_rows = [block for block in source_blocks if block.block_type == 'table_row']
    assert len(table_rows) == 1
    assert table_rows[0].locator.kind == 'table_row'
    assert table_rows[0].locator.table_index == 0
    assert table_rows[0].locator.row_index == 0
    assert all(
        block.block_type == 'boilerplate'
        for block in source_blocks
        if block.text in {'内部资料', '1', '2', '3'}
    )


def test_analyze_chunk_strategy_verifies_chunk_ids_pages_hashes_tables_and_coverage() -> None:
    block = _block(
        '甲乙丙丁',
        sequence=7,
        locator_kind='table_row',
        char_start=10,
        page_start=2,
        page_end=2,
        table_index=0,
        row_index=0,
    )
    locator = _body_locator(block, 0, 4)
    clean = _chunk(
        '甲乙丙丁',
        (locator,),
        sequence=0,
        page_start=2,
        page_end=2,
        strategy_version='profile-a',
    )
    clean_stats = _analyze(
        [block],
        [clean],
        declared_page_count=2,
        strategy_version='profile-a',
    )

    assert clean_stats['integrity']['total_anomalies'] == 0
    assert clean_stats['returned_strategy_versions'] == ['profile-a']
    assert clean_stats['coverage']['nonwhitespace_coverage_complete'] is True

    wrong_id = clean.model_copy(update={'chunk_id': 'wrong-id'})
    assert (
        _analyze([block], [wrong_id], declared_page_count=2, strategy_version='profile-a')[
            'integrity'
        ]['chunk_id_mismatches']
        == 1
    )

    wrong_sequence = _chunk(
        '甲乙丙丁',
        (locator,),
        sequence=3,
        page_start=2,
        page_end=2,
        strategy_version='profile-a',
        chunk_id=f'{comparison.DEFAULT_CORPUS_ID}:{DOC_ID}:3',
    )
    assert (
        _analyze(
            [block],
            [wrong_sequence],
            declared_page_count=2,
            strategy_version='profile-a',
        )['integrity']['chunk_sequence_mismatches']
        == 1
    )

    wrong_document = clean.model_copy(
        update={
            'document_id': OTHER_DOC_ID,
            'chunk_id': f'{comparison.DEFAULT_CORPUS_ID}:{OTHER_DOC_ID}:0',
        }
    )
    wrong_document_stats = _analyze(
        [block],
        [wrong_document],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert wrong_document_stats['integrity']['chunk_document_id_mismatches'] == 1
    assert wrong_document_stats['integrity']['locator_invalid_block_references'] == 1

    no_locators = _chunk(
        '甲乙丙丁',
        (),
        sequence=0,
        page_start=2,
        page_end=2,
        strategy_version='profile-a',
    )
    assert (
        _analyze(
            [block],
            [no_locators],
            declared_page_count=2,
            strategy_version='profile-a',
        )['integrity']['chunks_missing_source_locators']
        == 1
    )

    bad_pages = clean.model_copy(update={'page_start': 3, 'page_end': 2})
    bad_page_stats = _analyze(
        [block],
        [bad_pages],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert bad_page_stats['integrity']['chunk_page_bounds_invalid'] == 1
    assert bad_page_stats['integrity']['chunk_page_bounds_locator_mismatch'] == 1

    out_of_range_locator = locator.model_copy(update={'page_start': 3, 'page_end': 3})
    out_of_range_chunk = clean.model_copy(update={'source_locators': (out_of_range_locator,)})
    out_of_range_stats = _analyze(
        [block],
        [out_of_range_chunk],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert out_of_range_stats['integrity']['locator_page_bounds_invalid'] == 1

    mismatch_page_locator = locator.model_copy(update={'page_start': 3, 'page_end': 3})
    mismatch_page_chunk = clean.model_copy(
        update={
            'source_locators': (mismatch_page_locator,),
            'page_start': 3,
            'page_end': 3,
        }
    )
    mismatch_page_stats = _analyze(
        [block],
        [mismatch_page_chunk],
        declared_page_count=3,
        strategy_version='profile-a',
    )
    assert mismatch_page_stats['integrity']['locator_page_bounds_block_mismatch'] == 1

    bad_hash = clean.model_copy(update={'text_sha256': '0' * 64})
    assert (
        _analyze([block], [bad_hash], declared_page_count=2, strategy_version='profile-a')[
            'integrity'
        ]['chunk_text_sha256_mismatches']
        == 1
    )

    wrong_strategy_stats = _analyze(
        [block],
        [clean.model_copy(update={'chunking_strategy_version': 'other'})],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert wrong_strategy_stats['integrity']['chunk_strategy_version_mismatches'] == 1
    assert wrong_strategy_stats['returned_strategy_versions'] == ['other']

    invalid_reference_locator = locator.model_copy(update={'block_start': 999, 'block_end': 999})
    invalid_reference = clean.model_copy(update={'source_locators': (invalid_reference_locator,)})
    invalid_reference_stats = _analyze(
        [block],
        [invalid_reference],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert invalid_reference_stats['integrity']['locator_invalid_block_references'] == 1
    assert invalid_reference_stats['coverage']['uncovered_nonwhitespace_characters'] == 4

    table_mismatch_locator = locator.model_copy(update={'table_index': 1})
    table_mismatch_stats = _analyze(
        [block],
        [clean.model_copy(update={'source_locators': (table_mismatch_locator,)})],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert table_mismatch_stats['integrity']['locator_kind_or_table_identity_mismatches'] == 1

    missing_fragment = _chunk(
        '别的文字',
        (locator,),
        sequence=0,
        page_start=2,
        page_end=2,
        strategy_version='profile-a',
    )
    missing_fragment_stats = _analyze(
        [block],
        [missing_fragment],
        declared_page_count=2,
        strategy_version='profile-a',
    )
    assert missing_fragment_stats['integrity']['recovered_fragment_not_in_chunk_text'] == 1
    assert missing_fragment_stats['coverage']['uncovered_nonwhitespace_characters'] == 4

    boilerplate = _block('页眉', block_type='boilerplate', sequence=8)
    boilerplate_locator = _body_locator(boilerplate, 0, 2)
    boilerplate_stats = _analyze(
        [boilerplate],
        [_chunk('页眉', (boilerplate_locator,), sequence=0)],
    )
    assert boilerplate_stats['integrity']['locator_boilerplate_references'] == 1
    assert boilerplate_stats['coverage']['target_block_count'] == 0
    assert boilerplate_stats['coverage']['nonwhitespace_coverage_complete'] is None


def test_analyze_chunk_strategy_counts_lengths_and_overlap_bounds() -> None:
    block = _block('x' * 300, sequence=0, char_start=0)
    locator = _body_locator(block, 0, 5)
    chunks = [
        _chunk('x' * 5, (locator,), sequence=0, overlap_characters=0),
        _chunk(
            'x' * 5 + '\n' + 'x' * 10,
            (locator,),
            sequence=1,
            overlap_characters=5,
        ),
        _chunk(
            'x' * 6 + '\n' + 'x' * 9,
            (locator,),
            sequence=2,
            overlap_characters=6,
        ),
        _chunk('x' * 257, (locator,), sequence=3, overlap_characters=0),
    ]

    stats = _analyze(
        [block],
        chunks,
        min_characters=8,
        max_characters=256,
        overlap_characters=5,
    )

    assert stats['length'] == {
        'median': 16,
        'max': 257,
        'below_min_count': 1,
        'exceeds_max_count': 1,
    }
    assert stats['overlap']['median'] == 2.5
    assert stats['overlap']['max'] == 6
    assert stats['overlap']['total'] == 11
    assert stats['overlap']['exceeds_configured_count'] == 1
    assert stats['overlap']['exceeds_half_core_count'] == 1
    assert stats['overlap']['bound_violation_count'] == 1


def test_compare_document_pages_reuses_one_block_snapshot_and_same_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_source_blocks = comparison.source_blocks_from_pages
    real_chunk_source_blocks = comparison.chunk_source_blocks
    source_calls: list[object] = []
    chunk_calls: list[dict] = []

    def recording_source_blocks(pages):
        blocks = real_source_blocks(pages)
        source_calls.append(blocks)
        return blocks

    def recording_chunk_source_blocks(
        blocks,
        *,
        scope,
        parser_version,
        max_characters,
        overlap_characters,
        min_characters,
        chunking_strategy_version,
    ):
        chunks = real_chunk_source_blocks(
            blocks,
            scope=scope,
            parser_version=parser_version,
            max_characters=max_characters,
            overlap_characters=overlap_characters,
            min_characters=min_characters,
            chunking_strategy_version=chunking_strategy_version,
        )
        chunk_calls.append(
            {
                'blocks': blocks,
                'scope': scope,
                'parser_version': parser_version,
                'max_characters': max_characters,
                'overlap_characters': overlap_characters,
                'min_characters': min_characters,
                'chunking_strategy_version': chunking_strategy_version,
                'chunk_count': len(chunks),
            }
        )
        return chunks

    monkeypatch.setattr(comparison, 'source_blocks_from_pages', recording_source_blocks)
    monkeypatch.setattr(comparison, 'chunk_source_blocks', recording_chunk_source_blocks)
    pages = [
        PageContent(
            document_id=DOC_ID,
            page_number=1,
            text='甲' * 120,
            image_status='not_applicable',
        )
    ]

    report = comparison.compare_document_pages(
        document_id=DOC_ID,
        declared_page_count=1,
        pages=pages,
        min_characters=10,
        max_characters=300,
        overlap_characters=20,
        parser_version=PARSER_VERSION,
        baseline_version=BASELINE_STRATEGY,
        candidate_version=CANDIDATE_STRATEGY,
    )

    assert len(source_calls) == 1
    assert len(chunk_calls) == 2
    assert chunk_calls[0]['blocks'] is source_calls[0]
    assert chunk_calls[1]['blocks'] is source_calls[0]
    assert {
        key: value
        for key, value in chunk_calls[0].items()
        if key not in {'chunking_strategy_version', 'chunk_count'}
    } == {
        key: value
        for key, value in chunk_calls[1].items()
        if key not in {'chunking_strategy_version', 'chunk_count'}
    }
    assert chunk_calls[0]['min_characters'] == 10
    assert chunk_calls[0]['max_characters'] == 300
    assert chunk_calls[0]['overlap_characters'] == 20
    assert {call['chunking_strategy_version'] for call in chunk_calls} == {
        BASELINE_STRATEGY,
        CANDIDATE_STRATEGY,
    }
    assert report['strategies']['baseline']['chunking_strategy_version'] == BASELINE_STRATEGY
    assert report['strategies']['candidate']['chunking_strategy_version'] == CANDIDATE_STRATEGY
    assert report['strategies']['baseline']['returned_strategy_versions'] == [BASELINE_STRATEGY]
    assert report['strategies']['candidate']['returned_strategy_versions'] == [CANDIDATE_STRATEGY]


def test_default_strategy_versions_uses_document_constants() -> None:
    baseline, candidate = comparison.default_strategy_versions()

    assert baseline == documents.CHUNKING_STRATEGY_VERSION
    assert baseline == 'recursive-boundaries-v3'
    assert candidate == documents.SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    assert candidate == 'recursive-sentence-first-v2'
    assert candidate != baseline


def test_empty_scanned_document_reports_pending_visual_without_success_rate() -> None:
    pages = [
        PageContent(
            document_id=DOC_ID,
            page_number=page_number,
            text='',
            ocr_status='pending',
            image_status='unresolved',
        )
        for page_number in (1, 2)
    ]

    report = comparison.compare_document_pages(
        document_id=DOC_ID,
        declared_page_count=2,
        pages=pages,
    )

    assert report['has_extractable_text'] is False
    assert report['parsed_page_count'] == 2
    assert report['pending_visual_page_count'] == 2
    assert report['pending_visual_pages'] == [1, 2]
    assert report['source_block_count'] == 0
    assert report['effective_block_count'] == 0
    for role in ('baseline', 'candidate'):
        stats = report['strategies'][role]
        assert stats['chunk_count'] == 0
        assert stats['length'] == {
            'median': None,
            'max': None,
            'below_min_count': 0,
            'exceeds_max_count': 0,
        }
        assert stats['overlap']['median'] is None
        assert stats['overlap']['max'] is None
        assert stats['coverage']['target_block_count'] == 0
        assert stats['coverage']['nonwhitespace_coverage_complete'] is None
        assert stats['integrity']['total_anomalies'] == 0
    assert report['comparison']['different_chunk_count'] == 0

    keys: list[str] = []
    stack: list[object] = [report]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            keys.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    assert all('success' not in key.lower() for key in keys)
    assert all('accuracy' not in key.lower() for key in keys)
    assert all(key.lower() != 'rate' and not key.lower().endswith('_rate') for key in keys)
    assert all('precision' not in key.lower() and 'recall' not in key.lower() for key in keys)


def test_chunk_difference_summary_uses_structural_multiset_signatures() -> None:
    block = _block('甲乙丙丁', sequence=0, char_start=0)
    first = _chunk('甲乙', (_body_locator(block, 0, 2),), sequence=0)
    second = _chunk('丙丁', (_body_locator(block, 2, 4),), sequence=1)
    overlapping_second = _chunk(
        '丙丁',
        (_body_locator(block, 2, 4),),
        sequence=1,
        overlap_characters=1,
    )

    unchanged = comparison.chunk_difference_summary([first, second], [first, second])
    assert unchanged == {
        'baseline_only_chunk_count': 0,
        'candidate_only_chunk_count': 0,
        'different_chunk_count': 0,
        'chunk_count_delta': 0,
    }

    changed = comparison.chunk_difference_summary([first, second], [first, overlapping_second])
    assert changed == {
        'baseline_only_chunk_count': 1,
        'candidate_only_chunk_count': 1,
        'different_chunk_count': 2,
        'chunk_count_delta': 0,
    }

    removed = comparison.chunk_difference_summary([first, second], [first])
    assert removed['baseline_only_chunk_count'] == 1
    assert removed['different_chunk_count'] == 1
    assert removed['chunk_count_delta'] == -1

    duplicates = comparison.chunk_difference_summary([first, first], [first])
    assert duplicates['baseline_only_chunk_count'] == 1
    assert duplicates['candidate_only_chunk_count'] == 0
    assert duplicates['different_chunk_count'] == 1


def test_core_body_length_strips_the_rendered_prefix_for_overlong_ancestors() -> None:
    section_path = ('A' * 260, 'B' * 40)
    block = _block('Operation details. ' * 60, section_path=section_path)
    chunks = chunk_source_blocks(
        [block],
        scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
        parser_version=PARSER_VERSION,
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=STRATEGY,
    )

    prefix = documents.rendered_section_prefix(section_path, 256, STRATEGY)
    assert prefix == 'B' * 40
    assert chunks
    for chunk in chunks:
        assert chunk.text.split('\n', 1)[0] == prefix
        assert not chunk.text.startswith(f'{" / ".join(section_path)}\n')
        assert comparison._core_body_length(chunk, 256) == (
            len(chunk.text) - len(prefix) - 1 - chunk.overlap_characters - 1
        )


def test_boundary_punctuation_matches_definitions_and_qualifying_pairs() -> None:
    assert list(comparison.SENTENCE_END_PUNCTUATION) == ['。', '！', '？', '；', '!', '?', ';', '.']
    assert comparison.RIGHT_CLOSERS == '"\'’”」』》】〕〉）］｝〗〙〛›»)]}'
    for punctuation in comparison.SENTENCE_END_PUNCTUATION:
        assert comparison._ends_with_sentence_punctuation(f'结尾{punctuation}')
    for closer in comparison.RIGHT_CLOSERS:
        assert comparison._ends_with_sentence_punctuation(f'结尾。 {closer} \n')
        assert not comparison._ends_with_sentence_punctuation(f'结尾{closer}')
    assert not comparison._ends_with_sentence_punctuation(' \n')

    table_by_index = SourceLocator(kind='paragraph', page_start=1, page_end=1, table_index=0)
    table_row = SourceLocator(kind='table_row', page_start=1, page_end=1)
    chunks = [
        _chunk('第一句。"」\n', sequence=0, section_path=('一',)),
        _chunk('没有标点', sequence=1, section_path=('一',)),
        _chunk('章节末。', sequence=2, section_path=('二',)),
        _chunk('表格内。', (table_by_index,), sequence=3, section_path=('二',)),
        _chunk('表格内。', (table_row,), sequence=4, section_path=('二',)),
        _chunk('继续！', sequence=5, section_path=('二',)),
        _chunk('结尾', sequence=6, section_path=('二',)),
    ]
    assert comparison._boundary_punctuation_stats(chunks) == {
        'punctuated_boundary_count': 2,
        'qualifying_boundary_pair_count': 2,
        'punctuated_boundary_ratio': 1.0,
    }
    assert comparison._boundary_punctuation_stats(
        [
            _chunk('甲。', sequence=0, section_path=('S',)),
            _chunk('乙。', sequence=2, section_path=('S',)),
            _chunk('丙。', sequence=3, document_id=OTHER_DOC_ID, section_path=('S',)),
        ]
    ) == {
        'punctuated_boundary_count': 0,
        'qualifying_boundary_pair_count': 0,
        'punctuated_boundary_ratio': None,
    }


def test_analyze_chunk_strategy_includes_boundary_punctuation_with_existing_metrics() -> None:
    block = _block('甲。乙', sequence=0)
    stats = _analyze(
        [block],
        [
            _chunk('甲。', (_body_locator(block, 0, 2),), sequence=0),
            _chunk('乙', (_body_locator(block, 2, 3),), sequence=1),
        ],
    )

    assert stats['boundary_punctuation'] == {
        'punctuated_boundary_count': 1,
        'qualifying_boundary_pair_count': 1,
        'punctuated_boundary_ratio': 1.0,
    }
    assert {'length', 'overlap', 'integrity', 'coverage'} <= stats.keys()


def test_build_comparison_report_sums_boundary_counts_without_averaging_ratios() -> None:
    def document(baseline: tuple[int, int], candidate: tuple[int, int]) -> dict:
        def strategy(counts: tuple[int, int]) -> dict:
            numerator, denominator = counts
            return {
                'chunk_count': 1,
                'coverage': {'uncovered_nonwhitespace_characters': 0},
                'integrity': {'total_anomalies': 0},
                'boundary_punctuation': {
                    'punctuated_boundary_count': numerator,
                    'qualifying_boundary_pair_count': denominator,
                    'punctuated_boundary_ratio': numerator / denominator if denominator else None,
                },
            }

        return {
            'status': 'ok',
            'declared_page_count': 1,
            'parsed_page_count': 1,
            'pending_visual_page_count': 0,
            'effective_block_count': 1,
            'strategies': {
                'baseline': strategy(baseline),
                'candidate': strategy(candidate),
            },
            'comparison': {'different_chunk_count': baseline[0] + candidate[0]},
        }

    report = comparison.build_comparison_report(
        [
            document((1, 2), (1, 2)),
            document((0, 1), (1, 1)),
            {'status': 'failed', 'file_sha256': None, 'error_type': 'OSError'},
        ],
        min_characters=0,
        max_characters=4_000,
        overlap_characters=400,
        parser_version=PARSER_VERSION,
        baseline_version=BASELINE_STRATEGY,
        candidate_version=CANDIDATE_STRATEGY,
    )

    assert report['totals']['boundary_punctuation'] == {
        'baseline': {
            'punctuated_boundary_count': 1,
            'qualifying_boundary_pair_count': 3,
            'punctuated_boundary_ratio': 1 / 3,
        },
        'candidate': {
            'punctuated_boundary_count': 2,
            'qualifying_boundary_pair_count': 3,
            'punctuated_boundary_ratio': 2 / 3,
        },
    }
    assert report['totals']['different_chunk_count'] == 3
    assert report['totals']['failed_document_count'] == 1
    assert report['duplicate_skipped_count'] == 0
    assert report['totals']['duplicate_skipped_count'] == 0
    empty = comparison.build_comparison_report(
        [],
        min_characters=0,
        max_characters=4_000,
        overlap_characters=400,
        parser_version=PARSER_VERSION,
        baseline_version=BASELINE_STRATEGY,
        candidate_version=CANDIDATE_STRATEGY,
    )
    assert empty['totals']['boundary_punctuation']['baseline'] == {
        'punctuated_boundary_count': 0,
        'qualifying_boundary_pair_count': 0,
        'punctuated_boundary_ratio': None,
    }


def test_cli_outputs_only_sanitized_json_and_parses_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = 'ORIGINAL_SECRET_TEXT_12345'
    pdf_path = tmp_path / 'private-book-name.pdf'
    pdf_bytes = b'%PDF-private-test-bytes'
    pdf_path.write_bytes(pdf_bytes)
    parse_calls: list[str] = []
    declared_calls: list[int] = []

    class FakeParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            parse_calls.append(document_id)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text=marker,
                    image_status='unresolved',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            declared_calls.append(len(pdf_bytes))
            return 1

    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FakeParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['report_kind'] == comparison.REPORT_KIND
    assert report['comparison_type'] == 'structural_only'
    assert report['document_count'] == 1
    assert report['parameters'] == {
        'min_characters': 0,
        'max_characters': 4_000,
        'overlap_characters': 400,
        'parser_version': comparison.DEFAULT_PARSER_VERSION,
    }
    assert set(report['strategy_versions']) == {'baseline', 'candidate'}
    document = report['documents'][0]
    assert document['status'] == 'ok'
    assert document['file_sha256'] == sha256_bytes(pdf_bytes)
    assert len(document['file_sha256']) == 64
    assert document['pending_visual_pages'] == [1]
    assert document['has_extractable_text'] is True
    assert parse_calls == [sha256_bytes(pdf_bytes)]
    assert len(declared_calls) == 1
    assert 'private-book-name' not in captured.out
    assert str(tmp_path) not in captured.out
    assert marker not in captured.out
    assert captured.out.strip().startswith('{')
    assert captured.out.strip().endswith('}')


def test_cli_reports_duplicate_pdf_skips_without_filenames(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_bytes = b'%PDF-duplicate-bytes'
    (tmp_path / 'a-private-copy.pdf').write_bytes(pdf_bytes)
    (tmp_path / 'b-private-copy.pdf').write_bytes(pdf_bytes)
    parsed_ids: list[str] = []

    class FakeParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            parsed_ids.append(document_id)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='正文。',
                    image_status='not_applicable',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FakeParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['document_count'] == 1
    assert report['duplicate_skipped_count'] == 1
    assert report['totals']['document_count'] == 1
    assert report['totals']['failed_document_count'] == 0
    assert report['totals']['duplicate_skipped_count'] == 1
    assert parsed_ids == [sha256_bytes(pdf_bytes)]
    assert 'a-private-copy' not in captured.out
    assert 'b-private-copy' not in captured.out
    assert str(tmp_path) not in captured.out


def test_cli_rejects_oversized_pdf_without_parsing_or_leaking_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_bytes = b'%PDF-oversized-private-bytes'
    (tmp_path / 'private-oversized-book.pdf').write_bytes(pdf_bytes)

    class ForbiddenParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            raise AssertionError(f'unexpected parse call: {len(pdf_bytes)} {document_id}')

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            raise AssertionError(f'unexpected page count call: {len(pdf_bytes)}')

    monkeypatch.setattr(comparison, 'MAX_PDF_BYTES', len(pdf_bytes) - 1, raising=False)
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', lambda: ForbiddenParser())
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['documents'] == [
        {'status': 'failed', 'file_sha256': None, 'error_type': 'ValueError'}
    ]
    assert report['totals']['failed_document_count'] == 1
    assert 'private-oversized-book' not in captured.out
    assert '%PDF-oversized-private-bytes' not in captured.out
    assert str(tmp_path) not in captured.out


def test_cli_accepts_pdf_at_exact_size_limit(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_bytes = b'%PDF-exact-size'
    (tmp_path / 'exact-size.pdf').write_bytes(pdf_bytes)

    class FakeParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='正文。',
                    image_status='not_applicable',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, 'MAX_PDF_BYTES', len(pdf_bytes), raising=False)
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FakeParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    report = json.loads(captured.out)
    assert report['documents'][0]['status'] == 'ok'
    assert report['totals']['failed_document_count'] == 0


def test_cli_sanitizes_parse_failure_without_message_or_filename(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / 'private-book-name.pdf'
    pdf_path.write_bytes(b'%PDF-private-test-bytes')

    class FailingParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes, document_id
            raise ValueError(f'{pdf_path} /secret/path')

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FailingParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    report = json.loads(captured.out)
    document = report['documents'][0]
    assert document['status'] == 'failed'
    assert document['error_type'] == 'ValueError'
    assert report['totals']['failed_document_count'] == 1
    assert 'private-book-name' not in captured.out
    assert '/secret/path' not in captured.out


def test_cli_rejects_parser_version_override(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        comparison.main(['--parser-version', 'forged-parser', str(tmp_path)])
    assert excinfo.value.code == 2
    assert capsys.readouterr().out == ''


def test_cli_fails_without_pdf_files(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    empty_directory = tmp_path / 'empty'
    non_pdf_directory = tmp_path / 'non-pdf'
    empty_directory.mkdir()
    non_pdf_directory.mkdir()
    (non_pdf_directory / 'notes.txt').write_text('not a pdf')

    for directory in (empty_directory, non_pdf_directory):
        exit_code = comparison.main([str(directory)])
        captured = capsys.readouterr()
        assert exit_code != 0
        assert captured.out == ''
        assert captured.err == 'compare_chunk_profiles: ValueError\n'
        assert str(directory) not in captured.err


def test_cli_reports_scanned_pdf_directory_as_not_evaluable(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'scanned-book.pdf').write_bytes(b'%PDF-scanned')

    class ScannedParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='',
                    ocr_status='pending',
                    image_status='unresolved',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', ScannedParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['document_count'] == 1
    assert report['totals']['failed_document_count'] == 0
    document = report['documents'][0]
    assert document['status'] == 'ok'
    assert document['has_extractable_text'] is False
    assert document['pending_visual_pages'] == [1]
    for role in ('baseline', 'candidate'):
        stats = document['strategies'][role]
        assert stats['chunk_count'] == 0
        assert stats['boundary_punctuation']['punctuated_boundary_ratio'] is None
    assert 'scanned-book' not in captured.out
    assert str(tmp_path) not in captured.out


def test_cli_sanitizes_read_failure_and_continues_other_pdfs(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / 'a-broken.pdf'
    good = tmp_path / 'b-good.pdf'
    broken.write_bytes(b'%PDF-broken')
    good_bytes = b'%PDF-good'
    good.write_bytes(good_bytes)
    original_read_pdf_bytes = comparison._read_pdf_bytes

    def read_pdf_bytes(path: Path) -> bytes:
        if path.name == broken.name:
            raise OSError(f'{path} /secret/body')
        return original_read_pdf_bytes(path)

    parsed_ids: list[str] = []

    class FakeParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            parsed_ids.append(document_id)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='正文。',
                    image_status='not_applicable',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, '_read_pdf_bytes', read_pdf_bytes)
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FakeParser)
    exit_code = comparison.main([str(tmp_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['document_count'] == 2
    assert report['totals']['failed_document_count'] == 1
    assert report['documents'][0] == {
        'status': 'failed',
        'file_sha256': None,
        'error_type': 'OSError',
    }
    assert report['documents'][1]['status'] == 'ok'
    assert report['documents'][1]['file_sha256'] == sha256_bytes(good_bytes)
    assert parsed_ids == [sha256_bytes(good_bytes)]
    assert 'a-broken' not in captured.out
    assert 'b-good' not in captured.out
    assert '/secret/body' not in captured.out
    assert str(tmp_path) not in captured.out


def test_cli_discards_parser_stdout_and_stderr_on_success(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / 'private-success-book.pdf'
    pdf_path.write_bytes(b'%PDF-chatty-success')
    stdout_marker = 'PARSER_STDOUT_SECRET /private/success/path'
    stderr_marker = 'PARSER_STDERR_SECRET original-success-text'

    class ChattyParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            print(stdout_marker)
            print(stderr_marker, file=sys.stderr)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='正文。',
                    image_status='not_applicable',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            print(stdout_marker)
            print(stderr_marker, file=sys.stderr)
            return 1

    stdout_before = sys.stdout
    stderr_before = sys.stderr
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', ChattyParser)
    exit_code = comparison.main([str(tmp_path)])

    assert sys.stdout is stdout_before
    assert sys.stderr is stderr_before
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['report_kind'] == comparison.REPORT_KIND
    assert report['document_count'] == 1
    assert report['documents'][0]['status'] == 'ok'
    assert stdout_marker not in captured.out
    assert stderr_marker not in captured.out
    assert captured.out.startswith('{')


def test_cli_discards_parser_stdout_and_stderr_before_reporting_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / 'private-failure-book.pdf'
    pdf_bytes = b'%PDF-chatty-failure'
    pdf_path.write_bytes(pdf_bytes)
    stdout_marker = 'PARSER_STDOUT_SECRET /private/failure/path'
    stderr_marker = 'PARSER_STDERR_SECRET original-failure-text'

    class FailingChattyParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes, document_id
            print(stdout_marker)
            print(stderr_marker, file=sys.stderr)
            raise ValueError(f'{pdf_path} {stdout_marker}')

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    stdout_before = sys.stdout
    stderr_before = sys.stderr
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FailingChattyParser)
    exit_code = comparison.main([str(tmp_path)])

    assert sys.stdout is stdout_before
    assert sys.stderr is stderr_before
    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['documents'][0] == {
        'status': 'failed',
        'file_sha256': sha256_bytes(pdf_bytes),
        'error_type': 'ValueError',
    }
    assert report['totals']['failed_document_count'] == 1
    assert stdout_marker not in captured.out
    assert stderr_marker not in captured.out
    assert str(tmp_path) not in captured.out
    assert captured.out.startswith('{')


def test_cli_isolates_pymupdf_messages_and_restores_destinations(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pymupdf = pytest.importorskip('pymupdf')
    (tmp_path / 'private-layers.pdf').write_bytes(b'%PDF-layer-test')
    message_marker = 'MUPDF_MESSAGE_SECRET /private/layers.pdf'
    log_marker = 'MUPDF_LOG_SECRET original-layer-text'
    captured_stdout = sys.stdout
    monkeypatch.setattr(pymupdf, '_g_out_message', captured_stdout)
    monkeypatch.setattr(pymupdf, '_g_out_log', captured_stdout)

    class PymupdfChattyParser:
        def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
            del pdf_bytes
            pymupdf.message(message_marker)
            pymupdf.log(log_marker)
            return [
                PageContent(
                    document_id=document_id,
                    page_number=1,
                    text='正文。',
                    image_status='not_applicable',
                )
            ]

        def declared_page_count(self, pdf_bytes: bytes) -> int:
            del pdf_bytes
            return 1

    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', PymupdfChattyParser)
    exit_code = comparison.main([str(tmp_path)])

    assert exit_code == 0
    assert pymupdf._g_out_message is captured_stdout
    assert pymupdf._g_out_log is captured_stdout
    captured = capsys.readouterr()
    assert captured.err == ''
    report = json.loads(captured.out)
    assert report['documents'][0]['status'] == 'ok'
    assert message_marker not in captured.out
    assert log_marker not in captured.out
    assert captured.out.startswith('{')


def test_cli_restores_streams_when_comparison_raises(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pymupdf = pytest.importorskip('pymupdf')
    (tmp_path / 'private-init-failure.pdf').write_bytes(b'%PDF-init-failure')
    captured_stdout = sys.stdout
    monkeypatch.setattr(pymupdf, '_g_out_message', captured_stdout)
    monkeypatch.setattr(pymupdf, '_g_out_log', captured_stdout)

    class FailingInitParser:
        def __init__(self) -> None:
            print('PARSER_INIT_STDOUT_SECRET /private/init')
            print('PARSER_INIT_STDERR_SECRET', file=sys.stderr)
            raise RuntimeError(f'{tmp_path} /private/init')

    stdout_before = sys.stdout
    stderr_before = sys.stderr
    monkeypatch.setattr(comparison, 'PyMuPdfPageParser', FailingInitParser)
    exit_code = comparison.main([str(tmp_path)])

    assert sys.stdout is stdout_before
    assert sys.stderr is stderr_before
    assert pymupdf._g_out_message is captured_stdout
    assert pymupdf._g_out_log is captured_stdout
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ''
    assert captured.err == 'compare_chunk_profiles: RuntimeError\n'


def test_analyze_chunk_strategy_reports_measured_diagnostics_without_source_text() -> None:
    marker = 'SECRET_HEADING_MATERIAL'
    blocks = [
        _block(
            marker,
            block_type='heading',
            locator_kind='heading',
            sequence=0,
            section_path=(marker,),
        ),
        _block('Short body.', sequence=1, section_path=('Section',)),
        _block(
            'H | V',
            block_type='table_row',
            locator_kind='table_row',
            sequence=2,
            section_path=('Section',),
            table_index=0,
            row_index=0,
        ),
        _block(
            'A | B',
            block_type='table_row',
            locator_kind='table_row',
            sequence=3,
            section_path=('Section',),
            table_index=0,
            row_index=1,
        ),
    ]
    scope = CorpusScope(
        corpus_id=comparison.DEFAULT_CORPUS_ID,
        group_id=comparison.DEFAULT_GROUP_ID,
        display_name='test',
    )
    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=PARSER_VERSION,
        max_characters=256,
        overlap_characters=0,
        min_characters=50,
    )
    stats = _analyze(
        blocks,
        chunks,
        min_characters=50,
        max_characters=256,
        overlap_characters=0,
    )

    diagnostics = stats['diagnostics']
    assert diagnostics['min_characters'] == 50
    assert diagnostics['max_characters'] == 256
    assert diagnostics['overlap_characters'] == 0
    assert diagnostics['chunk_count'] == len(chunks) == stats['chunk_count']
    assert diagnostics['below_min_chunk_count'] == len(diagnostics['below_min_chunks'])
    assert diagnostics['below_min_chunk_count'] == stats['length']['below_min_count'] > 0
    chunks_by_sequence = {chunk.sequence: chunk for chunk in chunks}
    for item in diagnostics['below_min_chunks']:
        chunk = chunks_by_sequence[item['sequence']]
        assert item['length'] == len(chunk.text) < 50
        assert item['overlap_characters'] == chunk.overlap_characters
        assert item['reason'] == 'structure_boundary'
    assert diagnostics['dropped_header_only_block_count'] == 1
    assert diagnostics['dropped_header_only_blocks'] == [
        {
            'document_id': DOC_ID,
            'sequence': 0,
            'block_start': 0,
            'block_end': 0,
            'kind': 'heading',
            'char_start': 0,
            'char_end': len(marker),
            'page_start': 1,
            'page_end': 1,
            'length': len(marker),
            'reason': 'no_adjacent_content',
        }
    ]
    serialized = json.dumps(stats, sort_keys=True)
    assert marker not in serialized
    assert 'Short body.' not in serialized


def test_compare_document_pages_high_overlap_reports_bounded_overlap_and_coverage() -> None:
    text = ' '.join(f'word{index:02d}' for index in range(60))
    report = comparison.compare_document_pages(
        document_id=DOC_ID,
        declared_page_count=1,
        pages=[PageContent(document_id=DOC_ID, page_number=1, text=text)],
        min_characters=0,
        max_characters=256,
        overlap_characters=200,
        parser_version=PARSER_VERSION,
        baseline_version=BASELINE_STRATEGY,
        candidate_version=CANDIDATE_STRATEGY,
    )

    assert report['status'] == 'ok'
    assert report['effective_block_count'] == 1
    for role in ('baseline', 'candidate'):
        stats = report['strategies'][role]
        assert stats['chunk_count'] > 1
        assert stats['coverage']['nonwhitespace_coverage_complete'] is True
        assert stats['integrity']['total_anomalies'] == 0
        assert stats['length']['exceeds_max_count'] == 0
        assert stats['length']['max'] <= 256
        assert stats['overlap']['exceeds_configured_count'] == 0
        assert stats['overlap']['exceeds_half_core_count'] == 0
        assert stats['overlap']['bound_violation_count'] == 0
        assert 0 < stats['overlap']['max'] <= 85
        assert stats['diagnostics']['overlap_characters'] == 200
        assert stats['diagnostics']['effective_overlap_characters'] == 85
