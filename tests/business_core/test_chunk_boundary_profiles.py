import json
import re
from typing import cast, get_args

import pytest

from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    LEGACY_CHUNKING_STRATEGY_VERSION,
    SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    ChunkingStrategyVersion,
    CorpusScope,
    DocumentChunk,
    DocumentManifest,
    DocumentSourceBlock,
    PageContent,
    SourceLocator,
    chunk_pages,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    sha256_bytes,
)

SCOPE = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')


def _paragraph_block(
    text: str,
    *,
    document_id: str = 'book',
    sequence: int = 0,
    char_start: int = 0,
    section_path: tuple[str, ...] = (),
) -> DocumentSourceBlock:
    return DocumentSourceBlock(
        block_id=f'{document_id}:txt:{sequence}',
        document_id=document_id,
        block_type='paragraph',
        text=text,
        sequence=sequence,
        section_path=section_path,
        locator=SourceLocator(
            kind='paragraph',
            block_start=sequence,
            block_end=sequence,
            char_start=char_start,
            char_end=char_start + len(text),
            section_path=section_path,
        ),
    )


def _recover_locator_text(block: DocumentSourceBlock, locator: SourceLocator) -> str:
    assert locator.char_start is not None
    assert locator.char_end is not None
    block_offset = block.locator.char_start or 0
    start = locator.char_start - block_offset
    end = locator.char_end - block_offset
    return block.text[start:end]


def test_chunking_strategy_versions_are_explicit_and_legacy_records_remain_readable() -> None:
    assert CHUNKING_STRATEGY_VERSION == 'recursive-boundaries-v3'
    assert SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION == 'recursive-sentence-first-v2'
    assert set(get_args(ChunkingStrategyVersion)) == {
        'recursive-boundaries-v2',
        CHUNKING_STRATEGY_VERSION,
        'recursive-sentence-first-v1',
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    }

    manifest = DocumentManifest(
        document_id='book',
        file_name='book.txt',
        file_sha256='a' * 64,
        parser_version='text-v1',
        chunking_strategy_version=LEGACY_CHUNKING_STRATEGY_VERSION,
        page_count=1,
    )
    assert manifest.chunking_strategy_version == 'unversioned-legacy'

    legacy_text = 'legacy text'
    chunk = DocumentChunk(
        chunk_id='corpus:book:0',
        document_id='book',
        corpus_id='corpus',
        group_id='graph',
        text=legacy_text,
        source_locators=(
            SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=len(legacy_text),
            ),
        ),
        sequence=0,
        text_sha256=sha256_bytes(legacy_text.encode()),
        parser_version='text-v1',
        chunking_strategy_version=LEGACY_CHUNKING_STRATEGY_VERSION,
    )
    assert chunk.chunking_strategy_version == 'unversioned-legacy'


def _golden_chunk_digest(chunks: list[DocumentChunk]) -> str:
    canonical = json.dumps(
        [item.model_dump(mode='json') for item in chunks],
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return sha256_bytes(canonical.encode())


def test_default_chunking_strategy_preserves_v3_output_and_digest() -> None:
    golden_scope = CorpusScope(corpus_id='c', group_id='g', display_name='C')
    text = 'Alpha supports Beta. Gamma supports Delta.'
    block = _paragraph_block(text, char_start=100)

    chunks = chunk_source_blocks(
        [block],
        scope=golden_scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=0,
    )
    explicit = chunk_source_blocks(
        [block],
        scope=golden_scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=0,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )

    assert [chunk.model_dump() for chunk in chunks] == [chunk.model_dump() for chunk in explicit]
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == 'c:book:0'
    assert chunk.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert chunk.text == 'Alpha supports Beta.\nGamma supports Delta.'
    assert chunk.text_sha256 == 'eef3b1337bd9df313bf213a5800412712a4eef721e892d0c0e8fbd3b069830b6'
    assert [(locator.char_start, locator.char_end) for locator in chunk.source_locators] == [
        (100, 120),
        (121, 142),
    ]
    assert (
        _golden_chunk_digest(chunks)
        == '8367c5e3643b22e47ef5c3912e455995686939f8c90db6b723e442b558d27744'
    )


def test_v2_chunking_strategy_preserves_historical_output_and_digest() -> None:
    golden_scope = CorpusScope(corpus_id='c', group_id='g', display_name='C')
    text = 'Alpha supports Beta. Gamma supports Delta.'
    block = _paragraph_block(text, char_start=100)

    chunks = chunk_source_blocks(
        [block],
        scope=golden_scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=0,
        chunking_strategy_version='recursive-boundaries-v2',
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunking_strategy_version == 'recursive-boundaries-v2'
    assert chunk.text == 'Alpha supports Beta.\nGamma supports Delta.'
    assert chunk.text_sha256 == 'eef3b1337bd9df313bf213a5800412712a4eef721e892d0c0e8fbd3b069830b6'
    assert (
        _golden_chunk_digest(chunks)
        == '3ba9891aa218ed607715a1e3510e9a78ac12ee6e0f4440b908e78283711d2d5e'
    )


def test_chunk_profile_preview_digest_binds_proposed_strategy_without_changing_v2_hash() -> None:
    arguments = {
        'chunk_min_characters': 100,
        'chunk_max_characters': 1_000,
        'chunk_overlap_characters': 100,
        'current_chunk_min_characters': 0,
        'current_chunk_max_characters': 4_000,
        'current_chunk_overlap_characters': 400,
        'current_chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION,
    }

    historical_v2_digest = chunk_profile_preview_sha256(
        'a' * 64,
        **(arguments | {'proposed_chunking_strategy_version': 'recursive-boundaries-v2'}),
    )
    default_digest = chunk_profile_preview_sha256('a' * 64, **arguments)
    sentence_first_digest = chunk_profile_preview_sha256(
        'a' * 64,
        **(
            arguments
            | {'proposed_chunking_strategy_version': (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)}
        ),
    )

    assert historical_v2_digest == (
        '67adc4b13f0b68590edd3618d66014e01279d032c2b2786a501c3d2bf4695d49'
    )
    assert default_digest == '49f297724a3eb513015ecbd58c2dd5970d138424d1b5638541c08dd4ba108cc1'
    assert (
        sentence_first_digest == '9e2d4e8549cc8f31b9e6cf536bb784d93e1a8280fd88a6756408dcf0d5cbaebf'
    )
    assert len({historical_v2_digest, default_digest, sentence_first_digest}) == 3


@pytest.mark.parametrize(
    'version',
    [CHUNKING_STRATEGY_VERSION, SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION],
)
def test_abbreviations_and_decimals_keep_chunk_source_and_excerpt_consistent(
    version: ChunkingStrategyVersion,
) -> None:
    text = (
        'Dr. Smith measured 3.14159 units. '
        'Ms. Jones paid $2.50 for Fig. 3. '
        'Prof. Lee reported 2.0 at noon. '
        'Then everyone went home. '
    ) * 5
    block = _paragraph_block(text, char_start=120)

    chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
        chunking_strategy_version=version,
    )

    assert len(chunks) > 1
    assert ' '.join('\n'.join(chunk.text for chunk in chunks).split()) == ' '.join(text.split())
    assert any('Dr. Smith' in chunk.text for chunk in chunks)
    assert any('3.14159' in chunk.text for chunk in chunks)
    for chunk in chunks:
        assert chunk.chunking_strategy_version == version
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        # The evidence excerpt persisted for a chunk is its text prefix.
        assert chunk.text[:10_000] == chunk.text
        assert 'Dr.\nSmith' not in chunk.text
        assert 'Ms.\nJones' not in chunk.text
        assert 'Prof.\nLee' not in chunk.text
        assert 'Fig.\n3' not in chunk.text
        assert not re.search(r'\d\.\n\d', chunk.text)
        for locator in chunk.source_locators:
            recovered = _recover_locator_text(block, locator)
            assert recovered
            assert recovered in chunk.text


@pytest.mark.parametrize(
    ('text', 'ending'),
    [
        (('甲' * 30 + '\n' + '乙' * 30 + '。') * 12, '。'),
        (('A' * 30 + '\n' + 'B' * 30 + '. ') * 12, '.'),
    ],
    ids=['chinese-soft-line-break', 'english-soft-line-break'],
)
def test_sentence_first_prefers_sentence_end_over_soft_line_break(text: str, ending: str) -> None:
    assert len(text) > 256
    block = _paragraph_block(text)

    v2_chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    sentence_chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )

    assert len(v2_chunks) > 1
    assert len(sentence_chunks) > 1
    assert all(chunk.text.endswith(ending) for chunk in sentence_chunks)
    assert any(not chunk.text.endswith(ending) for chunk in v2_chunks)
    assert [chunk.text for chunk in sentence_chunks] != [chunk.text for chunk in v2_chunks]
    for chunks, version in (
        (v2_chunks, CHUNKING_STRATEGY_VERSION),
        (sentence_chunks, SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION),
    ):
        assert [chunk.sequence for chunk in chunks] == list(range(len(chunks)))
        assert all(chunk.chunking_strategy_version == version for chunk in chunks)
        assert all(0 < len(chunk.text) <= 256 for chunk in chunks)
        assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
        for chunk in chunks:
            for locator in chunk.source_locators:
                recovered = _recover_locator_text(block, locator)
                assert recovered
                assert recovered in chunk.text


def test_sentence_first_short_fragments_keep_exact_character_locators() -> None:
    text = '第一行没有标点\n第一句结束。Second line wraps\nand ends here. 最后，结束。'
    offset = 250
    block = _paragraph_block(text, char_start=offset)

    chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert len(chunk.source_locators) > 1
    recovered_fragments = []
    for locator in chunk.source_locators:
        assert locator.char_start is not None
        assert locator.char_end is not None
        assert locator.char_start >= offset
        assert locator.char_end <= offset + len(text)
        recovered = _recover_locator_text(block, locator)
        assert recovered
        assert recovered in chunk.text
        recovered_fragments.append(recovered)
    assert recovered_fragments == [
        '第一行没有标点\n第一句结束。',
        'Second line wraps\nand ends here.',
        '最后，结束。',
    ]


def test_sentence_first_splits_long_block_at_sentence_boundaries_with_safe_overlap() -> None:
    unit = '甲' * 30 + '\n' + '乙' * 30 + '。'
    text = unit * 40
    assert len(text) > 2_000
    block = _paragraph_block(text)

    sentence_chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=512,
        overlap_characters=96,
        min_characters=100,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )
    v2_chunks = chunk_source_blocks(
        [block],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=512,
        overlap_characters=96,
        min_characters=100,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )

    assert len(sentence_chunks) > 1
    assert [chunk.text for chunk in sentence_chunks] != [chunk.text for chunk in v2_chunks]
    assert all(len(chunk.text) <= 512 for chunk in sentence_chunks)
    assert all(chunk.text.endswith('。') for chunk in sentence_chunks)
    assert any(not chunk.text.endswith('。') for chunk in v2_chunks)
    assert [chunk.sequence for chunk in sentence_chunks] == list(range(len(sentence_chunks)))
    assert sentence_chunks[0].overlap_characters == 0
    for index, chunk in enumerate(sentence_chunks):
        assert chunk.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        separator = 1 if chunk.overlap_characters else 0
        core_length = len(chunk.text) - chunk.overlap_characters - separator
        assert core_length >= 100
        assert chunk.overlap_characters <= core_length // 2
        if index:
            assert chunk.overlap_characters > 0
            assert (
                chunk.text[: chunk.overlap_characters]
                == (sentence_chunks[index - 1].text[-chunk.overlap_characters :])
            )
        for locator in chunk.source_locators:
            recovered = _recover_locator_text(block, locator)
            assert recovered
            assert recovered in chunk.text


def test_dense_separators_remain_bounded_exact_and_stable_for_both_profiles() -> None:
    text = ('甲；乙，丙：丁。戊！\n己？\n\nAlpha, beta: gamma; delta. Epsilon!\nZeta?\n\n') * 18
    assert len(text) > 500
    block = _paragraph_block(text)

    for version in (
        CHUNKING_STRATEGY_VERSION,
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    ):
        chunks = chunk_source_blocks(
            [block],
            scope=SCOPE,
            parser_version='text-v1',
            max_characters=256,
            overlap_characters=24,
            min_characters=48,
            chunking_strategy_version=version,
        )
        repeat = chunk_source_blocks(
            [block],
            scope=SCOPE,
            parser_version='text-v1',
            max_characters=256,
            overlap_characters=24,
            min_characters=48,
            chunking_strategy_version=version,
        )

        assert len(chunks) > 1
        assert [chunk.model_dump() for chunk in chunks] == [chunk.model_dump() for chunk in repeat]
        assert [chunk.sequence for chunk in chunks] == list(range(len(chunks)))
        assert all(chunk.chunking_strategy_version == version for chunk in chunks)
        assert all(0 < len(chunk.text) <= 256 for chunk in chunks)
        assert all(0 <= chunk.overlap_characters <= 24 for chunk in chunks)
        assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
        for chunk in chunks:
            for locator in chunk.source_locators:
                recovered = _recover_locator_text(block, locator)
                assert recovered
                assert recovered in chunk.text


def test_sentence_first_preserves_tables_sections_overlap_limits_and_exact_source() -> None:
    section_a = ('第一章 舰队',)
    section_b = ('第二章 后勤',)
    prose_a_text = '舰队在清晨完成补给，\n随后进入预定海域并保持无线电静默。' * 12
    prose_b_text = '后勤船队按计划抵达，\n随后开始卸货并核对清单。' * 8
    row0_text = '表头：舰艇 | 数量'
    row1_text = '驱逐舰 | 12'
    blocks = [
        _paragraph_block(
            prose_a_text,
            sequence=0,
            char_start=1_000,
            section_path=section_a,
        ),
        DocumentSourceBlock(
            block_id='book:txt:1',
            document_id='book',
            block_type='table_row',
            text=row0_text,
            sequence=1,
            section_path=section_a,
            locator=SourceLocator(
                kind='table_row',
                block_start=1,
                block_end=1,
                char_start=2_000,
                char_end=2_000 + len(row0_text),
                section_path=section_a,
                table_index=0,
                row_index=0,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:txt:2',
            document_id='book',
            block_type='table_row',
            text=row1_text,
            sequence=2,
            section_path=section_a,
            locator=SourceLocator(
                kind='table_row',
                block_start=2,
                block_end=2,
                char_start=3_000,
                char_end=3_000 + len(row1_text),
                section_path=section_a,
                table_index=0,
                row_index=1,
            ),
        ),
        _paragraph_block(
            prose_b_text,
            sequence=3,
            char_start=4_000,
            section_path=section_b,
        ),
    ]
    blocks_by_sequence = {block.sequence: block for block in blocks}

    sentence_chunks = chunk_source_blocks(
        blocks,
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )
    repeat = chunk_source_blocks(
        blocks,
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )
    default_chunks = chunk_source_blocks(
        blocks,
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
    )
    explicit_v2_chunks = chunk_source_blocks(
        blocks,
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )

    assert [chunk.model_dump() for chunk in default_chunks] == [
        chunk.model_dump() for chunk in explicit_v2_chunks
    ]
    assert [chunk.model_dump() for chunk in sentence_chunks] == [
        chunk.model_dump() for chunk in repeat
    ]
    assert len(sentence_chunks) > 3
    assert all(
        chunk.chunking_strategy_version == SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
        for chunk in sentence_chunks
    )
    assert all(0 < len(chunk.text) <= 256 for chunk in sentence_chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in sentence_chunks)
    assert any(chunk.overlap_characters > 0 for chunk in sentence_chunks)

    table_texts: list[str] = []
    for index, chunk in enumerate(sentence_chunks):
        assert chunk.sequence == index
        assert chunk.section_path in (section_a, section_b)
        assert chunk.text.startswith(f'{chunk.section_path[0]}\n')
        locator_kinds = {locator.kind for locator in chunk.source_locators}
        if 'table_row' in locator_kinds:
            assert locator_kinds == {'table_row'}
            assert '舰队在清晨' not in chunk.text
            assert '后勤船队' not in chunk.text
            assert {locator.table_index for locator in chunk.source_locators} == {0}
            assert {locator.row_index for locator in chunk.source_locators} == {0, 1}
        else:
            assert locator_kinds == {'paragraph'}
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            recovered = _recover_locator_text(block, locator)
            assert recovered
            assert recovered in chunk.text
            if locator.kind == 'table_row':
                table_texts.append(recovered)
        if index and chunk.overlap_characters:
            prefix_length = len(chunk.section_path[0]) + 1
            overlap_text = chunk.text[prefix_length : prefix_length + chunk.overlap_characters]
            assert overlap_text == sentence_chunks[index - 1].text[-chunk.overlap_characters :]
    assert row0_text in table_texts
    assert row1_text in table_texts


def test_batch_document_chunking_isolates_documents_for_sentence_first() -> None:
    def document_text(marker: str) -> str:
        return (
            f'{marker} line one starts a long sentence that wraps\n'
            'continues until it ends with punctuation. '
        ) * 12

    blocks_a = [
        _paragraph_block(
            document_text('ALPHA'),
            document_id='doc-a',
            section_path=('A',),
        )
    ]
    blocks_b = [
        _paragraph_block(
            document_text('BRAVO'),
            document_id='doc-b',
            section_path=('A',),
        )
    ]
    options = {
        'scope': SCOPE,
        'parser_version': 'text-v1',
        'max_characters': 256,
        'overlap_characters': 32,
        'chunking_strategy_version': SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    }

    combined = chunk_source_blocks([*blocks_b, *blocks_a], **options)
    combined_by_document = {
        document_id: [chunk.model_dump() for chunk in combined if chunk.document_id == document_id]
        for document_id in ('doc-a', 'doc-b')
    }
    per_document = {
        'doc-a': [chunk.model_dump() for chunk in chunk_source_blocks(blocks_a, **options)],
        'doc-b': [chunk.model_dump() for chunk in chunk_source_blocks(blocks_b, **options)],
    }

    assert combined_by_document == per_document
    assert {chunk.document_id for chunk in combined} == {'doc-a', 'doc-b'}
    blocks_by_document = {'doc-a': blocks_a[0], 'doc-b': blocks_b[0]}
    for document_id, marker, other_marker in (
        ('doc-a', 'ALPHA', 'BRAVO'),
        ('doc-b', 'BRAVO', 'ALPHA'),
    ):
        document_chunks = [chunk for chunk in combined if chunk.document_id == document_id]
        assert [chunk.sequence for chunk in document_chunks] == list(range(len(document_chunks)))
        block = blocks_by_document[document_id]
        for chunk in document_chunks:
            assert chunk.chunk_id.startswith(f'{SCOPE.corpus_id}:{document_id}:')
            assert chunk.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
            assert marker in chunk.text
            assert other_marker not in chunk.text
            for locator in chunk.source_locators:
                recovered = _recover_locator_text(block, locator)
                assert recovered
                assert recovered in chunk.text


def test_chunk_pages_defaults_to_v2_and_passes_sentence_first_version() -> None:
    text = ('甲' * 30 + '\n' + '乙' * 30 + '。') * 12
    pages = [PageContent(document_id='book', page_number=1, text=text)]

    default_chunks = chunk_pages(
        pages,
        scope=SCOPE,
        parser_version='pdf-v1',
        max_characters=256,
        overlap_characters=32,
    )
    v2_chunks = chunk_pages(
        pages,
        scope=SCOPE,
        parser_version='pdf-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    sentence_chunks = chunk_pages(
        pages,
        scope=SCOPE,
        parser_version='pdf-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    )

    assert [chunk.model_dump() for chunk in default_chunks] == [
        chunk.model_dump() for chunk in v2_chunks
    ]
    assert len(default_chunks) > 1
    assert len(sentence_chunks) > 1
    assert all(chunk.text.endswith('。') for chunk in sentence_chunks)
    assert any(not chunk.text.endswith('。') for chunk in default_chunks)
    assert [chunk.text for chunk in sentence_chunks] != [chunk.text for chunk in default_chunks]
    assert {chunk.chunking_strategy_version for chunk in default_chunks} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert {chunk.chunking_strategy_version for chunk in sentence_chunks} == {
        SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION
    }
    assert all(
        chunk.page_start == chunk.page_end == 1 for chunk in [*default_chunks, *sentence_chunks]
    )
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in sentence_chunks)


def test_chunk_pages_batch_document_isolation_with_sentence_first() -> None:
    def pages_for(document_id: str, marker: str) -> list[PageContent]:
        return [
            PageContent(
                document_id=document_id,
                page_number=page_number,
                text=(
                    f'{marker} page {page_number} starts a sentence that wraps\n'
                    'and finishes at the clear sentence ending. '
                )
                * 6,
            )
            for page_number in (1, 2)
        ]

    pages_a = pages_for('doc-a', 'ALPHA')
    pages_b = pages_for('doc-b', 'BRAVO')
    options = {
        'scope': SCOPE,
        'parser_version': 'pdf-v1',
        'max_characters': 256,
        'overlap_characters': 32,
        'chunking_strategy_version': SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION,
    }

    combined = chunk_pages([*pages_b, *pages_a], **options)
    combined_by_document = {
        document_id: [chunk.model_dump() for chunk in combined if chunk.document_id == document_id]
        for document_id in ('doc-a', 'doc-b')
    }
    per_document = {
        'doc-a': [chunk.model_dump() for chunk in chunk_pages(pages_a, **options)],
        'doc-b': [chunk.model_dump() for chunk in chunk_pages(pages_b, **options)],
    }

    assert combined_by_document == per_document
    assert {chunk.document_id for chunk in combined} == {'doc-a', 'doc-b'}
    for chunk in combined:
        assert chunk.chunking_strategy_version == (SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION)
        assert chunk.page_start in (1, 2)
        assert chunk.page_end in (1, 2)
        assert chunk.page_start <= chunk.page_end
        assert 'ALPHA' not in chunk.text or chunk.document_id == 'doc-a'
        assert 'BRAVO' not in chunk.text or chunk.document_id == 'doc-b'
        assert any(marker in chunk.text for marker in ('ALPHA', 'BRAVO'))


@pytest.mark.parametrize(
    'strategy_version',
    [CHUNKING_STRATEGY_VERSION, SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION],
)
def test_nested_section_prefix_survives_continuation_chunks(
    strategy_version: ChunkingStrategyVersion,
) -> None:
    section_path = ('Fleet doctrine', 'Operations', 'Night watch')
    text = 'Operation details. ' * 60

    chunks = chunk_source_blocks(
        [_paragraph_block(text, section_path=section_path)],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=strategy_version,
    )

    prefix = ' / '.join(section_path)
    assert len(chunks) > 1
    assert all(chunk.text.startswith(f'{prefix}\n') for chunk in chunks)
    assert all(0 < len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    assert {chunk.chunking_strategy_version for chunk in chunks} == {strategy_version}


@pytest.mark.parametrize(
    'strategy_version',
    ['recursive-boundaries-v2', 'recursive-sentence-first-v1'],
)
def test_historical_strategy_versions_keep_top_level_section_prefix(
    strategy_version: ChunkingStrategyVersion,
) -> None:
    section_path = ('Fleet doctrine', 'Operations', 'Night watch')
    text = 'Operation details. ' * 60

    chunks = chunk_source_blocks(
        [_paragraph_block(text, section_path=section_path)],
        scope=SCOPE,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        chunking_strategy_version=strategy_version,
    )

    assert len(chunks) > 1
    assert all(chunk.text.startswith('Fleet doctrine\n') for chunk in chunks)
    assert all(chunk.section_path == section_path for chunk in chunks)


@pytest.mark.parametrize(
    'version',
    [
        LEGACY_CHUNKING_STRATEGY_VERSION,
        '',
        'recursive-boundaries-v4',
        'sentence-first',
    ],
)
def test_new_chunk_generation_rejects_unknown_or_legacy_versions(
    version: str,
) -> None:
    requested_version = cast(ChunkingStrategyVersion, version)
    with pytest.raises(ValueError, match='chunking_strategy_version'):
        chunk_source_blocks(
            [],
            scope=SCOPE,
            parser_version='text-v1',
            chunking_strategy_version=requested_version,
        )
    with pytest.raises(ValueError, match='chunking_strategy_version'):
        chunk_pages(
            [],
            scope=SCOPE,
            parser_version='pdf-v1',
            chunking_strategy_version=requested_version,
        )
