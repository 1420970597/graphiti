import pytest

from business_core import documents as documents_module
from business_core.document_formats import parse_text_document
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    ChunkDiagnostics,
    CorpusScope,
    DocumentChunk,
    DocumentSourceBlock,
    PageContent,
    PdfLayoutItem,
    SourceLocator,
    _aligned_suffix_start,
    _grapheme_boundaries,
    _GraphemeBoundaryCursor,
    _recursive_split_spans,
    _section_prefix,
    _split_source_block,
    _StreamingBoundaryIndex,
    _word_boundary_positions,
    build_chunk_diagnostics,
    build_document_integrity_report,
    chunk_pages,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    effective_chunk_overlap,
    rendered_section_prefix,
    sha256_bytes,
    source_blocks_from_pages,
    source_blocks_sha256,
)
from business_core.parsers import CallbackPageEnricher, DefaultPageEnricher


def test_source_blocks_sha256_is_stable_and_tracks_source_changes() -> None:
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text='甲支持乙。',
        sequence=0,
        locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
    )

    assert source_blocks_sha256([block]) == source_blocks_sha256([block])
    assert source_blocks_sha256([block]) != source_blocks_sha256(
        [block.model_copy(update={'text': '甲支援乙。'})]
    )


def test_pdf_toc_page_numbers_require_matching_parentheses() -> None:
    pages = [
        PageContent(document_id='book', page_number=3, text_blocks=('正文段落内容。',)),
        PageContent(
            document_id='book',
            page_number=4,
            text_blocks=(
                '第一章..................（28）',
                '第二章..................(29)',
                '正文内容..................（30)',
            ),
        ),
    ]

    blocks = source_blocks_from_pages(pages)

    assert [block.block_type for block in blocks] == [
        'paragraph',
        'boilerplate',
        'boilerplate',
        'paragraph',
    ]


def test_pdf_decimal_numbered_headings_nest_section_paths() -> None:
    pages = [
        PageContent(
            document_id='standard',
            page_number=1,
            text_blocks=(
                '1 总则',
                '1.1 范围',
                '1.1.1 目的',
                '正文段落内容。',
                '1.2 规范性引用文件',
                '2 术语和定义',
            ),
        )
    ]

    blocks = source_blocks_from_pages(pages)

    headings = [block for block in blocks if block.block_type == 'heading']
    assert [block.text for block in headings] == [
        '1 总则',
        '1.1 范围',
        '1.1.1 目的',
        '1.2 规范性引用文件',
        '2 术语和定义',
    ]
    assert [block.section_path for block in headings] == [
        ('1 总则',),
        ('1 总则', '1.1 范围'),
        ('1 总则', '1.1 范围', '1.1.1 目的'),
        ('1 总则', '1.2 规范性引用文件'),
        ('2 术语和定义',),
    ]
    body = next(block for block in blocks if block.text == '正文段落内容。')
    assert body.block_type == 'paragraph'
    assert body.section_path == ('1 总则', '1.1 范围', '1.1.1 目的')
    assert body.locator.page_start == body.locator.page_end == 1


def test_pdf_numbered_heading_with_body_is_split() -> None:
    pages = [
        PageContent(
            document_id='standard',
            page_number=1,
            text_blocks=('1.1 范围\n\n本文件规定了编号标题的识别规则。',),
        )
    ]

    blocks = source_blocks_from_pages(pages)

    assert [block.block_type for block in blocks] == ['heading', 'paragraph']
    assert blocks[0].text == '1.1 范围'
    assert blocks[1].text == '本文件规定了编号标题的识别规则。'
    assert blocks[1].section_path == ('1.1 范围',)


@pytest.mark.parametrize(
    'text',
    [
        '2024 年度报告',
        '0.5 米以上的间距',
        '12 月 31 日的记录',
        '100 万元的预算',
    ],
)
def test_pdf_numeric_quantities_and_years_are_not_numbered_headings(text: str) -> None:
    pages = [PageContent(document_id='book', page_number=1, text_blocks=(text,))]

    blocks = source_blocks_from_pages(pages)

    assert [block.block_type for block in blocks] == ['paragraph']


@pytest.mark.parametrize('text', ['2 分析与讨论', '3 时间安排', '4 个人防护'])
def test_pdf_numbered_titles_starting_with_unit_character_are_headings(text: str) -> None:
    pages = [PageContent(document_id='book', page_number=1, text_blocks=(text, '正文内容。'))]

    blocks = source_blocks_from_pages(pages)

    heading = next(block for block in blocks if block.text == text)
    assert heading.block_type == 'heading'


def test_pdf_chapter_headings_keep_existing_section_levels() -> None:
    pages = [
        PageContent(
            document_id='book',
            page_number=1,
            text_blocks=('第一章 总则', '第一节 范围', '第二章 术语', '正文内容。'),
        )
    ]

    blocks = source_blocks_from_pages(pages)

    assert [block.section_path for block in blocks if block.block_type == 'heading'] == [
        ('第一章 总则',),
        ('第一章 总则', '第一节 范围'),
        ('第二章 术语',),
    ]


def test_single_page_pdf_short_notice_is_not_cover_boilerplate() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    regions = ('通知', '请于周五前提交材料', '联系人：办公室')
    pages = [PageContent(document_id='notice', page_number=1, text='\n\n'.join(regions))]

    blocks = source_blocks_from_pages(pages)
    chunks = chunk_pages(pages, scope=scope, parser_version='pdf-v1')

    assert [block.text for block in blocks] == list(regions)
    assert all(block.block_type != 'boilerplate' for block in blocks)
    assert chunks
    chunk_text = '\n'.join(chunk.text for chunk in chunks)
    assert all(region in chunk_text for region in regions)


def test_single_page_pdf_ordinary_prose_is_not_cover_boilerplate() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    regions = (
        'INTRODUCTION',
        'This short memo explains the review process. It is ordinary prose.',
        'CONCLUSION',
    )
    pages = [
        PageContent(document_id='memo', page_number=1, text_blocks=regions),
    ]

    blocks = source_blocks_from_pages(pages)
    chunks = chunk_pages(pages, scope=scope, parser_version='pdf-v1')

    assert all(block.block_type != 'boilerplate' for block in blocks)
    assert chunks
    assert any('ordinary prose' in chunk.text for chunk in chunks)


def test_multi_page_pdf_cover_page_remains_boilerplate() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    pages = [
        PageContent(
            document_id='book',
            page_number=1,
            text_blocks=('Book Title', 'Author Name', 'Publisher'),
        ),
        PageContent(
            document_id='book',
            page_number=2,
            text_blocks=('Chapter One', 'This is the body of the book.'),
        ),
    ]

    blocks = source_blocks_from_pages(pages)
    chunks = chunk_pages(pages, scope=scope, parser_version='pdf-v1')

    first_page_blocks = [block for block in blocks if block.locator.page_start == 1]
    assert first_page_blocks
    assert all(block.block_type == 'boilerplate' for block in first_page_blocks)
    assert any(
        block.locator.page_start == 2 and block.text == 'This is the body of the book.'
        for block in blocks
    )
    assert chunks
    assert all(chunk.page_start == chunk.page_end == 2 for chunk in chunks)


def test_multi_page_pdf_cover_followed_only_by_whitespace_is_not_boilerplate() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    pages = [
        PageContent(
            document_id='book',
            page_number=1,
            text_blocks=('Book Title', 'Author Name', 'Publisher'),
        ),
        PageContent(
            document_id='book',
            page_number=2,
            text=' \n\t ',
            image_description='   ',
            text_blocks=('', '   '),
            layout_regions=('', ' \t '),
            layout_items=(PdfLayoutItem(kind='text', text='   '),),
        ),
    ]

    blocks = source_blocks_from_pages(pages)
    chunks = chunk_pages(pages, scope=scope, parser_version='pdf-v1')

    first_page_blocks = [block for block in blocks if block.locator.page_start == 1]
    assert first_page_blocks
    assert all(block.block_type != 'boilerplate' for block in first_page_blocks)
    assert chunks
    assert any('Book Title' in chunk.text for chunk in chunks)


def test_chunk_profile_preview_digest_binds_source_and_both_profiles() -> None:
    arguments = {
        'chunk_min_characters': 100,
        'chunk_max_characters': 1_000,
        'chunk_overlap_characters': 100,
        'current_chunk_min_characters': 0,
        'current_chunk_max_characters': 4_000,
        'current_chunk_overlap_characters': 400,
        'current_chunking_strategy_version': 'unversioned-legacy',
    }
    digest = chunk_profile_preview_sha256('a' * 64, **arguments)

    assert digest == chunk_profile_preview_sha256('a' * 64, **arguments)
    assert digest != chunk_profile_preview_sha256('b' * 64, **arguments)
    assert digest != chunk_profile_preview_sha256(
        'a' * 64, **(arguments | {'chunk_max_characters': 1_200})
    )
    assert digest != chunk_profile_preview_sha256(
        'a' * 64, **(arguments | {'current_chunk_max_characters': 3_000})
    )
    assert digest != chunk_profile_preview_sha256(
        'a' * 64,
        **(arguments | {'current_chunking_strategy_version': 'previous-chunker'}),
    )


def test_recursive_chunk_split_prefers_sentence_then_clause_boundaries() -> None:
    text = '甲' * 50 + '。' + '乙' * 60 + '，' + '丙' * 100
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='paragraph', block_start=0, block_end=0, char_start=40, char_end=40 + len(text)
        ),
    )

    fragments = _split_source_block(block, max_characters=100, min_characters=20)

    assert [fragment for fragment, _ in fragments][:2] == ['甲' * 50 + '。', '乙' * 60 + '，']
    assert all(len(fragment) <= 100 for fragment, _ in fragments)
    for fragment, locator in fragments:
        assert locator.char_start is not None
        assert locator.char_end is not None
        start = locator.char_start - 40
        end = locator.char_end - 40
        assert text[start:end] == fragment


def test_recursive_chunk_split_keeps_abbreviations_and_decimals_inside_sentences() -> None:
    offset = 40
    text = (
        'Dr. Smith measured 3.14159 units. '
        'Ms. Jones cited Fig. 2 and Prof. Lee at 2.0. '
        'The team left afterwards. '
    ) * 6
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='paragraph',
            block_start=0,
            block_end=0,
            char_start=offset,
            char_end=offset + len(text),
        ),
    )

    fragments = _split_source_block(block, max_characters=256, min_characters=40)

    assert len(fragments) > 1
    assert any('Dr. Smith' in fragment for fragment, _ in fragments)
    assert any('3.14159' in fragment for fragment, _ in fragments)
    for fragment, locator in fragments:
        assert locator.char_start is not None
        assert locator.char_end is not None
        start = locator.char_start - offset
        end = locator.char_end - offset
        assert text[start:end] == fragment
        following = text[end : end + 1]
        assert not fragment.endswith(('Dr.', 'Ms.', 'Fig.', 'Prof.'))
        if fragment.endswith('.') and len(fragment) > 1 and fragment[-2].isdigit():
            assert not following.isdigit()


def test_sentence_boundary_splits_unlisted_dotted_tokens() -> None:
    text = 'The filename is config.json. Then continue.'
    period = text.index('. Then')

    assert documents_module._is_sentence_period(text, period, len(text))

    for text in ('Use e.g. this example.', 'A U.S. rule applies.'):
        period = text.index('. ')
        assert not documents_module._is_sentence_period(text, period, len(text))


def test_recursive_chunk_split_falls_back_to_bounded_character_ranges() -> None:
    text = '无分隔符' * 70
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
    )

    fragments = _split_source_block(block, max_characters=100)

    assert ''.join(fragment for fragment, _ in fragments) == text
    assert all(len(fragment) <= 100 for fragment, _ in fragments)


def test_recursive_chunk_split_handles_many_short_sentences_without_deep_recursion() -> None:
    text = '短句。' * 1_200
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
    )

    fragments = _split_source_block(block, max_characters=4_000)

    assert ''.join(fragment for fragment, _ in fragments) == text
    assert len(fragments) == 1_200


def test_recursive_chunk_split_does_not_leave_a_tiny_prefix_before_long_text() -> None:
    text = '甲。' + '乙' * 10_000
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
    )

    fragments = _split_source_block(block, max_characters=4_000, min_characters=0)
    chunks = chunk_source_blocks(
        [block],
        scope=CorpusScope(corpus_id='books', group_id='books', display_name='Books'),
        parser_version='text-v1',
        max_characters=4_000,
        overlap_characters=400,
    )

    assert ''.join(fragment for fragment, _ in fragments) == text
    assert len(fragments[0][0]) >= 2_000
    assert all(len(fragment) <= 4_000 for fragment, _ in fragments)
    assert len(chunks[0].text) >= 2_000
    assert all(len(chunk.text) <= 4_000 for chunk in chunks)


def test_split_source_block_preserves_code_indentation_at_split_boundaries() -> None:
    text = '\n'.join(
        ['def verify():', *(f'    step_{index:02d} = run_probe({index})' for index in range(12))]
    )
    block = DocumentSourceBlock(
        block_id='book:html:0',
        document_id='book',
        block_type='code_block',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='code_block',
            block_start=0,
            block_end=0,
            char_start=40,
            char_end=40 + len(text),
        ),
    )

    fragments = _split_source_block(block, max_characters=100)

    assert len(fragments) > 1
    for fragment, locator in fragments:
        assert len(fragment) <= 100
        assert locator.char_start is not None
        assert locator.char_end is not None
        start = locator.char_start - 40
        end = locator.char_end - 40
        assert text[start:end] == fragment
    assert sum(fragment.startswith('    step_') for fragment, _ in fragments) > 1
    assert all(not fragment.startswith('step_') for fragment, _ in fragments)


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
    assert book_a.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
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


def test_chunk_pages_keeps_abbreviations_and_decimals_inside_sentences() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = ('Dr. Smith measured 3.14 units. Ms. Jones cited Fig. 2. ') * 8
    pages = [PageContent(document_id='book', page_number=1, text=text)]

    chunks = chunk_pages(
        pages,
        scope=scope,
        parser_version='parser-1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert 'Dr.\nSmith' not in chunk.text
        assert 'Ms.\nJones' not in chunk.text
        assert 'Fig.\n2' not in chunk.text
        assert '3.\n14' not in chunk.text
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())


def test_chunk_source_blocks_uses_exact_overlap_and_balances_short_tail() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = 'x' * 496
    blocks = [
        DocumentSourceBlock(
            block_id='book:txt:0',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=0,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=100,
                char_end=100 + len(text),
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )

    assert len(chunks) == 3
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(len(chunk.text) >= 100 for chunk in chunks)
    assert chunks[0].text[-32:] == chunks[1].text[:32]
    assert chunks[1].text[-32:] == chunks[2].text[:32]
    assert chunks[1].source_locators[0].char_start == 100 + len(chunks[0].text) - 32


def test_chunk_source_blocks_does_not_overlap_across_structures() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Chapter One',)
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='A' * 211,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=211,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='table_row',
            text='B' * 50,
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='table_row',
                block_start=1,
                block_end=1,
                char_start=211,
                char_end=261,
                section_path=section_path,
                table_index=0,
                row_index=0,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) == 2
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert chunks[1].overlap_characters == 0
    assert chunks[1].text.endswith('B' * 50)
    assert not any(locator.block_start == 0 for locator in chunks[1].source_locators)
    assert any(
        locator.table_index == 0 and locator.char_start == 211 and locator.char_end == 261
        for locator in chunks[1].source_locators
    )


def test_chunk_source_blocks_never_merges_short_chunks_across_sections() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    blocks = [
        DocumentSourceBlock(
            block_id=f'book:md:{index}',
            document_id='book',
            block_type='paragraph',
            text=f'content for section {index}',
            sequence=index,
            section_path=(f'Section {index}',),
            locator=SourceLocator(
                kind='paragraph',
                block_start=index,
                block_end=index,
                section_path=(f'Section {index}',),
            ),
        )
        for index in range(2)
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert len(chunks) == 2
    assert [chunk.section_path for chunk in chunks] == [('Section 0',), ('Section 1',)]


def test_chunk_source_blocks_keeps_child_headings_within_parent_section() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Chapter One',
            sequence=0,
            section_path=('Chapter One',),
            locator=SourceLocator(
                kind='heading', block_start=0, block_end=0, section_path=('Chapter One',)
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='heading',
            text='Section A',
            sequence=1,
            section_path=('Chapter One', 'Section A'),
            locator=SourceLocator(
                kind='heading',
                block_start=1,
                block_end=1,
                section_path=('Chapter One', 'Section A'),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:2',
            document_id='book',
            block_type='paragraph',
            text='A' * 80,
            sequence=2,
            section_path=('Chapter One', 'Section A'),
            locator=SourceLocator(
                kind='paragraph',
                block_start=2,
                block_end=2,
                section_path=('Chapter One', 'Section A'),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:3',
            document_id='book',
            block_type='heading',
            text='Section B',
            sequence=3,
            section_path=('Chapter One', 'Section B'),
            locator=SourceLocator(
                kind='heading',
                block_start=3,
                block_end=3,
                section_path=('Chapter One', 'Section B'),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:4',
            document_id='book',
            block_type='paragraph',
            text='B' * 80,
            sequence=4,
            section_path=('Chapter One', 'Section B'),
            locator=SourceLocator(
                kind='paragraph',
                block_start=4,
                block_end=4,
                section_path=('Chapter One', 'Section B'),
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert len(chunks) == 1
    assert chunks[0].section_path == ('Chapter One',)
    assert 'Section A' in chunks[0].text
    assert 'Section B' in chunks[0].text


def test_chunk_source_blocks_rebalances_short_middle_window_with_source_offsets() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    texts = ['a' * 250, 'b' * 30, 'c' * 250]
    blocks = []
    offset = 0
    for index, text in enumerate(texts):
        blocks.append(
            DocumentSourceBlock(
                block_id=f'book:txt:{index}',
                document_id='book',
                block_type='paragraph',
                text=text,
                sequence=index,
                locator=SourceLocator(
                    kind='paragraph',
                    block_start=index,
                    block_end=index,
                    char_start=offset,
                    char_end=offset + len(text),
                ),
            )
        )
        offset += len(text)

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert [len(chunk.text) for chunk in chunks] == [250, 100, 181]
    assert chunks[1].source_locators[-1].char_end == 250 + 30 + 69
    assert chunks[2].source_locators[0].char_start == 250 + 30 + 69


def test_chunk_source_blocks_preserves_interior_whitespace_for_offsets() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = 'Alpha   supports\tBeta and Gamma.'
    blocks = [
        DocumentSourceBlock(
            block_id='book:txt:0',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=0,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=40,
                char_end=40 + len(text),
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert chunks[0].text == text
    assert chunks[0].source_locators[0].char_start == 40
    assert chunks[0].source_locators[0].char_end == 40 + len(text)


def test_chunk_rebalance_keeps_a_grapheme_ending_in_whitespace() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    prefix = 'a' * 182 + '\u0600 '
    suffix = 'b' * 70
    texts = (prefix + suffix, 'c' * 29)
    blocks = [
        DocumentSourceBlock(
            block_id=f'book:txt:{index}',
            document_id='book',
            block_type='paragraph',
            text=source,
            sequence=index,
            locator=SourceLocator(
                kind='paragraph',
                block_start=index,
                block_end=index,
                char_start=0,
                char_end=len(source),
            ),
        )
        for index, source in enumerate(texts)
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert [chunk.text for chunk in chunks] == [prefix, f'{suffix}\n{texts[1]}']
    assert chunks[0].source_locators[0].char_end == len(prefix)
    assert chunks[1].source_locators[0].char_start == len(prefix)


def test_chunk_pages_rejects_invalid_limits() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    with pytest.raises(ValueError, match='at least 256'):
        chunk_pages([], scope=scope, parser_version='parser-1', max_characters=32)


def test_chunk_source_blocks_keeps_heading_context_without_repeating_heading_text() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Fleet doctrine',
            sequence=0,
            section_path=('Fleet doctrine',),
            locator=SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=14,
                section_path=('Fleet doctrine',),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='Alpha supports Beta.',
            sequence=1,
            section_path=('Fleet doctrine',),
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=20,
                section_path=('Fleet doctrine',),
            ),
        ),
    ]

    chunks = chunk_source_blocks(blocks, scope=scope, parser_version='markdown-v1')

    assert len(chunks) == 1
    assert chunks[0].text == 'Fleet doctrine\nAlpha supports Beta.'


def test_chunk_source_blocks_keeps_nonheading_paragraph_matching_nested_heading() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Top', 'Sub')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='Sub',
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=3,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='Real body.',
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=10,
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == 'Top / Sub\nSub\nReal body.'
    for locator in chunks[0].source_locators:
        assert locator.block_start is not None
        block = blocks[locator.block_start]
        assert locator.char_start is not None and locator.char_end is not None
        recovered = block.text[locator.char_start : locator.char_end]
        assert recovered in chunks[0].text


def test_chunk_source_blocks_overlap_carries_nonheading_paragraph_matching_heading() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Top', 'Sub')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='Sub',
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=3,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='A' * 900,
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=900,
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    carried = chunks[1]
    assert carried.text.startswith('Top / Sub\nSub\n')
    assert carried.overlap_characters == len('Sub')
    assert any(locator.block_start == 0 for locator in carried.source_locators)
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered in chunk.text


def test_chunk_source_blocks_keeps_true_heading_display_without_duplicating_text() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Top',)
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Top',
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=3,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='Body.',
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=5,
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == 'Top\nBody.'
    heading_locator = chunks[0].source_locators[0]
    assert heading_locator.kind == 'heading'
    assert (heading_locator.block_start, heading_locator.char_start, heading_locator.char_end) == (
        0,
        0,
        3,
    )


def test_chunk_source_blocks_rebalances_from_previous_nonheading_matching_section_name() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Top', 'Alpha')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='a' * 250,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=250,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='Alpha',
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=5,
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert len(chunks) == 2
    bodies = [chunk.text.split('\n', 1)[1] for chunk in chunks]
    assert bodies == ['a' * 125, f'{"a" * 125}\nAlpha']
    assert all(len(body) >= 100 for body in bodies)
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered and recovered in chunk.text


def test_chunk_source_blocks_transfers_from_next_nonheading_matching_section_name() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_name = 'Alpha' * 24
    section_path = ('Top', section_name)
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='x' * 80,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=80,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text=section_name,
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=len(section_name),
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert len(chunks) == 2
    bodies = [chunk.text.split('\n', 1)[1] for chunk in chunks]
    assert bodies == [f'{"x" * 80}\n{section_name[:19]}', section_name[19:]]
    assert all(len(body) >= 100 for body in bodies)
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered and recovered in chunk.text


def test_chunk_pages_keeps_pdf_heading_display_without_duplicating_text() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    pages = [
        PageContent(
            document_id='book',
            page_number=2,
            text_blocks=('第一章', '正文段落。'),
        )
    ]

    chunks = chunk_pages(
        pages,
        scope=scope,
        parser_version='pdf-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) == 1
    assert chunks[0].text == '第一章\n正文段落。'
    assert [locator.kind for locator in chunks[0].source_locators] == ['pdf_page', 'pdf_page']


def test_chunk_source_blocks_keeps_heading_context_distinct_from_body_fragments() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Fleet doctrine', 'Operations')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Fleet doctrine',
            sequence=0,
            section_path=('Fleet doctrine',),
            locator=SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=len('Fleet doctrine'),
                section_path=('Fleet doctrine',),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='heading',
            text='Operations',
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='heading',
                block_start=1,
                block_end=1,
                char_start=0,
                char_end=len('Operations'),
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:2',
            document_id='book',
            block_type='paragraph',
            text='Operation details. ' * 60,
            sequence=2,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=2,
                block_end=2,
                char_start=0,
                char_end=len('Operation details. ' * 60),
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) > 1
    blocks_by_sequence = {block.sequence: block for block in blocks}
    first_lines = {chunk.text.split('\n', 1)[0] for chunk in chunks}
    assert first_lines == {'Fleet doctrine', 'Fleet doctrine / Operations'}
    for chunk in chunks:
        heading_locators = [
            locator for locator in chunk.source_locators if locator.kind == 'heading'
        ]
        assert {locator.block_start for locator in heading_locators} == {0, 1}
        for locator in heading_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.char_start == 0
            assert locator.char_end == len(block.text)
            assert block.section_path and block.section_path[-1] == block.text
            if block.text not in chunk.text:
                assert any(
                    other.kind != 'heading'
                    and other.section_path[: len(block.section_path)] == block.section_path
                    for other in chunk.source_locators
                )
        body_locators = [
            locator for locator in chunk.source_locators if locator.kind == 'paragraph'
        ]
        assert body_locators
        for locator in body_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered and recovered in chunk.text


def test_chunk_source_blocks_keeps_heading_context_for_overlap_fragments() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')

    def heading(sequence: int, text: str, path: tuple[str, ...]) -> DocumentSourceBlock:
        return DocumentSourceBlock(
            block_id=f'book:md:{sequence}',
            document_id='book',
            block_type='heading',
            text=text,
            sequence=sequence,
            section_path=path,
            locator=SourceLocator(
                kind='heading',
                block_start=sequence,
                block_end=sequence,
                char_start=0,
                char_end=len(text),
                section_path=path,
            ),
        )

    def paragraph(sequence: int, text: str, path: tuple[str, ...]) -> DocumentSourceBlock:
        return DocumentSourceBlock(
            block_id=f'book:md:{sequence}',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=sequence,
            section_path=path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=sequence,
                block_end=sequence,
                char_start=0,
                char_end=len(text),
                section_path=path,
            ),
        )

    blocks = [
        heading(0, 'Chapter', ('Chapter',)),
        heading(1, 'Alpha', ('Chapter', 'Alpha')),
        paragraph(2, 'A' * 240, ('Chapter', 'Alpha')),
        heading(3, 'Beta', ('Chapter', 'Beta')),
        paragraph(4, 'B' * 300, ('Chapter', 'Beta')),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=64,
        min_characters=0,
    )

    cross_section = next(
        chunk
        for chunk in chunks
        if any(locator.block_start == 2 for locator in chunk.source_locators)
        and any(locator.block_start == 4 for locator in chunk.source_locators)
    )
    assert cross_section.overlap_characters > 0
    heading_starts = {
        locator.block_start
        for locator in cross_section.source_locators
        if locator.kind == 'heading'
    }
    assert {0, 1, 3}.issubset(heading_starts)


def test_chunk_source_blocks_repeats_heading_locator_on_later_windows() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Fleet doctrine',)
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Fleet doctrine',
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=14,
                section_path=section_path,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='paragraph',
            text='内容' * 200,
            sequence=1,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=20,
                char_end=420,
                section_path=section_path,
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith('Fleet doctrine\n')
        assert any(
            locator.kind == 'heading' and locator.block_start == 0
            for locator in chunk.source_locators
        )


def test_chunk_source_blocks_keeps_tables_separate_from_prose() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    blocks = [
        DocumentSourceBlock(
            block_id='book:docx:0',
            document_id='book',
            block_type='paragraph',
            text='Opening paragraph.',
            sequence=0,
            locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
        ),
        DocumentSourceBlock(
            block_id='book:docx:1',
            document_id='book',
            block_type='table_row',
            text='Unit | Role',
            sequence=1,
            locator=SourceLocator(
                kind='table_row', block_start=1, block_end=1, table_index=0, row_index=0
            ),
        ),
        DocumentSourceBlock(
            block_id='book:docx:2',
            document_id='book',
            block_type='table_row',
            text='Unit: Alpha | Role: Support',
            sequence=2,
            locator=SourceLocator(
                kind='table_row', block_start=2, block_end=2, table_index=0, row_index=1
            ),
        ),
        DocumentSourceBlock(
            block_id='book:docx:3',
            document_id='book',
            block_type='paragraph',
            text='Closing paragraph.',
            sequence=3,
            locator=SourceLocator(kind='paragraph', block_start=3, block_end=3),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='docx-v1',
        max_characters=256,
        overlap_characters=0,
        min_characters=100,
    )

    assert len(chunks) == 3
    table_chunks = [
        chunk
        for chunk in chunks
        if any(locator.table_index == 0 for locator in chunk.source_locators)
    ]
    assert len(table_chunks) == 1
    assert 'Unit: Alpha | Role: Support' in table_chunks[0].text
    assert all(
        locator.table_index == 0
        for chunk in table_chunks
        for locator in chunk.source_locators
        if locator.table_index is not None
    )


def test_chunk_source_blocks_counts_long_section_prefix_toward_limit() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('第一章' * 35, '第二章' * 35)
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='舰' * 600,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=600,
                section_path=section_path,
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.section_path == section_path for chunk in chunks)


def test_section_prefix_uses_the_deepest_suffix_that_fits() -> None:
    section_path = ('A' * 100, 'B' * 100, 'C' * 100)

    assert _section_prefix(section_path) == ' / '.join(section_path)
    # The budget is max_characters - 2: one separator and at least one content character.
    assert _section_prefix(section_path, 256) == f'{"B" * 100} / {"C" * 100}'
    assert _section_prefix(section_path, 106) == 'C' * 100
    assert _section_prefix(section_path, 100) == ''
    assert _section_prefix(('Fleet doctrine',), 256) == 'Fleet doctrine'
    # A leaf that cannot fit is omitted so content keeps the remaining budget.
    assert _section_prefix(('L' * 300,), 256) == ''


def test_rendered_section_prefix_keeps_historical_versions_replayable() -> None:
    section_path = ('Fleet doctrine', 'Operations')

    assert (
        rendered_section_prefix(section_path, 256, CHUNKING_STRATEGY_VERSION)
        == 'Fleet doctrine / Operations'
    )
    assert rendered_section_prefix(section_path, 256, 'recursive-boundaries-v2') == 'Fleet doctrine'
    # An overlong ancestor no longer displaces the leaf under the newer versions.
    overlong = ('A' * 260, 'B' * 40)
    assert rendered_section_prefix(overlong, 256, CHUNKING_STRATEGY_VERSION) == 'B' * 40
    assert rendered_section_prefix(overlong, 256, 'recursive-boundaries-v2') == ''


def test_chunk_source_blocks_diagnoses_and_excludes_overlong_heading_metadata() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    heading = ('Long-heading-segment-' * 30)[:509]
    body = 'Body sentence. ' * 100
    parsed = parse_text_document(
        'book.md',
        f'# {heading}\n\n{body}'.encode(),
        document_id='book',
    )
    blocks = list(parsed.source_blocks)
    heading_block, body_block = blocks
    assert heading_block.block_type == 'heading'
    assert heading_block.text == heading

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=300,
        overlap_characters=30,
    )
    diagnostics = build_chunk_diagnostics(
        blocks,
        chunks,
        min_characters=0,
        max_characters=300,
        overlap_characters=30,
    )

    assert len(chunks) > 1
    assert all(0 < len(chunk.text) <= 300 for chunk in chunks)
    assert all(chunk.section_path == (heading,) for chunk in chunks)
    for chunk in chunks:
        assert heading not in chunk.text
        assert [
            locator.kind for locator in chunk.source_locators if locator.kind == 'heading'
        ] == []
        assert all(
            locator.block_start == body_block.locator.block_start
            for locator in chunk.source_locators
        )
        recovered = [
            _recover_locator_fragment(body_block, locator) for locator in chunk.source_locators
        ]
        assert all(fragment for fragment in recovered)
        assert '\n'.join(recovered) == chunk.text

    assert diagnostics.dropped_header_only_block_count == 1
    dropped = diagnostics.dropped_header_only_blocks[0]
    assert (
        dropped.document_id,
        dropped.sequence,
        dropped.block_start,
        dropped.block_end,
        dropped.kind,
        dropped.char_start,
        dropped.char_end,
        dropped.length,
        dropped.reason,
    ) == ('book', 0, 0, 0, 'heading', 0, len(heading), len(heading), 'size_limit')


def test_chunk_source_blocks_prefers_full_nested_section_prefix() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('Fleet doctrine', 'Operations', 'Night watch')
    text = 'Operation details. ' * 60
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=len(text),
                section_path=section_path,
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=0,
    )

    prefix = 'Fleet doctrine / Operations / Night watch'
    assert len(chunks) > 1
    assert all(chunk.text.startswith(f'{prefix}\n') for chunk in chunks)
    assert all(chunk.section_path == section_path for chunk in chunks)
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)


def test_chunk_source_blocks_keeps_deepest_section_context_within_prefix_budget() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section_path = ('第一章' * 35, '第二章' * 35, '第三章' * 35, '末节')
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='paragraph',
            text='舰' * 600,
            sequence=0,
            section_path=section_path,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=600,
                section_path=section_path,
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-v1',
        max_characters=256,
        overlap_characters=0,
    )

    expected_prefix = ' / '.join(section_path[1:])
    assert len(expected_prefix) <= 254
    assert len(chunks) > 1
    assert all(chunk.text.startswith(f'{expected_prefix}\n') for chunk in chunks)
    assert all(len(chunk.text) <= 256 for chunk in chunks)


def test_chunk_source_blocks_splits_chinese_at_clause_punctuation() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    first_clause = '前' * 180
    second_clause = '后' * 180
    text = f'{first_clause}，{second_clause}。'
    blocks = [
        DocumentSourceBlock(
            block_id='book:txt:0',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=0,
            locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='text-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks) == 2
    assert chunks[0].text.endswith('，')
    assert chunks[1].text.endswith('。')
    assert all(len(chunk.text) <= 256 for chunk in chunks)


def test_chunk_pages_keeps_short_ocr_watermark_with_page_locator() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    pages = [
        PageContent(
            document_id='book',
            page_number=9,
            text='USN',
            ocr_status='completed',
        )
    ]

    chunks = chunk_pages(pages, scope=scope, parser_version='pdf-v1')

    assert len(chunks) == 1
    assert chunks[0].text == 'USN'
    assert chunks[0].page_start == chunks[0].page_end == 9
    assert chunks[0].source_locators[0].page_start == 9


def test_chunk_source_block_offsets_remain_document_relative() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    block_text = 'Alpha supports Beta. Gamma supports Delta.'
    blocks = [
        DocumentSourceBlock(
            block_id='book:txt:0',
            document_id='book',
            block_type='paragraph',
            text=block_text,
            sequence=0,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=100,
                char_end=100 + len(block_text),
            ),
        )
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=0,
    )

    assert len(chunks[0].source_locators) == 2
    assert chunks[0].source_locators[0].char_start == 100
    assert chunks[0].source_locators[0].char_end == 100 + len('Alpha supports Beta.')
    assert chunks[0].source_locators[1].char_start == 100 + block_text.index('Gamma')
    assert chunks[0].source_locators[1].char_end == 100 + len(block_text)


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


def test_document_integrity_ignores_short_repeated_ocr_watermarks() -> None:
    pages = [
        PageContent(document_id='book', page_number=number, text='USN', ocr_status='completed')
        for number in (9, 11, 25, 437)
    ]

    report = build_document_integrity_report(437, pages)

    assert report.duplicate_text_pages == []
    assert report.empty_text_pages == []
    assert report.algorithm_version == '3'


def test_blank_pages_do_not_make_complete_page_structure_incomplete() -> None:
    pages = [
        PageContent(document_id='blank-book', page_number=1, ocr_status='pending'),
        PageContent(document_id='blank-book', page_number=2, ocr_status='pending'),
    ]

    report = build_document_integrity_report(2, pages)

    assert report.empty_text_pages == [1, 2]
    assert report.failed_pages == []
    assert report.visual_pages == []
    assert report.unresolved_visual_pages == []
    assert report.structure_complete is True


def test_document_integrity_reports_failed_pages_separately_from_blank_pages() -> None:
    pages = [
        PageContent(document_id='damaged-book', page_number=1, text='Recovered page text.'),
        PageContent(
            document_id='damaged-book',
            page_number=2,
            text='',
            ocr_status='failed',
        ),
    ]

    report = build_document_integrity_report(2, pages)

    assert report.empty_text_pages == [2]
    assert report.failed_pages == [2]
    assert report.structure_complete is True


def _recover_locator_fragment(block: DocumentSourceBlock, locator: SourceLocator) -> str:
    assert locator.char_start is not None and locator.char_end is not None
    origin = block.locator.char_start if block.locator.char_start is not None else 0
    start = locator.char_start - origin
    end = locator.char_end - origin
    assert 0 <= start < end <= len(block.text)
    return block.text[start:end]


def test_chunk_source_blocks_folds_orphan_heading_and_keeps_table_header_context() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    section = ('Section',)
    header_text = 'Name | Value'
    row_text = 'Alpha | ' + 'x' * 100 + ' ' + 'y' * 100 + ' | End'
    blocks = [
        DocumentSourceBlock(
            block_id='book:md:0',
            document_id='book',
            block_type='heading',
            text='Section',
            sequence=0,
            section_path=section,
            locator=SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=10,
                char_end=17,
                section_path=section,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:1',
            document_id='book',
            block_type='table_row',
            text=header_text,
            sequence=1,
            section_path=section,
            locator=SourceLocator(
                kind='table_row',
                block_start=1,
                block_end=1,
                char_start=50,
                char_end=50 + len(header_text),
                section_path=section,
                table_index=0,
                row_index=0,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:2',
            document_id='book',
            block_type='table_row',
            text=row_text,
            sequence=2,
            section_path=section,
            locator=SourceLocator(
                kind='table_row',
                block_start=2,
                block_end=2,
                char_start=80,
                char_end=80 + len(row_text),
                section_path=section,
                table_index=0,
                row_index=1,
            ),
        ),
        DocumentSourceBlock(
            block_id='book:md:3',
            document_id='book',
            block_type='heading',
            text='Orphan',
            sequence=3,
            section_path=('Orphan',),
            locator=SourceLocator(
                kind='heading',
                block_start=3,
                block_end=3,
                char_start=500,
                char_end=506,
                section_path=('Orphan',),
            ),
        ),
    ]
    blocks_by_start = {block.locator.block_start: block for block in blocks}

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )
    repeat = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='markdown-structure-v2',
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )
    diagnostics = build_chunk_diagnostics(
        blocks,
        chunks,
        min_characters=100,
        max_characters=256,
        overlap_characters=32,
    )

    assert [chunk.model_dump() for chunk in chunks] == [chunk.model_dump() for chunk in repeat]
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    assert all(
        not all(locator.kind == 'heading' for locator in chunk.source_locators) for chunk in chunks
    )
    assert chunks[0].text.startswith('Section\n')
    assert any(
        locator.kind == 'heading'
        and locator.block_start == 0
        and locator.char_start == 10
        and locator.char_end == 17
        for locator in chunks[0].source_locators
    )
    assert not any(
        locator.block_start == 3 for chunk in chunks for locator in chunk.source_locators
    )
    continuation_chunks = chunks[1:]
    assert continuation_chunks
    for chunk in continuation_chunks:
        assert 'Name | Value' in chunk.text
        assert any(
            locator.kind == 'table_row'
            and locator.block_start == 1
            and locator.table_index == 0
            and locator.row_index == 0
            and locator.char_start == 50
            and locator.char_end == 50 + len(header_text)
            for locator in chunk.source_locators
        )
        assert chunk.text.startswith('Section\nName | Value\n')
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_start[locator.block_start]
            recovered = _recover_locator_fragment(block, locator)
            assert recovered
            if locator.kind == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk.text
    assert diagnostics.below_min_chunks == []
    assert diagnostics.below_min_chunk_count == 0
    assert len(diagnostics.dropped_header_only_blocks) == 1
    dropped = diagnostics.dropped_header_only_blocks[0]
    assert (
        dropped.document_id,
        dropped.sequence,
        dropped.block_start,
        dropped.block_end,
        dropped.kind,
        dropped.char_start,
        dropped.char_end,
        dropped.length,
        dropped.reason,
    ) == ('book', 3, 3, 3, 'heading', 500, 506, 6, 'no_adjacent_content')
    assert diagnostics == build_chunk_diagnostics(
        blocks,
        chunks,
        min_characters=100,
        max_characters=256,
        overlap_characters=32,
    )


def test_markdown_table_continuation_overlap_and_locator_order() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    source = '| A | B |\n| - | - |\n| x | y |\n| z | ' + 't' * 400 + ' |'
    parsed = parse_text_document('book.md', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)
    blocks_by_start = {block.locator.block_start: block for block in blocks}
    header, first_row, long_row = blocks

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=33,
        min_characters=0,
    )

    assert len(chunks) == 3
    continuation = chunks[1]
    assert continuation.text.startswith('A | B\nA: x | B: y\nA: z | B: ')
    assert continuation.text.count('A | B') == 1
    assert continuation.overlap_characters == len(first_row.text)
    assert continuation.text_sha256 == sha256_bytes(continuation.text.encode())
    assert [
        (locator.block_start, locator.row_index) for locator in continuation.source_locators
    ] == [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    assert continuation.source_locators[0] == header.locator

    for chunk in chunks:
        assert len(chunk.text) <= 256
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            assert (
                _recover_locator_fragment(blocks_by_start[locator.block_start], locator)
                in chunk.text
            )

    no_overlap_chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=0,
        min_characters=0,
    )
    assert len(no_overlap_chunks) == 2
    no_overlap_continuation = no_overlap_chunks[1]
    assert no_overlap_continuation.overlap_characters == 0
    assert no_overlap_continuation.text.startswith('A | B\n')
    assert [
        (locator.block_start, locator.row_index)
        for locator in no_overlap_continuation.source_locators
    ] == [(0, 0), (2, 2)]
    assert no_overlap_continuation.source_locators[0] == header.locator
    assert _recover_locator_fragment(long_row, no_overlap_continuation.source_locators[1])


def test_markdown_table_continuation_overlap_filters_partial_header() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    source = '| LongHeaderA | LongHeaderB |\n| - | - |\n| x | y |\n| z | ' + 't' * 400 + ' |'
    parsed = parse_text_document('book.md', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)
    blocks_by_start = {block.locator.block_start: block for block in blocks}
    header, first_row, _long_row = blocks

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=33,
        min_characters=0,
    )

    assert len(chunks) == 4
    continuation = chunks[1]
    assert continuation.text.startswith(
        'LongHeaderA | LongHeaderB\nLongHeaderA: x | LongHeaderB: y\nLongHeaderA: z | '
    )
    assert continuation.text.count('LongHeaderA | LongHeaderB') == 1
    assert continuation.overlap_characters == len(first_row.text)
    assert continuation.source_locators[0] == header.locator
    assert any(
        locator.block_start == first_row.locator.block_start
        and locator.char_start == first_row.locator.char_start
        and locator.char_end == first_row.locator.char_end
        for locator in continuation.source_locators
    )
    for chunk in chunks:
        assert len(chunk.text) <= 256
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            assert (
                _recover_locator_fragment(blocks_by_start[locator.block_start], locator)
                in chunk.text
            )


def test_chunk_diagnostics_unions_heading_locator_spans_and_skips_whitespace_gaps() -> None:
    heading_section = ('Section',)
    heading_text = 'A B\tC'
    heading = DocumentSourceBlock(
        block_id='book:md:0',
        document_id='book',
        block_type='heading',
        text=heading_text,
        sequence=0,
        section_path=heading_section,
        locator=SourceLocator(
            kind='heading',
            block_start=0,
            block_end=0,
            char_start=10,
            char_end=10 + len(heading_text),
            section_path=heading_section,
        ),
    )
    whitespace_heading = DocumentSourceBlock(
        block_id='book:md:1',
        document_id='book',
        block_type='heading',
        text='Left Right',
        sequence=1,
        section_path=('Whitespace',),
        locator=SourceLocator(
            kind='heading',
            block_start=1,
            block_end=1,
            char_start=50,
            char_end=60,
            section_path=('Whitespace',),
        ),
    )
    covered_heading = DocumentSourceBlock(
        block_id='book:md:2',
        document_id='book',
        block_type='heading',
        text='Fully covered',
        sequence=2,
        section_path=('Covered',),
        locator=SourceLocator(
            kind='heading',
            block_start=2,
            block_end=2,
            char_start=70,
            char_end=83,
            section_path=('Covered',),
        ),
    )
    other_document_heading = DocumentSourceBlock(
        block_id='other:md:0',
        document_id='other',
        block_type='heading',
        text='Other',
        sequence=0,
        section_path=('Other',),
        locator=SourceLocator(
            kind='heading',
            block_start=0,
            block_end=0,
            char_start=0,
            char_end=5,
            section_path=('Other',),
        ),
    )

    def diagnostic_chunk(
        sequence: int, section: tuple[str, ...], locator: SourceLocator
    ) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=f'corpus:book:{sequence}',
            document_id='book',
            corpus_id='corpus',
            group_id='graph',
            text='x',
            section_path=section,
            source_locators=(locator,),
            sequence=sequence,
            text_sha256=sha256_bytes(b'x'),
            parser_version='markdown-structure-v2',
        )

    chunks = [
        diagnostic_chunk(
            0,
            heading_section,
            SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=10,
                char_end=12,
                section_path=heading_section,
            ),
        ),
        diagnostic_chunk(
            1,
            heading_section,
            SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=14,
                char_end=15,
                section_path=heading_section,
            ),
        ),
        diagnostic_chunk(
            2,
            heading_section,
            SourceLocator(
                kind='heading',
                block_start=0,
                block_end=0,
                char_start=11,
                char_end=12,
                section_path=heading_section,
            ),
        ),
        diagnostic_chunk(
            3,
            ('Whitespace',),
            SourceLocator(
                kind='heading',
                block_start=1,
                block_end=1,
                char_start=50,
                char_end=54,
                section_path=('Whitespace',),
            ),
        ),
        diagnostic_chunk(
            4,
            ('Whitespace',),
            SourceLocator(
                kind='heading',
                block_start=1,
                block_end=1,
                char_start=55,
                char_end=60,
                section_path=('Whitespace',),
            ),
        ),
        diagnostic_chunk(
            5,
            ('Covered',),
            SourceLocator(
                kind='heading',
                block_start=2,
                block_end=2,
                section_path=('Covered',),
            ),
        ),
    ]

    diagnostics = build_chunk_diagnostics(
        [heading, whitespace_heading, covered_heading, other_document_heading],
        chunks,
        min_characters=0,
        max_characters=256,
        overlap_characters=0,
    )

    assert diagnostics.below_min_chunks == []
    assert len(diagnostics.dropped_header_only_blocks) == 2
    book_dropped = diagnostics.dropped_header_only_blocks[0]
    assert (
        book_dropped.document_id,
        book_dropped.sequence,
        book_dropped.block_start,
        book_dropped.kind,
        book_dropped.char_start,
        book_dropped.char_end,
        book_dropped.length,
        book_dropped.reason,
    ) == ('book', 0, 0, 'heading', 12, 14, 2, 'size_limit')
    other_dropped = diagnostics.dropped_header_only_blocks[1]
    assert (
        other_dropped.document_id,
        other_dropped.sequence,
        other_dropped.block_start,
        other_dropped.char_start,
        other_dropped.char_end,
        other_dropped.length,
        other_dropped.reason,
    ) == ('other', 0, 0, 0, 5, 5, 'no_adjacent_content')


def test_markdown_and_html_table_continuation_chunks_retain_source_header() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    markdown_source = '# Fleet\n\n| Name | Value |\n| --- | --- |\n' + '\n'.join(
        f'| Row{index} | {"x" * 90} |' for index in range(10)
    )
    parsed_markdown = parse_text_document('book.md', markdown_source.encode(), document_id='book')
    markdown_blocks = list(parsed_markdown.source_blocks)
    markdown_chunks = chunk_source_blocks(
        markdown_blocks,
        scope=scope,
        parser_version=parsed_markdown.parser_version,
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )
    markdown_blocks_by_start = {block.locator.block_start: block for block in markdown_blocks}
    markdown_header = next(
        block
        for block in markdown_blocks
        if block.locator.table_index == 0 and block.locator.row_index == 0
    )
    assert markdown_header.text == 'Name | Value'
    assert len(markdown_chunks) > 1
    assert markdown_chunks[1].text.startswith('Fleet\nName | Value\n')
    for chunk in markdown_chunks:
        assert len(chunk.text) <= 256
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        table_locators = [loc for loc in chunk.source_locators if loc.kind == 'table_row']
        assert table_locators
        assert 'Name | Value' in chunk.text
        assert any(
            locator.block_start == markdown_header.locator.block_start
            and locator.table_index == 0
            and locator.row_index == 0
            and locator.char_start == 0
            and locator.char_end == len(markdown_header.text)
            for locator in table_locators
        )
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = markdown_blocks_by_start[locator.block_start]
            recovered = _recover_locator_fragment(block, locator)
            assert recovered
            if locator.kind == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk.text

    html_source = (
        '<h1>Section</h1><table>'
        + ''.join(f'<tr><td>Row{index}</td><td>{"x" * 80}</td></tr>' for index in range(12))
        + '</table>'
    ).encode()
    parsed_html = parse_text_document('book.html', html_source, document_id='html-book')
    html_blocks = list(parsed_html.source_blocks)
    html_chunks = chunk_source_blocks(
        html_blocks,
        scope=scope,
        parser_version=parsed_html.parser_version,
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )
    html_header = html_blocks[1]
    assert html_header.locator.table_index == 0
    assert html_header.locator.row_index == 0
    assert len(html_chunks) > 1
    assert all(chunk.text.startswith('Section\n') for chunk in html_chunks)
    assert all(html_header.text in chunk.text for chunk in html_chunks)
    assert any(
        locator.kind == 'heading' and locator.block_start == html_blocks[0].sequence
        for locator in html_chunks[0].source_locators
    )
    for chunk in html_chunks:
        assert len(chunk.text) <= 256
        assert any(
            locator.kind == 'table_row'
            and locator.block_start == html_header.sequence
            and locator.table_index == 0
            and locator.row_index == 0
            and locator.char_start == 0
            and locator.char_end == len(html_header.text)
            for locator in chunk.source_locators
        )
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = html_blocks[locator.block_start]
            recovered = _recover_locator_fragment(block, locator)
            assert recovered
            if locator.kind == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk.text
    assert all(
        not all(locator.kind == 'heading' for locator in chunk.source_locators)
        for chunk in html_chunks
    )


def test_chunk_diagnostics_reports_measured_below_min_reasons_and_size_dropped_heading() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')

    def paragraph(index: int, text: str, section: tuple[str, ...]) -> DocumentSourceBlock:
        return DocumentSourceBlock(
            block_id=f'book:txt:{index}',
            document_id='book',
            block_type='paragraph',
            text=text,
            sequence=index,
            section_path=section,
            locator=SourceLocator(
                kind='paragraph',
                block_start=index,
                block_end=index,
                char_start=index * 1_000,
                char_end=index * 1_000 + len(text),
                section_path=section,
            ),
        )

    def table_row(
        index: int, text: str, section: tuple[str, ...], row_index: int
    ) -> DocumentSourceBlock:
        return DocumentSourceBlock(
            block_id=f'book:txt:{index}',
            document_id='book',
            block_type='table_row',
            text=text,
            sequence=index,
            section_path=section,
            locator=SourceLocator(
                kind='table_row',
                block_start=index,
                block_end=index,
                char_start=index * 1_000,
                char_end=index * 1_000 + len(text),
                section_path=section,
                table_index=0,
                row_index=row_index,
            ),
        )

    heading_text = 'H' * 240
    heading_section = ('D', heading_text)
    blocks = [
        paragraph(0, 'Tiny.', ('A',)),
        paragraph(1, 'B' * 220, ('B',)),
        paragraph(2, 'Short.', ('C',)),
        table_row(3, 'H | V', ('C',), row_index=0),
        table_row(4, 'a | b', ('C',), row_index=1),
        paragraph(5, 'p' * 120, ('E',)),
        paragraph(6, 'q' * 120, ('E',)),
        paragraph(7, 'D' * 220, ('D',)),
        DocumentSourceBlock(
            block_id='book:txt:8',
            document_id='book',
            block_type='heading',
            text=heading_text,
            sequence=8,
            section_path=heading_section,
            locator=SourceLocator(
                kind='heading',
                block_start=8,
                block_end=8,
                char_start=8_000,
                char_end=8_000 + len(heading_text),
                section_path=heading_section,
            ),
        ),
    ]
    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=32,
        min_characters=200,
    )
    diagnostics = build_chunk_diagnostics(
        blocks,
        chunks,
        min_characters=200,
        max_characters=256,
        overlap_characters=32,
    )

    chunks_by_sequence = {chunk.sequence: chunk for chunk in chunks}
    assert all(
        not all(locator.kind == 'heading' for locator in chunk.source_locators) for chunk in chunks
    )
    below_min_sequences = {chunk.sequence for chunk in chunks if len(chunk.text) < 200}
    assert below_min_sequences
    assert diagnostics.below_min_chunk_count == len(diagnostics.below_min_chunks)
    assert {item.sequence for item in diagnostics.below_min_chunks} == below_min_sequences
    for item in diagnostics.below_min_chunks:
        chunk = chunks_by_sequence[item.sequence]
        assert item.length == len(chunk.text)
        assert item.length < item.min_characters == 200
        assert item.overlap_characters == chunk.overlap_characters
        assert item.document_id == 'book'

    reasons_by_chunk = {item.sequence: item.reason for item in diagnostics.below_min_chunks}
    chunks_by_leading_section: dict[tuple[str, ...], list] = {}
    for chunk in chunks:
        chunks_by_leading_section.setdefault(chunk.section_path[:1], []).append(chunk)
    assert len(chunks_by_leading_section[('A',)]) == 1
    assert reasons_by_chunk[chunks_by_leading_section[('A',)][0].sequence] == 'section_boundary'
    assert len(chunks_by_leading_section[('C',)]) == 2
    assert {reasons_by_chunk[chunk.sequence] for chunk in chunks_by_leading_section[('C',)]} == {
        'structure_boundary'
    }
    assert len(chunks_by_leading_section[('E',)]) == 2
    assert {reasons_by_chunk[chunk.sequence] for chunk in chunks_by_leading_section[('E',)]} == {
        'max_characters_budget'
    }
    assert len(chunks_by_leading_section[('B',)]) == 1
    assert len(chunks_by_leading_section[('B',)][0].text) >= 200
    assert len(chunks_by_leading_section[('D',)]) == 1
    assert len(chunks_by_leading_section[('D',)][0].text) >= 200

    assert len(diagnostics.dropped_header_only_blocks) == 1
    dropped = diagnostics.dropped_header_only_blocks[0]
    assert (
        dropped.document_id,
        dropped.sequence,
        dropped.block_start,
        dropped.block_end,
        dropped.kind,
        dropped.char_start,
        dropped.char_end,
        dropped.length,
        dropped.reason,
    ) == (
        'book',
        8,
        8,
        8,
        'heading',
        8_000,
        8_000 + len(heading_text),
        len(heading_text),
        'size_limit',
    )
    assert not any(
        locator.block_start == 8 for chunk in chunks for locator in chunk.source_locators
    )

    short_only_blocks = [paragraph(0, 'Tiny.', ('A',))]
    short_only_chunks = chunk_source_blocks(
        short_only_blocks,
        scope=scope,
        parser_version='plain-text-v1',
        max_characters=256,
        overlap_characters=32,
        min_characters=200,
    )
    short_only_diagnostics = build_chunk_diagnostics(
        short_only_blocks,
        short_only_chunks,
        min_characters=200,
        max_characters=256,
        overlap_characters=32,
    )
    assert short_only_diagnostics.below_min_chunks[0].reason == 'source_shorter_than_min'
    assert short_only_diagnostics.below_min_chunks[0].length == len(short_only_chunks[0].text)


def test_high_overlap_caps_effective_target_and_avoids_fragmented_chunks() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = ' '.join(f'word{index:03d}' for index in range(80))
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='paragraph',
            block_start=0,
            block_end=0,
            char_start=50,
            char_end=50 + len(text),
        ),
    )
    chunks = chunk_source_blocks(
        [block],
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=200,
    )
    repeat = chunk_source_blocks(
        [block],
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=200,
    )
    diagnostics = build_chunk_diagnostics(
        [block],
        chunks,
        min_characters=0,
        max_characters=256,
        overlap_characters=200,
    )

    assert effective_chunk_overlap(200, 256) == 85
    assert effective_chunk_overlap(40, 256) == 40
    assert effective_chunk_overlap(0, 256) == 0
    assert [chunk.model_dump() for chunk in chunks] == [chunk.model_dump() for chunk in repeat]
    assert len(chunks) >= 3
    assert all(150 <= len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.overlap_characters <= 85 for chunk in chunks)
    assert 0 < max(chunk.overlap_characters for chunk in chunks[1:]) <= 85
    assert max(chunk.overlap_characters for chunk in chunks[1:]) >= 64
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    assert diagnostics.overlap_characters == 200
    assert diagnostics.effective_overlap_characters == 85
    assert diagnostics.chunk_count == len(chunks)
    assert text not in diagnostics.model_dump_json()

    covered = bytearray(len(text))
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.char_start is not None and locator.char_end is not None
            start = locator.char_start - 50
            end = locator.char_end - 50
            assert text[start:end] in chunk.text
            covered[start:end] = b'\x01' * (end - start)
    assert all(covered[index] for index, char in enumerate(text) if not char.isspace())


def test_split_source_block_aligns_words_and_grapheme_clusters() -> None:
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text='placeholder',
        sequence=0,
        locator=SourceLocator(
            kind='paragraph', block_start=0, block_end=0, char_start=100, char_end=111
        ),
    )

    words = [f'word{index}' for index in range(30)]
    word_block = block.model_copy(
        update={
            'text': ' '.join(words),
            'locator': block.locator.model_copy(update={'char_end': 100 + len(' '.join(words))}),
        }
    )
    word_fragments = _split_source_block(word_block, max_characters=24)
    assert ' '.join(fragment for fragment, _ in word_fragments).split() == words
    assert all(len(fragment) <= 24 for fragment, _ in word_fragments)
    for fragment, locator in word_fragments:
        assert locator.char_start is not None and locator.char_end is not None
        start = locator.char_start - 100
        end = locator.char_end - 100
        assert word_block.text[start:end] == fragment

    unicode_text = 'e\u0301' * 20 + '👨‍👩‍👧‍👦' * 5
    unicode_block = block.model_copy(
        update={
            'text': unicode_text,
            'locator': block.locator.model_copy(update={'char_end': 100 + len(unicode_text)}),
        }
    )
    unicode_fragments = _split_source_block(unicode_block, max_characters=32)
    assert ''.join(fragment for fragment, _ in unicode_fragments) == unicode_text
    assert all(len(fragment) <= 32 for fragment, _ in unicode_fragments)
    assert all(
        fragment
        and not fragment.startswith(('\u0301', '\u200d'))
        and not fragment.endswith('\u200d')
        for fragment, _ in unicode_fragments
    )
    for fragment, locator in unicode_fragments:
        assert locator.char_start is not None and locator.char_end is not None
        start = locator.char_start - 100
        end = locator.char_end - 100
        assert unicode_text[start:end] == fragment

    long_word = 'x' * 250
    long_word_block = block.model_copy(
        update={
            'text': long_word,
            'locator': block.locator.model_copy(update={'char_end': 100 + len(long_word)}),
        }
    )
    long_word_fragments = _split_source_block(long_word_block, max_characters=100)
    assert ''.join(fragment for fragment, _ in long_word_fragments) == long_word
    assert all(len(fragment) <= 100 for fragment, _ in long_word_fragments)
    assert long_word_fragments[0][0] == 'x' * 100

    oversized_cluster = 'a' + '\u0301' * 300
    cluster_block = block.model_copy(
        update={
            'text': oversized_cluster,
            'locator': block.locator.model_copy(update={'char_end': 100 + len(oversized_cluster)}),
        }
    )
    cluster_fragments = _split_source_block(cluster_block, max_characters=100)
    cluster_repeat = _split_source_block(cluster_block, max_characters=100)
    assert [item[0] for item in cluster_fragments] == [item[0] for item in cluster_repeat]
    assert [item[1].model_dump() for item in cluster_fragments] == [
        item[1].model_dump() for item in cluster_repeat
    ]
    assert ''.join(fragment for fragment, _ in cluster_fragments) == oversized_cluster
    assert all(0 < len(fragment) <= 100 for fragment, _ in cluster_fragments)
    for fragment, locator in cluster_fragments:
        assert locator.char_start is not None and locator.char_end is not None
        start = locator.char_start - 100
        end = locator.char_end - 100
        assert oversized_cluster[start:end] == fragment


def test_grapheme_boundaries_follow_extended_cluster_rules() -> None:
    def clusters(text: str) -> list[str]:
        boundaries = _grapheme_boundaries(text)
        assert boundaries[0] == 0
        assert boundaries[-1] == len(text)
        assert boundaries == sorted(set(boundaries))
        return [text[start:end] for start, end in zip(boundaries, boundaries[1:], strict=False)]

    # Unicode composition: marks stay with their base; Devanagari conjuncts,
    # conjoining Hangul jamo, Thai spacing marks, and Arabic prepends join.
    assert clusters('e\u0301') == ['e\u0301']
    assert clusters('\u0915\u094d\u0937') == ['\u0915\u094d\u0937']
    assert clusters('\u1100\u1161\u11a8') == ['\u1100\u1161\u11a8']
    assert clusters('\u0e01\u0e33') == ['\u0e01\u0e33']
    assert clusters('\u0600\u0661') == ['\u0600\u0661']

    # Multi-language text: non-joining scripts stay per code point.
    assert clusters('\ud55c\uad6d\uc5b4') == ['\ud55c', '\uad6d', '\uc5b4']
    assert clusters('\u4f60\u597d') == ['\u4f60', '\u597d']

    # Emoji: ZWJ sequences, modifiers, flags, and keycaps are single clusters.
    family = '👨\u200d👩\u200d👧\u200d👦'
    assert clusters(family) == [family]
    assert clusters('👍🏽') == ['👍🏽']
    assert clusters('🇯🇵🇰🇷') == ['🇯🇵', '🇰🇷']
    assert clusters('1\ufe0f\u20e3') == ['1\ufe0f\u20e3']

    # Negative cases: no over-joining across ordinary characters or controls.
    assert clusters('ab') == ['a', 'b']
    assert clusters('👨👩') == ['👨', '👩']
    # A ZWJ only joins after an emoji base, never arbitrary letters.
    assert clusters('a\u200db') == ['a\u200d', 'b']
    assert clusters('\r\n') == ['\r\n']
    assert clusters('a\r\nb') == ['a', '\r\n', 'b']
    assert clusters('a\u2028b') == ['a', '\u2028', 'b']


def test_word_boundaries_keep_dictionary_free_mixed_script_segmentation() -> None:
    text = 'hello世界，안녕'
    positions = _word_boundary_positions(text)
    assert positions[0] == 0
    # A Latin word run stays whole, while script changes and each CJK/Hangul
    # cluster remain separate units without a dictionary.
    assert all(position not in positions for position in range(1, 5))
    assert positions == [0, 5, 6, 7, 8, 9]
    assert positions == sorted(set(positions))


def test_recursive_split_relaxes_minimum_before_cutting_a_cluster() -> None:
    cluster = 'a' + '\u0301' * 6
    text = cluster + 'qq'
    spans = _recursive_split_spans(text, 8, 4)
    assert [text[start:end] for start, end in spans] == [cluster, 'qq']

    # Hard budget 8 can end the 7-code-point cluster even though only 3
    # characters remain for the next piece, below the soft minimum of 4.
    text = 'a' + '\u0301' * 6 + 'q' * 4
    spans = _recursive_split_spans(text, 8, 4)
    assert spans[0] == (0, 7)
    assert all(not text[start:end].startswith('\u0301') for start, end in spans)

    # One cluster longer than the whole budget still falls back deterministically:
    # non-empty bounded spans, exact concatenation, and no split before a cut.
    oversized = 'a' + '\u0301' * 30
    spans = _recursive_split_spans(oversized, 8, 4)
    assert ''.join(oversized[start:end] for start, end in spans) == oversized
    assert all(0 < end - start <= 8 for start, end in spans)
    assert spans == _recursive_split_spans(oversized, 8, 4)


def test_aligned_suffix_start_never_duplicates_a_partial_cluster() -> None:
    cluster = 'a' + '\u0301' * 8
    content = 'x' * 10 + cluster
    boundaries = _grapheme_boundaries(content)
    for limit in range(1, len(cluster) + 1):
        start = _aligned_suffix_start(content, limit)
        assert start in boundaries
        assert start >= 10
    # When the only legal start is beyond the optional window, overlap is dropped.
    assert _aligned_suffix_start(content, 5) == len(content)


def test_chunk_diagnostics_distinguish_missing_effective_overlap_from_zero() -> None:
    legacy = ChunkDiagnostics.model_validate(
        {
            'min_characters': 0,
            'max_characters': 500,
            'overlap_characters': 40,
            'chunk_count': 0,
        }
    )
    assert legacy.effective_overlap_characters is None

    explicit = legacy.model_copy(update={'effective_overlap_characters': 40})
    assert explicit.effective_overlap_characters == 40
    with pytest.raises(ValueError):
        ChunkDiagnostics.model_validate(
            {
                'min_characters': 0,
                'max_characters': 500,
                'overlap_characters': 40,
                'effective_overlap_characters': 41,
                'chunk_count': 0,
            }
        )


def test_high_overlap_aligned_windows_preserve_overlap_boundaries_and_locators() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = ' '.join(f'word{index:02d}' for index in range(80))
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(text)
        ),
    )
    chunks = chunk_source_blocks(
        [block],
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 2
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    for index, chunk in enumerate(chunks[1:], start=1):
        previous = chunks[index - 1]
        assert chunk.overlap_characters > 0
        overlap_text = chunk.text[: chunk.overlap_characters]
        assert previous.text.endswith(overlap_text)
        boundary = len(previous.text) - len(overlap_text)
        assert boundary == 0 or previous.text[boundary - 1] == ' '
        assert not overlap_text.startswith(('\u0301', '\u200d'))
        assert ' ' not in overlap_text[:1]
    for chunk in chunks:
        assert chunk.text
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        for locator in chunk.source_locators:
            assert locator.char_start is not None and locator.char_end is not None
            recovered = text[locator.char_start : locator.char_end]
            assert recovered in chunk.text


@pytest.mark.parametrize(
    'strategy',
    ['recursive-boundaries-v2', 'recursive-sentence-first-v1'],
)
def test_high_overlap_table_chunks_keep_header_once_and_unicode_source(strategy: str) -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    source = (
        '# Fleet\n\n'
        '| Name | Value |\n'
        '| --- | --- |\n'
        + '\n'.join(f'| Row{index} | {"word " * 12} |' for index in range(5))
        + '\n\nShort e\u0301 👨‍👩‍👧‍👦 tail.\n'
    )
    parsed = parse_text_document('book.md', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)
    blocks_by_start = {block.locator.block_start: block for block in blocks}
    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=200,
        min_characters=0,
        chunking_strategy_version=strategy,
    )
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    assert all(chunk.chunking_strategy_version == strategy for chunk in chunks)
    table_chunks = [
        chunk
        for chunk in chunks
        if any(locator.kind == 'table_row' for locator in chunk.source_locators)
    ]
    assert len(table_chunks) > 1
    assert all(chunk.overlap_characters <= 85 for chunk in table_chunks)
    for chunk in table_chunks:
        assert chunk.text.count('Name | Value') == 1
    for chunk in chunks:
        assert chunk.text
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_start[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            origin = block.locator.char_start if block.locator.char_start is not None else 0
            recovered = block.text[locator.char_start - origin : locator.char_end - origin]
            assert recovered
            if locator.kind == 'heading' or block.block_type == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk.text


def test_chunk_overlap_skips_a_hard_cut_grapheme_continuation() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    cluster = 'a' + '\u0301' * 400
    tail = 'b' * 150
    blocks = [
        DocumentSourceBlock(
            block_id='book:txt:0',
            document_id='book',
            block_type='paragraph',
            text=cluster,
            sequence=0,
            locator=SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                char_start=0,
                char_end=len(cluster),
            ),
        ),
        DocumentSourceBlock(
            block_id='book:txt:1',
            document_id='book',
            block_type='paragraph',
            text=tail,
            sequence=1,
            locator=SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=1,
                char_start=len(cluster),
                char_end=len(cluster) + len(tail),
            ),
        ),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=84,
        min_characters=0,
    )

    # The optional overlap must not repeat the 59-character continuation of
    # the cluster that the hard budget already split at 171 and 342.
    assert [chunk.overlap_characters for chunk in chunks] == [0, 0, 0, 0]
    assert chunks[-1].text == tail
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)
    covered = bytearray(len(cluster) + len(tail))
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.char_start is not None and locator.char_end is not None
            covered[locator.char_start : locator.char_end] = b'\x01' * (
                locator.char_end - locator.char_start
            )
    assert all(covered)


def test_chunk_overlap_keeps_a_normal_word_aligned_suffix() -> None:
    scope = CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus')
    text = ' '.join(f'word{index:03d}' for index in range(80))
    block = DocumentSourceBlock(
        block_id='book:txt:0',
        document_id='book',
        block_type='paragraph',
        text=text,
        sequence=0,
        locator=SourceLocator(
            kind='paragraph', block_start=0, block_end=0, char_start=0, char_end=len(text)
        ),
    )

    chunks = chunk_source_blocks(
        [block],
        scope=scope,
        parser_version='plain-text-structure-v1',
        max_characters=256,
        overlap_characters=84,
        min_characters=0,
    )

    assert len(chunks) > 2
    for previous, chunk in zip(chunks, chunks[1:], strict=False):
        assert chunk.overlap_characters > 0
        overlap_text = chunk.text[: chunk.overlap_characters]
        assert previous.text.endswith(overlap_text)
        boundary = len(previous.text) - len(overlap_text)
        assert boundary == 0 or previous.text[boundary - 1] == ' '
        assert not overlap_text.startswith(('\u0301', '\u200d'))


def test_streaming_boundary_index_matches_full_scan_windows() -> None:
    text = (
        'e\u0301' * 3
        + '👨\u200d👩\u200d👧\u200d👦'
        + 'hello 世界，안녕'
        + 'a'
        + '\u0301' * 20
        + ' tail words'
    )
    graphemes = _grapheme_boundaries(text)
    words = _word_boundary_positions(text, graphemes)
    index = _StreamingBoundaryIndex(text)

    for start, end in ((0, 5), (3, 12), (10, 30), (25, 40), (48, len(text))):
        cluster_window, word_window = index.window(start, end)
        assert cluster_window == [offset for offset in graphemes if start < offset <= end]
        assert word_window == [offset for offset in words if start < offset <= end]


def test_streaming_boundary_index_keeps_window_sized_buffers() -> None:
    text = ('a\u0301' * 500 + ' ') * 10
    index = _StreamingBoundaryIndex(text)
    width = 64
    peak = 0
    for start in range(0, len(text) - width, 37):
        index.window(start, start + width)
        peak = max(peak, len(index._graphemes), len(index._words))
    assert peak <= width + 2


def test_grapheme_boundary_cursor_answers_monotonic_queries() -> None:
    text = 'a' + '\u0301' * 8 + 'b👨\u200d👩\u200d👧\u200d👦c'
    boundaries = set(_grapheme_boundaries(text))
    cursor = _GraphemeBoundaryCursor(text)
    for offset in range(1, len(text) + 1):
        assert cursor.is_boundary(offset) is (offset in boundaries)
    # A rewind cannot be answered without rescanning and is reported unsafe.
    assert cursor.is_boundary(5) is False


def test_recursive_split_streams_boundaries_without_full_length_lists(monkeypatch) -> None:
    calls: list[int] = []
    original = documents_module._grapheme_boundaries

    def spy(text: str) -> list[int]:
        calls.append(len(text))
        return original(text)

    monkeypatch.setattr(documents_module, '_grapheme_boundaries', spy)
    text = ('word ' * 2000).strip()

    spans = _recursive_split_spans(text, 256, 0)

    assert calls == []
    assert ''.join(text[start:end] for start, end in spans) == text
    assert all(0 < end - start <= 256 for start, end in spans)
