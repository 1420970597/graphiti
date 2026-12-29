from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from business_core import parsers as parsers_module
from business_core.documents import (
    CorpusScope,
    PageContent,
    build_document_integrity_report,
    chunk_pages,
    source_blocks_from_pages,
)
from business_core.parsers import (
    CallbackPageEnricher,
    PdfEncryptionError,
    PyMuPdfPageParser,
)


def _synthetic_pdf(*texts: str) -> bytes:
    document = pymupdf.open()
    for text in texts:
        page = document.new_page()
        page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def _encrypted_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), 'Encrypted synthetic page.')
    content = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw='user-secret',
        owner_pw='owner-secret',
    )
    document.close()
    return content


class _PageFailingDocument:
    def __init__(self, document: object, failing_indexes: set[int]) -> None:
        self._document = document
        self._failing_indexes = failing_indexes

    def __len__(self) -> int:
        return len(self._document)  # type: ignore[arg-type]

    def __getitem__(self, index: int) -> object:
        if index in self._failing_indexes:
            raise RuntimeError(f'synthetic page {index + 1} read failure')
        return self._document[index]  # type: ignore[index]

    def __getattr__(self, name: str) -> object:
        return getattr(self._document, name)

    def close(self) -> None:
        self._document.close()  # type: ignore[attr-defined]


class _PageFailingFitz:
    def __init__(self, real_fitz: object, failing_indexes: set[int]) -> None:
        self._real_fitz = real_fitz
        self._failing_indexes = failing_indexes

    def open(self, *args: object, **kwargs: object) -> _PageFailingDocument:
        document = self._real_fitz.open(*args, **kwargs)  # type: ignore[attr-defined]
        return _PageFailingDocument(document, self._failing_indexes)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real_fitz, name)


class _RecordingEnricher:
    def __init__(self) -> None:
        self.calls: list[tuple[int, bytes, bool]] = []

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        if not page_png:
            # An enricher may only see an empty image when it cannot reach a model:
            # there is selectable text and no visual content to describe.
            assert extracted_text.strip()
            assert not has_embedded_images
        self.calls.append((page_number, page_png, has_embedded_images))
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=extracted_text,
            image_status='not_applicable',
        )


def test_pdf_header_after_leading_bytes_is_accepted(tmp_path: Path) -> None:
    content = _synthetic_pdf('First page.', 'Second page.')
    shifted = b'leading bytes before the header\n' * 8 + content
    assert shifted.find(b'%PDF-') > 0
    parser = PyMuPdfPageParser()

    pages = parser.parse(shifted, document_id='shifted')
    path = tmp_path / 'shifted.pdf'
    path.write_bytes(shifted)

    assert [page.page_number for page in pages] == [1, 2]
    assert [page.page_number for page in parser.parse_file(path, document_id='shifted')] == [1, 2]
    assert parser.declared_page_count(shifted) == 2
    assert parser.declared_page_count_file(path) == 2


def test_pdf_header_at_the_search_bound_is_accepted(tmp_path: Path) -> None:
    content = _synthetic_pdf('Boundary page.')
    shifted = b'x' * (parsers_module.PDF_HEADER_SEARCH_BYTES - 1) + content
    path = tmp_path / 'boundary.pdf'
    path.write_bytes(shifted)
    parser = PyMuPdfPageParser()

    assert parser.declared_page_count(shifted) == 1
    assert parser.declared_page_count_file(path) == 1


def test_pdf_header_beyond_the_first_kibibyte_is_rejected() -> None:
    content = b'x' * 1100 + _synthetic_pdf('Beyond the bound.')

    with pytest.raises(ValueError, match='PDF header'):
        PyMuPdfPageParser().parse(content, document_id='too-far')


def test_encrypted_pdf_reports_fixed_safe_error(tmp_path: Path) -> None:
    content = _encrypted_pdf()
    path = tmp_path / 'encrypted.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()

    calls = (
        lambda: parser.parse(content, document_id='encrypted'),
        lambda: parser.declared_page_count(content),
        lambda: parser.render_page(content, 1),
        lambda: parser.parse_file(path, document_id='encrypted'),
        lambda: parser.declared_page_count_file(path),
    )
    for call in calls:
        with pytest.raises(PdfEncryptionError) as error:
            call()
        assert str(error.value) == 'PDF is encrypted and requires a password'
        assert 'user-secret' not in str(error.value)
        assert 'owner-secret' not in str(error.value)


@pytest.mark.parametrize('file_backed', [False, True])
def test_page_read_failure_falls_back_to_the_same_pypdf_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.', 'Gamma page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _PageFailingFitz(pymupdf, {1}))

    if file_backed:
        path = tmp_path / 'synthetic.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='page-fallback')
        declared_page_count = parser.declared_page_count_file(path)
    else:
        pages = parser.parse(content, document_id='page-fallback')
        declared_page_count = parser.declared_page_count(content)

    assert declared_page_count == 3
    assert [page.page_number for page in pages] == [1, 2, 3]
    assert 'Beta page' in pages[1].text
    # pypdf cannot inspect the page's visual content, so the state stays unresolved
    # instead of being guessed from extracted text.
    assert pages[1].image_status == 'unresolved'


def test_unrecoverable_page_is_reported_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _PageFailingFitz(pymupdf, {0}))

    import pypdf

    class BrokenPage:
        def extract_text(self) -> str:
            raise RuntimeError('synthetic pypdf page failure')

    class BrokenReader:
        is_encrypted = False
        pages = [BrokenPage()]

    monkeypatch.setattr(pypdf, 'PdfReader', lambda *_args, **_kwargs: BrokenReader())

    pages = parser.parse(content, document_id='broken-page')

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].text == ''
    assert pages[0].ocr_status == 'failed'
    assert pages[0].image_status == 'unresolved'
    assert 'Beta page' in pages[1].text


def test_empty_page_image_never_reaches_an_enricher_for_fallback_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.')
    enricher = _RecordingEnricher()
    parser = PyMuPdfPageParser(enricher=enricher)
    monkeypatch.setattr(parser, '_fitz', _PageFailingFitz(pymupdf, {0}))

    pages = parser.parse(content, document_id='guarded-enricher')

    assert [page.page_number for page in pages] == [1, 2]
    assert 1 not in [page_number for page_number, _, _ in enricher.calls]


def test_whole_document_pypdf_fallback_does_not_call_the_enricher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.')
    enricher = _RecordingEnricher()
    parser = PyMuPdfPageParser(enricher=enricher)

    class FailingFitz:
        def open(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError('forced PyMuPDF failure')

    monkeypatch.setattr(parser, '_fitz', FailingFitz())

    pages = parser.parse(content, document_id='fallback-enricher')

    assert [page.page_number for page in pages] == [1, 2]
    assert enricher.calls == []
    assert all(page.image_status == 'unresolved' for page in pages)


class _TextFailingPage:
    def __init__(self, page: object) -> None:
        self._page = page

    def get_text(self, option: str) -> object:
        raise RuntimeError(f'synthetic text extraction failure: {option}')

    def __getattr__(self, name: str) -> object:
        return getattr(self._page, name)


class _TextFailingDocument:
    def __init__(self, document: object) -> None:
        self._document = document

    def __len__(self) -> int:
        return len(self._document)  # type: ignore[arg-type]

    def load_page(self, index: int) -> _TextFailingPage:
        return _TextFailingPage(self._document.load_page(index))  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        return getattr(self._document, name)

    def close(self) -> None:
        self._document.close()  # type: ignore[attr-defined]


class _TextFailingFitz:
    def __init__(self, real_fitz: object) -> None:
        self._real_fitz = real_fitz

    def open(self, *args: object, **kwargs: object) -> _TextFailingDocument:
        document = self._real_fitz.open(*args, **kwargs)  # type: ignore[attr-defined]
        return _TextFailingDocument(document)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real_fitz, name)


def test_render_page_isolates_text_failure_and_returns_a_real_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = _synthetic_pdf('Rendered page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _TextFailingFitz(pymupdf))

    text, page_png, has_visual_content = parser.render_page(content, 1)

    assert text == ''
    assert page_png.startswith(b'\x89PNG\r\n\x1a\n')
    assert has_visual_content is False


def _small_bordered_table_pdf(rows: list[list[str]]) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    x0, y0, width, height = 72, 72, 80, 24
    for row, cells in enumerate(rows):
        for column, cell in enumerate(cells):
            page.insert_text(
                (x0 + column * width + 4, y0 + row * height + 16),
                cell,
            )
    for row in range(len(rows) + 1):
        page.draw_line((x0, y0 + row * height), (x0 + 2 * width, y0 + row * height))
    for column in range(len(rows[0]) + 1):
        page.draw_line((x0 + column * width, y0), (x0 + column * width, y0 + len(rows) * height))
    content = document.tobytes()
    document.close()
    return content


def test_small_bordered_table_is_recognized() -> None:
    content = _small_bordered_table_pdf([['R0C0', 'R0C1'], ['R1C0', 'R1C1']])

    pages = PyMuPdfPageParser().parse(content, document_id='small-table')

    assert any(item.kind == 'table_row' for item in pages[0].layout_items)


def test_small_bordered_table_does_not_emit_phantom_empty_header_column() -> None:
    content = _small_bordered_table_pdf([['Name', 'Value'], ['alpha', '42']])

    pages = PyMuPdfPageParser().parse(content, document_id='small-table-phantom-header')

    table_rows = [item for item in pages[0].layout_items if item.kind == 'table_row']
    assert [item.text for item in table_rows] == ['alpha | 42']
    assert ': ' not in table_rows[0].text
    assert ' |  | ' not in table_rows[0].text
    blocks = source_blocks_from_pages(pages)
    assert [block.text for block in blocks if block.block_type == 'table_row'] == ['alpha | 42']
    chunks = chunk_pages(
        pages,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version='pymupdf-structure-v3',
    )
    assert any('alpha | 42' in chunk.text for chunk in chunks)
    assert all(': ' not in chunk.text and ' |  | ' not in chunk.text for chunk in chunks)


class _FakeRow:
    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        self.bbox = bbox


class _FakeTable:
    bbox = (0.0, 0.0, 200.0, 200.0)
    header = SimpleNamespace(names=['Header'])
    rows = [_FakeRow((0.0, 0.0, 100.0, 10.0)), _FakeRow((0.0, 10.0, 100.0, 20.0))]

    def extract(self) -> list[list[str]]:
        # Malformed table: fewer extracted rows than source rows.
        return [['only row']]


class _FakeTableFinder:
    def __init__(self, tables: list[_FakeTable] | None = None) -> None:
        self.tables = [_FakeTable()] if tables is None else tables


class _FakeLayoutPage:
    def get_text(self, option: str) -> object:
        if option != 'blocks':
            raise AssertionError(f'unexpected text option: {option}')
        return [
            (0, 0, 100, 10, 'Row one text', 0, 0),
            (0, 10, 100, 20, 'Row two text', 0, 0),
            *[(0, 30 + index, 100, 40 + index, f'Filler {index}', 0, 0) for index in range(10)],
        ]

    def get_drawings(self) -> list[object]:
        return [{}, {}, {}, {}]

    def find_tables(self) -> _FakeTableFinder:
        return _FakeTableFinder()


def test_mismatched_table_rows_are_not_silently_truncated() -> None:
    text_blocks, layout_items = parsers_module._extract_pdf_layout(
        _FakeLayoutPage(), 'fallback text'
    )

    visible_text = [*text_blocks, *(item.text for item in layout_items)]
    assert any('Row one text' in value for value in visible_text)
    assert any('Row two text' in value for value in visible_text)


class _ConfiguredFakeTable(_FakeTable):
    def __init__(self, headers: list[str], extracted_rows: list[list[str]]) -> None:
        self.header = SimpleNamespace(names=headers)
        self._extracted_rows = extracted_rows
        self.rows = [
            _FakeRow((0.0, index * 10.0, 100.0, (index + 1) * 10.0))
            for index in range(len(extracted_rows))
        ]

    def extract(self) -> list[list[str]]:
        return [list(row) for row in self._extracted_rows]


class _ConfiguredTableLayoutPage(_FakeLayoutPage):
    def __init__(self, table: _ConfiguredFakeTable) -> None:
        self._table = table

    def find_tables(self) -> _FakeTableFinder:
        return _FakeTableFinder([self._table])


@pytest.mark.parametrize(
    ('headers', 'extracted_rows', 'expected'),
    [
        (
            ['Name', '', 'Value'],
            [['Name', '', 'Value'], ['alpha', '', '42']],
            ['alpha | 42'],
        ),
        (
            ['Name', ''],
            [['Name', ''], ['alpha', '42']],
            ['alpha | 42'],
        ),
        (
            ['Name', 'Value'],
            [['Name', 'Value'], ['alpha']],
            ['alpha'],
        ),
        (
            ['Name', 'Value'],
            [['Name', 'Value'], ['alpha', '42', 'extra']],
            ['alpha | 42 | extra'],
        ),
        (
            ['', ''],
            [['', ''], ['alpha', 'beta']],
            ['alpha | beta'],
        ),
    ],
)
def test_malformed_table_headers_fall_back_to_plain_text_rows(
    headers: list[str], extracted_rows: list[list[str]], expected: list[str]
) -> None:
    _, layout_items = parsers_module._extract_pdf_layout(
        _ConfiguredTableLayoutPage(_ConfiguredFakeTable(headers, extracted_rows)),
        'fallback text',
    )

    assert [item.text for item in layout_items if item.kind == 'table_row'] == expected


def test_aligned_table_headers_still_label_cells() -> None:
    page = _ConfiguredTableLayoutPage(
        _ConfiguredFakeTable(
            ['Name', 'Value'],
            [['Name', 'Value'], ['alpha', '42']],
        )
    )

    _, layout_items = parsers_module._extract_pdf_layout(page, 'fallback text')

    assert [item.text for item in layout_items if item.kind == 'table_row'] == [
        'Name: alpha | Value: 42'
    ]


class _CountingLock:
    """Minimal RLock stand-in that records how often the parser enters it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.entries = 0

    def __enter__(self) -> _CountingLock:
        self._lock.acquire()
        self.entries += 1
        return self

    def __exit__(self, *_args: object) -> None:
        self._lock.release()


class _PageOrderProbe:
    """Enricher that fails if more than one rendered page image is alive."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.live_images = 0

    def record_render(self, page_number: int) -> None:
        assert self.live_images == 0, f'page {page_number} rendered while an earlier image was live'
        self.live_images += 1
        self.events.append(f'render-{page_number}')

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        del has_embedded_images
        assert page_png, 'the probe requires every page to be rendered'
        assert self.live_images == 1, f'page {page_number} consumed without one live image'
        self.live_images -= 1
        self.events.append(f'consume-{page_number}')
        return PageContent(document_id=document_id, page_number=page_number, text=extracted_text)


def _visual_synthetic_pdf(page_count: int) -> bytes:
    document = pymupdf.open()
    for index in range(page_count):
        page = document.new_page()
        page.insert_text((72, 72), f'Page {index + 1} text.')
        page.draw_line((72, 120), (220, 120))
    content = document.tobytes()
    document.close()
    return content


@pytest.mark.parametrize('file_backed', [False, True])
def test_custom_enricher_consumes_each_page_before_the_next_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _visual_synthetic_pdf(3)
    probe = _PageOrderProbe()
    parser = PyMuPdfPageParser(enricher=probe)
    render = parser._render_page
    renders = 0

    def probing_render(page: object) -> bytes:
        nonlocal renders
        renders += 1
        probe.record_render(renders)
        return render(page)

    monkeypatch.setattr(parser, '_render_page', probing_render)
    counting_lock = _CountingLock()
    monkeypatch.setattr(parsers_module, '_PYMUPDF_LOCK', counting_lock)

    if file_backed:
        path = tmp_path / 'ordered.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='ordered')
    else:
        pages = parser.parse(content, document_id='ordered')

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert probe.events == [
        'render-1',
        'consume-1',
        'render-2',
        'consume-2',
        'render-3',
        'consume-3',
    ]
    # #105 keeps every PyMuPDF operation inside one lock entry per entrypoint.
    assert counting_lock.entries == 1


class _InaccessiblePagesReader:
    """pypdf reader whose lazy page collection cannot be read at all."""

    is_encrypted = False

    @property
    def pages(self) -> object:
        raise RuntimeError('synthetic pypdf page container failure')


@pytest.mark.parametrize('file_backed', [False, True])
def test_mixed_parse_keeps_pymupdf_results_when_pypdf_container_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _PageFailingFitz(pymupdf, {0}))

    import pypdf

    monkeypatch.setattr(pypdf, 'PdfReader', lambda *_args, **_kwargs: _InaccessiblePagesReader())

    if file_backed:
        path = tmp_path / 'synthetic.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='broken-container')
    else:
        pages = parser.parse(content, document_id='broken-container')

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].text == ''
    assert pages[0].ocr_status == 'failed'
    assert pages[0].image_status == 'unresolved'
    assert 'Beta page' in pages[1].text


class _FixedTextPage:
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_text(self) -> str:
        return self._text


class _IndexFailingPages:
    def __init__(self, page_count: int, failing_index: int) -> None:
        self._page_count = page_count
        self._failing_index = failing_index

    def __len__(self) -> int:
        return self._page_count

    def __getitem__(self, index: int) -> object:
        if index == self._failing_index:
            raise RuntimeError(f'synthetic page {index + 1} access failure')
        return _FixedTextPage(f'Page {index + 1} text.')


class _IndexFailingReader:
    is_encrypted = False
    pages = _IndexFailingPages(page_count=3, failing_index=1)


class _FailingFitz:
    def open(self, *_args: object, **_kwargs: object) -> object:
        raise RuntimeError('forced PyMuPDF failure')


@pytest.mark.parametrize('file_backed', [False, True])
def test_whole_document_fallback_keeps_later_pages_when_one_index_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.', 'Gamma page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _FailingFitz())

    import pypdf

    monkeypatch.setattr(pypdf, 'PdfReader', lambda *_args, **_kwargs: _IndexFailingReader())

    if file_backed:
        path = tmp_path / 'synthetic.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='index-failure')
    else:
        pages = parser.parse(content, document_id='index-failure')

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert pages[0].text == 'Page 1 text.'
    assert pages[1].text == ''
    assert pages[1].ocr_status == 'failed'
    assert pages[1].image_status == 'unresolved'
    assert pages[2].text == 'Page 3 text.'


class _MemoryExhaustedPages:
    def __getitem__(self, index: int) -> object:
        raise MemoryError(f'synthetic exhaustion at page {index + 1}')


class _MemoryExhaustedReader:
    is_encrypted = False
    pages = _MemoryExhaustedPages()


@pytest.mark.parametrize('file_backed', [False, True])
@pytest.mark.parametrize('operation', ['open', 'text', 'visual', 'render', 'layout'])
def test_pymupdf_resource_exhaustion_aborts_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool, operation: str
) -> None:
    content = _visual_synthetic_pdf(1)
    parser = PyMuPdfPageParser(enricher=_RecordingEnricher())

    def exhausted(*_args: object, **_kwargs: object) -> None:
        raise MemoryError('synthetic PDF resource exhaustion')

    target, method = {
        'open': (parser._fitz, 'open'),
        'text': (parsers_module, '_extract_page_text'),
        'visual': (parsers_module, '_has_visual_content'),
        'render': (parser, '_render_page'),
        'layout': (parsers_module, '_extract_pdf_layout'),
    }[operation]
    monkeypatch.setattr(target, method, exhausted)

    with pytest.raises(MemoryError, match='synthetic PDF resource exhaustion'):
        if file_backed:
            path = tmp_path / 'synthetic.pdf'
            path.write_bytes(content)
            parser.parse_file(path, document_id='exhausted')
        else:
            parser.parse(content, document_id='exhausted')


@pytest.mark.parametrize('file_backed', [False, True])
def test_resource_exhaustion_is_not_masked_as_a_page_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _synthetic_pdf('Alpha page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _PageFailingFitz(pymupdf, {0}))

    import pypdf

    monkeypatch.setattr(pypdf, 'PdfReader', lambda *_args, **_kwargs: _MemoryExhaustedReader())

    with pytest.raises(MemoryError):
        if file_backed:
            path = tmp_path / 'synthetic.pdf'
            path.write_bytes(content)
            parser.parse_file(path, document_id='exhausted')
        else:
            parser.parse(content, document_id='exhausted')


def _bad_startxref_pdf() -> bytes:
    content = _synthetic_pdf('First page text.', 'Second page text.')
    marker = content.rfind(b'startxref')
    assert marker > 0
    return content[:marker] + b'startxref\n999999\n%%EOF\n'


@pytest.mark.parametrize('file_backed', [False, True])
def test_truncated_pdf_marks_empty_trailing_page_failed(tmp_path: Path, file_backed: bool) -> None:
    content = _synthetic_pdf('First page text.', 'Second page text.')
    truncated = content[: len(content) // 2]
    parser = PyMuPdfPageParser()

    if file_backed:
        path = tmp_path / 'truncated.pdf'
        path.write_bytes(truncated)
        pages = parser.parse_file(path, document_id='truncated')
        declared_page_count = parser.declared_page_count_file(path)
    else:
        pages = parser.parse(truncated, document_id='truncated')
        declared_page_count = parser.declared_page_count(truncated)

    assert [page.page_number for page in pages] == [1, 2]
    assert 'First page text' in pages[0].text
    assert pages[0].ocr_status == 'not_required'
    assert pages[1].text == ''
    assert pages[1].ocr_status == 'failed'

    report = build_document_integrity_report(declared_page_count, pages)
    assert report.empty_text_pages == [2]
    assert report.failed_pages == [2]
    assert report.structure_complete is True


def test_valid_pdf_blank_trailing_page_remains_pending() -> None:
    content = _synthetic_pdf('First page text.', '')
    pages = PyMuPdfPageParser().parse(content, document_id='valid-blank')

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[1].text == ''
    assert pages[1].ocr_status == 'pending'
    report = build_document_integrity_report(2, pages)
    assert report.empty_text_pages == [2]
    assert report.failed_pages == []


def test_valid_image_only_page_keeps_callback_ocr_behavior() -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.draw_line((72, 120), (220, 120))
    content = document.tobytes()
    document.close()
    enricher = CallbackPageEnricher(ocr=lambda _png: ('Recognized scan text.', 0.88))

    pages = PyMuPdfPageParser(enricher=enricher).parse(content, document_id='image-only')

    assert pages[0].text == 'Recognized scan text.'
    assert pages[0].ocr_status == 'completed'
    assert pages[0].ocr_confidence == 0.88
    assert build_document_integrity_report(1, pages).failed_pages == []


@pytest.mark.parametrize('file_backed', [False, True])
def test_pypdf_fallback_marks_empty_page_failed_when_strict_validation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _synthetic_pdf('Alpha page.', 'Beta page.')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _FailingFitz())

    import pypdf

    calls: list[bool] = []

    class _StrictRejectingReader:
        is_encrypted = False
        pages = [_FixedTextPage('Recovered first page.'), _FixedTextPage('')]

    def fake_reader(source: object, *, strict: bool = False, **kwargs: object) -> object:
        del source, kwargs
        calls.append(strict)
        if strict:
            raise RuntimeError('synthetic strict validation failure')
        return _StrictRejectingReader()

    monkeypatch.setattr(pypdf, 'PdfReader', fake_reader)

    if file_backed:
        path = tmp_path / 'synthetic.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='pypdf-damage')
    else:
        pages = parser.parse(content, document_id='pypdf-damage')

    assert calls == [True, False]
    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].text == 'Recovered first page.'
    assert pages[0].ocr_status == 'not_required'
    assert pages[1].text == ''
    assert pages[1].ocr_status == 'failed'


@pytest.mark.parametrize('file_backed', [False, True])
def test_pypdf_fallback_preserves_recoverable_startxref_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_backed: bool
) -> None:
    content = _bad_startxref_pdf()
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _FailingFitz())

    if file_backed:
        path = tmp_path / 'recoverable.pdf'
        path.write_bytes(content)
        pages = parser.parse_file(path, document_id='recoverable')
    else:
        pages = parser.parse(content, document_id='recoverable')

    assert [page.page_number for page in pages] == [1, 2]
    assert 'First page text' in pages[0].text
    assert 'Second page text' in pages[1].text
    assert all(page.ocr_status == 'not_required' for page in pages)


def test_pypdf_fallback_keeps_valid_blank_page_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = _synthetic_pdf('Alpha page.', '')
    parser = PyMuPdfPageParser()
    monkeypatch.setattr(parser, '_fitz', _FailingFitz())

    pages = parser.parse(content, document_id='pypdf-valid-blank')

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].ocr_status == 'not_required'
    assert pages[1].text == ''
    assert pages[1].ocr_status == 'pending'
