from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from business_core import parsers as parsers_module
from business_core.documents import PageContent
from business_core.parsers import PdfEncryptionError, PyMuPdfPageParser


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


def test_small_bordered_table_is_recognized() -> None:
    document = pymupdf.open()
    page = document.new_page()
    x0, y0, width, height = 72, 72, 80, 24
    for row in range(2):
        for column in range(2):
            page.insert_text(
                (x0 + column * width + 4, y0 + row * height + 16),
                f'R{row}C{column}',
            )
    for row in range(3):
        page.draw_line((x0, y0 + row * height), (x0 + 2 * width, y0 + row * height))
    for column in range(3):
        page.draw_line((x0 + column * width, y0), (x0 + column * width, y0 + 2 * height))
    content = document.tobytes()
    document.close()

    pages = PyMuPdfPageParser().parse(content, document_id='small-table')

    assert any(item.kind == 'table_row' for item in pages[0].layout_items)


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
    tables = [_FakeTable()]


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
