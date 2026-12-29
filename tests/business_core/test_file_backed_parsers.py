from __future__ import annotations

import lzma
import threading
import warnings
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pymupdf
import pytest

from business_core import document_formats
from business_core import parsers as parsers_module
from business_core.document_formats import (
    EMPTY_DOCUMENT_ERROR,
    DocumentParseError,
    EmptyDocumentError,
    ParsedTextDocument,
    parse_text_document,
    parse_text_document_file,
)
from business_core.documents import DocumentSourceBlock, SourceLocator
from business_core.parsers import PyMuPdfPageParser


def _synthetic_pdf() -> bytes:
    document = pymupdf.open()
    for page_number in (1, 2):
        page = document.new_page()
        page.insert_text((72, 72), f'Synthetic page {page_number}.')
    content = document.tobytes()
    document.close()
    return content


def _docx_package(
    entries: list[tuple[str, bytes]],
    *,
    compression: int = ZIP_DEFLATED,
) -> bytes:
    buffer = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with ZipFile(buffer, 'w', compression) as archive:
            for name, content in entries:
                archive.writestr(name, content)
    return buffer.getvalue()


def _synthetic_docx() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:r><w:t>Opening synthetic paragraph.</w:t></w:r></w:p>
        <w:p><w:r><w:t>Closing synthetic paragraph.</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    return _docx_package(
        [('[Content_Types].xml', b'<Types/>'), ('word/document.xml', document_xml)]
    )


def _synthetic_docx_with_auxiliary_parts() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body><w:p><w:r><w:t>Body paragraph.</w:t></w:r></w:p></w:body>
    </w:document>"""
    header_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:p><w:r><w:t>Header paragraph.</w:t></w:r></w:p>
    </w:hdr>"""
    footer_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:p><w:r><w:t>Footer paragraph.</w:t></w:r></w:p>
    </w:ftr>"""
    footnotes_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:footnote w:id="1"><w:p><w:r><w:t>Footnote paragraph.</w:t></w:r></w:p></w:footnote>
    </w:footnotes>"""
    return _docx_package(
        [
            ('[Content_Types].xml', b'<Types/>'),
            ('word/document.xml', document_xml),
            ('word/header1.xml', header_xml),
            ('word/footer1.xml', footer_xml),
            ('word/footnotes.xml', footnotes_xml),
        ]
    )


def test_file_backed_pdf_parser_matches_byte_parser_and_provenance(tmp_path: Path) -> None:
    content = _synthetic_pdf()
    path = tmp_path / 'synthetic.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()

    pages = parser.parse_file(path, document_id='synthetic-doc')
    declared_page_count = parser.declared_page_count_file(path)

    assert pages == parser.parse(content, document_id='synthetic-doc')
    assert declared_page_count == parser.declared_page_count(content) == 2
    assert [page.document_id for page in pages] == ['synthetic-doc', 'synthetic-doc']
    assert [page.page_number for page in pages] == [1, 2]
    assert all('Synthetic page' in page.text for page in pages)


def test_file_backed_pdf_parser_rejects_invalid_header(tmp_path: Path) -> None:
    path = tmp_path / 'not-a.pdf'
    path.write_bytes(b'not a pdf')

    with pytest.raises(ValueError, match='PDF header'):
        PyMuPdfPageParser().parse_file(path, document_id='synthetic-doc')
    with pytest.raises(ValueError, match='PDF header'):
        PyMuPdfPageParser().declared_page_count_file(path)


def test_file_backed_pdf_parser_falls_back_to_pypdf_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_pdf()
    path = tmp_path / 'synthetic.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()

    class FailingFitz:
        def open(self, *_args, **_kwargs):
            raise RuntimeError('forced PyMuPDF failure')

    monkeypatch.setattr(parser, '_fitz', FailingFitz())

    pages = parser.parse_file(path, document_id='synthetic-doc')
    declared_page_count = parser.declared_page_count_file(path)

    assert declared_page_count == 2
    assert [page.page_number for page in pages] == [1, 2]
    assert all('Synthetic page' in page.text for page in pages)


def test_file_backed_docx_parser_matches_byte_parser_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_docx()
    path = tmp_path / 'synthetic.docx'
    path.write_bytes(content)
    expected = parse_text_document('synthetic.docx', content, document_id='synthetic-doc')

    def fail_read_bytes(self: Path) -> bytes:
        raise AssertionError('DOCX file parser must not materialize the whole file as bytes')

    monkeypatch.setattr(Path, 'read_bytes', fail_read_bytes)

    parsed = parse_text_document_file('synthetic.docx', path, document_id='synthetic-doc')

    assert parsed == expected
    assert [block.text for block in parsed.source_blocks] == [
        'Opening synthetic paragraph.',
        'Closing synthetic paragraph.',
    ]
    assert parsed.parser_version == 'docx-structure-v2'


def test_file_backed_docx_parser_matches_byte_parser_for_auxiliary_parts_and_header_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_docx_with_auxiliary_parts()
    path = tmp_path / 'synthetic-aux.docx'
    path.write_bytes(content)
    expected = parse_text_document('synthetic-aux.docx', content, document_id='synthetic-doc')

    def fail_read_bytes(self: Path) -> bytes:
        raise AssertionError('DOCX file parser must not materialize the whole file as bytes')

    monkeypatch.setattr(Path, 'read_bytes', fail_read_bytes)
    parsed = parse_text_document_file('synthetic-aux.docx', path, document_id='synthetic-doc')

    assert parsed == expected
    assert [
        (block.text, block.locator.part_path, block.locator.part_role)
        for block in parsed.source_blocks
    ] == [
        ('Body paragraph.', None, None),
        ('Header paragraph.', 'word/header1.xml', 'header'),
        ('Footer paragraph.', 'word/footer1.xml', 'footer'),
        ('Footnote paragraph.', 'word/footnotes.xml', 'footnote'),
    ]
    assert all(
        block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        and block.locator.page_start is None
        and block.locator.page_end is None
        for block in parsed.source_blocks
    )

    header_only_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body><w:sectPr/></w:body>
    </w:document>"""
    header_only = _docx_package(
        [
            ('[Content_Types].xml', b'<Types/>'),
            ('word/document.xml', header_only_xml),
            (
                'word/header1.xml',
                b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                b'<w:p><w:r><w:t>Header only text.</w:t></w:r></w:p></w:hdr>',
            ),
        ]
    )
    header_path = tmp_path / 'header-only.docx'
    header_path.write_bytes(header_only)
    expected_header = parse_text_document(
        'header-only.docx', header_only, document_id='synthetic-doc'
    )
    parsed_header = parse_text_document_file(
        'header-only.docx', header_path, document_id='synthetic-doc'
    )

    assert parsed_header == expected_header
    assert len(parsed_header.source_blocks) == 1
    block = parsed_header.source_blocks[0]
    assert block.text == 'Header only text.'
    assert block.locator.part_path == 'word/header1.xml'
    assert block.locator.part_role == 'header'
    assert block.locator.page_start is None and block.locator.page_end is None


def test_file_backed_docx_rejects_invalid_duplicate_corrupt_and_encrypted_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'synthetic.docx'
    path.write_bytes(b'PKnot-a-valid-zip-package')
    with pytest.raises(DocumentParseError, match='DOCX package is invalid'):
        parse_text_document_file('synthetic.docx', path, document_id='synthetic-doc')

    document_xml = (
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>First copy.</w:t></w:r></w:p></w:body></w:document>'
    )
    path.write_bytes(
        _docx_package([('word/document.xml', document_xml), ('word/document.xml', document_xml)])
    )
    with pytest.raises(DocumentParseError, match='duplicate member names'):
        parse_text_document_file('synthetic.docx', path, document_id='synthetic-doc')

    stored = _docx_package(
        [('[Content_Types].xml', b'<Types/>'), ('word/document.xml', document_xml)],
        compression=ZIP_STORED,
    )
    corrupted = stored.replace(b'First copy.', b'First copy!', 1)
    assert corrupted != stored
    path.write_bytes(corrupted)
    with pytest.raises(DocumentParseError, match='corrupted'):
        parse_text_document_file('synthetic.docx', path, document_id='synthetic-doc')

    path.write_bytes(_synthetic_docx())
    for failure, detail in (
        (
            RuntimeError("File 'word/document.xml' is encrypted, password required for extraction"),
            'encrypted',
        ),
        (
            UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte'),
            'corrupted',
        ),
        (lzma.LZMAError('Corrupt input data'), 'corrupted'),
    ):

        def fail_read(self, name, failure=failure):
            raise failure

        monkeypatch.setattr(ZipFile, 'read', fail_read)
        with pytest.raises(DocumentParseError, match=detail):
            parse_text_document_file('synthetic.docx', path, document_id='synthetic-doc')


def test_file_backed_doc_parser_passes_staged_path_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'synthetic.doc'
    path.write_bytes(bytes.fromhex('D0CF11E0A1B11AE1') + b'synthetic legacy document')
    captured_paths: list[Path] = []

    def fake_run_antiword(executable: str, source_path: Path) -> tuple[bytes, bytes, int]:
        assert executable == '/usr/bin/antiword'
        captured_paths.append(source_path)
        return b'Legacy synthetic paragraph.\n\nSecond paragraph.\n', b'', 0

    monkeypatch.setattr(document_formats.shutil, 'which', lambda _name: '/usr/bin/antiword')
    monkeypatch.setattr(document_formats, '_run_antiword', fake_run_antiword)

    parsed = parse_text_document_file('synthetic.doc', path, document_id='synthetic-doc')

    assert captured_paths == [path]
    assert parsed.source_format == 'doc'
    assert parsed.text_encoding == 'utf-8'
    assert [block.text for block in parsed.source_blocks] == [
        'Legacy synthetic paragraph.',
        'Second paragraph.',
    ]
    assert all(
        block.locator.block_start == block.locator.block_end for block in parsed.source_blocks
    )


def test_file_backed_text_and_custom_adapters_preserve_byte_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text_path = tmp_path / 'synthetic.txt'
    text_path.write_text('First paragraph.\n\nSecond paragraph.\n', encoding='utf-8')
    assert parse_text_document_file(
        'synthetic.txt', text_path, document_id='synthetic-doc'
    ) == parse_text_document('synthetic.txt', text_path.read_bytes(), document_id='synthetic-doc')

    custom_path = tmp_path / 'synthetic.custom'
    custom_path.write_bytes(b'custom staged bytes')
    seen: list[tuple[bytes, str]] = []

    def parse_custom(content: bytes, document_id: str):
        seen.append((content, document_id))
        return ParsedTextDocument(
            source_format='txt',
            content_type='text/plain',
            text_encoding='utf-8',
            parser_version='custom-format-v1',
            source_blocks=(
                DocumentSourceBlock(
                    block_id='custom-doc:txt:0',
                    document_id=document_id,
                    block_type='paragraph',
                    text='Custom paragraph.',
                    sequence=0,
                    locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
                ),
            ),
        )

    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {'.custom': parse_custom})

    parsed = parse_text_document_file('synthetic.custom', custom_path, document_id='custom-doc')

    assert seen == [(b'custom staged bytes', 'custom-doc')]
    assert parsed.source_format == 'txt'


def test_file_backed_empty_and_whitespace_documents_use_shared_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for file_name, payload in (
        ('empty.txt', b''),
        ('spaces.md', b' \t\r\n'),
        ('unicode.html', '\u00a0\u2003\u3000\n'.encode()),
        ('empty-body.html', b'<html><body></body></html>'),
    ):
        path = tmp_path / file_name
        path.write_bytes(payload)
        with pytest.raises(EmptyDocumentError) as exc_info:
            parse_text_document_file(file_name, path, document_id='synthetic-doc')
        assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR

    empty_docx_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:sectPr/></w:body></w:document>'
    )
    empty_docx_path = tmp_path / 'empty.docx'
    empty_docx_path.write_bytes(_docx_package([('word/document.xml', empty_docx_xml)]))
    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document_file('empty.docx', empty_docx_path, document_id='synthetic-doc')
    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR

    doc_path = tmp_path / 'empty.doc'
    doc_path.write_bytes(bytes.fromhex('D0CF11E0A1B11AE1') + b'synthetic legacy document')
    monkeypatch.setattr(document_formats.shutil, 'which', lambda _name: '/usr/bin/antiword')
    monkeypatch.setattr(
        document_formats,
        '_run_antiword',
        lambda _executable, _path: (' \u3000\t\r\n'.encode(), b'', 0),
    )
    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document_file('empty.doc', doc_path, document_id='synthetic-doc')
    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


def test_file_backed_custom_adapter_cannot_return_empty_source_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_path = tmp_path / 'empty.custom'
    custom_path.write_bytes(b'custom staged bytes')

    def parse_custom(content: bytes, document_id: str):
        del content, document_id
        return ParsedTextDocument(
            source_format='custom',
            content_type='application/x-custom',
            parser_version='custom-format-v1',
        )

    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {'.custom': parse_custom})

    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document_file('empty.custom', custom_path, document_id='custom-doc')
    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


def test_file_backed_parser_maps_invalid_custom_adapter_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_path = tmp_path / 'synthetic.custom'
    custom_path.write_bytes(b'custom staged bytes')

    def parse_custom(content: bytes, document_id: str):
        del content, document_id
        return ParsedTextDocument.model_validate(
            {
                'source_format': 'pdf',
                'content_type': 'text/plain',
                'parser_version': 'custom-format-v1',
            }
        )

    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {'.custom': parse_custom})

    with pytest.raises(DocumentParseError, match='invalid format or source locator'):
        parse_text_document_file('synthetic.custom', custom_path, document_id='custom-doc')


def test_file_backed_pypdf_fallbacks_use_bounded_live_file_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_pdf()
    path = tmp_path / 'synthetic.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()

    class FailingFitz:
        def open(self, *_args, **_kwargs):
            raise RuntimeError('forced PyMuPDF failure')

    monkeypatch.setattr(parser, '_fitz', FailingFitz())

    import pypdf

    real_reader = pypdf.PdfReader
    reader_streams: list[object] = []

    class GuardedPdfReader(real_reader):
        def __init__(self, stream=None, *args, **kwargs):
            if isinstance(stream, (str, Path)):
                raise AssertionError('pypdf must receive a live binary file handle, not a path')
            if 'b' not in getattr(stream, 'mode', ''):
                raise AssertionError('pypdf file handle must be opened in binary mode')
            reader_streams.append(stream)
            super().__init__(stream, *args, **kwargs)

    class BoundedReadFile:
        def __init__(self, handle):
            self._handle = handle

        def read(self, size=-1):
            if size is None or size < 0:
                raise AssertionError('pypdf must not issue an unbounded whole-file read')
            return self._handle.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self._handle.close()

        def __getattr__(self, name):
            return getattr(self._handle, name)

    real_path_open = Path.open
    opened_paths: list[Path] = []

    def bounded_path_open(self: Path, *args, **kwargs):
        handle = real_path_open(self, *args, **kwargs)
        if self == path:
            opened_paths.append(self)
            return BoundedReadFile(handle)
        return handle

    monkeypatch.setattr(Path, 'open', bounded_path_open)
    monkeypatch.setattr(pypdf, 'PdfReader', GuardedPdfReader)

    pages = parser.parse_file(path, document_id='synthetic-doc')
    declared_page_count = parser.declared_page_count_file(path)

    assert declared_page_count == 2
    assert [page.page_number for page in pages] == [1, 2]
    assert all('Synthetic page' in page.text for page in pages)
    assert len(reader_streams) == 2
    assert all(isinstance(stream, BoundedReadFile) for stream in reader_streams)
    assert all(stream.closed for stream in reader_streams)
    assert opened_paths.count(path) >= 2


class _TrackingRLock:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition()
        self.total_entries = 0
        self.waiting = threading.Event()

    def __enter__(self) -> _TrackingRLock:
        if not self._lock.acquire(blocking=False):
            with self._condition:
                self.waiting.set()
            self._lock.acquire()
        with self._condition:
            self.total_entries += 1
        return self

    def __exit__(self, *_args: object) -> None:
        self._lock.release()


class _BlockingOpenFitz:
    def __init__(
        self,
        real_fitz: object,
        started: threading.Event,
        release: threading.Event,
        state_lock: threading.Lock,
    ) -> None:
        self._real_fitz = real_fitz
        self._started = started
        self._release = release
        self._state_lock = state_lock
        self.max_active = 0
        self._active = 0

    def open(self, *args, **kwargs):
        with self._state_lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            should_wait = not self._started.is_set()
            if should_wait:
                self._started.set()
        try:
            if should_wait:
                assert self._release.wait(timeout=5)
            return self._real_fitz.open(*args, **kwargs)  # type: ignore[attr-defined]
        finally:
            with self._state_lock:
                self._active -= 1

    def __getattr__(self, name: str):
        return getattr(self._real_fitz, name)


def test_pymupdf_parser_methods_share_process_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_pdf()
    path = tmp_path / 'synthetic.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()
    tracking_lock = _TrackingRLock()
    monkeypatch.setattr(parsers_module, '_PYMUPDF_LOCK', tracking_lock)

    calls = (
        lambda: parser.parse(content, document_id='lock-doc'),
        lambda: parser.parse_file(path, document_id='lock-doc'),
        lambda: parser.declared_page_count(content),
        lambda: parser.declared_page_count_file(path),
        lambda: parser.render_page(content, 1),
    )
    for call in calls:
        before = tracking_lock.total_entries
        call()
        assert tracking_lock.total_entries == before + 1


def test_pymupdf_native_calls_are_serialized_across_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _synthetic_pdf()
    path = tmp_path / 'synthetic.pdf'
    path.write_bytes(content)
    parser = PyMuPdfPageParser()
    tracking_lock = _TrackingRLock()
    monkeypatch.setattr(parsers_module, '_PYMUPDF_LOCK', tracking_lock)
    started = threading.Event()
    release = threading.Event()
    state_lock = threading.Lock()
    proxy = _BlockingOpenFitz(parser._fitz, started, release, state_lock)
    monkeypatch.setattr(parser, '_fitz', proxy)

    results: dict[str, object] = {}
    errors: list[BaseException] = []

    def run_file_parse() -> None:
        try:
            results['file'] = parser.parse_file(path, document_id='lock-doc')
        except BaseException as error:
            errors.append(error)

    def run_render() -> None:
        try:
            results['render'] = parser.render_page(content, 1)
        except BaseException as error:
            errors.append(error)

    first = threading.Thread(target=run_file_parse, daemon=True)
    second = threading.Thread(target=run_render, daemon=True)
    first.start()
    try:
        assert started.wait(timeout=2)
        second.start()
        assert tracking_lock.waiting.wait(timeout=2)
        assert 'render' not in results
        with state_lock:
            assert proxy.max_active == 1
    finally:
        release.set()
    first.join(timeout=2)
    if second.ident is not None:
        second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert errors == []
    assert set(results) == {'file', 'render'}
    with state_lock:
        assert proxy.max_active == 1
