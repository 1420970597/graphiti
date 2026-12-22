"""PDF extraction contracts with optional OCR and visual enrichment hooks."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

from business_core.documents import PageContent, PdfLayoutItem

# PyMuPDF does not support concurrent use from multiple threads in one process.
# Serialize every native document operation, including rendering, through this lock.
_PYMUPDF_LOCK = threading.RLock()


class _PdfTextPage(Protocol):
    """Minimal PyMuPDF page surface needed for selectable text extraction."""

    def get_text(self, option: str) -> object: ...


class _PdfTableRow(Protocol):
    """Minimal PyMuPDF table-row surface needed for row coordinates."""

    @property
    def bbox(self) -> Sequence[float]: ...


class _PdfTable(Protocol):
    """Minimal PyMuPDF table surface needed for table bounds."""

    @property
    def bbox(self) -> Sequence[float]: ...


class PageEnricher(Protocol):
    """Enrich one rendered page without coupling the business layer to an LLM vendor."""

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent: ...


class DefaultPageEnricher:
    """Preserve extraction gaps so callers can see which pages still need OCR."""

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        del page_png
        has_text = bool(extracted_text.strip())
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=extracted_text,
            ocr_status='not_required' if has_text else 'pending',
            image_status='unresolved' if has_embedded_images else 'not_applicable',
        )


class CallbackPageEnricher:
    """Adapter for application-provided OCR and image interpretation functions."""

    def __init__(
        self,
        *,
        ocr: Callable[[bytes], tuple[str, float | None]] | None = None,
        describe_images: Callable[[bytes], str] | None = None,
    ) -> None:
        self._ocr = ocr
        self._describe_images = describe_images

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        text = extracted_text.strip()
        ocr_status = 'not_required'
        confidence = None
        if not text and self._ocr is not None:
            text, confidence = self._ocr(page_png)
            ocr_status = 'completed' if text.strip() else 'failed'
        elif not text:
            ocr_status = 'pending'

        image_description = ''
        image_status = 'not_applicable'
        if has_embedded_images:
            if self._describe_images is None:
                image_status = 'unresolved'
            else:
                image_description = self._describe_images(page_png).strip()
                image_status = 'completed' if image_description else 'unresolved'

        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=text,
            ocr_status=ocr_status,
            ocr_confidence=confidence,
            image_status=image_status,
            image_description=image_description,
        )


class PdfPageParser(Protocol):
    """Interface implemented by PDF parsers used by document ingestion jobs."""

    def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]: ...


class PyMuPdfPageParser:
    """Extract selectable text and render pages for optional OCR/visual processing.

    PyMuPDF is an optional application dependency. Import it only when this adapter is
    instantiated so the Graphiti core package does not acquire PDF-specific dependencies.
    """

    def __init__(self, enricher: PageEnricher | None = None, *, render_scale: float = 1.5) -> None:
        if render_scale <= 0:
            raise ValueError('render_scale must be positive')
        try:
            import pymupdf as fitz
        except ImportError as exc:
            raise RuntimeError('PyMuPDF is required for PyMuPdfPageParser') from exc
        self._fitz = fitz
        self._enricher = enricher or DefaultPageEnricher()
        self._render_scale = render_scale

    def parse(self, pdf_bytes: bytes, *, document_id: str) -> list[PageContent]:
        if not pdf_bytes.startswith(b'%PDF-'):
            raise ValueError('input does not have a PDF header')
        failure: Exception | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            except Exception as error:
                failure = error
            else:
                try:
                    if len(document):
                        return self._extract_document_pages(document, document_id=document_id)
                    failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        assert failure is not None
        return self._parse_with_pypdf(pdf_bytes, document_id=document_id, cause=failure)

    def parse_file(self, pdf_path: str | Path, *, document_id: str) -> list[PageContent]:
        """Parse a PDF from disk without materializing the whole file as Python bytes."""
        path = Path(pdf_path)
        self._validate_pdf_file_header(path)
        failure: Exception | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(str(path), filetype='pdf')
            except Exception as error:
                failure = error
            else:
                try:
                    if len(document):
                        return self._extract_document_pages(document, document_id=document_id)
                    failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        assert failure is not None
        return self._parse_file_with_pypdf(path, document_id=document_id, cause=failure)

    def declared_page_count(self, pdf_bytes: bytes) -> int:
        """Read the PDF container's page count independently of extracted pages."""
        if not pdf_bytes.startswith(b'%PDF-'):
            raise ValueError('input does not have a PDF header')
        failure: Exception | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            except Exception as error:
                failure = error
            else:
                try:
                    if len(document):
                        return len(document)
                    failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        assert failure is not None
        return self._page_count_with_pypdf(pdf_bytes, cause=failure)

    def declared_page_count_file(self, pdf_path: str | Path) -> int:
        """Read the PDF container's page count from disk without whole-file bytes."""
        path = Path(pdf_path)
        self._validate_pdf_file_header(path)
        failure: Exception | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(str(path), filetype='pdf')
            except Exception as error:
                failure = error
            else:
                try:
                    if len(document):
                        return len(document)
                    failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        assert failure is not None
        return self._page_count_with_pypdf_file(path, cause=failure)

    @staticmethod
    def _validate_pdf_file_header(pdf_path: Path) -> None:
        with pdf_path.open('rb') as stream:
            header = stream.read(len(b'%PDF-'))
        if not header.startswith(b'%PDF-'):
            raise ValueError('input does not have a PDF header')

    def _extract_document_pages(self, document: Any, *, document_id: str) -> list[PageContent]:
        pages: list[PageContent] = []
        for page_index in range(len(document)):
            page = document[page_index]
            extracted_text = _extract_page_text(page)
            has_embedded_images = _has_visual_content(page)
            page_png = (
                self._render_page(page)
                if self._needs_render(extracted_text, has_embedded_images)
                else b''
            )
            page_content = self._enricher.enrich(
                document_id=document_id,
                page_number=page_index + 1,
                extracted_text=extracted_text,
                page_png=page_png,
                has_embedded_images=has_embedded_images,
            )
            text_blocks, layout_items = _extract_pdf_layout(page, extracted_text)
            pages.append(
                page_content.model_copy(
                    update={
                        'text_blocks': text_blocks,
                        'layout_items': layout_items,
                    }
                )
            )
        return pages

    def render_page(self, pdf_bytes: bytes, page_number: int) -> tuple[str, bytes, bool]:
        """Return selectable text, rendered page image, and visual-content presence."""
        if not pdf_bytes.startswith(b'%PDF-'):
            raise ValueError('input does not have a PDF header')
        with _PYMUPDF_LOCK:
            document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            try:
                if page_number < 1 or page_number > len(document):
                    raise IndexError(f'page number out of range: {page_number}')
                page = document.load_page(page_number - 1)
                return (
                    _extract_page_text(page),
                    self._render_page(page),
                    _has_visual_content(page),
                )
            finally:
                document.close()

    def _needs_render(self, extracted_text: str, has_embedded_images: bool) -> bool:
        if isinstance(self._enricher, DefaultPageEnricher):
            return False
        return not extracted_text.strip() or has_embedded_images

    def _render_page(self, page: object) -> bytes:
        matrix = self._fitz.Matrix(self._render_scale, self._render_scale)
        return page.get_pixmap(matrix=matrix, alpha=False).tobytes('png')  # type: ignore[union-attr]

    def _parse_pypdf_reader(self, reader: Any, *, document_id: str) -> list[PageContent]:
        pages: list[PageContent] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ''
            except Exception:
                text = ''
            pages.append(
                self._enricher.enrich(
                    document_id=document_id,
                    page_number=page_number,
                    extracted_text=text,
                    page_png=b'',
                    has_embedded_images=not bool(text.strip()),
                ).model_copy(
                    update={
                        'text_blocks': tuple(
                            value.strip()
                            for value in re.split(r'\n\s*\n', text or '')
                            if value.strip()
                        )
                    }
                )
            )
        return pages

    def _parse_with_pypdf(
        self, pdf_bytes: bytes, *, document_id: str, cause: Exception
    ) -> list[PageContent]:
        try:
            from pypdf import PdfReader

            pages = self._parse_pypdf_reader(
                PdfReader(stream=BytesIO(pdf_bytes), strict=False),
                document_id=document_id,
            )
            if pages:
                return pages
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF parsing failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF parser returned zero pages in both PyMuPDF and pypdf') from cause

    def _parse_file_with_pypdf(
        self, pdf_path: Path, *, document_id: str, cause: Exception
    ) -> list[PageContent]:
        try:
            from pypdf import PdfReader

            with pdf_path.open('rb') as stream:
                pages = self._parse_pypdf_reader(
                    PdfReader(stream, strict=False),
                    document_id=document_id,
                )
            if pages:
                return pages
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF parsing failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF parser returned zero pages in both PyMuPDF and pypdf') from cause

    @staticmethod
    def _page_count_with_pypdf(pdf_bytes: bytes, *, cause: Exception) -> int:
        try:
            from pypdf import PdfReader

            count = len(PdfReader(stream=BytesIO(pdf_bytes), strict=False).pages)
            if count:
                return count
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF page count failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF page count is zero in PyMuPDF and pypdf') from cause

    @staticmethod
    def _page_count_with_pypdf_file(pdf_path: Path, *, cause: Exception) -> int:
        try:
            from pypdf import PdfReader

            with pdf_path.open('rb') as stream:
                count = len(PdfReader(stream, strict=False).pages)
            if count:
                return count
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF page count failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF page count is zero in PyMuPDF and pypdf') from cause


def _extract_page_text(page: _PdfTextPage) -> str:
    text = page.get_text('text')
    if not isinstance(text, str):
        raise TypeError('PyMuPDF text extraction did not return a string')
    return text


def _has_visual_content(page: object) -> bool:
    return bool(
        page.get_images(full=True)  # type: ignore[union-attr]
        or page.get_drawings()  # type: ignore[union-attr]
    )


def _extract_pdf_layout(
    page: object, fallback_text: str
) -> tuple[tuple[str, ...], tuple[PdfLayoutItem, ...]]:
    tables: list[tuple[_PdfTable, list[tuple[_PdfTableRow, list[str]]], tuple[str, ...]]] = []
    page_blocks = [
        block
        for block in page.get_text('blocks')  # type: ignore[union-attr]
        if len(block) > 6 and isinstance(block[4], str) and block[4].strip() and block[6] == 0
    ]
    # Table recognition is costly. Most prose pages have neither drawing rules nor enough
    # independent blocks to contain a structured table.
    if len(page_blocks) >= 12 and len(page.get_drawings()) >= 4:  # type: ignore[union-attr]
        try:
            table_finder = page.find_tables()  # type: ignore[union-attr]
            for table in table_finder.tables:
                headers = tuple(_normalize_cell(value) for value in table.header.names)
                raw_rows = [[_normalize_cell(value) for value in row] for row in table.extract()]
                if headers and raw_rows and tuple(raw_rows[0]) == headers:
                    raw_rows = raw_rows[1:]
                    source_rows = table.rows[1:]
                else:
                    source_rows = table.rows
                rows = [
                    (source_row, cells)
                    for source_row, cells in zip(source_rows, raw_rows, strict=False)
                    if any(cells)
                ]
                if rows:
                    tables.append((table, rows, headers))
        except (AttributeError, RuntimeError, ValueError):
            tables = []

    table_bounds = [
        tuple(float(value) for value in table.bbox)
        for table, _, _ in tables
        if table.bbox is not None
    ]
    layout: list[tuple[float, float, PdfLayoutItem]] = []
    text_blocks: list[tuple[float, float, str]] = []
    for block in page_blocks:
        x0, y0, x1, y1 = (float(value) for value in block[:4])
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        if any(
            left <= center_x <= right and top <= center_y <= bottom
            for left, top, right, bottom in table_bounds
        ):
            continue
        text = block[4].strip()
        text_blocks.append((y0, x0, text))
        layout.append((y0, x0, PdfLayoutItem(kind='text', text=text)))

    for table_index, (_, rows, headers) in enumerate(tables):
        for row_index, (source_row, cells) in enumerate(rows):
            if headers and len(headers) == len(cells):
                text = ' | '.join(
                    f'{header}: {value}' for header, value in zip(headers, cells, strict=True)
                )
            else:
                text = ' | '.join(cells)
            row_bbox = source_row.bbox
            layout.append(
                (
                    float(row_bbox[1]),
                    float(row_bbox[0]),
                    PdfLayoutItem(
                        kind='table_row',
                        text=text,
                        table_index=table_index,
                        row_index=row_index,
                    ),
                )
            )

    if not layout:
        fallback_blocks = tuple(
            value.strip() for value in re.split(r'\n\s*\n', fallback_text) if value.strip()
        )
        return fallback_blocks, tuple(
            PdfLayoutItem(kind='text', text=value) for value in fallback_blocks
        )
    ordered_layout = tuple(item for _, _, item in sorted(layout, key=lambda entry: entry[:2]))
    ordered_text = tuple(text for _, _, text in sorted(text_blocks))
    return ordered_text, ordered_layout


def _normalize_cell(value: object) -> str:
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    return re.sub(r'(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])', '', text)
