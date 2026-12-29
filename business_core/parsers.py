"""PDF extraction contracts with optional OCR and visual enrichment hooks."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Protocol

from business_core.documents import PageContent, PdfLayoutItem

# PyMuPDF does not support concurrent use from multiple threads in one process.
# Serialize every native document operation, including rendering, through this lock.
_PYMUPDF_LOCK = threading.RLock()

PDF_ENCRYPTED_ERROR = 'PDF is encrypted and requires a password'
_PDF_HEADER_PREFIX = b'%PDF-'
# ISO 32000 allows the header to appear anywhere in the first 1024 bytes.
PDF_HEADER_SEARCH_BYTES = 1024
# Read enough bytes that a header starting at the last allowed offset is complete.
PDF_HEADER_PROBE_BYTES = PDF_HEADER_SEARCH_BYTES + len(_PDF_HEADER_PREFIX) - 1
# Table recognition is costly, so it stays behind a cheap layout gate. A small
# bordered table can have only a handful of text blocks and a single rule.
_PDF_MIN_TABLE_BLOCKS = 2
_PDF_MIN_TABLE_DRAWINGS = 1
# MuPDF repairs damaged or truncated PDFs in memory. An empty page inside a
# repaired document may therefore be missing content rather than intentionally
# blank, so pypdf strict validation decides whether it can remain OCR-pending.
_PDF_STRUCTURE_DAMAGED_WARNING = 'PDF structure is damaged; page text could not be extracted'


class PdfEncryptionError(ValueError):
    """The PDF requires a password, so no page can be read safely."""


# One bounded render budget is shared by full-page and region renders. The
# pixmap size is estimated from the displayed rectangle and the render scale
# before PyMuPDF allocates anything, so a pathological page cannot consume
# unbounded memory or CPU.
MAX_PAGE_RENDER_PIXELS = 8_000_000
# Region rendering predates the shared budget; keep its public name as an alias.
MAX_PAGE_REGION_PIXELS = MAX_PAGE_RENDER_PIXELS
PAGE_REGION_INVALID_ERROR = (
    'region must be left,top,right,bottom as finite normalized numbers in [0,1] '
    'with left < right and top < bottom'
)
PAGE_REGION_TOO_LARGE_ERROR = 'region is too large to render safely'
PAGE_RENDER_TOO_LARGE_ERROR = 'page is too large to render safely'


class PageRegionError(ValueError):
    """A requested page region is malformed or cannot be rendered safely."""


class PageRegionTooLargeError(PageRegionError):
    """The bounded region render would allocate more than the pixel limit."""


class PageRenderTooLargeError(ValueError):
    """The full-page render would allocate more than the pixel limit."""


def _scaled_pixel_size(width: float, height: float, scale: float) -> tuple[int, int]:
    """Overestimate a pixmap so a pixel limit is enforced before allocation.

    Rounding in MuPDF can add a pixel per axis, so each axis is rounded up and
    incremented. The estimate is never smaller than the pixmap PyMuPDF creates.
    """
    return math.ceil(width * scale) + 1, math.ceil(height * scale) + 1


@dataclass(frozen=True)
class PageRegion:
    """A normalized display rectangle: fractions in [0,1] with a top-left origin."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        values = (self.left, self.top, self.right, self.bottom)
        if (
            not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)
            or not 0 <= self.left < self.right <= 1
            or not 0 <= self.top < self.bottom <= 1
        ):
            raise PageRegionError(PAGE_REGION_INVALID_ERROR)


def parse_page_region(value: str) -> PageRegion:
    """Parse ``left,top,right,bottom`` normalized display coordinates."""
    parts = value.split(',')
    if len(parts) != 4:
        raise PageRegionError(PAGE_REGION_INVALID_ERROR)
    try:
        numbers = tuple(float(part) for part in parts)
    except (TypeError, ValueError):
        raise PageRegionError(PAGE_REGION_INVALID_ERROR) from None
    return PageRegion(left=numbers[0], top=numbers[1], right=numbers[2], bottom=numbers[3])


def has_pdf_header(prefix: bytes) -> bool:
    """Return whether a PDF header starts within the spec-bounded prefix."""

    index = prefix.find(_PDF_HEADER_PREFIX)
    return 0 <= index < PDF_HEADER_SEARCH_BYTES


def _require_pdf_header(content: bytes) -> None:
    if not has_pdf_header(content):
        raise ValueError('input does not have a PDF header')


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


@dataclass
class _PageRecord:
    """Per-page extraction state, including explicit failure and unknown visual state."""

    page_number: int
    text: str = ''
    text_error: Exception | None = None
    visual_content: bool | None = None
    page_png: bytes = b''
    render_error: PageRenderTooLargeError | None = None
    parser_warning: str | None = None
    text_blocks: tuple[str, ...] = ()
    layout_items: tuple[PdfLayoutItem, ...] = ()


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
        _require_pdf_header(pdf_bytes)
        failure: Exception | None = None
        pages: list[PageContent] | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            except MemoryError:
                raise
            except Exception as error:
                failure = error
            else:
                try:
                    self._reject_encrypted(document)
                    if len(document):
                        pages = self._extract_pages(
                            document,
                            document_id=document_id,
                            pypdf_reader_source=lambda: _pypdf_reader_from_bytes(pdf_bytes),
                            repaired=bool(getattr(document, 'is_repaired', False)),
                        )
                    else:
                        failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        if pages is not None:
            return pages
        assert failure is not None
        return self._parse_with_pypdf(pdf_bytes, document_id=document_id, cause=failure)

    def parse_file(self, pdf_path: str | Path, *, document_id: str) -> list[PageContent]:
        """Parse a PDF from disk without materializing the whole file as Python bytes."""
        path = Path(pdf_path)
        self._validate_pdf_file_header(path)
        failure: Exception | None = None
        pages: list[PageContent] | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(str(path), filetype='pdf')
            except MemoryError:
                raise
            except Exception as error:
                failure = error
            else:
                try:
                    self._reject_encrypted(document)
                    if len(document):
                        pages = self._extract_pages(
                            document,
                            document_id=document_id,
                            pypdf_reader_source=lambda: _pypdf_reader_from_path(path),
                            repaired=bool(getattr(document, 'is_repaired', False)),
                        )
                    else:
                        failure = RuntimeError('PyMuPDF opened the PDF but reported zero pages')
                finally:
                    document.close()
        if pages is not None:
            return pages
        assert failure is not None
        return self._parse_file_with_pypdf(path, document_id=document_id, cause=failure)

    def declared_page_count(self, pdf_bytes: bytes) -> int:
        """Read the PDF container's page count independently of extracted pages."""
        _require_pdf_header(pdf_bytes)
        failure: Exception | None = None
        with _PYMUPDF_LOCK:
            try:
                document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            except MemoryError:
                raise
            except Exception as error:
                failure = error
            else:
                try:
                    self._reject_encrypted(document)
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
            except MemoryError:
                raise
            except Exception as error:
                failure = error
            else:
                try:
                    self._reject_encrypted(document)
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
            header = stream.read(PDF_HEADER_PROBE_BYTES)
        _require_pdf_header(header)

    @staticmethod
    def _reject_encrypted(document: Any) -> None:
        if getattr(document, 'needs_pass', False):
            raise PdfEncryptionError(PDF_ENCRYPTED_ERROR)

    def _extract_pages(
        self,
        document: Any,
        *,
        document_id: str,
        pypdf_reader_source: Callable[[], AbstractContextManager[tuple[Any, bool]]],
        repaired: bool = False,
    ) -> list[PageContent]:
        """Read and consume pages strictly in document order.

        A custom enricher can request a rendered image for every page. Building
        each page's content before reading the next page keeps at most one
        rendered image alive instead of retaining the whole document's renders.
        """
        pages: list[PageContent] = []
        with ExitStack() as stack:
            fallback_pages: Any = None
            fallback_damaged = False
            fallback_unavailable = False
            for page_index in range(len(document)):
                record = self._extract_page_record(document, page_index)
                if repaired and not record.text.strip():
                    record.parser_warning = _PDF_STRUCTURE_DAMAGED_WARNING
                if (
                    record.text_error is not None or record.parser_warning is not None
                ) and not fallback_unavailable:
                    if fallback_pages is None:
                        try:
                            # Resolve the lazy page collection once at this boundary:
                            # an unreadable container disables the fallback instead of
                            # being retried as if every page had failed on its own.
                            fallback_reader, fallback_damaged = stack.enter_context(
                                pypdf_reader_source()
                            )
                            fallback_pages = fallback_reader.pages
                        except MemoryError:
                            raise
                        except Exception:
                            fallback_unavailable = True
                    if fallback_pages is not None:
                        self._apply_pypdf_record(
                            fallback_pages,
                            record,
                            fallback_structurally_damaged=fallback_damaged,
                        )
                pages.append(self._page_content_from_record(record, document_id=document_id))
                record.page_png = b''
        return pages

    def _extract_page_record(self, document: Any, page_index: int) -> _PageRecord:
        """Read one page independently so its failure cannot truncate the rest."""
        record = _PageRecord(page_number=page_index + 1)
        try:
            page = document[page_index]
        except MemoryError:
            raise
        except Exception as error:
            record.text_error = error
            return record
        try:
            record.text = _extract_page_text(page)
        except MemoryError:
            raise
        except Exception as error:
            record.text_error = error
        try:
            record.visual_content = _has_visual_content(page)
        except MemoryError:
            raise
        except Exception:
            record.visual_content = None
        if self._needs_render(record.text, record.visual_content):
            try:
                record.page_png = self._render_page(page)
            except MemoryError:
                raise
            except PageRenderTooLargeError as error:
                # Keep the page in the document but record that its image was
                # refused, so its OCR/image state below cannot look successful.
                record.render_error = error
                record.page_png = b''
            except Exception:
                record.page_png = b''
        try:
            record.text_blocks, record.layout_items = _extract_pdf_layout(page, record.text)
        except MemoryError:
            raise
        except Exception:
            record.text_blocks, record.layout_items = _text_only_layout(record.text)
        return record

    @staticmethod
    def _apply_pypdf_record(
        reader_pages: Any,
        record: _PageRecord,
        *,
        fallback_structurally_damaged: bool = False,
    ) -> None:
        try:
            page = reader_pages[record.page_number - 1]
            text = page.extract_text() or ''
        except MemoryError:
            raise
        except Exception:
            # Keep the recorded failure: the page stays present in order and is
            # reported as unparsed instead of being dropped from the document.
            if fallback_structurally_damaged and record.parser_warning is None:
                record.parser_warning = _PDF_STRUCTURE_DAMAGED_WARNING
            return
        record.text = text
        record.text_error = None
        if text.strip() or not fallback_structurally_damaged:
            # A non-empty result recovered the page; a clean strict pypdf read
            # also proves an empty page is intentionally blank rather than damage.
            record.parser_warning = None
        else:
            record.parser_warning = _PDF_STRUCTURE_DAMAGED_WARNING
        # pypdf cannot inspect embedded images or vector drawings reliably, so
        # the visual state remains explicitly unknown rather than text-derived;
        # a clean strict read of an already-inspected blank page can keep it.
        preserve_blank_visual_state = (
            not text.strip()
            and not fallback_structurally_damaged
            and record.visual_content is not None
        )
        if not preserve_blank_visual_state:
            record.visual_content = None
        record.page_png = b''
        record.text_blocks, record.layout_items = _text_only_layout(text)

    def _page_content_from_record(self, record: _PageRecord, *, document_id: str) -> PageContent:
        visual_content = record.visual_content
        has_text = bool(record.text.strip())
        # Never hand an empty page image to an enricher that could treat it as a
        # real page: it may only run without an image when there is text and no
        # visual content to describe.
        can_enrich = bool(record.page_png) or (has_text and visual_content is False)
        structurally_damaged = record.parser_warning is not None
        if can_enrich:
            page_content = self._enricher.enrich(
                document_id=document_id,
                page_number=record.page_number,
                extracted_text=record.text,
                page_png=record.page_png,
                has_embedded_images=(bool(visual_content) if visual_content is not None else True),
            )
            if structurally_damaged and not page_content.text.strip():
                page_content = page_content.model_copy(update={'ocr_status': 'failed'})
        else:
            render_failed = record.render_error is not None
            page_content = PageContent(
                document_id=document_id,
                page_number=record.page_number,
                text=record.text,
                ocr_status=(
                    'not_required'
                    if has_text
                    else 'failed'
                    if record.text_error is not None or render_failed or structurally_damaged
                    else 'pending'
                ),
                image_status=(
                    'not_applicable'
                    if visual_content is False
                    else 'failed'
                    if render_failed
                    else 'unresolved'
                ),
            )
        return page_content.model_copy(
            update={
                'text_blocks': record.text_blocks,
                'layout_items': record.layout_items,
            }
        )

    def render_page(self, pdf_bytes: bytes, page_number: int) -> tuple[str, bytes, bool]:
        """Return selectable text, rendered page image, and visual-content presence."""
        _require_pdf_header(pdf_bytes)
        with _PYMUPDF_LOCK:
            document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            try:
                self._reject_encrypted(document)
                if page_number < 1 or page_number > len(document):
                    raise IndexError(f'page number out of range: {page_number}')
                page = document.load_page(page_number - 1)
                try:
                    text = _extract_page_text(page)
                except MemoryError:
                    raise
                except Exception:
                    text = ''
                try:
                    has_visual_content = _has_visual_content(page)
                except MemoryError:
                    raise
                except Exception:
                    # The image is still rendered below; keep the visual state
                    # conservative so the caller inspects the actual page image.
                    has_visual_content = True
                return text, self._render_page(page), has_visual_content
            finally:
                document.close()

    def render_page_region(self, pdf_bytes: bytes, page_number: int, region: PageRegion) -> bytes:
        """Render only one normalized region of a page as PNG.

        The rectangle is applied as a MuPDF clip during the single render, so
        the whole-page pixmap is never allocated and then cropped. Coordinates
        are fractions of the displayed page rectangle (rotation included),
        with the origin at the top-left corner.
        """
        _require_pdf_header(pdf_bytes)
        with _PYMUPDF_LOCK:
            document = self._fitz.open(stream=pdf_bytes, filetype='pdf')
            try:
                self._reject_encrypted(document)
                if page_number < 1 or page_number > len(document):
                    raise IndexError(f'page number out of range: {page_number}')
                page = document.load_page(page_number - 1)
                display = page.rect
                clip = self._fitz.Rect(
                    display.x0 + region.left * display.width,
                    display.y0 + region.top * display.height,
                    display.x0 + region.right * display.width,
                    display.y0 + region.bottom * display.height,
                )
                if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                    raise PageRegionError(PAGE_REGION_INVALID_ERROR)
                pixel_width, pixel_height = _scaled_pixel_size(
                    clip.width, clip.height, self._render_scale
                )
                if pixel_width * pixel_height > MAX_PAGE_RENDER_PIXELS:
                    raise PageRegionTooLargeError(PAGE_REGION_TOO_LARGE_ERROR)
                matrix = self._fitz.Matrix(self._render_scale, self._render_scale)
                return page.get_pixmap(matrix=matrix, clip=clip, alpha=False).tobytes('png')
            finally:
                document.close()

    def _needs_render(self, extracted_text: str, has_embedded_images: bool | None) -> bool:
        if isinstance(self._enricher, DefaultPageEnricher):
            return False
        if not extracted_text.strip():
            return True
        return has_embedded_images is not False

    def _render_page(self, page: object) -> bytes:
        display = page.rect  # type: ignore[union-attr]
        pixel_width, pixel_height = _scaled_pixel_size(
            display.width, display.height, self._render_scale
        )
        if pixel_width * pixel_height > MAX_PAGE_RENDER_PIXELS:
            raise PageRenderTooLargeError(PAGE_RENDER_TOO_LARGE_ERROR)
        matrix = self._fitz.Matrix(self._render_scale, self._render_scale)
        return page.get_pixmap(matrix=matrix, alpha=False).tobytes('png')  # type: ignore[union-attr]

    def _parse_pypdf_reader(
        self,
        reader: Any,
        *,
        document_id: str,
        structurally_damaged: bool = False,
    ) -> list[PageContent]:
        # reader.pages is lazy: resolve the collection and its declared length once.
        # A container that cannot be read is a document-level failure, not one
        # failed page per entry, so it stays outside the per-page boundary.
        reader_pages = reader.pages
        page_count = len(reader_pages)
        return [
            self._pypdf_page_content(
                reader_pages,
                page_index,
                document_id=document_id,
                structurally_damaged=structurally_damaged,
            )
            for page_index in range(page_count)
        ]

    def _pypdf_page_content(
        self,
        reader_pages: Any,
        page_index: int,
        *,
        document_id: str,
        structurally_damaged: bool = False,
    ) -> PageContent:
        """Turn one lazy pypdf page into content without letting it abort the rest."""
        page_number = page_index + 1
        text = ''
        failed = False
        try:
            page = reader_pages[page_index]
            text = page.extract_text() or ''
        except MemoryError:
            raise
        except Exception:
            failed = True
        text_blocks, layout_items = _text_only_layout(text)
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=text,
            ocr_status=_pypdf_page_status(
                text,
                failed=failed,
                structurally_damaged=structurally_damaged,
            ),
            # pypdf gives no reliable visual signal; keep the state unknown
            # instead of inferring embedded images from extracted text.
            image_status='unresolved',
            text_blocks=text_blocks,
            layout_items=layout_items,
        )

    def _parse_with_pypdf(
        self, pdf_bytes: bytes, *, document_id: str, cause: Exception
    ) -> list[PageContent]:
        try:
            reader, structurally_damaged = _open_pypdf_reader(BytesIO(pdf_bytes))
            pages = self._parse_pypdf_reader(
                reader,
                document_id=document_id,
                structurally_damaged=structurally_damaged,
            )
            if pages:
                return pages
        except (PdfEncryptionError, MemoryError):
            raise
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF parsing failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF parser returned zero pages in both PyMuPDF and pypdf') from cause

    def _parse_file_with_pypdf(
        self, pdf_path: Path, *, document_id: str, cause: Exception
    ) -> list[PageContent]:
        try:
            with pdf_path.open('rb') as stream:
                reader, structurally_damaged = _open_pypdf_reader(stream)
                pages = self._parse_pypdf_reader(
                    reader,
                    document_id=document_id,
                    structurally_damaged=structurally_damaged,
                )
            if pages:
                return pages
        except (PdfEncryptionError, MemoryError):
            raise
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF parsing failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF parser returned zero pages in both PyMuPDF and pypdf') from cause

    @staticmethod
    def _page_count_with_pypdf(pdf_bytes: bytes, *, cause: Exception) -> int:
        try:
            reader, _ = _open_pypdf_reader(BytesIO(pdf_bytes))
            count = len(reader.pages)
            if count:
                return count
        except (PdfEncryptionError, MemoryError):
            raise
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF page count failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF page count is zero in PyMuPDF and pypdf') from cause

    @staticmethod
    def _page_count_with_pypdf_file(pdf_path: Path, *, cause: Exception) -> int:
        try:
            with pdf_path.open('rb') as stream:
                reader, _ = _open_pypdf_reader(stream)
                count = len(reader.pages)
            if count:
                return count
        except (PdfEncryptionError, MemoryError):
            raise
        except Exception as fallback_error:
            raise RuntimeError(
                f'PDF page count failed in PyMuPDF and pypdf fallback: {fallback_error}'
            ) from cause
        raise RuntimeError('PDF page count is zero in PyMuPDF and pypdf') from cause


def _open_pypdf_reader(source: Any) -> tuple[Any, bool]:
    from pypdf import PdfReader

    # Prefer strict validation so structural damage is not hidden as ordinary
    # blank pages, while retaining lenient recovery for valid PDFs that only
    # trigger non-fatal parser warnings (for example a recoverable startxref).
    strict_reader: Any = None
    try:
        strict_reader = PdfReader(source, strict=True)
        if getattr(strict_reader, 'is_encrypted', False):
            raise PdfEncryptionError(PDF_ENCRYPTED_ERROR)
        # Resolve the lazy page collection while still in strict mode.
        for _page in strict_reader.pages:
            pass
        # Structural validation is complete; keep lenient extraction behaviour
        # for individual page content streams on this recoverable document.
        strict_reader.strict = False
        return strict_reader, False
    except MemoryError:
        raise
    except Exception as error:
        if strict_reader is not None:
            with suppress(Exception):
                strict_reader.close()
        if isinstance(error, PdfEncryptionError) or _is_encryption_error(error):
            raise PdfEncryptionError(PDF_ENCRYPTED_ERROR) from None
        _rewind_pypdf_source(source)
    try:
        reader = PdfReader(source, strict=False)
    except MemoryError:
        raise
    except Exception as error:
        if _is_encryption_error(error):
            raise PdfEncryptionError(PDF_ENCRYPTED_ERROR) from None
        raise
    if getattr(reader, 'is_encrypted', False):
        raise PdfEncryptionError(PDF_ENCRYPTED_ERROR)
    return reader, True


def _rewind_pypdf_source(source: Any) -> None:
    with suppress(AttributeError, OSError):
        source.seek(0)


@contextmanager
def _pypdf_reader_from_bytes(pdf_bytes: bytes) -> Iterator[tuple[Any, bool]]:
    yield _open_pypdf_reader(BytesIO(pdf_bytes))


@contextmanager
def _pypdf_reader_from_path(path: Path) -> Iterator[tuple[Any, bool]]:
    # Keep #105's bounded live-file contract: pypdf reads through the open
    # binary handle instead of materializing the whole PDF as bytes.
    with path.open('rb') as stream:
        yield _open_pypdf_reader(stream)


def _is_encryption_error(error: Exception) -> bool:
    detail = str(error).lower()
    return 'encrypt' in detail or 'password' in detail or 'cryptography' in detail


def _pypdf_page_status(
    text: str, *, failed: bool, structurally_damaged: bool = False
) -> Literal['not_required', 'failed', 'pending']:
    if failed or (structurally_damaged and not text.strip()):
        return 'failed'
    return 'not_required' if text.strip() else 'pending'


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


@dataclass(frozen=True)
class _PdfAnnotationEntry:
    """One positioned text annotation read from a page's annotation tree."""

    x0: float
    y0: float
    x1: float
    y1: float
    type_name: str
    text: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def _normalize_layout_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _bounds_overlap(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> bool:
    left_x0, left_y0, left_x1, left_y1 = left
    right_x0, right_y0, right_x1, right_y1 = right
    return left_x0 < right_x1 and right_x0 < left_x1 and left_y0 < right_y1 and right_y0 < left_y1


def _freetext_annotation_is_page_text(
    annotation: _PdfAnnotationEntry,
    page_text_entries: Sequence[tuple[float, float, float, float, str]],
) -> bool:
    """Whether extracted page text already represents a painted FreeText note.

    FreeText annotations are drawn into the page content stream, so their text
    can appear twice. The match requires both the same normalized content and an
    overlapping rectangle; other annotation types are never painted and equal
    text elsewhere on the page is unrelated content.
    """

    if annotation.type_name != 'FreeText':
        return False
    normalized = _normalize_layout_text(annotation.text)
    if not normalized:
        return False
    return any(
        existing_text == normalized and _bounds_overlap(annotation.bounds, (x0, y0, x1, y1))
        for x0, y0, x1, y1, existing_text in page_text_entries
    )


def _pdf_annotation_texts(page: object) -> tuple[_PdfAnnotationEntry, ...]:
    """Return text annotations as positioned page entries.

    Sticky notes, free text and review comments live outside the page content
    stream, so plain text extraction never sees them. Each annotation stays a
    separate entry at its page position instead of being merged into page text.
    Only the Popup wrapper of a note is skipped; distinct annotations are never
    deduplicated by text and rounded position.
    """

    annots = getattr(page, 'annots', None)
    if annots is None:
        return ()
    entries: list[_PdfAnnotationEntry] = []
    try:
        for annotation in annots():
            try:
                annotation_type = getattr(annotation, 'type', None)
                type_name = str(annotation_type[1]) if annotation_type else ''
                # A popup only displays another annotation's note; keeping both
                # would duplicate the same text.
                if type_name == 'Popup':
                    continue
                info = getattr(annotation, 'info', None) or {}
                text = str(info.get('content') or '').strip()
                if not text:
                    continue
                rect = annotation.rect
                x0, y0 = float(rect.x0), float(rect.y0)
                x1, y1 = float(rect.x1), float(rect.y1)
            except MemoryError:
                raise
            except Exception:
                continue
            entries.append(
                _PdfAnnotationEntry(x0=x0, y0=y0, x1=x1, y1=y1, type_name=type_name, text=text)
            )
    except MemoryError:
        raise
    except Exception:
        # A broken annotation collection must not discard the page's text.
        pass
    return tuple(entries)


def _extract_pdf_layout(
    page: object, fallback_text: str
) -> tuple[tuple[str, ...], tuple[PdfLayoutItem, ...]]:
    tables: list[tuple[_PdfTable, list[tuple[_PdfTableRow, list[str]]], tuple[str, ...]]] = []
    page_blocks = [
        block
        for block in page.get_text('blocks')  # type: ignore[union-attr]
        if len(block) > 6 and isinstance(block[4], str) and block[4].strip() and block[6] == 0
    ]
    # Table recognition is costly, so it stays behind a cheap layout gate. A small
    # bordered table may have only a couple of text blocks and one drawing rule.
    if (
        len(page_blocks) >= _PDF_MIN_TABLE_BLOCKS
        and len(page.get_drawings()) >= _PDF_MIN_TABLE_DRAWINGS  # type: ignore[union-attr]
    ):
        try:
            table_finder = page.find_tables()  # type: ignore[union-attr]
            for table in table_finder.tables:
                paired_rows = _pair_table_rows(table)
                if paired_rows is None:
                    # A malformed table whose extracted rows do not line up with its
                    # source rows is kept as plain text instead of silently dropping
                    # either side of the mismatch.
                    continue
                headers, rows = paired_rows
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
    # Every extracted page text entry keeps its bounds so annotation deduplication
    # can compare both content and position.
    page_text_entries: list[tuple[float, float, float, float, str]] = []
    for block in page_blocks:
        x0, y0, x1, y1 = (float(value) for value in block[:4])
        text = block[4].strip()
        page_text_entries.append((x0, y0, x1, y1, _normalize_layout_text(text)))
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        if any(
            left <= center_x <= right and top <= center_y <= bottom
            for left, top, right, bottom in table_bounds
        ):
            continue
        text_blocks.append((y0, x0, text))
        layout.append((y0, x0, PdfLayoutItem(kind='text', text=text)))

    for table_index, (_, rows, headers) in enumerate(tables):
        for row_index, (source_row, cells) in enumerate(rows):
            if headers and len(headers) == len(cells):
                text = ' | '.join(
                    f'{header}: {value}' for header, value in zip(headers, cells, strict=True)
                )
            else:
                # A table whose header and cell structure does not align stays as
                # faithful plain-text cells without inventing empty column labels.
                text = ' | '.join(cell for cell in cells if cell)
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

    # Annotations are part of the page's readable content but not of its text
    # stream, so they join the layout as independent text items. Only a FreeText
    # annotation is painted into the page content as well, so only it can be a
    # duplicate of extracted text; sticky notes and equal text at another
    # position stay as separate annotations.
    for annotation in _pdf_annotation_texts(page):
        if _freetext_annotation_is_page_text(annotation, page_text_entries):
            continue
        text_blocks.append((annotation.y0, annotation.x0, annotation.text))
        layout.append(
            (annotation.y0, annotation.x0, PdfLayoutItem(kind='text', text=annotation.text))
        )

    if not layout:
        return _text_only_layout(fallback_text)
    ordered_layout = tuple(item for _, _, item in sorted(layout, key=lambda entry: entry[:2]))
    ordered_text = tuple(text for _, _, text in sorted(text_blocks))
    return ordered_text, ordered_layout


def _pair_table_rows(
    table: _PdfTable,
) -> tuple[tuple[str, ...], list[tuple[_PdfTableRow, list[str]]]] | None:
    """Pair extracted cells with source rows without truncating either side.

    Header names are filtered to non-empty labels, and labels are used only when
    the header and every kept row have the same column count. Empty headers or
    ragged rows fall back to plain-text cells so phantom columns cannot pollute
    chunks or evidence.
    """

    raw_headers = tuple(_normalize_cell(value) for value in table.header.names)  # type: ignore[attr-defined]
    headers = tuple(header for header in raw_headers if header)
    raw_rows = [[_normalize_cell(value) for value in row] for row in table.extract()]  # type: ignore[attr-defined]
    source_rows = list(table.rows)  # type: ignore[attr-defined]
    if len(raw_rows) != len(source_rows):
        return None
    if raw_headers and raw_rows and tuple(raw_rows[0]) == raw_headers:
        raw_rows = raw_rows[1:]
        source_rows = source_rows[1:]
    rows = [
        (source_row, cells)
        for source_row, cells in zip(source_rows, raw_rows, strict=True)
        if any(cells)
    ]
    if headers and (
        len(headers) != len(raw_headers) or any(len(cells) != len(raw_headers) for _, cells in rows)
    ):
        headers = ()
    return headers, rows


def _text_only_layout(text: str) -> tuple[tuple[str, ...], tuple[PdfLayoutItem, ...]]:
    fallback_blocks = tuple(value.strip() for value in re.split(r'\n\s*\n', text) if value.strip())
    return fallback_blocks, tuple(
        PdfLayoutItem(kind='text', text=value) for value in fallback_blocks
    )


def _normalize_cell(value: object) -> str:
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    return re.sub(r'(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])', '', text)
