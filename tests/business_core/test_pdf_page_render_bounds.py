from __future__ import annotations

from types import SimpleNamespace

import pymupdf
import pytest

from business_core.documents import PageContent
from business_core.parsers import (
    PAGE_RENDER_TOO_LARGE_ERROR,
    PageRenderTooLargeError,
    PyMuPdfPageParser,
)


class _UnrenderablePage:
    """A displayed page large enough to exceed the budget, with no allocator."""

    rect = SimpleNamespace(width=10_000, height=10_000)

    def get_pixmap(self, **_kwargs: object) -> object:
        raise AssertionError('an oversized page must be rejected before pixmap allocation')


class _RecordingEnricher:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def enrich(self, **kwargs: object) -> PageContent:
        self.calls.append(kwargs)
        return PageContent(
            document_id=str(kwargs['document_id']),
            page_number=int(kwargs['page_number']),  # type: ignore[arg-type]
            text=str(kwargs['extracted_text']),
        )


def _huge_page_pdf(*, text: str = '', visual: bool = False) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=4000, height=4000)
    if text:
        page.insert_text((72, 72), text)
    if visual:
        page.draw_line((72, 120), (220, 120))
    content = document.tobytes()
    document.close()
    return content


def _small_page_pdf() -> bytes:
    document = pymupdf.open()
    document.new_page(width=200, height=100)
    content = document.tobytes()
    document.close()
    return content


def test_full_page_render_rejects_oversized_page_before_allocating() -> None:
    with pytest.raises(PageRenderTooLargeError) as error:
        PyMuPdfPageParser()._render_page(_UnrenderablePage())

    assert str(error.value) == PAGE_RENDER_TOO_LARGE_ERROR


def test_full_page_render_of_a_real_oversized_page_is_refused() -> None:
    with pytest.raises(PageRenderTooLargeError) as error:
        PyMuPdfPageParser().render_page(_huge_page_pdf(), 1)

    assert str(error.value) == PAGE_RENDER_TOO_LARGE_ERROR


def test_render_scale_counts_toward_the_pixel_budget() -> None:
    # The page itself is small, but the requested scale alone would allocate far
    # more than the shared budget.
    with pytest.raises(PageRenderTooLargeError):
        PyMuPdfPageParser(render_scale=100.0).render_page(_small_page_pdf(), 1)

    pixmap = pymupdf.Pixmap(PyMuPdfPageParser().render_page(_small_page_pdf(), 1)[1])
    assert (pixmap.width, pixmap.height) == (300, 150)


@pytest.mark.parametrize(
    ('text', 'visual', 'expected_ocr', 'expected_image'),
    [
        ('', True, 'failed', 'failed'),
        ('', False, 'failed', 'not_applicable'),
        ('Readable text.', True, 'not_required', 'failed'),
    ],
)
def test_parse_marks_an_oversized_render_failed_without_enriching(
    text: str, visual: bool, expected_ocr: str, expected_image: str
) -> None:
    enricher = _RecordingEnricher()

    pages = PyMuPdfPageParser(enricher=enricher).parse(
        _huge_page_pdf(text=text, visual=visual), document_id='huge-page'
    )

    assert len(pages) == 1
    assert pages[0].page_number == 1
    if text:
        assert text in pages[0].text
    assert pages[0].ocr_status == expected_ocr
    assert pages[0].image_status == expected_image
    # No empty image may be handed to an enricher that would treat it as real.
    assert enricher.calls == []
