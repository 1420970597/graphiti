from __future__ import annotations

import pymupdf
import pytest

from business_core.parsers import (
    MAX_PAGE_REGION_PIXELS,
    PAGE_REGION_INVALID_ERROR,
    PAGE_REGION_TOO_LARGE_ERROR,
    PageRegion,
    PageRegionError,
    PageRegionTooLargeError,
    PdfEncryptionError,
    PyMuPdfPageParser,
    parse_page_region,
)

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
WHITE = (255, 255, 255)


def _fill(color: tuple[int, int, int]) -> tuple[float, float, float]:
    return (color[0] / 255, color[1] / 255, color[2] / 255)


def _quadrant_pdf(*, rotation: int = 0) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=200, height=100)
    page.draw_rect(pymupdf.Rect(0, 0, 100, 50), fill=_fill(RED), color=None)
    page.draw_rect(pymupdf.Rect(100, 0, 200, 50), fill=_fill(GREEN), color=None)
    page.draw_rect(pymupdf.Rect(0, 50, 100, 100), fill=_fill(BLUE), color=None)
    page.draw_rect(pymupdf.Rect(100, 50, 200, 100), fill=_fill(YELLOW), color=None)
    if rotation:
        page.set_rotation(rotation)
    content = document.tobytes()
    document.close()
    return content


def _cropped_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=200, height=100)
    # The crop box starts at (50, 25), so the display rectangle is 100x50 with
    # its own top-left origin. The marks sit exactly on display quadrants.
    page.draw_rect(pymupdf.Rect(50, 25, 100, 50), fill=_fill(RED), color=None)
    page.draw_rect(pymupdf.Rect(100, 50, 150, 75), fill=_fill(BLUE), color=None)
    page.set_cropbox(pymupdf.Rect(50, 25, 150, 75))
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


def _sample(pixmap: pymupdf.Pixmap, x_fraction: float, y_fraction: float) -> tuple[int, ...]:
    x = min(pixmap.width - 1, max(0, int(pixmap.width * x_fraction)))
    y = min(pixmap.height - 1, max(0, int(pixmap.height * y_fraction)))
    index = y * pixmap.stride + x * pixmap.n
    return tuple(pixmap.samples[index : index + pixmap.n])


def _center(png: bytes) -> tuple[int, ...]:
    return _sample(pymupdf.Pixmap(png), 0.5, 0.5)


@pytest.mark.parametrize(
    ('raw_region', 'expected'),
    [
        ('0,0,0.5,0.5', RED),
        ('0.5,0,1,0.5', GREEN),
        ('0,0.5,0.5,1', BLUE),
        ('0.5,0.5,1,1', YELLOW),
    ],
)
def test_region_clip_selects_the_requested_display_quadrant(
    raw_region: str, expected: tuple[int, ...]
) -> None:
    parser = PyMuPdfPageParser()

    png = parser.render_page_region(_quadrant_pdf(), 1, parse_page_region(raw_region))

    assert _center(png) == expected


def test_region_clip_matches_the_full_page_render_at_mapped_fractions() -> None:
    parser = PyMuPdfPageParser()
    pdf_bytes = _quadrant_pdf()
    region = parse_page_region('0.05,0.05,0.45,0.45')
    full_page = pymupdf.Pixmap(parser.render_page(pdf_bytes, 1)[1])

    region_pixmap = pymupdf.Pixmap(parser.render_page_region(pdf_bytes, 1, region))

    for x_fraction, y_fraction in ((0.1, 0.1), (0.5, 0.5), (0.9, 0.9)):
        full_x = region.left + x_fraction * (region.right - region.left)
        full_y = region.top + y_fraction * (region.bottom - region.top)
        assert _sample(region_pixmap, x_fraction, y_fraction) == _sample(full_page, full_x, full_y)


@pytest.mark.parametrize('rotation', [90, 180, 270])
def test_rotated_page_region_uses_display_coordinates(rotation: int) -> None:
    parser = PyMuPdfPageParser()
    pdf_bytes = _quadrant_pdf(rotation=rotation)
    full_page = pymupdf.Pixmap(parser.render_page(pdf_bytes, 1)[1])

    for raw_region in ('0,0,0.5,0.5', '0.5,0,1,0.5', '0,0.5,0.5,1', '0.5,0.5,1,1'):
        png = parser.render_page_region(pdf_bytes, 1, parse_page_region(raw_region))
        region_pixmap = pymupdf.Pixmap(png)
        raw = parse_page_region(raw_region)
        assert _center(png) == _sample(
            full_page,
            (raw.left + raw.right) / 2,
            (raw.top + raw.bottom) / 2,
        )
        # A half-page region renders the corresponding half of the display size.
        assert region_pixmap.width == full_page.width // 2
        assert region_pixmap.height == full_page.height // 2


def test_cropped_page_region_uses_the_display_rectangle() -> None:
    parser = PyMuPdfPageParser()
    pdf_bytes = _cropped_pdf()
    document = pymupdf.open(stream=pdf_bytes, filetype='pdf')
    try:
        assert document[0].rect == pymupdf.Rect(0, 0, 100, 50)
    finally:
        document.close()

    assert _center(parser.render_page_region(pdf_bytes, 1, parse_page_region('0,0,0.5,0.5'))) == RED
    assert (
        _center(parser.render_page_region(pdf_bytes, 1, parse_page_region('0.5,0,1,0.5'))) == WHITE
    )
    assert (
        _center(parser.render_page_region(pdf_bytes, 1, parse_page_region('0.5,0.5,1,1'))) == BLUE
    )


@pytest.mark.parametrize(
    'raw_region',
    [
        '',
        '0.1,0.2,0.8',
        '0.1,0.2,0.8,0.9,1',
        'nan,0,1,1',
        '0,inf,1,1',
        '0.5,0.1,0.5,0.9',
        '0.1,0.5,0.9,0.5',
        '0.8,0.2,0.4,0.5',
        '0.1,0.8,0.5,0.2',
        '-0.1,0,0.5,0.5',
        '0,0,1.1,1',
        'a,b,c,d',
        '0.1,,0.8,0.9',
    ],
)
def test_region_rejects_incomplete_non_finite_empty_reversed_and_out_of_range(
    raw_region: str,
) -> None:
    with pytest.raises(PageRegionError) as error:
        parse_page_region(raw_region)

    assert str(error.value) == PAGE_REGION_INVALID_ERROR


def test_page_region_rejects_invalid_constructed_values() -> None:
    with pytest.raises(PageRegionError) as error:
        PageRegion(left=0.5, top=0, right=0.5, bottom=1)

    assert str(error.value) == PAGE_REGION_INVALID_ERROR


def test_region_pixel_limit_is_checked_before_rendering() -> None:
    document = pymupdf.open()
    document.new_page(width=4000, height=4000)
    pdf_bytes = document.tobytes()
    document.close()
    parser = PyMuPdfPageParser()

    with pytest.raises(PageRegionTooLargeError) as error:
        parser.render_page_region(pdf_bytes, 1, parse_page_region('0,0,1,1'))

    assert str(error.value) == PAGE_REGION_TOO_LARGE_ERROR
    # A small region of the same page stays well under the bound and renders.
    small = pymupdf.Pixmap(
        parser.render_page_region(pdf_bytes, 1, parse_page_region('0,0,0.01,0.01'))
    )
    assert small.width * small.height <= MAX_PAGE_REGION_PIXELS


def test_region_render_keeps_page_range_and_encryption_contracts() -> None:
    parser = PyMuPdfPageParser()
    pdf_bytes = _quadrant_pdf()

    with pytest.raises(IndexError):
        parser.render_page_region(pdf_bytes, 2, parse_page_region('0,0,1,1'))
    with pytest.raises(IndexError):
        parser.render_page_region(pdf_bytes, 0, parse_page_region('0,0,1,1'))
    with pytest.raises(PdfEncryptionError) as error:
        parser.render_page_region(_encrypted_pdf(), 1, parse_page_region('0,0,1,1'))
    assert str(error.value) == 'PDF is encrypted and requires a password'


def test_full_page_render_contract_is_unchanged() -> None:
    parser = PyMuPdfPageParser()

    text, png, has_visual_content = parser.render_page(_quadrant_pdf(), 1)

    assert text == ''
    assert has_visual_content is True
    full_page = pymupdf.Pixmap(png)
    assert (full_page.width, full_page.height) == (300, 150)
