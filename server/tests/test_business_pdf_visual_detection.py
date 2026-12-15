from __future__ import annotations

import pymupdf

from business_core.parsers import PyMuPdfPageParser


def test_vector_drawing_with_selectable_text_requires_visual_review():
    source = pymupdf.open()
    page = source.new_page()
    page.insert_text((72, 72), 'Text explaining the formation chart')
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(72, 100, 360, 260))
    shape.draw_line((100, 180), (330, 180))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    pdf_bytes = source.tobytes()
    source.close()

    parsed = PyMuPdfPageParser().parse(pdf_bytes, document_id='vector-chart')

    assert parsed[0].text == 'Text explaining the formation chart'
    assert parsed[0].image_status == 'unresolved'
    text, rendered_page, has_visual_content = PyMuPdfPageParser().render_page(pdf_bytes, 1)
    assert text.strip() == parsed[0].text
    assert rendered_page.startswith(b'\x89PNG\r\n\x1a\n')
    assert has_visual_content is True
