from __future__ import annotations

from types import SimpleNamespace

import pymupdf

from business_core import parsers as parsers_module
from business_core.documents import source_blocks_from_pages
from business_core.parsers import PyMuPdfPageParser


def _annotated_pdf(*, annotation: str = '', page_text: str = '') -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    if page_text:
        page.insert_text((72, 72), page_text)
    if annotation:
        page.add_text_annot((200, 200), annotation)
    content = document.tobytes()
    document.close()
    return content


def test_pdf_text_annotation_becomes_independent_block_with_page_provenance() -> None:
    content = _annotated_pdf(annotation='Reviewer note: keep clause 4.2', page_text='Body text.')

    pages = PyMuPdfPageParser().parse(content, document_id='annotated')

    assert len(pages) == 1
    page = pages[0]
    assert 'Reviewer note: keep clause 4.2' in page.text_blocks
    assert any(item.text == 'Reviewer note: keep clause 4.2' for item in page.layout_items)
    blocks = source_blocks_from_pages(pages)
    annotation_blocks = [
        block for block in blocks if block.text == 'Reviewer note: keep clause 4.2'
    ]
    assert len(annotation_blocks) == 1
    annotation_block = annotation_blocks[0]
    assert annotation_block.block_type == 'paragraph'
    assert annotation_block.locator.page_start == 1
    assert annotation_block.locator.page_end == 1
    body = next(block for block in blocks if block.text == 'Body text.')
    assert body.sequence != annotation_block.sequence


def test_pdf_annotation_on_textless_page_is_kept() -> None:
    content = _annotated_pdf(annotation='Only annotation text')

    pages = PyMuPdfPageParser().parse(content, document_id='annotated-only')

    assert pages[0].text == ''
    assert [item.text for item in pages[0].layout_items] == ['Only annotation text']
    blocks = source_blocks_from_pages(pages)
    assert [block.text for block in blocks] == ['Only annotation text']
    assert blocks[0].locator.page_start == blocks[0].locator.page_end == 1


def test_pdf_freetext_annotation_is_not_duplicated() -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), 'Page body.')
    page.add_freetext_annot(pymupdf.Rect(100, 100, 320, 140), 'Free text note')
    content = document.tobytes()
    document.close()

    pages = PyMuPdfPageParser().parse(content, document_id='freetext')

    blocks = source_blocks_from_pages(pages)
    assert sum('Free text note' in block.text for block in blocks) == 1


def _fake_annotation(
    type_name: str, content: str, bounds: tuple[float, float, float, float]
) -> SimpleNamespace:
    x0, y0, x1, y1 = bounds
    return SimpleNamespace(
        type=(8, type_name),
        info={'content': content},
        rect=SimpleNamespace(x0=x0, y0=y0, x1=x1, y1=y1),
    )


class _LayoutPage:
    def __init__(
        self,
        blocks: list[tuple[float, float, float, float, str, int, int]],
        annotations: list[SimpleNamespace],
    ) -> None:
        self._blocks = blocks
        self._annotations = annotations

    def get_text(self, option: str) -> object:
        assert option == 'blocks'
        return self._blocks

    def get_drawings(self) -> list[object]:
        return []

    def annots(self) -> object:
        return iter(self._annotations)


def test_text_annotation_matching_overlapping_body_text_is_kept() -> None:
    page = _LayoutPage(
        blocks=[(0, 0, 100, 10, 'Visible text', 0, 0)],
        annotations=[_fake_annotation('Text', 'Visible text', (0, 0, 100, 10))],
    )

    text_blocks, layout_items = parsers_module._extract_pdf_layout(page, 'fallback')

    assert text_blocks == ('Visible text', 'Visible text')
    assert [item.text for item in layout_items] == ['Visible text', 'Visible text']


def test_identical_annotations_at_distinct_positions_are_both_kept() -> None:
    page = _LayoutPage(
        blocks=[],
        annotations=[
            _fake_annotation('Text', 'Same note', (10, 20, 30, 40)),
            _fake_annotation('Text', 'Same note', (10, 200, 30, 220)),
        ],
    )

    text_blocks, layout_items = parsers_module._extract_pdf_layout(page, 'fallback')

    assert text_blocks == ('Same note', 'Same note')
    assert [item.text for item in layout_items] == ['Same note', 'Same note']


def test_identical_annotations_at_sub_point_distinct_positions_are_both_kept() -> None:
    page = _LayoutPage(
        blocks=[],
        annotations=[
            _fake_annotation('Text', 'Same note', (10.1, 20.1, 30.1, 40.1)),
            _fake_annotation('Text', 'Same note', (10.4, 20.4, 50.4, 60.4)),
        ],
    )

    text_blocks, layout_items = parsers_module._extract_pdf_layout(page, 'fallback')

    assert text_blocks == ('Same note', 'Same note')
    assert [item.text for item in layout_items] == ['Same note', 'Same note']


def test_freetext_annotation_overlapping_extracted_text_is_not_duplicated() -> None:
    page = _LayoutPage(
        blocks=[(100, 100, 320, 140, 'Free text note', 0, 0)],
        annotations=[_fake_annotation('FreeText', 'Free text note', (100, 100, 320, 140))],
    )

    text_blocks, layout_items = parsers_module._extract_pdf_layout(page, 'fallback')

    assert text_blocks == ('Free text note',)
    assert [item.text for item in layout_items] == ['Free text note']


def test_freetext_annotation_not_overlapping_extracted_text_is_kept() -> None:
    page = _LayoutPage(
        blocks=[(0, 0, 100, 10, 'Free text note', 0, 0)],
        annotations=[_fake_annotation('FreeText', 'Free text note', (300, 300, 400, 340))],
    )

    text_blocks, layout_items = parsers_module._extract_pdf_layout(page, 'fallback')

    assert text_blocks == ('Free text note', 'Free text note')
    assert [item.text for item in layout_items] == ['Free text note', 'Free text note']


class _BrokenAnnotationPage:
    def get_text(self, option: str) -> object:
        assert option == 'blocks'
        return [(0, 0, 100, 10, 'Visible text', 0, 0)]

    def get_drawings(self) -> list[object]:
        return []

    def annots(self) -> object:
        raise RuntimeError('broken annotation tree')


def test_broken_annotation_collection_keeps_page_text() -> None:
    text_blocks, layout_items = parsers_module._extract_pdf_layout(
        _BrokenAnnotationPage(), 'fallback'
    )

    assert text_blocks == ('Visible text',)
    assert [item.text for item in layout_items] == ['Visible text']
