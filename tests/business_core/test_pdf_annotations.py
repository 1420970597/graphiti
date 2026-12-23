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


class _FakeAnnotation:
    type = (8, 'Text')
    info = {'content': 'Visible text'}
    rect = SimpleNamespace(y0=20.0, x0=10.0)


class _AnnotatedLayoutPage:
    def get_text(self, option: str) -> object:
        assert option == 'blocks'
        return [(0, 0, 100, 10, 'Visible text', 0, 0)]

    def get_drawings(self) -> list[object]:
        return []

    def annots(self) -> object:
        return iter([_FakeAnnotation()])


def test_annotation_matching_page_text_is_not_duplicated() -> None:
    text_blocks, layout_items = parsers_module._extract_pdf_layout(
        _AnnotatedLayoutPage(), 'fallback'
    )

    assert text_blocks == ('Visible text',)
    assert [item.text for item in layout_items] == ['Visible text']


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
