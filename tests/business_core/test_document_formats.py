from __future__ import annotations

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from business_core import document_formats
from business_core.document_formats import (
    DocumentParseError,
    ParsedTextDocument,
    parse_text_document,
    register_document_format_adapter,
    supported_document_extensions,
)
from business_core.documents import DocumentManifest, DocumentSourceBlock, SourceLocator


def _docx_document() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Fleet Operations</w:t></w:r></w:p>
        <w:p><w:r><w:t>Opening paragraph.</w:t></w:r></w:p>
        <w:tbl>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Unit</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Alpha</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Screening</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
        <w:p><w:r><w:t>Closing paragraph.</w:t></w:r></w:p>
        <w:sectPr/>
      </w:body>
    </w:document>"""
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
    return buffer.getvalue()


def test_plain_text_preserves_paragraphs_encoding_and_offsets() -> None:
    parsed = parse_text_document(
        'source.txt',
        '\ufeff甲乙丙\n\n第二段。\n'.encode(),
        document_id='book',
    )

    assert parsed.source_format == 'txt'
    assert parsed.text_encoding == 'utf-8-sig'
    assert [block.text for block in parsed.source_blocks] == ['甲乙丙', '第二段。']
    first, second = parsed.source_blocks
    assert first.locator.block_start == 0
    assert first.locator.char_start == 0
    assert first.locator.char_end == len('甲乙丙')
    assert second.locator.block_start == 1
    assert second.locator.char_start == len('甲乙丙\n\n')
    assert second.locator.char_end == second.locator.char_start + len('第二段。')


def test_plain_text_uses_reported_gb18030_fallback() -> None:
    parsed = parse_text_document(
        'source.txt',
        '公开资料段落。'.encode('gb18030'),
        document_id='book',
    )

    assert parsed.text_encoding == 'gb18030'
    assert parsed.source_blocks[0].text == '公开资料段落。'


def test_text_parser_rejects_undecodable_or_binary_content() -> None:
    with pytest.raises(DocumentParseError, match='UTF-8 or GB18030'):
        parse_text_document('source.txt', b'\x81\x30\x81', document_id='book')
    with pytest.raises(DocumentParseError, match='NUL'):
        parse_text_document('source.md', b'word\x00word', document_id='book')


def test_markdown_preserves_headings_lists_tables_and_code_blocks() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Chapter One
## Relations
Opening explanation.

- Alpha acts
1. Beta follows

| Entity | Relation |
| --- | --- |
| Alpha | supports Beta |

```text
node_a -> node_b
```
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == [
        'heading',
        'heading',
        'paragraph',
        'list_item',
        'list_item',
        'table_row',
        'table_row',
        'code_block',
    ]
    relation_heading = parsed.source_blocks[1]
    assert relation_heading.section_path == ('Chapter One', 'Relations')
    assert parsed.source_blocks[2].section_path == ('Chapter One', 'Relations')
    assert parsed.source_blocks[6].text == 'Entity: Alpha | Relation: supports Beta'
    assert parsed.source_blocks[6].locator.table_index == 0
    assert parsed.source_blocks[6].locator.row_index == 2
    assert parsed.source_blocks[-1].text == 'node_a -> node_b'
    assert all(block.locator.char_end >= block.locator.char_start for block in parsed.source_blocks)


@pytest.mark.parametrize('file_name', ['source.html', 'source.htm'])
def test_html_preserves_sections_lists_tables_and_ignores_executable_content(
    file_name: str,
) -> None:
    parsed = parse_text_document(
        file_name,
        b"""<!doctype html>
<html><head><script>secret()</script><style>.hidden { display: none }</style></head>
<body><h1>Fleet doctrine</h1><h2>Relations</h2>
<p>Alpha <strong>supports</strong> Beta &amp; Gamma.</p>
<ul><li>Alpha acts</li><li>Beta follows</li></ul>
<table><thead><tr><th>Entity</th><th>Relation</th></tr></thead>
<tbody><tr><td>Alpha</td><td>supports Beta</td></tr></tbody></table></body></html>""",
        document_id='book',
    )

    assert parsed.source_format == 'html'
    assert parsed.content_type == 'text/html'
    assert [block.block_type for block in parsed.source_blocks] == [
        'heading',
        'heading',
        'paragraph',
        'list_item',
        'list_item',
        'table_row',
        'table_row',
    ]
    assert parsed.source_blocks[2].text == 'Alpha supports Beta & Gamma.'
    assert parsed.source_blocks[2].section_path == ('Fleet doctrine', 'Relations')
    assert parsed.source_blocks[5].text == 'Entity | Relation'
    assert parsed.source_blocks[6].text == 'Alpha | supports Beta'
    assert parsed.source_blocks[6].locator.table_index == 0
    assert parsed.source_blocks[6].locator.row_index == 1
    assert all(
        'secret' not in block.text and 'display: none' not in block.text
        for block in parsed.source_blocks
    )
    assert all(block.locator.char_end >= block.locator.char_start for block in parsed.source_blocks)


def test_html_preserves_image_alt_text_in_paragraph_and_table_cells() -> None:
    source = (
        '<h1>Fleet</h1><p>Chart <img src="chart.png" alt="Alpha supports Beta"> shown.</p>'
        '<table><tr><td>Unit</td><td><img src="unit.png" alt="Screening vessel"></td></tr></table>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'Fleet',
        'Chart Alpha supports Beta shown.',
        'Unit | Screening vessel',
    ]
    paragraph = parsed.source_blocks[1]
    image_start = source.index('<img')
    image_end = source.index('>', image_start) + 1
    assert paragraph.locator.char_start <= image_start
    assert paragraph.locator.char_end >= image_end
    table_row = parsed.source_blocks[2]
    assert table_row.locator.table_index == 0
    assert table_row.locator.row_index == 0


def test_markdown_recognizes_tables_without_outer_pipes() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""Entity | Relation
--- | ---
Alpha | supports Beta
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == ['table_row', 'table_row']
    assert parsed.source_blocks[1].text == 'Entity: Alpha | Relation: supports Beta'


def test_docx_keeps_paragraph_and_table_order_with_heading_provenance() -> None:
    parsed = parse_text_document('source.docx', _docx_document(), document_id='book')

    assert parsed.source_format == 'docx'
    assert [block.block_type for block in parsed.source_blocks] == [
        'heading',
        'paragraph',
        'table_row',
        'table_row',
        'paragraph',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Fleet Operations',
        'Opening paragraph.',
        'Unit | Role',
        'Unit: Alpha | Role: Screening',
        'Closing paragraph.',
    ]
    assert parsed.source_blocks[3].section_path == ('Fleet Operations',)
    assert parsed.source_blocks[3].locator.table_index == 0
    assert parsed.source_blocks[3].locator.row_index == 1
    assert [block.sequence for block in parsed.source_blocks] == list(range(5))


def test_docx_rejects_invalid_package_and_oversized_member_count() -> None:
    with pytest.raises(DocumentParseError, match='ZIP package'):
        parse_text_document('source.docx', b'not a docx', document_id='book')

    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('word/document.xml', b'<w:document/>')
        for index in range(2_001):
            archive.writestr(f'word/extra-{index}.xml', b'x')
    with pytest.raises(DocumentParseError, match='too many members'):
        parse_text_document('source.docx', buffer.getvalue(), document_id='book')


def test_legacy_doc_rejects_non_ole_and_missing_converter(monkeypatch) -> None:
    with pytest.raises(DocumentParseError, match='legacy Microsoft Office signature'):
        parse_text_document('source.doc', b'not a Word binary file', document_id='book')

    monkeypatch.setattr('business_core.document_formats.shutil.which', lambda _: None)
    with pytest.raises(DocumentParseError, match='antiword is required'):
        parse_text_document(
            'source.doc', bytes.fromhex('D0CF11E0A1B11AE1') + b'content', document_id='book'
        )


def test_unknown_extension_is_rejected() -> None:
    with pytest.raises(DocumentParseError, match='unsupported document extension'):
        parse_text_document('source.rtf', b'text', document_id='book')


def test_document_format_registry_drives_dynamic_dispatch_and_upload_allowlist(monkeypatch) -> None:
    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {})

    def parse_custom(content: bytes, document_id: str) -> ParsedTextDocument:
        assert content == b'custom content'
        assert document_id == 'book'
        return ParsedTextDocument(
            source_format='custom',
            content_type='application/x-custom',
            parser_version='custom-format-v1',
        )

    register_document_format_adapter(' .custom ', parse_custom)

    assert '.custom' in supported_document_extensions()
    assert '.pdf' in supported_document_extensions()
    parsed = parse_text_document('source.CUSTOM', b'custom content', document_id='book')
    assert parsed == parse_custom(b'custom content', 'book')
    manifest = DocumentManifest(
        document_id='book',
        file_name='source.custom',
        file_sha256='c' * 64,
        source_format=parsed.source_format,
        content_type=parsed.content_type,
        parser_version=parsed.parser_version,
        page_count=0,
    )
    assert manifest.model_dump(mode='json')['source_format'] == 'custom'
    with pytest.raises(ValueError, match='already registered'):
        register_document_format_adapter('.custom', parse_custom)
    with pytest.raises(ValueError, match='non-PDF'):
        register_document_format_adapter('.pdf', parse_custom)
    with pytest.raises(ValueError, match='dotted suffix'):
        register_document_format_adapter('custom', parse_custom)


@pytest.mark.parametrize(
    ('source_format', 'locator'),
    [
        (
            'custom',
            SourceLocator(
                kind='paragraph',
                block_start=0,
                block_end=0,
                page_start=1,
                page_end=1,
            ),
        ),
        (
            'custom',
            SourceLocator(kind='pdf_page', block_start=0, block_end=0),
        ),
        (
            'pdf',
            SourceLocator(kind='paragraph', block_start=0, block_end=0),
        ),
    ],
)
def test_non_pdf_adapters_must_return_structural_locators(
    monkeypatch, source_format: str, locator: SourceLocator
) -> None:
    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {})

    def parse_custom(content: bytes, document_id: str) -> ParsedTextDocument:
        return ParsedTextDocument(
            source_format=source_format,
            content_type='application/x-custom',
            parser_version='custom-format-v1',
            source_blocks=(
                DocumentSourceBlock(
                    block_id='book:block:0',
                    document_id='book',
                    block_type='paragraph',
                    text='A source paragraph.',
                    sequence=0,
                    locator=locator,
                ),
            ),
        )

    register_document_format_adapter('.custom', parse_custom)

    with pytest.raises(DocumentParseError, match='invalid format or source locator'):
        parse_text_document('source.custom', b'custom content', document_id='book')


@pytest.mark.parametrize('source_format', ['Custom', 'bad format', 'x' * 33])
def test_custom_source_format_must_be_a_bounded_lowercase_token(source_format: str) -> None:
    with pytest.raises(ValueError):
        ParsedTextDocument(
            source_format=source_format,
            content_type='application/x-custom',
            parser_version='custom-format-v1',
        )
