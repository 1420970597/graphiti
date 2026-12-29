from __future__ import annotations

import lzma
import time
import warnings
import zlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import pytest

from business_core import document_formats
from business_core.document_formats import (
    EMPTY_DOCUMENT_ERROR,
    DocumentParseError,
    EmptyDocumentError,
    ParsedTextDocument,
    parse_text_document,
    register_document_format_adapter,
    supported_document_extensions,
)
from business_core.documents import (
    CorpusScope,
    DocumentManifest,
    DocumentSourceBlock,
    SourceLocator,
    chunk_source_blocks,
)


def _docx_document() -> bytes:
    document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Fleet Operations</w:t></w:r></w:p>
        <w:p><w:r><w:t>Opening paragraph.</w:t></w:r></w:p>
        <w:tbl>
          <w:tr>
            <w:trPr><w:tblHeader/></w:trPr>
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


def _docx_with_body(body_xml: str) -> bytes:
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{body_xml}<w:sectPr/></w:body>'
        '</w:document>'
    ).encode()
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', b'<Types/>')
        archive.writestr('word/document.xml', document_xml)
    return buffer.getvalue()


def _docx_package_with_parts(
    body_xml: str,
    parts: list[tuple[str, bytes]],
    *,
    document_attributes: str = '',
) -> bytes:
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        f'{document_attributes}>'
        f'<w:body>{body_xml}<w:sectPr/></w:body>'
        '</w:document>'
    ).encode()
    return _zip_package(
        [
            ('[Content_Types].xml', b'<Types/>'),
            ('word/document.xml', document_xml),
            *parts,
        ]
    )


def _docx_part_xml(root_tag: str, inner_xml: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:{root_tag} xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'{inner_xml}</w:{root_tag}>'
    ).encode()


def _docx_paragraph(
    text: str,
    *,
    style: str | None = None,
    outline_level: int | None = None,
) -> str:
    properties = ''
    if style is not None:
        properties += f'<w:pStyle w:val="{style}"/>'
    if outline_level is not None:
        properties += f'<w:outlineLvl w:val="{outline_level}"/>'
    paragraph_properties = f'<w:pPr>{properties}</w:pPr>' if properties else ''
    return f'<w:p>{paragraph_properties}<w:r><w:t>{text}</w:t></w:r></w:p>'


def _docx_table_row(values: tuple[str, ...]) -> str:
    return ''.join(f'<w:tc><w:p><w:r><w:t>{value}</w:t></w:r></w:p></w:tc>' for value in values)


def _docx_table(headers: tuple[str, str], row: tuple[str, str]) -> str:
    return (
        '<w:tbl><w:tr><w:trPr><w:tblHeader/></w:trPr>'
        f'{_docx_table_row(headers)}</w:tr>'
        f'<w:tr>{_docx_table_row(row)}</w:tr></w:tbl>'
    )


def _zip_package(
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
    with pytest.raises(DocumentParseError, match='Windows-1252'):
        parse_text_document('source.html', b'<p>caf\x81</p>', document_id='book')


@pytest.mark.parametrize(
    ('file_name', 'encoding'),
    [
        ('source.txt', 'utf-16-le'),
        ('source.md', 'utf-16-be'),
        ('source.html', 'utf-32-le'),
        ('source.html', 'utf-32-be'),
    ],
)
def test_text_decoding_supports_bom_encodings_and_utf32_before_utf16(
    file_name: str,
    encoding: str,
) -> None:
    text = 'Alpha notes.\n\nBeta notes.\n'
    if file_name.endswith('.md'):
        text = '## Alpha notes\n\nBeta supports Gamma.\n'
    elif file_name.endswith('.html'):
        text = '<h1>Alpha notes</h1><p>Beta supports Gamma.</p>'
    bom = {
        'utf-32-le': b'\xff\xfe\x00\x00',
        'utf-32-be': b'\x00\x00\xfe\xff',
        'utf-16-le': b'\xff\xfe',
        'utf-16-be': b'\xfe\xff',
    }[encoding]
    parsed = parse_text_document(
        file_name,
        bom + text.encode(encoding),
        document_id='book',
    )

    assert parsed.text_encoding == encoding
    expected_blocks = (
        ['Alpha notes', 'Beta supports Gamma.']
        if file_name.endswith(('.md', '.html'))
        else ['Alpha notes.', 'Beta notes.']
    )
    assert [block.text for block in parsed.source_blocks] == expected_blocks
    first, second = parsed.source_blocks
    if file_name.endswith('.txt'):
        assert first.locator.char_start == 0
        assert first.locator.char_end == len('Alpha notes.')
        assert second.locator.char_start == len('Alpha notes.\n\n')
    else:
        assert first.locator.char_start == 0
        assert first.locator.char_end == len(first.text)
        assert second.locator.char_start == 0
        assert second.locator.char_end == len(second.text)


def test_text_parser_preserves_strict_bom_decoding_without_fallback() -> None:
    with pytest.raises(DocumentParseError, match='utf-32-le'):
        parse_text_document('source.txt', b'\xff\xfe\x00\x00bad', document_id='book')
    with pytest.raises(DocumentParseError, match='utf-16-be'):
        parse_text_document('source.md', b'\xfe\xffbad', document_id='book')


@pytest.mark.parametrize('encoding', ['utf-16-le', 'utf-16-be'])
@pytest.mark.parametrize(
    ('file_name', 'text', 'expected_blocks'),
    [
        ('source.txt', 'Alpha notes.\n\nBeta notes.\n', ['Alpha notes.', 'Beta notes.']),
        (
            'source.md',
            '## Alpha notes\n\nBeta supports Gamma.\n',
            ['Alpha notes', 'Beta supports Gamma.'],
        ),
        (
            'source.html',
            '<h1>Alpha notes</h1><p>Beta supports Gamma.</p>',
            ['Alpha notes', 'Beta supports Gamma.'],
        ),
    ],
)
def test_text_decoding_detects_high_confidence_bomless_utf16(
    encoding: str,
    file_name: str,
    text: str,
    expected_blocks: list[str],
) -> None:
    content = text.encode(encoding)
    assert not content.startswith((b'\xff\xfe', b'\xfe\xff'))

    parsed = parse_text_document(file_name, content, document_id='book')

    assert parsed.text_encoding == encoding
    assert [block.text for block in parsed.source_blocks] == expected_blocks
    if file_name.endswith('.txt'):
        first, second = parsed.source_blocks
        assert first.locator.char_start == 0
        assert first.locator.char_end == len('Alpha notes.')
        assert second.locator.char_start == len('Alpha notes.\n\n')
        assert second.locator.char_end == second.locator.char_start + len('Beta notes.')
    else:
        assert all(
            block.locator.char_start == 0 and block.locator.char_end == len(block.text)
            for block in parsed.source_blocks
        )


def test_bomless_utf16_detection_is_conservative_for_ambiguous_input() -> None:
    for payload in (
        b'A\x00B',
        b'A\x00B\x00\x00C',
        b'\x00A\x00',
        '公开'.encode('utf-16-le'),
    ):
        with pytest.raises(DocumentParseError, match='NUL'):
            parse_text_document('source.txt', payload, document_id='book')


@pytest.mark.parametrize(
    ('file_name', 'text', 'expected_block'),
    [
        ('source.txt', 'café — “quoted”.\n', 'café — “quoted”.'),
        ('source.md', '## Résumé — “quoted”.\n', 'Résumé — “quoted”.'),
        ('source.html', '<p>café — “quoted”.</p>', 'café — “quoted”.'),
    ],
)
def test_text_fallback_decodes_strict_cp1252_after_utf8_and_gb18030(
    file_name: str,
    text: str,
    expected_block: str,
) -> None:
    content = text.encode('cp1252')
    with pytest.raises(UnicodeDecodeError):
        content.decode('utf-8')
    with pytest.raises(UnicodeDecodeError):
        content.decode('gb18030')

    parsed = parse_text_document(file_name, content, document_id='book')

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == expected_block
    assert parsed.source_blocks[0].locator.char_start == 0
    assert parsed.source_blocks[0].locator.char_end == len(expected_block)


def test_html_meta_charset_declaration_takes_precedence_over_fallback_order() -> None:
    payload = b'<meta charset="windows-1252"><p>caf\xe9A</p>'

    assert b'caf\xe9A'.decode('gb18030') == 'caf锳'
    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == 'caféA'
    assert parsed.source_blocks[0].locator.char_start == 0
    assert parsed.source_blocks[0].locator.char_end == len('caféA')

    undeclared = parse_text_document('source.html', b'<p>caf\xe9A</p>', document_id='book')
    assert undeclared.text_encoding == 'gb18030'

    declared_utf8_bytes = parse_text_document(
        'source.html',
        b'<meta charset="windows-1252"><p>caf\xc3\xa9</p>',
        document_id='book',
    )
    assert declared_utf8_bytes.text_encoding == 'cp1252'
    assert declared_utf8_bytes.source_blocks[0].text == 'cafÃ©'


@pytest.mark.parametrize(
    'meta',
    [
        b'<meta charset="iso-8859-1">',
        b'<meta http-equiv="Content-Type" content="text/html; charset=ISO-8859-1">',
        b"<META CONTENT='text/html; charset=windows-1252' HTTP-EQUIV='Content-Type'>",
    ],
)
def test_html_charset_aliases_use_allowlisted_windows_1252_codec(meta: bytes) -> None:
    payload = meta + b'<p>\x80 \x93quoted\x94</p>'

    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == '€ “quoted”'


@pytest.mark.parametrize(
    ('label', 'codec', 'source_text', 'expected_encoding'),
    [
        ('Shift_JIS', 'shift_jis', '日本語の資料です。', 'shift_jis'),
        ('CP932', 'cp932', 'ｶﾀｶﾅ①㈱', 'cp932'),
        ('EUC-JP', 'euc_jp', '日本語の資料です。', 'euc_jp'),
        ('EUC-KR', 'euc_kr', '한국어 문서입니다.', 'euc_kr'),
        ('CP949', 'cp949', '뷁힣', 'cp949'),
        ('Big5', 'big5', '繁體中文文件。', 'big5'),
        ('CP950', 'cp950', '€歐元', 'cp950'),
    ],
)
def test_html_declared_cjk_charset_decodes_text_and_records_the_codec(
    label: str,
    codec: str,
    source_text: str,
    expected_encoding: str,
) -> None:
    payload = f'<meta charset="{label}"><p>{source_text}</p>'.encode(codec)

    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == expected_encoding
    assert [block.text for block in parsed.source_blocks] == [source_text]


@pytest.mark.parametrize('label', ['ascii', 'us-ascii'])
def test_html_ascii_charset_alias_uses_windows_1252_codec(label: str) -> None:
    parsed = parse_text_document(
        'source.html',
        f'<meta charset="{label}"><p>'.encode() + b'\x80</p>',
        document_id='book',
    )

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == '€'


def test_html_content_type_meta_charset_uses_the_same_declared_codec_rule() -> None:
    source_text = '日本語の資料です。'
    payload = (
        '<meta http-equiv="Content-Type" content="text/html; charset=Shift_JIS">'
        f'<p>{source_text}</p>'
    ).encode('shift_jis')

    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == 'shift_jis'
    assert parsed.source_blocks[0].text == source_text


@pytest.mark.parametrize(
    'meta',
    [
        b'<meta charset="x-user-defined">',
        b'<meta http-equiv="Content-Type" content="text/html; charset=x-user-defined">',
        b'<meta charset="">',
    ],
)
def test_html_unknown_declared_charset_is_rejected_instead_of_falling_back(meta: bytes) -> None:
    with pytest.raises(DocumentParseError, match='unsupported declared HTML charset'):
        parse_text_document(
            'source.html',
            meta + '<p>公开资料段落。</p>'.encode('gb18030'),
            document_id='book',
        )


def test_html_first_charset_declaration_wins_even_when_unsupported() -> None:
    with pytest.raises(DocumentParseError, match='unsupported declared HTML charset'):
        parse_text_document(
            'source.html',
            b'<meta charset="x-unknown"><meta charset="utf-8"><p>text</p>',
            document_id='book',
        )


def test_html_first_charset_declaration_wins_over_later_meta() -> None:
    parsed = parse_text_document(
        'source.html',
        b'<meta charset="shift_jis"><meta charset="utf-8">' + '日本語'.encode('shift_jis'),
        document_id='book',
    )

    assert parsed.text_encoding == 'shift_jis'
    assert parsed.source_blocks[0].text == '日本語'


def test_html_declared_cjk_charset_must_decode_strictly() -> None:
    with pytest.raises(DocumentParseError, match='declared HTML charset shift_jis'):
        parse_text_document(
            'source.html',
            b'<meta charset="shift_jis"><p>\xff\xff</p>',
            document_id='book',
        )


def test_html_declared_charset_is_not_silently_decoded_as_gb18030() -> None:
    source_text = '日本語の資料です。'
    content = source_text.encode('shift_jis')
    undeclared = parse_text_document('source.html', content, document_id='book')
    assert undeclared.text_encoding == 'gb18030'
    assert undeclared.source_blocks[0].text != source_text

    declared = parse_text_document(
        'source.html',
        b'<meta charset="shift_jis">' + content,
        document_id='book',
    )
    assert declared.text_encoding == 'shift_jis'
    assert declared.source_blocks[0].text == source_text


def test_html_charset_declaration_is_bounded_and_strict() -> None:
    gb18030_text = '公开资料段落。'.encode('gb18030')
    with pytest.raises(DocumentParseError, match='declared HTML charset utf-8'):
        parse_text_document(
            'source.html',
            b'<meta charset="utf-8"><p>' + gb18030_text + b'</p>',
            document_id='book',
        )

    padded = (
        b'<html><head>'
        + b' ' * 5000
        + b'<meta charset="utf-8"></head><body><p>'
        + gb18030_text
        + b'</p></body></html>'
    )
    parsed = parse_text_document('source.html', padded, document_id='book')
    assert parsed.text_encoding == 'gb18030'
    assert parsed.source_blocks[0].text == '公开资料段落。'

    meta = b'<meta charset="utf-8">'
    at_bound = b' ' * (4096 - len(meta)) + meta + b'<p>' + gb18030_text + b'</p>'
    with pytest.raises(DocumentParseError, match='declared HTML charset utf-8'):
        parse_text_document('source.html', at_bound, document_id='book')
    past_bound = b' ' * (4097 - len(meta)) + meta + b'<p>' + gb18030_text + b'</p>'
    parsed_past = parse_text_document('source.html', past_bound, document_id='book')
    assert parsed_past.text_encoding == 'gb18030'
    assert parsed_past.source_blocks[0].text == '公开资料段落。'


def test_html_charset_sniffing_ignores_meta_text_in_quoted_attribute() -> None:
    payload = b'<div title="<meta charset=\'windows-1252\'>"><p>caf\xc3\xa9</p></div>'

    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == 'utf-8'
    assert parsed.source_blocks[0].text == 'café'


@pytest.mark.parametrize(
    'markup',
    [
        b'<title><meta charset="windows-1252"></title>',
        b'<textarea><meta charset="windows-1252"></textarea>',
        b'<script>const sample = "<meta charset=\\"windows-1252\\">";</script>',
        b'<style>/* <meta charset="windows-1252"> */</style>',
        b'<iframe><meta charset="windows-1252"></iframe>',
        b'<noscript><meta charset="windows-1252"></noscript>',
        b'<template><meta charset="windows-1252"></template>',
    ],
)
def test_html_charset_sniffing_ignores_meta_text_in_raw_and_inert_contexts(
    markup: bytes,
) -> None:
    payload = markup + b'<p>caf\xc3\xa9</p>'

    parsed = parse_text_document('source.html', payload, document_id='book')

    assert parsed.text_encoding == 'utf-8'
    assert any(block.text == 'café' for block in parsed.source_blocks)


@pytest.mark.parametrize(
    'meta',
    [
        b'<meta data-note="a > b" charset="windows-1252">',
        (
            b"<meta data-note='a > b' http-equiv='Content-Type' "
            b"content='text/html; charset=windows-1252'>"
        ),
    ],
)
def test_html_charset_sniffing_handles_quoted_tag_delimiters(meta: bytes) -> None:
    parsed = parse_text_document(
        'source.html',
        meta + b'<p>caf\xe9A</p>',
        document_id='book',
    )

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == 'caféA'


def test_html_charset_sniffing_uses_first_duplicate_attribute() -> None:
    parsed = parse_text_document(
        'source.html',
        b'<meta charset="windows-1252" charset="utf-8"><p>caf\xc3\xa9</p>',
        document_id='book',
    )

    assert parsed.text_encoding == 'cp1252'
    assert parsed.source_blocks[0].text == 'cafÃ©'


def test_html_charset_sniffing_rejects_unsupported_labels_and_ignores_non_meta_text() -> None:
    with pytest.raises(DocumentParseError, match='unsupported declared HTML charset'):
        parse_text_document(
            'source.html',
            b'<meta charset="utf-7"><p>caf\xc3\xa9</p>',
            document_id='book',
        )

    commented = parse_text_document(
        'source.html',
        b'<!-- <meta charset="utf-8"> --><meta charset="windows-1252"><p>caf\xe9A</p>',
        document_id='book',
    )
    assert commented.text_encoding == 'cp1252'
    assert commented.source_blocks[0].text == 'caféA'

    scripted = parse_text_document(
        'source.html',
        b'<script>var sample = "<meta charset=\\"utf-8\\">";</script>'
        b'<meta charset="windows-1252"><p>caf\xe9A</p>',
        document_id='book',
    )
    assert scripted.text_encoding == 'cp1252'
    assert scripted.source_blocks[0].text == 'caféA'


def test_html_charset_declarations_do_not_affect_txt_or_markdown() -> None:
    declared = b'<meta charset="utf-8">\n\n' + '公开资料段落。'.encode('gb18030')
    for file_name in ('source.txt', 'source.md'):
        parsed = parse_text_document(file_name, declared, document_id='book')
        assert parsed.text_encoding == 'gb18030'


def test_bom_precedes_html_charset_declaration() -> None:
    parsed = parse_text_document(
        'source.html',
        b'\xef\xbb\xbf<meta charset="windows-1252"><p>caf\xc3\xa9</p>',
        document_id='book',
    )

    assert parsed.text_encoding == 'utf-8-sig'
    assert parsed.source_blocks[0].text == 'café'


@pytest.mark.parametrize(
    ('payload', 'message'),
    [
        (b'%PDF-1.7\n% synthetic benign fixture\n', 'PDF'),
        (b'PK\x03\x04synthetic-zip-payload', 'ZIP'),
        (b'PK\x05\x06' + b'\x00' * 18, 'ZIP'),
        (bytes.fromhex('D0CF11E0A1B11AE1') + b'synthetic-ole', 'binary'),
        (b'\x89PNG\r\n\x1a\nsynthetic-image', 'binary'),
        (b'\xff\xd8\xffsynthetic-jpeg', 'binary'),
        (
            b'GIF87a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff;',
            'binary',
        ),
        (
            b'GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff;',
            'binary',
        ),
        (b'\x1f\x8bsynthetic-gzip', 'binary'),
        (b'\x7fELFsynthetic-binary', 'binary'),
    ],
)
def test_text_parser_rejects_recognized_binary_content_mislabeled_as_text(
    payload: bytes,
    message: str,
) -> None:
    for file_name in ('source.txt', 'source.md', 'source.html'):
        with pytest.raises(DocumentParseError, match=message):
            parse_text_document(file_name, payload, document_id='book')


@pytest.mark.parametrize('file_name', ['source.txt', 'source.md', 'source.html'])
@pytest.mark.parametrize('signature', ['GIF87a', 'GIF89a'])
def test_plain_text_prose_starting_with_gif_signature_remains_readable(
    file_name: str,
    signature: str,
) -> None:
    text = f'{signature} is a synthetic benign format description.'
    parsed = parse_text_document(
        file_name,
        text.encode('utf-8'),
        document_id='book',
    )

    assert parsed.text_encoding == 'utf-8'
    assert parsed.source_blocks[0].text == text


def test_text_parser_rejects_nul_rich_inputs_including_bom_encoded_text() -> None:
    for file_name, payload in (
        ('source.html', b'<p>Alpha\x00Beta</p>'),
        ('source.txt', b'A\x00B\x00\x00C'),
        ('source.txt', b'\xff\xfe' + 'A\x00B'.encode('utf-16-le')),
        ('source.md', b'\x00\x00\xfe\xff' + 'A\x00B'.encode('utf-32-be')),
    ):
        with pytest.raises(DocumentParseError, match='NUL'):
            parse_text_document(file_name, payload, document_id='book')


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
    assert parsed.parser_version == 'markdown-structure-v4'
    relation_heading = parsed.source_blocks[1]
    assert relation_heading.section_path == ('Chapter One', 'Relations')
    assert parsed.source_blocks[2].section_path == ('Chapter One', 'Relations')
    assert parsed.source_blocks[6].text == 'Entity: Alpha | Relation: supports Beta'
    assert parsed.source_blocks[6].locator.table_index == 0
    assert parsed.source_blocks[6].locator.row_index == 1
    assert parsed.source_blocks[-1].text == 'node_a -> node_b'
    assert all(block.locator.char_end >= block.locator.char_start for block in parsed.source_blocks)
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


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
    assert parsed.source_blocks[6].text == 'Entity: Alpha | Relation: supports Beta'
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
    assert paragraph.locator.char_start == 0
    assert paragraph.locator.char_end == len(paragraph.text)
    table_row = parsed.source_blocks[2]
    assert table_row.locator.table_index == 0
    assert table_row.locator.row_index == 0


def test_html_code_blocks_preserve_indentation_and_line_breaks() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<h2>Probe</h2>'
            b'<pre>def probe():\n'
            b'    if ready:\n'
            b'        return "value"\n'
            b'\n'
            b'    return "idle"</pre>'
            b'<pre>first line<br>  indented line</pre>'
            b'<p>After code.</p>'
        ),
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('heading', 'Probe'),
        (
            'code_block',
            'def probe():\n    if ready:\n        return "value"\n\n    return "idle"',
        ),
        ('code_block', 'first line\n  indented line'),
        ('paragraph', 'After code.'),
    ]
    assert parsed.source_blocks[1].section_path == ('Probe',)
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_code_blocks_preserve_first_line_indentation_and_skip_blank_blocks() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<pre>    def probe():\r\n'
            b'        return "ready"</pre>'
            b'<pre>   \r\n\t </pre>'
            b'<p>After code.</p>'
        ),
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('code_block', '    def probe():\n        return "ready"'),
        ('paragraph', 'After code.'),
    ]
    code_block = parsed.source_blocks[0]
    assert code_block.locator.char_start == 0
    assert code_block.locator.char_end == len(code_block.text)
    assert (
        code_block.text[code_block.locator.char_start : code_block.locator.char_end]
        == code_block.text
    )


def test_html_code_block_chunks_preserve_leading_indentation_at_splits() -> None:
    lines = [f'    step_{index:02d} = run_probe({index})' for index in range(16)]
    code = '\n'.join(lines)
    source = f'<pre>{code}</pre>'
    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert len(parsed.source_blocks) == 1
    block = parsed.source_blocks[0]
    assert block.block_type == 'code_block'
    assert block.text == code
    assert block.locator.char_start == 0
    assert block.locator.char_end == len(block.text)

    chunks = chunk_source_blocks(
        [block],
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 256 for chunk in chunks)
    assert [chunk.sequence for chunk in chunks] == list(range(len(chunks)))
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.overlap_characters == 32
        assert (
            current.text[: current.overlap_characters]
            == previous.text[-current.overlap_characters :]
        )
    recovered_fragments: list[str] = []
    for chunk in chunks:
        for line in chunk.text.splitlines()[1:]:
            assert line.startswith('    step_')
        for locator in chunk.source_locators:
            assert locator.block_start == block.sequence
            assert locator.kind == 'code_block'
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered = block.text[
                locator.char_start - block.locator.char_start : locator.char_end
                - block.locator.char_start
            ]
            assert recovered
            assert recovered in chunk.text
            recovered_fragments.append(recovered)
    assert any(fragment.startswith('    step_08') for fragment in recovered_fragments)


def test_html_inline_image_alt_text_is_separated_from_adjacent_text() -> None:
    source = (
        '<p>before<img src="a.png" alt="ALT">after</p>'
        '<p>before <img src="b.png" alt="  spaced   alt  "> after</p>'
        '<table><tr><td>left<img src="c.png" alt="middle">right</td></tr></table>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'before ALT after',
        'before spaced alt after',
        'left middle right',
    ]


def test_html_table_cells_separate_block_boundaries_without_inline_padding() -> None:
    source = (
        '<h2>Fleet</h2><table><tr>'
        '<td><p>first</p><p>second</p></td>'
        '<td><div>block<strong>inline</strong>tail</div></td>'
        '<td><p>one <em>two</em> three</p><ul><li>four</li><li>five</li></ul></td>'
        '</tr></table>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('heading', 'Fleet'),
        ('table_row', 'first second | blockinlinetail | one two three four five'),
    ]
    table_row = parsed.source_blocks[1]
    assert table_row.section_path == ('Fleet',)
    assert table_row.locator.table_index == 0
    assert table_row.locator.row_index == 0
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_preserved_code_and_cell_text_locators_recover_chunk_fragments() -> None:
    code_lines = '\n'.join(
        ['def verify():', *(f'    step_{index:02d} = run_probe({index})' for index in range(12))]
    )
    source = (
        '<h1>Verification</h1>'
        '<p>before<img src="probe.png" alt="ALT marker">after</p>'
        f'<pre>{code_lines}</pre>'
        '<table><tr><td><p>first cell paragraph</p><p>second cell paragraph</p></td>'
        '<td>left<img alt="cell alt">right</td></tr></table>'
    )
    parsed = parse_text_document('book.html', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)

    assert [block.block_type for block in blocks] == [
        'heading',
        'paragraph',
        'code_block',
        'table_row',
    ]
    assert blocks[1].text == 'before ALT marker after'
    assert blocks[2].text == code_lines
    assert blocks[3].text == ('first cell paragraph second cell paragraph | left cell alt right')
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in blocks
    )

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    recovered_fragments: list[str] = []
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered = block.text[
                locator.char_start - block.locator.char_start : locator.char_end
                - block.locator.char_start
            ]
            assert recovered
            if locator.kind != 'heading':
                assert recovered in chunk.text
            recovered_fragments.append(recovered)

    assert any('before ALT marker after' in fragment for fragment in recovered_fragments)
    assert any('step_05' in fragment for fragment in recovered_fragments)
    assert any('first cell paragraph' in fragment for fragment in recovered_fragments)
    assert any('left cell alt right' in fragment for fragment in recovered_fragments)


def test_html_table_rows_keep_column_names_and_empty_cell_positions() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<table><thead><tr><th>Unit</th><th>Role</th><th>Partner</th></tr></thead>'
            b'<tbody><tr><td>Alpha</td><td>Screening</td><td></td></tr>'
            b'<tr><td>Beta</td><td></td><td>Gamma</td></tr></tbody></table>'
        ),
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role | Partner',
        'Unit: Alpha | Role: Screening | Partner:',
        'Unit: Beta | Role: | Partner: Gamma',
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2]


def test_html_mixed_row_headers_preserve_values_without_inventing_column_names() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<table><tbody>'
            b'<tr><th scope="row">Unit</th><td>Alpha</td><td>Beta</td></tr>'
            b'<tr><th scope="row">Role</th><td>Screening</td><td>Escort</td></tr>'
            b'<tr><th scope="row">Status</th><td>Ready</td><td>Ready</td></tr>'
            b'</tbody></table>'
        ),
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Alpha | Beta',
        'Role | Screening | Escort',
        'Status | Ready | Ready',
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_mixed_thead_and_unscoped_row_headers_are_not_column_headers() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<table>'
            b'<thead>'
            b'<tr><th scope="row">Unit</th><td>Alpha</td><td>Beta</td></tr>'
            b'<tr><th>Role</th><td>Screening</td><td>Escort</td></tr>'
            b'</thead>'
            b'<tbody>'
            b'<tr><th scope="row">Status</th><td>Ready</td><td>Ready</td></tr>'
            b'</tbody>'
            b'</table>'
            b'<table>'
            b'<tr><th>Unit</th><td>Alpha</td></tr>'
            b'<tr><th>Role</th><td>Screening</td></tr>'
            b'</table>'
        ),
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Alpha | Beta',
        'Role | Screening | Escort',
        'Status | Ready | Ready',
        'Unit | Alpha',
        'Role | Screening',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 0, 1, 1]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 0, 1]


def test_html_column_headers_without_thead_and_row_headers_stay_distinct() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<table>'
            b'<tr><th>Unit</th><th>Role</th></tr>'
            b'<tr><td>Alpha</td><td>Screening</td></tr>'
            b'<tr><td>Beta</td><td></td></tr>'
            b'</table>'
            b'<table>'
            b'<tr><th scope="row">Alpha</th><td>Ready</td><td>Escort</td></tr>'
            b'<tr><th scope="row">Beta</th><td>Standby</td></tr>'
            b'</table>'
            b'<table>'
            b'<thead><tr><th>Unit</th><th>Status</th></tr></thead>'
            b'<tbody><tr><th scope="row">Gamma</th><td>Ready</td></tr></tbody>'
            b'</table>'
        ),
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role',
        'Unit: Alpha | Role: Screening',
        'Unit: Beta | Role:',
        'Alpha | Ready | Escort',
        'Beta | Standby',
        'Unit | Status',
        'Unit: Gamma | Status: Ready',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 0, 1, 1, 2, 2]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 0, 1, 0, 1]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_normalizes_inline_whitespace_entities_and_unicode_offsets() -> None:
    source = '<p><strong>Alpha</strong>\n  <em>Beta</em>&nbsp; &amp; &#x1F680;<br>Gamma</p>'
    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == ['Alpha Beta & 🚀 Gamma']
    block = parsed.source_blocks[0]
    assert block.locator.char_start == 0
    assert block.locator.char_end == len(block.text)
    assert block.text[block.locator.char_start : block.locator.char_end] == block.text


def test_html_chunk_locators_recover_normalized_text_with_inline_markup() -> None:
    source_sentences = [
        (
            f'Report-{index:02d} records <strong>readiness-{index:02d}</strong> '
            f'before sortie {index + 100}. '
            f'Escort-{index:02d} uses <em>screening-{index + 20}</em> &amp; verifies '
            f'<a href="/report-{index}">communications-{index:02d}</a> with command.'
        )
        for index in range(18)
    ]
    source = '<p data-source-marker="not-document-text">' + ' '.join(source_sentences) + '</p>'
    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert len(parsed.source_blocks) == 1
    source_block = parsed.source_blocks[0]
    assert source_block.locator.char_start == 0
    assert source_block.locator.char_end == len(source_block.text)
    assert len(source_block.text) > 1_000
    assert source_block.text.startswith(
        'Report-00 records readiness-00 before sortie 100. '
        'Escort-00 uses screening-20 & verifies communications-00 (/report-0) with command.'
    )

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=48,
    )

    assert len(chunks) > 1
    recovered_fragments: list[str] = []
    for chunk in chunks:
        assert 'data-source-marker' not in chunk.text
        assert '<strong>' not in chunk.text
        for locator in chunk.source_locators:
            assert locator.block_start == source_block.sequence
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered_text = source_block.text[locator.char_start : locator.char_end]
            assert recovered_text
            assert recovered_text in chunk.text
            recovered_fragments.append(recovered_text)

    for index in range(18):
        normalized_sentence = (
            f'Report-{index:02d} records readiness-{index:02d} before sortie {index + 100}.'
        )
        assert any(normalized_sentence in fragment for fragment in recovered_fragments)


def test_html_split_normalized_paragraph_offsets_recover_unicode_and_entities() -> None:
    sentences = [
        (
            f'<strong>报告-{index:02d}</strong> 记录 <em>舰队-{index:02d}</em> '
            f'与 &amp; 状态-{index + 20}é 🚀；'
            f'<a href="/舰队/{index}?a=1&amp;b=2">通信-{index:02d}</a>'
            '&nbsp;保持 待命。'
        )
        for index in range(18)
    ]
    source = (
        '<article><h1>舰队 &amp; 准备 🚀</h1><p data-source-marker="ignored">\n  '
        + ' '.join(sentences)
        + '\n</p></article>'
    )
    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.block_type for block in parsed.source_blocks] == ['heading', 'paragraph']
    heading, paragraph = parsed.source_blocks
    assert heading.text == '舰队 & 准备 🚀'
    assert paragraph.text.startswith(
        '报告-00 记录 舰队-00 与 & 状态-20é 🚀；通信-00 (/舰队/0?a=1&b=2) 保持 待命。'
    )
    assert len(paragraph.text) > 512
    for block in parsed.source_blocks:
        assert block.locator.char_start == 0
        assert block.locator.char_end == len(block.text)

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=48,
    )

    assert len(chunks) > 1
    recovered_fragments: list[str] = []
    for chunk in chunks:
        assert 'data-source-marker' not in chunk.text
        assert '<strong>' not in chunk.text
        assert '&amp;' not in chunk.text
        assert '&nbsp;' not in chunk.text
        for locator in chunk.source_locators:
            if locator.kind == 'heading':
                continue
            assert locator.block_start == paragraph.sequence
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered = paragraph.text[locator.char_start : locator.char_end]
            assert recovered
            assert recovered in chunk.text
            recovered_fragments.append(recovered)

    for index in range(18):
        assert any(f'报告-{index:02d}' in fragment for fragment in recovered_fragments)
        assert any(f'舰队-{index:02d}' in fragment for fragment in recovered_fragments)
        assert any(f'状态-{index + 20}é 🚀' in fragment for fragment in recovered_fragments)
        assert any(f'通信-{index:02d}' in fragment for fragment in recovered_fragments)


def test_html_long_normalized_fragment_offsets_reconstruct_chunk_text() -> None:
    parts = [
        (
            f'<strong>Record-{index:02d}</strong> says '
            f'<em>alpha-{index:02d}</em> &amp; '
            f'<a href="/x/{index}">beta-{index:02d}</a> &#x1F680; &lt;tag&gt;'
        )
        for index in range(24)
    ]
    parsed = parse_text_document(
        'book.html', ('<p>' + ' '.join(parts) + '</p>').encode(), document_id='book'
    )

    assert len(parsed.source_blocks) == 1
    block = parsed.source_blocks[0]
    assert '<strong>' not in block.text
    assert '&amp;' not in block.text
    assert '&#x1F680;' not in block.text
    assert block.locator.char_start == 0
    assert block.locator.char_end == len(block.text)

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=300,
        overlap_characters=60,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        locators = [
            locator for locator in chunk.source_locators if locator.block_start == block.sequence
        ]
        assert locators
        fragments = [
            block.text[locator.char_start : locator.char_end]
            for locator in locators
            if locator.char_start is not None and locator.char_end is not None
        ]
        assert len(fragments) == len(locators)
        assert all(fragment and fragment in chunk.text for fragment in fragments)
        assert '\n'.join(fragments) == chunk.text


def test_html_parser_ignores_project_entry_title_and_script_only_html() -> None:
    project_root = Path(__file__).resolve().parents[2]
    with pytest.raises(DocumentParseError, match='no extractable text'):
        parse_text_document(
            'index.html',
            (project_root / 'frontend' / 'index.html').read_bytes(),
            document_id='project-ui',
        )


def test_html_preserves_definition_list_form_and_summary_block_boundaries() -> None:
    source = (
        '<dl><dt>Term</dt><dd>Definition</dd></dl>'
        '<figure>Figure body</figure>'
        '<textarea>Draft notes</textarea><button>Submit</button>'
        '<details><summary>Show details</summary><p>Detail body</p></details>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert parsed.parser_version == 'html-structure-v3'
    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Term'),
        ('paragraph', 'Definition'),
        ('paragraph', 'Figure body'),
        ('paragraph', 'Draft notes'),
        ('paragraph', 'Submit'),
        ('paragraph', 'Show details'),
        ('paragraph', 'Detail body'),
    ]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_no_alt_images_keep_inline_space_placeholders() -> None:
    source = (
        '<p>before<img src="a.png">after</p>'
        '<p>before <img src="b.png" alt="   "> after</p>'
        '<table><tr><td>left<img src="c.png">right</td></tr></table>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'before after',
        'before after',
        'left right',
    ]


def test_html_preserves_links_colspan_and_excludes_title_metadata() -> None:
    source = (
        '<html><head><title>Secret title metadata</title></head><body>'
        '<p>Read <a href="https://example.test/spec?a=1&amp;b=2">the spec</a>.</p>'
        '<table><thead><tr><th colspan="2">Group</th><th>Name</th></tr></thead>'
        '<tbody><tr><td colspan="2">Wide</td><td>Alpha</td></tr>'
        '<tr><td>One</td><td>Two</td><td>Three</td></tr></tbody></table>'
        '</body></html>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.block_type for block in parsed.source_blocks] == [
        'paragraph',
        'table_row',
        'table_row',
        'table_row',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Read the spec (https://example.test/spec?a=1&b=2).',
        'Group [colspan=2] | Name',
        'Group: Wide [colspan=2] | Name: Alpha',
        'Group: One | Group: Two | Name: Three',
    ]
    assert all('Secret title metadata' not in block.text for block in parsed.source_blocks)
    assert [block.locator.table_index for block in parsed.source_blocks] == [None, 0, 0, 0]
    assert [block.locator.row_index for block in parsed.source_blocks] == [None, 0, 1, 2]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_excludes_script_style_and_hidden_content() -> None:
    source = (
        '<html><head><title>Secret title</title><style>.x{display:none}</style>'
        '<script>secret()</script></head><body>'
        '<p>Visible start</p>'
        '<p hidden>Hidden attribute</p>'
        '<div style="display: none">CSS display hidden</div>'
        '<div style="visibility:hidden!important">CSS visibility hidden</div>'
        '<span aria-hidden="true">ARIA hidden</span>'
        '<template>Template hidden</template><noscript>Noscript hidden</noscript>'
        '<p>Tail <span hidden>inline hidden</span>visible</p>'
        '</body></html>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'Visible start',
        'Tail visible',
    ]
    assert all(
        forbidden not in block.text
        for block in parsed.source_blocks
        for forbidden in (
            'Secret title',
            'secret()',
            'display:none',
            'Hidden attribute',
            'CSS display hidden',
            'CSS visibility hidden',
            'ARIA hidden',
            'Template hidden',
            'Noscript hidden',
            'inline hidden',
        )
    )


@pytest.mark.parametrize(
    ('source', 'expected'),
    [
        (
            '<ul><li hidden>Secret item<li>Visible item</ul>',
            [('list_item', 'Visible item')],
        ),
        (
            '<ul><li hidden>Secret item</ul><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<p hidden>Secret paragraph<p>Visible paragraph</p>',
            [('paragraph', 'Visible paragraph')],
        ),
        (
            '<div><p hidden>Secret paragraph<div>Visible block</div></div>',
            [('text_block', 'Visible block')],
        ),
        (
            '<div><p hidden>Secret paragraph</div><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<table><tr><td hidden>Secret cell<td>Visible cell</tr></table>',
            [('table_row', 'Visible cell')],
        ),
        (
            '<table><tr><td hidden>Secret cell</tr></table><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<select><option hidden>Secret option<option>Visible option</select>',
            [('text_block', 'Visible option')],
        ),
        (
            '<select><option hidden>Secret option</select><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<p hidden><span>Secret paragraph<p>Visible paragraph</p>',
            [('paragraph', 'Visible paragraph')],
        ),
        (
            '<ul><li hidden><span>Secret item<li>Visible item</ul>',
            [('list_item', 'Visible item')],
        ),
        (
            '<p hidden><span><em>Secret paragraph<p>Visible paragraph</p>',
            [('paragraph', 'Visible paragraph')],
        ),
        (
            '<div><p hidden><span>Secret paragraph</div><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<table><tr><td hidden><span>Secret cell<td>Visible cell</tr></table>',
            [('table_row', 'Visible cell')],
        ),
        (
            '<select><option hidden><span>Secret option<option>Visible option</select>',
            [('text_block', 'Visible option')],
        ),
        (
            '<dl><dt hidden><span>Secret term<dd>Visible definition</dd></dl>',
            [('paragraph', 'Visible definition')],
        ),
        (
            '<ul><li hidden><section><span>Secret item<li>Visible item</ul>',
            [('list_item', 'Visible item')],
        ),
        (
            '<ul><li hidden><section><span>Secret item</ul><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<ol><li hidden><section><span>Secret item</ol><p>Visible after</p>',
            [('paragraph', 'Visible after')],
        ),
        (
            '<ul><li hidden><ul><span>Secret nested item<li>Hidden nested item</ul>'
            '<li>Visible item</ul>',
            [('list_item', 'Visible item')],
        ),
        (
            '<ul><li hidden><menu><li>Secret menu item</menu><li>Visible sibling item</ul>',
            [('list_item', 'Visible sibling item')],
        ),
    ],
)
def test_html_hidden_subtrees_closed_by_optional_end_tags_do_not_swallow_visible_text(
    source: str,
    expected: list[tuple[str, str]],
) -> None:
    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == expected


def test_html_content_visibility_uses_hidden_value_not_none() -> None:
    source = (
        '<p style="content-visibility: hidden">Hidden content visibility</p>'
        '<p style="content-visibility: hidden !important">Hidden important</p>'
        '<p style="content-visibility: none">Visible none value</p>'
        '<p style="content-visibility: auto">Visible auto value</p>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'Visible none value',
        'Visible auto value',
    ]


def test_html_links_wrapping_flow_blocks_and_nested_tables_keep_href() -> None:
    source = (
        '<a href="/flow"><p>First flow</p><p>Second flow</p></a>'
        '<a href="/table"><table><thead><tr><th>Outer</th></tr></thead>'
        '<tbody><tr><td>Cell</td></tr></tbody></table></a>'
        '<a href="/nested"><table><tr><td>Outer<table><tr><th>Inner</th></tr>'
        '<tr><td>Cell</td></tr></table>tail</td></tr></table></a>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'First flow (/flow)',
        'Second flow (/flow)',
        'Outer (/table)',
        'Outer (/table): Cell (/table)',
        'Outer tail (/nested)',
        'Inner (/nested)',
        'Inner (/nested): Cell (/nested)',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [
        None,
        None,
        0,
        0,
        1,
        2,
        2,
    ]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_html_links_inside_flow_content_keep_href_position() -> None:
    parsed = parse_text_document(
        'book.html',
        (
            b'<div><a href="/inline">Inline</a> tail</div>'
            b'<table><tr><td>Before <a href="/cell">Cell link</a> after</td></tr></table>'
        ),
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Inline (/inline) tail',
        'Before Cell link (/cell) after',
    ]


def test_html_paragraph_boundaries_inside_list_items_separate_text() -> None:
    source = (
        '<ul><li><p>First paragraph.</p><p>Second paragraph.</p></li>'
        '<li>Label<p>Third paragraph.</p></li></ul>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'First paragraph.'),
        ('paragraph', 'Second paragraph.'),
        ('list_item', 'Label'),
        ('paragraph', 'Third paragraph.'),
    ]


def test_html_deeply_nested_hidden_markup_closes_linearly() -> None:
    depth = 15000
    source = (
        '<div hidden>'
        + '<span>' * depth
        + 'secret'
        + '</span>' * depth
        + '</div><p>Visible after</p>'
    )
    started = time.monotonic()
    parsed = parse_text_document('book.html', source.encode(), document_id='book')
    elapsed = time.monotonic() - started

    assert [block.text for block in parsed.source_blocks] == ['Visible after']
    assert elapsed < 2.5


def test_html_blank_whitespace_and_hidden_only_documents_are_rejected() -> None:
    for payload in (
        b'',
        b'   \n\t',
        b'<html><body></body></html>',
        b'<html><body> \n\t </body></html>',
        b'<p>&nbsp;</p>',
        b'<!-- comment only -->',
        b'<title>Title only</title>',
        b'<script>secret()</script><style>.x{}</style>',
        b'<div hidden>Hidden only</div>',
    ):
        with pytest.raises(EmptyDocumentError) as exc_info:
            parse_text_document('blank.html', payload, document_id='book')
        assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


@pytest.mark.parametrize('file_name', ['blank.txt', 'blank.md', 'blank.html', 'blank.htm'])
@pytest.mark.parametrize(
    'payload',
    [
        b'',
        b'\xef\xbb\xbf',
        b' \t\r\n',
        '\u00a0\u2003\u3000\n'.encode(),
    ],
    ids=['zero-bytes', 'bom-only', 'ascii-whitespace', 'unicode-whitespace'],
)
def test_empty_and_whitespace_documents_use_one_shared_parse_error(
    file_name: str,
    payload: bytes,
) -> None:
    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document(file_name, payload, document_id='book')

    assert isinstance(exc_info.value, DocumentParseError)
    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


def test_docx_without_extractable_text_is_rejected() -> None:
    for content in (
        _docx_with_body(''),
        _docx_with_body(_docx_paragraph(' \t\u3000 ')),
    ):
        with pytest.raises(EmptyDocumentError) as exc_info:
            parse_text_document('blank.docx', content, document_id='book')
        assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


def test_minimal_text_markdown_and_html_documents_still_parse() -> None:
    parsed_text = parse_text_document('minimal.txt', b'A', document_id='book')
    parsed_markdown = parse_text_document('minimal.md', b'A', document_id='book')
    parsed_html = parse_text_document('minimal.html', b'<p>A</p>', document_id='book')

    assert [block.text for block in parsed_text.source_blocks] == ['A']
    assert [block.text for block in parsed_markdown.source_blocks] == ['A']
    assert [block.text for block in parsed_html.source_blocks] == ['A']


def test_html_malformed_and_unclosed_markup_preserves_extractable_order() -> None:
    source = (
        '<p>First <b>bold<p>Second'
        '<div>Block text'
        '<table><tr><td>Alpha<td>Beta<tr><td>Gamma</table>'
        '<ul><li>One<li>Two</ul>'
        '<h2>After</h2><p>Tail'
        '</stray></td></tr>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'First bold'),
        ('paragraph', 'Second'),
        ('text_block', 'Block text'),
        ('table_row', 'Alpha | Beta'),
        ('table_row', 'Gamma'),
        ('list_item', 'One'),
        ('list_item', 'Two'),
        ('heading', 'After'),
        ('paragraph', 'Tail'),
    ]
    assert [block.sequence for block in parsed.source_blocks] == list(
        range(len(parsed.source_blocks))
    )
    assert all(
        block.locator.block_start == block.locator.block_end == block.sequence
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )
    assert [block.locator.table_index for block in parsed.source_blocks] == [
        None,
        None,
        None,
        0,
        0,
        None,
        None,
        None,
        None,
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [
        None,
        None,
        None,
        0,
        1,
        None,
        None,
        None,
        None,
    ]


def test_html_nested_tables_keep_identity_owner_rows_and_chunk_provenance() -> None:
    source = (
        '<h1>Fleet</h1>'
        '<table><thead><tr><th>Unit</th><th>Side</th></tr></thead>'
        '<tbody><tr><td>Outer<table><thead><tr><th>Inner</th><th>Value</th></tr></thead>'
        '<tbody><tr><td>In</td><td>One</td></tr></tbody></table>tail</td>'
        '<td>Left</td></tr>'
        '<tr><td>Next</td><td>Right</td></tr></tbody></table>'
        '<p>After</p>'
    )

    parsed = parse_text_document('book.html', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)

    assert [
        (block.block_type, block.text, block.locator.table_index, block.locator.row_index)
        for block in blocks
    ] == [
        ('heading', 'Fleet', None, None),
        ('table_row', 'Unit | Side', 0, 0),
        ('table_row', 'Unit: Outer tail | Side: Left', 0, 1),
        ('table_row', 'Inner | Value', 1, 0),
        ('table_row', 'Inner: In | Value: One', 1, 1),
        ('table_row', 'Unit: Next | Side: Right', 0, 2),
        ('paragraph', 'After', None, None),
    ]
    assert [block.sequence for block in blocks] == list(range(len(blocks)))
    assert all(
        block.locator.block_start == block.locator.block_end == block.sequence
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        and block.locator.section_path == block.section_path
        for block in blocks
    )
    assert blocks[1].section_path == ('Fleet',)
    assert blocks[2].section_path == ('Fleet',)
    assert blocks[-1].section_path == ('Fleet',)
    assert 'Inner' not in blocks[2].text

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert chunks
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.kind == block.locator.kind
            assert locator.table_index == block.locator.table_index
            assert locator.row_index == block.locator.row_index
            assert locator.section_path == block.section_path
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered
            if locator.kind != 'heading':
                assert recovered in chunk.text


def test_html_deeply_nested_tables_keep_identity_without_recursion() -> None:
    depth = 1200
    body = '<table><tr><td>Deepest cell</td></tr></table>'
    for _ in range(depth):
        body = f'<table><tr><td>{body}</td></tr></table>'

    parsed = parse_text_document('book.html', body.encode(), document_id='book')

    assert [
        (block.text, block.locator.table_index, block.locator.row_index)
        for block in parsed.source_blocks
    ] == [('Deepest cell', depth, 0)]


def test_html_nested_table_chunks_keep_nested_header_and_locator_consistency() -> None:
    rows = ''.join(f'<tr><td>Row{index}</td><td>{"value" * 20}</td></tr>' for index in range(10))
    source = (
        '<h1>Fleet</h1><table><tr><th>Outer</th></tr><tr><td>'
        '<table><thead><tr><th>Key</th><th>Note</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
        '</td></tr></table>'
    )
    parsed = parse_text_document('book.html', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)
    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
        min_characters=100,
    )

    assert len(chunks) > 1
    nested_header = next(
        block for block in blocks if block.locator.table_index == 1 and block.locator.row_index == 0
    )
    assert nested_header.text == 'Key | Note'
    assert any(chunk.text.startswith('Fleet\n') for chunk in chunks)
    for chunk in chunks:
        assert len(chunk.text) <= 256
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks[locator.block_start]
            assert locator.kind == block.locator.kind
            assert locator.table_index == block.locator.table_index
            assert locator.row_index == block.locator.row_index
            assert locator.section_path == block.section_path
            assert locator.char_start is not None
            assert locator.char_end is not None
            recovered = block.text[locator.char_start : locator.char_end]
            assert recovered
            if locator.kind != 'heading':
                assert recovered in chunk.text
    nested_chunks = [
        chunk
        for chunk in chunks
        if any(
            locator.table_index == 1 and locator.row_index is not None and locator.row_index > 0
            for locator in chunk.source_locators
        )
    ]
    assert nested_chunks
    assert all(nested_header.text in chunk.text for chunk in nested_chunks)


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
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_table_row_indexes_align_with_html_and_docx() -> None:
    markdown = parse_text_document(
        'source.md',
        b"""| Unit | Role |
| --- | --- |
| Alpha | Screening |
| Beta | Escort |
""",
        document_id='book',
    )
    html = parse_text_document(
        'source.html',
        (
            b'<table><thead><tr><th>Unit</th><th>Role</th></tr></thead>'
            b'<tbody><tr><td>Alpha</td><td>Screening</td></tr>'
            b'<tr><td>Beta</td><td>Escort</td></tr></tbody></table>'
        ),
        document_id='book',
    )
    docx = parse_text_document(
        'source.docx',
        _docx_with_body(
            '<w:tbl>'
            f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{_docx_table_row(("Unit", "Role"))}</w:tr>'
            f'<w:tr>{_docx_table_row(("Alpha", "Screening"))}</w:tr>'
            f'<w:tr>{_docx_table_row(("Beta", "Escort"))}</w:tr>'
            '</w:tbl>'
        ),
        document_id='book',
    )

    for parsed in (markdown, html, docx):
        assert [block.block_type for block in parsed.source_blocks] == [
            'table_row',
            'table_row',
            'table_row',
        ]
        assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 0]
        assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2]
        assert all(
            block.locator.char_start == 0 and block.locator.char_end == len(block.text)
            for block in parsed.source_blocks
        )


def test_markdown_recognizes_single_column_and_short_delimiter_tables() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""| Unit |
|--|
| Alpha |
| Beta |
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == [
        'table_row',
        'table_row',
        'table_row',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Unit',
        'Unit: Alpha',
        'Unit: Beta',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 0]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_escaped_pipes_stay_inside_table_cells() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""| Unit | Role |
| --- | --- |
| Alpha | left \\| right |
| Beta \\| Two | C \\| D |
| Gamma | tail \\|
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == [
        'table_row',
        'table_row',
        'table_row',
        'table_row',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role',
        'Unit: Alpha | Role: left | right',
        'Unit: Beta | Two | Role: C | D',
        'Unit: Gamma | Role: tail |',
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 3]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_ragged_table_rows_keep_column_alignment() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""| Unit | Role | Status |
| --- | --- | --- |
| Alpha | Screening |
| Beta | Escort | Ready | Extra |
| Gamma |  | Standby |
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == [
        'table_row',
        'table_row',
        'table_row',
        'table_row',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role | Status',
        'Unit: Alpha | Role: Screening | Status:',
        'Unit: Beta | Role: Escort | Status: Ready | column 4: Extra',
        'Unit: Gamma | Role: | Status: Standby',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 0, 0]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 3]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_inline_code_span_pipes_stay_inside_table_cells() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""| Expression | Note |
| --- | --- |
| `a | b` | single span |
| ``x ` | y`` | double span |
| `tail |` | trailing pipe |
""",
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Expression | Note',
        'Expression: `a | b` | Note: single span',
        'Expression: ``x ` | y`` | Note: double span',
        'Expression: `tail |` | Note: trailing pipe',
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 3]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_escaped_and_code_span_pipes_keep_cell_content() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""| Unit | Role |
| --- | --- |
| Alpha | left \\| right |
| Beta | `x | y` |
| Gamma | `escaped \\| pipe` |
""",
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role',
        'Unit: Alpha | Role: left | right',
        'Unit: Beta | Role: `x | y`',
        'Unit: Gamma | Role: `escaped \\| pipe`',
    ]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 2, 3]


def test_markdown_ordinary_pipes_still_delimit_cells() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""Pair | Note
--- | ---
`x | y` | code span
A | B
""",
        document_id='book',
    )

    assert [block.block_type for block in parsed.source_blocks] == [
        'table_row',
        'table_row',
        'table_row',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Pair | Note',
        'Pair: `x | y` | Note: code span',
        'Pair: A | Note: B',
    ]


def test_markdown_non_table_pipes_and_code_fences_stay_isolated() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Fleet

Prose with A | B remains prose.

| Unit | Role |
| --- | --- |
| Alpha | left \\| right |

## After table

Following paragraph with C | D.

```text
| Fake | Table |
| --- | --- |
| Not | Parsed |
```

Tail prose | with pipe.
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('heading', 'Fleet'),
        ('paragraph', 'Prose with A | B remains prose.'),
        ('table_row', 'Unit | Role'),
        ('table_row', 'Unit: Alpha | Role: left | right'),
        ('heading', 'After table'),
        ('paragraph', 'Following paragraph with C | D.'),
        ('code_block', '| Fake | Table |\n| --- | --- |\n| Not | Parsed |'),
        ('paragraph', 'Tail prose | with pipe.'),
    ]
    table_rows = [block for block in parsed.source_blocks if block.block_type == 'table_row']
    assert [block.locator.table_index for block in table_rows] == [0, 0]
    assert [block.locator.row_index for block in table_rows] == [0, 1]
    assert parsed.source_blocks[4].section_path == ('Fleet', 'After table')
    assert parsed.source_blocks[5].section_path == ('Fleet', 'After table')
    assert parsed.source_blocks[6].section_path == ('Fleet', 'After table')
    assert parsed.source_blocks[7].section_path == ('Fleet', 'After table')
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_table_chunks_preserve_row_provenance_and_source_fidelity() -> None:
    source = (
        '# Fleet Doctrine\n\n'
        '| Unit | Role |\n'
        '|--|--|\n'
        '| Alpha \\| One | screening \\| ready |\n\n'
        '## Operations\n\n'
        '| Asset |\n'
        '| --- |\n'
        '| Gamma |\n\n' + ('Verification paragraph sentence. ' * 20)
    )
    parsed = parse_text_document('book.md', source.encode(), document_id='book')
    blocks = list(parsed.source_blocks)

    table_rows = [block for block in blocks if block.block_type == 'table_row']
    assert [block.locator.table_index for block in table_rows] == [0, 0, 1, 1]
    assert [block.locator.row_index for block in table_rows] == [0, 1, 0, 1]
    assert table_rows[1].text == 'Unit: Alpha | One | Role: screening | ready'
    assert table_rows[3].text == 'Asset: Gamma'
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in blocks
    )

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    blocks_by_sequence = {block.sequence: block for block in blocks}
    recovered_table_locators: set[tuple[int | None, int | None, str]] = set()
    for chunk in chunks:
        assert chunk.parser_version == parsed.parser_version
        table_chunk_indexes = {
            locator.table_index for locator in chunk.source_locators if locator.kind == 'table_row'
        }
        assert len(table_chunk_indexes) <= 1
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            relative_start = locator.char_start - block.locator.char_start
            relative_end = locator.char_end - block.locator.char_start
            assert 0 <= relative_start <= relative_end <= len(block.text)
            recovered = block.text[relative_start:relative_end]
            assert recovered
            if locator.kind == 'heading':
                assert recovered == block.text
            else:
                assert recovered in chunk.text
            if locator.kind == 'table_row':
                recovered_table_locators.add((locator.table_index, locator.row_index, recovered))

    assert all(
        (block.locator.table_index, block.locator.row_index, block.text) in recovered_table_locators
        for block in table_rows
    )


def test_markdown_chunk_locators_recover_normalized_text_and_heading_context() -> None:
    source = (
        '# Fleet Doctrine\n\n'
        '## Operations\n\n'
        '- Alpha supports Beta with communications.\n'
        '1. Gamma escorts Delta.\n\n'
        '| Unit | Role |\n'
        '| --- | --- |\n'
        '| Alpha | Screening |\n'
        '| Beta | Escort |\n\n'
        '```text\n'
        'node_a -> node_b\n'
        'node_b -> node_c\n'
        '```\n\n' + ('Operation paragraph sentence. ' * 30)
    )
    parsed = parse_text_document('book.md', source.encode(), document_id='book')

    assert parsed.parser_version == 'markdown-structure-v4'
    blocks = list(parsed.source_blocks)
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in blocks
    )
    table_rows = [block for block in blocks if block.block_type == 'table_row']
    assert table_rows[-1].text == 'Unit: Beta | Role: Escort'
    code_blocks = [block for block in blocks if block.block_type == 'code_block']
    assert code_blocks[0].text == 'node_a -> node_b\nnode_b -> node_c'

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    blocks_by_sequence = {block.sequence: block for block in blocks}
    recovered_by_type: dict[str, list[str]] = {}
    for chunk in chunks:
        first_line = chunk.text.split('\n', 1)[0]
        assert first_line in {'Fleet Doctrine', 'Fleet Doctrine / Operations'}
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            relative_start = locator.char_start - block.locator.char_start
            relative_end = locator.char_end - block.locator.char_start
            assert 0 <= relative_start <= relative_end <= len(block.text)
            recovered = block.text[relative_start:relative_end]
            assert recovered
            if locator.kind == 'heading':
                assert block.block_type == 'heading'
                assert recovered == block.text
                assert block.section_path and block.section_path[-1] == recovered
                if recovered not in chunk.text:
                    assert any(
                        other.kind != 'heading'
                        and other.section_path[: len(block.section_path)] == block.section_path
                        for other in chunk.source_locators
                    )
            else:
                assert recovered in chunk.text
                recovered_by_type.setdefault(locator.kind, []).append(recovered)

    assert any('Alpha supports Beta' in fragment for fragment in recovered_by_type['list_item'])
    assert any(
        'Unit: Beta | Role: Escort' in fragment for fragment in recovered_by_type['table_row']
    )
    assert any('node_b -> node_c' in fragment for fragment in recovered_by_type['code_block'])
    assert any(
        locator.kind == 'heading' and locator.block_start == 1
        for chunk in chunks[1:]
        for locator in chunk.source_locators
    )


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


def test_docx_extracts_comment_text_as_auxiliary_blocks() -> None:
    comments = _docx_part_xml(
        'comments',
        ''.join(
            [
                '<w:comment w:id="0" w:author="Reviewer">'
                f'{_docx_paragraph("Please verify the first claim.")}</w:comment>',
                '<w:comment w:id="1" w:author="Editor">'
                f'{_docx_paragraph("Second review note.")}</w:comment>',
            ]
        ),
    )
    content = _docx_package_with_parts(
        _docx_paragraph('Body paragraph.'),
        [('word/comments.xml', comments)],
    )

    parsed = parse_text_document('source.docx', content, document_id='book')

    assert [
        (block.text, block.locator.part_path, block.locator.part_role)
        for block in parsed.source_blocks
    ] == [
        ('Body paragraph.', None, None),
        ('Please verify the first claim.', 'word/comments.xml', 'comment'),
        ('Second review note.', 'word/comments.xml', 'comment'),
    ]


def test_docx_rejects_alt_chunk_instead_of_silently_dropping_it() -> None:
    relationships = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId7" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/aFChunk" '
        b'Target="afchunk.html"/>'
        b'</Relationships>'
    )
    content = _docx_package_with_parts(
        _docx_paragraph('Before chunk.') + '<w:altChunk r:id="rId7"/>',
        [
            ('word/_rels/document.xml.rels', relationships),
            ('word/afchunk.html', b'<html><body><p>Embedded chunk.</p></body></html>'),
        ],
        document_attributes=(
            ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
        ),
    )

    with pytest.raises(DocumentParseError, match='altChunk'):
        parse_text_document('source.docx', content, document_id='book')


def test_docx_nested_tables_keep_content_and_table_identity() -> None:
    nested = (
        '<w:tbl>'
        f'<w:tr>{_docx_table_row(("Inner A", "Inner B"))}</w:tr>'
        f'<w:tr>{_docx_table_row(("Inner C", "Inner D"))}</w:tr>'
        '</w:tbl>'
    )
    body_xml = (
        '<w:tbl>'
        '<w:tr><w:tc>'
        f'{_docx_paragraph("Outer one")}{nested}{_docx_paragraph("Outer tail")}'
        f'</w:tc><w:tc>{_docx_paragraph("Outer two")}</w:tc></w:tr>'
        f'<w:tr>{_docx_table_row(("Outer three", "Outer four"))}</w:tr>'
        '</w:tbl>'
    )

    parsed = parse_text_document('source.docx', _docx_with_body(body_xml), document_id='book')

    assert [
        (block.text, block.locator.table_index, block.locator.row_index)
        for block in parsed.source_blocks
    ] == [
        ('Outer one / Outer tail | Outer two', 0, 0),
        ('Inner A | Inner B', 1, 0),
        ('Inner C | Inner D', 1, 1),
        ('Outer three | Outer four', 0, 1),
    ]
    assert 'Inner A' not in parsed.source_blocks[0].text


def test_docx_deeply_nested_tables_keep_identity_without_recursion() -> None:
    depth = 3000
    nested = f'<w:tbl><w:tr>{_docx_table_row(("Deepest cell",))}</w:tr></w:tbl>'
    for _ in range(depth):
        nested = f'<w:tbl><w:tr><w:tc>{nested}</w:tc></w:tr></w:tbl>'

    parsed = parse_text_document('source.docx', _docx_with_body(nested), document_id='book')

    assert [
        (block.text, block.locator.table_index, block.locator.row_index)
        for block in parsed.source_blocks
    ] == [('Deepest cell', depth, 0)]


def test_docx_deeply_nested_cell_wrappers_keep_content_without_recursion() -> None:
    depth = 1500
    paragraph = (
        '<w:p>'
        + '<w:customXml>' * depth
        + '<w:r><w:t>Wrapped text</w:t></w:r>'
        + '</w:customXml>' * depth
        + '</w:p>'
    )
    nested = f'<w:tbl><w:tr>{_docx_table_row(("Nested", "Cell"))}</w:tr></w:tbl>'
    cell_content = paragraph + nested
    for _ in range(depth):
        cell_content = f'<w:customXml>{cell_content}</w:customXml>'
    body_xml = f'<w:tbl><w:tr><w:tc>{cell_content}</w:tc></w:tr></w:tbl>'

    parsed = parse_text_document('source.docx', _docx_with_body(body_xml), document_id='book')

    assert [
        (block.text, block.locator.table_index, block.locator.row_index)
        for block in parsed.source_blocks
    ] == [
        ('Wrapped text', 0, 0),
        ('Nested | Cell', 1, 0),
    ]


def test_docx_table_headers_require_word_header_marker() -> None:
    marked = (
        '<w:tbl>'
        f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{_docx_table_row(("Unit", "Role"))}</w:tr>'
        f'<w:tr>{_docx_table_row(("Alpha", "Escort"))}</w:tr>'
        '</w:tbl>'
    )
    unmarked = (
        '<w:tbl>'
        f'<w:tr>{_docx_table_row(("Unit", "Role"))}</w:tr>'
        f'<w:tr>{_docx_table_row(("Alpha", "Escort"))}</w:tr>'
        '</w:tbl>'
    )
    disabled = (
        '<w:tbl>'
        f'<w:tr><w:trPr><w:tblHeader w:val="0"/></w:trPr>'
        f'{_docx_table_row(("Unit", "Role"))}</w:tr>'
        f'<w:tr>{_docx_table_row(("Alpha", "Escort"))}</w:tr>'
        '</w:tbl>'
    )

    parsed = parse_text_document(
        'source.docx', _docx_with_body(marked + unmarked + disabled), document_id='book'
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Unit | Role',
        'Unit: Alpha | Role: Escort',
        'Unit | Role',
        'Alpha | Escort',
        'Unit | Role',
        'Alpha | Escort',
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [0, 0, 1, 1, 2, 2]
    assert [block.locator.row_index for block in parsed.source_blocks] == [0, 1, 0, 1, 0, 1]


def test_docx_preserves_source_order_and_provenance_across_new_structures() -> None:
    nested = f'<w:tbl><w:tr>{_docx_table_row(("Inner", "Row"))}</w:tr></w:tbl>'
    body_xml = ''.join(
        [
            _docx_paragraph('Lead paragraph.'),
            '<w:tbl>',
            f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{_docx_table_row(("Key", "Value"))}</w:tr>',
            f'<w:tr><w:tc>{_docx_paragraph("Outer")}{nested}</w:tc>'
            f'<w:tc>{_docx_paragraph("Cell")}</w:tc></w:tr>',
            '</w:tbl>',
            _docx_paragraph('Trailing paragraph.'),
        ]
    )
    comments = _docx_part_xml(
        'comments', f'<w:comment w:id="0">{_docx_paragraph("Note.")}</w:comment>'
    )
    content = _docx_package_with_parts(body_xml, [('word/comments.xml', comments)])

    parsed = parse_text_document('source.docx', content, document_id='book')

    assert [block.text for block in parsed.source_blocks] == [
        'Lead paragraph.',
        'Key | Value',
        'Key: Outer | Value: Cell',
        'Inner | Row',
        'Trailing paragraph.',
        'Note.',
    ]
    assert [block.sequence for block in parsed.source_blocks] == list(range(6))
    assert all(
        block.locator.block_start == block.locator.block_end == block.sequence
        for block in parsed.source_blocks
    )
    assert [
        (block.locator.part_path, block.locator.part_role) for block in parsed.source_blocks
    ] == [
        (None, None),
        (None, None),
        (None, None),
        (None, None),
        (None, None),
        ('word/comments.xml', 'comment'),
    ]
    assert [block.locator.table_index for block in parsed.source_blocks] == [
        None,
        0,
        0,
        1,
        None,
        None,
    ]


def test_markdown_heading_jumps_pop_siblings_and_deeper_ancestors() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""### Deep
Deep paragraph.

## Mid
- Mid item

| Entity | Relation |
| --- | --- |
| Alpha | Beta |

#### Mid grandchild
Grandchild paragraph.

### Mid child
Child paragraph.

## Mid sibling
Sibling paragraph.

#### Skipped deep
Skipped paragraph.

### Late child
Late paragraph.
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Deep', ('Deep',)),
        ('paragraph', 'Deep paragraph.', ('Deep',)),
        ('heading', 'Mid', ('Mid',)),
        ('list_item', '- Mid item', ('Mid',)),
        ('table_row', 'Entity | Relation', ('Mid',)),
        ('table_row', 'Entity: Alpha | Relation: Beta', ('Mid',)),
        ('heading', 'Mid grandchild', ('Mid', 'Mid grandchild')),
        ('paragraph', 'Grandchild paragraph.', ('Mid', 'Mid grandchild')),
        ('heading', 'Mid child', ('Mid', 'Mid child')),
        ('paragraph', 'Child paragraph.', ('Mid', 'Mid child')),
        ('heading', 'Mid sibling', ('Mid sibling',)),
        ('paragraph', 'Sibling paragraph.', ('Mid sibling',)),
        ('heading', 'Skipped deep', ('Mid sibling', 'Skipped deep')),
        ('paragraph', 'Skipped paragraph.', ('Mid sibling', 'Skipped deep')),
        ('heading', 'Late child', ('Mid sibling', 'Late child')),
        ('paragraph', 'Late paragraph.', ('Mid sibling', 'Late child')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )
    table_rows = parsed.source_blocks[4:6]
    assert [block.locator.table_index for block in table_rows] == [0, 0]
    assert [block.locator.row_index for block in table_rows] == [0, 1]


def test_markdown_setext_headings_update_sections_and_block_local_offsets() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""Fleet Overview
==============

Opening paragraph.

[Operations](https://example.test)
----------------------------------

- Alpha acts.

### Detail
Detail paragraph.
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Fleet Overview', ('Fleet Overview',)),
        ('paragraph', 'Opening paragraph.', ('Fleet Overview',)),
        ('heading', 'Operations', ('Fleet Overview', 'Operations')),
        ('list_item', '- Alpha acts.', ('Fleet Overview', 'Operations')),
        ('heading', 'Detail', ('Fleet Overview', 'Operations', 'Detail')),
        ('paragraph', 'Detail paragraph.', ('Fleet Overview', 'Operations', 'Detail')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_frontmatter_is_structured_metadata_not_a_setext_heading() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""---
title: Fleet Overview
tags:
  - alpha
  - beta
---

# Body
Body paragraph.
""",
        document_id='book',
    )

    assert parsed.parser_version == 'markdown-structure-v4'
    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('paragraph', 'title: Fleet Overview', ()),
        ('paragraph', 'tags:', ()),
        ('paragraph', '- alpha', ()),
        ('paragraph', '- beta', ()),
        ('heading', 'Body', ('Body',)),
        ('paragraph', 'Body paragraph.', ('Body',)),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_unterminated_frontmatter_stays_literal_text() -> None:
    parsed = parse_text_document(
        'source.md',
        b'---\ntitle: Fleet\n',
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', '---\ntitle: Fleet'),
    ]


def test_markdown_reference_links_use_display_text_and_drop_definitions() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Guide
Read [the guide][docs], [docs], [collapsed][] and ![badge][img].
Undefined [missing][nope] stays literal.

[docs]: https://example.test/docs "Docs"
[COLLAPSED]: /collapsed
[img]: badge.png

```text
[docs]: literal inside code
```
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('heading', 'Guide'),
        (
            'paragraph',
            'Read the guide, docs, collapsed and badge.\nUndefined [missing][nope] stays literal.',
        ),
        ('code_block', '[docs]: literal inside code'),
    ]


def test_markdown_reference_definition_continuing_a_paragraph_stays_text() -> None:
    parsed = parse_text_document(
        'source.md',
        b'Closing paragraph.\n[inline]: stays text\n',
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Closing paragraph.\n[inline]: stays text'),
    ]


def test_markdown_footnotes_normalize_markers_and_keep_note_text() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""Body[^1] and[^note].

[^1]: First note.
[^note]: Second note
    continued line.
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Body[1] and[note].'),
        ('paragraph', '[1] First note.'),
        ('paragraph', '[note] Second note\ncontinued line.'),
    ]


def test_markdown_embedded_html_keeps_text_and_drops_tags_comments_and_scripts() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""<div class="wrapper">Alpha <span>Beta</span></div>

Alpha<br>Beta

<!-- hidden comment -->

<script>secret()</script>Visible text.

Visit <https://example.test> and <user@example.test>.
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Alpha Beta'),
        ('paragraph', 'Alpha Beta'),
        ('paragraph', 'Visible text.'),
        ('paragraph', 'Visit <https://example.test> and <user@example.test>.'),
    ]


def test_markdown_self_closing_script_and_style_tags_still_drop_their_bodies() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""<script/>secret()</script>Visible text.

<style/>.hidden { display: none }</style>Styled text.

Alpha<br/>Beta

Keep `<script/>literal()</script>` and <https://example.test>.
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Visible text.'),
        ('paragraph', 'Styled text.'),
        ('paragraph', 'Alpha Beta'),
        ('paragraph', 'Keep `<script/>literal()</script>` and <https://example.test>.'),
    ]


def test_markdown_adjacent_ignored_html_blocks_keep_only_visible_text() -> None:
    source = (
        ''.join(f'<script>hidden{i}()</script>' for i in range(12))
        + ''.join(f'<style>.hidden{i} {{ color: red }}</style>' for i in range(12))
        + 'Visible text.'
    )
    parsed = parse_text_document('source.md', source.encode(), document_id='book')

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Visible text.'),
    ]
    assert parsed.source_blocks[0].locator.char_start == 0
    assert parsed.source_blocks[0].locator.char_end == len('Visible text.')


def test_markdown_block_quotes_normalize_markers_and_keep_code_literal() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""> Quoted [Alpha](https://example.test)
> continues here.
>
> Second quoted paragraph.

```text
> literal quote
[not a link](https://example.test)
Title
=====
# Not heading
```

<div data-link="[raw](https://example.test)">Raw <span>HTML</span></div>
""",
        document_id='book',
    )

    assert [(block.block_type, block.text) for block in parsed.source_blocks] == [
        ('paragraph', 'Quoted Alpha\ncontinues here.'),
        ('paragraph', 'Second quoted paragraph.'),
        (
            'code_block',
            '> literal quote\n[not a link](https://example.test)\nTitle\n=====\n# Not heading',
        ),
        ('paragraph', 'Raw HTML'),
    ]
    assert all(
        block.locator.char_start == 0 and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_links_and_images_use_display_text_and_alt_text() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# [Fleet](https://example.test) C#

Read [the [nested] guide](https://example.test/a_(b) "Title") and ![diagram alt](chart.png).
Escaped \\[not a link](https://example.test) and `[code](https://example.test)`.
[![badge alt](badge.png)](https://example.test)

| Asset | Note |
| --- | --- |
| [Alpha](https://example.test) | ![alt text](image.png) |
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Fleet C#', ('Fleet C#',)),
        (
            'paragraph',
            (
                'Read the [nested] guide and diagram alt.\n'
                'Escaped \\[not a link](https://example.test) '
                'and `[code](https://example.test)`.\n'
                'badge alt'
            ),
            ('Fleet C#',),
        ),
        ('table_row', 'Asset | Note', ('Fleet C#',)),
        ('table_row', 'Asset: Alpha | Note: alt text', ('Fleet C#',)),
    ]
    assert parsed.source_blocks[2].locator.table_index == 0
    assert parsed.source_blocks[2].locator.row_index == 0
    assert parsed.source_blocks[3].locator.table_index == 0
    assert parsed.source_blocks[3].locator.row_index == 1
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_list_continuation_paragraphs_stay_with_list_items() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Operations

- Alpha acts
  and reports readiness.
- Beta follows.

  Second paragraph for Beta.

1. Gamma escorts
Delta observes.

Closing paragraph.
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Operations', ('Operations',)),
        ('list_item', '- Alpha acts\n  and reports readiness.', ('Operations',)),
        ('list_item', '- Beta follows.\n  Second paragraph for Beta.', ('Operations',)),
        ('list_item', '1. Gamma escorts\nDelta observes.', ('Operations',)),
        ('paragraph', 'Closing paragraph.', ('Operations',)),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_headings_preserve_literal_trailing_hashes() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# C#
## F# ##
### Language C#
####### Not a heading
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'C#', ('C#',)),
        ('heading', 'F#', ('C#', 'F#')),
        ('heading', 'Language C#', ('C#', 'F#', 'Language C#')),
        ('paragraph', '####### Not a heading', ('C#', 'F#', 'Language C#')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_fidelity_blocks_preserve_chunk_locator_contract() -> None:
    source = (
        'Fleet Overview\n'
        '==============\n\n'
        '> Quoted [Alpha](https://example.test).\n\n'
        '- Alpha acts\n'
        '  and reports readiness.\n\n'
        '## C# Notes\n'
        '[Guide](https://example.test) and ![diagram](chart.png).\n\n'
        '| Asset | Note |\n'
        '| --- | --- |\n'
        '| Alpha | ready |\n\n'
        '```text\n'
        '# literal [link](https://example.test)\n'
        '```\n\n' + ('Verification paragraph sentence. ' * 20)
    ).encode()
    original = bytes(source)
    parsed = parse_text_document('book.md', source, document_id='book')

    assert source == original
    assert parsed.parser_version == 'markdown-structure-v4'
    blocks = list(parsed.source_blocks)
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in blocks
    )

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) > 1
    blocks_by_sequence = {block.sequence: block for block in blocks}
    recovered_by_type: dict[str, list[str]] = {}
    for chunk in chunks:
        assert chunk.parser_version == parsed.parser_version
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.char_start is not None and locator.char_end is not None
            relative_start = locator.char_start - block.locator.char_start
            relative_end = locator.char_end - block.locator.char_start
            assert 0 <= relative_start <= relative_end <= len(block.text)
            recovered = block.text[relative_start:relative_end]
            assert recovered
            if locator.kind == 'heading':
                assert block.block_type == 'heading'
                assert recovered == block.text
            else:
                assert recovered in chunk.text
            recovered_by_type.setdefault(locator.kind, []).append(recovered)

    assert any('Quoted Alpha.' in fragment for fragment in recovered_by_type['paragraph'])
    assert any('and reports readiness.' in fragment for fragment in recovered_by_type['list_item'])
    assert any('Guide and diagram.' in fragment for fragment in recovered_by_type['paragraph'])
    assert any(
        'Asset: Alpha | Note: ready' in fragment for fragment in recovered_by_type['table_row']
    )
    assert any('C# Notes' in fragment for fragment in recovered_by_type['heading'])
    assert any(
        locator.section_path == ('Fleet Overview', 'C# Notes')
        for chunk in chunks
        for locator in chunk.source_locators
    )


def test_markdown_unclosed_blockquote_fence_ends_at_quote_boundary() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Outer Section

> ```text
> # quoted heading literal
> quoted code line
## After Quote
After quote prose.
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Outer Section', ('Outer Section',)),
        ('code_block', '# quoted heading literal\nquoted code line', ('Outer Section',)),
        ('heading', 'After Quote', ('Outer Section', 'After Quote')),
        ('paragraph', 'After quote prose.', ('Outer Section', 'After Quote')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_blockquote_fence_closers_match_marker_type_length_and_whitespace() -> None:
    source = (
        b'> ~~~text\n'
        b'> # literal heading\n'
        b'> ``` not a closer\n'
        b'> ~~~ extra\n'
        b'> ~~\n'
        b'> ~~~~   \n'
        b'> Quoted paragraph after fence.\n'
        b'\n'
        b'Unquoted paragraph.\n'
    )
    parsed = parse_text_document('source.md', source, document_id='book')

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        (
            'code_block',
            '# literal heading\n``` not a closer\n~~~ extra\n~~',
            (),
        ),
        ('paragraph', 'Quoted paragraph after fence.', ()),
        ('paragraph', 'Unquoted paragraph.', ()),
    ]


def test_markdown_blockquote_headings_restore_outer_outline_on_exit() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""# Outer Section

Paragraph before quote.

> ## Quoted ATX
> Quoted ATX body.
>
> Quoted Setext
> -------------
> Quoted Setext body.

Paragraph after quote.

## Next Outer
Next outer body.

> # Quoted Top
> Quoted top body.

Final paragraph.
""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Outer Section', ('Outer Section',)),
        ('paragraph', 'Paragraph before quote.', ('Outer Section',)),
        ('heading', 'Quoted ATX', ('Outer Section', 'Quoted ATX')),
        ('paragraph', 'Quoted ATX body.', ('Outer Section', 'Quoted ATX')),
        ('heading', 'Quoted Setext', ('Outer Section', 'Quoted Setext')),
        ('paragraph', 'Quoted Setext body.', ('Outer Section', 'Quoted Setext')),
        ('paragraph', 'Paragraph after quote.', ('Outer Section',)),
        ('heading', 'Next Outer', ('Outer Section', 'Next Outer')),
        ('paragraph', 'Next outer body.', ('Outer Section', 'Next Outer')),
        ('heading', 'Quoted Top', ('Quoted Top',)),
        ('paragraph', 'Quoted top body.', ('Quoted Top',)),
        ('paragraph', 'Final paragraph.', ('Outer Section', 'Next Outer')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_inline_code_spans_match_exact_backtick_runs() -> None:
    parsed = parse_text_document(
        'source.md',
        b"""Inline `alpha ``` [kept](https://example.test) beta` stays literal.

[Code `alpha ``` [inner](https://example.test) beta` label](https://example.test/outer) normalizes the outer label.

Unmatched [ bracket and [linked](https://example.test) text.
""",
        document_id='book',
    )

    assert [block.text for block in parsed.source_blocks] == [
        'Inline `alpha ``` [kept](https://example.test) beta` stays literal.',
        'Code `alpha ``` [inner](https://example.test) beta` label normalizes the outer label.',
        'Unmatched [ bracket and linked text.',
    ]


def test_markdown_inline_unfinished_markup_stays_literal_with_later_links() -> None:
    source = (
        b'# Inline fidelity\n\n'
        b'Unfinished [draft](https://example.test and later [Guide](https://guide.test).\n\n'
        b'Unfinished <span title="still open and later [Notes](https://notes.test).\n\n'
        b'Kept `[code](https://example.test)` and '
        b'<span data-note="[literal](https://example.test)">text</span>.\n'
    )
    original = bytes(source)
    parsed = parse_text_document('source.md', source, document_id='book')

    assert source == original
    assert parsed.parser_version == 'markdown-structure-v4'
    assert [block.block_type for block in parsed.source_blocks] == [
        'heading',
        'paragraph',
        'paragraph',
        'paragraph',
    ]
    assert [block.text for block in parsed.source_blocks] == [
        'Inline fidelity',
        'Unfinished [draft](https://example.test and later Guide.',
        'Unfinished <span title="still open and later Notes.',
        ('Kept `[code](https://example.test)` and text.'),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )


def test_markdown_inline_benign_prose_skips_inline_lookaheads(monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise AssertionError('benign prose should not scan inline syntax')

    monkeypatch.setattr(document_formats, '_markdown_code_span_closers', fail)
    monkeypatch.setattr(document_formats, '_markdown_html_tag_end', fail)
    monkeypatch.setattr(document_formats, '_markdown_link_destination_end', fail)

    text = (
        'Ordinary prose includes parentheses (), square brackets [note], '
        'an angle bracket < comparison, and unicode café — done.'
    )
    parsed = parse_text_document('source.md', (text + '\n').encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [text]
    assert parsed.parser_version == 'markdown-structure-v4'
    block = parsed.source_blocks[0]
    assert block.locator.char_start == 0
    assert block.locator.char_end == len(text)


def test_markdown_inline_prose_around_valid_link_preserves_text_and_locator() -> None:
    prose = 'Plain prose sentence with punctuation, numbers 123, and unicode café. '
    source = f'{prose}See [Guide](https://example.test) for details.\n'.encode()
    parsed = parse_text_document('source.md', source, document_id='book')

    expected = f'{prose}See Guide for details.'
    assert [block.text for block in parsed.source_blocks] == [expected]
    assert parsed.parser_version == 'markdown-structure-v4'
    block = parsed.source_blocks[0]
    assert block.locator.char_start == 0
    assert block.locator.char_end == len(expected)
    assert block.locator.section_path == ()


def test_markdown_inline_budget_exhaustion_preserves_literal_markup(monkeypatch) -> None:
    monkeypatch.setattr(document_formats, '_MARKDOWN_INLINE_SCAN_FACTOR', 0)
    monkeypatch.setattr(document_formats, '_MARKDOWN_INLINE_MIN_SCAN_BUDGET', 1)
    text = 'Before <unfinished and [link](https://example.test)'

    parsed = parse_text_document('source.md', (text + '\n').encode(), document_id='book')

    assert [block.text for block in parsed.source_blocks] == [text]
    assert parsed.parser_version == 'markdown-structure-v4'


def test_html_heading_jumps_pop_siblings_and_deeper_ancestors() -> None:
    parsed = parse_text_document(
        'source.html',
        b"""<h3>Deep</h3><p>Deep paragraph.</p>
        <h2>Mid</h2><ul><li>Mid item</li></ul>
        <table><tr><th>Entity</th><th>Relation</th></tr>
        <tr><td>Alpha</td><td>Beta</td></tr></table>
        <h4>Mid grandchild</h4><p>Grandchild paragraph.</p>
        <h3>Mid child</h3><p>Child paragraph.</p>
        <h2>Mid sibling</h2><p>Sibling paragraph.</p>
        <h4>Skipped deep</h4><p>Skipped paragraph.</p>
        <h3>Late child</h3><p>Late paragraph.</p>""",
        document_id='book',
    )

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Deep', ('Deep',)),
        ('paragraph', 'Deep paragraph.', ('Deep',)),
        ('heading', 'Mid', ('Mid',)),
        ('list_item', 'Mid item', ('Mid',)),
        ('table_row', 'Entity | Relation', ('Mid',)),
        ('table_row', 'Entity: Alpha | Relation: Beta', ('Mid',)),
        ('heading', 'Mid grandchild', ('Mid', 'Mid grandchild')),
        ('paragraph', 'Grandchild paragraph.', ('Mid', 'Mid grandchild')),
        ('heading', 'Mid child', ('Mid', 'Mid child')),
        ('paragraph', 'Child paragraph.', ('Mid', 'Mid child')),
        ('heading', 'Mid sibling', ('Mid sibling',)),
        ('paragraph', 'Sibling paragraph.', ('Mid sibling',)),
        ('heading', 'Skipped deep', ('Mid sibling', 'Skipped deep')),
        ('paragraph', 'Skipped paragraph.', ('Mid sibling', 'Skipped deep')),
        ('heading', 'Late child', ('Mid sibling', 'Late child')),
        ('paragraph', 'Late paragraph.', ('Mid sibling', 'Late child')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )
    table_rows = parsed.source_blocks[4:6]
    assert [block.locator.table_index for block in table_rows] == [0, 0]
    assert [block.locator.row_index for block in table_rows] == [0, 1]


def test_docx_heading_jumps_pop_siblings_and_deeper_ancestors() -> None:
    body_xml = ''.join(
        [
            _docx_paragraph('Deep', style='Heading3'),
            _docx_paragraph('Deep paragraph.'),
            _docx_paragraph('Mid', style='Heading2'),
            _docx_paragraph('Mid item', style='ListParagraph'),
            _docx_table(('Entity', 'Relation'), ('Alpha', 'Beta')),
            _docx_paragraph('Mid grandchild', style='Heading4'),
            _docx_paragraph('Grandchild paragraph.'),
            _docx_paragraph('Mid child', style='Heading3'),
            _docx_paragraph('Child paragraph.'),
            _docx_paragraph('Mid sibling', style='Heading2'),
            _docx_paragraph('Sibling paragraph.'),
            _docx_paragraph('Skipped deep', outline_level=3),
            _docx_paragraph('Skipped paragraph.'),
            _docx_paragraph('Late child', style='Heading3'),
            _docx_paragraph('Late paragraph.'),
        ]
    )
    parsed = parse_text_document('source.docx', _docx_with_body(body_xml), document_id='book')

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Deep', ('Deep',)),
        ('paragraph', 'Deep paragraph.', ('Deep',)),
        ('heading', 'Mid', ('Mid',)),
        ('list_item', 'Mid item', ('Mid',)),
        ('table_row', 'Entity | Relation', ('Mid',)),
        ('table_row', 'Entity: Alpha | Relation: Beta', ('Mid',)),
        ('heading', 'Mid grandchild', ('Mid', 'Mid grandchild')),
        ('paragraph', 'Grandchild paragraph.', ('Mid', 'Mid grandchild')),
        ('heading', 'Mid child', ('Mid', 'Mid child')),
        ('paragraph', 'Child paragraph.', ('Mid', 'Mid child')),
        ('heading', 'Mid sibling', ('Mid sibling',)),
        ('paragraph', 'Sibling paragraph.', ('Mid sibling',)),
        ('heading', 'Skipped deep', ('Mid sibling', 'Skipped deep')),
        ('paragraph', 'Skipped paragraph.', ('Mid sibling', 'Skipped deep')),
        ('heading', 'Late child', ('Mid sibling', 'Late child')),
        ('paragraph', 'Late paragraph.', ('Mid sibling', 'Late child')),
    ]
    assert all(
        block.locator.section_path == block.section_path
        and block.locator.char_start == 0
        and block.locator.char_end == len(block.text)
        for block in parsed.source_blocks
    )
    table_rows = parsed.source_blocks[4:6]
    assert [block.locator.table_index for block in table_rows] == [0, 0]
    assert [block.locator.row_index for block in table_rows] == [0, 1]


@pytest.mark.parametrize(
    ('file_name', 'content'),
    [
        (
            'source.md',
            b"""### Deep
Deep section body.

## Mid
Mid section body.

### Mid child
Child body.
""",
        ),
        (
            'source.html',
            b'<h3>Deep</h3><p>Deep section body.</p>'
            b'<h2>Mid</h2><p>Mid section body.</p>'
            b'<h3>Mid child</h3><p>Child body.</p>',
        ),
        (
            'source.docx',
            _docx_with_body(
                ''.join(
                    [
                        _docx_paragraph('Deep', style='Heading3'),
                        _docx_paragraph('Deep section body.'),
                        _docx_paragraph('Mid', style='Heading2'),
                        _docx_paragraph('Mid section body.'),
                        _docx_paragraph('Mid child', style='Heading3'),
                        _docx_paragraph('Child body.'),
                    ]
                )
            ),
        ),
    ],
    ids=['markdown', 'html', 'docx'],
)
def test_heading_jump_chunks_retain_actual_section_and_source_paths(
    file_name: str, content: bytes
) -> None:
    parsed = parse_text_document(file_name, content, document_id='book')
    blocks = list(parsed.source_blocks)
    assert [(block.text, block.section_path) for block in blocks] == [
        ('Deep', ('Deep',)),
        ('Deep section body.', ('Deep',)),
        ('Mid', ('Mid',)),
        ('Mid section body.', ('Mid',)),
        ('Mid child', ('Mid', 'Mid child')),
        ('Child body.', ('Mid', 'Mid child')),
    ]

    chunks = chunk_source_blocks(
        blocks,
        scope=CorpusScope(corpus_id='corpus', group_id='group', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert [chunk.section_path for chunk in chunks] == [('Deep',), ('Mid',)]
    assert chunks[0].text.startswith('Deep\n')
    assert chunks[1].text.startswith('Mid\n')
    assert 'Deep / Mid' not in chunks[1].text
    blocks_by_sequence = {block.sequence: block for block in blocks}
    assert {
        locator.section_path for locator in chunks[0].source_locators if locator.section_path
    } == {('Deep',)}
    assert {
        locator.section_path for locator in chunks[1].source_locators if locator.section_path
    } == {('Mid',), ('Mid', 'Mid child')}
    for chunk in chunks:
        for locator in chunk.source_locators:
            assert locator.block_start is not None
            block = blocks_by_sequence[locator.block_start]
            assert locator.section_path == block.section_path
            assert locator.char_start is not None and locator.char_end is not None
            assert 0 <= locator.char_start <= locator.char_end <= len(block.text)


def test_docx_heading_styles_require_supported_paragraph_style_names() -> None:
    body_xml = ''.join(
        [
            _docx_paragraph('Chapter', style='Heading1'),
            _docx_paragraph('Character style body.', style='Heading1Char'),
            _docx_paragraph('Suffix body.', style='Heading1Extra'),
            _docx_paragraph('Prefixed body.', style='NotHeading1'),
            _docx_paragraph('Out of range body.', style='Heading10'),
            _docx_paragraph('Zero body.', style='Heading0'),
            _docx_paragraph('Subheading', style='Heading 2'),
            _docx_paragraph('Section body.', style='Heading1Char'),
        ]
    )

    parsed = parse_text_document('source.docx', _docx_with_body(body_xml), document_id='book')

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Chapter', ('Chapter',)),
        ('paragraph', 'Character style body.', ('Chapter',)),
        ('paragraph', 'Suffix body.', ('Chapter',)),
        ('paragraph', 'Prefixed body.', ('Chapter',)),
        ('paragraph', 'Out of range body.', ('Chapter',)),
        ('paragraph', 'Zero body.', ('Chapter',)),
        ('heading', 'Subheading', ('Chapter', 'Subheading')),
        ('paragraph', 'Section body.', ('Chapter', 'Subheading')),
    ]


@pytest.mark.parametrize('level', range(1, 10))
def test_docx_heading_styles_accept_levels_one_through_nine(level: int) -> None:
    parsed = parse_text_document(
        'source.docx',
        _docx_with_body(_docx_paragraph(f'Title {level}', style=f'Heading{level}')),
        document_id='book',
    )

    block = parsed.source_blocks[0]
    assert block.block_type == 'heading'
    assert block.section_path == (f'Title {level}',)


def test_docx_outline_levels_map_zero_to_eight_and_ignore_body_or_invalid_values() -> None:
    bad_outline = (
        '<w:p><w:pPr><w:outlineLvl w:val="bad"/></w:pPr>'
        '<w:r><w:t>Outline bad text.</w:t></w:r></w:p>'
    )
    missing_outline = (
        '<w:p><w:pPr><w:outlineLvl/></w:pPr><w:r><w:t>Missing outline value.</w:t></w:r></w:p>'
    )
    body_xml = ''.join(
        [
            _docx_paragraph('Outline one', outline_level=0),
            _docx_paragraph('Outline one body.'),
            _docx_paragraph('Outline two', outline_level=1),
            _docx_paragraph('Outline nine', outline_level=8),
            _docx_paragraph('Outline body nine', outline_level=9),
            _docx_paragraph('Outline negative', outline_level=-1),
            _docx_paragraph('Outline too deep', outline_level=10),
            bad_outline,
            missing_outline,
            _docx_paragraph('Next heading', outline_level=0),
            _docx_paragraph('Next body.'),
        ]
    )

    parsed = parse_text_document('source.docx', _docx_with_body(body_xml), document_id='book')

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Outline one', ('Outline one',)),
        ('paragraph', 'Outline one body.', ('Outline one',)),
        ('heading', 'Outline two', ('Outline one', 'Outline two')),
        (
            'heading',
            'Outline nine',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        (
            'paragraph',
            'Outline body nine',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        (
            'paragraph',
            'Outline negative',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        (
            'paragraph',
            'Outline too deep',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        (
            'paragraph',
            'Outline bad text.',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        (
            'paragraph',
            'Missing outline value.',
            ('Outline one', 'Outline two', 'Outline nine'),
        ),
        ('heading', 'Next heading', ('Next heading',)),
        ('paragraph', 'Next body.', ('Next heading',)),
    ]


def test_docx_auxiliary_part_filter_matches_supported_part_path_length() -> None:
    prefix = 'word/header'
    suffix = '.xml'
    max_digits = 200 - len(prefix) - len(suffix)
    accepted_name = f'{prefix}{"1" * max_digits}{suffix}'
    rejected_name = f'{prefix}{"2" * (max_digits + 1)}{suffix}'
    huge_name = f'{prefix}{"9" * 5000}{suffix}'
    assert len(accepted_name) == 200
    assert len(rejected_name) == 201
    content = _docx_package_with_parts(
        _docx_paragraph('Body text.'),
        [
            (accepted_name, _docx_part_xml('hdr', _docx_paragraph('Accepted header.'))),
            (rejected_name, _docx_part_xml('hdr', _docx_paragraph('Rejected header.'))),
            (huge_name, _docx_part_xml('hdr', _docx_paragraph('Huge header.'))),
        ],
    )

    parsed = parse_text_document('source.docx', content, document_id='book')

    assert [
        (block.text, block.locator.part_path, block.locator.part_role)
        for block in parsed.source_blocks
    ] == [
        ('Body text.', None, None),
        ('Accepted header.', accepted_name, 'header'),
    ]


def test_docx_preserves_body_order_and_marks_canonical_auxiliary_parts() -> None:
    body_xml = ''.join(
        [
            _docx_paragraph('Fleet', style='Heading1'),
            _docx_paragraph('Body paragraph.'),
            _docx_paragraph('Body item.', style='ListParagraph'),
            _docx_table(('Unit', 'Role'), ('Alpha', 'Screening')),
        ]
    )
    header_one = _docx_part_xml(
        'hdr',
        ''.join(
            [
                _docx_paragraph('Running title', style='Heading1'),
                _docx_paragraph('Header body.'),
                _docx_table(('Code', 'Meaning'), ('H1', 'Header')),
            ]
        ),
    )
    header_two = _docx_part_xml('hdr', _docx_paragraph('Header two.'))
    header_ten = _docx_part_xml('hdr', _docx_paragraph('Header ten.'))
    footer_one = _docx_part_xml('ftr', _docx_paragraph('Footer note.'))
    footnotes = _docx_part_xml(
        'footnotes',
        ''.join(
            [
                '<w:footnote w:id="-1" w:type="separator"><w:separator/></w:footnote>',
                f'<w:footnote w:id="1">{_docx_paragraph("First footnote.")}</w:footnote>',
                f'<w:footnote w:id="2">{_docx_paragraph("Second footnote.")}</w:footnote>',
            ]
        ),
    )
    endnotes = _docx_part_xml(
        'endnotes',
        f'<w:endnote w:id="1">{_docx_paragraph("Endnote text.")}</w:endnote>',
    )
    content = _docx_package_with_parts(
        body_xml,
        [
            ('word/footer1.xml', footer_one),
            ('word/header10.xml', header_ten),
            ('word/footnotes.xml', footnotes),
            ('word/header2.xml', header_two),
            ('word/endnotes.xml', endnotes),
            ('word/header1.xml', header_one),
        ],
    )

    parsed = parse_text_document('source.docx', content, document_id='book')

    assert [
        (block.block_type, block.text, block.section_path) for block in parsed.source_blocks
    ] == [
        ('heading', 'Fleet', ('Fleet',)),
        ('paragraph', 'Body paragraph.', ('Fleet',)),
        ('list_item', 'Body item.', ('Fleet',)),
        ('table_row', 'Unit | Role', ('Fleet',)),
        ('table_row', 'Unit: Alpha | Role: Screening', ('Fleet',)),
        ('heading', 'Running title', ('Running title',)),
        ('paragraph', 'Header body.', ('Running title',)),
        ('table_row', 'Code | Meaning', ('Running title',)),
        ('table_row', 'Code: H1 | Meaning: Header', ('Running title',)),
        ('paragraph', 'Header two.', ()),
        ('paragraph', 'Header ten.', ()),
        ('paragraph', 'Footer note.', ()),
        ('paragraph', 'First footnote.', ()),
        ('paragraph', 'Second footnote.', ()),
        ('paragraph', 'Endnote text.', ()),
    ]
    expected_parts: list[tuple[str | None, str | None]] = [
        (None, None),
        (None, None),
        (None, None),
        (None, None),
        (None, None),
        ('word/header1.xml', 'header'),
        ('word/header1.xml', 'header'),
        ('word/header1.xml', 'header'),
        ('word/header1.xml', 'header'),
        ('word/header2.xml', 'header'),
        ('word/header10.xml', 'header'),
        ('word/footer1.xml', 'footer'),
        ('word/footnotes.xml', 'footnote'),
        ('word/footnotes.xml', 'footnote'),
        ('word/endnotes.xml', 'endnote'),
    ]
    assert [
        (block.locator.part_path, block.locator.part_role) for block in parsed.source_blocks
    ] == expected_parts
    assert [block.locator.table_index for block in parsed.source_blocks[:5]] == [
        None,
        None,
        None,
        0,
        0,
    ]
    assert [block.locator.table_index for block in parsed.source_blocks[5:9]] == [
        None,
        None,
        1,
        1,
    ]
    for index, block in enumerate(parsed.source_blocks):
        assert block.sequence == index
        assert block.locator.block_start == block.locator.block_end == index
        assert block.locator.char_start == 0
        assert block.locator.char_end == len(block.text)
        assert block.locator.page_start is None and block.locator.page_end is None
        assert block.locator.section_path == block.section_path
        dumped = block.locator.model_dump(mode='json')
        if block.locator.part_path is None:
            assert 'part_path' not in dumped and 'part_role' not in dumped
        else:
            assert dumped['part_path'] == block.locator.part_path
            assert dumped['part_role'] == block.locator.part_role


def test_docx_auxiliary_parts_are_extracted_once_regardless_of_relationship_duplicates() -> None:
    body_xml = (
        '<w:p><w:pPr><w:sectPr>'
        '<w:headerReference w:type="default" r:id="rId1"/>'
        '<w:headerReference w:type="first" r:id="rId1"/>'
        '<w:footerReference w:type="default" r:id="rId2"/>'
        '<w:footerReference w:type="even" r:id="rId2"/>'
        '</w:sectPr></w:pPr>'
        '<w:r><w:t>Body with repeated references.</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Second body.</w:t></w:r>'
        '<w:r><w:footnoteReference w:id="1"/></w:r>'
        '<w:r><w:footnoteReference w:id="1"/></w:r></w:p>'
    )
    rels = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" '
        b'Target="header1.xml"/>'
        b'<Relationship Id="rId1" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" '
        b'Target="header1.xml"/>'
        b'<Relationship Id="rId2" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" '
        b'Target="footer1.xml"/>'
        b'<Relationship Id="rId3" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" '
        b'Target="https://example.invalid/header.xml" TargetMode="External"/>'
        b'<Relationship Id="rId4" '
        b'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" '
        b'Target="../outside.xml"/>'
        b'</Relationships>'
    )
    parts = [
        (
            'word/header1.xml',
            _docx_part_xml('hdr', _docx_paragraph('Header content.')),
        ),
        (
            'word/footer1.xml',
            _docx_part_xml('ftr', _docx_paragraph('Footer content.')),
        ),
        (
            'word/footnotes.xml',
            _docx_part_xml(
                'footnotes',
                f'<w:footnote w:id="1">{_docx_paragraph("Footnote content.")}</w:footnote>',
            ),
        ),
    ]
    attributes = ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    content_with_rels = _docx_package_with_parts(
        body_xml,
        [*parts, ('word/_rels/document.xml.rels', rels)],
        document_attributes=attributes,
    )
    content_without_rels = _docx_package_with_parts(
        body_xml,
        parts,
        document_attributes=attributes,
    )

    parsed_with_rels = parse_text_document('source.docx', content_with_rels, document_id='book')
    parsed_without_rels = parse_text_document(
        'source.docx', content_without_rels, document_id='book'
    )

    assert parsed_with_rels == parsed_without_rels
    assert [
        (block.text, block.locator.part_path, block.locator.part_role)
        for block in parsed_with_rels.source_blocks
    ] == [
        ('Body with repeated references.', None, None),
        ('Second body.', None, None),
        ('Header content.', 'word/header1.xml', 'header'),
        ('Footer content.', 'word/footer1.xml', 'footer'),
        ('Footnote content.', 'word/footnotes.xml', 'footnote'),
    ]


def test_docx_header_only_package_chunks_with_part_provenance_without_pages() -> None:
    content = _docx_package_with_parts(
        '',
        [
            (
                'word/header1.xml',
                _docx_part_xml('hdr', _docx_paragraph('Header only content.')),
            )
        ],
    )
    parsed = parse_text_document('source.docx', content, document_id='book')

    assert len(parsed.source_blocks) == 1
    block = parsed.source_blocks[0]
    assert block.block_type == 'paragraph'
    assert block.text == 'Header only content.'
    assert block.locator.part_path == 'word/header1.xml'
    assert block.locator.part_role == 'header'
    assert block.locator.page_start is None and block.locator.page_end is None

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) == 1
    assert chunks[0].text == 'Header only content.'
    assert chunks[0].page_start is None and chunks[0].page_end is None
    locator = chunks[0].source_locators[0]
    assert locator.part_path == 'word/header1.xml'
    assert locator.part_role == 'header'
    assert locator.block_start == locator.block_end == 0
    assert locator.char_start == 0 and locator.char_end == len('Header only content.')


def test_docx_part_chunks_do_not_merge_or_overlap_across_part_boundaries() -> None:
    content = _docx_package_with_parts(
        _docx_paragraph('Body text.'),
        [
            (
                'word/header1.xml',
                _docx_part_xml('hdr', _docx_paragraph('Header text.')),
            ),
            (
                'word/footer1.xml',
                _docx_part_xml('ftr', _docx_paragraph('Footer text.')),
            ),
            (
                'word/footnotes.xml',
                _docx_part_xml(
                    'footnotes',
                    f'<w:footnote w:id="1">{_docx_paragraph("Footnote text.")}</w:footnote>',
                ),
            ),
        ],
    )
    parsed = parse_text_document('source.docx', content, document_id='book')

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert [chunk.text for chunk in chunks] == [
        'Body text.',
        'Header text.',
        'Footer text.',
        'Footnote text.',
    ]
    expected_parts = [
        (None, None),
        ('word/header1.xml', 'header'),
        ('word/footer1.xml', 'footer'),
        ('word/footnotes.xml', 'footnote'),
    ]
    for chunk, (part_path, part_role) in zip(chunks, expected_parts, strict=True):
        assert chunk.page_start is None and chunk.page_end is None
        assert all(
            locator.part_path == part_path and locator.part_role == part_role
            for locator in chunk.source_locators
        )
        assert all(
            locator.page_start is None and locator.page_end is None
            for locator in chunk.source_locators
        )


def test_docx_orphan_heading_folding_does_not_cross_part_boundaries() -> None:
    content = _docx_package_with_parts(
        '',
        [
            (
                'word/header1.xml',
                _docx_part_xml('hdr', _docx_paragraph('Shared title', style='Heading1')),
            ),
            (
                'word/footer1.xml',
                _docx_part_xml(
                    'ftr',
                    ''.join(
                        [
                            _docx_paragraph('Shared title', style='Heading1'),
                            _docx_paragraph('Footer body.'),
                        ]
                    ),
                ),
            ),
        ],
    )
    parsed = parse_text_document('source.docx', content, document_id='book')

    chunks = chunk_source_blocks(
        list(parsed.source_blocks),
        scope=CorpusScope(corpus_id='corpus', group_id='graph', display_name='Corpus'),
        parser_version=parsed.parser_version,
        max_characters=256,
        overlap_characters=32,
    )

    assert len(chunks) == 1
    assert chunks[0].text == 'Shared title\nFooter body.'
    assert all(
        locator.part_path == 'word/footer1.xml'
        and locator.page_start is None
        and locator.page_end is None
        for locator in chunks[0].source_locators
    )


def test_docx_rejects_unsafe_or_invalid_auxiliary_xml(monkeypatch) -> None:
    unsafe_header = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE w:hdr [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'
    )
    with pytest.raises(DocumentParseError, match='XML declarations'):
        parse_text_document(
            'source.docx',
            _docx_package_with_parts('', [('word/header1.xml', unsafe_header)]),
            document_id='book',
        )

    malformed_header = (
        b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:p><w:r><w:t>Unclosed</w:t></w:r></w:p>'
    )
    with pytest.raises(DocumentParseError, match='header part XML is invalid'):
        parse_text_document(
            'source.docx',
            _docx_package_with_parts('', [('word/header1.xml', malformed_header)]),
            document_id='book',
        )

    wrong_root = _docx_part_xml('ftr', _docx_paragraph('Wrong root.'))
    with pytest.raises(DocumentParseError, match='header part XML root is invalid'):
        parse_text_document(
            'source.docx',
            _docx_package_with_parts('', [('word/header1.xml', wrong_root)]),
            document_id='book',
        )

    oversized_header = _docx_part_xml('hdr', _docx_paragraph('x' * 600))
    monkeypatch.setattr(document_formats, '_DOCX_MAX_XML_BYTES', 512)
    with pytest.raises(DocumentParseError, match='part content is too large'):
        parse_text_document(
            'source.docx',
            _docx_package_with_parts('', [('word/header1.xml', oversized_header)]),
            document_id='book',
        )


def _docx_with_document_xml(document_xml: bytes) -> bytes:
    return _zip_package(
        [
            ('[Content_Types].xml', b'<Types/>'),
            ('word/document.xml', document_xml),
        ]
    )


_DOCX_DTD_DOCUMENT_TEMPLATE = (
    '<?xml version="1.0" encoding="{declared}"?>'
    '<!DOCTYPE w:document [<!ENTITY payload "expanded">]>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    '<w:body><w:p><w:r><w:t>&payload;</w:t></w:r></w:p></w:body></w:document>'
)

_DOCX_BODY_DOCUMENT_TEMPLATE = (
    '<?xml version="1.0" encoding="{declared}"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    '<w:body><w:p><w:r><w:t>UTF-16 body.</w:t></w:r></w:p></w:body></w:document>'
)


@pytest.mark.parametrize(
    ('codec', 'bom', 'declared'),
    [
        ('utf-16', b'', 'UTF-16'),
        ('utf-16-le', b'\xff\xfe', 'UTF-16'),
        ('utf-16-be', b'\xfe\xff', 'UTF-16'),
        ('utf-16-le', b'', 'UTF-16LE'),
        ('utf-16-be', b'', 'UTF-16BE'),
    ],
    ids=[
        'utf-16-bom',
        'utf-16-le-bom',
        'utf-16-be-bom',
        'utf-16-le-declaration',
        'utf-16-be-declaration',
    ],
)
def test_docx_rejects_dtd_and_entity_declarations_in_utf16_xml(
    codec: str, bom: bytes, declared: str
) -> None:
    document_xml = bom + _DOCX_DTD_DOCUMENT_TEMPLATE.format(declared=declared).encode(codec)

    with pytest.raises(DocumentParseError, match='XML declarations'):
        parse_text_document(
            'source.docx', _docx_with_document_xml(document_xml), document_id='book'
        )


@pytest.mark.parametrize(
    ('codec', 'declared'),
    [
        ('utf-16', 'UTF-16'),
        ('utf-16-le', 'UTF-16LE'),
        ('utf-16-be', 'UTF-16BE'),
    ],
)
def test_docx_accepts_utf16_document_xml_without_declarations(codec: str, declared: str) -> None:
    document_xml = _DOCX_BODY_DOCUMENT_TEMPLATE.format(declared=declared).encode(codec)

    parsed = parse_text_document(
        'source.docx', _docx_with_document_xml(document_xml), document_id='book'
    )

    assert [block.text for block in parsed.source_blocks] == ['UTF-16 body.']


@pytest.mark.parametrize(
    ('failure', 'detail'),
    [
        (lzma.LZMAError('Corrupt input data'), 'corrupted'),
        (
            RuntimeError("File 'word/header1.xml' is encrypted, password required for extraction"),
            'encrypted',
        ),
    ],
)
def test_docx_wraps_auxiliary_member_read_failures(monkeypatch, failure, detail) -> None:
    content = _docx_package_with_parts(
        '',
        [
            (
                'word/header1.xml',
                _docx_part_xml('hdr', _docx_paragraph('Header content.')),
            )
        ],
    )
    real_read = ZipFile.read

    def fail_read(self, name, *args, **kwargs):
        if name == 'word/header1.xml':
            raise failure
        return real_read(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, 'read', fail_read)
    with pytest.raises(DocumentParseError, match=detail):
        parse_text_document('source.docx', content, document_id='book')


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


def test_docx_rejects_corrupt_package_and_member_crc() -> None:
    with pytest.raises(DocumentParseError, match='DOCX package is invalid'):
        parse_text_document('source.docx', b'PKnot-a-valid-zip-package', document_id='book')

    document_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>Synthetic paragraph.</w:t></w:r></w:p></w:body>'
        b'</w:document>'
    )
    content = _zip_package(
        [('[Content_Types].xml', b'<Types/>'), ('word/document.xml', document_xml)],
        compression=ZIP_STORED,
    )
    corrupted = content.replace(b'Synthetic paragraph.', b'Synthetic paragraph!', 1)

    assert corrupted != content
    with pytest.raises(DocumentParseError, match='corrupted'):
        parse_text_document('source.docx', corrupted, document_id='book')


def test_docx_rejects_missing_main_document_member() -> None:
    content = _zip_package([('[Content_Types].xml', b'<Types/>')])

    with pytest.raises(DocumentParseError, match='no main document content'):
        parse_text_document('source.docx', content, document_id='book')


def test_docx_rejects_duplicate_member_names() -> None:
    document_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>First copy.</w:t></w:r></w:p></w:body>'
        b'</w:document>'
    )
    second_xml = document_xml.replace(b'First copy.', b'Second copy.')
    header_xml = _docx_part_xml('hdr', _docx_paragraph('Duplicate header.'))
    packages = (
        _zip_package([('word/document.xml', document_xml), ('word/document.xml', second_xml)]),
        _zip_package(
            [
                ('word/document.xml', document_xml),
                ('word/styles.xml', b'<styles/>'),
                ('word/styles.xml', b'<styles />'),
            ]
        ),
        _zip_package(
            [
                ('word/document.xml', document_xml),
                ('word/header1.xml', header_xml),
                ('word/header1.xml', header_xml),
            ]
        ),
    )

    for content in packages:
        with pytest.raises(DocumentParseError, match='duplicate member names'):
            parse_text_document('source.docx', content, document_id='book')


@pytest.mark.parametrize(
    ('failure', 'detail'),
    [
        (BadZipFile('Bad CRC-32 for file'), 'corrupted'),
        (
            UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte'),
            'corrupted',
        ),
        (zlib.error('Error -3 while decompressing data'), 'corrupted'),
        (lzma.LZMAError('Corrupt input data'), 'corrupted'),
        (EOFError(), 'corrupted'),
        (NotImplementedError('compression type 99'), 'unsupported compression'),
        (
            RuntimeError("File 'word/document.xml' is encrypted, password required for extraction"),
            'encrypted',
        ),
        (RuntimeError('synthetic decoder failure'), 'cannot be read'),
    ],
)
def test_docx_wraps_member_read_failures(monkeypatch, failure, detail) -> None:
    def fail_read(self, name):
        raise failure

    monkeypatch.setattr(ZipFile, 'read', fail_read)
    with pytest.raises(DocumentParseError, match=detail):
        parse_text_document('source.docx', _docx_document(), document_id='book')


def test_docx_does_not_mask_infrastructure_errors(monkeypatch) -> None:
    def fail_read(self, name):
        raise OSError('staging volume unavailable')

    monkeypatch.setattr(ZipFile, 'read', fail_read)
    with pytest.raises(OSError, match='staging volume unavailable'):
        parse_text_document('source.docx', _docx_document(), document_id='book')


def test_legacy_doc_rejects_non_ole_and_missing_converter(monkeypatch) -> None:
    with pytest.raises(DocumentParseError, match='legacy Microsoft Office signature'):
        parse_text_document('source.doc', b'not a Word binary file', document_id='book')

    monkeypatch.setattr('business_core.document_formats.shutil.which', lambda _: None)
    with pytest.raises(DocumentParseError, match='antiword is required'):
        parse_text_document(
            'source.doc', bytes.fromhex('D0CF11E0A1B11AE1') + b'content', document_id='book'
        )


def test_legacy_doc_with_no_extractable_text_uses_shared_empty_error(monkeypatch) -> None:
    monkeypatch.setattr(
        'business_core.document_formats.shutil.which', lambda _: '/usr/bin/antiword'
    )
    monkeypatch.setattr(
        document_formats,
        '_run_antiword',
        lambda _executable, _path: (' \t\r\n\u3000'.encode(), b'', 0),
    )

    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document(
            'source.doc', bytes.fromhex('D0CF11E0A1B11AE1') + b'content', document_id='book'
        )

    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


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
            source_blocks=(
                DocumentSourceBlock(
                    block_id='book:custom:0',
                    document_id='book',
                    block_type='paragraph',
                    text='Custom paragraph.',
                    sequence=0,
                    locator=SourceLocator(kind='paragraph', block_start=0, block_end=0),
                ),
            ),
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


def test_custom_adapter_cannot_return_empty_source_blocks(monkeypatch) -> None:
    monkeypatch.setattr(document_formats, 'DOCUMENT_FORMAT_ADAPTERS', {})

    def parse_custom(content: bytes, document_id: str) -> ParsedTextDocument:
        del content, document_id
        return ParsedTextDocument(
            source_format='custom',
            content_type='application/x-custom',
            parser_version='custom-format-v1',
        )

    register_document_format_adapter('.custom', parse_custom)

    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_text_document('source.custom', b'custom content', document_id='book')
    assert str(exc_info.value) == EMPTY_DOCUMENT_ERROR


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
