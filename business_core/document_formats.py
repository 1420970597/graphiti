"""Structure-preserving parsers for non-PDF business documents."""

from __future__ import annotations

import lzma
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Literal, cast
from xml.etree import ElementTree

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from business_core.documents import (
    SOURCE_PART_PATH_MAX_LENGTH,
    DocumentSourceBlock,
    SourceFormat,
    SourceLocator,
)

_DOC_OLE_MAGIC = bytes.fromhex('D0CF11E0A1B11AE1')
_DOCX_MAIN_DOCUMENT = 'word/document.xml'
_DOCX_COMMENTS_PART = 'word/comments.xml'
_DOCX_FOOTNOTES_PART = 'word/footnotes.xml'
_DOCX_ENDNOTES_PART = 'word/endnotes.xml'
_DOCX_HEADER_PART_RE = re.compile(r'word/header([1-9][0-9]*)\.xml')
_DOCX_FOOTER_PART_RE = re.compile(r'word/footer([1-9][0-9]*)\.xml')
_DOCX_HEADING_STYLE_RE = re.compile(r'heading[ \t]*([1-9])', re.IGNORECASE)
_DOCX_MAX_MEMBERS = 2_000
_DOCX_MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
_DOCX_MAX_XML_BYTES = 64 * 1024 * 1024
_DOCX_ENCRYPTED_FLAGS = 0x1 | 0x40
_DocxPartRole = Literal['header', 'footer', 'footnote', 'endnote', 'comment']
_DOC_MAX_INPUT_BYTES = 128 * 1024 * 1024
_DOC_MAX_OUTPUT_BYTES = 32 * 1024 * 1024
_DOC_TIMEOUT_SECONDS = 30
_W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
_NS = {'w': _W_NS}
_BINARY_CONTENT_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b'%PDF-', 'PDF content cannot be parsed as a text document'),
    (b'PK\x03\x04', 'ZIP archive content cannot be parsed as a text document'),
    (b'PK\x01\x02', 'ZIP archive content cannot be parsed as a text document'),
    (b'PK\x05\x06', 'ZIP archive content cannot be parsed as a text document'),
    (b'PK\x07\x08', 'ZIP archive content cannot be parsed as a text document'),
    (_DOC_OLE_MAGIC, 'binary container content cannot be parsed as a text document'),
    (b'\x89PNG\r\n\x1a\n', 'binary content cannot be parsed as a text document'),
    (b'\xff\xd8\xff', 'binary content cannot be parsed as a text document'),
    (b'\x1f\x8b', 'binary content cannot be parsed as a text document'),
    (b'\x7fELF', 'binary content cannot be parsed as a text document'),
)
_GIF_BINARY_SIGNATURES = (b'GIF87a', b'GIF89a')
_TEXT_BOM_PREFIXES: tuple[tuple[bytes, str, int], ...] = (
    (b'\xff\xfe\x00\x00', 'utf-32-le', 4),
    (b'\x00\x00\xfe\xff', 'utf-32-be', 4),
    (b'\xff\xfe', 'utf-16-le', 2),
    (b'\xfe\xff', 'utf-16-be', 2),
    (b'\xef\xbb\xbf', 'utf-8-sig', 3),
)
_HTML_CHARSET_SNIFF_BYTES = 4096
_HTML_CHARSET_ALLOWLIST: dict[str, str] = {
    'utf-8': 'utf-8',
    'utf8': 'utf-8',
    'unicode-1-1-utf-8': 'utf-8',
    'ascii': 'cp1252',
    'us-ascii': 'cp1252',
    'windows-1252': 'cp1252',
    'cp1252': 'cp1252',
    'iso-8859-1': 'cp1252',
    'iso8859-1': 'cp1252',
    'iso_8859-1': 'cp1252',
    'latin1': 'cp1252',
    'latin-1': 'cp1252',
    'l1': 'cp1252',
    'gb18030': 'gb18030',
    'gbk': 'gb18030',
    'gb2312': 'gb18030',
    'chinese': 'gb18030',
    'cp936': 'gb18030',
    'csgb2312': 'gb18030',
    'gb_2312': 'gb18030',
    'gb_2312-80': 'gb18030',
    'iso-ir-58': 'gb18030',
    'ms936': 'gb18030',
    'windows-936': 'gb18030',
    'x-gbk': 'gb18030',
    'euc-cn': 'gb18030',
    'csshiftjis': 'shift_jis',
    'ms_kanji': 'shift_jis',
    'shift-jis': 'shift_jis',
    'shift_jis': 'shift_jis',
    'sjis': 'shift_jis',
    'x-sjis': 'shift_jis',
    'cp932': 'cp932',
    'ms932': 'cp932',
    'windows-31j': 'cp932',
    'euc-jp': 'euc_jp',
    'x-euc-jp': 'euc_jp',
    'cseuckr': 'euc_kr',
    'csksc56011987': 'euc_kr',
    'euc-kr': 'euc_kr',
    'euckr': 'euc_kr',
    'iso-ir-149': 'euc_kr',
    'korean': 'euc_kr',
    'ks_c_5601': 'euc_kr',
    'ks_c_5601-1987': 'euc_kr',
    'ks_c_5601-1989': 'euc_kr',
    'ksc5601': 'euc_kr',
    'ksc_5601': 'euc_kr',
    'cp949': 'cp949',
    'uhc': 'cp949',
    'windows-949': 'cp949',
    'big5': 'big5',
    'big-5': 'big5',
    'cn-big5': 'big5',
    'csbig5': 'big5',
    'x-x-big5': 'big5',
    'cp950': 'cp950',
    'windows-950': 'cp950',
}
_HTML_CONTENT_CHARSET_RE = re.compile(
    r"""charset\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s;"']+))""",
    re.IGNORECASE,
)


class _HeadingOutline:
    """Track actual heading levels so section paths contain encountered ancestors only."""

    def __init__(self) -> None:
        self._entries: list[tuple[int, str]] = []

    def push(self, level: int, title: str) -> None:
        if level < 1 or level > 9:
            return
        while self._entries and self._entries[-1][0] >= level:
            self._entries.pop()
        self._entries.append((level, title))

    def section_path(self) -> tuple[str, ...]:
        return tuple(title for _, title in self._entries)

    def snapshot(self) -> tuple[tuple[int, str], ...]:
        return tuple(self._entries)

    def restore(self, snapshot: tuple[tuple[int, str], ...]) -> None:
        self._entries = list(snapshot)


class ParsedTextDocument(BaseModel):
    """Parsed non-PDF content with block-based provenance locations.

    Character offsets in source locators follow the adapter's coordinate contract:
    raw document-relative offsets for plain text and legacy DOC where each block
    text is an exact slice of the decoded source, and normalized block-local offsets
    (``char_start=0``, ``char_end=len(block.text)``) for HTML, DOCX and Markdown where
    markup, inline whitespace or table/code formatting is normalized. Document order
    and structure remain in the block sequence and structural locator fields.
    """

    model_config = ConfigDict(frozen=True)

    source_format: SourceFormat
    content_type: str
    text_encoding: str | None = None
    parser_version: str = Field(min_length=1, max_length=100)
    source_blocks: tuple[DocumentSourceBlock, ...] = ()

    @model_validator(mode='after')
    def validate_non_pdf_locations(self) -> ParsedTextDocument:
        if self.source_format == 'pdf' or any(
            block.locator.kind == 'pdf_page'
            or block.locator.page_start is not None
            or block.locator.page_end is not None
            for block in self.source_blocks
        ):
            raise ValueError('non-PDF adapters must use structural block locators')
        return self


EMPTY_DOCUMENT_ERROR = 'document contains no extractable text'


class DocumentParseError(ValueError):
    """Raised when a supported source file cannot be read without data loss."""


class EmptyDocumentError(DocumentParseError):
    """Raised when a supported document has no extractable text content."""

    def __init__(self) -> None:
        super().__init__(EMPTY_DOCUMENT_ERROR)


def _require_parsed_blocks(document: ParsedTextDocument) -> ParsedTextDocument:
    if not document.source_blocks:
        raise EmptyDocumentError()
    return document


def _build_parsed_text_document(
    *,
    source_format: SourceFormat,
    content_type: str,
    parser_version: str,
    source_blocks: list[DocumentSourceBlock] | tuple[DocumentSourceBlock, ...],
    text_encoding: str | None = None,
) -> ParsedTextDocument:
    return _require_parsed_blocks(
        ParsedTextDocument(
            source_format=source_format,
            content_type=content_type,
            text_encoding=text_encoding,
            parser_version=parser_version,
            source_blocks=tuple(source_blocks),
        )
    )


def _require_nonempty_content(content: bytes) -> None:
    if not content:
        raise EmptyDocumentError()


TextDocumentParser = Callable[[bytes, str], ParsedTextDocument]
TextDocumentFileParser = Callable[[Path, str], ParsedTextDocument]
DOCUMENT_FORMAT_ADAPTERS: dict[str, TextDocumentParser] = {}
DOCUMENT_FORMAT_FILE_ADAPTERS: dict[str, TextDocumentFileParser] = {}


def register_document_format_adapter(
    extension: str,
    parser: TextDocumentParser,
    *,
    replace: bool = False,
) -> None:
    """Register a non-PDF parser that returns structural, non-page locators."""

    normalized = extension.strip().lower()
    if not re.fullmatch(r'\.[a-z0-9]+', normalized) or normalized == '.pdf':
        raise ValueError('document adapter extension must be a non-PDF dotted suffix')
    if normalized in DOCUMENT_FORMAT_ADAPTERS and not replace:
        raise ValueError(f'document adapter already registered for {normalized}')
    DOCUMENT_FORMAT_ADAPTERS[normalized] = parser
    if replace:
        DOCUMENT_FORMAT_FILE_ADAPTERS.pop(normalized, None)


def register_document_format_file_adapter(
    extension: str,
    parser: TextDocumentFileParser,
    *,
    replace: bool = False,
) -> None:
    """Register an optional file-path parser for a supported non-PDF extension."""

    normalized = extension.strip().lower()
    if not re.fullmatch(r'\.[a-z0-9]+', normalized) or normalized == '.pdf':
        raise ValueError('document adapter extension must be a non-PDF dotted suffix')
    if normalized not in DOCUMENT_FORMAT_ADAPTERS:
        raise ValueError(f'document adapter extension is not registered: {normalized}')
    if normalized in DOCUMENT_FORMAT_FILE_ADAPTERS and not replace:
        raise ValueError(f'document file adapter already registered for {normalized}')
    DOCUMENT_FORMAT_FILE_ADAPTERS[normalized] = parser


def supported_document_extensions() -> frozenset[str]:
    """Return extensions accepted by the document upload workflow."""

    return frozenset({'.pdf', *DOCUMENT_FORMAT_ADAPTERS})


def parse_text_document(
    file_name: str,
    content: bytes,
    *,
    document_id: str,
) -> ParsedTextDocument:
    """Parse a supported non-PDF file into ordered blocks and source locators.

    TXT, Markdown and HTML text decoding follows the explicit precedence
    documented in ``_decode_text``: strict BOMs, conservative ASCII-dominant
    BOM-less UTF-16, bounded allowlisted HTML charset declarations, then strict
    UTF-8, GB18030 and CP1252. It does not claim universal encoding detection.

    Empty bytes, whitespace-only content, and adapter output with no source
    blocks are rejected with :class:`EmptyDocumentError` before callers can
    chunk or ingest a silently empty document.
    """

    extension = Path(file_name).suffix.lower()
    adapter = DOCUMENT_FORMAT_ADAPTERS.get(extension)
    if adapter is None:
        raise DocumentParseError(f'unsupported document extension: {extension or "(none)"}')
    _require_nonempty_content(content)
    try:
        parsed = adapter(content, document_id)
    except ValidationError as error:
        raise DocumentParseError(
            'document parser returned an invalid format or source locator'
        ) from error
    return _require_parsed_blocks(parsed)


def parse_text_document_file(
    file_name: str,
    file_path: str | Path,
    *,
    document_id: str,
) -> ParsedTextDocument:
    """Parse a supported non-PDF file from a staged path.

    DOCX and legacy DOC adapters read the source path directly. Text, HTML, Markdown,
    and byte-only custom adapters materialize the file bytes inside the caller's bounded
    worker because those parsers decode normalized text or consume the existing byte
    interface in memory. Empty files and adapter output with no source blocks fail with
    :class:`EmptyDocumentError`.
    """

    extension = Path(file_name).suffix.lower()
    adapter = DOCUMENT_FORMAT_ADAPTERS.get(extension)
    if adapter is None:
        raise DocumentParseError(f'unsupported document extension: {extension or "(none)"}')
    path = Path(file_path)
    if path.stat().st_size == 0:
        raise EmptyDocumentError()
    file_adapter = DOCUMENT_FORMAT_FILE_ADAPTERS.get(extension)
    try:
        if file_adapter is not None:
            parsed = file_adapter(path, document_id)
        else:
            parsed = adapter(path.read_bytes(), document_id)
    except ValidationError as error:
        raise DocumentParseError(
            'document parser returned an invalid format or source locator'
        ) from error
    return _require_parsed_blocks(parsed)


class _HtmlLinkFrame:
    """One open anchor destination retained across flushed blocks and cells."""

    __slots__ = ('href',)

    def __init__(self, href: str) -> None:
        self.href = href


class _HtmlOpenTag:
    """One open non-void HTML element tracked for optional-end-tag closure."""

    __slots__ = ('hidden', 'link', 'tag')

    def __init__(self, tag: str, hidden: bool, link: _HtmlLinkFrame | None = None) -> None:
        self.tag = tag
        self.hidden = hidden
        self.link = link


class _HtmlTableCell:
    """Mutable cell state collected while one HTML table cell is open."""

    __slots__ = ('colspan', 'link_parts', 'parts', 'scope', 'tag', 'text')

    def __init__(self, *, tag: str, scope: str | None, colspan: int) -> None:
        self.parts: list[str] = []
        self.link_parts: dict[_HtmlLinkFrame, list[str]] = {}
        self.tag = tag
        self.scope = scope
        self.colspan = colspan
        self.text = ''


class _PendingHtmlBlock:
    """Block data buffered until the containing table can emit it in order."""

    __slots__ = ('block_type', 'row_index', 'section_path', 'table_index', 'text')

    def __init__(
        self,
        *,
        text: str,
        block_type: Literal[
            'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
        ],
        section_path: tuple[str, ...],
        table_index: int | None = None,
        row_index: int | None = None,
    ) -> None:
        self.text = text
        self.block_type = block_type
        self.section_path = section_path
        self.table_index = table_index
        self.row_index = row_index


class _HtmlTableFrame:
    """State for one open HTML table, including nested-table row buffering."""

    __slots__ = (
        'cell_nested_blocks',
        'current_cell',
        'in_table_head',
        'output',
        'row_cells',
        'row_in_table_head',
        'row_index',
        'row_nested_blocks',
        'row_unattached_nested_blocks',
        'table_has_data_rows',
        'table_headers',
        'table_index',
    )

    def __init__(self, table_index: int) -> None:
        self.table_index = table_index
        self.row_index = 0
        self.table_headers: list[_HtmlTableCell] = []
        self.in_table_head = False
        self.table_has_data_rows = False
        self.row_cells: list[_HtmlTableCell] | None = None
        self.row_in_table_head = False
        self.row_nested_blocks: list[list[_PendingHtmlBlock]] = []
        self.row_unattached_nested_blocks: list[_PendingHtmlBlock] = []
        self.current_cell: _HtmlTableCell | None = None
        self.cell_nested_blocks: list[_PendingHtmlBlock] = []
        self.output: list[_PendingHtmlBlock] = []


class _StructuredHtmlParser(HTMLParser):
    """Extract normalized blocks with block-local, not raw-markup, character offsets.

    HTML parsing collapses inline markup, entities, and whitespace, so raw document
    offsets cannot address the normalized block text that is later split into chunks.
    Each block therefore records a 0-based, half-open Python ``str`` code-point range
    into its own normalized ``text`` (``char_start=0``, ``char_end=len(text)``).
    Document position is preserved separately by the block sequence/locator.

    Tables use a frame stack so nested tables keep their own global ``table_index``
    and row numbering. A nested table is emitted immediately after the row that
    contains it, its cell text is never flattened into the parent cell, and rows
    are buffered until enclosing tables finish so document order stays stable.
    """

    _BLOCK_TAGS: dict[
        str, tuple[Literal['paragraph', 'heading', 'list_item', 'code_block'], int | None]
    ] = {
        'p': ('paragraph', None),
        'h1': ('heading', 1),
        'h2': ('heading', 2),
        'h3': ('heading', 3),
        'h4': ('heading', 4),
        'h5': ('heading', 5),
        'h6': ('heading', 6),
        'li': ('list_item', None),
        'pre': ('code_block', None),
        'blockquote': ('paragraph', None),
        'figcaption': ('paragraph', None),
        'caption': ('paragraph', None),
        'dt': ('paragraph', None),
        'dd': ('paragraph', None),
        'figure': ('paragraph', None),
        'textarea': ('paragraph', None),
        'button': ('paragraph', None),
        'summary': ('paragraph', None),
    }
    _CONTAINER_TAGS = {
        'address',
        'article',
        'aside',
        'body',
        'center',
        'details',
        'dialog',
        'dir',
        'div',
        'dl',
        'fieldset',
        'footer',
        'form',
        'head',
        'header',
        'hgroup',
        'hr',
        'html',
        'legend',
        'main',
        'menu',
        'nav',
        'ol',
        'optgroup',
        'option',
        'search',
        'section',
        'select',
        'table',
        'tbody',
        'td',
        'tfoot',
        'th',
        'thead',
        'tr',
        'ul',
    }
    _IGNORED_TAGS = {'noscript', 'script', 'style', 'template', 'title'}
    _P_BLOCK_CLOSING_TAGS = frozenset(
        {
            'address',
            'article',
            'aside',
            'blockquote',
            'body',
            'caption',
            'center',
            'colgroup',
            'dd',
            'details',
            'dialog',
            'dir',
            'div',
            'dl',
            'dt',
            'fieldset',
            'figcaption',
            'figure',
            'footer',
            'form',
            'h1',
            'h2',
            'h3',
            'h4',
            'h5',
            'h6',
            'head',
            'header',
            'hgroup',
            'hr',
            'html',
            'li',
            'main',
            'menu',
            'nav',
            'ol',
            'p',
            'pre',
            'search',
            'section',
            'table',
            'tbody',
            'td',
            'tfoot',
            'th',
            'thead',
            'tr',
            'ul',
        }
    )
    _TABLE_CELL_CLOSING_TAGS = frozenset(
        {'td', 'th', 'tr', 'thead', 'tbody', 'tfoot', 'caption', 'colgroup'}
    )
    _OPTIONAL_CLOSABLE_TAGS = frozenset(
        {
            'caption',
            'colgroup',
            'dd',
            'dt',
            'head',
            'li',
            'optgroup',
            'option',
            'p',
            'rp',
            'rt',
            'tbody',
            'td',
            'tfoot',
            'th',
            'thead',
            'tr',
        }
    )
    _DEFAULT_SCOPE_BARRIERS = frozenset(
        {'applet', 'caption', 'html', 'marquee', 'object', 'table', 'td', 'th', 'template'}
    )
    _BUTTON_SCOPE_BARRIERS = _DEFAULT_SCOPE_BARRIERS | {'button'}
    _LIST_ITEM_SCOPE_BARRIERS = _DEFAULT_SCOPE_BARRIERS | {'menu', 'ol', 'ul'}
    _VOID_TAGS = {
        'area',
        'base',
        'br',
        'col',
        'embed',
        'hr',
        'img',
        'input',
        'link',
        'meta',
        'param',
        'source',
        'track',
        'wbr',
    }
    _CELL_BLOCK_BOUNDARY_TAGS = {
        'address',
        'article',
        'aside',
        'blockquote',
        'body',
        'button',
        'caption',
        'center',
        'dd',
        'details',
        'dialog',
        'dir',
        'div',
        'dl',
        'dt',
        'fieldset',
        'figcaption',
        'figure',
        'footer',
        'form',
        'h1',
        'h2',
        'h3',
        'h4',
        'h5',
        'h6',
        'head',
        'header',
        'hgroup',
        'hr',
        'html',
        'legend',
        'li',
        'main',
        'menu',
        'nav',
        'ol',
        'optgroup',
        'option',
        'p',
        'pre',
        'search',
        'section',
        'select',
        'summary',
        'table',
        'tbody',
        'td',
        'textarea',
        'tfoot',
        'th',
        'thead',
        'tr',
        'ul',
    }

    def __init__(self, *, document_id: str) -> None:
        super().__init__(convert_charrefs=True)
        self.document_id = document_id
        self.blocks: list[DocumentSourceBlock] = []
        self.heading_outline = _HeadingOutline()
        self.active_tag: str | None = None
        self.active_type: (
            Literal['paragraph', 'heading', 'list_item', 'code_block', 'text_block'] | None
        ) = None
        self.active_heading_level: int | None = None
        self.active_parts: list[str] = []
        self.active_link_parts: dict[_HtmlLinkFrame, list[str]] = {}
        self.open_stack: list[_HtmlOpenTag] = []
        self.open_tag_counts: dict[str, int] = {}
        self.ignored_depth = 0
        self.table_stack: list[_HtmlTableFrame] = []
        self.next_table_index = 0
        self.link_stack: list[_HtmlLinkFrame] = []

    @staticmethod
    def _style_hides_content(style: str) -> bool:
        for declaration in style.split(';'):
            if ':' not in declaration:
                continue
            property_name, raw_value = declaration.split(':', 1)
            property_name = property_name.strip().lower()
            value = raw_value.split('!', 1)[0].strip().lower()
            if property_name == 'display' and value == 'none':
                return True
            if property_name == 'content-visibility' and value == 'hidden':
                return True
            if property_name == 'visibility' and value in {'hidden', 'collapse'}:
                return True
        return False

    def _starts_ignored_content(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in self._IGNORED_TAGS:
            return True
        for name, value in attrs:
            attribute_name = name.lower()
            if attribute_name == 'hidden':
                return True
            if (
                attribute_name == 'aria-hidden'
                and value is not None
                and value.strip().lower() == 'true'
            ):
                return True
            if attribute_name == 'style' and value is not None and self._style_hides_content(value):
                return True
        return False

    @staticmethod
    def _scope_from_attrs(attrs: list[tuple[str, str | None]]) -> str | None:
        return next(
            (
                value.strip().lower()
                for name, value in attrs
                if name.lower() == 'scope' and value and value.strip()
            ),
            None,
        )

    @staticmethod
    def _parse_colspan(attrs: list[tuple[str, str | None]]) -> int:
        for name, value in attrs:
            if name.lower() != 'colspan' or not value:
                continue
            try:
                colspan = int(value.strip())
            except ValueError:
                return 1
            return colspan if colspan > 1 else 1
        return 1

    def _append_pending(self, pending: _PendingHtmlBlock) -> None:
        self.blocks.append(
            _block(
                document_id=self.document_id,
                source_format='html',
                sequence=len(self.blocks),
                text=pending.text,
                block_type=pending.block_type,
                char_start=0,
                char_end=len(pending.text),
                section_path=pending.section_path,
                table_index=pending.table_index,
                row_index=pending.row_index,
            )
        )

    def _queue_block(self, pending: _PendingHtmlBlock) -> None:
        if self.table_stack:
            self.table_stack[-1].output.append(pending)
        else:
            self._append_pending(pending)

    def _push_open_tag(
        self,
        tag: str,
        *,
        hidden: bool,
        link: _HtmlLinkFrame | None = None,
    ) -> None:
        if tag in self._VOID_TAGS:
            return
        self.open_stack.append(_HtmlOpenTag(tag, hidden, link))
        self.open_tag_counts[tag] = self.open_tag_counts.get(tag, 0) + 1
        if hidden:
            self.ignored_depth += 1

    def _pop_open_tag(self) -> _HtmlOpenTag:
        entry = self.open_stack.pop()
        remaining = self.open_tag_counts[entry.tag] - 1
        if remaining:
            self.open_tag_counts[entry.tag] = remaining
        else:
            del self.open_tag_counts[entry.tag]
        if entry.hidden:
            self.ignored_depth -= 1
        if entry.link is not None:
            self._finalize_link_frame(entry.link)
            if self.link_stack and self.link_stack[-1] is entry.link:
                self.link_stack.pop()
            else:
                self.link_stack = [link for link in self.link_stack if link is not entry.link]
        return entry

    def _incoming_closes_open_tag(self, open_tag: str, incoming_tag: str) -> bool:
        if open_tag == 'p':
            return incoming_tag in self._P_BLOCK_CLOSING_TAGS
        if open_tag == 'li':
            return incoming_tag == 'li'
        if open_tag in {'dt', 'dd'}:
            return incoming_tag in {'dt', 'dd'}
        if open_tag == 'option':
            return incoming_tag in {'option', 'optgroup', 'select'}
        if open_tag == 'optgroup':
            return incoming_tag in {'optgroup', 'select'}
        if open_tag in {'td', 'th'}:
            return incoming_tag in self._TABLE_CELL_CLOSING_TAGS
        if open_tag == 'tr':
            return incoming_tag in {
                'tr',
                'thead',
                'tbody',
                'tfoot',
                'caption',
                'colgroup',
            }
        if open_tag in {'thead', 'tbody', 'tfoot'}:
            return incoming_tag in {'thead', 'tbody', 'tfoot', 'caption', 'colgroup'}
        if open_tag == 'colgroup':
            return incoming_tag in {'colgroup', 'caption', 'thead', 'tbody', 'tfoot'}
        if open_tag == 'caption':
            return incoming_tag in {
                'caption',
                'colgroup',
                'thead',
                'tbody',
                'tfoot',
                'tr',
            }
        if open_tag in {'rt', 'rp'}:
            return incoming_tag in {'rt', 'rp'}
        if open_tag == 'head':
            return incoming_tag == 'body'
        return False

    def _tag_blocks_optional_closure(self, open_tag: str, target: str) -> bool:
        if open_tag == target:
            return False
        if target == 'p':
            return open_tag in self._BUTTON_SCOPE_BARRIERS
        if target == 'li':
            return open_tag in self._LIST_ITEM_SCOPE_BARRIERS
        if target in {'dt', 'dd'}:
            return open_tag in self._DEFAULT_SCOPE_BARRIERS
        if target == 'option':
            return open_tag in {
                'datalist',
                'html',
                'optgroup',
                'select',
                'table',
                'td',
                'template',
                'th',
            }
        if target == 'optgroup':
            return open_tag in {'datalist', 'html', 'select', 'table', 'td', 'template', 'th'}
        if target in {'td', 'th'}:
            return open_tag in {
                'caption',
                'colgroup',
                'html',
                'table',
                'tbody',
                'tfoot',
                'thead',
                'template',
                'tr',
            }
        if target == 'tr':
            return open_tag in {
                'caption',
                'colgroup',
                'html',
                'table',
                'tbody',
                'tfoot',
                'thead',
                'template',
            }
        if target in {'thead', 'tbody', 'tfoot'}:
            return open_tag in {'html', 'table', 'template'}
        if target in {'colgroup', 'caption'}:
            return open_tag in {'html', 'table', 'template'}
        if target in {'rt', 'rp'}:
            return open_tag in {'html', 'ruby', 'table', 'td', 'template', 'th'}
        if target == 'head':
            return open_tag in {'html'}
        return True

    def _find_implied_open_index(self, incoming_tag: str) -> int | None:
        candidates = {
            target
            for target in self._OPTIONAL_CLOSABLE_TAGS
            if self.open_tag_counts.get(target, 0)
            and self._incoming_closes_open_tag(target, incoming_tag)
        }
        if not candidates:
            return None
        blocked: set[str] = set()
        for index in range(len(self.open_stack) - 1, -1, -1):
            open_tag = self.open_stack[index].tag
            if open_tag in candidates and open_tag not in blocked:
                return index
            for target in candidates:
                if target not in blocked and self._tag_blocks_optional_closure(open_tag, target):
                    blocked.add(target)
            if len(blocked) == len(candidates):
                break
        return None

    def _close_implied_open_tags(self, incoming_tag: str) -> None:
        while True:
            index = self._find_implied_open_index(incoming_tag)
            if index is None:
                return
            while len(self.open_stack) > index:
                self._pop_open_tag()

    def _separate_hidden_block_boundary(self, tag: str) -> None:
        top_frame = self.table_stack[-1] if self.table_stack else None
        if top_frame is not None and top_frame.current_cell is not None:
            if tag in self._CELL_BLOCK_BOUNDARY_TAGS or tag in self._BLOCK_TAGS:
                top_frame.current_cell.parts.append(' ')
            return
        if tag in self._BLOCK_TAGS or tag in self._CONTAINER_TAGS:
            self._flush_block()

    def _record_link_text(self, value: str) -> None:
        if not self.link_stack:
            return
        top_frame = self.table_stack[-1] if self.table_stack else None
        if top_frame is not None and top_frame.current_cell is not None:
            contributions = top_frame.current_cell.link_parts
        elif self.active_type is not None:
            contributions = self.active_link_parts
        else:
            return
        for link in self.link_stack:
            contributions.setdefault(link, []).append(value)

    @staticmethod
    def _link_suffix_text(contributions: dict[_HtmlLinkFrame, list[str]]) -> str:
        return ''.join(
            f' ({link.href})'
            for link, parts in contributions.items()
            if link.href and ' '.join(''.join(parts).split()) != link.href
        )

    def _finalize_link_frame(self, link: _HtmlLinkFrame) -> None:
        top_frame = self.table_stack[-1] if self.table_stack else None
        if top_frame is not None and top_frame.current_cell is not None:
            target_parts = top_frame.current_cell.parts
            contributions = top_frame.current_cell.link_parts
        elif self.active_type is not None:
            target_parts = self.active_parts
            contributions = self.active_link_parts
        else:
            return
        anchor_parts = contributions.pop(link, None)
        if anchor_parts is None:
            return
        anchor_text = ' '.join(''.join(anchor_parts).split())
        if link.href and anchor_text != link.href:
            target_parts.append(f' ({link.href})')

    def _append_to_text_target(
        self,
        value: str,
        *,
        require_block: bool = True,
        record_link: bool = True,
    ) -> bool:
        top_frame = self.table_stack[-1] if self.table_stack else None
        if top_frame is not None and top_frame.current_cell is not None:
            top_frame.current_cell.parts.append(value)
            if record_link:
                self._record_link_text(value)
            return True
        if self.active_type is None:
            if not require_block:
                return False
            self.active_tag = None
            self.active_type = 'text_block'
            self.active_parts = []
            self.active_link_parts = {}
        self.active_parts.append(value)
        if record_link:
            self._record_link_text(value)
        return True

    def _append_inline(self, value: str, *, require_block: bool = True) -> None:
        self._append_to_text_target(value, require_block=require_block)

    def _flush_block(self) -> None:
        if self.active_type is None:
            self.active_link_parts = {}
            return
        raw_value = ''.join(self.active_parts)
        if self.active_type == 'code_block':
            normalized = raw_value.replace('\r\n', '\n').replace('\r', '\n')
            value = normalized if normalized.strip() else ''
        else:
            value = ' '.join(raw_value.split())
        if value:
            value += self._link_suffix_text(self.active_link_parts)
            if self.active_type == 'heading' and self.active_heading_level is not None:
                self.heading_outline.push(self.active_heading_level, value)
            self._queue_block(
                _PendingHtmlBlock(
                    text=value,
                    block_type=self.active_type,
                    section_path=self.heading_outline.section_path(),
                )
            )
        self.active_tag = None
        self.active_type = None
        self.active_heading_level = None
        self.active_parts.clear()
        self.active_link_parts = {}

    def _finish_cell(self, frame: _HtmlTableFrame) -> None:
        cell = frame.current_cell
        if cell is None:
            frame.cell_nested_blocks = []
            return
        frame.current_cell = None
        cell.text = ' '.join(''.join(cell.parts).split())
        if cell.text:
            cell.text += self._link_suffix_text(cell.link_parts)
        cell.link_parts = {}
        if frame.row_cells is None:
            frame.row_cells = []
        frame.row_cells.append(cell)
        frame.row_nested_blocks.append(list(frame.cell_nested_blocks))
        frame.cell_nested_blocks = []

    @staticmethod
    def _display_cell(cell: _HtmlTableCell) -> str:
        if cell.colspan > 1:
            return f'{cell.text} [colspan={cell.colspan}]'.strip()
        return cell.text

    @staticmethod
    def _column_header_labels(
        headers: list[_HtmlTableCell],
        start_column: int,
        colspan: int,
    ) -> list[str]:
        end_column = start_column + max(1, colspan)
        labels: list[str] = []
        column = 0
        for header in headers:
            header_span = max(1, header.colspan)
            if column >= end_column:
                break
            if column + header_span > start_column and header.text and header.text not in labels:
                labels.append(header.text)
            column += header_span
        return labels

    def _flush_row(self, frame: _HtmlTableFrame) -> None:
        self._finish_cell(frame)
        nested_blocks = [block for cell_blocks in frame.row_nested_blocks for block in cell_blocks]
        nested_blocks.extend(frame.row_unattached_nested_blocks)
        if frame.row_cells is None:
            if nested_blocks:
                frame.output.extend(nested_blocks)
            frame.row_cells = None
            frame.row_nested_blocks = []
            frame.row_unattached_nested_blocks = []
            frame.current_cell = None
            frame.cell_nested_blocks = []
            return
        cells = frame.row_cells
        if any(cell.text for cell in cells):
            has_row_scope = any(cell.scope in {'row', 'rowgroup'} for cell in cells if cell.scope)
            all_header_cells = bool(cells) and all(cell.tag == 'th' for cell in cells)
            column_header_row = (
                not has_row_scope
                and all_header_cells
                and (
                    frame.row_in_table_head
                    or (not frame.table_headers and not frame.table_has_data_rows)
                )
            )
            if column_header_row:
                if not frame.table_headers:
                    frame.table_headers = list(cells)
                value = ' | '.join(self._display_cell(cell) for cell in cells)
            elif frame.table_headers:
                rendered: list[str] = []
                column = 0
                for cell in cells:
                    labels = self._column_header_labels(frame.table_headers, column, cell.colspan)
                    display = self._display_cell(cell)
                    if labels:
                        prefix = ' / '.join(labels)
                        rendered.append(f'{prefix}: {display}' if display else f'{prefix}:')
                    else:
                        rendered.append(display)
                    column += max(1, cell.colspan)
                value = ' | '.join(rendered)
                frame.table_has_data_rows = True
            else:
                value = ' | '.join(self._display_cell(cell) for cell in cells)
                frame.table_has_data_rows = True
            value = value.strip()
            if value:
                frame.output.append(
                    _PendingHtmlBlock(
                        text=value,
                        block_type='table_row',
                        section_path=self.heading_outline.section_path(),
                        table_index=frame.table_index,
                        row_index=frame.row_index,
                    )
                )
        frame.output.extend(nested_blocks)
        frame.row_cells = None
        frame.row_nested_blocks = []
        frame.row_unattached_nested_blocks = []
        frame.current_cell = None
        frame.cell_nested_blocks = []
        frame.row_in_table_head = False
        frame.row_index += 1

    def _close_table(self) -> None:
        if not self.table_stack:
            return
        frame = self.table_stack[-1]
        self._flush_block()
        self._flush_row(frame)
        self.table_stack.pop()
        parent = self.table_stack[-1] if self.table_stack else None
        if parent is None:
            for pending in frame.output:
                self._append_pending(pending)
            return
        if parent.current_cell is not None:
            parent.current_cell.parts.append(' ')
            parent.cell_nested_blocks.extend(frame.output)
        elif parent.row_cells is not None:
            parent.row_unattached_nested_blocks.extend(frame.output)
        else:
            parent.output.extend(frame.output)

    def _open_table(self) -> None:
        self._flush_block()
        parent = self.table_stack[-1] if self.table_stack else None
        if parent is not None and parent.current_cell is not None:
            parent.current_cell.parts.append(' ')
        self.table_stack.append(_HtmlTableFrame(self.next_table_index))
        self.next_table_index += 1

    def _start_cell(
        self,
        frame: _HtmlTableFrame,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self._flush_block()
        if frame.row_cells is None:
            frame.row_cells = []
            frame.row_nested_blocks = []
            frame.row_unattached_nested_blocks = []
            frame.row_in_table_head = frame.in_table_head
        self._finish_cell(frame)
        frame.current_cell = _HtmlTableCell(
            tag=tag,
            scope=self._scope_from_attrs(attrs),
            colspan=self._parse_colspan(attrs),
        )

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # HTML ignores the self-closing slash on non-void elements, so a
        # self-closing script/style/hidden element still owns following content
        # until its matching end tag. Void elements are handled once here too.
        self.handle_starttag(tag, attrs)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._close_implied_open_tags(tag)
        hidden = self._starts_ignored_content(tag, attrs)
        if hidden or self.ignored_depth > 0:
            if hidden and self.ignored_depth == 0:
                self._separate_hidden_block_boundary(tag)
            self._push_open_tag(tag, hidden=hidden)
            return
        if tag == 'a':
            href = next(
                (
                    value.strip()
                    for name, value in attrs
                    if name.lower() == 'href' and value and value.strip()
                ),
                '',
            )
            link = _HtmlLinkFrame(href)
            self._push_open_tag(tag, hidden=False, link=link)
            self.link_stack.append(link)
            return
        self._push_open_tag(tag, hidden=False)
        if tag == 'img':
            alt_text = next((value for name, value in attrs if name.lower() == 'alt' and value), '')
            normalized_alt_text = ' '.join(alt_text.split())
            if normalized_alt_text:
                self._append_inline(f' {normalized_alt_text} ', require_block=True)
            else:
                # A no-alt image still separates adjacent inline text.
                self._append_inline(' ', require_block=False)
            return
        if tag == 'br':
            cell = self.table_stack[-1].current_cell if self.table_stack else None
            if cell is not None:
                cell.parts.append(' ')
                self._record_link_text(' ')
            elif self.active_type == 'code_block':
                self.active_parts.append('\n')
                self._record_link_text('\n')
            elif self.active_type is not None:
                self.active_parts.append(' ')
                self._record_link_text(' ')
            return
        if tag == 'table':
            self._open_table()
            return
        top_frame = self.table_stack[-1] if self.table_stack else None
        if top_frame is not None:
            if tag == 'thead':
                if top_frame.current_cell is None:
                    self._flush_block()
                    top_frame.in_table_head = True
                    return
            elif tag in {'tbody', 'tfoot'}:
                if top_frame.current_cell is None:
                    top_frame.in_table_head = False
                    return
            elif tag == 'tr':
                self._flush_block()
                self._flush_row(top_frame)
                top_frame.row_cells = []
                top_frame.row_nested_blocks = []
                top_frame.row_unattached_nested_blocks = []
                top_frame.row_in_table_head = top_frame.in_table_head
                return
            elif tag in {'td', 'th'}:
                self._start_cell(top_frame, tag, attrs)
                return
        if top_frame is not None and top_frame.current_cell is not None:
            if tag in self._CELL_BLOCK_BOUNDARY_TAGS or tag in self._BLOCK_TAGS:
                top_frame.current_cell.parts.append(' ')
            return
        block_type = self._BLOCK_TAGS.get(tag)
        if block_type is not None:
            self._flush_block()
            self.active_tag = tag
            self.active_type = block_type[0]
            self.active_heading_level = block_type[1]
            return
        if tag in self._CONTAINER_TAGS:
            self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        target_found = False
        target_hidden = False
        if self.open_tag_counts.get(tag, 0):
            target_found = True
            while self.open_stack:
                entry = self._pop_open_tag()
                if entry.tag == tag:
                    target_hidden = entry.hidden
                    break
        if self.ignored_depth > 0:
            return
        if target_found and target_hidden:
            return
        if tag == 'a':
            return
        top_frame = self.table_stack[-1] if self.table_stack else None
        if tag == 'table' and top_frame is not None:
            self._close_table()
            return
        if top_frame is not None:
            if tag == 'tr':
                self._flush_block()
                self._flush_row(top_frame)
                return
            if tag in {'td', 'th'}:
                self._finish_cell(top_frame)
                return
            if tag == 'thead' and top_frame.current_cell is None:
                top_frame.in_table_head = False
                return
            if tag in {'tbody', 'tfoot'} and top_frame.current_cell is None:
                top_frame.in_table_head = False
                return
            if top_frame.current_cell is not None:
                if tag in self._CELL_BLOCK_BOUNDARY_TAGS or tag in self._BLOCK_TAGS:
                    top_frame.current_cell.parts.append(' ')
                return
        if tag == self.active_tag or tag in self._CONTAINER_TAGS:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self.ignored_depth or not data:
            return
        cell = self.table_stack[-1].current_cell if self.table_stack else None
        if cell is not None:
            cell.parts.append(data)
            self._record_link_text(data)
            return
        if not data.strip() and self.active_type is None:
            return
        if self.active_type is None:
            self.active_tag = None
            self.active_type = 'text_block'
            self.active_parts = []
            self.active_link_parts = {}
        self.active_parts.append(data)
        self._record_link_text(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(f'&{name};')

    def handle_charref(self, name: str) -> None:
        self.handle_data(f'&#{name};')

    def result(self) -> list[DocumentSourceBlock]:
        self._flush_block()
        while self.table_stack:
            self._close_table()
        self._flush_block()
        return self.blocks


def _reject_binary_content(content: bytes) -> None:
    for prefix, message in _BINARY_CONTENT_SIGNATURES:
        if content.startswith(prefix):
            raise DocumentParseError(message)
    if _looks_like_gif_binary(content):
        raise DocumentParseError('binary content cannot be parsed as a text document')


def _is_plain_text_byte(byte: int) -> bool:
    return 0x20 <= byte <= 0x7E or byte in {0x09, 0x0A, 0x0C, 0x0D}


def _looks_like_gif_binary(content: bytes) -> bool:
    """Distinguish plausible GIF headers from plain text starting with the signature.

    A real GIF header continues with a binary logical screen descriptor (width,
    height, packed fields, background, aspect ratio). Ordinary prose such as
    ``GIF89a is ...`` continues with printable ASCII text instead.
    """

    if not content.startswith(_GIF_BINARY_SIGNATURES):
        return False
    descriptor = content[6:13]
    return any(not _is_plain_text_byte(byte) for byte in descriptor)


def _plausible_decoded_text(text: str) -> bool:
    if not text.strip():
        return False
    return not any(
        (ord(char) < 0x20 and char not in {'\t', '\n', '\r', '\f'}) or 0x7F <= ord(char) <= 0x9F
        for char in text
    )


def _detect_bomless_utf16(content: bytes) -> tuple[str, str] | None:
    """Return strictly decoded text for high-confidence BOM-less UTF-16 input.

    Only even-length input with at least two code units whose high bytes are
    predominantly NUL in one parity is considered. This deliberately recognizes
    ASCII-dominant UTF-16 text rather than claiming general encoding detection;
    non-ASCII BOM-less UTF-16 and short or mixed NUL patterns remain ambiguous.
    """

    if len(content) < 4 or len(content) % 2 != 0 or b'\x00' not in content:
        return None
    units = len(content) // 2
    even_zero_ratio = content[0::2].count(0) / units
    odd_zero_ratio = content[1::2].count(0) / units
    if odd_zero_ratio >= 0.75 and even_zero_ratio <= 0.25:
        encoding = 'utf-16-le'
    elif even_zero_ratio >= 0.75 and odd_zero_ratio <= 0.25:
        encoding = 'utf-16-be'
    else:
        return None
    try:
        text = content.decode(encoding, errors='strict')
    except UnicodeDecodeError:
        raise DocumentParseError(f'text cannot be decoded as {encoding}') from None
    if not _plausible_decoded_text(text):
        return None
    return text, encoding


def _resolve_html_charset(label: str) -> str:
    normalized = label.strip().strip('"\'').rstrip('/').strip().lower()
    codec = _HTML_CHARSET_ALLOWLIST.get(normalized)
    if codec is None:
        raise DocumentParseError(
            'unsupported declared HTML charset; re-save the document as UTF-8 '
            'or declare a supported charset'
        )
    return codec


class _HtmlCharsetSniffer(HTMLParser):
    """Find the first meta charset declaration in bounded HTML text.

    Standard ``HTMLParser`` tokenization keeps quoted attribute values and
    raw-text contents from being mistaken for tags. Raw-text and RCDATA elements
    are switched into CDATA mode explicitly for compatibility across Python
    versions, and template contents are ignored as inert. The first real
    declaration is resolved even when its label is unsupported, so the caller
    rejects it instead of falling back to a different codec.
    """

    _RAW_TEXT_TAGS = frozenset(
        {
            'script',
            'style',
            'title',
            'textarea',
            'xmp',
            'iframe',
            'noembed',
            'noframes',
            'noscript',
            'plaintext',
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.encoding: str | None = None
        self._template_depth = 0
        self._declaration_seen = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._declaration_seen:
            return
        if tag in self._RAW_TEXT_TAGS:
            self.set_cdata_mode(tag)
            return
        if tag == 'template':
            self._template_depth += 1
            return
        if tag != 'meta' or self._template_depth:
            return
        attributes: dict[str, str] = {}
        for name, value in attrs:
            attributes.setdefault(name, value or '')
        label: str | None = None
        if 'charset' in attributes:
            label = attributes['charset']
        elif (
            attributes.get('http-equiv', '').strip().lower() == 'content-type'
            and 'content' in attributes
        ):
            content_match = _HTML_CONTENT_CHARSET_RE.search(attributes['content'])
            if content_match is not None:
                label = next(
                    (group for group in content_match.groups() if group is not None),
                    '',
                )
        if label is None:
            return
        self.encoding = _resolve_html_charset(label)
        self._declaration_seen = True

    def handle_endtag(self, tag: str) -> None:
        if tag == 'template' and self._template_depth:
            self._template_depth -= 1


def _detect_html_charset(content: bytes) -> str | None:
    """Resolve the first HTML charset declaration within 4096 bytes to a codec."""

    prefix = content[:_HTML_CHARSET_SNIFF_BYTES]
    sniffer = _HtmlCharsetSniffer()
    sniffer.feed(prefix.decode('latin-1'))
    return sniffer.encoding


def _decode_text(content: bytes, *, allow_html_charset: bool = False) -> tuple[str, str]:
    """Decode TXT, Markdown, or HTML bytes and return ``(text, actual_codec)``.

    This uses an explicit precedence rather than universal encoding detection:

    1. Empty input is rejected by the shared empty-document contract, and
       recognized binary/container signatures (PDF, ZIP, OLE, PNG, JPEG,
       plausible GIF headers, GZIP, ELF) are rejected when mislabeled as text.
    2. A leading UTF-32, UTF-16, or UTF-8 BOM is honored strictly in that order
       because the UTF-32 LE BOM starts with the UTF-16 LE BOM. BOM decoding
       never falls back to another codec and strips only the leading BOM.
    3. BOM-less input is checked conservatively for ASCII-dominant UTF-16 via
       alternating NUL bytes and even length. Other UTF-16 without a BOM, such
       as non-ASCII-only text, is ambiguous and is not guessed.
    4. HTML only: a bounded prefix is inspected for an early ``meta`` charset or
       ``http-equiv="content-type"`` declaration, and its label is mapped
       through an explicit allowlist to an actual text codec. HTML
       ``iso-8859-1``/``latin1`` labels use the Windows-1252 superset and are
       recorded as ``cp1252``; CJK labels such as Shift_JIS, CP932, EUC-KR,
       CP949, Big5 and CP950 decode with their standard-library codecs. A
       declaration takes precedence and is strict; unknown labels are rejected
       with an actionable error, while declarations beyond the bound and
       meta-looking text inside comments, raw-text elements, inert templates,
       or quoted attribute values are ignored.
    5. Otherwise strict UTF-8 is tried first, then strict GB18030 to preserve
       existing results, then strict CP1252. No replacement decoding is used.

    Decoded text containing NUL is rejected even for recognized BOM or
    heuristic inputs. Ambiguous encodings remain unsupported instead of being
    claimed as universally auto-detected.
    """

    _require_nonempty_content(content)
    _reject_binary_content(content)

    text: str | None = None
    encoding: str | None = None
    for bom, codec, bom_length in _TEXT_BOM_PREFIXES:
        if not content.startswith(bom):
            continue
        decode_codec = 'utf-8' if codec == 'utf-8-sig' else codec
        try:
            text = content[bom_length:].decode(decode_codec, errors='strict')
        except UnicodeDecodeError:
            raise DocumentParseError(f'text cannot be decoded as {codec}') from None
        encoding = codec
        break

    if encoding is None:
        bomless = _detect_bomless_utf16(content)
        if bomless is not None:
            text, encoding = bomless

    if encoding is None and allow_html_charset:
        declared_encoding = _detect_html_charset(content)
        if declared_encoding is not None:
            try:
                text = content.decode(declared_encoding, errors='strict')
            except UnicodeDecodeError:
                raise DocumentParseError(
                    f'text cannot be decoded as declared HTML charset {declared_encoding}'
                ) from None
            encoding = declared_encoding

    if encoding is None:
        try:
            text = content.decode('utf-8', errors='strict')
            encoding = 'utf-8'
        except UnicodeDecodeError:
            try:
                text = content.decode('gb18030', errors='strict')
                encoding = 'gb18030'
            except UnicodeDecodeError:
                try:
                    text = content.decode('cp1252', errors='strict')
                    encoding = 'cp1252'
                except UnicodeDecodeError:
                    raise DocumentParseError(
                        'text is not valid UTF-8 or GB18030; '
                        'strict Windows-1252 decoding also failed'
                    ) from None

    assert text is not None and encoding is not None
    if '\x00' in text:
        raise DocumentParseError('text contains NUL characters and may be a binary file')
    return text, encoding


def _blocks_from_paragraphs(
    text: str,
    *,
    document_id: str,
    source_format: SourceFormat,
) -> list[DocumentSourceBlock]:
    blocks: list[DocumentSourceBlock] = []
    for match in re.finditer(r'[^\S\r\n]*\S.*?(?=\r?\n[ \t]*\r?\n|\Z)', text, re.DOTALL):
        value = match.group(0).strip()
        if not value:
            continue
        start = match.start() + len(match.group(0)) - len(match.group(0).lstrip())
        blocks.append(
            _block(
                document_id=document_id,
                source_format=source_format,
                sequence=len(blocks),
                text=value,
                block_type='paragraph',
                char_start=start,
                char_end=start + len(value),
            )
        )
    return blocks


def _parse_plain_text(text: str, *, document_id: str) -> list[DocumentSourceBlock]:
    return _blocks_from_paragraphs(text, document_id=document_id, source_format='txt')


_MARKDOWN_BLOCKQUOTE_PREFIX = re.compile(r'^[ \t]{0,3}>[ \t]?')
_MARKDOWN_SETEXT_UNDERLINE = re.compile(r'^[ \t]{0,3}(=+|-+)[ \t]*$')
_MARKDOWN_ATX_HEADING = re.compile(r'^[ \t]{0,3}(#{1,6})(?:[ \t]+(.*))?$')
_MARKDOWN_ATX_CLOSING = re.compile(r'[ \t]+#+$')
_MARKDOWN_LIST_ITEM = re.compile(r'^[ \t]*(?:[-*+][ \t]+|\d+[.)][ \t]+)')
_MARKDOWN_THEMATIC_BREAK = re.compile(
    r'^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$'
)
_MARKDOWN_REFERENCE_DEFINITION = re.compile(
    r'^[ \t]{0,3}\[([^\[\]\n]+)\]:[ \t]*(?:<([^<>\n]*)>|(\S+))'
    r'(?:[ \t]+(?:"[^"\n]*"|\'[^\'\n]*\'|\([^()\n]*\)))?[ \t]*$'
)
_MARKDOWN_FOOTNOTE_DEFINITION = re.compile(r'^[ \t]{0,3}\[\^([^\[\]\n]+)\]:[ \t]*(.*)$')
# The HTML adapter never surfaces executable or non-rendered content; embedded
# HTML in Markdown follows the same rule so script bodies cannot leak as text.
_MARKDOWN_HTML_IGNORED_TAGS = frozenset({'script', 'style', 'noscript', 'template'})
_MARKDOWN_HTML_IGNORED_END = {
    tag: re.compile(rf'</{re.escape(tag)}[ \t]*>', re.IGNORECASE)
    for tag in _MARKDOWN_HTML_IGNORED_TAGS
}


def _is_markdown_fence_closer(line: str, marker: str) -> bool:
    stripped = line.lstrip(' \t')
    fence_end = 0
    while fence_end < len(stripped) and stripped[fence_end] == marker[0]:
        fence_end += 1
    return fence_end >= len(marker) and not stripped[fence_end:].strip(' \t')


def _markdown_indentation_width(text: str) -> int:
    width = 0
    for char in text:
        if char == '\t':
            width += 4 - (width % 4)
        elif char == ' ':
            width += 1
    return width


def _strip_markdown_blockquote_prefix(line: str) -> tuple[str, bool]:
    stripped = line
    found = False
    while True:
        match = _MARKDOWN_BLOCKQUOTE_PREFIX.match(stripped)
        if match is None:
            break
        found = True
        stripped = stripped[match.end() :]
    return stripped, found


# Unfinished markup can otherwise make every lookahead rescan a long suffix.
# Bound their combined character work per inline block to a small multiple of
# the block length; when exhausted, remaining inline markup stays literal.
_MARKDOWN_INLINE_SCAN_FACTOR = 8
_MARKDOWN_INLINE_MIN_SCAN_BUDGET = 64


class _MarkdownInlineScanBudget:
    """Track a bounded lookahead-character budget for one inline block."""

    __slots__ = ('remaining',)

    def __init__(self, text_length: int) -> None:
        self.remaining = max(
            _MARKDOWN_INLINE_MIN_SCAN_BUDGET,
            _MARKDOWN_INLINE_SCAN_FACTOR * text_length,
        )

    def spend(self) -> bool:
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0


def _markdown_html_tag_end(
    text: str,
    start: int,
    budget: _MarkdownInlineScanBudget,
) -> int | None:
    """Return the index of the ``>`` ending a raw HTML tag at ``start``.

    Only syntactic HTML is recognized: a tag name must start with a letter and
    contain only letters, digits or hyphens, so autolinks such as
    ``<https://example.test>`` and ``<user@example.test>`` stay literal text.
    Comments, declarations and processing instructions are consumed up to their
    terminator with the same bounded budget.
    """
    if start + 1 >= len(text):
        return None
    next_char = text[start + 1]
    if next_char == '!':
        if text.startswith('<!--', start):
            cursor = start + 4
            while cursor + 2 <= len(text):
                if not budget.spend():
                    return None
                if text.startswith('-->', cursor):
                    return cursor + 2
                cursor += 1
            return None
        cursor = start + 2
    elif next_char == '?':
        cursor = start + 2
    else:
        cursor = start + 1
        if text[cursor] == '/':
            cursor += 1
        name_start = cursor
        while cursor < len(text) and (text[cursor].isalnum() or text[cursor] == '-'):
            if not budget.spend():
                return None
            cursor += 1
        if cursor == name_start or not text[name_start].isalpha():
            return None
        if cursor < len(text) and text[cursor] not in ' \t\r\n/>':
            return None
    quote: str | None = None
    while cursor < len(text):
        if not budget.spend():
            return None
        char = text[cursor]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in {'"', "'"}:
            quote = char
        elif char == '>':
            return cursor
        elif char == '<':
            return None
        cursor += 1
    return None


def _markdown_html_tag_name(text: str, start: int) -> str | None:
    """Return the lowercase name of an opening HTML tag, or None for closers."""
    cursor = start + 1
    if cursor < len(text) and text[cursor] == '/':
        return None
    name_start = cursor
    while cursor < len(text) and (text[cursor].isalnum() or text[cursor] == '-'):
        cursor += 1
    if cursor == name_start or not text[name_start].isalpha():
        return None
    return text[name_start:cursor].lower()


def _markdown_html_ignored_end(text: str, tag_name: str, start: int) -> int:
    """Return the index just past a closing ignored tag, or the text end.

    The compiled pattern searches the original string at ``start`` instead of
    slicing the remaining suffix, so many adjacent ignored blocks stay linear.
    """
    closing = _MARKDOWN_HTML_IGNORED_END[tag_name].search(text, start)
    if closing is None:
        return len(text)
    return closing.end()


def _markdown_link_destination_end(
    text: str,
    close_bracket: int,
    budget: _MarkdownInlineScanBudget,
) -> int | None:
    if close_bracket + 1 >= len(text) or text[close_bracket + 1] != '(':
        return None
    cursor = close_bracket + 2
    while cursor < len(text) and text[cursor] in ' \t\r\n':
        if not budget.spend():
            return None
        cursor += 1
    if cursor < len(text) and text[cursor] == '<':
        if not budget.spend():
            return None
        cursor += 1
        while cursor < len(text) and text[cursor] != '>':
            if not budget.spend():
                return None
            if text[cursor] == '\\' and cursor + 1 < len(text):
                cursor += 2
                continue
            if text[cursor] in '\r\n':
                return None
            cursor += 1
        if cursor >= len(text) or text[cursor] != '>':
            return None
        cursor += 1
    else:
        parentheses = 0
        while cursor < len(text):
            if not budget.spend():
                return None
            char = text[cursor]
            if char == '\\' and cursor + 1 < len(text):
                cursor += 2
                continue
            if char == '(':
                parentheses += 1
            elif char == ')':
                if parentheses == 0:
                    break
                parentheses -= 1
            elif char in ' \t\r\n':
                break
            cursor += 1
        if parentheses != 0:
            return None
    while cursor < len(text) and text[cursor] in ' \t\r\n':
        if not budget.spend():
            return None
        cursor += 1
    if cursor < len(text) and text[cursor] in {'"', "'", '('}:
        if not budget.spend():
            return None
        opening = text[cursor]
        closing_quote = ')' if opening == '(' else opening
        cursor += 1
        while cursor < len(text):
            if not budget.spend():
                return None
            char = text[cursor]
            if char == '\\' and cursor + 1 < len(text):
                cursor += 2
                continue
            if char == closing_quote:
                cursor += 1
                break
            cursor += 1
        else:
            return None
        while cursor < len(text) and text[cursor] in ' \t\r\n':
            if not budget.spend():
                return None
            cursor += 1
    if cursor >= len(text) or text[cursor] != ')':
        return None
    return cursor + 1


def _markdown_code_span_closers(text: str) -> dict[int, int]:
    runs_by_length: dict[int, list[tuple[int, int]]] = {}
    index = 0
    while index < len(text):
        if text[index] != '`':
            index += 1
            continue
        run_end = index + 1
        while run_end < len(text) and text[run_end] == '`':
            run_end += 1
        runs_by_length.setdefault(run_end - index, []).append((index, run_end))
        index = run_end
    closers: dict[int, int] = {}
    for runs in runs_by_length.values():
        for (start, _), (_, next_end) in zip(runs, runs[1:], strict=False):
            closers[start] = next_end
    return closers


def _normalize_markdown_label(label: str) -> str:
    """Normalize a link or footnote label the way CommonMark matches them."""
    return ' '.join(label.split()).casefold()


def _markdown_reference_label_end(
    text: str,
    start: int,
    budget: _MarkdownInlineScanBudget,
) -> int | None:
    """Return the closing ``]`` of a reference label starting at ``start``."""
    cursor = start + 1
    while cursor < len(text):
        if not budget.spend():
            return None
        char = text[cursor]
        if char == '\\' and cursor + 1 < len(text):
            cursor += 2
            continue
        if char == ']':
            return cursor
        if char == '[':
            return None
        cursor += 1
    return None


def _normalize_markdown_inline(
    text: str,
    *,
    reference_labels: frozenset[str] = frozenset(),
    footnote_labels: frozenset[str] = frozenset(),
) -> str:
    """Keep readable text from inline Markdown.

    Inline links and images keep their display or alt text. Full, collapsed,
    shortcut and image reference links resolve through ``reference_labels`` and
    keep their text; footnote references with a known definition become a
    plain ``[label]`` marker. Raw HTML tags are removed while their text content
    stays, ``<br>`` becomes a space, and comments plus script/style bodies are
    dropped. Unresolved or unfinished markup stays literal.
    """
    if '[' not in text and '<' not in text:
        return text
    budget = _MarkdownInlineScanBudget(len(text))
    code_span_closers = _markdown_code_span_closers(text) if '`' in text else {}
    parts: list[str] = []
    bracket_stack: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    literal_start = 0
    while index < length:
        char = text[index]
        if char == '\\' and index + 1 < length:
            index += 2
            continue
        if char == '`':
            run_end = index + 1
            while run_end < length and text[run_end] == '`':
                run_end += 1
            closing_end = code_span_closers.get(index)
            index = closing_end if closing_end is not None else run_end
            continue
        if (
            char == '<'
            and index + 1 < length
            and (text[index + 1].isalpha() or text[index + 1] in '/!?')
        ):
            tag_end = _markdown_html_tag_end(text, index, budget)
            if tag_end is not None:
                if literal_start < index:
                    parts.append(text[literal_start:index])
                tag_name = _markdown_html_tag_name(text, index)
                if tag_name == 'br':
                    parts.append(' ')
                index = tag_end + 1
                if tag_name in _MARKDOWN_HTML_IGNORED_TAGS:
                    # HTML ignores a self-closing slash on non-void elements, so
                    # <script/>, <style/>, <noscript/> and <template/> still open
                    # an element whose body runs to the closing tag.
                    index = _markdown_html_ignored_end(text, tag_name, index)
                literal_start = index
                continue
            if budget.exhausted:
                break
        if char == '!' and index + 1 < length and text[index + 1] == '[':
            if literal_start < index:
                parts.append(text[literal_start:index])
            bracket_stack.append((len(parts), index + 2))
            parts.append('![')
            index += 2
            literal_start = index
            continue
        if char == '[':
            if literal_start < index:
                parts.append(text[literal_start:index])
            bracket_stack.append((len(parts), index + 1))
            parts.append('[')
            index += 1
            literal_start = index
            continue
        if char == ']' and bracket_stack:
            open_index, content_start = bracket_stack.pop()
            raw_content = text[content_start:index]
            destination_end = (
                _markdown_link_destination_end(text, index, budget)
                if index + 1 < length and text[index + 1] == '('
                else None
            )
            if destination_end is not None:
                if literal_start < index:
                    parts.append(text[literal_start:index])
                parts[open_index] = ''
                index = destination_end
                literal_start = destination_end
                continue
            if budget.exhausted:
                break
            if raw_content.startswith('^') and footnote_labels:
                label_text = raw_content[1:]
                if _normalize_markdown_label(label_text) in footnote_labels:
                    parts[open_index] = ''
                    parts.append(f'[{label_text}]')
                    index += 1
                    literal_start = index
                    continue
            reference_end = (
                _markdown_reference_label_end(text, index + 1, budget)
                if index + 1 < length and text[index + 1] == '['
                else None
            )
            if reference_end is not None:
                label_text = text[index + 2 : reference_end]
                if not label_text.strip():
                    label_text = raw_content
                if _normalize_markdown_label(label_text) in reference_labels:
                    if literal_start < index:
                        parts.append(text[literal_start:index])
                    parts[open_index] = ''
                    index = reference_end + 1
                    literal_start = index
                    continue
            if reference_labels and _normalize_markdown_label(raw_content) in reference_labels:
                if literal_start < index:
                    parts.append(text[literal_start:index])
                parts[open_index] = ''
                index += 1
                literal_start = index
                continue
            if budget.exhausted:
                break
        index += 1
    if literal_start < length:
        parts.append(text[literal_start:])
    return ''.join(parts)


def _markdown_frontmatter_end(lines: list[str]) -> int:
    """Return the body start after leading YAML frontmatter, or 0 if absent.

    Frontmatter is recognized only when the first line is a ``---`` delimiter
    and a later ``---`` closes it. Its lines are metadata, not Markdown blocks,
    so they neither become Setext headings nor pollute the heading outline.
    """
    if not lines:
        return 0
    if lines[0].rstrip('\r\n').rstrip(' \t') != '---':
        return 0
    for index in range(1, len(lines)):
        if lines[index].rstrip('\r\n').rstrip(' \t') == '---':
            return index + 1
    return 0


def _markdown_leading_indent(line: str) -> int:
    return _markdown_indentation_width(line[: len(line) - len(line.lstrip(' \t'))])


def _strip_markdown_indent(line: str, width: int) -> str:
    consumed = 0
    index = 0
    while index < len(line) and consumed < width and line[index] in ' \t':
        consumed += 4 - (consumed % 4) if line[index] == '\t' else 1
        index += 1
    return line[index:]


def _collect_markdown_definitions(
    lines: list[str],
    *,
    start: int,
) -> tuple[frozenset[str], frozenset[str], dict[int, str], frozenset[int]]:
    """Collect link and footnote definitions outside fenced code.

    Returns reference labels, footnote labels, normalized footnote text keyed by
    the definition's first line, and every line that belongs to a definition.
    Labels match case-insensitively with collapsed whitespace. Definitions are
    recognized only where a block may start (document start, after a blank line,
    heading, fence, thematic break or another definition), so a ``[label]:
    value`` line that continues a paragraph stays ordinary text.
    """
    reference_labels: set[str] = set()
    footnote_labels: set[str] = set()
    footnote_blocks: dict[int, str] = {}
    definition_lines: set[int] = set()
    fence_marker: str | None = None
    block_start = True
    index = start
    while index < len(lines):
        clean = lines[index].rstrip('\r\n')
        stripped = clean.strip()
        if fence_marker is not None:
            if _is_markdown_fence_closer(clean, fence_marker):
                fence_marker = None
                block_start = True
            index += 1
            continue
        fence = re.match(r'^\s*(```+|~~~+)', clean)
        if fence is not None:
            fence_marker = fence.group(1)
            block_start = False
            index += 1
            continue
        if not stripped:
            block_start = True
            index += 1
            continue
        if block_start:
            footnote = _MARKDOWN_FOOTNOTE_DEFINITION.match(clean)
            if footnote is not None:
                label_text = footnote.group(1).strip()
                content_lines = [footnote.group(2).rstrip()]
                definition_lines.add(index)
                cursor = index + 1
                while cursor < len(lines):
                    raw = lines[cursor].rstrip('\r\n')
                    if not raw.strip():
                        lookahead = cursor + 1
                        while lookahead < len(lines) and not lines[lookahead].strip():
                            lookahead += 1
                        if (
                            lookahead < len(lines)
                            and _markdown_leading_indent(lines[lookahead]) >= 4
                        ):
                            content_lines.append('')
                            definition_lines.add(cursor)
                            cursor += 1
                            continue
                        break
                    if _markdown_leading_indent(raw) < 4:
                        break
                    content_lines.append(_strip_markdown_indent(raw, 4))
                    definition_lines.add(cursor)
                    cursor += 1
                content = '\n'.join(content_lines).strip()
                if label_text:
                    footnote_labels.add(_normalize_markdown_label(label_text))
                    footnote_blocks[index] = f'[{label_text}] {content}'.strip()
                index = cursor
                block_start = True
                continue
            reference = _MARKDOWN_REFERENCE_DEFINITION.match(clean)
            if reference is not None:
                label = _normalize_markdown_label(reference.group(1))
                if label:
                    reference_labels.add(label)
                    definition_lines.add(index)
                index += 1
                block_start = True
                continue
        if _MARKDOWN_ATX_HEADING.match(clean) is not None or _MARKDOWN_SETEXT_UNDERLINE.match(
            clean
        ):
            block_start = True
            index += 1
            continue
        block_start = False
        index += 1
    return (
        frozenset(reference_labels),
        frozenset(footnote_labels),
        footnote_blocks,
        frozenset(definition_lines),
    )


def _parse_markdown(text: str, *, document_id: str) -> list[DocumentSourceBlock]:
    """Parse Markdown with block-local normalized character offsets.

    Markdown block text removes heading markers, block-quote markers and line
    endings, uses link display text and image alt text, labels table cells with
    column headers, drops code fences, and keeps list continuation lines with
    their list item. Leading YAML frontmatter becomes metadata paragraph blocks
    (one per non-empty line, outside the heading outline), link and footnote
    definitions are collected and normalized, and embedded HTML tags are
    removed while their text content stays. Raw document offsets cannot address
    normalized block text that is later split into chunks. Each block therefore
    records a 0-based, half-open Python ``str`` code-point range into its own
    normalized ``text`` (``char_start=0``, ``char_end=len(text)``), matching the
    HTML and DOCX adapters. Document order and structure remain in ``sequence``,
    ``section_path``, ``table_index`` and ``row_index``. Table headers use row
    index 0, data rows are numbered sequentially from 1 (the delimiter row is
    not emitted), and escaped pipes and pipes inside inline code spans remain
    inside their normalized cell text. Short rows keep column alignment as
    labeled empty cells, and cells beyond the header width keep an explicit
    ``column N`` label.
    """
    blocks: list[DocumentSourceBlock] = []
    heading_outline = _HeadingOutline()
    paragraph_lines: list[str] = []
    list_item_lines: list[str] = []
    list_content_indent = 0
    list_after_blank = False
    code_lines: list[str] = []
    code_marker: str | None = None
    code_in_blockquote = False
    table_lines: list[str] = []
    table_index = 0
    in_blockquote = False
    blockquote_heading_snapshot: tuple[tuple[int, str], ...] | None = None

    def section_path() -> tuple[str, ...]:
        return heading_outline.section_path()

    def emit(
        value: str,
        block_type: Literal['paragraph', 'heading', 'list_item', 'table_row', 'code_block'],
        *,
        row_index: int | None = None,
        current_table: int | None = None,
    ) -> None:
        value = value.strip()
        blocks.append(
            _block(
                document_id=document_id,
                source_format='md',
                sequence=len(blocks),
                text=value,
                block_type=block_type,
                char_start=0,
                char_end=len(value),
                section_path=section_path(),
                table_index=current_table,
                row_index=row_index,
            )
        )

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        value = _normalize_markdown_inline(
            ''.join(paragraph_lines).strip(),
            reference_labels=reference_labels,
            footnote_labels=footnote_labels,
        ).strip()
        paragraph_lines.clear()
        if value:
            emit(value, 'paragraph')

    def flush_list_item() -> None:
        nonlocal list_item_lines, list_content_indent, list_after_blank
        if not list_item_lines:
            return
        value = _normalize_markdown_inline(
            '\n'.join(list_item_lines).strip(),
            reference_labels=reference_labels,
            footnote_labels=footnote_labels,
        ).strip()
        list_item_lines = []
        list_content_indent = 0
        list_after_blank = False
        if value:
            emit(value, 'list_item')

    def flush_table() -> None:
        nonlocal table_index
        if not table_lines:
            return
        rows = [
            [
                _normalize_markdown_inline(
                    cell,
                    reference_labels=reference_labels,
                    footnote_labels=footnote_labels,
                )
                for cell in _markdown_cells(line)
            ]
            for line in table_lines
        ]
        headers = rows[0] if rows else []
        emitted_row_index = 0
        for source_row_index, cells in enumerate(rows):
            if source_row_index == 1 and _is_markdown_separator_row(cells):
                continue
            if source_row_index == 0:
                formatted = ' | '.join(cells)
            else:
                formatted = _format_markdown_table_data_row(headers, cells)
            emit(
                formatted,
                'table_row',
                row_index=emitted_row_index,
                current_table=table_index,
            )
            emitted_row_index += 1
        table_index += 1
        table_lines.clear()

    def transition_blockquote(quoted: bool) -> None:
        nonlocal blockquote_heading_snapshot, in_blockquote
        if quoted == in_blockquote:
            return
        flush_paragraph()
        flush_table()
        flush_list_item()
        if quoted:
            blockquote_heading_snapshot = heading_outline.snapshot()
        else:
            if blockquote_heading_snapshot is not None:
                heading_outline.restore(blockquote_heading_snapshot)
            blockquote_heading_snapshot = None
        in_blockquote = quoted

    lines = text.splitlines(keepends=True)
    body_start = _markdown_frontmatter_end(lines)
    (
        reference_labels,
        footnote_labels,
        footnote_blocks,
        definition_lines,
    ) = _collect_markdown_definitions(lines, start=body_start)
    for frontmatter_line in lines[1 : body_start - 1] if body_start else ():
        metadata = frontmatter_line.rstrip('\r\n').strip()
        if metadata:
            emit(metadata, 'paragraph')
    for line_index, line in enumerate(lines):
        if line_index < body_start:
            continue
        clean = line.rstrip('\r\n')
        line_ending = line[len(clean) :]
        quote_content, is_blockquote = _strip_markdown_blockquote_prefix(clean)

        if code_marker is not None:
            if code_in_blockquote and not is_blockquote:
                if code_lines:
                    emit('\n'.join(code_lines), 'code_block')
                code_lines = []
                code_marker = None
                code_in_blockquote = False
                transition_blockquote(False)
            else:
                code_line = quote_content if code_in_blockquote else clean
                if _is_markdown_fence_closer(code_line, code_marker):
                    emit('\n'.join(code_lines), 'code_block')
                    code_lines = []
                    code_marker = None
                    code_in_blockquote = False
                else:
                    code_lines.append(code_line)
                continue

        transition_blockquote(is_blockquote)

        if line_index in definition_lines:
            flush_paragraph()
            flush_table()
            flush_list_item()
            footnote_text = footnote_blocks.get(line_index)
            if footnote_text is not None:
                normalized_note = _normalize_markdown_inline(
                    footnote_text,
                    reference_labels=reference_labels,
                    footnote_labels=footnote_labels,
                )
                if normalized_note:
                    emit(normalized_note, 'paragraph')
            continue

        content = quote_content if is_blockquote else clean
        stripped = content.strip()
        content_line = content + line_ending

        if not stripped:
            flush_paragraph()
            flush_table()
            if list_item_lines:
                list_after_blank = True
            continue

        fence = re.match(r'^\s*(```+|~~~+)', content)
        if fence:
            flush_paragraph()
            flush_table()
            flush_list_item()
            code_marker = fence.group(1)
            code_in_blockquote = is_blockquote
            code_lines = []
            continue

        setext = _MARKDOWN_SETEXT_UNDERLINE.match(content)
        if setext and paragraph_lines:
            title = _normalize_markdown_inline(
                ''.join(paragraph_lines).strip(),
                reference_labels=reference_labels,
                footnote_labels=footnote_labels,
            ).strip()
            paragraph_lines.clear()
            flush_list_item()
            if title:
                level = 1 if setext.group(1).startswith('=') else 2
                heading_outline.push(level, title)
                emit(title, 'heading')
            continue

        atx = _MARKDOWN_ATX_HEADING.match(content)
        if atx is not None:
            raw_title = (atx.group(2) or '').rstrip(' \t')
            closing_hashes = _MARKDOWN_ATX_CLOSING.search(raw_title)
            if closing_hashes is not None:
                raw_title = raw_title[: closing_hashes.start()]
            title = _normalize_markdown_inline(
                raw_title.strip(),
                reference_labels=reference_labels,
                footnote_labels=footnote_labels,
            ).strip()
            if title:
                flush_paragraph()
                flush_table()
                flush_list_item()
                level = len(atx.group(1))
                heading_outline.push(level, title)
                emit(title, 'heading')
                continue

        next_raw = lines[line_index + 1].rstrip('\r\n') if line_index + 1 < len(lines) else ''
        if is_blockquote:
            next_quote_content, next_is_blockquote = _strip_markdown_blockquote_prefix(next_raw)
            next_line = (next_quote_content if next_is_blockquote else next_raw).strip()
        else:
            next_line = next_raw.strip()
        if _is_markdown_table_row(stripped, next_line=next_line, inside_table=bool(table_lines)):
            flush_paragraph()
            flush_list_item()
            table_lines.append(stripped)
            continue
        if table_lines:
            flush_table()

        list_match = _MARKDOWN_LIST_ITEM.match(content)
        if list_match is not None:
            flush_paragraph()
            flush_table()
            flush_list_item()
            list_item_lines = [stripped]
            list_content_indent = _markdown_indentation_width(list_match.group(0))
            list_after_blank = False
            continue

        if list_item_lines and _MARKDOWN_THEMATIC_BREAK.match(content):
            flush_list_item()

        if list_item_lines:
            leading = content[: len(content) - len(content.lstrip(' \t'))]
            indentation = _markdown_indentation_width(leading)
            if list_after_blank and indentation < list_content_indent:
                flush_list_item()
            else:
                list_item_lines.append(content)
                list_after_blank = False
                continue

        paragraph_lines.append(content_line)

    if code_marker is not None and code_lines:
        emit('\n'.join(code_lines), 'code_block')
    flush_paragraph()
    flush_table()
    flush_list_item()
    return blocks


_MARKDOWN_DELIMITER_CELL = re.compile(r':?-+:?')


def _markdown_code_span_end(text: str, start: int, closers: dict[int, int]) -> int:
    """Return the end of the backtick run starting at ``start``."""
    run_end = start + 1
    while run_end < len(text) and text[run_end] == '`':
        run_end += 1
    return closers.get(start, run_end)


def _markdown_cells(line: str) -> list[str]:
    """Split one table row on delimiter pipes.

    Escaped pipes (``\\|``) and pipes inside matched inline code spans stay in
    their cell. Code span content is copied literally, with variable-length
    backtick runs matched by :func:`_markdown_code_span_closers`.
    """
    text = line.strip()
    code_span_closers = _markdown_code_span_closers(text) if '`' in text else {}
    cells: list[str] = []
    current: list[str] = []
    index = 0
    last_delimiter = -1
    while index < len(text):
        char = text[index]
        if char == '\\' and index + 1 < len(text):
            escaped = text[index + 1]
            current.append(escaped if escaped in {'\\', '|'} else f'\\{escaped}')
            index += 2
            continue
        if char == '`':
            span_end = _markdown_code_span_end(text, index, code_span_closers)
            current.append(text[index:span_end])
            index = span_end
            continue
        if char == '|':
            cells.append(''.join(current).strip())
            current = []
            last_delimiter = index
        else:
            current.append(char)
        index += 1
    cells.append(''.join(current).strip())
    if text.startswith('|') and len(cells) > 1:
        cells = cells[1:]
    if last_delimiter == len(text) - 1 and len(cells) > 1:
        cells = cells[:-1]
    return cells


def _has_unescaped_markdown_pipe(line: str) -> bool:
    text = line.strip()
    code_span_closers = _markdown_code_span_closers(text) if '`' in text else {}
    index = 0
    while index < len(text):
        char = text[index]
        if char == '\\' and index + 1 < len(text):
            index += 2
            continue
        if char == '`':
            index = _markdown_code_span_end(text, index, code_span_closers)
            continue
        if char == '|':
            return True
        index += 1
    return False


def _format_markdown_table_data_row(headers: list[str], cells: list[str]) -> str:
    """Label every data cell by column, padding short rows and keeping extras.

    Missing trailing cells keep their column alignment as labeled empty cells,
    and cells beyond the header width keep their content under a stable
    ``column N`` label instead of being silently merged into the last header.
    """
    column_count = max(len(headers), len(cells))
    formatted: list[str] = []
    for index in range(column_count):
        header = headers[index] if index < len(headers) else ''
        label = header or f'column {index + 1}'
        cell = cells[index] if index < len(cells) else ''
        formatted.append(f'{label}: {cell}' if cell else f'{label}:')
    return ' | '.join(formatted)


def _is_markdown_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(_MARKDOWN_DELIMITER_CELL.fullmatch(cell) for cell in cells)


def _is_markdown_table_row(line: str, *, next_line: str, inside_table: bool) -> bool:
    if not _has_unescaped_markdown_pipe(line):
        return False
    if inside_table:
        return True
    cells = _markdown_cells(line)
    separator_cells = _markdown_cells(next_line)
    return (
        _has_unescaped_markdown_pipe(next_line)
        and len(separator_cells) == len(cells)
        and _is_markdown_separator_row(separator_cells)
    )


def _parse_docx(content: bytes, *, document_id: str) -> ParsedTextDocument:
    if not content.startswith(b'PK'):
        raise DocumentParseError('DOCX input is missing the ZIP package signature')
    archive = _open_docx_archive(BytesIO(content))
    with archive:
        return _parse_docx_archive(archive, document_id=document_id)


def _parse_docx_file(path: Path, *, document_id: str) -> ParsedTextDocument:
    with path.open('rb') as stream:
        if stream.read(2) != b'PK':
            raise DocumentParseError('DOCX input is missing the ZIP package signature')
    archive = _open_docx_archive(path)
    with archive:
        return _parse_docx_archive(archive, document_id=document_id)


def _open_docx_archive(source: BytesIO | Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(source)
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        NotImplementedError,
        EOFError,
        UnicodeDecodeError,
    ) as error:
        raise DocumentParseError('DOCX package is invalid') from error
    except RuntimeError as error:
        detail = str(error).lower()
        if 'encrypt' in detail or 'password' in detail:
            raise DocumentParseError('DOCX package contains encrypted content') from error
        raise


def _validate_docx_archive(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members = archive.infolist()
    if len(members) > _DOCX_MAX_MEMBERS:
        raise DocumentParseError('DOCX package contains too many members')
    if len({item.filename for item in members}) != len(members):
        raise DocumentParseError('DOCX package contains duplicate member names')
    if any(item.flag_bits & _DOCX_ENCRYPTED_FLAGS for item in members):
        raise DocumentParseError('DOCX package contains encrypted content')
    total_size = sum(item.file_size for item in members)
    if total_size > _DOCX_MAX_UNCOMPRESSED_BYTES:
        raise DocumentParseError('DOCX package expands beyond the allowed size')
    if any(
        item.file_size > 1_000_000 and item.file_size / max(item.compress_size, 1) > 200
        for item in members
    ):
        raise DocumentParseError('DOCX package has a suspicious compression ratio')
    return {item.filename: item for item in members}


def _read_docx_xml_member(
    archive: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    *,
    missing_message: str,
    too_large_message: str,
) -> bytes:
    if member.file_size > _DOCX_MAX_XML_BYTES:
        raise DocumentParseError(too_large_message)
    try:
        content = archive.read(member.filename)
    except KeyError as error:
        raise DocumentParseError(missing_message) from error
    except (UnicodeDecodeError, zipfile.BadZipFile) as error:
        raise DocumentParseError('DOCX package member is corrupted') from error
    except NotImplementedError as error:
        detail = str(error).lower()
        if 'encrypt' in detail or 'password' in detail:
            raise DocumentParseError('DOCX package contains encrypted content') from error
        raise DocumentParseError('DOCX package member uses unsupported compression') from error
    except (EOFError, lzma.LZMAError, zlib.error) as error:
        raise DocumentParseError('DOCX package member is corrupted') from error
    except RuntimeError as error:
        detail = str(error).lower()
        if 'encrypt' in detail or 'password' in detail:
            raise DocumentParseError('DOCX package contains encrypted content') from error
        if 'compression requires the (missing)' in detail:
            raise
        raise DocumentParseError('DOCX package member cannot be read') from error
    if len(content) > _DOCX_MAX_XML_BYTES:
        raise DocumentParseError(too_large_message)
    return content


def _reject_docx_xml_declarations(xml_bytes: bytes) -> None:
    """Reject DTD and entity declarations before ElementTree can expand them.

    The scan drops NUL bytes first: UTF-16 and UTF-32 payloads interleave ASCII
    markup with NULs, so a raw byte comparison misses declarations that expat
    still honors. NUL is not valid XML content, so dropping it cannot hide a
    declaration in any encoding expat accepts, and ASCII-compatible encodings
    are unaffected.
    """

    normalized = xml_bytes.replace(b'\x00', b'').upper()
    if b'<!DOCTYPE' in normalized or b'<!ENTITY' in normalized:
        raise DocumentParseError('DOCX XML declarations are not accepted')


def _parse_docx_xml(xml_bytes: bytes, *, description: str) -> ElementTree.Element:
    _reject_docx_xml_declarations(xml_bytes)
    try:
        return ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as error:
        raise DocumentParseError(f'DOCX {description} XML is invalid') from error


def _iter_docx_elements(root: ElementTree.Element) -> Iterator[ElementTree.Element]:
    """Yield ``root`` and its descendants in document order without recursion.

    ``ElementTree.Element.iter`` delegates through nested generators, so a
    deeply nested but size-valid package part can exhaust the interpreter
    recursion limit. An explicit stack keeps traversal depth independent of the
    Python call stack.
    """

    pending = [root]
    while pending:
        element = pending.pop()
        yield element
        children = list(element)
        pending.extend(children[::-1])


def _reject_docx_alt_chunk(root: ElementTree.Element, *, description: str) -> None:
    """Fail loudly instead of silently dropping embedded altChunk content.

    ``w:altChunk`` points at an alternative-format part through a relationship.
    Resolving it would mean following relationship targets and parsing foreign
    payloads, so unsupported embedded content is reported to the caller rather
    than skipped.
    """

    alt_chunk_tag = f'{{{_W_NS}}}altChunk'
    if any(element.tag == alt_chunk_tag for element in _iter_docx_elements(root)):
        raise DocumentParseError(
            f'DOCX {description} contains embedded altChunk content, which is not '
            'supported; convert or merge the embedded content into native '
            'WordprocessingML and retry'
        )


def _docx_auxiliary_parts(
    members: dict[str, zipfile.ZipInfo],
) -> list[tuple[str, _DocxPartRole]]:
    headers: list[tuple[str, str]] = []
    footers: list[tuple[str, str]] = []
    for name in members:
        if len(name) > SOURCE_PART_PATH_MAX_LENGTH:
            continue
        header_match = _DOCX_HEADER_PART_RE.fullmatch(name)
        if header_match is not None:
            headers.append((header_match.group(1), name))
            continue
        footer_match = _DOCX_FOOTER_PART_RE.fullmatch(name)
        if footer_match is not None:
            footers.append((footer_match.group(1), name))
    headers.sort(key=lambda item: (len(item[0]), item[0]))
    footers.sort(key=lambda item: (len(item[0]), item[0]))
    parts: list[tuple[str, _DocxPartRole]] = [(name, 'header') for _, name in headers]
    parts.extend((name, 'footer') for _, name in footers)
    if _DOCX_FOOTNOTES_PART in members:
        parts.append((_DOCX_FOOTNOTES_PART, 'footnote'))
    if _DOCX_ENDNOTES_PART in members:
        parts.append((_DOCX_ENDNOTES_PART, 'endnote'))
    if _DOCX_COMMENTS_PART in members:
        parts.append((_DOCX_COMMENTS_PART, 'comment'))
    return parts


def _parse_docx_archive(archive: zipfile.ZipFile, *, document_id: str) -> ParsedTextDocument:
    members = _validate_docx_archive(archive)
    main_member = members.get(_DOCX_MAIN_DOCUMENT)
    if main_member is None:
        raise DocumentParseError('DOCX package has no main document content')
    xml_bytes = _read_docx_xml_member(
        archive,
        main_member,
        missing_message='DOCX package has no main document content',
        too_large_message='DOCX main document content is too large',
    )
    root = _parse_docx_xml(xml_bytes, description='main document')
    _reject_docx_alt_chunk(root, description='main document')
    body = root.find('w:body', _NS)
    if body is None:
        raise DocumentParseError('DOCX has no document body')
    blocks: list[DocumentSourceBlock] = []
    table_index = _append_docx_blocks(
        body,
        document_id=document_id,
        blocks=blocks,
        table_index=0,
    )
    for part_path, part_role in _docx_auxiliary_parts(members):
        part_xml = _read_docx_xml_member(
            archive,
            members[part_path],
            missing_message='DOCX package part is missing',
            too_large_message='DOCX package part content is too large',
        )
        part_root = _parse_docx_xml(part_xml, description=f'{part_role} part')
        _reject_docx_alt_chunk(part_root, description=f'{part_role} part')
        table_index = _append_docx_auxiliary_part(
            part_path,
            part_role,
            part_root,
            document_id=document_id,
            blocks=blocks,
            table_index=table_index,
        )
    return _build_parsed_text_document(
        source_format='docx',
        content_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        parser_version='docx-structure-v2',
        source_blocks=blocks,
    )


def _docx_style_value(element: ElementTree.Element) -> str:
    style_element = element.find('w:pPr/w:pStyle', _NS)
    if style_element is None:
        return ''
    return style_element.get(f'{{{_W_NS}}}val', '')


def _docx_heading_level(element: ElementTree.Element) -> int | None:
    style = _docx_style_value(element)
    if style:
        heading_match = _DOCX_HEADING_STYLE_RE.fullmatch(style)
        if heading_match is not None:
            return int(heading_match.group(1))
    outline_element = element.find('w:pPr/w:outlineLvl', _NS)
    if outline_element is None:
        return None
    raw_value = outline_element.get(f'{{{_W_NS}}}val')
    if raw_value is None:
        return None
    try:
        outline_level = int(raw_value)
    except (TypeError, ValueError):
        return None
    if 0 <= outline_level <= 8:
        return outline_level + 1
    return None


def _append_docx_blocks(
    container: ElementTree.Element,
    *,
    document_id: str,
    blocks: list[DocumentSourceBlock],
    table_index: int,
    part_path: str | None = None,
    part_role: _DocxPartRole | None = None,
) -> int:
    heading_outline = _HeadingOutline()
    for element in container:
        if element.tag == f'{{{_W_NS}}}p':
            value = _docx_paragraph_text(element)
            if not value:
                continue
            style = _docx_style_value(element)
            level = _docx_heading_level(element)
            if level is not None:
                heading_outline.push(level, value)
                block_type: Literal['paragraph', 'heading', 'list_item'] = 'heading'
            elif element.find('w:pPr/w:numPr', _NS) is not None or style.lower().startswith('list'):
                block_type = 'list_item'
            else:
                block_type = 'paragraph'
            blocks.append(
                _block(
                    document_id=document_id,
                    source_format='docx',
                    sequence=len(blocks),
                    text=value,
                    block_type=block_type,
                    char_start=0,
                    char_end=len(value),
                    section_path=heading_outline.section_path(),
                    part_path=part_path,
                    part_role=part_role,
                )
            )
        elif element.tag == f'{{{_W_NS}}}tbl':
            table_index = _append_docx_table(
                element,
                document_id=document_id,
                blocks=blocks,
                table_index=table_index,
                heading_outline=heading_outline,
                part_path=part_path,
                part_role=part_role,
            )
    return table_index


class _DocxTableFrame:
    """Iteration state for one open table while nested tables are walked."""

    __slots__ = (
        'header_cells',
        'nested_index',
        'nested_tables',
        'row_index',
        'rows',
        'table_index',
    )

    def __init__(self, table: ElementTree.Element, table_index: int) -> None:
        self.table_index = table_index
        self.rows = table.findall('w:tr', _NS)
        self.row_index = 0
        self.header_cells: list[str] = []
        self.nested_tables: list[ElementTree.Element] = []
        self.nested_index = 0


def _append_docx_table(
    table: ElementTree.Element,
    *,
    document_id: str,
    blocks: list[DocumentSourceBlock],
    table_index: int,
    heading_outline: _HeadingOutline,
    part_path: str | None,
    part_role: _DocxPartRole | None,
) -> int:
    """Emit table rows in document order while walking nested tables iteratively.

    A nested table gets its own global ``table_index`` and is emitted right
    after the row that contains it, so its cells are neither flattened into the
    parent cell text nor confused with the parent table. Only rows Word marks
    with ``w:trPr/w:tblHeader`` supply column labels for later rows; an
    unmarked first row stays plain data. An explicit frame stack preserves that
    order without tying depth to the Python call stack, since table nesting is
    attacker-controlled and package size alone does not bound it.
    """

    frames = [_DocxTableFrame(table, table_index)]
    table_index += 1
    while frames:
        frame = frames[-1]
        if frame.nested_index < len(frame.nested_tables):
            nested_table = frame.nested_tables[frame.nested_index]
            frame.nested_index += 1
            frames.append(_DocxTableFrame(nested_table, table_index))
            table_index += 1
            continue
        if frame.row_index >= len(frame.rows):
            frames.pop()
            continue
        row = frame.rows[frame.row_index]
        row_index = frame.row_index
        frame.row_index += 1
        cells: list[str] = []
        nested_tables: list[ElementTree.Element] = []
        for cell in row.findall('w:tc', _NS):
            cell_text, cell_tables = _docx_cell_content(cell)
            cells.append(cell_text)
            nested_tables.extend(cell_tables)
        is_header = _docx_row_is_header(row)
        if is_header and not frame.header_cells:
            frame.header_cells = list(cells)
        if is_header:
            value = ' | '.join(cells)
        elif frame.header_cells:
            value = ' | '.join(
                f'{frame.header_cells[index]}: {cell}'
                if index < len(frame.header_cells) and frame.header_cells[index]
                else cell
                for index, cell in enumerate(cells)
            )
        else:
            value = ' | '.join(cells)
        if value.strip():
            blocks.append(
                _block(
                    document_id=document_id,
                    source_format='docx',
                    sequence=len(blocks),
                    text=value,
                    block_type='table_row',
                    char_start=0,
                    char_end=len(value),
                    section_path=heading_outline.section_path(),
                    table_index=frame.table_index,
                    row_index=row_index,
                    part_path=part_path,
                    part_role=part_role,
                )
            )
        frame.nested_tables = nested_tables
        frame.nested_index = 0
    return table_index


def _append_docx_auxiliary_part(
    part_path: str,
    part_role: _DocxPartRole,
    root: ElementTree.Element,
    *,
    document_id: str,
    blocks: list[DocumentSourceBlock],
    table_index: int,
) -> int:
    expected_root_tags: dict[_DocxPartRole, str] = {
        'header': f'{{{_W_NS}}}hdr',
        'footer': f'{{{_W_NS}}}ftr',
        'footnote': f'{{{_W_NS}}}footnotes',
        'endnote': f'{{{_W_NS}}}endnotes',
        'comment': f'{{{_W_NS}}}comments',
    }
    if root.tag != expected_root_tags[part_role]:
        raise DocumentParseError(f'DOCX {part_role} part XML root is invalid')
    item_tags: dict[_DocxPartRole, str] = {
        'footnote': f'{{{_W_NS}}}footnote',
        'endnote': f'{{{_W_NS}}}endnote',
        'comment': f'{{{_W_NS}}}comment',
    }
    item_tag = item_tags.get(part_role)
    if item_tag is not None:
        for item in root:
            if item.tag == item_tag:
                table_index = _append_docx_blocks(
                    item,
                    document_id=document_id,
                    blocks=blocks,
                    table_index=table_index,
                    part_path=part_path,
                    part_role=part_role,
                )
        return table_index
    return _append_docx_blocks(
        root,
        document_id=document_id,
        blocks=blocks,
        table_index=table_index,
        part_path=part_path,
        part_role=part_role,
    )


def _docx_paragraph_text(element: ElementTree.Element) -> str:
    parts: list[str] = []
    for child in _iter_docx_elements(element):
        if child.tag == f'{{{_W_NS}}}t':
            parts.append(child.text or '')
        elif child.tag == f'{{{_W_NS}}}tab':
            parts.append('\t')
        elif child.tag in {f'{{{_W_NS}}}br', f'{{{_W_NS}}}cr'}:
            parts.append('\n')
    return ''.join(parts).strip()


def _docx_cell_parts(
    element: ElementTree.Element,
) -> tuple[list[ElementTree.Element], list[ElementTree.Element]]:
    paragraphs: list[ElementTree.Element] = []
    tables: list[ElementTree.Element] = []
    pending = list(element)
    pending.reverse()
    while pending:
        child = pending.pop()
        if child.tag == f'{{{_W_NS}}}p':
            paragraphs.append(child)
        elif child.tag == f'{{{_W_NS}}}tbl':
            tables.append(child)
        else:
            children = list(child)
            pending.extend(children[::-1])
    return paragraphs, tables


def _docx_cell_content(element: ElementTree.Element) -> tuple[str, list[ElementTree.Element]]:
    """Return direct cell paragraph text plus nested tables, without flattening.

    Paragraphs inside a nested table belong to that table's own rows, so this
    walk stops at ``w:tbl`` and recurses only through wrappers such as
    ``w:sdt``/``w:customXml``. Each nested table is returned separately so the
    caller can emit it with its own table identity and source order.
    """

    paragraphs, tables = _docx_cell_parts(element)
    text = ' / '.join(value for value in (_docx_paragraph_text(p) for p in paragraphs) if value)
    return text, tables


def _docx_row_is_header(row: ElementTree.Element) -> bool:
    marker = row.find('w:trPr/w:tblHeader', _NS)
    if marker is None:
        return False
    value = marker.get(f'{{{_W_NS}}}val')
    return value is None or value.strip().lower() not in {'0', 'false', 'off'}


def _parse_doc(content: bytes, *, document_id: str) -> ParsedTextDocument:
    if not content.startswith(_DOC_OLE_MAGIC):
        raise DocumentParseError('DOC input is missing the legacy Microsoft Office signature')
    if len(content) > _DOC_MAX_INPUT_BYTES:
        raise DocumentParseError('DOC input exceeds the legacy parser size limit')
    executable = _require_antiword()
    with tempfile.TemporaryDirectory(prefix='graphiti-doc-') as temp_dir:
        source_path = Path(temp_dir) / 'source.doc'
        source_path.write_bytes(content)
        stdout, stderr, return_code = _run_antiword(executable, source_path)
    return _parsed_doc_output(stdout, stderr, return_code, document_id=document_id)


def _parse_doc_file(path: Path, *, document_id: str) -> ParsedTextDocument:
    with path.open('rb') as stream:
        if not stream.read(len(_DOC_OLE_MAGIC)).startswith(_DOC_OLE_MAGIC):
            raise DocumentParseError('DOC input is missing the legacy Microsoft Office signature')
    if path.stat().st_size > _DOC_MAX_INPUT_BYTES:
        raise DocumentParseError('DOC input exceeds the legacy parser size limit')
    executable = _require_antiword()
    stdout, stderr, return_code = _run_antiword(executable, path)
    return _parsed_doc_output(stdout, stderr, return_code, document_id=document_id)


def _require_antiword() -> str:
    executable = shutil.which('antiword')
    if executable is None:
        raise DocumentParseError('antiword is required to extract legacy DOC files')
    return executable


def _parsed_doc_output(
    stdout: bytes,
    stderr: bytes,
    return_code: int,
    *,
    document_id: str,
) -> ParsedTextDocument:
    if return_code != 0:
        # antiword's stderr is untrusted document/tool output and can embed the
        # source path or document content; only the bounded exit code is public.
        raise DocumentParseError(f'DOC extraction failed with exit code {return_code}')
    try:
        text = stdout.decode('utf-8', errors='strict')
    except UnicodeDecodeError:
        raise DocumentParseError('antiword did not return valid UTF-8 text') from None
    blocks = _blocks_from_paragraphs(text, document_id=document_id, source_format='doc')
    return _build_parsed_text_document(
        source_format='doc',
        content_type='application/msword',
        text_encoding='utf-8',
        parser_version='antiword-utf8-structure-v1',
        source_blocks=blocks,
    )


def _run_antiword(executable: str, source_path: Path) -> tuple[bytes, bytes, int]:
    try:
        process = subprocess.Popen(
            [executable, '-m', 'UTF-8.txt', str(source_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env={'PATH': str(Path(executable).parent), 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'},
        )
    except OSError as error:
        raise DocumentParseError('antiword could not be started') from error

    if process.stdout is None or process.stderr is None:
        process.kill()
        process.wait()
        raise DocumentParseError('antiword output streams are unavailable')

    outputs = {process.stdout: bytearray(), process.stderr: bytearray()}
    limits = {process.stdout: _DOC_MAX_OUTPUT_BYTES, process.stderr: 1_000_000}
    selector = selectors.DefaultSelector()
    for stream in outputs:
        selector.register(stream, selectors.EVENT_READ)
    deadline = time.monotonic() + _DOC_TIMEOUT_SECONDS
    failure: str | None = None
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = 'DOC conversion exceeded its 30-second limit'
                break
            for key, _ in selector.select(min(remaining, 1.0)):
                stream = cast(BinaryIO, key.fileobj)
                data = os.read(stream.fileno(), 64 * 1024)
                if not data:
                    selector.unregister(stream)
                    stream.close()
                    continue
                output = outputs[stream]
                if len(output) + len(data) > limits[stream]:
                    failure = (
                        'DOC extracted text exceeds the 32 MiB limit'
                        if stream is process.stdout
                        else 'antiword error output exceeds the 1 MiB limit'
                    )
                    break
                output.extend(data)
            if failure is not None:
                break
        if failure is not None:
            process.kill()
        try:
            return_code = process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            failure = failure or 'DOC conversion exceeded its 30-second limit'
            return_code = -9
    except OSError as error:
        process.kill()
        process.wait()
        raise DocumentParseError('failed while reading antiword output') from error
    finally:
        selector.close()
        for stream in outputs:
            if not stream.closed:
                stream.close()
        if process.poll() is None:
            process.kill()
            process.wait()
    if failure is not None:
        raise DocumentParseError(failure)
    return bytes(outputs[process.stdout]), bytes(outputs[process.stderr]), return_code


def _block(
    *,
    document_id: str,
    source_format: SourceFormat,
    sequence: int,
    text: str,
    block_type: Literal[
        'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
    ],
    char_start: int,
    char_end: int,
    section_path: tuple[str, ...] = (),
    table_index: int | None = None,
    row_index: int | None = None,
    part_path: str | None = None,
    part_role: _DocxPartRole | None = None,
) -> DocumentSourceBlock:
    locator_kind: Literal[
        'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
    ] = block_type
    return DocumentSourceBlock(
        block_id=f'{document_id}:{source_format}:{sequence}',
        document_id=document_id,
        block_type=block_type,
        text=text,
        sequence=sequence,
        section_path=section_path,
        locator=SourceLocator(
            kind=locator_kind,
            block_start=sequence,
            block_end=sequence,
            char_start=char_start,
            char_end=char_end,
            section_path=section_path,
            table_index=table_index,
            row_index=row_index,
            part_path=part_path,
            part_role=part_role,
        ),
    )


def _parse_docx_adapter(content: bytes, document_id: str) -> ParsedTextDocument:
    return _parse_docx(content, document_id=document_id)


def _parse_doc_adapter(content: bytes, document_id: str) -> ParsedTextDocument:
    return _parse_doc(content, document_id=document_id)


def _parse_docx_file_adapter(path: Path, document_id: str) -> ParsedTextDocument:
    return _parse_docx_file(path, document_id=document_id)


def _parse_doc_file_adapter(path: Path, document_id: str) -> ParsedTextDocument:
    return _parse_doc_file(path, document_id=document_id)


def _parse_html_adapter(content: bytes, document_id: str) -> ParsedTextDocument:
    text, encoding = _decode_text(content, allow_html_charset=True)
    parser = _StructuredHtmlParser(document_id=document_id)
    parser.feed(text)
    parser.close()
    return _build_parsed_text_document(
        source_format='html',
        content_type='text/html',
        text_encoding=encoding,
        parser_version='html-structure-v3',
        source_blocks=parser.result(),
    )


def _parse_markdown_adapter(content: bytes, document_id: str) -> ParsedTextDocument:
    text, encoding = _decode_text(content)
    return _build_parsed_text_document(
        source_format='md',
        content_type='text/markdown',
        text_encoding=encoding,
        parser_version='markdown-structure-v4',
        source_blocks=_parse_markdown(text, document_id=document_id),
    )


def _parse_plain_text_adapter(content: bytes, document_id: str) -> ParsedTextDocument:
    text, encoding = _decode_text(content)
    return _build_parsed_text_document(
        source_format='txt',
        content_type='text/plain',
        text_encoding=encoding,
        parser_version='plain-text-structure-v1',
        source_blocks=_parse_plain_text(text, document_id=document_id),
    )


for _extension, _adapter in (
    ('.doc', _parse_doc_adapter),
    ('.docx', _parse_docx_adapter),
    ('.html', _parse_html_adapter),
    ('.htm', _parse_html_adapter),
    ('.md', _parse_markdown_adapter),
    ('.txt', _parse_plain_text_adapter),
):
    register_document_format_adapter(_extension, _adapter)

for _extension, _file_adapter in (
    ('.doc', _parse_doc_file_adapter),
    ('.docx', _parse_docx_file_adapter),
):
    register_document_format_file_adapter(_extension, _file_adapter)
