"""Immutable document and provenance contracts used by the application layer.

The module deliberately does not depend on a particular PDF/OCR vendor. Parsers can
convert their page-level output into :class:`PageContent`, after which chunking and
Graphiti ingestion share the same stable identifiers and source references.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Iterator
from typing import Annotated, Literal

import regex
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

DOCUMENT_INTEGRITY_REPORT_VERSION = '2'
MIN_DUPLICATE_PAGE_TEXT_CHARACTERS = 8
LEGACY_CHUNKING_STRATEGY_VERSION = 'unversioned-legacy'
ChunkingStrategyVersion = Literal[
    'recursive-boundaries-v2',
    'recursive-boundaries-v3',
    'recursive-sentence-first-v1',
    'recursive-sentence-first-v2',
]
CHUNKING_STRATEGY_VERSION: ChunkingStrategyVersion = 'recursive-boundaries-v3'
SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION: ChunkingStrategyVersion = 'recursive-sentence-first-v2'
VisualDescriptionKind = Literal['image', 'chart', 'caption']
VISUAL_DESCRIPTION_KINDS: tuple[VisualDescriptionKind, ...] = ('image', 'chart', 'caption')
MAX_VISUAL_DESCRIPTIONS_PER_PAGE = 32
# Versions that render the deepest fitting section-path suffix in chunk prefixes.
# Earlier identifiers keep their historical top-level-only prefix for replay.
_NESTED_SECTION_PREFIX_STRATEGY_VERSIONS: frozenset[str] = frozenset(
    {'recursive-boundaries-v3', 'recursive-sentence-first-v2'}
)
SourceFormat = Annotated[str, StringConstraints(pattern=r'^[a-z][a-z0-9_-]{0,31}$')]
SOURCE_PART_PATH_MAX_LENGTH = 200
_SOURCE_PART_PATH_PATTERNS: dict[str, re.Pattern[str]] = {
    'header': re.compile(r'word/header[1-9][0-9]*\.xml'),
    'footer': re.compile(r'word/footer[1-9][0-9]*\.xml'),
    'footnote': re.compile(r'word/footnotes\.xml'),
    'endnote': re.compile(r'word/endnotes\.xml'),
    'comment': re.compile(r'word/comments\.xml'),
}


def sha256_bytes(content: bytes) -> str:
    """Return the content hash used for duplicate detection and idempotency."""

    return hashlib.sha256(content).hexdigest()


def source_blocks_sha256(source_blocks: list[DocumentSourceBlock]) -> str:
    """Return a deterministic digest for an ordered parser source-block snapshot."""

    canonical = json.dumps(
        [block.model_dump(mode='json') for block in source_blocks],
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def chunk_profile_preview_sha256(
    source_blocks_digest: str,
    *,
    chunk_min_characters: int,
    chunk_max_characters: int,
    chunk_overlap_characters: int,
    current_chunk_min_characters: int,
    current_chunk_max_characters: int,
    current_chunk_overlap_characters: int,
    current_chunking_strategy_version: str,
    proposed_chunking_strategy_version: str = CHUNKING_STRATEGY_VERSION,
) -> str:
    """Bind a preview token to its source snapshot, proposed profile, and base profile."""

    canonical = json.dumps(
        {
            'source_blocks_sha256': source_blocks_digest,
            'proposed_profile': {
                'chunking_strategy_version': proposed_chunking_strategy_version,
                'chunk_min_characters': chunk_min_characters,
                'chunk_max_characters': chunk_max_characters,
                'chunk_overlap_characters': chunk_overlap_characters,
            },
            'current_profile': {
                'chunking_strategy_version': current_chunking_strategy_version,
                'chunk_min_characters': current_chunk_min_characters,
                'chunk_max_characters': current_chunk_max_characters,
                'chunk_overlap_characters': current_chunk_overlap_characters,
            },
        },
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


class CorpusScope(BaseModel):
    """A graph boundary shared by documents that may be joined."""

    model_config = ConfigDict(frozen=True)

    corpus_id: str = Field(min_length=1, max_length=200)
    group_id: str = Field(min_length=1, max_length=200)
    display_name: str = Field(min_length=1, max_length=300)


class DocumentManifest(BaseModel):
    """Book-level metadata and parser state."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1, max_length=200)
    file_name: str = Field(min_length=1, max_length=500)
    file_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    title: str = Field(default='', max_length=500)
    author: str = Field(default='', max_length=500)
    source_url: str = Field(default='', max_length=2_000)
    authorization_note: str = Field(default='', max_length=2_000)
    usage_note: str = Field(default='', max_length=2_000)
    language: str = Field(default='und', max_length=32)
    source_format: SourceFormat = 'pdf'
    content_type: str = Field(default='application/pdf', max_length=200)
    text_encoding: str | None = Field(default=None, max_length=40)
    parser_version: str = Field(min_length=1, max_length=100)
    chunking_strategy_version: str = Field(
        default=LEGACY_CHUNKING_STRATEGY_VERSION, min_length=1, max_length=100
    )
    page_count: int = Field(ge=0)
    chunk_min_characters: int = Field(default=0, ge=0, le=32_000)
    chunk_max_characters: int = Field(default=4_000, ge=256, le=32_000)
    chunk_overlap_characters: int = Field(default=400, ge=0, le=16_000)
    status: Literal['registered', 'parsing', 'parsed', 'failed'] = 'registered'

    @model_validator(mode='after')
    def validate_chunking_limits(self) -> DocumentManifest:
        if self.chunk_min_characters + self.chunk_overlap_characters >= self.chunk_max_characters:
            raise ValueError('minimum length plus overlap must be smaller than maximum length')
        return self


class PdfLayoutItem(BaseModel):
    """A reading-order item extracted from a PDF page."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['text', 'table_row']
    text: str = Field(min_length=1)
    table_index: int | None = Field(default=None, ge=0)
    row_index: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def validate_table_identity(self) -> PdfLayoutItem:
        if self.kind == 'table_row' and (self.table_index is None or self.row_index is None):
            raise ValueError('table rows require table and row indexes')
        if self.kind == 'text' and (self.table_index is not None or self.row_index is not None):
            raise ValueError('text layout items cannot include table indexes')
        return self


class PageRegionLocator(BaseModel):
    """A bounded normalized display rectangle within one PDF page.

    Coordinates are fractions of the displayed page rectangle in ``[0, 1]``
    with a top-left origin, matching the protected page-image preview contract.
    """

    model_config = ConfigDict(frozen=True)

    left: float = Field(ge=0, le=1)
    top: float = Field(ge=0, le=1)
    right: float = Field(ge=0, le=1)
    bottom: float = Field(ge=0, le=1)

    @field_validator('left', 'top', 'right', 'bottom', mode='before')
    @classmethod
    def validate_coordinate(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError('region coordinates must be finite numbers in [0,1]')
        try:
            coordinate = float(value)
        except OverflowError:
            raise ValueError('region coordinates must be finite numbers in [0,1]') from None
        if not math.isfinite(coordinate) or not 0 <= coordinate <= 1:
            raise ValueError('region coordinates must be finite numbers in [0,1]')
        return coordinate

    @model_validator(mode='after')
    def validate_order(self) -> PageRegionLocator:
        if not self.left < self.right or not self.top < self.bottom:
            raise ValueError('region must satisfy left < right and top < bottom')
        return self


class PageVisualDescription(BaseModel):
    """Accepted image, chart or caption description with page-region provenance."""

    model_config = ConfigDict(frozen=True)

    kind: VisualDescriptionKind
    description: str = Field(min_length=1, max_length=4_000)
    region: PageRegionLocator
    model_id: str = Field(min_length=1, max_length=200)
    model_version: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0, le=1)
    source_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')

    @field_validator('description', 'model_id', 'model_version', mode='before')
    @classmethod
    def normalize_required_text(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError('value must be a string')
        normalized = value.replace('\x00', '').strip()
        if not normalized:
            raise ValueError('field must not be blank')
        return normalized

    @field_validator('confidence', mode='before')
    @classmethod
    def validate_confidence(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError('confidence must be a finite number between 0 and 1')
        try:
            confidence = float(value)
        except OverflowError:
            raise ValueError('confidence must be a finite number between 0 and 1') from None
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('confidence must be a finite number between 0 and 1')
        return confidence


class PageContent(BaseModel):
    """Page-level parser output, including OCR and image interpretation state."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1, max_length=200)
    page_number: int = Field(ge=1)
    text: str = ''
    ocr_status: Literal['not_required', 'completed', 'failed', 'pending'] = 'not_required'
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    image_status: Literal['not_applicable', 'completed', 'failed', 'unresolved'] = 'not_applicable'
    image_description: str = ''
    enrichment_model_id: str | None = Field(default=None, max_length=200)
    enrichment_model_version: str | None = Field(default=None, max_length=100)
    image_source_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    visual_descriptions: tuple[PageVisualDescription, ...] = Field(
        default=(), max_length=MAX_VISUAL_DESCRIPTIONS_PER_PAGE
    )
    layout_regions: tuple[str, ...] = ()
    text_blocks: tuple[str, ...] = ()
    layout_items: tuple[PdfLayoutItem, ...] = ()

    @field_validator('text', 'image_description')
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return value.replace('\x00', '').strip()

    @model_validator(mode='after')
    def validate_visual_description_provenance(self) -> PageContent:
        if self.visual_descriptions:
            if self.enrichment_model_id is not None and any(
                description.model_id != self.enrichment_model_id
                for description in self.visual_descriptions
            ):
                raise ValueError('visual descriptions must match page enrichment model')
            if self.enrichment_model_version is not None and any(
                description.model_version != self.enrichment_model_version
                for description in self.visual_descriptions
            ):
                raise ValueError('visual descriptions must match page enrichment model version')
            if self.image_source_sha256 is not None and any(
                description.source_sha256 != self.image_source_sha256
                for description in self.visual_descriptions
            ):
                raise ValueError('visual descriptions must match page image source hash')
        return self

    @model_serializer(mode='wrap')
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        # Keep legacy page payloads byte-stable by omitting new fields at defaults.
        data = handler(self)
        if isinstance(data, dict):
            if not self.visual_descriptions:
                data.pop('visual_descriptions', None)
            if self.enrichment_model_version is None:
                data.pop('enrichment_model_version', None)
            if self.image_source_sha256 is None:
                data.pop('image_source_sha256', None)
        return data


class DocumentIntegrityReport(BaseModel):
    """Page-level diagnostics that separate structural gaps from visual work."""

    model_config = ConfigDict(frozen=True)

    algorithm_version: str = Field(
        default=DOCUMENT_INTEGRITY_REPORT_VERSION, min_length=1, max_length=20
    )
    declared_page_count: int = Field(ge=0)
    declared_page_count_verified: bool = True
    parsed_page_count: int = Field(ge=0)
    missing_pages: list[int] = Field(default_factory=list)
    duplicate_text_pages: list[int] = Field(default_factory=list)
    empty_text_pages: list[int] = Field(default_factory=list)
    visual_pages: list[int] = Field(default_factory=list)
    unresolved_visual_pages: list[int] = Field(default_factory=list)
    structure_complete: bool


def build_document_integrity_report(
    declared_page_count: int,
    pages: list[PageContent],
    *,
    declared_page_count_verified: bool = True,
) -> DocumentIntegrityReport:
    """Summarize page coverage without treating blank or visual pages as missing."""
    if declared_page_count < 0:
        raise ValueError('declared_page_count must be non-negative')

    page_numbers = [page.page_number for page in pages]
    present = set(page_numbers)
    missing = sorted(set(range(1, declared_page_count + 1)) - present)
    page_texts: dict[str, list[int]] = {}
    empty_text_pages: list[int] = []
    visual_pages: list[int] = []
    unresolved_visual_pages: list[int] = []
    for page in pages:
        normalized_text = re.sub(r'\s+', ' ', page.text).strip().casefold()
        if not normalized_text:
            empty_text_pages.append(page.page_number)
        elif len(normalized_text) >= MIN_DUPLICATE_PAGE_TEXT_CHARACTERS:
            page_texts.setdefault(normalized_text, []).append(page.page_number)
        if page.image_status != 'not_applicable':
            visual_pages.append(page.page_number)
            if page.image_status in {'unresolved', 'failed'}:
                unresolved_visual_pages.append(page.page_number)

    duplicate_text_pages = sorted(
        page_number
        for occurrences in page_texts.values()
        if len(occurrences) > 1
        for page_number in occurrences
    )
    structure_complete = (
        len(pages) == declared_page_count
        and len(page_numbers) == len(present)
        and not missing
        and all(page_number <= declared_page_count for page_number in page_numbers)
    )
    return DocumentIntegrityReport(
        algorithm_version=DOCUMENT_INTEGRITY_REPORT_VERSION,
        declared_page_count=declared_page_count,
        declared_page_count_verified=declared_page_count_verified,
        parsed_page_count=len(pages),
        missing_pages=missing,
        duplicate_text_pages=duplicate_text_pages,
        empty_text_pages=sorted(empty_text_pages),
        visual_pages=sorted(visual_pages),
        unresolved_visual_pages=sorted(unresolved_visual_pages),
        structure_complete=structure_complete,
    )


class SourceLocator(BaseModel):
    """Stable location within a source document, including non-paginated formats.

    ``char_start``/``char_end`` are 0-based, half-open Python ``str`` code-point
    offsets in the parser's coordinate space. Plain-text and legacy DOC blocks use
    document-relative offsets into the decoded source; HTML, DOCX and Markdown
    blocks use normalized block-local offsets (``char_start=0``,
    ``char_end=len(block.text)``). PDF blocks keep page locators with page-region
    character offsets. Chunk locators stay in their source block's coordinate
    space, so ``block.text[char_start - block.locator.char_start:
    char_end - block.locator.char_start]`` recovers the fragment. Heading-kind
    chunk locators may be retained as section context and are not required to
    appear verbatim in the rendered chunk text.

    Non-body DOCX blocks extracted from canonical header, footer, footnote,
    endnote or comment parts keep normalized block-local offsets and record the
    actual package part in ``part_path`` plus its purpose in ``part_role``. Body
    blocks and legacy stored locators leave both fields unset and serialize
    without them, preserving prior source snapshots.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal[
        'pdf_page', 'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
    ]
    block_start: int | None = Field(default=None, ge=0)
    block_end: int | None = Field(default=None, ge=0)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section_path: tuple[str, ...] = ()
    table_index: int | None = Field(default=None, ge=0)
    row_index: int | None = Field(default=None, ge=0)
    enrichment_model_ids: tuple[str, ...] = ()
    part_path: str | None = Field(
        default=None, min_length=1, max_length=SOURCE_PART_PATH_MAX_LENGTH
    )
    part_role: Literal['header', 'footer', 'footnote', 'endnote', 'comment'] | None = None

    @model_serializer(mode='wrap')
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        # Keep the serializer return annotation implicit: a broad `-> Any` return
        # collapses Pydantic's serialization JSON schema and FastAPI's OpenAPI DTO.
        data = handler(self)
        if isinstance(data, dict):
            if self.part_path is None:
                data.pop('part_path', None)
            if self.part_role is None:
                data.pop('part_role', None)
        return data

    @model_validator(mode='after')
    def validate_bounds(self) -> SourceLocator:
        if (self.part_path is None) != (self.part_role is None):
            raise ValueError('part_path and part_role must be provided together')
        if self.part_path is not None and self.part_role is not None:
            pattern = _SOURCE_PART_PATH_PATTERNS.get(self.part_role)
            if pattern is None or pattern.fullmatch(self.part_path) is None:
                raise ValueError('part_path must match the canonical part for part_role')
        if (self.block_start is None) != (self.block_end is None):
            raise ValueError('block_start and block_end must be provided together')
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError('char_start and char_end must be provided together')
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError('page_start and page_end must be provided together')
        if self.block_start is None and self.page_start is None:
            raise ValueError('a source locator must include a block or page position')
        if (
            self.block_start is not None
            and self.block_end is not None
            and self.block_end < self.block_start
        ):
            raise ValueError('block_end must be greater than or equal to block_start')
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end < self.char_start
        ):
            raise ValueError('char_end must be greater than or equal to char_start')
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError('page_end must be greater than or equal to page_start')
        return self


class DocumentSourceBlock(BaseModel):
    """Ordered parser output that preserves document structure and source position."""

    model_config = ConfigDict(frozen=True)

    block_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=200)
    block_type: Literal[
        'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block', 'boilerplate'
    ]
    text: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    section_path: tuple[str, ...] = ()
    locator: SourceLocator

    @field_validator('text')
    @classmethod
    def normalize_block_text(cls, value: str, info: ValidationInfo) -> str:
        normalized = value.replace('\x00', '')
        if info.data.get('block_type') == 'code_block' and normalized.strip():
            return normalized
        return normalized.strip()


class DocumentChunk(BaseModel):
    """Stable episode input with enough information to locate the source."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=200)
    corpus_id: str = Field(min_length=1, max_length=200)
    group_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section_path: tuple[str, ...] = ()
    source_locators: tuple[SourceLocator, ...] = ()
    overlap_characters: int = Field(default=0, ge=0)
    sequence: int = Field(ge=0)
    text_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    parser_version: str = Field(min_length=1, max_length=100)
    chunking_strategy_version: str = Field(
        default=LEGACY_CHUNKING_STRATEGY_VERSION, min_length=1, max_length=100
    )
    enrichment_model_ids: tuple[str, ...] = ()

    @model_validator(mode='after')
    def validate_source_location(self) -> DocumentChunk:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError('page_start and page_end must be provided together')
        if self.page_start is None and not self.source_locators:
            raise ValueError('a document chunk must have a source locator')
        return self


ChunkBelowMinReason = Literal[
    'source_shorter_than_min',
    'section_boundary',
    'structure_boundary',
    'max_characters_budget',
]
DroppedHeaderOnlyReason = Literal['no_adjacent_content', 'size_limit']


class ChunkBelowMinDiagnostic(BaseModel):
    """Explain an observed below-minimum chunk without altering its measured length."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=0)
    length: int = Field(ge=0)
    min_characters: int = Field(ge=0)
    overlap_characters: int = Field(default=0, ge=0)
    reason: ChunkBelowMinReason


class DroppedHeaderOnlyDiagnostic(BaseModel):
    """Track source heading material that could not be retained in any chunk."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=0)
    block_start: int = Field(ge=0)
    block_end: int = Field(ge=0)
    kind: Literal[
        'pdf_page', 'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
    ]
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    length: int = Field(ge=0)
    reason: DroppedHeaderOnlyReason


class ChunkDiagnostics(BaseModel):
    """Deterministic chunk-quality report derived from the produced chunks and source blocks."""

    model_config = ConfigDict(frozen=True)

    min_characters: int = Field(ge=0)
    max_characters: int = Field(ge=1)
    overlap_characters: int = Field(ge=0)
    effective_overlap_characters: int | None = Field(default=None, ge=0)
    chunk_count: int = Field(ge=0)
    below_min_chunks: list[ChunkBelowMinDiagnostic] = Field(default_factory=list)
    below_min_chunk_count: int = Field(default=0, ge=0)
    dropped_header_only_blocks: list[DroppedHeaderOnlyDiagnostic] = Field(default_factory=list)
    dropped_header_only_block_count: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def validate_counts(self) -> ChunkDiagnostics:
        if (
            self.effective_overlap_characters is not None
            and self.effective_overlap_characters > self.overlap_characters
        ):
            raise ValueError(
                'effective_overlap_characters must not exceed configured overlap_characters'
            )
        if self.below_min_chunk_count != len(self.below_min_chunks):
            raise ValueError('below_min_chunk_count must match below_min_chunks')
        if self.dropped_header_only_block_count != len(self.dropped_header_only_blocks):
            raise ValueError(
                'dropped_header_only_block_count must match dropped_header_only_blocks'
            )
        return self


class SourceProvenance(BaseModel):
    """One verified document/page/chunk source backing a graph fact.

    A fact can be supported by several sources (for example the same statement in
    two documents, or in separate chunks of one document). This contract is
    intentionally independent of storage order: callers canonicalize and
    de-duplicate sources before constructing it, and older single-source records
    can be lifted into this shape without inventing missing locations.
    """

    model_config = ConfigDict(frozen=True)

    episode_id: str | None = Field(default=None, max_length=300)
    document_id: str | None = Field(default=None, max_length=200)
    source_title: str | None = Field(default=None, max_length=500)
    file_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_locators: tuple[SourceLocator, ...] = ()
    parser_version: str | None = Field(default=None, max_length=100)
    chunking_strategy_version: str = Field(
        default=LEGACY_CHUNKING_STRATEGY_VERSION, min_length=1, max_length=100
    )
    enrichment_model_ids: tuple[str, ...] = ()
    ingest_job_id: str | None = Field(default=None, max_length=300)
    author: str = Field(default='', max_length=500)
    source_url: str = Field(default='', max_length=2_000)
    authorization_note: str = Field(default='', max_length=2_000)
    usage_note: str = Field(default='', max_length=2_000)
    excerpt: str = Field(default='', max_length=10_000)
    chunk_id: str | None = Field(default=None, max_length=300)
    chunk_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')

    @model_validator(mode='after')
    def validate_source_reference(self) -> SourceProvenance:
        identifiers = (
            self.episode_id,
            self.document_id,
            self.chunk_id,
        )
        if not any(
            isinstance(identifier, str) and identifier.strip() for identifier in identifiers
        ):
            raise ValueError('source provenance requires an episode, document, or chunk id')
        for field_name in ('episode_id', 'document_id', 'chunk_id'):
            value = getattr(self, field_name)
            if value is not None and (not value.strip() or value != value.strip()):
                raise ValueError(f'{field_name} must be a non-blank trimmed identifier')
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError('page_start and page_end must be provided together')
        if self.page_start is not None and self.document_id is None:
            raise ValueError('page references require a document_id')
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError('page_end must be greater than or equal to page_start')
        return self


class RelationProvenance(BaseModel):
    """Deterministic multi-source provenance for one relation/fact."""

    model_config = ConfigDict(frozen=True)

    version: Literal[1] = 1
    sources: tuple[SourceProvenance, ...] = ()
    source_count: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def validate_source_count(self) -> RelationProvenance:
        if self.source_count != len(self.sources):
            raise ValueError('source_count must match the number of provenance sources')
        return self


class EvidenceRef(BaseModel):
    """A source reference that can be attached to graph facts and generated data."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['document_chunk', 'graph_node', 'graph_edge', 'episode', 'scenario_field']
    source_id: str = Field(min_length=1, max_length=300)
    document_id: str | None = Field(default=None, max_length=200)
    source_title: str | None = Field(default=None, max_length=500)
    author: str = Field(default='', max_length=500)
    source_url: str = Field(default='', max_length=2_000)
    authorization_note: str = Field(default='', max_length=2_000)
    usage_note: str = Field(default='', max_length=2_000)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_locators: tuple[SourceLocator, ...] = ()
    field_path: str | None = Field(default=None, max_length=500)
    excerpt: str = Field(default='', max_length=10_000)
    file_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    chunk_id: str | None = Field(default=None, max_length=300)
    chunk_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    parser_version: str | None = Field(default=None, max_length=100)
    chunking_strategy_version: str = Field(
        default=LEGACY_CHUNKING_STRATEGY_VERSION, min_length=1, max_length=100
    )
    enrichment_model_ids: tuple[str, ...] = ()
    episode_source_ids: tuple[str, ...] = ()
    relation_name: str | None = Field(default=None, max_length=200)
    source_node_uuid: str | None = Field(default=None, max_length=300)
    target_node_uuid: str | None = Field(default=None, max_length=300)

    @model_validator(mode='after')
    def validate_page_reference(self) -> EvidenceRef:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError('page_start and page_end must be provided together')
        if self.page_start is not None and self.document_id is None:
            raise ValueError('page references require a document_id')
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError('page_end must be greater than or equal to page_start')
        relation_identity = (self.relation_name, self.source_node_uuid, self.target_node_uuid)
        if self.kind == 'graph_edge' and any(relation_identity) and not all(relation_identity):
            raise ValueError('graph edge references must include complete relation identity')
        return self


def _normalize_for_chunking(text: str) -> str:
    return re.sub(r'[ \t\r\n]+', ' ', text.replace('\x00', '')).strip()


def _section_prefix(section_path: tuple[str, ...], max_characters: int | None = None) -> str:
    """Render the deepest section-path suffix that fits the chunk prefix budget.

    Continuation chunks should keep child subsection context, so ancestors are
    dropped from the front before the leaf heading is dropped. Without a budget
    the full path is rendered.
    """

    if max_characters is None:
        return ' / '.join(section_path)
    budget = max_characters - 2  # One separator and at least one content character.
    if budget < 0:
        return ''
    for start in range(len(section_path)):
        prefix = ' / '.join(section_path[start:])
        if len(prefix) <= budget:
            return prefix
    return ''


def rendered_section_prefix(
    section_path: tuple[str, ...],
    max_characters: int,
    chunking_strategy_version: str,
) -> str:
    """Return the exact section prefix a chunk renders under a strategy version.

    ``recursive-boundaries-v3`` and ``recursive-sentence-first-v2`` keep the
    deepest section-path suffix that fits the prefix budget. Earlier versions
    render only the top-level section so their historical output stays replayable.
    """

    if chunking_strategy_version in _NESTED_SECTION_PREFIX_STRATEGY_VERSIONS:
        return _section_prefix(section_path, max_characters)
    prefix = _section_prefix(section_path[:1])
    return prefix if prefix and len(prefix) + 1 < max_characters else ''


def _common_section_path(locators: list[SourceLocator]) -> tuple[str, ...]:
    if not locators:
        return ()
    common = list(locators[0].section_path)
    for locator in locators[1:]:
        shared = 0
        for left, right in zip(common, locator.section_path, strict=False):
            if left != right:
                break
            shared += 1
        common = common[:shared]
        if not common:
            break
    return tuple(common)


def _same_chunk_section(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    """Keep child headings together while preventing merges across top-level sections."""

    return left[:1] == right[:1]


def _structure_boundary_key(locator: SourceLocator) -> tuple[str, int | None]:
    part_prefix = f'part:{locator.part_path}:' if locator.part_path is not None else ''
    if locator.table_index is not None:
        return f'{part_prefix}table', locator.table_index
    if locator.kind == 'code_block':
        return f'{part_prefix}code', locator.block_start
    return f'{part_prefix}prose', None


def source_blocks_from_pages(pages: list[PageContent]) -> list[DocumentSourceBlock]:
    """Turn PDF pages into ordered, section-aware source blocks."""

    blocks: list[DocumentSourceBlock] = []
    pages_by_document: dict[str, list[PageContent]] = {}
    for page in pages:
        pages_by_document.setdefault(page.document_id, []).append(page)

    for document_id, document_pages in pages_by_document.items():
        ordered_pages = sorted(document_pages, key=lambda item: item.page_number)
        repeated_headers = _repeated_pdf_headers(ordered_pages)
        first_page_regions = (
            ordered_pages[0].text_blocks
            or ordered_pages[0].layout_regions
            or tuple(
                value.strip()
                for value in re.split(r'\n\s*\n', ordered_pages[0].text)
                if value.strip()
            )
        )
        is_cover_page = (
            len(first_page_regions) >= 3
            and sum(len(region.strip()) for region in first_page_regions) <= 600
            and all(
                len(region.strip()) <= 160 and not re.search(r'[。！？!?；;]$', region.strip())
                for region in first_page_regions
            )
        )
        section_stack: list[str] = []
        sequence = 0
        document_table_indexes: dict[tuple[int, int], int] = {}
        next_table_index = 0
        for page in ordered_pages:
            layout_items = page.layout_items or tuple(
                PdfLayoutItem(kind='text', text=region)
                for region in (
                    page.text_blocks
                    or page.layout_regions
                    or tuple(
                        value.strip() for value in re.split(r'\n\s*\n', page.text) if value.strip()
                    )
                )
                if region.strip()
            )
            regions = tuple(item.text for item in layout_items)
            for region_index, region in enumerate(regions):
                item = layout_items[region_index]
                text = region.replace('\x00', '').strip()
                if not text:
                    continue
                normalized = _normalize_pdf_furniture(text)
                is_boilerplate = (
                    (page.page_number == ordered_pages[0].page_number and is_cover_page)
                    or normalized in repeated_headers
                    or _is_pdf_toc_block(text)
                    or (region_index < 2 or region_index >= len(regions) - 2)
                    and _is_pdf_page_number(normalized)
                )
                default_block_type: Literal['paragraph', 'heading', 'table_row'] = (
                    'table_row' if item.kind == 'table_row' else 'paragraph'
                )
                segments: list[
                    tuple[str, int, int, Literal['paragraph', 'heading', 'table_row']]
                ] = [(text, 0, len(text), default_block_type)]
                if not is_boilerplate and item.kind == 'text':
                    heading_split = _split_pdf_heading(text)
                    if heading_split is not None:
                        heading_text, heading_end, body_text = heading_split
                        segments = [
                            (heading_text, 0, heading_end, 'heading'),
                            (body_text, heading_end, len(text), 'paragraph'),
                        ]
                    elif _is_pdf_heading(text):
                        segments = [(text, 0, len(text), 'heading')]

                for segment_text, char_start, char_end, source_block_type in segments:
                    value = segment_text.strip()
                    if not value:
                        continue
                    if source_block_type == 'heading':
                        level = _pdf_heading_level(value, has_parent=bool(section_stack))
                        section_stack = section_stack[: level - 1]
                        section_stack.append(value)
                    block_type: Literal[
                        'paragraph',
                        'heading',
                        'list_item',
                        'table_row',
                        'code_block',
                        'text_block',
                        'boilerplate',
                    ] = 'boilerplate' if is_boilerplate else source_block_type
                    table_index = None
                    if item.kind == 'table_row':
                        table_key = (page.page_number, item.table_index or 0)
                        if table_key not in document_table_indexes:
                            document_table_indexes[table_key] = next_table_index
                            next_table_index += 1
                        table_index = document_table_indexes[table_key]
                    blocks.append(
                        DocumentSourceBlock(
                            block_id=f'{document_id}:pdf:{page.page_number}:{sequence}',
                            document_id=document_id,
                            block_type=block_type,
                            text=value,
                            sequence=sequence,
                            section_path=tuple(section_stack),
                            locator=SourceLocator(
                                kind='table_row' if item.kind == 'table_row' else 'pdf_page',
                                block_start=sequence,
                                block_end=sequence,
                                page_start=page.page_number,
                                page_end=page.page_number,
                                char_start=char_start,
                                char_end=char_end,
                                section_path=tuple(section_stack),
                                table_index=table_index,
                                row_index=item.row_index,
                                enrichment_model_ids=(page.enrichment_model_id,)
                                if page.enrichment_model_id
                                else (),
                            ),
                        )
                    )
                    sequence += 1
            if page.image_description.strip():
                text = _normalize_for_chunking(page.image_description)
                blocks.append(
                    DocumentSourceBlock(
                        block_id=f'{page.document_id}:pdf-image:{page.page_number}',
                        document_id=page.document_id,
                        block_type='text_block',
                        text=text,
                        sequence=sequence,
                        locator=SourceLocator(
                            kind='pdf_page',
                            block_start=sequence,
                            block_end=sequence,
                            page_start=page.page_number,
                            page_end=page.page_number,
                            enrichment_model_ids=(page.enrichment_model_id,)
                            if page.enrichment_model_id
                            else (),
                        ),
                    )
                )
                sequence += 1
    return blocks


def _normalize_pdf_furniture(text: str) -> str:
    return re.sub(r'\s+', '', text).casefold()


def _is_pdf_page_number(text: str) -> bool:
    return len(text) <= 24 and bool(
        re.fullmatch(r'(?:\d{1,4}|[ivxlcdm]{1,8}|\d{1,4}\s*(?:of|/)\s*\d{1,4})', text, re.I)
    )


def _is_pdf_toc_block(text: str) -> bool:
    compact = re.sub(r'\s+', '', text)
    return bool(
        re.fullmatch(r'目(?:录|錄)', compact)
        or re.search(r'(?:[.·…_]){3,}\d{1,4}$', compact)
        or re.search(r'(?:[.·…_]){3,}(?:\(\d{1,4}\)|（\d{1,4}）)$', compact)
    )


def _repeated_pdf_headers(pages: list[PageContent]) -> set[str]:
    """Find short blocks repeated at the top or bottom of several pages."""

    if len(pages) < 3:
        return set()
    positions: dict[str, set[int]] = {}
    for page in pages:
        regions = page.text_blocks or page.layout_regions
        for region in (*regions[:2], *regions[-2:]):
            normalized = _normalize_pdf_furniture(region)
            if 2 <= len(normalized) <= 120:
                positions.setdefault(normalized, set()).add(page.page_number)
    threshold = max(3, (len(pages) + 9) // 10)
    return {text for text, page_numbers in positions.items() if len(page_numbers) >= threshold}


def _split_pdf_heading(text: str) -> tuple[str, int, str] | None:
    match = re.match(r'^\s*([^\r\n]{1,100})\r?\n[ \t]*\r?\n(\S[\s\S]*)$', text)
    if match is None or not _is_pdf_heading(match.group(1).strip()):
        return None
    heading = match.group(1).strip()
    body = match.group(2).strip()
    body_start = text.index(body, match.start(2))
    return heading, body_start, body


_NUMBERED_PDF_HEADING = re.compile(r'^(\d{1,3}(?:\.\d{1,3}){0,5})\s+(\S.*)$')
_NUMBERED_PDF_HEADING_TITLE_LIMIT = 80
# A leading number followed by one of these units reads as a quantity or a
# date, not as a section number.
_NUMBERED_PDF_HEADING_UNITS = (
    '%',
    '％',
    '年',
    '月',
    '日',
    '小时',
    '时',
    '分钟',
    '分',
    '秒',
    '米',
    '厘米',
    '毫米',
    '千米',
    '公里',
    '千克',
    '公斤',
    '克',
    '吨',
    '万元',
    '元',
    '美元',
    '万',
    '倍',
    '度',
)
# After a unit, these starts turn the line into a measured value ("0.5 米以上").
# A unit followed by an ordinary word ("1 分析与讨论") stays a heading.
_NUMBERED_PDF_HEADING_UNIT_BOUNDARIES = frozenset(' \t的以左右上下多约余每至宽高长厚深重~-')


def _starts_with_quantity(text: str) -> bool:
    """Whether a numbered title opens with a measured value such as ``米以上``."""

    for unit in _NUMBERED_PDF_HEADING_UNITS:
        if not text.startswith(unit):
            continue
        remainder = text[len(unit) :]
        if not remainder or remainder[0].isdigit():
            return True
        if remainder[0] in _NUMBERED_PDF_HEADING_UNIT_BOUNDARIES:
            return True
    return False


def _numbered_pdf_heading(text: str) -> tuple[str, ...] | None:
    """Return the number components when ``text`` is a decimal-numbered heading.

    Multilevel section numbering such as ``1 总则``, ``1.1 范围`` and
    ``1.1.1 目的`` is a heading style of its own. The surrounding checks in
    :func:`_is_pdf_heading` still reject multi-line text, sentences and table of
    contents entries; this helper additionally rejects quantities and dates that
    merely start with a number.
    """

    match = _NUMBERED_PDF_HEADING.match(re.sub(r'\s+', ' ', text).strip())
    if match is None:
        return None
    number, title = match.group(1), match.group(2).strip()
    components = tuple(number.split('.'))
    if components[0] == '0' or any(
        len(component) > 1 and component.startswith('0') for component in components
    ):
        return None
    if not title or len(title) > _NUMBERED_PDF_HEADING_TITLE_LIMIT or title[0].isdigit():
        return None
    if _starts_with_quantity(title):
        return None
    return components


def _is_pdf_heading(text: str) -> bool:
    compact = re.sub(r'\s+', ' ', text).strip()
    flattened = re.sub(r'\s+', '', text)
    if not compact or len(compact) > 100:
        return False
    if '\n' in text and re.fullmatch(r'目\s*录', flattened) is None:
        return False
    if re.match(r'^(?:图|表)\s*[一二三四五六七八九十百\d]+\s*[:：]', compact):
        return False
    if compact.startswith(('“', '"', "'", '‘', '-', '—', '–')):
        return False
    if re.search(r'[，,。！？!?；;]', compact):
        return False
    if re.search(r'(?:[.·…_]){3,}', compact):
        return False
    if _numbered_pdf_heading(compact) is not None:
        return True
    return bool(
        re.match(r'^第[一二三四五六七八九十百\d]+[章节篇部节]', flattened)
        or re.fullmatch(r'目\s*录', flattened)
        or re.match(r'^(?:前言|序|译序|原序|附录|附表|摘要|引言|致谢|参考文献)', flattened)
    )


def _pdf_heading_level(text: str, *, has_parent: bool) -> int:
    numbered = _numbered_pdf_heading(text)
    if numbered is not None:
        return len(numbered)
    compact = re.sub(r'\s+', '', text)
    if re.match(r'^第[一二三四五六七八九十百\d]+[章篇部]', compact):
        return 1
    if re.match(r'^第[一二三四五六七八九十百\d]+节', compact):
        return 2 if has_parent else 1
    if re.match(r'^(?:前言|序|译序|原序|目录|附录|附表|摘要|引言|致谢|参考文献)', compact):
        return 1
    if not has_parent:
        return 1
    return 2


_PARAGRAPH_SPLIT_SEPARATOR = re.compile(r'\n[ \t]*\n+')
_SOFT_LINE_BREAK_SEPARATOR = re.compile(r'\n')
_CLAUSE_SPLIT_SEPARATOR = re.compile(r'[，、：,:]+')
_WHITESPACE_SPLIT_SEPARATOR = re.compile(r'\s+')

# Tokens whose trailing period is part of the token, not a sentence ending.
# shortcut: finite abbreviation list, add corpus-confirmed tokens when they cause false splits.
_ABBREVIATIONS = frozenset(
    {
        'al',
        'approx',
        'cf',
        'co',
        'corp',
        'dept',
        'dr',
        'e.g',
        'esp',
        'etc',
        'fig',
        'figs',
        'i.e',
        'inc',
        'jr',
        'ltd',
        'mr',
        'mrs',
        'ms',
        'mt',
        'mx',
        'no',
        'nos',
        'p',
        'pp',
        'prof',
        'sec',
        'sr',
        'st',
        'u.k',
        'u.s',
        'univ',
        'vol',
        'vols',
        'vs',
        'jan',
        'feb',
        'mar',
        'apr',
        'jun',
        'jul',
        'aug',
        'sep',
        'sept',
        'oct',
        'nov',
        'dec',
        'mon',
        'tue',
        'wed',
        'thu',
        'fri',
        'sat',
        'sun',
    }
)


def _is_sentence_period(text: str, period: int, end: int) -> bool:
    """Return whether the period at ``period`` closes a sentence.

    Known dotted abbreviations (``e.g``, ``U.S``), initials (``J.``), abbreviations
    (``Dr``), and decimal numbers (``3.14``) keep their periods inside the
    sentence so fragments never rejoin with a line break mid-sentence.
    """
    if period + 1 < end and not text[period + 1].isspace():
        return False
    token_start = period
    while token_start and (text[token_start - 1].isalnum() or text[token_start - 1] in ".'"):
        token_start -= 1
    token = text[token_start:period]
    if not token or not token.strip('.'):
        return True
    if token[-1].isdigit():
        return True
    if len(token) == 1 and token.isalpha():
        return False
    return token.casefold() not in _ABBREVIATIONS


class _SentenceBoundarySeparator:
    """Sentence punctuation that ignores abbreviation and decimal periods."""

    _pattern = re.compile(r'[。！？!?；;]+|\.(?=\s|$)')

    def finditer(
        self, text: str, start: int = 0, end: int | None = None
    ) -> Iterator[re.Match[str]]:
        stop = len(text) if end is None else end
        for match in self._pattern.finditer(text, start, stop):
            if match.group() != '.' or _is_sentence_period(text, match.start(), stop):
                yield match


_SENTENCE_SPLIT_SEPARATOR = _SentenceBoundarySeparator()
_BoundarySeparator = re.Pattern[str] | _SentenceBoundarySeparator
_BOUNDARIES_FIRST_PROFILE: tuple[tuple[_BoundarySeparator, ...], int] = (
    (
        _PARAGRAPH_SPLIT_SEPARATOR,
        _SOFT_LINE_BREAK_SEPARATOR,
        _SENTENCE_SPLIT_SEPARATOR,
        _CLAUSE_SPLIT_SEPARATOR,
        _WHITESPACE_SPLIT_SEPARATOR,
    ),
    3,
)
_SENTENCE_FIRST_PROFILE: tuple[tuple[_BoundarySeparator, ...], int] = (
    (
        _PARAGRAPH_SPLIT_SEPARATOR,
        _SENTENCE_SPLIT_SEPARATOR,
        _SOFT_LINE_BREAK_SEPARATOR,
        _CLAUSE_SPLIT_SEPARATOR,
        _WHITESPACE_SPLIT_SEPARATOR,
    ),
    2,
)
# Versions differ only in boundary priority or prefix rendering, so a new
# identifier can reuse its predecessor's boundary profile.
_CHUNK_BOUNDARY_PROFILES: dict[str, tuple[tuple[_BoundarySeparator, ...], int]] = {
    'recursive-boundaries-v2': _BOUNDARIES_FIRST_PROFILE,
    CHUNKING_STRATEGY_VERSION: _BOUNDARIES_FIRST_PROFILE,
    'recursive-sentence-first-v1': _SENTENCE_FIRST_PROFILE,
    SENTENCE_FIRST_CHUNKING_STRATEGY_VERSION: _SENTENCE_FIRST_PROFILE,
}
_RECURSIVE_SPLIT_SEPARATORS = _CHUNK_BOUNDARY_PROFILES[CHUNKING_STRATEGY_VERSION][0]


def effective_chunk_overlap(overlap_characters: int, max_characters: int) -> int:
    """Return the profile-level effective overlap target under a hard maximum.

    Overlap is capped at one third of the usable character budget so a full
    core can keep at least twice as many new characters as repeated ones
    (``overlap <= core // 2``). Section prefixes, synthetic table headers, and
    short source fragments may reduce a chunk's measured overlap further.
    """
    if overlap_characters <= 0 or max_characters <= 1:
        return 0
    return min(overlap_characters, (max_characters - 1) // 3)


def _chunk_boundary_profile(version: str) -> tuple[tuple[_BoundarySeparator, ...], int]:
    profile = _CHUNK_BOUNDARY_PROFILES.get(version)
    if profile is None:
        raise ValueError(f'unsupported chunking_strategy_version: {version!r}')
    return profile


_GRAPHEME_CLUSTER = regex.compile(r'\X')


def _is_emoji_modifier(character: str) -> bool:
    return 0x1F3FB <= ord(character) <= 0x1F3FF


def _is_prepend_character(character: str) -> bool:
    code = ord(character)
    if 0x0600 <= code <= 0x0605 or code == 0x06DD or code == 0x070F:
        return True
    if 0x0890 <= code <= 0x0891 or code == 0x08E2:
        return True
    if code in {0x110BD, 0x110CD, 0x1193F, 0x11941, 0x11A3A, 0x11D46, 0x11F02}:
        return True
    return 0x11A84 <= code <= 0x11A89


def _is_grapheme_extend(character: str) -> bool:
    if _is_prepend_character(character):
        return False
    if _is_emoji_modifier(character):
        return True
    code = ord(character)
    if (
        0xFE00 <= code <= 0xFE0F
        or 0xE0100 <= code <= 0xE01EF
        or 0xE0020 <= code <= 0xE007F
        or code in {0x0E33, 0x0EB3}
    ):
        return True
    return unicodedata.category(character) in {'Mn', 'Me', 'Mc', 'Cf'}


def _grapheme_boundaries(text: str) -> list[int]:
    """Return sorted code-point offsets that start/end extended grapheme clusters.

    Boundaries come from the Unicode extended-grapheme-cluster rules (UAX #29)
    implemented by the ``regex`` engine. Matches are streamed with ``finditer``
    and only their end offsets are retained, so long inputs do not keep
    per-cluster match objects or substrings alive.
    """
    if not text:
        return [0]
    boundaries = [0]
    boundaries.extend(match.end() for match in _GRAPHEME_CLUSTER.finditer(text))
    return boundaries


def _is_cjk_character(character: str) -> bool:
    code = ord(character)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0x1100 <= code <= 0x11FF
        or 0x3130 <= code <= 0x318F
        or 0xAC00 <= code <= 0xD7AF
        or 0x20000 <= code <= 0x2FA1F
    )


def _grapheme_word_class(cluster: str) -> str:
    for character in cluster:
        if (
            _is_grapheme_extend(character)
            or character == '\u200d'
            or _is_prepend_character(character)
        ):
            continue
        if character.isspace() or unicodedata.category(character) in {
            'Cc',
            'Cf',
            'Zl',
            'Zp',
        }:
            return 'break'
        if _is_cjk_character(character):
            return 'cjk'
        if character in {"'", '’', 'ʼ', '_'} or character.isalnum():
            return 'word'
        return 'break'
    return 'break'


def _word_boundary_positions(text: str, boundaries: list[int] | None = None) -> list[int]:
    """Return cluster-start offsets that are legal word breaks in mixed scripts."""
    if not text:
        return [0]
    cluster_boundaries = boundaries if boundaries is not None else _grapheme_boundaries(text)
    classes = [
        _grapheme_word_class(text[start:end])
        for start, end in zip(cluster_boundaries, cluster_boundaries[1:], strict=False)
    ]
    positions = [0]
    for index in range(1, len(classes)):
        if not (classes[index - 1] == 'word' and classes[index] == 'word'):
            positions.append(cluster_boundaries[index])
    return positions


class _StreamingBoundaryIndex:
    """Expose grapheme and word boundaries one bounded forward window at a time.

    Splitting a long source block only needs the boundaries around the current
    hard budget, but materializing them eagerly would keep two full per-code-point
    Python lists (cluster offsets and word starts) for the whole paragraph. This
    index streams ``\\X`` matches forward instead and retains at most one window of
    offsets, which callers bound with ``max_characters``.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._matches = _GRAPHEME_CLUSTER.finditer(text)
        self._cluster_start = 0
        self._cluster_end = 0
        self._previous_class: str | None = None
        self._finished = False
        self._graphemes: deque[int] = deque()
        self._words: deque[int] = deque()
        self._load_next_cluster()

    def _load_next_cluster(self) -> None:
        match = next(self._matches, None)
        if match is None:
            self._finished = True
            return
        self._cluster_start = match.start()
        self._cluster_end = match.end()

    def window(self, start: int, end: int) -> tuple[list[int], list[int]]:
        """Return cluster ends and word starts in ``(start, end]``.

        Consecutive calls must use non-decreasing ``start`` values, which the
        depth-first split order guarantees; a call may reuse buffered offsets
        from an earlier, wider window.
        """
        while self._graphemes and self._graphemes[0] <= start:
            self._graphemes.popleft()
        while self._words and self._words[0] <= start:
            self._words.popleft()
        # Consume the cluster that starts at ``end`` too: the word boundary at
        # ``end`` depends on the class of the cluster after it. Its end offset
        # stays buffered for a later window instead of being returned now.
        while not self._finished and self._cluster_start <= end:
            cluster_start = self._cluster_start
            cluster_end = self._cluster_end
            if cluster_end > start:
                self._graphemes.append(cluster_end)
            cluster_class = _grapheme_word_class(self._text[cluster_start:cluster_end])
            if (
                self._previous_class is not None
                and cluster_start > start
                and not (self._previous_class == 'word' and cluster_class == 'word')
            ):
                self._words.append(cluster_start)
            self._previous_class = cluster_class
            self._load_next_cluster()
        return (
            [position for position in self._graphemes if position <= end],
            [position for position in self._words if position <= end],
        )


class _GraphemeBoundaryCursor:
    """Answer forward 'is this source offset a cluster boundary' queries.

    The cursor keeps only the current ``\\X`` match, so validating overlap
    offsets never materializes every boundary of a long block. Queries are
    expected to advance with the document; a rewind cannot be answered without
    rescanning, so it is reported as unsafe and optional overlap is omitted.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._matches = _GRAPHEME_CLUSTER.finditer(text)
        self._cluster_start = 0
        self._cluster_end = 0
        self._finished = False
        self._load_next_cluster()

    def _load_next_cluster(self) -> None:
        match = next(self._matches, None)
        if match is None:
            self._finished = True
            return
        self._cluster_start = match.start()
        self._cluster_end = match.end()

    def is_boundary(self, offset: int) -> bool:
        if offset <= 0 or offset >= len(self._text):
            return True
        if offset < self._cluster_start:
            return False
        while not self._finished and self._cluster_end < offset:
            self._load_next_cluster()
        if self._finished:
            return False
        return offset == self._cluster_start or offset == self._cluster_end


def _snap_grapheme_boundary(position: int, boundaries: list[int], maximum: int) -> int | None:
    index = bisect_left(boundaries, position)
    if index >= len(boundaries):
        return None
    snapped = boundaries[index]
    return snapped if snapped <= maximum else None


def _snap_back_grapheme_boundary(position: int, boundaries: list[int]) -> int:
    index = bisect_right(boundaries, position)
    return boundaries[index - 1] if index else 0


def _nearest_boundary(
    candidates: list[int],
    desired: int,
    low: int,
    high: int,
) -> int | None:
    if low > high:
        return None
    first = bisect_left(candidates, low)
    last = bisect_right(candidates, high) - 1
    if first > last:
        return None
    insertion = bisect_left(candidates, desired, first, last + 1)
    options: list[int] = []
    if first <= insertion <= last:
        options.append(candidates[insertion])
    if first <= insertion - 1 <= last:
        options.append(candidates[insertion - 1])
    if not options:
        return None
    return min(options, key=lambda candidate: (abs(candidate - desired), candidate))


def _first_visible_boundary(content: str, candidates: list[int], start_limit: int) -> int | None:
    index = bisect_left(candidates, start_limit)
    while index < len(candidates):
        position = candidates[index]
        if position >= len(content):
            return None
        if not content[position].isspace():
            return position
        index += 1
    return None


def _aligned_suffix_start(content: str, limit: int, *, prefer_words: bool = True) -> int:
    if limit <= 0 or not content:
        return len(content)
    start_limit = max(0, len(content) - limit)
    boundaries = _grapheme_boundaries(content)
    if prefer_words:
        word_positions = _word_boundary_positions(content, boundaries)
        word_start = _first_visible_boundary(content, word_positions, start_limit)
        minimum_word_overlap = max(1, limit // 4)
        if word_start is not None and len(content) - word_start >= minimum_word_overlap:
            return word_start
    grapheme_start = _first_visible_boundary(content, boundaries, start_limit)
    if grapheme_start is not None:
        return grapheme_start
    # No visible cluster start inside the optional overlap window. Use any
    # cluster start that fits, else drop the overlap: never duplicate a partial
    # cluster just to fill the limit (that could also exceed the reserved budget).
    index = bisect_left(boundaries, start_limit)
    if index < len(boundaries) and boundaries[index] < len(content):
        return boundaries[index]
    return len(content)


def _aligned_prefix_length(text: str, minimum: int, maximum: int) -> int | None:
    if not text:
        return 0
    low = max(1, minimum)
    high = min(len(text) - 1, maximum)
    if low > high:
        return None
    boundaries = _grapheme_boundaries(text)
    for candidates in (_word_boundary_positions(text, boundaries), boundaries):
        index = bisect_left(candidates, low)
        while index < len(candidates):
            position = candidates[index]
            if position > high:
                break
            if not text[position].isspace():
                return position
            index += 1
    return _nearest_boundary(boundaries, low, low, high)


def _select_span_boundary(
    candidates: list[int],
    *,
    start: int,
    end: int,
    minimum_piece: int,
    preferred_start: int,
    require_balanced: bool,
    require_preferred: bool,
    prefer_largest: bool,
) -> int | None:
    """Select a boundary, optionally enforcing the soft length preferences."""
    window = [candidate for candidate in candidates if candidate > start]
    if require_balanced:
        window = [
            candidate
            for candidate in window
            if candidate - start >= minimum_piece and end - candidate >= minimum_piece
        ]
    if require_preferred:
        window = [candidate for candidate in window if candidate >= preferred_start]
    if not window:
        return None
    if prefer_largest:
        return max(window)
    midpoint = (start + end) // 2
    return min(window, key=lambda candidate: (abs(candidate - midpoint), candidate))


def _recursive_split_spans(
    text: str,
    max_characters: int,
    min_characters: int,
    separators: tuple[_BoundarySeparator, ...] = _RECURSIVE_SPLIT_SEPARATORS,
    short_separator_count: int = 3,
) -> list[tuple[int, int]]:
    """Split text by boundary priority until each range fits its character budget.

    The hard character budget always wins over the soft minimum length: when no
    boundary satisfies the minimum, any grapheme-cluster boundary inside the
    budget is accepted before falling back to a deterministic code-point cut.
    """
    if max_characters < 1:
        raise ValueError('max_characters must be positive')
    minimum = min(min_characters, max_characters // 2)
    boundary_index = _StreamingBoundaryIndex(text)
    spans: list[tuple[int, int]] = []
    pending = [(0, len(text))]
    while pending:
        start, end = pending.pop()
        if end - start <= max_characters:
            grapheme_window, _ = boundary_index.window(start, end)
            for separator in separators[:short_separator_count]:
                candidates: list[int] = []
                for match in separator.finditer(text, start, end):
                    raw_boundary = match.end()
                    if not (start < raw_boundary < end):
                        continue
                    boundary = _snap_grapheme_boundary(raw_boundary, grapheme_window, end - 1)
                    if boundary is not None and start < boundary < end:
                        candidates.append(boundary)
                if end - start > max_characters // 2:
                    minimum_piece = min(max_characters // 4, (end - start) // 4)
                    candidates = [
                        candidate
                        for candidate in candidates
                        if candidate - start >= minimum_piece and end - candidate >= minimum_piece
                    ]
                if candidates:
                    midpoint = (start + end) // 2
                    boundary = min(candidates, key=lambda candidate: abs(candidate - midpoint))
                    pending.append((boundary, end))
                    pending.append((start, boundary))
                    break
            else:
                spans.append((start, end))
            continue

        hard_end = start + max_characters
        minimum_piece = max(
            minimum,
            min(max_characters // 4, (end - start) // 4),
        )
        preferred_start = start + max(1, max_characters // 2)
        grapheme_window, word_window = boundary_index.window(start, hard_end)
        separator_windows: list[list[int]] = []
        for separator in separators:
            candidates = []
            for match in separator.finditer(text, start, hard_end):
                raw_boundary = match.end()
                if not (start < raw_boundary <= hard_end):
                    continue
                snapped = _snap_grapheme_boundary(raw_boundary, grapheme_window, hard_end)
                if snapped is not None and start < snapped <= hard_end:
                    candidates.append(snapped)
            separator_windows.append(candidates)
        sources: list[tuple[list[int], bool]] = [
            (candidates, True) for candidates in separator_windows
        ]
        sources.append((word_window, False))
        sources.append((grapheme_window, False))
        boundary: int | None = None
        for require_balanced, require_preferred in ((True, True), (True, False), (False, False)):
            for candidates, prefer_largest in sources:
                boundary = _select_span_boundary(
                    candidates,
                    start=start,
                    end=end,
                    minimum_piece=minimum_piece,
                    preferred_start=preferred_start,
                    require_balanced=require_balanced,
                    require_preferred=require_preferred,
                    prefer_largest=prefer_largest,
                )
                if boundary is not None:
                    break
            if boundary is not None:
                break
        if boundary is None:
            # One cluster spans the whole hard budget: cut deterministically at
            # the budget so concatenation and source locators stay exact.
            boundary = hard_end
        pending.append((boundary, end))
        pending.append((start, boundary))
    return spans


def _split_source_block(
    block: DocumentSourceBlock,
    max_characters: int,
    min_characters: int = 0,
    *,
    chunking_strategy_version: ChunkingStrategyVersion = CHUNKING_STRATEGY_VERSION,
) -> list[tuple[str, SourceLocator]]:
    text = block.text
    separators, short_separator_count = _chunk_boundary_profile(chunking_strategy_version)
    result: list[tuple[str, SourceLocator]] = []
    for start, end in _recursive_split_spans(
        text, max_characters, min_characters, separators, short_separator_count
    ):
        raw_part = text[start:end]
        preserve_indentation = (
            block.block_type == 'code_block' or block.locator.kind == 'code_block'
        )
        leading = 0 if preserve_indentation else len(raw_part) - len(raw_part.lstrip())
        trailing = len(raw_part.rstrip())
        raw_boundaries = _grapheme_boundaries(raw_part)
        leading_index = bisect_left(raw_boundaries, leading)
        if leading_index >= len(raw_boundaries) or raw_boundaries[leading_index] != leading:
            leading = raw_boundaries[leading_index - 1] if leading_index > 0 else 0
        trailing_index = bisect_left(raw_boundaries, trailing)
        if trailing_index >= len(raw_boundaries) or raw_boundaries[trailing_index] != trailing:
            trailing = (
                raw_boundaries[trailing_index]
                if trailing_index < len(raw_boundaries)
                else len(raw_part)
            )
        part_start = start + leading
        part_end = start + trailing
        part = raw_part[leading:trailing]
        if part:
            source_char_start = block.locator.char_start
            source_start = (
                source_char_start + part_start if source_char_start is not None else part_start
            )
            source_end = source_char_start + part_end if source_char_start is not None else part_end
            result.append(
                (
                    part,
                    block.locator.model_copy(
                        update={
                            'char_start': source_start,
                            'char_end': source_end,
                            'section_path': block.section_path or block.locator.section_path,
                        }
                    ),
                )
            )
    return result


def chunk_source_blocks(
    blocks: list[DocumentSourceBlock],
    *,
    scope: CorpusScope,
    parser_version: str,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
    min_characters: int = 0,
    chunking_strategy_version: ChunkingStrategyVersion = CHUNKING_STRATEGY_VERSION,
) -> list[DocumentChunk]:
    """Build bounded, section-aware windows while preserving source locators.

    Chunk character offsets preserve the coordinate space of each source block
    (document-relative for raw text adapters, block-local for normalized adapters).
    Non-heading locators recover fragments that appear verbatim in ``chunk.text``.
    Heading-kind locators also carry section context, so they may identify a heading
    block that is represented in ``section_path`` rather than repeated in chunk text.
    """

    if max_characters < 256:
        raise ValueError('max_characters must be at least 256')
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError('overlap_characters must be non-negative and smaller than max_characters')
    if min_characters < 0 or min_characters + overlap_characters >= max_characters:
        raise ValueError(
            'min_characters plus overlap_characters must be smaller than max_characters'
        )
    separators, _ = _chunk_boundary_profile(chunking_strategy_version)
    if not blocks:
        return []

    chunks: list[DocumentChunk] = []
    documents: dict[str, list[DocumentSourceBlock]] = {}
    for block in sorted(blocks, key=lambda item: (item.document_id, item.sequence)):
        if block.block_type == 'boilerplate':
            continue
        documents.setdefault(block.document_id, []).append(block)

    for document_id, document_blocks in documents.items():
        if not document_blocks:
            continue
        # PDF heading blocks retain pdf_page locator kinds, so heading provenance
        # comes from either the locator kind or the source block type.
        heading_block_starts = frozenset(
            block.locator.block_start
            for block in document_blocks
            if block.block_type == 'heading' and block.locator.block_start is not None
        )
        heading_context_by_block: dict[int, tuple[SourceLocator, ...]] = {}
        active_headings: list[tuple[tuple[str, ...], SourceLocator]] = []
        for block in document_blocks:
            block_section = block.section_path or block.locator.section_path
            if block.block_type == 'heading' and block_section:
                active_headings = [
                    (path, locator)
                    for path, locator in active_headings
                    if len(path) < len(block_section)
                ]
                active_headings.append((block_section, block.locator))
            if block.locator.block_start is not None:
                heading_context_by_block[block.locator.block_start] = tuple(
                    locator
                    for path, locator in active_headings
                    if block_section[: len(path)] == path
                )

        table_header_blocks: dict[int, DocumentSourceBlock] = {}
        for block in document_blocks:
            if (
                (block.block_type == 'table_row' or block.locator.kind == 'table_row')
                and block.locator.table_index is not None
                and block.locator.row_index == 0
            ):
                table_header_blocks.setdefault(block.locator.table_index, block)

        blocks_by_start = {
            block.locator.block_start: block
            for block in document_blocks
            if block.locator.block_start is not None
        }
        source_grapheme_cursors: dict[int, _GraphemeBoundaryCursor] = {}

        def is_source_grapheme_boundary(
            offset: int | None,
            locator: SourceLocator,
            blocks: dict[int, DocumentSourceBlock] = blocks_by_start,
            cursors: dict[int, _GraphemeBoundaryCursor] = source_grapheme_cursors,
        ) -> bool:
            """Whether a source offset is a complete-cluster boundary.

            Overlap is optional. When an offset falls inside a grapheme that an
            earlier hard-budget cut split, repeating it as overlap would
            duplicate a partial cluster, so the caller omits that overlap.
            """
            if offset is None or locator.block_start is None:
                return True
            block = blocks.get(locator.block_start)
            if block is None or block.locator.char_start is None:
                return True
            cursor = cursors.get(locator.block_start)
            if cursor is None:
                cursor = _GraphemeBoundaryCursor(block.text)
                cursors[locator.block_start] = cursor
            return cursor.is_boundary(offset - block.locator.char_start)

        def is_source_heading(
            locator: SourceLocator,
            heading_starts: frozenset[int] = heading_block_starts,
        ) -> bool:
            return locator.kind == 'heading' or locator.block_start in heading_starts

        def matches_table_header(
            locator: SourceLocator,
            header_block: DocumentSourceBlock,
            header_blocks: dict[int, DocumentSourceBlock] = table_header_blocks,
        ) -> bool:
            header_locator = header_block.locator
            if (
                locator.block_start is not None
                and header_locator.block_start is not None
                and locator.block_start == header_locator.block_start
            ):
                return True
            if locator.kind != 'table_row' or locator.table_index is None or locator.row_index != 0:
                return False
            candidate = header_blocks.get(locator.table_index)
            return (
                candidate is not None
                and candidate.locator.block_start == header_locator.block_start
            )

        def is_header_only_group(parts: list[tuple[str, SourceLocator]]) -> bool:
            return bool(parts) and all(is_source_heading(locator) for _, locator in parts)

        def same_part_boundary(
            left_parts: list[tuple[str, SourceLocator]],
            right_parts: list[tuple[str, SourceLocator]],
        ) -> bool:
            return {locator.part_path for _, locator in left_parts} == {
                locator.part_path for _, locator in right_parts
            }

        def parts_start_structure(parts: list[tuple[str, SourceLocator]]) -> tuple[str, int | None]:
            for _, locator in parts:
                if not is_source_heading(locator):
                    return _structure_boundary_key(locator)
            return _structure_boundary_key(parts[0][1]) if parts else ('prose', None)

        def parts_end_structure(parts: list[tuple[str, SourceLocator]]) -> tuple[str, int | None]:
            for _, locator in reversed(parts):
                if not is_source_heading(locator):
                    return _structure_boundary_key(locator)
            return _structure_boundary_key(parts[-1][1]) if parts else ('prose', None)

        def table_header_cost(
            block: DocumentSourceBlock,
            core_budget: int,
            prefix_cost: int,
            header_blocks: dict[int, DocumentSourceBlock] = table_header_blocks,
        ) -> int:
            table_index = block.locator.table_index
            if table_index is None or (
                block.block_type != 'table_row' and block.locator.kind != 'table_row'
            ):
                return 0
            header_block = header_blocks.get(table_index)
            if header_block is None:
                return 0
            if block.locator.row_index == 0 or (
                block.locator.block_start is not None
                and block.locator.block_start == header_block.locator.block_start
            ):
                return 0
            cost = len(header_block.text) + 1
            if core_budget - cost - prefix_cost < 1:
                return 0
            return cost

        # Keep core windows small enough to prepend an exact suffix from the preceding
        # window. A long section label reduces overlap instead of overflowing the limit.
        groups: list[tuple[tuple[str, ...], list[tuple[str, SourceLocator]], int, int]] = []
        pending: list[tuple[str, SourceLocator]] = []
        pending_section: tuple[str, ...] | None = None
        pending_structure: tuple[str, int | None] | None = None
        pending_overlap = 0
        pending_budget = max_characters

        def section_prefix(section: tuple[str, ...]) -> str:
            return rendered_section_prefix(section, max_characters, chunking_strategy_version)

        def leading_heading_omitted(
            parts: list[tuple[str, SourceLocator]],
            heading_starts: frozenset[int] = heading_block_starts,
        ) -> bool:
            if not parts:
                return False
            section = _common_section_path([locator for _, locator in parts])
            if not section:
                return False
            text, locator = parts[0]
            is_heading = locator.kind == 'heading' or locator.block_start in heading_starts
            return is_heading and text == section[-1]

        def body(parts: list[tuple[str, SourceLocator]]) -> str:
            if not parts:
                return ''
            body_parts = [text for text, _ in parts]
            if leading_heading_omitted(parts):
                body_parts = body_parts[1:]
            return '\n'.join(body_parts)

        def render(parts: list[tuple[str, SourceLocator]]) -> str:
            section = _common_section_path([locator for _, locator in parts])
            prefix = section_prefix(section)
            content = body(parts)
            return f'{prefix}\n{content}' if prefix else content

        for block in document_blocks:
            section = block.section_path or block.locator.section_path
            structure = _structure_boundary_key(block.locator)
            if pending_section is not None and (
                not _same_chunk_section(section, pending_section) or structure != pending_structure
            ):
                if pending:
                    groups.append((pending_section, pending, pending_overlap, pending_budget))
                pending = []
                pending_section = None
                pending_structure = None

            prefix = section_prefix(section)
            prefix_cost = len(prefix) + 1 if prefix else 0
            effective_overlap = effective_chunk_overlap(
                overlap_characters, max_characters - prefix_cost
            )
            core_budget = max_characters - effective_overlap - (1 if effective_overlap else 0)
            reserved_header_cost = table_header_cost(block, core_budget, prefix_cost)
            effective_block_budget = core_budget - reserved_header_cost
            fragment_limit = max(1, effective_block_budget - prefix_cost)
            fragments = _split_source_block(
                block,
                fragment_limit,
                min_characters,
                chunking_strategy_version=chunking_strategy_version,
            )
            if pending_section is None:
                pending_section = section
                pending_structure = structure
                pending_overlap = effective_overlap
                pending_budget = effective_block_budget

            for fragment, locator in fragments:
                if pending and len(render(pending + [(fragment, locator)])) > pending_budget:
                    if pending_section is not None:
                        groups.append((pending_section, pending, pending_overlap, pending_budget))
                    pending = []
                    pending_section = section
                    pending_structure = structure
                    pending_overlap = effective_overlap
                    pending_budget = effective_block_budget
                pending.append((fragment, locator))
        if pending and pending_section is not None:
            groups.append((pending_section, pending, pending_overlap, pending_budget))

        def rebalance_from_previous(
            window_groups: list[tuple[tuple[str, ...], list[tuple[str, SourceLocator]], int, int]],
            index: int,
        ) -> bool:
            previous = window_groups[index - 1]
            current = window_groups[index]
            previous_section, previous_parts, previous_overlap, previous_budget = previous
            section, parts, overlap, budget = current
            if (
                not previous_parts
                or not parts
                or len(body(parts)) >= min_characters
                or not _same_chunk_section(previous_section, section)
                or previous_overlap != overlap
                or previous_budget != budget
                or _structure_boundary_key(previous_parts[-1][1])
                != _structure_boundary_key(parts[0][1])
                or leading_heading_omitted(parts)
            ):
                return False

            previous_parts = list(previous_parts)
            parts = list(parts)
            changed = False
            while len(body(parts)) < min_characters and previous_parts:
                previous_text, previous_locator = previous_parts[-1]
                candidate_previous = previous_parts[:-1]
                candidate_current = [(previous_text, previous_locator), *parts]
                if (
                    candidate_previous
                    and len(body(candidate_previous)) >= min_characters
                    and len(render(candidate_previous)) <= previous_budget
                    and len(render(candidate_current)) <= budget
                ):
                    previous_parts = candidate_previous
                    parts = candidate_current
                    changed = True
                    continue

                if previous_locator.char_start is None or len(previous_text) < 2:
                    break
                needed = min_characters - len(body(parts)) - (1 if parts else 0)
                if needed <= 0 or needed >= len(previous_text):
                    break
                desired_cut = max(1, len(previous_text) - needed)
                previous_boundaries = _grapheme_boundaries(previous_text)
                previous_words = _word_boundary_positions(previous_text, previous_boundaries)
                natural_boundaries: list[int] = []
                for separator in separators:
                    for match in separator.finditer(previous_text):
                        raw_boundary = match.end()
                        if desired_cut <= raw_boundary < len(previous_text):
                            snapped = _snap_grapheme_boundary(
                                raw_boundary, previous_boundaries, len(previous_text) - 1
                            )
                            if snapped is not None and snapped >= desired_cut:
                                natural_boundaries.append(snapped)
                if natural_boundaries:
                    split_at = min(natural_boundaries)
                else:
                    aligned = _nearest_boundary(
                        previous_words,
                        desired_cut,
                        desired_cut,
                        len(previous_text) - 1,
                    )
                    if aligned is None:
                        aligned = _nearest_boundary(
                            previous_boundaries,
                            desired_cut,
                            desired_cut,
                            len(previous_text) - 1,
                        )
                    if aligned is None:
                        # Rebalancing is optional: never cut through a cluster.
                        break
                    split_at = aligned
                # Trim complete whitespace clusters without losing code points
                # when a cluster straddles the whitespace boundary.
                prefix_end = previous_boundaries[
                    bisect_left(previous_boundaries, len(previous_text[:split_at].rstrip()))
                ]
                suffix_raw = previous_text[split_at:]
                suffix_leading = len(suffix_raw) - len(suffix_raw.lstrip())
                suffix_start = _snap_back_grapheme_boundary(
                    split_at + suffix_leading, previous_boundaries
                )
                prefix = previous_text[:prefix_end]
                suffix = previous_text[suffix_start:]
                if not prefix or not suffix:
                    break
                prefix_locator = previous_locator.model_copy(
                    update={'char_end': previous_locator.char_start + len(prefix)}
                )
                moved_locator = previous_locator.model_copy(
                    update={
                        'char_start': previous_locator.char_start + suffix_start,
                    }
                )
                candidate_previous = [*previous_parts[:-1], (prefix, prefix_locator)]
                candidate_current = [(suffix, moved_locator), *parts]
                if (
                    len(body(candidate_previous)) < min_characters
                    or len(body(candidate_current)) < min_characters
                    or len(render(candidate_previous)) > previous_budget
                    or len(render(candidate_current)) > budget
                ):
                    break
                previous_parts = candidate_previous
                parts = candidate_current
                changed = True

            if changed:
                window_groups[index - 1] = (
                    previous_section,
                    previous_parts,
                    previous_overlap,
                    previous_budget,
                )
                window_groups[index] = (section, parts, overlap, budget)
            return changed

        # Merge undersized windows only within the same top-level section and core budget.
        changed = True
        while changed:
            changed = False
            for index, (section, parts, overlap, budget) in enumerate(groups):
                if len(body(parts)) >= min_characters:
                    continue
                if index + 1 < len(groups):
                    next_section, next_parts, next_overlap, next_budget = groups[index + 1]
                    if not parts or not next_parts:
                        continue
                    combined = parts + next_parts
                    source_offset = next_parts[0][1].char_start
                    if (
                        _structure_boundary_key(parts[-1][1])
                        == _structure_boundary_key(next_parts[0][1])
                        and _same_chunk_section(section, next_section)
                        and overlap == next_overlap
                        and budget == next_budget
                        and len(render(combined)) <= budget
                    ):
                        groups[index : index + 2] = [(section, combined, overlap, budget)]
                        changed = True
                        break
                    if (
                        _structure_boundary_key(parts[-1][1])
                        == _structure_boundary_key(next_parts[0][1])
                        and _same_chunk_section(section, next_section)
                        and overlap == next_overlap
                        and budget == next_budget
                        and not leading_heading_omitted(next_parts)
                        and source_offset is not None
                    ):
                        current_length = len(body(parts))
                        needed = min_characters - current_length
                        if current_length:
                            needed -= 1
                        next_text, next_locator = next_parts[0]
                        max_transfer = len(body(next_parts)) - min_characters
                        if 0 < needed <= max_transfer and needed < len(next_text):
                            transfer = _aligned_prefix_length(
                                next_text, needed, min(max_transfer, len(next_text) - 1)
                            )
                        else:
                            transfer = None
                        if transfer is not None:
                            moved_locator = next_locator.model_copy(
                                update={'char_end': source_offset + transfer}
                            )
                            remainder_locator = next_locator.model_copy(
                                update={'char_start': source_offset + transfer}
                            )
                            moved_parts = parts + [(next_text[:transfer], moved_locator)]
                            remainder_parts = [
                                (next_text[transfer:], remainder_locator),
                                *next_parts[1:],
                            ]
                            if (
                                len(render(moved_parts)) <= budget
                                and len(render(remainder_parts)) <= next_budget
                                and len(body(remainder_parts)) >= min_characters
                            ):
                                groups[index : index + 2] = [
                                    (section, moved_parts, overlap, budget),
                                    (next_section, remainder_parts, next_overlap, next_budget),
                                ]
                                changed = True
                                break
                if index > 0:
                    previous_section, previous_parts, previous_overlap, previous_budget = groups[
                        index - 1
                    ]
                    combined = previous_parts + parts
                    if (
                        _structure_boundary_key(previous_parts[-1][1])
                        == _structure_boundary_key(parts[0][1])
                        and _same_chunk_section(section, previous_section)
                        and overlap == previous_overlap
                        and budget == previous_budget
                        and len(render(combined)) <= budget
                    ):
                        groups[index - 1 : index + 1] = [(section, combined, overlap, budget)]
                        changed = True
                        break
                    if rebalance_from_previous(groups, index):
                        changed = True
                        break

        # Fold orphan heading-only groups into adjacent content in the same top-level
        # section when the rendered provenance and size still fit. Any genuinely
        # unplaceable heading material is dropped from chunks and reported separately.
        # Keep a stable source-order priority with a linked list and candidate heap so
        # successful merges do not rescan the list or pop from its middle.
        alive = [True] * len(groups)
        if groups:
            previous_index = [index - 1 for index in range(len(groups))]
            next_index = [index + 1 for index in range(len(groups))]
            next_index[-1] = -1
            candidates = [
                index
                for index, (_, parts, _, _) in enumerate(groups)
                if is_header_only_group(parts)
            ]
            heapq.heapify(candidates)
            queued = [False] * len(groups)
            for index in candidates:
                queued[index] = True

            while candidates:
                index = heapq.heappop(candidates)
                queued[index] = False
                if not alive[index]:
                    continue
                orphan_section, orphan_parts, _overlap, _budget = groups[index]
                if not is_header_only_group(orphan_parts):
                    continue
                next_candidate = next_index[index]
                if next_candidate != -1:
                    next_section, next_parts, next_overlap, next_budget = groups[next_candidate]
                    if (
                        next_parts
                        and _same_chunk_section(orphan_section, next_section)
                        and same_part_boundary(orphan_parts, next_parts)
                    ):
                        combined_parts = orphan_parts + next_parts
                        if len(render(combined_parts)) <= next_budget:
                            groups[next_candidate] = (
                                next_section,
                                combined_parts,
                                next_overlap,
                                next_budget,
                            )
                            previous = previous_index[index]
                            previous_index[next_candidate] = previous
                            if previous != -1:
                                next_index[previous] = next_candidate
                            alive[index] = False
                            for candidate_index in (next_candidate, previous):
                                if (
                                    candidate_index != -1
                                    and alive[candidate_index]
                                    and not queued[candidate_index]
                                    and is_header_only_group(groups[candidate_index][1])
                                ):
                                    queued[candidate_index] = True
                                    heapq.heappush(candidates, candidate_index)
                            continue
                previous_candidate = previous_index[index]
                if previous_candidate != -1:
                    previous_section, previous_parts, previous_overlap, previous_budget = groups[
                        previous_candidate
                    ]
                    if (
                        previous_parts
                        and _same_chunk_section(previous_section, orphan_section)
                        and same_part_boundary(previous_parts, orphan_parts)
                    ):
                        combined_parts = previous_parts + orphan_parts
                        if len(render(combined_parts)) <= previous_budget:
                            groups[previous_candidate] = (
                                previous_section,
                                combined_parts,
                                previous_overlap,
                                previous_budget,
                            )
                            following = next_index[index]
                            next_index[previous_candidate] = following
                            if following != -1:
                                previous_index[following] = previous_candidate
                            alive[index] = False
                            for candidate_index in (previous_candidate, following):
                                if (
                                    candidate_index != -1
                                    and alive[candidate_index]
                                    and not queued[candidate_index]
                                    and is_header_only_group(groups[candidate_index][1])
                                ):
                                    queued[candidate_index] = True
                                    heapq.heappush(candidates, candidate_index)
                            continue
        groups = [
            group
            for index, group in enumerate(groups)
            if alive[index] and not is_header_only_group(group[1])
        ]

        def overlap_suffix(
            parts: list[tuple[str, SourceLocator]],
            limit: int,
            header_block: DocumentSourceBlock | None = None,
        ) -> tuple[str, list[SourceLocator]]:
            if header_block is not None:
                parts = [
                    (text, locator)
                    for text, locator in parts
                    if not matches_table_header(locator, header_block)
                ]
            content = body(parts)
            if limit == 0 or not content:
                return '', []
            prefer_words = not any(locator.kind == 'code_block' for _, locator in parts)
            suffix = content[_aligned_suffix_start(content, limit, prefer_words=prefer_words) :]
            remaining = len(suffix)
            selected: list[SourceLocator] = []
            eligible = parts
            if leading_heading_omitted(parts):
                eligible = eligible[1:]
            for index in range(len(eligible) - 1, -1, -1):
                text, locator = eligible[index]
                take = min(remaining, len(text))
                if take:
                    if take < len(text) and locator.char_start is not None:
                        locator = locator.model_copy(
                            update={'char_start': locator.char_start + len(text) - take}
                        )
                    selected.append(locator)
                    remaining -= take
                if remaining and index > 0:
                    remaining -= 1  # Newline between source fragments.
                if remaining <= 0:
                    break
            if selected and (
                not is_source_grapheme_boundary(selected[-1].char_start, selected[-1])
                or not is_source_grapheme_boundary(eligible[-1][1].char_end, eligible[-1][1])
            ):
                # The suffix starts or ends inside a grapheme split by a hard
                # budget cut; omit the optional overlap rather than duplicate a
                # partial cluster that the rendered fragment re-segments.
                return '', []
            return suffix, list(dict.fromkeys(reversed(selected)))

        previous_group: tuple[tuple[str, ...], list[tuple[str, SourceLocator]], int, int] | None = (
            None
        )
        for sequence, (section, parts, overlap, budget) in enumerate(groups):
            prefix = section_prefix(section)
            overlap_text = ''
            overlap_locators: list[SourceLocator] = []
            core_body = body(parts)
            base_budget = max_characters - overlap - (1 if overlap else 0)
            reserved_header_cost = base_budget - budget
            table_header_block: DocumentSourceBlock | None = None
            if reserved_header_cost > 0:
                table_indexes = {
                    locator.table_index
                    for _, locator in parts
                    if locator.kind == 'table_row' and locator.table_index is not None
                }
                if len(table_indexes) == 1:
                    candidate_header = table_header_blocks.get(next(iter(table_indexes)))
                    if (
                        candidate_header is not None
                        and reserved_header_cost == len(candidate_header.text) + 1
                    ):
                        table_header_block = candidate_header
            if (
                previous_group is not None
                and _same_chunk_section(previous_group[0], section)
                and previous_group[1]
                and parts
                and parts_end_structure(previous_group[1]) == parts_start_structure(parts)
            ):
                overlap_limit = min(overlap, len(core_body) // 2)
                overlap_text, overlap_locators = overlap_suffix(
                    previous_group[1], overlap_limit, table_header_block
                )
            content = '\n'.join(part for part in (overlap_text, core_body) if part)
            if table_header_block is not None:
                content = (
                    f'{table_header_block.text}\n{content}' if content else table_header_block.text
                )
            text = f'{prefix}\n{content}' if prefix else content
            if len(text) > max_characters:
                raise ValueError(
                    f'chunk exceeds max_characters after rendering ({len(text)} > {max_characters})'
                )
            core_locators = [locator for _, locator in parts]
            body_locators = ([table_header_block.locator] if table_header_block else []) + (
                overlap_locators + core_locators
            )
            heading_locators = [
                heading_locator
                for locator in body_locators
                if locator.block_start is not None
                for heading_locator in heading_context_by_block.get(locator.block_start, ())
            ]
            # Heading locators are retained as section context for both core and
            # overlap fragments, even when a heading block is represented only by
            # section_path or the rendered section prefix.
            locators = list(dict.fromkeys(body_locators + heading_locators))
            pages = [
                (locator.page_start, locator.page_end)
                for locator in locators
                if locator.page_start is not None and locator.page_end is not None
            ]
            chunks.append(
                DocumentChunk(
                    chunk_id=f'{scope.corpus_id}:{document_id}:{sequence}',
                    document_id=document_id,
                    corpus_id=scope.corpus_id,
                    group_id=scope.group_id,
                    text=text,
                    page_start=min(page[0] for page in pages) if pages else None,
                    page_end=max(page[1] for page in pages) if pages else None,
                    section_path=_common_section_path(locators),
                    source_locators=tuple(locators),
                    overlap_characters=len(overlap_text),
                    sequence=sequence,
                    text_sha256=sha256_bytes(text.encode()),
                    parser_version=parser_version,
                    chunking_strategy_version=chunking_strategy_version,
                    enrichment_model_ids=tuple(
                        sorted(
                            {
                                model_id
                                for locator in locators
                                for model_id in locator.enrichment_model_ids
                            }
                        )
                    ),
                )
            )
            previous_group = (section, parts, overlap, budget)

    return chunks


def _diagnostic_chunk_structure_key(chunk: DocumentChunk) -> tuple[str, object]:
    part_paths = tuple(
        sorted(
            {
                locator.part_path
                for locator in chunk.source_locators
                if locator.part_path is not None
            }
        )
    )
    table_indexes = sorted(
        {
            locator.table_index
            for locator in chunk.source_locators
            if locator.kind == 'table_row' and locator.table_index is not None
        }
    )
    code_starts = sorted(
        {
            locator.block_start
            for locator in chunk.source_locators
            if locator.kind == 'code_block' and locator.block_start is not None
        }
    )
    if part_paths:
        if table_indexes:
            return ('part-table', (part_paths, tuple(table_indexes)))
        if code_starts:
            return ('part-code', (part_paths, tuple(code_starts)))
        return ('part-prose', part_paths)
    if table_indexes:
        return ('table', tuple(table_indexes))
    if code_starts:
        return ('code', tuple(code_starts))
    return ('prose', None)


def build_chunk_diagnostics(
    source_blocks: list[DocumentSourceBlock],
    chunks: list[DocumentChunk],
    *,
    min_characters: int,
    max_characters: int,
    overlap_characters: int,
) -> ChunkDiagnostics:
    """Report observed below-min causes and source heading material missing from chunks."""

    if min_characters < 0:
        raise ValueError('min_characters must be non-negative')
    if max_characters < 1:
        raise ValueError('max_characters must be positive')
    if overlap_characters < 0:
        raise ValueError('overlap_characters must be non-negative')

    chunks_by_document: dict[str, list[DocumentChunk]] = {}
    for chunk in chunks:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
    for document_chunks in chunks_by_document.values():
        document_chunks.sort(key=lambda item: (item.sequence, item.chunk_id))

    blocks_by_document: dict[str, list[DocumentSourceBlock]] = {}
    for block in sorted(source_blocks, key=lambda item: (item.document_id, item.sequence)):
        if block.block_type == 'boilerplate':
            continue
        blocks_by_document.setdefault(block.document_id, []).append(block)

    block_locator_spans: dict[tuple[str, int], list[tuple[int, int] | None]] = {}
    for chunk in chunks:
        for locator in chunk.source_locators:
            if locator.block_start is None:
                continue
            spans = block_locator_spans.setdefault((chunk.document_id, locator.block_start), [])
            if locator.char_start is None or locator.char_end is None:
                spans.append(None)
            else:
                spans.append((locator.char_start, locator.char_end))

    below_min_chunks: list[ChunkBelowMinDiagnostic] = []
    if min_characters > 0:
        for document_id in sorted(chunks_by_document):
            ordered_chunks = chunks_by_document[document_id]
            structure_keys = [_diagnostic_chunk_structure_key(chunk) for chunk in ordered_chunks]
            section_counts: dict[tuple[str, ...], int] = {}
            for chunk in ordered_chunks:
                section = chunk.section_path[:1]
                section_counts[section] = section_counts.get(section, 0) + 1
            for index, chunk in enumerate(ordered_chunks):
                length = len(chunk.text)
                if length >= min_characters:
                    continue
                section = chunk.section_path[:1]
                structure = structure_keys[index]
                neighbor_keys = [
                    structure_keys[neighbor_index]
                    for neighbor_index in (index - 1, index + 1)
                    if 0 <= neighbor_index < len(ordered_chunks)
                    and ordered_chunks[neighbor_index].section_path[:1] == section
                ]
                if neighbor_keys:
                    if structure in neighbor_keys:
                        reason: ChunkBelowMinReason = 'max_characters_budget'
                    else:
                        reason = 'structure_boundary'
                elif section_counts[section] > 1:
                    reason = 'section_boundary'
                elif len(ordered_chunks) == 1:
                    reason = 'source_shorter_than_min'
                else:
                    reason = 'section_boundary'
                below_min_chunks.append(
                    ChunkBelowMinDiagnostic(
                        document_id=document_id,
                        sequence=chunk.sequence,
                        length=length,
                        min_characters=min_characters,
                        overlap_characters=chunk.overlap_characters,
                        reason=reason,
                    )
                )

    dropped_header_only_blocks: list[DroppedHeaderOnlyDiagnostic] = []
    for document_id in sorted(blocks_by_document):
        document_blocks = blocks_by_document[document_id]
        document_chunks = chunks_by_document.get(document_id, [])
        chunk_section_parts = {
            (chunk.section_path[:1], locator.part_path)
            for chunk in document_chunks
            for locator in chunk.source_locators
        }
        for block in document_blocks:
            if block.block_type != 'heading' and block.locator.kind != 'heading':
                continue
            block_start = block.locator.block_start
            if block_start is None:
                continue
            block_end = (
                block.locator.block_end if block.locator.block_end is not None else block_start
            )
            spans = block_locator_spans.get((document_id, block_start), [])
            if any(span is None for span in spans):
                continue
            text_length = len(block.text)
            origin = block.locator.char_start if block.locator.char_start is not None else 0
            intervals: list[tuple[int, int]] = []
            for span in spans:
                if span is None:
                    continue
                relative_start = max(0, span[0] - origin)
                relative_end = min(text_length, span[1] - origin)
                if relative_start < relative_end:
                    intervals.append((relative_start, relative_end))
            intervals.sort()
            merged_intervals: list[tuple[int, int]] = []
            for interval_start, interval_end in intervals:
                if merged_intervals and interval_start <= merged_intervals[-1][1]:
                    merged_start, merged_end = merged_intervals[-1]
                    merged_intervals[-1] = (merged_start, max(merged_end, interval_end))
                else:
                    merged_intervals.append((interval_start, interval_end))
            gaps: list[tuple[int, int]] = []
            cursor = 0
            for interval_start, interval_end in merged_intervals:
                if cursor < interval_start:
                    gaps.append((cursor, interval_start))
                cursor = max(cursor, interval_end)
            if cursor < text_length:
                gaps.append((cursor, text_length))
            heading_section = (block.section_path or block.locator.section_path)[:1]
            drop_reason: DroppedHeaderOnlyReason = (
                'size_limit'
                if (heading_section, block.locator.part_path) in chunk_section_parts
                else 'no_adjacent_content'
            )
            for run_start, run_end in gaps:
                fragment = block.text[run_start:run_end]
                if not fragment.strip():
                    continue
                char_start = origin + run_start if block.locator.char_start is not None else None
                char_end = origin + run_end if block.locator.char_start is not None else None
                dropped_header_only_blocks.append(
                    DroppedHeaderOnlyDiagnostic(
                        document_id=document_id,
                        sequence=block.sequence,
                        block_start=block_start,
                        block_end=block_end,
                        kind=block.locator.kind,
                        char_start=char_start,
                        char_end=char_end,
                        page_start=block.locator.page_start,
                        page_end=block.locator.page_end,
                        length=len(fragment),
                        reason=drop_reason,
                    )
                )

    dropped_header_only_blocks.sort(
        key=lambda item: (
            item.document_id,
            item.sequence,
            item.char_start if item.char_start is not None else -1,
            item.char_end if item.char_end is not None else -1,
        )
    )

    return ChunkDiagnostics(
        min_characters=min_characters,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        effective_overlap_characters=effective_chunk_overlap(overlap_characters, max_characters),
        chunk_count=len(chunks),
        below_min_chunks=below_min_chunks,
        below_min_chunk_count=len(below_min_chunks),
        dropped_header_only_blocks=dropped_header_only_blocks,
        dropped_header_only_block_count=len(dropped_header_only_blocks),
    )


def chunk_pages(
    pages: list[PageContent],
    *,
    scope: CorpusScope,
    parser_version: str,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
    min_characters: int = 0,
    chunking_strategy_version: ChunkingStrategyVersion = CHUNKING_STRATEGY_VERSION,
) -> list[DocumentChunk]:
    """Chunk PDF page paragraphs on sentence boundaries with exact page locators."""

    return chunk_source_blocks(
        source_blocks_from_pages(pages),
        scope=scope,
        parser_version=parser_version,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
        min_characters=min_characters,
        chunking_strategy_version=chunking_strategy_version,
    )
