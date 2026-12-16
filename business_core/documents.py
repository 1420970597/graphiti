"""Immutable document and provenance contracts used by the application layer.

The module deliberately does not depend on a particular PDF/OCR vendor. Parsers can
convert their page-level output into :class:`PageContent`, after which chunking and
Graphiti ingestion share the same stable identifiers and source references.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def sha256_bytes(content: bytes) -> str:
    """Return the content hash used for duplicate detection and idempotency."""

    return hashlib.sha256(content).hexdigest()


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
    language: str = Field(default='und', max_length=32)
    source_format: Literal['pdf', 'doc', 'docx', 'txt', 'md'] = 'pdf'
    content_type: str = Field(default='application/pdf', max_length=200)
    text_encoding: str | None = Field(default=None, max_length=40)
    parser_version: str = Field(min_length=1, max_length=100)
    page_count: int = Field(ge=0)
    chunk_max_characters: int = Field(default=4_000, ge=256, le=32_000)
    chunk_overlap_characters: int = Field(default=400, ge=0, le=16_000)
    status: Literal['registered', 'parsing', 'parsed', 'failed'] = 'registered'

    @model_validator(mode='after')
    def validate_chunking_limits(self) -> DocumentManifest:
        if self.chunk_overlap_characters >= self.chunk_max_characters:
            raise ValueError('chunk overlap must be smaller than maximum chunk length')
        return self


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
    layout_regions: tuple[str, ...] = ()
    text_blocks: tuple[str, ...] = ()

    @field_validator('text', 'image_description')
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return value.replace('\x00', '').strip()


class DocumentIntegrityReport(BaseModel):
    """Page-level diagnostics that separate structural gaps from visual work."""

    model_config = ConfigDict(frozen=True)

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
        if normalized_text:
            page_texts.setdefault(normalized_text, []).append(page.page_number)
        else:
            empty_text_pages.append(page.page_number)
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
    """Stable location within a source document, including non-paginated formats."""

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

    @model_validator(mode='after')
    def validate_bounds(self) -> SourceLocator:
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
        'paragraph', 'heading', 'list_item', 'table_row', 'code_block', 'text_block'
    ]
    text: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    section_path: tuple[str, ...] = ()
    locator: SourceLocator

    @field_validator('text')
    @classmethod
    def normalize_block_text(cls, value: str) -> str:
        return value.replace('\x00', '').strip()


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
    sequence: int = Field(ge=0)
    text_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    parser_version: str = Field(min_length=1, max_length=100)
    enrichment_model_ids: tuple[str, ...] = ()

    @model_validator(mode='after')
    def validate_source_location(self) -> DocumentChunk:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError('page_start and page_end must be provided together')
        if self.page_start is None and not self.source_locators:
            raise ValueError('a document chunk must have a source locator')
        return self


class EvidenceRef(BaseModel):
    """A source reference that can be attached to graph facts and generated data."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['document_chunk', 'graph_node', 'graph_edge', 'episode', 'scenario_field']
    source_id: str = Field(min_length=1, max_length=300)
    document_id: str | None = Field(default=None, max_length=200)
    source_title: str | None = Field(default=None, max_length=500)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    source_locators: tuple[SourceLocator, ...] = ()
    field_path: str | None = Field(default=None, max_length=500)
    excerpt: str = Field(default='', max_length=10_000)
    file_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    chunk_id: str | None = Field(default=None, max_length=300)
    chunk_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    parser_version: str | None = Field(default=None, max_length=100)
    enrichment_model_ids: tuple[str, ...] = ()
    episode_source_ids: tuple[str, ...] = ()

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
        return self


def _normalize_for_chunking(text: str) -> str:
    return re.sub(r'[ \t\r\n]+', ' ', text.replace('\x00', '')).strip()


def _section_prefix(section_path: tuple[str, ...]) -> str:
    return ' / '.join(section_path)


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


def source_blocks_from_pages(pages: list[PageContent]) -> list[DocumentSourceBlock]:
    """Turn PDF pages into ordered paragraph blocks without flattening page structure."""

    blocks: list[DocumentSourceBlock] = []
    sequence_by_document: dict[str, int] = {}
    for page in sorted(pages, key=lambda item: (item.document_id, item.page_number)):
        sequence = sequence_by_document.get(page.document_id, 0)
        regions = (
            page.text_blocks
            or page.layout_regions
            or tuple(value.strip() for value in re.split(r'\n\s*\n', page.text) if value.strip())
        )
        for region in regions:
            text = _normalize_for_chunking(region)
            if not text:
                continue
            blocks.append(
                DocumentSourceBlock(
                    block_id=f'{page.document_id}:pdf:{page.page_number}:{sequence}',
                    document_id=page.document_id,
                    block_type='paragraph',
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
        sequence_by_document[page.document_id] = sequence
    return blocks


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r'[。！？；;，、：]+|[!?]+(?=\s|$)|\.(?=\s|$)', text):
        end = match.end()
        while end < len(text) and text[end].isspace():
            end += 1
        if end > start and text[start:end].strip():
            spans.append((start, end))
            start = end
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def _split_source_block(
    block: DocumentSourceBlock, max_characters: int
) -> list[tuple[str, SourceLocator]]:
    text = block.text
    result: list[tuple[str, SourceLocator]] = []
    for sentence_start, sentence_end in _sentence_spans(text):
        cursor = sentence_start
        while cursor < sentence_end:
            stop = min(cursor + max_characters, sentence_end)
            if stop < sentence_end:
                boundary = max(
                    text.rfind(' ', cursor, stop),
                    text.rfind('\t', cursor, stop),
                    text.rfind('\n', cursor, stop),
                    text.rfind('\u3000', cursor, stop),
                )
                if boundary > cursor + int(max_characters * 0.6):
                    stop = boundary
            raw_part = text[cursor:stop]
            leading = len(raw_part) - len(raw_part.lstrip())
            trailing = len(raw_part.rstrip())
            part_start = cursor + leading
            part_end = cursor + trailing
            part = _normalize_for_chunking(raw_part)
            if part:
                source_char_start = block.locator.char_start
                source_start = (
                    source_char_start + part_start if source_char_start is not None else part_start
                )
                source_end = (
                    source_char_start + part_end if source_char_start is not None else part_end
                )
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
            cursor = stop
            while cursor < sentence_end and text[cursor].isspace():
                cursor += 1
    return result


def chunk_source_blocks(
    blocks: list[DocumentSourceBlock],
    *,
    scope: CorpusScope,
    parser_version: str,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
) -> list[DocumentChunk]:
    """Pack ordered source blocks by section and sentence while preserving locators."""

    if max_characters < 256:
        raise ValueError('max_characters must be at least 256')
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError('overlap_characters must be non-negative and smaller than max_characters')
    if not blocks:
        return []

    chunks: list[DocumentChunk] = []
    documents: dict[str, list[DocumentSourceBlock]] = {}
    for block in sorted(blocks, key=lambda item: (item.document_id, item.sequence)):
        documents.setdefault(block.document_id, []).append(block)

    for document_id, document_blocks in documents.items():
        pending: list[tuple[str, SourceLocator]] = []
        sequence = 0

        def render(parts: list[tuple[str, SourceLocator]]) -> str:
            section_path = _common_section_path([locator for _, locator in parts])
            prefix = _section_prefix(section_path)
            if len(prefix) + 1 >= max_characters:
                prefix = ''
            body_parts = [text for text, _ in parts]
            if prefix and body_parts and body_parts[0] == section_path[-1]:
                body_parts = body_parts[1:]
            body = '\n'.join(body_parts)
            return f'{prefix}\n{body}' if prefix else body

        def emit(
            current_document_id: str = document_id,
            pending_parts: list[tuple[str, SourceLocator]] = pending,
        ) -> None:
            nonlocal sequence
            if not pending_parts:
                return
            locators = list(dict.fromkeys(locator for _, locator in pending_parts))
            pages = [
                (locator.page_start, locator.page_end)
                for locator in locators
                if locator.page_start is not None and locator.page_end is not None
            ]
            text = render(pending_parts)
            chunks.append(
                DocumentChunk(
                    chunk_id=f'{scope.corpus_id}:{current_document_id}:{sequence}',
                    document_id=current_document_id,
                    corpus_id=scope.corpus_id,
                    group_id=scope.group_id,
                    text=text,
                    page_start=min(page[0] for page in pages) if pages else None,
                    page_end=max(page[1] for page in pages) if pages else None,
                    section_path=_common_section_path(locators),
                    source_locators=tuple(locators),
                    sequence=sequence,
                    text_sha256=sha256_bytes(text.encode()),
                    parser_version=parser_version,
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
            sequence += 1

        def retain_overlap(
            pending_parts: list[tuple[str, SourceLocator]] = pending,
            overlap_limit: int = overlap_characters,
        ) -> list[tuple[str, SourceLocator]]:
            if overlap_limit == 0 or not pending_parts:
                return []
            section = pending_parts[-1][1].section_path
            retained: list[tuple[str, SourceLocator]] = []
            size = 0
            for part in reversed(pending_parts):
                if part[1].section_path != section or size + len(part[0]) > overlap_limit:
                    break
                retained.append(part)
                size += len(part[0])
            return list(reversed(retained))

        for block in document_blocks:
            section_path = block.section_path or block.locator.section_path
            prefix = _section_prefix(section_path)
            body_limit = (
                max_characters
                if len(prefix) + 1 >= max_characters
                else max_characters - len(prefix) - 1
            )
            fragments = _split_source_block(block, body_limit)
            for fragment, locator in fragments:
                current_section = pending[-1][1].section_path if pending else locator.section_path
                if pending and locator.section_path != current_section:
                    emit()
                    pending.clear()
                prospective = pending + [(fragment, locator)]
                if pending and len(render(prospective)) > max_characters:
                    previous_section = locator.section_path
                    emit()
                    pending[:] = retain_overlap()
                    if pending and pending[-1][1].section_path != previous_section:
                        pending.clear()
                    if pending and len(render(pending + [(fragment, locator)])) > max_characters:
                        pending.clear()
                pending.append((fragment, locator))
        emit()

    return chunks


def chunk_pages(
    pages: list[PageContent],
    *,
    scope: CorpusScope,
    parser_version: str,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
) -> list[DocumentChunk]:
    """Chunk PDF page paragraphs on sentence boundaries with exact page locators."""

    return chunk_source_blocks(
        source_blocks_from_pages(pages),
        scope=scope,
        parser_version=parser_version,
        max_characters=max_characters,
        overlap_characters=overlap_characters,
    )
