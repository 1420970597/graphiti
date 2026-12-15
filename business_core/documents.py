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
    parser_version: str = Field(min_length=1, max_length=100)
    page_count: int = Field(ge=0)
    status: Literal['registered', 'parsing', 'parsed', 'failed'] = 'registered'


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


class DocumentChunk(BaseModel):
    """Stable episode input with enough information to locate the source."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=200)
    corpus_id: str = Field(min_length=1, max_length=200)
    group_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_path: tuple[str, ...] = ()
    sequence: int = Field(ge=0)
    text_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    parser_version: str = Field(min_length=1, max_length=100)
    enrichment_model_ids: tuple[str, ...] = ()


class EvidenceRef(BaseModel):
    """A source reference that can be attached to graph facts and generated data."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['document_chunk', 'graph_node', 'graph_edge', 'episode', 'scenario_field']
    source_id: str = Field(min_length=1, max_length=300)
    document_id: str | None = Field(default=None, max_length=200)
    source_title: str | None = Field(default=None, max_length=500)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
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
    return re.sub(r'\s+', ' ', text.replace('\x00', '')).strip()


def chunk_pages(
    pages: list[PageContent],
    *,
    scope: CorpusScope,
    parser_version: str,
    max_characters: int = 4_000,
    overlap_characters: int = 400,
) -> list[DocumentChunk]:
    """Chunk ordered pages while retaining exact page bounds.

    Chunks never cross documents. A page can be split on whitespace when it exceeds
    the configured limit. Overlap is bounded to avoid producing duplicate-only chunks.
    """

    if max_characters < 256:
        raise ValueError('max_characters must be at least 256')
    if overlap_characters < 0 or overlap_characters >= max_characters:
        raise ValueError('overlap_characters must be non-negative and smaller than max_characters')
    if not pages:
        return []

    chunks: list[DocumentChunk] = []
    # Process each document independently so sorting cannot merge separate books.
    documents: dict[str, list[PageContent]] = {}
    for page in sorted(pages, key=lambda item: (item.document_id, item.page_number)):
        documents.setdefault(page.document_id, []).append(page)

    for document_id, document_pages in documents.items():
        pending: list[tuple[str, int]] = []
        pending_length = 0
        sequence = 0
        enrichment_models_by_page = {
            page.page_number: page.enrichment_model_id for page in document_pages
        }

        def emit_pending(
            source_document_id: str,
            parts: list[tuple[str, int]],
            chunk_sequence: int,
            model_ids_by_page: dict[int, str | None],
        ) -> int:
            text = '\n'.join(part for part, _ in parts)
            chunks.append(
                DocumentChunk(
                    chunk_id=f'{scope.corpus_id}:{source_document_id}:{chunk_sequence}',
                    document_id=source_document_id,
                    corpus_id=scope.corpus_id,
                    group_id=scope.group_id,
                    text=text,
                    page_start=parts[0][1],
                    page_end=parts[-1][1],
                    sequence=chunk_sequence,
                    text_sha256=sha256_bytes(text.encode()),
                    parser_version=parser_version,
                    enrichment_model_ids=tuple(
                        sorted(
                            {
                                model_id
                                for page_number, model_id in model_ids_by_page.items()
                                if model_id and parts[0][1] <= page_number <= parts[-1][1]
                            }
                        )
                    ),
                )
            )
            return chunk_sequence + 1

        def retain_overlap(parts: list[tuple[str, int]]) -> list[tuple[str, int]]:
            if not overlap_characters:
                return []

            tail: list[tuple[str, int]] = []
            remaining = overlap_characters
            for part, page_number in reversed(parts):
                selected = part[-remaining:]
                tail.append((selected, page_number))
                remaining -= len(selected)
                if remaining <= 0:
                    break
            return list(reversed(tail))

        for page in document_pages:
            text = _normalize_for_chunking('\n'.join((page.text, page.image_description)))
            if not text:
                continue
            position = 0
            while position < len(text):
                separator_length = 1 if pending else 0
                available_length = max_characters - pending_length - separator_length
                if available_length <= 0:
                    sequence = emit_pending(
                        document_id, pending, sequence, enrichment_models_by_page
                    )
                    pending = retain_overlap(pending)
                    pending_length = sum(len(part) for part, _ in pending) + max(
                        len(pending) - 1, 0
                    )
                    continue

                available = text[position : position + available_length]
                if position + available_length < len(text):
                    split_at = available.rfind(' ')
                    if split_at > 0:
                        available = available[:split_at]
                available = available.strip()
                if available:
                    pending.append((available, page.page_number))
                    pending_length += len(available) + separator_length
                    position += len(available)
                    while position < len(text) and text[position].isspace():
                        position += 1
                else:
                    position += max(available_length, 1)

                if pending_length >= max_characters and position < len(text):
                    sequence = emit_pending(
                        document_id, pending, sequence, enrichment_models_by_page
                    )
                    pending = retain_overlap(pending)
                    pending_length = sum(len(part) for part, _ in pending) + max(
                        len(pending) - 1, 0
                    )

        if pending:
            emit_pending(document_id, pending, sequence, enrichment_models_by_page)

    return chunks
