"""Pure helpers for validating stored document source integrity and snapshots.

These helpers intentionally perform no I/O.  They are shared by document read,
chunk-profile adoption, ingestion queueing/claiming, and worker validation.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, TypeGuard

from business_core.documents import DocumentChunk, DocumentSourceBlock, PageContent, sha256_bytes

SOURCE_SNAPSHOT_VERSION = 'document-source-snapshot-v1'
MISSING_SOURCE_SNAPSHOT = object()

DOCUMENT_IDENTITY_ERROR = 'stored document identity does not match the requested document'
SOURCE_BLOCK_IDENTITY_ERROR = 'stored document source blocks do not match the requested document'
PAGE_IDENTITY_ERROR = 'stored document pages do not match the requested document'
DOCUMENT_INTEGRITY_ERROR = 'stored document failed source integrity validation'
CHUNK_INTEGRITY_ERROR = 'stored document chunks failed source integrity validation'
SNAPSHOT_MISMATCH_ERROR = (
    'document source snapshot changed after this job was queued; create a new ingestion job'
)
SNAPSHOT_FORMAT_ERROR = 'document ingestion source snapshot is invalid; create a new ingestion job'


class DocumentIntegrityError(ValueError):
    """Stored document content failed source integrity validation."""


class DocumentSourceSnapshotMismatchError(DocumentIntegrityError):
    """The queued ingestion job no longer matches the stored document source."""


class DocumentSourceSnapshotFormatError(DocumentIntegrityError):
    """An explicitly supplied source snapshot is empty or malformed."""


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in '0123456789abcdef' for character in value)
    )


def validate_source_snapshot_value(value: object) -> str:
    if not isinstance(value, str) or not _is_sha256_hex(value):
        raise DocumentSourceSnapshotFormatError(SNAPSHOT_FORMAT_ERROR)
    return value


def resolve_expected_source_snapshot(value: object) -> str | None:
    if value is MISSING_SOURCE_SNAPSHOT:
        return None
    return validate_source_snapshot_value(value)


def _utf8_sha256(text: object, *, message: str = DOCUMENT_INTEGRITY_ERROR) -> str:
    if not isinstance(text, str):
        raise DocumentIntegrityError(message)
    try:
        return sha256_bytes(text.encode('utf-8'))
    except UnicodeEncodeError as error:
        raise DocumentIntegrityError(message) from error


def verify_document_chunk(document: Any, chunk: DocumentChunk) -> None:
    """Verify one chunk's document/scope identity, non-empty body, and UTF-8 digest."""
    if (
        chunk.document_id != document.document_id
        or chunk.corpus_id != document.corpus_id
        or chunk.group_id != document.group_id
    ):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    text = getattr(chunk, 'text', None)
    if not isinstance(text, str) or not text.strip():
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if _utf8_sha256(text, message=CHUNK_INTEGRITY_ERROR) != chunk.text_sha256:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def validate_document_pages(document: Any, *, requested_document_id: str | None = None) -> set[int]:
    """Ensure every stored page belongs to the document and return page numbers once."""
    document_id = (
        requested_document_id if requested_document_id is not None else document.document_id
    )
    if document.document_id != document_id:
        raise DocumentIntegrityError(DOCUMENT_IDENTITY_ERROR)
    page_numbers: set[int] = set()
    for page in getattr(document, 'pages', ()) or ():
        if page.document_id != document_id:
            raise DocumentIntegrityError(PAGE_IDENTITY_ERROR)
        page_number = getattr(page, 'page_number', None)
        if not _is_int(page_number) or page_number in page_numbers:
            raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR)
        page_numbers.add(page_number)
    return page_numbers


def _validate_page_range(
    document: Any,
    page_start: int,
    page_end: int,
    page_numbers: set[int],
) -> None:
    if not _is_int(page_start) or not _is_int(page_end):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if page_start < 1 or page_end < page_start:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    page_count = getattr(document, 'page_count', 0)
    if page_numbers:
        if page_end - page_start + 1 > len(page_numbers):
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        if any(page_number not in page_numbers for page_number in range(page_start, page_end + 1)):
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        if isinstance(page_count, int) and page_count > 0 and page_end > page_count:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        return
    if not isinstance(page_count, int) or page_count < 1 or page_end > page_count:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _is_heading_source_block(block: DocumentSourceBlock) -> bool:
    """Resolve heading provenance from the source block, never a chunk locator claim."""

    return block.block_type == 'heading' or block.locator.kind == 'heading'


def _effective_section_path(block: DocumentSourceBlock) -> tuple[str, ...]:
    return block.section_path or block.locator.section_path


def _validate_heading_recovered(
    block: DocumentSourceBlock,
    recovered: str,
    chunk_text: str,
    chunk_section_path: tuple[str, ...],
) -> None:
    """Keep heading context only when its text or section chain is recoverable.

    Heading locators may be retained as section context without appearing in the
    rendered chunk text.  That exemption is limited to a heading text (or a
    truncated prefix of it) whose section path shares the chunk's rendered
    section chain; an arbitrary unrelated heading claim is rejected.
    """

    if recovered in chunk_text:
        return
    if not block.text.startswith(recovered):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    block_section = _effective_section_path(block)
    if (
        block_section
        and chunk_section_path
        and len(chunk_section_path) <= len(block_section)
        and block_section[: len(chunk_section_path)] == chunk_section_path
    ):
        return
    raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _validate_block_locator_fragment(
    block: DocumentSourceBlock,
    locator: Any,
    chunk_text: str,
    chunk_section_path: tuple[str, ...],
) -> None:
    char_start = locator.char_start
    char_end = locator.char_end
    if char_start is None or char_end is None:
        return
    if not _is_int(char_start) or not _is_int(char_end):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if char_start < 0 or char_end < char_start:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    block_char_start = block.locator.char_start
    origin = block_char_start if _is_int(block_char_start) else 0
    if char_start < origin:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    is_heading = _is_heading_source_block(block)
    text_end = origin + len(block.text)
    if is_heading and _is_int(block.locator.char_end):
        block_end = max(text_end, block.locator.char_end)
    else:
        block_end = text_end
    if char_end > block_end:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    relative_start = char_start - origin
    relative_end = char_end - origin
    if relative_start < 0 or relative_end <= relative_start:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    recovered = block.text[relative_start:relative_end]
    if not recovered.strip():
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if is_heading:
        _validate_heading_recovered(block, recovered, chunk_text, chunk_section_path)
    elif recovered not in chunk_text:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _validate_block_level_claim(
    block: DocumentSourceBlock,
    chunk_text: str,
    chunk_section_path: tuple[str, ...],
) -> None:
    """Verify a locator that names a block without character offsets.

    A block-level claim covers the whole block, so its text must be recoverable
    from the chunk.  Heading blocks keep the section-context exemption.
    """

    if _is_heading_source_block(block):
        _validate_heading_recovered(block, block.text, chunk_text, chunk_section_path)
    elif block.text not in chunk_text:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _validate_locator_block_correspondence(
    locator: Any,
    block: DocumentSourceBlock,
) -> None:
    """Require a chunk locator to agree with the block it resolves to."""

    if locator.kind != block.locator.kind:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if (
        locator.table_index != block.locator.table_index
        or locator.row_index != block.locator.row_index
    ):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if locator.section_path != _effective_section_path(block):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _resolve_block_locator_range(
    locator: Any,
    source_blocks_by_sequence: dict[int, DocumentSourceBlock],
) -> tuple[DocumentSourceBlock, ...]:
    block_start = locator.block_start
    block_end = locator.block_end
    if block_start is None and block_end is None:
        return ()
    if not _is_int(block_start) or not _is_int(block_end) or block_start > block_end:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if block_end - block_start + 1 > len(source_blocks_by_sequence):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if any(
        sequence not in source_blocks_by_sequence for sequence in range(block_start, block_end + 1)
    ):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    return tuple(
        source_blocks_by_sequence[sequence] for sequence in range(block_start, block_end + 1)
    )


def _validate_locator_page_correspondence(
    locator: Any,
    blocks: tuple[DocumentSourceBlock, ...],
) -> None:
    if locator.page_start is None or locator.page_end is None or not blocks:
        return
    block_pages: list[tuple[int, int]] = []
    for block in blocks:
        block_page_start = block.locator.page_start
        block_page_end = block.locator.page_end
        if _is_int(block_page_start) and _is_int(block_page_end):
            block_pages.append((block_page_start, block_page_end))
    if not block_pages:
        return
    expected_page_start = min(page_start for page_start, _ in block_pages)
    expected_page_end = max(page_end for _, page_end in block_pages)
    if locator.page_start != expected_page_start or locator.page_end != expected_page_end:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _page_text_candidates(page: PageContent) -> list[str]:
    candidates = [page.text]
    if page.text_blocks:
        candidates.append('\n'.join(page.text_blocks))
    if page.layout_items:
        candidates.append('\n'.join(item.text for item in page.layout_items))
    return candidates


def _validate_page_locator_fragment(
    locator: Any,
    pages: list[PageContent],
    chunk_text: str,
) -> None:
    """Require a page-only character locator to recover real page text.

    Page locators have no block to anchor their offsets, so the recovered
    fragment must come from the referenced page text (or its structured text
    blocks) and appear in the chunk.  Locators without character offsets stay
    accepted for legacy page-only sources.
    """

    char_start = locator.char_start
    char_end = locator.char_end
    if char_start is None or char_end is None:
        return
    if not _is_int(char_start) or not _is_int(char_end):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if char_start < 0 or char_end < char_start:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    ordered_pages = sorted(pages, key=lambda page: page.page_number)
    candidates = ['\n'.join(page.text for page in ordered_pages)]
    for page in ordered_pages:
        candidates.extend(_page_text_candidates(page))
    for candidate in candidates:
        if char_end > len(candidate):
            continue
        recovered = candidate[char_start:char_end]
        if recovered.strip() and recovered in chunk_text:
            return
    raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _validate_chunk_source_attribution(
    document: Any,
    chunk: DocumentChunk,
    source_blocks_by_sequence: dict[int, DocumentSourceBlock],
    page_numbers: set[int],
    pages_by_number: dict[int, PageContent],
) -> None:
    if (chunk.page_start is None) != (chunk.page_end is None):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    if chunk.page_start is not None and chunk.page_end is not None:
        _validate_page_range(document, chunk.page_start, chunk.page_end, page_numbers)
    if chunk.page_start is None and not chunk.source_locators:
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    chunk_section_path = getattr(chunk, 'section_path', ())
    if not isinstance(chunk_section_path, tuple) or not all(
        isinstance(part, str) and part for part in chunk_section_path
    ):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    for locator in chunk.source_locators:
        blocks = _resolve_block_locator_range(locator, source_blocks_by_sequence)
        block = blocks[0] if blocks else None
        locator_part = (
            getattr(locator, 'part_path', None),
            getattr(locator, 'part_role', None),
        )
        if locator_part != (None, None) and not blocks:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        for resolved_block in blocks:
            block_part = (
                getattr(resolved_block.locator, 'part_path', None),
                getattr(resolved_block.locator, 'part_role', None),
            )
            if block_part != locator_part:
                raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
            _validate_locator_block_correspondence(locator, resolved_block)
        if (locator.char_start is None) != (locator.char_end is None):
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        if locator.char_start is not None and locator.char_end is not None:
            if block is not None:
                # Character offsets stay in the documented single-block coordinate
                # space of block_start even when the locator names a block range.
                _validate_block_locator_fragment(block, locator, chunk.text, chunk_section_path)
            else:
                _validate_page_locator_fragment(
                    locator,
                    [
                        page
                        for page_number, page in pages_by_number.items()
                        if locator.page_start <= page_number <= locator.page_end
                    ]
                    if locator.page_start is not None and locator.page_end is not None
                    else [],
                    chunk.text,
                )
        elif blocks:
            for resolved_block in blocks:
                _validate_block_level_claim(resolved_block, chunk.text, chunk_section_path)
        if locator.page_start is not None and locator.page_end is not None:
            _validate_page_range(document, locator.page_start, locator.page_end, page_numbers)
            _validate_locator_page_correspondence(locator, blocks)
        elif locator.page_start is not None or locator.page_end is not None:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        if locator.block_start is None and locator.page_start is None:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)


def _update_snapshot_hash(hasher: Any, value: object) -> None:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR) from error
    hasher.update(len(encoded).to_bytes(8, 'big'))
    hasher.update(encoded)


def _page_snapshot_payload(page: PageContent) -> dict[str, object]:
    payload = page.model_dump(mode='json', exclude={'text', 'image_description'})
    payload['text_sha256'] = _utf8_sha256(page.text)
    payload['image_description_sha256'] = _utf8_sha256(page.image_description)
    return payload


def _block_snapshot_payload(block: DocumentSourceBlock) -> dict[str, object]:
    payload = block.model_dump(mode='json', exclude={'text'})
    payload['text_sha256'] = _utf8_sha256(block.text)
    return payload


def _snapshot_hasher(document: Any) -> Any:
    hasher = hashlib.sha256()
    _update_snapshot_hash(
        hasher,
        {
            'snapshot_version': SOURCE_SNAPSHOT_VERSION,
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'group_id': document.group_id,
            'file_sha256': document.file_sha256,
            'parser_version': document.parser_version,
            'chunking_strategy_version': document.chunking_strategy_version,
            'chunk_min_characters': document.chunk_min_characters,
            'chunk_max_characters': document.chunk_max_characters,
            'chunk_overlap_characters': document.chunk_overlap_characters,
            'page_count': document.page_count,
        },
    )
    return hasher


def validate_document_source(
    document: Any,
    *,
    requested_document_id: str | None = None,
    expected_source_snapshot_sha256: object = MISSING_SOURCE_SNAPSHOT,
    compute_snapshot: bool = True,
) -> str | None:
    """Validate a stored document once and optionally compute its stable source snapshot.

    The snapshot hashes metadata, pages, ordered source blocks, and ordered chunk
    models with body text replaced by its verified UTF-8 SHA-256.  It never
    returns or stores document body text, paths, credentials, status, or leases.
    """
    expected = resolve_expected_source_snapshot(expected_source_snapshot_sha256)
    document_id = (
        requested_document_id
        if requested_document_id is not None
        else getattr(document, 'document_id', None)
    )
    if not isinstance(document_id, str) or document.document_id != document_id:
        raise DocumentIntegrityError(DOCUMENT_IDENTITY_ERROR)
    page_numbers = validate_document_pages(document, requested_document_id=document_id)
    pages: list[PageContent] = list(getattr(document, 'pages', ()) or ())
    pages_by_number: dict[int, PageContent] = {page.page_number: page for page in pages}

    should_hash = compute_snapshot or expected is not None
    hasher = _snapshot_hasher(document) if should_hash else None
    if hasher is not None:
        for page in pages:
            _update_snapshot_hash(hasher, _page_snapshot_payload(page))

    source_blocks_by_sequence: dict[int, DocumentSourceBlock] = {}
    seen_block_ids: set[str] = set()
    for block in getattr(document, 'source_blocks', ()) or ():
        if block.document_id != document_id:
            raise DocumentIntegrityError(SOURCE_BLOCK_IDENTITY_ERROR)
        block_id = getattr(block, 'block_id', None)
        if not isinstance(block_id, str) or not block_id or block_id in seen_block_ids:
            raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR)
        seen_block_ids.add(block_id)
        sequence = getattr(block, 'sequence', None)
        if not _is_int(sequence) or sequence < 0 or sequence in source_blocks_by_sequence:
            raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR)
        if block.locator.block_start != sequence or block.locator.block_end != sequence:
            raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR)
        source_blocks_by_sequence[sequence] = block
        if hasher is not None:
            _update_snapshot_hash(hasher, _block_snapshot_payload(block))
    if source_blocks_by_sequence and set(source_blocks_by_sequence) != set(
        range(len(source_blocks_by_sequence))
    ):
        raise DocumentIntegrityError(DOCUMENT_INTEGRITY_ERROR)

    chunks = list(getattr(document, 'chunks', ()) or ())
    if not chunks and any(
        block.block_type not in {'boilerplate', 'heading'}
        for block in source_blocks_by_sequence.values()
    ):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
    seen_chunk_ids: set[str] = set()
    seen_chunk_sequences: set[int] = set()
    for chunk in chunks:
        chunk_id = getattr(chunk, 'chunk_id', None)
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen_chunk_ids:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        seen_chunk_ids.add(chunk_id)
        sequence = getattr(chunk, 'sequence', None)
        if not _is_int(sequence) or sequence < 0 or sequence in seen_chunk_sequences:
            raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)
        seen_chunk_sequences.add(sequence)
        verify_document_chunk(document, chunk)
        if hasher is not None:
            _update_snapshot_hash(hasher, chunk.model_dump(mode='json', exclude={'text'}))
    if seen_chunk_sequences and seen_chunk_sequences != set(range(len(seen_chunk_sequences))):
        raise DocumentIntegrityError(CHUNK_INTEGRITY_ERROR)

    snapshot = hasher.hexdigest() if hasher is not None else None
    if expected is not None and snapshot != expected:
        raise DocumentSourceSnapshotMismatchError(SNAPSHOT_MISMATCH_ERROR)

    for chunk in chunks:
        _validate_chunk_source_attribution(
            document,
            chunk,
            source_blocks_by_sequence,
            page_numbers,
            pages_by_number,
        )

    return snapshot
