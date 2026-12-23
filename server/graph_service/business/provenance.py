from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import LEGACY_CHUNKING_STRATEGY_VERSION, EvidenceRef

EVIDENCE_DECLARATION_FIELDS = ('author', 'source_url', 'authorization_note', 'usage_note')


def _document_declarations(document: Any) -> dict[str, str]:
    declarations: dict[str, str] = {}
    for field in EVIDENCE_DECLARATION_FIELDS:
        value = getattr(document, field, '')
        declarations[field] = value if isinstance(value, str) else ''
    return declarations


def _matching_declaration_metadata(
    metadata: Mapping[str, Any], document: Any
) -> dict[str, str] | None:
    """Return document declarations only when episode metadata declarations agree.

    Episodes recorded before declarations were copied into episode metadata have no
    declaration keys at all and keep the historical compatibility contract. Once any
    declaration key is recorded, every recorded value must be an exact string match
    with the registered document and omitted fields are accepted only when the
    registered declaration is also empty. Validation never mutates episode metadata.
    """
    declarations = _document_declarations(document)
    if not any(field in metadata for field in EVIDENCE_DECLARATION_FIELDS):
        return declarations
    for field in EVIDENCE_DECLARATION_FIELDS:
        if field not in metadata:
            if declarations[field] != '':
                return None
            continue
        value = metadata[field]
        if not isinstance(value, str) or value != declarations[field]:
            return None
    return declarations


def _matches_document_declarations(reference: EvidenceRef, document: Any) -> bool:
    """Compare persisted source declarations with the registered document.

    References persisted before declarations were recorded carry empty defaults.
    They are accepted only when the document also has no declarations. Validation
    never backfills or otherwise mutates the stored reference metadata.
    """
    return all(
        (getattr(reference, field, '') or '') == (getattr(document, field, '') or '')
        for field in EVIDENCE_DECLARATION_FIELDS
    )


def _registered_document_matches(
    document: Any,
    *,
    document_id: str,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
) -> bool:
    """Whether a loaded document is the registered, completed document for a scope."""
    return (
        document is not None
        and document.document_id == document_id
        and document.group_id == graph_scope
        and document.ingest_status == 'completed'
        and (allowed_corpus_ids is None or document.corpus_id in allowed_corpus_ids)
    )


def _registered_chunk(document: Any, *, chunk_id: str, graph_scope: str) -> Any | None:
    """Return the uniquely matched, integrity-checked chunk from a loaded document."""
    matches = [item for item in document.chunks if item.chunk_id == chunk_id]
    if len(matches) != 1:
        return None
    chunk = matches[0]
    text = getattr(chunk, 'text', None)
    if (
        not isinstance(text, str)
        or not text.strip()
        or chunk.document_id != document.document_id
        or chunk.corpus_id != document.corpus_id
        or chunk.group_id != graph_scope
    ):
        return None
    try:
        text_digest = sha256(text.encode('utf-8')).hexdigest()
    except UnicodeEncodeError:
        return None
    if text_digest != getattr(chunk, 'text_sha256', None):
        return None
    return chunk


def _verified_document_chunk(
    document_store: Any,
    *,
    document_id: str,
    chunk_id: str,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
) -> tuple[Any, Any] | None:
    """Return the uniquely matched, integrity-checked chunk for a scoped document."""
    document = document_store.get(document_id)
    if not _registered_document_matches(
        document,
        document_id=document_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    ):
        return None
    chunk = _registered_chunk(document, chunk_id=chunk_id, graph_scope=graph_scope)
    if chunk is None:
        return None
    return document, chunk


def verified_episode_reference(
    episode: Any,
    *,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
) -> EvidenceRef | None:
    """Resolve an episode only when it exactly matches its completed source chunk."""
    metadata = getattr(episode, 'episode_metadata', None)
    if not isinstance(metadata, Mapping):
        return None
    document_id = metadata.get('document_id')
    chunk_id = metadata.get('chunk_id')
    if not isinstance(document_id, str) or not isinstance(chunk_id, str):
        return None

    verified = _verified_document_chunk(
        document_store,
        document_id=document_id,
        chunk_id=chunk_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if verified is None:
        return None
    document, chunk = verified
    declarations = _matching_declaration_metadata(metadata, document)
    if declarations is None:
        return None

    expected_episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    enrichment_model_ids = metadata.get('enrichment_model_ids')
    expected_locators = [locator.model_dump(mode='json') for locator in chunk.source_locators]
    stored_locators = metadata.get('source_locators')
    if (
        episode.uuid != expected_episode_id
        or episode.group_id != graph_scope
        or episode.content != chunk.text
        or chunk.document_id != document.document_id
        or chunk.corpus_id != document.corpus_id
        or chunk.group_id != document.group_id
        or metadata.get('file_sha256') != document.file_sha256
        or metadata.get('page_start') != chunk.page_start
        or metadata.get('page_end') != chunk.page_end
        or metadata.get('parser_version') != chunk.parser_version
        or metadata.get('chunking_strategy_version', LEGACY_CHUNKING_STRATEGY_VERSION)
        != getattr(chunk, 'chunking_strategy_version', LEGACY_CHUNKING_STRATEGY_VERSION)
        or (stored_locators is not None and stored_locators != expected_locators)
        or (document.source_format != 'pdf' and stored_locators != expected_locators)
        or not isinstance(enrichment_model_ids, list | tuple)
        or tuple(enrichment_model_ids) != chunk.enrichment_model_ids
        or metadata.get('business_ingestion_status') != 'completed'
    ):
        return None

    return EvidenceRef(
        kind='episode',
        source_id=episode.uuid,
        document_id=document.document_id,
        source_title=document.title or document.file_name,
        author=declarations['author'],
        source_url=declarations['source_url'],
        authorization_note=declarations['authorization_note'],
        usage_note=declarations['usage_note'],
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        source_locators=chunk.source_locators,
        excerpt=chunk.text[:10_000],
        file_sha256=document.file_sha256,
        chunk_id=chunk.chunk_id,
        chunk_sha256=chunk.text_sha256,
        parser_version=chunk.parser_version,
        chunking_strategy_version=getattr(
            chunk, 'chunking_strategy_version', LEGACY_CHUNKING_STRATEGY_VERSION
        ),
        enrichment_model_ids=chunk.enrichment_model_ids,
    )


def verified_stored_episode_reference(
    reference: EvidenceRef,
    *,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
    strict_locators: bool = False,
) -> bool:
    """Validate a persisted episode reference against its current registered chunk.

    ``strict_locators`` opts writer-side checks into exact comparison with the
    current chunk page coordinates and source locators. The default preserves the
    legacy read contract for stored references, which accepts empty PDF locator
    lists and does not compare page coordinates for non-PDF references.
    """
    if (
        reference.kind not in {'episode', 'document_chunk'}
        or reference.document_id is None
        or reference.chunk_id is None
    ):
        return False
    document = document_store.get(reference.document_id)
    return verified_stored_episode_reference_for_document(
        reference,
        document,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
        strict_locators=strict_locators,
    )


def verified_stored_episode_reference_for_document(
    reference: EvidenceRef,
    document: Any,
    *,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
    strict_locators: bool = False,
) -> bool:
    """Validate a persisted episode reference against an already loaded document snapshot."""
    if (
        reference.kind not in {'episode', 'document_chunk'}
        or reference.document_id is None
        or reference.chunk_id is None
        or not _registered_document_matches(
            document,
            document_id=reference.document_id,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
    ):
        return False
    chunk = _registered_chunk(document, chunk_id=reference.chunk_id, graph_scope=graph_scope)
    if chunk is None:
        return False

    expected_episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    expected_source_id = expected_episode_id if reference.kind == 'episode' else chunk.chunk_id
    if strict_locators and (
        reference.page_start != chunk.page_start
        or reference.page_end != chunk.page_end
        or reference.source_locators != chunk.source_locators
    ):
        return False
    if document.source_format == 'pdf':
        if (
            reference.page_start is None
            or reference.page_end is None
            or reference.page_end > document.page_count
        ):
            return False
        if not strict_locators and (
            reference.page_start != chunk.page_start
            or reference.page_end != chunk.page_end
            or (reference.source_locators and reference.source_locators != chunk.source_locators)
        ):
            return False
    elif not strict_locators and (
        reference.page_start is not None
        or reference.page_end is not None
        or reference.source_locators != chunk.source_locators
    ):
        return False
    return (
        reference.source_id == expected_source_id
        and reference.document_id == document.document_id
        and reference.source_title == (document.title or document.file_name)
        and reference.excerpt == chunk.text[:10_000]
        and reference.file_sha256 == document.file_sha256
        and reference.chunk_sha256 == chunk.text_sha256
        and reference.parser_version == chunk.parser_version
        and reference.chunking_strategy_version
        == getattr(chunk, 'chunking_strategy_version', LEGACY_CHUNKING_STRATEGY_VERSION)
        and reference.enrichment_model_ids == chunk.enrichment_model_ids
        and _matches_document_declarations(reference, document)
        and chunk.document_id == document.document_id
        and chunk.corpus_id == document.corpus_id
        and chunk.group_id == graph_scope
        and (
            document.source_format != 'pdf'
            or chunk.page_end is None
            or chunk.page_end <= document.page_count
        )
    )
