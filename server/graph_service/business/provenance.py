from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import (
    LEGACY_CHUNKING_STRATEGY_VERSION,
    EvidenceRef,
    RelationProvenance,
    SourceLocator,
    SourceProvenance,
)

EVIDENCE_DECLARATION_FIELDS = ('author', 'source_url', 'authorization_note', 'usage_note')


def normalize_episode_ids(episodes: Any) -> tuple[str, ...]:
    """Return deterministic, de-duplicated episode identifiers from persisted edges.

    Older graph records have stored episode references as a single string, a
    comma-separated string, or a list that may contain duplicates. Blank and
    non-string values are ignored rather than treated as sources. Ordered inputs
    keep first-seen order; unordered sets are sorted first so repeated reads are
    independent of hash iteration order.
    """
    if episodes is None:
        return ()
    if isinstance(episodes, str):
        raw_items: list[Any] = [episodes]
    elif isinstance(episodes, set | frozenset):
        raw_items = sorted(episodes, key=lambda item: (type(item).__name__, str(item)))
    elif isinstance(episodes, Iterable) and not isinstance(episodes, bytes | bytearray | Mapping):
        raw_items = list(episodes)
    else:
        return ()

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            continue
        for part in item.split(','):
            value = part.strip()
            if not value or value in seen:
                continue
            seen.add(value)
            normalized.append(value)
    return tuple(normalized)


def _nonblank_string(value: Any) -> str | None:
    if isinstance(value, str):
        trimmed = value.strip()
        if trimmed:
            return trimmed
    return None


def _source_locators(value: Any) -> tuple[SourceLocator, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return ()
    locators: list[SourceLocator] = []
    for item in value:
        if isinstance(item, SourceLocator):
            locators.append(item)
            continue
        try:
            locators.append(SourceLocator.model_validate(item))
        except Exception:
            return ()
    return tuple(locators)


def source_provenance_from_reference(
    reference: Any,
    *,
    episode_id: str | None = None,
    ingest_job_id: str | None = None,
) -> SourceProvenance | None:
    """Lift a verified EvidenceRef/GraphEvidence-like record into a source record.

    Legacy records without an explicit episode field use an ``episode``
    reference's ``source_id`` as its episode id. Unknown or malformed location
    fields are rejected instead of being invented.
    """
    if isinstance(reference, SourceProvenance):
        return reference
    kind = getattr(reference, 'kind', None)
    resolved_episode_id = _nonblank_string(episode_id)
    if resolved_episode_id is None:
        resolved_episode_id = _nonblank_string(getattr(reference, 'episode_id', None))
    if resolved_episode_id is None and kind == 'episode':
        resolved_episode_id = _nonblank_string(getattr(reference, 'source_id', None))
    document_id = _nonblank_string(getattr(reference, 'document_id', None))
    chunk_id = _nonblank_string(getattr(reference, 'chunk_id', None))
    if resolved_episode_id is None and document_id is None and chunk_id is None:
        return None
    resolved_ingest_job_id = _nonblank_string(ingest_job_id)
    if resolved_ingest_job_id is None:
        resolved_ingest_job_id = _nonblank_string(getattr(reference, 'ingest_job_id', None))
    try:
        return SourceProvenance(
            episode_id=resolved_episode_id,
            document_id=document_id,
            source_title=getattr(reference, 'source_title', None),
            file_sha256=getattr(reference, 'file_sha256', None),
            page_start=getattr(reference, 'page_start', None),
            page_end=getattr(reference, 'page_end', None),
            source_locators=_source_locators(getattr(reference, 'source_locators', ())),
            parser_version=getattr(reference, 'parser_version', None),
            chunking_strategy_version=(
                getattr(reference, 'chunking_strategy_version', None)
                or LEGACY_CHUNKING_STRATEGY_VERSION
            ),
            enrichment_model_ids=tuple(
                item
                for item in (getattr(reference, 'enrichment_model_ids', ()) or ())
                if isinstance(item, str)
            ),
            ingest_job_id=resolved_ingest_job_id,
            author=getattr(reference, 'author', '') or '',
            source_url=getattr(reference, 'source_url', '') or '',
            authorization_note=getattr(reference, 'authorization_note', '') or '',
            usage_note=getattr(reference, 'usage_note', '') or '',
            excerpt=(getattr(reference, 'excerpt', '') or '')[:10_000],
            chunk_id=chunk_id,
            chunk_sha256=getattr(reference, 'chunk_sha256', None),
        )
    except Exception:
        return None


def _source_identity(source: SourceProvenance) -> tuple[Any, ...]:
    if source.episode_id is not None:
        return ('episode', source.episode_id)
    locators = tuple(
        json.dumps(locator.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
        for locator in source.source_locators
    )
    return (
        'document-chunk',
        source.document_id,
        source.chunk_id,
        source.page_start,
        source.page_end,
        source.chunk_sha256,
        locators,
    )


def _source_canonical_key(source: SourceProvenance) -> tuple[Any, ...]:
    locators = tuple(
        json.dumps(locator.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
        for locator in source.source_locators
    )
    return (
        source.document_id or '',
        source.chunk_id or '',
        source.page_start or 0,
        source.page_end or 0,
        source.episode_id or '',
        source.chunk_sha256 or '',
        locators,
    )


def relation_provenance_from_references(
    references: Sequence[Any],
    *,
    sort: bool = True,
) -> RelationProvenance:
    """Build canonical multi-source provenance for one fact deterministically.

    Duplicate sources are collapsed by episode id (or document/chunk/location for
    legacy records without an episode id). The default canonical order sorts by
    document, chunk, page, and episode identity so equivalent relations produce
    the same provenance regardless of incoming episode order.
    """
    collected: list[SourceProvenance] = []
    seen: set[tuple[Any, ...]] = set()
    for reference in references:
        source = source_provenance_from_reference(reference)
        if source is None:
            continue
        identity = _source_identity(source)
        if identity in seen:
            continue
        seen.add(identity)
        collected.append(source)
    if sort:
        collected.sort(key=_source_canonical_key)
    return RelationProvenance(
        sources=tuple(collected),
        source_count=len(collected),
    )


def episode_source_provenance(
    episode: Any,
    *,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
) -> SourceProvenance | None:
    """Resolve one episode's verified single-source provenance for compatibility."""
    reference = verified_episode_reference(
        episode,
        document_store=document_store,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if reference is None:
        return None
    metadata = getattr(episode, 'episode_metadata', None)
    ingest_job_id = metadata.get('ingest_job_id') if isinstance(metadata, Mapping) else None
    return source_provenance_from_reference(
        reference,
        episode_id=getattr(episode, 'uuid', None),
        ingest_job_id=ingest_job_id if isinstance(ingest_job_id, str) else None,
    )


def verified_relation_source_references(
    episodes: Sequence[Any],
    *,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
) -> tuple[EvidenceRef, ...] | None:
    """Verify every source of a relation within one scope/visibility boundary.

    Returns ordered, de-duplicated references only when every source episode is
    in scope, complete, and authorized; otherwise ``None`` hides the relation as
    a whole rather than partially disclosing it.
    """
    references: list[EvidenceRef] = []
    seen_episode_ids: set[str] = set()
    for episode in episodes:
        episode_id = getattr(episode, 'uuid', None)
        if not isinstance(episode_id, str) or not episode_id.strip():
            return None
        if episode_id in seen_episode_ids:
            continue
        seen_episode_ids.add(episode_id)
        if getattr(episode, 'group_id', None) != graph_scope:
            return None
        reference = verified_episode_reference(
            episode,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
        if reference is None:
            return None
        references.append(reference)
    if not references:
        return None
    return tuple(references)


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
    elif (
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
