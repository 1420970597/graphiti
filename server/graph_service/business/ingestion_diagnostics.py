"""Sanitized diagnostics and retry classification for document ingestion failures.

The catalog contains fixed, user-actionable text only. Identifiers come from the stored
document/chunk metadata and are validated before being placed in diagnostics; raw provider
responses, document text, URLs, and credentials are never included.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Any

import httpx
import openai
from graphiti_core.llm_client.errors import (
    EmptyResponseError,
    RateLimitError,
    RefusalError,
)
from pydantic import BaseModel, ConfigDict, ValidationError

INGEST_DOCUMENT_NOT_FOUND = 'INGEST_DOCUMENT_NOT_FOUND'
INGEST_DOCUMENT_SCOPE_MISMATCH = 'INGEST_DOCUMENT_SCOPE_MISMATCH'
INGEST_DOCUMENT_IN_PROGRESS = 'INGEST_DOCUMENT_IN_PROGRESS'
INGEST_DOCUMENT_NOT_READY = 'INGEST_DOCUMENT_NOT_READY'
INGEST_NO_CHUNKS = 'INGEST_NO_CHUNKS'
INGEST_SOURCE_INTEGRITY_FAILED = 'INGEST_SOURCE_INTEGRITY_FAILED'
INGEST_SOURCE_SNAPSHOT_MISMATCH = 'INGEST_SOURCE_SNAPSHOT_MISMATCH'
INGEST_SOURCE_SNAPSHOT_INVALID = 'INGEST_SOURCE_SNAPSHOT_INVALID'
INGEST_EMBEDDING_CONFIG_CHANGED = 'INGEST_EMBEDDING_CONFIG_CHANGED'
INGEST_EMBEDDING_PROFILE_CONFLICT = 'INGEST_EMBEDDING_PROFILE_CONFLICT'
INGEST_VECTOR_DIMENSION_MISMATCH = 'INGEST_VECTOR_DIMENSION_MISMATCH'
INGEST_EXTRACTION_PROFILE_INVALID = 'INGEST_EXTRACTION_PROFILE_INVALID'
INGEST_PROVENANCE_CONFLICT = 'INGEST_PROVENANCE_CONFLICT'
INGEST_GRAPH_STATE_AMBIGUOUS = 'INGEST_GRAPH_STATE_AMBIGUOUS'
INGEST_MODEL_REFUSED = 'INGEST_MODEL_REFUSED'
INGEST_MODEL_RESPONSE_INVALID = 'INGEST_MODEL_RESPONSE_INVALID'
INGEST_MODEL_RESPONSE_NOT_JSON = 'INGEST_MODEL_RESPONSE_NOT_JSON'
INGEST_VALIDATION_FAILED = 'INGEST_VALIDATION_FAILED'
INGEST_MODEL_EMPTY_RESPONSE = 'INGEST_MODEL_EMPTY_RESPONSE'
INGEST_MODEL_RATE_LIMITED = 'INGEST_MODEL_RATE_LIMITED'
INGEST_MODEL_AUTH_FAILED = 'INGEST_MODEL_AUTH_FAILED'
INGEST_MODEL_REQUEST_REJECTED = 'INGEST_MODEL_REQUEST_REJECTED'
INGEST_MODEL_UNAVAILABLE = 'INGEST_MODEL_UNAVAILABLE'
INGEST_GRAPH_WRITE_FAILED = 'INGEST_GRAPH_WRITE_FAILED'
INGEST_CHUNK_FAILED = 'INGEST_CHUNK_FAILED'

STAGE_PREFLIGHT = 'preflight'
STAGE_SOURCE_VALIDATION = 'source_validation'
STAGE_CONFIGURATION = 'configuration'
STAGE_PROVENANCE = 'provenance'
STAGE_EXTRACTION = 'extraction'
STAGE_VALIDATION = 'validation'
STAGE_GRAPH_WRITE = 'graph_write'
STAGE_GRAPH_VERIFICATION = 'graph_verification'
STAGE_CHUNK_INGESTION = 'chunk_ingestion'

PHASE_GRAPH_LOOKUP = 'graph_lookup'
PHASE_GRAPH_WRITE = 'graph_write'
PHASE_GRAPH_INGESTION = 'graph_ingestion'
PHASE_GRAPH_VERIFICATION = 'graph_verification'

_SAFE_IDENTIFIER = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}$')
PUBLIC_DIAGNOSTIC_FALLBACK = (
    'Graphiti ingestion failed; inspect the job events or contact an administrator'
)
# The canonical public diagnostic shape. Stored job errors are only published when
# they match it exactly and every field agrees with the catalog entry for the code.
_PUBLIC_DIAGNOSTIC_MESSAGE = re.compile(
    r'Graphiti ingestion failed \[(?P<code>[A-Z][A-Z0-9_]{0,79})\] '
    r'\(stage=(?P<stage>[a-z][a-z_]{0,39}); retryable=(?P<retryable>yes|no)'
    r'(?:; document=(?P<document>[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}))?'
    r'(?:; chunk=(?P<chunk>[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}))?'
    r'(?:; pages=(?P<page_start>[1-9][0-9]{0,8})-(?P<page_end>[1-9][0-9]{0,8}))?'
    r'\): [^\n]{0,300} Guidance: [^\n]{0,300}'
)


def _catalog_values(code: str) -> tuple[str, bool, str, str] | None:
    entry = _DIAGNOSTIC_CATALOG.get(code)
    if entry is None:
        return None
    stage, retryable, _status, summary, guidance = entry
    return stage, retryable, summary, guidance


def _public_page_range(page_start: object, page_end: object) -> tuple[int | None, int | None]:
    if (
        isinstance(page_start, int)
        and not isinstance(page_start, bool)
        and isinstance(page_end, int)
        and not isinstance(page_end, bool)
        and 1 <= page_start <= page_end
    ):
        return page_start, page_end
    return None, None


class GraphIngestionStateAmbiguousError(RuntimeError):
    """Raised when a prior graph write cannot be proven absent or fully committed."""


class GraphIngestionConflictError(ValueError):
    """Raised when existing graph episode content, provenance, or scope conflicts."""


class IngestionDiagnostic(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    code: str
    stage: str
    retryable: bool
    summary: str
    guidance: str
    document_id: str | None = None
    chunk_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None

    def event_detail(self) -> dict[str, Any] | None:
        values = _catalog_values(self.code)
        if values is None:
            return None
        stage, retryable, summary, guidance = values
        page_start, page_end = _public_page_range(self.page_start, self.page_end)
        return {
            'error_code': self.code,
            'failure_stage': stage,
            'retryable': retryable,
            'error_summary': summary,
            'guidance': guidance,
            'document_id': _safe_identifier(self.document_id),
            'chunk_id': _safe_identifier(self.chunk_id),
            'page_start': page_start,
            'page_end': page_end,
        }

    def public_message(self) -> str:
        values = _catalog_values(self.code)
        if values is None:
            return PUBLIC_DIAGNOSTIC_FALLBACK
        stage, retryable, summary, guidance = values
        metadata = [
            f'stage={stage}',
            f'retryable={"yes" if retryable else "no"}',
        ]
        document_id = _safe_identifier(self.document_id)
        if document_id:
            metadata.append(f'document={document_id}')
        chunk_id = _safe_identifier(self.chunk_id)
        if chunk_id:
            metadata.append(f'chunk={chunk_id}')
        page_start, page_end = _public_page_range(self.page_start, self.page_end)
        if page_start is not None and page_end is not None:
            metadata.append(f'pages={page_start}-{page_end}')
        message = (
            f'Graphiti ingestion failed [{self.code}] ({"; ".join(metadata)}): '
            f'{summary} Guidance: {guidance}'
        )
        return message[:1000]


# code: (stage, retryable, http_status, summary, guidance)
_DIAGNOSTIC_CATALOG: dict[str, tuple[str, bool, int, str, str]] = {
    INGEST_DOCUMENT_NOT_FOUND: (
        STAGE_PREFLIGHT,
        False,
        404,
        'The document could not be found for ingestion.',
        'Refresh the document list and submit a new ingestion job for an existing document.',
    ),
    INGEST_DOCUMENT_SCOPE_MISMATCH: (
        STAGE_PREFLIGHT,
        False,
        409,
        'The ingestion job does not match the document or its scope.',
        'Refresh the document and submit a new ingestion job with the current corpus and graph scope.',
    ),
    INGEST_DOCUMENT_IN_PROGRESS: (
        STAGE_PREFLIGHT,
        False,
        409,
        'Document ingestion is already in progress.',
        'Wait for the active ingestion job to finish or cancel it before resubmitting.',
    ),
    INGEST_DOCUMENT_NOT_READY: (
        STAGE_PREFLIGHT,
        False,
        409,
        'The document does not meet ingestion preconditions.',
        'Resolve missing structure, page review, or chunk configuration issues, then submit ingestion again.',
    ),
    INGEST_NO_CHUNKS: (
        STAGE_PREFLIGHT,
        False,
        422,
        'The document has no extractable text chunks.',
        'Parse the document to produce text chunks, then submit ingestion again.',
    ),
    INGEST_SOURCE_INTEGRITY_FAILED: (
        STAGE_SOURCE_VALIDATION,
        False,
        409,
        'Stored document failed source integrity validation.',
        'Re-parse or re-upload the document, verify its pages and chunks, then submit ingestion again.',
    ),
    INGEST_SOURCE_SNAPSHOT_MISMATCH: (
        STAGE_SOURCE_VALIDATION,
        False,
        409,
        'Document source snapshot changed after this job was queued; create a new ingestion job.',
        'Submit a new ingestion job so it pins the current document source snapshot.',
    ),
    INGEST_SOURCE_SNAPSHOT_INVALID: (
        STAGE_SOURCE_VALIDATION,
        False,
        409,
        'Document ingestion source snapshot is invalid; create a new ingestion job.',
        'Submit a new ingestion job with a valid current source snapshot.',
    ),
    INGEST_EMBEDDING_CONFIG_CHANGED: (
        STAGE_CONFIGURATION,
        False,
        409,
        'Embedding configuration changed after this job was queued; create a new ingestion job.',
        'Restore the original embedding configuration or submit a new ingestion job with the current configuration.',
    ),
    INGEST_EMBEDDING_PROFILE_CONFLICT: (
        STAGE_CONFIGURATION,
        False,
        409,
        'The graph scope is pinned to a different embedding model or dimension.',
        'Use a new graph scope or rebuild the existing graph to change its embedding configuration.',
    ),
    INGEST_VECTOR_DIMENSION_MISMATCH: (
        STAGE_CONFIGURATION,
        False,
        409,
        'The graph scope contains vectors with an incompatible dimension.',
        'Use a new graph scope or rebuild the existing graph with the configured embedding model.',
    ),
    INGEST_EXTRACTION_PROFILE_INVALID: (
        STAGE_CONFIGURATION,
        False,
        409,
        'The graph extraction profile is invalid or changed for this job.',
        'Create a new ingestion job for the pinned graph extraction profile, or restore the original profile.',
    ),
    INGEST_PROVENANCE_CONFLICT: (
        STAGE_PROVENANCE,
        False,
        409,
        'Existing graph facts have different content, provenance, or scope.',
        'Use a new graph scope or explicitly supersede or retire the existing graph facts before re-ingesting this chunk.',
    ),
    INGEST_GRAPH_STATE_AMBIGUOUS: (
        STAGE_GRAPH_VERIFICATION,
        False,
        409,
        'A previous graph write could not be verified, so extraction was not repeated.',
        'Inspect the graph scope and existing episode facts, then resolve the state or use a new graph scope before retrying.',
    ),
    INGEST_MODEL_REFUSED: (
        STAGE_EXTRACTION,
        False,
        422,
        'The configured model refused to process the document chunk.',
        'Review the chunk and model safety settings, or use a different model, then resubmit.',
    ),
    INGEST_MODEL_RESPONSE_INVALID: (
        STAGE_VALIDATION,
        False,
        422,
        'The model response did not match the required extraction structure.',
        'Verify the configured model supports JSON structured output and the extraction schema, adjust the model or graph extraction profile, then resubmit.',
    ),
    INGEST_MODEL_RESPONSE_NOT_JSON: (
        STAGE_VALIDATION,
        False,
        422,
        'The model did not return valid JSON for the extraction request.',
        'Verify the configured model supports JSON output for the extraction prompt, or use a compatible model, then resubmit.',
    ),
    INGEST_VALIDATION_FAILED: (
        STAGE_VALIDATION,
        False,
        422,
        'The ingestion input or model output failed validation.',
        'Check the extraction profile, model output format, and document metadata, then submit a new ingestion job.',
    ),
    INGEST_MODEL_EMPTY_RESPONSE: (
        STAGE_EXTRACTION,
        True,
        503,
        'The configured model returned an empty response.',
        'The task retries automatically with backoff; if the failure persists, check model availability and output token limits before resubmitting.',
    ),
    INGEST_MODEL_RATE_LIMITED: (
        STAGE_EXTRACTION,
        True,
        429,
        'The model provider rate-limited the request.',
        'The task retries automatically with backoff; if the limit persists, check provider quota before resubmitting.',
    ),
    INGEST_MODEL_AUTH_FAILED: (
        STAGE_EXTRACTION,
        False,
        422,
        'The model provider rejected the configured credentials.',
        'Verify the model API key, endpoint, and model access permissions, then resubmit.',
    ),
    INGEST_MODEL_REQUEST_REJECTED: (
        STAGE_EXTRACTION,
        False,
        422,
        'The model provider rejected the request.',
        'Verify the configured model ID, request limits, and structured output settings, then resubmit.',
    ),
    INGEST_MODEL_UNAVAILABLE: (
        STAGE_EXTRACTION,
        True,
        502,
        'The model provider is temporarily unavailable.',
        'The task retries automatically with backoff; if the outage persists, check the model service before resubmitting.',
    ),
    INGEST_GRAPH_WRITE_FAILED: (
        STAGE_GRAPH_WRITE,
        True,
        502,
        'Writing extraction results to the graph failed.',
        'The task retries automatically; if the graph service remains unavailable, check graph connectivity before resubmitting.',
    ),
    INGEST_CHUNK_FAILED: (
        STAGE_CHUNK_INGESTION,
        True,
        502,
        'Ingestion failed while processing a document chunk.',
        'The task retries automatically; if the failure persists, inspect worker logs for this job and verify the model and graph services.',
    ),
}


def make_ingestion_diagnostic(
    code: str,
    *,
    document_id: str | None = None,
    chunk_id: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
) -> IngestionDiagnostic:
    stage, retryable, _status, summary, guidance = _DIAGNOSTIC_CATALOG[code]
    safe_page_start = page_start if _is_positive_int(page_start) else None
    safe_page_end = page_end if _is_positive_int(page_end) else None
    if safe_page_start is None or safe_page_end is None or safe_page_end < safe_page_start:
        safe_page_start = None
        safe_page_end = None
    return IngestionDiagnostic(
        code=code,
        stage=stage,
        retryable=retryable,
        summary=summary,
        guidance=guidance,
        document_id=_safe_identifier(document_id),
        chunk_id=_safe_identifier(chunk_id),
        page_start=safe_page_start,
        page_end=safe_page_end,
    )


def ingestion_http_status(diagnostic: IngestionDiagnostic) -> int:
    status_code = _DIAGNOSTIC_CATALOG.get(
        diagnostic.code,
        (diagnostic.stage, diagnostic.retryable, 502 if diagnostic.retryable else 422, '', ''),
    )[2]
    return status_code


_MAX_RETRY_AFTER_SECONDS = 60.0


def _status_code(error: BaseException) -> int | None:
    status_code = getattr(error, 'status_code', None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    response = getattr(error, 'response', None)
    response_status = getattr(response, 'status_code', None)
    if isinstance(response_status, int) and not isinstance(response_status, bool):
        return response_status
    return None


def _header_value(headers: Any, name: str) -> Any:
    if headers is None:
        return None
    value = headers.get(name)
    if value is not None:
        return value
    try:
        items = headers.items()
    except AttributeError:
        return None
    for key, candidate in items:
        if isinstance(key, str) and key.lower() == name.lower():
            return candidate
    return None


def _retry_after_seconds(value: Any, *, now: datetime | None = None) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = float(value)
    elif isinstance(value, str):
        candidate = value.strip()
        if not candidate or len(candidate) > 200:
            return None
        try:
            seconds = float(candidate)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(candidate)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at is None:
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            current = now or datetime.now(UTC)
            if current.tzinfo is None:
                current = current.replace(tzinfo=UTC)
            seconds = max(0.0, (retry_at - current).total_seconds())
    else:
        return None
    if not isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


def _format_retry_after(seconds: float) -> str:
    if seconds.is_integer():
        return str(int(seconds))
    return f'{seconds:.3f}'.rstrip('0').rstrip('.')


def retry_after_headers(error: Exception) -> dict[str, str] | None:
    """Keep a validated bounded Retry-After from an actual wrapped 429 response."""
    seen: set[int] = set()
    candidate: BaseException | None = error
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        if _status_code(candidate) == 429:
            response = getattr(candidate, 'response', None)
            for headers in (
                getattr(candidate, 'headers', None),
                getattr(response, 'headers', None),
            ):
                raw_value = _header_value(headers, 'Retry-After')
                seconds = _retry_after_seconds(raw_value)
                if seconds is not None:
                    return {'Retry-After': _format_retry_after(seconds)}
        cause = getattr(candidate, '__cause__', None)
        context = getattr(candidate, '__context__', None)
        candidate = cause if cause is not None else context
    return None


def classify_ingestion_failure(
    error: Exception,
    *,
    document_id: str | None = None,
    chunk: Any = None,
    phase: str | None = None,
) -> IngestionDiagnostic:
    """Map a failure at the ingestion source to a stable, sanitized diagnostic."""
    chunk_id = _safe_identifier(getattr(chunk, 'chunk_id', None)) if chunk is not None else None
    page_start = getattr(chunk, 'page_start', None) if chunk is not None else None
    page_end = getattr(chunk, 'page_end', None) if chunk is not None else None

    def build(code: str) -> IngestionDiagnostic:
        return make_ingestion_diagnostic(
            code,
            document_id=document_id,
            chunk_id=chunk_id,
            page_start=page_start,
            page_end=page_end,
        )

    if isinstance(error, GraphIngestionStateAmbiguousError):
        return build(INGEST_GRAPH_STATE_AMBIGUOUS)
    if isinstance(error, GraphIngestionConflictError):
        return build(INGEST_PROVENANCE_CONFLICT)
    if isinstance(error, RefusalError):
        return build(INGEST_MODEL_REFUSED)
    if isinstance(error, ValidationError):
        return build(
            INGEST_MODEL_RESPONSE_INVALID
            if phase in {None, PHASE_GRAPH_INGESTION}
            else INGEST_VALIDATION_FAILED
        )
    if isinstance(error, json.JSONDecodeError):
        return build(INGEST_MODEL_RESPONSE_NOT_JSON)
    if isinstance(error, EmptyResponseError):
        return build(INGEST_MODEL_EMPTY_RESPONSE)
    if isinstance(error, RateLimitError):
        return build(INGEST_MODEL_RATE_LIMITED)
    if isinstance(error, openai.APIStatusError):
        return build(_diagnostic_for_provider_status(error.status_code))
    if isinstance(error, openai.APIConnectionError | openai.APITimeoutError):
        return build(INGEST_MODEL_UNAVAILABLE)
    if isinstance(error, httpx.HTTPStatusError):
        return build(_diagnostic_for_provider_status(error.response.status_code))
    if isinstance(error, httpx.HTTPError):
        return build(INGEST_MODEL_UNAVAILABLE)
    status_code = getattr(error, 'status_code', None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        if status_code == 429:
            return build(INGEST_MODEL_RATE_LIMITED)
        if status_code in {401, 403}:
            return build(INGEST_MODEL_AUTH_FAILED)
        if 400 <= status_code < 500:
            return build(INGEST_VALIDATION_FAILED)
        if status_code >= 500:
            return build(INGEST_MODEL_UNAVAILABLE)
    if isinstance(error, KeyError | TypeError):
        return build(
            INGEST_MODEL_RESPONSE_INVALID
            if phase in {None, PHASE_GRAPH_INGESTION}
            else INGEST_VALIDATION_FAILED
        )
    if isinstance(error, ValueError):
        return build(INGEST_VALIDATION_FAILED)
    if phase == PHASE_GRAPH_VERIFICATION:
        return build(INGEST_GRAPH_WRITE_FAILED)
    if phase in {PHASE_GRAPH_WRITE, PHASE_GRAPH_INGESTION, PHASE_GRAPH_LOOKUP}:
        return build(INGEST_GRAPH_WRITE_FAILED)
    return build(INGEST_CHUNK_FAILED)


def _diagnostic_for_provider_status(status_code: int) -> str:
    if status_code == 429:
        return INGEST_MODEL_RATE_LIMITED
    if status_code in {401, 403}:
        return INGEST_MODEL_AUTH_FAILED
    if 400 <= status_code < 500:
        return INGEST_MODEL_REQUEST_REJECTED
    if status_code >= 500:
        return INGEST_MODEL_UNAVAILABLE
    return INGEST_MODEL_REQUEST_REJECTED


def _safe_identifier(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not _SAFE_IDENTIFIER.fullmatch(candidate):
        return None
    return candidate


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def public_diagnostic_message(message: str) -> str | None:
    """Rebuild a stored diagnostic message from the catalog, or reject it.

    The stored string is only used to recover the code and bounded metadata.
    Summary, guidance, stage and retryability always come from the catalog, so
    an edited or injected message can never publish its own text.
    """
    if not isinstance(message, str) or len(message) > 1000:
        return None
    match = _PUBLIC_DIAGNOSTIC_MESSAGE.fullmatch(message)
    if match is None:
        return None
    code = match.group('code')
    values = _catalog_values(code)
    if values is None:
        return None
    stage, retryable, summary, guidance = values
    if match.group('stage') != stage:
        return None
    if (match.group('retryable') == 'yes') is not retryable:
        return None
    document_id = _safe_identifier(match.group('document'))
    if match.group('document') is not None and document_id is None:
        return None
    chunk_id = _safe_identifier(match.group('chunk'))
    if match.group('chunk') is not None and chunk_id is None:
        return None
    page_start = int(match.group('page_start')) if match.group('page_start') else None
    page_end = int(match.group('page_end')) if match.group('page_end') else None
    if page_start is not None and (page_end is None or page_end < page_start):
        return None
    diagnostic = IngestionDiagnostic(
        code=code,
        stage=stage,
        retryable=retryable,
        summary=summary,
        guidance=guidance,
        document_id=document_id,
        chunk_id=chunk_id,
        page_start=page_start,
        page_end=page_end,
    )
    return diagnostic.public_message()
