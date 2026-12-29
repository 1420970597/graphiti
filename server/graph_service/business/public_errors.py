"""Finite public error text for business API responses and job records.

Raw exception text and stored error strings are never trusted. Every message
exposed to a client is one of:

- an exact fixed message from this module's catalog,
- a structured ingestion diagnostic rebuilt from the catalog, or
- a fixed fallback that carries no original text.

``DocumentParseError`` is a public ``ValueError`` subclass that adapters and
other callers can raise with any message, so its text is only published when it
matches a known fixed parser diagnostic. Stored job errors can predate this
catalog, so reads project them through the same allowlist without rewriting the
stored row.
"""

from __future__ import annotations

import re

import httpx
from business_core.document_formats import EMPTY_DOCUMENT_ERROR, DocumentParseError

from graph_service.business.document_store import INGESTION_CANCELLED_ERROR
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    GENERATION_TASK_NOT_READY_ERROR,
    StoredGenerationResultError,
)
from graph_service.business.generation_diagnostics import (
    GENERATION_PUBLIC_FALLBACK,
    GenerationDiagnostic,
    public_generation_message,
)
from graph_service.business.ingestion_diagnostics import (
    PUBLIC_DIAGNOSTIC_FALLBACK,
    IngestionDiagnostic,
    public_diagnostic_message,
)
from graph_service.business.job_authorization import (
    JOB_AUTHORIZATION_REVOKED_ERROR,
    LEGACY_JOB_AUTHORIZATION_ERROR,
)
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_DRIFT_ERROR,
    PROVIDER_CONFIG_INVALID_ERROR,
    PROVIDER_CONFIG_UNVERIFIABLE_ERROR,
)
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL,
    SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL,
    SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
    SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL,
)

MAX_PUBLIC_JOB_ERROR_CHARACTERS = 1000

JOB_PUBLIC_FALLBACK_ERROR = 'Task failed while calling the configured graph or model service'
# Status-neutral wording: the same message is stored while a retry is pending and
# after retries are exhausted, so it must not promise an automatic retry.
JOB_PUBLIC_RATE_LIMITED_ERROR = (
    'The model provider rate-limited the request; wait for the retry delay '
    'or check the provider quota'
)
JOB_PUBLIC_AUTH_ERROR = (
    'The model provider rejected the request credentials; verify the model settings'
)
JOB_PUBLIC_REJECTED_ERROR = 'The task request was rejected; verify the job configuration and retry'
# Read-side fallback for a stored error that is not in the catalog, including rows
# written before the catalog existed.
JOB_PUBLIC_UNVERIFIED_ERROR = 'Task failed; retry the request or contact an administrator'
STORED_GENERATION_RESULT_FALLBACK_ERROR = 'stored generation result is invalid'

# Messages the worker and queue may write to a job's public error field. The
# worker keeps the same catalog for live failures, so a stored value is either
# already canonical or a historical row that this projection bounds.
_STORED_GENERATION_RESULT_MESSAGES = frozenset(
    {
        'stored generation result is invalid',
        'stored generation result task id does not match the job',
        'stored generation result status must be review',
        'stored generation result is unavailable',
        'stored generation result question_count does not match sample_ids',
        'stored generation result sample ids do not match persisted samples',
        'stored generation result exists without persisted samples',
    }
)
_KNOWN_PUBLIC_JOB_MESSAGES = (
    frozenset(
        {
            JOB_PUBLIC_FALLBACK_ERROR,
            JOB_PUBLIC_RATE_LIMITED_ERROR,
            JOB_PUBLIC_AUTH_ERROR,
            JOB_PUBLIC_REJECTED_ERROR,
            PUBLIC_DIAGNOSTIC_FALLBACK,
            GENERATION_PUBLIC_FALLBACK,
            GENERATION_REQUEST_MISMATCH_ERROR,
            GENERATION_REQUEST_UNVERIFIABLE_ERROR,
            GENERATION_TASK_NOT_READY_ERROR,
            PROVIDER_CONFIG_INVALID_ERROR,
            PROVIDER_CONFIG_UNVERIFIABLE_ERROR,
            PROVIDER_CONFIG_DRIFT_ERROR,
            JOB_AUTHORIZATION_REVOKED_ERROR,
            LEGACY_JOB_AUTHORIZATION_ERROR,
            INGESTION_CANCELLED_ERROR,
            'Cancelled by user',
            # Returned-sample regeneration fixed denials.
            SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
            SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL,
            SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL,
            SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL,
            'think-generation model returned empty content',
            'answer-generation model returned empty content',
            # SQLiteJobQueue terminal recovery and payload validation.
            'worker lease expired after the final attempt',
            'job payload is invalid',
            'job payload is missing task_id',
            # Quarantined malformed queued job records (#369).
            'job record is malformed and was quarantined',
            # BusinessJobWorker time limits (#307).
            'job timed out after exceeding its total time limit',
            'job timed out after exceeding its no-progress time limit',
        }
    )
    | _STORED_GENERATION_RESULT_MESSAGES
)
_PROVIDER_STATUS_ERROR = re.compile(r'external provider returned HTTP [1-5][0-9]{2}')

# Document parser diagnostics. ``DocumentParseError`` text is only published when
# it is an exact member of this catalog; unknown adapter or parser messages use
# ``DOCUMENT_PARSE_FAILED_DETAIL``.
DOCUMENT_PARSE_FAILED_DETAIL = (
    'document could not be parsed; verify the file matches its extension and is not corrupt'
)
DOCUMENT_PARSE_PUBLIC_MESSAGES = frozenset(
    {
        'document parser returned an invalid format or source locator',
        'PDF content cannot be parsed as a text document',
        'ZIP archive content cannot be parsed as a text document',
        'binary container content cannot be parsed as a text document',
        'binary content cannot be parsed as a text document',
        EMPTY_DOCUMENT_ERROR,
        'text document is empty',
        'text is not valid UTF-8 or GB18030; strict Windows-1252 decoding also failed',
        'text contains NUL characters and may be a binary file',
        'unsupported declared HTML charset; re-save the document as UTF-8 '
        'or declare a supported charset',
        'DOCX input is missing the ZIP package signature',
        'DOCX package is invalid',
        'DOCX package contains encrypted content',
        'DOCX package contains too many members',
        'DOCX package contains duplicate member names',
        'DOCX package expands beyond the allowed size',
        'DOCX package has a suspicious compression ratio',
        'DOCX package member is corrupted',
        'DOCX package member uses unsupported compression',
        'DOCX package member cannot be read',
        'DOCX XML declarations are not accepted',
        'DOCX package has no main document content',
        'DOCX has no document body',
        'DOCX main document content is too large',
        'DOCX package part content is too large',
        'DOCX package part is missing',
        'DOCX main document XML is invalid',
        'DOCX header part XML is invalid',
        'DOCX footer part XML is invalid',
        'DOCX footnote part XML is invalid',
        'DOCX endnote part XML is invalid',
        'DOCX header part XML root is invalid',
        'DOCX footer part XML root is invalid',
        'DOCX footnote part XML root is invalid',
        'DOCX endnote part XML root is invalid',
        'DOC input is missing the legacy Microsoft Office signature',
        'DOC input exceeds the legacy parser size limit',
        'antiword is required to extract legacy DOC files',
        'antiword did not return valid UTF-8 text',
        'antiword could not be started',
        'antiword output streams are unavailable',
        'failed while reading antiword output',
        'DOC conversion exceeded its 30-second limit',
        'DOC extracted text exceeds the 32 MiB limit',
        'antiword error output exceeds the 1 MiB limit',
        'HTML document contains no extractable text',
    }
)
# Encoding names are bounded to the codecs this parser can actually select.
_TEXT_DECODING_ERROR = re.compile(
    r'text cannot be decoded as (?:utf-32-le|utf-32-be|utf-16-le|utf-16-be|utf-8-sig)'
)
_HTML_CHARSET_DECODING_ERROR = re.compile(
    r'text cannot be decoded as declared HTML charset '
    r'(?:utf-8|cp1252|gb18030|shift_jis|cp932|euc_jp|euc_kr|cp949|big5|cp950)'
)
_DOC_EXIT_CODE_ERROR = re.compile(r'DOC extraction failed with exit code -?[0-9]{1,4}')
# The extension itself is dropped: only the fixed public sentence is returned.
_UNSUPPORTED_EXTENSION_ERROR = re.compile(r'unsupported document extension: [^\n]{0,255}')


def public_http_error_message(status_code: int) -> str:
    """Map an HTTP status to fixed text without the original response detail."""
    if status_code == 429:
        return JOB_PUBLIC_RATE_LIMITED_ERROR
    if status_code in {401, 403}:
        return JOB_PUBLIC_AUTH_ERROR
    if 400 <= status_code < 500:
        return JOB_PUBLIC_REJECTED_ERROR
    return JOB_PUBLIC_FALLBACK_ERROR


def public_job_error_message(error: Exception) -> str:
    """Classify a live worker failure into fixed public text."""
    diagnostic = getattr(error, 'ingestion_diagnostic', None)
    if isinstance(diagnostic, IngestionDiagnostic):
        return diagnostic.public_message()
    generation_diagnostic = getattr(error, 'generation_diagnostic', None)
    if isinstance(generation_diagnostic, GenerationDiagnostic):
        return generation_diagnostic.public_message()
    if isinstance(error, StoredGenerationResultError):
        message = str(error)
        return (
            message
            if message in _STORED_GENERATION_RESULT_MESSAGES
            else STORED_GENERATION_RESULT_FALLBACK_ERROR
        )
    if isinstance(error, ValueError) and str(error) in _KNOWN_PUBLIC_JOB_MESSAGES:
        return str(error)
    status_code = getattr(error, 'status_code', None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return public_http_error_message(status_code)
    if isinstance(error, httpx.HTTPStatusError):
        return f'external provider returned HTTP {error.response.status_code}'
    return JOB_PUBLIC_FALLBACK_ERROR


def public_job_error(stored_error: str | None) -> str | None:
    """Project a stored job error onto the finite public catalog.

    Reads are non-destructive: the stored row keeps its original value and the
    response only ever contains catalog text, a catalog-validated diagnostic, a
    bounded provider status, or ``JOB_PUBLIC_UNVERIFIED_ERROR``.
    """
    if stored_error is None:
        return None
    if not isinstance(stored_error, str):
        return JOB_PUBLIC_UNVERIFIED_ERROR
    message = stored_error.strip()
    if not message:
        return None
    if len(message) > MAX_PUBLIC_JOB_ERROR_CHARACTERS:
        return JOB_PUBLIC_UNVERIFIED_ERROR
    if message in _KNOWN_PUBLIC_JOB_MESSAGES:
        return message
    diagnostic = public_diagnostic_message(message)
    if diagnostic is not None:
        return diagnostic
    generation = public_generation_message(message)
    if generation is not None:
        return generation
    if _PROVIDER_STATUS_ERROR.fullmatch(message):
        return message
    return JOB_PUBLIC_UNVERIFIED_ERROR


def public_cancellation_error(stored_error: str | None, default: str) -> str:
    """Keep a catalog message for a cancelled job, otherwise use the fixed default."""
    message = public_job_error(stored_error)
    if message is None or message == JOB_PUBLIC_UNVERIFIED_ERROR:
        return default
    return message


def public_document_parse_error(error: DocumentParseError) -> str:
    """Map a parser error to a known fixed diagnostic or the generic detail."""
    message = str(error)
    if message in DOCUMENT_PARSE_PUBLIC_MESSAGES:
        return message
    if (
        _TEXT_DECODING_ERROR.fullmatch(message)
        or _HTML_CHARSET_DECODING_ERROR.fullmatch(message)
        or _DOC_EXIT_CODE_ERROR.fullmatch(message)
    ):
        return message
    if _UNSUPPORTED_EXTENSION_ERROR.fullmatch(message):
        return 'unsupported document extension'
    return DOCUMENT_PARSE_FAILED_DETAIL
