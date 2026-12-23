from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import tempfile
from collections.abc import Callable, Coroutine
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, BinaryIO, Literal, TypeVar
from uuid import uuid4
from weakref import WeakKeyDictionary

import anyio
from business_core.document_formats import (
    DocumentParseError,
    parse_text_document_file,
    supported_document_extensions,
)
from business_core.documents import (
    ChunkDiagnostics,
    ChunkingStrategyVersion,
    CorpusScope,
    DocumentChunk,
    DocumentIntegrityReport,
    DocumentManifest,
    DocumentSourceBlock,
    PageContent,
    SourceFormat,
    build_chunk_diagnostics,
    build_document_integrity_report,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    effective_chunk_overlap,
    sha256_bytes,
    source_blocks_from_pages,
    source_blocks_sha256,
)
from business_core.parsers import (
    PDF_ENCRYPTED_ERROR,
    PDF_HEADER_PROBE_BYTES,
    PageRegionError,
    PdfEncryptionError,
    PyMuPdfPageParser,
    has_pdf_header,
    parse_page_region,
)
from fastapi import (
    APIRouter,
    Depends,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool
from graphiti_core.embedder.client import EMBEDDING_DIM
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_integrity import (
    CHUNK_INTEGRITY_ERROR,
    MISSING_SOURCE_SNAPSHOT,
    DocumentIntegrityError,
    DocumentSourceSnapshotFormatError,
    DocumentSourceSnapshotMismatchError,
    validate_document_source,
    verify_document_chunk,
)
from graph_service.business.document_store import (
    DocumentChunkProfilePreconditionError,
    DocumentIdentityMismatchError,
    DocumentIngestionPreconditionError,
    DocumentResponse,
    DocumentScopeConflictError,
    DocumentStore,
    StoredDocument,
    page_needs_enrichment,
    require_matching_document_identity,
    resolve_chunking_strategy_version,
)
from graph_service.business.graph_extraction_profiles import (
    DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
    GraphExtractionProfile,
    profile_sha256,
)
from graph_service.business.graph_ingestion import (
    ingest_document_chunk,
    validate_graph_embedding_dimension,
)
from graph_service.business.ingestion_diagnostics import (
    INGEST_DOCUMENT_IN_PROGRESS,
    INGEST_DOCUMENT_NOT_FOUND,
    INGEST_DOCUMENT_NOT_READY,
    INGEST_EMBEDDING_CONFIG_CHANGED,
    INGEST_EMBEDDING_PROFILE_CONFLICT,
    INGEST_EXTRACTION_PROFILE_INVALID,
    INGEST_NO_CHUNKS,
    INGEST_SOURCE_INTEGRITY_FAILED,
    INGEST_SOURCE_SNAPSHOT_INVALID,
    INGEST_SOURCE_SNAPSHOT_MISMATCH,
    INGEST_VECTOR_DIMENSION_MISMATCH,
    IngestionDiagnostic,
    classify_ingestion_failure,
    ingestion_http_status,
    make_ingestion_diagnostic,
    retry_after_headers,
)
from graph_service.business.jobs import (
    ActiveResourceConflictError,
    ActiveResourceOverlapError,
    ActorQuotaExceededError,
    IdempotencyConflictError,
    JobCancelledError,
    LeaseLostError,
    QueueCapacityExceededError,
    document_ingest_resource_key,
    page_enrichment_resource_key,
)
from graph_service.business.jobs_router import (
    JobQueueDep,
    JobResponse,
    job_response,
    validate_idempotency_key_header,
)
from graph_service.business.model_admission import (
    DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY,
    DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT,
    DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS,
    DEFAULT_MODEL_CALL_CONCURRENCY,
    MODEL_CALL_STALE_DETAIL,
    ModelCallAdmission,
    ModelCallAdmissionError,
    ModelCallReplay,
    ModelCallTicket,
    admission_rejection,
    content_digest,
    model_request_hash,
)
from graph_service.business.page_enrichment import OpenAICompatiblePageEnricher
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_INVALID_ERROR,
    ProviderConfigInvalidError,
    bind_provider_config,
)
from graph_service.business.public_errors import (
    DOCUMENT_PARSE_FAILED_DETAIL,
    public_document_parse_error,
)
from graph_service.business.router import BusinessRepositoryDep
from graph_service.config import ZepEnvDep, get_settings
from graph_service.zep_graphiti import ZepGraphiti

router = APIRouter(
    prefix='/api/v1', tags=['documents'], dependencies=[Depends(get_business_principal)]
)
logger = logging.getLogger(__name__)
MAX_DOCUMENT_BYTES = 512 * 1024 * 1024
DOCUMENT_UPLOAD_LIMIT_DETAIL = 'document exceeds the 512 MiB upload limit'
INGEST_ACTIVE_CONFLICT_DETAIL = (
    'a different document ingest request is already active for this document'
)
PAGE_ENRICHMENT_ACTIVE_CONFLICT_DETAIL = (
    'a different page enrichment request is already active for these pages'
)
PAGE_ENRICHMENT_OVERLAP_DETAIL = (
    'requested pages overlap an active page enrichment job for this document'
)
UPLOAD_STAGING_CHUNK_BYTES = 1024 * 1024
MAX_CONCURRENT_DOCUMENT_REGISTRATIONS = 2
MAX_PAGE_ENRICHMENT_CONCURRENCY = 4
PAGE_ENRICHMENT_PERSIST_BATCH_SIZE = 25
PDF_PARSING_UNAVAILABLE_DETAIL = 'PDF parsing temporarily unavailable'
PDF_PARSE_FAILED_DETAIL = 'PDF could not be parsed; the PDF may be corrupt or unsupported'
DOCUMENT_PARSING_UNAVAILABLE_DETAIL = 'document parsing temporarily unavailable'
MAX_PUBLIC_PARSE_ERROR_CHARACTERS = 200
# Parser exception type -> (HTTP status, fixed public detail). The text of the
# original exception is never part of the response: it can embed provider
# bodies, staged paths, or document content.
_PDF_PARSER_ERROR_RESPONSES: tuple[tuple[type[BaseException], int, str], ...] = (
    (PdfEncryptionError, 422, PDF_ENCRYPTED_ERROR),
    (MemoryError, 503, PDF_PARSING_UNAVAILABLE_DETAIL),
    (RuntimeError, 503, PDF_PARSING_UNAVAILABLE_DETAIL),
)
_SAFE_ERROR_TYPE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,80}$')
_WorkResult = TypeVar('_WorkResult')

# FastAPI/Starlette parses multipart requests before this route runs and spools uploads larger
# than 1 MiB into the process temporary directory (the production API image mounts /tmp as a
# 600 MiB tmpfs). That upstream multipart spool is per request and outside this route's
# per-process registration bound. This module bounds its own work with a small per-process
# semaphore (one event loop per API process) and stages bounded chunks into the persistent
# document storage directory before atomically publishing the exact staged file.
_registration_semaphores: WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = WeakKeyDictionary()


@dataclass(frozen=True)
class _StagedDocumentUpload:
    path: Path
    sha256: str
    byte_count: int
    header: bytes


def _registration_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    limit = MAX_CONCURRENT_DOCUMENT_REGISTRATIONS
    entry = _registration_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        semaphore = asyncio.Semaphore(limit)
        _registration_semaphores[loop] = (limit, semaphore)
        return semaphore
    return entry[1]


def _write_staging_chunk(stream: BinaryIO, chunk: bytes) -> None:
    if stream.write(chunk) != len(chunk):
        raise OSError('failed to write staged document upload')


async def _await_owned_work(work: Coroutine[Any, Any, _WorkResult]) -> _WorkResult:
    """Keep owning thread-pool work until completion even if the request is cancelled.

    A direct asyncio task cancellation can finish an awaited Starlette/AnyIO
    run_in_threadpool call while its worker thread is still running. Waiting for the
    owned worker before re-raising cancellation prevents releasing registration capacity or
    deleting/closing a staging file while that worker is still using it.
    """
    worker = asyncio.create_task(work)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Starlette middleware runs requests inside AnyIO cancel scopes, which keep
        # re-delivering cancellation at every await until their scope exits. Shield the
        # drain with AnyIO's cancel scope so waiting for the owned worker does not spin,
        # and suppress late worker failures so request cancellation remains authoritative.
        with anyio.CancelScope(shield=True):
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            with suppress(Exception, asyncio.CancelledError):
                worker.result()
        raise


def _stores_share_database(repository: DocumentStore, admission: ModelCallAdmission) -> bool:
    """Whether the document write and the admission receipt share one SQLite file."""

    if repository.database_path == ':memory:' or admission.database_path == ':memory:':
        return False
    return os.path.realpath(repository.database_path) == os.path.realpath(admission.database_path)


def _persist_enriched_page(
    *,
    repository: DocumentStore,
    admission: ModelCallAdmission,
    ticket: ModelCallTicket,
    document: StoredDocument,
    page_number: int,
    result: PageContent,
) -> tuple[StoredDocument, bool, PageContent]:
    """Persist an enriched page and its replay receipt behind one ownership fence.

    When the document store and the admission ledger share the business SQLite
    database (the production layout), the optimistic page update, the lease
    check and the keyed receipt commit in one write transaction, so a stale
    owner can never commit a page or a receipt after a newer owner took over.
    A non-shared store keeps the page compare-and-swap and rejects a lost
    receipt, but cannot make both writes atomic across two databases.
    """

    expected_page = document.pages[page_number - 1]
    if not _stores_share_database(repository, admission):
        updated, persisted = repository.update_page(
            document_id=document.document_id,
            expected_page=expected_page,
            page=result,
        )
        stored_page = updated.pages[page_number - 1]
        if not admission.complete(
            ticket, outcome=content_digest(stored_page.model_dump(mode='json'))
        ):
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        return updated, persisted, stored_page

    connection = repository._connection
    with repository._lock, connection:
        updated, persisted = repository.update_page(
            document_id=document.document_id,
            expected_page=expected_page,
            page=result,
            commit=False,
        )
        stored_page = updated.pages[page_number - 1]
        completed = admission.complete(
            ticket,
            outcome=content_digest(stored_page.model_dump(mode='json')),
            connection=connection,
        )
        if not completed:
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        return updated, persisted, stored_page


def _record_enrichment_failure(
    *,
    repository: DocumentStore,
    admission: ModelCallAdmission,
    ticket: ModelCallTicket,
    document: StoredDocument,
    page_number: int,
    failed_page: PageContent,
) -> None:
    """Mark the page failed only while the ticket still owns its lease.

    The failure marker and the release share the admission transaction when the
    stores share the database, so a stale owner cannot overwrite a newer page
    state or a newer owner's receipt.
    """

    expected_page = document.pages[page_number - 1]
    if not _stores_share_database(repository, admission):
        if not admission.renew(ticket):
            return
        with suppress(RuntimeError, ValueError):
            repository.update_page(
                document_id=document.document_id,
                expected_page=expected_page,
                page=failed_page,
            )
        with suppress(Exception):
            admission.fail(ticket)
        return

    connection = repository._connection
    with repository._lock, connection:
        repository.update_page(
            document_id=document.document_id,
            expected_page=expected_page,
            page=failed_page,
            commit=False,
        )
        if not admission.fail(ticket, connection=connection):
            connection.rollback()


async def _stage_document_upload(
    file: UploadFile,
    storage_path: Path,
    *,
    max_bytes: int,
) -> _StagedDocumentUpload:
    storage_path.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix='.document-upload-', suffix='.tmp', dir=storage_path)
    staging_path = Path(raw_path)
    try:
        with os.fdopen(fd, 'wb') as staging_file:
            digest = sha256()
            byte_count = 0
            header = b''
            while True:
                read_size = min(UPLOAD_STAGING_CHUNK_BYTES, max_bytes + 1 - byte_count)
                chunk = await _await_owned_work(file.read(read_size))
                if not chunk:
                    break
                byte_count += len(chunk)
                if byte_count > max_bytes:
                    raise HTTPException(status_code=413, detail=DOCUMENT_UPLOAD_LIMIT_DETAIL)
                digest.update(chunk)
                if len(header) < PDF_HEADER_PROBE_BYTES:
                    header = (header + chunk)[:PDF_HEADER_PROBE_BYTES]
                await _await_owned_work(
                    run_in_threadpool(_write_staging_chunk, staging_file, chunk)
                )
        if staging_path.stat().st_size != byte_count:
            raise OSError('staged document upload size does not match received bytes')
        return _StagedDocumentUpload(
            path=staging_path,
            sha256=digest.hexdigest(),
            byte_count=byte_count,
            header=header,
        )
    except BaseException:
        staging_path.unlink(missing_ok=True)
        raise


def _parse_staged_pdf(
    pdf_path: Path, *, document_id: str
) -> tuple[list[PageContent], int, list[DocumentSourceBlock]]:
    parser = PyMuPdfPageParser()
    pages = parser.parse_file(pdf_path, document_id=document_id)
    declared_page_count = parser.declared_page_count_file(pdf_path)
    return pages, declared_page_count, source_blocks_from_pages(pages)


def _private_staged_error_detail(detail: str, staged_path: Path) -> str:
    for private_value in (str(staged_path), staged_path.name):
        if private_value:
            detail = detail.replace(private_value, 'staged upload')
    return detail[:MAX_PUBLIC_PARSE_ERROR_CHARACTERS]


def _bounded_error_type_name(error: BaseException) -> str:
    name = type(error).__name__
    return name if _SAFE_ERROR_TYPE_NAME.fullmatch(name) else 'UnknownError'


def _log_document_parse_failure(format_name: str, error: Exception, status_code: int) -> None:
    """Record bounded operator context without the parser's exception text."""

    logger.warning(
        'document registration parse failed '
        '(operation=register_document, format=%s, error_type=%s, status=%s)',
        format_name,
        _bounded_error_type_name(error),
        status_code,
    )


def _pdf_parser_error_response(error: Exception) -> HTTPException:
    for error_type, status_code, detail in _PDF_PARSER_ERROR_RESPONSES:
        if isinstance(error, error_type):
            return HTTPException(status_code=status_code, detail=detail)
    return HTTPException(
        status_code=422,
        detail=PDF_PARSE_FAILED_DETAIL,
    )


def _text_parser_error_response(error: Exception, staged_path: Path) -> HTTPException:
    if isinstance(error, MemoryError):
        return HTTPException(
            status_code=503,
            detail=DOCUMENT_PARSING_UNAVAILABLE_DETAIL,
        )
    if isinstance(error, DocumentParseError):
        return HTTPException(
            status_code=422,
            detail=_private_staged_error_detail(public_document_parse_error(error), staged_path),
        )
    return HTTPException(
        status_code=422,
        detail=DOCUMENT_PARSE_FAILED_DETAIL,
    )


def _publish_staged_upload(staged: _StagedDocumentUpload, storage_path: Path) -> None:
    if staged.path.parent != storage_path.parent:
        raise ValueError('staged upload and document storage must share a directory')
    if storage_path.exists() or storage_path.is_symlink():
        raise FileExistsError('document storage path already exists')
    if staged.path.stat().st_size != staged.byte_count:
        raise OSError('staged document upload size does not match received bytes')
    os.replace(staged.path, storage_path)


class DocumentSummary(BaseModel):
    document_id: str
    corpus_id: str
    group_id: str
    file_name: str
    source_format: str
    content_type: str
    text_encoding: str | None = None
    file_sha256: str
    title: str
    author: str = ''
    source_url: str = ''
    authorization_note: str = ''
    usage_note: str = ''
    page_count: int
    chunk_count: int
    chunk_min_characters: int
    chunk_max_characters: int
    chunk_overlap_characters: int
    chunking_strategy_version: str
    source_block_count: int = 0
    parse_status: str
    ingest_status: str
    ingest_error: str | None = None
    ingest_diagnostic: IngestionDiagnostic | None = None
    unresolved_pages: list[int] = Field(default_factory=list)
    integrity_report: DocumentIntegrityReport


class DocumentFormatsResponse(BaseModel):
    extensions: list[str]
    max_file_bytes: int


class DocumentIngestionResult(DocumentSummary):
    chunks_ingested: int
    chunks_skipped: int
    entity_count: int
    relationship_count: int
    count_scope: Literal['current_attempt'] = 'current_attempt'


class PageEnrichmentJobsRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    page_numbers: list[StrictInt] = Field(default_factory=list, max_length=500)

    @field_validator('page_numbers')
    @classmethod
    def validate_page_numbers(cls, value: list[int]) -> list[int]:
        if any(page_number < 1 for page_number in value):
            raise ValueError('page numbers must be positive integers')
        if len(value) != len(set(value)):
            raise ValueError('page numbers must be unique')
        # Normalize the selection so equivalent batches share one request identity.
        return sorted(value)


class ChunkProfileRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    chunk_min_characters: StrictInt = Field(default=0, ge=0, le=32_000)
    chunk_max_characters: StrictInt = Field(default=4_000, ge=256, le=32_000)
    chunk_overlap_characters: StrictInt = Field(default=400, ge=0, le=16_000)
    chunking_strategy_version: ChunkingStrategyVersion | None = None

    @model_validator(mode='after')
    def validate_chunk_profile(self) -> ChunkProfileRequest:
        if (
            'chunking_strategy_version' in self.model_fields_set
            and self.chunking_strategy_version is None
        ):
            raise ValueError('chunking_strategy_version must not be null')
        if self.chunk_min_characters + self.chunk_overlap_characters >= self.chunk_max_characters:
            raise ValueError(
                'chunk_min_characters plus chunk_overlap_characters must be smaller '
                'than chunk_max_characters'
            )
        return self


class AdoptChunkProfileRequest(ChunkProfileRequest):
    source_blocks_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    preview_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class DocumentChunkLookupRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    chunk_ids: list[str] = Field(min_length=1, max_length=100)

    @field_validator('chunk_ids')
    @classmethod
    def require_unique_chunk_ids(cls, values: list[str]) -> list[str]:
        if any(not value or len(value) > 300 for value in values):
            raise ValueError('chunk ids must contain 1 to 300 characters')
        if len(set(values)) != len(values):
            raise ValueError('chunk ids must be unique')
        return values


class DocumentRegistrationFields(BaseModel):
    """Optional document registration metadata supplied in one request location.

    The same model validates multipart form fields and legacy query parameters so
    both locations enforce identical types and lengths.
    """

    model_config = ConfigDict(extra='ignore')

    corpus_id: str | None = Field(default=None, min_length=1, max_length=200)
    group_id: str | None = Field(default=None, min_length=1, max_length=200)
    authorization_note: str | None = Field(default=None, max_length=2_000)
    usage_note: str | None = Field(default=None, max_length=2_000)
    title: str | None = Field(default=None, max_length=500)
    author: str | None = Field(default=None, max_length=500)
    source_url: str | None = Field(default=None, max_length=2_000)
    chunk_min_characters: int | None = Field(default=None, ge=0, le=32_000)
    chunk_max_characters: int | None = Field(default=None, ge=256, le=32_000)
    chunk_overlap_characters: int | None = Field(default=None, ge=0, le=16_000)
    chunking_strategy_version: ChunkingStrategyVersion | None = None


class DocumentRegistrationForm(DocumentRegistrationFields):
    """Multipart registration body: the metadata fields plus the uploaded file."""

    model_config = ConfigDict(extra='ignore', arbitrary_types_allowed=True)

    file: UploadFile = Field(json_schema_extra={'type': 'string', 'format': 'binary'})


DOCUMENT_REGISTRATION_DEFAULTS: dict[str, str | int | None] = {
    'corpus_id': None,
    'group_id': None,
    'authorization_note': '',
    'usage_note': '',
    'title': '',
    'author': '',
    'source_url': '',
    'chunk_min_characters': 0,
    'chunk_max_characters': 4_000,
    'chunk_overlap_characters': 400,
    'chunking_strategy_version': None,
}


def merge_document_registration_fields(
    form_fields: DocumentRegistrationFields,
    query_fields: DocumentRegistrationFields,
) -> dict[str, Any]:
    """Resolve one metadata value per field from multipart form and legacy query input.

    A value present in both locations must agree; conflicting duplicates are
    rejected instead of silently preferring one location.
    """
    merged: dict[str, Any] = {}
    conflicts: list[str] = []
    for name, default in DOCUMENT_REGISTRATION_DEFAULTS.items():
        form_value = getattr(form_fields, name)
        query_value = getattr(query_fields, name)
        if form_value is not None and query_value is not None and form_value != query_value:
            conflicts.append(name)
            continue
        value = form_value if form_value is not None else query_value
        merged[name] = default if value is None else value
    if conflicts:
        raise HTTPException(
            status_code=422,
            detail=(
                'document registration fields were provided in both the multipart form '
                f'and the query string with different values: {", ".join(conflicts)}'
            ),
        )
    missing = [name for name in ('corpus_id', 'group_id') if merged[name] is None]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=(
                'missing required document registration field(s): '
                f'{", ".join(missing)}; send them as multipart form fields or query parameters'
            ),
        )
    return merged


class ChunkProfilePreview(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_blocks_sha256: str
    preview_sha256: str
    chunk_min_characters: int
    chunk_max_characters: int
    chunk_overlap_characters: int
    effective_overlap_characters: int = Field(ge=0)
    chunking_strategy_version: str
    chunks: list[DocumentChunk]
    diagnostics: ChunkDiagnostics


@lru_cache
def get_document_store() -> DocumentStore:
    settings = get_settings()
    return DocumentStore(settings.business_database_path, settings.business_storage_path)


DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]


def get_model_call_admission(
    business_repository: BusinessRepositoryDep,
    settings: ZepEnvDep,
) -> ModelCallAdmission:
    """Build the shared synchronous model-call ledger for the current database.

    The ledger is stateless apart from the repository connection and table, so
    one instance per request is enough and tests that override the business
    repository automatically isolate it.
    """

    return ModelCallAdmission(
        business_repository,
        global_limit=getattr(
            settings,
            'business_model_call_concurrency',
            DEFAULT_MODEL_CALL_CONCURRENCY,
        ),
        actor_limit=getattr(
            settings,
            'business_model_call_actor_concurrency',
            DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY,
        ),
        actor_window_limit=getattr(
            settings,
            'business_model_call_actor_window_limit',
            DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT,
        ),
        actor_window_seconds=getattr(
            settings,
            'business_model_call_actor_window_seconds',
            DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS,
        ),
    )


ModelCallAdmissionDep = Annotated[ModelCallAdmission, Depends(get_model_call_admission)]


class _StoredPdfMissingError(ValueError):
    """The stored original PDF is not available."""


class _StoredPdfIntegrityError(ValueError):
    """The stored original PDF no longer matches its registered digest."""


class IngestionWorkError(HTTPException):
    """An HTTP error carrying the sanitized ingestion diagnostic for worker/UI consumers."""

    def __init__(
        self,
        diagnostic: IngestionDiagnostic,
        *,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.ingestion_diagnostic = diagnostic
        super().__init__(
            status_code=status_code or ingestion_http_status(diagnostic),
            detail=diagnostic.public_message(),
            headers=headers,
        )


def _ingestion_work_error(
    code: str,
    *,
    document_id: str | None,
    chunk: Any = None,
    status_code: int | None = None,
) -> IngestionWorkError:
    chunk_id = getattr(chunk, 'chunk_id', None) if chunk is not None else None
    page_start = getattr(chunk, 'page_start', None) if chunk is not None else None
    page_end = getattr(chunk, 'page_end', None) if chunk is not None else None
    diagnostic = make_ingestion_diagnostic(
        code,
        document_id=document_id,
        chunk_id=chunk_id,
        page_start=page_start,
        page_end=page_end,
    )
    return IngestionWorkError(diagnostic, status_code=status_code)


def _require_matching_document_id(
    document: StoredDocument,
    document_id: str,
    *,
    require_source_blocks: bool = False,
) -> None:
    require_matching_document_identity(
        document, document_id, require_source_blocks=require_source_blocks
    )


def _ensure_matching_document_id(
    document: StoredDocument,
    document_id: str,
    *,
    require_source_blocks: bool = False,
) -> None:
    try:
        _require_matching_document_id(
            document, document_id, require_source_blocks=require_source_blocks
        )
    except DocumentIdentityMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _read_verified_pdf_bytes(repository: DocumentStore, document: StoredDocument) -> bytes:
    """Read the stored original and verify it still matches its registered digest."""
    pdf_bytes = repository.read_pdf(document.document_id)
    if pdf_bytes is None:
        raise _StoredPdfMissingError('stored PDF is missing')
    expected_digest = getattr(document, 'file_sha256', None)
    if not expected_digest or sha256_bytes(pdf_bytes) != expected_digest:
        raise _StoredPdfIntegrityError('stored PDF does not match the registered source digest')
    return pdf_bytes


async def _read_verified_pdf(repository: DocumentStore, document: StoredDocument) -> bytes:
    try:
        return await run_in_threadpool(_read_verified_pdf_bytes, repository, document)
    except _StoredPdfMissingError as error:
        raise HTTPException(status_code=410, detail=str(error)) from error
    except _StoredPdfIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _summary(document: StoredDocument) -> DocumentSummary:
    unresolved = [
        page.page_number
        for page in document.pages
        if page.ocr_status in {'pending', 'failed'} or page.image_status in {'unresolved', 'failed'}
    ]
    return DocumentSummary(
        document_id=document.document_id,
        corpus_id=document.corpus_id,
        group_id=document.group_id,
        file_name=document.file_name,
        source_format=document.source_format,
        content_type=document.content_type,
        text_encoding=document.text_encoding,
        file_sha256=document.file_sha256,
        title=document.title,
        author=document.author,
        source_url=document.source_url,
        authorization_note=document.authorization_note,
        usage_note=document.usage_note,
        page_count=document.page_count,
        chunk_count=len(document.chunks),
        chunk_min_characters=document.chunk_min_characters,
        chunk_max_characters=document.chunk_max_characters,
        chunk_overlap_characters=document.chunk_overlap_characters,
        chunking_strategy_version=document.chunking_strategy_version,
        source_block_count=len(document.source_blocks),
        parse_status=document.status,
        ingest_status=document.ingest_status,
        ingest_error=document.ingest_error,
        ingest_diagnostic=document.ingest_diagnostic,
        unresolved_pages=unresolved,
        integrity_report=(
            document.integrity_report
            or build_document_integrity_report(
                document.page_count,
                document.pages,
                declared_page_count_verified=False,
            )
        ),
    )


@router.post(
    '/documents',
    response_model=DocumentSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
    description=(
        'Register one document. Metadata fields may be sent as multipart form fields '
        '(preferred) or as legacy query parameters. A field provided in both locations '
        'must have the same value; conflicting duplicates are rejected with 422.'
    ),
)
async def register_document(
    form: Annotated[DocumentRegistrationForm, Form(media_type='multipart/form-data')],
    query_fields: Annotated[DocumentRegistrationFields, Query()],
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> DocumentSummary:
    file = form.file
    metadata = merge_document_registration_fields(form, query_fields)
    corpus_id: str = metadata['corpus_id']
    group_id: str = metadata['group_id']
    chunk_min_characters: int = metadata['chunk_min_characters']
    chunk_max_characters: int = metadata['chunk_max_characters']
    chunk_overlap_characters: int = metadata['chunk_overlap_characters']
    require_corpus_scope(principal, corpus_id)
    require_graph_scope(principal, group_id)
    try:
        resolved_strategy_version = resolve_chunking_strategy_version(
            metadata['chunking_strategy_version']
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if chunk_min_characters + chunk_overlap_characters >= chunk_max_characters:
        raise HTTPException(
            status_code=422,
            detail='chunk_min_characters plus chunk_overlap_characters must be smaller than chunk_max_characters',
        )
    declared_size = getattr(file, 'size', None)
    if (
        isinstance(declared_size, int)
        and not isinstance(declared_size, bool)
        and declared_size > MAX_DOCUMENT_BYTES
    ):
        raise HTTPException(status_code=413, detail=DOCUMENT_UPLOAD_LIMIT_DETAIL)

    async with _registration_semaphore():
        staged: _StagedDocumentUpload | None = None
        published_path: Path | None = None
        try:
            staged = await _stage_document_upload(
                file, repository.storage_path, max_bytes=MAX_DOCUMENT_BYTES
            )
            raw_file_name = (file.filename or 'document').replace('\\', '/')
            file_name = Path(raw_file_name).name[:500]
            extension = Path(file_name).suffix.lower()
            supported_extensions = supported_document_extensions()
            if extension not in supported_extensions:
                supported_formats = ', '.join(
                    sorted(item.lstrip('.') for item in supported_extensions)
                )
                raise HTTPException(
                    status_code=415,
                    detail=f'supported formats are {supported_formats}',
                )

            document_id = str(uuid4())
            file_hash = staged.sha256
            scope = CorpusScope(corpus_id=corpus_id, group_id=group_id, display_name=corpus_id)
            pages: list[PageContent] = []
            source_blocks: list[DocumentSourceBlock]
            source_format: SourceFormat = 'pdf'
            text_encoding: str | None = None
            declared_page_count = 0
            if extension == '.pdf':
                if not has_pdf_header(staged.header):
                    raise HTTPException(
                        status_code=415, detail='file extension and PDF content do not match'
                    )
                parser_version = 'pymupdf-structure-v3'
                try:
                    pages, declared_page_count, source_blocks = await _await_owned_work(
                        run_in_threadpool(
                            _parse_staged_pdf,
                            staged.path,
                            document_id=document_id,
                        )
                    )
                except Exception as error:
                    response = _pdf_parser_error_response(error)
                    _log_document_parse_failure('pdf', error, response.status_code)
                    raise response from error
                content_type = 'application/pdf'
            else:
                try:
                    parsed_document = await _await_owned_work(
                        run_in_threadpool(
                            parse_text_document_file,
                            file_name,
                            staged.path,
                            document_id=document_id,
                        )
                    )
                except Exception as error:
                    response = _text_parser_error_response(error, staged.path)
                    _log_document_parse_failure('text', error, response.status_code)
                    raise response from error
                parser_version = parsed_document.parser_version
                source_blocks = list(parsed_document.source_blocks)
                content_type = parsed_document.content_type
                text_encoding = parsed_document.text_encoding
                source_format = parsed_document.source_format

            chunks = await _await_owned_work(
                run_in_threadpool(
                    chunk_source_blocks,
                    source_blocks,
                    scope=scope,
                    parser_version=parser_version,
                    max_characters=chunk_max_characters,
                    overlap_characters=chunk_overlap_characters,
                    min_characters=chunk_min_characters,
                    chunking_strategy_version=resolved_strategy_version,
                )
            )
            if not chunks and extension != '.pdf':
                raise HTTPException(status_code=422, detail='document contains no extractable text')
            storage_key = f'{document_id}{extension}'
            storage_path = repository.storage_path / storage_key
            _publish_staged_upload(staged, storage_path)
            published_path = storage_path
            manifest = DocumentManifest(
                document_id=document_id,
                file_name=file_name,
                file_sha256=file_hash,
                title=metadata['title'],
                author=metadata['author'],
                source_url=metadata['source_url'],
                authorization_note=metadata['authorization_note'],
                usage_note=metadata['usage_note'],
                source_format=source_format,
                content_type=content_type,
                text_encoding=text_encoding,
                parser_version=parser_version,
                chunking_strategy_version=resolved_strategy_version,
                page_count=declared_page_count,
                chunk_min_characters=chunk_min_characters,
                chunk_max_characters=chunk_max_characters,
                chunk_overlap_characters=chunk_overlap_characters,
                status='parsed',
            )
            document = StoredDocument(
                **manifest.model_dump(),
                corpus_id=corpus_id,
                group_id=group_id,
                storage_key=storage_key,
                pages=pages,
                source_blocks=source_blocks,
                chunks=chunks,
                integrity_report=build_document_integrity_report(
                    declared_page_count,
                    pages,
                    declared_page_count_verified=extension == '.pdf',
                ),
            )
            try:
                saved, created = repository.save(document)
            except DocumentScopeConflictError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            if not created:
                raise HTTPException(
                    status_code=409, detail=f'duplicate document: {saved.document_id}'
                )
            published_path = None
            return _summary(saved)
        finally:
            if staged is not None:
                staged.path.unlink(missing_ok=True)
            if published_path is not None:
                published_path.unlink(missing_ok=True)


@router.get('/documents/formats', response_model=DocumentFormatsResponse)
async def list_document_formats() -> DocumentFormatsResponse:
    return DocumentFormatsResponse(
        extensions=sorted(supported_document_extensions()),
        max_file_bytes=MAX_DOCUMENT_BYTES,
    )


@router.get('/documents', response_model=list[DocumentSummary])
async def list_documents(
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    corpus_id: str | None = Query(default=None, max_length=200),
    search: str | None = Query(default=None, max_length=200),
    limit: int | None = Query(default=None, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[DocumentSummary]:
    if corpus_id is not None:
        require_corpus_scope(principal, corpus_id)
    if principal.can_access_all_scopes:
        corpus_ids = None
        group_ids = None
    else:
        corpus_ids = set(principal.corpus_ids or set())
        group_ids = set(principal.graph_scopes or set())
        if not corpus_ids or not group_ids:
            return []
    summaries = repository.list_summaries(
        corpus_id,
        corpus_ids=corpus_ids,
        group_ids=group_ids,
        search=search.strip() if search else None,
        limit=limit,
        offset=offset,
    )
    return [DocumentSummary.model_validate(summary) for summary in summaries]


@router.get('/documents/{document_id}', response_model=DocumentResponse)
async def get_document(
    document_id: str, repository: DocumentStoreDep, principal: BusinessPrincipalDep
) -> DocumentResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    try:
        validate_document_source(
            document,
            requested_document_id=document_id,
            compute_snapshot=False,
        )
    except DocumentIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return DocumentResponse.from_stored(document)


@router.post('/documents/{document_id}/chunks/lookup', response_model=list[DocumentChunk])
async def get_document_chunks(
    document_id: str,
    request: DocumentChunkLookupRequest,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> list[DocumentChunk]:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id)
    matches_by_id: dict[str, list[DocumentChunk]] = {}
    for chunk in document.chunks:
        matches_by_id.setdefault(chunk.chunk_id, []).append(chunk)
    matches: list[list[DocumentChunk]] = []
    for chunk_id in request.chunk_ids:
        candidates = matches_by_id.get(chunk_id)
        if not candidates:
            raise HTTPException(status_code=404, detail='one or more document chunks not found')
        matches.append(candidates)
    chunks: list[DocumentChunk] = []
    for candidates in matches:
        if len(candidates) != 1:
            raise HTTPException(status_code=409, detail=CHUNK_INTEGRITY_ERROR)
        chunk = candidates[0]
        try:
            verify_document_chunk(document, chunk)
        except DocumentIntegrityError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        chunks.append(chunk)
    return chunks


@router.post(
    '/documents/{document_id}/chunk-preview',
    response_model=ChunkProfilePreview,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def preview_document_chunks(
    document_id: str,
    request: ChunkProfileRequest,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> ChunkProfilePreview:
    """Preview chunking against stored source blocks without persisting changes."""
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id, require_source_blocks=True)
    try:
        resolved_strategy_version = resolve_chunking_strategy_version(
            request.chunking_strategy_version,
            current=document.chunking_strategy_version,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    scope = CorpusScope(
        corpus_id=document.corpus_id,
        group_id=document.group_id,
        display_name=document.corpus_id,
    )
    chunks = await run_in_threadpool(
        chunk_source_blocks,
        document.source_blocks,
        scope=scope,
        parser_version=document.parser_version,
        max_characters=request.chunk_max_characters,
        overlap_characters=request.chunk_overlap_characters,
        min_characters=request.chunk_min_characters,
        chunking_strategy_version=resolved_strategy_version,
    )
    diagnostics = build_chunk_diagnostics(
        document.source_blocks,
        chunks,
        min_characters=request.chunk_min_characters,
        max_characters=request.chunk_max_characters,
        overlap_characters=request.chunk_overlap_characters,
    )
    source_digest = source_blocks_sha256(document.source_blocks)
    return ChunkProfilePreview(
        source_blocks_sha256=source_digest,
        preview_sha256=chunk_profile_preview_sha256(
            source_digest,
            chunk_min_characters=request.chunk_min_characters,
            chunk_max_characters=request.chunk_max_characters,
            chunk_overlap_characters=request.chunk_overlap_characters,
            current_chunk_min_characters=document.chunk_min_characters,
            current_chunk_max_characters=document.chunk_max_characters,
            current_chunk_overlap_characters=document.chunk_overlap_characters,
            current_chunking_strategy_version=document.chunking_strategy_version,
            proposed_chunking_strategy_version=resolved_strategy_version,
        ),
        chunk_min_characters=request.chunk_min_characters,
        chunk_max_characters=request.chunk_max_characters,
        chunk_overlap_characters=request.chunk_overlap_characters,
        effective_overlap_characters=effective_chunk_overlap(
            request.chunk_overlap_characters, request.chunk_max_characters
        ),
        chunking_strategy_version=resolved_strategy_version,
        chunks=chunks,
        diagnostics=diagnostics,
    )


@router.put(
    '/documents/{document_id}/chunk-profile',
    response_model=DocumentResponse,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def adopt_document_chunk_profile(
    document_id: str,
    request: AdoptChunkProfileRequest,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> DocumentResponse:
    """Adopt a previewed profile only if its exact source snapshot is still current."""
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id, require_source_blocks=True)
    try:
        adopted = await run_in_threadpool(
            repository.adopt_chunk_profile,
            document_id,
            chunk_min_characters=request.chunk_min_characters,
            chunk_max_characters=request.chunk_max_characters,
            chunk_overlap_characters=request.chunk_overlap_characters,
            chunking_strategy_version=request.chunking_strategy_version,
            expected_source_blocks_sha256=request.source_blocks_sha256,
            expected_preview_sha256=request.preview_sha256,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail='document not found') from error
    except DocumentChunkProfilePreconditionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return DocumentResponse.from_stored(adopted)


@router.get(
    '/documents/{document_id}/pages/{page_number}/image',
    description=(
        'Render one stored PDF page after enforcing the document scope. '
        'The optional region query parameter crops the render to one rectangle '
        'given as left,top,right,bottom fractions in [0,1] of the displayed page, '
        'with the origin at the top-left corner. Omit it for the full page.'
    ),
)
async def get_document_page_image(
    document_id: str,
    page_number: int,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    region: Annotated[
        str | None,
        Query(
            description=(
                'Optional crop rectangle: left,top,right,bottom normalized '
                'fractions of the displayed page.'
            )
        ),
    ] = None,
) -> Response:
    """Render one stored PDF page after enforcing the document's scope."""
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id)
    if document.source_format != 'pdf':
        raise HTTPException(status_code=404, detail='page images are only available for PDF files')
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=404, detail='PDF page not found')
    try:
        page_region = parse_page_region(region) if region is not None else None
    except PageRegionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    pdf_bytes = await _read_verified_pdf(repository, document)
    parser = PyMuPdfPageParser()
    try:
        if page_region is None:
            _, page_png, _ = await run_in_threadpool(parser.render_page, pdf_bytes, page_number)
        else:
            page_png = await run_in_threadpool(
                parser.render_page_region, pdf_bytes, page_number, page_region
            )
    except PageRegionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (IndexError, ValueError) as error:
        raise HTTPException(status_code=404, detail='PDF page not found') from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='PDF page rendering failed') from error
    return Response(
        content=page_png,
        media_type='image/png',
        headers={'Cache-Control': 'private, no-store'},
    )


@router.post(
    '/documents/{document_id}/pages/{page_number}/enrich',
    response_model=PageContent,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def enrich_document_page(
    document_id: str,
    page_number: int,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    admission: ModelCallAdmissionDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> PageContent:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id)
    if document.source_format != 'pdf':
        raise HTTPException(
            status_code=422, detail='page enrichment is only available for PDF files'
        )
    if document.ingest_status != 'not_started':
        raise HTTPException(
            status_code=409,
            detail='page enrichment is only allowed before graph ingestion starts',
        )
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=404, detail='PDF page not found')
    validate_idempotency_key_header(idempotency_key)

    settings = get_settings()
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for page enrichment')
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    request_hash = model_request_hash(
        'document_page_enrichment',
        {
            'document_id': document.document_id,
            'file_sha256': document.file_sha256,
            'parser_version': document.parser_version,
            'page_number': page_number,
            'model_id': provider_config.model_id,
            'provider_fingerprint': provider_config.fingerprint,
        },
    )
    try:
        ticket = admission.admit(
            actor_subject=principal.subject,
            operation='document_page_enrichment',
            request_hash=request_hash,
            resource_ref=f'document:{document.document_id}:page:{page_number}',
            idempotency_key=idempotency_key,
        )
    except ModelCallAdmissionError as error:
        status_code, detail, headers = admission_rejection(error)
        raise HTTPException(status_code=status_code, detail=detail, headers=headers) from error

    if isinstance(ticket, ModelCallReplay):
        replay_document = repository.get(document_id)
        if replay_document is None or page_number > replay_document.page_count:
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        replay_page = replay_document.pages[page_number - 1]
        if content_digest(replay_page.model_dump(mode='json')) != ticket.outcome:
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        return replay_page

    try:
        async with admission.hold_lease(ticket):
            pdf_bytes = await _read_verified_pdf(repository, document)
            try:
                parser = PyMuPdfPageParser()
                extracted_text, page_png, has_embedded_images = await _await_owned_work(
                    run_in_threadpool(parser.render_page, pdf_bytes, page_number)
                )
                result = await _await_owned_work(
                    run_in_threadpool(
                        OpenAICompatiblePageEnricher(
                            api_key=settings.openai_api_key,
                            base_url=settings.openai_base_url,
                            model_id=settings.model_name,
                        ).enrich,
                        document_id=document_id,
                        page_number=page_number,
                        extracted_text=extracted_text,
                        page_png=page_png,
                        has_embedded_images=has_embedded_images or not extracted_text.strip(),
                    )
                )
            except Exception as error:
                previous_page = document.pages[page_number - 1]
                failed_page = previous_page.model_copy(
                    update={
                        'ocr_status': (
                            'failed' if not previous_page.text else previous_page.ocr_status
                        ),
                        'image_status': (
                            'failed'
                            if previous_page.image_status == 'unresolved'
                            else previous_page.image_status
                        ),
                    }
                )
                with suppress(Exception):
                    _record_enrichment_failure(
                        repository=repository,
                        admission=admission,
                        ticket=ticket,
                        document=document,
                        page_number=page_number,
                        failed_page=failed_page,
                    )
                raise HTTPException(
                    status_code=502,
                    detail=f'page enrichment failed for page {page_number}; retry is available',
                ) from error
            try:
                updated, persisted, stored_page = _persist_enriched_page(
                    repository=repository,
                    admission=admission,
                    ticket=ticket,
                    document=document,
                    page_number=page_number,
                    result=result,
                )
            except RuntimeError as error:
                raise HTTPException(
                    status_code=409, detail='page changed; retry enrichment'
                ) from error
            return result if persisted else stored_page
    except BaseException:
        # The owned worker was joined before this point; release the ticket so a
        # cancellation or a failed settlement never leaks the slot.
        with suppress(Exception):
            admission.fail(ticket)
        raise


@router.post(
    '/documents/{document_id}/page-enrichment-jobs',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_page_enrichment_job(
    document_id: str,
    request: PageEnrichmentJobsRequest,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    settings: ZepEnvDep,
    queue: JobQueueDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> JobResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id)
    if document.source_format != 'pdf':
        raise HTTPException(
            status_code=422, detail='page enrichment is only available for PDF files'
        )
    if document.ingest_status != 'not_started':
        raise HTTPException(
            status_code=409,
            detail='page enrichment is only allowed before graph ingestion starts',
        )
    page_numbers = request.page_numbers
    if any(page_number > document.page_count for page_number in page_numbers):
        raise HTTPException(status_code=422, detail='page number is outside the document range')
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for page enrichment')
    validate_idempotency_key_header(idempotency_key)
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error

    request_fields = {
        'document_id': document.document_id,
        'graph_scope': document.group_id,
        'corpus_id': document.corpus_id,
        'page_numbers': page_numbers,
    }
    payload = {**request_fields, **provider_config.payload_fields()}
    if principal.user_id is not None:
        payload['actor_user_id'] = principal.user_id
    request_identity_payload = {
        **request_fields,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
    }

    def guard_page_overlap(connection: sqlite3.Connection, request_hash: str) -> None:
        """Reject a batch that overlaps other active enrichment for this document.

        An empty selection means "every page that still needs enrichment", so it covers
        the whole document while active. Malformed stored selections are treated the
        same conservative way. Disjoint batches, as sent by the frontend, stay allowed.
        """
        requested_pages = set(page_numbers)
        active_rows = connection.execute(
            'SELECT payload FROM business_jobs WHERE job_type = ? AND status IN (?, ?, ?)',
            ('page_enrichment', 'queued', 'running', 'retry_wait'),
        ).fetchall()
        for row in active_rows:
            try:
                active_payload = json.loads(row['payload'])
            except (TypeError, ValueError):
                continue
            if (
                not isinstance(active_payload, dict)
                or active_payload.get('document_id') != document.document_id
            ):
                continue
            active_pages = active_payload.get('page_numbers')
            if not isinstance(active_pages, list):
                active_pages = []
            normalized_active = {
                page_number
                for page_number in active_pages
                if isinstance(page_number, int) and not isinstance(page_number, bool)
            }
            if not requested_pages or not normalized_active or requested_pages & normalized_active:
                raise ActiveResourceOverlapError()

    try:
        job = queue.enqueue(
            'page_enrichment',
            payload,
            idempotency_key=idempotency_key,
            resource_key=page_enrichment_resource_key(document.document_id, page_numbers),
            quota_actor=principal.subject,
            request_identity_payload=request_identity_payload,
            pre_insert_guard=guard_page_overlap,
        )
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ActiveResourceConflictError as error:
        raise HTTPException(
            status_code=409, detail=PAGE_ENRICHMENT_ACTIVE_CONFLICT_DETAIL
        ) from error
    except ActiveResourceOverlapError as error:
        raise HTTPException(status_code=409, detail=PAGE_ENRICHMENT_OVERLAP_DETAIL) from error
    except QueueCapacityExceededError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ActorQuotaExceededError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    return job_response(job, document_id=document.document_id)


@dataclass
class _PageEnrichmentOutcome:
    page_number: int
    state: Literal['completed', 'failed', 'skipped']
    expected_page: PageContent | None = None
    page: PageContent | None = None


async def enrich_document_pages_work(
    document_id: str,
    page_numbers: list[int],
    repository: DocumentStore,
    *,
    model_id: str,
    api_key: str,
    base_url: str | None,
    job_id: str,
    lease_token: str,
    page_concurrency: int = 2,
    check_cancelled: Callable[[], None],
    on_progress: Callable[[str, int, dict[str, Any] | None], None],
) -> dict[str, Any]:
    if (
        isinstance(page_concurrency, bool)
        or not isinstance(page_concurrency, int)
        or not 1 <= page_concurrency <= MAX_PAGE_ENRICHMENT_CONCURRENCY
    ):
        raise ValueError(
            f'page_concurrency must be between 1 and {MAX_PAGE_ENRICHMENT_CONCURRENCY}'
        )
    document = repository.get(document_id)
    if document is None:
        raise ValueError('document not found')
    _require_matching_document_id(document, document_id)
    if document.ingest_status != 'not_started':
        raise ValueError('page enrichment is only allowed before graph ingestion starts')
    selected_pages = page_numbers or [
        page.page_number for page in document.pages if page_needs_enrichment(page)
    ]
    if any(page_number < 1 or page_number > document.page_count for page_number in selected_pages):
        raise ValueError('page number is outside the document range')

    try:
        pdf_bytes = await _await_owned_work(
            run_in_threadpool(_read_verified_pdf_bytes, repository, document)
        )
    except (_StoredPdfMissingError, _StoredPdfIntegrityError) as error:
        raise ValueError(str(error)) from error
    parser = PyMuPdfPageParser()
    enricher = OpenAICompatiblePageEnricher(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
    )
    total = len(selected_pages)

    async def process_page(page_number: int) -> _PageEnrichmentOutcome:
        check_cancelled()
        current_document = repository.get(document_id)
        if current_document is None or current_document.ingest_status != 'not_started':
            raise ValueError('document is unavailable for page enrichment')
        _require_matching_document_id(current_document, document_id)
        previous_page = current_document.pages[page_number - 1]
        if not page_needs_enrichment(previous_page):
            return _PageEnrichmentOutcome(page_number=page_number, state='skipped')

        try:
            extracted_text, page_png, has_embedded_images = await _await_owned_work(
                run_in_threadpool(parser.render_page, pdf_bytes, page_number)
            )
            check_cancelled()
            result = await _await_owned_work(
                run_in_threadpool(
                    enricher.enrich,
                    document_id=document_id,
                    page_number=page_number,
                    extracted_text=extracted_text,
                    page_png=page_png,
                    has_embedded_images=has_embedded_images or not extracted_text.strip(),
                )
            )
            if result.document_id != document_id or result.page_number != page_number:
                raise ValueError('vision result does not match the requested document page')
            if result.enrichment_model_id != model_id:
                raise ValueError('vision result is missing configured model provenance')
            check_cancelled()
        except (JobCancelledError, LeaseLostError):
            raise
        except Exception:
            check_cancelled()
            failed_page = previous_page.model_copy(
                update={
                    'ocr_status': (
                        'failed' if not previous_page.text.strip() else previous_page.ocr_status
                    ),
                    'image_status': (
                        'failed'
                        if previous_page.image_status in {'unresolved', 'failed'}
                        else previous_page.image_status
                    ),
                }
            )
            return _PageEnrichmentOutcome(
                page_number=page_number,
                state='failed',
                expected_page=previous_page,
                page=failed_page,
            )
        return _PageEnrichmentOutcome(
            page_number=page_number,
            state='completed',
            expected_page=previous_page,
            page=result,
        )

    results: list[tuple[int, str]] = []
    completed_count = 0

    for batch_start in range(0, total, PAGE_ENRICHMENT_PERSIST_BATCH_SIZE):
        batch_pages = selected_pages[batch_start : batch_start + PAGE_ENRICHMENT_PERSIST_BATCH_SIZE]
        batch_results: list[_PageEnrichmentOutcome] = []
        next_page_index = 0

        async def process_batch_pages(
            pages: list[int], outcomes: list[_PageEnrichmentOutcome]
        ) -> None:
            nonlocal next_page_index
            while next_page_index < len(pages):
                page_number = pages[next_page_index]
                next_page_index += 1
                outcomes.append(await process_page(page_number))

        tasks = [
            asyncio.create_task(process_batch_pages(batch_pages, batch_results))
            for _ in range(min(page_concurrency, len(batch_pages)))
        ]
        try:
            if tasks:
                await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            # Each page task owns its thread-pool calls through _await_owned_work, so
            # cancelling it waits for an already-running native render or SDK call
            # instead of releasing the coroutine while the thread still runs. This local
            # drain is intentionally unbounded; the worker's bounded supervisor drain
            # retains the whole task subtree when it cannot stop in time.
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        updates = [
            (outcome.expected_page, outcome.page)
            for outcome in batch_results
            if outcome.state in {'completed', 'failed'}
            and outcome.expected_page is not None
            and outcome.page is not None
        ]
        if updates:
            check_cancelled()
            _, persisted_page_numbers = repository.update_pages_for_job(
                document_id=document_id,
                updates=updates,
                job_id=job_id,
                lease_token=lease_token,
            )
            persisted = set(persisted_page_numbers)
            for outcome in batch_results:
                if (
                    outcome.state in {'completed', 'failed'}
                    and outcome.page_number not in persisted
                ):
                    outcome.state = 'skipped'

        for outcome in batch_results:
            results.append((outcome.page_number, outcome.state))
            completed_count += 1
            on_progress(
                'page_enrichment',
                max(1, completed_count * 99 // max(total, 1)),
                {
                    'page_number': outcome.page_number,
                    'page_index': completed_count,
                    'page_count': total,
                    'page_status': outcome.state,
                },
            )

    processed = sorted(page for page, state in results if state == 'completed')
    skipped = sorted(page for page, state in results if state == 'skipped')
    failed = sorted(page for page, state in results if state == 'failed')

    if failed:
        failed_text = ','.join(str(page_number) for page_number in failed)
        raise RuntimeError(f'page enrichment failed for pages {failed_text}')
    check_cancelled()
    on_progress(
        'completed',
        99,
        {
            'processed_pages': len(processed),
            'skipped_pages': len(skipped),
            'page_count': total,
            'count_scope': 'current_attempt',
        },
    )
    return {
        'processed_pages': processed,
        'skipped_pages': skipped,
        'failed_pages': failed,
        'count_scope': 'current_attempt',
    }


@router.post(
    '/documents/{document_id}/ingest',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def ingest_document(
    document_id: str,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    settings: ZepEnvDep,
    queue: JobQueueDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
    allow_unresolved_pages: bool = Query(default=False),
) -> JobResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    _ensure_matching_document_id(document, document_id, require_source_blocks=True)
    if not document.chunks:
        raise HTTPException(status_code=422, detail='document has no extractable text chunks')
    integrity_report = _summary(document).integrity_report
    if not integrity_report.structure_complete:
        raise HTTPException(
            status_code=409,
            detail=(
                'document source structure is incomplete '
                f'(missing pages: {integrity_report.missing_pages}); '
                're-parse the document before ingestion'
            ),
        )
    unresolved = _summary(document).unresolved_pages
    if unresolved and not allow_unresolved_pages:
        raise HTTPException(
            status_code=409,
            detail=(
                f'{len(unresolved)} pages still need OCR or image review; enrich them first or '
                'explicitly set allow_unresolved_pages=true to ingest extracted text only'
            ),
        )
    try:
        source_snapshot_sha256 = validate_document_source(
            document,
            requested_document_id=document_id,
        )
    except DocumentIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    assert source_snapshot_sha256 is not None
    extraction_profile_snapshot = repository.get_graph_extraction_profile_snapshot(
        document.group_id
    )
    payload = {
        'document_id': document.document_id,
        'allow_unresolved_pages': allow_unresolved_pages,
        'graph_scope': document.group_id,
        'corpus_id': document.corpus_id,
        'actor': principal.subject,
        'source_snapshot_sha256': source_snapshot_sha256,
        'embedding_profile_id': sha256(
            (
                f'{settings.embedding_base_url or "fastembed-local"}\n'
                f'{settings.embedding_model_id or settings.graphiti_embedding_model}\n'
                f'{EMBEDDING_DIM}'
            ).encode()
        ).hexdigest(),
        'graph_extraction_profile': extraction_profile_snapshot,
    }
    if principal.user_id is not None:
        payload['actor_user_id'] = principal.user_id
    # The persisted account id is execution authorization, not request identity:
    # an idempotency key accepted before the upgrade still replays this request.
    request_identity_payload = {
        key: value for key, value in payload.items() if key != 'actor_user_id'
    }

    def pin_extraction_profile(connection: sqlite3.Connection) -> None:
        try:
            repository.claim_graph_extraction_profile(
                group_id=document.group_id,
                version=extraction_profile_snapshot['version'],
                profile_hash=extraction_profile_snapshot['sha256'],
                connection=connection,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    validate_idempotency_key_header(idempotency_key)
    try:
        job = queue.enqueue(
            'document_ingest',
            payload,
            idempotency_key=idempotency_key,
            resource_key=document_ingest_resource_key(document.document_id),
            quota_actor=principal.subject,
            request_identity_payload=request_identity_payload,
            transaction_hook=pin_extraction_profile,
        )
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ActiveResourceConflictError as error:
        raise HTTPException(status_code=409, detail=INGEST_ACTIVE_CONFLICT_DETAIL) from error
    except QueueCapacityExceededError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ActorQuotaExceededError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    return job_response(job, document_id=document.document_id)


async def ingest_document_work(
    document_id: str,
    repository: DocumentStore,
    graphiti: ZepGraphiti,
    *,
    allow_unresolved_pages: bool,
    expected_embedding_profile_id: str | None = None,
    expected_graph_extraction_profile: dict[str, Any] | None = None,
    expected_source_snapshot_sha256: object = MISSING_SOURCE_SNAPSHOT,
    ingestion_job_id: str | None = None,
    ingestion_lease_token: str | None = None,
    check_cancelled: Callable[[], None] | None = None,
    on_progress: Callable[[str, int, dict[str, Any] | None], None] | None = None,
) -> DocumentSummary | DocumentIngestionResult:
    document = repository.get(document_id)
    if document is None:
        raise _ingestion_work_error(INGEST_DOCUMENT_NOT_FOUND, document_id=document_id)
    try:
        validate_document_source(
            document,
            requested_document_id=document_id,
            expected_source_snapshot_sha256=expected_source_snapshot_sha256,
            compute_snapshot=expected_source_snapshot_sha256 is not MISSING_SOURCE_SNAPSHOT,
        )
    except DocumentIntegrityError as error:
        if isinstance(error, DocumentSourceSnapshotMismatchError):
            code = INGEST_SOURCE_SNAPSHOT_MISMATCH
        elif isinstance(error, DocumentSourceSnapshotFormatError):
            code = INGEST_SOURCE_SNAPSHOT_INVALID
        else:
            code = INGEST_SOURCE_INTEGRITY_FAILED
        raise _ingestion_work_error(code, document_id=document_id) from error
    if document.ingest_status == 'completed':
        return DocumentIngestionResult(
            **_summary(document).model_dump(),
            chunks_ingested=0,
            chunks_skipped=len(document.chunks),
            entity_count=0,
            relationship_count=0,
        )

    settings = get_settings()
    embedding_model_id = settings.embedding_model_id or settings.graphiti_embedding_model
    embedding_endpoint = settings.embedding_base_url or 'fastembed-local'
    embedding_profile_id = sha256(
        f'{embedding_endpoint}\n{embedding_model_id}\n{EMBEDDING_DIM}'.encode()
    ).hexdigest()
    if (
        expected_embedding_profile_id is not None
        and embedding_profile_id != expected_embedding_profile_id
    ):
        raise _ingestion_work_error(
            INGEST_EMBEDDING_CONFIG_CHANGED,
            document_id=document.document_id,
        )
    try:
        await validate_graph_embedding_dimension(
            graphiti, document.group_id, expected_dimension=EMBEDDING_DIM
        )
    except ValueError as error:
        raise _ingestion_work_error(
            INGEST_VECTOR_DIMENSION_MISMATCH,
            document_id=document.document_id,
        ) from error
    try:
        repository.claim_embedding_profile(
            group_id=document.group_id,
            profile_id=embedding_profile_id,
            model_id=embedding_model_id,
            dimension=EMBEDDING_DIM,
        )
    except ValueError as error:
        raise _ingestion_work_error(
            INGEST_EMBEDDING_PROFILE_CONFLICT,
            document_id=document.document_id,
        ) from error

    extraction_snapshot = (
        expected_graph_extraction_profile
        if expected_graph_extraction_profile is not None
        else repository.get_graph_extraction_profile_snapshot(document.group_id)
    )
    try:
        profile_payload = extraction_snapshot.get('profile')
        if profile_payload is None:
            extraction_profile = None
        elif isinstance(profile_payload, dict):
            extraction_profile = GraphExtractionProfile.model_validate(profile_payload)
        else:
            raise ValueError('graph extraction profile snapshot payload is invalid')
        expected_hash = extraction_snapshot.get('sha256')
        if not isinstance(expected_hash, str):
            raise ValueError('graph extraction profile snapshot has no hash')
        calculated_hash = (
            profile_sha256(extraction_profile)
            if extraction_profile is not None
            else DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
        )
        if calculated_hash != expected_hash:
            raise ValueError('graph extraction profile snapshot hash does not match its payload')
        version = extraction_snapshot.get('version')
        if version is not None and (type(version) is not int or version < 1):
            raise ValueError('graph extraction profile snapshot version is invalid')
        repository.claim_graph_extraction_profile(
            group_id=document.group_id,
            version=version,
            profile_hash=expected_hash,
        )
    except ValueError as error:
        raise _ingestion_work_error(
            INGEST_EXTRACTION_PROFILE_INVALID,
            document_id=document.document_id,
        ) from error

    try:
        claimed = repository.claim_ingestion(
            document_id,
            allow_unresolved_pages=allow_unresolved_pages,
            job_id=ingestion_job_id,
            lease_token=ingestion_lease_token,
            expected_source_snapshot_sha256=expected_source_snapshot_sha256,
        )
    except DocumentIngestionPreconditionError as error:
        code = INGEST_NO_CHUNKS if error.status_code == 422 else INGEST_DOCUMENT_NOT_READY
        raise _ingestion_work_error(
            code,
            document_id=document.document_id,
            status_code=error.status_code,
        ) from error
    except ValueError as error:
        code = (
            INGEST_DOCUMENT_IN_PROGRESS
            if 'already in progress' in str(error)
            else INGEST_DOCUMENT_NOT_READY
        )
        raise _ingestion_work_error(code, document_id=document.document_id) from error
    if claimed is None:
        raise _ingestion_work_error(INGEST_DOCUMENT_NOT_FOUND, document_id=document_id)
    if claimed.ingest_status == 'completed':
        return DocumentIngestionResult(
            **_summary(claimed).model_dump(),
            chunks_ingested=0,
            chunks_skipped=len(claimed.chunks),
            entity_count=0,
            relationship_count=0,
        )
    document = claimed
    failed_chunk: DocumentChunk | None = None
    failed_chunk_index = 0
    chunks_ingested = 0
    chunks_skipped = 0
    entity_count = 0
    relationship_count = 0
    try:
        total_chunks = len(document.chunks)
        if on_progress:
            on_progress(
                'ingesting',
                5,
                {
                    'completed_chunks': 0,
                    'total_chunks': total_chunks,
                    'chunks_ingested': 0,
                    'chunks_skipped': 0,
                    'entity_count': 0,
                    'relationship_count': 0,
                    'count_scope': 'current_attempt',
                },
            )
        for index, chunk in enumerate(document.chunks):
            if check_cancelled:
                check_cancelled()
            failed_chunk = chunk
            failed_chunk_index = index
            chunk_result = await ingest_document_chunk(
                graphiti,
                document,
                chunk,
                ingestion_job_id=ingestion_job_id,
                extraction_profile=extraction_profile,
                extraction_profile_version=version,
                extraction_profile_hash=expected_hash,
            )
            if chunk_result is None:
                chunks_skipped += 1
                chunk_status = 'skipped_already_ingested'
                chunk_entity_count = 0
                chunk_relationship_count = 0
            else:
                chunks_ingested += 1
                chunk_status = 'ingested'
                chunk_entity_count = chunk_result[1]
                chunk_relationship_count = chunk_result[2]
                entity_count += chunk_entity_count
                relationship_count += chunk_relationship_count
            if on_progress:
                on_progress(
                    'ingesting',
                    min(95, 5 + int((index + 1) * 90 / total_chunks)),
                    {
                        'completed_chunks': index + 1,
                        'total_chunks': total_chunks,
                        'chunks_ingested': chunks_ingested,
                        'chunks_skipped': chunks_skipped,
                        'entity_count': entity_count,
                        'relationship_count': relationship_count,
                        'count_scope': 'current_attempt',
                        'chunk_id': chunk.chunk_id,
                        'chunk_status': chunk_status,
                        'page_start': chunk.page_start,
                        'page_end': chunk.page_end,
                        'section_path': list(chunk.section_path),
                        'source_locators': [
                            locator.model_dump(mode='json') for locator in chunk.source_locators
                        ],
                        'chunk_entity_count': chunk_entity_count,
                        'chunk_relationship_count': chunk_relationship_count,
                    },
                )
    except JobCancelledError:
        repository.set_ingest_status(
            document_id,
            'failed',
            'Ingestion cancelled by user',
            expected_job_id=ingestion_job_id,
            expected_lease_token=ingestion_lease_token,
            allow_cancelled_lease=True,
        )
        raise
    except LeaseLostError:
        raise
    except Exception as error:
        diagnostic = classify_ingestion_failure(
            error,
            document_id=document_id,
            chunk=failed_chunk,
            phase=getattr(error, 'ingestion_phase', None),
        )
        if on_progress and failed_chunk is not None:
            try:
                on_progress(
                    'ingestion_chunk_failed',
                    min(95, 5 + int(failed_chunk_index * 90 / len(document.chunks))),
                    {
                        'completed_chunks': chunks_ingested + chunks_skipped,
                        'total_chunks': len(document.chunks),
                        'chunks_ingested': chunks_ingested,
                        'chunks_skipped': chunks_skipped,
                        'entity_count': entity_count,
                        'relationship_count': relationship_count,
                        'count_scope': 'current_attempt',
                        'chunk_id': failed_chunk.chunk_id,
                        'chunk_status': 'failed',
                        'page_start': failed_chunk.page_start,
                        'page_end': failed_chunk.page_end,
                        'failure_type': type(error).__name__,
                        **(diagnostic.event_detail() or {}),
                    },
                )
            except (JobCancelledError, LeaseLostError):
                raise
            except Exception:
                logger.exception('could not persist failed chunk progress for %s', document_id)
        if isinstance(error, ValidationError):
            try:
                issue_summaries = []
                for issue in error.errors(include_input=False)[:8]:
                    path_parts = issue.get('loc', ())
                    safe_path = '.'.join(
                        str(part)
                        for part in path_parts
                        if isinstance(part, str | int)
                        and re.fullmatch(r'[A-Za-z0-9_-]{1,40}', str(part))
                    )
                    issue_summaries.append(f'{issue.get("type", "unknown")}@{safe_path or "root"}')
                issue_codes = ','.join(issue_summaries)
            except Exception:
                issue_codes = 'unavailable'
        else:
            issue_codes = ''
        logger.error(
            'Graphiti ingestion failed for document %s in graph scope %s: %s '
            'at chunk %s (pages %s-%s, HTTP %s, validation codes %s, error code %s)',
            document_id,
            document.group_id,
            type(error).__name__,
            failed_chunk.chunk_id if failed_chunk else 'unknown',
            failed_chunk.page_start if failed_chunk else 'unknown',
            failed_chunk.page_end if failed_chunk else 'unknown',
            getattr(error, 'status_code', None),
            issue_codes,
            diagnostic.code,
        )
        detail = diagnostic.public_message()
        repository.set_ingest_status(
            document_id,
            'failed',
            detail,
            diagnostic=diagnostic,
            expected_job_id=ingestion_job_id,
            expected_lease_token=ingestion_lease_token,
        )
        raise IngestionWorkError(diagnostic, headers=retry_after_headers(error)) from None
    ingested = repository.set_ingest_status(
        document_id,
        'completed',
        expected_job_id=ingestion_job_id,
        expected_lease_token=ingestion_lease_token,
    )
    if ingested is None:
        if ingestion_job_id is not None and ingestion_lease_token is not None:
            raise LeaseLostError('document ingestion attempt no longer owns its lease')
        ingested = document
    if on_progress:
        on_progress(
            'completed',
            100,
            {
                'completed_chunks': len(document.chunks),
                'total_chunks': len(document.chunks),
                'chunks_ingested': chunks_ingested,
                'chunks_skipped': chunks_skipped,
                'entity_count': entity_count,
                'relationship_count': relationship_count,
                'count_scope': 'current_attempt',
            },
        )
    return DocumentIngestionResult(
        **_summary(ingested or document).model_dump(),
        chunks_ingested=chunks_ingested,
        chunks_skipped=chunks_skipped,
        entity_count=entity_count,
        relationship_count=relationship_count,
    )
