"""HTTP-free document ingestion work executed by the business queue worker.

The documents router keeps transport concerns: request validation, queue
admission, document registration and read APIs. This module owns the queued
ingestion workflow and its sanitized diagnostic carrier so the worker never
imports the HTTP adapter.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from hashlib import sha256
from typing import Any, Literal

from business_core.documents import (
    DocumentChunk,
    DocumentIntegrityReport,
    build_document_integrity_report,
)
from graphiti_core.embedder.client import EMBEDDING_DIM
from pydantic import BaseModel, Field, ValidationError

from graph_service.business.document_integrity import (
    MISSING_SOURCE_SNAPSHOT,
    DocumentIntegrityError,
    DocumentSourceSnapshotFormatError,
    DocumentSourceSnapshotMismatchError,
    validate_document_source,
)
from graph_service.business.document_store import (
    DocumentIngestionPreconditionError,
    DocumentStore,
    StoredDocument,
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
from graph_service.business.jobs import JobCancelledError, LeaseLostError
from graph_service.business.secret_provider import redacting_logger, safe_error_type_name
from graph_service.config import get_settings
from graph_service.zep_graphiti import ZepGraphiti

logger = redacting_logger(__name__)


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


class DocumentIngestionResult(DocumentSummary):
    chunks_ingested: int
    chunks_skipped: int
    entity_count: int
    relationship_count: int
    count_scope: Literal['current_attempt'] = 'current_attempt'


class IngestionWorkError(Exception):
    """A queued ingestion failure carrying its sanitized public diagnostic.

    The worker reads the diagnostic for retryability and public error text. The
    documents HTTP adapter owns the mapping to a fixed HTTP status and detail.
    """

    def __init__(
        self,
        diagnostic: IngestionDiagnostic,
        *,
        status_code: int | None = None,
        retry_after_headers: dict[str, str] | None = None,
    ) -> None:
        self.ingestion_diagnostic = diagnostic
        self.status_code = status_code or ingestion_http_status(diagnostic)
        self.detail = diagnostic.public_message()
        self.retry_after_headers = retry_after_headers
        self.headers = retry_after_headers
        super().__init__(self.detail)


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
                        'failure_type': safe_error_type_name(error),
                        **(diagnostic.event_detail() or {}),
                    },
                )
            except (JobCancelledError, LeaseLostError):
                raise
            except Exception as progress_error:
                logger.warning(
                    'could not persist failed chunk progress for %s (error_type=%s)',
                    document_id,
                    safe_error_type_name(progress_error),
                )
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
            safe_error_type_name(error),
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
        raise IngestionWorkError(
            diagnostic, retry_after_headers=retry_after_headers(error)
        ) from None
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
