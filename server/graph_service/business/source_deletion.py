"""Durable document-specific deletion requests (source lifecycle intake only).

This module records a pending request to delete processed copies of one
document.  It never removes files, graph rows, exports, jobs or samples, never
starts a worker and never changes the source export policy.  Review, approved
execution, retention policies, graph retirement and actual copy deletion are
explicitly outside this first runtime stage.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.document_integrity import (
    DocumentIntegrityError,
    validate_document_source,
)
from graph_service.business.document_store import StoredDocument
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

DOCUMENT_DELETION_REQUEST_TABLE = 'document_deletion_requests'
DELETION_REQUEST_MAX_REASON_LENGTH = 2_000
DELETION_REQUEST_PENDING = 'pending'
DELETION_DOWNSTREAM_IMPACT = 'unassessed'

STALE_DOCUMENT_SOURCE_ERROR = (
    'document source changed; reload the document before requesting deletion'
)
DELETION_REQUEST_CONFLICT_ERROR = (
    'a different deletion request is already pending for this document'
)
DELETION_DOCUMENT_CONFLICT_ERROR = (
    'stored document is inconsistent; reload the document before requesting deletion'
)
DELETION_DOCUMENT_NOT_FOUND_ERROR = 'document not found'

_CREATE_DELETION_REQUEST_SCHEMA = (
    f"""
    CREATE TABLE IF NOT EXISTS {DOCUMENT_DELETION_REQUEST_TABLE} (
        request_id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL,
        corpus_id TEXT NOT NULL,
        group_id TEXT NOT NULL,
        source_snapshot_sha256 TEXT NOT NULL,
        reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
        reason_sha256 TEXT NOT NULL,
        requested_by TEXT NOT NULL CHECK (length(trim(requested_by)) > 0),
        requested_by_user_id TEXT NOT NULL CHECK (length(trim(requested_by_user_id)) > 0),
        status TEXT NOT NULL CHECK (status IN ('pending')),
        page_count INTEGER NOT NULL CHECK (page_count >= 0),
        source_block_count INTEGER NOT NULL CHECK (source_block_count >= 0),
        chunk_count INTEGER NOT NULL CHECK (chunk_count >= 0),
        created_at TEXT NOT NULL
    )
    """,
    f"""
    CREATE UNIQUE INDEX IF NOT EXISTS {DOCUMENT_DELETION_REQUEST_TABLE}_pending
        ON {DOCUMENT_DELETION_REQUEST_TABLE}(document_id)
        WHERE status = 'pending'
    """,
    f"""
    CREATE INDEX IF NOT EXISTS {DOCUMENT_DELETION_REQUEST_TABLE}_document
        ON {DOCUMENT_DELETION_REQUEST_TABLE}(document_id, created_at DESC, request_id DESC)
    """,
)


class DocumentDeletionError(ValueError):
    """Base class for bounded deletion intake failures."""


class DocumentDeletionNotFoundError(DocumentDeletionError):
    """The persisted document row no longer exists."""


class DocumentDeletionSourceStaleError(DocumentDeletionError):
    """The submitted source snapshot is not the current stored source."""


class DocumentDeletionConflictError(DocumentDeletionError):
    """A pending request or persisted document identity conflicts."""


class SourceIntakeSummary(BaseModel):
    """Only counts of stored page, source-block and chunk records."""

    model_config = ConfigDict(extra='forbid')

    page_count: int = Field(ge=0)
    source_block_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)


class DocumentDeletionRequestReceipt(BaseModel):
    """Immutable receipt returned for a validated pending request."""

    model_config = ConfigDict(extra='forbid')

    request_id: str
    document_id: str
    status: Literal['pending']
    requested_at: str
    requested_by_user_id: str
    source_snapshot_sha256: str
    page_count: int = Field(ge=0)
    source_block_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    downstream_impact: Literal['unassessed'] = DELETION_DOWNSTREAM_IMPACT


class DocumentDeletionRequestStatus(BaseModel):
    """Reader-facing request summary without reason or requester identity."""

    model_config = ConfigDict(extra='forbid')

    request_id: str
    status: Literal['pending']
    requested_at: str
    source_matches_current: bool
    downstream_impact: Literal['unassessed'] = DELETION_DOWNSTREAM_IMPACT


class DocumentDeletionRequestView(BaseModel):
    """Authorized document status plus the pending request matched to its source."""

    model_config = ConfigDict(extra='forbid')

    document_id: str
    document_status: str
    ingest_status: str
    source_summary: SourceIntakeSummary
    current_source_snapshot_sha256: str | None = None
    request: DocumentDeletionRequestStatus | None = None


class DocumentDeletionSnapshot(NamedTuple):
    """One consistent read of a persisted document and its pending request."""

    document: StoredDocument
    current_source_snapshot_sha256: str
    request: DocumentDeletionRequestStatus | None


def _table_exists(
    connection: sqlite3.Connection, name: str = DOCUMENT_DELETION_REQUEST_TABLE
) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _create_schema(connection: sqlite3.Connection) -> None:
    for statement in _CREATE_DELETION_REQUEST_SCHEMA:
        connection.execute(statement)


def ensure_source_deletion_schema(repository: BusinessRepository) -> None:
    """Create the deletion intake table without disturbing an existing database."""

    connection = repository._connection
    with repository._lock:
        started_transaction = not connection.in_transaction
        if started_transaction:
            connection.execute('BEGIN IMMEDIATE')
        try:
            _create_schema(connection)
            if started_transaction:
                connection.commit()
        except BaseException:
            if started_transaction and connection.in_transaction:
                connection.rollback()
            raise


def source_intake_summary(document: StoredDocument) -> SourceIntakeSummary:
    """Report only counts of already-stored page, block and chunk records."""

    return SourceIntakeSummary(
        page_count=len(document.pages),
        source_block_count=len(document.source_blocks),
        chunk_count=len(document.chunks),
    )


def current_source_snapshot(document: StoredDocument, *, document_id: str) -> str:
    """Validate one stored document and return its immutable source version."""

    snapshot = validate_document_source(document, requested_document_id=document_id)
    if snapshot is None:  # pragma: no cover - compute_snapshot defaults to True
        raise DocumentIntegrityError(DELETION_DOCUMENT_CONFLICT_ERROR)
    return snapshot


def _normalize_reason(reason: str) -> str:
    if not isinstance(reason, str):
        raise DocumentDeletionError('reason must be a string')
    normalized = reason.strip()
    if not normalized:
        raise DocumentDeletionError('reason must be non-empty')
    if '\x00' in normalized:
        raise DocumentDeletionError('reason must not contain NUL characters')
    try:
        normalized.encode('utf-8')
    except UnicodeEncodeError as error:
        raise DocumentDeletionError('reason must be valid Unicode text') from error
    if len(normalized) > DELETION_REQUEST_MAX_REASON_LENGTH:
        raise DocumentDeletionError(
            f'reason must be at most {DELETION_REQUEST_MAX_REASON_LENGTH} characters'
        )
    return normalized


def _reason_sha256(reason: str) -> str:
    return hashlib.sha256(reason.encode('utf-8')).hexdigest()


def _receipt_from_row(row: sqlite3.Row) -> DocumentDeletionRequestReceipt:
    return DocumentDeletionRequestReceipt(
        request_id=row['request_id'],
        document_id=row['document_id'],
        status=row['status'],
        requested_at=row['created_at'],
        requested_by_user_id=row['requested_by_user_id'],
        source_snapshot_sha256=row['source_snapshot_sha256'],
        page_count=row['page_count'],
        source_block_count=row['source_block_count'],
        chunk_count=row['chunk_count'],
        downstream_impact=DELETION_DOWNSTREAM_IMPACT,
    )


def _request_status_from_row(
    row: sqlite3.Row,
    document: StoredDocument,
    *,
    current_source_snapshot_sha256: str,
) -> DocumentDeletionRequestStatus:
    source_matches_current = (
        row['document_id'] == document.document_id
        and row['corpus_id'] == document.corpus_id
        and row['group_id'] == document.group_id
        and row['source_snapshot_sha256'] == current_source_snapshot_sha256
    )
    return DocumentDeletionRequestStatus(
        request_id=row['request_id'],
        status=row['status'],
        requested_at=row['created_at'],
        source_matches_current=source_matches_current,
        downstream_impact=DELETION_DOWNSTREAM_IMPACT,
    )


def read_document_deletion_request(
    repository: BusinessRepository,
    document: StoredDocument,
    *,
    current_source_snapshot_sha256: str,
) -> DocumentDeletionRequestStatus | None:
    """Read the pending request read-only, matching it against the current source.

    A legacy database without the intake table simply has no request; this
    helper never creates or migrates a table.
    """

    connection = repository._connection
    with repository._lock:
        if not _table_exists(connection):
            return None
        row = connection.execute(
            'SELECT request_id, document_id, corpus_id, group_id, status, '
            'source_snapshot_sha256, created_at '
            f'FROM {DOCUMENT_DELETION_REQUEST_TABLE} '
            "WHERE document_id = ? AND status = 'pending' "
            'ORDER BY created_at DESC, request_id DESC LIMIT 1',
            (document.document_id,),
        ).fetchone()
    if row is None:
        return None
    return _request_status_from_row(
        row,
        document,
        current_source_snapshot_sha256=current_source_snapshot_sha256,
    )


_DOCUMENT_COLUMNS_SQL = (
    'd.document_id AS stored_document_id, d.corpus_id AS stored_corpus_id, '
    'd.group_id AS stored_group_id, d.file_sha256 AS stored_file_sha256, '
    'd.payload AS stored_payload'
)
_REQUEST_COLUMNS_SQL = (
    'r.request_id, r.document_id, r.corpus_id, r.group_id, r.status, '
    'r.source_snapshot_sha256, r.created_at'
)


def _read_persisted_document_snapshot(
    connection: sqlite3.Connection, document_id: str, *, include_request: bool
) -> DocumentDeletionSnapshot | None:
    """Read, validate and snapshot one persisted row in the caller's transaction.

    The caller holds the repository lock and an open transaction, so the
    document row and (when requested) its pending request come from one SQLite
    snapshot. A shared database without the document table simply has no such
    document; malformed or inconsistent rows raise the fixed conflict error
    without echoing stored content.
    """

    if not _table_exists(connection, 'business_documents'):
        return None
    has_request_columns = include_request and _table_exists(connection)
    if has_request_columns:
        row = connection.execute(
            f'SELECT {_DOCUMENT_COLUMNS_SQL}, {_REQUEST_COLUMNS_SQL} '
            'FROM business_documents d '
            f'LEFT JOIN {DOCUMENT_DELETION_REQUEST_TABLE} r '
            "ON r.document_id = d.document_id AND r.status = 'pending' "
            'WHERE d.document_id = ?',
            (document_id,),
        ).fetchone()
    else:
        row = connection.execute(
            f'SELECT {_DOCUMENT_COLUMNS_SQL} FROM business_documents d WHERE d.document_id = ?',
            (document_id,),
        ).fetchone()
    if row is None:
        return None
    try:
        document = StoredDocument.model_validate_json(row['stored_payload'])
    except ValueError as error:
        raise DocumentDeletionConflictError(DELETION_DOCUMENT_CONFLICT_ERROR) from error
    if (
        document.document_id != row['stored_document_id']
        or document.corpus_id != row['stored_corpus_id']
        or document.group_id != row['stored_group_id']
        or document.file_sha256 != row['stored_file_sha256']
    ):
        raise DocumentDeletionConflictError(DELETION_DOCUMENT_CONFLICT_ERROR)
    try:
        snapshot = current_source_snapshot(document, document_id=document_id)
    except DocumentIntegrityError as error:
        raise DocumentDeletionConflictError(DELETION_DOCUMENT_CONFLICT_ERROR) from error
    request = (
        _request_status_from_row(row, document, current_source_snapshot_sha256=snapshot)
        if has_request_columns and row['request_id'] is not None
        else None
    )
    return DocumentDeletionSnapshot(
        document=document,
        current_source_snapshot_sha256=snapshot,
        request=request,
    )


def read_document_deletion_view(
    repository: BusinessRepository, document_id: str
) -> DocumentDeletionSnapshot | None:
    """Read the persisted document and its pending request in one snapshot.

    The document row, its identity columns and the pending request are read
    with a single query (or two sequential reads inside one read transaction
    for a legacy database without the intake table) so a concurrent OCR, chunk
    adoption or request insert on the shared production SQLite database can
    never produce a mixed projection.  Persisted identity consistency and
    source validation match the POST path; callers apply scope authorization
    to the returned document.
    """

    if not isinstance(document_id, str) or not document_id:
        raise DocumentDeletionError('document_id must be non-empty')
    connection = repository._connection
    with repository._lock:
        started_transaction = not connection.in_transaction
        if started_transaction:
            connection.execute('BEGIN')
        try:
            persisted = _read_persisted_document_snapshot(
                connection, document_id, include_request=True
            )
            if started_transaction:
                connection.commit()
        except BaseException:
            if started_transaction and connection.in_transaction:
                connection.rollback()
            raise
    return persisted


def create_document_deletion_request(
    repository: BusinessRepository,
    *,
    document_id: str,
    expected_source_snapshot_sha256: str,
    reason: str,
    requested_by: str,
    requested_by_user_id: str,
    authorize: Callable[[StoredDocument], None] | None = None,
) -> tuple[DocumentDeletionRequestReceipt, bool]:
    """Record one pending intake request, returning ``(receipt, created)``.

    The persisted document identity, payload scope, current source snapshot,
    pending-request lookup and the append-only audit entry are all checked or
    written inside one ``BEGIN IMMEDIATE`` transaction on the repository
    connection.  ``authorize`` runs inside that transaction on the validated
    persisted document, before any stale/duplicate decision or write, so scope
    checks share the same row and snapshot as the mutation; any exception rolls
    the whole transaction back.  A failure while writing the audit entry rolls
    the whole transaction back as well.  The caller's free-text reason is kept
    only on the request row (for future review), never in the audit details or
    logs.
    """

    if not isinstance(document_id, str) or not document_id:
        raise DocumentDeletionError('document_id must be non-empty')
    if (
        not isinstance(expected_source_snapshot_sha256, str)
        or len(expected_source_snapshot_sha256) != 64
        or any(character not in '0123456789abcdef' for character in expected_source_snapshot_sha256)
    ):
        raise DocumentDeletionError('source snapshot must be a lowercase SHA-256 digest')
    normalized_reason = _normalize_reason(reason)
    if not isinstance(requested_by, str) or not requested_by.strip():
        raise DocumentDeletionError('requested_by must be non-empty')
    if not isinstance(requested_by_user_id, str) or not requested_by_user_id.strip():
        raise DocumentDeletionError('requested_by_user_id must be non-empty')
    reason_sha256 = _reason_sha256(normalized_reason)

    connection = repository._connection
    with repository._lock:
        connection.execute('BEGIN IMMEDIATE')
        try:
            _create_schema(connection)
            persisted = _read_persisted_document_snapshot(
                connection, document_id, include_request=False
            )
            if persisted is None:
                raise DocumentDeletionNotFoundError(DELETION_DOCUMENT_NOT_FOUND_ERROR)
            document = persisted.document
            if authorize is not None:
                authorize(document)
            snapshot = persisted.current_source_snapshot_sha256
            if snapshot != expected_source_snapshot_sha256:
                raise DocumentDeletionSourceStaleError(STALE_DOCUMENT_SOURCE_ERROR)

            existing = connection.execute(
                f'SELECT * FROM {DOCUMENT_DELETION_REQUEST_TABLE} '
                "WHERE document_id = ? AND status = 'pending'",
                (document_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing['source_snapshot_sha256'] == snapshot
                    and existing['requested_by_user_id'] == requested_by_user_id
                    and existing['reason_sha256'] == reason_sha256
                ):
                    connection.commit()
                    return _receipt_from_row(existing), False
                raise DocumentDeletionConflictError(DELETION_REQUEST_CONFLICT_ERROR)

            intake = source_intake_summary(document)
            request_id = str(uuid4())
            requested_at = utc_now().isoformat()
            connection.execute(
                f'INSERT INTO {DOCUMENT_DELETION_REQUEST_TABLE} '
                '(request_id, document_id, corpus_id, group_id, source_snapshot_sha256, '
                'reason, reason_sha256, requested_by, requested_by_user_id, status, '
                'page_count, source_block_count, chunk_count, created_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    request_id,
                    document.document_id,
                    document.corpus_id,
                    document.group_id,
                    snapshot,
                    normalized_reason,
                    reason_sha256,
                    requested_by,
                    requested_by_user_id,
                    DELETION_REQUEST_PENDING,
                    intake.page_count,
                    intake.source_block_count,
                    intake.chunk_count,
                    requested_at,
                ),
            )
            repository.record_audit(
                actor=requested_by,
                action='document_deletion_requested',
                object_ref=request_id,
                method='POST',
                status_code=201,
                commit=False,
                details={
                    'document_id': document.document_id,
                    'request_id': request_id,
                    'requested_by_user_id': requested_by_user_id,
                    'source_snapshot_sha256': snapshot,
                    'page_count': intake.page_count,
                    'source_block_count': intake.source_block_count,
                    'chunk_count': intake.chunk_count,
                    'reason_sha256': reason_sha256,
                    'reason_length': len(normalized_reason),
                    'downstream_impact': DELETION_DOWNSTREAM_IMPACT,
                },
            )
            connection.commit()
            return DocumentDeletionRequestReceipt(
                request_id=request_id,
                document_id=document.document_id,
                status=DELETION_REQUEST_PENDING,
                requested_at=requested_at,
                requested_by_user_id=requested_by_user_id,
                source_snapshot_sha256=snapshot,
                page_count=intake.page_count,
                source_block_count=intake.source_block_count,
                chunk_count=intake.chunk_count,
                downstream_impact=DELETION_DOWNSTREAM_IMPACT,
            ), True
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
