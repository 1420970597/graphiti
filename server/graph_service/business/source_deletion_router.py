"""HTTP routes for document-specific deletion intake requests.

The durable state machine lives in :mod:`graph_service.business.source_deletion`.
These routes only authenticate, authorize the document scope, validate the
current stored source and map bounded domain outcomes to fixed HTTP errors.
They never delete files, graph rows or exports, never start a worker and never
change the source export policy.
"""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from graph_service.business.api_dependencies import BusinessRepositoryDep
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import StoredDocument
from graph_service.business.source_deletion import (
    DELETION_REQUEST_MAX_REASON_LENGTH,
    DocumentDeletionConflictError,
    DocumentDeletionError,
    DocumentDeletionNotFoundError,
    DocumentDeletionRequestReceipt,
    DocumentDeletionRequestView,
    DocumentDeletionSnapshot,
    DocumentDeletionSourceStaleError,
    create_document_deletion_request,
    read_document_deletion_view,
    source_intake_summary,
)

DELETION_REQUEST_ROLES = ('data_admin', 'system_admin')
DELETION_REQUEST_PATH_PATTERN = re.compile(r'^/api/v1/documents/[^/]+/deletion-request$')
INVALID_DELETION_REQUEST_DETAIL = 'invalid deletion request'
DELETION_DOCUMENT_NOT_FOUND_DETAIL = 'document not found'


def is_document_deletion_request_path(path: str) -> bool:
    """Whether an HTTP path is the document deletion intake endpoint."""

    return bool(DELETION_REQUEST_PATH_PATTERN.fullmatch(path or ''))


class DocumentDeletionRequestCreate(BaseModel):
    """Admin-authored request: current immutable source version plus bounded reason."""

    model_config = ConfigDict(extra='forbid')

    source_snapshot_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    reason: str = Field(min_length=1, max_length=DELETION_REQUEST_MAX_REASON_LENGTH)

    @field_validator('reason', mode='before')
    @classmethod
    def normalize_reason(cls, value: object) -> str:
        # Trim first so the 2000-character bound applies to the stored text,
        # then reject empty or NUL-bearing reasons at the same boundary.
        if not isinstance(value, str):
            raise ValueError('reason must be a string')
        normalized = value.strip()
        if not normalized:
            raise ValueError('reason must be non-empty')
        if '\x00' in normalized:
            raise ValueError('reason must not contain NUL characters')
        try:
            normalized.encode('utf-8')
        except UnicodeEncodeError as error:
            raise ValueError('reason must be valid Unicode text') from error
        return normalized


router = APIRouter(
    prefix='/api/v1', tags=['documents'], dependencies=[Depends(get_business_principal)]
)


def _require_document_scope(document: StoredDocument, principal: BusinessPrincipal) -> None:
    """The one corpus/graph scope check shared by the read and intake paths."""

    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)


def _read_persisted_document(
    document_id: str, repository: BusinessRepositoryDep
) -> DocumentDeletionSnapshot:
    """Read the shared persisted row, mapping bounded failures to fixed HTTP errors.

    The shared business database is authoritative for both methods: a document
    that exists only in a separate document store gets the documented 404, and
    a malformed or inconsistent shared payload gets the sanitized 409, instead
    of an unhandled store or SQL error.
    """

    try:
        persisted = read_document_deletion_view(repository, document_id)
    except DocumentDeletionConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if persisted is None:
        raise HTTPException(status_code=404, detail=DELETION_DOCUMENT_NOT_FOUND_DETAIL)
    return persisted


def _stable_principal_id(principal: BusinessPrincipal) -> str:
    if not principal.user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business session is invalid or expired',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    return principal.user_id


@router.get(
    '/documents/{document_id}/deletion-request',
    response_model=DocumentDeletionRequestView,
)
async def get_document_deletion_request(
    document_id: Annotated[str, Path(min_length=1, max_length=200)],
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DocumentDeletionRequestView:
    """Return authorized document status and whether a pending request matches it.

    The document row and the pending request are read from the shared business
    database in one snapshot, then scope-authorized and validated exactly like
    the POST path before anything is projected.
    """

    persisted = _read_persisted_document(document_id, repository)
    _require_document_scope(persisted.document, principal)
    document = persisted.document
    can_manage = bool(principal.roles.intersection(DELETION_REQUEST_ROLES))
    return DocumentDeletionRequestView(
        document_id=document.document_id,
        document_status=document.status,
        ingest_status=document.ingest_status,
        source_summary=source_intake_summary(document),
        current_source_snapshot_sha256=(
            persisted.current_source_snapshot_sha256 if can_manage else None
        ),
        request=persisted.request,
    )


@router.post(
    '/documents/{document_id}/deletion-request',
    response_model=DocumentDeletionRequestReceipt,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(*DELETION_REQUEST_ROLES))],
)
async def create_document_deletion_request_route(
    document_id: Annotated[str, Path(min_length=1, max_length=200)],
    request: DocumentDeletionRequestCreate,
    response: Response,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DocumentDeletionRequestReceipt:
    """Record a pending intake request; an exact same-actor retry replays it."""

    requested_by_user_id = _stable_principal_id(principal)
    try:
        receipt, created = create_document_deletion_request(
            repository,
            document_id=document_id,
            expected_source_snapshot_sha256=request.source_snapshot_sha256,
            reason=request.reason,
            requested_by=principal.subject,
            requested_by_user_id=requested_by_user_id,
            authorize=lambda document: _require_document_scope(document, principal),
        )
    except DocumentDeletionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DocumentDeletionSourceStaleError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except DocumentDeletionConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except DocumentDeletionError as error:
        raise HTTPException(status_code=422, detail=INVALID_DELETION_REQUEST_DETAIL) from error
    if not created:
        response.status_code = status.HTTP_200_OK
    return receipt
