"""HTTP routes for document-specific deletion intake requests.

The durable state machine lives in :mod:`graph_service.business.source_deletion`.
These routes only authenticate, authorize the document scope, validate the
current stored source and map bounded domain outcomes to fixed HTTP errors.
They never delete files, graph rows or exports, never start a worker and never
change the source export policy.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_integrity import (
    DocumentIntegrityError,
    validate_document_source,
)
from graph_service.business.document_store import StoredDocument
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.source_deletion import (
    DELETION_REQUEST_MAX_REASON_LENGTH,
    DocumentDeletionConflictError,
    DocumentDeletionError,
    DocumentDeletionNotFoundError,
    DocumentDeletionRequestReceipt,
    DocumentDeletionRequestView,
    DocumentDeletionSourceStaleError,
    create_document_deletion_request,
    read_document_deletion_request,
)

DELETION_REQUEST_ROLES = ('data_admin', 'system_admin')
DOCUMENT_IDENTITY_ERROR = 'stored document identity does not match the requested document'


class DocumentDeletionRequestCreate(BaseModel):
    """Admin-authored request: current immutable source version plus bounded reason."""

    model_config = ConfigDict(extra='forbid')

    source_snapshot_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    reason: str = Field(min_length=1, max_length=DELETION_REQUEST_MAX_REASON_LENGTH)

    @field_validator('reason')
    @classmethod
    def require_nonempty_reason(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError('reason must be non-empty')
        return normalized


router = APIRouter(
    prefix='/api/v1', tags=['documents'], dependencies=[Depends(get_business_principal)]
)


def _require_document_scope(
    document_id: str, document_store: DocumentStoreDep, principal: BusinessPrincipalDep
) -> StoredDocument:
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    return document


def _stable_principal_id(principal: BusinessPrincipal) -> str:
    if not principal.user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business session is invalid or expired',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    return principal.user_id


def _validated_source_snapshot(document: StoredDocument, document_id: str) -> str:
    try:
        snapshot = validate_document_source(document, requested_document_id=document_id)
    except DocumentIntegrityError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if snapshot is None:  # pragma: no cover - compute_snapshot defaults to True
        raise HTTPException(status_code=409, detail=DOCUMENT_IDENTITY_ERROR)
    return snapshot


@router.get(
    '/documents/{document_id}/deletion-request',
    response_model=DocumentDeletionRequestView,
)
async def get_document_deletion_request(
    document_id: Annotated[str, Path(min_length=1, max_length=200)],
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DocumentDeletionRequestView:
    """Return authorized document status and whether a pending request matches it."""

    document = _require_document_scope(document_id, document_store, principal)
    current_snapshot = _validated_source_snapshot(document, document_id)
    request = read_document_deletion_request(
        repository,
        document,
        current_source_snapshot_sha256=current_snapshot,
    )
    can_manage = bool(principal.roles.intersection(DELETION_REQUEST_ROLES))
    return DocumentDeletionRequestView(
        document_id=document.document_id,
        document_status=document.status,
        ingest_status=document.ingest_status,
        current_source_snapshot_sha256=current_snapshot if can_manage else None,
        request=request,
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
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DocumentDeletionRequestReceipt:
    """Record a pending intake request; an exact same-actor retry replays it."""

    _require_document_scope(document_id, document_store, principal)
    requested_by_user_id = _stable_principal_id(principal)
    try:
        receipt, created = create_document_deletion_request(
            repository,
            document_id=document_id,
            expected_source_snapshot_sha256=request.source_snapshot_sha256,
            reason=request.reason,
            requested_by=principal.subject,
            requested_by_user_id=requested_by_user_id,
        )
    except DocumentDeletionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DocumentDeletionSourceStaleError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except DocumentDeletionConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except DocumentDeletionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if not created:
        response.status_code = status.HTTP_200_OK
    return receipt
