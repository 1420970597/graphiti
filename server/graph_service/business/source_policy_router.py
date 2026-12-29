"""HTTP routes for document source export policies."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graph_service.business.api_dependencies import (
    BusinessRepositoryDep,
    DocumentStoreDep,
)
from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import StoredDocument
from graph_service.business.source_policy import (
    SourceExportPolicy,
    SourceExportPolicyUpdate,
    get_source_export_policy,
    set_source_export_policy,
)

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


@router.get('/documents/{document_id}/export-policy', response_model=SourceExportPolicy)
async def get_document_export_policy(
    document_id: str,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> SourceExportPolicy:
    _require_document_scope(document_id, document_store, principal)
    return get_source_export_policy(repository, document_id)


@router.put(
    '/documents/{document_id}/export-policy',
    response_model=SourceExportPolicy,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def update_document_export_policy(
    document_id: str,
    request: SourceExportPolicyUpdate,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> SourceExportPolicy:
    _require_document_scope(document_id, document_store, principal)
    try:
        return set_source_export_policy(
            repository,
            document_id,
            export_enabled=request.export_enabled,
            reason=request.reason,
            actor=principal.subject,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
