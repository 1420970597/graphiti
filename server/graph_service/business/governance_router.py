"""Authenticated read-only source/usage and deletion-status disclosure API."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.governance import (
    GovernanceResourceType,
    GovernanceStatusConflictError,
    GovernanceStatusList,
    list_governance_status,
)
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.source_policy import get_source_export_policy

router = APIRouter(
    prefix='/api/v1',
    tags=['governance'],
    dependencies=[Depends(get_business_principal)],
)


@router.get('/governance/status', response_model=GovernanceStatusList)
async def get_governance_status(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    resource_type: Annotated[GovernanceResourceType | None, Query()] = None,
    corpus_id: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> GovernanceStatusList:
    """List authorized source/usage declarations and tracked deletion status.

    Requested corpus and graph filters are authorized before any row is read;
    resources outside the caller's scope are filtered out before pagination.
    The response never includes private reasons, actors, file paths or content.
    """

    if corpus_id is not None:
        require_corpus_scope(principal, corpus_id)
    if graph_scope is not None:
        require_graph_scope(principal, graph_scope)
    try:
        return list_governance_status(
            repository,
            document_store,
            roles={role.value for role in principal.roles},
            can_access_all_scopes=principal.can_access_all_scopes,
            corpus_ids=principal.corpus_ids,
            graph_scopes=principal.graph_scopes,
            requested_resource_type=resource_type,
            requested_corpus_id=corpus_id,
            requested_graph_scope=graph_scope,
            limit=limit,
            offset=offset,
            export_enabled_for_document=lambda document_id: get_source_export_policy(
                repository, document_id
            ).export_enabled,
        )
    except GovernanceStatusConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
