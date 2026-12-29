from __future__ import annotations

from typing import Annotated, Any, Literal, NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    BusinessRole,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.decision_chains import (
    DecisionChain,
    DecisionChainCreate,
    DecisionChainValidationError,
    DecisionChainVersionConflictError,
    accept_decision_chain,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_correction_dependencies_visible,
    decision_chain_eligible_for_generation,
    get_decision_chain,
    get_decision_chain_review_history,
    get_decision_chain_versions,
    invalidate_decision_chain_review,
    list_decision_chains,
    merge_decision_chain,
    reject_decision_chain,
    restore_decision_chain,
    split_decision_chain,
    validate_decision_chain_graph_scope,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.router import BusinessRepositoryDep

router = APIRouter(prefix='/api/v1', tags=['decision-chains'], dependencies=[Depends(get_business_principal)])


class DecisionChainReviewRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    action: Literal['accept', 'reject']
    note: str = Field(default='', max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def require_note_for_reject(self):
        if self.action == 'reject' and not self.note.strip():
            raise ValueError('a review note is required for rejection')
        return self


class DecisionChainInvalidateRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    reason: str = Field(min_length=1, max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def require_nonblank_reason(self):
        if not self.reason.strip():
            raise ValueError('reason must be nonblank')
        return self


class DecisionChainSplitRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    step_id: str = Field(min_length=1, max_length=200)
    reason: str = Field(default='split', min_length=1, max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def require_nonblank_reason(self):
        if not self.reason.strip():
            raise ValueError('reason must be nonblank')
        return self


class DecisionChainMergeRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    other_chain_id: UUID
    reason: str = Field(default='merge', min_length=1, max_length=4000)
    expected_version: int = Field(ge=1)
    other_expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def require_nonblank_reason(self):
        if not self.reason.strip():
            raise ValueError('reason must be nonblank')
        return self


class DecisionChainRestoreRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    target_version: int | None = Field(default=None, ge=1)
    reason: str = Field(default='restored', min_length=1, max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def require_nonblank_reason(self):
        if not self.reason.strip():
            raise ValueError('reason must be nonblank')
        return self


_DECISION_CHAIN_WRITE_FAILED = 'decision chain could not be persisted'


def _validate_graph_scope_query(
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> str:
    try:
        return validate_decision_chain_graph_scope(graph_scope)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


GraphScopeQuery = Annotated[str, Depends(_validate_graph_scope_query)]


def _chain_to_dict(chain: DecisionChain) -> dict[str, Any]:
    return chain.model_dump(mode='json')


def _raise_decision_chain_write_error(error: Exception) -> NoReturn:
    """Preserve explicit domain errors as 409s and sanitize all other failures."""

    if isinstance(error, DecisionChainVersionConflictError | DecisionChainValidationError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    raise HTTPException(status_code=500, detail=_DECISION_CHAIN_WRITE_FAILED) from error


def _require_chain(repository, chain_id, graph_scope):
    chain = get_decision_chain(repository, chain_id, graph_scope=graph_scope)
    if chain is None:
        raise HTTPException(status_code=404, detail='decision chain not found')
    return chain


def _chain_visible(chain, repository, document_store, principal, graph_scope) -> bool:
    allowed = None if principal.can_access_all_scopes else (principal.corpus_ids or set())
    return bool(
        decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed,
        )
    )


def _require_visible_chain(repository, chain_id, graph_scope, document_store, principal):
    chain = _require_chain(repository, chain_id, graph_scope)
    if not _chain_visible(chain, repository, document_store, principal, graph_scope):
        raise HTTPException(status_code=404, detail='decision chain not found')
    return chain


@router.get('/decision-chains')
async def list_decision_chains_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    try:
        chains = list_decision_chains(repository, graph_scope=graph_scope)
    except Exception as error:
        raise HTTPException(status_code=503, detail='decision chains unavailable') from error
    visible = [
        chain
        for chain in chains
        if _chain_visible(chain, repository, document_store, principal, graph_scope)
    ]
    return [_chain_to_dict(c) for c in visible]


@router.post('/decision-chains')
async def create_decision_chain_endpoint(
    request: DecisionChainCreate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
) -> dict[str, Any]:
    require_graph_scope(principal, request.graph_scope)
    allowed = None if principal.can_access_all_scopes else (principal.corpus_ids or set())
    if not decision_chain_correction_dependencies_visible(
        request,
        repository=repository,
        document_store=document_store,
        graph_scope=request.graph_scope,
        allowed_corpus_ids=allowed,
    ):
        raise HTTPException(status_code=404, detail='decision chain not found')
    if not principal.roles.intersection({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}):
        raise HTTPException(status_code=403, detail='insufficient business role')
    try:
        chain = create_decision_chain(repository, request, actor=principal.subject)
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(chain)


@router.get('/decision-chains/{chain_id}')
async def get_decision_chain_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    if version is not None:
        v = get_decision_chain(repository, chain_id, version, graph_scope=graph_scope)
        if v is None or not _chain_visible(v, repository, document_store, principal, graph_scope):
            raise HTTPException(status_code=404, detail='decision chain version not found')
        return _chain_to_dict(v)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    return _chain_to_dict(chain)


@router.get('/decision-chains/{chain_id}/versions')
async def list_decision_chain_versions_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    versions = get_decision_chain_versions(repository, chain_id, graph_scope=graph_scope)
    visible = [
        version
        for version in versions
        if _chain_visible(version, repository, document_store, principal, graph_scope)
    ]
    return [_chain_to_dict(v) for v in visible]


@router.get('/decision-chains/{chain_id}/history', dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))])
async def get_decision_chain_history_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else (principal.corpus_ids or set())
    versions = get_decision_chain_review_history(
        repository,
        chain_id,
        graph_scope=graph_scope,
        document_store=document_store,
        allowed_corpus_ids=allowed,
    )
    visible = [
        version
        for version in versions
        if _chain_visible(version, repository, document_store, principal, graph_scope)
    ]
    return [_chain_to_dict(v) for v in visible]


@router.post('/decision-chains/{chain_id}/versions')
async def create_decision_chain_version_endpoint(
    chain_id: UUID,
    request: DecisionChainCreate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
    expected_version: Annotated[int, Query(ge=1)],
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    allowed = None if principal.can_access_all_scopes else (principal.corpus_ids or set())
    if not decision_chain_correction_dependencies_visible(
        request,
        repository=repository,
        document_store=document_store,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    ):
        raise HTTPException(status_code=404, detail='decision chain not found')
    if not principal.roles.intersection({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}):
        raise HTTPException(status_code=403, detail='insufficient business role')
    try:
        new = create_decision_chain_version(
            repository,
            chain_id,
            request,
            expected_version=expected_version,
            actor=principal.subject,
        )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(new)


@router.post('/decision-chains/{chain_id}/review', dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))])
async def review_decision_chain_endpoint(
    chain_id: UUID,
    request: DecisionChainReviewRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    try:
        if request.action == 'accept':
            new = accept_decision_chain(
                repository,
                chain,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
            )
        else:
            new = reject_decision_chain(
                repository,
                chain,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
            )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(new)


@router.post('/decision-chains/{chain_id}/invalidate', dependencies=[Depends(require_roles('data_admin', 'system_admin'))])
async def invalidate_decision_chain_endpoint(
    chain_id: UUID,
    request: DecisionChainInvalidateRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    try:
        new = invalidate_decision_chain_review(
            repository,
            chain,
            reason=request.reason.strip(),
            actor=principal.subject,
            expected_version=request.expected_version,
        )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(new)


@router.get('/decision-chains/{chain_id}/eligible')
async def decision_chain_eligible_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> dict[str, bool]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    return {'eligible': bool(decision_chain_eligible_for_generation(chain))}


@router.post('/decision-chains/{chain_id}/split', dependencies=[Depends(require_roles('data_admin', 'system_admin'))])
async def split_decision_chain_endpoint(
    chain_id: UUID,
    request: DecisionChainSplitRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    try:
        chains = split_decision_chain(
            repository,
            chain,
            step_id=request.step_id,
            actor=principal.subject,
            reason=request.reason.strip(),
            expected_version=request.expected_version,
        )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    visible = [c for c in chains if _chain_visible(c, repository, document_store, principal, graph_scope)]
    return [_chain_to_dict(c) for c in visible]


@router.post('/decision-chains/{chain_id}/merge', dependencies=[Depends(require_roles('data_admin', 'system_admin'))])
async def merge_decision_chain_endpoint(
    chain_id: UUID,
    request: DecisionChainMergeRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    other = get_decision_chain(
        repository,
        request.other_chain_id,
        graph_scope=graph_scope,
    )
    if other is None or not _chain_visible(other, repository, document_store, principal, graph_scope):
        raise HTTPException(status_code=404, detail='decision chain not found')
    try:
        new = merge_decision_chain(
            repository,
            chain,
            other_chain=other,
            actor=principal.subject,
            reason=request.reason.strip(),
            expected_version=request.expected_version,
            other_expected_version=request.other_expected_version,
        )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(new)


@router.post('/decision-chains/{chain_id}/restore')
async def restore_decision_chain_endpoint(
    chain_id: UUID,
    request: DecisionChainRestoreRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    if request.target_version is None:
        versions = get_decision_chain_versions(
            repository, chain.chain_id, graph_scope=graph_scope, allow_cross_scope=True
        )
        target = versions[0] if versions else None
    else:
        target = get_decision_chain(
            repository,
            chain.chain_id,
            request.target_version,
            graph_scope=graph_scope,
            allow_cross_scope=True,
        )
    if target is None or not _chain_visible(target, repository, document_store, principal, graph_scope):
        raise HTTPException(status_code=404, detail='decision chain not found')
    if not principal.roles.intersection({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}):
        raise HTTPException(status_code=403, detail='insufficient business role')
    try:
        new = restore_decision_chain(
            repository,
            chain,
            target_version=request.target_version,
            actor=principal.subject,
            reason=request.reason.strip(),
            expected_version=request.expected_version,
        )
    except Exception as error:
        _raise_decision_chain_write_error(error)
    return _chain_to_dict(new)
