from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.chain_rubrics import (
    DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION,
    ChainRubric,
    ChainRubricConflictError,
    ChainRubricNotFoundError,
    ChainRubricValidationError,
    ChainRubricVersionConflictError,
    accept_chain_rubric,
    create_chain_rubric,
    create_chain_rubric_version,
    derive_chain_rubric,
    get_chain_rubric,
    get_chain_rubric_versions,
    invalidate_chain_rubric_review,
    list_decision_chain_rubrics,
    reject_chain_rubric,
)
from graph_service.business.decision_chains import (
    decision_chain_correction_dependencies_visible,
    decision_chain_eligible_for_generation,
    decision_chain_visible_document_ids,
    get_decision_chain,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.router import BusinessRepositoryDep

router = APIRouter(
    prefix='/api/v1', tags=['chain-rubrics'], dependencies=[Depends(get_business_principal)]
)

CHAIN_RUBRIC_DERIVATION_INVALID_DETAIL = 'chain rubric derivation request is invalid'
CHAIN_RUBRIC_VERSION_CONFLICT_DERIVE_DETAIL = 'chain rubric changed; reload before retrying'
CHAIN_RUBRIC_VERSION_CONFLICT_REVIEW_DETAIL = 'chain rubric changed; reload before reviewing'
CHAIN_RUBRIC_VERSION_CONFLICT_INVALIDATE_DETAIL = 'chain rubric changed; reload before invalidating'
CHAIN_RUBRIC_NOT_FOUND_DETAIL = 'chain rubric not found'
CHAIN_RUBRIC_CONFLICT_DETAIL = 'chain rubric conflict'
CHAIN_RUBRIC_REVIEW_CONFLICT_DETAIL = 'chain rubric review conflict'
CHAIN_RUBRIC_INVALIDATION_CONFLICT_DETAIL = 'chain rubric invalidation conflict'
CHAIN_RUBRIC_REVIEW_INVALID_DETAIL = 'chain rubric review request is invalid'
CHAIN_RUBRIC_INVALIDATION_INVALID_DETAIL = 'chain rubric invalidation request is invalid'


class ChainRubricDeriveRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    decision_chain_version: int | None = Field(default=None, ge=1)
    config_version: str = Field(
        default=DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION, min_length=1, max_length=100
    )
    task_goals: list[str] = Field(default_factory=list, max_length=20)
    rubric_id: UUID | None = None
    expected_version: int | None = Field(default=None, ge=1)

    @field_validator('task_goals')
    @classmethod
    def validate_task_goals(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for goal in value:
            if not goal.strip():
                raise ValueError('task_goals entries must be nonblank strings')
            if len(goal.strip()) > 2000:
                raise ValueError('task_goals entries must be at most 2000 characters')
            normalized.append(goal.strip())
        if len(set(normalized)) != len(normalized):
            raise ValueError('task_goals entries must be unique')
        return normalized

    @model_validator(mode='after')
    def validate_versioning_request(self) -> ChainRubricDeriveRequest:
        if self.rubric_id is None and self.expected_version is not None:
            raise ValueError('expected_version requires rubric_id')
        if self.rubric_id is not None and self.expected_version is None:
            raise ValueError('creating a rubric version requires expected_version')
        return self


class ChainRubricReviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    action: str = Field(pattern=r'^(accept|reject)$')
    note: str = Field(default='', max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def validate_review_note(self) -> ChainRubricReviewRequest:
        if self.action == 'reject' and not self.note.strip():
            raise ValueError('a review note is required for rejection')
        return self


class ChainRubricInvalidateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    reason: str = Field(min_length=1, max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def validate_reason(self) -> ChainRubricInvalidateRequest:
        if not self.reason.strip():
            raise ValueError('reason must be nonblank')
        return self


def _chain_visible(chain, document_store, principal, graph_scope: str) -> bool:
    allowed = None if principal.can_access_all_scopes else (principal.corpus_ids or set())
    return bool(
        decision_chain_correction_dependencies_visible(
            chain,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed,
        )
    )


def _require_visible_chain(repository, chain_id, graph_scope, document_store, principal):
    chain = get_decision_chain(repository, chain_id, graph_scope=graph_scope)
    if chain is None or not _chain_visible(chain, document_store, principal, graph_scope):
        raise HTTPException(status_code=404, detail='decision chain not found')
    return chain


def _chain_corpus_scope(chain, document_store) -> list[str]:
    corpus_ids: set[str] = set()
    for document_id in sorted(decision_chain_visible_document_ids(chain)):
        document = document_store.get(document_id)
        if document is None:
            raise HTTPException(
                status_code=409, detail='decision chain evidence document is unavailable'
            )
        if getattr(document, 'group_id', None) != chain.graph_scope:
            raise HTTPException(
                status_code=409, detail='decision chain evidence document scope mismatch'
            )
        corpus_id = getattr(document, 'corpus_id', None)
        if not isinstance(corpus_id, str) or not corpus_id.strip():
            raise HTTPException(
                status_code=409, detail='decision chain evidence document has no corpus scope'
            )
        corpus_ids.add(corpus_id)
    return sorted(corpus_ids)


def _rubric_visible(
    rubric: ChainRubric,
    repository,
    document_store,
    principal,
    graph_scope: str,
) -> bool:
    if rubric.graph_scope != graph_scope:
        return False
    if not principal.can_access_all_scopes:
        allowed = set(principal.corpus_ids or set())
        if not set(rubric.corpus_scope).issubset(allowed):
            return False
    chain = get_decision_chain(
        repository,
        rubric.decision_chain_id,
        rubric.decision_chain_version,
        graph_scope=graph_scope,
    )
    if chain is None:
        return False
    return _chain_visible(chain, document_store, principal, graph_scope)


def _require_visible_rubric(
    repository,
    rubric_id,
    graph_scope,
    document_store,
    principal,
    *,
    version: int | None = None,
) -> ChainRubric:
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    rubric = get_chain_rubric(
        repository,
        rubric_id,
        version,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    if rubric is None or not _rubric_visible(
        rubric, repository, document_store, principal, graph_scope
    ):
        raise HTTPException(status_code=404, detail='chain rubric not found')
    return rubric


def _rubric_to_dict(rubric: ChainRubric) -> dict[str, Any]:
    data = rubric.model_dump(mode='json')
    data['scoring_rubric'] = rubric.to_scoring_rubric().model_dump(mode='json')
    return data


@router.post(
    '/decision-chains/{chain_id}/rubrics',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def derive_decision_chain_rubric_endpoint(
    chain_id: UUID,
    request: ChainRubricDeriveRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    if request.decision_chain_version is None:
        chain = _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    else:
        chain = get_decision_chain(
            repository,
            chain_id,
            request.decision_chain_version,
            graph_scope=graph_scope,
        )
        if chain is None or not _chain_visible(chain, document_store, principal, graph_scope):
            raise HTTPException(status_code=404, detail='decision chain version not found')
    if not decision_chain_eligible_for_generation(chain):
        raise HTTPException(
            status_code=409, detail='decision chain is not eligible for rubric derivation'
        )
    corpus_scope = _chain_corpus_scope(chain, document_store)
    try:
        create_request = derive_chain_rubric(
            chain,
            corpus_scope=corpus_scope,
            config_version=request.config_version,
            task_goals=request.task_goals,
            created_by=principal.subject,
        )
    except ChainRubricValidationError as error:
        raise HTTPException(
            status_code=422, detail=CHAIN_RUBRIC_DERIVATION_INVALID_DETAIL
        ) from error
    try:
        if request.rubric_id is None:
            rubric = create_chain_rubric(repository, create_request, actor=principal.subject)
        else:
            existing = _require_visible_rubric(
                repository,
                request.rubric_id,
                graph_scope,
                document_store,
                principal,
            )
            if existing.decision_chain_id != chain.chain_id:
                raise HTTPException(
                    status_code=409,
                    detail='chain rubric decision chain cannot change across versions',
                )
            version_request = create_request.model_copy(update={'rubric_id': request.rubric_id})
            rubric = create_chain_rubric_version(
                repository,
                request.rubric_id,
                version_request,
                expected_version=request.expected_version,
                actor=principal.subject,
            )
    except ChainRubricVersionConflictError as error:
        raise HTTPException(
            status_code=409, detail=CHAIN_RUBRIC_VERSION_CONFLICT_DERIVE_DETAIL
        ) from error
    except ChainRubricNotFoundError as error:
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL) from error
    except ChainRubricConflictError as error:
        raise HTTPException(status_code=409, detail=CHAIN_RUBRIC_CONFLICT_DETAIL) from error
    return _rubric_to_dict(rubric)


@router.get('/decision-chains/{chain_id}/rubrics')
async def list_decision_chain_rubrics_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    rubrics = list_decision_chain_rubrics(
        repository,
        chain_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    visible = [
        rubric
        for rubric in rubrics
        if _rubric_visible(rubric, repository, document_store, principal, graph_scope)
    ]
    return [_rubric_to_dict(rubric) for rubric in visible]


@router.get('/chain-rubrics/{rubric_id}')
async def get_chain_rubric_endpoint(
    rubric_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
    version: Annotated[int | None, Query(ge=1)] = None,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    rubric = _require_visible_rubric(
        repository,
        rubric_id,
        graph_scope,
        document_store,
        principal,
        version=version,
    )
    return _rubric_to_dict(rubric)


@router.get('/chain-rubrics/{rubric_id}/versions')
async def list_chain_rubric_versions_endpoint(
    rubric_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    rubrics = get_chain_rubric_versions(
        repository,
        rubric_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    visible = [
        rubric
        for rubric in rubrics
        if _rubric_visible(rubric, repository, document_store, principal, graph_scope)
    ]
    return [_rubric_to_dict(rubric) for rubric in visible]


@router.post(
    '/chain-rubrics/{rubric_id}/review',
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_chain_rubric_endpoint(
    rubric_id: UUID,
    request: ChainRubricReviewRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    rubric = _require_visible_rubric(repository, rubric_id, graph_scope, document_store, principal)
    try:
        if request.action == 'accept':
            new = accept_chain_rubric(
                repository,
                rubric,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
            )
        else:
            new = reject_chain_rubric(
                repository,
                rubric,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
            )
    except ChainRubricVersionConflictError as error:
        raise HTTPException(
            status_code=409, detail=CHAIN_RUBRIC_VERSION_CONFLICT_REVIEW_DETAIL
        ) from error
    except ChainRubricNotFoundError as error:
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL) from error
    except ChainRubricConflictError as error:
        raise HTTPException(status_code=409, detail=CHAIN_RUBRIC_REVIEW_CONFLICT_DETAIL) from error
    except ChainRubricValidationError as error:
        raise HTTPException(status_code=422, detail=CHAIN_RUBRIC_REVIEW_INVALID_DETAIL) from error
    return _rubric_to_dict(new)


@router.post(
    '/chain-rubrics/{rubric_id}/invalidate',
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def invalidate_chain_rubric_endpoint(
    rubric_id: UUID,
    request: ChainRubricInvalidateRequest,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    rubric = _require_visible_rubric(repository, rubric_id, graph_scope, document_store, principal)
    try:
        new = invalidate_chain_rubric_review(
            repository,
            rubric,
            reason=request.reason.strip(),
            actor=principal.subject,
            expected_version=request.expected_version,
        )
    except ChainRubricVersionConflictError as error:
        raise HTTPException(
            status_code=409, detail=CHAIN_RUBRIC_VERSION_CONFLICT_INVALIDATE_DETAIL
        ) from error
    except ChainRubricNotFoundError as error:
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL) from error
    except ChainRubricConflictError as error:
        raise HTTPException(
            status_code=409, detail=CHAIN_RUBRIC_INVALIDATION_CONFLICT_DETAIL
        ) from error
    except ChainRubricValidationError as error:
        raise HTTPException(
            status_code=422, detail=CHAIN_RUBRIC_INVALIDATION_INVALID_DETAIL
        ) from error
    return _rubric_to_dict(new)
