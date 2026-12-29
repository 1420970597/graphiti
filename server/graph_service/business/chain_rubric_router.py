from __future__ import annotations

import hashlib
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from graph_service.business.api_dependencies import (
    BusinessRepositoryDep,
    DocumentStoreDep,
)
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.authorization import (
    can_access_snapshot,
    generation_template_visible_statuses,
)
from graph_service.business.chain_rubrics import (
    DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION,
    ChainRubric,
    ChainRubricConflictError,
    ChainRubricNotFoundError,
    ChainRubricValidationError,
    ChainRubricVersionConflictError,
    ChainRubricVisibilityContext,
    GenerationTemplateSource,
    ScenarioSnapshotSource,
    _decision_chain_eligible_for_rubric,
    _require_scope_text,
    accept_chain_rubric,
    chain_rubric_source_inputs_visible,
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
    DecisionChain,
    decision_chain_correction_dependencies_visible,
    get_decision_chain,
)
from graph_service.business.models import GenerationTemplateKind, TemplateStatus
from graph_service.business.repository import BusinessRepository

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
DECISION_CHAIN_NOT_ELIGIBLE_DETAIL = 'decision chain is not eligible for rubric derivation'


def _graph_scope_query(
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> str:
    try:
        return _require_scope_text(graph_scope, 'graph_scope')
    except ChainRubricValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


GraphScopeQuery = Annotated[str, Depends(_graph_scope_query)]


class ScenarioSnapshotReference(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scenario_id: UUID
    snapshot_version: int = Field(ge=1)


class GenerationTemplateReference(BaseModel):
    model_config = ConfigDict(extra='forbid')

    template_id: UUID
    version: int = Field(ge=1)


class ChainRubricDeriveRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    decision_chain_version: int | None = Field(default=None, ge=1)
    config_version: str = Field(
        default=DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION, min_length=1, max_length=100
    )
    task_goals: list[str] = Field(default_factory=list, max_length=20)
    corpus_scope: list[str] = Field(default_factory=list, max_length=4096)
    scenario_snapshot: ScenarioSnapshotReference | None = None
    answer_template: GenerationTemplateReference | None = None
    think_template: GenerationTemplateReference | None = None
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


def _allowed_corpus_ids(principal: BusinessPrincipal) -> set[str] | None:
    if principal.can_access_all_scopes:
        return None
    return set(principal.corpus_ids or set())


def _chain_visible(
    chain: DecisionChain,
    repository: BusinessRepository,
    document_store: Any,
    principal: BusinessPrincipal,
    graph_scope: str,
) -> bool:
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


def _require_visible_chain(
    repository: BusinessRepository,
    chain_id: UUID,
    graph_scope: str,
    document_store: Any,
    principal: BusinessPrincipal,
    *,
    version: int | None = None,
) -> DecisionChain:
    chain = get_decision_chain(
        repository,
        chain_id,
        version,
        graph_scope=graph_scope,
    )
    if chain is None or not _chain_visible(
        chain, repository, document_store, principal, graph_scope
    ):
        raise HTTPException(status_code=404, detail='decision chain not found')
    return chain


def _visibility_context(
    document_store: Any, principal: BusinessPrincipal
) -> ChainRubricVisibilityContext:
    return ChainRubricVisibilityContext(
        document_store=document_store,
        allowed_corpus_ids=_allowed_corpus_ids(principal),
        allowed_graph_scopes=(
            None if principal.can_access_all_scopes else set(principal.graph_scopes or set())
        ),
        can_access_all_scopes=principal.can_access_all_scopes,
    )


def _rubric_visible(
    rubric: ChainRubric,
    repository: BusinessRepository,
    document_store: Any,
    principal: BusinessPrincipal,
    graph_scope: str,
) -> bool:
    if rubric.graph_scope != graph_scope:
        return False
    if not principal.can_access_all_scopes:
        allowed = set(principal.corpus_ids or set())
        if not set(rubric.corpus_scope).issubset(allowed):
            return False
    if not chain_rubric_source_inputs_visible(
        rubric,
        repository,
        can_access_all_scopes=principal.can_access_all_scopes,
        allowed_graph_scopes=(
            None if principal.can_access_all_scopes else set(principal.graph_scopes or set())
        ),
    ):
        return False
    chain = get_decision_chain(
        repository,
        rubric.decision_chain_id,
        rubric.decision_chain_version,
        graph_scope=graph_scope,
    )
    if chain is None:
        return False
    return _chain_visible(chain, repository, document_store, principal, graph_scope)


def _require_visible_rubric(
    repository: BusinessRepository,
    rubric_id: UUID,
    graph_scope: str,
    document_store: Any,
    principal: BusinessPrincipal,
    *,
    version: int | None = None,
) -> ChainRubric:
    # Every rubric route shares the same chain/document visibility boundary:
    # hide a rubric whenever its pinned chain evidence or correction-dependent
    # documents are unavailable or outside the principal's corpus grants.
    rubric = get_chain_rubric(
        repository,
        rubric_id,
        version,
        graph_scope=graph_scope,
        allowed_corpus_ids=_allowed_corpus_ids(principal),
    )
    if rubric is None or not _rubric_visible(
        rubric, repository, document_store, principal, graph_scope
    ):
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL)
    return rubric


def _resolve_source_inputs(
    repository: BusinessRepository,
    chain_graph_scope: str,
    request: ChainRubricDeriveRequest,
    principal: BusinessPrincipal,
) -> tuple[
    ScenarioSnapshotSource | None,
    GenerationTemplateSource | None,
    GenerationTemplateSource | None,
]:
    scenario_source: ScenarioSnapshotSource | None = None
    if request.scenario_snapshot is not None:
        snapshot = repository.get_snapshot(
            request.scenario_snapshot.scenario_id,
            request.scenario_snapshot.snapshot_version,
        )
        if snapshot is None or snapshot.graph_scope is None:
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
        if not can_access_snapshot(principal, snapshot.graph_scope):
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
        if snapshot.graph_scope != chain_graph_scope:
            raise HTTPException(
                status_code=409,
                detail='scenario snapshot graph scope does not match the decision chain',
            )
        scenario_source = ScenarioSnapshotSource(
            scenario_id=snapshot.scenario_id,
            snapshot_version=snapshot.snapshot_version,
            template_id=snapshot.template_id,
            template_version=snapshot.template_version,
            graph_scope=snapshot.graph_scope,
        )

    def template_source(
        reference: GenerationTemplateReference | None,
        expected_kind: GenerationTemplateKind,
    ) -> GenerationTemplateSource | None:
        if reference is None:
            return None
        template = repository.get_generation_template(reference.template_id, reference.version)
        if template is None:
            raise HTTPException(status_code=404, detail='generation template version not found')
        allowed_statuses = generation_template_visible_statuses(principal)
        if allowed_statuses is not None and template.status not in allowed_statuses:
            raise HTTPException(status_code=404, detail='generation template version not found')
        if template.template_kind is not expected_kind:
            raise HTTPException(status_code=422, detail='generation template kind mismatch')
        if template.status is not TemplateStatus.PUBLISHED or not template.enabled:
            raise HTTPException(
                status_code=422,
                detail='generation template source must reference a published and enabled template',
            )
        return GenerationTemplateSource(
            template_id=template.template_id,
            version=template.version,
            template_kind=template.template_kind,
            content_sha256=hashlib.sha256(template.content.encode('utf-8')).hexdigest(),
        )

    return (
        scenario_source,
        template_source(request.answer_template, GenerationTemplateKind.ANSWER),
        template_source(request.think_template, GenerationTemplateKind.THINK),
    )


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
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    visibility = _visibility_context(document_store, principal)
    if request.rubric_id is not None:
        _require_visible_rubric(
            repository, request.rubric_id, graph_scope, document_store, principal
        )
    chain = _require_visible_chain(
        repository,
        chain_id,
        graph_scope,
        document_store,
        principal,
        version=request.decision_chain_version,
    )
    if not _decision_chain_eligible_for_rubric(chain):
        raise HTTPException(status_code=409, detail=DECISION_CHAIN_NOT_ELIGIBLE_DETAIL)
    if not principal.can_access_all_scopes:
        allowed = set(principal.corpus_ids or set())
        if not set(request.corpus_scope).issubset(allowed):
            raise HTTPException(status_code=403, detail='corpus scope is not assigned')
    scenario_source, answer_source, think_source = _resolve_source_inputs(
        repository, chain.graph_scope, request, principal
    )
    try:
        create_request = derive_chain_rubric(
            chain,
            corpus_scope=request.corpus_scope,
            config_version=request.config_version,
            task_goals=request.task_goals,
            created_by=principal.subject,
            scenario_snapshot=scenario_source,
            answer_template=answer_source,
            think_template=think_source,
        )
    except ChainRubricValidationError as error:
        raise HTTPException(
            status_code=422, detail=CHAIN_RUBRIC_DERIVATION_INVALID_DETAIL
        ) from error
    try:
        if request.rubric_id is None:
            rubric = create_chain_rubric(
                repository,
                create_request,
                actor=principal.subject,
                visibility=visibility,
            )
        else:
            existing = _require_visible_rubric(
                repository, request.rubric_id, graph_scope, document_store, principal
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
                visibility=visibility,
            )
    except ChainRubricVersionConflictError as error:
        raise HTTPException(
            status_code=409, detail=CHAIN_RUBRIC_VERSION_CONFLICT_DERIVE_DETAIL
        ) from error
    except ChainRubricNotFoundError as error:
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL) from error
    except ChainRubricConflictError as error:
        raise HTTPException(status_code=409, detail=CHAIN_RUBRIC_CONFLICT_DETAIL) from error
    except ChainRubricValidationError as error:
        raise HTTPException(status_code=409, detail=CHAIN_RUBRIC_CONFLICT_DETAIL) from error
    return _rubric_to_dict(rubric)


@router.get('/decision-chains/{chain_id}/rubrics')
async def list_decision_chain_rubrics_endpoint(
    chain_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    _require_visible_chain(repository, chain_id, graph_scope, document_store, principal)
    rubrics = list_decision_chain_rubrics(
        repository,
        chain_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=_allowed_corpus_ids(principal),
    )
    return [
        _rubric_to_dict(rubric)
        for rubric in rubrics
        if _rubric_visible(rubric, repository, document_store, principal, graph_scope)
    ]


@router.get('/chain-rubrics/{rubric_id}')
async def get_chain_rubric_endpoint(
    rubric_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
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
    graph_scope: GraphScopeQuery,
) -> list[dict[str, Any]]:
    require_graph_scope(principal, graph_scope)
    rubrics = get_chain_rubric_versions(
        repository,
        rubric_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=_allowed_corpus_ids(principal),
    )
    visible = [
        _rubric_to_dict(rubric)
        for rubric in rubrics
        if _rubric_visible(rubric, repository, document_store, principal, graph_scope)
    ]
    if not visible:
        raise HTTPException(status_code=404, detail=CHAIN_RUBRIC_NOT_FOUND_DETAIL)
    return visible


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
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    visibility = _visibility_context(document_store, principal)
    rubric = _require_visible_rubric(repository, rubric_id, graph_scope, document_store, principal)
    try:
        if request.action == 'accept':
            chain = get_decision_chain(
                repository,
                rubric.decision_chain_id,
                rubric.decision_chain_version,
                graph_scope=graph_scope,
            )
            if chain is None or not _decision_chain_eligible_for_rubric(chain):
                raise HTTPException(status_code=409, detail=DECISION_CHAIN_NOT_ELIGIBLE_DETAIL)
            new = accept_chain_rubric(
                repository,
                rubric,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
                visibility=visibility,
            )
        else:
            new = reject_chain_rubric(
                repository,
                rubric,
                reviewer=principal.subject,
                note=request.note.strip(),
                actor=principal.subject,
                expected_version=request.expected_version,
                visibility=visibility,
            )
    except HTTPException:
        raise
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
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    require_graph_scope(principal, graph_scope)
    visibility = _visibility_context(document_store, principal)
    rubric = _require_visible_rubric(repository, rubric_id, graph_scope, document_store, principal)
    try:
        new = invalidate_chain_rubric_review(
            repository,
            rubric,
            reason=request.reason.strip(),
            actor=principal.subject,
            expected_version=request.expected_version,
            visibility=visibility,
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
