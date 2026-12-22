from __future__ import annotations

from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    BusinessRole,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.health import (
    SQLITE_READINESS_TIMEOUT_SECONDS,
    check_sqlite_call_readiness,
)
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstance,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    ScenarioTemplateDiff,
    ScenarioTemplateList,
    ScenarioTemplateReviewDecision,
    TaskCreate,
    TaskUpdate,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    IdempotencyConflictError,
    TemplateConflictError,
    TemplateReviewSeparationError,
    TemplateSubmitterUnknownError,
    TemplateTransitionError,
    TemplateVersionConflictError,
)
from graph_service.config import get_settings

router = APIRouter(
    prefix='/api/v1', tags=['business'], dependencies=[Depends(get_business_principal)]
)


@lru_cache
def get_business_repository() -> BusinessRepository:
    settings = get_settings()
    database_path = getattr(settings, 'business_database_path', 'business.db')
    return BusinessRepository(
        database_path,
        scenario_review_separation=getattr(settings, 'business_scenario_review_separation', False),
    )


BusinessRepositoryDep = Annotated[BusinessRepository, Depends(get_business_repository)]
SCENARIO_ACCESS_ROLES = ('data_admin', 'data_preparer', 'system_admin')
SCENARIO_TEMPLATE_READ_ROLES = (*SCENARIO_ACCESS_ROLES, 'reviewer')


def _require_scenario_catalog_access(
    principal: BusinessPrincipal, graph_scope: str | None = None
) -> None:
    if graph_scope is not None and not principal.can_access_all_scopes:
        require_graph_scope(principal, graph_scope)


def _resolve_instance_graph_scope(principal: BusinessPrincipal, graph_scope: str) -> None:
    if not principal.can_access_all_scopes:
        require_graph_scope(principal, graph_scope)


def _require_snapshot_access(principal: BusinessPrincipal, graph_scope: str | None) -> None:
    if principal.can_access_all_scopes:
        return
    if graph_scope is None or graph_scope not in (principal.graph_scopes or set()):
        raise HTTPException(status_code=404, detail='scenario snapshot not found')


@router.get('/health', response_model=dict[str, str])
async def business_health(repository: BusinessRepositoryDep) -> dict[str, str] | JSONResponse:
    try:
        ready = await check_sqlite_call_readiness(
            repository.check_readiness,
            timeout_seconds=SQLITE_READINESS_TIMEOUT_SECONDS,
        )
    except Exception:
        ready = False
    if not ready:
        return JSONResponse(
            content={'status': 'unhealthy', 'database': 'unavailable'},
            status_code=503,
        )
    return {'status': 'healthy', 'database': 'ready'}


@router.get('/me')
async def get_current_identity(principal: BusinessPrincipalDep) -> dict[str, object]:
    return {
        'user_id': principal.user_id,
        'subject': principal.subject,
        'roles': sorted(role.value for role in principal.roles),
        'corpus_ids': sorted(principal.corpus_ids) if principal.corpus_ids is not None else None,
        'graph_scopes': sorted(principal.graph_scopes)
        if principal.graph_scopes is not None
        else None,
    }


@router.post(
    '/scenarios/templates',
    response_model=ScenarioTemplate,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def create_template(
    request: ScenarioTemplateCreate, repository: BusinessRepositoryDep
) -> ScenarioTemplate:
    try:
        return repository.create_template(request)
    except TemplateConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get(
    '/scenarios/templates',
    response_model=ScenarioTemplateList,
    dependencies=[Depends(require_roles(*SCENARIO_TEMPLATE_READ_ROLES))],
)
async def list_templates(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    template_status: Annotated[TemplateStatus | None, Query(alias='status')] = None,
    search: str | None = None,
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> ScenarioTemplateList:
    if not principal.can_access_all_scopes:
        if BusinessRole.DATA_PREPARER in principal.roles:
            _require_scenario_catalog_access(principal, graph_scope)
        allowed_statuses: set[TemplateStatus] = set()
        if BusinessRole.DATA_PREPARER in principal.roles:
            allowed_statuses.add(TemplateStatus.PUBLISHED)
        if BusinessRole.REVIEWER in principal.roles:
            allowed_statuses.add(TemplateStatus.IN_REVIEW)
        if template_status is not None and template_status not in allowed_statuses:
            return ScenarioTemplateList(items=[], total=0)
        items = [
            item
            for item in repository.list_templates(None, search)
            if item.status in allowed_statuses
            and (template_status is None or item.status is template_status)
        ]
    else:
        items = repository.list_templates(template_status, search)
    return ScenarioTemplateList(items=items, total=len(items))


@router.get(
    '/scenarios/templates/{template_id}',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles(*SCENARIO_TEMPLATE_READ_ROLES))],
)
async def get_template(
    template_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    version: int | None = Query(default=None, ge=1),
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> ScenarioTemplate:
    template = repository.get_template(template_id, version)
    if template is None:
        raise HTTPException(status_code=404, detail='scenario template not found')
    if not principal.can_access_all_scopes:
        visible_statuses = set()
        if BusinessRole.DATA_PREPARER in principal.roles:
            visible_statuses.add(TemplateStatus.PUBLISHED)
        if BusinessRole.REVIEWER in principal.roles:
            visible_statuses.add(TemplateStatus.IN_REVIEW)
        if template.status not in visible_statuses:
            raise HTTPException(status_code=404, detail='scenario template not found')
    if not principal.can_access_all_scopes and BusinessRole.DATA_PREPARER in principal.roles:
        _require_scenario_catalog_access(principal, graph_scope)
    return template


@router.get(
    '/scenarios/templates/{template_id}/versions/diff',
    response_model=ScenarioTemplateDiff,
    dependencies=[Depends(require_roles(*SCENARIO_TEMPLATE_READ_ROLES))],
)
async def diff_template_versions(
    template_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    from_version: Annotated[int, Query(ge=1)],
    to_version: Annotated[int, Query(ge=1)],
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> ScenarioTemplateDiff:
    before = repository.get_template(template_id, from_version)
    after = repository.get_template(template_id, to_version)
    if before is None or after is None:
        raise HTTPException(status_code=404, detail='scenario template version not found')
    if not principal.can_access_all_scopes:
        can_compare_for_review = (
            BusinessRole.REVIEWER in principal.roles
            and after.status is TemplateStatus.IN_REVIEW
            and from_version < to_version
        )
        can_compare_published = (
            BusinessRole.DATA_PREPARER in principal.roles
            and before.status is TemplateStatus.PUBLISHED
            and after.status is TemplateStatus.PUBLISHED
        )
        if not (can_compare_for_review or can_compare_published):
            raise HTTPException(status_code=404, detail='scenario template version not found')
    if not principal.can_access_all_scopes and BusinessRole.DATA_PREPARER in principal.roles:
        _require_scenario_catalog_access(principal, graph_scope)
    changes = repository.diff_template_versions(template_id, from_version, to_version)
    if changes is None:
        raise HTTPException(status_code=404, detail='scenario template version not found')
    return ScenarioTemplateDiff(
        template_id=template_id,
        from_version=from_version,
        to_version=to_version,
        changes=changes,
    )


@router.post(
    '/scenarios/templates/{template_id}/versions',
    response_model=ScenarioTemplate,
    status_code=201,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def create_template_version(
    template_id: UUID,
    request: ScenarioTemplateCreate,
    repository: BusinessRepositoryDep,
    expected_version: Annotated[int, Query(ge=1)],
) -> ScenarioTemplate:
    try:
        return repository.create_template_version(
            template_id, request, expected_version=expected_version
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except TemplateVersionConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/submit',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def submit_template_for_review(
    template_id: UUID,
    version: int,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioTemplate:
    try:
        return repository.submit_template_for_review(
            template_id,
            version,
            actor=principal.subject,
            actor_id=principal.user_id,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except TemplateReviewSeparationError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except TemplateTransitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/review',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('reviewer', 'system_admin'))],
)
async def review_template(
    template_id: UUID,
    version: int,
    request: ScenarioTemplateReviewDecision,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioTemplate:
    try:
        return repository.review_template(
            template_id,
            version,
            approved=request.approved,
            actor=principal.subject,
            actor_id=principal.user_id,
            note=request.note,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except TemplateSubmitterUnknownError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except TemplateReviewSeparationError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except TemplateTransitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/publish',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def publish_template(
    template_id: UUID,
    version: int,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioTemplate:
    try:
        return repository.set_template_status(
            template_id, version, TemplateStatus.PUBLISHED, actor=principal.subject
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except TemplateTransitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/deactivate',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def deactivate_template(
    template_id: UUID,
    version: int,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioTemplate:
    try:
        return repository.set_template_status(
            template_id, version, TemplateStatus.INACTIVE, actor=principal.subject
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except TemplateTransitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/instantiate',
    response_model=ScenarioInstance,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(*SCENARIO_ACCESS_ROLES))],
)
async def instantiate_scenario_template(
    template_id: UUID,
    version: int,
    request: ScenarioInstanceCreate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioInstance:
    if request.template_id != template_id or request.template_version != version:
        raise HTTPException(status_code=422, detail='instance template version does not match path')
    _resolve_instance_graph_scope(principal, request.graph_scope)
    try:
        return repository.create_instance(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get(
    '/scenarios/instances/{scenario_id}/snapshots/{version}/instantiation',
    response_model=ScenarioInstance,
    dependencies=[Depends(require_roles(*SCENARIO_ACCESS_ROLES))],
)
async def get_scenario_instance(
    scenario_id: UUID,
    version: int,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioInstance:
    instance = repository.get_instance(scenario_id, version)
    if instance is None:
        raise HTTPException(status_code=404, detail='scenario instance not found')
    _require_snapshot_access(principal, instance.graph_scope)
    return instance


@router.post(
    '/scenarios/instances',
    response_model=ScenarioSnapshot,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_scenario_instance(
    request: ScenarioInstanceCreate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioSnapshot:
    _resolve_instance_graph_scope(principal, request.graph_scope)
    try:
        return repository.create_snapshot(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get(
    '/scenarios/instances/{scenario_id}/snapshots/{version}',
    response_model=ScenarioSnapshot,
    dependencies=[Depends(require_roles(*SCENARIO_ACCESS_ROLES))],
)
async def get_scenario_snapshot(
    scenario_id: UUID,
    version: int,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> ScenarioSnapshot:
    snapshot = repository.get_snapshot(scenario_id, version)
    if snapshot is None:
        raise HTTPException(status_code=404, detail='scenario snapshot not found')
    _require_snapshot_access(principal, snapshot.graph_scope)
    return snapshot


@router.post(
    '/tasks',
    response_model=DatasetTask,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_dataset_task(
    request: TaskCreate, repository: BusinessRepositoryDep, principal: BusinessPrincipalDep
) -> DatasetTask:
    require_graph_scope(principal, request.graph_scope)
    snapshot = repository.get_snapshot(request.scenario_id, request.scenario_snapshot_version)
    if snapshot is None:
        if not principal.can_access_all_scopes:
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
        raise HTTPException(status_code=422, detail='scenario snapshot not found')
    if snapshot.graph_scope is None or snapshot.graph_scope != request.graph_scope:
        if not principal.can_access_all_scopes:
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
        raise HTTPException(
            status_code=422,
            detail='task graph scope must match a scenario snapshot with an assigned graph scope',
        )
    try:
        task = repository.create_task(request)
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return task


@router.get('/tasks', response_model=list[DatasetTask])
async def list_dataset_tasks(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    graph_scope: str | None = Query(default=None, min_length=1, max_length=200),
) -> list[DatasetTask]:
    if principal.can_access_all_scopes:
        scopes = [graph_scope] if graph_scope else None
    else:
        if graph_scope:
            require_graph_scope(principal, graph_scope)
            scopes = [graph_scope]
        else:
            scopes = principal.graph_scopes or set()
    return repository.list_tasks(scopes)


@router.get('/tasks/{task_id}', response_model=DatasetTask)
async def get_dataset_task(
    task_id: UUID, repository: BusinessRepositoryDep, principal: BusinessPrincipalDep
) -> DatasetTask:
    task = repository.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail='dataset task not found')
    require_graph_scope(principal, task.graph_scope)
    return task


@router.patch(
    '/tasks/{task_id}',
    response_model=DatasetTask,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def update_dataset_task(
    task_id: UUID,
    request: TaskUpdate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DatasetTask:
    task = repository.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail='dataset task not found')
    require_graph_scope(principal, task.graph_scope)
    try:
        return repository.update_task(task_id, request.status, request.progress, request.error)
    except KeyError as error_value:
        raise HTTPException(status_code=404, detail=str(error_value)) from error_value
    except ValueError as error_value:
        raise HTTPException(status_code=422, detail=str(error_value)) from error_value
