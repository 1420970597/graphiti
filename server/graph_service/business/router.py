from __future__ import annotations

from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    ScenarioTemplateList,
    TaskCreate,
    TaskUpdate,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    IdempotencyConflictError,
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
    return BusinessRepository(database_path)


BusinessRepositoryDep = Annotated[BusinessRepository, Depends(get_business_repository)]
SCENARIO_ACCESS_ROLES = ('data_admin', 'data_preparer', 'system_admin')


def _require_scenario_catalog_access(
    principal: BusinessPrincipal, graph_scope: str | None = None
) -> None:
    if graph_scope is not None and not principal.can_access_all_scopes:
        require_graph_scope(principal, graph_scope)


def _resolve_instance_graph_scope(principal: BusinessPrincipal, graph_scope: str) -> None:
    if not principal.can_access_all_scopes:
        require_graph_scope(principal, graph_scope)


@router.get('/health', response_model=dict[str, str])
async def business_health(repository: BusinessRepositoryDep) -> dict[str, str]:
    return {'status': 'healthy', 'database': 'ready'}


@router.get('/me')
async def get_current_identity(principal: BusinessPrincipalDep) -> dict[str, object]:
    return {'subject': principal.subject, 'roles': sorted(principal.roles)}


@router.post(
    '/scenarios/templates',
    response_model=ScenarioTemplate,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def create_template(
    request: ScenarioTemplateCreate, repository: BusinessRepositoryDep
) -> ScenarioTemplate:
    return repository.create_template(request)


@router.get(
    '/scenarios/templates',
    response_model=ScenarioTemplateList,
    dependencies=[Depends(require_roles(*SCENARIO_ACCESS_ROLES))],
)
async def list_templates(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    template_status: Annotated[TemplateStatus | None, Query(alias='status')] = None,
    search: str | None = None,
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> ScenarioTemplateList:
    if not principal.can_access_all_scopes:
        _require_scenario_catalog_access(principal, graph_scope)
        if template_status not in (None, TemplateStatus.PUBLISHED):
            return ScenarioTemplateList(items=[], total=0)
        template_status = TemplateStatus.PUBLISHED
    items = repository.list_templates(template_status, search)
    return ScenarioTemplateList(items=items, total=len(items))


@router.get(
    '/scenarios/templates/{template_id}',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles(*SCENARIO_ACCESS_ROLES))],
)
async def get_template(
    template_id: UUID,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    version: int | None = Query(default=None, ge=1),
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> ScenarioTemplate:
    template = repository.get_template(template_id, version)
    if template is None or (
        not principal.can_access_all_scopes and template.status is not TemplateStatus.PUBLISHED
    ):
        raise HTTPException(status_code=404, detail='scenario template not found')
    if not principal.can_access_all_scopes:
        _require_scenario_catalog_access(principal, graph_scope)
    return template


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
    expected_version: Annotated[int | None, Query(ge=1)] = None,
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
    '/scenarios/templates/{template_id}/versions/{version}/publish',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def publish_template(
    template_id: UUID, version: int, repository: BusinessRepositoryDep
) -> ScenarioTemplate:
    try:
        return repository.set_template_status(template_id, version, TemplateStatus.PUBLISHED)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post(
    '/scenarios/templates/{template_id}/versions/{version}/deactivate',
    response_model=ScenarioTemplate,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def deactivate_template(
    template_id: UUID, version: int, repository: BusinessRepositoryDep
) -> ScenarioTemplate:
    try:
        return repository.set_template_status(template_id, version, TemplateStatus.INACTIVE)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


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
    if snapshot.graph_scope is None:
        if not principal.can_access_all_scopes:
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
    else:
        if not principal.can_access_all_scopes and snapshot.graph_scope not in (
            principal.graph_scopes or set()
        ):
            raise HTTPException(status_code=404, detail='scenario snapshot not found')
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
