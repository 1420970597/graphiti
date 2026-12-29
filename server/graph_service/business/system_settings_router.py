from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from graph_service.business.auth import (
    BusinessPrincipalDep,
    require_roles,
)
from graph_service.business.repository import (
    SCENARIO_REVIEW_SEPARATION_SETTING,
    SYSTEM_SETTING_ENABLED,
    BusinessRepository,
)
from graph_service.business.router import BusinessRepositoryDep

router = APIRouter(prefix='/api/v1', tags=['system-settings'])


class SystemSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scenario_review_separation: bool | None = None


class SystemSettingsSummary(BaseModel):
    scenario_review_separation: bool
    scenario_review_separation_override: bool | None = None
    scenario_review_separation_updated_at: datetime | None = None
    scenario_review_separation_updated_by: str | None = None


def _summary(repository: BusinessRepository) -> SystemSettingsSummary:
    stored = repository.get_system_settings().get(SCENARIO_REVIEW_SEPARATION_SETTING)
    updated_at = None if stored is None else stored['updated_at']
    return SystemSettingsSummary(
        scenario_review_separation=repository.scenario_review_separation_enabled(),
        scenario_review_separation_override=(
            None if stored is None else stored['value'] == SYSTEM_SETTING_ENABLED
        ),
        scenario_review_separation_updated_at=(
            datetime.fromisoformat(updated_at) if updated_at is not None else None
        ),
        scenario_review_separation_updated_by=(None if stored is None else stored['updated_by']),
    )


@router.get(
    '/system-settings',
    response_model=SystemSettingsSummary,
    dependencies=[Depends(require_roles('system_admin'))],
)
async def get_system_settings(repository: BusinessRepositoryDep) -> SystemSettingsSummary:
    return _summary(repository)


@router.patch(
    '/system-settings',
    response_model=SystemSettingsSummary,
    dependencies=[Depends(require_roles('system_admin'))],
)
async def update_system_settings(
    request: SystemSettingsUpdate,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> SystemSettingsSummary:
    if (
        'scenario_review_separation' in request.model_fields_set
        and request.scenario_review_separation is None
    ):
        raise HTTPException(status_code=422, detail='scenario_review_separation cannot be null')
    values = {
        key: value
        for key, value in request.model_dump(exclude_unset=True).items()
        if value is not None
    }
    if values:
        repository.update_system_settings(values, actor=principal.subject)
    return _summary(repository)
