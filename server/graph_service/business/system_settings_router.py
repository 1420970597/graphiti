from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from graph_service.business.api_dependencies import BusinessRepositoryDep
from graph_service.business.auth import (
    BusinessPrincipalDep,
    require_roles,
)
from graph_service.business.repository import (
    EXPORT_DOWNLOAD_VALIDITY_DAYS_SETTING,
    SCENARIO_REVIEW_SEPARATION_SETTING,
    SYSTEM_SETTING_ENABLED,
    BusinessRepository,
)

router = APIRouter(prefix='/api/v1', tags=['system-settings'])


class SystemSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scenario_review_separation: bool | None = None
    export_download_validity_days: StrictInt | None = Field(default=None, ge=1, le=3650)


class SystemSettingsSummary(BaseModel):
    scenario_review_separation: bool
    scenario_review_separation_override: bool | None = None
    scenario_review_separation_updated_at: datetime | None = None
    scenario_review_separation_updated_by: str | None = None
    export_download_validity_days: int
    export_download_validity_days_override: int | None = None
    export_download_validity_days_updated_at: datetime | None = None
    export_download_validity_days_updated_by: str | None = None


def _summary(repository: BusinessRepository) -> SystemSettingsSummary:
    settings = repository.get_system_settings()
    stored = settings.get(SCENARIO_REVIEW_SEPARATION_SETTING)
    validity_stored = settings.get(EXPORT_DOWNLOAD_VALIDITY_DAYS_SETTING)
    validity_days = repository.export_download_validity_days
    return SystemSettingsSummary(
        scenario_review_separation=repository.scenario_review_separation_enabled(),
        scenario_review_separation_override=(
            None if stored is None else stored['value'] == SYSTEM_SETTING_ENABLED
        ),
        scenario_review_separation_updated_at=(None if stored is None else stored['updated_at']),
        scenario_review_separation_updated_by=(None if stored is None else stored['updated_by']),
        export_download_validity_days=validity_days,
        export_download_validity_days_override=(None if validity_stored is None else validity_days),
        export_download_validity_days_updated_at=(
            None if validity_stored is None else validity_stored['updated_at']
        ),
        export_download_validity_days_updated_by=(
            None if validity_stored is None else validity_stored['updated_by']
        ),
    )


@router.get(
    '/system-settings',
    response_model=SystemSettingsSummary,
    dependencies=[Depends(require_roles('system_admin'))],
)
async def get_system_settings(repository: BusinessRepositoryDep) -> SystemSettingsSummary:
    return await run_in_threadpool(_summary, repository)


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
    if (
        'export_download_validity_days' in request.model_fields_set
        and request.export_download_validity_days is None
    ):
        raise HTTPException(status_code=422, detail='export_download_validity_days cannot be null')
    values = {
        key: value
        for key, value in request.model_dump(exclude_unset=True).items()
        if value is not None
    }

    def apply_and_summarize() -> SystemSettingsSummary:
        if values:
            repository.update_system_settings(values, actor=principal.subject)
        return _summary(repository)

    return await run_in_threadpool(apply_and_summarize)
