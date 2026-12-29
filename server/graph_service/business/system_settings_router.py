from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.auth import (
    BusinessPrincipalDep,
    require_roles,
)
from graph_service.business.repository import (
    EXPORT_DOWNLOAD_VALIDITY_SETTINGS,
    SCENARIO_REVIEW_SEPARATION_SETTING,
    SYSTEM_SETTING_ENABLED,
    BusinessRepository,
)
from graph_service.business.router import BusinessRepositoryDep

router = APIRouter(prefix='/api/v1', tags=['system-settings'])


class SystemSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scenario_review_separation: bool | None = None
    export_download_validity_days: int | None = Field(default=None, ge=1, le=3650)
    dataset_export_download_validity_days: int | None = Field(default=None, ge=1, le=3650)
    download_validity_days: int | None = Field(default=None, ge=1, le=3650)
    export_retention_days: int | None = Field(default=None, ge=1, le=3650)
    dataset_export_retention_days: int | None = Field(default=None, ge=1, le=3650)
    export_download_validity: int | None = Field(default=None, ge=1, le=3650)


class SystemSettingsSummary(BaseModel):
    scenario_review_separation: bool
    scenario_review_separation_override: bool | None = None
    scenario_review_separation_updated_at: datetime | None = None
    scenario_review_separation_updated_by: str | None = None
    export_download_validity_days: int
    export_download_validity_days_override: int | None = None
    export_download_validity_days_updated_at: datetime | None = None
    export_download_validity_days_updated_by: str | None = None
    dataset_export_download_validity_days: int
    download_validity_days: int
    export_retention_days: int
    dataset_export_retention_days: int


def _validity_stored(repository: BusinessRepository) -> dict | None:
    settings = repository.get_system_settings()
    for key in EXPORT_DOWNLOAD_VALIDITY_SETTINGS:
        if key in settings:
            return settings[key]
    return None


def _validity_value(repository: BusinessRepository) -> int:
    stored = _validity_stored(repository)
    if stored is None:
        return int(repository.export_download_validity_days())
    try:
        return int(stored['value'])
    except (TypeError, ValueError):
        return int(repository.export_download_validity_days())


def _summary(repository: BusinessRepository) -> SystemSettingsSummary:
    stored = repository.get_system_settings().get(SCENARIO_REVIEW_SEPARATION_SETTING)
    validity_stored = _validity_stored(repository)
    validity_value = _validity_value(repository)
    return SystemSettingsSummary(
        scenario_review_separation=repository.scenario_review_separation_enabled(),
        scenario_review_separation_override=(
            None if stored is None else stored['value'] == SYSTEM_SETTING_ENABLED
        ),
        scenario_review_separation_updated_at=(None if stored is None else stored['updated_at']),
        scenario_review_separation_updated_by=(None if stored is None else stored['updated_by']),
        export_download_validity_days=validity_value,
        export_download_validity_days_override=(
            None if validity_stored is None else _validity_value(repository)
        ),
        export_download_validity_days_updated_at=(
            None if validity_stored is None else validity_stored['updated_at']
        ),
        export_download_validity_days_updated_by=(
            None if validity_stored is None else validity_stored['updated_by']
        ),
        dataset_export_download_validity_days=validity_value,
        download_validity_days=validity_value,
        export_retention_days=validity_value,
        dataset_export_retention_days=validity_value,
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
    for field_name in (
        'export_download_validity_days',
        'dataset_export_download_validity_days',
        'download_validity_days',
        'export_retention_days',
        'dataset_export_retention_days',
        'export_download_validity',
    ):
        if field_name in request.model_fields_set and getattr(request, field_name) is None:
            raise HTTPException(status_code=422, detail=f'{field_name} cannot be null')
    values = {
        key: value
        for key, value in request.model_dump(exclude_unset=True).items()
        if value is not None
    }
    if values:
        repository.update_system_settings(values, actor=principal.subject)
    return _summary(repository)
