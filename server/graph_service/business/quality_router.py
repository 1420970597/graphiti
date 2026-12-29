"""Read-only API for deterministic cross-sample dataset quality metrics."""

from __future__ import annotations

from business_core.dataset_quality import DatasetQualityMetricError, DatasetQualityMetrics
from business_core.datasets import DatasetValidationError
from fastapi import APIRouter, Depends, HTTPException

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_roles,
)
from graph_service.business.dataset_quality import (
    METRICS_INVALID_SCOPE_DETAIL,
    SCOPE_NOT_ASSIGNED_DETAIL,
    DatasetQualityScopeDenied,
    DatasetQualityScopeRequest,
    evaluate_dataset_quality,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.generation_router import DatasetSampleRepositoryDep
from graph_service.business.router import BusinessRepositoryDep

router = APIRouter(
    prefix='/api/v1',
    tags=['dataset-quality'],
    dependencies=[Depends(get_business_principal)],
)

QUALITY_READ_ROLES = ('reviewer', 'data_preparer', 'data_admin', 'system_admin')


@router.post(
    '/datasets/quality/metrics',
    response_model=DatasetQualityMetrics,
    dependencies=[Depends(require_roles(*QUALITY_READ_ROLES))],
)
async def dataset_quality_metrics_endpoint(
    request: DatasetQualityScopeRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> DatasetQualityMetrics:
    """Compute descriptive, read-only quality metrics for an authorized sample scope."""

    try:
        return evaluate_dataset_quality(
            request,
            repository=repository,
            business_repository=business_repository,
            document_store=document_store,
            principal=principal,
        )
    except DatasetQualityScopeDenied as error:
        raise HTTPException(status_code=403, detail=SCOPE_NOT_ASSIGNED_DETAIL) from error
    except (DatasetQualityMetricError, DatasetValidationError) as error:
        raise HTTPException(status_code=422, detail=METRICS_INVALID_SCOPE_DETAIL) from error
