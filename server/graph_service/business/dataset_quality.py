"""Authorized scope selection for deterministic dataset quality metrics.

The metric computation lives in ``business_core.dataset_quality``. This module
loads only samples that are visible to the requesting principal under the same
graph/corpus scope predicates used by the sample read and export selection
paths, then computes the metrics without calling any model provider or changing
review/export state.
"""

from __future__ import annotations

from uuid import UUID

from business_core.dataset_quality import (
    DatasetQualityMetrics,
    compute_dataset_quality_metrics,
)
from business_core.datasets import (
    TRAINING_CONTENT_FORMATS,
    DatasetSample,
    DatasetStatus,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from graph_service.business.auth import BusinessPrincipal
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import (
    DatasetSampleRepository,
    document_sources_share_sqlite,
)
from graph_service.business.generation_router import (
    _can_read_unapproved_samples,
    _sample_matches_corpora,
    _sample_scope_errors,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_limits import (
    MAX_EXPORT_FILTER_BYTES,
    MAX_EXPORT_FILTER_ENTRY_LENGTH,
    MAX_EXPORT_TASK_ID_LENGTH,
    validate_text_list,
)

QUALITY_SELECTION_BATCH_SIZE = 256
QUALITY_HYDRATION_BATCH_BYTES = 16 * 1024 * 1024
SCOPE_NOT_ASSIGNED_DETAIL = 'dataset quality scope is not assigned'
METRICS_INVALID_SCOPE_DETAIL = (
    'dataset quality metrics could not be computed for the requested scope and format'
)


class DatasetQualityScopeDenied(Exception):
    """Raised when a requested quality scope is outside the caller's grants."""


class DatasetQualityScopeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    task_id: str | None = Field(default=None, max_length=MAX_EXPORT_TASK_ID_LENGTH)
    sample_ids: list[str] = Field(default_factory=list)
    scenario_id: UUID | None = None
    scenario_snapshot_version: int | None = Field(default=None, ge=1)
    coverage_units: list[str] = Field(default_factory=list)
    corpus_ids: list[str] = Field(default_factory=list)
    graph_scopes: list[str] = Field(default_factory=list)
    duplicate_format: str = 'alpaca'
    include_think: bool = True
    instruction: str | None = Field(default=None, max_length=5_000)
    category_metadata_key: str | None = Field(default=None, max_length=100)

    @field_validator('duplicate_format')
    @classmethod
    def validate_duplicate_format(cls, value: str) -> str:
        normalized = value.strip()
        if normalized not in TRAINING_CONTENT_FORMATS:
            raise ValueError('duplicate_format must be a supported export format')
        return normalized

    @field_validator('instruction')
    @classmethod
    def validate_instruction(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('instruction must not be blank')
        return value

    @field_validator('category_metadata_key')
    @classmethod
    def validate_category_metadata_key(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('category_metadata_key must not be blank')
        return value

    @field_validator('sample_ids', 'coverage_units', 'corpus_ids', 'graph_scopes')
    @classmethod
    def normalize_filter_values(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value if item.strip()]
        if len(normalized) != len(set(normalized)):
            raise ValueError('dataset quality filter values must be unique')
        return normalized

    @model_validator(mode='after')
    def validate_filter_limits(self) -> DatasetQualityScopeRequest:
        if self.instruction is not None and self.duplicate_format not in {
            'alpaca',
            'llamafactory_sft',
        }:
            raise ValueError('instruction is only supported for alpaca and llamafactory_sft')
        max_entries = {
            'sample_ids': 500,
            'coverage_units': 100,
            'corpus_ids': 100,
            'graph_scopes': 100,
        }
        for field_name, entry_limit in max_entries.items():
            validate_text_list(
                getattr(self, field_name),
                field_name=field_name,
                max_entries=entry_limit,
                max_entry_length=MAX_EXPORT_FILTER_ENTRY_LENGTH,
                max_bytes=MAX_EXPORT_FILTER_BYTES,
            )
        return self


def _samples_for_quality_scope(
    scope: DatasetQualityScopeRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
) -> list[DatasetSample]:
    can_access_all_scopes = principal.can_access_all_scopes
    allowed_graph_scopes = None if can_access_all_scopes else set(principal.graph_scopes or set())
    allowed_corpus_ids = None if can_access_all_scopes else set(principal.corpus_ids or set())
    requested_graph_scopes = set(scope.graph_scopes)
    requested_corpora = set(scope.corpus_ids)
    if not can_access_all_scopes and (
        any(
            graph_scope not in (allowed_graph_scopes or set())
            for graph_scope in requested_graph_scopes
        )
        or any(corpus_id not in (allowed_corpus_ids or set()) for corpus_id in requested_corpora)
    ):
        raise DatasetQualityScopeDenied(SCOPE_NOT_ASSIGNED_DETAIL)

    if allowed_graph_scopes is not None and not allowed_graph_scopes:
        return []
    document_corpus_ids = allowed_corpus_ids
    if requested_corpora:
        document_corpus_ids = (
            requested_corpora
            if document_corpus_ids is None
            else document_corpus_ids.intersection(requested_corpora)
        )
        if not document_corpus_ids:
            return []

    filter_document_sources = document_sources_share_sqlite(document_store, business_repository)
    samples: list[DatasetSample] = []
    for sample, _payload_bytes in repository.iter_list(
        task_id=scope.task_id,
        sample_ids=scope.sample_ids or None,
        scenario_id=str(scope.scenario_id) if scope.scenario_id is not None else None,
        scenario_version=(
            str(scope.scenario_snapshot_version)
            if scope.scenario_snapshot_version is not None
            else None
        ),
        coverage_units=set(scope.coverage_units) if scope.coverage_units else None,
        graph_scopes=requested_graph_scopes or None,
        allowed_graph_scopes=allowed_graph_scopes,
        allowed_corpus_ids=document_corpus_ids,
        filter_document_sources=filter_document_sources,
        require_graph_scope=True,
        require_evidence=True,
        require_document_group_match=True,
        batch_rows=QUALITY_SELECTION_BATCH_SIZE,
        batch_bytes=QUALITY_HYDRATION_BATCH_BYTES,
    ):
        if (
            not _can_read_unapproved_samples(principal)
            and sample.status is not DatasetStatus.APPROVED
        ):
            continue
        if _sample_scope_errors(sample, principal, document_store, business_repository):
            continue
        if requested_corpora and not _sample_matches_corpora(
            sample, requested_corpora, document_store, business_repository
        ):
            continue
        samples.append(sample)
    return samples


def evaluate_dataset_quality(
    scope: DatasetQualityScopeRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
) -> DatasetQualityMetrics:
    """Load the authorized configured sample scope and compute deterministic metrics."""

    samples = _samples_for_quality_scope(
        scope,
        repository=repository,
        business_repository=business_repository,
        document_store=document_store,
        principal=principal,
    )
    return compute_dataset_quality_metrics(
        samples,
        duplicate_format=scope.duplicate_format,
        include_think=scope.include_think,
        instruction=scope.instruction,
        category_metadata_key=scope.category_metadata_key,
    )
