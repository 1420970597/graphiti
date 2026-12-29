"""Authorized scope selection for deterministic dataset quality metrics.

The metric computation lives in ``business_core.dataset_quality``. This module
loads only samples that are visible to the requesting principal under the same
graph/corpus scope predicates used by the sample read and export selection
paths, then computes the metrics without calling any model provider or changing
review/export state.

Samples with no evidence/documented source have no derivable corpus membership.
They are included only for unconstrained-corpus queries whose graph scope is
authorized, so they remain in the evidence-support denominator. Callers with an
assigned corpus scope or an explicit corpus filter exclude them rather than
inferring corpus membership.

Document/source scope authorization is separate from evidence validity: a
sample whose referenced documents are all accessible in its authorized graph
and corpus scope stays in the denominator even when its declarations, page
range, block locator, chunk link, or correction-dependency validity fails; those
failures are reported through ``evidence_validation_failed_sample_ids`` instead
of silently dropping the sample.
"""

from __future__ import annotations

import math
from uuid import UUID

from business_core.dataset_quality import (
    DEFAULT_MAX_LEAKAGE_COMPARISONS,
    DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES,
    DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS,
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    DEFAULT_SPLIT_METADATA_KEY,
    MAX_LEAKAGE_COMPARISONS_LIMIT,
    MAX_LEAKAGE_DETAIL_MATCHES_LIMIT,
    MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT,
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
    pinned_correction_document_ids,
    sample_correction_document_ids,
)
from graph_service.business.generation_router import (
    _can_read_unapproved_samples,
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
    split_metadata_key: str = Field(
        default=DEFAULT_SPLIT_METADATA_KEY,
        max_length=100,
    )
    near_duplicate_threshold: float = Field(
        default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
        gt=0,
        le=1,
    )
    max_leakage_comparisons: int = Field(
        default=DEFAULT_MAX_LEAKAGE_COMPARISONS,
        ge=1,
        le=MAX_LEAKAGE_COMPARISONS_LIMIT,
    )
    max_leakage_detail_matches: int = Field(
        default=DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES,
        ge=1,
        le=MAX_LEAKAGE_DETAIL_MATCHES_LIMIT,
    )
    max_leakage_exact_sample_ids: int = Field(
        default=DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS,
        ge=1,
        le=MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT,
    )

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

    @field_validator('split_metadata_key')
    @classmethod
    def validate_split_metadata_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('split_metadata_key must not be blank')
        return value

    @field_validator('near_duplicate_threshold', mode='before')
    @classmethod
    def reject_bool_near_duplicate_threshold(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError('near_duplicate_threshold must be finite and in the interval (0, 1]')
        return value

    @field_validator('near_duplicate_threshold')
    @classmethod
    def validate_near_duplicate_threshold(cls, value: float) -> float:
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError('near_duplicate_threshold must be finite and in the interval (0, 1]')
        return value

    @field_validator('max_leakage_comparisons', mode='before')
    @classmethod
    def validate_max_leakage_comparisons_type(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('max_leakage_comparisons must be an integer')
        return value

    @field_validator('max_leakage_detail_matches', mode='before')
    @classmethod
    def validate_max_leakage_detail_matches_type(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('max_leakage_detail_matches must be an integer')
        return value

    @field_validator('max_leakage_exact_sample_ids', mode='before')
    @classmethod
    def validate_max_leakage_exact_sample_ids_type(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError('max_leakage_exact_sample_ids must be an integer')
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


def _authorize_sample_source_scope(
    sample: DatasetSample,
    *,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
    requested_corpora: set[str],
    document_store: DocumentStore,
    business_repository: BusinessRepository,
) -> tuple[bool, bool]:
    """Return whether the sample's source scope is authorized and whether it has a document source."""

    document_ids: set[str] = set()
    for reference in sample.evidence:
        document_id = reference.document_id
        if reference.kind == 'scenario_field':
            if isinstance(document_id, str) and document_id.strip():
                document_ids.add(document_id)
            continue
        if not isinstance(document_id, str) or not document_id.strip():
            return False, bool(document_ids)
        document_ids.add(document_id)
    try:
        document_ids.update(sample_correction_document_ids(sample, business_repository))
        pinned_document_ids = pinned_correction_document_ids(sample)
    except ValueError:
        return False, bool(document_ids)
    if pinned_document_ids:
        document_ids.update(pinned_document_ids)
    for document_id in document_ids:
        document = document_store.get(document_id)
        if document is None or getattr(document, 'group_id', None) != graph_scope:
            return False, bool(document_ids)
        corpus_id = getattr(document, 'corpus_id', None)
        if not isinstance(corpus_id, str) or not corpus_id.strip():
            return False, bool(document_ids)
        if allowed_corpus_ids is not None and corpus_id not in allowed_corpus_ids:
            return False, bool(document_ids)
        if requested_corpora and corpus_id not in requested_corpora:
            return False, bool(document_ids)
    return True, bool(document_ids)


def _samples_for_quality_scope(
    scope: DatasetQualityScopeRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
) -> tuple[list[DatasetSample], set[str]]:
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
        return [], set()
    if allowed_corpus_ids is not None and not allowed_corpus_ids:
        return [], set()
    if (
        requested_corpora
        and allowed_corpus_ids is not None
        and not requested_corpora.intersection(allowed_corpus_ids)
    ):
        return [], set()
    corpus_constrained = allowed_corpus_ids is not None or bool(requested_corpora)

    samples: list[DatasetSample] = []
    evidence_validation_failed_sample_ids: set[str] = set()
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
        filter_document_sources=False,
        require_graph_scope=True,
        require_evidence=False,
        require_document_group_match=False,
        batch_rows=QUALITY_SELECTION_BATCH_SIZE,
        batch_bytes=QUALITY_HYDRATION_BATCH_BYTES,
    ):
        if (
            not _can_read_unapproved_samples(principal)
            and sample.status is not DatasetStatus.APPROVED
        ):
            continue
        sample_graph_scope = sample.metadata.get('graph_scope')
        if not isinstance(sample_graph_scope, str) or not sample_graph_scope.strip():
            continue
        if allowed_graph_scopes is not None and sample_graph_scope not in allowed_graph_scopes:
            continue
        if requested_graph_scopes and sample_graph_scope not in requested_graph_scopes:
            continue
        authorized, has_document_source = _authorize_sample_source_scope(
            sample,
            graph_scope=sample_graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
            requested_corpora=requested_corpora,
            document_store=document_store,
            business_repository=business_repository,
        )
        if not authorized:
            continue
        if not has_document_source and corpus_constrained:
            continue
        if sample.evidence and _sample_scope_errors(
            sample, principal, document_store, business_repository
        ):
            evidence_validation_failed_sample_ids.add(sample.sample_id)
        samples.append(sample)
    return samples, evidence_validation_failed_sample_ids


def evaluate_dataset_quality(
    scope: DatasetQualityScopeRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
) -> DatasetQualityMetrics:
    """Load the authorized configured sample scope and compute deterministic metrics."""

    samples, evidence_validation_failed_sample_ids = _samples_for_quality_scope(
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
        split_metadata_key=scope.split_metadata_key,
        near_duplicate_threshold=scope.near_duplicate_threshold,
        max_leakage_comparisons=scope.max_leakage_comparisons,
        max_leakage_detail_matches=scope.max_leakage_detail_matches,
        max_leakage_exact_sample_ids=scope.max_leakage_exact_sample_ids,
        evidence_validation_failed_sample_ids=evidence_validation_failed_sample_ids,
    )
