"""Deterministic cross-sample dataset quality metrics.

This first slice of TODO 10.2 computes descriptive metrics over samples supplied
by the caller: coverage-unit coverage, duplicate training content, configured
category distribution, source distribution, deterministic evidence/provenance
support, and human review status mix. It deliberately does not apply business
thresholds, call models, calibrate teacher rewards, certify semantic evidence
support, or change sample-review and export gates.

Every rate is ``None`` when its denominator is zero or the input is unavailable;
a defined zero rate is ``0.0``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from business_core.datasets import (
    PROVENANCE_REQUIRED_FIELDS,
    TRAINING_CONTENT_FORMATS,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    _validate_evidence_reference_payload,
    duplicate_training_content_groups,
)

DATASET_QUALITY_SCHEMA_VERSION = 'dataset.quality.v1'
CATEGORY_METADATA_KEY_NOT_CONFIGURED = 'category_metadata_key_not_configured'


class DatasetQualityMetricError(ValueError):
    """Raised for an invalid quality metric configuration."""


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


class QualityRatio(BaseModel):
    """A bounded count ratio; ``rate`` is null when the denominator is zero."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    rate: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode='after')
    def validate_defined_rate(self) -> QualityRatio:
        if self.numerator > self.denominator:
            raise ValueError('numerator must not exceed denominator')
        expected = None if self.denominator == 0 else self.numerator / self.denominator
        if expected is None:
            if self.rate is not None:
                raise ValueError('a ratio with a zero denominator must have a null rate')
        elif self.rate is None or not math.isclose(self.rate, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError('ratio rate must equal numerator / denominator')
        return self


def _ratio(numerator: int, denominator: int) -> QualityRatio:
    return QualityRatio(
        numerator=numerator,
        denominator=denominator,
        rate=None if denominator == 0 else numerator / denominator,
    )


class DatasetQualityConfiguration(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    duplicate_format: str
    include_think: bool
    instruction_override_configured: bool
    category_metadata_key: str | None = None


class DuplicateGroup(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    content_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    sample_ids: list[str] = Field(min_length=2)


class CoverageMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    sample_coverage_rate: QualityRatio
    samples_without_coverage_units: int = Field(ge=0)
    unique_coverage_unit_count: int = Field(ge=0)
    coverage_unit_sample_counts: dict[str, int] = Field(default_factory=dict)


class DuplicateMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    duplicate_sample_rate: QualityRatio
    duplicate_group_count: int = Field(ge=0)
    duplicate_groups: list[DuplicateGroup] = Field(default_factory=list)


class CategoryDistributionMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    available: bool
    unavailable_reason: str | None = None
    metadata_key: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    labeled_sample_count: int = Field(ge=0)
    unlabeled_sample_count: int = Field(ge=0)
    labeled_sample_rate: QualityRatio | None = None

    @model_validator(mode='after')
    def validate_availability(self) -> CategoryDistributionMetrics:
        if self.available:
            if self.unavailable_reason is not None:
                raise ValueError(
                    'available category distribution cannot have an unavailable reason'
                )
            if self.metadata_key is None:
                raise ValueError('available category distribution requires a metadata key')
        else:
            if not self.unavailable_reason:
                raise ValueError('unavailable category distribution requires a reason')
            if self.labeled_sample_rate is not None:
                raise ValueError('unavailable category distribution must not define a rate')
        return self


class SourceDistributionMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    reference_count: int = Field(ge=0)
    reference_kind_counts: dict[str, int] = Field(default_factory=dict)
    distinct_document_count: int = Field(ge=0)
    document_sample_counts: dict[str, int] = Field(default_factory=dict)
    samples_with_document_sources: int = Field(ge=0)
    samples_without_document_sources: int = Field(ge=0)


class EvidenceSupportMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    support_rate: QualityRatio
    samples_without_evidence: int = Field(ge=0)
    samples_failing_validation: int = Field(ge=0)
    denominator_source: Literal['all_samples_in_configured_scope'] = (
        'all_samples_in_configured_scope'
    )
    validation_basis: Literal['evidence_reference_locations_and_provenance_fields'] = (
        'evidence_reference_locations_and_provenance_fields'
    )
    semantic_support_claimed: Literal[False] = False


class HumanApprovalMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    status_counts: dict[str, int] = Field(default_factory=dict)
    approval_rate: QualityRatio
    reviewed_approval_rate: QualityRatio
    approval_rate_denominator: Literal['all_samples_in_configured_scope'] = (
        'all_samples_in_configured_scope'
    )
    reviewed_approval_rate_denominator: Literal['approved_or_rejected_samples'] = (
        'approved_or_rejected_samples'
    )


class DatasetQualityPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    read_only: Literal[True] = True
    descriptive_only: Literal[True] = True
    thresholds_applied: Literal[False] = False
    export_gate_bypassed: Literal[False] = False
    review_gate_bypassed: Literal[False] = False
    model_calls_performed: Literal[False] = False
    teacher_calibration_included: Literal[False] = False
    semantic_support_claimed: Literal[False] = False


class DatasetQualityMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    schema_version: Literal['dataset.quality.v1'] = DATASET_QUALITY_SCHEMA_VERSION
    sample_count: int = Field(ge=0)
    configuration: DatasetQualityConfiguration
    coverage: CoverageMetrics
    duplicates: DuplicateMetrics
    category_distribution: CategoryDistributionMetrics
    source_distribution: SourceDistributionMetrics
    evidence_support: EvidenceSupportMetrics
    human_approval: HumanApprovalMetrics
    policy: DatasetQualityPolicy = Field(default_factory=DatasetQualityPolicy)


def _evidence_and_provenance_valid(sample: DatasetSample) -> bool:
    for reference in sample.evidence:
        try:
            _validate_evidence_reference_payload(
                reference.model_dump(mode='json'), context='evidence'
            )
        except DatasetValidationError:
            return False
    for field_name in PROVENANCE_REQUIRED_FIELDS:
        if not _nonblank(getattr(sample.provenance, field_name)):
            return False
    for stage in sample.provenance.generation_stages.values():
        if not _nonblank(stage.model_id) or not _nonblank(stage.prompt_version):
            return False
    return True


def _validate_configuration(
    *,
    duplicate_format: str,
    include_think: bool,
    instruction: str | None,
    category_metadata_key: str | None,
) -> DatasetQualityConfiguration:
    if duplicate_format not in TRAINING_CONTENT_FORMATS:
        raise DatasetQualityMetricError(
            f'unsupported duplicate projection format: {duplicate_format}'
        )
    if instruction is not None:
        if not instruction.strip():
            raise DatasetQualityMetricError('instruction override must not be blank')
        if duplicate_format not in {'alpaca', 'llamafactory_sft'}:
            raise DatasetQualityMetricError(
                'instruction override is only supported for alpaca and llamafactory_sft'
            )
    if category_metadata_key is not None and not category_metadata_key.strip():
        raise DatasetQualityMetricError('category_metadata_key must not be blank')
    return DatasetQualityConfiguration(
        duplicate_format=duplicate_format,
        include_think=include_think,
        instruction_override_configured=instruction is not None,
        category_metadata_key=category_metadata_key,
    )


def compute_dataset_quality_metrics(
    samples: Sequence[DatasetSample],
    *,
    duplicate_format: str,
    include_think: bool = True,
    instruction: str | None = None,
    category_metadata_key: str | None = None,
    evidence_validation_failed_sample_ids: Collection[str] = (),
) -> DatasetQualityMetrics:
    """Compute descriptive quality metrics over an already scoped sample sequence.

    The caller is responsible for passing only samples the requesting principal
    may read. ``evidence_validation_failed_sample_ids`` lets a caller that has
    document-store context report document-bound evidence/provenance validation
    failures (for example, an authorized document with an invalid page or block
    locator) without removing those samples from the evidence denominator.
    Ordering of input samples does not affect the metric values or mapping-key
    order.
    """

    sample_list = list(samples)
    validation_failed_ids = set(evidence_validation_failed_sample_ids)
    configuration = _validate_configuration(
        duplicate_format=duplicate_format,
        include_think=include_think,
        instruction=instruction,
        category_metadata_key=category_metadata_key,
    )
    sample_count = len(sample_list)

    unit_sample_counts: Counter[str] = Counter()
    samples_with_coverage_units = 0
    for sample in sample_list:
        units = {unit for unit in sample.coverage_units if isinstance(unit, str) and unit.strip()}
        if units:
            samples_with_coverage_units += 1
        unit_sample_counts.update(units)
    coverage = CoverageMetrics(
        sample_coverage_rate=_ratio(samples_with_coverage_units, sample_count),
        samples_without_coverage_units=sample_count - samples_with_coverage_units,
        unique_coverage_unit_count=len(unit_sample_counts),
        coverage_unit_sample_counts=dict(sorted(unit_sample_counts.items())),
    )

    raw_duplicate_groups = duplicate_training_content_groups(
        sample_list,
        format_name=duplicate_format,
        include_think=include_think,
        instruction=instruction,
    )
    duplicate_groups = sorted(
        (
            DuplicateGroup(
                content_sha256=digest,
                sample_ids=sorted(sample_ids),
            )
            for digest, sample_ids in raw_duplicate_groups
        ),
        key=lambda group: group.content_sha256,
    )
    duplicate_sample_count = sum(len(group.sample_ids) for group in duplicate_groups)
    duplicates = DuplicateMetrics(
        duplicate_sample_rate=_ratio(duplicate_sample_count, sample_count),
        duplicate_group_count=len(duplicate_groups),
        duplicate_groups=duplicate_groups,
    )

    if category_metadata_key is None:
        category_distribution = CategoryDistributionMetrics(
            available=False,
            unavailable_reason=CATEGORY_METADATA_KEY_NOT_CONFIGURED,
            metadata_key=None,
            counts={},
            labeled_sample_count=0,
            unlabeled_sample_count=0,
            labeled_sample_rate=None,
        )
    else:
        category_counts: Counter[str] = Counter()
        labeled_sample_count = 0
        for sample in sample_list:
            value = sample.metadata.get(category_metadata_key)
            if isinstance(value, str) and value.strip():
                category_counts[value] += 1
                labeled_sample_count += 1
        category_distribution = CategoryDistributionMetrics(
            available=True,
            unavailable_reason=None,
            metadata_key=category_metadata_key,
            counts=dict(sorted(category_counts.items())),
            labeled_sample_count=labeled_sample_count,
            unlabeled_sample_count=sample_count - labeled_sample_count,
            labeled_sample_rate=_ratio(labeled_sample_count, sample_count),
        )

    reference_kind_counts: Counter[str] = Counter()
    document_sample_counts: Counter[str] = Counter()
    samples_with_document_sources = 0
    for sample in sample_list:
        document_ids = {
            reference.document_id
            for reference in sample.evidence
            if isinstance(reference.document_id, str) and reference.document_id.strip()
        }
        if document_ids:
            samples_with_document_sources += 1
        document_sample_counts.update(document_ids)
        for reference in sample.evidence:
            reference_kind_counts[reference.kind] += 1
    source_distribution = SourceDistributionMetrics(
        reference_count=sum(reference_kind_counts.values()),
        reference_kind_counts=dict(sorted(reference_kind_counts.items())),
        distinct_document_count=len(document_sample_counts),
        document_sample_counts=dict(sorted(document_sample_counts.items())),
        samples_with_document_sources=samples_with_document_sources,
        samples_without_document_sources=sample_count - samples_with_document_sources,
    )

    supported_sample_count = 0
    samples_without_evidence = 0
    samples_failing_validation = 0
    for sample in sample_list:
        if not sample.evidence:
            samples_without_evidence += 1
            continue
        if sample.sample_id not in validation_failed_ids and _evidence_and_provenance_valid(sample):
            supported_sample_count += 1
        else:
            samples_failing_validation += 1
    evidence_support = EvidenceSupportMetrics(
        support_rate=_ratio(supported_sample_count, sample_count),
        samples_without_evidence=samples_without_evidence,
        samples_failing_validation=samples_failing_validation,
    )

    status_counts = {status.value: 0 for status in DatasetStatus}
    for sample in sample_list:
        status_counts[sample.status.value] += 1
    approved_count = status_counts[DatasetStatus.APPROVED.value]
    rejected_count = status_counts[DatasetStatus.REJECTED.value]
    human_approval = HumanApprovalMetrics(
        status_counts=dict(sorted(status_counts.items())),
        approval_rate=_ratio(approved_count, sample_count),
        reviewed_approval_rate=_ratio(approved_count, approved_count + rejected_count),
    )

    return DatasetQualityMetrics(
        sample_count=sample_count,
        configuration=configuration,
        coverage=coverage,
        duplicates=duplicates,
        category_distribution=category_distribution,
        source_distribution=source_distribution,
        evidence_support=evidence_support,
        human_approval=human_approval,
    )


__all__ = [
    'CATEGORY_METADATA_KEY_NOT_CONFIGURED',
    'DATASET_QUALITY_SCHEMA_VERSION',
    'CategoryDistributionMetrics',
    'CoverageMetrics',
    'DatasetQualityConfiguration',
    'DatasetQualityMetricError',
    'DatasetQualityMetrics',
    'DatasetQualityPolicy',
    'DuplicateGroup',
    'DuplicateMetrics',
    'EvidenceSupportMetrics',
    'HumanApprovalMetrics',
    'QualityRatio',
    'SourceDistributionMetrics',
    'compute_dataset_quality_metrics',
]
