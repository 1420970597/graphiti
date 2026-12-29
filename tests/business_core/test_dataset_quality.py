import pytest

from business_core.dataset_quality import (
    CATEGORY_METADATA_KEY_NOT_CONFIGURED,
    DATASET_QUALITY_SCHEMA_VERSION,
    DatasetQualityMetricError,
    compute_dataset_quality_metrics,
)
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
)
from business_core.documents import EvidenceRef


def _evidence(
    *,
    source_id: str = 'chunk-1',
    document_id: str | None = 'doc-1',
    page_start: int | None = 1,
    page_end: int | None = 1,
) -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id=source_id,
        document_id=document_id,
        source_title='Source document',
        page_start=page_start,
        page_end=page_end,
    )


def _sample(
    sample_id: str = 'sample-1',
    *,
    question: str = 'Question about evidence?',
    answer: str = 'Answer grounded in the source.',
    instruction: str = 'Use the provided evidence.',
    scenario_context: str = 'Scenario context',
    think: str | None = None,
    coverage_units: list[str] | None = None,
    evidence: list[EvidenceRef] | None = None,
    status: DatasetStatus = DatasetStatus.APPROVED,
    metadata: dict[str, object] | None = None,
) -> DatasetSample:
    return DatasetSample(
        sample_id=sample_id,
        task_id='task-1',
        scenario_id='scenario-1',
        scenario_version='1',
        question=question,
        think=think,
        answer=answer,
        instruction=instruction,
        scenario_context=scenario_context,
        evidence=[_evidence()] if evidence is None else evidence,
        coverage_units=['goal-a'] if coverage_units is None else coverage_units,
        status=status,
        provenance=GenerationProvenance(
            graph_version='graph-1',
            scenario_snapshot_id='scenario-1:1',
            model_id='model-1',
            prompt_version='prompt-1',
            generator_version='generator-1',
            schema_version='dataset.sample.v2',
        ),
        metadata={} if metadata is None else metadata,
    )


def test_empty_scope_metrics_keep_rates_undefined_instead_of_zero() -> None:
    metrics = compute_dataset_quality_metrics([], duplicate_format='alpaca')

    assert metrics.schema_version == DATASET_QUALITY_SCHEMA_VERSION
    assert metrics.sample_count == 0
    assert metrics.configuration.duplicate_format == 'alpaca'
    assert metrics.configuration.instruction_override_configured is False

    assert metrics.coverage.sample_coverage_rate.numerator == 0
    assert metrics.coverage.sample_coverage_rate.denominator == 0
    assert metrics.coverage.sample_coverage_rate.rate is None
    assert metrics.coverage.samples_without_coverage_units == 0
    assert metrics.coverage.unique_coverage_unit_count == 0
    assert metrics.coverage.coverage_unit_sample_counts == {}

    assert metrics.duplicates.duplicate_sample_rate.numerator == 0
    assert metrics.duplicates.duplicate_sample_rate.denominator == 0
    assert metrics.duplicates.duplicate_sample_rate.rate is None
    assert metrics.duplicates.duplicate_group_count == 0
    assert metrics.duplicates.duplicate_groups == []

    assert metrics.category_distribution.available is False
    assert metrics.category_distribution.unavailable_reason == CATEGORY_METADATA_KEY_NOT_CONFIGURED
    assert metrics.category_distribution.labeled_sample_rate is None

    assert metrics.source_distribution.reference_count == 0
    assert metrics.source_distribution.reference_kind_counts == {}
    assert metrics.source_distribution.document_sample_counts == {}
    assert metrics.source_distribution.distinct_document_count == 0
    assert metrics.source_distribution.samples_with_document_sources == 0
    assert metrics.source_distribution.samples_without_document_sources == 0

    assert metrics.evidence_support.support_rate.numerator == 0
    assert metrics.evidence_support.support_rate.denominator == 0
    assert metrics.evidence_support.support_rate.rate is None
    assert metrics.evidence_support.samples_without_evidence == 0
    assert metrics.evidence_support.samples_failing_validation == 0

    assert metrics.human_approval.status_counts == {
        'approved': 0,
        'draft': 0,
        'needs_review': 0,
        'rejected': 0,
    }
    assert metrics.human_approval.approval_rate.rate is None
    assert metrics.human_approval.reviewed_approval_rate.rate is None

    assert metrics.policy.read_only is True
    assert metrics.policy.thresholds_applied is False
    assert metrics.policy.export_gate_bypassed is False
    assert metrics.policy.review_gate_bypassed is False
    assert metrics.policy.model_calls_performed is False
    assert metrics.policy.teacher_calibration_included is False
    assert metrics.policy.semantic_support_claimed is False


def test_duplicate_and_coverage_calculations_are_deterministic() -> None:
    samples = [
        _sample(
            'sample-1',
            coverage_units=['goal-a', 'unit-1'],
            status=DatasetStatus.APPROVED,
        ),
        _sample(
            'sample-2',
            coverage_units=['goal-a', 'unit-2'],
            status=DatasetStatus.NEEDS_REVIEW,
        ),
        _sample(
            'sample-3',
            question='Different question?',
            answer='Different answer.',
            coverage_units=[],
            status=DatasetStatus.REJECTED,
        ),
        _sample(
            'sample-4',
            question='Another question?',
            answer='Another answer.',
            coverage_units=['goal-a'],
            status=DatasetStatus.DRAFT,
        ),
    ]

    metrics = compute_dataset_quality_metrics(list(reversed(samples)), duplicate_format='alpaca')

    assert metrics.sample_count == 4
    assert metrics.coverage.sample_coverage_rate.numerator == 3
    assert metrics.coverage.sample_coverage_rate.denominator == 4
    assert metrics.coverage.sample_coverage_rate.rate == pytest.approx(0.75)
    assert metrics.coverage.samples_without_coverage_units == 1
    assert metrics.coverage.unique_coverage_unit_count == 3
    assert metrics.coverage.coverage_unit_sample_counts == {
        'goal-a': 3,
        'unit-1': 1,
        'unit-2': 1,
    }

    assert metrics.duplicates.duplicate_group_count == 1
    assert len(metrics.duplicates.duplicate_groups) == 1
    assert metrics.duplicates.duplicate_groups[0].sample_ids == ['sample-1', 'sample-2']
    assert metrics.duplicates.duplicate_sample_rate.numerator == 2
    assert metrics.duplicates.duplicate_sample_rate.denominator == 4
    assert metrics.duplicates.duplicate_sample_rate.rate == pytest.approx(0.5)


def test_evidence_support_rate_uses_scoped_samples_as_explicit_denominator() -> None:
    supported = _sample('supported')
    without_evidence = _sample('without-evidence', evidence=[])
    invalid_location = _sample(
        'invalid-location',
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id='chunk-without-location',
                document_id='doc-1',
            )
        ],
    )

    metrics = compute_dataset_quality_metrics(
        [supported, without_evidence, invalid_location], duplicate_format='alpaca'
    )

    support = metrics.evidence_support
    assert support.support_rate.numerator == 1
    assert support.support_rate.denominator == 3
    assert support.support_rate.rate == pytest.approx(1 / 3)
    assert support.samples_without_evidence == 1
    assert support.samples_failing_validation == 1
    assert support.denominator_source == 'all_samples_in_configured_scope'
    assert support.validation_basis == 'evidence_reference_locations_and_provenance_fields'
    assert support.semantic_support_claimed is False

    failed_document_validation = compute_dataset_quality_metrics(
        [supported],
        duplicate_format='alpaca',
        evidence_validation_failed_sample_ids={supported.sample_id},
    )
    assert failed_document_validation.evidence_support.support_rate.numerator == 0
    assert failed_document_validation.evidence_support.support_rate.denominator == 1
    assert failed_document_validation.evidence_support.samples_failing_validation == 1


def test_source_and_configured_category_distributions_do_not_invent_labels() -> None:
    samples = [
        _sample(
            'sample-1',
            metadata={'category': 'alpha'},
            evidence=[
                _evidence(source_id='chunk-1', document_id='doc-1'),
                EvidenceRef(
                    kind='scenario_field',
                    source_id='scenario-field-1',
                    field_path='/situation/area',
                    excerpt='"training-area"',
                ),
            ],
        ),
        _sample(
            'sample-2',
            metadata={'category': 'beta'},
            evidence=[_evidence(source_id='chunk-2', document_id='doc-2')],
        ),
        _sample('sample-3', metadata={'category': '   '}, evidence=[]),
    ]

    metrics = compute_dataset_quality_metrics(
        samples, duplicate_format='alpaca', category_metadata_key='category'
    )

    category = metrics.category_distribution
    assert category.available is True
    assert category.unavailable_reason is None
    assert category.metadata_key == 'category'
    assert category.counts == {'alpha': 1, 'beta': 1}
    assert category.labeled_sample_count == 2
    assert category.unlabeled_sample_count == 1
    assert category.labeled_sample_rate is not None
    assert category.labeled_sample_rate.rate == pytest.approx(2 / 3)

    source = metrics.source_distribution
    assert source.reference_count == 3
    assert source.reference_kind_counts == {
        'document_chunk': 2,
        'scenario_field': 1,
    }
    assert source.distinct_document_count == 2
    assert source.document_sample_counts == {'doc-1': 1, 'doc-2': 1}
    assert source.samples_with_document_sources == 2
    assert source.samples_without_document_sources == 1


def test_category_distribution_preserves_zero_versus_unavailable() -> None:
    samples = [_sample('sample-1', metadata={})]

    unavailable = compute_dataset_quality_metrics(samples, duplicate_format='alpaca')
    assert unavailable.category_distribution.available is False
    assert unavailable.category_distribution.labeled_sample_rate is None

    configured_missing = compute_dataset_quality_metrics(
        samples, duplicate_format='alpaca', category_metadata_key='category'
    )
    category = configured_missing.category_distribution
    assert category.available is True
    assert category.counts == {}
    assert category.labeled_sample_count == 0
    assert category.unlabeled_sample_count == 1
    assert category.labeled_sample_rate is not None
    assert category.labeled_sample_rate.rate == 0.0


def test_status_mix_reports_approval_and_reviewed_approval_denominators() -> None:
    samples = [
        _sample('approved', status=DatasetStatus.APPROVED),
        _sample('draft', status=DatasetStatus.DRAFT, question='Draft?'),
        _sample('needs-review', status=DatasetStatus.NEEDS_REVIEW, question='Needs review?'),
        _sample('rejected', status=DatasetStatus.REJECTED, question='Rejected?'),
    ]

    metrics = compute_dataset_quality_metrics(samples, duplicate_format='alpaca')

    approval = metrics.human_approval
    assert approval.status_counts == {
        'approved': 1,
        'draft': 1,
        'needs_review': 1,
        'rejected': 1,
    }
    assert approval.approval_rate.numerator == 1
    assert approval.approval_rate.denominator == 4
    assert approval.approval_rate.rate == pytest.approx(0.25)
    assert approval.approval_rate_denominator == 'all_samples_in_configured_scope'
    assert approval.reviewed_approval_rate.numerator == 1
    assert approval.reviewed_approval_rate.denominator == 2
    assert approval.reviewed_approval_rate.rate == pytest.approx(0.5)
    assert approval.reviewed_approval_rate_denominator == 'approved_or_rejected_samples'


def test_duplicate_metric_requires_valid_projection_configuration() -> None:
    with pytest.raises(DatasetQualityMetricError, match='unsupported duplicate projection'):
        compute_dataset_quality_metrics([], duplicate_format='unknown')
    with pytest.raises(DatasetQualityMetricError, match='instruction override'):
        compute_dataset_quality_metrics(
            [_sample()], duplicate_format='sharegpt', instruction='override'
        )
