import math

import pytest

from business_core.dataset_quality import (
    CATEGORY_METADATA_KEY_NOT_CONFIGURED,
    DATASET_QUALITY_SCHEMA_VERSION,
    DEFAULT_MAX_LEAKAGE_COMPARISONS,
    DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES,
    DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS,
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    DEFAULT_SPLIT_METADATA_KEY,
    LEAKAGE_ALGORITHM_VERSION,
    LEAKAGE_NORMALIZATION,
    MAX_LEAKAGE_COMPARISONS_LIMIT,
    MAX_LEAKAGE_DETAIL_MATCHES_LIMIT,
    MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT,
    DatasetQualityMetricError,
    compute_dataset_quality_metrics,
)
from business_core.datasets import (
    CandidateCompletion,
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    RewardScore,
    Rubric,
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


def _split_sample(
    sample_id: str,
    split: str | None,
    **kwargs: object,
) -> DatasetSample:
    metadata = dict(kwargs.pop('metadata', {}) or {})  # type: ignore[arg-type]
    if split is not None:
        metadata['split'] = split
    return _sample(sample_id, metadata=metadata, **kwargs)  # type: ignore[arg-type]


def _grpo_split_sample(
    sample_id: str,
    split: str,
    *,
    question: str,
    dimension_name: str,
) -> DatasetSample:
    base = _split_sample(
        sample_id,
        split,
        question=question,
        answer='Completion answer.',
        instruction='Use rubric.',
        scenario_context='Scenario context.',
    )
    rubric = Rubric(
        version='rubric-v1',
        dimensions={dimension_name: 'Correctness of the response.'},
    )
    completion = CandidateCompletion(
        completion_id='completion-1',
        answer='Completion answer.',
        reward=RewardScore(
            total=0.8,
            dimensions={dimension_name: 0.8},
            reward_model_version='teacher-v1',
        ),
    )
    return base.model_copy(update={'rubric': rubric, 'completions': [completion]})


def test_empty_scope_metrics_keep_rates_undefined_instead_of_zero() -> None:
    metrics = compute_dataset_quality_metrics([], duplicate_format='alpaca')

    assert metrics.schema_version == DATASET_QUALITY_SCHEMA_VERSION
    assert metrics.sample_count == 0
    assert metrics.configuration.duplicate_format == 'alpaca'
    assert metrics.configuration.instruction_override_configured is False
    assert metrics.configuration.split_metadata_key == DEFAULT_SPLIT_METADATA_KEY
    assert metrics.configuration.near_duplicate_threshold == DEFAULT_NEAR_DUPLICATE_THRESHOLD
    assert metrics.configuration.max_leakage_comparisons == DEFAULT_MAX_LEAKAGE_COMPARISONS
    assert metrics.configuration.max_leakage_detail_matches == (DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES)
    assert metrics.configuration.max_leakage_exact_sample_ids == (
        DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS
    )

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

    assert metrics.leakage.algorithm_version == LEAKAGE_ALGORITHM_VERSION
    assert metrics.leakage.normalization == LEAKAGE_NORMALIZATION
    assert metrics.leakage.split_metadata_key == 'split'
    assert metrics.leakage.near_duplicate_threshold == 0.8
    assert metrics.leakage.comparison_limit == DEFAULT_MAX_LEAKAGE_COMPARISONS
    assert metrics.leakage.detail_match_limit == DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES
    assert metrics.leakage.exact_sample_id_limit == DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS
    assert metrics.leakage.total_candidate_comparisons == 0
    assert metrics.leakage.performed_comparisons == 0
    assert metrics.leakage.skipped_comparisons == 0
    assert metrics.leakage.comparison_limit_reached is False
    assert metrics.leakage.split_sample_counts == {'train': 0, 'validation': 0, 'test': 0}
    assert metrics.leakage.assigned_sample_count == 0
    assert metrics.leakage.unassigned_sample_count == 0
    assert metrics.leakage.exact_match_count == 0
    assert metrics.leakage.returned_exact_match_count == 0
    assert metrics.leakage.near_duplicate_match_count == 0
    assert metrics.leakage.returned_near_duplicate_match_count == 0
    assert metrics.leakage.exact_match_details_truncated is False
    assert metrics.leakage.near_duplicate_match_details_truncated is False
    assert metrics.leakage.exact_sample_ids_truncated is False
    assert metrics.leakage.leakage_details_truncated is False
    assert metrics.leakage.exact_matches == []
    assert metrics.leakage.near_duplicate_matches == []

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
    assert metrics.policy.leakage_detection_included is True
    assert metrics.policy.sample_content_returned is False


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


def test_cross_split_exact_duplicates_report_sample_ids_and_split_pairs_deterministically() -> None:
    samples = [
        _split_sample('train-1', 'train'),
        _split_sample('validation-1', ' validation '),
        _split_sample('test-1', 'TEST'),
    ]

    metrics = compute_dataset_quality_metrics(samples, duplicate_format='alpaca')
    leakage = metrics.leakage

    assert leakage.algorithm_version == 'cross-split-leakage.v1'
    assert leakage.normalization == 'nfkc_casefold_token_jaccard.v1'
    assert leakage.split_metadata_key == 'split'
    assert leakage.near_duplicate_threshold == 0.8
    assert leakage.comparison_limit == 10_000
    assert leakage.total_candidate_comparisons == 3
    assert leakage.performed_comparisons == 3
    assert leakage.skipped_comparisons == 0
    assert leakage.comparison_limit_reached is False
    assert leakage.split_sample_counts == {'train': 1, 'validation': 1, 'test': 1}
    assert leakage.assigned_sample_count == 3
    assert leakage.unassigned_sample_count == 0
    assert leakage.exact_match_count == 3
    assert leakage.returned_exact_match_count == 3
    assert leakage.near_duplicate_match_count == 0
    assert leakage.returned_near_duplicate_match_count == 0
    assert leakage.exact_match_details_truncated is False
    assert leakage.exact_sample_ids_truncated is False
    assert leakage.leakage_details_truncated is False
    digest = metrics.duplicates.duplicate_groups[0].content_sha256
    assert [
        (match.split_a_sample_count, match.split_b_sample_count) for match in leakage.exact_matches
    ] == [(1, 1), (1, 1), (1, 1)]
    assert [
        (
            match.content_sha256,
            match.split_a,
            match.split_b,
            match.split_a_sample_ids,
            match.split_b_sample_ids,
        )
        for match in leakage.exact_matches
    ] == [
        (digest, 'train', 'validation', ['train-1'], ['validation-1']),
        (digest, 'train', 'test', ['train-1'], ['test-1']),
        (digest, 'validation', 'test', ['validation-1'], ['test-1']),
    ]
    assert leakage.near_duplicate_matches == []

    reversed_metrics = compute_dataset_quality_metrics(
        list(reversed(samples)), duplicate_format='alpaca'
    )
    assert reversed_metrics.model_dump(mode='json') == metrics.model_dump(mode='json')


def test_cross_split_near_duplicates_report_similarity_and_are_order_independent() -> None:
    train = _split_sample(
        'train-near',
        'train',
        question='What is the capital city of France?',
    )
    validation = _split_sample(
        'validation-near',
        'validation',
        question='what is the capital of france?',
    )
    test = _split_sample(
        'test-far',
        'test',
        question='Explain photosynthesis in plants.',
    )

    metrics = compute_dataset_quality_metrics([validation, test, train], duplicate_format='alpaca')
    leakage = metrics.leakage

    assert metrics.duplicates.duplicate_group_count == 0
    assert leakage.exact_matches == []
    assert leakage.near_duplicate_match_count == 1
    match = leakage.near_duplicate_matches[0]
    assert (match.split_a, match.split_b) == ('train', 'validation')
    assert (match.sample_id_a, match.sample_id_b) == ('train-near', 'validation-near')
    assert 0.8 <= match.similarity < 1.0

    reversed_metrics = compute_dataset_quality_metrics(
        [train, test, validation], duplicate_format='alpaca'
    )
    assert reversed_metrics.model_dump(mode='json') == metrics.model_dump(mode='json')


def test_same_split_duplicates_and_near_duplicates_are_not_leakage() -> None:
    samples = [
        _split_sample('train-exact-1', 'train'),
        _split_sample('train-exact-2', 'train'),
        _split_sample(
            'validation-near-1',
            'validation',
            question='What is the capital city of France?',
        ),
        _split_sample(
            'validation-near-2',
            'validation',
            question='What is the capital of France?',
        ),
        _split_sample(
            'test-far',
            'test',
            question='Explain photosynthesis in plants.',
        ),
    ]

    metrics = compute_dataset_quality_metrics(samples, duplicate_format='alpaca')

    assert metrics.duplicates.duplicate_group_count == 1
    assert metrics.duplicates.duplicate_groups[0].sample_ids == [
        'train-exact-1',
        'train-exact-2',
    ]
    assert metrics.leakage.exact_matches == []
    assert metrics.leakage.near_duplicate_matches == []
    assert metrics.leakage.exact_match_count == 0
    assert metrics.leakage.near_duplicate_match_count == 0
    assert metrics.leakage.total_candidate_comparisons == 8
    assert metrics.leakage.performed_comparisons == 8


def test_missing_or_unrecognized_splits_are_omitted_and_reported() -> None:
    samples = [
        _split_sample('assigned-train', 'train'),
        _split_sample('missing-split', None),
        _split_sample('unknown-split', 'dev'),
        _split_sample('blank-split', '   '),
        _sample('non-string-split', metadata={'split': 42}),
    ]

    metrics = compute_dataset_quality_metrics(samples, duplicate_format='alpaca')
    leakage = metrics.leakage

    assert leakage.split_sample_counts == {'train': 1, 'validation': 0, 'test': 0}
    assert leakage.assigned_sample_count == 1
    assert leakage.unassigned_sample_count == 4
    assert leakage.exact_matches == []
    assert leakage.near_duplicate_matches == []
    assert leakage.total_candidate_comparisons == 0
    assert leakage.performed_comparisons == 0
    assert leakage.skipped_comparisons == 0
    assert leakage.comparison_limit_reached is False
    assert metrics.duplicates.duplicate_group_count == 1
    assert metrics.duplicates.duplicate_groups[0].sample_ids == [
        'assigned-train',
        'blank-split',
        'missing-split',
        'non-string-split',
        'unknown-split',
    ]


def test_custom_split_metadata_key_and_split_label_normalization() -> None:
    samples = [
        _sample('custom-train', metadata={'dataset_split': ' Train '}),
        _sample('custom-validation', metadata={'dataset_split': 'VALIDATION'}),
        _sample('ignored-default-key', metadata={'split': 'test'}),
    ]

    metrics = compute_dataset_quality_metrics(
        samples,
        duplicate_format='alpaca',
        split_metadata_key='dataset_split',
    )
    leakage = metrics.leakage

    assert leakage.split_metadata_key == 'dataset_split'
    assert leakage.split_sample_counts == {'train': 1, 'validation': 1, 'test': 0}
    assert leakage.assigned_sample_count == 2
    assert leakage.unassigned_sample_count == 1
    assert leakage.exact_match_count == 1
    match = leakage.exact_matches[0]
    assert (match.split_a, match.split_b) == ('train', 'validation')
    assert match.split_a_sample_ids == ['custom-train']
    assert match.split_b_sample_ids == ['custom-validation']


def test_leakage_threshold_boundary_is_inclusive_and_configuration_is_validated() -> None:
    train = _split_sample('train-a', 'train', question='alpha beta gamma delta')
    validation = _split_sample('validation-b', 'validation', question='alpha beta gamma epsilon')

    baseline = compute_dataset_quality_metrics(
        [train, validation],
        duplicate_format='alpaca',
        near_duplicate_threshold=0.01,
    )
    assert len(baseline.leakage.near_duplicate_matches) == 1
    similarity = baseline.leakage.near_duplicate_matches[0].similarity
    assert 0 < similarity < 1

    at_boundary = compute_dataset_quality_metrics(
        [train, validation],
        duplicate_format='alpaca',
        near_duplicate_threshold=similarity,
    )
    assert len(at_boundary.leakage.near_duplicate_matches) == 1

    above_boundary = compute_dataset_quality_metrics(
        [train, validation],
        duplicate_format='alpaca',
        near_duplicate_threshold=math.nextafter(similarity, 1.0),
    )
    assert above_boundary.leakage.near_duplicate_matches == []

    normalized_train = _split_sample('norm-train', 'train', question='Hello,   World!')
    normalized_test = _split_sample('norm-test', 'test', question=' hello world ')
    normalized = compute_dataset_quality_metrics(
        [normalized_train, normalized_test],
        duplicate_format='alpaca',
        near_duplicate_threshold=1.0,
    )
    assert len(normalized.leakage.near_duplicate_matches) == 1
    assert normalized.leakage.near_duplicate_matches[0].similarity == 1.0

    for invalid_threshold in (0, -0.1, 1.1, float('nan'), float('inf'), True):
        with pytest.raises(DatasetQualityMetricError, match='near_duplicate_threshold'):
            compute_dataset_quality_metrics(
                [],
                duplicate_format='alpaca',
                near_duplicate_threshold=invalid_threshold,  # type: ignore[arg-type]
            )
    for invalid_limit in (0, -1, MAX_LEAKAGE_COMPARISONS_LIMIT + 1, True):
        with pytest.raises(DatasetQualityMetricError, match='max_leakage_comparisons'):
            compute_dataset_quality_metrics(
                [],
                duplicate_format='alpaca',
                max_leakage_comparisons=invalid_limit,  # type: ignore[arg-type]
            )
    for invalid_limit in (0, -1, MAX_LEAKAGE_DETAIL_MATCHES_LIMIT + 1, True):
        with pytest.raises(DatasetQualityMetricError, match='max_leakage_detail_matches'):
            compute_dataset_quality_metrics(
                [],
                duplicate_format='alpaca',
                max_leakage_detail_matches=invalid_limit,  # type: ignore[arg-type]
            )
    for invalid_limit in (0, -1, MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT + 1, True):
        with pytest.raises(DatasetQualityMetricError, match='max_leakage_exact_sample_ids'):
            compute_dataset_quality_metrics(
                [],
                duplicate_format='alpaca',
                max_leakage_exact_sample_ids=invalid_limit,  # type: ignore[arg-type]
            )
    with pytest.raises(DatasetQualityMetricError, match='split_metadata_key'):
        compute_dataset_quality_metrics(
            [],
            duplicate_format='alpaca',
            split_metadata_key='   ',
        )


def test_bounded_leakage_comparisons_truncate_deterministically() -> None:
    samples = [
        _split_sample('train-a', 'train', question='alpha train one'),
        _split_sample('train-b', 'train', question='bravo train two'),
        _split_sample('validation-a', 'validation', question='charlie validation one'),
        _split_sample('validation-b', 'validation', question='delta validation two'),
        _split_sample('test-a', 'test', question='echo test one'),
    ]

    metrics = compute_dataset_quality_metrics(
        samples,
        duplicate_format='alpaca',
        near_duplicate_threshold=0.01,
        max_leakage_comparisons=3,
    )
    leakage = metrics.leakage

    assert leakage.comparison_limit == 3
    assert leakage.total_candidate_comparisons == 8
    assert leakage.performed_comparisons == 3
    assert leakage.skipped_comparisons == 5
    assert leakage.comparison_limit_reached is True
    assert [(match.sample_id_a, match.sample_id_b) for match in leakage.near_duplicate_matches] == [
        ('train-a', 'validation-a'),
        ('train-a', 'validation-b'),
        ('train-b', 'validation-a'),
    ]

    reversed_metrics = compute_dataset_quality_metrics(
        list(reversed(samples)),
        duplicate_format='alpaca',
        near_duplicate_threshold=0.01,
        max_leakage_comparisons=3,
    )
    assert reversed_metrics.model_dump(mode='json') == metrics.model_dump(mode='json')

    complete = compute_dataset_quality_metrics(
        samples,
        duplicate_format='alpaca',
        near_duplicate_threshold=0.01,
        max_leakage_comparisons=8,
    )
    assert complete.leakage.performed_comparisons == 8
    assert complete.leakage.skipped_comparisons == 0
    assert complete.leakage.comparison_limit_reached is False


def test_near_duplicate_tokens_match_between_alpaca_and_sharegpt() -> None:
    train = _split_sample(
        'train-format',
        'train',
        question='What is the capital city of France?',
    )
    validation = _split_sample(
        'validation-format',
        'validation',
        question='What is the capital of France?',
    )

    alpaca = compute_dataset_quality_metrics([train, validation], duplicate_format='alpaca')
    sharegpt = compute_dataset_quality_metrics([train, validation], duplicate_format='sharegpt')

    assert len(alpaca.leakage.near_duplicate_matches) == 1
    assert len(sharegpt.leakage.near_duplicate_matches) == 1
    assert sharegpt.leakage.near_duplicate_matches[0].similarity == pytest.approx(
        alpaca.leakage.near_duplicate_matches[0].similarity
    )


def test_grpo_near_duplicate_tokens_include_rubric_dimension_labels() -> None:
    train = _grpo_split_sample(
        'train-grpo',
        'train',
        question='Question about evidence?',
        dimension_name='accuracy',
    )
    same_validation = _grpo_split_sample(
        'validation-grpo-same',
        'validation',
        question='question about evidence! ',
        dimension_name='accuracy',
    )
    renamed_validation = _grpo_split_sample(
        'validation-grpo-renamed',
        'validation',
        question='question about evidence! ',
        dimension_name='safety',
    )

    same = compute_dataset_quality_metrics(
        [train, same_validation],
        duplicate_format='grpo',
        near_duplicate_threshold=1.0,
    )
    assert same.leakage.exact_matches == []
    assert len(same.leakage.near_duplicate_matches) == 1
    assert same.leakage.near_duplicate_matches[0].similarity == 1.0

    renamed = compute_dataset_quality_metrics(
        [train, renamed_validation],
        duplicate_format='grpo',
        near_duplicate_threshold=1.0,
    )
    assert renamed.leakage.exact_matches == []
    assert renamed.leakage.near_duplicate_matches == []

    renamed_low_threshold = compute_dataset_quality_metrics(
        [train, renamed_validation],
        duplicate_format='grpo',
        near_duplicate_threshold=0.01,
    )
    assert len(renamed_low_threshold.leakage.near_duplicate_matches) == 1
    assert renamed_low_threshold.leakage.near_duplicate_matches[0].similarity < 1.0


def test_cjk_hiragana_katakana_and_hangul_near_duplicates_are_detected() -> None:
    japanese_train = _split_sample(
        'ja-train',
        'train',
        question='これはテストです',
        answer='',
        instruction='',
        scenario_context='',
    )
    japanese_validation = _split_sample(
        'ja-validation',
        'validation',
        question='これはテストでず',
        answer='',
        instruction='',
        scenario_context='',
    )
    japanese = compute_dataset_quality_metrics(
        [japanese_train, japanese_validation],
        duplicate_format='alpaca',
        near_duplicate_threshold=0.7,
    )
    assert len(japanese.leakage.near_duplicate_matches) == 1
    assert 0 < japanese.leakage.near_duplicate_matches[0].similarity < 1

    korean_train = _split_sample(
        'ko-train',
        'train',
        question='안녕하세요반갑습니다',
        answer='',
        instruction='',
        scenario_context='',
    )
    korean_validation = _split_sample(
        'ko-validation',
        'validation',
        question='안녕하세요반갑습니당',
        answer='',
        instruction='',
        scenario_context='',
    )
    korean = compute_dataset_quality_metrics(
        [korean_train, korean_validation],
        duplicate_format='alpaca',
        near_duplicate_threshold=0.7,
    )
    assert len(korean.leakage.near_duplicate_matches) == 1
    assert 0 < korean.leakage.near_duplicate_matches[0].similarity < 1


def test_leakage_detail_records_are_bounded_and_report_truncation() -> None:
    samples = [
        _split_sample('train-a', 'train', question='alpha train one'),
        _split_sample('train-b', 'train', question='bravo train two'),
        _split_sample('validation-a', 'validation', question='charlie validation one'),
        _split_sample('validation-b', 'validation', question='delta validation two'),
    ]

    metrics = compute_dataset_quality_metrics(
        samples,
        duplicate_format='alpaca',
        near_duplicate_threshold=0.01,
        max_leakage_detail_matches=2,
    )
    leakage = metrics.leakage

    assert leakage.near_duplicate_match_count == 4
    assert leakage.returned_near_duplicate_match_count == 2
    assert len(leakage.near_duplicate_matches) == 2
    assert leakage.near_duplicate_match_details_truncated is True
    assert leakage.exact_match_details_truncated is False
    assert leakage.leakage_details_truncated is True
    assert leakage.detail_match_limit == 2
    assert [(match.sample_id_a, match.sample_id_b) for match in leakage.near_duplicate_matches] == [
        ('train-a', 'validation-a'),
        ('train-a', 'validation-b'),
    ]


def test_exact_sample_ids_and_exact_detail_records_are_bounded() -> None:
    samples = [_split_sample(f'train-{index}', 'train') for index in range(4)] + [
        _split_sample(f'validation-{index}', 'validation') for index in range(4)
    ]
    metrics = compute_dataset_quality_metrics(
        samples,
        duplicate_format='alpaca',
        max_leakage_detail_matches=10,
        max_leakage_exact_sample_ids=2,
    )
    leakage = metrics.leakage
    assert leakage.exact_match_count == 1
    assert leakage.returned_exact_match_count == 1
    match = leakage.exact_matches[0]
    assert (match.split_a_sample_count, match.split_b_sample_count) == (4, 4)
    assert match.split_a_sample_ids == ['train-0', 'train-1']
    assert match.split_b_sample_ids == ['validation-0', 'validation-1']
    assert leakage.exact_match_details_truncated is False
    assert leakage.exact_sample_ids_truncated is True
    assert leakage.leakage_details_truncated is True
    assert leakage.exact_sample_id_limit == 2

    distinct_samples = [
        _split_sample(f'train-distinct-{index}', 'train', question=f'Question alpha {index}?')
        for index in range(3)
    ] + [
        _split_sample(
            f'validation-distinct-{index}',
            'validation',
            question=f'Question alpha {index}?',
        )
        for index in range(3)
    ]
    truncated_records = compute_dataset_quality_metrics(
        distinct_samples,
        duplicate_format='alpaca',
        max_leakage_detail_matches=2,
    )
    record_leakage = truncated_records.leakage
    assert record_leakage.exact_match_count == 3
    assert record_leakage.returned_exact_match_count == 2
    assert len(record_leakage.exact_matches) == 2
    assert record_leakage.exact_match_details_truncated is True
    assert record_leakage.exact_sample_ids_truncated is False
    assert record_leakage.leakage_details_truncated is True
