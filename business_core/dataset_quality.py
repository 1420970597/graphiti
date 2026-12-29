"""Deterministic cross-sample dataset quality metrics.

TODO 10.2 computes descriptive metrics over samples supplied by the caller:
coverage-unit coverage, duplicate training content, configured category
distribution, source distribution, deterministic evidence/provenance support,
and human review status mix.

TODO 10.3 adds a read-only cross-split leakage slice for train, validation, and
test samples. Split labels come from a configured sample metadata key and are
matched only for the normalized labels ``train``, ``validation``, and ``test``;
missing or unrecognized labels are omitted from leakage comparisons and counted
as unassigned. Exact cross-split matches reuse the format-specific training
content digest. Near-duplicate matches compare format-semantic lexical token
sets after deterministic NFKC, casefold, and whitespace normalization using
Jaccard similarity at an inclusive configured threshold, with bounded
cross-split comparisons. The tokenizer excludes format/role structure constants
such as ShareGPT role labels and preserves GRPO rubric dimension labels, and
splits Han, Hiragana, Katakana, and Hangul characters into tokens. The report
contains bounded sample ID, split-pair, digest, and similarity details with
explicit total/returned counts and truncation flags; it never contains sample
text or cross-scope samples.

This module deliberately does not apply business blocking thresholds, call
models, calibrate teacher rewards, certify semantic evidence support, or change
sample-review and export gates.

Every rate is ``None`` when its denominator is zero or the input is unavailable;
a defined zero rate is ``0.0``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from business_core.datasets import (
    PROVENANCE_REQUIRED_FIELDS,
    TRAINING_CONTENT_FORMATS,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    _validate_evidence_reference_payload,
    duplicate_training_content_groups,
    training_content_projection,
)

DATASET_QUALITY_SCHEMA_VERSION = 'dataset.quality.v2'
CATEGORY_METADATA_KEY_NOT_CONFIGURED = 'category_metadata_key_not_configured'

LEAKAGE_ALGORITHM_VERSION = 'cross-split-leakage.v1'
LEAKAGE_NORMALIZATION = 'nfkc_casefold_token_jaccard.v1'
DEFAULT_SPLIT_METADATA_KEY = 'split'
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.8
DEFAULT_MAX_LEAKAGE_COMPARISONS = 10_000
MAX_LEAKAGE_COMPARISONS_LIMIT = 100_000
DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES = 100
MAX_LEAKAGE_DETAIL_MATCHES_LIMIT = 500
DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS = 20
MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT = 100
LeakageSplit = Literal['train', 'validation', 'test']
LEAKAGE_SPLITS: tuple[LeakageSplit, ...] = ('train', 'validation', 'test')
LEAKAGE_SPLIT_PAIRS: tuple[tuple[LeakageSplit, LeakageSplit], ...] = (
    ('train', 'validation'),
    ('train', 'test'),
    ('validation', 'test'),
)
_SPLIT_ORDER: dict[LeakageSplit, int] = {split: index for index, split in enumerate(LEAKAGE_SPLITS)}
_SPLIT_VALUES: dict[str, LeakageSplit] = {split: split for split in LEAKAGE_SPLITS}
_TOKEN_PATTERN = re.compile(r'[^\W_]+', re.UNICODE)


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
    split_metadata_key: str = DEFAULT_SPLIT_METADATA_KEY
    near_duplicate_threshold: float = Field(gt=0, le=1)
    max_leakage_comparisons: int = Field(ge=1, le=MAX_LEAKAGE_COMPARISONS_LIMIT)
    max_leakage_detail_matches: int = Field(ge=1, le=MAX_LEAKAGE_DETAIL_MATCHES_LIMIT)
    max_leakage_exact_sample_ids: int = Field(ge=1, le=MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT)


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


class ExactCrossSplitLeakageMatch(BaseModel):
    """One exact training-content group that spans two canonical splits.

    ``split_a_sample_count`` and ``split_b_sample_count`` are the complete
    matching-ID counts before the deterministic per-list output cap. The ID
    lists contain at most the configured exact sample ID limit.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    content_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    split_a: LeakageSplit
    split_b: LeakageSplit
    split_a_sample_count: int = Field(ge=1)
    split_b_sample_count: int = Field(ge=1)
    split_a_sample_ids: list[str] = Field(min_length=1)
    split_b_sample_ids: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_sample_id_counts(self) -> ExactCrossSplitLeakageMatch:
        if len(self.split_a_sample_ids) > self.split_a_sample_count:
            raise ValueError('split_a_sample_ids must not exceed split_a_sample_count')
        if len(self.split_b_sample_ids) > self.split_b_sample_count:
            raise ValueError('split_b_sample_ids must not exceed split_b_sample_count')
        return self


class NearDuplicateCrossSplitLeakageMatch(BaseModel):
    """One bounded near-duplicate comparison across two different splits."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    split_a: LeakageSplit
    split_b: LeakageSplit
    sample_id_a: str = Field(min_length=1)
    sample_id_b: str = Field(min_length=1)
    similarity: float = Field(ge=0, le=1)


class DatasetLeakageMetrics(BaseModel):
    """Cross-split leakage counts and deterministically bounded detail records.

    ``exact_match_count`` is the total number of exact digest/split-pair groups
    detected; ``returned_exact_match_count`` is the number included in
    ``exact_matches``. ``near_duplicate_match_count`` is the total number of
    near-duplicate pairs detected among the performed comparisons;
    ``returned_near_duplicate_match_count`` is the number included in
    ``near_duplicate_matches``. Each detail list is independently capped at
    ``detail_match_limit`` and each exact split-side sample ID list is capped at
    ``exact_sample_id_limit``. Truncation flags make omitted detail records or
    sample IDs explicit, and ``comparison_limit_reached`` separately marks
    bounded comparison coverage.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    algorithm_version: Literal['cross-split-leakage.v1'] = LEAKAGE_ALGORITHM_VERSION
    normalization: Literal['nfkc_casefold_token_jaccard.v1'] = LEAKAGE_NORMALIZATION
    split_metadata_key: str = Field(min_length=1)
    near_duplicate_threshold: float = Field(gt=0, le=1)
    comparison_limit: int = Field(ge=1)
    detail_match_limit: int = Field(ge=1)
    exact_sample_id_limit: int = Field(ge=1)
    total_candidate_comparisons: int = Field(ge=0)
    performed_comparisons: int = Field(ge=0)
    skipped_comparisons: int = Field(ge=0)
    comparison_limit_reached: bool
    split_sample_counts: dict[str, int] = Field(default_factory=dict)
    assigned_sample_count: int = Field(ge=0)
    unassigned_sample_count: int = Field(ge=0)
    exact_match_count: int = Field(ge=0)
    returned_exact_match_count: int = Field(ge=0)
    near_duplicate_match_count: int = Field(ge=0)
    returned_near_duplicate_match_count: int = Field(ge=0)
    exact_match_details_truncated: bool
    near_duplicate_match_details_truncated: bool
    exact_sample_ids_truncated: bool
    leakage_details_truncated: bool
    exact_matches: list[ExactCrossSplitLeakageMatch] = Field(default_factory=list)
    near_duplicate_matches: list[NearDuplicateCrossSplitLeakageMatch] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_counts(self) -> DatasetLeakageMetrics:
        if self.performed_comparisons > self.total_candidate_comparisons:
            raise ValueError('performed comparisons must not exceed candidate comparisons')
        if self.performed_comparisons + self.skipped_comparisons != (
            self.total_candidate_comparisons
        ):
            raise ValueError('performed and skipped comparisons must sum to total candidates')
        if self.comparison_limit_reached != (self.skipped_comparisons > 0):
            raise ValueError('comparison_limit_reached must match skipped comparisons')
        if set(self.split_sample_counts) != set(LEAKAGE_SPLITS):
            raise ValueError('split_sample_counts must include train, validation, and test')
        if sum(self.split_sample_counts.values()) != self.assigned_sample_count:
            raise ValueError('split_sample_counts must sum to assigned_sample_count')
        if self.returned_exact_match_count != len(self.exact_matches):
            raise ValueError('returned_exact_match_count must equal exact_matches length')
        if self.returned_near_duplicate_match_count != len(self.near_duplicate_matches):
            raise ValueError(
                'returned_near_duplicate_match_count must equal near_duplicate_matches length'
            )
        if self.returned_exact_match_count > self.exact_match_count:
            raise ValueError('returned_exact_match_count must not exceed exact_match_count')
        if self.returned_near_duplicate_match_count > self.near_duplicate_match_count:
            raise ValueError(
                'returned_near_duplicate_match_count must not exceed near_duplicate_match_count'
            )
        if self.returned_exact_match_count > self.detail_match_limit:
            raise ValueError('returned_exact_match_count must not exceed detail_match_limit')
        if self.returned_near_duplicate_match_count > self.detail_match_limit:
            raise ValueError(
                'returned_near_duplicate_match_count must not exceed detail_match_limit'
            )
        if self.exact_match_details_truncated != (
            self.exact_match_count > self.returned_exact_match_count
        ):
            raise ValueError('exact_match_details_truncated must match omitted exact details')
        if self.near_duplicate_match_details_truncated != (
            self.near_duplicate_match_count > self.returned_near_duplicate_match_count
        ):
            raise ValueError(
                'near_duplicate_match_details_truncated must match omitted near details'
            )
        expected_sample_ids_truncated = any(
            len(match.split_a_sample_ids) < match.split_a_sample_count
            or len(match.split_b_sample_ids) < match.split_b_sample_count
            for match in self.exact_matches
        )
        if self.exact_sample_ids_truncated != expected_sample_ids_truncated:
            raise ValueError('exact_sample_ids_truncated must match truncated sample ID lists')
        expected_details_truncated = (
            self.exact_match_details_truncated
            or self.near_duplicate_match_details_truncated
            or self.exact_sample_ids_truncated
        )
        if self.leakage_details_truncated != expected_details_truncated:
            raise ValueError('leakage_details_truncated must reflect all detail truncation flags')
        return self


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
    leakage_detection_included: Literal[True] = True
    sample_content_returned: Literal[False] = False


class DatasetQualityMetrics(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    schema_version: Literal['dataset.quality.v2'] = DATASET_QUALITY_SCHEMA_VERSION
    sample_count: int = Field(ge=0)
    configuration: DatasetQualityConfiguration
    coverage: CoverageMetrics
    duplicates: DuplicateMetrics
    leakage: DatasetLeakageMetrics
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


def _validate_near_duplicate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetQualityMetricError('near_duplicate_threshold must be a finite number')
    threshold = float(value)
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise DatasetQualityMetricError(
            'near_duplicate_threshold must be finite and in the interval (0, 1]'
        )
    return threshold


def _validate_max_leakage_comparisons(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetQualityMetricError('max_leakage_comparisons must be an integer')
    if not 1 <= value <= MAX_LEAKAGE_COMPARISONS_LIMIT:
        raise DatasetQualityMetricError(
            f'max_leakage_comparisons must be between 1 and {MAX_LEAKAGE_COMPARISONS_LIMIT}'
        )
    return value


def _validate_max_leakage_detail_matches(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetQualityMetricError('max_leakage_detail_matches must be an integer')
    if not 1 <= value <= MAX_LEAKAGE_DETAIL_MATCHES_LIMIT:
        raise DatasetQualityMetricError(
            f'max_leakage_detail_matches must be between 1 and {MAX_LEAKAGE_DETAIL_MATCHES_LIMIT}'
        )
    return value


def _validate_max_leakage_exact_sample_ids(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetQualityMetricError('max_leakage_exact_sample_ids must be an integer')
    if not 1 <= value <= MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT:
        raise DatasetQualityMetricError(
            f'max_leakage_exact_sample_ids must be between 1 and '
            f'{MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT}'
        )
    return value


def _validate_split_metadata_key(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetQualityMetricError('split_metadata_key must not be blank')
    return value


def _sample_split(sample: DatasetSample, split_metadata_key: str) -> LeakageSplit | None:
    value = sample.metadata.get(split_metadata_key)
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    return _SPLIT_VALUES.get(normalized)


def _leakage_projection_fragments(
    projection: Any,
    *,
    format_name: str,
) -> list[str]:
    """Return semantic text fragments from one format's training projection.

    Only fields consumed as training content are included. ShareGPT role labels
    and other structural projection keys/constants are excluded, while GRPO
    rubric and reward dimension names remain because they change the prompt's
    evaluation semantics.
    """

    if not isinstance(projection, Mapping):
        return []
    if format_name in {'alpaca', 'llamafactory_sft'}:
        field_fragments: list[str] = []
        for field in ('instruction', 'input', 'output'):
            value = projection.get(field)
            if isinstance(value, str):
                field_fragments.append(value)
        return field_fragments
    if format_name == 'sharegpt':
        conversations = projection.get('conversations')
        if not isinstance(conversations, list):
            return []
        conversation_fragments: list[str] = []
        for message in conversations:
            if not isinstance(message, Mapping):
                continue
            value = message.get('value')
            if isinstance(value, str):
                conversation_fragments.append(value)
        return conversation_fragments
    if format_name in {'dpo', 'llamafactory_dpo'}:
        dpo_fragments: list[str] = []
        for field in ('system', 'prompt', 'chosen', 'rejected'):
            value = projection.get(field)
            if isinstance(value, str):
                dpo_fragments.append(value)
        return dpo_fragments
    if format_name != 'grpo':
        return []

    fragments: list[str] = []
    prompt = projection.get('prompt')
    if isinstance(prompt, str):
        fragments.append(prompt)
    rubric = projection.get('rubric')
    if isinstance(rubric, Mapping):
        dimensions = rubric.get('dimensions')
        if isinstance(dimensions, Mapping):
            for name in sorted(dimensions, key=str):
                if isinstance(name, str):
                    fragments.append(name)
                definition = dimensions[name]
                if isinstance(definition, str):
                    fragments.append(definition)
    completions = projection.get('completions')
    if isinstance(completions, list):
        for completion in completions:
            if not isinstance(completion, Mapping):
                continue
            text = completion.get('text')
            if isinstance(text, str):
                fragments.append(text)
            reward = completion.get('reward')
            if isinstance(reward, Mapping):
                reward_dimensions = reward.get('dimensions')
                if isinstance(reward_dimensions, Mapping):
                    fragments.extend(
                        name for name in sorted(reward_dimensions, key=str) if isinstance(name, str)
                    )
    return fragments


def _is_cjk_character(character: str) -> bool:
    code_point = ord(character)
    return (
        0x1100 <= code_point <= 0x11FF  # Hangul Jamo
        or 0x3040 <= code_point <= 0x309F  # Hiragana
        or 0x30A0 <= code_point <= 0x30FF  # Katakana
        or 0x3130 <= code_point <= 0x318F  # Hangul Compatibility Jamo
        or 0x31F0 <= code_point <= 0x31FF  # Katakana Phonetic Extensions
        or 0x3400 <= code_point <= 0x4DBF  # CJK Unified Ideographs Ext A
        or 0x4E00 <= code_point <= 0x9FFF  # CJK Unified Ideographs
        or 0xA960 <= code_point <= 0xA97F  # Hangul Jamo Ext A
        or 0xAC00 <= code_point <= 0xD7A3  # Hangul Syllables
        or 0xD7B0 <= code_point <= 0xD7FF  # Hangul Jamo Ext B
        or 0xF900 <= code_point <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= code_point <= 0x2A6DF
        or 0x2A700 <= code_point <= 0x2B73F
        or 0x2B740 <= code_point <= 0x2B81F
        or 0x2B820 <= code_point <= 0x2CEAF
        or 0x2CEB0 <= code_point <= 0x2EBEF
    )


def _leakage_tokens(projection: Any, *, format_name: str) -> frozenset[str]:
    """Return normalized semantic tokens for a training-content projection.

    Normalization is NFKC, Unicode casefold, and whitespace collapse. Tokens
    are Unicode alphanumeric runs; Han, Hiragana, Katakana, and Hangul
    characters are separate tokens so languages without word spacing compare
    deterministically. Punctuation, format/role structure constants, and
    non-string projection fields (for example numeric rubric weights) do not
    affect the token set.
    """

    raw_text = ' '.join(_leakage_projection_fragments(projection, format_name=format_name))
    normalized = ' '.join(unicodedata.normalize('NFKC', raw_text).casefold().split())
    tokens: set[str] = set()
    for match in _TOKEN_PATTERN.finditer(normalized):
        word = match.group(0)
        buffer: list[str] = []
        for character in word:
            if _is_cjk_character(character):
                if buffer:
                    tokens.add(''.join(buffer))
                    buffer.clear()
                tokens.add(character)
            else:
                buffer.append(character)
        if buffer:
            tokens.add(''.join(buffer))
    return frozenset(tokens)


def _jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _iter_cross_split_pairs(
    split_samples: Mapping[str, Sequence[DatasetSample]],
) -> Iterator[tuple[LeakageSplit, LeakageSplit, DatasetSample, DatasetSample]]:
    for split_a, split_b in LEAKAGE_SPLIT_PAIRS:
        for sample_a in split_samples[split_a]:
            for sample_b in split_samples[split_b]:
                yield split_a, split_b, sample_a, sample_b


def _compute_leakage_metrics(
    sample_list: Sequence[DatasetSample],
    *,
    raw_duplicate_groups: Sequence[tuple[str, Sequence[str]]],
    configuration: DatasetQualityConfiguration,
    duplicate_format: str,
    include_think: bool,
    instruction: str | None,
) -> DatasetLeakageMetrics:
    split_samples: dict[str, list[DatasetSample]] = {split: [] for split in LEAKAGE_SPLITS}
    unassigned_sample_count = 0
    for sample in sample_list:
        split = _sample_split(sample, configuration.split_metadata_key)
        if split is None:
            unassigned_sample_count += 1
            continue
        split_samples[split].append(sample)
    for split in LEAKAGE_SPLITS:
        split_samples[split].sort(key=lambda sample: sample.sample_id)
    split_sample_counts = {split: len(split_samples[split]) for split in LEAKAGE_SPLITS}
    assigned_sample_count = sum(split_sample_counts.values())

    split_by_sample_id = {
        sample.sample_id: split for split in LEAKAGE_SPLITS for sample in split_samples[split]
    }
    digest_by_sample_id: dict[str, str] = {}
    all_exact_matches: list[ExactCrossSplitLeakageMatch] = []
    for digest, group_sample_ids in raw_duplicate_groups:
        ids_by_split: dict[str, list[str]] = {split: [] for split in LEAKAGE_SPLITS}
        for sample_id in set(group_sample_ids):
            split = split_by_sample_id.get(sample_id)
            if split is None:
                continue
            digest_by_sample_id[sample_id] = digest
            ids_by_split[split].append(sample_id)
        for split_a, split_b in LEAKAGE_SPLIT_PAIRS:
            if not ids_by_split[split_a] or not ids_by_split[split_b]:
                continue
            sorted_a_ids = sorted(ids_by_split[split_a])
            sorted_b_ids = sorted(ids_by_split[split_b])
            all_exact_matches.append(
                ExactCrossSplitLeakageMatch(
                    content_sha256=digest,
                    split_a=split_a,
                    split_b=split_b,
                    split_a_sample_count=len(sorted_a_ids),
                    split_b_sample_count=len(sorted_b_ids),
                    split_a_sample_ids=sorted_a_ids[: configuration.max_leakage_exact_sample_ids],
                    split_b_sample_ids=sorted_b_ids[: configuration.max_leakage_exact_sample_ids],
                )
            )
    all_exact_matches.sort(
        key=lambda match: (
            match.content_sha256,
            _SPLIT_ORDER[match.split_a],
            _SPLIT_ORDER[match.split_b],
        )
    )
    exact_match_count = len(all_exact_matches)
    exact_matches = all_exact_matches[: configuration.max_leakage_detail_matches]
    exact_match_details_truncated = exact_match_count > len(exact_matches)
    exact_sample_ids_truncated = any(
        len(match.split_a_sample_ids) < match.split_a_sample_count
        or len(match.split_b_sample_ids) < match.split_b_sample_count
        for match in exact_matches
    )

    total_candidate_comparisons = sum(
        len(split_samples[split_a]) * len(split_samples[split_b])
        for split_a, split_b in LEAKAGE_SPLIT_PAIRS
    )
    tokens_by_sample_id: dict[str, frozenset[str]] = {}
    near_duplicate_match_count = 0
    near_duplicate_matches: list[NearDuplicateCrossSplitLeakageMatch] = []
    performed_comparisons = 0
    for split_a, split_b, sample_a, sample_b in _iter_cross_split_pairs(split_samples):
        if performed_comparisons >= configuration.max_leakage_comparisons:
            break
        performed_comparisons += 1
        digest_a = digest_by_sample_id.get(sample_a.sample_id)
        if digest_a is not None and digest_a == digest_by_sample_id.get(sample_b.sample_id):
            continue
        tokens_a = tokens_by_sample_id.get(sample_a.sample_id)
        if tokens_a is None:
            tokens_a = _leakage_tokens(
                training_content_projection(
                    sample_a,
                    format_name=duplicate_format,
                    include_think=include_think,
                    instruction=instruction,
                ),
                format_name=duplicate_format,
            )
            tokens_by_sample_id[sample_a.sample_id] = tokens_a
        tokens_b = tokens_by_sample_id.get(sample_b.sample_id)
        if tokens_b is None:
            tokens_b = _leakage_tokens(
                training_content_projection(
                    sample_b,
                    format_name=duplicate_format,
                    include_think=include_think,
                    instruction=instruction,
                ),
                format_name=duplicate_format,
            )
            tokens_by_sample_id[sample_b.sample_id] = tokens_b
        similarity = _jaccard_similarity(tokens_a, tokens_b)
        if similarity >= configuration.near_duplicate_threshold:
            near_duplicate_match_count += 1
            if len(near_duplicate_matches) < configuration.max_leakage_detail_matches:
                near_duplicate_matches.append(
                    NearDuplicateCrossSplitLeakageMatch(
                        split_a=split_a,
                        split_b=split_b,
                        sample_id_a=sample_a.sample_id,
                        sample_id_b=sample_b.sample_id,
                        similarity=similarity,
                    )
                )
    near_duplicate_matches.sort(
        key=lambda match: (
            _SPLIT_ORDER[match.split_a],
            _SPLIT_ORDER[match.split_b],
            match.sample_id_a,
            match.sample_id_b,
        )
    )
    near_duplicate_match_details_truncated = near_duplicate_match_count > len(
        near_duplicate_matches
    )
    leakage_details_truncated = (
        exact_match_details_truncated
        or near_duplicate_match_details_truncated
        or exact_sample_ids_truncated
    )
    skipped_comparisons = total_candidate_comparisons - performed_comparisons
    return DatasetLeakageMetrics(
        split_metadata_key=configuration.split_metadata_key,
        near_duplicate_threshold=configuration.near_duplicate_threshold,
        comparison_limit=configuration.max_leakage_comparisons,
        detail_match_limit=configuration.max_leakage_detail_matches,
        exact_sample_id_limit=configuration.max_leakage_exact_sample_ids,
        total_candidate_comparisons=total_candidate_comparisons,
        performed_comparisons=performed_comparisons,
        skipped_comparisons=skipped_comparisons,
        comparison_limit_reached=skipped_comparisons > 0,
        split_sample_counts=split_sample_counts,
        assigned_sample_count=assigned_sample_count,
        unassigned_sample_count=unassigned_sample_count,
        exact_match_count=exact_match_count,
        returned_exact_match_count=len(exact_matches),
        near_duplicate_match_count=near_duplicate_match_count,
        returned_near_duplicate_match_count=len(near_duplicate_matches),
        exact_match_details_truncated=exact_match_details_truncated,
        near_duplicate_match_details_truncated=near_duplicate_match_details_truncated,
        exact_sample_ids_truncated=exact_sample_ids_truncated,
        leakage_details_truncated=leakage_details_truncated,
        exact_matches=exact_matches,
        near_duplicate_matches=near_duplicate_matches,
    )


def _validate_configuration(
    *,
    duplicate_format: str,
    include_think: bool,
    instruction: str | None,
    category_metadata_key: str | None,
    split_metadata_key: str,
    near_duplicate_threshold: float,
    max_leakage_comparisons: int,
    max_leakage_detail_matches: int,
    max_leakage_exact_sample_ids: int,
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
        split_metadata_key=_validate_split_metadata_key(split_metadata_key),
        near_duplicate_threshold=_validate_near_duplicate_threshold(near_duplicate_threshold),
        max_leakage_comparisons=_validate_max_leakage_comparisons(max_leakage_comparisons),
        max_leakage_detail_matches=_validate_max_leakage_detail_matches(max_leakage_detail_matches),
        max_leakage_exact_sample_ids=_validate_max_leakage_exact_sample_ids(
            max_leakage_exact_sample_ids
        ),
    )


def compute_dataset_quality_metrics(
    samples: Sequence[DatasetSample],
    *,
    duplicate_format: str,
    include_think: bool = True,
    instruction: str | None = None,
    category_metadata_key: str | None = None,
    split_metadata_key: str = DEFAULT_SPLIT_METADATA_KEY,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    max_leakage_comparisons: int = DEFAULT_MAX_LEAKAGE_COMPARISONS,
    max_leakage_detail_matches: int = DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES,
    max_leakage_exact_sample_ids: int = DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS,
    evidence_validation_failed_sample_ids: Collection[str] = (),
) -> DatasetQualityMetrics:
    """Compute descriptive quality metrics over an already scoped sample sequence.

    The caller is responsible for passing only samples the requesting principal
    may read. ``evidence_validation_failed_sample_ids`` lets a caller that has
    document-store context report document-bound evidence/provenance validation
    failures (for example, an authorized document with an invalid page or block
    locator) without removing those samples from the evidence denominator.
    ``split_metadata_key`` selects the sample metadata key that assigns each
    sample to ``train``, ``validation`` or ``test`` for cross-split leakage
    detection; samples without a recognized label are reported as unassigned
    and omitted from leakage comparisons. Near-duplicate comparisons are
    bounded by ``max_leakage_comparisons`` and deterministic sample-ID order.
    Leakage detail records are bounded by ``max_leakage_detail_matches`` and
    exact sample ID lists by ``max_leakage_exact_sample_ids``; the report
    carries total/returned counts and truncation flags. Ordering of input
    samples does not affect the metric values or mapping-key order.
    """

    sample_list = list(samples)
    validation_failed_ids = set(evidence_validation_failed_sample_ids)
    configuration = _validate_configuration(
        duplicate_format=duplicate_format,
        include_think=include_think,
        instruction=instruction,
        category_metadata_key=category_metadata_key,
        split_metadata_key=split_metadata_key,
        near_duplicate_threshold=near_duplicate_threshold,
        max_leakage_comparisons=max_leakage_comparisons,
        max_leakage_detail_matches=max_leakage_detail_matches,
        max_leakage_exact_sample_ids=max_leakage_exact_sample_ids,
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
    leakage = _compute_leakage_metrics(
        sample_list,
        raw_duplicate_groups=raw_duplicate_groups,
        configuration=configuration,
        duplicate_format=duplicate_format,
        include_think=include_think,
        instruction=instruction,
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
        leakage=leakage,
        category_distribution=category_distribution,
        source_distribution=source_distribution,
        evidence_support=evidence_support,
        human_approval=human_approval,
    )


__all__ = [
    'CATEGORY_METADATA_KEY_NOT_CONFIGURED',
    'DATASET_QUALITY_SCHEMA_VERSION',
    'DEFAULT_MAX_LEAKAGE_COMPARISONS',
    'DEFAULT_MAX_LEAKAGE_DETAIL_MATCHES',
    'DEFAULT_MAX_LEAKAGE_EXACT_SAMPLE_IDS',
    'DEFAULT_NEAR_DUPLICATE_THRESHOLD',
    'DEFAULT_SPLIT_METADATA_KEY',
    'LEAKAGE_ALGORITHM_VERSION',
    'LEAKAGE_NORMALIZATION',
    'LEAKAGE_SPLITS',
    'LEAKAGE_SPLIT_PAIRS',
    'MAX_LEAKAGE_COMPARISONS_LIMIT',
    'MAX_LEAKAGE_DETAIL_MATCHES_LIMIT',
    'MAX_LEAKAGE_EXACT_SAMPLE_IDS_LIMIT',
    'CategoryDistributionMetrics',
    'CoverageMetrics',
    'DatasetLeakageMetrics',
    'DatasetQualityConfiguration',
    'DatasetQualityMetricError',
    'DatasetQualityMetrics',
    'DatasetQualityPolicy',
    'DuplicateGroup',
    'DuplicateMetrics',
    'EvidenceSupportMetrics',
    'ExactCrossSplitLeakageMatch',
    'HumanApprovalMetrics',
    'NearDuplicateCrossSplitLeakageMatch',
    'QualityRatio',
    'SourceDistributionMetrics',
    'compute_dataset_quality_metrics',
]
