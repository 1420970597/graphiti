"""Chain-rubric GRPO teacher reward artifacts and persistence.

A GRPO reward artifact records the teacher evaluation of multiple candidate
completions for one prompt. It pins the exact accepted chain-derived rubric
version, the sample/scenario/graph-scope/evidence binding, per-dimension score
and reason, weighted total reward, teacher model/prompt-template versions, and
explicit evaluation and review states.

Teacher rewards are reviewable training signals. They are not objective ground
truth, never replace factual verification, never bypass the sample review gate,
and never turn a missing, malformed or evidence-insufficient evaluation into a
valid zero reward. Statistical calibration is intentionally left to TODO 7.11.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from business_core.datasets import DatasetSample, DatasetStatus
from business_core.documents import EvidenceRef
from pydantic import Field, field_validator, model_validator

from graph_service.business.chain_rubrics import (
    ChainRubric,
    ChainRubricDimensionKind,
    chain_rubric_eligible_for_scoring,
    chain_rubric_fingerprint,
    get_chain_rubric,
)
from graph_service.business.decision_chains import DecisionChain, get_decision_chain
from graph_service.business.models import BusinessModel, ScenarioSnapshot, utc_now
from graph_service.business.repository import BusinessRepository

GRPO_REWARD_SCHEMA_VERSION = 'grpo.reward.v1'
GRPO_TEACHER_PROMPT_VERSION = 'grpo-teacher-score.v1'
GRPO_REWARD_CALIBRATION_STATUS = 'deferred_to_dataset_quality_evaluation'
MAX_GRPO_REWARD_CANDIDATES = 20
MAX_GRPO_REWARD_DIMENSION_REASON_CHARS = 2000
MAX_GRPO_REWARD_RATIONALE_CHARS = 2000
MAX_GRPO_REWARD_ERROR_CHARS = 500
MAX_STORED_GRPO_REWARD_BYTES = 4 * 1024 * 1024

_HEX64_PATTERN = r'^[0-9a-f]{64}$'
LLMCall = Callable[[str], Awaitable[str]]


class GrpoRewardError(ValueError):
    """Base class for expected GRPO reward domain failures."""


class GrpoRewardValidationError(GrpoRewardError):
    """Raised when a reward binding or evaluation input is invalid."""


class GrpoRewardConflictError(GrpoRewardError):
    """Raised when sample/rubric state conflicts with reward association."""


class GrpoRewardVersionConflictError(GrpoRewardConflictError):
    """Raised when an immutable reward artifact version already exists."""


class GrpoRewardNotFoundError(KeyError):
    """Raised when a reward artifact or accepted rubric version is missing."""


class GrpoRewardCandidateStatus(StrEnum):
    """Explicit per-completion evaluation state.

    Only ``valid`` carries a numeric reward. Missing, invalid, failed and
    evidence-insufficient evaluations retain a null reward instead of being
    coerced into a zero total.
    """

    VALID = 'valid'
    INVALID = 'invalid'
    MISSING = 'missing'
    FAILED = 'failed'
    INSUFFICIENT_EVIDENCE = 'insufficient_evidence'


class GrpoRewardEvaluationStatus(StrEnum):
    VALID = 'valid'
    INVALID = 'invalid'


class GrpoRewardReviewStatus(StrEnum):
    NEEDS_REVIEW = 'needs_review'
    ACCEPTED = 'accepted'
    REJECTED = 'rejected'


class GrpoRewardPolicy(BusinessModel):
    """Explicit boundary for how teacher rewards may be used."""

    training_signal_only: Literal[True] = True
    objective_ground_truth_claimed: Literal[False] = False
    human_review_required: Literal[True] = True
    factual_verification_required: Literal[True] = True
    sample_review_gate_preserved: Literal[True] = True
    calibration_status: Literal['deferred_to_dataset_quality_evaluation'] = (
        GRPO_REWARD_CALIBRATION_STATUS
    )


def _require_nonblank(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GrpoRewardValidationError(f'{field_name} must be nonblank')
    return value


def _reject_bool_number(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise GrpoRewardValidationError(f'{field_name} must be a finite number')
    return value


def _validate_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise GrpoRewardValidationError(f'{field_name} must be a finite number')
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()


def sample_prompt_sha256(question: str) -> str:
    return _sha256_text(question)


def sample_evidence_sha256(evidence: Sequence[EvidenceRef]) -> str:
    return _sha256_json([reference.model_dump(mode='json') for reference in evidence])


def scenario_snapshot_sha256(snapshot: ScenarioSnapshot) -> str:
    return _sha256_json(snapshot.data)


def _canonical_scenario_context(snapshot: ScenarioSnapshot) -> str:
    return json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True)


def candidate_pairing_sha256(
    *,
    prompt_sha256: str,
    evidence_sha256: str,
    rubric_fingerprint: str,
    completion_id: str,
    answer: str,
    think: str | None,
) -> str:
    return _sha256_json(
        {
            'prompt_sha256': prompt_sha256,
            'evidence_sha256': evidence_sha256,
            'rubric_fingerprint': rubric_fingerprint,
            'completion_id': completion_id,
            'answer_sha256': _sha256_text(answer),
            'think_sha256': _sha256_text(think) if think is not None else None,
        }
    )


class GrpoRewardRubricDimension(BusinessModel):
    name: str = Field(min_length=1, max_length=700)
    kind: ChainRubricDimensionKind
    description: str = Field(min_length=1, max_length=8000)
    weight: float
    scale_min: float = 0.0
    scale_max: float = 1.0
    minimum_score: float
    step_id: str | None = Field(default=None, max_length=200)
    order_index: int | None = Field(default=None, ge=0)
    source_step_id: str | None = Field(default=None, max_length=200)
    target_step_id: str | None = Field(default=None, max_length=200)
    relation_type: str | None = Field(default=None, max_length=100)
    required: bool = True
    prerequisite_step_ids: list[str] = Field(default_factory=list, max_length=256)
    task_goal: str | None = Field(default=None, max_length=2000)

    @field_validator('name', 'description')
    @classmethod
    def validate_nonblank_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator(
        'step_id',
        'source_step_id',
        'target_step_id',
        'relation_type',
        'task_goal',
    )
    @classmethod
    def validate_optional_nonblank(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, str(info.field_name))
        return value

    @field_validator('weight', 'scale_min', 'scale_max', 'minimum_score', mode='before')
    @classmethod
    def reject_bool_metrics(cls, value: Any, info: Any) -> Any:
        return _reject_bool_number(value, str(info.field_name))

    @field_validator('weight', 'scale_min', 'scale_max', 'minimum_score')
    @classmethod
    def validate_finite_metrics(cls, value: float, info: Any) -> float:
        return _validate_finite(value, str(info.field_name))

    @model_validator(mode='after')
    def validate_dimension_metrics(self) -> GrpoRewardRubricDimension:
        if self.weight < 0:
            raise GrpoRewardValidationError('rubric dimension weight must be non-negative')
        if not 0.0 <= self.scale_min < self.scale_max <= 1.0:
            raise GrpoRewardValidationError(
                'rubric dimension scale must satisfy 0 <= scale_min < scale_max <= 1'
            )
        if not self.scale_min <= self.minimum_score <= self.scale_max:
            raise GrpoRewardValidationError(
                'rubric dimension minimum_score must be within the dimension scale'
            )
        return self


class GrpoRewardRubricSnapshot(BusinessModel):
    """Immutable provenance snapshot of the exact accepted chain rubric version."""

    rubric_id: UUID
    version: int = Field(ge=1)
    content_sha256: str = Field(pattern=_HEX64_PATTERN)
    decision_chain_id: UUID
    decision_chain_version: int = Field(ge=1)
    decision_chain_evidence_sha256: str = Field(pattern=_HEX64_PATTERN)
    extraction_profile_version: int | None = Field(default=None, ge=1)
    extraction_profile_hash: str | None = Field(default=None, pattern=_HEX64_PATTERN)
    config_version: str = Field(min_length=1, max_length=100)
    generator_version: str = Field(min_length=1, max_length=100)
    graph_scope: str = Field(min_length=1, max_length=200)
    corpus_scope: list[str] = Field(default_factory=list, max_length=4096)
    scale_min: float = 0.0
    scale_max: float = 1.0
    minimum_score: float
    scoring_rubric_version: str = Field(min_length=1, max_length=300)
    dimensions: list[GrpoRewardRubricDimension] = Field(min_length=1, max_length=8192)

    @field_validator('config_version', 'generator_version', 'graph_scope')
    @classmethod
    def validate_nonblank_fields(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('scoring_rubric_version')
    @classmethod
    def validate_scoring_rubric_version(cls, value: str) -> str:
        return _require_nonblank(value, 'scoring_rubric_version')

    @field_validator('corpus_scope')
    @classmethod
    def validate_corpus_scope(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise GrpoRewardValidationError('corpus_scope entries must be nonblank strings')
            if len(item) > 200:
                raise GrpoRewardValidationError(
                    'corpus_scope entries must be at most 200 characters'
                )
        if len(set(value)) != len(value):
            raise GrpoRewardValidationError('corpus_scope entries must be unique')
        return value

    @field_validator('scale_min', 'scale_max', 'minimum_score', mode='before')
    @classmethod
    def reject_bool_metrics(cls, value: Any, info: Any) -> Any:
        return _reject_bool_number(value, str(info.field_name))

    @field_validator('scale_min', 'scale_max', 'minimum_score')
    @classmethod
    def validate_finite_metrics(cls, value: float, info: Any) -> float:
        return _validate_finite(value, str(info.field_name))

    @model_validator(mode='after')
    def validate_snapshot(self) -> GrpoRewardRubricSnapshot:
        if self.extraction_profile_hash is not None and self.extraction_profile_version is None:
            raise GrpoRewardValidationError(
                'extraction_profile_hash requires extraction_profile_version'
            )
        if not 0.0 <= self.scale_min < self.scale_max <= 1.0:
            raise GrpoRewardValidationError(
                'rubric scale must satisfy 0 <= scale_min < scale_max <= 1'
            )
        if not self.scale_min <= self.minimum_score <= self.scale_max:
            raise GrpoRewardValidationError('rubric minimum_score must be within the rubric scale')
        names = [dimension.name for dimension in self.dimensions]
        if len(set(names)) != len(names):
            raise GrpoRewardValidationError('rubric dimension names must be unique')
        total_weight = sum(dimension.weight for dimension in self.dimensions)
        if not math.isfinite(total_weight) or total_weight <= 0:
            raise GrpoRewardValidationError('rubric weights must have a finite positive total')
        for dimension in self.dimensions:
            if dimension.scale_min != self.scale_min or dimension.scale_max != self.scale_max:
                raise GrpoRewardValidationError(
                    'rubric dimension scale must match the rubric snapshot scale'
                )
            if dimension.minimum_score != self.minimum_score:
                raise GrpoRewardValidationError(
                    'rubric dimension minimum_score must match the rubric snapshot minimum_score'
                )
        return self


def rubric_snapshot_from_chain_rubric(rubric: ChainRubric) -> GrpoRewardRubricSnapshot:
    scoring_rubric = rubric.to_scoring_rubric()
    return GrpoRewardRubricSnapshot(
        rubric_id=rubric.rubric_id,
        version=rubric.version,
        content_sha256=chain_rubric_fingerprint(rubric),
        decision_chain_id=rubric.decision_chain_id,
        decision_chain_version=rubric.decision_chain_version,
        decision_chain_evidence_sha256=rubric.decision_chain_evidence_sha256,
        extraction_profile_version=rubric.provenance.extraction_profile_version,
        extraction_profile_hash=rubric.provenance.extraction_profile_hash,
        config_version=rubric.provenance.config_version,
        generator_version=rubric.provenance.generator_version,
        graph_scope=rubric.graph_scope,
        corpus_scope=list(rubric.corpus_scope),
        scale_min=rubric.scale_min,
        scale_max=rubric.scale_max,
        minimum_score=rubric.minimum_score,
        scoring_rubric_version=scoring_rubric.version,
        dimensions=[
            GrpoRewardRubricDimension(
                name=dimension.name,
                kind=dimension.kind,
                description=dimension.description,
                weight=dimension.weight,
                scale_min=dimension.scale_min,
                scale_max=dimension.scale_max,
                minimum_score=dimension.minimum_score,
                step_id=dimension.step_id,
                order_index=dimension.order_index,
                source_step_id=dimension.source_step_id,
                target_step_id=dimension.target_step_id,
                relation_type=dimension.relation_type,
                required=dimension.required,
                prerequisite_step_ids=list(dimension.prerequisite_step_ids),
                task_goal=dimension.task_goal,
            )
            for dimension in rubric.dimensions
        ],
    )


class GrpoDimensionScore(BusinessModel):
    dimension: str = Field(min_length=1, max_length=700)
    score: float
    reason: str = Field(min_length=1, max_length=MAX_GRPO_REWARD_DIMENSION_REASON_CHARS)

    @field_validator('dimension', 'reason')
    @classmethod
    def validate_nonblank_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('score', mode='before')
    @classmethod
    def reject_bool_score(cls, value: Any) -> Any:
        return _reject_bool_number(value, 'dimension score')

    @field_validator('score')
    @classmethod
    def validate_finite_score(cls, value: float) -> float:
        return _validate_finite(value, 'dimension score')


class GrpoCompletionReward(BusinessModel):
    total: float
    dimensions: list[GrpoDimensionScore] = Field(min_length=1)
    rationale: str = Field(default='', max_length=MAX_GRPO_REWARD_RATIONALE_CHARS)
    meets_minimum: bool = True

    @field_validator('total', mode='before')
    @classmethod
    def reject_bool_total(cls, value: Any) -> Any:
        return _reject_bool_number(value, 'total reward')

    @field_validator('total')
    @classmethod
    def validate_total(cls, value: float) -> float:
        if not math.isfinite(value):
            raise GrpoRewardValidationError('total reward must be finite')
        if not 0.0 <= value <= 1.0:
            raise GrpoRewardValidationError('total reward must be between 0 and 1')
        return value

    @model_validator(mode='after')
    def validate_dimensions(self) -> GrpoCompletionReward:
        names = [dimension.dimension for dimension in self.dimensions]
        if len(set(names)) != len(names):
            raise GrpoRewardValidationError('reward dimension names must be unique')
        return self


class GrpoRewardCandidateInput(BusinessModel):
    completion_id: str = Field(min_length=1, max_length=200)
    answer: str = Field(min_length=1, max_length=50_000)
    think: str | None = Field(default=None, max_length=50_000)

    @field_validator('completion_id', 'answer')
    @classmethod
    def validate_nonblank_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('think')
    @classmethod
    def validate_optional_think(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise GrpoRewardValidationError('think must not be blank when provided')
        return value


class GrpoRewardRequest(BusinessModel):
    rubric_id: UUID
    rubric_version: int = Field(ge=1)
    expected_prompt_sha256: str = Field(pattern=_HEX64_PATTERN)
    expected_scenario_snapshot_id: str = Field(min_length=1, max_length=300)
    expected_evidence_sha256: str = Field(pattern=_HEX64_PATTERN)
    candidates: list[GrpoRewardCandidateInput] = Field(
        min_length=2, max_length=MAX_GRPO_REWARD_CANDIDATES
    )

    @model_validator(mode='after')
    def validate_candidate_ids(self) -> GrpoRewardRequest:
        completion_ids = [candidate.completion_id for candidate in self.candidates]
        if len(set(completion_ids)) != len(completion_ids):
            raise GrpoRewardValidationError('completion_id values must be unique')
        return self


class GrpoRewardCandidateResult(BusinessModel):
    completion_id: str = Field(min_length=1, max_length=200)
    sample_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario_snapshot_id: str = Field(min_length=1, max_length=300)
    graph_scope: str = Field(min_length=1, max_length=200)
    prompt_sha256: str = Field(pattern=_HEX64_PATTERN)
    evidence_sha256: str = Field(pattern=_HEX64_PATTERN)
    rubric_id: UUID
    rubric_version: int = Field(ge=1)
    rubric_fingerprint: str = Field(pattern=_HEX64_PATTERN)
    teacher_model_id: str = Field(min_length=1, max_length=500)
    teacher_prompt_version: str = Field(min_length=1, max_length=200)
    answer: str = Field(min_length=1)
    think: str | None = None
    answer_sha256: str = Field(pattern=_HEX64_PATTERN)
    think_sha256: str | None = Field(default=None, pattern=_HEX64_PATTERN)
    pairing_sha256: str = Field(pattern=_HEX64_PATTERN)
    status: GrpoRewardCandidateStatus
    reward: GrpoCompletionReward | None = None
    error_code: str | None = Field(default=None, max_length=100)
    error_reason: str | None = Field(default=None, max_length=MAX_GRPO_REWARD_ERROR_CHARS)
    response_sha256: str | None = Field(default=None, pattern=_HEX64_PATTERN)

    @field_validator(
        'completion_id',
        'sample_id',
        'task_id',
        'scenario_id',
        'scenario_version',
        'scenario_snapshot_id',
        'graph_scope',
        'teacher_model_id',
        'teacher_prompt_version',
        'answer',
    )
    @classmethod
    def validate_nonblank_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('error_code', 'error_reason')
    @classmethod
    def validate_optional_error_text(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, str(info.field_name))
        return value

    @model_validator(mode='after')
    def validate_status_and_reward_pairing(self) -> GrpoRewardCandidateResult:
        if self.answer_sha256 != _sha256_text(self.answer):
            raise GrpoRewardValidationError('candidate answer_sha256 must match its answer')
        expected_think_hash = _sha256_text(self.think) if self.think is not None else None
        if self.think_sha256 != expected_think_hash:
            raise GrpoRewardValidationError('candidate think_sha256 must match its think text')
        if self.status is GrpoRewardCandidateStatus.VALID:
            if self.reward is None:
                raise GrpoRewardValidationError('valid candidate status requires a reward')
            if self.error_code is not None or self.error_reason is not None:
                raise GrpoRewardValidationError('valid candidate status must not carry error text')
        else:
            if self.reward is not None:
                raise GrpoRewardValidationError(
                    'non-valid candidate status must not carry a numeric reward'
                )
            if self.error_code is None or self.error_reason is None:
                raise GrpoRewardValidationError(
                    'non-valid candidate status requires an error code and reason'
                )
        return self


def _artifact_content_payload(artifact: GrpoRewardArtifact | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(artifact, Mapping):
        return {
            'schema_version': artifact['schema_version'],
            'sample_id': artifact['sample_id'],
            'task_id': artifact['task_id'],
            'scenario_id': artifact['scenario_id'],
            'scenario_version': artifact['scenario_version'],
            'scenario_snapshot_id': artifact['scenario_snapshot_id'],
            'scenario_snapshot_sha256': artifact['scenario_snapshot_sha256'],
            'graph_scope': artifact['graph_scope'],
            'question': artifact['question'],
            'prompt_sha256': artifact['prompt_sha256'],
            'evidence': artifact['evidence'],
            'evidence_sha256': artifact['evidence_sha256'],
            'rubric': artifact['rubric'],
            'completions': artifact['completions'],
            'teacher_model_id': artifact['teacher_model_id'],
            'teacher_prompt_version': artifact['teacher_prompt_version'],
            'provider_fingerprint': artifact['provider_fingerprint'],
            'sample_updated_at': artifact['sample_updated_at'],
            'request_sha256': artifact['request_sha256'],
            'actor': artifact['actor'],
            'policy': artifact['policy'],
        }
    return {
        'schema_version': artifact.schema_version,
        'sample_id': artifact.sample_id,
        'task_id': artifact.task_id,
        'scenario_id': artifact.scenario_id,
        'scenario_version': artifact.scenario_version,
        'scenario_snapshot_id': artifact.scenario_snapshot_id,
        'scenario_snapshot_sha256': artifact.scenario_snapshot_sha256,
        'graph_scope': artifact.graph_scope,
        'question': artifact.question,
        'prompt_sha256': artifact.prompt_sha256,
        'evidence': [reference.model_dump(mode='json') for reference in artifact.evidence],
        'evidence_sha256': artifact.evidence_sha256,
        'rubric': artifact.rubric.model_dump(mode='json'),
        'completions': [completion.model_dump(mode='json') for completion in artifact.completions],
        'teacher_model_id': artifact.teacher_model_id,
        'teacher_prompt_version': artifact.teacher_prompt_version,
        'provider_fingerprint': artifact.provider_fingerprint,
        'sample_updated_at': artifact.sample_updated_at,
        'request_sha256': artifact.request_sha256,
        'actor': artifact.actor,
        'policy': artifact.policy.model_dump(mode='json'),
    }


def grpo_reward_artifact_fingerprint(artifact: GrpoRewardArtifact) -> str:
    return _sha256_json(_artifact_content_payload(artifact))


class GrpoRewardArtifact(BusinessModel):
    schema_version: Literal['grpo.reward.v1'] = GRPO_REWARD_SCHEMA_VERSION
    reward_id: UUID
    version: int = Field(ge=1)
    sample_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario_snapshot_id: str = Field(min_length=1, max_length=300)
    scenario_snapshot_sha256: str = Field(pattern=_HEX64_PATTERN)
    graph_scope: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1)
    prompt_sha256: str = Field(pattern=_HEX64_PATTERN)
    evidence: list[EvidenceRef] = Field(min_length=1)
    evidence_sha256: str = Field(pattern=_HEX64_PATTERN)
    rubric: GrpoRewardRubricSnapshot
    completions: list[GrpoRewardCandidateResult] = Field(
        min_length=2, max_length=MAX_GRPO_REWARD_CANDIDATES
    )
    teacher_model_id: str = Field(min_length=1, max_length=500)
    teacher_prompt_version: str = Field(min_length=1, max_length=200)
    provider_fingerprint: str | None = Field(default=None, max_length=500)
    status: GrpoRewardEvaluationStatus
    review_status: GrpoRewardReviewStatus = GrpoRewardReviewStatus.NEEDS_REVIEW
    reviewer: str | None = Field(default=None, max_length=200)
    reviewed_at: datetime | None = None
    reviewed_content_sha256: str | None = Field(default=None, pattern=_HEX64_PATTERN)
    review_note: str = Field(default='', max_length=4000)
    artifact_fingerprint: str = Field(pattern=_HEX64_PATTERN)
    sample_updated_at: str = Field(min_length=1, max_length=100)
    request_sha256: str = Field(pattern=_HEX64_PATTERN)
    actor: str = Field(min_length=1, max_length=200)
    policy: GrpoRewardPolicy = Field(default_factory=GrpoRewardPolicy)
    created_at: datetime
    updated_at: datetime

    @field_validator(
        'sample_id',
        'task_id',
        'scenario_id',
        'scenario_version',
        'scenario_snapshot_id',
        'graph_scope',
        'question',
        'teacher_model_id',
        'teacher_prompt_version',
        'sample_updated_at',
        'actor',
    )
    @classmethod
    def validate_nonblank_fields(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('reviewer')
    @classmethod
    def validate_optional_reviewer(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, 'reviewer')
        return value

    @model_validator(mode='after')
    def validate_artifact(self) -> GrpoRewardArtifact:
        if self.rubric.graph_scope != self.graph_scope:
            raise GrpoRewardValidationError(
                'reward rubric graph_scope must match artifact graph_scope'
            )
        if self.prompt_sha256 != sample_prompt_sha256(self.question):
            raise GrpoRewardValidationError('prompt_sha256 must match the question')
        if self.evidence_sha256 != sample_evidence_sha256(self.evidence):
            raise GrpoRewardValidationError('evidence_sha256 must match artifact evidence')
        completion_ids = [completion.completion_id for completion in self.completions]
        if len(set(completion_ids)) != len(completion_ids):
            raise GrpoRewardValidationError('reward completion identifiers must be unique')
        rubric_dimensions = {dimension.name: dimension for dimension in self.rubric.dimensions}
        total_weight = sum(dimension.weight for dimension in self.rubric.dimensions)
        if not math.isfinite(total_weight) or total_weight <= 0:
            raise GrpoRewardValidationError('rubric weights must have a finite positive total')
        for completion in self.completions:
            if (
                completion.sample_id != self.sample_id
                or completion.task_id != self.task_id
                or completion.scenario_id != self.scenario_id
                or completion.scenario_version != self.scenario_version
                or completion.scenario_snapshot_id != self.scenario_snapshot_id
                or completion.graph_scope != self.graph_scope
                or completion.prompt_sha256 != self.prompt_sha256
                or completion.evidence_sha256 != self.evidence_sha256
                or completion.rubric_id != self.rubric.rubric_id
                or completion.rubric_version != self.rubric.version
                or completion.rubric_fingerprint != self.rubric.content_sha256
                or completion.teacher_model_id != self.teacher_model_id
                or completion.teacher_prompt_version != self.teacher_prompt_version
            ):
                raise GrpoRewardValidationError(
                    'completion provenance must match the reward artifact binding'
                )
            expected_pairing = candidate_pairing_sha256(
                prompt_sha256=self.prompt_sha256,
                evidence_sha256=self.evidence_sha256,
                rubric_fingerprint=self.rubric.content_sha256,
                completion_id=completion.completion_id,
                answer=completion.answer,
                think=completion.think,
            )
            if completion.pairing_sha256 != expected_pairing:
                raise GrpoRewardValidationError(
                    'candidate pairing_sha256 does not match its prompt, rubric, evidence '
                    'and completion'
                )
            if completion.status is not GrpoRewardCandidateStatus.VALID:
                continue
            reward = completion.reward
            if reward is None:
                raise GrpoRewardValidationError('valid completion reward is missing')
            scored_names = [dimension.dimension for dimension in reward.dimensions]
            if set(scored_names) != set(rubric_dimensions):
                raise GrpoRewardValidationError(
                    'reward dimensions must match the accepted rubric dimensions'
                )
            expected_total = 0.0
            for scored in reward.dimensions:
                rubric_dimension = rubric_dimensions[scored.dimension]
                if not (rubric_dimension.scale_min <= scored.score <= rubric_dimension.scale_max):
                    raise GrpoRewardValidationError(
                        'dimension score must be within the accepted rubric scale'
                    )
                expected_total += scored.score * rubric_dimension.weight / total_weight
            if not math.isclose(reward.total, expected_total, rel_tol=1e-9, abs_tol=1e-9):
                raise GrpoRewardValidationError(
                    'total reward must match the weighted rubric dimension scores'
                )
            if reward.meets_minimum != (reward.total >= self.rubric.minimum_score):
                raise GrpoRewardValidationError(
                    'meets_minimum must match the rubric minimum_score threshold'
                )
        expected_status = (
            GrpoRewardEvaluationStatus.VALID
            if all(
                completion.status is GrpoRewardCandidateStatus.VALID
                for completion in self.completions
            )
            else GrpoRewardEvaluationStatus.INVALID
        )
        if self.status is not expected_status:
            raise GrpoRewardValidationError(
                'reward evaluation status must reflect all candidate statuses'
            )
        if self.review_status is GrpoRewardReviewStatus.NEEDS_REVIEW:
            if any(
                value is not None
                for value in (
                    self.reviewer,
                    self.reviewed_at,
                    self.reviewed_content_sha256,
                )
            ):
                raise GrpoRewardValidationError(
                    'needs_review rewards must not carry review completion fields'
                )
        else:
            if self.reviewer is None or self.reviewed_at is None:
                raise GrpoRewardValidationError('reviewed rewards require reviewer and reviewed_at')
            if self.reviewed_content_sha256 != self.artifact_fingerprint:
                raise GrpoRewardValidationError(
                    'reviewed_content_sha256 must match the reward artifact fingerprint'
                )
            if self.review_status is GrpoRewardReviewStatus.REJECTED and not self.review_note:
                raise GrpoRewardValidationError('rejected rewards require a review note')
        if self.artifact_fingerprint != grpo_reward_artifact_fingerprint(self):
            raise GrpoRewardValidationError(
                'artifact_fingerprint must match the reward artifact content'
            )
        return self


def _build_fingerprinted_artifact(fields: dict[str, Any]) -> GrpoRewardArtifact:
    draft = GrpoRewardArtifact.model_construct(
        **fields,
        artifact_fingerprint='0' * 64,
    )
    fingerprint = grpo_reward_artifact_fingerprint(draft)
    draft = draft.model_copy(update={'artifact_fingerprint': fingerprint})
    return GrpoRewardArtifact.model_validate(draft.model_dump(mode='json'))


def _rubric_scoring_payload(rubric: GrpoRewardRubricSnapshot) -> dict[str, Any]:
    return {
        'rubric_id': str(rubric.rubric_id),
        'version': rubric.version,
        'content_sha256': rubric.content_sha256,
        'decision_chain_id': str(rubric.decision_chain_id),
        'decision_chain_version': rubric.decision_chain_version,
        'scale_min': rubric.scale_min,
        'scale_max': rubric.scale_max,
        'minimum_score': rubric.minimum_score,
        'dimensions': [
            {
                'name': dimension.name,
                'kind': dimension.kind.value,
                'description': dimension.description,
                'weight': dimension.weight,
                'scale_min': dimension.scale_min,
                'scale_max': dimension.scale_max,
                'minimum_score': dimension.minimum_score,
            }
            for dimension in rubric.dimensions
        ],
    }


def _evidence_context(evidence: Sequence[EvidenceRef]) -> str:
    return json.dumps(
        [reference.model_dump(mode='json') for reference in evidence],
        ensure_ascii=False,
        sort_keys=True,
    )


def grpo_teacher_scoring_prompt(
    *,
    sample: DatasetSample,
    snapshot: ScenarioSnapshot,
    rubric: GrpoRewardRubricSnapshot,
    graph_scope: str,
    evidence_sha256: str,
    candidate: GrpoRewardCandidateInput,
) -> str:
    return (
        '你是离线训练数据的 GRPO 教师评分模型。教师奖励只是可审查的训练信号，不是客观正确答案，'
        '不得替代事实验证或人工审核。只根据给定 rubric、问题、场景快照和证据评价候选回答。'
        '每个 rubric 维度必须给出该维度量纲内的数值分数与可核对的具体理由；不得补写答案或给出'
        '操作建议。若证据不足、无法判定或候选回答缺少可评价依据，必须返回 '
        'status=insufficient_evidence 且不要给出分数。无法评价时返回 invalid/missing/failed，'
        '禁止把缺失、格式异常或证据不足伪装成 0 分有效奖励。\n'
        '仅返回一个 JSON 对象，格式为：'
        '{"status":"valid|invalid|missing|failed|insufficient_evidence",'
        '"dimensions":{"<维度名>":{"score":<数值>,"reason":"<简短理由>"}},'
        '"rationale":"<可选总体说明>"}。\n'
        f'Graph scope: {graph_scope}\n'
        f'Evidence sha256: {evidence_sha256}\n'
        f'Rubric: {json.dumps(_rubric_scoring_payload(rubric), ensure_ascii=False, sort_keys=True)}\n'
        f'Task id: {sample.task_id}\n'
        f'Sample id: {sample.sample_id}\n'
        f'Scenario id/version: {sample.scenario_id}:{sample.scenario_version}\n'
        f'Scenario snapshot: {snapshot.scenario_id}:{snapshot.snapshot_version}\n'
        f'Question: {sample.question}\n'
        f'Scenario: {sample.scenario_context}\n'
        f'Evidence: {_evidence_context(sample.evidence)}\n'
        f'Candidate completion id: {candidate.completion_id}\n'
        f'Candidate answer: {candidate.answer}\n'
        f'Candidate think: {candidate.think or "(omitted)"}'
    )


def _parse_teacher_response(
    response: str,
    rubric: GrpoRewardRubricSnapshot,
) -> tuple[
    GrpoRewardCandidateStatus,
    GrpoCompletionReward | None,
    str | None,
    str | None,
    str | None,
]:
    response_sha256 = _sha256_text(response) if isinstance(response, str) else None
    if not isinstance(response, str) or not response.strip():
        return (
            GrpoRewardCandidateStatus.MISSING,
            None,
            'missing_response',
            'teacher model returned an empty response',
            response_sha256,
        )
    content = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'malformed_json',
            'teacher model returned malformed JSON',
            response_sha256,
        )
    if not isinstance(parsed, dict):
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'malformed_response',
            'teacher model response must be a JSON object',
            response_sha256,
        )
    raw_status = parsed.get('status', 'valid')
    if not isinstance(raw_status, str):
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'unsupported_status',
            'teacher model returned an unsupported scoring status',
            response_sha256,
        )
    normalized_status = raw_status.strip().lower()
    if normalized_status == 'ok':
        normalized_status = 'valid'
    try:
        status = GrpoRewardCandidateStatus(normalized_status)
    except ValueError:
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'unsupported_status',
            'teacher model returned an unsupported scoring status',
            response_sha256,
        )
    if status is not GrpoRewardCandidateStatus.VALID:
        raw_reason = parsed.get('reason')
        if not isinstance(raw_reason, str) or not raw_reason.strip():
            raw_reason = parsed.get('rationale')
        reason = (
            raw_reason.strip()[:MAX_GRPO_REWARD_ERROR_CHARS]
            if isinstance(raw_reason, str) and raw_reason.strip()
            else 'teacher model did not produce a valid evaluated reward'
        )
        error_codes = {
            GrpoRewardCandidateStatus.INVALID: 'teacher_reported_invalid',
            GrpoRewardCandidateStatus.MISSING: 'teacher_reported_missing',
            GrpoRewardCandidateStatus.FAILED: 'teacher_reported_failed',
            GrpoRewardCandidateStatus.INSUFFICIENT_EVIDENCE: 'evidence_insufficient',
        }
        return status, None, error_codes[status], reason, response_sha256

    scores = parsed.get('dimensions')
    expected_dimensions = {dimension.name: dimension for dimension in rubric.dimensions}
    if not isinstance(scores, Mapping) or set(scores) != set(expected_dimensions):
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'dimension_mismatch',
            'teacher model dimensions must match every rubric dimension and no others',
            response_sha256,
        )
    dimension_results: list[GrpoDimensionScore] = []
    for name in expected_dimensions:
        raw_entry = scores.get(name)
        if not isinstance(raw_entry, Mapping) or set(raw_entry) != {'score', 'reason'}:
            return (
                GrpoRewardCandidateStatus.INVALID,
                None,
                'malformed_dimension_score',
                'each teacher dimension score must contain only a numeric score and reason',
                response_sha256,
            )
        score = raw_entry['score']
        reason = raw_entry['reason']
        if isinstance(score, bool) or not isinstance(score, int | float):
            return (
                GrpoRewardCandidateStatus.INVALID,
                None,
                'malformed_dimension_score',
                'teacher dimension scores must be numeric',
                response_sha256,
            )
        numeric_score = float(score)
        dimension = expected_dimensions[name]
        if not math.isfinite(numeric_score):
            return (
                GrpoRewardCandidateStatus.INVALID,
                None,
                'malformed_dimension_score',
                'teacher dimension scores must be finite',
                response_sha256,
            )
        if not dimension.scale_min <= numeric_score <= dimension.scale_max:
            return (
                GrpoRewardCandidateStatus.INVALID,
                None,
                'dimension_score_out_of_range',
                'teacher dimension scores must be within the accepted rubric scale',
                response_sha256,
            )
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or len(reason.strip()) > MAX_GRPO_REWARD_DIMENSION_REASON_CHARS
        ):
            return (
                GrpoRewardCandidateStatus.INVALID,
                None,
                'malformed_dimension_reason',
                'teacher dimension reasons must be nonblank bounded text',
                response_sha256,
            )
        dimension_results.append(
            GrpoDimensionScore(
                dimension=name,
                score=numeric_score,
                reason=reason.strip(),
            )
        )
    rationale_raw = parsed.get('rationale', '')
    if rationale_raw is None:
        rationale_raw = ''
    if not isinstance(rationale_raw, str):
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'malformed_rationale',
            'teacher rationale must be text',
            response_sha256,
        )
    rationale = rationale_raw.strip()[:MAX_GRPO_REWARD_RATIONALE_CHARS]
    total_weight = sum(dimension.weight for dimension in rubric.dimensions)
    total = sum(
        scored.score * expected_dimensions[scored.dimension].weight / total_weight
        for scored in dimension_results
    )
    try:
        reward = GrpoCompletionReward(
            total=total,
            dimensions=dimension_results,
            rationale=rationale,
            meets_minimum=total >= rubric.minimum_score,
        )
    except Exception:
        return (
            GrpoRewardCandidateStatus.INVALID,
            None,
            'invalid_weighted_reward',
            'teacher scores could not form a valid weighted reward',
            response_sha256,
        )
    return GrpoRewardCandidateStatus.VALID, reward, None, None, response_sha256


def validate_sample_reward_binding(
    *,
    sample: DatasetSample,
    snapshot: ScenarioSnapshot,
    rubric: GrpoRewardRubricSnapshot,
    graph_scope: str,
    expected_prompt_sha256: str,
    expected_scenario_snapshot_id: str,
    expected_evidence_sha256: str,
    sample_corpus_ids: set[str] | None = None,
) -> tuple[str, str]:
    """Validate prompt, scenario, scope, rubric and evidence associations."""

    sample_scope = sample.metadata.get('graph_scope')
    if not isinstance(sample_scope, str) or sample_scope != graph_scope:
        raise GrpoRewardValidationError('sample graph scope does not match request graph scope')
    if snapshot.graph_scope != graph_scope:
        raise GrpoRewardValidationError('scenario snapshot graph scope does not match request')
    expected_snapshot_id = f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    if (
        sample.scenario_id != str(snapshot.scenario_id)
        or sample.scenario_version != str(snapshot.snapshot_version)
        or sample.provenance.scenario_snapshot_id != expected_snapshot_id
    ):
        raise GrpoRewardValidationError('sample scenario snapshot reference is mismatched')
    if sample.scenario_context != _canonical_scenario_context(snapshot):
        raise GrpoRewardValidationError('sample scenario context does not match snapshot')
    if expected_scenario_snapshot_id != expected_snapshot_id:
        raise GrpoRewardValidationError('expected scenario snapshot id does not match sample')
    if not sample.question.strip():
        raise GrpoRewardValidationError('sample question must be nonblank')
    prompt_sha256 = sample_prompt_sha256(sample.question)
    if expected_prompt_sha256 != prompt_sha256:
        raise GrpoRewardValidationError('expected prompt fingerprint does not match sample')
    if not sample.evidence:
        raise GrpoRewardValidationError('reward evaluation requires sample evidence')
    evidence_sha256 = sample_evidence_sha256(sample.evidence)
    if expected_evidence_sha256 != evidence_sha256:
        raise GrpoRewardValidationError('expected evidence fingerprint does not match sample')
    if rubric.graph_scope != graph_scope:
        raise GrpoRewardValidationError('accepted rubric graph scope does not match request')
    if sample_corpus_ids is not None and not sample_corpus_ids.issubset(set(rubric.corpus_scope)):
        raise GrpoRewardValidationError(
            'sample corpus scope is outside the accepted rubric corpus scope'
        )
    return prompt_sha256, evidence_sha256


def load_accepted_reward_rubric(
    repository: BusinessRepository,
    *,
    rubric_id: UUID | str,
    rubric_version: int,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
) -> tuple[ChainRubric, DecisionChain]:
    rubric = get_chain_rubric(
        repository,
        rubric_id,
        rubric_version,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if rubric is None:
        raise GrpoRewardNotFoundError('accepted chain rubric version not found')
    if rubric.rubric_id != (rubric_id if isinstance(rubric_id, UUID) else UUID(str(rubric_id))):
        raise GrpoRewardValidationError('rubric identity does not match request')
    if rubric.version != rubric_version:
        raise GrpoRewardValidationError('rubric version does not match request')
    if rubric.graph_scope != graph_scope:
        raise GrpoRewardValidationError('accepted rubric graph scope does not match request')
    chain = get_decision_chain(
        repository,
        rubric.decision_chain_id,
        rubric.decision_chain_version,
        graph_scope=graph_scope,
    )
    if chain is None:
        raise GrpoRewardConflictError('chain rubric decision chain is unavailable')
    if not chain_rubric_eligible_for_scoring(rubric, chain=chain):
        raise GrpoRewardConflictError(
            'chain rubric version is not accepted and eligible for scoring'
        )
    return rubric, chain


def grpo_reward_request_sha256(
    *,
    sample: DatasetSample,
    snapshot: ScenarioSnapshot,
    rubric: GrpoRewardRubricSnapshot,
    request: GrpoRewardRequest,
    graph_scope: str,
    teacher_model_id: str,
    teacher_prompt_version: str,
    provider_fingerprint: str | None,
    sample_updated_at: str,
) -> str:
    return _sha256_json(
        {
            'sample_id': sample.sample_id,
            'task_id': sample.task_id,
            'sample_updated_at': sample_updated_at,
            'question': sample.question,
            'scenario_id': sample.scenario_id,
            'scenario_version': sample.scenario_version,
            'scenario_snapshot_id': sample.provenance.scenario_snapshot_id,
            'scenario_snapshot_sha256': scenario_snapshot_sha256(snapshot),
            'graph_scope': graph_scope,
            'evidence_sha256': sample_evidence_sha256(sample.evidence),
            'rubric': rubric.model_dump(mode='json'),
            'request': request.model_dump(mode='json'),
            'teacher_model_id': teacher_model_id,
            'teacher_prompt_version': teacher_prompt_version,
            'provider_fingerprint': provider_fingerprint,
        }
    )


async def evaluate_grpo_candidates(
    *,
    sample: DatasetSample,
    snapshot: ScenarioSnapshot,
    rubric: ChainRubric,
    chain: DecisionChain,
    request: GrpoRewardRequest,
    graph_scope: str,
    llm_call: LLMCall,
    teacher_model_id: str,
    teacher_prompt_version: str = GRPO_TEACHER_PROMPT_VERSION,
    actor: str = 'system',
    scored_at: datetime | None = None,
    sample_updated_at: str = 'unknown',
    sample_corpus_ids: set[str] | None = None,
    provider_fingerprint: str | None = None,
    request_sha256: str | None = None,
) -> GrpoRewardArtifact:
    if sample.status in {DatasetStatus.APPROVED, DatasetStatus.REJECTED}:
        raise GrpoRewardConflictError('approved or rejected samples cannot be scored')
    if not teacher_model_id.strip():
        raise GrpoRewardValidationError('teacher model version must not be blank')
    if not teacher_prompt_version.strip():
        raise GrpoRewardValidationError('teacher prompt version must not be blank')
    if not actor.strip():
        raise GrpoRewardValidationError('reward actor must not be blank')
    if not sample_updated_at.strip():
        raise GrpoRewardValidationError('sample_updated_at must be nonblank')
    if (
        rubric.rubric_id != request.rubric_id
        or rubric.version != request.rubric_version
        or rubric.graph_scope != graph_scope
        or chain.graph_scope != graph_scope
        or chain.chain_id != rubric.decision_chain_id
        or chain.version != rubric.decision_chain_version
    ):
        raise GrpoRewardValidationError('accepted rubric identity does not match request')
    if not chain_rubric_eligible_for_scoring(rubric, chain=chain):
        raise GrpoRewardConflictError(
            'chain rubric version is not accepted and eligible for scoring'
        )
    rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
    prompt_sha256, evidence_sha256 = validate_sample_reward_binding(
        sample=sample,
        snapshot=snapshot,
        rubric=rubric_snapshot,
        graph_scope=graph_scope,
        expected_prompt_sha256=request.expected_prompt_sha256,
        expected_scenario_snapshot_id=request.expected_scenario_snapshot_id,
        expected_evidence_sha256=request.expected_evidence_sha256,
        sample_corpus_ids=sample_corpus_ids,
    )
    effective_request_sha256 = request_sha256 or grpo_reward_request_sha256(
        sample=sample,
        snapshot=snapshot,
        rubric=rubric_snapshot,
        request=request,
        graph_scope=graph_scope,
        teacher_model_id=teacher_model_id,
        teacher_prompt_version=teacher_prompt_version,
        provider_fingerprint=provider_fingerprint,
        sample_updated_at=sample_updated_at,
    )
    results: list[GrpoRewardCandidateResult] = []
    for candidate in request.candidates:
        answer_sha256 = _sha256_text(candidate.answer)
        think_sha256 = _sha256_text(candidate.think) if candidate.think is not None else None
        pairing_sha256 = candidate_pairing_sha256(
            prompt_sha256=prompt_sha256,
            evidence_sha256=evidence_sha256,
            rubric_fingerprint=rubric_snapshot.content_sha256,
            completion_id=candidate.completion_id,
            answer=candidate.answer,
            think=candidate.think,
        )
        prompt = grpo_teacher_scoring_prompt(
            sample=sample,
            snapshot=snapshot,
            rubric=rubric_snapshot,
            graph_scope=graph_scope,
            evidence_sha256=evidence_sha256,
            candidate=candidate,
        )
        try:
            response = await llm_call(prompt)
        except Exception:
            status = GrpoRewardCandidateStatus.FAILED
            reward = None
            error_code = 'teacher_call_failed'
            error_reason = 'teacher model call failed'
            response_sha256 = None
        else:
            (
                status,
                reward,
                error_code,
                error_reason,
                response_sha256,
            ) = _parse_teacher_response(response, rubric_snapshot)
        results.append(
            GrpoRewardCandidateResult(
                completion_id=candidate.completion_id,
                sample_id=sample.sample_id,
                task_id=sample.task_id,
                scenario_id=sample.scenario_id,
                scenario_version=sample.scenario_version,
                scenario_snapshot_id=sample.provenance.scenario_snapshot_id,
                graph_scope=graph_scope,
                prompt_sha256=prompt_sha256,
                evidence_sha256=evidence_sha256,
                rubric_id=rubric_snapshot.rubric_id,
                rubric_version=rubric_snapshot.version,
                rubric_fingerprint=rubric_snapshot.content_sha256,
                teacher_model_id=teacher_model_id,
                teacher_prompt_version=teacher_prompt_version,
                answer=candidate.answer,
                think=candidate.think,
                answer_sha256=answer_sha256,
                think_sha256=think_sha256,
                pairing_sha256=pairing_sha256,
                status=status,
                reward=reward,
                error_code=error_code,
                error_reason=error_reason,
                response_sha256=response_sha256,
            )
        )
    status = (
        GrpoRewardEvaluationStatus.VALID
        if all(result.status is GrpoRewardCandidateStatus.VALID for result in results)
        else GrpoRewardEvaluationStatus.INVALID
    )
    now = scored_at or utc_now()
    fields: dict[str, Any] = {
        'schema_version': GRPO_REWARD_SCHEMA_VERSION,
        'reward_id': uuid4(),
        'version': 1,
        'sample_id': sample.sample_id,
        'task_id': sample.task_id,
        'scenario_id': sample.scenario_id,
        'scenario_version': sample.scenario_version,
        'scenario_snapshot_id': sample.provenance.scenario_snapshot_id,
        'scenario_snapshot_sha256': scenario_snapshot_sha256(snapshot),
        'graph_scope': graph_scope,
        'question': sample.question,
        'prompt_sha256': prompt_sha256,
        'evidence': list(sample.evidence),
        'evidence_sha256': evidence_sha256,
        'rubric': rubric_snapshot,
        'completions': results,
        'teacher_model_id': teacher_model_id,
        'teacher_prompt_version': teacher_prompt_version,
        'provider_fingerprint': provider_fingerprint,
        'status': status,
        'review_status': GrpoRewardReviewStatus.NEEDS_REVIEW,
        'reviewer': None,
        'reviewed_at': None,
        'reviewed_content_sha256': None,
        'review_note': '',
        'sample_updated_at': sample_updated_at,
        'request_sha256': effective_request_sha256,
        'actor': actor,
        'policy': GrpoRewardPolicy(),
        'created_at': now,
        'updated_at': now,
    }
    return _build_fingerprinted_artifact(fields)


def validate_grpo_reward_artifact(artifact: GrpoRewardArtifact) -> GrpoRewardArtifact:
    return GrpoRewardArtifact.model_validate(artifact.model_dump(mode='json'))


def _is_version_conflict(error: sqlite3.IntegrityError) -> bool:
    error_name = getattr(error, 'sqlite_errorname', '')
    if error_name not in {'SQLITE_CONSTRAINT_PRIMARYKEY', 'SQLITE_CONSTRAINT_UNIQUE'}:
        return False
    message = str(error).lower()
    return 'grpo_reward_artifacts.reward_id' in message and (
        'grpo_reward_artifacts.version' in message
    )


def _serialize_artifact(artifact: GrpoRewardArtifact) -> str:
    payload = artifact.model_dump_json()
    if len(payload.encode('utf-8')) > MAX_STORED_GRPO_REWARD_BYTES:
        raise GrpoRewardValidationError(
            'GRPO reward artifact exceeds the allowed stored payload size'
        )
    return payload


def _insert_artifact(
    connection: sqlite3.Connection,
    repository: BusinessRepository,
    artifact: GrpoRewardArtifact,
    *,
    actor: str,
    audit_action: str,
    details: dict[str, Any],
) -> None:
    payload = _serialize_artifact(artifact)
    try:
        connection.execute(
            'INSERT INTO grpo_reward_artifacts '
            '(reward_id, version, graph_scope, sample_id, scenario_snapshot_id, '
            'rubric_id, rubric_version, rubric_fingerprint, status, review_status, '
            'payload, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(artifact.reward_id),
                artifact.version,
                artifact.graph_scope,
                artifact.sample_id,
                artifact.scenario_snapshot_id,
                str(artifact.rubric.rubric_id),
                artifact.rubric.version,
                artifact.rubric.content_sha256,
                artifact.status.value,
                artifact.review_status.value,
                payload,
                artifact.created_at.isoformat(),
                artifact.updated_at.isoformat(),
            ),
        )
    except sqlite3.IntegrityError as error:
        if _is_version_conflict(error):
            raise GrpoRewardVersionConflictError(
                'GRPO reward artifact version already exists'
            ) from error
        raise
    repository.record_audit(
        actor=actor,
        action=audit_action,
        object_ref=f'grpo-reward:{artifact.reward_id}:v{artifact.version}',
        method='POST',
        status_code=200,
        commit=False,
        details=details,
    )


def persist_grpo_reward_artifact(
    repository: BusinessRepository,
    artifact: GrpoRewardArtifact,
    *,
    actor: str = 'system',
    commit: bool = True,
) -> GrpoRewardArtifact:
    validated = validate_grpo_reward_artifact(artifact)
    if commit:
        with repository._lock:
            repository._connection.execute('BEGIN IMMEDIATE')
            try:
                stored = _persist_in_transaction(
                    repository, repository._connection, validated, actor=actor
                )
                repository._connection.commit()
            except BaseException:
                repository._connection.rollback()
                raise
        return stored
    return _persist_in_transaction(repository, repository._connection, validated, actor=actor)


def _persist_in_transaction(
    repository: BusinessRepository,
    connection: sqlite3.Connection,
    artifact: GrpoRewardArtifact,
    *,
    actor: str,
) -> GrpoRewardArtifact:
    row = connection.execute(
        'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?',
        (artifact.sample_id,),
    ).fetchone()
    if row is None:
        raise GrpoRewardConflictError('dataset sample no longer exists')
    if row['updated_at'] != artifact.sample_updated_at:
        raise GrpoRewardConflictError('dataset sample changed; reload before scoring')
    sample = DatasetSample.model_validate_json(row['payload'])
    if sample.status in {DatasetStatus.APPROVED, DatasetStatus.REJECTED}:
        raise GrpoRewardConflictError('approved or rejected samples cannot be scored')
    _insert_artifact(
        connection,
        repository,
        artifact,
        actor=actor,
        audit_action='dataset_grpo_reward_scored',
        details={
            'reward_id': str(artifact.reward_id),
            'sample_id': artifact.sample_id,
            'task_id': artifact.task_id,
            'graph_scope': artifact.graph_scope,
            'rubric_id': str(artifact.rubric.rubric_id),
            'rubric_version': artifact.rubric.version,
            'rubric_fingerprint': artifact.rubric.content_sha256,
            'evidence_sha256': artifact.evidence_sha256,
            'teacher_model_id': artifact.teacher_model_id,
            'teacher_prompt_version': artifact.teacher_prompt_version,
            'status': artifact.status.value,
            'review_status': artifact.review_status.value,
            'candidate_statuses': {
                completion.completion_id: completion.status.value
                for completion in artifact.completions
            },
        },
    )
    return artifact


def _parse_reward_row(row: sqlite3.Row) -> GrpoRewardArtifact:
    artifact = GrpoRewardArtifact.model_validate_json(row['payload'])
    if (
        str(artifact.reward_id) != row['reward_id']
        or artifact.version != row['version']
        or artifact.graph_scope != row['graph_scope']
        or artifact.sample_id != row['sample_id']
        or artifact.status.value != row['status']
        or artifact.review_status.value != row['review_status']
    ):
        raise GrpoRewardValidationError('stored GRPO reward row does not match payload')
    return artifact


def _resolve_read_scope(*, graph_scope: str | None, allow_cross_scope: bool) -> str | None:
    if graph_scope is None and not allow_cross_scope:
        raise GrpoRewardValidationError('graph_scope is required for GRPO reward reads')
    if graph_scope is not None:
        from graph_service.business.graph_corrections import _require_scope

        graph_scope = _require_scope(graph_scope)
    return graph_scope


def _reward_corpus_visible(
    artifact: GrpoRewardArtifact, allowed_corpus_ids: set[str] | None
) -> bool:
    if allowed_corpus_ids is None:
        return True
    return set(artifact.rubric.corpus_scope).issubset(allowed_corpus_ids)


def get_grpo_reward_artifact(
    repository: BusinessRepository,
    reward_id: UUID | str,
    version: int | None = None,
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> GrpoRewardArtifact | None:
    resolved_scope = _resolve_read_scope(
        graph_scope=graph_scope, allow_cross_scope=allow_cross_scope
    )
    normalized_id = reward_id if isinstance(reward_id, UUID) else UUID(str(reward_id))
    with repository._lock:
        if resolved_scope is None:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? '
                    'ORDER BY version DESC LIMIT 1',
                    (str(normalized_id),),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? AND version = ?',
                    (str(normalized_id), version),
                ).fetchone()
        else:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? '
                    'AND graph_scope = ? ORDER BY version DESC LIMIT 1',
                    (str(normalized_id), resolved_scope),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? '
                    'AND version = ? AND graph_scope = ?',
                    (str(normalized_id), version, resolved_scope),
                ).fetchone()
    if row is None:
        return None
    artifact = _parse_reward_row(row)
    if resolved_scope is not None and artifact.graph_scope != resolved_scope:
        return None
    if not _reward_corpus_visible(artifact, allowed_corpus_ids):
        return None
    return artifact


def get_grpo_reward_versions(
    repository: BusinessRepository,
    reward_id: UUID | str,
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> list[GrpoRewardArtifact]:
    resolved_scope = _resolve_read_scope(
        graph_scope=graph_scope, allow_cross_scope=allow_cross_scope
    )
    normalized_id = reward_id if isinstance(reward_id, UUID) else UUID(str(reward_id))
    with repository._lock:
        if resolved_scope is None:
            rows = repository._connection.execute(
                'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? ORDER BY version',
                (str(normalized_id),),
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? '
                'AND graph_scope = ? ORDER BY version',
                (str(normalized_id), resolved_scope),
            ).fetchall()
    artifacts = [
        artifact
        for row in rows
        if (artifact := _parse_reward_row(row)) is not None
        and (resolved_scope is None or artifact.graph_scope == resolved_scope)
        and _reward_corpus_visible(artifact, allowed_corpus_ids)
    ]
    return artifacts


def list_grpo_rewards_for_sample(
    repository: BusinessRepository,
    sample_id: str,
    *,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None = None,
) -> list[GrpoRewardArtifact]:
    resolved_scope = _resolve_read_scope(graph_scope=graph_scope, allow_cross_scope=False)
    with repository._lock:
        rows = repository._connection.execute(
            'SELECT artifact.* FROM grpo_reward_artifacts AS artifact '
            'JOIN (SELECT reward_id, MAX(version) AS version '
            'FROM grpo_reward_artifacts WHERE sample_id = ? AND graph_scope = ? '
            'GROUP BY reward_id) AS latest '
            'ON artifact.reward_id = latest.reward_id AND artifact.version = latest.version '
            'ORDER BY artifact.created_at, artifact.reward_id',
            (sample_id, resolved_scope),
        ).fetchall()
    artifacts: list[GrpoRewardArtifact] = []
    for row in rows:
        artifact = _parse_reward_row(row)
        if _reward_corpus_visible(artifact, allowed_corpus_ids):
            artifacts.append(artifact)
    return artifacts


def review_grpo_reward_artifact(
    repository: BusinessRepository,
    artifact: GrpoRewardArtifact,
    *,
    action: str,
    reviewer: str,
    note: str = '',
    actor: str = 'system',
    expected_version: int | None = None,
) -> GrpoRewardArtifact:
    if action not in {'accept', 'reject'}:
        raise GrpoRewardValidationError('reward review action must be accept or reject')
    _require_nonblank(reviewer, 'reviewer')
    _require_nonblank(actor, 'actor')
    normalized_note = str(note or '').strip()
    review_status = (
        GrpoRewardReviewStatus.ACCEPTED if action == 'accept' else GrpoRewardReviewStatus.REJECTED
    )
    if review_status is GrpoRewardReviewStatus.REJECTED and not normalized_note:
        raise GrpoRewardValidationError('a review note is required for reward rejection')
    expected = artifact.version if expected_version is None else expected_version
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            row = repository._connection.execute(
                'SELECT * FROM grpo_reward_artifacts WHERE reward_id = ? '
                'ORDER BY version DESC LIMIT 1',
                (str(artifact.reward_id),),
            ).fetchone()
            if row is None:
                raise GrpoRewardNotFoundError('GRPO reward artifact not found')
            latest = _parse_reward_row(row)
            if latest.graph_scope != artifact.graph_scope:
                raise GrpoRewardConflictError(
                    'GRPO reward graph scope cannot change across versions'
                )
            if latest.version != expected:
                raise GrpoRewardVersionConflictError(
                    f'GRPO reward changed from version {expected} to version {latest.version}'
                )
            if (
                review_status is GrpoRewardReviewStatus.ACCEPTED
                and latest.status is not GrpoRewardEvaluationStatus.VALID
            ):
                raise GrpoRewardValidationError('invalid reward evaluations cannot be accepted')
            reviewed_at = utc_now()
            fingerprint = grpo_reward_artifact_fingerprint(latest)
            fields = latest.model_dump(
                exclude={
                    'version',
                    'review_status',
                    'reviewer',
                    'reviewed_at',
                    'reviewed_content_sha256',
                    'review_note',
                    'created_at',
                    'updated_at',
                }
            )
            fields.update(
                {
                    'version': latest.version + 1,
                    'review_status': review_status,
                    'reviewer': reviewer.strip(),
                    'reviewed_at': reviewed_at,
                    'reviewed_content_sha256': fingerprint,
                    'review_note': normalized_note,
                    'created_at': reviewed_at,
                    'updated_at': reviewed_at,
                }
            )
            new_artifact = GrpoRewardArtifact.model_validate(fields)
            _insert_artifact(
                repository._connection,
                repository,
                new_artifact,
                actor=actor,
                audit_action='dataset_grpo_reward_reviewed',
                details={
                    'reward_id': str(new_artifact.reward_id),
                    'sample_id': new_artifact.sample_id,
                    'graph_scope': new_artifact.graph_scope,
                    'rubric_id': str(new_artifact.rubric.rubric_id),
                    'rubric_version': new_artifact.rubric.version,
                    'review_status': new_artifact.review_status.value,
                    'evaluation_status': new_artifact.status.value,
                    'version': new_artifact.version,
                },
            )
            repository._connection.commit()
        except BaseException:
            repository._connection.rollback()
            raise
    return new_artifact
