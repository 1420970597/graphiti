from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar
from uuid import UUID, uuid4

from business_core.datasets import Rubric
from business_core.documents import EvidenceRef
from pydantic import Field, ValidationError, field_validator, model_validator

from graph_service.business.decision_chains import (
    DecisionChain,
    DecisionChainStatus,
    decision_chain_correction_dependencies_visible,
    decision_chain_correction_dependency_document_ids,
    decision_chain_evidence_fingerprint,
    decision_chain_review_is_valid,
    get_decision_chain,
)
from graph_service.business.models import (
    BusinessModel,
    GenerationTemplateKind,
    TemplateStatus,
    utc_now,
)
from graph_service.business.repository import BusinessRepository

CHAIN_RUBRIC_CONFIG_VERSION_V1 = 'chain-rubric.v1'
DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION = CHAIN_RUBRIC_CONFIG_VERSION_V1
CHAIN_RUBRIC_GENERATOR_VERSION = 'chain-rubric-generator.v1'
# DecisionChain allows 1,024 steps and 4,096 step relations; the rubric limit
# leaves room for those mappings plus the baseline/task-goal dimensions while
# rejecting pathological prerequisite graphs as controlled domain validation.
MAX_CHAIN_RUBRIC_DIMENSIONS = 8192
# Dependency dimensions combine the source and target step evidence (each step
# permits up to 256 refs), so the per-dimension bound must allow 512 refs.
MAX_CHAIN_RUBRIC_DIMENSION_EVIDENCE = 512
MAX_CHAIN_RUBRIC_DIMENSION_STEP_REFS = 1024
# Corpus identifiers are bounded above the chain's top-level evidence cap.
MAX_CHAIN_RUBRIC_CORPUS_SCOPE = 4096
MAX_CHAIN_RUBRIC_DIMENSION_NAME_LENGTH = 700
MAX_CHAIN_RUBRIC_CRITERION_LENGTH = 8000
MAX_CHAIN_RUBRIC_EVIDENCE_STEP_TEXT = 3000
MAX_CHAIN_RUBRIC_PREREQUISITE_TEXT = 1200
MAX_CHAIN_RUBRIC_STEP_TITLE_TEXT = 400
MIN_DETERMINABLE_CRITERION_LENGTH = 10


class ChainRubricError(ValueError):
    """Base class for expected chain rubric domain failures."""


class ChainRubricValidationError(ChainRubricError):
    """Raised when chain rubric derivation or lifecycle input is invalid."""


class ChainRubricConflictError(ChainRubricError):
    """Raised when chain rubric identity, scope or lifecycle state conflicts."""


class ChainRubricVersionConflictError(ChainRubricConflictError):
    """Raised when a chain rubric version changed since it was read."""


class ChainRubricNotFoundError(KeyError):
    """Raised when a chain rubric version does not exist."""


_GENERIC_CRITERIA = frozenset(
    {
        'quality',
        'quality good/bad',
        'answer quality',
        'good',
        'bad',
        'quality good',
        'quality bad',
        '好',
        '差',
        '回答质量',
        '质量好',
        '质量差',
        '质量好/差',
        '质量好或差',
    }
)


class ChainRubricStatus(StrEnum):
    DRAFT = 'draft'
    NEEDS_REVIEW = 'needs_review'
    ACCEPTED = 'accepted'
    REJECTED = 'rejected'


class ChainRubricDimensionKind(StrEnum):
    DECISION_STEP = 'decision_step'
    STEP_DEPENDENCY = 'step_dependency'
    TASK_GOAL = 'task_goal'
    EVIDENCE_SUPPORT = 'evidence_support'
    SCENARIO_CONSTRAINT_CONSISTENCY = 'scenario_constraint_consistency'
    ANSWER_COMPLETENESS = 'answer_completeness'
    TEMPLATE_ADHERENCE = 'template_adherence'


class ChainRubricPolicyStatus(StrEnum):
    """Whether a rubric config's weights/thresholds are signed-off policy.

    ``provisional_default`` marks implementation defaults that are still
    awaiting business confirmation. It prevents callers from mistaking the
    versioned numeric defaults for an approved grading policy.
    """

    PROVISIONAL_DEFAULT = 'provisional_default'


_BASELINE_KINDS = (
    ChainRubricDimensionKind.EVIDENCE_SUPPORT,
    ChainRubricDimensionKind.SCENARIO_CONSTRAINT_CONSISTENCY,
    ChainRubricDimensionKind.ANSWER_COMPLETENESS,
    ChainRubricDimensionKind.TEMPLATE_ADHERENCE,
)
_BASELINE_KIND_SET = frozenset(_BASELINE_KINDS)


@dataclass(frozen=True)
class BaselineDimensionSpec:
    kind: ChainRubricDimensionKind
    name: str
    description: str


@dataclass(frozen=True)
class ChainRubricVisibilityContext:
    """Caller authorization context rechecked inside persistence transactions."""

    document_store: Any
    allowed_corpus_ids: set[str] | None
    allowed_graph_scopes: set[str] | None
    can_access_all_scopes: bool


@dataclass(frozen=True)
class ChainRubricConfig:
    config_version: str
    generator_version: str
    scale_min: float
    scale_max: float
    minimum_score: float
    baseline_weight: float
    task_goal_weight: float
    step_weight: float
    dependency_weight: float
    baseline_dimensions: tuple[BaselineDimensionSpec, ...]
    policy_status: ChainRubricPolicyStatus
    policy_note: str

    def weight_for_kind(self, kind: ChainRubricDimensionKind) -> float:
        if kind in _BASELINE_KIND_SET:
            return self.baseline_weight
        if kind == ChainRubricDimensionKind.TASK_GOAL:
            return self.task_goal_weight
        if kind == ChainRubricDimensionKind.DECISION_STEP:
            return self.step_weight
        return self.dependency_weight


_CHAIN_RUBRIC_CONFIG_V1 = ChainRubricConfig(
    config_version=CHAIN_RUBRIC_CONFIG_VERSION_V1,
    generator_version=CHAIN_RUBRIC_GENERATOR_VERSION,
    scale_min=0.0,
    scale_max=1.0,
    minimum_score=0.7,
    baseline_weight=1.0,
    task_goal_weight=1.0,
    step_weight=1.0,
    dependency_weight=1.0,
    baseline_dimensions=(
        BaselineDimensionSpec(
            kind=ChainRubricDimensionKind.EVIDENCE_SUPPORT,
            name='evidence_support',
            description=(
                '回答中的每项事实性陈述均须可追溯到给定证据包中的具体来源'
                '（图谱事实、文档页码/结构定位或场景字段）；出现无法追溯、与来源矛盾'
                '或超出证据范围的断言时本维度不满足。'
            ),
        ),
        BaselineDimensionSpec(
            kind=ChainRubricDimensionKind.SCENARIO_CONSTRAINT_CONSISTENCY,
            name='scenario_constraint_consistency',
            description=(
                '回答须与给定场景快照中的态势、兵力、目标与约束保持一致；与任一已声明'
                '约束冲突、擅改场景数值或引入快照外前提时本维度不满足。'
            ),
        ),
        BaselineDimensionSpec(
            kind=ChainRubricDimensionKind.ANSWER_COMPLETENESS,
            name='answer_completeness',
            description=(
                '回答须完整回应问题要求并覆盖全部必需链路步骤与前置依赖，给出可核对的'
                '结论及条件分支；遗漏关键步骤、依赖或结论时本维度不满足。'
            ),
        ),
        BaselineDimensionSpec(
            kind=ChainRubricDimensionKind.TEMPLATE_ADHERENCE,
            name='template_adherence',
            description=(
                '回答须遵循配置的答案模板、角色与输出格式要求，并按要求附带引用；'
                '若派生时记录了答案模板版本，以该版本要求为准；未记录模板来源输入时仅'
                '按已声明输出格式要求判定，不声称已校验未提供的模板；结构、角色或格式'
                '偏离适用要求时本维度不满足。'
            ),
        ),
    ),
    policy_status=ChainRubricPolicyStatus.PROVISIONAL_DEFAULT,
    policy_note=(
        'chain-rubric.v1 的 0–1 量表、1.0 权重与 0.7 合格阈值是待业务确认的版本化默认值，'
        '不是已签收评分政策；派生 rubric 仍须独立复核后才可作为评分依据。'
    ),
)
SUPPORTED_CHAIN_RUBRIC_CONFIGS: dict[str, ChainRubricConfig] = {
    CHAIN_RUBRIC_CONFIG_VERSION_V1: _CHAIN_RUBRIC_CONFIG_V1,
}


def get_chain_rubric_config(config_version: str) -> ChainRubricConfig:
    if not isinstance(config_version, str) or not config_version.strip():
        raise ChainRubricValidationError('chain rubric config_version must be nonblank')
    config = SUPPORTED_CHAIN_RUBRIC_CONFIGS.get(config_version)
    if config is None:
        raise ChainRubricValidationError(
            f'unsupported chain rubric config_version: {config_version}'
        )
    return config


def _require_nonblank(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChainRubricValidationError(f'{field_name} must be nonblank')
    return value


def _require_scope_text(value: str, field_name: str, *, max_length: int = 200) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or len(value) > max_length
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ChainRubricValidationError(
            f'{field_name} must be a nonblank identifier within {max_length} characters'
        )
    return value


def _reject_bool(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ChainRubricValidationError(f'{field_name} must be a finite number')
    return value


def _validate_finite_number(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ChainRubricValidationError(f'{field_name} must be a finite number')
    return value


def _criterion_error(description: str, *, name: str | None = None) -> str | None:
    stripped = description.strip()
    if not stripped:
        return 'rubric dimension description must be nonblank'
    if len(stripped) < MIN_DETERMINABLE_CRITERION_LENGTH:
        return (
            'rubric dimension description must be a determinable criterion of at least '
            f'{MIN_DETERMINABLE_CRITERION_LENGTH} characters'
        )
    normalized = stripped.casefold()
    if normalized in _GENERIC_CRITERIA or (
        name is not None and normalized == name.strip().casefold()
    ):
        return 'rubric dimension description must be determinable and cannot use a generic quality label'
    return None


def _truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + '…'


def _canonical_evidence(ref: EvidenceRef) -> str:
    return json.dumps(
        ref.model_dump(mode='json'),
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        default=str,
    )


def _dedup_evidence(refs: Sequence[EvidenceRef]) -> list[EvidenceRef]:
    seen: set[str] = set()
    result: list[EvidenceRef] = []
    for ref in refs:
        key = _canonical_evidence(ref)
        if key in seen:
            continue
        seen.add(key)
        result.append(ref)
    return result


def _bounded_evidence(
    refs: Sequence[EvidenceRef], limit: int = MAX_CHAIN_RUBRIC_DIMENSION_EVIDENCE
) -> list[EvidenceRef]:
    """Return all unique applicable evidence, failing closed above the contract limit.

    Derivation must never silently truncate applicable evidence: a truncated
    criterion would look complete while omitting evidence that supports it.
    """

    unique = _dedup_evidence(refs)
    if len(unique) > limit:
        raise ChainRubricValidationError(
            f'rubric dimension applicable evidence exceeds the {limit}-reference limit; '
            'refusing to truncate evidence'
        )
    return unique


def chain_rubric_evidence_sha256(dimensions: Sequence[DerivedRubricDimension]) -> str:
    refs = sorted(
        {_canonical_evidence(ref) for dimension in dimensions for ref in dimension.evidence}
    )
    return hashlib.sha256(
        json.dumps(refs, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


class ScenarioSnapshotSource(BusinessModel):
    """Pinned scenario snapshot/template versions supplied as rubric inputs."""

    scenario_id: UUID
    snapshot_version: int = Field(ge=1)
    template_id: UUID
    template_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)

    @field_validator('graph_scope')
    @classmethod
    def validate_graph_scope(cls, value: str) -> str:
        return _require_scope_text(value, 'source_inputs.scenario_snapshot.graph_scope')


class GenerationTemplateSource(BusinessModel):
    """Pinned generation template version supplied as a rubric input."""

    template_id: UUID
    version: int = Field(ge=1)
    template_kind: GenerationTemplateKind
    content_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')


class ChainRubricSourceInputs(BusinessModel):
    """Records which versioned template/scenario inputs informed the rubric."""

    scenario_snapshot: ScenarioSnapshotSource | None = None
    answer_template: GenerationTemplateSource | None = None
    think_template: GenerationTemplateSource | None = None

    @model_validator(mode='after')
    def validate_source_kinds(self) -> ChainRubricSourceInputs:
        errors: list[str] = []
        if (
            self.answer_template is not None
            and self.answer_template.template_kind is not GenerationTemplateKind.ANSWER
        ):
            errors.append('source_inputs.answer_template must reference an answer template')
        if (
            self.think_template is not None
            and self.think_template.template_kind is not GenerationTemplateKind.THINK
        ):
            errors.append('source_inputs.think_template must reference a think template')
        if errors:
            raise ChainRubricValidationError('; '.join(errors))
        return self


class DerivedRubricDimension(BusinessModel):
    name: str = Field(min_length=1, max_length=MAX_CHAIN_RUBRIC_DIMENSION_NAME_LENGTH)
    kind: ChainRubricDimensionKind
    description: str = Field(min_length=1, max_length=MAX_CHAIN_RUBRIC_CRITERION_LENGTH)
    weight: float
    scale_min: float = 0.0
    scale_max: float = 1.0
    minimum_score: float
    version_source: str = Field(min_length=1, max_length=100)
    chain_step_ids: list[str] = Field(
        default_factory=list, max_length=MAX_CHAIN_RUBRIC_DIMENSION_STEP_REFS
    )
    step_id: str | None = Field(default=None, max_length=200)
    order_index: int | None = Field(default=None, ge=0)
    source_step_id: str | None = Field(default=None, max_length=200)
    target_step_id: str | None = Field(default=None, max_length=200)
    relation_type: str | None = Field(default=None, max_length=100)
    required: bool = True
    prerequisite_step_ids: list[str] = Field(default_factory=list, max_length=256)
    task_goal: str | None = Field(default=None, max_length=2000)
    evidence: list[EvidenceRef] = Field(
        default_factory=list, max_length=MAX_CHAIN_RUBRIC_DIMENSION_EVIDENCE
    )

    @field_validator('weight', 'scale_min', 'scale_max', 'minimum_score', mode='before')
    @classmethod
    def reject_bool_metrics(cls, value: Any, info: Any) -> Any:
        return _reject_bool(value, str(info.field_name))

    @field_validator('weight', 'scale_min', 'scale_max', 'minimum_score')
    @classmethod
    def validate_finite_metrics(cls, value: float, info: Any) -> float:
        return _validate_finite_number(value, str(info.field_name))

    @field_validator(
        'name',
        'version_source',
        'step_id',
        'source_step_id',
        'target_step_id',
        'relation_type',
        'task_goal',
    )
    @classmethod
    def validate_nonblank_text(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, str(info.field_name))
        return value

    @field_validator('chain_step_ids', 'prerequisite_step_ids')
    @classmethod
    def validate_step_refs(cls, value: list[str], info: Any) -> list[str]:
        named = str(info.field_name)
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ChainRubricValidationError(f'rubric dimension {named} must be nonblank')
            if len(item) > 200:
                raise ChainRubricValidationError(f'rubric dimension {named} entries are too long')
        if len(set(value)) != len(value):
            raise ChainRubricValidationError(f'rubric dimension {named} must be unique')
        return value

    @model_validator(mode='after')
    def validate_dimension(self) -> DerivedRubricDimension:
        errors: list[str] = []
        criterion_error = _criterion_error(self.description, name=self.name)
        if criterion_error is not None:
            errors.append(criterion_error)
        if self.weight < 0:
            errors.append('rubric dimension weight must be non-negative')
        if not (0.0 <= self.scale_min < self.scale_max <= 1.0):
            errors.append('rubric dimension scale must satisfy 0 <= scale_min < scale_max <= 1')
        if not (self.scale_min <= self.minimum_score <= self.scale_max):
            errors.append('rubric dimension minimum_score must be within the dimension scale')
        if not self.evidence:
            errors.append('rubric dimension must include applicable evidence')
        if not self.chain_step_ids:
            errors.append('rubric dimension must include applicable chain_step_ids')
        if self.kind == ChainRubricDimensionKind.DECISION_STEP:
            if not self.step_id:
                errors.append('decision_step dimensions require step_id')
            if self.order_index is None:
                errors.append('decision_step dimensions require order_index')
            if any(
                value is not None
                for value in (
                    self.source_step_id,
                    self.target_step_id,
                    self.relation_type,
                    self.task_goal,
                )
            ):
                errors.append('decision_step dimensions cannot set dependency or task_goal fields')
            if self.step_id is not None and self.step_id in self.prerequisite_step_ids:
                errors.append('decision_step dimensions cannot depend on themselves')
            if self.step_id is not None and set(self.chain_step_ids) != {
                self.step_id,
                *self.prerequisite_step_ids,
            }:
                errors.append(
                    'decision_step dimensions chain_step_ids must include the step and its '
                    'prerequisite steps'
                )
        elif self.kind == ChainRubricDimensionKind.STEP_DEPENDENCY:
            if not self.source_step_id or not self.target_step_id:
                errors.append(
                    'step_dependency dimensions require source_step_id and target_step_id'
                )
            elif self.source_step_id == self.target_step_id:
                errors.append('step_dependency dimensions require distinct source and target steps')
            if not self.relation_type:
                errors.append('step_dependency dimensions require relation_type')
            if any(value is not None for value in (self.step_id, self.order_index, self.task_goal)):
                errors.append(
                    'step_dependency dimensions cannot set step_id, order_index or task_goal'
                )
            if self.prerequisite_step_ids:
                errors.append('step_dependency dimensions cannot set prerequisite_step_ids')
            if (
                self.source_step_id
                and self.target_step_id
                and set(self.chain_step_ids)
                != {
                    self.source_step_id,
                    self.target_step_id,
                }
            ):
                errors.append(
                    'step_dependency dimensions chain_step_ids must include the source and '
                    'target steps'
                )
        elif self.kind == ChainRubricDimensionKind.TASK_GOAL:
            if not self.task_goal:
                errors.append('task_goal dimensions require task_goal')
            if any(
                value is not None
                for value in (
                    self.step_id,
                    self.order_index,
                    self.source_step_id,
                    self.target_step_id,
                    self.relation_type,
                )
            ):
                errors.append('task_goal dimensions cannot set chain mapping fields')
            if self.prerequisite_step_ids:
                errors.append('task_goal dimensions cannot set prerequisite_step_ids')
        else:
            if any(
                value is not None
                for value in (
                    self.step_id,
                    self.order_index,
                    self.source_step_id,
                    self.target_step_id,
                    self.relation_type,
                    self.task_goal,
                )
            ):
                errors.append('baseline rubric dimensions cannot set chain mapping fields')
            if self.prerequisite_step_ids:
                errors.append('baseline rubric dimensions cannot set prerequisite_step_ids')
        if errors:
            raise ChainRubricValidationError('; '.join(errors))
        return self


class ChainRubricProvenance(BusinessModel):
    decision_chain_id: UUID
    decision_chain_version: int = Field(ge=1)
    decision_chain_evidence_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    extraction_profile_version: int | None = Field(default=None, ge=1)
    extraction_profile_hash: str | None = Field(default=None, min_length=64, max_length=64)
    config_version: str = Field(min_length=1, max_length=100)
    generator_version: str = Field(min_length=1, max_length=100)
    policy_status: ChainRubricPolicyStatus
    policy_note: str = Field(min_length=1, max_length=1000)
    evidence_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    task_goals: list[str] = Field(default_factory=list, max_length=20)
    source_inputs: ChainRubricSourceInputs = Field(default_factory=ChainRubricSourceInputs)

    @field_validator('config_version', 'generator_version', 'policy_note')
    @classmethod
    def validate_nonblank_provenance_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, str(info.field_name))

    @field_validator('task_goals')
    @classmethod
    def validate_task_goals(cls, value: list[str]) -> list[str]:
        for goal in value:
            if not isinstance(goal, str) or not goal.strip():
                raise ChainRubricValidationError('task_goals entries must be nonblank strings')
            if len(goal) > 2000:
                raise ChainRubricValidationError(
                    'task_goals entries must be at most 2000 characters'
                )
        if len(set(value)) != len(value):
            raise ChainRubricValidationError('task_goals entries must be unique')
        return value

    @model_validator(mode='after')
    def validate_provenance(self) -> ChainRubricProvenance:
        if self.extraction_profile_hash is not None and self.extraction_profile_version is None:
            raise ChainRubricValidationError(
                'extraction_profile_hash requires extraction_profile_version'
            )
        config = get_chain_rubric_config(self.config_version)
        if self.generator_version != config.generator_version:
            raise ChainRubricValidationError(
                'provenance generator_version must match the configured rubric generator version'
            )
        if self.policy_status != config.policy_status:
            raise ChainRubricValidationError(
                'provenance policy_status must match the versioned rubric config'
            )
        if self.policy_note != config.policy_note:
            raise ChainRubricValidationError(
                'provenance policy_note must match the versioned rubric config'
            )
        return self


class ChainRubricData(BusinessModel):
    graph_scope: str = Field(min_length=1, max_length=200)
    corpus_scope: list[str] = Field(default_factory=list, max_length=MAX_CHAIN_RUBRIC_CORPUS_SCOPE)
    decision_chain_id: UUID
    decision_chain_version: int = Field(ge=1)
    decision_chain_evidence_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    scale_min: float = 0.0
    scale_max: float = 1.0
    minimum_score: float
    dimensions: list[DerivedRubricDimension] = Field(
        min_length=1, max_length=MAX_CHAIN_RUBRIC_DIMENSIONS
    )
    provenance: ChainRubricProvenance
    status: ChainRubricStatus = ChainRubricStatus.NEEDS_REVIEW
    created_by: str | None = Field(default=None, max_length=200)
    reviewer: str | None = Field(default=None, max_length=200)
    reviewed_at: datetime | None = None
    reviewed_content_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    review_note: str = Field(default='', max_length=4000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def config_version(self) -> str:
        return self.provenance.config_version

    @property
    def generator_version(self) -> str:
        return self.provenance.generator_version

    @field_validator('graph_scope')
    @classmethod
    def validate_graph_scope(cls, value: str) -> str:
        return _require_scope_text(value, 'graph_scope')

    @field_validator('corpus_scope')
    @classmethod
    def validate_corpus_scope(cls, value: list[str]) -> list[str]:
        for item in value:
            _require_scope_text(item, 'corpus_scope entry')
        if len(set(value)) != len(value):
            raise ChainRubricValidationError('corpus_scope entries must be unique')
        return value

    @field_validator('scale_min', 'scale_max', 'minimum_score', mode='before')
    @classmethod
    def reject_bool_metrics(cls, value: Any, info: Any) -> Any:
        return _reject_bool(value, str(info.field_name))

    @field_validator('scale_min', 'scale_max', 'minimum_score')
    @classmethod
    def validate_finite_metrics(cls, value: float, info: Any) -> float:
        return _validate_finite_number(value, str(info.field_name))

    @field_validator('created_by', 'reviewer')
    @classmethod
    def validate_optional_actor(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, str(info.field_name))
        return value

    @model_validator(mode='after')
    def validate_rubric(self) -> ChainRubricData:
        errors: list[str] = []
        if not (0.0 <= self.scale_min < self.scale_max <= 1.0):
            errors.append('rubric scale must satisfy 0 <= scale_min < scale_max <= 1')
        if not (self.scale_min <= self.minimum_score <= self.scale_max):
            errors.append('rubric minimum_score must be within the rubric scale')
        config = get_chain_rubric_config(self.provenance.config_version)
        if (
            self.scale_min != config.scale_min
            or self.scale_max != config.scale_max
            or self.minimum_score != config.minimum_score
        ):
            errors.append('rubric scale and minimum_score must match its versioned config')
        if (
            self.provenance.decision_chain_id != self.decision_chain_id
            or self.provenance.decision_chain_version != self.decision_chain_version
            or self.provenance.decision_chain_evidence_sha256 != self.decision_chain_evidence_sha256
        ):
            errors.append('rubric provenance must match the pinned decision chain identity')
        scenario_source = self.provenance.source_inputs.scenario_snapshot
        if scenario_source is not None and scenario_source.graph_scope != self.graph_scope:
            errors.append(
                'rubric source_inputs scenario snapshot graph_scope must match the rubric scope'
            )

        names = [dimension.name for dimension in self.dimensions]
        if len(set(names)) != len(names):
            errors.append('rubric dimension names must be unique')
        total_weight = sum(dimension.weight for dimension in self.dimensions)
        if not math.isfinite(total_weight) or total_weight <= 0:
            errors.append('rubric weights must have a finite positive total')
        if self.provenance.evidence_sha256 != chain_rubric_evidence_sha256(self.dimensions):
            errors.append('rubric provenance evidence_sha256 must match dimension evidence')

        baseline_specs = {spec.kind: spec for spec in config.baseline_dimensions}
        baseline_seen: dict[ChainRubricDimensionKind, DerivedRubricDimension] = {}
        step_dimensions: dict[str, DerivedRubricDimension] = {}
        order_indices: list[int] = []
        dependency_keys: set[tuple[str, str, str]] = set()
        task_goal_dimensions: list[DerivedRubricDimension] = []
        for dimension in self.dimensions:
            if (
                dimension.scale_min != self.scale_min
                or dimension.scale_max != self.scale_max
                or dimension.minimum_score != config.minimum_score
                or dimension.weight != config.weight_for_kind(dimension.kind)
            ):
                errors.append(
                    f'rubric dimension {dimension.name} scale, threshold or weight must match '
                    'its versioned config'
                )
            if dimension.version_source != self.provenance.config_version:
                errors.append(
                    f'rubric dimension {dimension.name} version_source must match the versioned '
                    'rubric config'
                )
            if dimension.kind in _BASELINE_KIND_SET:
                if dimension.kind in baseline_seen:
                    errors.append(
                        f'rubric has duplicate baseline dimension kind {dimension.kind.value}'
                    )
                baseline_seen[dimension.kind] = dimension
                spec = baseline_specs[dimension.kind]
                if dimension.name != spec.name:
                    errors.append(
                        f'rubric baseline dimension {dimension.kind.value} must be named '
                        f'{spec.name}'
                    )
                if dimension.description != spec.description:
                    errors.append(
                        f'rubric baseline dimension {spec.name} description must match its '
                        'versioned config'
                    )
            elif dimension.kind == ChainRubricDimensionKind.DECISION_STEP:
                step_id = dimension.step_id
                if step_id is None:
                    errors.append('decision_step dimensions require step_id')
                elif step_id in step_dimensions:
                    errors.append(f'rubric has duplicate step mapping for {step_id}')
                else:
                    step_dimensions[step_id] = dimension
                    if dimension.order_index is not None:
                        order_indices.append(dimension.order_index)
            elif dimension.kind == ChainRubricDimensionKind.STEP_DEPENDENCY:
                source_id = dimension.source_step_id
                target_id = dimension.target_step_id
                relation_type = dimension.relation_type
                if source_id and target_id and relation_type:
                    key = (source_id, target_id, relation_type)
                    if key in dependency_keys:
                        errors.append(f'rubric has duplicate dependency mapping {key}')
                    dependency_keys.add(key)
            elif dimension.kind == ChainRubricDimensionKind.TASK_GOAL:
                task_goal_dimensions.append(dimension)

        for kind, spec in baseline_specs.items():
            if kind not in baseline_seen:
                errors.append(f'rubric is missing required baseline dimension {spec.name}')
        if not step_dimensions:
            errors.append('rubric must map at least one decision chain step')
        if len(set(order_indices)) != len(order_indices):
            errors.append('rubric decision step order_index values must be unique')
        for step_id, dimension in step_dimensions.items():
            for prerequisite_id in dimension.prerequisite_step_ids:
                prerequisite = step_dimensions.get(prerequisite_id)
                if prerequisite is None:
                    errors.append(
                        f'rubric step {step_id} references unknown prerequisite step '
                        f'{prerequisite_id}'
                    )
                    continue
                if (
                    dimension.order_index is not None
                    and prerequisite.order_index is not None
                    and prerequisite.order_index >= dimension.order_index
                ):
                    errors.append('rubric prerequisite mappings must precede dependent steps')
        for source_id, target_id, relation_type in dependency_keys:
            source = step_dimensions.get(source_id)
            target = step_dimensions.get(target_id)
            if source is None or target is None:
                errors.append(
                    f'rubric dependency {source_id}->{target_id} must reference mapped steps'
                )
                continue
            if (
                relation_type == 'prerequisite'
                and source.order_index is not None
                and target.order_index is not None
                and source.order_index >= target.order_index
            ):
                errors.append('rubric prerequisite dependencies must point to later steps')
        mapped_goals = [dimension.task_goal for dimension in task_goal_dimensions]
        if any(goal is None for goal in mapped_goals):
            errors.append('task_goal dimensions require task_goal')
        if sorted(goal for goal in mapped_goals if goal is not None) != sorted(
            self.provenance.task_goals
        ):
            errors.append('rubric provenance task_goals must match task_goal dimensions')

        if self.reviewed_content_sha256 is not None and self.status not in (
            ChainRubricStatus.ACCEPTED,
            ChainRubricStatus.REJECTED,
        ):
            errors.append('reviewed_content_sha256 requires an accepted or rejected review state')
        if self.reviewed_at is not None and (self.reviewer is None or not self.reviewer.strip()):
            errors.append('reviewed_at requires a nonblank reviewer')
        if self.status in (ChainRubricStatus.ACCEPTED, ChainRubricStatus.REJECTED):
            if self.reviewer is None or not self.reviewer.strip():
                errors.append('accepted or rejected chain rubric requires a nonblank reviewer')
            if self.reviewed_at is None:
                errors.append('accepted or rejected chain rubric requires reviewed_at')
            if self.reviewed_content_sha256 is None:
                errors.append('accepted or rejected chain rubric requires reviewed_content_sha256')
            elif self.reviewed_content_sha256 != chain_rubric_fingerprint(self):
                errors.append(
                    'reviewed_content_sha256 must match the chain rubric content fingerprint'
                )
        if errors:
            raise ChainRubricValidationError('; '.join(errors))
        return self


class ChainRubric(ChainRubricData):
    rubric_id: UUID
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime

    def to_scoring_rubric(self) -> Rubric:
        return Rubric(
            version=(
                f'{self.provenance.config_version}:chain-v{self.decision_chain_version}:'
                f'rubric-v{self.version}'
            ),
            rubric_id=str(self.rubric_id),
            dimensions={dimension.name: dimension.description for dimension in self.dimensions},
            weights={dimension.name: dimension.weight for dimension in self.dimensions},
            minimum_score=self.minimum_score,
        )


class ChainRubricCreate(ChainRubricData):
    rubric_id: UUID | None = None


def chain_rubric_fingerprint(rubric: ChainRubricData) -> str:
    dimensions: list[dict[str, Any]] = []
    for dimension in sorted(rubric.dimensions, key=lambda item: item.name):
        payload = dimension.model_dump(mode='json')
        payload['chain_step_ids'] = sorted(payload['chain_step_ids'])
        payload['prerequisite_step_ids'] = sorted(payload['prerequisite_step_ids'])
        dimensions.append(payload)
    payload = {
        'graph_scope': rubric.graph_scope,
        'corpus_scope': sorted(rubric.corpus_scope),
        'decision_chain_id': str(rubric.decision_chain_id),
        'decision_chain_version': rubric.decision_chain_version,
        'decision_chain_evidence_sha256': rubric.decision_chain_evidence_sha256,
        'scale_min': rubric.scale_min,
        'scale_max': rubric.scale_max,
        'minimum_score': rubric.minimum_score,
        'dimensions': dimensions,
        'provenance': {
            **rubric.provenance.model_dump(mode='json'),
            'task_goals': sorted(rubric.provenance.task_goals),
        },
        'metadata': rubric.metadata,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            default=str,
        ).encode('utf-8')
    ).hexdigest()


def _decision_chain_eligible_for_rubric(chain: DecisionChain) -> bool:
    status = getattr(getattr(chain, 'status', None), 'value', getattr(chain, 'status', None))
    if status != DecisionChainStatus.ACCEPTED.value:
        return False
    if not decision_chain_review_is_valid(chain):
        return False
    steps = getattr(chain, 'steps', None) or []
    if not steps:
        return False
    if not all(getattr(step, 'evidence', None) for step in steps):
        return False
    top_level_evidence = getattr(chain, 'evidence', None) or []
    return bool(top_level_evidence or any(step.evidence for step in steps))


def _dependency_specs(chain: DecisionChain) -> list[tuple[str, str, str, bool]]:
    specs: dict[tuple[str, str, str], bool] = {}
    for step in sorted(chain.steps, key=lambda item: (item.order_index, item.step_id)):
        for prerequisite_id in step.prerequisite_step_ids:
            key = (prerequisite_id, step.step_id, 'prerequisite')
            specs[key] = specs.get(key, False) or True
    for relation in chain.step_relations:
        key = (relation.source_step_id, relation.target_step_id, relation.relation_type)
        specs[key] = specs.get(key, False) or bool(relation.required)
    position = {step.step_id: step.order_index for step in chain.steps}
    fallback = len(position) + len(chain.step_relations) + 1
    return sorted(
        (
            (source_id, target_id, relation_type, required)
            for (source_id, target_id, relation_type), required in specs.items()
        ),
        key=lambda item: (
            position.get(item[0], fallback),
            position.get(item[1], fallback),
            item[2],
            item[0],
            item[1],
        ),
    )


def _ordered_step_refs(step_ids: Sequence[str], chain: DecisionChain) -> list[str]:
    order = {step.step_id: step.order_index for step in chain.steps}
    return sorted(dict.fromkeys(step_ids), key=lambda step_id: (order.get(step_id, 10**9), step_id))


def _step_dimension_description(step: Any) -> str:
    parts = [f'回答必须明确处理链路步骤 {step.order_index + 1}（step_id={step.step_id}）']
    title = getattr(step, 'title', '') or ''
    if title.strip():
        parts[0] += f'「{_truncate_text(title.strip(), MAX_CHAIN_RUBRIC_STEP_TITLE_TEXT)}」'
    description = getattr(step, 'description', '') or ''
    if description.strip():
        parts.append(
            f'步骤内容：{_truncate_text(description.strip(), MAX_CHAIN_RUBRIC_EVIDENCE_STEP_TEXT)}'
        )
    text = '；'.join(parts)
    prerequisites = list(getattr(step, 'prerequisite_step_ids', []) or [])
    if prerequisites:
        text += (
            '；前置依赖步骤为 '
            f'{_truncate_text(", ".join(prerequisites), MAX_CHAIN_RUBRIC_PREREQUISITE_TEXT)}'
        )
    return (
        f'{text}。须引用该步骤对应的图谱证据并给出可核对结论；'
        '遗漏该步骤、未引用适用证据或与证据矛盾时本维度判为未满足。'
    )


def _dependency_dimension_description(
    source_step: Any,
    target_step: Any,
    relation_type: str,
    required: bool,
) -> str:
    source_title = (getattr(source_step, 'title', '') or '').strip()
    target_title = (getattr(target_step, 'title', '') or '').strip()
    source_label = f'步骤 {source_step.order_index + 1}（step_id={source_step.step_id}'
    if source_title:
        source_label += f'「{_truncate_text(source_title, MAX_CHAIN_RUBRIC_STEP_TITLE_TEXT)}」'
    source_label += '）'
    target_label = f'步骤 {target_step.order_index + 1}（step_id={target_step.step_id}'
    if target_title:
        target_label += f'「{_truncate_text(target_title, MAX_CHAIN_RUBRIC_STEP_TITLE_TEXT)}」'
    target_label += '）'
    if required:
        return (
            f'回答必须体现必需链路依赖：{source_label} 须作为 {target_label} 的前置或关联依据'
            f'（relation_type={relation_type}，要求级别=必需）；'
            '若回答颠倒该依赖、遗漏前置步骤或未给出对应证据支持，本维度判为未满足。'
        )
    return (
        f'可选链路依赖：若回答采用或引用 {source_label} 与 {target_label} 的关联'
        f'（relation_type={relation_type}，要求级别=可选），须与给定证据一致并保持正确顺序；'
        '不要求必须提及该可选依赖，遗漏该可选依赖或未单独引用其证据不视为未满足；'
        '仅当回答主动引用该依赖却颠倒顺序、与证据矛盾或虚构支持时，本维度判为未满足。'
    )


ModelT = TypeVar('ModelT', bound=BusinessModel)


def _coerce_source_input(
    value: ModelT | Mapping[str, Any] | None, model: type[ModelT], field_name: str
) -> ModelT | None:
    if value is None:
        return None
    if isinstance(value, model):
        return value
    if isinstance(value, Mapping):
        try:
            return model.model_validate(value)
        except ValidationError as error:
            raise ChainRubricValidationError(f'{field_name} is invalid') from error
    raise ChainRubricValidationError(f'{field_name} must be a versioned source reference')


def _derive_chain_rubric(
    chain: DecisionChain,
    *,
    corpus_scope: Sequence[str] = (),
    config_version: str = DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION,
    task_goals: Sequence[str] = (),
    created_by: str | None = None,
    metadata: dict[str, Any] | None = None,
    scenario_snapshot: ScenarioSnapshotSource | Mapping[str, Any] | None = None,
    answer_template: GenerationTemplateSource | Mapping[str, Any] | None = None,
    think_template: GenerationTemplateSource | Mapping[str, Any] | None = None,
) -> ChainRubricCreate:
    if chain.status != DecisionChainStatus.ACCEPTED:
        raise ChainRubricValidationError('decision chain must be accepted before deriving a rubric')
    if not decision_chain_review_is_valid(chain):
        raise ChainRubricValidationError('decision chain review is invalid or stale')
    if not _decision_chain_eligible_for_rubric(chain):
        raise ChainRubricValidationError('decision chain is not eligible for rubric derivation')
    config = get_chain_rubric_config(config_version)

    if isinstance(corpus_scope, str | bytes):
        raise ChainRubricValidationError('corpus_scope must be a sequence of corpus identifiers')
    resolved_corpus_scope = sorted(corpus_scope)
    for item in resolved_corpus_scope:
        _require_scope_text(item, 'corpus_scope entry')
    if len(set(resolved_corpus_scope)) != len(resolved_corpus_scope):
        raise ChainRubricValidationError('corpus_scope entries must be unique')
    if len(resolved_corpus_scope) > MAX_CHAIN_RUBRIC_CORPUS_SCOPE:
        raise ChainRubricValidationError(
            'derived chain rubric corpus scope exceeds the rubric contract limit'
        )

    if isinstance(task_goals, str | bytes):
        raise ChainRubricValidationError('task_goals must be a sequence of goal descriptions')
    resolved_task_goals: list[str] = []
    for goal in task_goals:
        if not isinstance(goal, str) or not goal.strip():
            raise ChainRubricValidationError('task_goals entries must be nonblank strings')
        normalized_goal = goal.strip()
        if len(normalized_goal) > 2000:
            raise ChainRubricValidationError('task_goals entries must be at most 2000 characters')
        if normalized_goal in resolved_task_goals:
            raise ChainRubricValidationError('task_goals entries must be unique')
        resolved_task_goals.append(normalized_goal)

    resolved_scenario_source = _coerce_source_input(
        scenario_snapshot, ScenarioSnapshotSource, 'scenario_snapshot'
    )
    resolved_answer_template = _coerce_source_input(
        answer_template, GenerationTemplateSource, 'answer_template'
    )
    resolved_think_template = _coerce_source_input(
        think_template, GenerationTemplateSource, 'think_template'
    )
    source_inputs = ChainRubricSourceInputs(
        scenario_snapshot=resolved_scenario_source,
        answer_template=resolved_answer_template,
        think_template=resolved_think_template,
    )

    ordered_steps = sorted(chain.steps, key=lambda item: (item.order_index, item.step_id))
    if not ordered_steps:
        raise ChainRubricValidationError(
            'decision chain has no steps to map into rubric dimensions'
        )
    dependency_specs = _dependency_specs(chain)
    projected_dimension_count = (
        len(config.baseline_dimensions)
        + len(resolved_task_goals)
        + len(ordered_steps)
        + len(dependency_specs)
    )
    if projected_dimension_count > MAX_CHAIN_RUBRIC_DIMENSIONS:
        raise ChainRubricValidationError(
            'derived chain rubric exceeds the versioned rubric dimension limit'
        )
    all_evidence = _bounded_evidence(
        [*chain.evidence, *(ref for step in ordered_steps for ref in step.evidence)]
    )
    if not all_evidence:
        raise ChainRubricValidationError('decision chain has no evidence for rubric dimensions')

    step_by_id = {step.step_id: step for step in ordered_steps}
    all_step_ids = [step.step_id for step in ordered_steps]
    dimensions: list[DerivedRubricDimension] = []
    for spec in config.baseline_dimensions:
        dimensions.append(
            DerivedRubricDimension(
                name=spec.name,
                kind=spec.kind,
                description=spec.description,
                weight=config.baseline_weight,
                scale_min=config.scale_min,
                scale_max=config.scale_max,
                minimum_score=config.minimum_score,
                version_source=config.config_version,
                chain_step_ids=list(all_step_ids),
                evidence=list(all_evidence),
            )
        )
    for index, goal in enumerate(resolved_task_goals, start=1):
        dimensions.append(
            DerivedRubricDimension(
                name=f'task_goal:{index}',
                kind=ChainRubricDimensionKind.TASK_GOAL,
                description=(
                    f'回答须满足任务目标「{goal}」：须给出与目标一致的明确结论和依据；'
                    '若遗漏该目标、偏离目标或与其矛盾，本维度判为未满足。'
                ),
                weight=config.task_goal_weight,
                scale_min=config.scale_min,
                scale_max=config.scale_max,
                minimum_score=config.minimum_score,
                version_source=config.config_version,
                chain_step_ids=list(all_step_ids),
                task_goal=goal,
                evidence=list(all_evidence),
            )
        )
    for step in ordered_steps:
        step_evidence = list(step.evidence) or list(all_evidence)
        step_refs = _ordered_step_refs([step.step_id, *step.prerequisite_step_ids], chain)
        dimensions.append(
            DerivedRubricDimension(
                name=f'step:{step.step_id}',
                kind=ChainRubricDimensionKind.DECISION_STEP,
                description=_step_dimension_description(step),
                weight=config.step_weight,
                scale_min=config.scale_min,
                scale_max=config.scale_max,
                minimum_score=config.minimum_score,
                version_source=config.config_version,
                chain_step_ids=step_refs,
                step_id=step.step_id,
                order_index=step.order_index,
                prerequisite_step_ids=list(step.prerequisite_step_ids),
                evidence=step_evidence,
            )
        )
    for dependency_index, (
        source_id,
        target_id,
        relation_type,
        required,
    ) in enumerate(dependency_specs, start=1):
        source_step = step_by_id.get(source_id)
        target_step = step_by_id.get(target_id)
        if source_step is None or target_step is None:
            raise ChainRubricValidationError(
                f'decision chain dependency references unknown step: {source_id}->{target_id}'
            )
        dependency_evidence = _bounded_evidence(
            [*target_step.evidence, *source_step.evidence]
        ) or list(all_evidence)
        dimensions.append(
            DerivedRubricDimension(
                name=f'dependency:{dependency_index}',
                kind=ChainRubricDimensionKind.STEP_DEPENDENCY,
                description=_dependency_dimension_description(
                    source_step, target_step, relation_type, required
                ),
                weight=config.dependency_weight,
                scale_min=config.scale_min,
                scale_max=config.scale_max,
                minimum_score=config.minimum_score,
                version_source=config.config_version,
                chain_step_ids=_ordered_step_refs([source_id, target_id], chain),
                source_step_id=source_id,
                target_step_id=target_id,
                relation_type=relation_type,
                required=required,
                evidence=dependency_evidence,
            )
        )

    chain_fingerprint = decision_chain_evidence_fingerprint(chain)
    provenance = ChainRubricProvenance(
        decision_chain_id=chain.chain_id,
        decision_chain_version=chain.version,
        decision_chain_evidence_sha256=chain_fingerprint,
        extraction_profile_version=chain.extraction_profile_version,
        extraction_profile_hash=chain.extraction_profile_hash,
        config_version=config.config_version,
        generator_version=config.generator_version,
        policy_status=config.policy_status,
        policy_note=config.policy_note,
        evidence_sha256=chain_rubric_evidence_sha256(dimensions),
        task_goals=resolved_task_goals,
        source_inputs=source_inputs,
    )
    normalized_created_by = created_by.strip() if isinstance(created_by, str) else created_by
    return ChainRubricCreate(
        graph_scope=chain.graph_scope,
        corpus_scope=resolved_corpus_scope,
        decision_chain_id=chain.chain_id,
        decision_chain_version=chain.version,
        decision_chain_evidence_sha256=chain_fingerprint,
        scale_min=config.scale_min,
        scale_max=config.scale_max,
        minimum_score=config.minimum_score,
        dimensions=dimensions,
        provenance=provenance,
        status=ChainRubricStatus.NEEDS_REVIEW,
        created_by=normalized_created_by,
        metadata=dict(metadata or {}),
    )


def derive_chain_rubric(
    chain: DecisionChain,
    *,
    corpus_scope: Sequence[str] = (),
    config_version: str = DEFAULT_CHAIN_RUBRIC_CONFIG_VERSION,
    task_goals: Sequence[str] = (),
    created_by: str | None = None,
    metadata: dict[str, Any] | None = None,
    scenario_snapshot: ScenarioSnapshotSource | Mapping[str, Any] | None = None,
    answer_template: GenerationTemplateSource | Mapping[str, Any] | None = None,
    think_template: GenerationTemplateSource | Mapping[str, Any] | None = None,
) -> ChainRubricCreate:
    try:
        return _derive_chain_rubric(
            chain,
            corpus_scope=corpus_scope,
            config_version=config_version,
            task_goals=task_goals,
            created_by=created_by,
            metadata=metadata,
            scenario_snapshot=scenario_snapshot,
            answer_template=answer_template,
            think_template=think_template,
        )
    except ValidationError as error:
        raise ChainRubricValidationError(
            'derived chain rubric violates the versioned rubric contract limits'
        ) from error


def _generation_template_source_errors(
    source: GenerationTemplateSource, repository: BusinessRepository
) -> list[str]:
    errors: list[str] = []
    template = repository.get_generation_template(source.template_id, source.version)
    if template is None:
        return ['rubric source template version does not exist']
    if template.template_kind is not source.template_kind:
        errors.append('rubric source template kind does not match the stored template')
    if template.status is not TemplateStatus.PUBLISHED or not template.enabled:
        errors.append('rubric source template must reference a published and enabled template')
    if source.content_sha256 is not None and (
        hashlib.sha256(template.content.encode('utf-8')).hexdigest() != source.content_sha256
    ):
        errors.append('rubric source template content hash does not match the stored template')
    return errors


def _source_input_validation_errors(
    rubric: ChainRubricData, repository: BusinessRepository
) -> list[str]:
    errors: list[str] = []
    source_inputs = rubric.provenance.source_inputs
    scenario_source = source_inputs.scenario_snapshot
    if scenario_source is not None:
        snapshot = repository.get_snapshot(
            scenario_source.scenario_id, scenario_source.snapshot_version
        )
        if snapshot is None:
            errors.append('rubric source scenario snapshot does not exist')
        else:
            if snapshot.graph_scope is None or snapshot.graph_scope != scenario_source.graph_scope:
                errors.append('rubric source scenario snapshot graph scope is invalid')
            if (
                snapshot.template_id != scenario_source.template_id
                or snapshot.template_version != scenario_source.template_version
            ):
                errors.append('rubric source scenario snapshot template provenance is invalid')
    for template_source in (source_inputs.answer_template, source_inputs.think_template):
        if template_source is not None:
            errors.extend(_generation_template_source_errors(template_source, repository))
    return errors


def _has_direct_document_id(reference: Any) -> bool:
    document_id = getattr(reference, 'document_id', None)
    return (
        isinstance(document_id, str)
        and bool(document_id.strip())
        and document_id == document_id.strip()
    )


def chain_rubric_source_inputs_visible(
    rubric: ChainRubricData,
    repository: BusinessRepository,
    *,
    can_access_all_scopes: bool,
    allowed_graph_scopes: set[str] | None,
) -> bool:
    source_inputs = rubric.provenance.source_inputs
    scenario_source = source_inputs.scenario_snapshot
    if scenario_source is not None:
        if not can_access_all_scopes and scenario_source.graph_scope not in (
            allowed_graph_scopes or set()
        ):
            return False
        snapshot = repository.get_snapshot(
            scenario_source.scenario_id, scenario_source.snapshot_version
        )
        if (
            snapshot is None
            or snapshot.graph_scope is None
            or snapshot.graph_scope != scenario_source.graph_scope
            or snapshot.template_id != scenario_source.template_id
            or snapshot.template_version != scenario_source.template_version
        ):
            return False
    for template_source in (source_inputs.answer_template, source_inputs.think_template):
        if template_source is None:
            continue
        template = repository.get_generation_template(
            template_source.template_id, template_source.version
        )
        if template is None or template.template_kind is not template_source.template_kind:
            return False
        if template_source.content_sha256 is not None and (
            hashlib.sha256(template.content.encode('utf-8')).hexdigest()
            != template_source.content_sha256
        ):
            return False
        if not can_access_all_scopes and (
            template.status is not TemplateStatus.PUBLISHED or not template.enabled
        ):
            return False
    return True


def chain_rubric_validation_errors(
    rubric: ChainRubricData,
    chain: DecisionChain | None = None,
    *,
    repository: BusinessRepository | None = None,
    document_store: Any | None = None,
    allowed_corpus_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    payload = rubric.model_dump(mode='json')
    for field_name in ('rubric_id', 'version', 'created_at', 'updated_at'):
        payload.pop(field_name, None)
    try:
        ChainRubricData.model_validate(payload)
    except ValidationError as error:
        errors.extend(
            f'{"/".join(str(part) for part in item["loc"])}: {item["msg"]}'
            for item in error.errors()
        )

    if repository is not None:
        errors.extend(_source_input_validation_errors(rubric, repository))

    if chain is None:
        return errors

    if not _decision_chain_eligible_for_rubric(chain):
        errors.append('decision chain must be accepted, review-valid and eligible for derivation')
    chain_evidence_refs = [
        *chain.evidence,
        *(reference for step in chain.steps for reference in step.evidence),
    ]
    if not chain_evidence_refs or any(
        not _has_direct_document_id(reference) for reference in chain_evidence_refs
    ):
        errors.append('decision chain evidence must include direct document_id provenance')
    if (
        repository is not None
        and decision_chain_correction_dependency_document_ids(
            chain, repository=repository, graph_scope=chain.graph_scope
        )
        is None
    ):
        errors.append('decision chain correction dependencies are stale or inconsistent')
    if (
        repository is not None
        and document_store is not None
        and not decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=document_store,
            graph_scope=chain.graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
    ):
        errors.append('decision chain evidence is not visible or verifiable')
    if rubric.graph_scope != chain.graph_scope:
        errors.append('rubric graph_scope must match the decision chain graph_scope')
    if rubric.decision_chain_id != chain.chain_id:
        errors.append('rubric decision_chain_id must match the decision chain')
    if rubric.decision_chain_version != chain.version:
        errors.append('rubric decision_chain_version must match the decision chain version')
    expected_fingerprint = decision_chain_evidence_fingerprint(chain)
    if rubric.decision_chain_evidence_sha256 != expected_fingerprint:
        errors.append('rubric decision chain fingerprint must match the decision chain content')
    if (
        rubric.provenance.extraction_profile_version != chain.extraction_profile_version
        or rubric.provenance.extraction_profile_hash != chain.extraction_profile_hash
    ):
        errors.append('rubric provenance must retain the decision chain extraction profile')
    try:
        config = get_chain_rubric_config(rubric.provenance.config_version)
    except ValueError as error:
        errors.append(str(error))
        config = None
    if config is not None and rubric.provenance.generator_version != config.generator_version:
        errors.append('rubric generator_version must match its versioned config')

    chain_evidence = {
        _canonical_evidence(ref)
        for ref in [*chain.evidence, *(ref for step in chain.steps for ref in step.evidence)]
    }
    chain_steps = {step.step_id: step for step in chain.steps}
    for dimension in rubric.dimensions:
        foreign_evidence = [
            ref for ref in dimension.evidence if _canonical_evidence(ref) not in chain_evidence
        ]
        if foreign_evidence:
            errors.append(
                f'rubric dimension {dimension.name} evidence must come from the decision chain'
            )
        unknown_steps = [
            step_id for step_id in dimension.chain_step_ids if step_id not in chain_steps
        ]
        if unknown_steps:
            errors.append(
                f'rubric dimension {dimension.name} references unknown decision chain steps: '
                + ', '.join(sorted(set(unknown_steps)))
            )

    step_dimensions = {
        dimension.step_id: dimension
        for dimension in rubric.dimensions
        if dimension.kind == ChainRubricDimensionKind.DECISION_STEP and dimension.step_id
    }
    if set(step_dimensions) != set(chain_steps):
        errors.append('rubric must map every decision chain step and no unknown steps')
    for step_id, step in chain_steps.items():
        dimension = step_dimensions.get(step_id)
        if dimension is None:
            continue
        if dimension.order_index != step.order_index:
            errors.append(f'rubric step {step_id} order_index must match the decision chain')
        if set(dimension.prerequisite_step_ids) != set(step.prerequisite_step_ids):
            errors.append(
                f'rubric step {step_id} prerequisite mapping must match the decision chain'
            )
        expected_step_refs = {step_id, *step.prerequisite_step_ids}
        if set(dimension.chain_step_ids) != expected_step_refs:
            errors.append(
                f'rubric step {step_id} chain_step_ids must match the step and its prerequisites'
            )
        dimension_evidence = {_canonical_evidence(ref) for ref in dimension.evidence}
        step_evidence = {_canonical_evidence(ref) for ref in step.evidence}
        if step_evidence and step_evidence != dimension_evidence:
            errors.append(f'rubric step {step_id} must retain the decision chain step evidence')

    dependency_dimensions = {
        (
            dimension.source_step_id,
            dimension.target_step_id,
            dimension.relation_type,
        ): dimension
        for dimension in rubric.dimensions
        if dimension.kind == ChainRubricDimensionKind.STEP_DEPENDENCY
    }
    expected_dependencies = {
        (source_id, target_id, relation_type): required
        for source_id, target_id, relation_type, required in _dependency_specs(chain)
    }
    if set(dependency_dimensions) != set(expected_dependencies):
        errors.append('rubric must map every decision chain dependency and no unknown dependencies')
    for key, required in expected_dependencies.items():
        dimension = dependency_dimensions.get(key)
        if dimension is not None:
            if dimension.required != required:
                errors.append(
                    f'rubric dependency {key[0]}->{key[1]} requirement flag must match the '
                    'decision chain'
                )
            if set(dimension.chain_step_ids) != {key[0], key[1]}:
                errors.append(
                    f'rubric dependency {key[0]}->{key[1]} chain_step_ids must match its steps'
                )
    mapped_goals = [
        dimension.task_goal
        for dimension in rubric.dimensions
        if dimension.kind == ChainRubricDimensionKind.TASK_GOAL and dimension.task_goal
    ]
    if sorted(mapped_goals) != sorted(rubric.provenance.task_goals):
        errors.append('rubric task goal dimensions must match provenance task_goals')
    return errors


def validate_chain_rubric(
    rubric: ChainRubricData,
    chain: DecisionChain | None = None,
    *,
    repository: BusinessRepository | None = None,
    document_store: Any | None = None,
    allowed_corpus_ids: set[str] | None = None,
) -> None:
    errors = chain_rubric_validation_errors(
        rubric,
        chain,
        repository=repository,
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if errors:
        raise ChainRubricValidationError('; '.join(errors))


def chain_rubric_review_is_valid(
    rubric: ChainRubricData,
    *,
    chain: DecisionChain | None = None,
    current_decision_chain_evidence_sha256: str | None = None,
    repository: BusinessRepository | None = None,
    document_store: Any | None = None,
    allowed_corpus_ids: set[str] | None = None,
) -> bool:
    if rubric.status not in (ChainRubricStatus.ACCEPTED, ChainRubricStatus.REJECTED):
        return False
    if rubric.reviewer is None or not rubric.reviewer.strip():
        return False
    if rubric.reviewed_at is None:
        return False
    if rubric.reviewed_content_sha256 != chain_rubric_fingerprint(rubric):
        return False
    if (
        current_decision_chain_evidence_sha256 is not None
        and current_decision_chain_evidence_sha256 != rubric.decision_chain_evidence_sha256
    ):
        return False
    if chain is not None:
        if (
            chain.chain_id != rubric.decision_chain_id
            or chain.version != rubric.decision_chain_version
            or chain.graph_scope != rubric.graph_scope
        ):
            return False
        if decision_chain_evidence_fingerprint(chain) != rubric.decision_chain_evidence_sha256:
            return False
        if not _decision_chain_eligible_for_rubric(chain):
            return False
    return not chain_rubric_validation_errors(
        rubric,
        chain,
        repository=repository,
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
    )


def chain_rubric_eligible_for_scoring(
    rubric: ChainRubricData,
    *,
    chain: DecisionChain | None = None,
    repository: BusinessRepository | None = None,
    document_store: Any | None = None,
    allowed_corpus_ids: set[str] | None = None,
) -> bool:
    if rubric.status != ChainRubricStatus.ACCEPTED:
        return False
    return chain_rubric_review_is_valid(
        rubric,
        chain=chain,
        repository=repository,
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
    )


def _parse_rubric(row: sqlite3.Row) -> ChainRubric:
    payload = json.loads(row['payload'])
    payload.setdefault('rubric_id', row['rubric_id'])
    payload.setdefault('version', row['version'])
    payload.setdefault('graph_scope', row['graph_scope'])
    payload.setdefault('status', row['status'])
    payload.setdefault('created_at', row['created_at'])
    payload.setdefault('updated_at', row['updated_at'])
    return ChainRubric.model_validate(payload)


def _normalize_chain_rubric_create_request(
    request: ChainRubricCreate, *, allow_review_state: bool
) -> ChainRubricCreate:
    if request.status in (ChainRubricStatus.ACCEPTED, ChainRubricStatus.REJECTED):
        if not allow_review_state:
            raise ChainRubricConflictError('chain rubric review state cannot be created directly')
        return request
    if (
        request.reviewer is not None
        or request.reviewed_at is not None
        or request.reviewed_content_sha256 is not None
    ):
        return request.model_copy(
            update={
                'reviewer': None,
                'reviewed_at': None,
                'reviewed_content_sha256': None,
            }
        )
    return request


def _validate_rubric_persistence_chain(
    repository: BusinessRepository,
    rubric: ChainRubricData,
    visibility: ChainRubricVisibilityContext | None,
) -> DecisionChain:
    chain = get_decision_chain(
        repository,
        rubric.decision_chain_id,
        rubric.decision_chain_version,
        graph_scope=rubric.graph_scope,
    )
    if chain is None:
        raise ChainRubricValidationError('pinned decision chain version was not found')
    errors = chain_rubric_validation_errors(rubric, chain, repository=repository)
    if errors:
        raise ChainRubricValidationError('; '.join(errors))
    if visibility is not None:
        if visibility.allowed_corpus_ids is not None and not set(rubric.corpus_scope).issubset(
            visibility.allowed_corpus_ids
        ):
            raise ChainRubricConflictError('rubric corpus scope changed before rubric persistence')
        if not decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=visibility.document_store,
            graph_scope=rubric.graph_scope,
            allowed_corpus_ids=visibility.allowed_corpus_ids,
        ):
            raise ChainRubricConflictError(
                'decision chain visibility changed before rubric persistence'
            )
        if not chain_rubric_source_inputs_visible(
            rubric,
            repository,
            can_access_all_scopes=visibility.can_access_all_scopes,
            allowed_graph_scopes=visibility.allowed_graph_scopes,
        ):
            raise ChainRubricConflictError(
                'rubric source input visibility changed before rubric persistence'
            )
    return chain


def create_chain_rubric(
    repository: BusinessRepository,
    request: ChainRubricCreate,
    *,
    actor: str = 'system',
    allow_review_state: bool = False,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    request = _normalize_chain_rubric_create_request(request, allow_review_state=allow_review_state)
    rubric_id = request.rubric_id or uuid4()
    now = utc_now()
    rubric = ChainRubric(
        **request.model_dump(exclude={'rubric_id'}),
        rubric_id=rubric_id,
        version=1,
        created_at=now,
        updated_at=now,
    )
    return _insert_chain_rubric(repository, rubric, actor=actor, visibility=visibility)


def _is_chain_rubric_version_conflict(error: sqlite3.IntegrityError) -> bool:
    error_name = getattr(error, 'sqlite_errorname', '')
    if error_name not in {'SQLITE_CONSTRAINT_PRIMARYKEY', 'SQLITE_CONSTRAINT_UNIQUE'}:
        return False
    message = str(error).lower()
    return (
        'decision_chain_rubrics.rubric_id' in message
        and 'decision_chain_rubrics.version' in message
    )


def _insert_chain_rubric(
    repository: BusinessRepository,
    rubric: ChainRubric,
    *,
    actor: str,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            _validate_rubric_persistence_chain(repository, rubric, visibility)
            try:
                repository._connection.execute(
                    'INSERT INTO decision_chain_rubrics '
                    '(rubric_id, version, graph_scope, decision_chain_id, '
                    'decision_chain_version, corpus_scope, status, payload, created_at, '
                    'updated_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (
                        str(rubric.rubric_id),
                        rubric.version,
                        rubric.graph_scope,
                        str(rubric.decision_chain_id),
                        rubric.decision_chain_version,
                        json.dumps(rubric.corpus_scope, ensure_ascii=False, separators=(',', ':')),
                        rubric.status.value,
                        rubric.model_dump_json(),
                        rubric.created_at.isoformat(),
                        rubric.updated_at.isoformat(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                if not _is_chain_rubric_version_conflict(exc):
                    raise
                raise ChainRubricVersionConflictError(
                    'chain rubric version already exists'
                ) from exc
            repository.record_audit(
                actor=actor,
                action='decision_chain_rubric_version_created',
                object_ref=f'chain-rubric:{rubric.rubric_id}:v{rubric.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': rubric.graph_scope,
                    'decision_chain_id': str(rubric.decision_chain_id),
                    'decision_chain_version': rubric.decision_chain_version,
                    'corpus_scope': list(rubric.corpus_scope),
                    'status': rubric.status.value,
                    'dimension_count': len(rubric.dimensions),
                    'config_version': rubric.provenance.config_version,
                    'policy_status': rubric.provenance.policy_status.value,
                    'scenario_snapshot_used': (
                        rubric.provenance.source_inputs.scenario_snapshot is not None
                    ),
                    'answer_template_used': (
                        rubric.provenance.source_inputs.answer_template is not None
                    ),
                    'think_template_used': (
                        rubric.provenance.source_inputs.think_template is not None
                    ),
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    stored = get_chain_rubric(repository, rubric.rubric_id, rubric.version, allow_cross_scope=True)
    if stored is None:
        raise RuntimeError('chain rubric version was not persisted')
    return stored


def create_chain_rubric_version(
    repository: BusinessRepository,
    rubric_id: UUID | str,
    request: ChainRubricCreate,
    *,
    expected_version: int | None = None,
    actor: str = 'system',
    allow_review_state: bool = False,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    normalized_id = rubric_id if isinstance(rubric_id, UUID) else UUID(str(rubric_id))
    if request.rubric_id is not None and request.rubric_id != normalized_id:
        raise ChainRubricConflictError(
            'rubric_id cannot be changed when creating a chain rubric version'
        )
    request = _normalize_chain_rubric_create_request(request, allow_review_state=allow_review_state)
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            current = _latest_chain_rubric_locked(repository, normalized_id)
            if current is None:
                raise ChainRubricNotFoundError('chain rubric not found')
            if current.graph_scope != request.graph_scope:
                raise ChainRubricConflictError(
                    'chain rubric graph scope cannot change across versions'
                )
            if current.decision_chain_id != request.decision_chain_id:
                raise ChainRubricConflictError(
                    'chain rubric decision chain cannot change across versions'
                )
            if expected_version is not None and current.version != expected_version:
                raise ChainRubricVersionConflictError(
                    f'chain rubric changed from version {expected_version} '
                    f'to version {current.version}'
                )
            if allow_review_state and chain_rubric_fingerprint(request) != (
                chain_rubric_fingerprint(current)
            ):
                raise ChainRubricVersionConflictError(
                    'chain rubric review content must match the persisted version'
                )
            now = utc_now()
            rubric = ChainRubric(
                **request.model_dump(exclude={'rubric_id'}),
                rubric_id=normalized_id,
                version=current.version + 1,
                created_at=now,
                updated_at=now,
            )
            _validate_rubric_persistence_chain(repository, rubric, visibility)
            repository._connection.execute(
                'INSERT INTO decision_chain_rubrics '
                '(rubric_id, version, graph_scope, decision_chain_id, decision_chain_version, '
                'corpus_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    str(rubric.rubric_id),
                    rubric.version,
                    rubric.graph_scope,
                    str(rubric.decision_chain_id),
                    rubric.decision_chain_version,
                    json.dumps(rubric.corpus_scope, ensure_ascii=False, separators=(',', ':')),
                    rubric.status.value,
                    rubric.model_dump_json(),
                    rubric.created_at.isoformat(),
                    rubric.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_rubric_version_created',
                object_ref=f'chain-rubric:{rubric.rubric_id}:v{rubric.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': rubric.graph_scope,
                    'decision_chain_id': str(rubric.decision_chain_id),
                    'decision_chain_version': rubric.decision_chain_version,
                    'corpus_scope': list(rubric.corpus_scope),
                    'status': rubric.status.value,
                    'dimension_count': len(rubric.dimensions),
                    'config_version': rubric.provenance.config_version,
                    'policy_status': rubric.provenance.policy_status.value,
                    'scenario_snapshot_used': (
                        rubric.provenance.source_inputs.scenario_snapshot is not None
                    ),
                    'answer_template_used': (
                        rubric.provenance.source_inputs.answer_template is not None
                    ),
                    'think_template_used': (
                        rubric.provenance.source_inputs.think_template is not None
                    ),
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    stored = get_chain_rubric(repository, normalized_id, rubric.version, allow_cross_scope=True)
    if stored is None:
        raise RuntimeError('chain rubric version was not persisted')
    return stored


def _resolve_read_scope(
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
) -> str | None:
    if graph_scope is None and not allow_cross_scope:
        raise ChainRubricValidationError('graph_scope is required for chain rubric reads')
    if graph_scope is not None:
        graph_scope = _require_scope_text(graph_scope, 'graph_scope')
    return graph_scope


def _rubric_corpus_visible(rubric: ChainRubric, allowed_corpus_ids: set[str] | None) -> bool:
    if allowed_corpus_ids is None:
        return True
    return set(rubric.corpus_scope).issubset(allowed_corpus_ids)


def get_chain_rubric(
    repository: BusinessRepository,
    rubric_id: UUID | str,
    version: int | None = None,
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> ChainRubric | None:
    resolved_scope = _resolve_read_scope(
        graph_scope=graph_scope, allow_cross_scope=allow_cross_scope
    )
    normalized_id = rubric_id if isinstance(rubric_id, UUID) else UUID(str(rubric_id))
    with repository._lock:
        if resolved_scope is None:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? '
                    'ORDER BY version DESC LIMIT 1',
                    (str(normalized_id),),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? AND version = ?',
                    (str(normalized_id), version),
                ).fetchone()
        else:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? '
                    'AND graph_scope = ? ORDER BY version DESC LIMIT 1',
                    (str(normalized_id), resolved_scope),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? '
                    'AND version = ? AND graph_scope = ?',
                    (str(normalized_id), version, resolved_scope),
                ).fetchone()
    if row is None:
        return None
    rubric = _parse_rubric(row)
    if resolved_scope is not None and rubric.graph_scope != resolved_scope:
        return None
    if not _rubric_corpus_visible(rubric, allowed_corpus_ids):
        return None
    return rubric


def get_chain_rubric_across_scopes(
    repository: BusinessRepository, rubric_id: UUID | str, version: int | None = None
) -> ChainRubric | None:
    return get_chain_rubric(repository, rubric_id, version, allow_cross_scope=True)


def get_chain_rubric_versions(
    repository: BusinessRepository,
    rubric_id: UUID | str,
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> list[ChainRubric]:
    resolved_scope = _resolve_read_scope(
        graph_scope=graph_scope, allow_cross_scope=allow_cross_scope
    )
    normalized_id = rubric_id if isinstance(rubric_id, UUID) else UUID(str(rubric_id))
    with repository._lock:
        if resolved_scope is None:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? ORDER BY version',
                (str(normalized_id),),
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? AND graph_scope = ? '
                'ORDER BY version',
                (str(normalized_id), resolved_scope),
            ).fetchall()
    rubrics = [_parse_rubric(row) for row in rows]
    if resolved_scope is not None:
        rubrics = [rubric for rubric in rubrics if rubric.graph_scope == resolved_scope]
    return [rubric for rubric in rubrics if _rubric_corpus_visible(rubric, allowed_corpus_ids)]


def list_chain_rubrics(
    repository: BusinessRepository,
    *,
    decision_chain_id: UUID | str | None = None,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> list[ChainRubric]:
    resolved_scope = _resolve_read_scope(
        graph_scope=graph_scope, allow_cross_scope=allow_cross_scope
    )
    normalized_chain_id = (
        None
        if decision_chain_id is None
        else (
            decision_chain_id
            if isinstance(decision_chain_id, UUID)
            else UUID(str(decision_chain_id))
        )
    )
    clauses: list[str] = []
    params: list[Any] = []
    if resolved_scope is not None:
        clauses.append('graph_scope = ?')
        params.append(resolved_scope)
    if normalized_chain_id is not None:
        clauses.append('decision_chain_id = ?')
        params.append(str(normalized_chain_id))
    where = f'WHERE {" AND ".join(clauses)} ' if clauses else ''
    with repository._lock:
        rows = repository._connection.execute(
            f'SELECT * FROM decision_chain_rubrics {where}ORDER BY rubric_id, version',
            tuple(params),
        ).fetchall()
    rubrics = [_parse_rubric(row) for row in rows]
    if resolved_scope is not None:
        rubrics = [rubric for rubric in rubrics if rubric.graph_scope == resolved_scope]
    if normalized_chain_id is not None:
        rubrics = [rubric for rubric in rubrics if rubric.decision_chain_id == normalized_chain_id]
    return [rubric for rubric in rubrics if _rubric_corpus_visible(rubric, allowed_corpus_ids)]


def list_decision_chain_rubrics(
    repository: BusinessRepository,
    decision_chain_id: UUID | str,
    *,
    graph_scope: str | None = None,
    allow_cross_scope: bool = False,
    allowed_corpus_ids: set[str] | None = None,
) -> list[ChainRubric]:
    return list_chain_rubrics(
        repository,
        decision_chain_id=decision_chain_id,
        graph_scope=graph_scope,
        allow_cross_scope=allow_cross_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )


def _latest_chain_rubric_locked(
    repository: BusinessRepository, rubric_id: UUID
) -> ChainRubric | None:
    row = repository._connection.execute(
        'SELECT * FROM decision_chain_rubrics WHERE rubric_id = ? ORDER BY version DESC LIMIT 1',
        (str(rubric_id),),
    ).fetchone()
    if row is None:
        return None
    return _parse_rubric(row)


def _chain_rubric_review_request(
    rubric: ChainRubric,
    *,
    status: ChainRubricStatus,
    reviewer: str | None,
    note: str,
    reviewed_at: datetime,
) -> ChainRubricCreate:
    if reviewer is None or not str(reviewer).strip():
        raise ChainRubricValidationError('reviewer must be nonblank')
    normalized_note = str(note or '').strip()
    if status == ChainRubricStatus.REJECTED and not normalized_note:
        raise ChainRubricValidationError('a review note is required for rejected chain rubrics')
    fingerprint = chain_rubric_fingerprint(rubric)
    return ChainRubricCreate(
        **rubric.model_dump(
            exclude={
                'rubric_id',
                'version',
                'created_at',
                'updated_at',
                'status',
                'reviewer',
                'reviewed_at',
                'reviewed_content_sha256',
                'review_note',
            }
        ),
        rubric_id=rubric.rubric_id,
        status=status,
        reviewer=str(reviewer).strip(),
        reviewed_at=reviewed_at,
        reviewed_content_sha256=fingerprint,
        review_note=normalized_note,
    )


def _validate_rubric_against_pinned_chain(
    repository: BusinessRepository,
    rubric: ChainRubricData,
    visibility: ChainRubricVisibilityContext | None,
) -> DecisionChain:
    chain = get_decision_chain(
        repository,
        rubric.decision_chain_id,
        rubric.decision_chain_version,
        graph_scope=rubric.graph_scope,
    )
    if chain is None:
        raise ChainRubricValidationError('pinned decision chain version was not found')
    validate_chain_rubric(
        rubric,
        chain,
        repository=repository,
        document_store=visibility.document_store if visibility is not None else None,
        allowed_corpus_ids=visibility.allowed_corpus_ids if visibility is not None else None,
    )
    if visibility is not None:
        if visibility.allowed_corpus_ids is not None and not set(rubric.corpus_scope).issubset(
            visibility.allowed_corpus_ids
        ):
            raise ChainRubricConflictError('rubric corpus scope changed before rubric persistence')
        if not decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=visibility.document_store,
            graph_scope=rubric.graph_scope,
            allowed_corpus_ids=visibility.allowed_corpus_ids,
        ):
            raise ChainRubricConflictError('decision chain visibility changed before rubric review')
        if not chain_rubric_source_inputs_visible(
            rubric,
            repository,
            can_access_all_scopes=visibility.can_access_all_scopes,
            allowed_graph_scopes=visibility.allowed_graph_scopes,
        ):
            raise ChainRubricConflictError(
                'rubric source input visibility changed before rubric review'
            )
    return chain


def review_chain_rubric(
    repository: BusinessRepository,
    rubric: ChainRubric,
    *,
    status: ChainRubricStatus | str,
    reviewer: str,
    note: str = '',
    actor: str = 'system',
    expected_version: int | None = None,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    if isinstance(status, str):
        status = ChainRubricStatus(status)
    if status not in (ChainRubricStatus.ACCEPTED, ChainRubricStatus.REJECTED):
        raise ChainRubricValidationError('chain rubric review status must be accepted or rejected')
    _validate_rubric_against_pinned_chain(repository, rubric, visibility)
    request = _chain_rubric_review_request(
        rubric,
        status=status,
        reviewer=reviewer,
        note=note,
        reviewed_at=utc_now(),
    )
    expected = rubric.version if expected_version is None else expected_version
    return create_chain_rubric_version(
        repository,
        rubric.rubric_id,
        request,
        expected_version=expected,
        actor=actor,
        allow_review_state=True,
        visibility=visibility,
    )


def accept_chain_rubric(
    repository: BusinessRepository,
    rubric: ChainRubric,
    *,
    reviewer: str,
    note: str = '',
    actor: str = 'system',
    expected_version: int | None = None,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    return review_chain_rubric(
        repository,
        rubric,
        status=ChainRubricStatus.ACCEPTED,
        reviewer=reviewer,
        note=note,
        actor=actor,
        expected_version=expected_version,
        visibility=visibility,
    )


def reject_chain_rubric(
    repository: BusinessRepository,
    rubric: ChainRubric,
    *,
    reviewer: str,
    note: str = '',
    actor: str = 'system',
    expected_version: int | None = None,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    return review_chain_rubric(
        repository,
        rubric,
        status=ChainRubricStatus.REJECTED,
        reviewer=reviewer,
        note=note,
        actor=actor,
        expected_version=expected_version,
        visibility=visibility,
    )


def invalidate_chain_rubric_review(
    repository: BusinessRepository,
    rubric: ChainRubric,
    *,
    reason: str,
    actor: str = 'system',
    expected_version: int | None = None,
    visibility: ChainRubricVisibilityContext | None = None,
) -> ChainRubric:
    if not isinstance(reason, str) or not reason.strip():
        raise ChainRubricValidationError('invalidation reason must be nonblank')
    current = get_chain_rubric(repository, rubric.rubric_id, rubric.version, allow_cross_scope=True)
    if current is None:
        raise ChainRubricNotFoundError('chain rubric not found')
    if chain_rubric_fingerprint(current) != chain_rubric_fingerprint(rubric):
        raise ChainRubricVersionConflictError(
            'chain rubric content does not match the persisted version'
        )
    _validate_rubric_against_pinned_chain(repository, rubric, visibility)
    request = ChainRubricCreate(
        **rubric.model_dump(
            exclude={
                'rubric_id',
                'version',
                'created_at',
                'updated_at',
                'status',
                'reviewer',
                'reviewed_at',
                'reviewed_content_sha256',
                'review_note',
            }
        ),
        rubric_id=rubric.rubric_id,
        status=ChainRubricStatus.NEEDS_REVIEW,
        reviewer=None,
        reviewed_at=None,
        reviewed_content_sha256=None,
        review_note=reason.strip(),
    )
    expected = rubric.version if expected_version is None else expected_version
    return create_chain_rubric_version(
        repository,
        rubric.rubric_id,
        request,
        expected_version=expected,
        actor=actor,
        visibility=visibility,
    )


# Compatibility aliases for workflow naming.
invalidate_chain_rubric = invalidate_chain_rubric_review
accept_rubric_review = accept_chain_rubric
reject_rubric_review = reject_chain_rubric
chain_rubric_versions = get_chain_rubric_versions
