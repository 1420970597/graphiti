"""Versioned, immutable application data-model contracts (TODO 1.2).

The existing document, scenario, sample, and export contracts already cover
most persisted entities. This module defines the canonical contracts that were
missing as first-class versioned models (Corpus, DatasetJob, Question,
Completion, and PreferencePair) and re-exports the immutable models that
already own document, evidence, rubric, and reward shapes.

Every model here uses ``extra='forbid'`` and ``frozen=True``. Models that
describe a persisted payload carry an explicit ``schema_version`` default so
legacy payloads without the field remain readable while new values serialize a
stable contract version. Projections from existing stored payloads are
provided as classmethods so existing tables remain the single source of truth.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from business_core.datasets import (
    CandidateCompletion,
    DatasetStatus,
    RewardScore,
    Rubric,
)
from business_core.documents import (
    CorpusScope,
    DocumentChunk,
    DocumentManifest,
    EvidenceRef,
)

CORPUS_SCHEMA_VERSION = 'corpus.v1'
DATASET_JOB_SCHEMA_VERSION = 'dataset-job.v1'
QUESTION_SCHEMA_VERSION = 'question.v1'
COMPLETION_SCHEMA_VERSION = 'completion.v1'
PREFERENCE_PAIR_SCHEMA_VERSION = 'preference-pair.v1'

Reward = RewardScore


def _require_nonblank(value: str, *, field: str) -> str:
    if not value.strip():
        raise ValueError(f'{field} must not be blank')
    return value


def _require_unique_nonblank(values: Sequence[str], *, field: str) -> None:
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{field} items must not be blank')
    if len(set(values)) != len(values):
        raise ValueError(f'{field} must not contain duplicates')


class CanonicalModel(BaseModel):
    """Base contract for immutable, explicitly-versioned canonical models."""

    model_config = ConfigDict(extra='forbid', frozen=True)


class Corpus(CanonicalModel):
    """A versioned graph scope with domain and access-policy metadata."""

    schema_version: Literal['corpus.v1'] = CORPUS_SCHEMA_VERSION
    corpus_id: str = Field(min_length=1, max_length=200)
    group_id: str = Field(min_length=1, max_length=200)
    display_name: str = Field(min_length=1, max_length=300)
    domain: str = Field(default='', max_length=200)
    version: int = Field(ge=1)
    access_policy: dict[str, Any] = Field(default_factory=dict)
    source: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None

    @field_validator('corpus_id', 'group_id', 'display_name')
    @classmethod
    def validate_required_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'corpus {info.field_name}')

    def scope(self) -> CorpusScope:
        return CorpusScope(
            corpus_id=self.corpus_id,
            group_id=self.group_id,
            display_name=self.display_name,
        )


class DatasetJob(CanonicalModel):
    """Immutable versioned view of a dataset task/job configuration.

    ``from_task``/``from_payload`` project an existing ``DatasetTask`` DTO or
    persisted legacy task mapping (which never had a job schema version) into
    this contract while keeping all optional generation settings defaulted.
    """

    schema_version: Literal['dataset-job.v1'] = DATASET_JOB_SCHEMA_VERSION
    task_id: UUID
    task_type: str = Field(min_length=1, max_length=100)
    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    status: str = Field(min_length=1, max_length=100)
    progress: int = Field(default=0, ge=0, le=100)
    error: str | None = None
    idempotency_key: str | None = Field(default=None, max_length=200)
    idempotency_actor: str | None = Field(default=None, max_length=200)
    corpus_ids: tuple[str, ...] = ()
    coverage_goals: tuple[str, ...] = ()
    coverage_iteration: dict[str, Any] | None = None
    question_count: int = Field(default=1, ge=1, le=50)
    include_think: bool = True
    output_mode: Literal['single_turn', 'multi_turn'] = 'single_turn'
    model_id: str | None = Field(default=None, max_length=500)
    think_template_version: str | None = Field(default=None, max_length=300)
    answer_template_version: str | None = Field(default=None, max_length=300)
    created_at: datetime
    updated_at: datetime

    @field_validator('task_type', 'graph_scope', 'status')
    @classmethod
    def validate_required_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'dataset job {info.field_name}')

    @field_validator('corpus_ids', 'coverage_goals')
    @classmethod
    def validate_unique_text_lists(cls, value: tuple[str, ...], info: Any) -> tuple[str, ...]:
        _require_unique_nonblank(value, field=f'dataset job {info.field_name}')
        return value

    @model_validator(mode='after')
    def validate_status_progress(self) -> DatasetJob:
        if self.status == 'completed' and self.progress != 100:
            raise ValueError('completed dataset jobs require progress 100')
        return self

    @classmethod
    def from_task(cls, task: Any) -> DatasetJob:
        if hasattr(task, 'model_dump'):
            payload = task.model_dump(mode='python')
        elif isinstance(task, Mapping):
            payload = dict(task)
        else:
            payload = {
                field: getattr(task, field) for field in cls.model_fields if hasattr(task, field)
            }
        return cls.model_validate(payload)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DatasetJob:
        return cls.model_validate(dict(payload))


class Question(CanonicalModel):
    """Immutable versioned question contract bound to a scenario and evidence."""

    schema_version: Literal['question.v1'] = QUESTION_SCHEMA_VERSION
    question_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1)
    output_mode: Literal['single_turn', 'multi_turn'] = 'single_turn'
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario_snapshot_version: int | None = Field(default=None, ge=1)
    scenario_chain_pair_id: str | None = Field(default=None, max_length=300)
    decision_chain_id: str | None = Field(default=None, max_length=200)
    decision_chain_version: int | None = Field(default=None, ge=1)
    evidence: tuple[EvidenceRef, ...] = ()
    coverage_units: tuple[str, ...] = ()
    status: DatasetStatus = DatasetStatus.DRAFT
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        'question_id',
        'task_id',
        'question',
        'scenario_id',
        'scenario_version',
    )
    @classmethod
    def validate_required_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'question {info.field_name}')

    @field_validator(
        'scenario_chain_pair_id',
        'decision_chain_id',
    )
    @classmethod
    def validate_optional_text(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, field=f'question {info.field_name}')
        return value

    @field_validator('coverage_units')
    @classmethod
    def validate_coverage_units(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        _require_unique_nonblank(value, field='question coverage_units')
        return value

    @model_validator(mode='after')
    def validate_decision_chain_pair(self) -> Question:
        if (self.decision_chain_id is None) != (self.decision_chain_version is None):
            raise ValueError('question decision_chain_id and decision_chain_version must be paired')
        return self

    @classmethod
    def from_sample_payload(cls, payload: Mapping[str, Any]) -> Question:
        sample = dict(payload)
        metadata = sample.get('metadata')
        if not isinstance(metadata, Mapping):
            metadata = {}
        output_mode = sample.get('output_mode', 'single_turn')
        if hasattr(output_mode, 'value'):
            output_mode = output_mode.value
        status = sample.get('status', DatasetStatus.DRAFT)
        scenario_snapshot_version = metadata.get('scenario_snapshot_version')
        if scenario_snapshot_version is None:
            scenario_version = sample.get('scenario_version')
            if isinstance(scenario_version, str) and scenario_version.isdigit():
                scenario_snapshot_version = int(scenario_version)
        return cls.model_validate(
            {
                'question_id': sample['sample_id'],
                'task_id': sample['task_id'],
                'question': sample['question'],
                'output_mode': output_mode,
                'scenario_id': sample['scenario_id'],
                'scenario_version': str(sample['scenario_version']),
                'scenario_snapshot_version': scenario_snapshot_version,
                'scenario_chain_pair_id': metadata.get('scenario_chain_pair_id'),
                'decision_chain_id': metadata.get('decision_chain_id'),
                'decision_chain_version': metadata.get('decision_chain_version'),
                'evidence': tuple(sample.get('evidence') or ()),
                'coverage_units': tuple(sample.get('coverage_units') or ()),
                'status': status,
                'metadata': dict(metadata),
            }
        )


class Completion(CanonicalModel):
    """Immutable single-turn or multi-turn completion candidate contract."""

    schema_version: Literal['completion.v1'] = COMPLETION_SCHEMA_VERSION
    completion_id: str = Field(min_length=1, max_length=200)
    sample_id: str | None = Field(default=None, max_length=200)
    question_id: str | None = Field(default=None, max_length=200)
    answer: str = ''
    think: str | None = None
    conversation: dict[str, Any] | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)
    rubric_version: str | None = Field(default=None, max_length=100)
    reward_status: str | None = Field(default=None, max_length=100)
    status: DatasetStatus = DatasetStatus.DRAFT
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator('completion_id')
    @classmethod
    def validate_completion_id(cls, value: str) -> str:
        return _require_nonblank(value, field='completion completion_id')

    @field_validator('sample_id', 'question_id', 'rubric_version', 'reward_status')
    @classmethod
    def validate_optional_text(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, field=f'completion {info.field_name}')
        return value

    @model_validator(mode='after')
    def validate_content(self) -> Completion:
        if not self.answer and self.conversation is None:
            raise ValueError('completion requires a nonblank answer or conversation')
        if self.answer and not self.answer.strip():
            raise ValueError('completion answer must not be blank when provided')
        if self.think is not None and not self.think.strip():
            raise ValueError('completion think must not be blank when provided')
        return self

    @classmethod
    def from_sample_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        completion_id: str | None = None,
    ) -> Completion:
        sample = dict(payload)
        status = sample.get('status', DatasetStatus.DRAFT)
        provenance = sample.get('provenance') or {}
        conversation = sample.get('conversation')
        return cls.model_validate(
            {
                'completion_id': completion_id or sample['sample_id'],
                'sample_id': sample['sample_id'],
                'answer': sample.get('answer', ''),
                'think': sample.get('think'),
                'conversation': dict(conversation)
                if isinstance(conversation, Mapping)
                else conversation,
                'evidence': tuple(sample.get('evidence') or ()),
                'provenance': dict(provenance) if isinstance(provenance, Mapping) else {},
                'rubric_version': (
                    sample['rubric'].get('version')
                    if isinstance(sample.get('rubric'), Mapping)
                    else None
                ),
                'status': status,
                'metadata': dict(sample.get('metadata') or {}),
            }
        )

    @classmethod
    def from_candidate(
        cls,
        candidate: CandidateCompletion,
        *,
        sample_id: str | None = None,
        question_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        status: DatasetStatus = DatasetStatus.DRAFT,
    ) -> Completion:
        return cls(
            completion_id=candidate.completion_id,
            sample_id=sample_id,
            question_id=question_id,
            answer=candidate.answer,
            think=candidate.think,
            provenance=dict(provenance or {}),
            reward_status=candidate.reward_status,
            status=status,
        )


class PreferenceSource(StrEnum):
    HUMAN_REVIEW = 'human_review'
    TEACHER_SCORED_CANDIDATES_HUMAN_SELECTED = 'teacher_scored_candidates_human_selected'
    TEACHER_MODEL_COMPARISON = 'teacher_model_comparison'


class PreferencePair(CanonicalModel):
    """Immutable DPO preference pair over one prompt and scenario version."""

    schema_version: Literal['preference-pair.v1'] = PREFERENCE_PAIR_SCHEMA_VERSION
    preference_pair_id: str = Field(min_length=1, max_length=200)
    sample_id: str | None = Field(default=None, max_length=200)
    question_id: str | None = Field(default=None, max_length=200)
    prompt: str = Field(min_length=1)
    prompt_id: str | None = Field(default=None, max_length=200)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    chosen_completion_id: str = Field(min_length=1, max_length=200)
    rejected_completion_id: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    preference_source: PreferenceSource
    reason: str = Field(min_length=1, max_length=2_000)
    reviewer: str | None = Field(default=None, max_length=200)
    teacher_model_version: str | None = Field(default=None, max_length=500)
    review_status: DatasetStatus = DatasetStatus.DRAFT
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        'preference_pair_id',
        'prompt',
        'chosen',
        'rejected',
        'chosen_completion_id',
        'rejected_completion_id',
        'scenario_id',
        'scenario_version',
        'reason',
    )
    @classmethod
    def validate_required_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'preference pair {info.field_name}')

    @field_validator('sample_id', 'question_id', 'prompt_id', 'reviewer', 'teacher_model_version')
    @classmethod
    def validate_optional_text(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, field=f'preference pair {info.field_name}')
        return value

    @model_validator(mode='after')
    def validate_preference_identity(self) -> PreferencePair:
        if self.chosen == self.rejected:
            raise ValueError('preference pair chosen and rejected must differ')
        if self.chosen_completion_id == self.rejected_completion_id:
            raise ValueError('preference pair completion identifiers must differ')
        if (
            self.preference_source
            in {
                PreferenceSource.HUMAN_REVIEW,
                PreferenceSource.TEACHER_SCORED_CANDIDATES_HUMAN_SELECTED,
            }
            and self.reviewer is None
        ):
            raise ValueError('human-reviewed preference pairs require a reviewer')
        if (
            self.preference_source is PreferenceSource.TEACHER_MODEL_COMPARISON
            and self.teacher_model_version is None
        ):
            raise ValueError(
                'teacher_model_comparison preference pairs require teacher_model_version'
            )
        return self


__all__ = [
    'COMPLETION_SCHEMA_VERSION',
    'CORPUS_SCHEMA_VERSION',
    'DATASET_JOB_SCHEMA_VERSION',
    'PREFERENCE_PAIR_SCHEMA_VERSION',
    'QUESTION_SCHEMA_VERSION',
    'CandidateCompletion',
    'CanonicalModel',
    'Completion',
    'Corpus',
    'CorpusScope',
    'DatasetJob',
    'DatasetStatus',
    'DocumentChunk',
    'DocumentManifest',
    'EvidenceRef',
    'PreferencePair',
    'PreferenceSource',
    'Question',
    'Reward',
    'RewardScore',
    'Rubric',
]
