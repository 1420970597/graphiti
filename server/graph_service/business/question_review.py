"""Read-only question preparation evidence models and HTTP-free helpers.

This module builds the task-scoped candidate view from an already persisted
generation result and its validated samples. It never edits, locks, accepts,
rejects, or continues generation, and it never exposes raw provider payloads,
job payloads, or arbitrary stored metadata. Public failures use fixed text and
never echo stored values.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Literal, TypeGuard
from uuid import UUID

from business_core.datasets import DatasetSample, DatasetStatus, validate_sample
from business_core.documents import EvidenceRef
from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.generation import (
    QUESTION_PROMPT_VERSION,
    QUESTION_REFILL_PROMPT_VERSION,
    SCENARIO_EVIDENCE_VERSIONS,
    STAGE_SOURCES_VERSION,
    GenerationRequestConflictError,
    _evidence_digest,
    _source_key,
    validate_generation_job_identity,
    validate_stored_generation_result,
)
from graph_service.business.jobs import Job

DEFAULT_COVERAGE_GOAL = 'scenario-relevant graph evidence'
MAX_QUESTION_CANDIDATE_COUNT = 200
MAX_QUESTION_CANDIDATE_PAGE_SIZE = 100
MAX_QUESTION_CANDIDATE_WORKING_SET_BYTES = 64 * 1024 * 1024
QUESTION_CANDIDATE_VIEW_UNAVAILABLE_ERROR = 'question candidate view is unavailable for this task'
QUESTION_CANDIDATE_VIEW_STALE_ERROR = 'question candidate view is stale; reload the task'
QUESTION_CANDIDATE_EVIDENCE_INVALID_ERROR = 'question candidate evidence is invalid'

QuestionStageName = Literal['question', 'think', 'answer']


class QuestionCandidateViewError(ValueError):
    """Fixed public failure for the read-only question candidate view."""


class QuestionCandidateUnavailableError(QuestionCandidateViewError):
    def __init__(self) -> None:
        super().__init__(QUESTION_CANDIDATE_VIEW_UNAVAILABLE_ERROR)


class QuestionCandidateEvidenceError(QuestionCandidateViewError):
    def __init__(self) -> None:
        super().__init__(QUESTION_CANDIDATE_EVIDENCE_INVALID_ERROR)


class QuestionCandidateStageSource(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    prompt_version: str
    source_keys: list[str]
    source_sha256: str
    goal: str | None = None
    budget: int | None = Field(default=None, ge=1, le=50)


class QuestionCandidate(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    sample_id: str
    status: DatasetStatus
    question: str
    scenario_id: str
    scenario_version: str
    coverage_units: list[str]
    stage_sources: dict[QuestionStageName, QuestionCandidateStageSource]
    question_model_id: str
    question_prompt_version: str
    evidence: list[EvidenceRef]
    revision: str


class QuestionCandidatePage(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    task_id: str
    job_id: UUID
    graph_scope: str
    revision: str
    items: list[QuestionCandidate]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=MAX_QUESTION_CANDIDATE_PAGE_SIZE)
    offset: int = Field(ge=0)
    next_offset: int | None = Field(default=None, ge=0)


GenerationStageName = QuestionStageName


def _is_nonblank_text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _is_generation_stage_name(value: object) -> TypeGuard[GenerationStageName]:
    return value in ('question', 'think', 'answer')


def _stage_source_validation_errors(sample: DatasetSample) -> list[str]:
    metadata = sample.metadata
    has_version = 'stage_sources_version' in metadata
    has_sources = 'stage_sources' in metadata
    if not has_version and not has_sources:
        return []
    if has_version != has_sources:
        return ['stage source provenance marker is incomplete']
    if metadata.get('stage_sources_version') != STAGE_SOURCES_VERSION:
        return ['stage_sources_version is unknown or unsupported']
    stage_sources_payload = metadata.get('stage_sources')
    if not isinstance(stage_sources_payload, Mapping):
        return ['stage_sources metadata must be an object']
    stage_sources = dict(stage_sources_payload)

    errors: list[str] = []
    scenario_evidence_version = metadata.get('scenario_evidence_version')
    if not isinstance(scenario_evidence_version, str) or (
        scenario_evidence_version not in SCENARIO_EVIDENCE_VERSIONS
    ):
        errors.append('stage source sample must bind supported scenario evidence')
    include_think = metadata.get('include_think')
    include_think_valid = isinstance(include_think, bool)
    if not include_think_valid:
        errors.append('stage source metadata must declare a boolean include_think')

    expected_stage_prompt_versions: dict[str, frozenset[str]] = {
        'question': frozenset({QUESTION_PROMPT_VERSION, QUESTION_REFILL_PROMPT_VERSION}),
    }
    for stage, version_field, snapshot_field in (
        ('think', 'think_template_version', 'think_template_snapshot'),
        ('answer', 'answer_template_version', 'answer_template_snapshot'),
    ):
        version = metadata.get(version_field)
        snapshot = metadata.get(snapshot_field)
        if (
            stage == 'think'
            and include_think is False
            and version_field not in metadata
            and snapshot_field not in metadata
        ):
            continue
        if version_field not in metadata or not _is_nonblank_text(version):
            errors.append(f'stage source metadata {version_field} is missing or invalid')
            continue
        if snapshot_field not in metadata or not _is_nonblank_text(snapshot):
            errors.append(f'stage source metadata {snapshot_field} is missing or invalid')
            continue
        # Legacy include_think=false samples may retain both template fields; validate them.
        if stage == 'think' and include_think is False:
            continue
        expected_stage_prompt_versions[stage] = frozenset(
            {f'{version}.{hashlib.sha256(snapshot.encode()).hexdigest()}'}
        )

    expected_stages: set[str] | None = None
    if include_think_valid:
        expected_stages = (
            {'question', 'think', 'answer'} if include_think else {'question', 'answer'}
        )
        if set(stage_sources) != expected_stages:
            errors.append('stage_sources keys must match the configured generation stages')
        if set(sample.provenance.generation_stages) != expected_stages:
            errors.append('generation stages must match the include_think policy')
    elif set(stage_sources) != set(sample.provenance.generation_stages):
        errors.append('stage_sources keys must match generation stages')

    def stage_fields(stage_name: GenerationStageName) -> tuple[object, object]:
        stage_value = sample.provenance.generation_stages.get(stage_name)
        if isinstance(stage_value, Mapping):
            return stage_value.get('prompt_version'), stage_value.get('model_id')
        return (
            getattr(stage_value, 'prompt_version', None),
            getattr(stage_value, 'model_id', None),
        )

    for stage in sample.provenance.generation_stages:
        stage_prompt_version, stage_model_id = stage_fields(stage)
        expected_prompt_versions = expected_stage_prompt_versions.get(stage)
        if expected_prompt_versions is None:
            errors.append(f'generation stage {stage} is unsupported')
            continue
        if stage_prompt_version not in expected_prompt_versions:
            errors.append(f'{stage} generation stage prompt_version does not match metadata')
        if stage_model_id != sample.provenance.model_id:
            errors.append(f'{stage} generation stage model_id does not match provenance')

    if include_think_valid and all(
        stage in expected_stage_prompt_versions
        for stage in (('question', 'think', 'answer') if include_think else ('question', 'answer'))
    ):
        question_stage_prompt, _ = stage_fields('question')
        expected_prompt_version = (
            question_stage_prompt
            if isinstance(question_stage_prompt, str)
            else QUESTION_PROMPT_VERSION
        )
        if include_think:
            think_stage_prompt, _ = stage_fields('think')
            expected_prompt_version += f';think.{think_stage_prompt}'
        answer_stage_prompt, _ = stage_fields('answer')
        expected_prompt_version += f';answer.{answer_stage_prompt}'
        if sample.provenance.prompt_version != expected_prompt_version:
            errors.append('sample prompt_version does not match generation metadata')

    if include_think_valid:
        if include_think:
            if not _is_nonblank_text(sample.think):
                errors.append('sample think field is required when include_think is enabled')
        elif sample.think is not None:
            errors.append('sample think field must be omitted when include_think is disabled')

    coverage_goals = metadata.get('coverage_goals')
    coverage_goals_valid = (
        isinstance(coverage_goals, list)
        and all(_is_nonblank_text(goal) for goal in coverage_goals)
        and len(coverage_goals) == len(set(coverage_goals))
    )
    if not coverage_goals_valid:
        errors.append('stage source metadata coverage_goals is missing or invalid')

    graph_evidence = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    records_by_key: dict[str, EvidenceRef] = {}
    for reference in graph_evidence:
        key = _source_key(reference)
        if key in records_by_key:
            errors.append(f'graph evidence contains duplicate source key {key}')
            continue
        records_by_key[key] = reference

    allowed_stage_fields: dict[GenerationStageName, set[str]] = {
        'question': {'prompt_version', 'source_keys', 'source_sha256', 'goal', 'budget'},
        'think': {'prompt_version', 'source_keys', 'source_sha256'},
        'answer': {'prompt_version', 'source_keys', 'source_sha256'},
    }
    parsed_stage_keys: dict[str, list[str]] = {}
    for stage, record in stage_sources.items():
        if not _is_generation_stage_name(stage):
            errors.append(f'stage_sources contains unsupported stage {stage}')
            continue
        if not isinstance(record, Mapping):
            errors.append(f'stage_sources.{stage} must be an object')
            continue
        if set(record) != allowed_stage_fields[stage]:
            errors.append(f'stage_sources.{stage} has missing or unexpected fields')
            continue
        prompt_version = record.get('prompt_version')
        if not _is_nonblank_text(prompt_version):
            errors.append(f'stage_sources.{stage}.prompt_version is missing or invalid')
        else:
            expected_prompt_versions = expected_stage_prompt_versions.get(stage)
            if (
                expected_prompt_versions is not None
                and prompt_version not in expected_prompt_versions
            ):
                errors.append(f'stage_sources.{stage}.prompt_version does not match metadata')
            stage_prompt, _ = stage_fields(stage)
            if stage_prompt is not None and prompt_version != stage_prompt:
                errors.append(
                    f'stage_sources.{stage}.prompt_version does not match generation stage'
                )

        source_keys = record.get('source_keys')
        if (
            not isinstance(source_keys, list)
            or not source_keys
            or any(not _is_nonblank_text(key) for key in source_keys)
        ):
            errors.append(f'stage_sources.{stage}.source_keys are missing or invalid')
        elif len(source_keys) != len(set(source_keys)):
            errors.append(f'stage_sources.{stage}.source_keys contain duplicates')
        else:
            parsed_stage_keys[stage] = source_keys
            if any(key not in records_by_key for key in source_keys):
                errors.append(
                    f'stage_sources.{stage}.source_keys reference undeclared graph evidence'
                )
            else:
                restored = [records_by_key[key] for key in source_keys]
                source_sha256 = record.get('source_sha256')
                if not _is_nonblank_text(source_sha256) or source_sha256 != _evidence_digest(
                    restored
                ):
                    errors.append(
                        f'stage_sources.{stage}.source_sha256 does not match its evidence'
                    )

        if stage == 'question':
            goal = record.get('goal')
            if not _is_nonblank_text(goal):
                errors.append('stage_sources.question.goal is missing or invalid')
            elif coverage_goals_valid:
                if coverage_goals:
                    if goal not in coverage_goals:
                        errors.append(
                            'stage_sources.question.goal is not in configured coverage_goals'
                        )
                elif goal != DEFAULT_COVERAGE_GOAL:
                    errors.append(
                        'stage_sources.question.goal does not match the default coverage goal'
                    )
            budget = record.get('budget')
            if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 50:
                errors.append('stage_sources.question.budget is invalid')

    if (
        include_think is True
        and 'think' in parsed_stage_keys
        and 'answer' in parsed_stage_keys
        and parsed_stage_keys['think'] != parsed_stage_keys['answer']
    ):
        errors.append('stage_sources.think must match stage_sources.answer sources')

    if 'question' in parsed_stage_keys and 'answer' in parsed_stage_keys:
        merged_keys = list(
            dict.fromkeys([*parsed_stage_keys['question'], *parsed_stage_keys['answer']])
        )
        actual_graph_keys = [_source_key(reference) for reference in graph_evidence]
        if set(merged_keys) != set(actual_graph_keys):
            errors.append('stage sources must cover every graph evidence source')
        elif merged_keys != actual_graph_keys:
            errors.append('stage sources must preserve the ordered graph evidence union')

    expected_graph_version = f'evidence-sha256:{_evidence_digest(graph_evidence)}'
    if sample.provenance.graph_version != expected_graph_version:
        errors.append('sample graph_version does not match the ordered graph evidence union')

    if 'teacher_scoring' in metadata:
        teacher_scoring = metadata.get('teacher_scoring')
        if not isinstance(teacher_scoring, Mapping):
            errors.append('teacher_scoring metadata must be an object')
        else:
            evidence_sha256 = teacher_scoring.get('evidence_sha256')
            if not _is_nonblank_text(evidence_sha256) or evidence_sha256 != _evidence_digest(
                sample.evidence
            ):
                errors.append('teacher_scoring evidence_sha256 does not match full sample evidence')

    return errors[:20]


def select_question_candidate_job(jobs: list[Job]) -> Job:
    """Return the latest dataset generation job for the task."""
    generation_jobs = [job for job in jobs if job.job_type == 'dataset_generation']
    if not generation_jobs:
        raise QuestionCandidateUnavailableError()
    return max(generation_jobs, key=lambda job: (job.created_at, str(job.job_id)))


def select_question_candidate_result(
    jobs: list[Job],
    *,
    task_id: str,
    task_graph_scope: str,
    sample_ids: list[str],
) -> tuple[Job, dict[str, Any]]:
    """Select the latest persisted generation result anchored to these samples.

    Legacy results, missing full request identity, mismatched task/sample
    anchors, and malformed result shapes all fail closed with one fixed error.
    """
    if (
        not sample_ids
        or len(sample_ids) > MAX_QUESTION_CANDIDATE_COUNT
        or any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids)
        or len(sample_ids) != len(set(sample_ids))
    ):
        raise QuestionCandidateUnavailableError()
    job = select_question_candidate_job(jobs)
    if job.result is None:
        raise QuestionCandidateUnavailableError()
    try:
        if job.payload.get('graph_scope') != task_graph_scope:
            raise ValueError('generation scope mismatch')
        identity_job = job
        if 'actor_user_id' in job.payload:
            actor_user_id = job.payload['actor_user_id']
            if not isinstance(actor_user_id, str) or not actor_user_id:
                raise ValueError('invalid actor user id')
            identity_job = job.model_copy(
                update={
                    'payload': {
                        key: value for key, value in job.payload.items() if key != 'actor_user_id'
                    }
                }
            )
        validate_generation_job_identity(identity_job, task_id=task_id)
        result = validate_stored_generation_result(
            job.result,
            task_id=task_id,
            sample_ids=sample_ids,
        )
    except (GenerationRequestConflictError, ValueError):
        raise QuestionCandidateUnavailableError() from None
    return job, result


def question_candidate_revision(
    *,
    task_id: str,
    task_graph_scope: str,
    job: Job,
    result: dict[str, Any],
    candidate_records: list[tuple[str, str, str, int]],
) -> str:
    """Return an opaque revision bound to the result, request, and candidate rows."""
    payload = {
        'task_id': task_id,
        'graph_scope': task_graph_scope,
        'job_id': str(job.job_id),
        'request_hash': job.request_hash,
        'job_updated_at': job.updated_at.isoformat(),
        'result': result,
        'candidates': [
            [sample_id, status, updated_at, int(payload_bytes)]
            for sample_id, status, updated_at, payload_bytes in sorted(candidate_records)
        ],
    }
    try:
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise QuestionCandidateUnavailableError() from None
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def question_candidate_page_slice(
    records: list[Any], *, limit: int, offset: int
) -> tuple[list[Any], int, int | None]:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= (MAX_QUESTION_CANDIDATE_PAGE_SIZE)
    ):
        raise ValueError('limit is outside the question candidate page bounds')
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError('offset must be a non-negative integer')
    total = len(records)
    page = records[offset : offset + limit]
    next_offset = offset + len(page) if offset + len(page) < total else None
    return page, total, next_offset


def validate_question_candidate_sample(sample: DatasetSample) -> None:
    """Validate one persisted candidate with existing sample and stage validators."""
    try:
        validate_sample(
            sample,
            require_approved=False,
            require_evidence=True,
            require_answer=False,
        )
    except ValueError:
        raise QuestionCandidateEvidenceError() from None
    metadata = sample.metadata
    if 'stage_sources_version' not in metadata or 'stage_sources' not in metadata:
        raise QuestionCandidateEvidenceError()
    if _stage_source_validation_errors(sample):
        raise QuestionCandidateEvidenceError()
    if not sample.coverage_units or any(
        not _is_nonblank_text(unit) for unit in sample.coverage_units
    ):
        raise QuestionCandidateEvidenceError()
    stage_sources = metadata.get('stage_sources')
    if not isinstance(stage_sources, Mapping):
        raise QuestionCandidateEvidenceError()
    question_stage = stage_sources.get('question')
    if not isinstance(question_stage, Mapping):
        raise QuestionCandidateEvidenceError()
    question_goal = question_stage.get('goal')
    if not _is_nonblank_text(question_goal) or question_goal not in sample.coverage_units:
        raise QuestionCandidateEvidenceError()
    generation_stages = sample.provenance.generation_stages
    question_generation_stage = generation_stages.get('question')
    if question_generation_stage is None:
        raise QuestionCandidateEvidenceError()
    if (
        question_generation_stage.model_id != sample.provenance.model_id
        or question_generation_stage.prompt_version != question_stage.get('prompt_version')
    ):
        raise QuestionCandidateEvidenceError()


def build_question_candidate(sample: DatasetSample, *, revision: str) -> QuestionCandidate:
    validate_question_candidate_sample(sample)
    raw_stage_sources = sample.metadata['stage_sources']
    stage_sources: dict[QuestionStageName, QuestionCandidateStageSource] = {}
    for stage in ('question', 'think', 'answer'):
        record = raw_stage_sources.get(stage)
        if not isinstance(record, Mapping):
            continue
        stage_sources[stage] = QuestionCandidateStageSource(
            prompt_version=str(record['prompt_version']),
            source_keys=list(record['source_keys']),
            source_sha256=str(record['source_sha256']),
            goal=record.get('goal') if stage == 'question' else None,
            budget=record.get('budget') if stage == 'question' else None,
        )
    question_stage = stage_sources.get('question')
    if question_stage is None:
        raise QuestionCandidateEvidenceError()
    question_generation_stage = sample.provenance.generation_stages['question']
    return QuestionCandidate(
        sample_id=sample.sample_id,
        status=sample.status,
        question=sample.question,
        scenario_id=sample.scenario_id,
        scenario_version=sample.scenario_version,
        coverage_units=list(sample.coverage_units),
        stage_sources=stage_sources,
        question_model_id=question_generation_stage.model_id,
        question_prompt_version=question_generation_stage.prompt_version,
        evidence=list(sample.evidence),
        revision=revision,
    )
