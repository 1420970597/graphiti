"""Sanitized public diagnostics for dataset-generation failures.

The catalog contains fixed text only. Identifiers are validated before they are
placed in a diagnostic; provider responses, prompts, evidence text, document
content, and credentials are never included. A stored generation error is only
published when it matches the canonical shape and every field agrees with the
catalog entry for its code.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any
from uuid import UUID

import httpx
from graphiti_core.llm_client.errors import (
    EmptyResponseError,
    RateLimitError,
    RefusalError,
)
from pydantic import BaseModel, ConfigDict, ValidationError

STAGE_PREFLIGHT = 'preflight'
STAGE_GRAPH_RETRIEVAL = 'graph_retrieval'
STAGE_QUESTION_GENERATION = 'question_generation'
STAGE_THINK_GENERATION = 'think_generation'
STAGE_ANSWER_GENERATION = 'answer_generation'
STAGE_SAMPLE_VALIDATION = 'sample_validation'
STAGE_SAMPLE_PERSISTENCE = 'sample_persistence'
STAGE_UNKNOWN = 'unknown'

_STAGES = frozenset(
    {
        STAGE_PREFLIGHT,
        STAGE_GRAPH_RETRIEVAL,
        STAGE_QUESTION_GENERATION,
        STAGE_THINK_GENERATION,
        STAGE_ANSWER_GENERATION,
        STAGE_SAMPLE_VALIDATION,
        STAGE_SAMPLE_PERSISTENCE,
        STAGE_UNKNOWN,
    }
)
_WORK_STAGES = _STAGES - {STAGE_PREFLIGHT, STAGE_UNKNOWN}
_MODEL_STAGES = frozenset(
    {
        STAGE_GRAPH_RETRIEVAL,
        STAGE_QUESTION_GENERATION,
        STAGE_THINK_GENERATION,
        STAGE_ANSWER_GENERATION,
    }
)
_LLM_STAGES = frozenset(
    {
        STAGE_QUESTION_GENERATION,
        STAGE_THINK_GENERATION,
        STAGE_ANSWER_GENERATION,
    }
)

GEN_TASK_INVALID = 'GEN_TASK_INVALID'
GEN_PROVIDER_CONFIG_INVALID = 'GEN_PROVIDER_CONFIG_INVALID'
GEN_JOB_TIMEOUT = 'GEN_JOB_TIMEOUT'
GEN_MODEL_RATE_LIMITED = 'GEN_MODEL_RATE_LIMITED'
GEN_MODEL_AUTH_FAILED = 'GEN_MODEL_AUTH_FAILED'
GEN_MODEL_REQUEST_REJECTED = 'GEN_MODEL_REQUEST_REJECTED'
GEN_MODEL_UNAVAILABLE = 'GEN_MODEL_UNAVAILABLE'
GEN_MODEL_EMPTY_RESPONSE = 'GEN_MODEL_EMPTY_RESPONSE'
GEN_MODEL_REFUSED = 'GEN_MODEL_REFUSED'
GEN_MODEL_RESPONSE_INVALID = 'GEN_MODEL_RESPONSE_INVALID'
GEN_GRAPH_RETRIEVAL_FAILED = 'GEN_GRAPH_RETRIEVAL_FAILED'
GEN_NO_COVERAGE_EVIDENCE = 'GEN_NO_COVERAGE_EVIDENCE'
GEN_QUESTION_GENERATION_FAILED = 'GEN_QUESTION_GENERATION_FAILED'
GEN_NO_USABLE_QUESTIONS = 'GEN_NO_USABLE_QUESTIONS'
GEN_THINK_GENERATION_FAILED = 'GEN_THINK_GENERATION_FAILED'
GEN_THINK_VALIDATION_FAILED = 'GEN_THINK_VALIDATION_FAILED'
GEN_ANSWER_GENERATION_FAILED = 'GEN_ANSWER_GENERATION_FAILED'
GEN_ANSWER_VALIDATION_FAILED = 'GEN_ANSWER_VALIDATION_FAILED'
GEN_SOURCE_INVALIDATED = 'GEN_SOURCE_INVALIDATED'
GEN_NO_SUPPORTED_SAMPLES = 'GEN_NO_SUPPORTED_SAMPLES'
GEN_SAMPLE_VALIDATION_FAILED = 'GEN_SAMPLE_VALIDATION_FAILED'
GEN_SAMPLE_PERSISTENCE_FAILED = 'GEN_SAMPLE_PERSISTENCE_FAILED'
GEN_INTERNAL_FAILED = 'GEN_INTERNAL_FAILED'

GENERATION_PUBLIC_FALLBACK = (
    'Graphiti generation failed; inspect the task details or contact an administrator'
)
_UUID_PATTERN = (
    r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-'
    r'[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
)
_PUBLIC_GENERATION_MESSAGE = re.compile(
    r'Graphiti generation failed \[(?P<code>[A-Z][A-Z0-9_]{0,79})\] '
    r'\(stage=(?P<stage>[a-z][a-z_]{0,39}); retryable=(?P<retryable>yes|no)'
    rf'(?:; task=(?P<task>{_UUID_PATTERN}))?'
    r'\): [^\n]{0,300} Guidance: [^\n]{0,300}'
)

# code: (retryable, allowed stages, summary, guidance)
_GENERATION_CATALOG: dict[str, tuple[bool, frozenset[str], str, str]] = {
    GEN_TASK_INVALID: (
        False,
        frozenset({STAGE_PREFLIGHT}),
        'The generation task is missing or does not match this job.',
        'Refresh the task list and create a new generation task for the current '
        'scenario snapshot and graph scope.',
    ),
    GEN_PROVIDER_CONFIG_INVALID: (
        False,
        frozenset({STAGE_PREFLIGHT}),
        'The model provider configuration is invalid.',
        'Verify the model endpoint, credentials, and parameters, then create a new '
        'generation task.',
    ),
    GEN_JOB_TIMEOUT: (
        True,
        _WORK_STAGES,
        'The generation job exceeded its time limit.',
        'Retry with a smaller question count or coverage budget; if it persists, '
        'check model and graph service latency.',
    ),
    GEN_MODEL_RATE_LIMITED: (
        True,
        _MODEL_STAGES,
        'The model provider rate-limited the request.',
        'The task retries automatically; if the limit persists, check the provider '
        'quota before retrying.',
    ),
    GEN_MODEL_AUTH_FAILED: (
        False,
        _MODEL_STAGES,
        'The model provider rejected the configured credentials.',
        'Verify the model API key, endpoint, and model access permissions, then retry.',
    ),
    GEN_MODEL_REQUEST_REJECTED: (
        False,
        _MODEL_STAGES,
        'The model provider rejected the request.',
        'Verify the model ID, request limits, and structured output settings, then retry.',
    ),
    GEN_MODEL_UNAVAILABLE: (
        True,
        _MODEL_STAGES,
        'The model or graph service is temporarily unavailable.',
        'The task retries automatically; if the outage persists, check the model and '
        'graph services before retrying.',
    ),
    GEN_MODEL_EMPTY_RESPONSE: (
        True,
        _LLM_STAGES,
        'The configured model returned an empty response.',
        'The task retries automatically; if it persists, check model availability '
        'and output token limits.',
    ),
    GEN_MODEL_REFUSED: (
        False,
        _LLM_STAGES,
        'The configured model refused to process the request.',
        'Review the scenario and model safety settings, or use a different model, then retry.',
    ),
    GEN_MODEL_RESPONSE_INVALID: (
        False,
        _LLM_STAGES | {STAGE_SAMPLE_VALIDATION},
        'The model response did not match the required structure.',
        'Verify the model supports the required JSON output and the configured '
        'templates, then retry.',
    ),
    GEN_GRAPH_RETRIEVAL_FAILED: (
        True,
        frozenset({STAGE_GRAPH_RETRIEVAL}),
        'Graph evidence retrieval failed.',
        'The task retries automatically; if it persists, check graph connectivity '
        'and the configured graph scope.',
    ),
    GEN_NO_COVERAGE_EVIDENCE: (
        False,
        frozenset({STAGE_GRAPH_RETRIEVAL}),
        'No verified graph evidence was retrieved for any coverage goal.',
        'Check the graph scope and coverage goals, verify ingested evidence, then '
        'create a new generation task.',
    ),
    GEN_QUESTION_GENERATION_FAILED: (
        False,
        frozenset({STAGE_QUESTION_GENERATION}),
        'Question generation failed for the matched coverage goals.',
        'Inspect the coverage report; adjust the coverage goals or templates, then '
        'create a new generation task.',
    ),
    GEN_NO_USABLE_QUESTIONS: (
        False,
        frozenset({STAGE_QUESTION_GENERATION}),
        'No usable questions were generated for any matched coverage goal.',
        'Inspect the coverage report and model output; adjust the coverage goals or '
        'templates, then create a new generation task.',
    ),
    GEN_THINK_GENERATION_FAILED: (
        False,
        frozenset({STAGE_THINK_GENERATION}),
        'Generating the think content failed.',
        'Check the think template and model output limits, then create a new generation task.',
    ),
    GEN_THINK_VALIDATION_FAILED: (
        True,
        frozenset({STAGE_THINK_GENERATION}),
        'Generated think content failed deterministic validation.',
        'Check the think template structure, citation requirements, and model output, '
        'then retry within the bounded attempt limit.',
    ),
    GEN_ANSWER_GENERATION_FAILED: (
        False,
        frozenset({STAGE_ANSWER_GENERATION}),
        'Generating an answer failed.',
        'Check the answer template and model output limits, then create a new generation task.',
    ),
    GEN_ANSWER_VALIDATION_FAILED: (
        True,
        frozenset({STAGE_ANSWER_GENERATION, STAGE_SAMPLE_VALIDATION}),
        'Generated answer content failed deterministic validation.',
        'Check the answer template structure, citation requirements, and supplied evidence, '
        'then retry within the bounded attempt limit.',
    ),
    GEN_SOURCE_INVALIDATED: (
        False,
        frozenset({STAGE_ANSWER_GENERATION, STAGE_SAMPLE_VALIDATION}),
        'A source or relation review became invalid while generating the sample.',
        'Revalidate the graph relation reviews and corpus source documents, then create a new '
        'generation task.',
    ),
    GEN_NO_SUPPORTED_SAMPLES: (
        False,
        frozenset({STAGE_ANSWER_GENERATION}),
        'No generated question had retrievable evidence for answer generation.',
        'Verify the graph evidence for the generated questions, then create a new generation task.',
    ),
    GEN_SAMPLE_VALIDATION_FAILED: (
        False,
        frozenset({STAGE_SAMPLE_VALIDATION}),
        'Generated samples failed validation before storage.',
        'Check the generation templates and scenario snapshot, then create a new generation task.',
    ),
    GEN_SAMPLE_PERSISTENCE_FAILED: (
        True,
        frozenset({STAGE_SAMPLE_PERSISTENCE}),
        'Generated samples could not be stored.',
        'The task retries automatically; if it persists, check database availability and retry.',
    ),
    GEN_INTERNAL_FAILED: (
        True,
        _STAGES,
        'Generation failed with an internal error.',
        'Retry the task; if it persists, contact an administrator with the copied diagnostic.',
    ),
}

_FAILED_RESULT_DIAGNOSTICS = {
    'no_verified_graph_evidence': (
        GEN_NO_COVERAGE_EVIDENCE,
        STAGE_GRAPH_RETRIEVAL,
    ),
    'no_usable_questions': (GEN_NO_USABLE_QUESTIONS, STAGE_QUESTION_GENERATION),
    'no_supported_samples': (GEN_NO_SUPPORTED_SAMPLES, STAGE_ANSWER_GENERATION),
}


def _catalog_values(code: str) -> tuple[bool, frozenset[str], str, str] | None:
    return _GENERATION_CATALOG.get(code)


def _resolved_stage(stage: object, stages: frozenset[str]) -> str:
    if stage == STAGE_UNKNOWN:
        return STAGE_UNKNOWN
    if isinstance(stage, str) and stage in stages:
        return stage
    return sorted(stages)[0]


def _safe_stage(value: object) -> str | None:
    return value if isinstance(value, str) and value in _STAGES else None


def _safe_task_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return str(UUID(value.strip()))
    except (ValueError, AttributeError):
        return None


class GenerationDiagnostic(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    code: str
    stage: str
    retryable: bool
    summary: str
    guidance: str
    task_id: str | None = None

    def event_detail(self) -> dict[str, Any] | None:
        values = _catalog_values(self.code)
        if values is None:
            return None
        retryable, stages, summary, guidance = values
        stage = _resolved_stage(self.stage, stages)
        return {
            'error_code': self.code,
            'failure_stage': stage,
            'retryable': retryable,
            'error_summary': summary,
            'guidance': guidance,
            'task_id': _safe_task_id(self.task_id),
        }

    def public_message(self) -> str:
        values = _catalog_values(self.code)
        if values is None:
            return GENERATION_PUBLIC_FALLBACK
        retryable, stages, summary, guidance = values
        stage = _resolved_stage(self.stage, stages)
        metadata = [
            f'stage={stage}',
            f'retryable={"yes" if retryable else "no"}',
        ]
        task_id = _safe_task_id(self.task_id)
        if task_id:
            metadata.append(f'task={task_id}')
        message = (
            f'Graphiti generation failed [{self.code}] ({"; ".join(metadata)}): '
            f'{summary} Guidance: {guidance}'
        )
        return message[:1000]


def make_generation_diagnostic(
    code: str,
    *,
    stage: str | None = None,
    task_id: str | None = None,
) -> GenerationDiagnostic:
    values = _catalog_values(code)
    if values is None:
        return GenerationDiagnostic(
            code=code,
            stage=_safe_stage(stage) or STAGE_UNKNOWN,
            retryable=True,
            summary='',
            guidance='',
            task_id=_safe_task_id(task_id),
        )
    retryable, stages, summary, guidance = values
    resolved_stage = _resolved_stage(stage, stages)
    return GenerationDiagnostic(
        code=code,
        stage=resolved_stage,
        retryable=retryable,
        summary=summary,
        guidance=guidance,
        task_id=_safe_task_id(task_id),
    )


def diagnostic_for_failed_result(
    stop_reason: str | None,
    *,
    task_id: str | None = None,
) -> GenerationDiagnostic:
    code, stage = _FAILED_RESULT_DIAGNOSTICS.get(
        str(stop_reason or ''), (GEN_INTERNAL_FAILED, STAGE_UNKNOWN)
    )
    return make_generation_diagnostic(code, stage=stage, task_id=task_id)


def generation_stage_for_failure(
    stage: str | None,
    task_status: str | None,
) -> str:
    """Map the persisted job stage and task status to one generation stage."""
    status = str(task_status or '')
    if status == 'think_generation':
        return STAGE_THINK_GENERATION
    if status == 'answer_generation':
        return STAGE_ANSWER_GENERATION
    if stage == 'retrieving_coverage_evidence':
        return STAGE_GRAPH_RETRIEVAL
    if stage == 'generating_questions' or status == 'question_generation':
        return STAGE_QUESTION_GENERATION
    if stage == 'generating_answers':
        return STAGE_ANSWER_GENERATION
    if stage in {'review', 'completed'}:
        return STAGE_SAMPLE_PERSISTENCE
    if status in {'queued', 'parsing', 'ingesting'}:
        return STAGE_PREFLIGHT
    return STAGE_UNKNOWN


def _status_code(error: BaseException) -> int | None:
    status_code = getattr(error, 'status_code', None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    response = getattr(error, 'response', None)
    response_status = getattr(response, 'status_code', None)
    if isinstance(response_status, int) and not isinstance(response_status, bool):
        return response_status
    return None


def _is_persistence_error(error: BaseException) -> bool:
    if isinstance(error, sqlite3.OperationalError | sqlite3.IntegrityError):
        return True
    return type(error).__name__ in {
        'DatasetSampleConflictError',
        'DatasetSamplePayloadTooLarge',
    }


def _code_for_error(error: BaseException, stage: str) -> str:
    status_code = _status_code(error)
    explicit_code = getattr(error, 'error_code', None)
    if isinstance(explicit_code, str) and _catalog_values(explicit_code) is not None:
        return explicit_code
    if isinstance(error, RateLimitError):
        return GEN_MODEL_RATE_LIMITED
    if isinstance(error, EmptyResponseError):
        return GEN_MODEL_EMPTY_RESPONSE
    if isinstance(error, RefusalError):
        return GEN_MODEL_REFUSED
    if isinstance(error, ValidationError | json.JSONDecodeError):
        return GEN_MODEL_RESPONSE_INVALID
    if status_code == 429:
        return GEN_MODEL_RATE_LIMITED
    if status_code in {401, 403}:
        return GEN_MODEL_AUTH_FAILED
    if status_code is not None and 400 <= status_code < 500:
        return GEN_MODEL_REQUEST_REJECTED
    if status_code is not None and status_code >= 500:
        return GEN_MODEL_UNAVAILABLE
    if isinstance(error, httpx.HTTPError):
        return GEN_MODEL_UNAVAILABLE
    if isinstance(error, KeyError | TypeError):
        return GEN_MODEL_RESPONSE_INVALID
    message = str(error).lower()
    if 'returned empty content' in message:
        return GEN_MODEL_EMPTY_RESPONSE
    if isinstance(error, ValueError):
        if 'invalid json' in message or 'must return' in message or 'must be text' in message:
            return GEN_MODEL_RESPONSE_INVALID
        if any(
            marker in message
            for marker in (
                'sample source document is no longer valid',
                'sample source evidence is no longer valid',
                'correction dependencies are no longer accessible',
                'no longer has a current supporting review',
            )
        ):
            return GEN_SOURCE_INVALIDATED
        if 'answer-generation output failed validation' in message:
            return GEN_ANSWER_VALIDATION_FAILED
        if 'think-generation output failed validation' in message:
            return GEN_THINK_VALIDATION_FAILED
        if stage == STAGE_GRAPH_RETRIEVAL:
            return GEN_GRAPH_RETRIEVAL_FAILED
        if stage == STAGE_QUESTION_GENERATION:
            return GEN_QUESTION_GENERATION_FAILED
        if stage == STAGE_THINK_GENERATION:
            return GEN_THINK_GENERATION_FAILED
        if stage == STAGE_ANSWER_GENERATION:
            return GEN_ANSWER_GENERATION_FAILED
        if stage == STAGE_PREFLIGHT:
            return GEN_TASK_INVALID
        return GEN_SAMPLE_VALIDATION_FAILED
    if stage == STAGE_GRAPH_RETRIEVAL:
        return GEN_GRAPH_RETRIEVAL_FAILED
    if stage == STAGE_QUESTION_GENERATION:
        return GEN_QUESTION_GENERATION_FAILED
    if stage == STAGE_THINK_GENERATION:
        return GEN_THINK_GENERATION_FAILED
    if stage == STAGE_ANSWER_GENERATION:
        return GEN_ANSWER_GENERATION_FAILED
    if stage == STAGE_SAMPLE_PERSISTENCE:
        return GEN_SAMPLE_PERSISTENCE_FAILED
    return GEN_INTERNAL_FAILED


def classify_generation_failure(
    error: BaseException,
    *,
    stage: str | None = None,
    task_status: str | None = None,
    task_id: str | None = None,
) -> GenerationDiagnostic:
    """Map a live generation failure to a stable, sanitized diagnostic."""
    resolved_stage = generation_stage_for_failure(stage, task_status)
    if _is_persistence_error(error):
        resolved_stage = STAGE_SAMPLE_PERSISTENCE
    return make_generation_diagnostic(
        _code_for_error(error, resolved_stage),
        stage=resolved_stage,
        task_id=task_id,
    )


def public_generation_message(message: str) -> str | None:
    """Rebuild a stored generation diagnostic from the catalog, or reject it."""
    if not isinstance(message, str) or len(message) > 1000:
        return None
    match = _PUBLIC_GENERATION_MESSAGE.fullmatch(message)
    if match is None:
        return None
    values = _catalog_values(match.group('code'))
    if values is None:
        return None
    retryable, stages, _summary, _guidance = values
    stage = match.group('stage')
    if stage != STAGE_UNKNOWN and stage not in stages:
        return None
    if (match.group('retryable') == 'yes') is not retryable:
        return None
    task_id = match.group('task')
    if task_id is not None and _safe_task_id(task_id) is None:
        return None
    return make_generation_diagnostic(
        match.group('code'),
        stage=stage,
        task_id=task_id,
    ).public_message()
