from __future__ import annotations

import json
import sqlite3
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError, RefusalError

from graph_service.business.generation_diagnostics import (
    GEN_ANSWER_GENERATION_FAILED,
    GEN_GRAPH_RETRIEVAL_FAILED,
    GEN_INTERNAL_FAILED,
    GEN_JOB_TIMEOUT,
    GEN_MODEL_AUTH_FAILED,
    GEN_MODEL_EMPTY_RESPONSE,
    GEN_MODEL_RATE_LIMITED,
    GEN_MODEL_REFUSED,
    GEN_MODEL_REQUEST_REJECTED,
    GEN_MODEL_RESPONSE_INVALID,
    GEN_MODEL_UNAVAILABLE,
    GEN_NO_COVERAGE_EVIDENCE,
    GEN_NO_SUPPORTED_SAMPLES,
    GEN_NO_USABLE_QUESTIONS,
    GEN_SAMPLE_PERSISTENCE_FAILED,
    GEN_TASK_INVALID,
    GENERATION_PUBLIC_FALLBACK,
    STAGE_ANSWER_GENERATION,
    STAGE_GRAPH_RETRIEVAL,
    STAGE_PREFLIGHT,
    STAGE_QUESTION_GENERATION,
    STAGE_SAMPLE_PERSISTENCE,
    STAGE_THINK_GENERATION,
    STAGE_UNKNOWN,
    GenerationDiagnostic,
    classify_generation_failure,
    diagnostic_for_failed_result,
    generation_stage_for_failure,
    make_generation_diagnostic,
    public_generation_message,
)

TASK_ID = str(uuid4())


@pytest.mark.parametrize(
    ('code', 'stage'),
    [
        (GEN_TASK_INVALID, STAGE_PREFLIGHT),
        (GEN_MODEL_RATE_LIMITED, STAGE_QUESTION_GENERATION),
        (GEN_MODEL_AUTH_FAILED, STAGE_ANSWER_GENERATION),
        (GEN_MODEL_UNAVAILABLE, STAGE_THINK_GENERATION),
        (GEN_MODEL_EMPTY_RESPONSE, STAGE_ANSWER_GENERATION),
        (GEN_MODEL_REFUSED, STAGE_QUESTION_GENERATION),
        (GEN_MODEL_RESPONSE_INVALID, STAGE_ANSWER_GENERATION),
        (GEN_GRAPH_RETRIEVAL_FAILED, STAGE_GRAPH_RETRIEVAL),
        (GEN_NO_COVERAGE_EVIDENCE, STAGE_GRAPH_RETRIEVAL),
        (GEN_NO_USABLE_QUESTIONS, STAGE_QUESTION_GENERATION),
        (GEN_NO_SUPPORTED_SAMPLES, STAGE_ANSWER_GENERATION),
        (GEN_SAMPLE_PERSISTENCE_FAILED, STAGE_SAMPLE_PERSISTENCE),
        (GEN_INTERNAL_FAILED, STAGE_UNKNOWN),
    ],
)
def test_public_generation_message_round_trips_through_catalog(code, stage):
    diagnostic = make_generation_diagnostic(code, stage=stage, task_id=TASK_ID)
    message = diagnostic.public_message()

    assert message.startswith(f'Graphiti generation failed [{code}] (')
    assert f'stage={stage};' in message
    assert f'task={TASK_ID}' in message
    assert public_generation_message(message) == message
    detail = diagnostic.event_detail()
    assert detail is not None
    assert detail['error_code'] == code
    assert detail['failure_stage'] == stage
    assert detail['retryable'] is diagnostic.retryable
    assert detail['task_id'] == TASK_ID


def test_public_generation_message_rebuilds_its_own_text_from_the_catalog():
    canonical = make_generation_diagnostic(
        GEN_MODEL_UNAVAILABLE, stage=STAGE_ANSWER_GENERATION, task_id=TASK_ID
    ).public_message()
    tampered = canonical.replace(
        'The model or graph service is temporarily unavailable.',
        'provider echoed RAW_PROVIDER_MARKER at /private/model.bin',
    ).replace(
        'The task retries automatically; if the outage persists, check the model and '
        'graph services before retrying.',
        'SECRET_MARKER',
    )

    rebuilt = public_generation_message(tampered)
    assert rebuilt == canonical
    assert 'RAW_PROVIDER_MARKER' not in (rebuilt or '')
    assert 'SECRET_MARKER' not in (rebuilt or '')


@pytest.mark.parametrize(
    'message',
    [
        'Task failed while calling the configured graph or model service',
        'Graphiti generation failed [GEN_UNKNOWN_CODE] (stage=answer_generation; '
        'retryable=no): hidden Guidance: hidden',
        'Graphiti generation failed [GEN_MODEL_UNAVAILABLE] (stage=preflight; '
        'retryable=yes): hidden Guidance: hidden',
        'Graphiti generation failed [GEN_MODEL_UNAVAILABLE] (stage=answer_generation; '
        'retryable=no): hidden Guidance: hidden',
        'Graphiti generation failed [GEN_MODEL_UNAVAILABLE] (stage=answer_generation; '
        'retryable=yes; task=not-a-uuid): hidden Guidance: hidden',
        'Graphiti generation failed [GEN_MODEL_UNAVAILABLE] (stage=answer_generation; '
        f'retryable=yes; task={TASK_ID}): ' + 'x' * 1200,
    ],
)
def test_public_generation_message_rejects_foreign_or_tampered_text(message):
    assert public_generation_message(message) is None


def test_unknown_diagnostic_uses_the_fixed_fallback():
    unknown = GenerationDiagnostic(
        code='GEN_FUTURE_UNKNOWN',
        stage=STAGE_ANSWER_GENERATION,
        retryable=False,
        summary='synthetic summary',
        guidance='synthetic guidance',
        task_id=TASK_ID,
    )

    assert unknown.public_message() == GENERATION_PUBLIC_FALLBACK
    assert unknown.event_detail() is None


@pytest.mark.parametrize(
    ('stage', 'task_status', 'expected'),
    [
        ('retrieving_coverage_evidence', 'question_generation', STAGE_GRAPH_RETRIEVAL),
        ('generating_questions', 'question_generation', STAGE_QUESTION_GENERATION),
        ('generating_answers', 'think_generation', STAGE_THINK_GENERATION),
        ('generating_answers', 'answer_generation', STAGE_ANSWER_GENERATION),
        ('review', 'completed', STAGE_SAMPLE_PERSISTENCE),
        (None, 'queued', STAGE_PREFLIGHT),
        (None, None, STAGE_UNKNOWN),
    ],
)
def test_generation_stage_mapping(stage, task_status, expected):
    assert generation_stage_for_failure(stage, task_status) == expected


@pytest.mark.parametrize(
    ('error', 'stage', 'task_status', 'expected_code', 'expected_retryable'),
    [
        (
            HTTPException(status_code=429, detail='RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_RATE_LIMITED,
            True,
        ),
        (
            HTTPException(status_code=401, detail='RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_AUTH_FAILED,
            False,
        ),
        (
            HTTPException(status_code=400, detail='RAW_PROVIDER_MARKER'),
            'generating_questions',
            'question_generation',
            GEN_MODEL_REQUEST_REJECTED,
            False,
        ),
        (
            httpx.HTTPStatusError(
                'provider failed',
                request=httpx.Request('POST', 'https://provider.invalid/v1'),
                response=httpx.Response(503, text='RAW_PROVIDER_MARKER'),
            ),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_UNAVAILABLE,
            True,
        ),
        (
            httpx.ConnectError('RAW_PROVIDER_MARKER'),
            'retrieving_coverage_evidence',
            'question_generation',
            GEN_MODEL_UNAVAILABLE,
            True,
        ),
        (
            RateLimitError('RAW_PROVIDER_MARKER'),
            'generating_questions',
            'question_generation',
            GEN_MODEL_RATE_LIMITED,
            True,
        ),
        (
            EmptyResponseError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_EMPTY_RESPONSE,
            True,
        ),
        (
            RefusalError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_REFUSED,
            False,
        ),
        (
            json.JSONDecodeError('RAW_PROVIDER_MARKER', '', 0),
            'generating_questions',
            'question_generation',
            GEN_MODEL_RESPONSE_INVALID,
            False,
        ),
        (
            KeyError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_MODEL_RESPONSE_INVALID,
            False,
        ),
        (
            ValueError('think-generation model returned empty content'),
            'generating_answers',
            'think_generation',
            GEN_MODEL_EMPTY_RESPONSE,
            True,
        ),
        (
            ValueError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_ANSWER_GENERATION_FAILED,
            False,
        ),
        (
            ValueError('RAW_PROVIDER_MARKER'),
            None,
            'queued',
            GEN_TASK_INVALID,
            False,
        ),
        (
            RuntimeError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_ANSWER_GENERATION_FAILED,
            False,
        ),
        (
            sqlite3.OperationalError('RAW_PROVIDER_MARKER'),
            'generating_answers',
            'answer_generation',
            GEN_SAMPLE_PERSISTENCE_FAILED,
            True,
        ),
    ],
)
def test_generation_failure_classification(
    error, stage, task_status, expected_code, expected_retryable
):
    diagnostic = classify_generation_failure(
        error, stage=stage, task_status=task_status, task_id=TASK_ID
    )

    assert diagnostic.code == expected_code
    assert diagnostic.retryable is expected_retryable
    assert 'RAW_PROVIDER_MARKER' not in diagnostic.public_message()
    assert public_generation_message(diagnostic.public_message()) == diagnostic.public_message()


@pytest.mark.parametrize(
    ('stop_reason', 'expected_code'),
    [
        ('no_verified_graph_evidence', GEN_NO_COVERAGE_EVIDENCE),
        ('no_usable_questions', GEN_NO_USABLE_QUESTIONS),
        ('no_supported_samples', GEN_NO_SUPPORTED_SAMPLES),
        ('synthetic-future-reason', GEN_INTERNAL_FAILED),
    ],
)
def test_failed_result_diagnostic_uses_stop_reason(stop_reason, expected_code):
    diagnostic = diagnostic_for_failed_result(stop_reason, task_id=TASK_ID)
    assert diagnostic.code == expected_code
    assert diagnostic.task_id == TASK_ID


def test_timeout_diagnostic_is_retryable_and_stage_scoped():
    diagnostic = make_generation_diagnostic(
        GEN_JOB_TIMEOUT, stage=STAGE_ANSWER_GENERATION, task_id=TASK_ID
    )
    assert diagnostic.retryable is True
    assert diagnostic.stage == STAGE_ANSWER_GENERATION
