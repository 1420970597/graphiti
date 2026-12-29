from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, SecretStr, ValidationError
from starlette.requests import Request

from graph_service import business_app as business_app_module
from graph_service.business.exports import new_export_manifest
from graph_service.business.jobs import JobStatus
from graph_service.business.secret_provider import (
    ENVIRONMENT_SECRET_PROVIDER,
    SECRET_PROVIDER_SCHEMA_VERSION,
    SECRET_ROTATION_SCHEMA_VERSION,
    UNSUPPORTED_SECRET_PROVIDER_ERROR,
    EnvironmentSecretProvider,
    SecretProviderSnapshot,
    SecretProviderUnsupportedError,
    SecretRedactionFilter,
    configured_secret_values,
    environment_secret_provider,
    redacting_logger,
    secret_debug_snapshot,
)
from graph_service.business.worker import BusinessJobWorker
from graph_service.config import Settings

GENERATION_SECRET = 'unit-test-generation-secret-value'
EMBEDDING_SECRET = 'unit-test-embedding-secret-value'
NEO4J_SECRET = 'unit-test-neo4j-secret-value'
BOOTSTRAP_SECRET = 'unit-test-bootstrap-secret-value'


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        'openai_api_key': GENERATION_SECRET,
        'openai_base_url': 'https://generation.invalid/v1',
        'model_name': 'generation-model',
        'embedding_model_id': 'embedding-model',
        'embedding_api_key': EMBEDDING_SECRET,
        'embedding_base_url': 'https://embedding.invalid/v1',
        'neo4j_password': NEO4J_SECRET,
        'business_auth_bootstrap_password': SecretStr(BOOTSTRAP_SECRET),
        'business_secret_provider': ENVIRONMENT_SECRET_PROVIDER,
        'business_secret_rotation_id': 'rotation-2026-12',
    }
    values.update(overrides)
    return Settings.model_construct(**values)


def _assert_no_secret_values(text: str) -> None:
    for secret in (
        GENERATION_SECRET,
        EMBEDDING_SECRET,
        NEO4J_SECRET,
        BOOTSTRAP_SECRET,
    ):
        assert secret not in text


def test_settings_and_provider_metadata_exclude_secret_values() -> None:
    settings = _settings()

    assert settings.safe_snapshot() == settings.configuration_snapshot()
    for serialized in (
        repr(settings),
        str(settings),
        settings.model_dump_json(),
        json.dumps(settings.safe_snapshot()),
    ):
        _assert_no_secret_values(serialized)

    snapshot = environment_secret_provider(settings).snapshot()
    assert isinstance(snapshot, SecretProviderSnapshot)
    assert snapshot.provider_version == SECRET_PROVIDER_SCHEMA_VERSION
    assert snapshot.rotation_version == SECRET_ROTATION_SCHEMA_VERSION
    assert snapshot.provider == ENVIRONMENT_SECRET_PROVIDER
    assert snapshot.rotation_id == 'rotation-2026-12'
    assert snapshot.revision == 0
    assert snapshot.configured == (
        'business_auth_bootstrap_password',
        'embedding_api_key',
        'neo4j_password',
        'openai_api_key',
    )
    serialized_snapshot = json.dumps(snapshot.model_dump(mode='json'))
    _assert_no_secret_values(serialized_snapshot)
    _assert_no_secret_values(json.dumps(secret_debug_snapshot(settings)))
    redaction_values = configured_secret_values(settings)
    assert set(redaction_values) >= {
        GENERATION_SECRET,
        EMBEDDING_SECRET,
        NEO4J_SECRET,
        BOOTSTRAP_SECRET,
    }
    assert 'rotation-2026-12' not in redaction_values
    assert ENVIRONMENT_SECRET_PROVIDER not in redaction_values
    assert GENERATION_SECRET not in json.dumps(secret_debug_snapshot(settings))


def test_environment_provider_loads_and_rotates_without_vault_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.setenv('OPENAI_API_KEY', 'legacy-key-must-not-win')
    monkeypatch.setenv('EMBEDDING_API_KEY', EMBEDDING_SECRET)
    monkeypatch.setenv('NEO4J_PASSWORD', NEO4J_SECRET)
    monkeypatch.setenv('BUSINESS_AUTH_BOOTSTRAP_PASSWORD', BOOTSTRAP_SECRET)
    monkeypatch.delenv('BUSINESS_SECRET_PROVIDER', raising=False)

    provider = environment_secret_provider()
    assert provider.openai_api_key() == GENERATION_SECRET
    assert provider.embedding_api_key() == EMBEDDING_SECRET
    assert provider.neo4j_password() == NEO4J_SECRET
    assert provider.bootstrap_password() == BOOTSTRAP_SECRET
    assert provider.redact(f'failed with {GENERATION_SECRET}') == 'failed with [redacted]'

    old_secret = GENERATION_SECRET
    new_settings = _settings(
        openai_api_key='rotated-generation-secret',
        business_secret_rotation_id='rotation-next',
    )
    rotated = provider.rotate(new_settings, rotation_id='rotation-next')
    assert rotated.openai_api_key() == 'rotated-generation-secret'
    assert rotated.snapshot().revision == 1
    assert rotated.snapshot().rotation_id == 'rotation-next'
    assert old_secret not in json.dumps(rotated.snapshot().model_dump(mode='json'))
    assert old_secret not in rotated.redact(f'still mentions {old_secret}')
    assert rotated.redact(f'still mentions {old_secret}') == 'still mentions [redacted]'

    with pytest.raises(SecretProviderUnsupportedError) as unsupported:
        EnvironmentSecretProvider(SimpleNamespace(business_secret_provider='vault.v99'))
    assert str(unsupported.value) == UNSUPPORTED_SECRET_PROVIDER_ERROR
    assert 'vault.v99' not in str(unsupported.value)


def test_settings_reject_unsupported_secret_provider_and_unsafe_rotation_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.setenv('BUSINESS_SECRET_PROVIDER', 'vault.v99')
    with pytest.raises(ValidationError) as provider_error:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert 'unsupported secret provider' in str(provider_error.value)

    monkeypatch.setenv('BUSINESS_SECRET_PROVIDER', ENVIRONMENT_SECRET_PROVIDER)
    monkeypatch.setenv('BUSINESS_SECRET_ROTATION_ID', f'bad label {GENERATION_SECRET}')
    with pytest.raises(ValidationError) as rotation_error:
        Settings(_env_file=None)  # type: ignore[call-arg]
    message = rotation_error.value.errors()[0]['msg']
    assert 'business_secret_rotation_id must be 1-64 safe identifier characters' in message
    assert GENERATION_SECRET not in message


def test_redaction_filter_scrubs_log_messages_and_exception_tracebacks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings()
    logger = logging.getLogger('test.business.secret_redaction_filter')
    logger.setLevel(logging.ERROR)
    logger.propagate = True
    logger.addFilter(SecretRedactionFilter(settings=settings))
    try:
        with caplog.at_level(logging.ERROR):
            logger.error('provider echoed %s', GENERATION_SECRET)
            try:
                raise RuntimeError(f'provider echoed {EMBEDDING_SECRET}')
            except RuntimeError:
                logger.exception('ingest failed')
        _assert_no_secret_values(caplog.text)
        assert '[redacted]' in caplog.text
    finally:
        logger.filters.clear()


def test_redacting_logger_applies_filter_once() -> None:
    logger = redacting_logger('test.business.redacting_logger_once')
    redacting_logger('test.business.redacting_logger_once')
    assert sum(isinstance(item, SecretRedactionFilter) for item in logger.filters) == 1


@pytest.mark.asyncio
async def test_validation_and_http_error_responses_redact_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.delenv('BUSINESS_SECRET_PROVIDER', raising=False)

    class LoginBody(BaseModel):
        username: str
        password: str = Field(min_length=1, max_length=8)

    with pytest.raises(ValidationError) as login_error:
        LoginBody(username='user', password='credential-value-too-long')
    login_exc = RequestValidationError(login_error.value.errors())
    scope = {
        'type': 'http',
        'method': 'POST',
        'path': '/api/v1/auth/login',
        'headers': [],
        'query_string': b'',
        'scheme': 'http',
        'server': ('test', 80),
        'client': ('test', 123),
    }
    login_response = await business_app_module.bounded_business_validation_error(
        Request(scope), login_exc
    )
    assert login_response.status_code == 422
    assert b'credential-value-too-long' not in login_response.body
    assert b'invalid login request' in login_response.body

    class UserBody(BaseModel):
        username: str
        password: str = Field(min_length=12)

    with pytest.raises(ValidationError) as user_error:
        UserBody(username='user', password='bad-secret')
    user_exc = RequestValidationError(user_error.value.errors())
    user_scope = {**scope, 'path': '/api/v1/users'}
    user_response = await business_app_module.bounded_business_validation_error(
        Request(user_scope), user_exc
    )
    assert user_response.status_code == 422
    assert b'bad-secret' not in user_response.body
    decoded = json.loads(cast(bytes, user_response.body))
    for entry in decoded['detail']:
        assert 'input' not in entry
        assert 'ctx' not in entry

    http_response = await business_app_module.sanitized_business_http_error(
        cast(Any, None),
        HTTPException(status_code=502, detail=f'provider echoed {GENERATION_SECRET}'),
    )
    assert http_response.status_code == 502
    assert GENERATION_SECRET.encode() not in http_response.body
    assert b'[redacted]' in http_response.body


@pytest.mark.asyncio
async def test_unhandled_business_error_logs_only_safe_type_and_fixed_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failing_app(_scope: Any, _receive: Any, _send: Any) -> None:
        raise RuntimeError(f'provider echoed {GENERATION_SECRET}')

    middleware = business_app_module.BusinessAPIResponseHeadersMiddleware(failing_app)
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def receive() -> dict[str, Any]:
        return {'type': 'http.request'}

    scope = {
        'type': 'http',
        'method': 'GET',
        'path': '/api/v1/unhandled',
        'headers': [],
    }
    with caplog.at_level(logging.WARNING):
        await middleware(cast(Any, scope), cast(Any, receive), cast(Any, send))

    body = b''.join(message.get('body', b'') for message in sent)
    assert body == b'Internal Server Error'
    _assert_no_secret_values(body.decode())
    _assert_no_secret_values(caplog.text)
    assert 'RuntimeError' in caplog.text


def test_export_manifest_redacts_configured_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.setenv('EMBEDDING_API_KEY', EMBEDDING_SECRET)
    monkeypatch.delenv('BUSINESS_SECRET_PROVIDER', raising=False)

    manifest = new_export_manifest(
        actor='exporter',
        format='alpaca',
        schema_version='alpaca.single-turn.v4',
        sample_ids=['sample-1'],
        filters={
            'status': 'approved',
            'instruction': f'include {GENERATION_SECRET} and {EMBEDDING_SECRET}',
            'api_key': GENERATION_SECRET,
        },
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
        source_document_ids={'book-1'},
        source_document_versions=[{'document_id': 'book-1', 'note': f'leaked {EMBEDDING_SECRET}'}],
        scenario_snapshot_versions=set(),
        scenario_snapshot_hashes=[],
        template_versions=set(),
        code_version='test',
        validation={'passed': True, 'detail': f'provider echo {GENERATION_SECRET}'},
        file_name='dataset.jsonl',
        media_type='application/x-ndjson',
        content=b'{}\n',
    )

    serialized = manifest.model_dump_json()
    _assert_no_secret_values(serialized)
    assert '[redacted]' in manifest.filters['instruction']
    assert manifest.filters['api_key'] == '[redacted]'
    assert manifest.validation['detail'] == 'provider echo [redacted]'
    assert manifest.source_document_versions[0]['note'] == 'leaked [redacted]'


def test_worker_rotation_boundary_updates_credentials_and_snapshot() -> None:
    worker = BusinessJobWorker(
        queue=cast(Any, None),
        business_repository=cast(Any, None),
        document_store=cast(Any, None),
        settings=_settings(),
        worker_id='secret-rotation-test',
    )
    initial = worker.secret_provider_snapshot()
    assert initial.revision == 0
    assert initial.provider_version == SECRET_PROVIDER_SCHEMA_VERSION

    rotated_settings = _settings(
        openai_api_key='worker-rotated-generation-secret',
        business_secret_rotation_id='rotation-worker-2',
    )
    rotated = worker.rotate_credentials(rotated_settings, rotation_id='rotation-worker-2')
    assert rotated.revision == 1
    assert rotated.rotation_id == 'rotation-worker-2'
    assert worker.secret_provider.openai_api_key() == 'worker-rotated-generation-secret'
    _assert_no_secret_values(json.dumps(rotated.model_dump(mode='json')))


def test_worker_reconciliation_failure_log_does_not_echo_exception_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeQueue:
        def list_unreconciled_terminal_jobs(self) -> list[Any]:
            return [SimpleNamespace(job_id='job-1', status=JobStatus.FAILED)]

        def mark_domain_reconciled(self, _job_id: str) -> None:
            raise RuntimeError('must not be reached')

    worker = BusinessJobWorker(
        queue=cast(Any, FakeQueue()),
        business_repository=cast(Any, None),
        document_store=cast(Any, None),
        settings=cast(Any, SimpleNamespace()),
        worker_id='secret-reconcile-test',
    )

    def fail_sync(_job: Any) -> None:
        raise RuntimeError(f'provider echoed {GENERATION_SECRET}')

    worker._sync_failed_job = fail_sync  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        worker._reconcile_terminal_jobs()
    _assert_no_secret_values(caplog.text)
    assert 'RuntimeError' in caplog.text
