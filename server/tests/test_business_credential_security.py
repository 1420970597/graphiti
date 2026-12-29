from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator, sha256_bytes
from fastapi import HTTPException
from pydantic import SecretStr

from graph_service import zep_graphiti
from graph_service.business import auth, documents_router, identity
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.documents_router import (
    PageEnrichmentJobsRequest,
    create_page_enrichment_job,
    enrich_document_page,
    ingest_document,
)
from graph_service.business.exports import new_export_manifest
from graph_service.business.generation import GenerationRequest
from graph_service.business.generation_diagnostics import (
    GEN_INTERNAL_FAILED,
    STAGE_UNKNOWN,
    make_generation_diagnostic,
)
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker
from graph_service.config import Settings

GENERATION_SECRET = 'unit-test-generation-credential'
EMBEDDING_SECRET = 'unit-test-embedding-credential'
NEO4J_SECRET = 'unit-test-neo4j-credential'
BOOTSTRAP_SECRET = 'unit-test-bootstrap-credential'


def _assert_no_credentials(serialized: str) -> None:
    assert GENERATION_SECRET not in serialized
    assert EMBEDDING_SECRET not in serialized
    assert NEO4J_SECRET not in serialized
    assert BOOTSTRAP_SECRET not in serialized


def _settings(**overrides) -> Settings:
    values = {
        'openai_api_key': GENERATION_SECRET,
        'openai_base_url': 'https://generation.invalid/v1',
        'model_name': 'generation-model',
        'embedding_model_id': 'embedding-model',
        'embedding_api_key': EMBEDDING_SECRET,
        'embedding_base_url': 'https://embedding.invalid/v1',
        'graphiti_embedding_model': 'local-embedding-model',
        'graphiti_embedding_cache_path': '/unused',
        'db_backend': 'neo4j',
        'business_graph_ingestion_state_path': None,
        'business_graph_ingestion_window': 1,
        'neo4j_uri': 'bolt://neo4j.invalid:7687',
        'neo4j_user': 'neo4j',
        'neo4j_password': NEO4J_SECRET,
        'falkordb_host': None,
        'falkordb_port': None,
        'falkordb_database': None,
        'business_auth_bootstrap_username': None,
        'business_auth_bootstrap_password': SecretStr(BOOTSTRAP_SECRET),
    }
    values.update(overrides)
    return Settings.model_construct(**values)


def _principal() -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='credential-test',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )


def _queued_payload(queue: SQLiteJobQueue, job_id) -> dict:
    job = queue.get(job_id)
    _assert_no_credentials(json.dumps(job.payload))
    stored_payload = queue._connection.execute(
        'SELECT payload FROM business_jobs WHERE job_id = ?', (str(job_id),)
    ).fetchone()['payload']
    _assert_no_credentials(stored_payload)
    return job.payload


def test_settings_load_llm_config_keys_separately_and_redact_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.setenv('OPENAI_API_KEY', 'legacy-alias-must-not-win')
    monkeypatch.setenv('LLM_BASE_URL', 'https://generation.invalid/v1')
    monkeypatch.setenv('LLM_MODEL_ID', 'generation-model')
    monkeypatch.setenv('EMBEDDING_API_KEY', EMBEDDING_SECRET)
    monkeypatch.setenv('EMBEDDING_BASE_URL', 'https://embedding.invalid/v1')
    monkeypatch.setenv('EMBEDDING_MODEL_ID', 'embedding-model')
    monkeypatch.setenv('NEO4J_PASSWORD', NEO4J_SECRET)
    monkeypatch.setenv('BUSINESS_AUTH_BOOTSTRAP_PASSWORD', BOOTSTRAP_SECRET)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.openai_api_key == GENERATION_SECRET
    assert settings.embedding_api_key == EMBEDDING_SECRET
    assert settings.openai_api_key != settings.embedding_api_key
    assert settings.neo4j_password == NEO4J_SECRET
    assert settings.business_auth_bootstrap_password is not None
    assert settings.business_auth_bootstrap_password.get_secret_value() == BOOTSTRAP_SECRET
    for serialized in (repr(settings), str(settings), settings.model_dump_json()):
        _assert_no_credentials(serialized)
    dumped = settings.model_dump(mode='json')
    _assert_no_credentials(json.dumps(dumped))
    serialized_dump = settings.model_dump_json()
    for key in (
        'openai_api_key',
        'embedding_api_key',
        'neo4j_password',
        'business_auth_bootstrap_password',
    ):
        assert key not in repr(settings)
        assert key not in str(settings)
        assert key not in serialized_dump
        assert key not in dumped


def test_graphiti_clients_keep_generation_and_embedding_credentials_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    class CaptureEmbedder:
        def __init__(self, **kwargs):
            captured['embedder'] = kwargs

    class CaptureLLMClient:
        def __init__(self, *, config, structured_output_mode):
            captured['generation'] = config

    class CaptureReranker:
        def __init__(self, *, config):
            captured.setdefault('rerankers', []).append(config)

    class CaptureTransport:
        def __init__(self, client):
            self.client = client

        def model(self, _model_id):
            return 'configured-model'

    class CaptureRuntime:
        def __init__(self, *, model):
            self.model = model

    class CaptureGraphiti:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(zep_graphiti, 'OpenAICompatibleEmbedder', CaptureEmbedder)
    monkeypatch.setattr(zep_graphiti, 'OpenAIGenericClient', CaptureLLMClient)
    monkeypatch.setattr(zep_graphiti, 'OpenAIRerankerClient', CaptureReranker)
    monkeypatch.setattr(zep_graphiti, 'LLMTransport', CaptureTransport)
    monkeypatch.setattr(zep_graphiti, 'LLMRuntime', CaptureRuntime)

    def capture_driver(**kwargs):
        captured['driver'] = kwargs
        return object()

    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', capture_driver)
    monkeypatch.setattr(zep_graphiti, 'ZepGraphiti', CaptureGraphiti)

    zep_graphiti._create_graphiti_client(
        _settings(business_database_path=str(tmp_path / 'business.db'))
    )

    assert captured['embedder']['api_key'] == EMBEDDING_SECRET
    assert captured['generation'].api_key == GENERATION_SECRET
    assert [config.api_key for config in captured['rerankers']] == [GENERATION_SECRET]
    assert captured['driver']['password'] == NEO4J_SECRET


def test_auth_bootstrap_consumer_retains_configured_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    class CaptureUserStore:
        def __init__(
            self,
            database_path,
            *,
            bootstrap_username=None,
            bootstrap_password=None,
            audit_repository=None,
        ):
            captured['database_path'] = database_path
            captured['bootstrap_username'] = bootstrap_username
            captured['bootstrap_password'] = bootstrap_password
            captured['audit_repository'] = audit_repository

    monkeypatch.setattr(
        identity,
        'get_settings',
        lambda: _settings(
            business_database_path=str(tmp_path / 'auth.db'),
            business_auth_bootstrap_username='credential-admin',
            business_auth_bootstrap_password=SecretStr(BOOTSTRAP_SECRET),
        ),
    )
    monkeypatch.setattr(identity, 'BusinessUserStore', CaptureUserStore)
    monkeypatch.setattr(identity, 'BusinessRepository', lambda _path: object())
    auth.get_business_user_store.cache_clear()
    try:
        auth.get_business_user_store()
    finally:
        auth.get_business_user_store.cache_clear()

    assert captured['bootstrap_username'] == 'credential-admin'
    assert captured['bootstrap_password'] == BOOTSTRAP_SECRET


@pytest.mark.asyncio
async def test_generation_job_snapshot_does_not_persist_credentials(tmp_path: Path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    queue = SQLiteJobQueue(':memory:')
    try:
        template = repository.create_template(
            ScenarioTemplateCreate(
                name='Credential snapshot scenario',
                initial_situation={'area': 'test-area'},
                forces=[{'unit': 'test-unit'}],
            )
        )
        repository.submit_template_for_review(template.template_id, 1, actor='test-admin')
        repository.review_template(template.template_id, 1, approved=True, actor='test-reviewer')
        repository.set_template_status(
            template.template_id, 1, TemplateStatus.PUBLISHED, actor='test-admin'
        )
        snapshot = repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='books-graph',
            )
        )
        task = repository.create_task(
            TaskCreate(
                task_type='dataset_generation',
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                graph_scope='books-graph',
            )
        )
        response = await generate_task_samples(
            task.task_id,
            GenerationRequest(
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                think_template='think',
                think_template_version='think-v1',
                answer_template='answer',
                answer_template_version='answer-v1',
            ),
            repository,
            _settings(),
            _principal(),
            queue,
        )
        payload = _queued_payload(queue, response.job_id)
        assert 'api_key' not in payload
        assert 'openai_api_key' not in payload
        assert 'embedding_api_key' not in payload
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_page_enrichment_job_snapshot_does_not_persist_credentials() -> None:
    document = SimpleNamespace(
        document_id='book-1',
        corpus_id='books',
        group_id='books-graph',
        source_format='pdf',
        ingest_status='not_started',
        page_count=1,
    )
    repository = SimpleNamespace(get=lambda _document_id: document)
    queue = SQLiteJobQueue(':memory:')
    try:
        response = await create_page_enrichment_job(
            'book-1',
            PageEnrichmentJobsRequest(page_numbers=[1]),
            cast(Any, repository),
            _principal(),
            _settings(),
            queue,
        )
        payload = _queued_payload(queue, response.job_id)
        assert 'api_key' not in payload
        assert 'openai_api_key' not in payload
        assert 'embedding_api_key' not in payload
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_ingestion_job_snapshot_does_not_persist_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk_text = 'Public source text for credential snapshot test.'
    chunk = DocumentChunk(
        chunk_id='books:book-1:0',
        document_id='book-1',
        corpus_id='books',
        group_id='books-graph',
        text=chunk_text,
        page_start=1,
        page_end=1,
        source_locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
        sequence=0,
        text_sha256=sha256_bytes(chunk_text.encode()),
        parser_version='parser-v1',
    )
    document = SimpleNamespace(
        document_id='book-1',
        corpus_id='books',
        group_id='books-graph',
        file_sha256='a' * 64,
        parser_version='parser-v1',
        chunking_strategy_version='recursive-boundaries-v2',
        chunk_min_characters=0,
        chunk_max_characters=4_000,
        chunk_overlap_characters=400,
        page_count=1,
        pages=[],
        source_blocks=[],
        chunks=[chunk],
    )
    extraction_snapshot = {'version': None, 'sha256': 'profile-hash', 'profile': None}
    repository = SimpleNamespace(
        get=lambda _document_id: document,
        get_graph_extraction_profile_snapshot=lambda _scope: extraction_snapshot,
        claim_graph_extraction_profile=lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        documents_router,
        '_summary',
        lambda _document: SimpleNamespace(
            integrity_report=SimpleNamespace(structure_complete=True, missing_pages=[]),
            unresolved_pages=[],
        ),
    )
    queue = SQLiteJobQueue(':memory:')
    try:
        response = await ingest_document(
            'book-1',
            cast(Any, repository),
            _principal(),
            _settings(),
            queue,
            allow_unresolved_pages=False,
        )
        payload = _queued_payload(queue, response.job_id)
        assert 'api_key' not in payload
        assert 'openai_api_key' not in payload
        assert 'embedding_api_key' not in payload
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_logs_and_job_errors_exclude_provider_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = SimpleNamespace(
        get_task=lambda _task_id: None,
        reconcile_generation_task=lambda *_args, **_kwargs: None,
    )
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=cast(Any, repository),
        document_store=cast(Any, object()),
        settings=SimpleNamespace(business_worker_concurrency=1),
        worker_id='credential-test-worker',
    )

    async def fail_with_provider_detail(_job, _cancelled, _watch):
        raise RuntimeError(
            f'provider echoed {GENERATION_SECRET}, {EMBEDDING_SECRET}, '
            f'{NEO4J_SECRET}, and {BOOTSTRAP_SECRET}'
        )

    monkeypatch.setattr(worker, '_dispatch', fail_with_provider_detail)
    task_id = uuid4()
    job = queue.enqueue('dataset_generation', {'task_id': str(task_id)})
    try:
        with caplog.at_level('WARNING'):
            assert await worker.run_once() is True

        _assert_no_credentials(caplog.text)
        persisted = queue.get(job.job_id)
        _assert_no_credentials(persisted.error or '')
        assert (
            persisted.error
            == make_generation_diagnostic(
                GEN_INTERNAL_FAILED,
                stage=STAGE_UNKNOWN,
                task_id=str(task_id),
            ).public_message()
        )
        assert 'provider echoed' not in (persisted.error or '')
    finally:
        queue.close()


@pytest.mark.parametrize('error_kind', ['http_exception', 'value_error'])
@pytest.mark.asyncio
async def test_worker_redacts_credentials_from_public_passthrough_errors(
    error_kind: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue = SQLiteJobQueue(':memory:')
    task_id = uuid4()
    task = SimpleNamespace(task_id=task_id, status=TaskStatus.QUEUED, progress=0)
    task_updates = []
    repository = SimpleNamespace(
        get_task=lambda received_task_id: task if received_task_id == task_id else None,
        reconcile_generation_task=lambda received_task_id, **kwargs: task_updates.append(
            (received_task_id, kwargs)
        ),
    )
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=cast(Any, repository),
        document_store=cast(Any, object()),
        settings=_settings(),
        worker_id='credential-test-worker',
    )

    async def fail_with_provider_detail(_job, _cancelled, _watch):
        detail = (
            f'provider echoed {GENERATION_SECRET}, {EMBEDDING_SECRET}, '
            f'{NEO4J_SECRET}, and {BOOTSTRAP_SECRET}'
        )
        if error_kind == 'http_exception':
            raise HTTPException(status_code=502, detail=detail)
        raise ValueError(detail)

    monkeypatch.setattr(worker, '_dispatch', fail_with_provider_detail)
    job = queue.enqueue('dataset_generation', {'task_id': str(task_id)}, max_attempts=1)
    try:
        with caplog.at_level('WARNING'):
            assert await worker.run_once() is True

        _assert_no_credentials(caplog.text)
        persisted = queue.get(job.job_id)
        _assert_no_credentials(persisted.error or '')
        assert task_updates
        _assert_no_credentials(str(task_updates))
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_page_enrichment_api_error_excludes_provider_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = PageContent(document_id='book-1', page_number=1, image_status='unresolved')
    document = SimpleNamespace(
        document_id='book-1',
        corpus_id='books',
        group_id='books-graph',
        source_format='pdf',
        ingest_status='not_started',
        page_count=1,
        pages=[page],
        file_sha256=sha256_bytes(b'pdf'),
        parser_version='test-parser-v1',
    )
    repository = SimpleNamespace(
        get=lambda _document_id: document,
        read_pdf=lambda _document_id: b'pdf',
        update_page=lambda **_kwargs: None,
    )

    @asynccontextmanager
    async def hold_lease(_ticket):
        yield

    admission = SimpleNamespace(
        admit=lambda **_kwargs: SimpleNamespace(
            admission_id='admission-1', lease_token='lease-1', idempotency_key=None
        ),
        fail=lambda _ticket: True,
        complete=lambda _ticket, **_kwargs: True,
        hold_lease=hold_lease,
    )

    class Parser:
        def render_page(self, _pdf, _page_number):
            return 'source text', b'png', False

    enrich_calls = 0

    class FailingEnricher:
        def __init__(self, **_kwargs):
            pass

        def enrich(self, **_kwargs):
            nonlocal enrich_calls
            enrich_calls += 1
            raise RuntimeError(f'provider echoed {GENERATION_SECRET}')

    monkeypatch.setattr(documents_router, 'get_settings', lambda: _settings())
    monkeypatch.setattr(documents_router, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router, 'OpenAICompatiblePageEnricher', FailingEnricher)

    with pytest.raises(HTTPException) as caught:
        await enrich_document_page(
            'book-1', 1, cast(Any, repository), _principal(), cast(Any, admission)
        )

    assert caught.value.status_code == 502
    assert enrich_calls == 1
    _assert_no_credentials(str(caught.value.detail))


def test_export_manifest_excludes_provider_credentials_and_connection_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', GENERATION_SECRET)
    monkeypatch.setenv('EMBEDDING_API_KEY', EMBEDDING_SECRET)

    manifest = new_export_manifest(
        actor='exporter',
        format='alpaca',
        schema_version='alpaca.single-turn.v1',
        sample_ids=['sample-1'],
        filters={'status': 'approved'},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
        source_document_ids={'book-1'},
        source_document_versions=[],
        scenario_snapshot_versions=set(),
        scenario_snapshot_hashes=[],
        template_versions=set(),
        code_version='test',
        validation={'passed': True},
        file_name='dataset.jsonl',
        media_type='application/x-ndjson',
        content=b'{}\n',
    )

    serialized = manifest.model_dump_json()
    _assert_no_credentials(serialized)
    for key in ('api_key', 'openai_api_key', 'embedding_api_key', 'base_url'):
        assert key not in serialized
