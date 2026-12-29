from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    DocumentChunk,
    DocumentManifest,
    EvidenceRef,
    PageContent,
    SourceLocator,
    sha256_bytes,
)
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import (
    get_document_store,
)
from graph_service.business.documents_router import (
    router as documents_router,
)
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.generation import DatasetSampleRepository, GenerationService
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
)
from graph_service.business.generation_router import (
    router as generation_router,
)
from graph_service.business.graph_corrections import save_correction
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import (
    _get_document_store,
    get_job_queue,
)
from graph_service.business.jobs_router import (
    router as jobs_router,
)
from graph_service.business.model_admission import content_digest
from graph_service.business.models import ScenarioTemplateCreate, TemplateStatus
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import (
    get_business_repository,
)
from graph_service.business.router import (
    router as business_router,
)
from graph_service.zep_graphiti import get_graphiti

CORPUS_A = 'synthetic-corpus-a'
CORPUS_B = 'synthetic-corpus-b'
GRAPH_A = 'synthetic-graph-a'
GRAPH_B = 'synthetic-graph-b'
SCENARIO_ID = str(uuid4())


def _save_document(
    store: DocumentStore,
    *,
    document_id: str,
    corpus_id: str = CORPUS_A,
    group_id: str = GRAPH_A,
    title: str = 'Synthetic source',
    text: str | None = None,
) -> StoredDocument:
    content = text or f'Synthetic evidence text for {document_id}.'
    page = PageContent(document_id=document_id, page_number=1, text=content)
    chunk = DocumentChunk(
        chunk_id=f'{corpus_id}:{document_id}:0',
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        text=content,
        page_start=1,
        page_end=1,
        source_locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
        sequence=0,
        text_sha256=sha256_bytes(content.encode()),
        parser_version='synthetic-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    manifest = DocumentManifest(
        document_id=document_id,
        file_name=f'{document_id}.pdf',
        file_sha256=sha256_bytes(f'file:{document_id}'.encode()),
        title=title,
        parser_version='synthetic-parser-v1',
        page_count=1,
        status='parsed',
    )
    document = StoredDocument(
        **manifest.model_dump(),
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=f'{document_id}.pdf',
        pages=[page],
        chunks=[chunk],
    )
    saved, created = store.save(document)
    assert created
    completed = store.set_ingest_status(document_id, 'completed')
    assert completed is not None
    return completed


def _episode_reference(document: StoredDocument) -> EvidenceRef:
    chunk = document.chunks[0]
    return EvidenceRef(
        kind='episode',
        source_id=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}')),
        document_id=document.document_id,
        source_title=document.title or document.file_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        source_locators=chunk.source_locators,
        excerpt=chunk.text[:10_000],
        file_sha256=document.file_sha256,
        chunk_id=chunk.chunk_id,
        chunk_sha256=chunk.text_sha256,
        parser_version=chunk.parser_version,
        chunking_strategy_version=chunk.chunking_strategy_version,
        enrichment_model_ids=chunk.enrichment_model_ids,
    )


def _sample(
    *,
    sample_id: str,
    documents: list[StoredDocument],
    graph_scope: str,
    question: str = 'Synthetic question?',
    coverage_units: list[str] | None = None,
) -> DatasetSample:
    return DatasetSample(
        sample_id=sample_id,
        task_id='synthetic-task',
        scenario_id=SCENARIO_ID,
        scenario_version='1',
        question=question,
        answer='Synthetic grounded answer.',
        evidence=[_episode_reference(document) for document in documents],
        coverage_units=coverage_units or [],
        status=DatasetStatus.APPROVED,
        provenance=GenerationProvenance(
            graph_version='evidence-sha256:synthetic',
            scenario_snapshot_id=f'{SCENARIO_ID}:1',
            model_id='synthetic-model',
            prompt_version='synthetic-prompt-v1',
            generator_version='synthetic-generator-v1',
            schema_version='dataset.sample.v1',
        ),
        metadata={'graph_scope': graph_scope},
    )


def _export_manifest(
    *,
    graph_scopes: set[str],
    corpus_ids: set[str],
    sample_id: str,
):
    content = f'{{"instruction":"q","output":"{sample_id}"}}\n'.encode()
    return (
        new_export_manifest(
            actor='synthetic-exporter',
            format='alpaca',
            schema_version='alpaca.single-turn.v3',
            sample_ids=[sample_id],
            filters={'status': 'approved'},
            graph_scopes=graph_scopes,
            corpus_ids=corpus_ids,
            source_document_ids={'synthetic-document'},
            source_document_versions=[],
            scenario_snapshot_versions=set(),
            scenario_snapshot_hashes=[],
            template_versions=set(),
            code_version='synthetic-version',
            validation={'passed': True},
            file_name='dataset.jsonl',
            media_type='application/x-ndjson',
            content=content,
        ),
        content,
    )


def _raw_sample_insert(
    repository: BusinessRepository,
    *,
    sample_id: str,
    task_id: str = 'synthetic-task',
    status: str = 'approved',
    payload: str,
    created_at: str,
) -> None:
    repository._connection.execute(
        'INSERT INTO dataset_samples '
        '(sample_id, task_id, status, payload, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (sample_id, task_id, status, payload, created_at, created_at),
    )
    repository._connection.commit()


class SyntheticApi:
    def __init__(
        self,
        *,
        client: AsyncClient,
        repository: BusinessRepository,
        documents: DocumentStore,
        queue: SQLiteJobQueue,
        state: SimpleNamespace,
    ) -> None:
        self.client = client
        self.repository = repository
        self.documents = documents
        self.queue = queue
        self.principal = state.principal
        self._state = state

    def as_principal(self, principal: BusinessPrincipal) -> None:
        self.principal = principal
        self._state.principal = principal


@asynccontextmanager
async def _open_synthetic_api(
    tmp_path, *, document_database_path: str | None = None
) -> AsyncIterator[SyntheticApi]:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(document_database_path or database_path, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database_path)
    state = SimpleNamespace(
        principal=BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    api = FastAPI()
    api.include_router(business_router)
    api.include_router(documents_router)
    api.include_router(generation_router)
    api.include_router(jobs_router)
    api.dependency_overrides[get_business_principal] = lambda: state.principal
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_document_store] = lambda: documents
    api.dependency_overrides[_get_document_store] = lambda: documents
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_dataset_sample_repository] = lambda: DatasetSampleRepository(
        repository
    )
    api.dependency_overrides[get_graphiti] = lambda: SimpleNamespace()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=api), base_url='http://synthetic.test'
        ) as client:
            yield SyntheticApi(
                client=client,
                repository=repository,
                documents=documents,
                queue=queue,
                state=state,
            )
    finally:
        queue.close()
        documents.close()
        repository.close()


@pytest_asyncio.fixture
async def synthetic_api(tmp_path) -> AsyncIterator[SyntheticApi]:
    async with _open_synthetic_api(tmp_path) as api:
        yield api


@pytest_asyncio.fixture
async def separate_document_api(tmp_path) -> AsyncIterator[SyntheticApi]:
    async with _open_synthetic_api(
        tmp_path, document_database_path=str(tmp_path / 'documents.db')
    ) as api:
        yield api


def _restricted_principal(
    *,
    graph_scopes: set[str] | None = None,
    corpus_ids: set[str] | None = None,
    roles: set[BusinessRole] | None = None,
) -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='synthetic-preparer',
        roles=roles or {BusinessRole.DATA_PREPARER},
        graph_scopes={GRAPH_A} if graph_scopes is None else graph_scopes,
        corpus_ids={CORPUS_A} if corpus_ids is None else corpus_ids,
    )


@pytest.mark.asyncio
async def test_document_list_sql_scope_summary_projection_and_malformed_rows(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible = _save_document(
        synthetic_api.documents, document_id='document-visible', title='Visible summary'
    )
    hidden = _save_document(
        synthetic_api.documents,
        document_id='document-hidden',
        corpus_id=CORPUS_B,
        group_id=GRAPH_B,
    )
    # Legacy rows can omit newer optional fields and integrity reports.
    legacy_payload = json.loads(
        synthetic_api.repository._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            (visible.document_id,),
        ).fetchone()['payload']
    )
    legacy_payload.pop('integrity_report')
    legacy_payload.pop('source_blocks', None)
    legacy_payload.pop('author', None)
    legacy_payload['ingestion_note'] = 'ignored'
    synthetic_api.documents._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(legacy_payload), visible.document_id),
    )
    # These rows are outside the caller's scopes and must not be parsed by SQLite JSON or
    # hydrated as Pydantic models while listing documents.
    for document_id, corpus_id, group_id, payload in (
        ('malformed-both', CORPUS_B, GRAPH_B, '{' + 'x' * 4096),
        ('malformed-corpus', CORPUS_B, GRAPH_A, 'not-json' + 'y' * 4096),
        ('malformed-graph', CORPUS_A, GRAPH_B, 'not-json' + 'z' * 4096),
    ):
        synthetic_api.documents._connection.execute(
            'INSERT INTO business_documents '
            '(document_id, corpus_id, group_id, file_sha256, payload, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?)',
            (
                document_id,
                corpus_id,
                group_id,
                sha256_bytes(document_id.encode()),
                payload,
                '2026-01-01T00:00:00+00:00',
            ),
        )
    synthetic_api.documents._connection.commit()

    hydrated: list[object] = []
    original_validate = StoredDocument.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(payload)
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        StoredDocument, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    response = await synthetic_api.client.get('/api/v1/documents')
    assert response.status_code == 200, response.text
    assert [item['document_id'] for item in response.json()] == [visible.document_id]
    summary = response.json()[0]
    assert summary['title'] == 'Visible summary'
    assert summary['author'] == ''
    assert summary['source_block_count'] == 0
    assert summary['integrity_report']['declared_page_count_verified'] is False
    assert summary['integrity_report']['structure_complete'] is True
    assert hydrated == []

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/documents')
    assert empty.status_code == 200
    assert empty.json() == []
    assert hydrated == []

    synthetic_api.documents._connection.execute(
        "DELETE FROM business_documents WHERE document_id LIKE 'malformed-%'"
    )
    synthetic_api.documents._connection.commit()
    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    filtered = await synthetic_api.client.get('/api/v1/documents', params={'corpus_id': CORPUS_A})
    assert filtered.status_code == 200, filtered.text
    assert [item['document_id'] for item in filtered.json()] == [visible.document_id]
    assert hydrated == []
    admin_list = await synthetic_api.client.get('/api/v1/documents')
    assert admin_list.status_code == 200, admin_list.text
    assert {item['document_id'] for item in admin_list.json()} == {
        visible.document_id,
        hidden.document_id,
    }
    admin_ids = [item['document_id'] for item in admin_list.json()]
    first_page = await synthetic_api.client.get('/api/v1/documents', params={'limit': 1})
    second_page = await synthetic_api.client.get(
        '/api/v1/documents', params={'limit': 1, 'offset': 1}
    )
    assert first_page.status_code == 200
    assert second_page.status_code == 200
    assert [item['document_id'] for item in first_page.json()] == admin_ids[:1]
    assert [item['document_id'] for item in second_page.json()] == admin_ids[1:2]
    assert hydrated == []


@pytest.mark.asyncio
async def test_sample_list_and_export_preview_push_scope_filters_into_sql(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible_document = _save_document(
        synthetic_api.documents, document_id='sample-visible-document'
    )
    other_corpus_document = _save_document(
        synthetic_api.documents,
        document_id='sample-other-corpus-document',
        corpus_id=CORPUS_B,
    )
    other_graph_document = _save_document(
        synthetic_api.documents,
        document_id='sample-other-graph-document',
        corpus_id=CORPUS_A,
        group_id=GRAPH_B,
    )
    visible = _sample(
        sample_id='sample-visible',
        documents=[visible_document],
        graph_scope=GRAPH_A,
        coverage_units=['synthetic-goal'],
    )
    other_corpus = _sample(
        sample_id='sample-other-corpus',
        documents=[other_corpus_document],
        graph_scope=GRAPH_A,
    )
    mixed = _sample(
        sample_id='sample-mixed',
        documents=[visible_document, other_corpus_document],
        graph_scope=GRAPH_A,
    )
    other_graph = _sample(
        sample_id='sample-other-graph',
        documents=[other_graph_document],
        graph_scope=GRAPH_B,
        question='SENSITIVE-OUT-OF-SCOPE-PAYLOAD',
    )
    samples = DatasetSampleRepository(synthetic_api.repository)
    samples.create_many([visible, other_corpus, mixed, other_graph])
    huge_marker = 'LARGE-UNAUTHORIZED-SAMPLE-MARKER-' + 'q' * 200_000
    large_unauthorized = _sample(
        sample_id='sample-large-other-graph',
        documents=[other_graph_document],
        graph_scope=GRAPH_B,
        question=huge_marker,
    )
    samples.create_many([large_unauthorized])
    malformed_payload = '{"broken":' + 'm' * 50_000
    _raw_sample_insert(
        synthetic_api.repository,
        sample_id='sample-malformed',
        payload=malformed_payload,
        created_at='2020-01-01T00:00:00+00:00',
    )

    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    listed = await synthetic_api.client.get('/api/v1/samples')
    assert listed.status_code == 200, listed.text
    assert [item['sample_id'] for item in listed.json()] == ['sample-visible']
    assert all('SENSITIVE' not in payload for payload in hydrated)
    assert all('LARGE-UNAUTHORIZED' not in payload for payload in hydrated)
    assert all('m' * 20 not in payload for payload in hydrated)

    preview = await synthetic_api.client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': 'synthetic-task',
            'sample_ids': [
                'sample-visible',
                'sample-other-corpus',
                'sample-mixed',
                'sample-other-graph',
                'sample-large-other-graph',
                'sample-malformed',
            ],
            'scenario_id': SCENARIO_ID,
            'scenario_snapshot_version': 1,
            'coverage_units': ['synthetic-goal'],
            'corpus_ids': [CORPUS_A],
            'graph_scopes': [GRAPH_A],
        },
    )
    assert preview.status_code == 200, preview.text
    preview_payload = preview.json()
    assert preview_payload['matching_approved_sample_count'] == 1
    assert 'sample-visible' in preview.text
    for hidden_id in (
        'sample-other-corpus',
        'sample-mixed',
        'sample-other-graph',
        'sample-large-other-graph',
        'sample-malformed',
    ):
        assert hidden_id not in preview.text
    assert all('LARGE-UNAUTHORIZED' not in payload for payload in hydrated)
    assert all('m' * 20 not in payload for payload in hydrated)

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/samples')
    assert empty.status_code == 200
    assert empty.json() == []

    synthetic_api.as_principal(
        BusinessPrincipal(
            subject='synthetic-admin',
            roles={BusinessRole.SYSTEM_ADMIN},
            graph_scopes={GRAPH_A, GRAPH_B},
            corpus_ids={CORPUS_A, CORPUS_B},
        )
    )
    admin_list = await synthetic_api.client.get('/api/v1/samples')
    assert admin_list.status_code == 200, admin_list.text
    assert {item['sample_id'] for item in admin_list.json()} == {
        'sample-visible',
        'sample-other-corpus',
        'sample-mixed',
        'sample-other-graph',
        'sample-large-other-graph',
    }


@pytest.mark.asyncio
async def test_export_list_filters_visibility_before_pagination(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    exports = DatasetExportRepository(synthetic_api.repository)
    visible_one_manifest, visible_one_content = _export_manifest(
        graph_scopes={GRAPH_A}, corpus_ids={CORPUS_A}, sample_id='export-visible-1'
    )
    visible_two_manifest, visible_two_content = _export_manifest(
        graph_scopes={GRAPH_A}, corpus_ids={CORPUS_A}, sample_id='export-visible-2'
    )
    other_corpus_manifest, other_corpus_content = _export_manifest(
        graph_scopes={GRAPH_A}, corpus_ids={CORPUS_B}, sample_id='export-other-corpus'
    )
    mixed_manifest, mixed_content = _export_manifest(
        graph_scopes={GRAPH_A, GRAPH_B}, corpus_ids={CORPUS_A}, sample_id='export-mixed'
    )
    other_graph_manifest, other_graph_content = _export_manifest(
        graph_scopes={GRAPH_B}, corpus_ids={CORPUS_A}, sample_id='export-other-graph'
    )
    for manifest, content in (
        (visible_one_manifest, visible_one_content),
        (visible_two_manifest, visible_two_content),
        (other_corpus_manifest, other_corpus_content),
        (mixed_manifest, mixed_content),
        (other_graph_manifest, other_graph_content),
    ):
        exports.create(manifest, content)
    # Order newest first explicitly, and add malformed rows that must stay untouched.
    timestamps = {
        str(visible_one_manifest.export_id): '2026-01-05T00:00:00+00:00',
        str(visible_two_manifest.export_id): '2026-01-04T00:00:00+00:00',
        str(other_corpus_manifest.export_id): '2026-01-03T00:00:00+00:00',
        str(mixed_manifest.export_id): '2026-01-02T00:00:00+00:00',
        str(other_graph_manifest.export_id): '2026-01-01T00:00:00+00:00',
    }
    for export_id, created_at in timestamps.items():
        synthetic_api.repository._connection.execute(
            'UPDATE dataset_exports SET created_at = ? WHERE export_id = ?',
            (created_at, export_id),
        )
    malformed_manifest = '{"unterminated":' + 'x' * 4096
    synthetic_api.repository._connection.execute(
        'INSERT INTO dataset_exports (export_id, created_at, payload, content) VALUES (?, ?, ?, ?)',
        ('malformed-export', '2025-12-31T00:00:00+00:00', malformed_manifest, b'payload'),
    )
    synthetic_api.repository._connection.commit()

    hydrated: list[str] = []
    original_validate = DatasetExportManifest.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetExportManifest, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    first_page = await synthetic_api.client.get('/api/v1/datasets/exports?limit=1')
    assert first_page.status_code == 200, first_page.text
    assert [item['export_id'] for item in first_page.json()] == [
        str(visible_one_manifest.export_id)
    ]
    second_page = await synthetic_api.client.get('/api/v1/datasets/exports?limit=1&offset=1')
    assert second_page.status_code == 200, second_page.text
    assert [item['export_id'] for item in second_page.json()] == [
        str(visible_two_manifest.export_id)
    ]
    beyond = await synthetic_api.client.get('/api/v1/datasets/exports?limit=10&offset=2')
    assert beyond.status_code == 200
    assert beyond.json() == []
    assert all('malformed-export' not in payload for payload in hydrated)
    assert all('export-other-corpus' not in payload for payload in hydrated)
    assert all('export-mixed' not in payload for payload in hydrated)
    assert all('export-other-graph' not in payload for payload in hydrated)

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/datasets/exports')
    assert empty.status_code == 200
    assert empty.json() == []

    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    admin_page = await synthetic_api.client.get('/api/v1/datasets/exports?limit=1')
    assert admin_page.status_code == 200, admin_page.text
    assert [item['export_id'] for item in admin_page.json()] == [
        str(visible_one_manifest.export_id)
    ]
    assert all('malformed-export' not in payload for payload in hydrated)


@pytest.mark.asyncio
async def test_job_list_filters_scope_legacy_payloads_and_malformed_rows_in_sql(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    queue = synthetic_api.queue
    newest = datetime(2026, 1, 5, tzinfo=UTC)
    visible_one = queue.enqueue(
        'page_enrichment',
        {
            'document_id': 'doc-visible-1',
            'graph_scope': GRAPH_A,
            'corpus_id': CORPUS_A,
            'page_numbers': [1],
        },
        now=newest,
    )
    visible_two = queue.enqueue(
        'page_enrichment',
        {
            'document_id': 'doc-visible-2',
            'graph_scope': GRAPH_A,
            'corpus_id': CORPUS_A,
        },
        now=newest - timedelta(minutes=1),
    )
    hidden_corpus = queue.enqueue(
        'dataset_generation',
        {
            'task_id': 'task-hidden',
            'graph_scope': GRAPH_A,
            'corpus_ids': [CORPUS_B],
        },
        now=newest - timedelta(minutes=2),
    )
    hidden_graph = queue.enqueue(
        'dataset_generation',
        {
            'task_id': 'task-hidden-graph',
            'graph_scope': GRAPH_B,
            'corpus_ids': [CORPUS_A],
        },
        now=newest - timedelta(minutes=3),
    )
    all_scopes = queue.enqueue(
        'dataset_generation',
        {
            'task_id': 'task-all-scopes',
            'graph_scope': GRAPH_A,
            'corpus_ids': [CORPUS_A],
            'all_scopes': True,
        },
        now=newest - timedelta(minutes=4),
    )
    missing_scope = queue.enqueue(
        'document_ingest', {'document_id': 'doc-missing-scope'}, now=newest - timedelta(minutes=5)
    )
    malformed = queue.enqueue(
        'document_ingest',
        {'document_id': 'doc-malformed', 'graph_scope': GRAPH_A, 'corpus_id': CORPUS_A},
        now=newest + timedelta(minutes=5),
    )
    queue._connection.execute(
        'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
        ('{"broken":' + 'x' * 4096, str(malformed.job_id)),
    )
    queue._connection.commit()

    loaded: list[str] = []
    original_from_row = SQLiteJobQueue._job_from_row

    def tracking_from_row(row):
        loaded.append(row['job_id'])
        return original_from_row(row)

    monkeypatch.setattr(
        SQLiteJobQueue, '_job_from_row', staticmethod(tracking_from_row), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    listed = await synthetic_api.client.get('/api/v1/jobs?limit=1')
    assert listed.status_code == 200, listed.text
    assert [item['job_id'] for item in listed.json()] == [str(visible_one.job_id)]
    # The page limit restricts returned items, while the total metadata counts
    # every visible decodable job matching the SQL scope predicates.
    assert loaded == [str(visible_one.job_id), str(visible_two.job_id)]
    all_visible = await synthetic_api.client.get('/api/v1/jobs')
    assert all_visible.status_code == 200, all_visible.text
    assert [item['job_id'] for item in all_visible.json()] == [
        str(visible_one.job_id),
        str(visible_two.job_id),
    ]
    assert str(malformed.job_id) not in loaded
    assert str(hidden_corpus.job_id) not in loaded
    assert str(hidden_graph.job_id) not in loaded
    assert str(all_scopes.job_id) not in loaded
    assert str(missing_scope.job_id) not in loaded

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/jobs')
    assert empty.status_code == 200
    assert empty.json() == []

    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    admin = await synthetic_api.client.get('/api/v1/jobs?limit=100')
    assert admin.status_code == 200, admin.text
    admin_ids = {item['job_id'] for item in admin.json()}
    assert admin_ids == {
        str(visible_one.job_id),
        str(visible_two.job_id),
        str(hidden_corpus.job_id),
        str(hidden_graph.job_id),
        str(all_scopes.job_id),
    }
    assert str(missing_scope.job_id) not in admin_ids
    assert str(malformed.job_id) not in admin_ids


@pytest.mark.asyncio
async def test_task_list_remains_sql_scoped(synthetic_api: SyntheticApi) -> None:
    tasks = [
        (
            '11111111-1111-4111-8111-111111111111',
            GRAPH_A,
            '2026-01-02T00:00:00+00:00',
        ),
        (
            '22222222-2222-4222-8222-222222222222',
            GRAPH_B,
            '2026-01-01T00:00:00+00:00',
        ),
    ]
    for task_id, graph_scope, timestamp in tasks:
        synthetic_api.repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                task_id,
                'dataset_generation',
                SCENARIO_ID,
                1,
                graph_scope,
                'queued',
                0,
                None,
                None,
                timestamp,
                timestamp,
            ),
        )
    synthetic_api.repository._connection.commit()

    synthetic_api.as_principal(_restricted_principal())
    restricted = await synthetic_api.client.get('/api/v1/tasks')
    assert restricted.status_code == 200, restricted.text
    assert [item['task_id'] for item in restricted.json()] == [
        '11111111-1111-4111-8111-111111111111'
    ]
    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    admin = await synthetic_api.client.get('/api/v1/tasks')
    assert admin.status_code == 200, admin.text
    assert [item['task_id'] for item in admin.json()] == [
        '11111111-1111-4111-8111-111111111111',
        '22222222-2222-4222-8222-222222222222',
    ]


def test_document_store_update_keeps_denormalized_columns_synchronized(
    synthetic_api: SyntheticApi,
) -> None:
    document = _save_document(synthetic_api.documents, document_id='column-sync-document')
    replacement_sha = sha256_bytes(b'column-sync-replacement')
    updated = document.model_copy(
        update={
            'corpus_id': CORPUS_B,
            'group_id': GRAPH_B,
            'file_sha256': replacement_sha,
            'title': 'Column synchronized title',
            'chunks': [
                chunk.model_copy(update={'corpus_id': CORPUS_B, 'group_id': GRAPH_B})
                for chunk in document.chunks
            ],
        }
    )
    synthetic_api.documents.update(updated)

    row = synthetic_api.documents._connection.execute(
        'SELECT document_id, corpus_id, group_id, file_sha256, payload '
        'FROM business_documents WHERE document_id = ?',
        (document.document_id,),
    ).fetchone()
    assert row is not None
    payload = json.loads(row['payload'])
    assert row['document_id'] == document.document_id
    assert row['corpus_id'] == payload['corpus_id'] == CORPUS_B
    assert row['group_id'] == payload['group_id'] == GRAPH_B
    assert row['file_sha256'] == payload['file_sha256'] == replacement_sha
    assert payload['title'] == 'Column synchronized title'

    summary = synthetic_api.documents.list_summaries()[0]
    assert summary['document_id'] == document.document_id
    assert summary['corpus_id'] == CORPUS_B
    assert summary['group_id'] == GRAPH_B
    assert summary['file_sha256'] == replacement_sha
    assert summary['title'] == 'Column synchronized title'


@pytest.mark.asyncio
async def test_document_and_sample_queries_prefer_validated_payload_authority(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible_document = _save_document(synthetic_api.documents, document_id='legacy-payload-visible')
    visible_payload = json.loads(
        synthetic_api.documents._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            (visible_document.document_id,),
        ).fetchone()['payload']
    )
    visible_payload_sha = sha256_bytes(b'legacy-visible-payload-file')
    visible_payload['file_sha256'] = visible_payload_sha
    synthetic_api.documents._connection.execute(
        'UPDATE business_documents '
        'SET corpus_id = ?, group_id = ?, file_sha256 = ?, payload = ? '
        'WHERE document_id = ?',
        (
            CORPUS_B,
            GRAPH_B,
            sha256_bytes(b'legacy-visible-stale-column-file'),
            json.dumps(visible_payload),
            visible_document.document_id,
        ),
    )
    visible_payload_document = StoredDocument.model_validate_json(json.dumps(visible_payload))

    hidden_document = _save_document(
        synthetic_api.documents,
        document_id='legacy-payload-hidden',
        corpus_id=CORPUS_B,
        group_id=GRAPH_A,
        text='HIDDEN_LEGACY_PAGE_TEXT',
    )
    hidden_payload = json.loads(
        synthetic_api.documents._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            (hidden_document.document_id,),
        ).fetchone()['payload']
    )
    hidden_payload.pop('integrity_report')
    synthetic_api.documents._connection.execute(
        'UPDATE business_documents '
        'SET corpus_id = ?, group_id = ?, file_sha256 = ?, payload = ? '
        'WHERE document_id = ?',
        (
            CORPUS_A,
            GRAPH_A,
            sha256_bytes(b'legacy-hidden-stale-column-file'),
            json.dumps(hidden_payload),
            hidden_document.document_id,
        ),
    )
    hidden_payload_document = StoredDocument.model_validate_json(json.dumps(hidden_payload))

    misbound_document = _save_document(synthetic_api.documents, document_id='legacy-row-key')
    misbound_payload = json.loads(
        synthetic_api.documents._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            (misbound_document.document_id,),
        ).fetchone()['payload']
    )
    misbound_payload['document_id'] = 'legacy-payload-id'
    misbound_payload['file_sha256'] = sha256_bytes(b'legacy-payload-id-file')
    synthetic_api.documents._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(misbound_payload), misbound_document.document_id),
    )
    synthetic_api.documents._connection.commit()

    visible_sample = _sample(
        sample_id='legacy-visible-sample',
        documents=[visible_payload_document],
        graph_scope=GRAPH_A,
    )
    hidden_sample = _sample(
        sample_id='legacy-hidden-sample',
        documents=[hidden_payload_document],
        graph_scope=GRAPH_A,
        question='HIDDEN_LEGACY_SAMPLE_MARKER',
    )
    sample_repository = DatasetSampleRepository(synthetic_api.repository)
    sample_repository.create_many([visible_sample, hidden_sample])

    hydrated_documents: list[str] = []
    original_document_validate = StoredDocument.model_validate_json

    def tracking_document_validate(cls, payload, *args, **kwargs):
        hydrated_documents.append(str(payload))
        return original_document_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        StoredDocument, 'model_validate_json', classmethod(tracking_document_validate), raising=True
    )
    hydrated_pages: list[str] = []
    original_page_validate = PageContent.model_validate

    def tracking_page_validate(cls, page, *args, **kwargs):
        if isinstance(page, dict) and isinstance(page.get('text'), str):
            hydrated_pages.append(page['text'])
        return original_page_validate(page, *args, **kwargs)

    monkeypatch.setattr(
        PageContent, 'model_validate', classmethod(tracking_page_validate), raising=True
    )
    hydrated_samples: list[str] = []
    original_sample_validate = DatasetSample.model_validate_json

    def tracking_sample_validate(cls, payload, *args, **kwargs):
        hydrated_samples.append(str(payload))
        return original_sample_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_sample_validate), raising=True
    )

    synthetic_api.as_principal(_restricted_principal())
    listed_documents = await synthetic_api.client.get('/api/v1/documents')
    assert listed_documents.status_code == 200, listed_documents.text
    documents_by_id = {item['document_id']: item for item in listed_documents.json()}
    assert set(documents_by_id) == {'legacy-payload-visible', 'legacy-payload-id'}
    visible_summary = documents_by_id['legacy-payload-visible']
    assert visible_summary['corpus_id'] == CORPUS_A
    assert visible_summary['group_id'] == GRAPH_A
    assert visible_summary['file_sha256'] == visible_payload_sha
    misbound_summary = documents_by_id['legacy-payload-id']
    assert misbound_summary['document_id'] == 'legacy-payload-id'
    assert misbound_summary['file_sha256'] == misbound_payload['file_sha256']
    assert hydrated_documents == []
    assert hydrated_pages == []
    assert 'HIDDEN_LEGACY_PAGE_TEXT' not in str(hydrated_documents)

    filtered_documents = await synthetic_api.client.get(
        '/api/v1/documents', params={'corpus_id': CORPUS_A}
    )
    assert filtered_documents.status_code == 200, filtered_documents.text
    assert {item['document_id'] for item in filtered_documents.json()} == {
        'legacy-payload-visible',
        'legacy-payload-id',
    }

    listed_samples = await synthetic_api.client.get('/api/v1/samples')
    assert listed_samples.status_code == 200, listed_samples.text
    assert [item['sample_id'] for item in listed_samples.json()] == ['legacy-visible-sample']
    assert all('HIDDEN_LEGACY_SAMPLE_MARKER' not in payload for payload in hydrated_samples)
    assert all('HIDDEN_LEGACY_PAGE_TEXT' not in payload for payload in hydrated_documents)
    assert all('HIDDEN_LEGACY_PAGE_TEXT' not in page for page in hydrated_pages)

    preview = await synthetic_api.client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': 'synthetic-task',
            'sample_ids': ['legacy-visible-sample', 'legacy-hidden-sample'],
            'scenario_id': SCENARIO_ID,
            'scenario_snapshot_version': 1,
            'corpus_ids': [CORPUS_A],
            'graph_scopes': [GRAPH_A],
        },
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()['matching_approved_sample_count'] == 1
    assert 'legacy-visible-sample' in preview.text
    assert 'legacy-hidden-sample' not in preview.text
    assert all('HIDDEN_LEGACY_SAMPLE_MARKER' not in payload for payload in hydrated_samples)
    assert all('HIDDEN_LEGACY_PAGE_TEXT' not in payload for payload in hydrated_documents)

    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    corpus_a_documents = await synthetic_api.client.get(
        '/api/v1/documents', params={'corpus_id': CORPUS_A}
    )
    assert corpus_a_documents.status_code == 200, corpus_a_documents.text
    assert {item['document_id'] for item in corpus_a_documents.json()} == {
        'legacy-payload-visible',
        'legacy-payload-id',
    }
    corpus_b_documents = await synthetic_api.client.get(
        '/api/v1/documents', params={'corpus_id': CORPUS_B}
    )
    assert corpus_b_documents.status_code == 200, corpus_b_documents.text
    assert {item['document_id'] for item in corpus_b_documents.json()} == {'legacy-payload-hidden'}
    admin_samples = await synthetic_api.client.get('/api/v1/samples')
    assert admin_samples.status_code == 200, admin_samples.text
    assert {item['sample_id'] for item in admin_samples.json()} == {
        'legacy-visible-sample',
        'legacy-hidden-sample',
    }


@pytest.mark.asyncio
async def test_sample_evidence_sql_guards_non_object_json_without_failing_candidates(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    document = _save_document(synthetic_api.documents, document_id='guard-visible-document')
    visible_sample = _sample(
        sample_id='guard-visible-sample',
        documents=[document],
        graph_scope=GRAPH_A,
    )
    sample_repository = DatasetSampleRepository(synthetic_api.repository)
    sample_repository.create_many([visible_sample])
    base_payload = visible_sample.model_dump(mode='json')

    malformed_rows = [
        ('guard-scalar-evidence', ['scalar-evidence', 3, None]),
        ('guard-object-evidence', {'kind': 'scenario_field'}),
        (
            'guard-mixed-evidence',
            ['scalar-evidence', {'kind': 'scenario_field', 'field_path': 'x'}],
        ),
        (
            'guard-invalid-object-fields',
            [{'kind': 5, 'document_id': ['not-text']}],
        ),
    ]
    for index, (sample_id, evidence) in enumerate(malformed_rows, start=1):
        payload = dict(base_payload)
        payload['sample_id'] = sample_id
        payload['question'] = f'NON_OBJECT_EVIDENCE_MARKER_{sample_id}'
        payload['evidence'] = evidence
        _raw_sample_insert(
            synthetic_api.repository,
            sample_id=sample_id,
            payload=json.dumps(payload),
            created_at=f'2026-01-01T00:00:{index:02d}+00:00',
        )
    for index, raw_payload in enumerate(('[]', '"text"', '1', 'null'), start=10):
        _raw_sample_insert(
            synthetic_api.repository,
            sample_id=f'guard-non-object-root-{index}',
            payload=raw_payload,
            created_at=f'2026-01-01T00:00:{index:02d}+00:00',
        )

    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    listed = await synthetic_api.client.get('/api/v1/samples')
    assert listed.status_code == 200, listed.text
    assert [item['sample_id'] for item in listed.json()] == ['guard-visible-sample']
    assert all('NON_OBJECT_EVIDENCE_MARKER' not in payload for payload in hydrated)

    requested_ids = [
        'guard-visible-sample',
        *(sample_id for sample_id, _ in malformed_rows),
        *(f'guard-non-object-root-{index}' for index in range(10, 14)),
    ]
    preview = await synthetic_api.client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': 'synthetic-task',
            'sample_ids': requested_ids,
            'scenario_id': SCENARIO_ID,
            'scenario_snapshot_version': 1,
            'corpus_ids': [CORPUS_A],
            'graph_scopes': [GRAPH_A],
        },
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()['matching_approved_sample_count'] == 1
    assert 'guard-visible-sample' in preview.text
    for sample_id in requested_ids[1:]:
        assert sample_id not in preview.text
    assert all('NON_OBJECT_EVIDENCE_MARKER' not in payload for payload in hydrated)


@pytest.mark.asyncio
async def test_existing_scope_questions_prefilters_direct_documents_without_hydration(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible = _save_document(synthetic_api.documents, document_id='scope-visible-document')
    hidden = _save_document(
        synthetic_api.documents,
        document_id='scope-hidden-document',
        corpus_id=CORPUS_B,
        group_id=GRAPH_A,
    )
    visible_sample = _sample(
        sample_id='scope-visible-sample',
        documents=[visible],
        graph_scope=GRAPH_A,
        question='可见问题？',
    )
    hidden_sample = _sample(
        sample_id='scope-hidden-sample',
        documents=[hidden],
        graph_scope=GRAPH_A,
        question='隐藏问题？',
    )
    scenario_sample = visible_sample.model_copy(
        update={
            'sample_id': 'scope-scenario-sample',
            'question': '场景字段问题？',
            'evidence': [
                EvidenceRef(
                    kind='scenario_field',
                    source_id='snapshot:fields',
                    field_path='forces',
                    excerpt='training-unit',
                )
            ],
        }
    )
    sample_repository = DatasetSampleRepository(synthetic_api.repository)
    sample_repository.create_many([visible_sample, hidden_sample, scenario_sample])

    async def llm_call(prompt: str) -> str:
        raise AssertionError('question history lookup must not call the model')

    service = GenerationService(
        business_repository=synthetic_api.repository,
        sample_repository=sample_repository,
        graphiti=SimpleNamespace(),
        document_store=synthetic_api.documents,
        allowed_corpus_ids={CORPUS_A},
        llm_call=llm_call,
        model_id='synthetic-model',
    )
    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(json.loads(payload)['sample_id'])
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )

    questions = service._existing_scope_questions(GRAPH_A)

    assert questions == ['场景字段问题？', '可见问题？']
    assert 'scope-hidden-sample' not in hydrated


def _set_sample_created_at(synthetic_api: SyntheticApi, ordered: dict[str, str]) -> None:
    for sample_id, created_at in ordered.items():
        synthetic_api.repository._connection.execute(
            'UPDATE dataset_samples SET created_at = ? WHERE sample_id = ?',
            (created_at, sample_id),
        )
    synthetic_api.repository._connection.commit()


@pytest.mark.asyncio
async def test_sample_counts_and_page_bound_in_sql_without_hydrating_payloads(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible_document = _save_document(synthetic_api.documents, document_id='count-visible-document')
    other_corpus_document = _save_document(
        synthetic_api.documents, document_id='count-other-corpus-document', corpus_id=CORPUS_B
    )
    other_graph_document = _save_document(
        synthetic_api.documents,
        document_id='count-other-graph-document',
        corpus_id=CORPUS_A,
        group_id=GRAPH_B,
    )
    samples = DatasetSampleRepository(synthetic_api.repository)
    first = _sample(sample_id='sample-a', documents=[visible_document], graph_scope=GRAPH_A)
    second = _sample(
        sample_id='sample-b', documents=[visible_document], graph_scope=GRAPH_A
    ).model_copy(update={'task_id': 'synthetic-task-b', 'status': DatasetStatus.NEEDS_REVIEW})
    other_corpus = _sample(
        sample_id='sample-other-corpus',
        documents=[other_corpus_document],
        graph_scope=GRAPH_A,
    )
    mixed = _sample(
        sample_id='sample-mixed',
        documents=[visible_document, other_corpus_document],
        graph_scope=GRAPH_A,
    )
    other_graph = _sample(
        sample_id='sample-other-graph',
        documents=[other_graph_document],
        graph_scope=GRAPH_B,
        question='SENSITIVE-OUT-OF-SCOPE-PAYLOAD',
    )
    samples.create_many([first, second, other_corpus, mixed, other_graph])
    _raw_sample_insert(
        synthetic_api.repository,
        sample_id='sample-malformed',
        payload='{"broken":' + 'm' * 50_000,
        created_at='2020-01-01T00:00:00+00:00',
    )
    _set_sample_created_at(
        synthetic_api,
        {
            'sample-a': '2026-01-01T00:00:00+00:00',
            'sample-b': '2026-01-02T00:00:00+00:00',
            'sample-other-corpus': '2026-01-03T00:00:00+00:00',
            'sample-mixed': '2026-01-04T00:00:00+00:00',
            'sample-other-graph': '2026-01-05T00:00:00+00:00',
        },
    )

    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    counts = await synthetic_api.client.get('/api/v1/samples/counts')
    assert counts.status_code == 200, counts.text
    assert counts.json() == {
        'total': 2,
        'by_status': {'approved': 1, 'needs_review': 1},
        'by_task': {'synthetic-task': 1, 'synthetic-task-b': 1},
    }
    assert hydrated == []

    page_statements: list[str] = []
    connection = synthetic_api.repository._connection
    connection.set_trace_callback(page_statements.append)
    try:
        first_page = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 1})
    finally:
        connection.set_trace_callback(None)
    assert first_page.status_code == 200, first_page.text
    assert any(
        query.startswith('SELECT COUNT(*) FROM dataset_samples AS sample_record')
        for query in page_statements
    )
    assert not any(query.startswith('SELECT status, task_id') for query in page_statements)
    first_payload = first_page.json()
    assert [item['sample_id'] for item in first_payload['items']] == ['sample-a']
    assert first_payload['total'] == 2
    assert first_payload['offset'] == 0
    assert first_payload['next_offset'] == 1
    assert len(hydrated) == 1

    second_page = await synthetic_api.client.get(
        '/api/v1/samples/page', params={'limit': 1, 'offset': 1}
    )
    assert second_page.status_code == 200, second_page.text
    second_payload = second_page.json()
    assert [item['sample_id'] for item in second_payload['items']] == ['sample-b']
    assert second_payload['total'] == 2
    assert second_payload['next_offset'] is None

    repeated = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 1})
    assert [item['sample_id'] for item in repeated.json()['items']] == ['sample-a']
    assert repeated.json()['total'] == first_payload['total']
    assert repeated.json()['next_offset'] == first_payload['next_offset']

    hydrated_by_pages = len(hydrated)
    assert hydrated_by_pages > 0
    beyond = await synthetic_api.client.get(
        '/api/v1/samples/page', params={'limit': 1, 'offset': 2}
    )
    assert beyond.status_code == 200
    assert beyond.json()['items'] == []
    assert beyond.json()['next_offset'] is None

    task_counts = await synthetic_api.client.get(
        '/api/v1/samples/counts', params={'task_id': 'synthetic-task-b'}
    )
    assert task_counts.json() == {
        'total': 1,
        'by_status': {'needs_review': 1},
        'by_task': {'synthetic-task-b': 1},
    }

    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.READ_ONLY}))
    read_only_counts = await synthetic_api.client.get('/api/v1/samples/counts')
    assert read_only_counts.json() == {
        'total': 1,
        'by_status': {'approved': 1},
        'by_task': {'synthetic-task': 1},
    }

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/samples/counts')
    assert empty.status_code == 200
    assert empty.json() == {'total': 0, 'by_status': {}, 'by_task': {}}
    assert len(hydrated) == hydrated_by_pages


@pytest.mark.asyncio
async def test_sample_page_review_tokens_are_strong_and_bound_the_batch_flow(
    synthetic_api: SyntheticApi,
) -> None:
    visible_document = _save_document(synthetic_api.documents, document_id='token-visible-document')
    other_corpus_document = _save_document(
        synthetic_api.documents,
        document_id='token-other-corpus-document',
        corpus_id=CORPUS_B,
    )
    samples = DatasetSampleRepository(synthetic_api.repository)
    needs_review = _sample(
        sample_id='sample-token-review',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    ).model_copy(update={'status': DatasetStatus.NEEDS_REVIEW})
    approved = _sample(
        sample_id='sample-token-approved',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    )
    hidden = _sample(
        sample_id='sample-token-hidden',
        documents=[other_corpus_document],
        graph_scope=GRAPH_A,
    ).model_copy(update={'status': DatasetStatus.NEEDS_REVIEW})
    samples.create_many([needs_review, approved, hidden])

    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.REVIEWER}))
    page_response = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 10})

    assert page_response.status_code == 200, page_response.text
    page = page_response.json()
    assert {item['sample_id'] for item in page['items']} == {
        'sample-token-review',
        'sample-token-approved',
    }
    token = content_digest(needs_review.model_dump(mode='json'))
    assert page['review_tokens'] == {'sample-token-review': token}

    # A read-only caller still sees approved history but never batch tokens.
    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.READ_ONLY}))
    read_only_page = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 10})
    assert read_only_page.status_code == 200
    assert [item['sample_id'] for item in read_only_page.json()['items']] == [
        'sample-token-approved'
    ]
    assert read_only_page.json()['review_tokens'] == {}

    # The page token is a usable strong precondition for the single-row review.
    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.REVIEWER}))
    review_url = '/api/v1/samples/sample-token-review/review'
    approved_response = await synthetic_api.client.patch(
        review_url,
        headers={'If-Match': f'"{token}"'},
        json={'status': 'approved'},
    )
    assert approved_response.status_code == 200, approved_response.text
    assert approved_response.json()['status'] == 'approved'

    stale_response = await synthetic_api.client.patch(
        review_url,
        headers={'If-Match': f'"{token}"'},
        json={'status': 'rejected', 'reason': '重复提交'},
    )
    assert stale_response.status_code == 412
    assert stale_response.json() == {'detail': 'dataset sample changed; reload before reviewing'}
    assert samples.get('sample-token-review').status is DatasetStatus.APPROVED


@pytest.mark.asyncio
async def test_sample_counts_apply_correction_document_and_legacy_visibility(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible_document = _save_document(
        synthetic_api.documents, document_id='correction-visible-document'
    )
    other_corpus_document = _save_document(
        synthetic_api.documents,
        document_id='correction-other-corpus-document',
        corpus_id=CORPUS_B,
    )
    samples = DatasetSampleRepository(synthetic_api.repository)
    pinned_visible = _sample(
        sample_id='sample-pinned-visible',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    ).model_copy(
        update={
            'metadata': {
                'graph_scope': GRAPH_A,
                'correction_document_ids': [visible_document.document_id],
            }
        }
    )
    pinned_hidden = _sample(
        sample_id='sample-pinned-hidden',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    ).model_copy(
        update={
            'metadata': {
                'graph_scope': GRAPH_A,
                'correction_document_ids': [other_corpus_document.document_id],
            }
        }
    )
    graph_edge = _sample(
        sample_id='sample-legacy-correction',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    ).model_copy(
        update={
            'evidence': [
                _episode_reference(visible_document),
                EvidenceRef(
                    kind='graph_edge',
                    source_id='legacy-corrected-edge',
                    document_id=visible_document.document_id,
                    excerpt='Synthetic relation fact.',
                ),
            ]
        }
    )
    legacy_clean = _sample(
        sample_id='sample-legacy-clean',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    )
    samples.create_many([pinned_visible, pinned_hidden, graph_edge, legacy_clean])
    synthetic_api.repository._connection.execute(
        'INSERT INTO graph_relation_endpoint_corrections '
        '(graph_scope, edge_uuid, revision, action, endpoint, '
        'original_source_node_uuid, original_target_node_uuid, '
        'source_node_uuid, target_node_uuid, raw_evidence_sha256, '
        'actor, reason, created_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            GRAPH_A,
            'legacy-corrected-edge',
            1,
            'merge',
            'target',
            'source-node',
            'target-node',
            'source-node',
            'merged-node',
            'a' * 64,
            'synthetic-reviewer',
            'Synthetic merge.',
            '2026-01-01T00:00:00+00:00',
        ),
    )
    synthetic_api.repository._connection.commit()

    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    restricted = await synthetic_api.client.get('/api/v1/samples/counts')
    assert restricted.status_code == 200, restricted.text
    # Counts are the authorization-verifiable candidate set. Pinned samples
    # whose pinned list does not match current correction dependencies are not
    # candidates, while the legacy sample whose correction row recorded no
    # document dependencies remains one: the page/detail read still verifies
    # the live graph edge.
    assert restricted.json()['by_task'] == {'synthetic-task': 2}
    assert restricted.json()['total'] == 2
    assert hydrated == []

    synthetic_api.as_principal(
        BusinessPrincipal(
            subject='synthetic-admin',
            roles={BusinessRole.SYSTEM_ADMIN},
            graph_scopes={GRAPH_A, GRAPH_B},
            corpus_ids={CORPUS_A, CORPUS_B},
        )
    )
    admin = await synthetic_api.client.get('/api/v1/samples/counts')
    assert admin.status_code == 200, admin.text
    assert admin.json()['total'] == 2
    assert hydrated == []


EDGE_PREFIX = 'synthetic-correction-edge-'


def _set_created_at(
    repository: BusinessRepository, table: str, key_column: str, ordered: dict[str, str]
) -> None:
    for key, created_at in ordered.items():
        repository._connection.execute(
            f'UPDATE {table} SET created_at = ? WHERE {key_column} = ?',
            (created_at, key),
        )
    repository._connection.commit()


def _set_updated_at(repository: BusinessRepository, ordered: dict[str, str]) -> None:
    for template_id, updated_at in ordered.items():
        repository._connection.execute(
            'UPDATE scenario_templates SET updated_at = ? WHERE template_id = ?',
            (updated_at, template_id),
        )
    repository._connection.commit()


def _publish(repository: BusinessRepository, template) -> None:
    repository.submit_template_for_review(
        template.template_id, template.version, actor='synthetic-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
    )
    repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-admin',
    )


def _graph_edge_sample(
    *,
    sample_id: str,
    document,
    edge_uuid: str,
    pinned: list[str] | None,
    question: str = 'Synthetic correction question?',
) -> DatasetSample:
    sample = _sample(
        sample_id=sample_id,
        documents=[document],
        graph_scope=GRAPH_A,
        question=question,
    )
    metadata = dict(sample.metadata)
    if pinned is not None:
        metadata['correction_document_ids'] = pinned
    return sample.model_copy(
        update={
            'metadata': metadata,
            'evidence': [
                *sample.evidence,
                EvidenceRef(
                    kind='graph_edge',
                    source_id=edge_uuid,
                    document_id=document.document_id,
                    excerpt='Synthetic relation fact.',
                ),
            ],
        }
    )


def _save_correction(
    repository: BusinessRepository,
    *,
    edge_uuid: str,
    expected_revision: int,
    action: Literal['merge', 'split', 'restore'],
    document_ids: tuple[str, ...] = (),
    merged_uuid: str = 'synthetic-merged',
    source_node_uuid: str = 'synthetic-source',
    target_node_uuid: str = 'synthetic-target',
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_A,
        edge_uuid=edge_uuid,
        expected_revision=expected_revision,
        raw_evidence_sha256='a' * 64,
        source_node_uuid=source_node_uuid,
        target_node_uuid=target_node_uuid,
        action=action,
        endpoint='source',
        target_uuid=merged_uuid if action == 'merge' else None,
        actor='synthetic-reviewer',
        reason='Synthetic correction.',
        merge_document_ids=document_ids if action == 'merge' else (),
    )


def _count_total(repository: BusinessRepository, **filters) -> int:
    rows = DatasetSampleRepository(repository).counts(**filters)
    return sum(int(row['sample_count']) for row in rows)


@pytest.mark.asyncio
async def test_document_page_projects_only_requested_rows(
    synthetic_api: SyntheticApi,
) -> None:
    store = synthetic_api.documents
    document_ids = [f'paged-document-{index}' for index in range(3)]
    for index, document_id in enumerate(document_ids):
        _save_document(store, document_id=document_id, title=f'Paged title {index}')
    # Newest first: paged-document-2, -1, -0.
    _set_created_at(
        synthetic_api.repository,
        'business_documents',
        'document_id',
        {
            document_id: f'2026-01-0{index + 1}T00:00:00+00:00'
            for index, document_id in enumerate(document_ids)
        },
    )
    poisoned = json.loads(
        store._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            (document_ids[0],),
        ).fetchone()['payload']
    )
    poisoned.pop('integrity_report', None)
    # Projecting this row builds its summary from fallback pages and fails.
    poisoned['pages'] = 'poisoned-pages'
    store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(poisoned), document_ids[0]),
    )
    store._connection.commit()

    assert store.count_summaries() == 3
    response = await synthetic_api.client.get('/api/v1/documents', params={'limit': 1})
    assert response.status_code == 200, response.text
    assert [item['document_id'] for item in response.json()] == [document_ids[2]]

    second = await synthetic_api.client.get('/api/v1/documents', params={'limit': 1, 'offset': 1})
    assert second.status_code == 200, second.text
    assert [item['document_id'] for item in second.json()] == [document_ids[1]]


@pytest.mark.asyncio
async def test_document_search_and_corpus_scope_apply_before_pagination(
    synthetic_api: SyntheticApi,
) -> None:
    store = synthetic_api.documents
    matching = []
    for index in range(3):
        document = _save_document(
            store,
            document_id=f'needle-document-{index}',
            title=f'Needle source {index}',
        )
        matching.append(document.document_id)
    _save_document(
        store,
        document_id='other-document',
        title='Unrelated source',
    )
    _save_document(
        store,
        document_id='private-needle',
        corpus_id=CORPUS_B,
        group_id='synthetic-graph-b',
        title='Private needle source',
    )
    _set_created_at(
        synthetic_api.repository,
        'business_documents',
        'document_id',
        {
            matching[0]: '2026-01-01T00:00:00+00:00',
            matching[1]: '2026-01-03T00:00:00+00:00',
            matching[2]: '2026-01-02T00:00:00+00:00',
            'other-document': '2026-01-05T00:00:00+00:00',
            'private-needle': '2026-01-06T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal())
    first = await synthetic_api.client.get(
        '/api/v1/documents', params={'search': 'needle', 'limit': 2}
    )
    assert first.status_code == 200, first.text
    assert [item['document_id'] for item in first.json()] == [matching[1], matching[2]]
    second = await synthetic_api.client.get(
        '/api/v1/documents', params={'search': 'needle', 'limit': 2, 'offset': 2}
    )
    assert second.status_code == 200, second.text
    assert [item['document_id'] for item in second.json()] == [matching[0]]

    by_corpus = await synthetic_api.client.get(
        '/api/v1/documents', params={'search': 'needle', 'corpus_id': CORPUS_A, 'limit': 10}
    )
    assert by_corpus.status_code == 200, by_corpus.text
    assert {item['document_id'] for item in by_corpus.json()} == set(matching)

    # The search text also matches the corpus and graph scope fields.
    by_corpus_field = await synthetic_api.client.get(
        '/api/v1/documents', params={'search': CORPUS_A}
    )
    assert by_corpus_field.status_code == 200, by_corpus_field.text
    assert {item['document_id'] for item in by_corpus_field.json()} == {
        *matching,
        'other-document',
    }


@pytest.mark.asyncio
async def test_template_list_filters_counts_and_pages_before_hydration(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    repository = synthetic_api.repository
    templates = [
        repository.create_template(ScenarioTemplateCreate(name=f'Synthetic template {index}'))
        for index in range(3)
    ]
    for template in templates:
        _publish(repository, template)
    _set_updated_at(
        repository,
        {
            str(templates[0].template_id): '2026-01-01T00:00:00+00:00',
            str(templates[1].template_id): '2026-01-03T00:00:00+00:00',
            str(templates[2].template_id): '2026-01-02T00:00:00+00:00',
        },
    )

    hydrated: list[str] = []
    original = BusinessRepository._template_from_row

    def tracking(row):
        hydrated.append(row['template_id'])
        return original(row)

    monkeypatch.setattr(BusinessRepository, '_template_from_row', staticmethod(tracking))

    synthetic_api.as_principal(_restricted_principal())
    response = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'limit': 1, 'offset': 1}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['total'] == 3
    assert [item['template_id'] for item in payload['items']] == [str(templates[2].template_id)]
    assert hydrated == [str(templates[2].template_id)]

    searched = await synthetic_api.client.get(
        '/api/v1/scenarios/templates',
        params={'search': 'template 0', 'limit': 1},
    )
    assert searched.status_code == 200, searched.text
    assert searched.json()['total'] == 1
    assert [item['template_id'] for item in searched.json()['items']] == [
        str(templates[0].template_id)
    ]


@pytest.mark.asyncio
async def test_template_search_matches_name_or_description_literally(
    synthetic_api: SyntheticApi,
) -> None:
    repository = synthetic_api.repository
    named = repository.create_template(ScenarioTemplateCreate(name='Alpha named'))
    described = repository.create_template(
        ScenarioTemplateCreate(name='Bravo', description='Alpha 说明 100% a_b')
    )
    other = repository.create_template(
        ScenarioTemplateCreate(name='Charlie', description='Unrelated axb')
    )
    for template in (named, described, other):
        _publish(repository, template)
    _set_updated_at(
        repository,
        {
            str(named.template_id): '2026-01-01T00:00:00+00:00',
            str(described.template_id): '2026-01-02T00:00:00+00:00',
            str(other.template_id): '2026-01-03T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal())
    matched = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': 'alpha'}
    )
    assert matched.status_code == 200, matched.text
    assert matched.json()['total'] == 2
    assert [item['template_id'] for item in matched.json()['items']] == [
        str(described.template_id),
        str(named.template_id),
    ]

    first = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': 'alpha', 'limit': 1}
    )
    second = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': 'alpha', 'limit': 1, 'offset': 1}
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()['total'] == second.json()['total'] == 2
    assert [item['template_id'] for item in first.json()['items']] == [str(described.template_id)]
    assert [item['template_id'] for item in second.json()['items']] == [str(named.template_id)]

    chinese = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': '说明'}
    )
    assert chinese.status_code == 200, chinese.text
    assert [item['template_id'] for item in chinese.json()['items']] == [str(described.template_id)]

    # SQL wildcard characters stay literal substrings, not LIKE patterns.
    percent = await synthetic_api.client.get('/api/v1/scenarios/templates', params={'search': '%'})
    underscore = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': 'a_b'}
    )
    assert percent.status_code == 200, percent.text
    assert underscore.status_code == 200, underscore.text
    assert [item['template_id'] for item in percent.json()['items']] == [str(described.template_id)]
    assert [item['template_id'] for item in underscore.json()['items']] == [
        str(described.template_id)
    ]


@pytest.mark.asyncio
async def test_template_search_excludes_hidden_templates_and_returns_each_match_once(
    synthetic_api: SyntheticApi,
) -> None:
    repository = synthetic_api.repository
    published = repository.create_template(
        ScenarioTemplateCreate(name='Shared keyword', description='Shared keyword evidence')
    )
    _publish(repository, published)
    draft = repository.create_template(ScenarioTemplateCreate(name='Shared keyword draft'))
    in_review = repository.create_template(
        ScenarioTemplateCreate(name='Review template', description='Shared keyword review')
    )
    repository.submit_template_for_review(
        in_review.template_id, in_review.version, actor='synthetic-admin'
    )
    _set_updated_at(
        repository,
        {
            str(published.template_id): '2026-01-01T00:00:00+00:00',
            str(draft.template_id): '2026-01-02T00:00:00+00:00',
            str(in_review.template_id): '2026-01-03T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal())
    preparer = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'search': 'shared keyword'}
    )
    assert preparer.status_code == 200, preparer.text
    assert preparer.json()['total'] == 1
    assert [item['template_id'] for item in preparer.json()['items']] == [
        str(published.template_id)
    ]

    hidden_status = await synthetic_api.client.get(
        '/api/v1/scenarios/templates',
        params={'search': 'shared keyword', 'status': 'draft'},
    )
    assert hidden_status.status_code == 200, hidden_status.text
    assert hidden_status.json() == {'items': [], 'total': 0}

    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.REVIEWER}))
    reviewer = await synthetic_api.client.get(
        '/api/v1/scenarios/templates',
        params={'search': 'shared keyword', 'status': 'in_review'},
    )
    assert reviewer.status_code == 200, reviewer.text
    assert reviewer.json()['total'] == 1
    assert [item['template_id'] for item in reviewer.json()['items']] == [
        str(in_review.template_id)
    ]

    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    draft_only = await synthetic_api.client.get(
        '/api/v1/scenarios/templates',
        params={'search': 'shared keyword', 'status': 'draft'},
    )
    assert draft_only.status_code == 200, draft_only.text
    assert draft_only.json()['total'] == 1
    assert [item['template_id'] for item in draft_only.json()['items']] == [str(draft.template_id)]


@pytest.mark.asyncio
async def test_template_role_filter_and_tie_break_stay_in_sql(
    synthetic_api: SyntheticApi,
) -> None:
    repository = synthetic_api.repository
    published = repository.create_template(ScenarioTemplateCreate(name='Published template'))
    _publish(repository, published)
    in_review = repository.create_template(ScenarioTemplateCreate(name='Review template'))
    repository.submit_template_for_review(
        in_review.template_id, in_review.version, actor='synthetic-admin'
    )
    draft = repository.create_template(ScenarioTemplateCreate(name='Draft template'))
    _set_updated_at(
        repository,
        {
            str(published.template_id): '2026-01-02T00:00:00+00:00',
            str(in_review.template_id): '2026-01-02T00:00:00+00:00',
            str(draft.template_id): '2026-01-02T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal(roles={BusinessRole.REVIEWER}))
    reviewer = await synthetic_api.client.get('/api/v1/scenarios/templates')
    assert reviewer.status_code == 200, reviewer.text
    assert reviewer.json()['total'] == 1
    assert [item['template_id'] for item in reviewer.json()['items']] == [
        str(in_review.template_id)
    ]

    synthetic_api.as_principal(_restricted_principal())
    preparer = await synthetic_api.client.get('/api/v1/scenarios/templates')
    assert preparer.status_code == 200, preparer.text
    assert preparer.json()['total'] == 1
    assert [item['template_id'] for item in preparer.json()['items']] == [
        str(published.template_id)
    ]

    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    ordered = sorted(
        [str(published.template_id), str(in_review.template_id), str(draft.template_id)],
        reverse=True,
    )
    first = await synthetic_api.client.get('/api/v1/scenarios/templates', params={'limit': 1})
    second = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'limit': 1, 'offset': 1}
    )
    third = await synthetic_api.client.get(
        '/api/v1/scenarios/templates', params={'limit': 1, 'offset': 2}
    )
    assert first.json()['total'] == second.json()['total'] == third.json()['total'] == 3
    assert [
        first.json()['items'][0]['template_id'],
        second.json()['items'][0]['template_id'],
        third.json()['items'][0]['template_id'],
    ] == ordered


@pytest.mark.asyncio
async def test_sample_page_skips_excluded_candidates_before_a_visible_sample(
    synthetic_api: SyntheticApi,
) -> None:
    visible_document = _save_document(synthetic_api.documents, document_id='scan-visible-document')
    private_document = _save_document(
        synthetic_api.documents,
        document_id='scan-private-document',
        corpus_id=CORPUS_B,
    )
    repository = synthetic_api.repository
    samples = DatasetSampleRepository(repository)
    excluded = []
    for index in range(12):
        excluded.append(
            _graph_edge_sample(
                sample_id=f'excluded-sample-{index:02d}',
                document=visible_document,
                edge_uuid=f'{EDGE_PREFIX}{index:02d}',
                pinned=[private_document.document_id],
            )
        )
    visible = _sample(
        sample_id='zz-visible-sample',
        documents=[visible_document],
        graph_scope=GRAPH_A,
        question='Visible sample after excluded candidates?',
    )
    samples.create_many([*excluded, visible])
    _set_created_at(
        repository,
        'dataset_samples',
        'sample_id',
        {
            **{
                sample.sample_id: f'2026-01-01T00:00:{index:02d}+00:00'
                for index, sample in enumerate(excluded)
            },
            visible.sample_id: '2026-02-01T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal())
    response = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 1})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert [item['sample_id'] for item in payload['items']] == [visible.sample_id]
    assert payload['total'] == 1
    assert payload['next_offset'] is None


def test_sample_counts_require_pinned_dependencies_to_match_current_corrections(
    synthetic_api: SyntheticApi,
) -> None:
    visible_document = _save_document(
        synthetic_api.documents, document_id='dependency-visible-document'
    )
    other_document = _save_document(
        synthetic_api.documents, document_id='dependency-other-document'
    )
    edge_uuid = f'{EDGE_PREFIX}dependency'
    repository = synthetic_api.repository
    pinned = _graph_edge_sample(
        sample_id='pinned-before-change',
        document=visible_document,
        edge_uuid=edge_uuid,
        pinned=[visible_document.document_id],
    )
    legacy = _graph_edge_sample(
        sample_id='legacy-after-restore',
        document=visible_document,
        edge_uuid=edge_uuid,
        pinned=None,
    )
    DatasetSampleRepository(repository).create_many([pinned, legacy])
    _save_correction(
        repository,
        edge_uuid=edge_uuid,
        expected_revision=0,
        action='merge',
        document_ids=(visible_document.document_id,),
    )
    filters = {
        'allowed_graph_scopes': {GRAPH_A},
        'allowed_corpus_ids': {CORPUS_A},
        'filter_document_sources': True,
        'require_graph_scope': True,
        'require_evidence': True,
        'require_document_group_match': True,
    }
    assert _count_total(repository, **filters) == 1

    # A new correction moves the current dependency to another document, so
    # the pinned sample no longer matches, and the legacy sample has history.
    _save_correction(
        repository,
        edge_uuid=edge_uuid,
        expected_revision=1,
        action='merge',
        document_ids=(other_document.document_id,),
        merged_uuid='synthetic-merged-again',
    )
    assert _count_total(repository, **filters) == 0

    # Restoring the edge clears the current dependency: the legacy sample is
    # authorized again, but the pinned sample still carries the stale list.
    _save_correction(
        repository,
        edge_uuid=edge_uuid,
        expected_revision=2,
        action='restore',
    )
    assert _count_total(repository, **filters) == 1


def test_sample_counts_exclude_private_correction_corpora(
    synthetic_api: SyntheticApi,
) -> None:
    visible_document = _save_document(synthetic_api.documents, document_id='private-corpus-visible')
    private_document = _save_document(
        synthetic_api.documents,
        document_id='private-corpus-dependency',
        corpus_id=CORPUS_B,
    )
    edge_uuid = f'{EDGE_PREFIX}private'
    repository = synthetic_api.repository
    sample = _graph_edge_sample(
        sample_id='private-corpus-sample',
        document=visible_document,
        edge_uuid=edge_uuid,
        pinned=[private_document.document_id],
    )
    DatasetSampleRepository(repository).create_many([sample])
    _save_correction(
        repository,
        edge_uuid=edge_uuid,
        expected_revision=0,
        action='merge',
        document_ids=(private_document.document_id,),
    )
    assert (
        _count_total(
            repository,
            allowed_graph_scopes={GRAPH_A},
            allowed_corpus_ids={CORPUS_A},
            filter_document_sources=True,
            require_graph_scope=True,
            require_evidence=True,
            require_document_group_match=True,
        )
        == 0
    )


def test_sample_counts_fail_closed_without_a_shared_document_table(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'no-documents.db'))
    edge_uuid = f'{EDGE_PREFIX}unprovable'
    sample = DatasetSample(
        sample_id='unprovable-document-sample',
        task_id='synthetic-task',
        scenario_id=SCENARIO_ID,
        scenario_version='1',
        question='Unprovable dependency question?',
        answer='Synthetic grounded answer.',
        evidence=[
            EvidenceRef(
                kind='graph_edge',
                source_id=edge_uuid,
                document_id='unprovable-document',
                excerpt='Synthetic relation fact.',
            )
        ],
        status=DatasetStatus.APPROVED,
        provenance=GenerationProvenance(
            graph_version='evidence-sha256:synthetic',
            scenario_snapshot_id=f'{SCENARIO_ID}:1',
            model_id='synthetic-model',
            prompt_version='synthetic-prompt-v1',
            generator_version='synthetic-generator-v1',
            schema_version='dataset.sample.v1',
        ),
        metadata={
            'graph_scope': GRAPH_A,
            'correction_document_ids': ['unprovable-document'],
        },
    )
    clean = _sample(
        sample_id='clean-sample',
        documents=[],
        graph_scope=GRAPH_A,
        question='Clean sample without dependencies?',
    )
    clean = clean.model_copy(
        update={
            'evidence': [
                EvidenceRef(
                    kind='scenario_field',
                    source_id='snapshot:fields',
                    field_path='forces',
                    excerpt='synthetic',
                )
            ]
        }
    )
    samples = DatasetSampleRepository(repository)
    samples.create_many([sample, clean])
    repository._connection.execute(
        'INSERT INTO graph_relation_endpoint_corrections '
        '(graph_scope, edge_uuid, revision, action, endpoint, '
        'original_source_node_uuid, original_target_node_uuid, '
        'source_node_uuid, target_node_uuid, raw_evidence_sha256, '
        'actor, reason, created_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            GRAPH_A,
            edge_uuid,
            1,
            'merge',
            'source',
            'synthetic-source',
            'synthetic-target',
            'synthetic-source',
            'synthetic-merged',
            'a' * 64,
            'synthetic-reviewer',
            'Synthetic merge.',
            '2026-01-01T00:00:00+00:00',
        ),
    )
    repository._connection.executemany(
        'INSERT INTO graph_relation_endpoint_provenance '
        '(graph_scope, edge_uuid, revision, side, document_ids_json, alias_uuid) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        (
            (GRAPH_A, edge_uuid, 1, 'source', '["unprovable-document"]', None),
            (GRAPH_A, edge_uuid, 1, 'target', '[]', None),
        ),
    )
    repository._connection.commit()

    assert (
        _count_total(
            repository,
            allowed_graph_scopes={GRAPH_A},
            allowed_corpus_ids={CORPUS_A},
            filter_document_sources=True,
            require_graph_scope=True,
            require_evidence=True,
            require_document_group_match=True,
        )
        == 1
    )


@pytest.mark.asyncio
async def test_separate_document_store_candidates_fail_closed_while_list_authorizes(
    separate_document_api: SyntheticApi,
) -> None:
    visible_document = _save_document(
        separate_document_api.documents, document_id='separate-visible-document'
    )
    private_document = _save_document(
        separate_document_api.documents,
        document_id='separate-private-document',
        corpus_id=CORPUS_B,
    )
    samples = DatasetSampleRepository(separate_document_api.repository)
    direct_visible = _sample(
        sample_id='separate-direct-visible',
        documents=[visible_document],
        graph_scope=GRAPH_A,
    )
    direct_private = _sample(
        sample_id='separate-direct-private',
        documents=[private_document],
        graph_scope=GRAPH_A,
    )
    scenario_only = _sample(
        sample_id='separate-scenario-only',
        documents=[],
        graph_scope=GRAPH_A,
    ).model_copy(
        update={
            'evidence': [
                EvidenceRef(
                    kind='scenario_field',
                    source_id='snapshot:fields',
                    field_path='forces',
                    excerpt='synthetic',
                )
            ]
        }
    )
    samples.create_many([direct_visible, direct_private, scenario_only])

    separate_document_api.as_principal(_restricted_principal())
    counts = await separate_document_api.client.get('/api/v1/samples/counts')
    assert counts.status_code == 200, counts.text
    # Direct document references cannot be authorized in SQL without the shared
    # table, so only document-free evidence stays a candidate.
    assert counts.json() == {
        'total': 1,
        'by_status': {'approved': 1},
        'by_task': {'synthetic-task': 1},
    }
    page = await separate_document_api.client.get('/api/v1/samples/page', params={'limit': 10})
    assert page.status_code == 200, page.text
    assert page.json()['total'] == counts.json()['total']
    assert page.json()['items'] == []
    assert page.json()['next_offset'] is None
    # The full list still authorizes each row against the separate document store.
    listed = await separate_document_api.client.get('/api/v1/samples')
    assert listed.status_code == 200, listed.text
    assert [item['sample_id'] for item in listed.json()] == ['separate-direct-visible']


def _correction_candidate_filters() -> dict:
    return {
        'allowed_graph_scopes': {GRAPH_A},
        'allowed_corpus_ids': {CORPUS_A},
        'filter_document_sources': True,
        'require_graph_scope': True,
        'require_evidence': True,
        'require_document_group_match': True,
        'require_authorized_corrections': True,
    }


def test_sample_counts_accept_repeated_edge_evidence_with_one_correction(
    synthetic_api: SyntheticApi,
) -> None:
    document = _save_document(synthetic_api.documents, document_id='repeated-edge-document')
    edge_uuid = f'{EDGE_PREFIX}repeated'
    _save_correction(
        synthetic_api.repository,
        edge_uuid=edge_uuid,
        expected_revision=0,
        action='merge',
        document_ids=(document.document_id,),
    )
    single = _graph_edge_sample(
        sample_id='single-edge-sample',
        document=document,
        edge_uuid=edge_uuid,
        pinned=[document.document_id],
    )
    repeated = single.model_copy(
        update={
            'sample_id': 'repeated-edge-sample',
            'evidence': [*single.evidence, single.evidence[-1]],
        }
    )
    DatasetSampleRepository(synthetic_api.repository).create_many([single, repeated])

    assert _count_total(synthetic_api.repository, **_correction_candidate_filters()) == 2


def test_sample_counts_reject_duplicate_document_ids_within_provenance(
    synthetic_api: SyntheticApi,
) -> None:
    document = _save_document(synthetic_api.documents, document_id='duplicate-provenance-doc')
    edge_uuid = f'{EDGE_PREFIX}duplicate-provenance'
    _save_correction(
        synthetic_api.repository,
        edge_uuid=edge_uuid,
        expected_revision=0,
        action='merge',
        document_ids=(document.document_id,),
    )
    sample = _graph_edge_sample(
        sample_id='duplicate-provenance-sample',
        document=document,
        edge_uuid=edge_uuid,
        pinned=[document.document_id],
    )
    DatasetSampleRepository(synthetic_api.repository).create_many([sample])
    connection = synthetic_api.repository._connection
    connection.execute('DROP TRIGGER immutable_graph_relation_endpoint_provenance_update')
    connection.execute(
        'UPDATE graph_relation_endpoint_provenance SET document_ids_json = ? '
        "WHERE edge_uuid = ? AND side = 'source'",
        (json.dumps([document.document_id, document.document_id]), edge_uuid),
    )
    connection.commit()

    assert _count_total(synthetic_api.repository, **_correction_candidate_filters()) == 0


def test_sample_counts_reject_latest_correction_without_provenance_after_prior(
    synthetic_api: SyntheticApi,
) -> None:
    document = _save_document(synthetic_api.documents, document_id='stale-provenance-doc')
    edge_uuid = f'{EDGE_PREFIX}stale-provenance'
    _save_correction(
        synthetic_api.repository,
        edge_uuid=edge_uuid,
        expected_revision=0,
        action='merge',
        document_ids=(document.document_id,),
    )
    synthetic_api.repository._connection.execute(
        'INSERT INTO graph_relation_endpoint_corrections '
        '(graph_scope, edge_uuid, revision, action, endpoint, '
        'original_source_node_uuid, original_target_node_uuid, '
        'source_node_uuid, target_node_uuid, raw_evidence_sha256, '
        'actor, reason, created_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            GRAPH_A,
            edge_uuid,
            2,
            'restore',
            'source',
            'synthetic-source',
            'synthetic-target',
            'synthetic-source',
            'synthetic-target',
            'b' * 64,
            'synthetic-reviewer',
            'Synthetic restore without provenance.',
            '2026-01-02T00:00:00+00:00',
        ),
    )
    synthetic_api.repository._connection.commit()
    legacy = _graph_edge_sample(
        sample_id='stale-provenance-legacy',
        document=document,
        edge_uuid=edge_uuid,
        pinned=None,
    )
    pinned = _graph_edge_sample(
        sample_id='stale-provenance-pinned',
        document=document,
        edge_uuid=edge_uuid,
        pinned=[],
    )
    DatasetSampleRepository(synthetic_api.repository).create_many([legacy, pinned])

    assert _count_total(synthetic_api.repository, **_correction_candidate_filters()) == 0


@pytest.mark.asyncio
async def test_sample_counts_guard_malformed_edge_evidence(synthetic_api: SyntheticApi) -> None:
    document = _save_document(synthetic_api.documents, document_id='guard-edge-document')
    base = _sample(sample_id='guard-base', documents=[document], graph_scope=GRAPH_A)
    payload = base.model_dump(mode='json')
    malformed_edge = dict(payload)
    malformed_edge['sample_id'] = 'guard-malformed-edge'
    malformed_edge['evidence'] = [
        _episode_reference(document).model_dump(mode='json'),
        {
            'kind': 'graph_edge',
            'source_id': 5,
            'document_id': document.document_id,
            'excerpt': 'Synthetic relation fact.',
        },
    ]
    _raw_sample_insert(
        synthetic_api.repository,
        sample_id='guard-malformed-edge',
        payload=json.dumps(malformed_edge),
        created_at='2026-01-01T00:00:01+00:00',
    )
    scalar_evidence = dict(payload)
    scalar_evidence['sample_id'] = 'guard-scalar-edge'
    scalar_evidence['evidence'] = ['scalar-edge', 5, None]
    _raw_sample_insert(
        synthetic_api.repository,
        sample_id='guard-scalar-edge',
        payload=json.dumps(scalar_evidence),
        created_at='2026-01-01T00:00:02+00:00',
    )

    synthetic_api.as_principal(_restricted_principal())
    counts = await synthetic_api.client.get('/api/v1/samples/counts')
    assert counts.status_code == 200, counts.text
    assert counts.json()['total'] == 0
    page = await synthetic_api.client.get('/api/v1/samples/page', params={'limit': 10})
    assert page.status_code == 200, page.text
    assert page.json()['total'] == 0
    assert page.json()['items'] == []


@pytest.mark.asyncio
async def test_sample_search_matches_before_pagination(
    synthetic_api: SyntheticApi,
) -> None:
    document = _save_document(synthetic_api.documents, document_id='search-document')
    repository = synthetic_api.repository
    samples = DatasetSampleRepository(repository)
    matching = []
    for index in range(3):
        sample = _sample(
            sample_id=f'match-sample-{index}',
            documents=[document],
            graph_scope=GRAPH_A,
            question=f'Searchable question {index}?',
        )
        matching.append(sample)
        samples.create_many([sample])
    for index in range(4):
        samples.create_many(
            [
                _sample(
                    sample_id=f'other-sample-{index}',
                    documents=[document],
                    graph_scope=GRAPH_A,
                    question=f'Unrelated question {index}?',
                )
            ]
        )
    _set_created_at(
        repository,
        'dataset_samples',
        'sample_id',
        {
            matching[0].sample_id: '2026-01-01T00:00:00+00:00',
            matching[1].sample_id: '2026-01-02T00:00:00+00:00',
            matching[2].sample_id: '2026-01-03T00:00:00+00:00',
        },
    )

    synthetic_api.as_principal(_restricted_principal())
    response = await synthetic_api.client.get(
        '/api/v1/samples/page',
        params={'search': 'Searchable', 'limit': 1, 'offset': 1},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert [item['sample_id'] for item in payload['items']] == [matching[1].sample_id]
    assert payload['total'] == 3

    by_id = await synthetic_api.client.get(
        '/api/v1/samples/page', params={'search': matching[2].sample_id, 'limit': 5}
    )
    assert by_id.status_code == 200, by_id.text
    assert [item['sample_id'] for item in by_id.json()['items']] == [matching[2].sample_id]
    assert by_id.json()['total'] == 1


@pytest.mark.asyncio
async def test_export_options_aggregate_visible_scope_and_report_truncation(
    synthetic_api: SyntheticApi, monkeypatch
) -> None:
    visible_document = _save_document(
        synthetic_api.documents, document_id='options-visible-document'
    )
    hidden_document = _save_document(
        synthetic_api.documents,
        document_id='options-hidden-document',
        corpus_id=CORPUS_B,
        group_id=GRAPH_B,
    )
    visible_sample = _sample(
        sample_id='options-visible-sample',
        documents=[visible_document],
        graph_scope=GRAPH_A,
        coverage_units=['goal-visible'],
    ).model_copy(update={'task_id': 'options-task-visible'})
    hidden_sample = _sample(
        sample_id='options-hidden-sample',
        documents=[hidden_document],
        graph_scope=GRAPH_B,
        coverage_units=['goal-hidden'],
        question='HIDDEN-OPTION-PAYLOAD',
    ).model_copy(update={'task_id': 'options-task-hidden', 'scenario_id': 'hidden-scenario'})
    DatasetSampleRepository(synthetic_api.repository).create_many([visible_sample, hidden_sample])
    malformed_payload = '{"broken":' + 'm' * 50_000
    _raw_sample_insert(
        synthetic_api.repository,
        sample_id='options-malformed-sample',
        task_id='options-task-malformed',
        payload=malformed_payload,
        created_at='2020-01-01T00:00:00+00:00',
    )
    hydrated: list[str] = []
    original_validate = DatasetSample.model_validate_json

    def tracking_validate(cls, payload, *args, **kwargs):
        hydrated.append(str(payload))
        return original_validate(payload, *args, **kwargs)

    monkeypatch.setattr(
        DatasetSample, 'model_validate_json', classmethod(tracking_validate), raising=True
    )
    synthetic_api.as_principal(_restricted_principal())
    response = await synthetic_api.client.get('/api/v1/datasets/export/options')
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['approved_total'] == 1
    assert payload['tasks'] == ['options-task-visible']
    assert payload['tasks_total'] == 1
    assert payload['sample_ids'] == ['options-visible-sample']
    assert payload['sample_ids_total'] == 1
    assert payload['coverage_units'] == ['goal-visible']
    assert payload['corpus_ids'] == [CORPUS_A]
    assert payload['graph_scopes'] == [GRAPH_A]
    assert payload['any_truncated'] is False
    assert 'HIDDEN-OPTION-PAYLOAD' not in response.text
    assert hydrated == []

    synthetic_api.as_principal(
        BusinessPrincipal(
            subject='synthetic-admin',
            roles={BusinessRole.SYSTEM_ADMIN},
            graph_scopes={GRAPH_A, GRAPH_B},
            corpus_ids={CORPUS_A, CORPUS_B},
        )
    )
    limited = await synthetic_api.client.get('/api/v1/datasets/export/options', params={'limit': 1})
    assert limited.status_code == 200, limited.text
    limited_payload = limited.json()
    assert limited_payload['approved_total'] == 2
    assert limited_payload['sample_ids_total'] == 2
    assert len(limited_payload['sample_ids']) == 1
    assert limited_payload['sample_ids_truncated'] is True
    assert limited_payload['tasks_total'] == 2
    assert len(limited_payload['tasks']) == 1
    assert limited_payload['tasks_truncated'] is True
    assert limited_payload['any_truncated'] is True
    assert hydrated == []

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty = await synthetic_api.client.get('/api/v1/datasets/export/options')
    assert empty.status_code == 200
    assert empty.json()['approved_total'] == 0
    assert empty.json()['sample_ids'] == []
    assert empty.json()['corpus_ids'] == []


@pytest.mark.asyncio
async def test_document_stats_and_list_pagination_are_scope_filtered(
    synthetic_api: SyntheticApi,
) -> None:
    _save_document(synthetic_api.documents, document_id='stats-ready', title='Ready')
    synthetic_api.documents._connection.execute(
        'UPDATE business_documents SET payload = json_set(payload, '
        "'$.ingest_status', 'not_started') WHERE document_id = ?",
        ('stats-ready',),
    )
    synthetic_api.documents._connection.commit()
    unresolved = _save_document(
        synthetic_api.documents, document_id='stats-unresolved', title='Unresolved'
    )
    _save_document(
        synthetic_api.documents,
        document_id='stats-hidden',
        corpus_id=CORPUS_B,
        group_id=GRAPH_B,
    )
    # Mark one visible document as having an unresolved visual page.
    page = unresolved.pages[0].model_copy(update={'image_status': 'unresolved'})
    updated = unresolved.model_copy(update={'pages': [page]})
    synthetic_api.documents.update(updated)
    failed = _save_document(
        synthetic_api.documents, document_id='stats-failed-copy', title='Failed'
    )
    synthetic_api.documents._connection.execute(
        "UPDATE business_documents SET payload = json_set(payload, '$.ingest_status', 'failed') "
        'WHERE document_id = ?',
        (failed.document_id,),
    )
    synthetic_api.documents._connection.commit()

    synthetic_api.as_principal(_restricted_principal())
    stats = await synthetic_api.client.get('/api/v1/documents/stats')
    assert stats.status_code == 200, stats.text
    stats_payload = stats.json()
    assert stats_payload['total'] == 3
    assert stats_payload['documents_ready_for_ingestion'] == 1
    assert stats_payload['documents_failed_ingestion'] == 1
    assert stats_payload['unresolved_page_count'] == 1

    first = await synthetic_api.client.get('/api/v1/documents', params={'limit': 1})
    second = await synthetic_api.client.get('/api/v1/documents', params={'limit': 1, 'offset': 1})
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.headers['X-Total-Count'] == '3'
    assert first.headers['X-Limit'] == '1'
    assert first.headers['X-Offset'] == '0'
    assert first.headers['X-Next-Offset'] == '1'
    assert len(first.json()) == 1
    assert len(second.json()) == 1

    synthetic_api.as_principal(_restricted_principal(graph_scopes=set(), corpus_ids=set()))
    empty_stats = await synthetic_api.client.get('/api/v1/documents/stats')
    assert empty_stats.status_code == 200
    assert empty_stats.json() == {
        'total': 0,
        'documents_ready_for_ingestion': 0,
        'documents_failed_ingestion': 0,
        'unresolved_page_count': 0,
    }


@pytest.mark.asyncio
async def test_task_list_supports_offset_pagination_and_total_headers(
    synthetic_api: SyntheticApi,
) -> None:
    task_rows = [
        ('aaaaaaaa-1111-4111-8111-111111111111', GRAPH_A, '2026-01-03T00:00:00+00:00'),
        ('bbbbbbbb-2222-4222-8222-222222222222', GRAPH_A, '2026-01-02T00:00:00+00:00'),
        ('cccccccc-3333-4333-8333-333333333333', GRAPH_B, '2026-01-01T00:00:00+00:00'),
    ]
    for task_id, graph_scope, timestamp in task_rows:
        synthetic_api.repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                task_id,
                'dataset_generation',
                SCENARIO_ID,
                1,
                graph_scope,
                'queued',
                0,
                None,
                None,
                timestamp,
                timestamp,
            ),
        )
    synthetic_api.repository._connection.commit()
    synthetic_api.as_principal(_restricted_principal())
    first = await synthetic_api.client.get('/api/v1/tasks', params={'limit': 1})
    second = await synthetic_api.client.get('/api/v1/tasks', params={'limit': 1, 'offset': 1})
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.headers['X-Total-Count'] == '2'
    assert first.headers['X-Limit'] == '1'
    assert first.headers['X-Offset'] == '0'
    assert first.headers['X-Next-Offset'] == '1'
    assert [item['task_id'] for item in first.json()] == ['aaaaaaaa-1111-4111-8111-111111111111']
    assert [item['task_id'] for item in second.json()] == ['bbbbbbbb-2222-4222-8222-222222222222']
    assert 'X-Next-Offset' not in second.headers


@pytest.mark.asyncio
async def test_export_options_graph_scope_union_total_is_exact_beyond_source_limits(
    synthetic_api: SyntheticApi,
) -> None:
    documents = {}
    for scope in ('scope-a', 'scope-b', 'scope-z'):
        documents[scope] = _save_document(
            synthetic_api.documents,
            document_id=f'union-document-{scope}',
            group_id=scope,
            title=f'Union document {scope}',
        )
    samples = DatasetSampleRepository(synthetic_api.repository)
    samples.create_many(
        [
            _sample(
                sample_id='union-sample-a',
                documents=[documents['scope-a']],
                graph_scope='scope-a',
            ),
            _sample(
                sample_id='union-sample-z',
                documents=[documents['scope-z']],
                graph_scope='scope-z',
            ),
        ]
    )
    synthetic_api.as_principal(
        BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )

    limited = await synthetic_api.client.get('/api/v1/datasets/export/options', params={'limit': 1})
    assert limited.status_code == 200, limited.text
    limited_payload = limited.json()
    # Sample scopes are {scope-a, scope-z}; document scopes are {scope-b, scope-z}.
    # The capped source lists each contain one value, while the true distinct
    # union is {scope-a, scope-b, scope-z} (overlap scope-z, disjoint scope-a/b).
    assert limited_payload['graph_scopes'] == ['scope-a']
    assert limited_payload['graph_scopes_total'] == 3
    assert limited_payload['graph_scopes_truncated'] is True
    assert limited_payload['any_truncated'] is True

    full = await synthetic_api.client.get('/api/v1/datasets/export/options', params={'limit': 10})
    assert full.status_code == 200, full.text
    full_payload = full.json()
    assert full_payload['graph_scopes'] == ['scope-a', 'scope-b', 'scope-z']
    assert full_payload['graph_scopes_total'] == 3
    assert full_payload['graph_scopes_truncated'] is False
