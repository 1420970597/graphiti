from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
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
from graph_service.business.generation import DatasetSampleRepository
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
)
from graph_service.business.generation_router import (
    router as generation_router,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import (
    _get_document_store,
    get_job_queue,
)
from graph_service.business.jobs_router import (
    router as jobs_router,
)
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


@pytest_asyncio.fixture
async def synthetic_api(tmp_path) -> AsyncIterator[SyntheticApi]:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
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
    assert loaded == [str(visible_one.job_id)]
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
