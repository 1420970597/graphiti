from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.dataset_quality import (
    METRICS_INVALID_SCOPE_DETAIL,
    SCOPE_NOT_ASSIGNED_DETAIL,
    DatasetQualityScopeDenied,
    DatasetQualityScopeRequest,
    evaluate_dataset_quality,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import DatasetSampleRepository
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

CORPUS_A = 'quality-corpus-a'
CORPUS_B = 'quality-corpus-b'
GRAPH_A = 'quality-graph-a'
GRAPH_B = 'quality-graph-b'


def _document(
    document_id: str,
    *,
    corpus_id: str,
    graph_scope: str,
    text: str,
):
    chunk_id = f'{document_id}:chunk-0'
    chunk_sha256 = hashlib.sha256(text.encode()).hexdigest()
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=graph_scope,
        text=text,
        text_sha256=chunk_sha256,
        page_start=1,
        page_end=1,
        source_locators=(),
        parser_version='quality-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        enrichment_model_ids=(),
    )
    return SimpleNamespace(
        document_id=document_id,
        group_id=graph_scope,
        corpus_id=corpus_id,
        title=f'Source {document_id}',
        file_name=f'{document_id}.pdf',
        file_sha256=hashlib.sha256(f'{document_id}:file'.encode()).hexdigest(),
        source_format='pdf',
        ingest_status='completed',
        parser_version='quality-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        page_count=1,
        chunks=[chunk],
        author='',
        source_url='',
        authorization_note='',
        usage_note='',
    )


class FakeDocumentStore:
    def __init__(self, documents: dict[str, Any]) -> None:
        self.documents = documents

    def get(self, document_id: str):
        return self.documents.get(document_id)


def _sample_for_document(
    document: Any,
    *,
    sample_id: str,
    status: DatasetStatus,
    question: str,
    category: str | None = None,
) -> DatasetSample:
    chunk = document.chunks[0]
    evidence = EvidenceRef(
        kind='episode',
        source_id=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}')),
        document_id=document.document_id,
        source_title=document.title,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        excerpt=chunk.text,
        file_sha256=document.file_sha256,
        chunk_id=chunk.chunk_id,
        chunk_sha256=chunk.text_sha256,
        parser_version=chunk.parser_version,
        chunking_strategy_version=chunk.chunking_strategy_version,
        enrichment_model_ids=(),
    )
    metadata: dict[str, Any] = {'graph_scope': document.group_id}
    if category is not None:
        metadata['category'] = category
    return DatasetSample(
        sample_id=sample_id,
        task_id='quality-task-1',
        scenario_id='quality-scenario-1',
        scenario_version='1',
        question=question,
        answer=f'Answer for {sample_id}',
        evidence=[evidence],
        coverage_units=[f'coverage:{sample_id}'],
        status=status,
        provenance=GenerationProvenance(
            graph_version='graph-version-1',
            scenario_snapshot_id='quality-scenario-1:1',
            model_id='quality-model-1',
            prompt_version='quality-prompt-1',
            generator_version='quality-generator-1',
            schema_version='dataset.sample.v2',
        ),
        metadata=metadata,
    )


@pytest.fixture
def quality_state(tmp_path: Path):
    repository = BusinessRepository(str(tmp_path / 'quality.db'))
    documents = FakeDocumentStore(
        {
            'doc-a': _document(
                'doc-a',
                corpus_id=CORPUS_A,
                graph_scope=GRAPH_A,
                text='PRIVATE-SAMPLE-EVIDENCE-A.',
            ),
            'doc-b': _document(
                'doc-b',
                corpus_id=CORPUS_B,
                graph_scope=GRAPH_B,
                text='PRIVATE-SAMPLE-EVIDENCE-B.',
            ),
            'doc-c': _document(
                'doc-c',
                corpus_id=CORPUS_B,
                graph_scope=GRAPH_A,
                text='PRIVATE-SAMPLE-EVIDENCE-C.',
            ),
            'doc-d': _document(
                'doc-d',
                corpus_id=CORPUS_A,
                graph_scope=GRAPH_B,
                text='PRIVATE-SAMPLE-EVIDENCE-D.',
            ),
        }
    )
    samples = DatasetSampleRepository(repository)
    samples.create_many(
        [
            _sample_for_document(
                documents.documents['doc-a'],
                sample_id='sample-a',
                status=DatasetStatus.APPROVED,
                question='PRIVATE-QUESTION-A?',
                category='alpha',
            ),
            _sample_for_document(
                documents.documents['doc-b'],
                sample_id='sample-b',
                status=DatasetStatus.NEEDS_REVIEW,
                question='PRIVATE-QUESTION-B?',
            ),
            _sample_for_document(
                documents.documents['doc-c'],
                sample_id='sample-c',
                status=DatasetStatus.REJECTED,
                question='PRIVATE-QUESTION-C?',
            ),
            _sample_for_document(
                documents.documents['doc-d'],
                sample_id='sample-d',
                status=DatasetStatus.DRAFT,
                question='PRIVATE-QUESTION-D?',
            ),
        ]
    )
    try:
        yield repository, samples, documents
    finally:
        repository.close()


def test_quality_metrics_scope_isolation_by_graph_and_corpus(quality_state) -> None:
    repository, samples, documents = quality_state

    scoped_principal = BusinessPrincipal(
        subject='quality-scoped-reader',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_A},
    )
    report = evaluate_dataset_quality(
        DatasetQualityScopeRequest(duplicate_format='alpaca', category_metadata_key='category'),
        repository=samples,
        business_repository=repository,
        document_store=documents,  # type: ignore[arg-type]
        principal=scoped_principal,
    )

    assert report.sample_count == 1
    assert report.coverage.sample_coverage_rate.numerator == 1
    assert report.coverage.sample_coverage_rate.rate == 1.0
    assert report.category_distribution.counts == {'alpha': 1}
    assert report.source_distribution.document_sample_counts == {'doc-a': 1}
    assert report.evidence_support.support_rate.numerator == 1
    assert report.human_approval.status_counts == {
        'approved': 1,
        'draft': 0,
        'needs_review': 0,
        'rejected': 0,
    }

    with pytest.raises(DatasetQualityScopeDenied):
        evaluate_dataset_quality(
            DatasetQualityScopeRequest(duplicate_format='alpaca', graph_scopes=[GRAPH_B]),
            repository=samples,
            business_repository=repository,
            document_store=documents,  # type: ignore[arg-type]
            principal=scoped_principal,
        )
    with pytest.raises(DatasetQualityScopeDenied):
        evaluate_dataset_quality(
            DatasetQualityScopeRequest(duplicate_format='alpaca', corpus_ids=[CORPUS_B]),
            repository=samples,
            business_repository=repository,
            document_store=documents,  # type: ignore[arg-type]
            principal=scoped_principal,
        )

    unscoped = evaluate_dataset_quality(
        DatasetQualityScopeRequest(duplicate_format='alpaca'),
        repository=samples,
        business_repository=repository,
        document_store=documents,  # type: ignore[arg-type]
        principal=BusinessPrincipal(
            subject='quality-no-scope-reader',
            roles={BusinessRole.DATA_PREPARER},
            corpus_ids=set(),
            graph_scopes=set(),
        ),
    )
    assert unscoped.sample_count == 0
    assert unscoped.human_approval.approval_rate.rate is None

    admin_report = evaluate_dataset_quality(
        DatasetQualityScopeRequest(duplicate_format='alpaca'),
        repository=samples,
        business_repository=repository,
        document_store=documents,  # type: ignore[arg-type]
        principal=BusinessPrincipal(subject='quality-admin', roles={BusinessRole.DATA_ADMIN}),
    )
    assert admin_report.sample_count == 4
    assert admin_report.human_approval.status_counts == {
        'approved': 1,
        'draft': 1,
        'needs_review': 1,
        'rejected': 1,
    }


@pytest.mark.asyncio
async def test_quality_metrics_api_enforces_auth_and_returns_metrics(quality_state) -> None:
    repository, _samples, documents = quality_state
    principal = BusinessPrincipal(
        subject='quality-api-reader',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_A},
    )
    overrides = {
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
        get_business_principal: lambda: principal,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://quality.test'
        ) as client:
            response = await client.post(
                '/api/v1/datasets/quality/metrics',
                json={'duplicate_format': 'alpaca', 'category_metadata_key': 'category'},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload['sample_count'] == 1
            assert payload['category_distribution']['counts'] == {'alpha': 1}
            assert payload['policy']['thresholds_applied'] is False
            assert 'PRIVATE-QUESTION-A' not in response.text
            assert 'PRIVATE-SAMPLE-EVIDENCE-A' not in response.text

            denied = await client.post(
                '/api/v1/datasets/quality/metrics',
                json={'duplicate_format': 'alpaca', 'graph_scopes': [GRAPH_B]},
            )
            assert denied.status_code == 403
            assert denied.json() == {'detail': SCOPE_NOT_ASSIGNED_DETAIL}

            invalid = await client.post(
                '/api/v1/datasets/quality/metrics',
                json={'duplicate_format': 'sharegpt', 'instruction': 'override'},
            )
            assert invalid.status_code == 422

            invalid_projection = await client.post(
                '/api/v1/datasets/quality/metrics',
                json={'duplicate_format': 'dpo'},
            )
            assert invalid_projection.status_code == 422
            assert invalid_projection.json() == {'detail': METRICS_INVALID_SCOPE_DETAIL}
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
