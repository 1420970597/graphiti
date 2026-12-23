from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
)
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

from graph_service.business.auth import get_business_user_store
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    CoverageResult,
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationResult,
    _evidence_digest,
    _stage_source_record,
    generation_request_identity_payload,
    scenario_field_evidence,
)
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
)
from graph_service.business.generation_router import router as generation_router
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import (
    _get_document_store,
    get_job_queue,
)
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provider_config import PROVIDER_CONFIG_FINGERPRINT_KEY
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.zep_graphiti import get_graphiti

GRAPH_SCOPE = 'question-review-graph'
CORPUS_A = 'question-review-corpus-a'
CORPUS_B = 'question-review-corpus-b'
OTHER_GRAPH = 'question-review-other-graph'
PASSWORD = 'question-review-password-123'
GOAL = 'goal-a'
THINK_TEMPLATE = 'Think through the evidence.'
ANSWER_TEMPLATE = 'Write a grounded answer.'
THINK_VERSION = 'think.v1'
ANSWER_VERSION = 'answer.v1'
QUESTION_PROMPT_VERSION = 'question.v1'
EDGE_NAME = 'RELATES_TO'
SOURCE_NODE = 'entity-alpha'
TARGET_NODE = 'entity-beta'
SECRET_MARKERS = (
    'SECRET-PROVIDER-PAYLOAD',
    'SECRET-API-KEY',
    'SECRET-RAW-RESPONSE',
    'SECRET-ANSWER-TEXT',
    'SECRET-THINK-TEXT',
)


def _template_version(version: str, template: str) -> str:
    import hashlib

    return f'{version}.{hashlib.sha256(template.encode()).hexdigest()}'


def _save_document(
    store: DocumentStore,
    *,
    document_id: str,
    corpus_id: str = CORPUS_A,
    title: str = 'Synthetic question review source',
) -> StoredDocument:
    content = f'Synthetic evidence text for {document_id}.'
    page = PageContent(document_id=document_id, page_number=1, text=content)
    chunk = DocumentChunk(
        chunk_id=f'{corpus_id}:{document_id}:0',
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=GRAPH_SCOPE,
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
        group_id=GRAPH_SCOPE,
        storage_key=f'{document_id}.pdf',
        pages=[page],
        chunks=[chunk],
    )
    saved, created = store.save(document)
    assert created is True
    completed = store.set_ingest_status(document_id, 'completed')
    assert completed is not None
    return completed


class SyntheticGraphiti:
    def __init__(self) -> None:
        self.edge_records: dict[str, SimpleNamespace] = {}
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuids=self._get_edges))

    def register_edge(
        self,
        *,
        edge_uuid: str,
        episode_id: str,
        fact: str,
        graph_scope: str = GRAPH_SCOPE,
    ) -> None:
        self.edge_records[edge_uuid] = SimpleNamespace(
            uuid=edge_uuid,
            group_id=graph_scope,
            fact=fact,
            name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE,
            target_node_uuid=TARGET_NODE,
            episodes=[episode_id],
        )

    async def _get_edges(self, uuids: list[str], group_id: str) -> list[SimpleNamespace]:
        return [
            edge
            for edge_uuid in uuids
            if (edge := self.edge_records.get(edge_uuid)) is not None and edge.group_id == group_id
        ]


def _episode_reference(document: StoredDocument) -> EvidenceRef:
    chunk = document.chunks[0]
    episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    return EvidenceRef(
        kind='episode',
        source_id=episode_id,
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


def _create_task(
    repository: BusinessRepository,
) -> tuple[ScenarioSnapshot, Any]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Question review scenario',
            initial_situation={'area': 'synthetic-area'},
            forces=[{'unit': 'synthetic-unit'}],
        )
    )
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
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope=GRAPH_SCOPE,
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=GRAPH_SCOPE,
        )
    )
    return snapshot, task


def _candidate_sample(
    repository: BusinessRepository,
    graph: SyntheticGraphiti,
    *,
    task: Any,
    snapshot: ScenarioSnapshot,
    document: StoredDocument,
    edge_uuid: str,
    question: str,
    goal: str = GOAL,
    status: DatasetStatus = DatasetStatus.NEEDS_REVIEW,
) -> DatasetSample:
    episode_reference = _episode_reference(document)
    edge_fact = f'Synthetic relation fact for {edge_uuid}.'
    edge_reference = EvidenceRef(
        kind='graph_edge',
        source_id=edge_uuid,
        document_id=episode_reference.document_id,
        source_title=episode_reference.source_title,
        page_start=episode_reference.page_start,
        page_end=episode_reference.page_end,
        source_locators=episode_reference.source_locators,
        excerpt=edge_fact,
        file_sha256=episode_reference.file_sha256,
        chunk_id=episode_reference.chunk_id,
        chunk_sha256=episode_reference.chunk_sha256,
        parser_version=episode_reference.parser_version,
        chunking_strategy_version=episode_reference.chunking_strategy_version,
        enrichment_model_ids=episode_reference.enrichment_model_ids,
        episode_source_ids=(episode_reference.source_id,),
        relation_name=EDGE_NAME,
        source_node_uuid=SOURCE_NODE,
        target_node_uuid=TARGET_NODE,
    )
    graph.register_edge(
        edge_uuid=edge_uuid,
        episode_id=episode_reference.source_id,
        fact=edge_fact,
    )
    repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid=edge_uuid,
        status='supported',
        reviewer='synthetic-reviewer',
        note='Synthetic evidence supports the relation.',
        evidence_sha256=relation_evidence_hash(
            edge_fact,
            [episode_reference],
            graph_scope=GRAPH_SCOPE,
            edge_uuid=edge_uuid,
            edge_name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE,
            target_node_uuid=TARGET_NODE,
        ),
    )
    graph_evidence = [edge_reference, episode_reference]
    question_stage = _stage_source_record(
        graph_evidence,
        prompt_version=QUESTION_PROMPT_VERSION,
        goal=goal,
        budget=1,
    )
    think_prompt_version = _template_version(THINK_VERSION, THINK_TEMPLATE)
    answer_prompt_version = _template_version(ANSWER_VERSION, ANSWER_TEMPLATE)
    stage_sources = {
        'question': question_stage,
        'think': {
            'prompt_version': think_prompt_version,
            'source_keys': [_source_key(reference) for reference in graph_evidence],
            'source_sha256': _evidence_digest(graph_evidence),
        },
        'answer': {
            'prompt_version': answer_prompt_version,
            'source_keys': [_source_key(reference) for reference in graph_evidence],
            'source_sha256': _evidence_digest(graph_evidence),
        },
    }
    scenario_references = scenario_field_evidence(snapshot)
    metadata: dict[str, Any] = {
        'graph_scope': GRAPH_SCOPE,
        'scenario_evidence_version': 'snapshot-fields.v2',
        'include_think': True,
        'coverage_goals': [goal],
        'stage_sources_version': 'stage-sources.v1',
        'stage_sources': stage_sources,
        'think_template_version': THINK_VERSION,
        'think_template_snapshot': THINK_TEMPLATE,
        'answer_template_version': ANSWER_VERSION,
        'answer_template_snapshot': ANSWER_TEMPLATE,
        'provider_payload': {'raw': 'SECRET-PROVIDER-PAYLOAD'},
        'api_key': 'SECRET-API-KEY',
        'raw_response': 'SECRET-RAW-RESPONSE',
    }
    return DatasetSample(
        sample_id=str(uuid4()),
        task_id=str(task.task_id),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question=question,
        think='SECRET-THINK-TEXT',
        answer='SECRET-ANSWER-TEXT',
        instruction='Use only the provided evidence.',
        scenario_context=json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True),
        evidence=[*graph_evidence, *scenario_references],
        coverage_units=[goal, f'graph_edge:{edge_uuid}'],
        status=status,
        provenance=GenerationProvenance(
            graph_version=f'evidence-sha256:{_evidence_digest(graph_evidence)}',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='test-model',
            prompt_version=(
                f'{QUESTION_PROMPT_VERSION};think.{think_prompt_version};'
                f'answer.{answer_prompt_version}'
            ),
            generator_version='single-turn.v1',
            schema_version='dataset.sample.v2',
            generation_stages={
                'question': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version=QUESTION_PROMPT_VERSION,
                    parameters={'temperature': 0.2},
                ),
                'think': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version=think_prompt_version,
                    parameters={'temperature': 0.2},
                ),
                'answer': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version=answer_prompt_version,
                    parameters={'temperature': 0.2},
                ),
            },
        ),
        metadata=metadata,
    )


def _source_key(reference: EvidenceRef) -> str:
    return f'{reference.kind}:{reference.source_id}'


def _generation_result(task: Any, samples: list[DatasetSample]) -> GenerationResult:
    return GenerationResult(
        task_id=str(task.task_id),
        sample_ids=[sample.sample_id for sample in samples],
        status=TaskStatus.REVIEW,
        question_count=len(samples),
        retrieved_evidence_count=2 * len(samples),
        duplicate_question_count=0,
        unsupported_question_count=0,
        coverage_goals=[GOAL],
        coverage=[
            CoverageResult(
                goal=GOAL,
                matched=True,
                evidence_count=2,
                generated_question_count=len(samples),
                duplicate_question_count=0,
                unsupported_question_count=0,
                supported_sample_count=len(samples),
                status='covered',
            )
        ],
        uncovered_goals=[],
        stop_reason='question_budget_exhausted',
        coverage_note='Synthetic coverage report for the question review view.',
    )


def _persist_generation_result(
    *,
    repository: BusinessRepository,
    queue: SQLiteJobQueue,
    snapshot: ScenarioSnapshot,
    task: Any,
    samples: list[DatasetSample],
    corpus_ids: list[str] | None = None,
) -> tuple[Any, GenerationResult]:
    request = GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=len(samples),
        coverage_goals=[GOAL],
        think_template_version=THINK_VERSION,
        think_template=THINK_TEMPLATE,
        answer_template_version=ANSWER_VERSION,
        answer_template=ANSWER_TEMPLATE,
        instruction='Use only the provided evidence.',
    )
    request_fields = {
        'task_id': str(task.task_id),
        'request': generation_request_identity_payload(request),
        'graph_scope': GRAPH_SCOPE,
        'corpus_ids': list(corpus_ids or [CORPUS_A]),
        'all_scopes': False,
        'generation_parameters': GenerationModelParameters().model_dump(mode='json'),
        'actor': 'synthetic-preparer',
    }
    payload = {
        **request_fields,
        'model_id': 'test-model',
        'base_url': 'https://llm.example/v1',
        PROVIDER_CONFIG_FINGERPRINT_KEY: 'a' * 64,
        'actor_user_id': 'synthetic-actor-user-id',
    }
    job = queue.enqueue(
        'dataset_generation',
        payload,
        request_identity_payload={
            **request_fields,
            'model_id': 'test-model',
            'base_url': 'https://llm.example/v1',
        },
    )
    claimed = queue.claim_next('question-review-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.job_id == job.job_id
    assert claimed.lease_token is not None
    result = _generation_result(task, samples)
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=result,
    )
    completed = queue.complete(
        claimed.job_id,
        claimed.lease_token,
        result=result.model_dump(mode='json'),
    )
    return completed, result


class QuestionReviewHarness:
    def __init__(
        self,
        *,
        client: AsyncClient,
        repository: BusinessRepository,
        documents: DocumentStore,
        users: BusinessUserStore,
        queue: SQLiteJobQueue,
        graph: SyntheticGraphiti,
    ) -> None:
        self.client = client
        self.repository = repository
        self.documents = documents
        self.users = users
        self.queue = queue
        self.graph = graph
        self.samples = DatasetSampleRepository(repository)

    def create_user(
        self,
        username: str,
        *,
        roles: list[str],
        corpus_ids: set[str] | None,
        graph_scopes: set[str] | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        user = self.users.create_user(
            username=username,
            password=PASSWORD,
            roles=roles,
            corpus_ids=corpus_ids,
            graph_scopes=graph_scopes,
        )
        session = self.users.create_session(username, PASSWORD)
        assert session is not None
        return user, {'Authorization': f'Bearer {session[0]}'}


@asynccontextmanager
async def _open_harness(tmp_path) -> AsyncIterator[QuestionReviewHarness]:
    database = str(tmp_path / 'business.db')
    repository = BusinessRepository(database)
    documents = DocumentStore(database, str(tmp_path / 'documents'))
    users = BusinessUserStore(database, audit_repository=repository)
    queue = SQLiteJobQueue(database)
    graph = SyntheticGraphiti()
    api = FastAPI()
    api.include_router(generation_router)
    api.include_router(jobs_router)
    api.dependency_overrides[get_business_user_store] = lambda: users
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_document_store] = lambda: documents
    api.dependency_overrides[_get_document_store] = lambda: documents
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_dataset_sample_repository] = lambda: DatasetSampleRepository(
        repository
    )
    api.dependency_overrides[get_graphiti] = lambda: graph
    try:
        async with AsyncClient(
            transport=ASGITransport(app=api), base_url='http://question-review.test'
        ) as client:
            yield QuestionReviewHarness(
                client=client,
                repository=repository,
                documents=documents,
                users=users,
                queue=queue,
                graph=graph,
            )
    finally:
        queue.close()
        users.close()
        documents.close()
        repository.close()


@pytest_asyncio.fixture
async def harness(tmp_path) -> AsyncIterator[QuestionReviewHarness]:
    async with _open_harness(tmp_path) as value:
        yield value


def _setup_task_and_samples(
    harness: QuestionReviewHarness,
    *,
    sample_specs: list[tuple[str, str]] | None = None,
    corpus_ids: list[str] | None = None,
):
    snapshot, task = _create_task(harness.repository)
    document_a = _save_document(harness.documents, document_id='doc-a')
    document_b = _save_document(
        harness.documents,
        document_id='doc-b',
        corpus_id=CORPUS_B,
        title='Synthetic restricted corpus source',
    )
    specs = sample_specs or [('doc-a', 'Question for doc A?')]
    samples: list[DatasetSample] = []
    for index, (document_id, question) in enumerate(specs):
        document = document_a if document_id == 'doc-a' else document_b
        samples.append(
            _candidate_sample(
                harness.repository,
                harness.graph,
                task=task,
                snapshot=snapshot,
                document=document,
                edge_uuid=f'edge-{index}',
                question=question,
            )
        )
    job, result = _persist_generation_result(
        repository=harness.repository,
        queue=harness.queue,
        snapshot=snapshot,
        task=task,
        samples=samples,
        corpus_ids=corpus_ids,
    )
    return snapshot, task, samples, job, result


@pytest.mark.asyncio
async def test_question_candidates_require_signed_in_active_role_and_current_scope(
    harness: QuestionReviewHarness,
) -> None:
    _snapshot, task, samples, _job, _result = _setup_task_and_samples(
        harness,
        sample_specs=[
            ('doc-a', 'First question?'),
            ('doc-a', 'Second question?'),
        ],
    )
    url = f'/api/v1/tasks/{task.task_id}/question-candidates'

    unauthenticated = await harness.client.get(url)
    assert unauthenticated.status_code == 401
    assert unauthenticated.json() == {'detail': 'business login required'}

    invalid = await harness.client.get(url, headers={'Authorization': 'Bearer invalid'})
    assert invalid.status_code == 401
    assert invalid.json() == {'detail': 'business session is invalid or expired'}

    reviewer, reviewer_headers = harness.create_user(
        'question-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    response = await harness.client.get(url, headers=reviewer_headers)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['task_id'] == str(task.task_id)
    assert payload['graph_scope'] == GRAPH_SCOPE
    assert payload['total'] == 2
    assert payload['limit'] == 25
    assert payload['offset'] == 0
    assert payload['next_offset'] is None
    assert {item['sample_id'] for item in payload['items']} == {
        sample.sample_id for sample in samples
    }
    assert len(payload['revision']) == 64
    first = next(item for item in payload['items'] if item['sample_id'] == samples[0].sample_id)
    assert first['question'] == 'First question?'
    assert first['status'] == 'needs_review'
    assert first['coverage_units'] == [GOAL, 'graph_edge:edge-0']
    assert first['stage_sources']['question']['goal'] == GOAL
    assert first['stage_sources']['question']['budget'] == 1
    assert first['stage_sources']['question']['prompt_version'] == QUESTION_PROMPT_VERSION
    document_a = harness.documents.get('doc-a')
    assert document_a is not None
    assert first['stage_sources']['question']['source_keys'] == [
        'graph_edge:edge-0',
        f'episode:{_episode_reference(document_a).source_id}',
    ]
    assert first['question_model_id'] == 'test-model'
    assert first['question_prompt_version'] == QUESTION_PROMPT_VERSION
    loaded_first = harness.samples.get_with_updated_at(samples[0].sample_id)
    assert loaded_first is not None
    assert first['revision'] == loaded_first[1]
    assert first['evidence'][0]['kind'] == 'graph_edge'
    assert all(marker not in response.text for marker in SECRET_MARKERS)
    assert 'answer' not in first
    assert 'think' not in first
    assert 'metadata' not in first
    assert 'provider_payload' not in response.text

    wrong_graph, wrong_graph_headers = harness.create_user(
        'wrong-graph-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={OTHER_GRAPH},
    )
    wrong_graph_response = await harness.client.get(url, headers=wrong_graph_headers)
    assert wrong_graph_response.status_code == 404
    assert wrong_graph_response.json() == {'detail': 'dataset task not found'}
    assert 'total' not in wrong_graph_response.text

    wrong_corpus, wrong_corpus_headers = harness.create_user(
        'wrong-corpus-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_B},
        graph_scopes={GRAPH_SCOPE},
    )
    wrong_corpus_response = await harness.client.get(url, headers=wrong_corpus_headers)
    assert wrong_corpus_response.status_code == 404
    assert wrong_corpus_response.json() == {'detail': 'dataset task not found'}

    harness.users.update_user(
        reviewer['user_id'],
        {'roles': ['read_only'], 'corpus_ids': {CORPUS_A}, 'graph_scopes': {GRAPH_SCOPE}},
    )
    read_only_response = await harness.client.get(url, headers=reviewer_headers)
    assert read_only_response.status_code == 200, read_only_response.text
    assert read_only_response.json()['total'] == 0
    assert read_only_response.json()['items'] == []

    approved = samples[0].model_copy(update={'status': DatasetStatus.APPROVED})
    harness.samples.update_review(approved)
    approved_response = await harness.client.get(url, headers=reviewer_headers)
    assert approved_response.status_code == 200, approved_response.text
    assert approved_response.json()['total'] == 1
    assert [item['sample_id'] for item in approved_response.json()['items']] == [
        samples[0].sample_id
    ]
    assert approved_response.json()['items'][0]['status'] == 'approved'

    harness.users.update_user(
        reviewer['user_id'],
        {
            'roles': ['reviewer'],
            'corpus_ids': {CORPUS_A},
            'graph_scopes': {OTHER_GRAPH},
        },
    )
    scope_lost = await harness.client.get(url, headers=reviewer_headers)
    assert scope_lost.status_code == 404
    assert scope_lost.json() == {'detail': 'dataset task not found'}

    harness.users.update_user(reviewer['user_id'], {'is_active': False})
    inactive = await harness.client.get(url, headers=reviewer_headers)
    assert inactive.status_code == 401
    assert inactive.json() == {'detail': 'business session is invalid or expired'}
    # Unused variables above document independent account sessions for scope tests.
    assert wrong_graph['user_id'] != wrong_corpus['user_id']


@pytest.mark.asyncio
async def test_question_candidates_paginate_authorized_rows_and_track_revision(
    harness: QuestionReviewHarness,
) -> None:
    _snapshot, task, samples, _job, _result = _setup_task_and_samples(
        harness,
        sample_specs=[
            ('doc-a', 'Authorized question one?'),
            ('doc-a', 'Authorized question two?'),
            ('doc-b', 'Restricted corpus question?'),
        ],
        corpus_ids=[CORPUS_A],
    )
    reviewer, reviewer_headers = harness.create_user(
        'paginating-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    admin, admin_headers = harness.create_user(
        'all-scope-admin',
        roles=['system_admin'],
        corpus_ids=None,
        graph_scopes=None,
    )
    url = f'/api/v1/tasks/{task.task_id}/question-candidates'

    first = await harness.client.get(url, headers=reviewer_headers, params={'limit': 1})
    assert first.status_code == 200, first.text
    first_payload = first.json()
    assert first_payload['total'] == 2
    visible_sample_ids = sorted([samples[0].sample_id, samples[1].sample_id])
    assert [item['sample_id'] for item in first_payload['items']] == [visible_sample_ids[0]]
    assert first_payload['limit'] == 1
    assert first_payload['offset'] == 0
    assert first_payload['next_offset'] == 1
    revision = first_payload['revision']
    first_sample = harness.samples.get_with_updated_at(visible_sample_ids[0])
    assert first_sample is not None
    assert first_payload['items'][0]['revision'] == first_sample[1]

    second = await harness.client.get(
        url,
        headers=reviewer_headers,
        params={'limit': 1, 'offset': 1, 'revision': revision},
    )
    assert second.status_code == 200, second.text
    second_payload = second.json()
    assert second_payload['revision'] == revision
    assert second_payload['total'] == 2
    assert [item['sample_id'] for item in second_payload['items']] == [visible_sample_ids[1]]
    assert second_payload['next_offset'] is None

    beyond = await harness.client.get(
        url, headers=reviewer_headers, params={'limit': 10, 'offset': 2}
    )
    assert beyond.status_code == 200, beyond.text
    assert beyond.json()['items'] == []
    assert beyond.json()['total'] == 2
    assert beyond.json()['next_offset'] is None

    for params in ({'limit': 101}, {'limit': 0}, {'offset': -1}):
        invalid = await harness.client.get(url, headers=reviewer_headers, params=params)
        assert invalid.status_code == 422

    admin_response = await harness.client.get(url, headers=admin_headers)
    assert admin_response.status_code == 200, admin_response.text
    assert admin_response.json()['total'] == 3
    assert {item['sample_id'] for item in admin_response.json()['items']} == {
        sample.sample_id for sample in samples
    }
    assert admin_response.json()['revision'] != revision

    stale = await harness.client.get(url, headers=reviewer_headers, params={'revision': '0' * 64})
    assert stale.status_code == 409
    assert stale.json() == {'detail': 'question candidate view is stale; reload the task'}

    approved = samples[0].model_copy(update={'status': DatasetStatus.APPROVED})
    harness.samples.update_review(approved)
    after_change_stale = await harness.client.get(
        url, headers=reviewer_headers, params={'revision': revision}
    )
    assert after_change_stale.status_code == 409
    assert after_change_stale.json() == {
        'detail': 'question candidate view is stale; reload the task'
    }
    refreshed = await harness.client.get(url, headers=reviewer_headers)
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()['revision'] != revision
    refreshed_by_id = {item['sample_id']: item for item in refreshed.json()['items']}
    assert refreshed_by_id[samples[0].sample_id]['status'] == 'approved'

    harness.users.update_user(
        reviewer['user_id'],
        {
            'roles': ['reviewer'],
            'corpus_ids': {CORPUS_A},
            'graph_scopes': {OTHER_GRAPH},
        },
    )
    hidden_stale = await harness.client.get(
        url, headers=reviewer_headers, params={'revision': '0' * 64}
    )
    assert hidden_stale.status_code == 404
    assert hidden_stale.json() == {'detail': 'dataset task not found'}
    assert admin['user_id']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'corruption',
    ['no_result', 'malformed_json', 'malformed_shape', 'legacy_stop_reason', 'legacy_identity'],
)
async def test_question_candidates_fail_closed_for_legacy_and_malformed_results(
    harness: QuestionReviewHarness, corruption: str
) -> None:
    _snapshot, task, _samples, job, result = _setup_task_and_samples(harness)
    _reviewer, headers = harness.create_user(
        'legacy-result-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    url = f'/api/v1/tasks/{task.task_id}/question-candidates'
    connection = harness.queue._connection
    if corruption == 'no_result':
        connection.execute(
            'UPDATE business_jobs SET result = NULL WHERE job_id = ?', (str(job.job_id),)
        )
    elif corruption == 'malformed_json':
        connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            ('{"broken":', str(job.job_id)),
        )
    elif corruption == 'malformed_shape':
        connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (json.dumps({'provider_payload': 'SECRET-PROVIDER-PAYLOAD'}), str(job.job_id)),
        )
    elif corruption == 'legacy_stop_reason':
        legacy = result.model_dump(mode='json')
        legacy['stop_reason'] = 'original_result_unavailable'
        connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (json.dumps(legacy), str(job.job_id)),
        )
    else:
        connection.execute(
            'UPDATE business_jobs SET request_hash = ? WHERE job_id = ?',
            ('', str(job.job_id)),
        )
    connection.commit()

    response = await harness.client.get(url, headers=headers)
    assert response.status_code == 409
    assert response.json() == {'detail': 'question candidate view is unavailable for this task'}
    assert 'SECRET-PROVIDER-PAYLOAD' not in response.text
    assert 'original_result_unavailable' not in response.text
    assert 'broken' not in response.text
    _hidden, hidden_headers = harness.create_user(
        'hidden-legacy-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_B},
        graph_scopes={GRAPH_SCOPE},
    )
    hidden = await harness.client.get(url, headers=hidden_headers)
    assert hidden.status_code == 404
    assert hidden.json() == {'detail': 'dataset task not found'}


@pytest.mark.asyncio
async def test_question_candidates_unavailable_without_persisted_result(
    harness: QuestionReviewHarness,
) -> None:
    _snapshot, task = _create_task(harness.repository)
    _reviewer, headers = harness.create_user(
        'empty-task-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    response = await harness.client.get(
        f'/api/v1/tasks/{task.task_id}/question-candidates', headers=headers
    )
    assert response.status_code == 409
    assert response.json() == {'detail': 'question candidate view is unavailable for this task'}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'tamper',
    [
        'stage_source_digest',
        'stage_sources_missing',
        'coverage_goal_mismatch',
        'graph_edge_excerpt',
        'scenario_context',
        'question_stage_version',
    ],
)
async def test_question_candidates_fail_closed_for_malformed_evidence(
    harness: QuestionReviewHarness, tamper: str
) -> None:
    _snapshot, task, samples, _job, _result = _setup_task_and_samples(harness)
    _reviewer, headers = harness.create_user(
        'malformed-evidence-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    sample = harness.samples.get(samples[0].sample_id)
    assert sample is not None
    if tamper == 'stage_source_digest':
        metadata = dict(sample.metadata)
        stage_sources = json.loads(json.dumps(metadata['stage_sources']))
        stage_sources['answer']['source_sha256'] = '0' * 64
        metadata['stage_sources'] = stage_sources
        sample = sample.model_copy(update={'metadata': metadata})
    elif tamper == 'stage_sources_missing':
        metadata = {
            key: value
            for key, value in sample.metadata.items()
            if key not in {'stage_sources', 'stage_sources_version'}
        }
        sample = sample.model_copy(update={'metadata': metadata})
    elif tamper == 'coverage_goal_mismatch':
        sample = sample.model_copy(update={'coverage_units': ['graph_edge:edge-0']})
    elif tamper == 'graph_edge_excerpt':
        evidence = list(sample.evidence)
        evidence[0] = evidence[0].model_copy(update={'excerpt': 'TAMPERED-EDGE-EXCERPT'})
        sample = sample.model_copy(update={'evidence': evidence})
    elif tamper == 'scenario_context':
        sample = sample.model_copy(
            update={'scenario_context': '{"tampered": "SECRET-PROVIDER-PAYLOAD"}'}
        )
    else:
        provenance = sample.provenance.model_copy(
            update={
                'generation_stages': {
                    **sample.provenance.generation_stages,
                    'question': sample.provenance.generation_stages['question'].model_copy(
                        update={'prompt_version': 'question.v99'}
                    ),
                }
            }
        )
        sample = sample.model_copy(update={'provenance': provenance})
    harness.samples.update_review(sample)

    response = await harness.client.get(
        f'/api/v1/tasks/{task.task_id}/question-candidates', headers=headers
    )
    assert response.status_code == 409
    assert response.json() == {'detail': 'question candidate evidence is invalid'}
    assert 'TAMPERED-EDGE-EXCERPT' not in response.text
    assert 'SECRET-PROVIDER-PAYLOAD' not in response.text
    assert 'question.v99' not in response.text


@pytest.mark.asyncio
async def test_question_candidates_reject_hidden_task_and_unknown_task_without_disclosure(
    harness: QuestionReviewHarness,
) -> None:
    _snapshot, task, _samples, _job, _result = _setup_task_and_samples(harness)
    _reviewer, headers = harness.create_user(
        'task-scope-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    unknown = await harness.client.get(
        f'/api/v1/tasks/{uuid4()}/question-candidates', headers=headers
    )
    assert unknown.status_code == 404
    assert unknown.json() == {'detail': 'dataset task not found'}

    harness.users.update_user(
        _reviewer['user_id'],
        {
            'roles': ['reviewer'],
            'corpus_ids': {CORPUS_A},
            'graph_scopes': {OTHER_GRAPH},
        },
    )
    hidden = await harness.client.get(
        f'/api/v1/tasks/{task.task_id}/question-candidates', headers=headers
    )
    assert hidden.status_code == 404
    assert hidden.json() == unknown.json()
    assert 'total' not in hidden.text


@pytest.mark.asyncio
async def test_question_candidates_are_read_only_and_do_not_modify_generation(
    harness: QuestionReviewHarness,
) -> None:
    _snapshot, task, samples, job, result = _setup_task_and_samples(harness)
    _reviewer, headers = harness.create_user(
        'read-only-view-reviewer',
        roles=['reviewer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_SCOPE},
    )
    before_samples = [harness.samples.get_with_updated_at(sample.sample_id) for sample in samples]
    before_job = harness.queue.get(job.job_id)
    before_task = harness.repository.get_task(task.task_id)

    response = await harness.client.get(
        f'/api/v1/tasks/{task.task_id}/question-candidates', headers=headers
    )
    assert response.status_code == 200, response.text

    assert [
        harness.samples.get_with_updated_at(sample.sample_id) for sample in samples
    ] == before_samples
    after_job = harness.queue.get(job.job_id)
    assert after_job.result == before_job.result
    assert after_job.status == before_job.status
    assert after_job.updated_at == before_job.updated_at
    after_task = harness.repository.get_task(task.task_id)
    assert after_task is not None and before_task is not None
    assert after_task.status == before_task.status
    assert after_task.progress == before_task.progress
    assert after_task.updated_at == before_task.updated_at
    assert after_job.result == result.model_dump(mode='json')
