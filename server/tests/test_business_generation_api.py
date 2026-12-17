from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import (
    CandidateCompletion,
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GrpoExporter,
    RewardScore,
    Rubric,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef, SourceLocator
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from graph_service.business import generation_router
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.exports import DatasetExportRepository, new_export_manifest
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    ScoreCandidatesRequest,
    ScoringCandidateInput,
    _unique_questions,
    scenario_field_evidence,
)
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
    router,
)
from graph_service.business.graph_review import (
    relation_evidence_hash,
    relation_review_blocks_evidence,
)
from graph_service.business.jobs import JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import (
    _get_document_store,
    get_job_queue,
)
from graph_service.business.jobs_router import (
    router as jobs_router,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

CHUNK_ID = 'books:book-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'c' * 64
CHUNK_TEXT = '公开书籍第 8 页记载了该关系。'
CHUNK_HASH = hashlib.sha256(CHUNK_TEXT.encode()).hexdigest()
EDGE_NAME = 'relates_to'
SOURCE_NODE_UUID = 'entity-alpha'
TARGET_NODE_UUID = 'entity-beta'


@pytest.mark.parametrize(
    ('status', 'is_current', 'expected'),
    [
        (None, True, True),
        ('supported', True, False),
        ('partially_supported', True, True),
        ('unsupported', True, True),
        ('supported', False, True),
    ],
)
def test_relation_review_requires_current_supporting_evidence(status, is_current, expected):
    source = EvidenceRef(
        kind='episode',
        source_id=EPISODE_ID,
        document_id='book-1',
        file_sha256=FILE_HASH,
        chunk_id=CHUNK_ID,
        chunk_sha256=CHUNK_HASH,
        page_start=8,
        page_end=8,
        parser_version='test-parser-v1',
    )
    fact = '实体甲与实体乙存在关系。'
    relation_identity = {
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    review = (
        {
            'status': status,
            'evidence_sha256': (
                relation_evidence_hash(fact, [source], **relation_identity)
                if is_current
                else '0' * 64
            ),
        }
        if status
        else None
    )

    assert relation_review_blocks_evidence(fact, [source], review, **relation_identity) is expected


def test_relation_review_fingerprint_binds_edge_type_and_endpoints():
    source = EvidenceRef(
        kind='episode',
        source_id=EPISODE_ID,
        document_id='book-1',
        file_sha256=FILE_HASH,
        chunk_id=CHUNK_ID,
        chunk_sha256=CHUNK_HASH,
        page_start=8,
        page_end=8,
        parser_version='test-parser-v1',
    )
    fact = '实体甲与实体乙存在关系。'
    relation_identity = {
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    fingerprint = relation_evidence_hash(fact, [source], **relation_identity)
    changed_identities = [
        {**relation_identity, 'edge_name': 'supports'},
        {**relation_identity, 'source_node_uuid': 'entity-gamma'},
        {**relation_identity, 'target_node_uuid': 'entity-delta'},
    ]

    for changed_identity in changed_identities:
        assert relation_evidence_hash(fact, [source], **changed_identity) != fingerprint
        assert relation_review_blocks_evidence(
            fact,
            [source],
            {'status': 'supported', 'evidence_sha256': fingerprint},
            **changed_identity,
        )


def publish_template_for_test(repository: BusinessRepository, template) -> None:
    repository.submit_template_for_review(
        template.template_id, template.version, actor='test-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='test-reviewer',
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='test-admin'
    )


def test_dataset_export_repository_physically_purges_expired_and_revoked_payloads() -> None:
    business_repository = BusinessRepository(':memory:')
    export_repository = DatasetExportRepository(business_repository)
    common = {
        'actor': 'exporter',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v1',
        'sample_ids': ['sample-1'],
        'filters': {'status': 'approved'},
        'graph_scopes': {'books'},
        'corpus_ids': {'corpus-1'},
        'source_document_ids': {'book-1'},
        'source_document_versions': [],
        'scenario_snapshot_versions': {'scenario-1:1'},
        'scenario_snapshot_hashes': [],
        'template_versions': {'template-1:1'},
        'code_version': 'test',
        'validation': {'passed': True},
        'file_name': 'dataset.jsonl',
        'media_type': 'application/x-ndjson',
        'content': b'{}\n',
    }
    fresh = new_export_manifest(**common)
    expired = fresh.model_copy(
        update={
            'export_id': uuid4(),
            'expires_at': datetime.now(UTC) - timedelta(seconds=1),
        }
    )
    revoked = fresh.model_copy(update={'export_id': uuid4()})
    export_repository.create(fresh, b'fresh')
    export_repository.create(expired, b'expired')
    export_repository.create(revoked, b'revoked')
    export_repository.revoke(revoked.export_id, actor='admin', reason='撤回授权')

    assert export_repository.purge_expired() == 2
    assert export_repository.get(fresh.export_id) is not None
    assert export_repository.get(expired.export_id) is None
    assert export_repository.get(revoked.export_id) is None


class FakeGraphiti:
    def __init__(self, *, with_evidence: bool = True) -> None:
        self.group_ids: list[list[str]] = []
        self.with_evidence = with_evidence
        self.edge_name = EDGE_NAME
        self.source_node_uuid = SOURCE_NODE_UUID
        self.target_node_uuid = TARGET_NODE_UUID
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuids=self.get_edges))
        self.edge_episode_ids = [EPISODE_ID]
        self.search_episode_ids = [EPISODE_ID]
        self.episode_nodes = {EPISODE_ID: self._episode(EPISODE_ID, 'book-1', CHUNK_TEXT)}
        self.requested_episode_ids: list[str] = []
        self.nodes = SimpleNamespace(episode=SimpleNamespace(get_by_uuids=self.get_episodes))

    @staticmethod
    def _episode(episode_id, document_id, text):
        return SimpleNamespace(
            uuid=episode_id,
            group_id='books-graph',
            content=text,
            episode_metadata={
                'document_id': document_id,
                'file_sha256': FILE_HASH if document_id == 'book-1' else 'd' * 64,
                'chunk_id': CHUNK_ID if document_id == 'book-1' else 'books:book-2:0',
                'page_start': 8 if document_id == 'book-1' else 3,
                'page_end': 8 if document_id == 'book-1' else 3,
                'parser_version': 'test-parser-v1',
                'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
                'enrichment_model_ids': [],
                'business_ingestion_status': 'completed',
            },
        )

    async def get_episodes(self, uuids, group_id):
        self.requested_episode_ids.extend(uuids)
        return [
            self.episode_nodes[episode_id]
            for episode_id in uuids
            if episode_id in self.episode_nodes
            and self.episode_nodes[episode_id].group_id == group_id
        ]

    async def get_edges(self, uuids, group_id):
        return [
            SimpleNamespace(
                uuid=edge_uuid,
                group_id=group_id,
                fact='实体甲与实体乙存在关系。',
                name=self.edge_name,
                source_node_uuid=self.source_node_uuid,
                target_node_uuid=self.target_node_uuid,
                episodes=[EPISODE_ID],
            )
            for edge_uuid in uuids
            if edge_uuid == 'edge-1'
        ]

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        if not self.with_evidence:
            return SimpleNamespace(edges=[], episodes=[])
        edge = SimpleNamespace(
            uuid='edge-1',
            group_id='books-graph',
            name=self.edge_name,
            fact='实体甲与实体乙存在关系。',
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=self.edge_episode_ids,
        )
        episodes = [self.episode_nodes[episode_id] for episode_id in self.search_episode_ids]
        return SimpleNamespace(edges=[edge], episodes=episodes)

    async def close(self):
        return None


class FakeSettings:
    model_name = 'test-model'
    openai_api_key = 'test-key'
    openai_base_url = 'https://llm.example/v1'


class FakeDocumentStore:
    def get(self, document_id):
        if document_id != 'book-1':
            return None
        chunk = SimpleNamespace(
            chunk_id=CHUNK_ID,
            document_id='book-1',
            corpus_id='books',
            group_id='books-graph',
            text=CHUNK_TEXT,
            text_sha256=CHUNK_HASH,
            page_start=8,
            page_end=8,
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=0,
                    page_start=8,
                    page_end=8,
                ),
            ),
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
        )
        return SimpleNamespace(
            document_id='book-1',
            group_id='books-graph',
            corpus_id='books',
            title='Public book',
            file_name='public-book.pdf',
            file_sha256=FILE_HASH,
            source_format='pdf',
            ingest_status='completed',
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            page_count=8,
            chunks=[chunk],
        )


def save_relation_review_for_test(
    repository: BusinessRepository,
    graphiti: FakeGraphiti,
    document_store: Any,
    *,
    status: str = 'supported',
    edge_uuid: str = 'edge-1',
    fact: str = '实体甲与实体乙存在关系。',
    is_current: bool = True,
) -> None:
    references = []
    for episode_id in graphiti.edge_episode_ids:
        reference = verified_episode_reference(
            graphiti.episode_nodes[episode_id],
            document_store=document_store,
            graph_scope='books-graph',
            allowed_corpus_ids={'books'},
        )
        assert reference is not None
        references.append(reference)
    repository.save_graph_relation_review(
        graph_scope='books-graph',
        edge_uuid=edge_uuid,
        status=status,
        reviewer='test-reviewer',
        note='Reviewed against the source snapshot.',
        evidence_sha256=(
            relation_evidence_hash(
                fact,
                references,
                edge_uuid=edge_uuid,
                edge_name=graphiti.edge_name,
                source_node_uuid=graphiti.source_node_uuid,
                target_node_uuid=graphiti.target_node_uuid,
            )
            if is_current
            else '0' * 64
        ),
    )


@pytest.fixture
def app_state():
    repository = BusinessRepository(':memory:')
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Scenario sample',
            initial_situation={'area': 'training-area'},
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(repository, template)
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
    samples = DatasetSampleRepository(repository)
    yield repository, samples, snapshot, task
    repository.close()


def test_dataset_sample_repository_initialization_does_not_commit_caller_transaction():
    repository = BusinessRepository(':memory:')
    try:
        repository._connection.execute('BEGIN IMMEDIATE')

        DatasetSampleRepository(repository)

        assert repository._connection.in_transaction
    finally:
        repository._connection.rollback()
        repository.close()


def test_dataset_export_repository_initialization_does_not_commit_caller_transaction():
    repository = BusinessRepository(':memory:')
    try:
        repository._connection.execute('BEGIN IMMEDIATE')

        DatasetExportRepository(repository)

        assert repository._connection.in_transaction
    finally:
        repository._connection.rollback()
        repository.close()


def generation_request(snapshot) -> GenerationRequest:
    return GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=1,
        coverage_goals=['关系识别'],
        think_template_version='think-v1',
        think_template='按步骤整理证据依据。',
        answer_template_version='answer-v1',
        answer_template='按训练公文结构生成答案。',
        instruction='仅使用给定图谱与场景信息。',
    )


def test_question_deduplication_normalizes_punctuation_and_compares_across_goals():
    unique, duplicate_count = _unique_questions(
        ['甲乙之间有什么关系？', '甲乙之间有什么关系。', '甲丙之间有什么关系？'],
        existing_questions=['甲乙之间有什么关系'],
    )

    assert unique == ['甲丙之间有什么关系？']
    assert duplicate_count == 2


@pytest.mark.asyncio
async def test_generation_uses_task_graph_scope_and_persists_provenance(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            assert 'training-area' in prompt
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))
    sample = samples.get(result.sample_ids[0])

    assert result.question_count == 1
    assert 'does not assert exhaustive' in result.coverage_note
    assert result.coverage[0].matched is True
    assert result.uncovered_goals == []
    assert result.stop_reason == 'question_budget_exhausted'
    assert graphiti.group_ids == [['books-graph'], ['books-graph']]
    assert sample is not None
    assert sample.status is DatasetStatus.NEEDS_REVIEW
    assert 'simulated' not in sample.metadata
    assert sample.provenance.model_id == 'test-model'
    assert sample.provenance.prompt_version.startswith('question.v1;think.think-v1.')
    assert set(sample.provenance.generation_stages) == {'question', 'think', 'answer'}
    assert sample.provenance.generation_stages['question'].parameters == {'temperature': 0.2}
    assert sample.provenance.generation_stages['think'].prompt_version.startswith('think-v1.')
    assert sample.provenance.generation_stages['answer'].prompt_version.startswith('answer-v1.')
    assert sample.provenance.graph_version.startswith('evidence-sha256:')
    assert sample.metadata['think_template_snapshot'] == '按步骤整理证据依据。'
    assert any(ref.document_id == 'book-1' and ref.page_start == 8 for ref in sample.evidence)
    assert sample.metadata['scenario_evidence_version'] == 'snapshot-fields.v1'
    assert {ref.field_path for ref in sample.evidence if ref.kind == 'scenario_field'} == {
        ref.field_path for ref in scenario_field_evidence(snapshot)
    }
    assert all(
        ref.source_title == 'Public book' for ref in sample.evidence if ref.kind != 'scenario_field'
    )
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'is_current'),
    [
        (None, True),
        ('unsupported', True),
        ('partially_supported', True),
        ('unsupported', False),
        ('supported', False),
    ],
)
async def test_generation_requires_current_supported_graph_review(app_state, status, is_current):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    if status is not None:
        save_relation_review_for_test(
            repository,
            FakeGraphiti(),
            document_store,
            status=status,
            is_current=is_current,
        )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.stop_reason == 'no_verified_graph_evidence'
    assert result.sample_ids == []
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('include_supplemental_episode', [True, False])
async def test_retrieval_loads_missing_episode_sources_for_cross_document_relations(
    app_state, include_supplemental_episode
):
    repository, samples, _, _ = app_state
    first_store = FakeDocumentStore()
    first_document = first_store.get('book-1')
    first_chunk = first_document.chunks[0]
    second_text = '第二本书也记载了实体甲与实体乙之间的关系。'
    second_chunk_id = 'books:book-2:0'
    second_episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{second_chunk_id}'))
    second_hash = hashlib.sha256(second_text.encode()).hexdigest()
    second_locator = SourceLocator(
        kind='pdf_page',
        block_start=1,
        block_end=1,
        page_start=3,
        page_end=3,
    )
    second_chunk = SimpleNamespace(
        **(
            vars(first_chunk)
            | {
                'chunk_id': second_chunk_id,
                'document_id': 'book-2',
                'text': second_text,
                'text_sha256': second_hash,
                'page_start': 3,
                'page_end': 3,
                'source_locators': (second_locator,),
            }
        )
    )
    second_document = SimpleNamespace(
        **(
            vars(first_document)
            | {
                'document_id': 'book-2',
                'title': 'Second public book',
                'file_name': 'second-book.pdf',
                'file_sha256': 'd' * 64,
                'chunks': [second_chunk],
            }
        )
    )
    document_store = first_store
    documents = {'book-1': first_document, 'book-2': second_document}
    document_store.get = documents.get
    graphiti = FakeGraphiti()
    graphiti.edge_episode_ids = [EPISODE_ID, second_episode_id]
    if include_supplemental_episode:
        graphiti.episode_nodes[second_episode_id] = FakeGraphiti._episode(
            second_episode_id, 'book-2', second_text
        )
        save_relation_review_for_test(repository, graphiti, document_store)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', '跨文档关系', limit=10)

    assert graphiti.requested_episode_ids == [second_episode_id]
    relations = [reference for reference in evidence if reference.kind == 'graph_edge']
    if include_supplemental_episode:
        source_episodes = [reference for reference in evidence if reference.kind == 'episode']
        assert len(relations) == 1
        assert relations[0].episode_source_ids == (EPISODE_ID, second_episode_id)
        assert {reference.document_id for reference in source_episodes} == {'book-1', 'book-2'}
    else:
        assert relations == []
        assert evidence == []


@pytest.mark.asyncio
async def test_generation_omits_relation_from_another_scope_with_accessible_episode(app_state):
    repository, samples, _, _ = app_state

    class ForeignScopeGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges[0].group_id = 'restricted-graph'
            return result

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=ForeignScopeGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-scope relation', limit=10)

    assert all(reference.kind != 'graph_edge' for reference in evidence)


@pytest.mark.asyncio
async def test_generation_recovers_authorized_evidence_after_restricted_top_candidate(app_state):
    repository, samples, _, _ = app_state

    class RankedGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.search_limit = limit
            restricted_id = 'restricted-episode'
            self.episode_nodes[restricted_id] = self._episode(
                restricted_id, 'restricted-book', 'Restricted source text'
            )
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='restricted-edge',
                        group_id='books-graph',
                        fact='Restricted corpus relation',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[restricted_id],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='books-graph',
                        fact='实体甲与实体乙存在关系。',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[EPISODE_ID],
                    ),
                ],
                episodes=[self.episode_nodes[restricted_id], self.episode_nodes[EPISODE_ID]],
            )

    graphiti = RankedGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus relation', limit=1)

    assert graphiti.search_limit == 4
    assert {reference.source_id for reference in evidence} == {'edge-1', EPISODE_ID}
    assert {reference.document_id for reference in evidence} == {'book-1'}
    assert all('Restricted' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_generation_expands_saturated_candidates_until_authorized_evidence(app_state):
    repository, samples, _, _ = app_state

    class SaturatedGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted_edges = []
            restricted_episodes = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted_episodes.append(episode)
                restricted_edges.append(
                    SimpleNamespace(
                        uuid=f'restricted-edge-{index}',
                        group_id='books-graph',
                        fact=f'Restricted relation {index}',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[episode_id],
                    )
                )
            authorized_edge = SimpleNamespace(
                uuid='edge-1',
                group_id='books-graph',
                fact='实体甲与实体乙存在关系。',
                name=self.edge_name,
                source_node_uuid=SOURCE_NODE_UUID,
                target_node_uuid=TARGET_NODE_UUID,
                episodes=[EPISODE_ID],
            )
            edges = (restricted_edges + [authorized_edge])[:limit]
            episode_ids = {episode_id for edge in edges for episode_id in edge.episodes}
            episodes = [
                self.episode_nodes[episode_id]
                for episode_id in episode_ids
                if episode_id in self.episode_nodes
            ]
            return SimpleNamespace(edges=edges, episodes=episodes)

    graphiti = SaturatedGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus relation', limit=1)

    assert graphiti.search_limits == [4, 8, 16, 32, 64, 128]
    assert {reference.source_id for reference in evidence} == {'edge-1', EPISODE_ID}
    assert {reference.document_id for reference in evidence} == {'book-1'}
    assert all('Restricted' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_retrieval_checks_cancellation_after_loading_relation_sources(app_state):
    repository, samples, _, _ = app_state
    graphiti = FakeGraphiti()
    graphiti.edge_episode_ids = [EPISODE_ID, 'missing-episode']
    cancelled = False
    get_episodes = graphiti.nodes.episode.get_by_uuids

    async def cancel_after_source_lookup(uuids, group_id):
        nonlocal cancelled
        episodes = await get_episodes(uuids, group_id)
        cancelled = True
        return episodes

    def check_cancelled():
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    graphiti.nodes.episode.get_by_uuids = cancel_after_source_lookup
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service._retrieve('books-graph', '跨文档关系', limit=10)


@pytest.mark.asyncio
async def test_generation_reports_every_goal_when_no_verified_evidence_exists(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(with_evidence=False),
        document_store=cast(DocumentStore, FakeDocumentStore()),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 2}
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.FAILED
    assert result.sample_ids == []
    assert result.question_count == 0
    assert result.retrieved_evidence_count == 0
    assert result.coverage_goals == ['goal-a', 'goal-b']
    assert [coverage.status for coverage in result.coverage] == ['no_evidence', 'no_evidence']
    assert result.uncovered_goals == ['goal-a', 'goal-b']
    assert result.stop_reason == 'no_verified_graph_evidence'
    assert result.candidate_coverage_units == []
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_exhaustive is False
    assert 'no samples were stored' in result.coverage_note.lower()
    failed_task = repository.get_task(task.task_id)
    assert failed_task.status is TaskStatus.FAILED
    assert failed_task.error == 'No verified graph evidence was retrieved for any coverage goal.'
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_generation_fails_closed_when_only_retrieved_corpus_is_unauthorized(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'another-corpus'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.uncovered_goals == ['关系识别']
    assert result.coverage[0].status == 'no_evidence'
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_generation_omits_relation_with_any_unverified_source(app_state):
    repository, samples, snapshot, task = app_state

    class MixedSourceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges[0].episodes.append('unverified-episode')
            result.episodes.append(
                SimpleNamespace(
                    uuid='unverified-episode',
                    content='No registered source document',
                    episode_metadata={
                        'document_id': 'missing-document',
                        'page_start': 1,
                        'page_end': 1,
                    },
                )
            )
            return result

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=MixedSourceGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.uncovered_goals == ['关系识别']
    assert result.coverage[0].status == 'no_evidence'


@pytest.mark.asyncio
async def test_generation_reports_each_goal_and_skips_goals_without_evidence(app_state):
    repository, samples, snapshot, task = app_state

    class PartialEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('uncovered goal'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    outputs = iter(['["受证据支持的问题？"]', '证据分析。', '模拟回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    graphiti = PartialEvidenceGraph()
    save_relation_review_for_test(repository, graphiti, FakeDocumentStore())
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['covered goal', 'uncovered goal'], 'question_count': 2}
    )

    result = await service.generate(str(task.task_id), request)

    assert [item.status for item in result.coverage] == ['covered', 'no_evidence']
    assert [item.goal for item in result.coverage] == ['covered goal', 'uncovered goal']
    assert [item.matched for item in result.coverage] == [True, False]
    assert result.uncovered_goals == ['uncovered goal']
    assert result.stop_reason == 'coverage_goals_unresolved'
    assert result.coverage[0].supported_sample_count == 1
    assert result.coverage[1].generated_question_count == 0
    assert result.coverage[0].candidate_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].uncovered_coverage_unit_ids == []
    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_scope == 'configured_goal_retrieval_results'
    assert result.coverage_exhaustive is False
    assert 'does not enumerate all graph entities or relationships' in result.coverage_note
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['covered goal', 'graph_edge:edge-1']
    assert result.model_dump(mode='json')['candidate_coverage_units'][0]['evidence_source_ids'] == [
        EPISODE_ID
    ]


@pytest.mark.asyncio
async def test_generation_reports_candidate_edges_without_claiming_they_were_covered(app_state):
    repository, samples, snapshot, task = app_state

    class DifferentQuestionEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            if not query.startswith('关系识别'):
                result.edges[0].uuid = 'edge-2'
                result.edges[0].fact = '实体甲与实体丙存在另一关系。'
            return result

    graphiti = DifferentQuestionEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(
        repository,
        graphiti,
        document_store,
        edge_uuid='edge-2',
        fact='实体甲与实体丙存在另一关系。',
    )
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['关系识别', 'graph_edge:edge-2']


@pytest.mark.asyncio
async def test_generation_keeps_episode_only_evidence_without_inventing_edge_units(app_state):
    repository, samples, snapshot, task = app_state

    class EpisodeOnlyGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges = []
            return result

    outputs = iter(['["受证据支持的问题？"]', '依据图谱文本整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=EpisodeOnlyGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.coverage[0].status == 'covered'
    assert result.candidate_coverage_units == []
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_exhaustive is False
    assert 'does not enumerate all graph entities or relationships' in result.coverage_note
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['关系识别']


@pytest.mark.asyncio
async def test_generation_reports_duplicate_and_unsupported_questions(app_state):
    repository, samples, snapshot, task = app_state

    class MissingQuestionEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('无证据问题'):
                self.group_ids.append(group_ids)
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    outputs = iter(
        [
            '["有证据的问题？", "无证据问题是什么？"]',
            '依据图谱证据整理。',
            '模拟分析结果。',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    graphiti = MissingQuestionEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    result = await service.generate(str(task.task_id), request)

    assert result.question_count == 1
    assert result.unsupported_question_count == 1
    assert result.coverage[0].unsupported_question_count == 1
    assert result.coverage[0].supported_sample_count == 1


@pytest.mark.asyncio
async def test_generation_requires_budget_for_each_coverage_goal(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 1}
    )

    with pytest.raises(ValueError, match='at least the number of coverage goals'):
        await service.generate(str(task.task_id), request)
    assert repository.get_task(task.task_id).status is TaskStatus.QUEUED


async def _unexpected_llm_call(_: str) -> str:
    raise AssertionError('LLM must not be called when graph evidence is unavailable')


@pytest.fixture
def api_app(app_state, monkeypatch):
    repository, samples, _, _ = app_state
    queue = SQLiteJobQueue(':memory:')
    api = FastAPI()
    api.state.job_queue = queue
    api.include_router(router)
    api.include_router(jobs_router)
    api.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: samples
    api.dependency_overrides[get_document_store] = FakeDocumentStore
    api.dependency_overrides[_get_document_store] = FakeDocumentStore
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()
    yield api
    queue.close()


@pytest_asyncio.fixture
async def client(api_app):
    async with AsyncClient(transport=ASGITransport(app=api_app), base_url='http://test') as value:
        yield value


@pytest.mark.asyncio
async def test_generation_endpoint_enqueues_scoped_single_turn_pipeline(client, app_state, api_app):
    repository, samples, snapshot, task = app_state
    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=generation_request(snapshot).model_dump(mode='json'),
    )

    assert response.status_code == 202
    assert response.json()['status'] == 'queued'
    assert response.json()['task_id'] == str(task.task_id)
    assert response.json()['job_id']
    assert samples.list(task_id=str(task.task_id)) == []
    queued = api_app.state.job_queue.get(response.json()['job_id'])
    assert queued.payload['generation_parameters'] == {'temperature': 0.2}

    job_id = response.json()['job_id']
    visible = await client.get(f'/api/v1/jobs/{job_id}')
    events = await client.get(f'/api/v1/jobs/{job_id}/events')
    cancelled = await client.post(f'/api/v1/jobs/{job_id}/cancel')

    assert visible.status_code == 200, visible.text
    assert visible.json()['status'] == 'queued'
    assert events.status_code == 200
    assert events.json()[0]['event_type'] == 'enqueued'
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert repository.get_task(task.task_id).status is TaskStatus.CANCELLED


@pytest.mark.asyncio
async def test_no_evidence_generation_job_exposes_failed_diagnostic_without_samples(
    client, api_app, app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 2}
    )
    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=request.model_dump(mode='json'),
    )
    assert response.status_code == 202, response.text

    graphiti = FakeGraphiti(with_evidence=False)
    monkeypatch.setattr('graph_service.business.worker._create_graphiti_client', lambda _: graphiti)
    worker = BusinessJobWorker(
        queue=api_app.state.job_queue,
        business_repository=repository,
        document_store=cast(DocumentStore, FakeDocumentStore()),
        settings=FakeSettings(),
        worker_id='no-evidence-test-worker',
    )

    assert await worker.run_once() is True

    visible_job = await client.get(f'/api/v1/jobs/{response.json()["job_id"]}')
    assert visible_job.status_code == 200, visible_job.text
    job = visible_job.json()
    assert job['status'] == JobStatus.SUCCEEDED.value
    assert job['result']['status'] == TaskStatus.FAILED.value
    assert job['result']['sample_ids'] == []
    assert job['result']['question_count'] == 0
    assert job['result']['retrieved_evidence_count'] == 0
    assert job['result']['coverage_goals'] == ['goal-a', 'goal-b']
    assert [item['status'] for item in job['result']['coverage']] == [
        'no_evidence',
        'no_evidence',
    ]
    assert job['result']['uncovered_goals'] == ['goal-a', 'goal-b']
    assert job['result']['stop_reason'] == 'no_verified_graph_evidence'
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []
    assert graphiti.group_ids == [['books-graph'], ['books-graph']]


@pytest.mark.asyncio
async def test_job_list_endpoint_recovers_recent_scoped_jobs(client, api_app):
    queue = api_app.state.job_queue
    visible = queue.enqueue(
        'page_enrichment',
        {
            'document_id': 'book-1',
            'page_numbers': [3, 8],
            'graph_scope': 'books-graph',
            'corpus_id': 'books',
        },
    )
    queue.enqueue(
        'document_ingest',
        {'document_id': 'other-book', 'graph_scope': 'other-graph', 'corpus_id': 'other'},
    )

    response = await client.get('/api/v1/jobs?status=queued&job_type=page_enrichment')

    assert response.status_code == 200, response.text
    assert response.json() == [
        {
            'job_id': str(visible.job_id),
            'job_type': 'page_enrichment',
            'task_id': None,
            'document_id': 'book-1',
            'status': 'queued',
            'progress': 0,
            'stage': None,
            'error': None,
            'result': None,
            'cancellation_requested': False,
            'page_numbers': [3, 8],
        }
    ]


@pytest.mark.asyncio
async def test_job_list_scans_past_other_scopes_to_fill_requested_page(client, api_app):
    queue = api_app.state.job_queue
    queue.enqueue(
        'document_ingest',
        {'document_id': 'book-1', 'graph_scope': 'books-graph', 'corpus_id': 'books'},
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )
    for index in range(105):
        queue.enqueue(
            'document_ingest',
            {
                'document_id': f'other-book-{index}',
                'graph_scope': 'other-graph',
                'corpus_id': 'other',
            },
            now=datetime(2026, 1, 2, tzinfo=UTC) + timedelta(seconds=index),
        )

    response = await client.get('/api/v1/jobs?limit=1')

    assert response.status_code == 200, response.text
    assert len(response.json()) == 1
    assert response.json()[0]['document_id'] == 'book-1'


@pytest.mark.asyncio
async def test_generation_idempotency_key_is_optional_and_respected(client, app_state):
    _, _, snapshot, task = app_state
    body = generation_request(snapshot).model_dump(mode='json')
    headers = {'Idempotency-Key': 'generation-request-1'}

    first = await client.post(f'/api/v1/tasks/{task.task_id}/generate', json=body, headers=headers)
    repeated = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate', json=body, headers=headers
    )
    new_request = await client.post(f'/api/v1/tasks/{task.task_id}/generate', json=body)

    assert first.status_code == repeated.status_code == new_request.status_code == 202
    assert first.json()['job_id'] == repeated.json()['job_id']
    assert new_request.json()['job_id'] != first.json()['job_id']


@pytest.mark.asyncio
async def test_generation_and_sample_access_require_an_assigned_graph_scope(
    client, app_state, api_app, monkeypatch
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={
            'status': DatasetStatus.NEEDS_REVIEW,
            'metadata': {'graph_scope': 'books-graph'},
        }
    )
    samples.create_many([sample])
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='unassigned-preparer', roles={BusinessRole.DATA_PREPARER}
    )

    async def unexpected_generator(**_):
        raise AssertionError('generation must be denied before constructing a model client')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', unexpected_generator)
    request = generation_request(snapshot)
    generation = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate', json=request.model_dump(mode='json')
    )
    sample_read = await client.get(f'/api/v1/samples/{sample.sample_id}')
    sample_list = await client.get('/api/v1/samples')

    assert generation.status_code == 403
    assert sample_read.status_code == 403
    assert sample_list.json() == []


@pytest.mark.asyncio
async def test_read_only_users_can_read_only_approved_samples(client, app_state, api_app):
    _, samples, snapshot, task = app_state
    approved = approved_sample(str(task.task_id), snapshot=snapshot)
    pending = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([approved, pending])
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='dataset-reader',
        roles={BusinessRole.READ_ONLY},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )

    listed = await client.get('/api/v1/samples')
    explicit_pending = await client.get('/api/v1/samples', params={'status': 'needs_review'})
    approved_detail = await client.get(f'/api/v1/samples/{approved.sample_id}')
    pending_detail = await client.get(f'/api/v1/samples/{pending.sample_id}')
    score = await client.post(
        f'/api/v1/samples/{approved.sample_id}/score',
        json={
            'rubric': {'version': 'v1', 'dimensions': {'evidence': 'Evidence quality'}},
            'candidates': [{'completion_id': 'candidate', 'answer': 'A supported answer'}],
        },
    )
    review = await client.patch(
        f'/api/v1/samples/{approved.sample_id}/review', json={'status': 'rejected', 'reason': 'x'}
    )
    export = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert listed.status_code == 200
    assert [item['sample_id'] for item in listed.json()] == [approved.sample_id]
    assert explicit_pending.status_code == 200
    assert explicit_pending.json() == []
    assert approved_detail.status_code == 200
    assert pending_detail.status_code == 404
    assert score.status_code == 403
    assert review.status_code == 403
    assert export.status_code == 403


@pytest.mark.asyncio
async def test_samples_and_exports_require_corpus_access(client, app_state, api_app):
    _, samples, _, task = app_state
    sample = approved_sample(str(task.task_id))
    samples.create_many([sample])

    class RestrictedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.corpus_id = 'restricted-books'
            return document

    api_app.dependency_overrides[get_document_store] = RestrictedDocumentStore
    listed = await client.get('/api/v1/samples')
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert listed.json() == []
    assert fetched.status_code == 403
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_access_rejects_forged_scenario_field_reference(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    field_index = next(
        index
        for index, reference in enumerate(sample.evidence)
        if reference.kind == 'scenario_field'
    )
    evidence = list(sample.evidence)
    evidence[field_index] = evidence[field_index].model_copy(update={'field_path': '/forged/path'})
    samples.create_many([sample.model_copy(update={'evidence': evidence})])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == 'sample scenario field provenance is invalid'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('source_id', 'forged-episode-id'),
        ('page_end', 9),
        ('excerpt', 'forged source text'),
        ('chunk_id', 'books:book-1:previous'),
        ('file_sha256', 'd' * 64),
        ('chunk_sha256', 'e' * 64),
        ('parser_version', 'old-parser'),
        ('chunking_strategy_version', 'old-chunker'),
        ('enrichment_model_ids', ('old-vision-model',)),
    ],
)
async def test_sample_access_review_and_export_reject_tampered_episode_sources(
    client, app_state, field, value
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    episode_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'episode'
    )
    evidence[episode_index] = evidence[episode_index].model_copy(update={field: value})
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert fetched.status_code == 403
    assert listed.json() == []
    assert reviewed.status_code == 403

    approved_tampered = sample.model_copy(update={'status': DatasetStatus.APPROVED})
    samples.update_review(approved_tampered)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_access_and_export_reject_unfinished_document_source(
    client, api_app, app_state
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    class UnfinishedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.ingest_status = 'processing'
            return document

    api_app.dependency_overrides[get_document_store] = UnfinishedDocumentStore
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert fetched.status_code == 403
    assert listed.json() == []
    assert reviewed.status_code == 403
    assert exported.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('source_id', 'forged-edge-id'),
        ('excerpt', 'forged relation fact'),
        ('episode_source_ids', ('forged-episode-id',)),
        ('page_end', 9),
        ('chunk_id', 'books:book-1:old'),
        ('file_sha256', 'd' * 64),
        ('chunking_strategy_version', 'old-chunker'),
    ],
)
async def test_sample_access_review_and_export_reject_graph_edges_without_valid_source_links(
    client, app_state, field, value
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    edge_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'graph_edge'
    )
    evidence[edge_index] = evidence[edge_index].model_copy(update={field: value})
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert fetched.status_code == 403
    assert reviewed.status_code == 403

    samples.update_review(sample.model_copy(update={'status': DatasetStatus.APPROVED}))
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_legacy_graph_evidence_cannot_be_approved_without_relation_identity(
    client, app_state
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    edge_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'graph_edge'
    )
    relation = evidence[edge_index]
    evidence[edge_index] = relation.model_copy(
        update={
            'relation_name': None,
            'source_node_uuid': None,
            'target_node_uuid': None,
        }
    )
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])
    source = next(reference for reference in sample.evidence if reference.kind == 'episode')
    repository.save_graph_relation_review(
        graph_scope='books-graph',
        edge_uuid=relation.source_id,
        status='supported',
        reviewer='test-reviewer',
        note='The current graph relation is supported.',
        evidence_sha256=relation_evidence_hash(
            relation.excerpt,
            [source],
            edge_uuid=relation.source_id,
            edge_name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE_UUID,
            target_node_uuid=TARGET_NODE_UUID,
        ),
    )

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_sample_access_rejects_scenario_context_outside_snapshot(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'scenario_context': '{"invented":"value"}'}
    )
    samples.create_many([sample])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == 'sample scenario context is invalid'


@pytest.mark.asyncio
async def test_review_rejects_preferences_without_teacher_scored_candidates(client, app_state):
    _, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': 'unverified preferred answer',
            'rejected': 'unverified rejected answer',
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.chosen is None


@pytest.mark.asyncio
async def test_rejected_review_requires_reason_persists_reason_and_audits(client, app_state):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    missing_reason = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.REJECTED.value},
    )
    assert missing_reason.status_code == 422
    assert samples.get(sample.sample_id).status is DatasetStatus.NEEDS_REVIEW

    rejected = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.REJECTED.value, 'reason': '证据不足，退回补充来源'},
    )
    assert rejected.status_code == 200
    assert rejected.json()['status'] == DatasetStatus.REJECTED.value
    assert rejected.json()['review_reason'] == '证据不足，退回补充来源'

    audit = repository._connection.execute(
        'SELECT action, object_ref, details_json FROM audit_events '
        'WHERE object_ref = ? ORDER BY event_id',
        (sample.sample_id,),
    ).fetchall()
    assert [(row['action'], row['object_ref']) for row in audit] == [
        ('dataset_sample_review_rejected', sample.sample_id)
    ]
    assert json.loads(audit[0]['details_json']) == {
        'reason': '证据不足，退回补充来源',
        'status': 'rejected',
    }

    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert approved.status_code == 200
    assert approved.json()['review_reason'] == '证据不足，退回补充来源'


@pytest.mark.asyncio
async def test_review_and_audit_roll_back_together_when_audit_write_fails(
    client, app_state, monkeypatch
):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    original_record_audit = repository.record_audit

    def fail_audit_write(**kwargs):
        original_record_audit(**kwargs)
        raise RuntimeError('audit store unavailable')

    monkeypatch.setattr(repository, 'record_audit', fail_audit_write)
    with pytest.raises(RuntimeError, match='audit store unavailable'):
        await client.patch(
            f'/api/v1/samples/{sample.sample_id}/review',
            json={'status': DatasetStatus.REJECTED.value, 'reason': '证据不足'},
        )

    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.review_reason is None
    assert (
        repository._connection.execute(
            'SELECT 1 FROM audit_events WHERE object_ref = ?', (sample.sample_id,)
        ).fetchone()
        is None
    )


def approved_sample(
    task_id: str,
    *,
    with_grpo: bool = False,
    with_dpo: bool = False,
    snapshot=None,
):
    scenario_id = str(snapshot.scenario_id) if snapshot else 'scenario-1'
    scenario_version = str(snapshot.snapshot_version) if snapshot else '1'
    episode_reference = EvidenceRef(
        kind='episode',
        source_id=EPISODE_ID,
        document_id='book-1',
        source_title='Public book',
        page_start=8,
        page_end=8,
        excerpt=CHUNK_TEXT,
        file_sha256=FILE_HASH,
        chunk_id=CHUNK_ID,
        chunk_sha256=CHUNK_HASH,
        parser_version='test-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        enrichment_model_ids=(),
    )
    evidence = [
        EvidenceRef(
            kind='graph_edge',
            source_id='edge-1',
            document_id='book-1',
            source_title='Public book',
            page_start=8,
            page_end=8,
            excerpt='实体甲与实体乙存在关系。',
            relation_name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE_UUID,
            target_node_uuid=TARGET_NODE_UUID,
            file_sha256=FILE_HASH,
            chunk_id=CHUNK_ID,
            chunk_sha256=CHUNK_HASH,
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
            episode_source_ids=(EPISODE_ID,),
        ),
        episode_reference,
    ]
    if snapshot:
        evidence.extend(scenario_field_evidence(snapshot))
    metadata = {'graph_scope': 'books-graph'}
    if snapshot:
        metadata['scenario_evidence_version'] = 'snapshot-fields.v1'
    return DatasetSample(
        sample_id=str(uuid4()),
        task_id=task_id,
        scenario_id=scenario_id,
        scenario_version=scenario_version,
        question='模拟问题？',
        think='依据模板整理的分析。',
        answer='模拟训练答案。',
        instruction='基于证据回答',
        scenario_context=(
            json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True) if snapshot else ''
        ),
        evidence=evidence,
        rubric=(
            Rubric(version='rubric-v1', dimensions={'evidence': '证据一致性'})
            if with_grpo or with_dpo
            else None
        ),
        completions=(
            [
                CandidateCompletion(
                    completion_id='completion-1',
                    answer='较好答案',
                    reward=RewardScore(total=0.9, reward_model_version='teacher-v1'),
                ),
                CandidateCompletion(
                    completion_id='completion-2',
                    answer='较差答案',
                    reward=RewardScore(total=0.3, reward_model_version='teacher-v1'),
                ),
            ]
            if with_dpo
            else [
                CandidateCompletion(
                    completion_id='completion-1',
                    answer='候选答案',
                    reward=RewardScore(total=0.8, reward_model_version='teacher-v1'),
                )
            ]
            if with_grpo
            else []
        ),
        chosen='较好答案' if with_dpo else None,
        rejected='较差答案' if with_dpo else None,
        status=DatasetStatus.APPROVED,
        provenance=GenerationProvenance(
            graph_version='evidence-sha256:fixture',
            scenario_snapshot_id=f'{scenario_id}:{scenario_version}',
            model_id='test-model',
            prompt_version='question.v1;think.v1;answer.v1',
            generator_version='single-turn.v1',
            schema_version='dataset.sample.v1',
        ),
        metadata={
            **metadata,
            **(
                {
                    'preference_source': 'teacher_scored_candidates_human_selected',
                    'chosen_completion_id': 'completion-1',
                    'rejected_completion_id': 'completion-2',
                }
                if with_dpo
                else {}
            ),
        },
    )


def save_supported_reviews_for_sample(
    repository: BusinessRepository, sample: DatasetSample
) -> None:
    episodes = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    for relation in sample.evidence:
        if relation.kind != 'graph_edge':
            continue
        sources = [episodes[source_id] for source_id in relation.episode_source_ids]
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid=relation.source_id,
            status='supported',
            reviewer='test-reviewer',
            note='The relation is supported by its cited source.',
            evidence_sha256=relation_evidence_hash(
                relation.excerpt,
                sources,
                edge_uuid=relation.source_id,
                edge_name=relation.relation_name,
                source_node_uuid=relation.source_node_uuid,
                target_node_uuid=relation.target_node_uuid,
            ),
        )


@pytest.mark.asyncio
async def test_teacher_scoring_uses_weighted_rubric_and_keeps_sample_in_review(
    client, app_state, monkeypatch
):
    business_repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(business_repository, sample)
    samples.create_many([sample])
    outputs = iter(
        [
            '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"evidence aligned"}',
            '{"dimensions":{"evidence":0.5,"format":0.6},"rationale":"partial support"}',
        ]
    )

    class FakeGenerator:
        async def __call__(self, prompt: str) -> str:
            assert 'teacher scoring' not in prompt.lower()
            return next(outputs)

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    request = ScoreCandidatesRequest(
        rubric=Rubric(
            version='rubric-v2',
            dimensions={'evidence': 'evidence fidelity', 'format': 'format compliance'},
            weights={'evidence': 0.75, 'format': 0.25},
        ),
        candidates=[
            ScoringCandidateInput(completion_id='candidate-a', answer='候选答案甲'),
            ScoringCandidateInput(completion_id='candidate-b', answer='候选答案乙'),
        ],
    )
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score', json=request.model_dump(mode='json')
    )

    assert response.status_code == 200
    scored = response.json()
    assert scored['status'] == DatasetStatus.NEEDS_REVIEW.value
    assert scored['rubric']['version'] == 'rubric-v2'
    assert scored['completions'][0]['reward']['total'] == pytest.approx(0.875)
    assert scored['completions'][1]['reward']['total'] == pytest.approx(0.525)
    assert scored['completions'][0]['reward']['reward_model_version'] == 'test-model'
    assert scored['metadata']['teacher_scoring']['actor'] == 'reviewer-1'
    assert scored['metadata']['teacher_scoring']['model_id'] == 'test-model'
    assert scored['metadata']['teacher_scoring']['rubric_version'] == 'rubric-v2'
    scoring_audit = business_repository._connection.execute(
        'SELECT actor, action, details_json FROM audit_events WHERE object_ref = ?',
        (sample.sample_id,),
    ).fetchone()
    assert scoring_audit['actor'] == 'reviewer-1'
    assert scoring_audit['action'] == 'dataset_sample_scored'
    assert json.loads(scoring_audit['details_json']) == {
        'completion_ids': ['candidate-a', 'candidate-b'],
        'evidence_sha256': scored['metadata']['teacher_scoring']['evidence_sha256'],
        'model_id': 'test-model',
        'prompt_version': 'teacher-score.v1',
        'rubric_version': 'rubric-v2',
    }

    invalid_preference = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': 'unscored answer',
            'rejected': '候选答案乙',
        },
    )
    assert invalid_preference.status_code == 422

    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': '候选答案甲',
            'rejected': '候选答案乙',
        },
    )
    assert approved.status_code == 200
    assert (
        approved.json()['metadata']['preference_source']
        == 'teacher_scored_candidates_human_selected'
    )


@pytest.mark.asyncio
async def test_teacher_scoring_rejects_out_of_range_scores_without_persisting(
    client, app_state, monkeypatch
):
    _, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    class FakeGenerator:
        async def __call__(self, _: str) -> str:
            return '{"dimensions":{"quality":1.2},"rationale":"invalid"}'

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {'version': 'rubric-v1', 'dimensions': {'quality': 'quality'}},
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.completions == []


@pytest.mark.asyncio
async def test_concurrent_review_cannot_be_overwritten_by_stale_teacher_score(
    client, app_state, monkeypatch
):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    review_verification_started = asyncio.Event()
    finish_review_verification = asyncio.Event()
    verification_calls = 0

    async def pause_first_verification(*_args):
        nonlocal verification_calls
        verification_calls += 1
        if verification_calls == 1:
            review_verification_started.set()
            await finish_review_verification.wait()

    class FakeGenerator:
        async def __call__(self, _prompt: str) -> str:
            return '{"dimensions":{"quality":0.8},"rationale":"supported"}'

    monkeypatch.setattr(generation_router, '_verify_graph_edges', pause_first_verification)
    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    review_task = asyncio.create_task(
        client.patch(
            f'/api/v1/samples/{sample.sample_id}/review',
            json={'status': DatasetStatus.APPROVED.value},
        )
    )
    await asyncio.wait_for(review_verification_started.wait(), timeout=2)
    scored = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {'version': 'rubric-v1', 'dimensions': {'quality': 'quality'}},
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )
    finish_review_verification.set()
    stale_review = await review_task

    assert scored.status_code == 200
    assert stale_review.status_code == 409
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.rubric is not None
    assert [candidate.completion_id for candidate in restored.completions] == [
        'candidate-a',
        'candidate-b',
    ]


@pytest.mark.asyncio
async def test_teacher_score_and_audit_roll_back_together_when_audit_write_fails(
    client, app_state, monkeypatch
):
    business_repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    class FakeGenerator:
        async def __call__(self, _prompt: str) -> str:
            return '{"dimensions":{"quality":0.8},"rationale":"supported"}'

    original_record_audit = business_repository.record_audit

    def fail_audit_write(**kwargs):
        original_record_audit(**kwargs)
        raise RuntimeError('audit store unavailable')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    monkeypatch.setattr(business_repository, 'record_audit', fail_audit_write)
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {'version': 'rubric-v1', 'dimensions': {'quality': 'quality'}},
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )

    assert response.status_code == 502
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.rubric is None
    assert restored.completions == []
    assert (
        business_repository._connection.execute(
            'SELECT 1 FROM audit_events WHERE object_ref = ?', (sample.sample_id,)
        ).fetchone()
        is None
    )


@pytest.mark.asyncio
async def test_review_cannot_overwrite_teacher_scores(client, app_state):
    _, samples, _, task = app_state
    sample = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'rubric': {'version': 'forged', 'dimensions': {'quality': 'forged'}},
            'completions': [],
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.rubric is None
    assert restored.completions == []


def test_dataset_samples_persist_across_repository_restart(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    sample_repository = DatasetSampleRepository(repository)
    sample = approved_sample('task-1')
    sample_repository.create_many([sample])
    repository.close()

    reopened_repository = BusinessRepository(str(database_path))
    try:
        reopened_samples = DatasetSampleRepository(reopened_repository)
        restored = reopened_samples.get(sample.sample_id)
        assert restored is not None
        assert restored.question == sample.question
        assert restored.provenance == sample.provenance
        assert restored.evidence == sample.evidence
    finally:
        reopened_repository.close()


def test_interrupted_generation_recovers_saved_samples_and_fails_empty_tasks(app_state):
    repository, samples, _, task = app_state
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    saved = approved_sample(str(task.task_id)).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([saved])

    empty_task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=task.scenario_id,
            scenario_snapshot_version=task.scenario_snapshot_version,
            graph_scope=task.graph_scope,
        )
    )
    repository.update_task(empty_task.task_id, TaskStatus.QUESTION_GENERATION, 10)

    assert samples.recover_interrupted_tasks(repository) == 2
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW
    recovered_empty = repository.get_task(empty_task.task_id)
    assert recovered_empty.status is TaskStatus.FAILED
    assert 'interrupted' in recovered_empty.error


@pytest.mark.asyncio
async def test_review_and_exports_only_include_approved_samples(client, app_state):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id))
    save_supported_reviews_for_sample(repository, sample)
    sample.status = DatasetStatus.NEEDS_REVIEW
    samples.create_many([sample])
    draft_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review', json={'status': 'approved'}
    )
    sft_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    sharegpt_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'sharegpt', 'task_id': str(task.task_id)}
    )

    assert draft_export.status_code == 422
    assert approved.status_code == 200
    assert sft_export.status_code == 200
    assert b'<think>' in sft_export.content
    assert sft_export.headers['x-dataset-schema-version'] == 'alpaca.single-turn.v3'
    assert b'conversations' in sharegpt_export.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'with_grpo', 'with_dpo', 'schema_version'),
    [
        ('alpaca', False, False, 'alpaca.single-turn.v3'),
        ('sharegpt', False, False, 'sharegpt.single-turn.v3'),
        ('grpo', True, False, 'grpo.parquet.v6'),
        ('dpo', False, True, 'dpo.preference.v3'),
    ],
)
async def test_export_preview_validates_all_formats_without_creating_exports(
    client, app_state, format_name, with_grpo, with_dpo, schema_version
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(
        str(task.task_id),
        with_grpo=with_grpo,
        with_dpo=with_dpo,
        snapshot=snapshot,
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    export_repository = DatasetExportRepository(repository)

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': format_name, 'task_id': str(task.task_id)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['format'] == format_name
    assert payload['schema_version'] == schema_version
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 1
    assert payload['invalid_sample_count'] == 0
    assert payload['sample_issues'] == []
    assert export_repository.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'is_current'),
    [
        (None, True),
        ('unsupported', True),
        ('partially_supported', True),
        ('unsupported', False),
        ('supported', False),
    ],
)
async def test_export_preview_and_export_require_current_supported_graph_reviews(
    client, app_state, status, is_current
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    source = next(reference for reference in sample.evidence if reference.kind == 'episode')
    relation = next(reference for reference in sample.evidence if reference.kind == 'graph_edge')
    if status is not None:
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid='edge-1',
            status=status,
            reviewer='test-reviewer',
            note='The source does not support this relation.',
            evidence_sha256=(
                relation_evidence_hash(
                    relation.excerpt,
                    [source],
                    edge_uuid=relation.source_id,
                    edge_name=relation.relation_name,
                    source_node_uuid=relation.source_node_uuid,
                    target_node_uuid=relation.target_node_uuid,
                )
                if is_current
                else '0' * 64
            ),
        )
    samples.create_many([sample])

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert 'current supporting review' in preview.json()['sample_issues'][0]['errors'][0]
    assert exported.status_code == 422
    assert 'current supporting review' in exported.json()['detail']


@pytest.mark.asyncio
async def test_export_preview_reports_format_failures_for_visible_samples(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'dpo', 'task_id': str(task.task_id)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 0
    assert payload['invalid_sample_count'] == 1
    assert payload['sample_issues'][0]['sample_id'] == sample.sample_id
    assert 'chosen and rejected are required' in payload['sample_issues'][0]['errors'][0]


@pytest.mark.asyncio
async def test_export_preview_reports_missing_parquet_dependency_as_service_unavailable(
    client, app_state, monkeypatch
):
    _, samples, snapshot, task = app_state
    samples.create_many([approved_sample(str(task.task_id), with_grpo=True, snapshot=snapshot)])

    def unavailable(*_args):
        raise generation_router.ExportPreflightUnavailable(
            'Parquet validation dependency is unavailable'
        )

    monkeypatch.setattr(generation_router, '_validate_export_sample_for_preview', unavailable)
    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'grpo', 'task_id': str(task.task_id)},
    )

    assert response.status_code == 501
    assert response.json()['detail'] == 'Parquet validation dependency is unavailable'


@pytest.mark.asyncio
async def test_export_preview_reports_think_omission_and_bounds_issue_details(client, app_state):
    repository, samples, snapshot, task = app_state
    visible_samples = [approved_sample(str(task.task_id), snapshot=snapshot) for _ in range(101)]
    for sample in visible_samples:
        save_supported_reviews_for_sample(repository, sample)
    samples.create_many(visible_samples)

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': str(task.task_id),
            'include_think': False,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['matching_approved_sample_count'] == 101
    assert payload['eligible_sample_count'] == 101
    assert len(payload['sample_issues']) == 100
    assert payload['sample_issues_truncated'] is True
    assert payload['sample_issues'][0]['warnings'] == [
        'Configured output omits this sample’s think field.'
    ]


@pytest.mark.asyncio
async def test_export_preview_does_not_disclose_samples_outside_accessible_scopes(
    client, api_app, app_state
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    class RestrictedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.corpus_id = 'restricted-books'
            return document

    api_app.dependency_overrides[get_document_store] = RestrictedDocumentStore
    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'sample_ids': [sample.sample_id]},
    )

    assert response.status_code == 200, response.text
    assert response.json()['matching_approved_sample_count'] == 0
    assert response.json()['sample_issues'] == []
    assert sample.sample_id not in response.text


@pytest.mark.asyncio
async def test_export_supports_sample_scenario_coverage_and_corpus_filters(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'coverage_units': ['关系识别', '跨文档关联']}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    exported = await client.post(
        '/api/v1/datasets/export',
        json={
            'format': 'alpaca',
            'task_id': str(task.task_id),
            'sample_ids': [sample.sample_id],
            'scenario_id': str(snapshot.scenario_id),
            'scenario_snapshot_version': snapshot.snapshot_version,
            'coverage_units': ['跨文档关联'],
            'corpus_ids': ['books'],
        },
    )

    assert exported.status_code == 200, exported.text
    manifest = (await client.get('/api/v1/datasets/exports')).json()[0]
    assert manifest['sample_ids'] == [sample.sample_id]
    assert manifest['filters']['sample_ids'] == [sample.sample_id]
    assert manifest['filters']['scenario_id'] == str(snapshot.scenario_id)
    assert manifest['filters']['scenario_snapshot_version'] == snapshot.snapshot_version
    assert manifest['filters']['coverage_units'] == ['跨文档关联']
    assert manifest['filters']['corpus_ids'] == ['books']

    empty = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'sample_ids': ['missing-sample']},
    )
    assert empty.status_code == 422


@pytest.mark.asyncio
async def test_export_manifest_history_repeat_download_and_scope_filtering(
    client, app_state, api_app
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    exported = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    export_id = exported.headers['x-dataset-export-id']
    history = await client.get('/api/v1/datasets/exports')
    manifest = history.json()[0]
    downloaded = await client.get(f'/api/v1/datasets/exports/{export_id}/download')

    assert exported.status_code == 200
    assert history.status_code == 200
    assert manifest['export_id'] == export_id
    assert manifest['format'] == 'alpaca'
    assert manifest['schema_version'] == 'alpaca.single-turn.v3'
    assert manifest['sample_count'] == 1
    assert manifest['filters']['task_id'] == str(task.task_id)
    assert manifest['graph_scopes'] == ['books-graph']
    assert manifest['corpus_ids'] == ['books']
    assert manifest['source_document_ids'] == ['book-1']
    assert manifest['source_document_versions'] == [
        {
            'document_id': 'book-1',
            'corpus_id': 'books',
            'graph_scope': 'books-graph',
            'file_sha256': FILE_HASH,
            'parser_version': 'test-parser-v1',
            'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
        }
    ]
    assert manifest['scenario_snapshot_versions'] == [
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    ]
    assert manifest['scenario_snapshot_hashes'][0]['snapshot'] == (
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    )
    assert len(manifest['scenario_snapshot_hashes'][0]['sha256']) == 64
    assert manifest['template_versions'] == [f'{snapshot.template_id}:1']
    assert manifest['validation']['passed'] is True
    assert manifest['validation'] == {
        'passed': True,
        'approved_only': True,
        'source_provenance_verified': True,
        'schema_validated': True,
    }
    assert manifest['file_sha256'] == hashlib.sha256(exported.content).hexdigest()
    assert downloaded.status_code == 200
    assert downloaded.content == exported.content
    assert downloaded.headers['x-dataset-schema-version'] == manifest['schema_version']

    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='restricted-user',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'another-graph'},
        corpus_ids={'another-corpus'},
    )
    assert (await client.get('/api/v1/datasets/exports')).json() == []
    assert (await client.get(f'/api/v1/datasets/exports/{export_id}/download')).status_code == 404

    audit_actions = [
        row['action']
        for row in app_state[0]
        ._connection.execute(
            'SELECT action FROM audit_events WHERE object_ref = ? ORDER BY event_id',
            (export_id,),
        )
        .fetchall()
    ]
    assert audit_actions == [
        'dataset_export_created',
        'dataset_export_downloaded',
        'dataset_export_downloaded',
    ]


@pytest.mark.asyncio
async def test_export_can_be_revoked_and_download_is_denied(client, app_state, api_app):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id))
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    export_id = exported.headers['x-dataset-export-id']
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='export-admin',
        roles={BusinessRole.DATA_ADMIN},
    )

    revoked = await client.post(
        f'/api/v1/datasets/exports/{export_id}/revoke', json={'reason': '授权范围已撤回'}
    )
    denied = await client.get(f'/api/v1/datasets/exports/{export_id}/download')
    manifest = (await client.get('/api/v1/datasets/exports')).json()[0]

    assert revoked.status_code == 200
    assert revoked.json()['revoked_by'] == 'export-admin'
    assert revoked.json()['revocation_reason'] == '授权范围已撤回'
    assert denied.status_code == 410
    assert manifest['revoked_at'] is not None


@pytest.mark.asyncio
async def test_export_download_is_denied_after_manifest_expiry(client, app_state):
    repository, samples, _, task = app_state
    sample = approved_sample(str(task.task_id))
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    export_id = exported.headers['x-dataset-export-id']
    payload = json.loads(
        repository._connection.execute(
            'SELECT payload FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()['payload']
    )
    payload['expires_at'] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    repository._connection.execute(
        'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
        (json.dumps(payload), export_id),
    )
    repository._connection.commit()

    denied = await client.get(f'/api/v1/datasets/exports/{export_id}/download')

    assert denied.status_code == 410
    assert denied.json()['detail'] == 'dataset export has expired'


@pytest.mark.asyncio
async def test_grpo_and_dpo_exports_use_serializer_validation(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), with_grpo=True, with_dpo=True, snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    assert GrpoExporter.to_parquet_bytes([sample])[:4] == b'PAR1'
    scenario_ref = next(ref for ref in sample.evidence if ref.kind == 'scenario_field')
    parquet_row = GrpoExporter.to_rows([sample])[0]
    assert any(
        ref['field_path'] == scenario_ref.field_path and ref['source_title'] is None
        for ref in parquet_row['evidence_refs']
    )

    grpo_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'grpo', 'task_id': str(task.task_id)}
    )
    dpo_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'dpo', 'task_id': str(task.task_id)}
    )

    assert grpo_export.status_code == 200
    assert grpo_export.headers['x-dataset-schema-version'] == 'grpo.parquet.v6'
    assert grpo_export.content[:4] == b'PAR1'
    assert dpo_export.status_code == 200
    assert '较好答案'.encode() in dpo_export.content
