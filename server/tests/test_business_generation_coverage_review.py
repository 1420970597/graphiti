"""TODO 5.8 regression coverage for generation coverage, support, and review gates."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import pytest_asyncio
from business_core.datasets import DatasetStatus
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from test_business_generation_api import (
    EPISODE_ID,
    SOURCE_NODE_UUID,
    TARGET_NODE_UUID,
    FakeDocumentStore,
    FakeGraphiti,
    FakeSettings,
    ScriptedCoverageGraph,
    approved_sample,
    configure_mixed_document_store,
    create_snapshot_and_task,
    generation_request,
    save_relation_review_for_test,
)

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    _unique_questions,
)
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
)
from graph_service.business.generation_router import (
    router as generation_router,
)
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.models import TaskStatus
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


@pytest.fixture
def app_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    yield repository, samples, snapshot, task
    repository.close()


@pytest.fixture
def api_app(app_state):
    repository, samples, _, _ = app_state
    queue = SQLiteJobQueue(repository.database_path)
    api = FastAPI()
    api.state.job_queue = queue
    api.include_router(generation_router)
    api.include_router(jobs_router)
    api.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: samples
    api.dependency_overrides[get_document_store] = lambda: FakeDocumentStore()
    api.dependency_overrides[_get_document_store] = lambda: FakeDocumentStore()
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()
    yield api
    queue.close()


@pytest_asyncio.fixture
async def client(api_app):
    async with AsyncClient(transport=ASGITransport(app=api_app), base_url='http://test') as value:
        yield value


def test_question_deduplication_is_case_insensitive_for_latin_text():
    unique, duplicate_count = _unique_questions(
        ['Signal ALPHA?', 'signal alpha。', 'Signal Beta?', 'signal beta']
    )

    assert unique == ['Signal ALPHA?', 'Signal Beta?']
    assert duplicate_count == 2


def test_generation_request_normalizes_and_rejects_duplicate_coverage_goals(app_state):
    _, _, snapshot, _ = app_state
    base = generation_request(snapshot).model_dump(mode='json')

    normalized = GenerationRequest.model_validate(
        {**base, 'coverage_goals': [' 目标甲 ', '', '   ', '目标乙']}
    )
    assert normalized.coverage_goals == ['目标甲', '目标乙']

    blank = GenerationRequest.model_validate({**base, 'coverage_goals': ['   ', '']})
    assert blank.coverage_goals == []

    for duplicate in (['目标甲', '目标甲 '], ['目标甲', ' 目标甲']):
        with pytest.raises(ValidationError, match='coverage goals must be unique'):
            GenerationRequest.model_validate({**base, 'coverage_goals': duplicate})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'status',
    [
        DatasetStatus.DRAFT,
        DatasetStatus.NEEDS_REVIEW,
        DatasetStatus.APPROVED,
        DatasetStatus.REJECTED,
    ],
)
async def test_generation_deduplicates_questions_from_existing_samples_of_any_status(
    app_state, status
):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    existing = approved_sample('earlier-task', snapshot=snapshot).model_copy(
        update={
            'status': status,
            'review_reason': '此前审核未通过。' if status is DatasetStatus.REJECTED else None,
        }
    )
    samples.create_many([existing])
    outputs = iter(['["模拟问题？", "新的问题？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(_: str) -> str:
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
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.duplicate_question_count == 1
    assert result.unsupported_question_count == 0
    assert result.coverage[0].generated_question_count == 1
    assert result.coverage[0].duplicate_question_count == 1
    assert result.coverage[0].supported_sample_count == 1
    stored = samples.get(result.sample_ids[0])
    assert stored is not None
    assert stored.question == '新的问题？'


@pytest.mark.asyncio
async def test_generation_deduplicates_across_coverage_goals_and_attributes_duplicate_counts(
    app_state,
):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-a': '目标甲关系。', 'edge-b': '目标乙关系。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'目标甲': ['edge-a'], '目标乙': ['edge-b']},
        answer_edges={'共享问题？': ['edge-a'], '乙问题？': ['edge-b']},
        edge_facts=edge_facts,
    )
    document_store = FakeDocumentStore()
    for edge_uuid, fact in edge_facts.items():
        save_relation_review_for_test(
            repository,
            graphiti,
            document_store,
            edge_uuid=edge_uuid,
            fact=fact,
        )
    outputs = iter(
        [
            '["共享问题？"]',
            '["共享问题？", "乙问题？"]',
            '整理甲。',
            '回答甲。',
            '整理乙。',
            '回答乙。',
        ]
    )

    async def llm_call(_: str) -> str:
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
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['目标甲', '目标乙'], 'question_count': 2}
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 2
    assert result.duplicate_question_count == 1
    assert result.stop_reason == 'question_budget_exhausted'
    assert [item.generated_question_count for item in result.coverage] == [1, 1]
    assert [item.duplicate_question_count for item in result.coverage] == [0, 1]
    assert [item.supported_sample_count for item in result.coverage] == [1, 1]
    stored = {sample.question for sample in samples.list(task_id=str(task.task_id))}
    assert stored == {'共享问题？', '乙问题？'}


class BucketedCoverageGraph(FakeGraphiti):
    """Expose several verified edges across relation and source buckets."""

    def __init__(
        self,
        *,
        goal_edges: dict[str, list[str]],
        answer_edges: dict[str, list[str]],
        edge_facts: dict[str, str],
        edge_names: dict[str, str],
        edge_episodes: dict[str, list[str]],
    ) -> None:
        super().__init__()
        self.goal_edges = goal_edges
        self.answer_edges = answer_edges
        self.edge_facts = edge_facts
        self.edge_names = edge_names
        self.edge_episodes = edge_episodes

    def _edge(self, edge_uuid: str) -> SimpleNamespace:
        return SimpleNamespace(
            uuid=edge_uuid,
            group_id='books-graph',
            name=self.edge_names[edge_uuid],
            fact=self.edge_facts[edge_uuid],
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=self.edge_episodes[edge_uuid],
        )

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        edge_ids = self.answer_edges.get(query)
        for goal, configured in self.goal_edges.items():
            if query.startswith(goal):
                edge_ids = configured
                break
        if edge_ids is None:
            edge_ids = []
        edges = [self._edge(edge_uuid) for edge_uuid in edge_ids]
        episodes = [self.episode_nodes[EPISODE_ID]] if edges else []
        return SimpleNamespace(edges=edges, episodes=episodes)


@pytest.mark.asyncio
async def test_generation_coverage_matrix_groups_units_by_relation_and_source(app_state):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    second_episode_id, second_text = configure_mixed_document_store(document_store)
    edge_facts = {
        'edge-a': '甲关系事实。',
        'edge-b': '乙关系事实。',
        'edge-c': '丙关系事实。',
    }
    graphiti = BucketedCoverageGraph(
        goal_edges={'关系识别': ['edge-a', 'edge-b', 'edge-c']},
        answer_edges={'乙证据问题？': ['edge-b']},
        edge_facts=edge_facts,
        edge_names={
            'edge-a': 'relates_to',
            'edge-b': 'relates_to',
            'edge-c': 'supports',
        },
        edge_episodes={
            'edge-a': [EPISODE_ID],
            'edge-b': [second_episode_id],
            'edge-c': [EPISODE_ID],
        },
    )
    graphiti.episode_nodes[second_episode_id] = FakeGraphiti._episode(
        second_episode_id, 'book-2', second_text
    )
    for edge_uuid, fact in edge_facts.items():
        references = [
            verified_episode_reference(
                graphiti.episode_nodes[episode_id],
                document_store=document_store,
                graph_scope='books-graph',
                allowed_corpus_ids={'books'},
            )
            for episode_id in graphiti.edge_episodes[edge_uuid]
        ]
        assert all(reference is not None for reference in references)
        sources = [reference for reference in references if reference is not None]
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid=edge_uuid,
            status='supported',
            reviewer='test-reviewer',
            note='Reviewed against the source snapshot.',
            evidence_sha256=relation_evidence_hash(
                fact,
                sources,
                graph_scope='books-graph',
                edge_uuid=edge_uuid,
                edge_name=graphiti.edge_names[edge_uuid],
                source_node_uuid=SOURCE_NODE_UUID,
                target_node_uuid=TARGET_NODE_UUID,
            ),
        )
    outputs = iter(['["乙证据问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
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

    assert result.status is TaskStatus.REVIEW
    assert [unit.unit_id for unit in result.candidate_coverage_units] == [
        'graph_edge:edge-a',
        'graph_edge:edge-b',
        'graph_edge:edge-c',
    ]
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-b']
    assert result.uncovered_coverage_unit_ids == [
        'graph_edge:edge-a',
        'graph_edge:edge-c',
    ]
    assert result.coverage[0].candidate_coverage_unit_ids == [
        'graph_edge:edge-a',
        'graph_edge:edge-b',
        'graph_edge:edge-c',
    ]
    assert result.coverage[0].covered_coverage_unit_ids == ['graph_edge:edge-b']
    assert result.coverage[0].uncovered_coverage_unit_ids == [
        'graph_edge:edge-a',
        'graph_edge:edge-c',
    ]

    assert [entry.relation_type for entry in result.relation_type_coverage] == [
        'relates_to',
        'supports',
    ]
    relates, supports = result.relation_type_coverage
    assert relates.candidate_unit_ids == ['graph_edge:edge-a', 'graph_edge:edge-b']
    assert relates.covered_unit_ids == ['graph_edge:edge-b']
    assert relates.uncovered_unit_ids == ['graph_edge:edge-a']
    assert (
        relates.candidate_unit_count,
        relates.covered_unit_count,
        relates.uncovered_unit_count,
    ) == (2, 1, 1)
    assert supports.candidate_unit_ids == ['graph_edge:edge-c']
    assert supports.covered_unit_ids == []
    assert supports.uncovered_unit_ids == ['graph_edge:edge-c']
    assert (
        supports.candidate_unit_count,
        supports.covered_unit_count,
        supports.uncovered_unit_count,
    ) == (1, 0, 1)

    assert [entry.document_id for entry in result.source_coverage] == ['book-1', 'book-2']
    book_one, book_two = result.source_coverage
    assert book_one.candidate_unit_ids == ['graph_edge:edge-a', 'graph_edge:edge-c']
    assert book_one.covered_unit_ids == []
    assert book_one.uncovered_unit_ids == ['graph_edge:edge-a', 'graph_edge:edge-c']
    assert (
        book_one.candidate_unit_count,
        book_one.covered_unit_count,
        book_one.uncovered_unit_count,
    ) == (2, 0, 2)
    assert book_two.candidate_unit_ids == ['graph_edge:edge-b']
    assert book_two.covered_unit_ids == ['graph_edge:edge-b']
    assert book_two.uncovered_unit_ids == []
    assert (
        book_two.candidate_unit_count,
        book_two.covered_unit_count,
        book_two.uncovered_unit_count,
    ) == (1, 1, 0)
    assert 'neither inventory is exhaustive' in result.coverage_note


@pytest.mark.asyncio
async def test_generation_reports_model_returned_fewer_questions_stop_reason(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["唯一问题？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(_: str) -> str:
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
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.stop_reason == 'model_returned_fewer_questions'
    assert result.coverage[0].status == 'covered'
    assert result.coverage[0].generated_question_count == 1
    assert result.coverage[0].duplicate_question_count == 0
    assert result.coverage[0].unsupported_question_count == 0
    assert result.coverage[0].supported_sample_count == 1
    assert 'Stop reason: model_returned_fewer_questions.' in result.coverage_note


@pytest.mark.asyncio
async def test_generation_reports_evidence_or_quality_filters_stop_reason(app_state):
    repository, samples, snapshot, task = app_state

    class MissingSupportGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('无证据问题'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graphiti = MissingSupportGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["有证据的问题？", "有证据的问题。", "无证据问题？"]',
            '依据图谱证据整理。',
            '模拟分析结果。',
        ]
    )

    async def llm_call(_: str) -> str:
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
    request = generation_request(snapshot).model_copy(update={'question_count': 3})

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.duplicate_question_count == 1
    assert result.unsupported_question_count == 1
    assert result.stop_reason == 'evidence_or_quality_filters'
    assert result.coverage[0].status == 'covered'
    assert result.coverage[0].generated_question_count == 2
    assert result.coverage[0].duplicate_question_count == 1
    assert result.coverage[0].unsupported_question_count == 1
    assert result.coverage[0].supported_sample_count == 1
    assert 'Stop reason: evidence_or_quality_filters.' in result.coverage_note
    stored = samples.list(task_id=str(task.task_id))
    assert [sample.question for sample in stored] == ['有证据的问题？']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'is_current', 'reviewer'),
    [
        pytest.param(None, True, 'test-reviewer', id='missing-review'),
        pytest.param('unsupported', True, 'test-reviewer', id='unsupported-review'),
        pytest.param('partially_supported', True, 'test-reviewer', id='partially-supported-review'),
        pytest.param('supported', False, 'test-reviewer', id='stale-fingerprint'),
        pytest.param('supported', True, '', id='missing-reviewer'),
        pytest.param('supported', True, '   ', id='blank-reviewer'),
    ],
)
async def test_review_approval_requires_current_human_supported_relation_review(
    client, app_state, status, is_current, reviewer
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    if status is not None:
        save_relation_review_for_test(
            repository,
            FakeGraphiti(),
            FakeDocumentStore(),
            status=status,
            is_current=is_current,
            reviewer=reviewer,
        )
    samples.create_many([sample])

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert response.status_code == 422
    assert 'graph relation edge-1 lacks a current supporting review' in response.json()['detail']
    stored = samples.get(sample.sample_id)
    assert stored is not None
    assert stored.status is DatasetStatus.NEEDS_REVIEW
    audit_count = repository._connection.execute(
        'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?',
        (sample.sample_id,),
    ).fetchone()[0]
    assert audit_count == 0
