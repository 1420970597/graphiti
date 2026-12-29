"""Focused service/API tests for explicit generation coverage unit targets (TODO 5.1/5.2)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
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
    configure_mixed_document_store,
    generation_request,
    publish_template_for_test,
    save_relation_review_for_test,
)

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    DEFAULT_COVERAGE_GOAL,
    DatasetSampleRepository,
    GenerationRequest,
    GenerationResult,
    GenerationService,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import get_dataset_sample_repository
from graph_service.business.generation_router import router as generation_router
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _create_typed_snapshot_and_task(
    repository: BusinessRepository,
    *,
    scenario_type: str = 'field-operations',
) -> tuple[ScenarioSnapshot, Any]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Typed scenario',
            scenario_type=scenario_type,
            initial_situation={'area': 'training-area'},
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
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
    return snapshot, task


@pytest.fixture
def app_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = _create_typed_snapshot_and_task(repository)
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
        subject='preparer-1',
        roles={BusinessRole.DATA_PREPARER},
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


class ExplicitTargetCoverageGraph(FakeGraphiti):
    """Expose scripted edges with distinct endpoints, relation names and sources."""

    def __init__(
        self,
        *,
        goal_edges: dict[str, list[str]],
        answer_edges: dict[str, list[str]],
        edge_specs: dict[str, dict[str, Any]],
    ) -> None:
        super().__init__()
        self.goal_edges = goal_edges
        self.answer_edges = answer_edges
        self.edge_specs = edge_specs

    def _edge(self, edge_uuid: str) -> SimpleNamespace:
        spec = self.edge_specs[edge_uuid]
        return SimpleNamespace(
            uuid=edge_uuid,
            group_id='books-graph',
            name=spec['name'],
            fact=spec['fact'],
            source_node_uuid=spec['source_node_uuid'],
            target_node_uuid=spec['target_node_uuid'],
            episodes=list(spec['episodes']),
        )

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        edge_ids: list[str] | None = None
        for goal, configured in self.goal_edges.items():
            if query.startswith(goal):
                edge_ids = configured
                break
        if edge_ids is None:
            edge_ids = self.answer_edges.get(query, [])
        edges = [self._edge(edge_uuid) for edge_uuid in edge_ids]
        episodes = [self.episode_nodes[EPISODE_ID]] if edges else []
        return SimpleNamespace(edges=edges, episodes=episodes)


def _review_graph_edges(
    repository: BusinessRepository,
    graphiti: ExplicitTargetCoverageGraph,
    document_store: FakeDocumentStore,
) -> None:
    for edge_uuid, spec in graphiti.edge_specs.items():
        graphiti.edge_name = spec['name']
        graphiti.edge_episode_ids = list(spec['episodes'])
        graphiti.source_node_uuid = spec['source_node_uuid']
        graphiti.target_node_uuid = spec['target_node_uuid']
        save_relation_review_for_test(
            repository,
            graphiti,
            document_store,
            edge_uuid=edge_uuid,
            fact=spec['fact'],
        )


def _target_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'unit_type': 'topic',
        'unit_id': 'topic-a',
        'label': 'Topic A',
        'edge_ids': ['edge-a'],
    }
    payload.update(overrides)
    return payload


def _request_with_targets(snapshot: ScenarioSnapshot, targets: list[dict[str, Any]]):
    base = generation_request(snapshot).model_dump(mode='json')
    return GenerationRequest.model_validate({**base, 'coverage_targets': targets})


@pytest.mark.asyncio
async def test_generation_reports_explicit_topic_subgraph_scenario_and_requirement_inventories(
    app_state,
):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    second_episode_id, second_text = configure_mixed_document_store(document_store)
    other_node_uuid = '20000000-0000-4000-8000-000000000009'
    edge_specs = {
        'edge-a': {
            'name': 'relates_to',
            'fact': '甲关系事实。',
            'source_node_uuid': SOURCE_NODE_UUID,
            'target_node_uuid': TARGET_NODE_UUID,
            'episodes': [EPISODE_ID],
        },
        'edge-b': {
            'name': 'supports',
            'fact': '乙关系事实。',
            'source_node_uuid': SOURCE_NODE_UUID,
            'target_node_uuid': other_node_uuid,
            'episodes': [second_episode_id],
        },
        'edge-c': {
            'name': 'supports',
            'fact': '丙关系事实。',
            'source_node_uuid': SOURCE_NODE_UUID,
            'target_node_uuid': TARGET_NODE_UUID,
            'episodes': [EPISODE_ID],
        },
    }
    graphiti = ExplicitTargetCoverageGraph(
        goal_edges={'关系识别': ['edge-a', 'edge-b', 'edge-c']},
        answer_edges={'乙证据问题？': ['edge-a']},
        edge_specs=edge_specs,
    )
    graphiti.episode_nodes[second_episode_id] = FakeGraphiti._episode(
        second_episode_id, 'book-2', second_text
    )
    _review_graph_edges(repository, graphiti, document_store)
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
    request = _request_with_targets(
        snapshot,
        [
            _target_payload(unit_id='topic-missing', edge_ids=['missing-edge']),
            _target_payload(unit_id='topic-control', edge_ids=[' edge-a ', 'edge-a']),
            _target_payload(
                unit_type='subgraph',
                unit_id='subgraph-alpha',
                edge_ids=[],
                node_ids=[SOURCE_NODE_UUID, TARGET_NODE_UUID],
            ),
            _target_payload(
                unit_type='subgraph',
                unit_id='subgraph-book-two',
                edge_ids=['edge-b'],
                node_ids=[],
            ),
            _target_payload(
                unit_type='scenario_type',
                unit_id='field-operations',
                edge_ids=[],
                label='Field operations',
            ),
            _target_payload(
                unit_type='scenario_type',
                unit_id='other-scenario-type',
                edge_ids=[],
            ),
            _target_payload(
                unit_type='business_requirement',
                unit_id='req-supports',
                edge_ids=[],
                relation_types=['supports'],
            ),
            _target_payload(
                unit_type='business_requirement',
                unit_id='req-relates',
                edge_ids=[],
                relation_types=['relates_to'],
            ),
        ],
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.coverage_exhaustive is False
    assert result.coverage_scope == 'configured_goal_retrieval_results'
    assert result.unsupported_coverage_unit_ids == [
        'scenario_type:other-scenario-type',
        'topic:topic-missing',
    ]

    assert [entry.unit_id for entry in result.topic_coverage] == [
        'topic-control',
        'topic-missing',
    ]
    control, missing = result.topic_coverage
    assert control.status == 'covered'
    assert control.supported is True
    assert control.unsupported_reason is None
    assert control.candidate_unit_ids == ['graph_edge:edge-a']
    assert control.covered_unit_ids == ['graph_edge:edge-a']
    assert control.uncovered_unit_ids == []
    assert (control.candidate_unit_count, control.covered_unit_count) == (1, 1)
    assert (control.uncovered_unit_count, control.label) == (0, 'Topic A')
    assert missing.status == 'unsupported'
    assert missing.supported is False
    assert missing.unsupported_reason == 'no_matching_verified_edge_evidence'
    assert missing.candidate_unit_ids == []
    assert missing.candidate_unit_count == 0

    assert [entry.unit_id for entry in result.subgraph_coverage] == [
        'subgraph-alpha',
        'subgraph-book-two',
    ]
    alpha, book_two = result.subgraph_coverage
    assert alpha.candidate_unit_ids == ['graph_edge:edge-a', 'graph_edge:edge-c']
    assert alpha.covered_unit_ids == ['graph_edge:edge-a']
    assert alpha.uncovered_unit_ids == ['graph_edge:edge-c']
    assert (alpha.candidate_unit_count, alpha.covered_unit_count) == (2, 1)
    assert (alpha.uncovered_unit_count, alpha.status) == (1, 'uncovered')
    assert book_two.candidate_unit_ids == ['graph_edge:edge-b']
    assert book_two.covered_unit_ids == []
    assert book_two.uncovered_unit_ids == ['graph_edge:edge-b']
    assert book_two.status == 'uncovered'

    assert [entry.unit_id for entry in result.scenario_type_coverage] == [
        'field-operations',
        'other-scenario-type',
    ]
    matched_type, other_type = result.scenario_type_coverage
    assert matched_type.status == 'covered'
    assert matched_type.supported is True
    assert matched_type.candidate_unit_ids == ['scenario_type:field-operations']
    assert matched_type.covered_unit_ids == ['scenario_type:field-operations']
    assert matched_type.candidate_unit_count == 1
    assert matched_type.covered_unit_count == 1
    assert other_type.status == 'unsupported'
    assert other_type.unsupported_reason == 'scenario_type_mismatch'
    assert other_type.candidate_unit_ids == []

    assert [entry.unit_id for entry in result.business_requirement_coverage] == [
        'req-relates',
        'req-supports',
    ]
    req_relates, req_supports = result.business_requirement_coverage
    assert req_relates.status == 'covered'
    assert req_relates.candidate_unit_ids == ['graph_edge:edge-a']
    assert req_supports.status == 'uncovered'
    assert req_supports.candidate_unit_ids == [
        'graph_edge:edge-b',
        'graph_edge:edge-c',
    ]
    assert req_supports.covered_unit_ids == []
    assert req_supports.uncovered_unit_ids == [
        'graph_edge:edge-b',
        'graph_edge:edge-c',
    ]
    assert 'Explicit configured coverage targets:' in result.coverage_note
    assert 'coverage_exhaustive=false' in result.coverage_note
    dumped = result.model_dump(mode='json')
    assert dumped['topic_coverage'][0]['unit_type'] == 'topic'
    assert dumped['topic_coverage'][0]['candidate_unit_count'] == 1
    assert dumped['unsupported_coverage_unit_ids'] == result.unsupported_coverage_unit_ids


@pytest.mark.asyncio
async def test_generation_sets_coverage_exhaustive_only_for_covered_explicit_targets(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["唯一问题？"]', '依据图谱证据整理。', '形成回答。'])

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
    request = _request_with_targets(
        snapshot,
        [
            _target_payload(unit_id='topic-all', edge_ids=['edge-1']),
            _target_payload(
                unit_type='scenario_type',
                unit_id='field-operations',
                edge_ids=[],
            ),
        ],
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.uncovered_coverage_unit_ids == []
    assert result.unsupported_coverage_unit_ids == []
    assert [entry.status for entry in result.topic_coverage] == ['covered']
    assert [entry.status for entry in result.scenario_type_coverage] == ['covered']
    assert result.coverage_exhaustive is True
    assert 'coverage_exhaustive=true' in result.coverage_note
    assert 'does not assert exhaustive graph coverage' in result.coverage_note


@pytest.mark.asyncio
async def test_generation_coverage_target_goal_scope_and_zero_sample_failure(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["唯一问题？"]', '依据图谱证据整理。', '形成回答。'])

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
    base = generation_request(snapshot).model_dump(mode='json')
    request = GenerationRequest.model_validate(
        {
            **base,
            'coverage_goals': ['关系识别', 'no-evidence-goal'],
            'question_count': 2,
            'coverage_targets': [
                _target_payload(
                    unit_id='goal-scoped',
                    goal='no-evidence-goal',
                    edge_ids=['edge-1'],
                ),
                _target_payload(unit_id='all-goals', edge_ids=['edge-1']),
                _target_payload(
                    unit_type='scenario_type',
                    unit_id='field-operations',
                    edge_ids=[],
                    goal='no-evidence-goal',
                ),
            ],
        }
    )

    original_search = graphiti.search

    async def scoped_search(*, group_ids, query, scope, limit):
        if query.startswith('no-evidence-goal'):
            return SimpleNamespace(edges=[], episodes=[])
        return await original_search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graphiti.search = scoped_search  # type: ignore[method-assign]
    outputs = iter(
        [
            '["唯一问题？"]',
            '依据图谱证据整理。',
            '形成回答。',
        ]
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.coverage_exhaustive is False
    goal_scoped, all_goals = result.topic_coverage
    assert goal_scoped.unit_id == 'all-goals'
    assert goal_scoped.status == 'covered'
    assert all_goals.unit_id == 'goal-scoped'
    assert all_goals.status == 'unsupported'
    assert all_goals.unsupported_reason == 'coverage_goal_no_evidence'
    assert all_goals.goal == 'no-evidence-goal'
    scenario_goal = result.scenario_type_coverage[0]
    assert scenario_goal.unit_id == 'field-operations'
    assert scenario_goal.status == 'unsupported'
    assert scenario_goal.unsupported_reason == 'coverage_goal_no_evidence'
    assert result.unsupported_coverage_unit_ids == [
        'scenario_type:field-operations',
        'topic:goal-scoped',
    ]

    failed_snapshot, failed_task = _create_typed_snapshot_and_task(
        repository, scenario_type='field-operations'
    )

    async def unexpected_llm_call(_: str) -> str:
        raise AssertionError('LLM must not be called')

    failed_service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(with_evidence=False),
        document_store=cast(DocumentStore, FakeDocumentStore()),
        allowed_corpus_ids={'books'},
        llm_call=unexpected_llm_call,
        model_id='test-model',
    )
    failed_request = _request_with_targets(
        failed_snapshot,
        [
            _target_payload(unit_id='topic-missing', edge_ids=['edge-1']),
            _target_payload(
                unit_type='scenario_type',
                unit_id='field-operations',
                edge_ids=[],
            ),
        ],
    )
    failed = await failed_service.generate(str(failed_task.task_id), failed_request)

    assert failed.status is TaskStatus.FAILED
    assert failed.sample_ids == []
    assert failed.coverage_exhaustive is False
    assert failed.topic_coverage[0].status == 'unsupported'
    assert failed.topic_coverage[0].unsupported_reason == ('no_matching_verified_edge_evidence')
    assert failed.scenario_type_coverage[0].status == 'uncovered'
    assert failed.scenario_type_coverage[0].supported is True
    assert failed.scenario_type_coverage[0].uncovered_unit_ids == ['scenario_type:field-operations']
    assert failed.unsupported_coverage_unit_ids == ['topic:topic-missing']
    assert 'Explicit configured coverage targets:' in failed.coverage_note
    assert 'are not exhaustive' in failed.coverage_note


def test_coverage_target_validation_normalizes_and_rejects_invalid_configurations(app_state):
    _, _, snapshot, _ = app_state
    base = generation_request(snapshot).model_dump(mode='json')

    normalized = GenerationRequest.model_validate(
        {
            **base,
            'coverage_targets': [
                {
                    'unit_type': 'topic',
                    'unit_id': '  topic-a  ',
                    'label': '  Topic A  ',
                    'edge_ids': [' edge-1 ', 'edge-1'],
                    'relation_types': ['relates_to', 'relates_to'],
                },
                {
                    'unit_type': 'business_requirement',
                    'unit_id': 'topic-a',
                    'document_ids': ['book-1'],
                },
                {
                    'unit_type': 'subgraph',
                    'unit_id': 'subgraph-a',
                    'node_ids': [SOURCE_NODE_UUID],
                },
                {
                    'unit_type': 'scenario_type',
                    'unit_id': ' field-operations ',
                },
            ],
        }
    )
    assert [target.unit_id for target in normalized.coverage_targets] == [
        'topic-a',
        'topic-a',
        'subgraph-a',
        'field-operations',
    ]
    topic_target = normalized.coverage_targets[0]
    assert topic_target.label == 'Topic A'
    assert topic_target.edge_ids == ['edge-1']
    assert topic_target.relation_types == ['relates_to']

    invalid_targets = [
        (
            'scenario_type coverage targets do not accept graph selectors',
            {'unit_type': 'scenario_type', 'unit_id': 'type-a', 'edge_ids': ['edge-1']},
        ),
        (
            'node_ids are only supported for subgraph coverage targets',
            {'unit_type': 'topic', 'unit_id': 'topic-a', 'node_ids': [SOURCE_NODE_UUID]},
        ),
        (
            'subgraph coverage targets require edge_ids or node_ids',
            {'unit_type': 'subgraph', 'unit_id': 'subgraph-a'},
        ),
        (
            'subgraph coverage targets only accept edge_ids and node_ids',
            {
                'unit_type': 'subgraph',
                'unit_id': 'subgraph-a',
                'relation_types': ['relates_to'],
            },
        ),
        (
            'topic coverage targets require at least one explicit selector',
            {'unit_type': 'topic', 'unit_id': 'topic-a'},
        ),
        (
            'edge_ids must not contain blank values',
            {'unit_type': 'topic', 'unit_id': 'topic-a', 'edge_ids': ['  ']},
        ),
        (
            'unit_id must not be blank',
            {'unit_type': 'topic', 'unit_id': '   ', 'edge_ids': ['edge-1']},
        ),
        (
            'goal must not be blank when provided',
            {
                'unit_type': 'topic',
                'unit_id': 'topic-a',
                'edge_ids': ['edge-1'],
                'goal': '   ',
            },
        ),
    ]
    for message, target in invalid_targets:
        with pytest.raises(ValidationError, match=message):
            GenerationRequest.model_validate({**base, 'coverage_targets': [target]})

    with pytest.raises(
        ValidationError,
        match='coverage target goal must reference a configured coverage goal',
    ):
        GenerationRequest.model_validate(
            {
                **base,
                'coverage_goals': ['关系识别'],
                'coverage_targets': [_target_payload(goal='unknown-goal')],
            }
        )

    with pytest.raises(
        ValidationError,
        match='coverage targets must be unique per unit_type and unit_id',
    ):
        GenerationRequest.model_validate(
            {
                **base,
                'coverage_targets': [
                    _target_payload(unit_id='same-id'),
                    _target_payload(unit_id='same-id', edge_ids=['edge-2']),
                ],
            }
        )

    default_goal_request = GenerationRequest.model_validate(
        {
            **base,
            'coverage_goals': [],
            'coverage_targets': [_target_payload(goal=DEFAULT_COVERAGE_GOAL)],
        }
    )
    assert default_goal_request.coverage_targets[0].goal == DEFAULT_COVERAGE_GOAL


def test_generation_request_identity_omits_default_targets_and_binds_configured_targets(app_state):
    _, _, snapshot, _ = app_state
    request = generation_request(snapshot)
    legacy_payload = generation_request_identity_payload(request)
    assert 'coverage_targets' not in legacy_payload

    configured = _request_with_targets(
        snapshot,
        [
            _target_payload(unit_id='topic-a', edge_ids=['edge-1']),
            _target_payload(
                unit_type='scenario_type',
                unit_id='field-operations',
                edge_ids=[],
            ),
        ],
    )
    payload = generation_request_identity_payload(configured)
    assert payload['coverage_targets'] == [
        target.model_dump(mode='json') for target in configured.coverage_targets
    ]


@pytest.mark.asyncio
async def test_generation_api_accepts_and_validates_explicit_coverage_targets(
    client, app_state, api_app
):
    _, _, snapshot, task = app_state
    payload = generation_request(snapshot).model_dump(mode='json')
    payload['coverage_targets'] = [
        _target_payload(unit_id='topic-a', edge_ids=['edge-1']),
        _target_payload(
            unit_type='scenario_type',
            unit_id='field-operations',
            edge_ids=[],
        ),
    ]

    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=payload,
    )

    assert response.status_code == 202, response.text
    queued = api_app.state.job_queue.get(response.json()['job_id'])
    expected_targets = [
        target.model_dump(mode='json')
        for target in GenerationRequest.model_validate(payload).coverage_targets
    ]
    assert queued.payload['request']['coverage_targets'] == expected_targets
    assert queued.payload['request']['coverage_targets'][0]['unit_id'] == 'topic-a'

    invalid = {
        **payload,
        'coverage_targets': [
            _target_payload(unit_id='topic-a', edge_ids=['edge-1'], goal='unknown-goal')
        ],
    }
    invalid_response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=invalid,
    )
    assert invalid_response.status_code == 422
    assert 'coverage target goal must reference a configured coverage goal' in (
        invalid_response.text
    )


def test_scenario_type_is_explicit_normalized_and_blank_rejected():
    template = ScenarioTemplateCreate(name='Typed scenario', scenario_type='  field-operations  ')
    assert template.scenario_type == 'field-operations'
    assert ScenarioTemplateCreate(name='Untyped scenario').scenario_type == ''

    with pytest.raises(ValidationError, match='scenario_type must not be blank when provided'):
        ScenarioTemplateCreate(name='Blank type', scenario_type='   ')


def test_stored_legacy_generation_result_defaults_configured_coverage_fields():
    restored = GenerationResult.model_validate(
        {
            'task_id': 'task-1',
            'sample_ids': ['sample-a'],
            'status': 'review',
            'question_count': 1,
            'retrieved_evidence_count': 0,
            'duplicate_question_count': 0,
            'unsupported_question_count': 0,
            'coverage_goals': ['goal'],
            'coverage': [
                {
                    'goal': 'goal',
                    'matched': True,
                    'evidence_count': 1,
                    'generated_question_count': 1,
                    'duplicate_question_count': 0,
                    'unsupported_question_count': 0,
                    'supported_sample_count': 1,
                    'status': 'covered',
                }
            ],
            'uncovered_goals': [],
            'stop_reason': 'question_budget_exhausted',
            'coverage_note': 'legacy report',
        }
    )
    assert restored.topic_coverage == []
    assert restored.subgraph_coverage == []
    assert restored.scenario_type_coverage == []
    assert restored.business_requirement_coverage == []
    assert restored.unsupported_coverage_unit_ids == []
    assert restored.coverage_exhaustive is False
