"""Focused TODO 5.4/5.5 tests for similarity reports and stop termination records."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError
from test_business_generation_api import (
    BoundedIterationGraph,
    FakeDocumentStore,
    FakeGraphiti,
    _iteration_request,
    _scripted_llm,
    approved_sample,
    create_snapshot_and_task,
    generation_request,
    save_relation_review_for_test,
)

from graph_service.business import generation as generation_module
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import (
    QUESTION_DUPLICATE_THRESHOLD,
    QUESTION_SIMILARITY_METHOD,
    QUESTION_SIMILARITY_VERSION,
    CoverageIterationPolicy,
    DatasetSampleRepository,
    GenerationService,
    QuestionSimilarityPolicy,
    _content_digest,
    _QuestionDeduplicator,
    generation_request_identity_payload,
    register_question_similarity_method,
)
from graph_service.business.jobs import JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.models import TaskStatus
from graph_service.business.repository import BusinessRepository


@pytest.fixture
def app_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    yield repository, samples, snapshot, task
    repository.close()


def _service(
    repository: BusinessRepository,
    samples: DatasetSampleRepository,
    graphiti: Any,
    document_store: FakeDocumentStore,
    llm_call: Any,
    **kwargs: Any,
) -> GenerationService:
    return GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        **kwargs,
    )


class MissingSupportGraph(FakeGraphiti):
    async def search(self, *, group_ids, query, scope, limit):
        if query.startswith('无证据问题'):
            self.group_ids.append(group_ids)
            return SimpleNamespace(edges=[], episodes=[])
        return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)


def test_question_similarity_policy_defaults_bounds_identity_and_registration(
    app_state, monkeypatch
):
    _, _, snapshot, _ = app_state
    default = QuestionSimilarityPolicy()
    assert default.version == QUESTION_SIMILARITY_VERSION
    assert default.method == QUESTION_SIMILARITY_METHOD
    assert default.threshold == QUESTION_DUPLICATE_THRESHOLD

    for invalid in (
        {'version': 'question-similarity.v2'},
        {'method': ''},
        {'method': 'missing_method'},
        {'threshold': 0.49},
        {'threshold': 1.01},
        {'unexpected': True},
    ):
        with pytest.raises(ValidationError):
            QuestionSimilarityPolicy.model_validate(invalid)

    with pytest.raises(ValueError, match='name is invalid'):
        register_question_similarity_method('Bad Name', lambda left, right: 0.0)
    with pytest.raises(ValueError, match='must be callable'):
        register_question_similarity_method('valid_name', 'not-callable')  # type: ignore[arg-type]

    request = generation_request(snapshot)
    assert 'question_similarity' not in generation_request_identity_payload(request)

    configured = request.model_copy(
        update={
            'question_similarity': QuestionSimilarityPolicy(
                threshold=0.9,
            )
        }
    )
    assert generation_request_identity_payload(configured)['question_similarity'] == {
        'version': QUESTION_SIMILARITY_VERSION,
        'method': QUESTION_SIMILARITY_METHOD,
        'threshold': 0.9,
    }

    monkeypatch.setitem(
        generation_module._QUESTION_SIMILARITY_SCORERS,
        'exact_text_v1',
        lambda left, right: 1.0 if left.text == right.text else 0.0,
    )
    custom = QuestionSimilarityPolicy(method='exact_text_v1')
    assert custom.method == 'exact_text_v1'


def test_question_deduplicator_report_is_deterministic_and_content_free():
    policy = QuestionSimilarityPolicy()
    first = _QuestionDeduplicator(
        ['模拟问题？'],
        existing_references=[('existing_sample', 'sample-existing')],
        policy=policy,
    )
    second = _QuestionDeduplicator(
        ['模拟问题？'],
        existing_references=[('existing_sample', 'sample-existing')],
        policy=policy,
    )
    duplicate_existing = first.find_duplicate(
        '模拟问题。', candidate_index=1, goal='关系识别', round_number=1
    )
    second_duplicate = second.find_duplicate(
        '模拟问题。', candidate_index=1, goal='关系识别', round_number=1
    )
    assert duplicate_existing is not None
    assert second_duplicate is not None
    assert duplicate_existing.model_dump(mode='json') == second_duplicate.model_dump(mode='json')
    assert duplicate_existing.matched_source == 'existing_sample'
    assert duplicate_existing.matched_reference == 'sample-existing'
    assert duplicate_existing.matched_question_sha256 == _content_digest('模拟问题？')
    assert duplicate_existing.question_sha256 == _content_digest('模拟问题。')
    assert duplicate_existing.similarity == 1.0
    assert duplicate_existing.reason == 'exact_text'

    first.remember(['新的问题？'], references=['candidate:2'])
    duplicate_generated = first.find_duplicate(
        '新的问题？', candidate_index=3, goal='关系识别', round_number=2
    )
    assert duplicate_generated is not None
    assert duplicate_generated.matched_source == 'generated_question'
    assert duplicate_generated.matched_reference == 'candidate:2'
    serialized = duplicate_generated.model_dump_json()
    assert '新的问题' not in serialized
    assert '模拟问题' not in serialized

    empty = first.find_duplicate('？？？', candidate_index=4, goal='关系识别', round_number=2)
    assert empty is not None
    assert empty.reason == 'normalized_text_empty'
    assert empty.matched_source == 'empty_normalized_text'
    assert empty.similarity == 0.0


@pytest.mark.asyncio
async def test_generation_reports_duplicate_format_and_unanswerable_markers(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = MissingSupportGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    existing = approved_sample('earlier-task', snapshot=snapshot)
    samples.create_many([existing])
    llm_call, _prompts = _scripted_llm(
        ['["模拟问题？", "新问题？", "新问题。", "  ", 7, "未检查问题？"]']
    )
    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = generation_request(snapshot).model_copy(
        update={
            'question_count': 5,
            'coverage_iteration': CoverageIterationPolicy(
                max_rounds_per_goal=1,
                max_candidate_attempts=5,
                coverage_threshold=1.0,
            ),
        }
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.duplicate_question_count == 2
    report = result.duplicate_report
    assert report is not None
    assert report.version == 'question-duplicate-report.v1'
    assert report.method == QUESTION_SIMILARITY_METHOD
    assert report.threshold == QUESTION_DUPLICATE_THRESHOLD
    assert report.inspected_candidate_count == 5
    assert report.admitted_question_count == 1
    assert report.truncated_question_count == 0
    assert report.duplicate_count == 2
    assert report.format_rejected_count == 2
    assert report.unanswerable_count == 0
    assert [match.candidate_index for match in report.duplicate_matches] == [1, 3]
    assert report.duplicate_matches[0].matched_source == 'existing_sample'
    assert report.duplicate_matches[0].matched_reference == existing.sample_id
    assert report.duplicate_matches[1].matched_source == 'generated_question'
    assert report.duplicate_matches[1].matched_reference == 'candidate:2'
    assert [item.reason for item in report.format_rejections] == ['blank', 'non_text']
    assert [item.candidate_index for item in report.format_rejections] == [4, 5]
    serialized = result.model_dump_json()
    assert '新问题' not in serialized
    assert '模拟问题' not in serialized
    assert '未检查问题' not in serialized


@pytest.mark.asyncio
async def test_generation_marks_unanswerable_candidates_without_leaking_text(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = MissingSupportGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    llm_call, _prompts = _scripted_llm(['["有证据问题？", "无证据问题？"]'])
    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.unsupported_question_count == 1
    report = result.duplicate_report
    assert report is not None
    assert report.unanswerable_count == 1
    assert len(report.unanswerable_questions) == 1
    marker = report.unanswerable_questions[0]
    assert marker.candidate_index == 2
    assert marker.goal == '关系识别'
    assert marker.round == 1
    assert marker.question_sha256 == _content_digest('无证据问题？')
    assert marker.reason == 'no_retrievable_supporting_evidence'
    assert marker.supporting_evidence_count == 0
    assert '无证据问题' not in result.model_dump_json()


@pytest.mark.asyncio
async def test_generation_uses_registered_similarity_method_in_report(app_state, monkeypatch):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    monkeypatch.setitem(
        generation_module._QUESTION_SIMILARITY_SCORERS,
        'exact_text_v1',
        lambda left, right: 1.0 if left.text == right.text else 0.0,
    )
    llm_call, _prompts = _scripted_llm(['["甲乙之间有什么关系", "甲乙之间有什么关系呢"]'])
    service = _service(repository, samples, graphiti, document_store, llm_call)
    default_request = generation_request(snapshot).model_copy(update={'question_count': 2})
    # The default conservative method merges filler variants.
    default_unique, default_duplicates = _QuestionDeduplicator().deduplicate(
        ['甲乙之间有什么关系', '甲乙之间有什么关系呢']
    )
    assert default_unique == ['甲乙之间有什么关系']
    assert default_duplicates == 1

    request = default_request.model_copy(
        update={'question_similarity': QuestionSimilarityPolicy(method='exact_text_v1')}
    )
    result = await service.generate(str(task.task_id), request)

    assert result.question_count == 2
    assert result.duplicate_question_count == 0
    assert result.question_similarity == QuestionSimilarityPolicy(method='exact_text_v1')
    report = result.duplicate_report
    assert report is not None
    assert report.method == 'exact_text_v1'
    assert report.duplicate_count == 0
    assert report.admitted_question_count == 2


@pytest.mark.asyncio
async def test_generation_termination_records_budget_coverage_retry_and_quality(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    llm_call, _prompts = _scripted_llm(['["预算问题一？", "预算问题二？"]'])
    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    budget_result = await service.generate(str(task.task_id), request)
    budget_termination = budget_result.termination
    assert budget_termination is not None
    assert budget_termination.category == 'budget'
    assert budget_termination.reason == 'question_budget_exhausted'
    assert budget_termination.question_budget == 2
    assert budget_termination.persisted_sample_count == 2
    assert budget_termination.max_rounds_per_goal == 1
    assert budget_termination.coverage_iteration_enabled is False
    assert budget_termination.manual_stop is False

    coverage_snapshot, coverage_task = create_snapshot_and_task(repository)
    llm_call, _prompts = _scripted_llm(['["覆盖问题？"]'])
    service = _service(repository, samples, graphiti, document_store, llm_call)
    coverage_request = _iteration_request(
        coverage_snapshot,
        question_count=2,
        max_rounds_per_goal=2,
        coverage_threshold=0.5,
    )
    coverage_result = await service.generate(str(coverage_task.task_id), coverage_request)
    coverage_termination = coverage_result.termination
    assert coverage_termination is not None
    assert coverage_termination.category == 'coverage'
    assert coverage_termination.reason == 'coverage_threshold_met'
    assert coverage_termination.coverage_iteration_enabled is True
    assert coverage_termination.coverage_threshold == 0.5
    assert coverage_termination.coverage_threshold_met is True
    assert coverage_termination.covered_coverage_unit_count == 1
    assert coverage_termination.candidate_coverage_unit_count == 2

    retry_snapshot, retry_task = create_snapshot_and_task(repository)
    llm_call, _prompts = _scripted_llm(['["重试问题一？"]', '["重试问题二？"]'])
    service = _service(repository, samples, graphiti, document_store, llm_call)
    retry_request = _iteration_request(
        retry_snapshot,
        question_count=3,
        max_rounds_per_goal=2,
        coverage_threshold=1.0,
    )
    retry_result = await service.generate(str(retry_task.task_id), retry_request)
    retry_termination = retry_result.termination
    assert retry_termination is not None
    assert retry_termination.category == 'retry'
    assert retry_termination.reason == 'retry_budget_exhausted'
    assert retry_termination.max_rounds_per_goal == 2
    assert retry_termination.question_generation_call_count == 2

    quality_snapshot, quality_task = create_snapshot_and_task(repository)
    missing_graph = MissingSupportGraph()
    save_relation_review_for_test(repository, missing_graph, document_store)
    llm_call, _prompts = _scripted_llm(['["无证据问题？"]'])
    service = _service(repository, samples, missing_graph, document_store, llm_call)
    quality_result = await service.generate(
        str(quality_task.task_id),
        generation_request(quality_snapshot).model_copy(update={'question_count': 1}),
    )
    quality_termination = quality_result.termination
    assert quality_termination is not None
    assert quality_termination.category == 'quality'
    assert quality_termination.reason == 'no_supported_samples'
    assert quality_termination.persisted_sample_count == 0
    assert quality_termination.unsupported_question_count == 1


@pytest.mark.asyncio
async def test_generation_manual_stop_records_partial_termination(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    cancelled = False
    recorded: list[dict[str, Any]] = []

    async def llm_call(_: str) -> str:
        nonlocal cancelled
        cancelled = True
        return '["问题一？"]'

    def check_cancelled() -> None:
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    service = _service(
        repository,
        samples,
        graphiti,
        document_store,
        llm_call,
        check_cancelled=check_cancelled,
        on_termination=recorded.append,
        defer_task_failure=True,
    )
    request = _iteration_request(
        snapshot,
        question_count=2,
        max_rounds_per_goal=2,
        coverage_threshold=1.0,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service.generate(str(task.task_id), request)

    termination = service.last_termination
    assert termination is not None
    assert termination.category == 'manual_stop'
    assert termination.reason == 'manual_stop'
    assert termination.manual_stop is True
    assert termination.question_budget == 2
    assert termination.persisted_sample_count == 0
    assert termination.max_rounds_per_goal == 2
    assert termination.coverage_iteration_enabled is True
    assert recorded == [termination.model_dump(mode='json')]
    assert samples.list(task_id=str(task.task_id)) == []


def test_manual_stop_termination_for_job_payload_recovers_bounded_limits():
    termination = generation_module.manual_stop_termination_for_job_payload(
        {
            'request': {
                'question_count': 4,
                'coverage_iteration': {
                    'max_rounds_per_goal': 3,
                    'max_candidate_attempts': 7,
                    'coverage_threshold': 0.75,
                },
            }
        },
        stage='generating_questions',
        progress=34,
    )
    assert termination.category == 'manual_stop'
    assert termination.question_budget == 4
    assert termination.max_rounds_per_goal == 3
    assert termination.candidate_attempt_limit == 7
    assert termination.coverage_iteration_enabled is True
    assert termination.coverage_threshold == 0.75
    assert termination.stage == 'generating_questions'
    assert termination.progress == 34

    malformed = generation_module.manual_stop_termination_for_job_payload({'request': []})
    assert malformed.question_budget == 0
    assert malformed.candidate_attempt_limit == 0
    assert malformed.coverage_iteration_enabled is False


def test_cancelled_event_keeps_one_termination_record_and_rich_record_wins(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    try:
        job = queue.enqueue(
            'dataset_generation',
            {
                'task_id': 'task-1',
                'request': {
                    'question_count': 3,
                    'coverage_iteration': {
                        'max_rounds_per_goal': 2,
                        'coverage_threshold': 1.0,
                    },
                },
            },
        )
        assert queue.request_cancel(job.job_id).status is JobStatus.CANCELLED
        generic = generation_module.manual_stop_termination_for_job_payload(job.payload).model_dump(
            mode='json'
        )
        first = queue.record_generation_termination(job.job_id, generic)
        assert first.detail == generic
        events_before = queue.list_events(job.job_id)
        assert events_before[-1].event_type == 'cancelled'
        assert len(events_before) == 2

        different_generic = {**generic, 'progress': 15}
        unchanged = queue.record_generation_termination(job.job_id, different_generic)
        assert unchanged.detail == generic
        rich = {**generic, 'progress': 34, 'admitted_question_count': 1}
        replaced = queue.record_generation_termination(job.job_id, rich, replace=True)
        assert replaced.detail == rich
        events_after = queue.list_events(job.job_id)
        assert len(events_after) == len(events_before)
        assert events_after[-1].event_type == 'cancelled'
        assert events_after[-1].detail == rich
    finally:
        queue.close()
