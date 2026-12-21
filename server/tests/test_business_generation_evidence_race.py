from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from test_business_corrected_evidence import (
    CORRECTED_SOURCE,
    CORRECTION_DOCUMENT_IDS_KEY,
    DEPENDENCY_CORPUS_ID,
    DEPENDENCY_DOCUMENT_ID,
    EDGE_UUID,
    GRAPH_SCOPE,
    _document_store_with_dependency,
    _raw_evidence_sha256,
    _save_review,
    _save_source_correction,
)
from test_business_generation_api import (
    FakeGraphiti,
    create_snapshot_and_task,
    generation_request,
)

from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
)
from graph_service.business.graph_corrections import save_correction
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.models import TaskStatus
from graph_service.business.repository import BusinessRepository

SECOND_CORRECTED_SOURCE = 'entity-delta'
UNRELATED_EDGE_UUID = 'edge-other'
UNRELATED_EDGE_TARGET = 'entity-unrelated'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


@pytest.fixture
def business_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    sample_repository = DatasetSampleRepository(repository)
    queue = SQLiteJobQueue(repository.database_path)
    queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id)},
        max_attempts=1,
    )
    claimed = queue.claim_next('evidence-race-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    state = SimpleNamespace(
        repository=repository,
        samples=sample_repository,
        snapshot=snapshot,
        task=task,
        queue=queue,
        job=claimed,
    )
    try:
        yield state
    finally:
        queue.close()
        repository.close()


def _generation_request(state: SimpleNamespace) -> GenerationRequest:
    return generation_request(state.snapshot).model_copy(update={'include_think': False})


def _service(
    state: SimpleNamespace,
    *,
    graphiti: Any | None = None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: Callable[[str], Awaitable[str]],
) -> GenerationService:
    return GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=graphiti or FakeGraphiti(),
        document_store=document_store,
        allowed_corpus_ids={'books'} if allowed_corpus_ids is None else allowed_corpus_ids,
        llm_call=llm_call,
        model_id='test-model',
        job_id=str(state.job.job_id),
        job_lease_token=state.job.lease_token,
    )


def _restore_source(repository: BusinessRepository, *, expected_revision: int) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=expected_revision,
        raw_evidence_sha256=_raw_evidence_sha256(),
        source_node_uuid='entity-alpha',
        target_node_uuid='entity-beta',
        action='restore',
        endpoint='source',
        target_uuid=None,
        actor='test-reviewer',
        reason='Restore original relation source endpoint.',
    )


def _save_merge(
    repository: BusinessRepository,
    *,
    expected_revision: int,
    target_uuid: str = CORRECTED_SOURCE,
    merge_document_ids: tuple[str, ...] = (),
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=expected_revision,
        raw_evidence_sha256=_raw_evidence_sha256(),
        source_node_uuid='entity-alpha',
        target_node_uuid='entity-beta',
        action='merge',
        endpoint='source',
        target_uuid=target_uuid,
        actor='test-reviewer',
        reason='Merge the relation source endpoint.',
        merge_document_ids=merge_document_ids,
    )


def _assert_not_persisted(state: SimpleNamespace) -> None:
    assert state.samples.list(task_id=str(state.task.task_id)) == []
    running = state.queue.get(state.job.job_id)
    assert running.result is None
    assert state.repository._connection.in_transaction is False
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.FAILED


@pytest.mark.asyncio
async def test_generation_rolls_back_when_correction_restored_while_model_returns(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _restore_source(state.repository, expected_revision=1)
        _save_review(state.repository, source_node_uuid='entity-alpha')
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_review_withdrawn_while_model_returns(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _save_review(
            state.repository,
            source_node_uuid=CORRECTED_SOURCE,
            status='unsupported',
        )
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_correction_changed_before_transaction(
    business_state, monkeypatch
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
    original_create_many = state.samples.create_many
    observed_transaction: list[bool] = []

    def create_many_with_changed_revision(samples, **kwargs):
        _save_merge(
            state.repository,
            expected_revision=1,
            target_uuid=SECOND_CORRECTED_SOURCE,
            merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
        )
        _save_review(state.repository, source_node_uuid=SECOND_CORRECTED_SOURCE)
        before_persist = kwargs.get('before_persist')

        def wrapped_before_persist() -> None:
            assert before_persist is not None
            observed_transaction.append(state.repository._connection.in_transaction)
            before_persist()

        return original_create_many(
            samples,
            **{**kwargs, 'before_persist': wrapped_before_persist},
        )

    monkeypatch.setattr(state.samples, 'create_many', create_many_with_changed_revision)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    assert observed_transaction == [True]
    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_review_withdrawn_before_transaction(
    business_state, monkeypatch
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
    original_create_many = state.samples.create_many

    def create_many_with_withdrawn_review(samples, **kwargs):
        _save_review(
            state.repository,
            source_node_uuid=CORRECTED_SOURCE,
            status='unsupported',
        )
        return original_create_many(samples, **kwargs)

    monkeypatch.setattr(state.samples, 'create_many', create_many_with_withdrawn_review)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_succeeds_with_current_correction_and_pinned_dependencies(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    result = await service.generate(str(state.task.task_id), _generation_request(state))
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.metadata[CORRECTION_DOCUMENT_IDS_KEY] == [DEPENDENCY_DOCUMENT_ID]
    relation = next(ref for ref in sample.evidence if ref.kind == 'graph_edge')
    assert relation.source_node_uuid == CORRECTED_SOURCE
    assert state.queue.get(state.job.job_id).result == result.model_dump(mode='json')
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.REVIEW
    assert state.repository._connection.in_transaction is False


@pytest.mark.asyncio
async def test_generation_allows_unrelated_edge_correction_and_review_changes(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_review(state.repository, source_node_uuid='entity-alpha')

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        save_correction(
            state.repository,
            graph_scope=GRAPH_SCOPE,
            edge_uuid=UNRELATED_EDGE_UUID,
            expected_revision=0,
            raw_evidence_sha256='a' * 64,
            source_node_uuid='entity-alpha',
            target_node_uuid='entity-beta',
            action='merge',
            endpoint='source',
            target_uuid=UNRELATED_EDGE_TARGET,
            actor='test-reviewer',
            reason='Update an unrelated relation.',
        )
        state.repository.save_graph_relation_review(
            graph_scope=GRAPH_SCOPE,
            edge_uuid=UNRELATED_EDGE_UUID,
            status='unsupported',
            reviewer='test-reviewer',
            note='Unrelated relation review.',
            evidence_sha256='b' * 64,
        )
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    result = await service.generate(str(state.task.task_id), _generation_request(state))
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert CORRECTION_DOCUMENT_IDS_KEY not in sample.metadata
    assert state.queue.get(state.job.job_id).result == result.model_dump(mode='json')
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.REVIEW


@pytest.mark.asyncio
async def test_generation_rejects_same_endpoint_dependency_revision_mix_after_model_returns(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _restore_source(state.repository, expected_revision=1)
        _save_merge(
            state.repository,
            expected_revision=2,
            target_uuid=CORRECTED_SOURCE,
            merge_document_ids=('book-1',),
        )
        _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rejects_relation_state_mix_between_question_and_answer_retrieval(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            _restore_source(state.repository, expected_revision=1)
            _save_merge(
                state.repository,
                expected_revision=2,
                target_uuid=CORRECTED_SOURCE,
                merge_document_ids=('book-1',),
            )
            _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)
