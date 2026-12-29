from __future__ import annotations

import json
from typing import Any, cast

import pytest
from pydantic import ValidationError

from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    MULTI_TURN_SAMPLE_SCHEMA_VERSION,
    ConversationMode,
    DatasetSample,
    validate_sample,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    _valid_generation_request_field_set,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import _stage_source_validation_errors
from graph_service.business.models import TaskStatus
from graph_service.business.repository import BusinessRepository
from tests.test_business_generation_api import (
    FakeDocumentStore,
    FakeGraphiti,
    create_snapshot_and_task,
    generation_request,
    save_relation_review_for_test,
)


class RecordingGraphiti(FakeGraphiti):
    def __init__(self, *, with_evidence: bool = True) -> None:
        super().__init__(with_evidence=with_evidence)
        self.queries: list[str] = []

    async def search(self, *, group_ids, query, scope, limit):
        self.queries.append(query)
        return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)


@pytest.fixture
def stage_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    yield repository, samples, snapshot, task
    repository.close()


def _service(
    repository: BusinessRepository,
    samples: DatasetSampleRepository,
    graphiti: FakeGraphiti,
    document_store: FakeDocumentStore,
    llm_call: Any,
) -> GenerationService:
    return GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )


def _request_payload(snapshot, **overrides: Any) -> dict[str, Any]:
    payload = generation_request(snapshot).model_dump(mode='json')
    payload.update({'output_mode': 'multi_turn', **overrides})
    return payload


def _prior_messages(prompt: str) -> list[dict[str, Any]]:
    marker = '先前对话（按顺序）：\n'
    start = prompt.index(marker) + len(marker)
    end = prompt.index('\n多轮任务：', start)
    return json.loads(prompt[start:end])


@pytest.mark.asyncio
async def test_multi_turn_generates_ordered_assistant_turns_with_context_and_same_scope(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '中间推理。',
            '中间回应。',
            '最终推理。',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = GenerationRequest.model_validate(
        _request_payload(snapshot, multi_turn_assistant_turns=2)
    )

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert result.question_count == 1
    assert result.coverage[0].status == 'covered'
    assert sample is not None
    assert sample.output_mode is ConversationMode.MULTI_TURN
    assert sample.question == '实体甲与实体乙有什么关系？'
    assert sample.think == '最终推理。'
    assert sample.answer == '最终回答。'
    assert sample.provenance.schema_version == MULTI_TURN_SAMPLE_SCHEMA_VERSION
    assert sample.provenance.generator_version == 'multi-turn.v1'
    assert sample.provenance.scenario_snapshot_id == (
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    )
    assert sample.metadata['output_mode'] == 'multi_turn'
    assert sample.metadata['clarification_enabled'] is False
    assert sample.metadata['conversation_schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert sample.metadata['multi_turn_assistant_turns'] == 2
    assert sample.metadata['multi_turn_orchestration_version'] == 'multi-turn.v1'

    conversation = sample.conversation
    assert conversation is not None
    assert conversation.schema_version == CONVERSATION_SCHEMA_VERSION
    assert conversation.mode is ConversationMode.MULTI_TURN
    assert conversation.scenario_id == str(snapshot.scenario_id)
    assert conversation.scenario_version == str(snapshot.snapshot_version)
    assert conversation.scenario_snapshot_id == sample.provenance.scenario_snapshot_id
    assert conversation.graph_scope == 'books-graph'
    assert conversation.include_think is True
    assert conversation.clarification_enabled is False
    assert [turn.role.value for turn in conversation.turns] == [
        'user',
        'assistant',
        'assistant',
    ]
    assert [turn.turn_index for turn in conversation.turns] == [0, 1, 2]
    assert [turn.turn_id for turn in conversation.turns] == ['turn-0', 'turn-1', 'turn-2']
    assert [turn.depends_on for turn in conversation.turns] == [[], [0], [0, 1]]
    assert conversation.turns[0].question == sample.question
    assert conversation.turns[0].evidence
    assert conversation.turns[1].answer == '中间回应。'
    assert conversation.turns[1].think == '中间推理。'
    assert conversation.turns[2].answer == '最终回答。'
    assert conversation.turns[2].think == '最终推理。'
    for turn in conversation.turns:
        assert turn.evidence
        assert all(reference in sample.evidence for reference in turn.evidence)
        assert any(reference.kind == 'scenario_field' for reference in turn.evidence)
    for turn in conversation.turns[1:]:
        assert turn.answer_provenance is not None
        assert turn.answer_provenance.model_id == 'test-model'
        assert turn.answer_provenance.prompt_version.startswith('answer-v1.')
        assert turn.answer_provenance.parameters == {'temperature': 0.2}
        assert turn.think_provenance is not None
        assert turn.think_provenance.prompt_version.startswith('think-v1.')

    # One goal-evidence retrieval, one initial answer retrieval, and one
    # context-bearing re-retrieval for the second assistant turn, all in scope.
    assert graphiti.group_ids == [['books-graph']] * 3
    assert len(graphiti.queries) == 3
    assert graphiti.queries[-1] == '实体甲与实体乙有什么关系？\n中间回应。'

    assert len(prompts) == 5
    assert '生成训练样本问题' in prompts[0]
    first_turn_messages = _prior_messages(prompts[1])
    assert first_turn_messages == [
        {
            'turn_index': 0,
            'role': 'user',
            'question': '实体甲与实体乙有什么关系？',
        }
    ]
    assert '思维过程字段：\n中间推理。' in prompts[2]
    second_turn_messages = _prior_messages(prompts[3])
    assert second_turn_messages == [
        {
            'turn_index': 0,
            'role': 'user',
            'question': '实体甲与实体乙有什么关系？',
        },
        {
            'turn_index': 1,
            'role': 'assistant',
            'think': '中间推理。',
            'answer': '中间回应。',
        },
    ]
    assert '中间回应。' in prompts[4]
    assert '最终 assistant 回答' in prompts[4]

    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW


@pytest.mark.asyncio
async def test_multi_turn_without_think_omits_turn_think_and_stage_provenance(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '中间回应。', '最终回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(snapshot, include_think=False)
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.think is None
    assert sample.answer == '最终回答。'
    assert sample.conversation is not None
    assert sample.conversation.include_think is False
    assert all(turn.think is None for turn in sample.conversation.turns)
    assert all(turn.think_provenance is None for turn in sample.conversation.turns)
    assert set(sample.provenance.generation_stages) == {'question', 'answer'}
    assert 'think' not in sample.metadata['stage_sources']
    assert 'think_template_version' not in sample.metadata
    assert 'think_template_snapshot' not in sample.metadata
    assert len(prompts) == 3
    assert all('思维过程字段' not in prompt for prompt in prompts)
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('clarification_enabled', [False, True])
async def test_clarification_toggle_never_invents_user_turns(
    stage_state, clarification_enabled
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '中间回应。', '最终回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        clarification_enabled=clarification_enabled,
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.conversation is not None
    assert sample.conversation.clarification_enabled is clarification_enabled
    assert sample.metadata['clarification_enabled'] is clarification_enabled
    roles = [turn.role.value for turn in sample.conversation.turns]
    assert roles == ['user', 'assistant', 'assistant']
    assert roles.count('user') == 1
    assert len(prompts) == 3
    validate_sample(sample, require_approved=False)


@pytest.mark.parametrize(
    ('outputs', 'message'),
    [
        (['["问题？"]', '   '], 'multi-turn think-generation model returned empty content'),
        (
            ['["问题？"]', '中间推理。', '   '],
            'multi-turn answer-generation model returned empty content',
        ),
        (
            ['["问题？"]', '中间推理。', '中间回应。', '   '],
            'multi-turn think-generation model returned empty content',
        ),
        (
            ['["问题？"]', '中间推理。', '中间回应。', '最终推理。', '   '],
            'multi-turn answer-generation model returned empty content',
        ),
    ],
)
@pytest.mark.asyncio
async def test_multi_turn_empty_or_malformed_intermediate_output_fails_closed(
    stage_state, outputs, message
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    iterator = iter(outputs)

    async def llm_call(prompt: str) -> str:
        return next(iterator)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = GenerationRequest.model_validate(_request_payload(snapshot))

    with pytest.raises(ValueError, match=message):
        await service.generate(str(task.task_id), request)

    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_multi_turn_persistence_guard_failure_rolls_back_and_persists_nothing(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["问题？"]', '中间回应。', '最终回答。'])

    async def llm_call(prompt: str) -> str:
        response = next(outputs)
        if '最终 assistant 回答' in prompt:
            document_store.get = lambda document_id: None
        return response

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(snapshot, include_think=False)
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    with pytest.raises(ValueError, match='sample source document is no longer valid'):
        await service.generate(str(task.task_id), request)

    assert samples.list(task_id=str(task.task_id)) == []
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert repository._connection.in_transaction is False


def test_multi_turn_request_options_validate_and_bind_request_identity(stage_state):
    _, _, snapshot, _ = stage_state
    base = generation_request(snapshot)
    base_payload = base.model_dump(mode='json')

    with pytest.raises(ValidationError, match='clarification_enabled'):
        GenerationRequest.model_validate(
            {**base_payload, 'clarification_enabled': True}
        )
    with pytest.raises(ValidationError, match='multi_turn_assistant_turns'):
        GenerationRequest.model_validate(
            {
                **base_payload,
                'output_mode': 'single_turn',
                'multi_turn_assistant_turns': 3,
            }
        )
    for invalid_turns in (0, 9):
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate(
                {
                    **base_payload,
                    'output_mode': 'multi_turn',
                    'multi_turn_assistant_turns': invalid_turns,
                }
            )

    default_identity = generation_request_identity_payload(base)
    assert 'output_mode' not in default_identity
    assert 'multi_turn_assistant_turns' not in default_identity
    assert 'clarification_enabled' not in default_identity
    legacy_payload = {
        key: value
        for key, value in base_payload.items()
        if key
        not in {
            'output_mode',
            'multi_turn_assistant_turns',
            'clarification_enabled',
            'coverage_iteration',
        }
    }
    assert _valid_generation_request_field_set(legacy_payload)
    assert not _valid_generation_request_field_set({**legacy_payload, 'unexpected': True})
    restored_legacy = GenerationRequest.model_validate(legacy_payload)
    assert restored_legacy.output_mode == 'single_turn'
    assert restored_legacy.multi_turn_assistant_turns == 2
    assert restored_legacy.clarification_enabled is False

    multi_turn = GenerationRequest.model_validate(
        {
            **base_payload,
            'output_mode': 'multi_turn',
            'multi_turn_assistant_turns': 3,
            'clarification_enabled': True,
        }
    )
    identity = generation_request_identity_payload(multi_turn)
    assert identity['output_mode'] == 'multi_turn'
    assert identity['multi_turn_assistant_turns'] == 3
    assert identity['clarification_enabled'] is True
