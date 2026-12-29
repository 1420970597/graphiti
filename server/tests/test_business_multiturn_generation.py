from __future__ import annotations

import json
from typing import Any, cast

import pytest
from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    MAX_MULTI_TURN_CONFIG_BYTES,
    MAX_SIMULATED_TOOL_RESPONSE_BYTES,
    MAX_TOOL_CALL_ARGUMENTS_BYTES,
    MULTI_TURN_SAMPLE_SCHEMA_VERSION,
    ConversationMode,
    ConversationTurnRole,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    validate_export_sample_limits,
    validate_sample,
)
from fastapi import HTTPException
from pydantic import ValidationError

from graph_service.business.answer_validation import answer_validation_errors
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    GenerationValidationError,
    SampleReview,
    _valid_generation_request_field_set,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import (
    _stage_source_validation_errors,
    review_sample,
)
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
    validate_export_sample_limits(sample)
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
async def test_clarification_toggle_never_invents_user_turns(stage_state, clarification_enabled):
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
        GenerationRequest.model_validate({**base_payload, 'clarification_enabled': True})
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


def _lookup_tool() -> dict[str, Any]:
    return {
        'name': 'lookup',
        'schema_version': 'lookup.v1',
        'description': '受控模拟查询。',
        'parameters_schema': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'minLength': 1},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 5},
            },
            'required': ['query'],
            'additionalProperties': False,
        },
        'response_schema': {
            'type': 'object',
            'properties': {
                'matches': {'type': 'array', 'items': {'type': 'string'}},
                'count': {'type': 'integer', 'minimum': 0},
            },
            'required': ['matches', 'count'],
            'additionalProperties': False,
        },
        'simulated_response': {'matches': ['实体甲'], 'count': 1},
        'response_source': {
            'kind': 'controlled_simulation',
            'source_ref': 'fixture:lookup-1',
            'note': '受控模拟，不访问外部系统',
        },
    }


def _configured_steps() -> list[dict[str, Any]]:
    return [
        {
            'step_id': 'system-boundary',
            'kind': 'system',
            'purpose': '声明训练数据边界。',
            'system_content': '仅依据给定证据与场景信息回答。',
            'available_context': ['question', 'scenario', 'evidence'],
            'decision_chain_step_ids': ['chain-step-a'],
        },
        {
            'step_id': 'plan',
            'kind': 'assistant',
            'purpose': '整理证据。',
            'available_context': ['question', 'scenario', 'evidence', 'history'],
            'continue_condition': '仍需核对工具结果',
            'stop_condition': '完成最终回答',
            'decision_chain_step_ids': ['chain-step-a'],
        },
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具核对实体。',
            'available_context': ['question', 'scenario', 'evidence', 'history'],
            'tool_name': 'lookup',
            'decision_chain_step_ids': ['chain-step-b'],
        },
        {
            'step_id': 'final',
            'kind': 'assistant',
            'purpose': '给出最终回答。',
            'available_context': ['question', 'scenario', 'evidence', 'history', 'tool_results'],
            'stop_condition': '输出最终 assistant 回答后结束',
            'decision_chain_step_ids': ['chain-step-c'],
        },
    ]


@pytest.mark.asyncio
async def test_configured_multi_turn_system_and_tool_steps_are_traceable(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '规划推理。',
            '计划核对实体甲。',
            '工具调用思考。',
            '{"arguments": {"query": "实体甲", "limit": 2}}',
            '最终推理。',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        multi_turn_assistant_turns=2,
        multi_turn_tools=[_lookup_tool()],
        multi_turn_steps=_configured_steps(),
        decision_chain_id='chain-1',
        decision_chain_version=2,
        scenario_chain_pair_id='pair-1',
    )
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.output_mode is ConversationMode.MULTI_TURN
    assert sample.question == '实体甲与实体乙有什么关系？'
    assert sample.answer == '最终回答。'
    assert sample.think == '最终推理。'
    assert sample.provenance.generator_version == 'multi-turn.v2'
    assert sample.metadata['multi_turn_orchestration_version'] == 'multi-turn.v2'
    assert sample.metadata['multi_turn_step_schema_version'] == 'multi-turn-step.v1'
    assert sample.metadata['decision_chain_id'] == 'chain-1'
    assert sample.metadata['decision_chain_version'] == 2
    assert sample.metadata['scenario_chain_pair_id'] == 'pair-1'
    assert len(sample.metadata['multi_turn_steps']) == 4
    assert sample.metadata['multi_turn_tool_schemas'][0]['name'] == 'lookup'

    conversation = sample.conversation
    assert conversation is not None
    assert conversation.decision_chain_id == 'chain-1'
    assert conversation.decision_chain_version == 2
    assert conversation.scenario_chain_pair_id == 'pair-1'
    assert conversation.scenario_snapshot_id == sample.provenance.scenario_snapshot_id
    assert conversation.graph_scope == sample.metadata['graph_scope']
    assert [step.step_id for step in conversation.steps] == [
        'system-boundary',
        'plan',
        'lookup-step',
        'final',
    ]
    assert [tool.name for tool in conversation.tools] == ['lookup']
    assert conversation.tools[0].schema_version == 'lookup.v1'
    assert [turn.role.value for turn in conversation.turns] == [
        'system',
        'user',
        'assistant',
        'assistant',
        'tool',
        'assistant',
    ]
    assert [turn.turn_index for turn in conversation.turns] == list(range(6))
    assert [turn.step_id for turn in conversation.turns] == [
        'system-boundary',
        None,
        'plan',
        'lookup-step',
        'lookup-step',
        'final',
    ]
    system_turn, initial_user, plan_turn, call_turn, result_turn, final_turn = conversation.turns
    assert system_turn.content == '仅依据给定证据与场景信息回答。'
    assert system_turn.decision_chain_step_ids == ['chain-step-a']
    assert initial_user.question == sample.question
    assert plan_turn.answer == '计划核对实体甲。'
    assert plan_turn.think == '规划推理。'
    assert call_turn.think == '工具调用思考。'
    assert call_turn.answer is None
    assert call_turn.tool_calls[0].tool_name == 'lookup'
    assert call_turn.tool_calls[0].schema_version == 'lookup.v1'
    assert call_turn.tool_calls[0].arguments == {'query': '实体甲', 'limit': 2}
    assert call_turn.tool_calls[0].call_index == 0
    assert call_turn.tool_calls[0].step_id == 'lookup-step'
    assert call_turn.tool_calls[0].decision_chain_step_ids == ['chain-step-b']
    assert result_turn.tool_call_id == 'call-0'
    assert result_turn.call_index == 0
    assert json.loads(result_turn.content) == {'matches': ['实体甲'], 'count': 1}
    assert result_turn.tool_result_source is not None
    assert result_turn.tool_result_source.kind.value == 'controlled_simulation'
    assert result_turn.tool_result_source.source_ref == 'fixture:lookup-1'
    assert result_turn.decision_chain_step_ids == ['chain-step-b']
    assert final_turn.answer == sample.answer
    assert final_turn.decision_chain_step_ids == ['chain-step-c']
    declared_scenario_sources = {
        reference.source_id for reference in sample.evidence if reference.kind == 'scenario_field'
    }
    for turn in conversation.turns:
        assert turn.evidence
        assert all(reference in sample.evidence for reference in turn.evidence)
        assert all(
            reference.source_id in declared_scenario_sources
            for reference in turn.evidence
            if reference.kind == 'scenario_field'
        )
    assert '配置步骤' in prompts[1]
    assert '整理证据' in prompts[1]
    assert '本步骤要求使用提供的证据' in prompts[1]
    assert '工具声明' in prompts[4]
    assert '不会执行任何外部工具' in prompts[4]
    assert graphiti.group_ids == [['books-graph']] * 3
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []

    drifted_conversation = sample.conversation.model_copy(deep=True)
    call_turn = next(turn for turn in drifted_conversation.turns if turn.tool_calls)
    assert call_turn.answer_provenance is not None
    drifted_provenance = call_turn.answer_provenance.model_copy(
        update={'prompt_version': 'tool-call.v1.tampered'}
    )
    call_turn.answer_provenance = drifted_provenance
    drifted_sample = sample.model_copy(update={'conversation': drifted_conversation})
    assert any(
        'invalid tool-call provenance' in error
        for error in _stage_source_validation_errors(drifted_sample)
    )


@pytest.mark.parametrize(
    'bad_output',
    [
        'not-json',
        '{"arguments": {"query": 123}}',
        '{"tool_name": "other", "arguments": {"query": "实体甲"}}',
        '{"arguments": {"query": "实体甲", "unexpected": true}}',
        '{"arguments": {"query": "实体甲"}, "unexpected": true}',
        '{"tool_name": "lookup", "name": "other", "arguments": {"query": "实体甲"}}',
        '{"arguments": {"query": "实体甲"}, "parameters": {"query": "实体乙"}}',
    ],
)
@pytest.mark.asyncio
async def test_configured_tool_call_invalid_model_output_fails_closed(stage_state, bad_output):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '工具调用思考。',
            bad_output,
        ]
    )

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用工具。',
            'tool_name': 'lookup',
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
    ]
    request = GenerationRequest.model_validate(
        _request_payload(
            snapshot,
            multi_turn_assistant_turns=1,
            multi_turn_tools=[_lookup_tool()],
            multi_turn_steps=steps,
        )
    )

    with pytest.raises(ValueError, match='tool-call|tool call'):
        await service.generate(str(task.task_id), request)
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_configured_tool_arguments_skip_model_call_and_record_configured_provenance(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '使用配置的固定工具参数。',
            'tool_name': 'lookup',
            'tool_arguments': {'query': '实体甲'},
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
    ]
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_tools=[_lookup_tool()],
        multi_turn_steps=steps,
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert sample.conversation is not None
    assert [turn.role.value for turn in sample.conversation.turns] == [
        'user',
        'assistant',
        'tool',
        'assistant',
    ]
    call_turn = sample.conversation.turns[1]
    assert call_turn.tool_calls[0].arguments == {'query': '实体甲'}
    assert call_turn.answer_provenance is not None
    assert call_turn.answer_provenance.model_id == 'configured-step'
    assert call_turn.answer_provenance.prompt_version.startswith('tool-call-config.')
    assert len(prompts) == 2
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []


def test_local_simulated_tool_executor_is_deterministic_bound_and_local() -> None:
    from business_core.datasets import MultiTurnTool

    from graph_service.business.generation import LocalSimulatedToolExecutor

    tool = MultiTurnTool.model_validate(_lookup_tool())
    executor = LocalSimulatedToolExecutor(
        [tool],
        graph_scope='books-graph',
        scenario_snapshot_id='scenario-1:1',
    )
    first = executor.execute(
        tool_name='lookup',
        call_index=0,
        arguments={'query': '实体甲'},
        schema_version='lookup.v1',
    )
    second = executor.execute(
        tool_name='lookup',
        call_index=5,
        arguments={'query': '实体甲'},
        schema_version='lookup.v1',
    )
    assert first.content == second.content
    assert first.graph_scope == 'books-graph'
    assert first.scenario_snapshot_id == 'scenario-1:1'
    assert first.response_source.kind.value == 'controlled_simulation'

    with pytest.raises(ValueError, match='undeclared local simulated tool'):
        executor.execute(tool_name='missing', call_index=1, arguments={'query': 'x'})
    with pytest.raises(ValueError, match='schema_version'):
        executor.execute(
            tool_name='lookup',
            call_index=1,
            arguments={'query': 'x'},
            schema_version='lookup.v2',
        )
    with pytest.raises(ValueError, match='arguments are invalid'):
        executor.execute(tool_name='lookup', call_index=1, arguments={'query': 1})
    bad_response_tool = tool.model_copy(update={'simulated_response': {'matches': [1], 'count': 1}})
    bad_executor = LocalSimulatedToolExecutor(
        [bad_response_tool],
        graph_scope='books-graph',
        scenario_snapshot_id='scenario-1:1',
    )
    with pytest.raises(ValueError, match='simulated response is invalid'):
        bad_executor.execute(tool_name='lookup', call_index=0, arguments={'query': '实体甲'})
    with pytest.raises(ValueError, match='graph_scope'):
        LocalSimulatedToolExecutor(
            [tool],
            graph_scope=' ',
            scenario_snapshot_id='scenario-1:1',
        )
    with pytest.raises(ValueError, match='scenario_snapshot_id'):
        LocalSimulatedToolExecutor(
            [tool],
            graph_scope='books-graph',
            scenario_snapshot_id=' ',
        )


@pytest.mark.asyncio
async def test_configured_tool_generation_does_not_make_external_calls(stage_state, monkeypatch):
    import httpx

    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '工具调用思考。',
            '{"arguments": {"query": "实体甲"}}',
            '最终推理。',
            '最终回答。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    def forbidden_http(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('external HTTP client must not be used for simulated tools')

    monkeypatch.setattr(httpx, 'AsyncClient', forbidden_http)
    monkeypatch.setattr(httpx, 'Client', forbidden_http)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'lookup',
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
    ]
    request = GenerationRequest.model_validate(
        _request_payload(
            snapshot,
            multi_turn_assistant_turns=1,
            multi_turn_tools=[_lookup_tool()],
            multi_turn_steps=steps,
        )
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert sample.conversation is not None
    assert [turn.role.value for turn in sample.conversation.turns] == [
        'user',
        'assistant',
        'tool',
        'assistant',
    ]
    assert sample.conversation.turns[2].tool_result_source is not None


def test_configured_multi_turn_request_validation_and_request_identity(stage_state):
    _, _, snapshot, _ = stage_state
    base = _request_payload(snapshot)
    steps = [
        {'step_id': 'plan', 'kind': 'assistant', 'purpose': 'plan'},
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': 'lookup',
            'tool_name': 'lookup',
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': 'final'},
    ]
    valid = GenerationRequest.model_validate(
        {
            **base,
            'multi_turn_assistant_turns': 2,
            'multi_turn_tools': [_lookup_tool()],
            'multi_turn_steps': steps,
        }
    )
    identity = generation_request_identity_payload(valid)
    assert identity['output_mode'] == 'multi_turn'
    assert identity['multi_turn_steps'][0]['step_id'] == 'plan'
    assert identity['multi_turn_tools'][0]['name'] == 'lookup'
    legacy_payload = {
        key: value
        for key, value in GenerationRequest.model_validate(base).model_dump(mode='json').items()
        if key
        not in {
            'output_mode',
            'multi_turn_assistant_turns',
            'clarification_enabled',
            'multi_turn_steps',
            'multi_turn_tools',
        }
    }
    assert _valid_generation_request_field_set(legacy_payload)

    with pytest.raises(ValidationError, match='undeclared tool'):
        GenerationRequest.model_validate(
            {
                **base,
                'multi_turn_steps': [
                    {
                        'step_id': 'tool',
                        'kind': 'tool_call',
                        'purpose': 'x',
                        'tool_name': 'missing',
                    },
                    {'step_id': 'final', 'kind': 'assistant', 'purpose': 'final'},
                ],
            }
        )
    with pytest.raises(ValidationError, match='require configured multi_turn_steps'):
        GenerationRequest.model_validate({**base, 'multi_turn_tools': [_lookup_tool()]})
    with pytest.raises(ValidationError, match='unique'):
        GenerationRequest.model_validate(
            {**base, 'multi_turn_tools': [_lookup_tool(), _lookup_tool()]}
        )
    with pytest.raises(ValidationError, match='paired'):
        GenerationRequest.model_validate({**base, 'decision_chain_id': 'chain-1'})

    external_tool = _lookup_tool()
    external_tool['endpoint'] = 'https://external.example.test/tool'
    with pytest.raises(ValidationError, match='Extra inputs are not permitted'):
        GenerationRequest.model_validate({**base, 'multi_turn_tools': [external_tool]})
    malformed_schema = _lookup_tool()
    malformed_schema['parameters_schema']['unsupportedKeyword'] = True
    with pytest.raises(ValidationError, match='unsupported tool schema keyword'):
        GenerationRequest.model_validate({**base, 'multi_turn_tools': [malformed_schema]})
    malformed_response = _lookup_tool()
    malformed_response['simulated_response'] = {'matches': [1], 'count': 1}
    with pytest.raises(ValidationError, match='type must be string'):
        GenerationRequest.model_validate({**base, 'multi_turn_tools': [malformed_response]})
    external_source = _lookup_tool()
    external_source['response_source'] = {
        'kind': 'external_system',
        'source_ref': 'https://external.example.test/tool',
    }
    with pytest.raises(ValidationError, match='external_system'):
        GenerationRequest.model_validate({**base, 'multi_turn_tools': [external_source]})


@pytest.mark.asyncio
async def test_assistant_after_tool_result_reretrieves_and_carries_system_content(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '最终回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    steps = [
        {
            'step_id': 'system-boundary',
            'kind': 'system',
            'purpose': '声明训练数据边界。',
            'system_content': '仅依据给定证据与场景信息回答。',
        },
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'lookup',
            'tool_arguments': {'query': '实体甲'},
            'available_context': ['question', 'evidence'],
        },
        {
            'step_id': 'final',
            'kind': 'assistant',
            'purpose': '给出最终回答。',
            'available_context': ['question', 'evidence'],
        },
    ]
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_tools=[_lookup_tool()],
        multi_turn_steps=steps,
        decision_chain_id='chain-1',
        decision_chain_version=1,
        scenario_chain_pair_id='pair-1',
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert sample.conversation is not None
    # Goal retrieval, answer retrieval, and assistant re-retrieval after the tool result.
    assert len(graphiti.queries) == 3
    assert graphiti.queries[-1].startswith('实体甲与实体乙有什么关系？\nlookup ')
    assert '{"count":1,"matches":["实体甲"]}' in graphiti.queries[-1]
    assert len(prompts) == 2
    # The final step excludes history context but still receives configured system content.
    assert '系统配置（必须遵守）' in prompts[1]
    assert '仅依据给定证据与场景信息回答。' in prompts[1]
    validate_sample(sample, require_approved=False)
    validate_export_sample_limits(sample)
    assert _stage_source_validation_errors(sample) == []


@pytest.mark.asyncio
async def test_export_validation_rejects_multi_turn_metadata_drift(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '最终回答。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'lookup',
            'tool_arguments': {'query': '实体甲'},
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
    ]
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_tools=[_lookup_tool()],
        multi_turn_steps=steps,
        decision_chain_id='chain-1',
        decision_chain_version=1,
        scenario_chain_pair_id='pair-1',
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    result = await service.generate(str(task.task_id), GenerationRequest.model_validate(payload))
    sample = samples.get(result.sample_ids[0])
    assert sample is not None

    def drifted(**updates: Any) -> Any:
        metadata = {**sample.metadata, **updates}
        return sample.model_copy(update={'metadata': metadata})

    missing_version = drifted()
    missing_version.metadata.pop('multi_turn_step_schema_version')
    assert any(
        'multi_turn_step_schema_version' in error
        for error in _stage_source_validation_errors(missing_version)
    )
    with pytest.raises(DatasetValidationError, match='multi_turn_step_schema_version'):
        validate_sample(missing_version, require_approved=False)

    step_drift = list(sample.metadata['multi_turn_steps'])
    step_drift[0] = {**step_drift[0], 'purpose': 'drifted'}
    assert any(
        'multi_turn_steps metadata must match' in error
        for error in _stage_source_validation_errors(drifted(multi_turn_steps=step_drift))
    )
    with pytest.raises(DatasetValidationError, match='multi_turn_steps metadata'):
        validate_sample(drifted(multi_turn_steps=step_drift), require_approved=False)

    tool_drift = [dict(tool) for tool in sample.metadata['multi_turn_tool_schemas']]
    tool_drift[0] = {
        **tool_drift[0],
        'parameters_schema': {
            **tool_drift[0]['parameters_schema'],
            'description': 'drifted schema',
        },
    }
    assert any(
        'multi_turn_tool_schemas metadata must match' in error
        for error in _stage_source_validation_errors(drifted(multi_turn_tool_schemas=tool_drift))
    )
    with pytest.raises(DatasetValidationError, match='multi_turn_tool_schemas metadata'):
        validate_sample(drifted(multi_turn_tool_schemas=tool_drift), require_approved=False)

    chain_drift = drifted(decision_chain_id='chain-other')
    assert any(
        'decision_chain_id' in error for error in _stage_source_validation_errors(chain_drift)
    )
    with pytest.raises(DatasetValidationError, match='decision_chain_id'):
        validate_sample(chain_drift, require_approved=False)

    provenance_conversation = sample.conversation.model_copy(deep=True)
    call_turn = next(turn for turn in provenance_conversation.turns if turn.tool_calls)
    assert call_turn.answer_provenance is not None
    call_turn.answer_provenance = call_turn.answer_provenance.model_copy(
        update={'model_id': 'other-model'}
    )
    provenance_drift = sample.model_copy(update={'conversation': provenance_conversation})
    assert any(
        'invalid tool-call provenance' in error
        for error in _stage_source_validation_errors(provenance_drift)
    )


def test_single_turn_request_rejects_decision_chain_fields_and_bounds_config(stage_state):
    _, _, snapshot, _ = stage_state
    single_payload = generation_request(snapshot).model_dump(mode='json')
    for update in (
        {'decision_chain_id': 'chain-1', 'decision_chain_version': 1},
        {'decision_chain_id': 'chain-1'},
        {'scenario_chain_pair_id': 'pair-1'},
    ):
        with pytest.raises(ValidationError, match='decision_chain|scenario_chain_pair_id'):
            GenerationRequest.model_validate({**single_payload, **update})

    base = _request_payload(snapshot)
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': 'lookup',
            'tool_name': 'lookup',
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': 'final'},
    ]
    oversized_response = _lookup_tool()
    oversized_response['simulated_response'] = {
        'matches': ['x' * (MAX_SIMULATED_TOOL_RESPONSE_BYTES + 1)],
        'count': 1,
    }
    with pytest.raises(ValidationError, match='simulated_response exceeds'):
        GenerationRequest.model_validate(
            {
                **base,
                'multi_turn_assistant_turns': 1,
                'multi_turn_tools': [oversized_response],
                'multi_turn_steps': steps,
            }
        )
    oversized_arguments = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': 'lookup',
            'tool_name': 'lookup',
            'tool_arguments': {'query': 'x' * (MAX_TOOL_CALL_ARGUMENTS_BYTES + 1)},
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': 'final'},
    ]
    with pytest.raises(ValidationError, match='tool_arguments exceed'):
        GenerationRequest.model_validate(
            {
                **base,
                'multi_turn_assistant_turns': 1,
                'multi_turn_tools': [_lookup_tool()],
                'multi_turn_steps': oversized_arguments,
            }
        )

    tools = []
    for index in range(6):
        tool = _lookup_tool()
        tool['name'] = f'lookup-{index}'
        tool['parameters_schema']['description'] = 'x' * 45_000
        tools.append(tool)
    with pytest.raises(ValidationError, match='configuration size'):
        GenerationRequest.model_validate(
            {
                **base,
                'multi_turn_assistant_turns': 1,
                'multi_turn_tools': tools,
                'multi_turn_steps': steps,
            }
        )
    assert MAX_MULTI_TURN_CONFIG_BYTES == 256 * 1024

    contradictory_step = {
        'step_id': 'final',
        'kind': 'assistant',
        'purpose': 'final',
        'available_context': ['question'],
        'evidence_required': True,
    }
    with pytest.raises(ValidationError, match='available_context'):
        GenerationRequest.model_validate(
            {
                **base,
                'multi_turn_assistant_turns': 1,
                'multi_turn_steps': [contradictory_step],
            }
        )
    optional_evidence = GenerationRequest.model_validate(
        {
            **base,
            'multi_turn_assistant_turns': 1,
            'multi_turn_steps': [{**contradictory_step, 'evidence_required': False}],
        }
    )
    assert optional_evidence.multi_turn_steps[0].evidence_required is False


@pytest.mark.asyncio
async def test_configured_step_evidence_required_blocks_generation_without_evidence(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    calls: list[str] = []

    async def llm_call(prompt: str) -> str:
        calls.append(prompt)
        return '不应调用模型。'

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_steps=[{'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'}],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)
    with pytest.raises(ValueError, match='requires at least one evidence reference'):
        await service._generate_configured_multi_turn_dialogue(
            request=request,
            scope='books-graph',
            question='实体甲与实体乙有什么关系？',
            question_evidence=[],
            answer_evidence=[],
            scenario_context='{}',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            scenario_evidence=[],
            think_template=None,
            think_prompt_version=None,
            answer_prompt_version='answer-v1.digest',
            stage_parameters={},
        )
    assert calls == []


@pytest.mark.asyncio
async def test_configured_step_evidence_required_false_allows_empty_generation_and_persistence(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return '最终回答。'

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_steps=[
            {
                'step_id': 'final',
                'kind': 'assistant',
                'purpose': '给出最终回答。',
                'available_context': ['question'],
                'evidence_required': False,
            }
        ],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)
    dialogue = await service._generate_configured_multi_turn_dialogue(
        request=request,
        scope='books-graph',
        question='实体甲与实体乙有什么关系？',
        question_evidence=[],
        answer_evidence=[],
        scenario_context='{}',
        scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
        scenario_evidence=[],
        think_template=None,
        think_prompt_version=None,
        answer_prompt_version='answer-v1.digest',
        stage_parameters={},
    )
    assert len(prompts) == 1
    assert '本步骤不要求提供证据' in prompts[0]
    assert '图谱证据：' not in prompts[0]
    assert [turn.role.value for turn in dialogue.turns] == ['user', 'assistant']
    assert all(turn.evidence == [] for turn in dialogue.turns)
    conversation = DatasetConversation(
        schema_version=CONVERSATION_SCHEMA_VERSION,
        conversation_id='conversation-empty-evidence',
        mode=ConversationMode.MULTI_TURN,
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
        graph_scope='books-graph',
        include_think=False,
        steps=request.multi_turn_steps,
        turns=dialogue.turns,
    )
    assert all(turn.evidence == [] for turn in conversation.turns)


def _clarification_trigger(
    *, trigger_id: str = 'clarify-scope', **overrides: Any
) -> dict[str, Any]:
    value: dict[str, Any] = {
        'trigger_id': trigger_id,
        'kind': 'missing_requirement',
        'reason': '问题缺少明确的作用范围。',
        'pending_fields': ['scope', 'time_window'],
        'predicate': 'scenario_field_missing_or_blank',
        'field_path': '/initial_situation/scope',
        'response': {
            'kind': 'user_provided',
            'source_ref': 'operator:clarification-1',
            'content': '范围限定在东区，时间范围两小时。',
        },
    }
    value.update(overrides)
    return value


async def _generate_user_clarification_sample(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '请补充作用范围？', '最终回答。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[_clarification_trigger()],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    return sample


@pytest.mark.asyncio
async def test_clarification_stage_validation_recomputes_trigger_match_from_snapshot(
    stage_state,
):
    sample = await _generate_user_clarification_sample(stage_state)
    assert _stage_source_validation_errors(sample) == []
    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    user_turn = tampered.conversation.turns[2]
    assert user_turn.clarification is not None
    tampered.metadata['clarification_triggers'][0]['field_path'] = '/initial_situation/area'
    tampered.metadata['clarification_evaluations'][0]['field_path'] = '/initial_situation/area'
    user_turn.clarification.field_path = '/initial_situation/area'
    errors = _stage_source_validation_errors(tampered)
    assert any('lacks a matched deterministic trigger' in error for error in errors)


@pytest.mark.asyncio
async def test_clarification_stage_validation_rejects_tampered_context_update(stage_state):
    sample = await _generate_user_clarification_sample(stage_state)
    assert _stage_source_validation_errors(sample) == []
    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    user_turn = tampered.conversation.turns[2]
    assert user_turn.clarification is not None
    user_turn.clarification.context_update = '篡改后的上下文更新。'
    errors = _stage_source_validation_errors(tampered)
    assert any(
        'context_update does not match its deterministic trigger and source' in error
        for error in errors
    )


def _unmatched_clarification_trigger() -> dict[str, Any]:
    return _clarification_trigger(
        trigger_id='confirm-area',
        kind='requirement_confirmation',
        reason='确认已配置的区域。',
        pending_fields=['area'],
        predicate='scenario_field_present',
        field_path='/initial_situation/missing-field',
    )


async def _generate_unmatched_clarification_sample(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '最终回答。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[_unmatched_clarification_trigger()],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    return sample


@pytest.mark.asyncio
async def test_clarification_stage_validation_rejects_forged_match_for_unmatched_trigger(
    stage_state,
):
    sample = await _generate_unmatched_clarification_sample(stage_state)
    assert _stage_source_validation_errors(sample) == []
    tampered = sample.model_copy(deep=True)
    tampered.metadata['clarification_evaluations'][0]['matched'] = True
    persisted = DatasetSample.model_validate_json(tampered.model_dump_json())
    errors = _stage_source_validation_errors(persisted)
    assert any(
        "clarification_evaluations metadata for 'confirm-area' does not match deterministic evaluation"
        in error
        for error in errors
    )


@pytest.mark.asyncio
async def test_clarification_stage_validation_requires_turn_pair_for_matched_trigger(
    stage_state,
):
    sample = await _generate_unmatched_clarification_sample(stage_state)
    tampered = sample.model_copy(deep=True)
    tampered.metadata['clarification_triggers'][0]['field_path'] = '/initial_situation/area'
    tampered.metadata['clarification_evaluations'][0]['field_path'] = '/initial_situation/area'
    tampered.metadata['clarification_evaluations'][0]['matched'] = True
    persisted = DatasetSample.model_validate_json(tampered.model_dump_json())
    errors = _stage_source_validation_errors(persisted)
    assert any(
        'clarification turns must match matched deterministic triggers in order' in error
        for error in errors
    )


@pytest.mark.asyncio
async def test_clarification_stage_validation_rejects_turns_for_unmatched_trigger(stage_state):
    sample = await _generate_user_clarification_sample(stage_state)
    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    user_turn = tampered.conversation.turns[2]
    assert user_turn.clarification is not None
    tampered.metadata['clarification_triggers'][0]['field_path'] = '/initial_situation/area'
    tampered.metadata['clarification_evaluations'][0]['field_path'] = '/initial_situation/area'
    tampered.metadata['clarification_evaluations'][0]['matched'] = False
    user_turn.clarification.field_path = '/initial_situation/area'
    persisted = DatasetSample.model_validate_json(tampered.model_dump_json())
    errors = _stage_source_validation_errors(persisted)
    assert any(
        'clarification turns must match matched deterministic triggers in order' in error
        for error in errors
    )


@pytest.mark.asyncio
async def test_clarification_user_provided_turn_records_trigger_source_and_bindings(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '澄清提问推理。',
            '请补充作用范围和时间范围？',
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
        _request_payload(
            snapshot,
            multi_turn_assistant_turns=1,
            clarification_enabled=True,
            clarification_triggers=[_clarification_trigger()],
        )
    )
    identity = generation_request_identity_payload(request)
    assert identity['clarification_enabled'] is True
    assert identity['clarification_triggers'][0]['trigger_id'] == 'clarify-scope'

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert result.question_count == 1
    assert sample is not None
    assert sample.conversation is not None
    assert sample.metadata['clarification_enabled'] is True
    assert sample.metadata['clarification_contract_version'] == 'clarification-contract.v1'
    assert len(sample.metadata['clarification_triggers']) == 1
    evaluation = sample.metadata['clarification_evaluations'][0]
    assert evaluation['trigger_id'] == 'clarify-scope'
    assert evaluation['matched'] is True
    assert evaluation['predicate'] == 'scenario_field_missing_or_blank'
    assert evaluation['field_path'] == '/initial_situation/scope'

    conversation = sample.conversation
    assert conversation.clarification_enabled is True
    assert conversation.scenario_snapshot_id == sample.provenance.scenario_snapshot_id
    assert conversation.graph_scope == 'books-graph'
    assert [turn.role.value for turn in conversation.turns] == [
        'user',
        'assistant',
        'user',
        'assistant',
    ]
    assert [turn.turn_index for turn in conversation.turns] == [0, 1, 2, 3]
    assert [turn.depends_on for turn in conversation.turns] == [
        [],
        [0],
        [0, 1],
        [0, 1, 2],
    ]
    initial_user, request_turn, clarification_user, final_turn = conversation.turns
    assert initial_user.question == sample.question
    assert initial_user.clarification is None
    assert initial_user.user_source is None

    assert request_turn.answer == '请补充作用范围和时间范围？'
    assert request_turn.think == '澄清提问推理。'
    assert request_turn.clarification_trigger_id == 'clarify-scope'
    assert request_turn.answer_provenance is not None
    assert request_turn.answer_provenance.model_id == 'test-model'
    assert request_turn.answer_provenance.prompt_version.startswith('answer-v1.')
    assert request_turn.think_provenance is not None
    assert request_turn.think_provenance.prompt_version.startswith('think-v1.')
    assert 'clarify-scope' in prompts[1]
    assert '待澄清字段' in prompts[1]
    assert '澄清/确认提问' in prompts[1]
    assert 'clarify-scope' in prompts[2]
    assert '请补充作用范围和时间范围？' not in prompts[2]

    assert clarification_user.question == '范围限定在东区，时间范围两小时。'
    assert clarification_user.clarification_trigger_id == 'clarify-scope'
    assert clarification_user.user_source is not None
    assert clarification_user.user_source.kind.value == 'user_provided'
    assert clarification_user.user_source.source_ref == 'operator:clarification-1'
    assert clarification_user.user_source.model_id is None
    assert clarification_user.user_source.prompt_version is None
    assert clarification_user.clarification is not None
    assert clarification_user.clarification.schema_version == 'clarification-contract.v1'
    assert clarification_user.clarification.trigger_id == 'clarify-scope'
    assert clarification_user.clarification.kind.value == 'missing_requirement'
    assert clarification_user.clarification.reason == '问题缺少明确的作用范围。'
    assert clarification_user.clarification.pending_fields == ['scope', 'time_window']
    assert clarification_user.clarification.predicate.value == 'scenario_field_missing_or_blank'
    assert clarification_user.clarification.field_path == '/initial_situation/scope'
    assert 'scope' in clarification_user.clarification.context_update
    assert 'user_provided' in clarification_user.clarification.context_update
    assert final_turn.answer == sample.answer == '最终回答。'
    assert '范围限定在东区，时间范围两小时。' in prompts[3]

    for turn in conversation.turns:
        assert turn.evidence
        assert all(reference in sample.evidence for reference in turn.evidence)
        assert any(reference.kind == 'scenario_field' for reference in turn.evidence)
    assert any(reference.kind == 'graph_edge' for reference in sample.evidence)
    # One goal-evidence retrieval, one answer-evidence retrieval, and one
    # clarification-response re-retrieval, all inside the same graph scope.
    assert graphiti.group_ids == [['books-graph']] * 3
    assert graphiti.queries[-1] == ('实体甲与实体乙有什么关系？\n范围限定在东区，时间范围两小时。')
    assert len(prompts) == 5
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW

    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    tampered.conversation.turns[2].question = '被篡改的实际用户回应。'
    tampered_errors = _stage_source_validation_errors(tampered)
    assert any('does not match user_provided content' in error for error in tampered_errors)
    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    tampered_user_turn = tampered.conversation.turns[2]
    assert tampered_user_turn.user_source is not None
    tampered_user_turn.user_source.source_ref = 'operator:forged'
    source_errors = _stage_source_validation_errors(tampered)
    assert any('source does not match its trigger' in error for error in source_errors)


@pytest.mark.asyncio
async def test_clarification_trigger_not_matched_preserves_no_user_follow_up(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '最终回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[
            _clarification_trigger(
                trigger_id='confirm-area',
                kind='requirement_confirmation',
                reason='确认已配置的区域。',
                pending_fields=['area'],
                predicate='scenario_field_present',
                field_path='/initial_situation/missing-field',
            )
        ],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.conversation is not None
    assert [turn.role.value for turn in sample.conversation.turns] == ['user', 'assistant']
    assert sample.conversation.clarification_enabled is True
    assert sample.metadata['clarification_evaluations'][0]['matched'] is False
    assert 'clarification_triggers' in sample.metadata
    assert len(prompts) == 2
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []


@pytest.mark.asyncio
async def test_clarification_synthetic_simulator_records_model_and_prompt_provenance(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '请确认目标范围？',
            '合成确认：目标范围是东区。',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[
            _clarification_trigger(
                trigger_id='clarify-question',
                kind='ambiguous_requirement',
                reason='问题表述存在歧义。',
                pending_fields=['target_scope'],
                predicate='question_contains_any',
                field_path=None,
                match_terms=['实体甲'],
                response={
                    'kind': 'synthetic_user_simulator',
                    'source_ref': 'simulator:fixture-1',
                    'note': '明确标记的合成用户模拟器',
                    'simulator_prompt': '根据触发条件与先前对话生成简短的合成用户确认。',
                    'simulator_prompt_version': 'clarification-simulator.v1',
                },
            )
        ],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.conversation is not None
    conversation = sample.conversation
    assert [turn.role.value for turn in conversation.turns] == [
        'user',
        'assistant',
        'user',
        'assistant',
    ]
    user_turn = conversation.turns[2]
    assert user_turn.question == '合成确认：目标范围是东区。'
    assert user_turn.user_source is not None
    source = user_turn.user_source
    assert source.kind.value == 'synthetic_user_simulator'
    assert source.source_ref == 'simulator:fixture-1'
    assert source.model_id == 'test-model'
    assert source.prompt_version is not None
    assert source.prompt_version.startswith('clarification-simulator.v1.')
    assert len(source.prompt_version.split('.')[-1]) == 64
    assert source.parameters == {'temperature': 0.2}
    assert user_turn.clarification is not None
    assert user_turn.clarification.kind.value == 'ambiguous_requirement'
    assert user_turn.clarification.matched_terms == ['实体甲']
    assert user_turn.clarification.predicate.value == 'question_contains_any'
    assert 'synthetic_user_simulator' in user_turn.clarification.context_update
    # Question -> clarification request -> synthetic simulator -> final answer.
    assert len(prompts) == 4
    assert '合成用户模拟器' in prompts[2]
    assert '不是实际用户' in prompts[2]
    assert 'clarify-question' in prompts[2]
    assert 'target_scope' in prompts[2]
    assert '请确认目标范围？' in prompts[2]
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []

    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    tampered_user_turn = tampered.conversation.turns[2]
    assert tampered_user_turn.user_source is not None
    tampered_user_turn.user_source.model_id = 'spoofed-model'
    errors = _stage_source_validation_errors(tampered)
    assert any('synthetic simulator provenance is invalid' in error for error in errors)

    tampered_parameters = DatasetSample.model_validate_json(sample.model_dump_json())
    assert tampered_parameters.conversation is not None
    tampered_parameters_user = tampered_parameters.conversation.turns[2]
    assert tampered_parameters_user.user_source is not None
    tampered_parameters_user.user_source.parameters = {'temperature': 0.9}
    parameter_errors = _stage_source_validation_errors(tampered_parameters)
    assert any(
        'synthetic simulator parameters do not match generation provenance' in error
        for error in parameter_errors
    )


@pytest.mark.asyncio
async def test_clarification_scenario_field_source_preserves_evidence_binding(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '请确认当前区域是否正确？',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[
            _clarification_trigger(
                trigger_id='confirm-area',
                kind='requirement_confirmation',
                reason='确认已配置的区域。',
                pending_fields=['area'],
                predicate='scenario_field_present',
                field_path='/initial_situation/area',
                response={
                    'kind': 'scenario_field',
                    'note': '直接取自已冻结场景字段',
                    'scenario_field_path': '/initial_situation/area',
                },
            )
        ],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.conversation is not None
    user_turn = sample.conversation.turns[2]
    assert user_turn.role.value == 'user'
    assert user_turn.question == 'training-area'
    assert user_turn.clarification is not None
    assert user_turn.clarification.kind.value == 'requirement_confirmation'
    assert user_turn.clarification.field_path == '/initial_situation/area'
    assert user_turn.user_source is not None
    source = user_turn.user_source
    assert source.kind.value == 'scenario_field'
    assert source.scenario_field_path == '/initial_situation/area'
    assert source.model_id is None
    assert source.prompt_version is None
    matching_evidence = next(
        reference
        for reference in sample.evidence
        if reference.kind == 'scenario_field' and reference.field_path == '/initial_situation/area'
    )
    assert source.source_ref == matching_evidence.source_id
    assert matching_evidence in user_turn.evidence
    assert 'confirm-area' in prompts[1]
    assert '确认' in prompts[1]
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []

    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    tampered.conversation.turns[2].question = 'other-area'
    tampered_errors = _stage_source_validation_errors(tampered)
    assert any('does not match its scenario field value' in error for error in tampered_errors)
    tampered = sample.model_copy(deep=True)
    assert tampered.conversation is not None
    tampered_user_turn = tampered.conversation.turns[2]
    assert tampered_user_turn.user_source is not None
    tampered_user_turn.user_source.source_ref = 'scenario-field:forged'
    binding_errors = _stage_source_validation_errors(tampered)
    assert any('evidence binding is missing' in error for error in binding_errors)


@pytest.mark.asyncio
async def test_clarification_missing_scenario_field_fails_closed_without_inventing_response(
    stage_state,
):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '请确认缺失字段？'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        clarification_enabled=True,
        clarification_triggers=[
            _clarification_trigger(
                trigger_id='clarify-missing-field',
                response={
                    'kind': 'scenario_field',
                    'scenario_field_path': '/initial_situation/scope',
                },
            )
        ],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    with pytest.raises(ValueError, match='scenario field.*missing'):
        await service.generate(str(task.task_id), request)

    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_clarification_prelude_with_configured_steps_preserves_step_order(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '请补充作用范围？',
            '最终回答。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=1,
        multi_turn_steps=[
            {
                'step_id': 'final',
                'kind': 'assistant',
                'purpose': '给出最终回答。',
                'decision_chain_step_ids': ['chain-step-1'],
            }
        ],
        clarification_enabled=True,
        clarification_triggers=[_clarification_trigger()],
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.conversation is not None
    conversation = sample.conversation
    assert [step.step_id for step in conversation.steps] == ['final']
    assert [turn.role.value for turn in conversation.turns] == [
        'user',
        'assistant',
        'user',
        'assistant',
    ]
    assert [turn.step_id for turn in conversation.turns] == [None, None, None, 'final']
    assert conversation.turns[1].clarification_trigger_id == 'clarify-scope'
    assert conversation.turns[2].user_source is not None
    assert conversation.turns[2].clarification is not None
    assert conversation.turns[3].decision_chain_step_ids == ['chain-step-1']
    assert len(prompts) == 3
    validate_sample(sample, require_approved=False)
    assert _stage_source_validation_errors(sample) == []


def test_clarification_request_validation_rejects_invalid_or_disabled_sources(stage_state):
    _, _, snapshot, _ = stage_state
    base = _request_payload(snapshot, clarification_enabled=True)
    base['clarification_triggers'] = [_clarification_trigger()]

    with pytest.raises(
        ValidationError, match='clarification_triggers require clarification_enabled'
    ):
        GenerationRequest.model_validate({**base, 'clarification_enabled': False})
    with pytest.raises(ValidationError, match='clarification_enabled requires output_mode'):
        GenerationRequest.model_validate(
            {**base, 'output_mode': 'single_turn', 'clarification_enabled': True}
        )
    with pytest.raises(ValidationError, match='trigger_id values must be unique'):
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(),
                    _clarification_trigger(),
                ],
            }
        )
    with pytest.raises(ValidationError, match='requires nonblank content'):
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(
                        response={
                            'kind': 'user_provided',
                            'source_ref': 'operator:missing-content',
                            'content': '   ',
                        }
                    )
                ],
            }
        )
    with pytest.raises(ValidationError, match='simulator_prompt'):
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(
                        response={
                            'kind': 'synthetic_user_simulator',
                            'source_ref': 'simulator:missing-prompt',
                        }
                    )
                ],
            }
        )
    with pytest.raises(ValidationError, match='scenario_field_path'):
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(
                        response={
                            'kind': 'scenario_field',
                        }
                    )
                ],
            }
        )
    with pytest.raises(ValidationError, match='must not configure source_ref'):
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(
                        response={
                            'kind': 'scenario_field',
                            'source_ref': 'scenario-field:redundant',
                            'scenario_field_path': '/initial_situation/area',
                        }
                    )
                ],
            }
        )
    scenario_identity = generation_request_identity_payload(
        GenerationRequest.model_validate(
            {
                **base,
                'clarification_triggers': [
                    _clarification_trigger(
                        response={
                            'kind': 'scenario_field',
                            'scenario_field_path': '/initial_situation/area',
                        }
                    )
                ],
            }
        )
    )
    assert scenario_identity['clarification_triggers'][0]['response']['source_ref'] is None
    assert (
        scenario_identity['clarification_triggers'][0]['response']['scenario_field_path']
        == '/initial_situation/area'
    )

    # Default request identity stays unchanged when clarification configuration is off.
    legacy = GenerationRequest.model_validate(generation_request(snapshot).model_dump(mode='json'))
    legacy_identity = generation_request_identity_payload(legacy)
    assert 'clarification_enabled' not in legacy_identity
    assert 'clarification_triggers' not in legacy_identity
    triggers_identity = generation_request_identity_payload(GenerationRequest.model_validate(base))
    assert triggers_identity['clarification_triggers'][0]['trigger_id'] == 'clarify-scope'


@pytest.mark.asyncio
async def test_multi_turn_intermediate_turn_validates_with_bounded_retries(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '缺少标题。',
            '步骤：先核对图谱证据。',
            '结论：中间回应缺少引用。',
            '结论：中间回应 [graph_edge:edge-1]。',
            '步骤：整理论证并引用图谱证据。',
            '结论：最终回答 [graph_edge:edge-1]。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        multi_turn_assistant_turns=2,
        think_template_version='think-steps-v1',
        think_template='[[required_sections: 步骤]]\n逐步分析。',
        answer_template_version='answer-citations-v1',
        answer_template='[[required_sections: 结论]]\n必须引用证据。',
    )
    request = GenerationRequest.model_validate(payload)
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert len(prompts) == 7
    assert '上次think输出未通过校验' in prompts[2]
    assert '上次answer输出未通过校验' in prompts[4]
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'passed', validation['issues']
    assert validation['attempts'] == 1
    assert len(validation['turns']) == 2
    first_turn, final_turn = validation['turns']
    assert first_turn['turn_id'] == 'turn-1'
    assert first_turn['think']['status'] == 'passed'
    assert first_turn['think']['attempts'] == 2
    assert first_turn['answer']['status'] == 'passed'
    assert first_turn['answer']['attempts'] == 2
    assert first_turn['answer']['think']['attempts'] == 2
    assert final_turn['turn_id'] == 'turn-2'
    assert final_turn['think']['attempts'] == 1
    assert final_turn['answer']['attempts'] == 1
    assert _stage_source_validation_errors(sample) == []


@pytest.mark.asyncio
async def test_invalid_intermediate_turn_blocks_review_export_with_valid_final_turn(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '中间推理。',
            '结论：中间回应缺少引用。',
            '结论：中间回应仍缺少引用。',
            '最终推理。',
            '结论：最终回答 [graph_edge:edge-1]。',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        multi_turn_assistant_turns=2,
        answer_template_version='answer-citations-v1',
        answer_template='[[required_sections: 结论]]\n必须引用证据。',
    )
    request = GenerationRequest.model_validate(payload)
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'passed'
    assert validation['attempts'] == 1
    assert validation['turns'][0]['answer']['status'] == 'needs_review'
    assert validation['turns'][0]['answer']['attempts'] == 2
    assert validation['turns'][1]['answer']['status'] == 'passed'

    errors = _stage_source_validation_errors(sample)
    assert any('assistant turn turn-1 answer' in error for error in errors), errors
    assert any('no supporting evidence citation' in error for error in errors), errors
    assert answer_validation_errors(sample)

    principal = BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    with pytest.raises(HTTPException) as rejected:
        await review_sample(
            sample.sample_id,
            SampleReview(status=DatasetStatus.APPROVED),
            samples,
            repository,
            cast(Any, document_store),
            principal,
            cast(Any, graphiti),
        )
    assert rejected.value.status_code == 422
    assert 'assistant turn turn-1 answer' in str(rejected.value.detail)


@pytest.mark.asyncio
async def test_multi_turn_missing_intermediate_turn_think_is_rejected(stage_state):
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

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = GenerationRequest.model_validate(
        _request_payload(snapshot, multi_turn_assistant_turns=2)
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert sample.conversation is not None
    assert _stage_source_validation_errors(sample) == []

    conversation = sample.conversation.model_copy(deep=True)
    intermediate = next(
        turn
        for turn in conversation.turns
        if turn.role is ConversationTurnRole.ASSISTANT and turn.answer == '中间回应。'
    )
    intermediate.think = None
    intermediate.think_provenance = None
    tampered = sample.model_copy(update={'conversation': conversation})
    errors = answer_validation_errors(tampered)
    assert any('assistant turn turn-1 think is required' in error for error in errors), errors
    assert any(
        'assistant turn turn-1 think is required' in error
        for error in _stage_source_validation_errors(tampered)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('tamper', ['missing_turns', 'extra_record'])
async def test_multi_turn_validation_requires_exact_assistant_turn_records(stage_state, tamper):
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

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    request = GenerationRequest.model_validate(
        _request_payload(snapshot, multi_turn_assistant_turns=2)
    )
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    validation = sample.metadata['answer_validation']
    assert _stage_source_validation_errors(sample) == []
    if tamper == 'missing_turns':
        mutated_validation = {key: value for key, value in validation.items() if key != 'turns'}
        expected = 'required for multi-turn conversations'
    else:
        mutated_validation = {
            **validation,
            'turns': [
                *validation['turns'],
                {
                    **validation['turns'][0],
                    'turn_index': 0,
                    'turn_id': 'turn-0',
                },
            ],
        }
        expected = 'do not map exactly to assistant turns'
    tampered = sample.model_copy(
        update={
            'metadata': {
                **sample.metadata,
                'answer_validation': mutated_validation,
            }
        }
    )
    errors = answer_validation_errors(tampered)
    assert any(expected in error for error in errors), errors
    assert any(expected in error for error in _stage_source_validation_errors(tampered))


@pytest.mark.asyncio
async def test_configured_multi_turn_intermediate_answer_retries_citations(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["实体甲与实体乙有什么关系？"]',
            '结论：中间缺少引用。',
            '结论：中间回应 [graph_edge:edge-1]。',
            '结论：最终回答 [graph_edge:edge-1]。',
        ]
    )
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        include_think=False,
        multi_turn_assistant_turns=2,
        multi_turn_steps=[
            {'step_id': 'middle', 'kind': 'assistant', 'purpose': '给出中间回应。'},
            {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
        ],
        answer_template_version='answer-citations-v1',
        answer_template='[[required_sections: 结论]]\n必须引用证据。',
    )
    payload.pop('think_template', None)
    payload.pop('think_template_version', None)
    request = GenerationRequest.model_validate(payload)
    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])
    assert sample is not None
    assert len(prompts) == 4
    assert '上次answer输出未通过校验' in prompts[2]
    validation = sample.metadata['answer_validation']
    assert validation['status'] == 'passed', validation['issues']
    assert len(validation['turns']) == 2
    assert validation['turns'][0]['turn_id'] == 'turn-1'
    assert validation['turns'][0]['think'] is None
    assert validation['turns'][0]['answer']['attempts'] == 2
    assert validation['turns'][1]['answer']['attempts'] == 1
    assert _stage_source_validation_errors(sample) == []


@pytest.mark.asyncio
async def test_multi_turn_invalid_think_fails_closed_after_bounded_retries(stage_state):
    repository, samples, snapshot, task = stage_state
    graphiti = RecordingGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '缺少标题。', '仍然缺少标题。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    service = _service(repository, samples, graphiti, document_store, llm_call)
    payload = _request_payload(
        snapshot,
        multi_turn_assistant_turns=1,
        think_template_version='think-steps-v1',
        think_template='[[required_sections: 步骤]]\n逐步分析。',
    )
    request = GenerationRequest.model_validate(payload)
    with pytest.raises(
        GenerationValidationError, match='think-generation output failed validation'
    ):
        await service.generate(str(task.task_id), request)
    assert len(prompts) == 3
    assert '上次think输出未通过校验' in prompts[2]
    assert samples.list(task_id=str(task.task_id)) == []
