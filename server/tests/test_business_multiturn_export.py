"""End-to-end preflight/export regressions for multi-turn dataset exports."""

from __future__ import annotations

import json
from typing import Any

import pytest
from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    ClarificationTriggerKind,
    ClarificationTriggerPredicate,
    UserTurnSourceKind,
    clarification_context_update_for,
)
from business_core.datasets import (
    ALPACA_MULTI_TURN_SCHEMA_VERSION,
    CONVERSATION_SCHEMA_VERSION,
    MULTI_TURN_STEP_SCHEMA_VERSION,
    SHAREGPT_MULTI_TURN_SCHEMA_VERSION,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
    read_alpaca_jsonl,
    read_sharegpt_jsonl,
)
from fastapi import HTTPException
from test_business_export_integrity import (
    export_state,
    formal_export,
    preview,
)
from test_business_generation_api import approved_sample, save_supported_reviews_for_sample

from graph_service.business.generation import ExportRequest

__all__ = ['export_state']


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _tool_definition() -> dict[str, Any]:
    return {
        'name': 'lookup',
        'schema_version': 'lookup.v1',
        'description': 'Lookup fixture data.',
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
    }


def _stage(kind: str) -> GenerationStageProvenance:
    return GenerationStageProvenance(
        model_id='test-model',
        prompt_version=f'{kind}-v1.digest',
        parameters={'temperature': 0.2},
    )


def _conversation(snapshot: Any, evidence: list[Any], *, kind: str) -> dict[str, Any]:
    snapshot_id = f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    turns: list[dict[str, Any]] = [
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'user',
            'question': '多轮初始问题？',
            'evidence': evidence,
            'depends_on': [],
        }
    ]
    tools: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    clarification_enabled = False
    decision_chain_id: str | None = None
    decision_chain_version: int | None = None
    scenario_chain_pair_id: str | None = None
    if kind == 'base':
        turns.extend(
            [
                {
                    'turn_index': 1,
                    'turn_id': 'turn-1',
                    'role': 'assistant',
                    'think': '中间推理。',
                    'answer': '中间回应。',
                    'evidence': evidence,
                    'depends_on': [0],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                },
                {
                    'turn_index': 2,
                    'turn_id': 'turn-2',
                    'role': 'assistant',
                    'think': '最终推理。',
                    'answer': '多轮最终回答。',
                    'evidence': evidence,
                    'depends_on': [0, 1],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                },
            ]
        )
    elif kind == 'tool':
        tools = [_tool_definition()]
        steps = [
            {
                'step_id': 'lookup-step',
                'kind': 'tool_call',
                'purpose': '调用受控模拟工具。',
                'tool_name': 'lookup',
                'decision_chain_step_ids': ['chain-step-1'],
            },
            {
                'step_id': 'final',
                'kind': 'assistant',
                'purpose': '给出最终回答。',
                'decision_chain_step_ids': ['chain-step-2'],
            },
        ]
        decision_chain_id = 'chain-1'
        decision_chain_version = 1
        scenario_chain_pair_id = 'pair-1'
        turns.extend(
            [
                {
                    'turn_index': 1,
                    'turn_id': 'turn-1',
                    'role': 'assistant',
                    'think': '调用受控模拟工具。',
                    'answer': None,
                    'evidence': evidence,
                    'depends_on': [0],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                    'step_id': 'lookup-step',
                    'decision_chain_step_ids': ['chain-step-1'],
                    'tool_calls': [
                        {
                            'tool_call_id': 'call-0',
                            'tool_name': 'lookup',
                            'schema_version': 'lookup.v1',
                            'arguments': {'query': '实体甲', 'limit': 2},
                            'call_index': 0,
                            'step_id': 'lookup-step',
                            'decision_chain_step_ids': ['chain-step-1'],
                        }
                    ],
                },
                {
                    'turn_index': 2,
                    'turn_id': 'turn-2',
                    'role': 'tool',
                    'content': '{"count": 1, "matches": ["实体甲命中"]}',
                    'evidence': evidence,
                    'depends_on': [0, 1],
                    'tool_call_id': 'call-0',
                    'tool_name': 'lookup',
                    'schema_version': 'lookup.v1',
                    'call_index': 0,
                    'step_id': 'lookup-step',
                    'decision_chain_step_ids': ['chain-step-1'],
                    'tool_result_source': {
                        'kind': 'controlled_simulation',
                        'source_ref': 'fixture:lookup-1',
                        'note': '受控离线模拟',
                    },
                },
                {
                    'turn_index': 3,
                    'turn_id': 'turn-3',
                    'role': 'assistant',
                    'think': '最终推理。',
                    'answer': '多轮最终回答。',
                    'evidence': evidence,
                    'depends_on': [0, 1, 2],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                    'step_id': 'final',
                    'decision_chain_step_ids': ['chain-step-2'],
                },
            ]
        )
    else:
        clarification_enabled = True
        context_update = clarification_context_update_for(
            trigger_id='clarify-scope',
            kind=ClarificationTriggerKind.MISSING_REQUIREMENT,
            pending_fields=['scope', 'time_window'],
            source_kind=UserTurnSourceKind.USER_PROVIDED,
        )
        turns.extend(
            [
                {
                    'turn_index': 1,
                    'turn_id': 'turn-1',
                    'role': 'assistant',
                    'think': '需要确认范围。',
                    'answer': '请补充作用范围和时间范围？',
                    'evidence': evidence,
                    'depends_on': [0],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                    'clarification_trigger_id': 'clarify-scope',
                },
                {
                    'turn_index': 2,
                    'turn_id': 'turn-2',
                    'role': 'user',
                    'question': '东区，时间范围两小时。',
                    'evidence': evidence,
                    'depends_on': [0, 1],
                    'clarification_trigger_id': 'clarify-scope',
                    'clarification': {
                        'schema_version': CLARIFICATION_CONTRACT_VERSION,
                        'trigger_id': 'clarify-scope',
                        'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
                        'reason': '问题缺少明确的作用范围。',
                        'pending_fields': ['scope', 'time_window'],
                        'predicate': (
                            ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK.value
                        ),
                        'field_path': '/initial_situation/scope',
                        'context_update': context_update,
                    },
                    'user_source': {
                        'kind': UserTurnSourceKind.USER_PROVIDED.value,
                        'source_ref': 'operator:clarification-1',
                        'note': '实际用户提供内容',
                    },
                },
                {
                    'turn_index': 3,
                    'turn_id': 'turn-3',
                    'role': 'assistant',
                    'think': '澄清后的推理。',
                    'answer': '多轮最终回答。',
                    'evidence': evidence,
                    'depends_on': [0, 1, 2],
                    'think_provenance': _stage('think'),
                    'answer_provenance': _stage('answer'),
                },
            ]
        )
    return {
        'schema_version': CONVERSATION_SCHEMA_VERSION,
        'conversation_id': f'conversation-{kind}',
        'mode': 'multi_turn',
        'scenario_id': str(snapshot.scenario_id),
        'scenario_version': str(snapshot.snapshot_version),
        'scenario_snapshot_id': snapshot_id,
        'graph_scope': snapshot.graph_scope,
        'include_think': True,
        'clarification_enabled': clarification_enabled,
        'decision_chain_id': decision_chain_id,
        'decision_chain_version': decision_chain_version,
        'scenario_chain_pair_id': scenario_chain_pair_id,
        'tools': tools,
        'steps': steps,
        'turns': turns,
    }


def _multi_turn_sample(state: Any, *, kind: str = 'base') -> DatasetSample:
    base = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    conversation = DatasetConversation.model_validate(
        _conversation(state.snapshot, list(base.evidence), kind=kind)
    )
    metadata = dict(base.metadata)
    metadata.update(
        {
            'graph_scope': conversation.graph_scope,
            'include_think': conversation.include_think,
            'output_mode': 'multi_turn',
            'clarification_enabled': conversation.clarification_enabled,
            'conversation_schema_version': conversation.schema_version,
        }
    )
    if conversation.tools:
        metadata['multi_turn_tool_schemas'] = [
            tool.model_dump(mode='json') for tool in conversation.tools
        ]
    if conversation.steps:
        metadata['multi_turn_step_schema_version'] = MULTI_TURN_STEP_SCHEMA_VERSION
        metadata['multi_turn_steps'] = [step.model_dump(mode='json') for step in conversation.steps]
    for field_name in ('decision_chain_id', 'decision_chain_version', 'scenario_chain_pair_id'):
        if getattr(conversation, field_name) is not None:
            metadata[field_name] = getattr(conversation, field_name)
    values = base.model_dump(mode='json')
    values.update(
        {
            'question': conversation.turns[0].question,
            'think': conversation.turns[-1].think,
            'answer': conversation.turns[-1].answer,
            'metadata': metadata,
            'output_mode': 'multi_turn',
            'conversation': conversation.model_dump(mode='json', exclude_none=True),
            'provenance': GenerationProvenance(
                graph_version=base.provenance.graph_version,
                scenario_snapshot_id=conversation.scenario_snapshot_id,
                model_id=base.provenance.model_id,
                prompt_version=base.provenance.prompt_version,
                generator_version='multi-turn.v1',
                schema_version='dataset.sample.v3',
                generation_stages=base.provenance.generation_stages,
            ).model_dump(mode='json'),
        }
    )
    return DatasetSample.model_validate(values)


def _persist_multi_turn(state: Any, *, kind: str = 'base') -> DatasetSample:
    sample = _multi_turn_sample(state, kind=kind)
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    return sample


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['base', 'tool', 'clarification'])
async def test_multi_turn_sharegpt_preview_and_formal_export_roundtrip(
    export_state, kind: str
) -> None:
    sample = _persist_multi_turn(export_state, kind=kind)
    request = ExportRequest(format='sharegpt', task_id=str(export_state.task.task_id))

    preview_result = await preview(export_state, request)
    assert preview_result.schema_version == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    assert preview_result.matching_approved_sample_count == 1
    assert preview_result.eligible_sample_count == 1
    assert preview_result.invalid_sample_count == 0
    assert preview_result.sample_issues == []

    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.headers['x-dataset-schema-version'] == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    content = bytes(response.body)
    record = read_sharegpt_jsonl(content)[0]
    assert record['metadata']['schema_version'] == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    assert record['metadata']['output_mode'] == 'multi_turn'
    assert record['metadata']['conversation_schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert record['metadata']['status'] == DatasetStatus.APPROVED.value
    assert record['metadata']['sample_id'] == sample.sample_id
    messages = record['conversations']
    assert [message['from'] for message in messages][1] == 'human'
    assert any(message['from'] == 'gpt' for message in messages)
    if kind == 'tool':
        assert [message['from'] for message in messages] == [
            'system',
            'human',
            'gpt',
            'tool',
            'gpt',
        ]
        assert messages[2]['tool_calls'][0]['id'] == 'call-0'
        assert messages[3]['tool_result_source']['kind'] == 'controlled_simulation'
        assert record['metadata']['conversation']['decision_chain_id'] == 'chain-1'
    elif kind == 'clarification':
        assert [message['from'] for message in messages] == [
            'system',
            'human',
            'gpt',
            'human',
            'gpt',
        ]
        assert messages[3]['user_source']['kind'] == 'user_provided'
        assert messages[3]['clarification_trigger_id'] == 'clarify-scope'
        assert record['metadata']['clarification_enabled'] is True
    else:
        assert [message['from'] for message in messages] == [
            'system',
            'human',
            'gpt',
            'gpt',
        ]

    manifest = export_state.exports.list()[0]
    assert manifest.schema_version == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    assert manifest.sample_ids == [sample.sample_id]
    assert manifest.validation['approved_only'] is True


@pytest.mark.asyncio
async def test_multi_turn_sharegpt_export_think_opt_out_scrubs_every_turn(export_state) -> None:
    sample = _persist_multi_turn(export_state)
    request = ExportRequest(
        format='sharegpt',
        task_id=str(export_state.task.task_id),
        include_think=False,
    )
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    record = read_sharegpt_jsonl(bytes(response.body))[0]
    assert record['metadata']['sample_id'] == sample.sample_id
    assert record['metadata']['include_think'] is False
    assert 'think' not in record['metadata']
    serialized = json.dumps(record, ensure_ascii=False)
    assert '中间推理。' not in serialized
    assert '最终推理。' not in serialized
    assert '<' + 'think' + '>' not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'label'),
    [
        ('grpo', 'GRPO Parquet'),
        ('dpo', 'DPO JSONL'),
        ('llamafactory_sft', 'LLaMA-Factory SFT ZIP'),
        ('llamafactory_dpo', 'LLaMA-Factory DPO ZIP'),
    ],
)
async def test_unsupported_multi_turn_formats_fail_preflight_and_formal_export_precisely(
    export_state, format_name: str, label: str
) -> None:
    sample = _persist_multi_turn(export_state)
    request = ExportRequest(format=format_name, task_id=str(export_state.task.task_id))

    preview_result = await preview(export_state, request)
    assert preview_result.matching_approved_sample_count == 1
    assert preview_result.eligible_sample_count == 0
    assert preview_result.invalid_sample_count == 1
    assert len(preview_result.sample_issues) == 1
    issue = preview_result.sample_issues[0]
    assert issue.sample_id == sample.sample_id
    assert any(label in error and 'multi-turn' in error for error in issue.errors)

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)
    assert error.value.status_code == 422
    detail = str(error.value.detail)
    assert label in detail
    assert 'multi-turn' in detail
    assert sample.sample_id in detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_multi_turn_sharegpt_export_rejects_mixed_modes(
    export_state,
) -> None:
    multi = _persist_multi_turn(export_state)
    single = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    save_supported_reviews_for_sample(export_state.repository, single)
    export_state.samples.create_many([single])
    request = ExportRequest(format='sharegpt', task_id=str(export_state.task.task_id))

    preview_result = await preview(export_state, request)
    assert preview_result.matching_approved_sample_count == 2
    assert preview_result.eligible_sample_count == 0
    assert preview_result.invalid_sample_count == 2
    assert all(
        any('cannot mix single-turn and multi-turn' in error for error in issue.errors)
        for issue in preview_result.sample_issues
    )
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)
    assert error.value.status_code == 422
    assert 'cannot mix single-turn and multi-turn' in str(error.value.detail)
    assert export_state.exports.list() == []

    # Removing the single-turn sample leaves only the approved multi-turn
    # sample, which exports with the versioned multi-turn schema; the earlier
    # rejected request was never archived.
    export_state.repository._connection.execute(
        'DELETE FROM dataset_samples WHERE sample_id = ?', (single.sample_id,)
    )
    export_state.repository._connection.commit()
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.headers['x-dataset-schema-version'] == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [multi.sample_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['base', 'tool', 'clarification'])
async def test_multi_turn_alpaca_preview_and_formal_export_roundtrip(
    export_state, kind: str
) -> None:
    sample = _persist_multi_turn(export_state, kind=kind)
    request = ExportRequest(format='alpaca', task_id=str(export_state.task.task_id))

    preview_result = await preview(export_state, request)
    assert preview_result.schema_version == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert preview_result.matching_approved_sample_count == 1
    assert preview_result.eligible_sample_count == 1
    assert preview_result.invalid_sample_count == 0
    assert preview_result.sample_issues == []

    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.headers['x-dataset-schema-version'] == ALPACA_MULTI_TURN_SCHEMA_VERSION
    content = bytes(response.body)
    record = read_alpaca_jsonl(content)[0]
    assert set(record) == {'instruction', 'input', 'output', 'metadata'}
    assert record['metadata']['schema_version'] == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert record['metadata']['output_mode'] == 'multi_turn'
    assert record['metadata']['conversation_schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert record['metadata']['status'] == DatasetStatus.APPROVED.value
    assert record['metadata']['sample_id'] == sample.sample_id
    assert record['metadata']['instruction'] == record['instruction']
    input_payload = json.loads(record['input'])
    assert input_payload['scenario_context'] == sample.scenario_context
    messages = input_payload['messages']
    if kind == 'tool':
        assert [message['from'] for message in messages] == ['system', 'human', 'gpt', 'tool']
        assert messages[2]['tool_calls'][0]['id'] == 'call-0'
        assert messages[3]['tool_result_source']['kind'] == 'controlled_simulation'
        assert record['metadata']['conversation']['decision_chain_id'] == 'chain-1'
    elif kind == 'clarification':
        assert [message['from'] for message in messages] == ['system', 'human', 'gpt', 'human']
        assert messages[3]['user_source']['kind'] == 'user_provided'
        assert messages[3]['clarification_trigger_id'] == 'clarify-scope'
        assert record['metadata']['clarification_enabled'] is True
    else:
        assert [message['from'] for message in messages] == ['system', 'human', 'gpt']
    assert record['output'].endswith('多轮最终回答。')

    manifest = export_state.exports.list()[0]
    assert manifest.schema_version == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert manifest.sample_ids == [sample.sample_id]
    assert manifest.validation['approved_only'] is True


@pytest.mark.asyncio
async def test_multi_turn_alpaca_export_think_opt_out_scrubs_every_turn(export_state) -> None:
    sample = _persist_multi_turn(export_state)
    request = ExportRequest(
        format='alpaca',
        task_id=str(export_state.task.task_id),
        include_think=False,
    )
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    record = read_alpaca_jsonl(bytes(response.body))[0]
    assert record['metadata']['sample_id'] == sample.sample_id
    assert record['metadata']['include_think'] is False
    assert 'think' not in record['metadata']
    assert record['output'] == '多轮最终回答。'
    serialized = json.dumps(record, ensure_ascii=False)
    assert '中间推理。' not in serialized
    assert '最终推理。' not in serialized
    assert '<' + 'think' + '>' not in serialized


@pytest.mark.asyncio
async def test_multi_turn_alpaca_export_instruction_override(export_state) -> None:
    sample = _persist_multi_turn(export_state)
    override = 'Answer in English using only the supplied evidence.'
    request = ExportRequest(
        format='alpaca',
        task_id=str(export_state.task.task_id),
        instruction=override,
    )

    preview_result = await preview(export_state, request)
    assert preview_result.eligible_sample_count == 1
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    record = read_alpaca_jsonl(bytes(response.body))[0]
    assert record['instruction'] == override
    assert record['metadata']['instruction'] == override
    assert json.loads(record['input'])['messages'][0] == {
        'from': 'system',
        'value': override,
    }
    manifest = export_state.exports.list()[0]
    assert manifest.schema_version == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert manifest.filters['instruction'] == override


@pytest.mark.asyncio
async def test_multi_turn_alpaca_export_rejects_mixed_modes(export_state) -> None:
    multi = _persist_multi_turn(export_state)
    single = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    save_supported_reviews_for_sample(export_state.repository, single)
    export_state.samples.create_many([single])
    request = ExportRequest(format='alpaca', task_id=str(export_state.task.task_id))

    preview_result = await preview(export_state, request)
    assert preview_result.matching_approved_sample_count == 2
    assert preview_result.eligible_sample_count == 0
    assert preview_result.invalid_sample_count == 2
    assert all(
        any(
            'Alpaca export cannot mix single-turn and multi-turn' in error
            for error in issue.errors
        )
        for issue in preview_result.sample_issues
    )
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)
    assert error.value.status_code == 422
    assert 'Alpaca export cannot mix single-turn and multi-turn' in str(error.value.detail)
    assert export_state.exports.list() == []

    export_state.repository._connection.execute(
        'DELETE FROM dataset_samples WHERE sample_id = ?', (single.sample_id,)
    )
    export_state.repository._connection.commit()
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.headers['x-dataset-schema-version'] == ALPACA_MULTI_TURN_SCHEMA_VERSION
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [multi.sample_id]
