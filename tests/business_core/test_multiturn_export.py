"""Focused multi-turn Alpaca/ShareGPT export/reader and rejection regression tests."""

from __future__ import annotations

import copy
import json
from io import BytesIO
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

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
    ConversationMode,
    ConversationTurnRole,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GenerationProvenance,
    GenerationStageProvenance,
    GrpoExporter,
    LlamaFactoryDpoExporter,
    LlamaFactorySftExporter,
    SftAlpacaExporter,
    SftShareGptExporter,
    dataset_export_schema_version,
    duplicate_training_content_groups,
    read_alpaca_jsonl,
    read_llamafactory_dpo_zip,
    read_llamafactory_sft_zip,
    read_sharegpt_jsonl,
    training_content_projection,
    validate_export_content,
    validate_sample,
)
from business_core.datasets import (
    THINK_CLOSE_MARKER as THINK_CLOSE,
)
from business_core.datasets import (
    THINK_OPEN_MARKER as THINK_OPEN,
)
from business_core.documents import EvidenceRef
from business_core.multiturn_validation import (
    read_multi_turn_jsonl,
    serialize_multi_turn_jsonl,
)


def _graph_evidence() -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id='books:book-1:0',
        document_id='book-1',
        page_start=1,
        page_end=1,
        excerpt='Evidence text.',
    )


def _scenario_evidence() -> EvidenceRef:
    return EvidenceRef(
        kind='scenario_field',
        source_id='scenario-scenario-1:3:area',
        field_path='area',
        excerpt='test-area',
    )


def _stage(kind: str) -> dict[str, Any]:
    return {
        'model_id': 'test-model',
        'prompt_version': f'{kind}-v1.digest',
        'parameters': {'temperature': 0.2},
    }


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


def _conversation() -> dict[str, Any]:
    evidence = [_graph_evidence(), _scenario_evidence()]
    return {
        'schema_version': CONVERSATION_SCHEMA_VERSION,
        'conversation_id': 'conversation-1',
        'mode': 'multi_turn',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'scenario_snapshot_id': 'scenario-1:3',
        'graph_scope': 'books-graph',
        'include_think': True,
        'clarification_enabled': False,
        'turns': [
            {
                'turn_index': 0,
                'turn_id': 'turn-0',
                'role': 'user',
                'question': '初始问题？',
                'evidence': evidence,
                'depends_on': [],
            },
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
                'answer': '最终回答。',
                'evidence': evidence,
                'depends_on': [0, 1],
                'think_provenance': _stage('think'),
                'answer_provenance': _stage('answer'),
            },
        ],
    }


def _tool_conversation() -> dict[str, Any]:
    evidence = [_graph_evidence(), _scenario_evidence()]
    return {
        'schema_version': CONVERSATION_SCHEMA_VERSION,
        'conversation_id': 'conversation-tools',
        'mode': 'multi_turn',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'scenario_snapshot_id': 'scenario-1:3',
        'graph_scope': 'books-graph',
        'include_think': True,
        'clarification_enabled': False,
        'decision_chain_id': 'chain-1',
        'decision_chain_version': 1,
        'scenario_chain_pair_id': 'pair-1',
        'tools': [_tool_definition()],
        'steps': [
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
        ],
        'turns': [
            {
                'turn_index': 0,
                'turn_id': 'turn-0',
                'role': 'user',
                'question': '初始问题？',
                'evidence': evidence,
                'depends_on': [],
            },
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
                'answer': '最终回答。',
                'evidence': evidence,
                'depends_on': [0, 1, 2],
                'think_provenance': _stage('think'),
                'answer_provenance': _stage('answer'),
                'step_id': 'final',
                'decision_chain_step_ids': ['chain-step-2'],
            },
        ],
    }


def _clarification_conversation() -> dict[str, Any]:
    evidence = [_graph_evidence(), _scenario_evidence()]
    context_update = clarification_context_update_for(
        trigger_id='clarify-scope',
        kind=ClarificationTriggerKind.MISSING_REQUIREMENT,
        pending_fields=['scope', 'time_window'],
        source_kind=UserTurnSourceKind.USER_PROVIDED,
    )
    return {
        'schema_version': CONVERSATION_SCHEMA_VERSION,
        'conversation_id': 'conversation-clarification',
        'mode': 'multi_turn',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'scenario_snapshot_id': 'scenario-1:3',
        'graph_scope': 'books-graph',
        'include_think': True,
        'clarification_enabled': True,
        'turns': [
            {
                'turn_index': 0,
                'turn_id': 'turn-0',
                'role': 'user',
                'question': '初始问题？',
                'evidence': evidence,
                'depends_on': [],
            },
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
                'answer': '澄清后的回答。',
                'evidence': evidence,
                'depends_on': [0, 1, 2],
                'think_provenance': _stage('think'),
                'answer_provenance': _stage('answer'),
            },
        ],
    }


def _sample_from_conversation(
    conversation: dict[str, Any],
    *,
    status: DatasetStatus = DatasetStatus.APPROVED,
    with_clarification_metadata: bool = False,
) -> DatasetSample:
    validated = DatasetConversation.model_validate(conversation)
    initial_user = next(turn for turn in validated.turns if turn.role is ConversationTurnRole.USER)
    final_turn = validated.turns[-1]
    evidence = [_graph_evidence(), _scenario_evidence()]
    stages: dict[str, GenerationStageProvenance] = {
        'question': GenerationStageProvenance(**_stage('question')),
        'answer': GenerationStageProvenance(**_stage('answer')),
    }
    if validated.include_think:
        stages['think'] = GenerationStageProvenance(**_stage('think'))
    metadata: dict[str, Any] = {
        'graph_scope': validated.graph_scope,
        'include_think': validated.include_think,
        'output_mode': 'multi_turn',
        'clarification_enabled': validated.clarification_enabled,
    }
    if validated.tools:
        metadata['multi_turn_tool_schemas'] = [
            tool.model_dump(mode='json') for tool in validated.tools
        ]
    if validated.steps:
        metadata['multi_turn_step_schema_version'] = MULTI_TURN_STEP_SCHEMA_VERSION
        metadata['multi_turn_steps'] = [step.model_dump(mode='json') for step in validated.steps]
    for field_name in ('decision_chain_id', 'decision_chain_version', 'scenario_chain_pair_id'):
        if getattr(validated, field_name) is not None:
            metadata[field_name] = getattr(validated, field_name)
    if with_clarification_metadata:
        metadata['clarification_contract_version'] = CLARIFICATION_CONTRACT_VERSION
        metadata['clarification_triggers'] = [
            {
                'trigger_id': 'clarify-scope',
                'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
                'reason': '问题缺少明确的作用范围。',
                'pending_fields': ['scope', 'time_window'],
                'predicate': 'scenario_field_missing_or_blank',
                'field_path': '/initial_situation/scope',
                'response': {
                    'kind': UserTurnSourceKind.USER_PROVIDED.value,
                    'source_ref': 'operator:clarification-1',
                    'content': '东区，时间范围两小时。',
                },
            }
        ]
        metadata['clarification_evaluations'] = [
            {
                'trigger_id': 'clarify-scope',
                'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
                'matched': True,
                'predicate': 'scenario_field_missing_or_blank',
                'field_path': '/initial_situation/scope',
                'matched_terms': [],
            }
        ]
    values = {
        'sample_id': 'sample-1',
        'task_id': 'task-1',
        'scenario_id': validated.scenario_id,
        'scenario_version': validated.scenario_version,
        'question': initial_user.question,
        'think': final_turn.think if validated.include_think else None,
        'answer': final_turn.answer,
        'instruction': '仅使用给定证据。',
        'scenario_context': '{"area": "test-area"}',
        'evidence': evidence,
        'status': status,
        'metadata': metadata,
        'output_mode': ConversationMode.MULTI_TURN.value,
        'conversation': validated.model_dump(mode='json', exclude_none=True),
        'provenance': GenerationProvenance(
            graph_version='evidence-sha256:' + 'a' * 64,
            scenario_snapshot_id=validated.scenario_snapshot_id,
            model_id='test-model',
            prompt_version='question-v1;answer-v1',
            generator_version='multi-turn.v1',
            schema_version='dataset.sample.v3',
            generation_stages=stages,
        ),
    }
    return DatasetSample.model_validate(values)


def _base_sample(**overrides: Any) -> DatasetSample:
    return _sample_from_conversation(_conversation(), **overrides)


def _tool_sample() -> DatasetSample:
    return _sample_from_conversation(_tool_conversation())


def _clarification_sample() -> DatasetSample:
    return _sample_from_conversation(
        _clarification_conversation(), with_clarification_metadata=True
    )


def _export_record(sample: DatasetSample, *, include_think: bool = True) -> dict[str, Any]:
    content = SftShareGptExporter.to_jsonl([sample], include_think=include_think)
    return json.loads(content)


def _read_record(record: dict[str, Any], *, require_approved: bool = True) -> dict[str, Any]:
    return read_sharegpt_jsonl(
        json.dumps(record, ensure_ascii=False), require_approved=require_approved
    )[0]


def _single_turn_sample() -> DatasetSample:
    return DatasetSample.model_validate(
        {
            'sample_id': 'single-1',
            'task_id': 'task-1',
            'scenario_id': 'scenario-1',
            'scenario_version': '3',
            'question': '单轮问题？',
            'think': '单轮推理。',
            'answer': '单轮回答。',
            'evidence': [_graph_evidence()],
            'status': DatasetStatus.APPROVED,
            'provenance': GenerationProvenance(
                graph_version='graph-1',
                scenario_snapshot_id='scenario-1:3',
                model_id='test-model',
                prompt_version='question.v1;think.v1;answer.v1',
                generator_version='single-turn.v1',
                schema_version='dataset.sample.v2',
            ),
        }
    )


def test_sharegpt_multi_turn_roundtrip_preserves_ordered_turns_and_metadata() -> None:
    sample = _base_sample()
    validate_sample(sample)
    record = _export_record(sample)
    assert dataset_export_schema_version('sharegpt', [sample]) == (
        SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    )
    assert dataset_export_schema_version('sharegpt', [_single_turn_sample()]) == (
        SftShareGptExporter.schema_version
    )
    assert record['metadata']['schema_version'] == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    assert [message['from'] for message in record['conversations']] == [
        'system',
        'human',
        'gpt',
        'gpt',
    ]
    assert record['conversations'][0]['value'] == sample.instruction
    assert record['conversations'][1]['value'] == '初始问题？'
    assert record['conversations'][2]['value'] == (
        f'{THINK_OPEN}中间推理。{THINK_CLOSE}\n中间回应。'
    )
    assert record['conversations'][3]['value'] == (
        f'{THINK_OPEN}最终推理。{THINK_CLOSE}\n最终回答。'
    )

    metadata = record['metadata']
    assert metadata['output_mode'] == 'multi_turn'
    assert metadata['conversation_schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert metadata['graph_scope'] == 'books-graph'
    assert metadata['scenario_id'] == 'scenario-1'
    assert metadata['scenario_version'] == '3'
    assert metadata['include_think'] is True
    assert metadata['clarification_enabled'] is False
    assert metadata['instruction'] == sample.instruction
    assert metadata['question'] == sample.question
    assert metadata['answer'] == sample.answer
    assert metadata['think'] == sample.think
    assert metadata['evidence_refs'] == [
        reference.model_dump(mode='json') for reference in sample.evidence
    ]
    assert metadata['provenance']['scenario_snapshot_id'] == 'scenario-1:3'
    assert metadata['provenance']['generation_stages']['think']['model_id'] == 'test-model'
    conversation = metadata['conversation']
    assert conversation['schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert [turn['role'] for turn in conversation['turns']] == [
        'user',
        'assistant',
        'assistant',
    ]
    assert [turn['depends_on'] for turn in conversation['turns']] == [[], [0], [0, 1]]
    assert all(turn['evidence'] for turn in conversation['turns'])
    assert conversation['turns'][1]['answer_provenance'] == _stage('answer')

    assert _read_record(record) == record
    content = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')
    validate_export_content('sharegpt', content)


def test_sharegpt_multi_turn_think_opt_out_and_legacy_single_turn_coexist() -> None:
    sample = _base_sample()
    record = _export_record(sample, include_think=False)
    assert record['metadata']['schema_version'] == SHAREGPT_MULTI_TURN_SCHEMA_VERSION
    assert record['metadata']['include_think'] is False
    assert 'think' not in record['metadata']
    assert all('think' not in turn for turn in record['metadata']['conversation']['turns'])
    assert all(
        'think_provenance' not in turn
        for turn in record['metadata']['conversation']['turns']
        if turn['role'] == 'assistant'
    )
    serialized = json.dumps(record, ensure_ascii=False)
    assert THINK_OPEN not in serialized
    assert '中间推理。' not in serialized
    assert '最终推理。' not in serialized
    assert '中间回应。' in serialized and '最终回答。' in serialized
    assert _read_record(record) == record

    single = _single_turn_sample()
    legacy_jsonl = SftShareGptExporter.to_jsonl([single]).encode('utf-8')
    legacy_record = json.loads(legacy_jsonl)
    assert legacy_record['metadata']['schema_version'] == 'sharegpt.single-turn.v4'
    assert read_sharegpt_jsonl(legacy_jsonl)[0] == legacy_record

    approval_record = copy.deepcopy(record)
    approval_record['metadata']['status'] = 'draft'
    with pytest.raises(DatasetValidationError, match='approved'):
        read_sharegpt_jsonl(json.dumps(approval_record))
    assert _read_record(approval_record, require_approved=False) == approval_record


def test_sharegpt_multi_turn_tool_pairing_and_explicit_provenance_roundtrip() -> None:
    sample = _tool_sample()
    record = _export_record(sample)
    conversations = record['conversations']
    assert [message['from'] for message in conversations] == [
        'system',
        'human',
        'gpt',
        'tool',
        'gpt',
    ]
    call_message = conversations[2]
    assert call_message['tool_calls'] == [
        {
            'id': 'call-0',
            'name': 'lookup',
            'arguments': {'query': '实体甲', 'limit': 2},
            'schema_version': 'lookup.v1',
            'call_index': 0,
            'decision_chain_step_ids': ['chain-step-1'],
            'step_id': 'lookup-step',
        }
    ]
    assert call_message['value'] == (f'{THINK_OPEN}调用受控模拟工具。{THINK_CLOSE}')
    result_message = conversations[3]
    assert result_message['from'] == 'tool'
    assert result_message['tool_call_id'] == 'call-0'
    assert result_message['tool_name'] == 'lookup'
    assert result_message['schema_version'] == 'lookup.v1'
    assert result_message['call_index'] == 0
    assert result_message['tool_result_source'] == {
        'kind': 'controlled_simulation',
        'source_ref': 'fixture:lookup-1',
        'note': '受控离线模拟',
    }
    assert result_message['step_id'] == 'lookup-step'
    assert result_message['decision_chain_step_ids'] == ['chain-step-1']

    conversation = record['metadata']['conversation']
    assert conversation['decision_chain_id'] == 'chain-1'
    assert conversation['decision_chain_version'] == 1
    assert conversation['scenario_chain_pair_id'] == 'pair-1'
    assert conversation['tools'][0]['schema_version'] == 'lookup.v1'
    assert conversation['tools'][0]['parameters_schema']['properties']['query']['minLength'] == 1
    assert [step['step_id'] for step in conversation['steps']] == ['lookup-step', 'final']
    assert conversation['turns'][2]['tool_result_source']['kind'] == 'controlled_simulation'
    assert conversation['turns'][2]['tool_result_source']['source_ref'] == 'fixture:lookup-1'
    assert _read_record(record) == record

    tampered = copy.deepcopy(record)
    tampered['conversations'][3]['tool_call_id'] = 'other-call'
    with pytest.raises(DatasetValidationError, match='conversations must preserve'):
        read_sharegpt_jsonl(json.dumps(tampered, ensure_ascii=False))

    missing_tool_turn = copy.deepcopy(record)
    missing_tool_turn['conversations'].pop(3)
    with pytest.raises(DatasetValidationError, match='conversations must preserve'):
        read_sharegpt_jsonl(json.dumps(missing_tool_turn, ensure_ascii=False))

    missing_provenance = copy.deepcopy(record)
    missing_provenance['metadata']['conversation']['turns'][2].pop('tool_result_source')
    with pytest.raises(DatasetValidationError, match='tool_result_source|result source'):
        read_sharegpt_jsonl(json.dumps(missing_provenance, ensure_ascii=False))


@pytest.mark.parametrize(
    ('field_name', 'mutate'),
    [
        (
            'schema_version',
            lambda record: record['conversations'][3].__setitem__('schema_version', 'lookup.v2'),
        ),
        (
            'call_index',
            lambda record: record['conversations'][3].__setitem__('call_index', 1),
        ),
        (
            'step_id',
            lambda record: record['conversations'][3].__setitem__('step_id', 'other-step'),
        ),
        (
            'decision_chain_step_ids',
            lambda record: record['conversations'][3].__setitem__(
                'decision_chain_step_ids', ['chain-step-2']
            ),
        ),
        (
            'step_id',
            lambda record: record['conversations'][2].__setitem__('step_id', 'other-step'),
        ),
        (
            'decision_chain_step_ids',
            lambda record: record['conversations'][2].__setitem__(
                'decision_chain_step_ids', ['chain-step-2']
            ),
        ),
        (
            'step_id',
            lambda record: record['conversations'][4].__setitem__('step_id', 'lookup-step'),
        ),
        (
            'decision_chain_step_ids',
            lambda record: record['conversations'][4].__setitem__(
                'decision_chain_step_ids', ['chain-step-1']
            ),
        ),
        (
            'step_id',
            lambda record: (
                record['metadata']['conversation']['steps'][1].__setitem__('step_id', 'final-alt'),
                record['metadata']['conversation']['turns'][3].__setitem__('step_id', 'final-alt'),
            ),
        ),
        (
            'decision_chain_step_ids',
            lambda record: (
                record['metadata']['conversation']['steps'][1].__setitem__(
                    'decision_chain_step_ids', ['chain-step-1']
                ),
                record['metadata']['conversation']['turns'][3].__setitem__(
                    'decision_chain_step_ids', ['chain-step-1']
                ),
            ),
        ),
    ],
)
def test_sharegpt_multi_turn_reader_rejects_tool_and_assistant_binding_drift(
    field_name: str, mutate: Any
) -> None:
    record = _export_record(_tool_sample())
    mutate(record)
    with pytest.raises(DatasetValidationError, match=field_name):
        read_sharegpt_jsonl(json.dumps(record, ensure_ascii=False))


def test_sharegpt_multi_turn_clarification_turn_and_source_roundtrip() -> None:
    sample = _clarification_sample()
    record = _export_record(sample)
    conversations = record['conversations']
    assert [message['from'] for message in conversations] == [
        'system',
        'human',
        'gpt',
        'human',
        'gpt',
    ]
    assert conversations[2]['clarification_trigger_id'] == 'clarify-scope'
    clarification_message = conversations[3]
    assert clarification_message['from'] == 'human'
    assert clarification_message['value'] == '东区，时间范围两小时。'
    assert clarification_message['clarification_trigger_id'] == 'clarify-scope'
    assert clarification_message['user_source'] == {
        'kind': 'user_provided',
        'source_ref': 'operator:clarification-1',
        'note': '实际用户提供内容',
        'parameters': {},
    }
    assert clarification_message['clarification']['trigger_id'] == 'clarify-scope'
    assert clarification_message['clarification']['pending_fields'] == [
        'scope',
        'time_window',
    ]

    metadata = record['metadata']
    assert metadata['clarification_enabled'] is True
    assert metadata['clarification_contract_version'] == CLARIFICATION_CONTRACT_VERSION
    assert metadata['clarification_triggers'][0]['trigger_id'] == 'clarify-scope'
    assert metadata['conversation']['clarification_enabled'] is True
    user_turn = metadata['conversation']['turns'][2]
    assert user_turn['user_source']['kind'] == 'user_provided'
    assert user_turn['clarification']['trigger_id'] == 'clarify-scope'
    assert _read_record(record) == record

    switch_off = copy.deepcopy(record)
    switch_off['metadata']['clarification_enabled'] = False
    switch_off['metadata']['conversation']['clarification_enabled'] = False
    with pytest.raises(DatasetValidationError, match='extra user turns|clarification'):
        read_sharegpt_jsonl(json.dumps(switch_off, ensure_ascii=False))

    missing_source = copy.deepcopy(record)
    missing_source['metadata']['conversation']['turns'][2].pop('user_source')
    with pytest.raises(DatasetValidationError, match='user_source|clarification'):
        read_sharegpt_jsonl(json.dumps(missing_source, ensure_ascii=False))

    dropped_clarification = copy.deepcopy(record)
    dropped_clarification['conversations'][3].pop('user_source')
    with pytest.raises(DatasetValidationError, match='conversations must preserve'):
        read_sharegpt_jsonl(json.dumps(dropped_clarification, ensure_ascii=False))


def test_sharegpt_multi_turn_reader_rejects_scope_evidence_and_think_drift() -> None:
    record = _export_record(_base_sample())
    tampered_scope = copy.deepcopy(record)
    tampered_scope['metadata']['graph_scope'] = 'other-graph'
    with pytest.raises(DatasetValidationError, match='graph_scope'):
        read_sharegpt_jsonl(json.dumps(tampered_scope, ensure_ascii=False))

    tampered_snapshot = copy.deepcopy(record)
    tampered_snapshot['metadata']['provenance']['scenario_snapshot_id'] = 'scenario-1:999'
    with pytest.raises(DatasetValidationError, match='scenario_snapshot_id'):
        read_sharegpt_jsonl(json.dumps(tampered_snapshot, ensure_ascii=False))

    tampered_evidence = copy.deepcopy(record)
    tampered_evidence['metadata']['conversation']['turns'][1]['evidence'] = [
        {
            'kind': 'document_chunk',
            'source_id': 'books:book-2:0',
            'document_id': 'book-2',
            'page_start': 2,
            'page_end': 2,
            'excerpt': 'Undeclared evidence.',
        }
    ]
    with pytest.raises(DatasetValidationError, match='declared evidence'):
        read_sharegpt_jsonl(json.dumps(tampered_evidence, ensure_ascii=False))

    tampered_think = copy.deepcopy(record)
    tampered_think['metadata']['include_think'] = False
    with pytest.raises(DatasetValidationError, match='conversation.include_think|think'):
        read_sharegpt_jsonl(json.dumps(tampered_think, ensure_ascii=False))

    tampered_marker = copy.deepcopy(record)
    tampered_marker['metadata']['include_think'] = False
    tampered_marker['metadata']['conversation']['include_think'] = False
    for turn in tampered_marker['metadata']['conversation']['turns']:
        turn.pop('think', None)
        turn.pop('think_provenance', None)
    tampered_marker['metadata'].pop('think', None)
    tampered_marker['conversations'][2]['value'] = '中间回应。'
    tampered_marker['conversations'][3]['value'] = '最终回答。'
    tampered_marker['metadata']['answer_template_snapshot'] = f'leaked {THINK_OPEN}'
    with pytest.raises(DatasetValidationError, match='think'):
        read_sharegpt_jsonl(json.dumps(tampered_marker, ensure_ascii=False))


@pytest.mark.parametrize(
    ('format_name', 'exporter', 'label'),
    [
        ('grpo', GrpoExporter, 'GRPO Parquet'),
        ('dpo', DpoExporter, 'DPO JSONL'),
        ('llamafactory_sft', LlamaFactorySftExporter, 'LLaMA-Factory SFT ZIP'),
        ('llamafactory_dpo', LlamaFactoryDpoExporter, 'LLaMA-Factory DPO ZIP'),
    ],
)
def test_unsupported_formats_reject_multi_turn_samples_with_precise_errors(
    format_name: str, exporter: Any, label: str
) -> None:
    sample = _base_sample()
    with pytest.raises(DatasetValidationError, match='multi-turn') as error:
        training_content_projection(sample, format_name=format_name, include_think=True)
    message = str(error.value)
    assert label in message
    assert sample.sample_id in message

    with pytest.raises(DatasetValidationError, match='multi-turn') as export_error:
        if format_name == 'grpo':
            exporter.to_parquet_bytes([sample])
        elif format_name == 'dpo':
            exporter.to_jsonl([sample])
        else:
            exporter.to_zip_bytes([sample])
    assert label in str(export_error.value)
    assert sample.sample_id in str(export_error.value)


def test_sharegpt_rejects_mixed_single_and_multi_turn_artifacts() -> None:
    single = _single_turn_sample()
    multi = _base_sample()
    with pytest.raises(DatasetValidationError, match='cannot mix single-turn and multi-turn'):
        SftShareGptExporter.to_jsonl([single, multi])


def test_alpaca_multi_turn_roundtrip_preserves_ordered_turns_and_metadata() -> None:
    sample = _base_sample()
    validate_sample(sample)
    record = SftAlpacaExporter.to_records([sample])[0]
    assert set(record) == {'instruction', 'input', 'output', 'metadata'}
    assert dataset_export_schema_version('alpaca', [sample]) == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert dataset_export_schema_version('alpaca', [_single_turn_sample()]) == (
        SftAlpacaExporter.schema_version
    )
    metadata = record['metadata']
    assert metadata['schema_version'] == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert metadata['output_mode'] == 'multi_turn'
    assert metadata['conversation_schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert metadata['graph_scope'] == 'books-graph'
    assert metadata['scenario_id'] == 'scenario-1'
    assert metadata['scenario_version'] == '3'
    assert metadata['include_think'] is True
    assert metadata['clarification_enabled'] is False
    assert metadata['instruction'] == sample.instruction
    assert record['instruction'] == sample.instruction
    assert metadata['question'] == sample.question
    assert metadata['answer'] == sample.answer
    assert metadata['think'] == sample.think
    assert metadata['scenario_context'] == sample.scenario_context
    assert metadata['evidence_refs'] == [
        reference.model_dump(mode='json') for reference in sample.evidence
    ]
    assert metadata['provenance']['scenario_snapshot_id'] == 'scenario-1:3'
    assert metadata['conversation']['schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert [turn['role'] for turn in metadata['conversation']['turns']] == [
        'user',
        'assistant',
        'assistant',
    ]

    sharegpt_record = json.loads(SftShareGptExporter.to_jsonl([sample]))
    input_payload = json.loads(record['input'])
    assert set(input_payload) == {'messages', 'scenario_context'}
    assert input_payload['scenario_context'] == sample.scenario_context
    assert input_payload['messages'] == sharegpt_record['conversations'][:-1]
    assert [message['from'] for message in input_payload['messages']] == [
        'system',
        'human',
        'gpt',
    ]
    assert record['input'] == json.dumps(
        input_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    assert record['output'] == sharegpt_record['conversations'][-1]['value']
    assert record['output'] == (f'{THINK_OPEN}最终推理。{THINK_CLOSE}\n最终回答。')
    assert '最终回答。' not in record['input']

    assert read_alpaca_jsonl(json.dumps(record, ensure_ascii=False))[0] == record
    content = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    assert read_alpaca_jsonl(content)[0] == record
    validate_export_content('alpaca', content)


def test_alpaca_multi_turn_think_opt_out_and_single_turn_compatibility() -> None:
    sample = _base_sample()
    record = SftAlpacaExporter.to_records([sample], include_think=False)[0]
    metadata = record['metadata']
    assert metadata['schema_version'] == ALPACA_MULTI_TURN_SCHEMA_VERSION
    assert metadata['include_think'] is False
    assert 'think' not in metadata
    assert all('think' not in turn for turn in metadata['conversation']['turns'])
    assert all(
        'think_provenance' not in turn
        for turn in metadata['conversation']['turns']
        if turn['role'] == 'assistant'
    )
    assert record['output'] == sample.answer
    serialized = json.dumps(record, ensure_ascii=False)
    assert THINK_OPEN not in serialized
    assert '中间推理。' not in serialized
    assert '最终推理。' not in serialized
    assert '中间回应。' in serialized and '最终回答。' in serialized
    assert read_alpaca_jsonl(json.dumps(record, ensure_ascii=False))[0] == record

    approval_record = copy.deepcopy(record)
    approval_record['metadata']['status'] = 'draft'
    with pytest.raises(DatasetValidationError, match='approved'):
        read_alpaca_jsonl(json.dumps(approval_record, ensure_ascii=False))
    assert (
        read_alpaca_jsonl(json.dumps(approval_record, ensure_ascii=False), require_approved=False)[
            0
        ]
        == approval_record
    )

    single = _single_turn_sample()
    single_content = SftAlpacaExporter.to_jsonl([single]).encode('utf-8')
    single_record = json.loads(single_content)
    assert single_record['metadata']['schema_version'] == 'alpaca.single-turn.v4'
    assert single_record['input'] == single.question
    assert single_record['output'] == f'{THINK_OPEN}单轮推理。{THINK_CLOSE}\n单轮回答。'
    assert read_alpaca_jsonl(single_content)[0] == single_record
    legacy_record = copy.deepcopy(single_record)
    legacy_record['metadata']['schema_version'] = 'alpaca.single-turn.v3'
    assert read_alpaca_jsonl(json.dumps(legacy_record, ensure_ascii=False))[0] == legacy_record


def test_alpaca_multi_turn_instruction_override_matches_metadata_and_duplicates() -> None:
    sample = _base_sample()
    override = '仅依据已批准证据回答。'
    record = SftAlpacaExporter.to_records([sample], instruction=override)[0]
    assert record['instruction'] == override
    assert record['metadata']['instruction'] == override
    input_payload = json.loads(record['input'])
    assert input_payload['messages'][0] == {'from': 'system', 'value': override}
    assert read_alpaca_jsonl(json.dumps(record, ensure_ascii=False))[0] == record

    projection = training_content_projection(
        sample, format_name='alpaca', include_think=True, instruction=override
    )
    assert projection == {
        'instruction': record['instruction'],
        'input': record['input'],
        'output': record['output'],
    }
    with pytest.raises(DatasetValidationError, match='instruction override must not be empty'):
        SftAlpacaExporter.to_records([sample], instruction='   ')

    blank_instruction = _base_sample().model_copy(update={'instruction': ''})
    blank_record = SftAlpacaExporter.to_records([blank_instruction])[0]
    assert blank_record['instruction'] == ''
    assert blank_record['metadata']['instruction'] == ''
    assert read_alpaca_jsonl(json.dumps(blank_record, ensure_ascii=False))[0] == blank_record

    marked_metadata = _base_sample().model_copy(
        update={
            'metadata': {
                **_base_sample().metadata,
                'answer_template_snapshot': f'leaked {THINK_OPEN}',
            }
        }
    )
    with pytest.raises(DatasetValidationError, match="Alpaca multi-turn export field 'metadata'"):
        SftAlpacaExporter.to_records([marked_metadata], include_think=False)

    other = _base_sample().model_copy(
        update={'sample_id': 'sample-2', 'instruction': '另一条样本指令。'}
    )
    assert (
        duplicate_training_content_groups([sample, other], format_name='alpaca', include_think=True)
        == []
    )
    duplicates = duplicate_training_content_groups(
        [sample, other],
        format_name='alpaca',
        include_think=True,
        instruction=override,
    )
    assert len(duplicates) == 1
    assert duplicates[0][1] == ['sample-1', 'sample-2']


def test_alpaca_multi_turn_tool_and_clarification_projections_roundtrip() -> None:
    tool_sample = _tool_sample()
    tool_record = SftAlpacaExporter.to_records([tool_sample])[0]
    tool_input = json.loads(tool_record['input'])
    assert [message['from'] for message in tool_input['messages']] == [
        'system',
        'human',
        'gpt',
        'tool',
    ]
    assert tool_input['messages'][2]['tool_calls'][0]['id'] == 'call-0'
    assert tool_input['messages'][3]['tool_result_source'] == {
        'kind': 'controlled_simulation',
        'source_ref': 'fixture:lookup-1',
        'note': '受控离线模拟',
    }
    assert tool_input['messages'][3]['step_id'] == 'lookup-step'
    assert tool_record['metadata']['conversation']['decision_chain_id'] == 'chain-1'
    assert tool_record['metadata']['conversation']['tools'][0]['schema_version'] == 'lookup.v1'
    assert tool_record['output'] == (f'{THINK_OPEN}最终推理。{THINK_CLOSE}\n最终回答。')
    assert read_alpaca_jsonl(json.dumps(tool_record, ensure_ascii=False))[0] == tool_record

    tampered_tool_input = copy.deepcopy(tool_record)
    tampered_input = json.loads(tampered_tool_input['input'])
    tampered_input['messages'][3]['tool_call_id'] = 'other-call'
    tampered_tool_input['input'] = json.dumps(
        tampered_input, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    with pytest.raises(DatasetValidationError, match='input must match'):
        read_alpaca_jsonl(json.dumps(tampered_tool_input, ensure_ascii=False))

    missing_source = copy.deepcopy(tool_record)
    missing_source['metadata']['conversation']['turns'][2].pop('tool_result_source')
    with pytest.raises(DatasetValidationError, match='tool_result_source|result source'):
        read_alpaca_jsonl(json.dumps(missing_source, ensure_ascii=False))

    step_drift = copy.deepcopy(tool_record)
    step_drift['metadata']['conversation']['turns'][2]['step_id'] = 'other-step'
    with pytest.raises(DatasetValidationError, match='step_id'):
        read_alpaca_jsonl(json.dumps(step_drift, ensure_ascii=False))

    clarification_sample = _clarification_sample()
    clarification_record = SftAlpacaExporter.to_records([clarification_sample])[0]
    clarification_input = json.loads(clarification_record['input'])
    assert [message['from'] for message in clarification_input['messages']] == [
        'system',
        'human',
        'gpt',
        'human',
    ]
    assert clarification_input['messages'][2]['clarification_trigger_id'] == 'clarify-scope'
    assert clarification_input['messages'][3]['user_source']['kind'] == 'user_provided'
    assert clarification_input['messages'][3]['clarification']['pending_fields'] == [
        'scope',
        'time_window',
    ]
    assert clarification_record['metadata']['clarification_enabled'] is True
    assert clarification_record['metadata']['clarification_triggers'][0]['trigger_id'] == (
        'clarify-scope'
    )
    assert (
        read_alpaca_jsonl(json.dumps(clarification_record, ensure_ascii=False))[0]
        == clarification_record
    )

    dropped_source = copy.deepcopy(clarification_record)
    dropped_input = json.loads(dropped_source['input'])
    dropped_input['messages'][3].pop('user_source')
    dropped_source['input'] = json.dumps(
        dropped_input, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    with pytest.raises(DatasetValidationError, match='input must match'):
        read_alpaca_jsonl(json.dumps(dropped_source, ensure_ascii=False))

    missing_conversation_source = copy.deepcopy(clarification_record)
    missing_conversation_source['metadata']['conversation']['turns'][2].pop('user_source')
    with pytest.raises(DatasetValidationError, match='user_source|clarification'):
        read_alpaca_jsonl(json.dumps(missing_conversation_source, ensure_ascii=False))

    trigger_drift = copy.deepcopy(clarification_record)
    trigger_drift['metadata']['clarification_triggers'][0]['trigger_id'] = 'other-trigger'
    with pytest.raises(DatasetValidationError, match='clarification triggers'):
        read_alpaca_jsonl(json.dumps(trigger_drift, ensure_ascii=False))

    switch_off = copy.deepcopy(clarification_record)
    switch_off['metadata']['clarification_enabled'] = False
    switch_off['metadata']['conversation']['clarification_enabled'] = False
    with pytest.raises(DatasetValidationError, match='extra user turns|clarification'):
        read_alpaca_jsonl(json.dumps(switch_off, ensure_ascii=False))


def test_alpaca_multi_turn_reader_rejects_projection_and_binding_drift() -> None:
    record = SftAlpacaExporter.to_records([_base_sample()])[0]

    duplicate_ids = '\n'.join(json.dumps(record, ensure_ascii=False) for _ in range(2))
    with pytest.raises(DatasetValidationError, match='unique within an export'):
        read_alpaca_jsonl(duplicate_ids)

    mutated_instruction = copy.deepcopy(record)
    mutated_instruction['instruction'] = 'drifted instruction'
    with pytest.raises(DatasetValidationError, match='instruction'):
        read_alpaca_jsonl(json.dumps(mutated_instruction, ensure_ascii=False))

    mutated_metadata_instruction = copy.deepcopy(record)
    mutated_metadata_instruction['metadata']['instruction'] = 'drifted instruction'
    with pytest.raises(DatasetValidationError, match='instruction|input'):
        read_alpaca_jsonl(json.dumps(mutated_metadata_instruction, ensure_ascii=False))

    mutated_input = copy.deepcopy(record)
    mutated_input['input'] = mutated_input['input'].replace('初始问题？', '篡改问题')
    with pytest.raises(DatasetValidationError, match='input must match'):
        read_alpaca_jsonl(json.dumps(mutated_input, ensure_ascii=False))

    mutated_scenario_context = copy.deepcopy(record)
    mutated_scenario_context['metadata']['scenario_context'] = '{"area": "other"}'
    with pytest.raises(DatasetValidationError, match='input must match'):
        read_alpaca_jsonl(json.dumps(mutated_scenario_context, ensure_ascii=False))

    mutated_output = copy.deepcopy(record)
    mutated_output['output'] = '篡改输出。'
    with pytest.raises(DatasetValidationError, match='output must match'):
        read_alpaca_jsonl(json.dumps(mutated_output, ensure_ascii=False))

    tampered_scope = copy.deepcopy(record)
    tampered_scope['metadata']['graph_scope'] = 'other-graph'
    with pytest.raises(DatasetValidationError, match='graph_scope'):
        read_alpaca_jsonl(json.dumps(tampered_scope, ensure_ascii=False))

    tampered_scenario = copy.deepcopy(record)
    tampered_scenario['metadata']['scenario_version'] = '999'
    with pytest.raises(DatasetValidationError, match='scenario (id/version|version)'):
        read_alpaca_jsonl(json.dumps(tampered_scenario, ensure_ascii=False))

    tampered_snapshot = copy.deepcopy(record)
    tampered_snapshot['metadata']['provenance']['scenario_snapshot_id'] = 'scenario-1:999'
    with pytest.raises(DatasetValidationError, match='scenario_snapshot_id'):
        read_alpaca_jsonl(json.dumps(tampered_snapshot, ensure_ascii=False))

    tampered_evidence = copy.deepcopy(record)
    tampered_evidence['metadata']['conversation']['turns'][1]['evidence'] = [
        {
            'kind': 'document_chunk',
            'source_id': 'books:book-2:0',
            'document_id': 'book-2',
            'page_start': 2,
            'page_end': 2,
            'excerpt': 'Undeclared evidence.',
        }
    ]
    with pytest.raises(DatasetValidationError, match='declared evidence'):
        read_alpaca_jsonl(json.dumps(tampered_evidence, ensure_ascii=False))

    tampered_provenance = copy.deepcopy(record)
    tampered_provenance['metadata']['conversation']['turns'][1]['answer_provenance']['model_id'] = (
        '   '
    )
    with pytest.raises(DatasetValidationError, match='answer_provenance'):
        read_alpaca_jsonl(json.dumps(tampered_provenance, ensure_ascii=False))

    tampered_think = copy.deepcopy(record)
    tampered_think['metadata']['include_think'] = False
    with pytest.raises(DatasetValidationError, match='conversation.include_think|think'):
        read_alpaca_jsonl(json.dumps(tampered_think, ensure_ascii=False))

    tampered_marker = copy.deepcopy(record)
    tampered_marker['metadata']['include_think'] = False
    tampered_marker['metadata']['conversation']['include_think'] = False
    for turn in tampered_marker['metadata']['conversation']['turns']:
        turn.pop('think', None)
        turn.pop('think_provenance', None)
    tampered_marker['metadata'].pop('think', None)
    tampered_marker['output'] = '最终回答。'
    tampered_marker['metadata']['answer_template_snapshot'] = f'leaked {THINK_OPEN}'
    with pytest.raises(DatasetValidationError, match='think'):
        read_alpaca_jsonl(json.dumps(tampered_marker, ensure_ascii=False))

    forged_schema = copy.deepcopy(record)
    forged_schema['metadata']['schema_version'] = SftAlpacaExporter.schema_version
    with pytest.raises(DatasetValidationError, match='schema_version must be'):
        read_alpaca_jsonl(json.dumps(forged_schema, ensure_ascii=False))


def test_alpaca_rejects_mixed_single_and_multi_turn_artifacts() -> None:
    single = _single_turn_sample()
    multi = _base_sample()
    with pytest.raises(
        DatasetValidationError,
        match='Alpaca export cannot mix single-turn and multi-turn',
    ):
        SftAlpacaExporter.to_jsonl([single, multi])


def test_llamafactory_v2_readers_reject_crafted_alpaca_multi_turn_records() -> None:
    record = SftAlpacaExporter.to_records([_base_sample()])[0]
    metadata_json = json.dumps(record['metadata'], ensure_ascii=False, separators=(',', ':'))

    def package(records: list[dict[str, Any]], info: dict[str, Any]) -> bytes:
        data = '\n'.join(
            json.dumps(item, ensure_ascii=False, separators=(',', ':')) for item in records
        ).encode('utf-8')
        buffer = BytesIO()
        with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as archive:
            archive.writestr('data.jsonl', data)
            archive.writestr(
                'dataset_info.json',
                json.dumps(info, ensure_ascii=False, separators=(',', ':')).encode('utf-8'),
            )
        return buffer.getvalue()

    sft_package = package(
        [
            {
                'instruction': record['instruction'],
                'input': record['input'],
                'output': record['output'],
                'metadata_json': metadata_json,
            }
        ],
        LlamaFactorySftExporter.dataset_info(),
    )
    with pytest.raises(DatasetValidationError, match='LLaMA-Factory SFT.*multi-turn'):
        read_llamafactory_sft_zip(sft_package)
    with pytest.raises(DatasetValidationError, match='LLaMA-Factory SFT.*multi-turn'):
        validate_export_content('llamafactory_sft', sft_package)

    dpo_package = package(
        [
            {
                'prompt': '问题',
                'chosen': '回答 A',
                'rejected': '回答 B',
                'system': '',
                'metadata_json': metadata_json,
            }
        ],
        LlamaFactoryDpoExporter.dataset_info(),
    )
    with pytest.raises(DatasetValidationError, match='LLaMA-Factory DPO.*multi-turn'):
        read_llamafactory_dpo_zip(dpo_package)
    with pytest.raises(DatasetValidationError, match='LLaMA-Factory DPO.*multi-turn'):
        validate_export_content('llamafactory_dpo', dpo_package)

    legacy_info = LlamaFactorySftExporter.dataset_info()
    legacy_info['graphiti_sft']['file_name'] = 'data.json'
    legacy_buffer = BytesIO()
    with ZipFile(legacy_buffer, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('data.json', json.dumps([record], ensure_ascii=False).encode('utf-8'))
        archive.writestr(
            'dataset_info.json',
            json.dumps(legacy_info, ensure_ascii=False).encode('utf-8'),
        )
    with pytest.raises(DatasetValidationError, match='LLaMA-Factory SFT.*multi-turn'):
        read_llamafactory_sft_zip(legacy_buffer.getvalue())


def test_multiturn_validation_roundtrips_full_tool_and_clarification_payloads() -> None:
    tool_record = serialize_multi_turn_jsonl([_tool_sample()])
    tool_payload = read_multi_turn_jsonl(tool_record)[0]
    assert tool_payload['tools'][0]['schema_version'] == 'lookup.v1'
    assert tool_payload['decision_chain_id'] == 'chain-1'
    assert tool_payload['scenario_chain_pair_id'] == 'pair-1'
    assert tool_payload['steps'][0]['step_id'] == 'lookup-step'
    tool_call = tool_payload['turns'][1]['tool_calls'][0]
    assert tool_call['schema_version'] == 'lookup.v1'
    assert tool_call['call_index'] == 0
    assert tool_call['step_id'] == 'lookup-step'
    assert tool_call['decision_chain_step_ids'] == ['chain-step-1']
    result_turn = tool_payload['turns'][2]
    assert result_turn['tool_name'] == 'lookup'
    assert result_turn['schema_version'] == 'lookup.v1'
    assert result_turn['call_index'] == 0
    assert result_turn['tool_result_source'] == {
        'kind': 'controlled_simulation',
        'source_ref': 'fixture:lookup-1',
        'note': '受控离线模拟',
    }

    clarification_record = serialize_multi_turn_jsonl([_clarification_sample()])
    clarification_payload = read_multi_turn_jsonl(clarification_record)[0]
    assert clarification_payload['clarification_enabled'] is True
    user_turn = clarification_payload['turns'][2]
    assert user_turn['clarification_trigger_id'] == 'clarify-scope'
    assert user_turn['user_source']['kind'] == 'user_provided'
    assert user_turn['clarification']['pending_fields'] == ['scope', 'time_window']
    assert user_turn['clarification']['context_update'].startswith('clarification trigger')
