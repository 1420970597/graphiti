from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    GenerationProvenance,
    GenerationStageProvenance,
    SftShareGptExporter,
    training_content_projection,
    validate_sample,
)
from business_core.documents import EvidenceRef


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


def _stage_provenance(kind: str) -> dict[str, Any]:
    return {
        'model_id': 'test-model',
        'prompt_version': f'{kind}-v1.digest',
        'parameters': {'temperature': 0.2},
    }


def _sample_values(*, include_think: bool = True) -> dict[str, Any]:
    graph = _graph_evidence()
    scenario = _scenario_evidence()
    turns: list[dict[str, Any]] = [
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'user',
            'question': '初始问题？',
            'evidence': [graph, scenario],
            'depends_on': [],
        },
        {
            'turn_index': 1,
            'turn_id': 'turn-1',
            'role': 'assistant',
            'think': '中间推理。' if include_think else None,
            'answer': '中间回应。',
            'evidence': [graph, scenario],
            'depends_on': [0],
            'think_provenance': _stage_provenance('think') if include_think else None,
            'answer_provenance': _stage_provenance('answer'),
        },
        {
            'turn_index': 2,
            'turn_id': 'turn-2',
            'role': 'assistant',
            'think': '最终推理。' if include_think else None,
            'answer': '最终回答。',
            'evidence': [graph, scenario],
            'depends_on': [0, 1],
            'think_provenance': _stage_provenance('think') if include_think else None,
            'answer_provenance': _stage_provenance('answer'),
        },
    ]
    stages: dict[str, Any] = {
        'question': GenerationStageProvenance(**_stage_provenance('question')),
        'answer': GenerationStageProvenance(**_stage_provenance('answer')),
    }
    if include_think:
        stages['think'] = GenerationStageProvenance(**_stage_provenance('think'))
    return {
        'sample_id': 'sample-1',
        'task_id': 'task-1',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'question': '初始问题？',
        'think': '最终推理。' if include_think else None,
        'answer': '最终回答。',
        'instruction': '仅使用给定证据。',
        'scenario_context': '{"area": "test-area"}',
        'evidence': [graph, scenario],
        'status': DatasetStatus.NEEDS_REVIEW,
        'metadata': {
            'graph_scope': 'books-graph',
            'include_think': include_think,
            'output_mode': 'multi_turn',
        },
        'output_mode': 'multi_turn',
        'conversation': {
            'schema_version': CONVERSATION_SCHEMA_VERSION,
            'conversation_id': 'conversation-1',
            'mode': 'multi_turn',
            'scenario_id': 'scenario-1',
            'scenario_version': '3',
            'scenario_snapshot_id': 'scenario-1:3',
            'graph_scope': 'books-graph',
            'include_think': include_think,
            'clarification_enabled': False,
            'turns': turns,
        },
        'provenance': GenerationProvenance(
            graph_version='evidence-sha256:' + 'a' * 64,
            scenario_snapshot_id='scenario-1:3',
            model_id='test-model',
            prompt_version='question-v1;answer-v1',
            generator_version='multi-turn.v1',
            schema_version='dataset.sample.v3',
            generation_stages=stages,
        ),
    }


def _single_turn_values() -> dict[str, Any]:
    graph = _graph_evidence()
    return {
        'sample_id': 'single-1',
        'task_id': 'task-1',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'question': '单轮问题？',
        'think': '单轮推理。',
        'answer': '单轮回答。',
        'evidence': [graph],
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


def test_single_turn_sample_construction_remains_backward_compatible() -> None:
    sample = DatasetSample.model_validate(_single_turn_values())

    assert sample.output_mode.value == 'single_turn'
    assert sample.conversation is None
    validate_sample(sample)
    records = SftShareGptExporter.to_records([sample])
    assert [message['from'] for message in records[0]['conversations']] == ['human', 'gpt']

    restored = DatasetSample.model_validate_json(sample.model_dump_json())
    assert restored == sample


def test_multi_turn_conversation_round_trips_with_ordered_turns_and_evidence() -> None:
    sample = DatasetSample.model_validate(_sample_values())
    validate_sample(sample, require_approved=False)

    assert sample.output_mode.value == 'multi_turn'
    assert sample.conversation is not None
    assert sample.conversation.schema_version == CONVERSATION_SCHEMA_VERSION
    assert [turn.role.value for turn in sample.conversation.turns] == [
        'user',
        'assistant',
        'assistant',
    ]
    assert [turn.turn_index for turn in sample.conversation.turns] == [0, 1, 2]
    assert sample.conversation.turns[1].depends_on == [0]
    assert sample.conversation.turns[2].depends_on == [0, 1]
    assert sample.conversation.turns[0].evidence == sample.evidence
    assert sample.conversation.turns[1].evidence == sample.evidence
    assert sample.conversation.turns[2].evidence == sample.evidence
    assert sample.conversation.turns[1].answer_provenance is not None

    restored = DatasetSample.model_validate_json(sample.model_dump_json())
    assert restored == sample


def test_multi_turn_think_omission_and_required_think() -> None:
    omitted = DatasetSample.model_validate(_sample_values(include_think=False))
    validate_sample(omitted, require_approved=False)
    assert omitted.think is None
    assert omitted.conversation is not None
    assert all(turn.think is None for turn in omitted.conversation.turns)
    assert all(turn.think_provenance is None for turn in omitted.conversation.turns)

    leaked_values = _sample_values(include_think=False)
    leaked_values['think'] = '不应存在的思考。'
    with pytest.raises(ValidationError, match='think must be omitted'):
        DatasetSample.model_validate(leaked_values)

    leaked_turn = _sample_values(include_think=False)
    leaked_turn['conversation']['turns'][1]['think'] = '泄露思考。'
    with pytest.raises(ValidationError, match='think'):
        DatasetSample.model_validate(leaked_turn)

    missing = _sample_values()
    missing['conversation']['turns'][1]['think'] = None
    missing['conversation']['turns'][1]['think_provenance'] = None
    with pytest.raises(ValidationError, match='think is required'):
        DatasetSample.model_validate(missing)


@pytest.mark.parametrize(
    ('mutate', 'message'),
    [
        (
            lambda values: values['conversation'].__setitem__('turns', []),
            'at least 2 items',
        ),
        (
            lambda values: values['conversation']['turns'][0].__setitem__('question', '   '),
            'nonblank question',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('answer', '  '),
            'nonblank answer',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('turn_index', 5),
            'ordered',
        ),
        (
            lambda values: values['conversation']['turns'][2].__setitem__('turn_id', 'turn-1'),
            'unique',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('depends_on', []),
            'immediately preceding',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('depends_on', [2]),
            'earlier turns',
        ),
        (
            lambda values: values['conversation']['turns'][0].__setitem__('evidence', []),
            'evidence',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('evidence', []),
            'evidence',
        ),
        (
            lambda values: values['conversation']['turns'][0].__setitem__('answer', '越权'),
            'must not include',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__('question', '越权'),
            'must not include',
        ),
        (
            lambda values: values['conversation']['turns'][1].__setitem__(
                'answer_provenance', None
            ),
            'answer_provenance',
        ),
    ],
)
def test_malformed_or_empty_turns_are_rejected(mutate: Any, message: str) -> None:
    values = deepcopy(_sample_values())
    mutate(values)

    with pytest.raises(ValidationError, match=message):
        DatasetSample.model_validate(values)


def test_conversation_core_shape_is_validated() -> None:
    values = _sample_values()
    conversation = deepcopy(values['conversation'])

    conversation['schema_version'] = 'conversation.multi-turn.v999'
    with pytest.raises(ValidationError, match='schema_version'):
        DatasetConversation.model_validate(conversation)

    conversation = deepcopy(values['conversation'])
    conversation['mode'] = 'single_turn'
    with pytest.raises(ValidationError, match='mode'):
        DatasetConversation.model_validate(conversation)

    conversation = deepcopy(values['conversation'])
    conversation['turns'] = [conversation['turns'][0]]
    with pytest.raises(ValidationError, match='at least 2 items'):
        DatasetConversation.model_validate(conversation)

    conversation = deepcopy(values['conversation'])
    conversation['turns'][0], conversation['turns'][1] = (
        conversation['turns'][1],
        conversation['turns'][0],
    )
    with pytest.raises(ValidationError):
        DatasetConversation.model_validate(conversation)


def test_conversation_snapshot_graph_scope_and_sample_projection_must_match() -> None:
    values = _sample_values()
    values['conversation']['scenario_snapshot_id'] = 'scenario-1:999'
    with pytest.raises(ValidationError, match='scenario_snapshot_id'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['conversation']['scenario_version'] = '999'
    values['conversation']['scenario_snapshot_id'] = 'scenario-1:999'
    with pytest.raises(ValidationError, match='scenario version'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['conversation']['scenario_snapshot_id'] = 'other:3'
    with pytest.raises(ValidationError, match='scenario_snapshot_id'):
        DatasetConversation.model_validate(values['conversation'])

    values = _sample_values()
    values['metadata']['graph_scope'] = 'other-graph'
    with pytest.raises(ValidationError, match='graph_scope'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['metadata'].pop('graph_scope')
    with pytest.raises(ValidationError, match='graph_scope'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['provenance'] = values['provenance'].model_copy(
        update={'scenario_snapshot_id': 'scenario-1:999'}
    )
    with pytest.raises(ValidationError, match='scenario snapshot'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['metadata']['include_think'] = False
    with pytest.raises(ValidationError, match='include_think'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['answer'] = '与最终 assistant 回合不一致。'
    with pytest.raises(ValidationError, match='final assistant'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['question'] = '与初始 user 回合不一致。'
    with pytest.raises(ValidationError, match='initial user'):
        DatasetSample.model_validate(values)


def test_conversation_turn_evidence_must_match_declared_sample_evidence() -> None:
    values = _sample_values()
    values['conversation']['turns'][1]['evidence'] = [
        EvidenceRef(
            kind='document_chunk',
            source_id='books:book-2:0',
            document_id='book-2',
            page_start=2,
            page_end=2,
            excerpt='Undeclared evidence.',
        )
    ]
    with pytest.raises(ValidationError, match='declared sample evidence'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    altered = _graph_evidence().model_copy(update={'excerpt': 'Tampered evidence.'})
    values['conversation']['turns'][1]['evidence'] = [altered, _scenario_evidence()]
    with pytest.raises(ValidationError, match='declared sample evidence'):
        DatasetSample.model_validate(values)

    values = _sample_values()
    values['evidence'] = values['evidence'][:1]
    with pytest.raises(ValidationError, match='declared sample evidence'):
        DatasetSample.model_validate(values)


def test_multi_turn_sample_requires_matching_mode_and_conversation() -> None:
    values = _sample_values()
    values.pop('conversation')
    with pytest.raises(ValidationError, match='require a conversation'):
        DatasetSample.model_validate(values)

    values = _single_turn_values()
    values['output_mode'] = 'single_turn'
    values['conversation'] = _sample_values()['conversation']
    with pytest.raises(ValidationError, match='must not include a conversation'):
        DatasetSample.model_validate(values)


def test_clarification_switch_controls_extra_user_turns() -> None:
    values = _sample_values()
    values['conversation']['turns'] = [
        values['conversation']['turns'][0],
        values['conversation']['turns'][1],
        {
            'turn_index': 2,
            'turn_id': 'turn-2',
            'role': 'user',
            'question': '澄清问题？',
            'evidence': [_graph_evidence(), _scenario_evidence()],
            'depends_on': [0, 1],
        },
        {
            'turn_index': 3,
            'turn_id': 'turn-3',
            'role': 'assistant',
            'think': '澄清后的推理。',
            'answer': '澄清后的回答。',
            'evidence': [_graph_evidence(), _scenario_evidence()],
            'depends_on': [0, 1, 2],
            'think_provenance': _stage_provenance('think'),
            'answer_provenance': _stage_provenance('answer'),
        },
    ]
    values['answer'] = '澄清后的回答。'
    values['think'] = '澄清后的推理。'
    with pytest.raises(ValidationError, match='clarification_enabled'):
        DatasetSample.model_validate(values)

    values['conversation']['clarification_enabled'] = True
    valid = DatasetSample.model_validate(values)
    validate_sample(valid, require_approved=False)


def test_single_turn_exporters_reject_multi_turn_samples_explicitly() -> None:
    values = _sample_values()
    values['status'] = DatasetStatus.APPROVED
    sample = DatasetSample.model_validate(values)

    with pytest.raises(DatasetValidationError, match='multi-turn'):
        SftShareGptExporter.to_records([sample])
    with pytest.raises(DatasetValidationError, match='multi-turn'):
        training_content_projection(sample, format_name='alpaca', include_think=True)
