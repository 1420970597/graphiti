from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    ClarificationResponseSource,
    ClarificationTrigger,
    ClarificationTriggerKind,
    ClarificationTriggerPredicate,
    UserTurnSource,
    UserTurnSourceKind,
    clarification_context_update_for,
    evaluate_clarification_trigger,
)
from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    MAX_MULTI_TURN_CONFIG_BYTES,
    MAX_SIMULATED_TOOL_RESPONSE_BYTES,
    MAX_TOOL_CALL_ARGUMENTS_BYTES,
    MULTI_TURN_STEP_SCHEMA_VERSION,
    ConversationToolDefinition,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    GenerationProvenance,
    GenerationStageProvenance,
    MultiTurnStep,
    MultiTurnTool,
    SftAlpacaExporter,
    SftShareGptExporter,
    conversation_metadata_validation_errors,
    training_content_projection,
    validate_export_sample_limits,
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


def _clarification_context_update(
    source_kind: UserTurnSourceKind = UserTurnSourceKind.USER_PROVIDED,
) -> str:
    return clarification_context_update_for(
        trigger_id='clarify-scope',
        kind=ClarificationTriggerKind.MISSING_REQUIREMENT,
        pending_fields=['scope', 'time_window'],
        source_kind=source_kind,
    )


def _user_clarification_turn(message: str = '东区，时间范围两小时。') -> dict[str, Any]:
    return {
        'turn_index': 2,
        'turn_id': 'turn-2',
        'role': 'user',
        'question': message,
        'evidence': [_graph_evidence(), _scenario_evidence()],
        'depends_on': [0, 1],
        'clarification_trigger_id': 'clarify-scope',
        'user_source': {
            'kind': UserTurnSourceKind.USER_PROVIDED.value,
            'source_ref': 'operator:clarification-1',
            'note': '实际用户提供内容',
        },
        'clarification': {
            'schema_version': CLARIFICATION_CONTRACT_VERSION,
            'trigger_id': 'clarify-scope',
            'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
            'reason': '问题缺少明确的作用范围。',
            'pending_fields': ['scope', 'time_window'],
            'predicate': ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK.value,
            'field_path': '/initial_situation/scope',
            'context_update': _clarification_context_update(),
        },
    }


def _clarification_sample_values() -> dict[str, Any]:
    values = _sample_values()
    request_turn = values['conversation']['turns'][1]
    request_turn['clarification_trigger_id'] = 'clarify-scope'
    request_turn['answer'] = '请补充作用范围和时间范围？'
    values['conversation']['turns'] = [
        values['conversation']['turns'][0],
        request_turn,
        _user_clarification_turn(),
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
    values['conversation']['clarification_enabled'] = True
    values['metadata']['clarification_enabled'] = True
    return values


def _trigger_values(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        'trigger_id': 'clarify-scope',
        'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
        'reason': '问题缺少明确的作用范围。',
        'pending_fields': ['scope', 'time_window'],
        'predicate': ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK.value,
        'field_path': '/initial_situation/scope',
        'response': {
            'kind': UserTurnSourceKind.USER_PROVIDED.value,
            'source_ref': 'operator:clarification-1',
            'content': '东区，时间范围两小时。',
        },
    }
    values.update(overrides)
    return values


def test_clarification_switch_controls_extra_user_turns() -> None:
    values = _clarification_sample_values()
    values['conversation']['clarification_enabled'] = False
    with pytest.raises(ValidationError, match='clarification_enabled'):
        DatasetSample.model_validate(values)

    values['conversation']['clarification_enabled'] = True
    valid = DatasetSample.model_validate(values)
    validate_sample(valid, require_approved=False)
    assert valid.conversation is not None
    user_turn = valid.conversation.turns[2]
    assert user_turn.role.value == 'user'
    assert user_turn.user_source is not None
    assert user_turn.user_source.kind is UserTurnSourceKind.USER_PROVIDED
    assert user_turn.user_source.model_id is None
    assert user_turn.clarification is not None
    assert user_turn.clarification.pending_fields == ['scope', 'time_window']
    assert valid.conversation.turns[1].clarification_trigger_id == 'clarify-scope'


def test_default_conversation_without_clarification_fields_remains_unchanged() -> None:
    sample = DatasetSample.model_validate(_sample_values())
    assert sample.conversation is not None
    assert sample.conversation.clarification_enabled is False
    assert len(sample.conversation.turns) == 3
    assert all(turn.clarification is None for turn in sample.conversation.turns)
    assert all(turn.user_source is None for turn in sample.conversation.turns)
    assert all(turn.clarification_trigger_id is None for turn in sample.conversation.turns)


def test_clarification_trigger_contract_is_deterministic() -> None:
    missing = ClarificationTrigger.model_validate(_trigger_values())
    scenario = {'initial_situation': {'area': 'training-area'}, 'candidates': ['A', 'B']}
    missing_match = evaluate_clarification_trigger(
        missing, question='当前态势如何？', scenario_data=scenario
    )
    assert missing_match.matched is True
    assert missing_match.field_path == '/initial_situation/scope'

    present_scenario = {
        'initial_situation': {'scope': 'east', 'area': 'training-area'},
        'candidates': ['A', 'B'],
    }
    assert (
        evaluate_clarification_trigger(
            missing, question='当前态势如何？', scenario_data=present_scenario
        ).matched
        is False
    )
    blank_scenario = {'initial_situation': {'scope': '   '}}
    assert (
        evaluate_clarification_trigger(
            missing, question='当前态势如何？', scenario_data=blank_scenario
        ).matched
        is True
    )

    ambiguous = ClarificationTrigger.model_validate(
        {
            **_trigger_values(),
            'trigger_id': 'clarify-candidates',
            'kind': ClarificationTriggerKind.AMBIGUOUS_REQUIREMENT.value,
            'pending_fields': ['selected_candidate'],
            'predicate': (ClarificationTriggerPredicate.SCENARIO_FIELD_HAS_MULTIPLE_VALUES.value),
            'field_path': '/candidates',
        }
    )
    assert (
        evaluate_clarification_trigger(
            ambiguous, question='选择哪个候选？', scenario_data=scenario
        ).matched
        is True
    )
    assert (
        evaluate_clarification_trigger(
            ambiguous, question='选择哪个候选？', scenario_data={'candidates': ['A']}
        ).matched
        is False
    )

    confirmation = ClarificationTrigger.model_validate(
        {
            **_trigger_values(),
            'trigger_id': 'confirm-area',
            'kind': ClarificationTriggerKind.REQUIREMENT_CONFIRMATION.value,
            'pending_fields': ['area'],
            'predicate': ClarificationTriggerPredicate.SCENARIO_FIELD_PRESENT.value,
            'field_path': '/initial_situation/area',
        }
    )
    assert (
        evaluate_clarification_trigger(
            confirmation, question='确认区域？', scenario_data=scenario
        ).matched
        is True
    )
    assert (
        evaluate_clarification_trigger(
            confirmation, question='确认区域？', scenario_data={'initial_situation': {}}
        ).matched
        is False
    )

    question_trigger = ClarificationTrigger.model_validate(
        {
            **_trigger_values(),
            'trigger_id': 'clarify-question',
            'kind': ClarificationTriggerKind.AMBIGUOUS_REQUIREMENT.value,
            'pending_fields': ['time_window'],
            'predicate': ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY.value,
            'field_path': None,
            'match_terms': ['尽快', '近期'],
        }
    )
    question_match = evaluate_clarification_trigger(
        question_trigger,
        question='请  尽快给出当前态势判断。',
        scenario_data={},
    )
    assert question_match.matched is True
    assert question_match.matched_terms == ['尽快']
    assert (
        evaluate_clarification_trigger(
            question_trigger, question='请按两小时窗口判断。', scenario_data={}
        ).matched
        is False
    )


@pytest.mark.parametrize(
    ('values', 'message'),
    [
        (
            _trigger_values(kind=ClarificationTriggerKind.REQUIREMENT_CONFIRMATION.value),
            'not valid for kind',
        ),
        (
            _trigger_values(field_path=None),
            'requires field_path',
        ),
        (
            {
                **_trigger_values(),
                'predicate': ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY.value,
                'field_path': None,
                'match_terms': [],
            },
            'requires match_terms',
        ),
        (
            {
                **_trigger_values(),
                'predicate': ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY.value,
                'field_path': '/initial_situation/scope',
                'match_terms': ['尽快'],
            },
            'must not configure field_path',
        ),
        (
            {**_trigger_values(), 'pending_fields': []},
            'at least 1 item',
        ),
        (
            {
                **_trigger_values(),
                'response': {
                    'kind': UserTurnSourceKind.USER_PROVIDED.value,
                    'source_ref': 'operator:1',
                    'content': '   ',
                },
            },
            'requires nonblank content',
        ),
        (
            {
                **_trigger_values(),
                'response': {
                    'kind': UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR.value,
                    'source_ref': 'simulator:1',
                    'simulator_prompt': '模拟用户响应。',
                },
            },
            'simulator_prompt_version',
        ),
        (
            {
                **_trigger_values(),
                'response': {
                    'kind': UserTurnSourceKind.SCENARIO_FIELD.value,
                },
            },
            'requires scenario_field_path',
        ),
        (
            {
                **_trigger_values(),
                'response': {
                    'kind': UserTurnSourceKind.SCENARIO_FIELD.value,
                    'source_ref': 'scenario-field:redundant',
                    'scenario_field_path': '/initial_situation/area',
                },
            },
            'must not configure source_ref',
        ),
        (
            _trigger_values(field_path='/initial_situation/~2'),
            'invalid escape',
        ),
    ],
)
def test_invalid_clarification_trigger_contracts_are_rejected(
    values: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ClarificationTrigger.model_validate(values)


def test_user_turn_source_provenance_distinguishes_actual_from_simulated_content() -> None:
    user_provided = UserTurnSource(
        kind=UserTurnSourceKind.USER_PROVIDED,
        source_ref='operator:clarification-1',
    )
    assert user_provided.model_id is None
    with pytest.raises(ValidationError, match='must not claim model'):
        UserTurnSource(
            kind=UserTurnSourceKind.USER_PROVIDED,
            source_ref='operator:clarification-1',
            model_id='model-a',
            prompt_version='prompt-v1',
        )

    synthetic = UserTurnSource(
        kind=UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR,
        source_ref='simulator:fixture',
        model_id='test-model',
        prompt_version='clarification-simulator.v1.digest',
        parameters={'temperature': 0.2},
    )
    assert synthetic.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR
    with pytest.raises(ValidationError, match='require model_id and prompt_version'):
        UserTurnSource(
            kind=UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR,
            source_ref='simulator:fixture',
            model_id='test-model',
        )

    scenario_field = UserTurnSource(
        kind=UserTurnSourceKind.SCENARIO_FIELD,
        source_ref='scenario-field:scenario-1:3:abc',
        scenario_field_path='/initial_situation/area',
    )
    assert scenario_field.scenario_field_path == '/initial_situation/area'
    with pytest.raises(ValidationError, match='require scenario_field_path'):
        UserTurnSource(
            kind=UserTurnSourceKind.SCENARIO_FIELD,
            source_ref='scenario-field:missing',
        )
    with pytest.raises(ValidationError, match='must not claim model'):
        UserTurnSource(
            kind=UserTurnSourceKind.SCENARIO_FIELD,
            source_ref='scenario-field:scenario-1:3:abc',
            scenario_field_path='/initial_situation/area',
            model_id='test-model',
            prompt_version='prompt-v1',
        )

    response = ClarificationResponseSource.model_validate(
        {
            'kind': UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR.value,
            'source_ref': 'simulator:fixture',
            'simulator_prompt': '根据证据生成简短确认响应。',
            'simulator_prompt_version': 'clarification-simulator.v1',
        }
    )
    assert response.simulator_prompt_version == 'clarification-simulator.v1'
    scenario_response = ClarificationResponseSource.model_validate(
        {
            'kind': UserTurnSourceKind.SCENARIO_FIELD.value,
            'scenario_field_path': '/initial_situation/area',
        }
    )
    assert scenario_response.source_ref is None
    with pytest.raises(ValidationError, match='must not configure source_ref'):
        ClarificationResponseSource.model_validate(
            {
                'kind': UserTurnSourceKind.SCENARIO_FIELD.value,
                'source_ref': 'scenario-field:redundant',
                'scenario_field_path': '/initial_situation/area',
            }
        )
    with pytest.raises(ValidationError, match='requires source_ref'):
        ClarificationResponseSource.model_validate(
            {
                'kind': UserTurnSourceKind.USER_PROVIDED.value,
                'content': '用户提供内容。',
            }
        )
    with pytest.raises(ValidationError, match='requires source_ref'):
        ClarificationResponseSource.model_validate(
            {
                'kind': UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR.value,
                'simulator_prompt': '根据证据生成简短确认响应。',
                'simulator_prompt_version': 'clarification-simulator.v1',
            }
        )


@pytest.mark.parametrize(
    ('mutate', 'message'),
    [
        (
            lambda values: values['conversation']['turns'][2].pop('user_source'),
            'requires clarification, user_source and clarification_trigger_id',
        ),
        (
            lambda values: values['conversation']['turns'][2]['clarification'].__setitem__(
                'trigger_id', 'other-trigger'
            ),
            'trigger id must match',
        ),
        (
            lambda values: values['conversation']['turns'][2].__setitem__(
                'clarification_trigger_id', 'other-trigger'
            ),
            'trigger id must match clarification_trigger_id',
        ),
        (
            lambda values: values['conversation']['turns'][1].pop('clarification_trigger_id'),
            'must match the preceding assistant trigger',
        ),
        (
            lambda values: values['conversation']['turns'][0].__setitem__(
                'clarification_trigger_id', 'clarify-scope'
            ),
            'requires clarification, user_source and clarification_trigger_id',
        ),
        (
            lambda values: values['conversation']['turns'][2]['user_source'].__setitem__(
                'model_id', 'spoofed-model'
            ),
            'must not claim model',
        ),
        (
            lambda values: values['conversation']['turns'][2].__setitem__('clarification', None),
            'requires clarification, user_source and clarification_trigger_id',
        ),
        (
            lambda values: values['conversation']['turns'][2]['clarification'].__setitem__(
                'context_update', '篡改后的上下文更新。'
            ),
            'context_update must match its deterministic trigger and source',
        ),
    ],
)
def test_clarification_user_turn_requires_matching_request_and_source(
    mutate: Any, message: str
) -> None:
    values = _clarification_sample_values()
    mutate(values)
    with pytest.raises(ValidationError, match=message):
        DatasetSample.model_validate(values)


def test_clarification_turn_context_rejects_contradictory_kind_and_predicate() -> None:
    values = _clarification_sample_values()
    values['conversation']['turns'][2]['clarification']['kind'] = (
        ClarificationTriggerKind.REQUIREMENT_CONFIRMATION.value
    )
    values['conversation']['turns'][2]['clarification']['predicate'] = (
        ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK.value
    )
    with pytest.raises(ValidationError, match='not valid for kind'):
        DatasetConversation.model_validate(values['conversation'])


def test_synthetic_and_scenario_clarification_turns_validate_provenance() -> None:
    values = _clarification_sample_values()
    values['conversation']['turns'][2]['user_source'] = {
        'kind': UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR.value,
        'source_ref': 'simulator:fixture',
        'model_id': 'test-model',
        'prompt_version': 'clarification-simulator.v1.digest',
        'parameters': {'temperature': 0.2},
    }
    values['conversation']['turns'][2]['clarification']['context_update'] = (
        _clarification_context_update(UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR)
    )
    synthetic = DatasetSample.model_validate(values)
    assert synthetic.conversation is not None
    user_turn = synthetic.conversation.turns[2]
    assert user_turn.user_source is not None
    assert user_turn.user_source.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR
    assert user_turn.user_source.model_id == 'test-model'
    validate_sample(synthetic, require_approved=False)

    values = _clarification_sample_values()
    values['conversation']['turns'][2]['user_source'] = {
        'kind': UserTurnSourceKind.SCENARIO_FIELD.value,
        'source_ref': 'scenario-field:scenario-1:3:abc',
        'scenario_field_path': '/initial_situation/area',
    }
    values['conversation']['turns'][2]['clarification']['context_update'] = (
        _clarification_context_update(UserTurnSourceKind.SCENARIO_FIELD)
    )
    scenario_field = DatasetSample.model_validate(values)
    assert scenario_field.conversation is not None
    user_turn = scenario_field.conversation.turns[2]
    assert user_turn.user_source is not None
    assert user_turn.user_source.kind is UserTurnSourceKind.SCENARIO_FIELD
    assert user_turn.user_source.scenario_field_path == '/initial_situation/area'
    validate_sample(scenario_field, require_approved=False)


def test_turn_provenance_parameters_must_be_finite() -> None:
    values = _sample_values()
    values['conversation']['turns'][1]['answer_provenance']['parameters'] = {
        'temperature': float('nan')
    }
    sample = DatasetSample.model_validate(values)
    with pytest.raises(DatasetValidationError, match='non-finite'):
        validate_sample(sample, require_approved=False)


def test_multi_turn_export_support_is_explicit_per_format() -> None:
    values = _sample_values()
    values['status'] = DatasetStatus.APPROVED
    sample = DatasetSample.model_validate(values)

    sharegpt_records = SftShareGptExporter.to_records([sample])
    assert sharegpt_records[0]['metadata']['schema_version'] == 'sharegpt.multi-turn.v1'
    alpaca_records = SftAlpacaExporter.to_records([sample])
    assert alpaca_records[0]['metadata']['schema_version'] == 'alpaca.multi-turn.v1'
    alpaca_projection = training_content_projection(
        sample, format_name='alpaca', include_think=True
    )
    assert alpaca_projection == {
        key: alpaca_records[0][key] for key in ('instruction', 'input', 'output')
    }
    with pytest.raises(DatasetValidationError, match='multi-turn'):
        training_content_projection(sample, format_name='grpo', include_think=True)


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


def _tool_call_turn(*, index: int = 1, call_index: int = 0) -> dict[str, Any]:
    return {
        'turn_index': index,
        'turn_id': f'turn-{index}',
        'role': 'assistant',
        'think': '调用受控模拟工具。',
        'answer': None,
        'tool_calls': [
            {
                'tool_call_id': 'call-0',
                'tool_name': 'lookup',
                'schema_version': 'lookup.v1',
                'arguments': {'query': '实体甲', 'limit': 2},
                'call_index': call_index,
            }
        ],
        'evidence': [_graph_evidence(), _scenario_evidence()],
        'depends_on': list(range(index)),
        'think_provenance': _stage_provenance('think'),
        'answer_provenance': _stage_provenance('answer'),
    }


def _tool_result_turn(*, index: int = 2, call_index: int = 0) -> dict[str, Any]:
    return {
        'turn_index': index,
        'turn_id': f'turn-{index}',
        'role': 'tool',
        'content': '{"count": 1, "matches": ["实体甲命中"]}',
        'evidence': [_graph_evidence(), _scenario_evidence()],
        'depends_on': list(range(index)),
        'tool_call_id': 'call-0',
        'tool_name': 'lookup',
        'schema_version': 'lookup.v1',
        'call_index': call_index,
        'tool_result_source': {
            'kind': 'controlled_simulation',
            'source_ref': 'fixture:lookup-1',
            'note': '受控离线模拟',
        },
    }


def _final_assistant_turn(*, index: int) -> dict[str, Any]:
    return {
        'turn_index': index,
        'turn_id': f'turn-{index}',
        'role': 'assistant',
        'think': '最终推理。',
        'answer': '最终回答。',
        'evidence': [_graph_evidence(), _scenario_evidence()],
        'depends_on': list(range(index)),
        'think_provenance': _stage_provenance('think'),
        'answer_provenance': _stage_provenance('answer'),
    }


def _sync_conversation_metadata(values: dict[str, Any]) -> None:
    conversation = values['conversation']
    metadata = values['metadata']
    tools = conversation.get('tools') or []
    steps = conversation.get('steps') or []
    if tools:
        metadata['multi_turn_tool_schemas'] = [
            ConversationToolDefinition.model_validate(item).model_dump(mode='json')
            for item in tools
        ]
    else:
        metadata.pop('multi_turn_tool_schemas', None)
    if steps:
        metadata['multi_turn_step_schema_version'] = MULTI_TURN_STEP_SCHEMA_VERSION
        metadata['multi_turn_steps'] = [
            MultiTurnStep.model_validate(item).model_dump(mode='json') for item in steps
        ]
    else:
        metadata.pop('multi_turn_step_schema_version', None)
        metadata.pop('multi_turn_steps', None)
    for field_name in ('decision_chain_id', 'decision_chain_version', 'scenario_chain_pair_id'):
        if conversation.get(field_name) is not None:
            metadata[field_name] = conversation[field_name]
        else:
            metadata.pop(field_name, None)


def _tool_conversation_values() -> dict[str, Any]:
    values = _sample_values()
    initial = values['conversation']['turns'][0]
    values['conversation']['tools'] = [_tool_definition()]
    values['conversation']['turns'] = [
        initial,
        _tool_call_turn(index=1),
        _tool_result_turn(index=2),
        _final_assistant_turn(index=3),
    ]
    _sync_conversation_metadata(values)
    return values


def test_structured_tool_call_and_result_round_trip_with_source_and_schemas() -> None:
    values = _tool_conversation_values()
    sample = DatasetSample.model_validate(values)
    validate_sample(sample, require_approved=False)
    conversation = sample.conversation
    assert conversation is not None
    call_turn, result_turn = conversation.turns[1], conversation.turns[2]
    assert call_turn.answer is None
    assert call_turn.tool_calls[0].arguments == {'query': '实体甲', 'limit': 2}
    assert result_turn.tool_result_source is not None
    assert result_turn.tool_result_source.kind.value == 'controlled_simulation'

    restored = DatasetSample.model_validate_json(sample.model_dump_json())
    assert restored == sample


def test_tool_call_requires_complete_ordered_pair_and_declared_schema() -> None:
    values = _tool_conversation_values()
    values['conversation']['turns'] = [
        values['conversation']['turns'][0],
        values['conversation']['turns'][1],
        values['conversation']['turns'][3],
    ]
    values['conversation']['turns'][2] = {
        **values['conversation']['turns'][2],
        'turn_index': 2,
        'turn_id': 'turn-2',
        'depends_on': [0, 1],
    }
    values['conversation']['turns'][2]['depends_on'] = [0, 1]
    with pytest.raises(ValidationError, match='no matching tool result'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][1]['tool_calls'][0]['tool_name'] = 'missing'
    values['conversation']['turns'][2]['tool_name'] = 'missing'
    with pytest.raises(ValidationError, match='unknown tool'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][1]['tool_calls'][0]['schema_version'] = 'lookup.v2'
    with pytest.raises(ValidationError, match='schema_version'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][1]['tool_calls'][0]['arguments'] = {'query': 1, 'x': True}
    with pytest.raises(ValidationError, match='type must be string|unexpected field'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2]['content'] = '{"count": 1, "matches": [1]}'
    with pytest.raises(ValidationError, match='type must be string'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2]['content'] = 'not json'
    with pytest.raises(ValidationError, match='valid JSON'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2]['call_index'] = 1
    values['conversation']['turns'][1]['tool_calls'][0]['call_index'] = 1
    with pytest.raises(ValidationError, match='contiguous call_index'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2].pop('tool_result_source')
    with pytest.raises(ValidationError, match='result source'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2]['tool_call_id'] = 'call-other'
    with pytest.raises(ValidationError, match='match its preceding'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['turns'][2]['content'] = '{"matches": ["x"], "count": -1}'
    with pytest.raises(ValidationError, match='below minimum|above maximum|unexpected|type'):
        DatasetSample.model_validate(values)


def test_tool_turn_must_not_appear_before_or_without_call() -> None:
    values = _tool_conversation_values()
    turns = values['conversation']['turns']
    turns[1], turns[2] = turns[2], turns[1]
    for position, turn in enumerate(turns):
        turn['turn_index'] = position
        turn['turn_id'] = f'turn-{position}'
        turn['depends_on'] = list(range(position))
    with pytest.raises(ValidationError, match='tool turn|tool result fields|nonblank answer'):
        DatasetSample.model_validate(values)


def test_configured_system_turn_and_decision_chain_steps_are_preserved() -> None:
    values = _tool_conversation_values()
    values['conversation']['decision_chain_id'] = 'chain-1'
    values['conversation']['decision_chain_version'] = 2
    values['conversation']['scenario_chain_pair_id'] = 'pair-1'
    values['metadata']['decision_chain_id'] = 'chain-1'
    values['metadata']['decision_chain_version'] = 2
    values['metadata']['scenario_chain_pair_id'] = 'pair-1'
    values['conversation']['steps'] = [
        {
            'step_id': 'system',
            'kind': 'system',
            'purpose': '设定输出边界。',
            'system_content': '仅依据给定证据回答。',
            'decision_chain_step_ids': ['step-1'],
        },
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'lookup',
            'decision_chain_step_ids': ['step-2'],
        },
        {
            'step_id': 'final',
            'kind': 'assistant',
            'purpose': '给出最终回答。',
            'decision_chain_step_ids': ['step-3'],
        },
    ]
    turns = values['conversation']['turns']
    turns[1]['step_id'] = 'lookup-step'
    turns[1]['decision_chain_step_ids'] = ['step-2']
    turns[1]['tool_calls'][0]['step_id'] = 'lookup-step'
    turns[1]['tool_calls'][0]['decision_chain_step_ids'] = ['step-2']
    turns[2]['step_id'] = 'lookup-step'
    turns[2]['decision_chain_step_ids'] = ['step-2']
    turns[3]['step_id'] = 'final'
    turns[3]['decision_chain_step_ids'] = ['step-3']
    for index, turn in enumerate(turns):
        turn['turn_index'] = index + 1
        turn['turn_id'] = f'turn-{index + 1}'
        turn['depends_on'] = list(range(index + 1))
    turns.insert(
        0,
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'system',
            'content': '仅依据给定证据回答。',
            'evidence': [_scenario_evidence()],
            'depends_on': [],
            'step_id': 'system',
            'decision_chain_step_ids': ['step-1'],
        },
    )
    _sync_conversation_metadata(values)
    sample = DatasetSample.model_validate(values)
    validate_sample(sample, require_approved=False)
    conversation = sample.conversation
    assert conversation is not None
    assert conversation.decision_chain_id == 'chain-1'
    assert conversation.decision_chain_version == 2
    assert conversation.turns[0].decision_chain_step_ids == ['step-1']
    assert conversation.turns[2].step_id == 'lookup-step'
    assert conversation.turns[2].tool_calls[0].decision_chain_step_ids == ['step-2']

    unpaired = deepcopy(values)
    unpaired['conversation'].pop('decision_chain_version')
    with pytest.raises(ValidationError, match='decision_chain_version'):
        DatasetSample.model_validate(unpaired)

    extra_step = deepcopy(values)
    extra_step['conversation']['turns'][0]['decision_chain_step_ids'] = ['step-x']
    with pytest.raises(ValidationError, match='decision chain steps'):
        DatasetSample.model_validate(extra_step)


def test_tool_result_evidence_must_stay_bound_to_declared_snapshot_evidence() -> None:
    values = _tool_conversation_values()
    values['conversation']['turns'][2]['evidence'] = [
        EvidenceRef(
            kind='scenario_field',
            source_id='scenario-field:other-snapshot:3:area',
            field_path='/initial_situation/area',
            excerpt='"other-area"',
        )
    ]
    with pytest.raises(ValidationError, match='declared sample evidence'):
        DatasetSample.model_validate(values)

    values = _tool_conversation_values()
    values['conversation']['scenario_snapshot_id'] = 'scenario-1:999'
    with pytest.raises(ValidationError, match='scenario_snapshot_id'):
        DatasetSample.model_validate(values)


def test_reordered_tool_call_results_are_rejected() -> None:
    values = _tool_conversation_values()
    initial = values['conversation']['turns'][0]
    final = _final_assistant_turn(index=4)
    call_turn = {
        **_tool_call_turn(index=1),
        'tool_calls': [
            {
                'tool_call_id': 'call-0',
                'tool_name': 'lookup',
                'schema_version': 'lookup.v1',
                'arguments': {'query': '实体甲'},
                'call_index': 0,
            },
            {
                'tool_call_id': 'call-1',
                'tool_name': 'lookup',
                'schema_version': 'lookup.v1',
                'arguments': {'query': '实体乙'},
                'call_index': 1,
            },
        ],
    }
    result_zero = _tool_result_turn(index=2)
    result_one = {
        **_tool_result_turn(index=3),
        'tool_call_id': 'call-1',
        'call_index': 1,
    }
    values['conversation']['turns'] = [
        initial,
        call_turn,
        {**result_one, 'turn_index': 2, 'turn_id': 'turn-2', 'depends_on': [0, 1]},
        {**result_zero, 'turn_index': 3, 'turn_id': 'turn-3', 'depends_on': [0, 1, 2]},
        final,
    ]
    with pytest.raises(ValidationError, match='match its preceding assistant tool call'):
        DatasetSample.model_validate(values)

    values['conversation']['turns'] = [
        initial,
        call_turn,
        result_zero,
        result_one,
        final,
    ]
    valid = DatasetSample.model_validate(values)
    validate_sample(valid, require_approved=False)
    assert [turn.call_index for turn in valid.conversation.turns[2:4]] == [0, 1]


def test_tool_schema_definition_rejects_unsupported_keywords() -> None:
    values = _tool_conversation_values()
    values['conversation']['tools'][0]['parameters_schema']['patternProperties'] = {}
    with pytest.raises(ValidationError, match='unsupported tool schema keyword'):
        DatasetSample.model_validate(values)


def _configured_tool_values() -> dict[str, Any]:
    values = _tool_conversation_values()
    values['conversation']['steps'] = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'lookup',
            'decision_chain_step_ids': ['chain-step-2'],
        },
        {
            'step_id': 'final',
            'kind': 'assistant',
            'purpose': '给出最终回答。',
        },
    ]
    values['conversation']['turns'][1]['step_id'] = 'lookup-step'
    values['conversation']['turns'][1]['decision_chain_step_ids'] = ['chain-step-2']
    values['conversation']['turns'][1]['tool_calls'][0]['step_id'] = 'lookup-step'
    values['conversation']['turns'][1]['tool_calls'][0]['decision_chain_step_ids'] = [
        'chain-step-2'
    ]
    values['conversation']['turns'][2]['step_id'] = 'lookup-step'
    values['conversation']['turns'][2]['decision_chain_step_ids'] = ['chain-step-2']
    values['conversation']['turns'][3]['step_id'] = 'final'
    _sync_conversation_metadata(values)
    return values


@pytest.mark.parametrize(
    ('mutate', 'message'),
    [
        (
            lambda values: values['conversation']['turns'][1]['tool_calls'][0].__setitem__(
                'step_id', 'other-step'
            ),
            'step_id',
        ),
        (
            lambda values: values['conversation']['turns'][1]['tool_calls'][0].__setitem__(
                'decision_chain_step_ids', ['other-chain-step']
            ),
            'decision_chain_step_ids',
        ),
        (
            lambda values: (
                values['conversation']['turns'][1].__setitem__(
                    'decision_chain_step_ids', ['other-chain-step']
                ),
                values['conversation']['turns'][1]['tool_calls'][0].__setitem__(
                    'decision_chain_step_ids', ['other-chain-step']
                ),
                values['conversation']['turns'][2].__setitem__(
                    'decision_chain_step_ids', ['other-chain-step']
                ),
            ),
            'match its step config',
        ),
        (
            lambda values: values['conversation']['steps'][0].__setitem__(
                'tool_arguments', {'query': '实体甲'}
            ),
            'arguments do not match',
        ),
        (
            lambda values: values['conversation']['turns'][2].__setitem__('step_id', 'final'),
            'tool turn step_id',
        ),
    ],
)
def test_tool_calls_bind_turn_step_arguments_and_result_chain(mutate: Any, message: str) -> None:
    values = _configured_tool_values()
    sample = DatasetSample.model_validate(values)
    validate_sample(sample, require_approved=False)
    mutate(values)
    _sync_conversation_metadata(values)
    with pytest.raises(ValidationError, match=message):
        DatasetSample.model_validate(values)


def test_configured_tool_name_must_match_step() -> None:
    values = _configured_tool_values()
    other_tool = deepcopy(_tool_definition())
    other_tool['name'] = 'lookup-other'
    values['conversation']['tools'].append(other_tool)
    values['conversation']['steps'][0]['tool_name'] = 'lookup-other'
    _sync_conversation_metadata(values)
    with pytest.raises(ValidationError, match='tool_name does not match'):
        DatasetSample.model_validate(values)


def test_persisted_multi_turn_metadata_drift_is_rejected() -> None:
    values = _configured_tool_values()
    sample = DatasetSample.model_validate(values)
    assert conversation_metadata_validation_errors(sample) == []
    validate_export_sample_limits(sample)

    missing_schema = _configured_tool_values()
    missing_schema['metadata'].pop('multi_turn_step_schema_version')
    with pytest.raises(ValidationError, match='multi_turn_step_schema_version'):
        DatasetSample.model_validate(missing_schema)
    sample_missing_schema = sample.model_copy(update={'metadata': missing_schema['metadata']})
    assert 'multi_turn_step_schema_version' in '; '.join(
        conversation_metadata_validation_errors(sample_missing_schema)
    )

    wrong_schema = _configured_tool_values()
    wrong_schema['metadata']['multi_turn_step_schema_version'] = 'multi-turn-step.v999'
    with pytest.raises(ValidationError, match='multi_turn_step_schema_version'):
        DatasetSample.model_validate(wrong_schema)

    step_drift = _configured_tool_values()
    step_drift['metadata']['multi_turn_steps'][0]['purpose'] = 'drifted purpose'
    with pytest.raises(ValidationError, match='multi_turn_steps metadata must match'):
        DatasetSample.model_validate(step_drift)
    assert 'multi_turn_steps metadata must match' in '; '.join(
        conversation_metadata_validation_errors(
            sample.model_copy(update={'metadata': step_drift['metadata']})
        )
    )

    step_args_drift = _configured_tool_values()
    step_args_drift['metadata']['multi_turn_steps'][0]['tool_arguments'] = {'query': 'drift'}
    with pytest.raises(ValidationError, match='multi_turn_steps metadata must match'):
        DatasetSample.model_validate(step_args_drift)

    tool_drift = _configured_tool_values()
    tool_drift['metadata']['multi_turn_tool_schemas'][0]['parameters_schema']['properties'][
        'query'
    ]['type'] = 'integer'
    with pytest.raises(ValidationError, match='multi_turn_tool_schemas metadata must match'):
        DatasetSample.model_validate(tool_drift)

    missing_tool_metadata = _configured_tool_values()
    missing_tool_metadata['metadata'].pop('multi_turn_tool_schemas')
    with pytest.raises(ValidationError, match='multi_turn_tool_schemas metadata must match'):
        DatasetSample.model_validate(missing_tool_metadata)

    chain_drift = _configured_tool_values()
    chain_drift['conversation']['decision_chain_id'] = 'chain-1'
    chain_drift['conversation']['decision_chain_version'] = 2
    chain_drift['conversation']['scenario_chain_pair_id'] = 'pair-1'
    chain_drift['metadata'].update(
        {'decision_chain_id': 'chain-other', 'decision_chain_version': 2}
    )
    with pytest.raises(ValidationError, match='decision_chain_id'):
        DatasetSample.model_validate(chain_drift)

    missing_chain_metadata = _configured_tool_values()
    missing_chain_metadata['conversation']['decision_chain_id'] = 'chain-1'
    missing_chain_metadata['conversation']['decision_chain_version'] = 2
    with pytest.raises(ValidationError, match='decision_chain_id'):
        DatasetSample.model_validate(missing_chain_metadata)

    schema_version_drift = _configured_tool_values()
    schema_version_drift['metadata']['conversation_schema_version'] = 'conversation.multi-turn.v0'
    with pytest.raises(ValidationError, match='conversation_schema_version'):
        DatasetSample.model_validate(schema_version_drift)

    assistant_count_drift = _configured_tool_values()
    assistant_count_drift['metadata']['multi_turn_assistant_turns'] = 9
    with pytest.raises(ValidationError, match='multi_turn_assistant_turns'):
        DatasetSample.model_validate(assistant_count_drift)


def test_configured_step_evidence_requirement_enforces_true_and_allows_false() -> None:
    values = _configured_tool_values()
    values['conversation']['turns'][3]['evidence'] = []
    with pytest.raises(ValidationError, match='requires at least one evidence reference'):
        DatasetSample.model_validate(values)

    false_values = _configured_tool_values()
    false_values['conversation']['steps'][1]['evidence_required'] = False
    false_values['conversation']['steps'][1]['available_context'] = ['question']
    _sync_conversation_metadata(false_values)
    false_values['conversation']['turns'][3]['evidence'] = []
    sample = DatasetSample.model_validate(false_values)
    validate_sample(sample, require_approved=False)
    assert sample.conversation is not None
    assert sample.conversation.turns[3].evidence == []

    system_values = _configured_tool_values()
    system_values['conversation']['steps'].insert(
        0,
        {
            'step_id': 'system-boundary',
            'kind': 'system',
            'purpose': '声明证据边界。',
            'system_content': '仅依据给定证据回答。',
        },
    )
    system_values['conversation']['turns'].insert(
        0,
        {
            'role': 'system',
            'content': '仅依据给定证据回答。',
            'evidence': [],
            'step_id': 'system-boundary',
        },
    )
    for index, turn in enumerate(system_values['conversation']['turns']):
        turn['turn_index'] = index
        turn['turn_id'] = f'turn-{index}'
        turn['depends_on'] = list(range(index))
    _sync_conversation_metadata(system_values)
    with pytest.raises(ValidationError, match='configured step .system-boundary. requires'):
        DatasetSample.model_validate(system_values)


def test_step_evidence_required_must_not_contradict_available_context() -> None:
    with pytest.raises(ValidationError, match='available_context'):
        MultiTurnStep.model_validate(
            {
                'step_id': 'final',
                'kind': 'assistant',
                'purpose': '给出最终回答。',
                'available_context': ['question'],
                'evidence_required': True,
            }
        )
    step = MultiTurnStep.model_validate(
        {
            'step_id': 'final',
            'kind': 'assistant',
            'purpose': '给出最终回答。',
            'available_context': ['question'],
            'evidence_required': False,
        }
    )
    assert step.evidence_required is False


def test_multi_turn_model_bounds_match_export_limits() -> None:
    values = _configured_tool_values()
    oversized_args = deepcopy(values)
    oversized_args['conversation']['turns'][1]['tool_calls'][0]['arguments'] = {
        'query': 'x' * (MAX_TOOL_CALL_ARGUMENTS_BYTES + 1)
    }
    with pytest.raises(ValidationError, match='tool call arguments exceed'):
        DatasetSample.model_validate(oversized_args)

    oversized_result = deepcopy(values)
    oversized_result['conversation']['turns'][2]['content'] = (
        '"' + 'x' * (MAX_SIMULATED_TOOL_RESPONSE_BYTES + 1) + '"'
    )
    with pytest.raises(ValidationError, match='simulated response size'):
        DatasetSample.model_validate(oversized_result)

    oversized_tool = _tool_definition()
    oversized_tool['simulated_response'] = {
        'matches': ['x' * (MAX_SIMULATED_TOOL_RESPONSE_BYTES + 1)],
        'count': 1,
    }
    oversized_tool['response_source'] = {
        'kind': 'controlled_simulation',
        'source_ref': 'fixture:oversized',
    }
    with pytest.raises(ValidationError, match='simulated_response exceeds'):
        MultiTurnTool.model_validate(oversized_tool)

    oversized_config = deepcopy(values)
    for index in range(6):
        tool = _tool_definition()
        tool['name'] = f'lookup-{index}'
        tool['description'] = 'x' * 2_000
        tool['parameters_schema']['description'] = 'x' * 50_000
        oversized_config['conversation']['tools'].append(tool)
    with pytest.raises(ValidationError, match='configuration size'):
        DatasetSample.model_validate(oversized_config)
    assert MAX_MULTI_TURN_CONFIG_BYTES == 256 * 1024

    oversized_step = _configured_tool_values()
    oversized_step['conversation']['steps'][1]['purpose'] = 'x' * 2_001
    with pytest.raises(ValidationError):
        DatasetSample.model_validate(oversized_step)
