import copy
import json
from typing import Any, Literal

import pytest

import business_core.datasets as datasets_module
from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    ClarificationTriggerKind,
    ClarificationTriggerPredicate,
    UserTurnSourceKind,
    clarification_context_update_for,
)
from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    DatasetConversation,
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
)
from business_core.documents import EvidenceRef
from business_core.multiturn_validation import (
    CLARIFICATION_RESPONSE_SOURCES,
    SUPPORTED_SCHEMA_VERSIONS,
    TOOL_RESULT_PROVENANCE_ORIGINS,
    MultiTurnValidationError,
    read_multi_turn_jsonl,
    serialize_multi_turn_jsonl,
    validate_clarification_switch,
    validate_conversation,
    validate_multi_turn,
    validate_multi_turn_conversation,
    validate_multi_turn_export,
    validate_response_provenance,
    validate_scenario_snapshot,
    validate_tool_calls,
    validate_tool_pairing,
    validate_turn_export,
    validate_turn_sequence,
    validate_turns,
)


def _evidence() -> list[dict[str, Any]]:
    return [
        {
            'kind': 'document_chunk',
            'source_id': 'books:book-1:0',
            'document_id': 'book-1',
            'page_start': 1,
            'page_end': 1,
            'excerpt': 'Evidence text.',
        },
        {
            'kind': 'scenario_field',
            'source_id': 'scenario-scenario-1:3:area',
            'field_path': 'area',
            'excerpt': 'test-area',
        },
    ]


def _stage(kind: str) -> dict[str, Any]:
    return {
        'model_id': 'test-model',
        'prompt_version': f'{kind}-v1.digest',
        'parameters': {'temperature': 0.2},
    }


def _base_turns(*, include_think: bool = True) -> list[dict[str, Any]]:
    evidence = _evidence()
    return [
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'user',
            'question': '初始问题？',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [],
        },
        {
            'turn_index': 1,
            'turn_id': 'turn-1',
            'role': 'assistant',
            'think': '中间推理。' if include_think else None,
            'answer': '中间回应。',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0],
            'think_provenance': _stage('think') if include_think else None,
            'answer_provenance': _stage('answer'),
        },
        {
            'turn_index': 2,
            'turn_id': 'turn-2',
            'role': 'assistant',
            'think': '最终推理。' if include_think else None,
            'answer': '最终回答。',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0, 1],
            'think_provenance': _stage('think') if include_think else None,
            'answer_provenance': _stage('answer'),
        },
    ]


def _conversation(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'schema_version': CONVERSATION_SCHEMA_VERSION,
        'conversation_id': 'conversation-1',
        'mode': 'multi_turn',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'scenario_snapshot_id': 'scenario-1:3',
        'graph_scope': 'books-graph',
        'include_think': True,
        'clarification_enabled': False,
        'turns': _base_turns(),
    }
    payload.update(overrides)
    return payload


def _approved(**overrides: Any) -> dict[str, Any]:
    payload = _conversation(**overrides)
    payload.setdefault('status', 'approved')
    return payload


def _tool_schema(
    *, parameters: dict[str, Any] | None = None, response: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        'name': 'search',
        'parameters': parameters
        if parameters is not None
        else {
            'type': 'object',
            'properties': {
                'q': {'type': 'string'},
                'mode': {'type': 'string', 'enum': ['fast', 'slow']},
            },
            'required': ['q'],
            'additionalProperties': False,
        },
        'response': response
        if response is not None
        else {
            'type': 'object',
            'properties': {'r': {'type': 'string'}},
            'required': ['r'],
            'additionalProperties': False,
        },
    }


def _tool_turns(
    *,
    calls: list[dict[str, Any]] | None = None,
    results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    evidence = _evidence()
    calls = (
        calls
        if calls is not None
        else [{'id': 'call-1', 'name': 'search', 'arguments': {'q': 'term'}}]
    )
    results = (
        results
        if results is not None
        else [
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": "result"}',
                'provenance': {'origin': 'approved_read_only_source'},
            }
        ]
    )
    turns: list[dict[str, Any]] = [
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'user',
            'question': '初始问题？',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [],
        },
        {
            'turn_index': 1,
            'turn_id': 'turn-1',
            'role': 'assistant',
            'think': '中间推理。',
            'answer': '准备查询。',
            'tool_calls': calls,
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0],
            'think_provenance': _stage('think'),
            'answer_provenance': _stage('answer'),
        },
    ]
    next_index = 2
    for result in results:
        turns.append(
            {
                'turn_index': next_index,
                'turn_id': f'turn-{next_index}',
                **copy.deepcopy(result),
                'evidence': copy.deepcopy(evidence),
                'depends_on': [next_index - 1],
            }
        )
        next_index += 1
    turns.append(
        {
            'turn_index': next_index,
            'turn_id': f'turn-{next_index}',
            'role': 'assistant',
            'think': '最终推理。',
            'answer': '最终回答。',
            'evidence': copy.deepcopy(evidence),
            'depends_on': list(range(next_index)),
            'think_provenance': _stage('think'),
            'answer_provenance': _stage('answer'),
        }
    )
    return turns


def _tool_conversation(
    *,
    tools: list[dict[str, Any]] | None = None,
    turns: list[dict[str, Any]] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload = _approved(
        tools=tools if tools is not None else [_tool_schema()],
        turns=turns if turns is not None else _tool_turns(),
        **overrides,
    )
    return payload


def _base_sample(conversation: dict[str, Any], *, status: DatasetStatus = DatasetStatus.APPROVED):
    turns = conversation['turns']
    user_turns = [turn for turn in turns if turn['role'] == 'user']
    final_turn = turns[-1]
    include_think = conversation['include_think']
    stages: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance] = {
        'question': GenerationStageProvenance(**_stage('question')),
        'answer': GenerationStageProvenance(**_stage('answer')),
    }
    if include_think:
        stages['think'] = GenerationStageProvenance(**_stage('think'))
    evidence = [EvidenceRef.model_validate(item) for item in _evidence()]
    return DatasetSample.model_validate(
        {
            'sample_id': 'sample-1',
            'task_id': 'task-1',
            'scenario_id': conversation['scenario_id'],
            'scenario_version': conversation['scenario_version'],
            'question': user_turns[0]['question'],
            'think': final_turn.get('think') if include_think else None,
            'answer': final_turn['answer'],
            'instruction': '仅使用给定证据。',
            'scenario_context': '{"area": "test-area"}',
            'evidence': evidence,
            'status': status,
            'metadata': {
                'graph_scope': conversation['graph_scope'],
                'include_think': include_think,
                'output_mode': 'multi_turn',
            },
            'output_mode': 'multi_turn',
            'conversation': conversation,
            'provenance': GenerationProvenance(
                graph_version='evidence-sha256:' + 'a' * 64,
                scenario_snapshot_id=conversation['scenario_snapshot_id'],
                model_id='test-model',
                prompt_version='question-v1;answer-v1',
                generator_version='multi-turn.v1',
                schema_version='dataset.sample.v3',
                generation_stages=stages,
            ),
        }
    )


def test_base_contract_conversation_validation_roundtrip():
    conversation = _conversation()
    base_model = DatasetConversation.model_validate(conversation)
    assert base_model.conversation_id == 'conversation-1'

    conv = validate_multi_turn_conversation(conversation, require_approved=False)
    assert conv.schema_version == CONVERSATION_SCHEMA_VERSION
    assert conv.conversation_id == 'conversation-1'
    assert conv.mode.value == 'multi_turn'
    assert conv.scenario_id == 'scenario-1'
    assert conv.graph_scope == 'books-graph'
    assert conv.include_think is True
    assert [turn.turn_id for turn in conv.turns] == ['turn-0', 'turn-1', 'turn-2']
    assert conv.turns[0].question == '初始问题？'
    assert conv.turns[-1].answer == '最终回答。'
    assert conv.turns[1].depends_on == [0]
    assert conv.turns[1].answer_provenance is not None

    content = serialize_multi_turn_jsonl([conversation], require_approved=False)
    records = read_multi_turn_jsonl(content, require_approved=False)
    assert len(records) == 1
    assert 'status' not in records[0]
    assert 'tools' not in records[0]
    normalized_base = DatasetConversation.model_validate(records[0])
    assert normalized_base.model_dump(mode='json', exclude_none=True) == base_model.model_dump(
        mode='json', exclude_none=True
    )

    approved_sample = _base_sample(conversation)
    approved_content = serialize_multi_turn_jsonl([approved_sample])
    approved_records = read_multi_turn_jsonl(approved_content)
    assert approved_records[0]['status'] == 'approved'
    assert approved_records[0]['conversation_id'] == conversation['conversation_id']
    assert approved_records[0]['turns'][1].get('question') is None
    assert approved_records[0]['turns'][1]['answer'] == '中间回应。'
    assert approved_records[0]['turns'][1]['think'] == '中间推理。'
    assert approved_records[0]['turns'][1]['depends_on'] == [0]
    assert approved_records[0]['turns'][1]['answer_provenance'] == _stage('answer')


def test_contract_rejects_noncolliding_schema_and_contract_errors():
    assert SUPPORTED_SCHEMA_VERSIONS == (CONVERSATION_SCHEMA_VERSION,)
    for bogus in (
        'multiturn.v1',
        'conversation.multi-turn.v999',
        'my-turn-schema.v1',
        'turnish.v1',
    ):
        with pytest.raises(MultiTurnValidationError, match='schema_version'):
            validate_multi_turn_conversation(
                _approved(schema_version=bogus), require_approved=False
            )
    conv = validate_multi_turn_conversation(
        _approved(schema_version='custom.v1'),
        allowed_schema_versions=('custom.v1',),
        require_approved=False,
    )
    assert conv.schema_version == 'custom.v1'

    with pytest.raises(MultiTurnValidationError, match='scenario_snapshot_id must match'):
        validate_multi_turn_conversation(
            _approved(scenario_snapshot_id='other:3'), require_approved=False
        )
    with pytest.raises(MultiTurnValidationError, match='graph_scope'):
        validate_multi_turn_conversation(_approved(graph_scope='   '), require_approved=False)
    with pytest.raises(MultiTurnValidationError, match='mode must be multi_turn'):
        validate_multi_turn_conversation(_approved(mode='single_turn'), require_approved=False)

    bad_turns = _base_turns()
    bad_turns[2]['turn_index'] = 3
    with pytest.raises(MultiTurnValidationError, match='contiguous turn_index'):
        validate_multi_turn_conversation(_approved(turns=bad_turns), require_approved=False)

    bad_ids = _base_turns()
    bad_ids[2]['turn_id'] = 'turn-1'
    with pytest.raises(MultiTurnValidationError, match='turn ids must be unique'):
        validate_multi_turn_conversation(_approved(turns=bad_ids), require_approved=False)

    bad_deps = _base_turns()
    bad_deps[2]['depends_on'] = [0]
    with pytest.raises(MultiTurnValidationError, match='immediately preceding turn'):
        validate_multi_turn_conversation(_approved(turns=bad_deps), require_approved=False)

    missing_think = _base_turns(include_think=False)
    with pytest.raises(MultiTurnValidationError, match='think is required'):
        validate_multi_turn_conversation(_approved(turns=missing_think), require_approved=False)
    extra_think = _base_turns(include_think=True)
    with pytest.raises(MultiTurnValidationError, match='think'):
        validate_multi_turn_conversation(
            _approved(include_think=False, turns=extra_think), require_approved=False
        )


def test_exact_integer_turn_indices_and_dependencies():
    for bad in (True, 0.0, 1.5, '0', None):
        turns = _base_turns()
        turns[0]['turn_index'] = bad
        with pytest.raises(MultiTurnValidationError, match='turn_index must be an integer'):
            validate_multi_turn_conversation(_approved(turns=turns), require_approved=False)
    turns = _base_turns()
    del turns[0]['turn_index']
    with pytest.raises(MultiTurnValidationError, match='turn_index is required'):
        validate_multi_turn_conversation(_approved(turns=turns), require_approved=False)
    turns = _base_turns()
    turns[0]['turn_index'] = -1
    with pytest.raises(MultiTurnValidationError, match='must be non-negative'):
        validate_multi_turn_conversation(_approved(turns=turns), require_approved=False)
    for bad_dep in (True, 0.0, 1.0, '0'):
        turns = _base_turns()
        turns[1]['depends_on'] = [bad_dep]
        with pytest.raises(MultiTurnValidationError, match='depends_on entry must be an integer'):
            validate_multi_turn_conversation(_approved(turns=turns), require_approved=False)


def test_tool_schema_enum_and_additional_properties_even_without_properties():
    valid = validate_multi_turn_conversation(
        _tool_conversation(
            turns=_tool_turns(
                calls=[
                    {
                        'id': 'call-1',
                        'name': 'search',
                        'arguments': {'q': 'term', 'mode': 'fast'},
                    }
                ]
            )
        )
    )
    assert valid.turns[1].tool_calls[0].arguments == {'q': 'term', 'mode': 'fast'}

    bad_enum_turns = _tool_turns(
        calls=[
            {
                'id': 'call-1',
                'name': 'search',
                'arguments': {'q': 'term', 'mode': 'medium'},
            }
        ]
    )
    with pytest.raises(MultiTurnValidationError, match='must be one of'):
        validate_multi_turn_conversation(_tool_conversation(turns=bad_enum_turns))

    bad_extra_turns = _tool_turns(
        calls=[
            {
                'id': 'call-1',
                'name': 'search',
                'arguments': {'q': 'term', 'extra': 'x'},
            }
        ]
    )
    with pytest.raises(MultiTurnValidationError, match='contains unknown field extra'):
        validate_multi_turn_conversation(_tool_conversation(turns=bad_extra_turns))

    empty_props = _tool_schema(
        parameters={'type': 'object', 'additionalProperties': False},
        response={'type': 'object', 'additionalProperties': False, 'properties': {}},
    )
    with pytest.raises(MultiTurnValidationError, match='contains unknown field x'):
        validate_multi_turn_conversation(
            _tool_conversation(
                tools=[empty_props],
                turns=_tool_turns(
                    calls=[{'id': 'call-1', 'name': 'search', 'arguments': {'x': 1}}],
                    results=[
                        {
                            'role': 'tool',
                            'tool_call_id': 'call-1',
                            'content': '{}',
                            'provenance': {'origin': 'controlled_simulation'},
                        }
                    ],
                ),
            )
        )

    bad_required = _tool_turns(
        calls=[{'id': 'call-1', 'name': 'search', 'arguments': {'mode': 'fast'}}]
    )
    with pytest.raises(MultiTurnValidationError, match='missing required field q'):
        validate_multi_turn_conversation(_tool_conversation(turns=bad_required))

    bad_response = _tool_turns(
        results=[
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": 5}',
                'provenance': {'origin': 'controlled_simulation'},
            }
        ]
    )
    with pytest.raises(MultiTurnValidationError, match='type must be string'):
        validate_multi_turn_conversation(_tool_conversation(turns=bad_response))


def test_standard_openai_and_sharegpt_tool_call_shapes():
    openai_calls = [
        {
            'id': 'call-openai',
            'type': 'function',
            'function': {'name': 'search', 'arguments': '{"q":"term","mode":"fast"}'},
        }
    ]
    content = serialize_multi_turn_jsonl(
        [
            _tool_conversation(
                turns=_tool_turns(
                    calls=openai_calls,
                    results=[
                        {
                            'role': 'tool',
                            'tool_call_id': 'call-openai',
                            'content': '{"r": "result"}',
                            'provenance': {'origin': 'user_provided'},
                        }
                    ],
                )
            )
        ]
    )
    record = read_multi_turn_jsonl(content)[0]
    call = record['turns'][1]['tool_calls'][0]
    assert call == {
        'id': 'call-openai',
        'name': 'search',
        'arguments': {'q': 'term', 'mode': 'fast'},
    }

    sharegpt_turns = _tool_turns()
    sharegpt_turns[1].pop('tool_calls')
    sharegpt_turns[1]['calls'] = [
        {'tool_call_id': 'call-1', 'function': {'name': 'search', 'arguments': {'q': 'term'}}}
    ]
    conv = validate_multi_turn_conversation(_tool_conversation(turns=sharegpt_turns))
    assert conv.turns[1].tool_calls[0].name == 'search'


def test_tool_pairing_contiguous_unrelated_assistant_and_role_fields():
    missing_response = _tool_turns(
        results=[{'role': 'tool', 'tool_call_id': 'other', 'content': '{}'}]
    )
    with pytest.raises(MultiTurnValidationError, match='no matching tool call'):
        validate_multi_turn_conversation(_tool_conversation(turns=missing_response))

    unrelated_assistant_turns = _base_turns()
    unrelated_assistant_turns[1]['tool_calls'] = [
        {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'term'}}
    ]
    with pytest.raises(MultiTurnValidationError, match='tool call must be immediately followed'):
        validate_multi_turn_conversation(_tool_conversation(turns=unrelated_assistant_turns))

    orphan_turns = _base_turns()
    orphan_turns[1]['role'] = 'tool'
    orphan_turns[1]['content'] = '{}'
    for key in ('answer', 'think', 'think_provenance'):
        orphan_turns[1].pop(key, None)
    orphan_turns[1]['answer_provenance'] = None
    with pytest.raises(MultiTurnValidationError, match='tool response has no matching'):
        validate_multi_turn_conversation(_tool_conversation(turns=orphan_turns))

    multiple = _tool_turns(
        calls=[
            {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'a'}},
            {'id': 'call-2', 'name': 'search', 'arguments': {'q': 'b'}},
        ],
        results=[
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": "a"}',
                'provenance': {'origin': 'controlled_simulation'},
            },
            {
                'role': 'tool',
                'tool_call_id': 'call-2',
                'content': '{"r": "b"}',
                'provenance': {'origin': 'controlled_simulation'},
            },
        ],
    )
    conv = validate_multi_turn_conversation(_tool_conversation(turns=multiple))
    assert [turn.role.value for turn in conv.turns] == [
        'user',
        'assistant',
        'tool',
        'tool',
        'assistant',
    ]

    duplicate_id_turns = _tool_turns(
        calls=[
            {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'a'}},
            {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'b'}},
        ],
        results=[
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": "a"}',
                'provenance': {'origin': 'controlled_simulation'},
            },
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": "b"}',
                'provenance': {'origin': 'controlled_simulation'},
            },
        ],
    )
    with pytest.raises(MultiTurnValidationError, match='duplicate tool call id'):
        validate_multi_turn_conversation(_tool_conversation(turns=duplicate_id_turns))

    role_inapplicable = _tool_turns()
    role_inapplicable[0]['tool_calls'] = [{'id': 'bad', 'name': 'search', 'arguments': {'q': 'x'}}]
    with pytest.raises(MultiTurnValidationError, match='tool_calls are only allowed'):
        validate_multi_turn_conversation(_tool_conversation(turns=role_inapplicable))
    role_inapplicable2 = _base_turns()
    role_inapplicable2[1]['tool_call_id'] = 'call-1'
    with pytest.raises(MultiTurnValidationError, match='tool_call_id is only allowed'):
        validate_multi_turn_conversation(_tool_conversation(turns=role_inapplicable2))
    role_inapplicable3 = _base_turns()
    role_inapplicable3[1]['provenance'] = {'origin': 'user_provided'}
    with pytest.raises(MultiTurnValidationError, match='provenance is only allowed'):
        validate_multi_turn_conversation(_tool_conversation(turns=role_inapplicable3))


def test_tool_result_provenance_allowlist_and_require_provenance_all_turns():
    for provenance in (
        None,
        {},
        {'origin': '   '},
        {'origin': 'unapproved_source'},
        'approved_read_only_source',
    ):
        turns = _tool_turns(
            results=[
                {
                    'role': 'tool',
                    'tool_call_id': 'call-1',
                    'content': '{"r": "result"}',
                    **({'provenance': provenance} if provenance is not None else {}),
                }
            ]
        )
        with pytest.raises(MultiTurnValidationError, match='provenance'):
            validate_multi_turn_conversation(_tool_conversation(turns=turns))

    missing_provenance_turns = _tool_turns(
        results=[{'role': 'tool', 'tool_call_id': 'call-1', 'content': '{"r": "result"}'}]
    )
    conv = validate_multi_turn_conversation(
        _tool_conversation(turns=missing_provenance_turns), require_provenance=False
    )
    assert conv.turns[2].provenance is None
    assert TOOL_RESULT_PROVENANCE_ORIGINS == (
        'user_provided',
        'controlled_simulation',
        'approved_read_only_source',
    )

    for origin in TOOL_RESULT_PROVENANCE_ORIGINS:
        conv = validate_multi_turn_conversation(
            _tool_conversation(
                turns=_tool_turns(
                    results=[
                        {
                            'role': 'tool',
                            'tool_call_id': 'call-1',
                            'content': '{"r": "result"}',
                            'provenance': {'origin': origin, 'source_id': 's-1'},
                        }
                    ]
                )
            )
        )
        assert conv.turns[2].provenance == {'origin': origin, 'source_id': 's-1'}

    blanks = _base_turns()
    blanks[1]['answer_provenance']['model_id'] = '   '
    with pytest.raises(MultiTurnValidationError, match='nonblank model_id'):
        validate_multi_turn_conversation(_approved(turns=blanks))


def test_clarification_requires_nonblank_source_and_follows_assistant():
    def clarification_turn(**overrides: Any) -> dict[str, Any]:
        turn = {
            'turn_index': 2,
            'turn_id': 'clarify-1',
            'role': 'user',
            'question': '请澄清。',
            'evidence': _evidence(),
            'depends_on': [1],
            'clarification': True,
            'response_source': 'synthetic_user',
        }
        turn.update(overrides)
        return turn

    def clarification_conversation(
        *, turn: dict[str, Any] | None = None, enabled: bool = True
    ) -> dict[str, Any]:
        turns = _base_turns()
        turns.insert(2, turn or clarification_turn())
        turns[2]['turn_index'] = 2
        turns[3]['turn_index'] = 3
        turns[3]['turn_id'] = 'turn-3'
        turns[3]['depends_on'] = [2]
        return _approved(clarification_enabled=enabled, turns=turns)

    conv = validate_multi_turn_conversation(clarification_conversation())
    assert conv.clarification_enabled is True
    assert conv.turns[2].response_source == 'synthetic_user'
    for source in CLARIFICATION_RESPONSE_SOURCES:
        conv = validate_multi_turn_conversation(
            clarification_conversation(turn=clarification_turn(response_source=source))
        )
        assert conv.turns[2].response_source == source

    with pytest.raises(MultiTurnValidationError, match='extra user turns are not allowed'):
        validate_multi_turn_conversation(clarification_conversation(enabled=False))

    for bad_source in (None, '', '   ', 'assistant', 'provided'):
        turn = clarification_turn()
        if bad_source is None:
            turn.pop('response_source')
        else:
            turn['response_source'] = bad_source
        with pytest.raises(
            MultiTurnValidationError, match='nonblank response_source|must be one of'
        ):
            validate_multi_turn_conversation(clarification_conversation(turn=turn))

    no_follow = _base_turns()
    extra_user = clarification_turn(turn_index=1, turn_id='clarify-1', depends_on=[0])
    no_follow.insert(1, extra_user)
    no_follow[1]['turn_index'] = 1
    no_follow[2]['turn_index'] = 2
    no_follow[2]['turn_id'] = 'turn-1b'
    no_follow[2]['depends_on'] = [1]
    no_follow[3]['turn_index'] = 3
    no_follow[3]['turn_id'] = 'turn-2b'
    no_follow[3]['depends_on'] = [2]
    with pytest.raises(MultiTurnValidationError, match='must follow an assistant turn'):
        validate_multi_turn_conversation(_approved(clarification_enabled=True, turns=no_follow))

    initial_source = _base_turns()
    initial_source[0]['response_source'] = 'user'
    with pytest.raises(MultiTurnValidationError, match='response_source is only allowed'):
        validate_multi_turn_conversation(
            _approved(clarification_enabled=True, turns=initial_source)
        )


def test_aliases_normalize_canonically_and_conflicts_reject():
    aliases = {
        'schemaVersion': CONVERSATION_SCHEMA_VERSION,
        'conversationId': 'conversation-alias',
        'mode': 'multi_turn',
        'scenarioId': 'scenario-1',
        'scenarioVersion': '3',
        'scenarioSnapshotId': 'scenario-1:3',
        'graphScope': 'books-graph',
        'includeThink': True,
        'clarification': False,
        'status': 'approved',
        'tool_schemas': [
            {
                'tool_name': 'search',
                'input_schema': _tool_schema()['parameters'],
                'output_schema': _tool_schema()['response'],
            }
        ],
        'messages': [
            {
                'index': 0,
                'turnId': 'turn-0',
                'from': 'human',
                'value': '初始问题？',
                'evidence': _evidence(),
                'depends_on': [],
            },
            {
                'index': 1,
                'turnId': 'turn-1',
                'from': 'gpt',
                'value': '准备查询。',
                'think': '中间推理。',
                'evidence': _evidence(),
                'depends_on': [0],
                'think_provenance': _stage('think'),
                'answer_provenance': _stage('answer'),
                'calls': [
                    {
                        'tool_call_id': 'call-1',
                        'function': {'name': 'search', 'arguments': {'q': 'term'}},
                    }
                ],
            },
            {
                'index': 2,
                'turnId': 'turn-2',
                'from': 'tool',
                'call_id': 'call-1',
                'value': '{"r": "result"}',
                'evidence': _evidence(),
                'depends_on': [1],
                'source': {'origin': 'controlled_simulation'},
            },
            {
                'index': 3,
                'turnId': 'turn-3',
                'from': 'gpt',
                'value': '最终回答。',
                'think': '最终推理。',
                'evidence': _evidence(),
                'depends_on': [0, 1, 2],
                'think_provenance': _stage('think'),
                'answer_provenance': _stage('answer'),
            },
        ],
    }
    content = serialize_multi_turn_jsonl([aliases])
    record = read_multi_turn_jsonl(content)[0]
    assert record['schema_version'] == CONVERSATION_SCHEMA_VERSION
    assert record['conversation_id'] == 'conversation-alias'
    assert record['scenario_id'] == 'scenario-1'
    assert record['graph_scope'] == 'books-graph'
    assert record['include_think'] is True
    assert record['status'] == 'approved'
    assert record['tools'][0]['name'] == 'search'
    assert record['turns'][0]['role'] == 'user'
    assert record['turns'][0]['question'] == '初始问题？'
    assert record['turns'][1]['answer'] == '准备查询。'
    assert record['turns'][1]['tool_calls'] == [
        {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'term'}}
    ]
    assert record['turns'][2]['tool_call_id'] == 'call-1'
    assert record['turns'][2]['content'] == '{"r": "result"}'
    assert record['turns'][2]['provenance'] == {'origin': 'controlled_simulation'}
    assert 'from' not in record['turns'][0]
    assert 'value' not in record['turns'][0]

    conflicts = [
        _approved(schema_version=CONVERSATION_SCHEMA_VERSION, schemaVersion='other'),
        _approved(status='approved', review_status='draft'),
        _approved(
            turns=[
                {**_base_turns()[0], 'from': 'assistant'},
                *_base_turns()[1:],
            ]
        ),
        _approved(
            turns=[
                {**_base_turns()[0], 'value': '冲突问题'},
                *_base_turns()[1:],
            ]
        ),
    ]
    for payload in conflicts:
        with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
            validate_multi_turn_conversation(payload, require_approved=False)

    conflict_tool_turns = _tool_turns()
    conflict_tool_turns[1]['tool_calls'] = [
        {
            'id': 'call-1',
            'tool_call_id': 'call-2',
            'name': 'search',
            'arguments': {'q': 'term'},
        }
    ]
    with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
        validate_multi_turn_conversation(_tool_conversation(turns=conflict_tool_turns))

    metadata_conflict = _approved()
    metadata_conflict['metadata'] = {'status': 'draft'}
    with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
        validate_multi_turn_conversation(metadata_conflict)


def test_approved_default_and_explicit_preview_opt_out():
    draft = _conversation()
    with pytest.raises(MultiTurnValidationError, match='status must be approved'):
        validate_multi_turn_conversation(draft)
    conv = validate_multi_turn_conversation(draft, require_approved=False)
    assert conv.status is DatasetStatus.DRAFT

    with pytest.raises(MultiTurnValidationError, match='status must be approved'):
        serialize_multi_turn_jsonl([draft])
    content = serialize_multi_turn_jsonl([draft], require_approved=False)
    with pytest.raises(MultiTurnValidationError, match='status must be approved'):
        read_multi_turn_jsonl(content)
    records = read_multi_turn_jsonl(content, require_approved=False)
    assert 'status' not in records[0]
    explicit_draft_content = serialize_multi_turn_jsonl(
        [_conversation(status='draft')], require_approved=False
    )
    assert (
        read_multi_turn_jsonl(explicit_draft_content, require_approved=False)[0]['status']
        == 'draft'
    )

    for status in ('draft', 'needs_review', 'rejected'):
        payload = _conversation(status=status)
        with pytest.raises(MultiTurnValidationError, match='status must be approved'):
            validate_multi_turn_conversation(payload)
        with pytest.raises(MultiTurnValidationError, match='status must be approved'):
            serialize_multi_turn_jsonl([payload])

    approved = _approved()
    metadata_approved = _conversation()
    metadata_approved['metadata'] = {'status': 'approved'}
    assert validate_multi_turn_conversation(approved).status is DatasetStatus.APPROVED
    assert validate_multi_turn_conversation(metadata_approved).status is DatasetStatus.APPROVED


def test_strict_jsonl_policy_and_unicode_line_separators(monkeypatch):
    payload = _approved()
    payload['turns'][0]['question'] = '问题\u2028继续\u2029段落'
    payload['turns'][1]['answer'] = '回答\u2028下一行\u2029结束'
    content = serialize_multi_turn_jsonl([payload, copy.deepcopy(payload)])
    assert content == serialize_multi_turn_jsonl([payload, copy.deepcopy(payload)])
    text = content.decode('utf-8')
    lines = text.split('\n')
    assert len(lines) == 3
    assert lines[-1] == ''
    assert '\u2028' in lines[0] and '\u2029' in lines[0]
    assert list(json.loads(lines[0])) == sorted(json.loads(lines[0]))
    records = read_multi_turn_jsonl(content)
    assert len(records) == 2
    assert records[0]['turns'][0]['question'] == '问题\u2028继续\u2029段落'
    assert records[0]['turns'][1]['answer'] == '回答\u2028下一行\u2029结束'

    invalid_cases: list[tuple[bytes | str, str]] = [
        (b'', 'must contain at least one record'),
        ('  \n ', 'must contain at least one record'),
        (b'\xff\xfe', 'must be UTF-8'),
        ('{not-json}\n', 'not valid JSON'),
        (
            '{"schema_version":"conversation.multi-turn.v1","x":NaN}\n',
            'non-finite',
        ),
        (
            '{"schema_version":"conversation.multi-turn.v1","x":Infinity}\n',
            'non-finite',
        ),
        (
            '{"schema_version":"conversation.multi-turn.v1",'
            '"schema_version":"conversation.multi-turn.v1"}\n',
            'duplicate JSON keys',
        ),
        ('[]\n', 'must be a JSON object'),
        ('{"schema_version":"conversation.multi-turn.v1","x":1e999}\n', 'non-finite'),
    ]
    for bad, expected in invalid_cases:
        with pytest.raises(MultiTurnValidationError, match=expected):
            read_multi_turn_jsonl(bad, require_approved=False)

    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', 64)
    with pytest.raises(MultiTurnValidationError, match='exceeds the allowed input size'):
        read_multi_turn_jsonl(('{"schema_version":"x","pad":"' + 'a' * 100 + '"}\n').encode())
    with pytest.raises(MultiTurnValidationError, match='at least one record'):
        serialize_multi_turn_jsonl([])


def test_proximate_json_errors_are_wrapped():
    with pytest.raises(MultiTurnValidationError, match='must be a mapping'):
        validate_multi_turn_conversation('[]', require_approved=False)
    with pytest.raises(MultiTurnValidationError, match='valid UTF-8'):
        validate_multi_turn_conversation(b'\xff', require_approved=False)
    with pytest.raises(MultiTurnValidationError, match='not valid JSON'):
        validate_multi_turn_conversation('{bad', require_approved=False)
    with pytest.raises(MultiTurnValidationError, match='non-finite'):
        validate_multi_turn_conversation(
            '{"schema_version":"conversation.multi-turn.v1","x":NaN}',
            require_approved=False,
        )


def test_conflicting_turn_id_and_index_aliases_reject():
    conflict_id = _approved()
    conflict_id['turns'][0]['turnId'] = 'other-turn-id'
    with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
        validate_multi_turn_conversation(conflict_id)

    conflict_index = _approved()
    conflict_index['turns'][0]['index'] = 1
    with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
        validate_multi_turn_conversation(conflict_index)


def test_malformed_role_values_return_controlled_validation_error():
    for bad_role in (['user'], {'role': 'user'}, 123):
        payload = _approved()
        payload['turns'][0]['role'] = bad_role
        with pytest.raises(MultiTurnValidationError):
            validate_multi_turn_conversation(payload)


def test_unsupported_or_malformed_tool_schema_keywords_fail_closed():
    minimum_schema = _tool_schema(
        parameters={
            'type': 'object',
            'properties': {'q': {'type': 'integer', 'minimum': 1}},
            'required': ['q'],
        }
    )
    with pytest.raises(MultiTurnValidationError, match='unsupported keyword'):
        validate_multi_turn_conversation(
            _tool_conversation(
                tools=[minimum_schema],
                turns=_tool_turns(
                    calls=[{'id': 'call-1', 'name': 'search', 'arguments': {'q': 0}}]
                ),
            )
        )

    anyof_schema = _tool_schema(
        parameters={
            'type': 'object',
            'properties': {'q': {'anyOf': [{'type': 'string'}, {'type': 'integer'}]}},
        }
    )
    with pytest.raises(MultiTurnValidationError, match='unsupported keyword'):
        validate_multi_turn_conversation(_tool_conversation(tools=[anyof_schema]))

    for bad_additional in ('false', 1, {'type': 'string'}, None):
        bad_schema = _tool_schema(
            parameters={
                'type': 'object',
                'properties': {'q': {'type': 'string'}},
                'additionalProperties': bad_additional,
            }
        )
        with pytest.raises(
            MultiTurnValidationError, match='additionalProperties must be a boolean'
        ):
            validate_multi_turn_conversation(_tool_conversation(tools=[bad_schema]))

    nested_bad = _tool_schema(
        parameters={
            'type': 'object',
            'properties': {
                'q': {
                    'type': 'array',
                    'items': {'type': 'string', 'pattern': '^a'},
                }
            },
        }
    )
    with pytest.raises(MultiTurnValidationError, match='unsupported keyword'):
        validate_multi_turn_conversation(_tool_conversation(tools=[nested_bad]))


def test_aliases_callable():
    for fn in (
        validate_turn_sequence,
        validate_tool_calls,
        validate_tool_pairing,
        validate_response_provenance,
        validate_scenario_snapshot,
        validate_clarification_switch,
        validate_multi_turn_export,
        validate_turn_export,
        validate_conversation,
        validate_multi_turn,
        validate_turns,
    ):
        conv = fn(_approved())
        assert conv.conversation_id == 'conversation-1'


def _clarification_turns() -> list[dict[str, Any]]:
    evidence = _evidence()
    context_update = clarification_context_update_for(
        trigger_id='clarify-scope',
        kind=ClarificationTriggerKind.MISSING_REQUIREMENT,
        pending_fields=['scope'],
        source_kind=UserTurnSourceKind.USER_PROVIDED,
    )
    return [
        {
            'turn_index': 0,
            'turn_id': 'turn-0',
            'role': 'user',
            'question': '初始问题？',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [],
        },
        {
            'turn_index': 1,
            'turn_id': 'turn-1',
            'role': 'assistant',
            'think': '需要澄清。',
            'answer': '请补充作用范围？',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0],
            'think_provenance': _stage('think'),
            'answer_provenance': _stage('answer'),
            'clarification_trigger_id': 'clarify-scope',
        },
        {
            'turn_index': 2,
            'turn_id': 'turn-2',
            'role': 'user',
            'question': '东区',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0, 1],
            'clarification_trigger_id': 'clarify-scope',
            'clarification': {
                'schema_version': CLARIFICATION_CONTRACT_VERSION,
                'trigger_id': 'clarify-scope',
                'kind': ClarificationTriggerKind.MISSING_REQUIREMENT.value,
                'reason': '问题缺少明确的作用范围。',
                'pending_fields': ['scope'],
                'predicate': ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK.value,
                'field_path': '/scope',
                'context_update': context_update,
            },
            'user_source': {
                'kind': UserTurnSourceKind.USER_PROVIDED.value,
                'source_ref': 'operator:clarification-1',
            },
        },
        {
            'turn_index': 3,
            'turn_id': 'turn-3',
            'role': 'assistant',
            'think': '最终推理。',
            'answer': '最终回答。',
            'evidence': copy.deepcopy(evidence),
            'depends_on': [0, 1, 2],
            'think_provenance': _stage('think'),
            'answer_provenance': _stage('answer'),
        },
    ]


def _clarification_conversation() -> dict[str, Any]:
    return _approved(clarification_enabled=True, turns=_clarification_turns())


def _reverse_mapping_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_keys(item) for item in value]
    return value


def test_wrapper_and_metadata_aliases_preserve_compatibility_with_conflict_checks():
    conv = validate_multi_turn_conversation(
        {
            'conversation': _approved(),
            'status': 'approved',
            'scenario_id': 'scenario-1',
            'scenario_version': '3',
            'metadata': {'clarification_enabled': False, 'include_think': True},
            'config': {'clarification_switch': False},
        }
    )
    assert conv.status is DatasetStatus.APPROVED
    assert conv.clarification_enabled is False

    for alias in ('clarification_enabled', 'clarification', 'clarification_switch'):
        direct = _approved()
        direct['metadata'] = {alias: False}
        assert validate_multi_turn_conversation(direct).clarification_enabled is False
        direct['metadata'] = {alias: True}
        with pytest.raises(MultiTurnValidationError, match='conflicting alias fields'):
            validate_multi_turn_conversation(direct)

    conflict_cases = [
        {'metadata': {'clarification_enabled': True}},
        {'config': {'clarification_switch': True}},
        {'metadata': {'include_think': False}},
        {'metadata': {'graph_scope': 'other-graph'}},
        {'scenario_id': 'scenario-other'},
        {'scenario_version': '999'},
        {'output_mode': 'single_turn'},
    ]
    for overrides in conflict_cases:
        payload: dict[str, Any] = {
            'conversation': _approved(),
            'status': 'approved',
            **overrides,
        }
        with pytest.raises(MultiTurnValidationError, match='conflicting alias fields|output_mode'):
            validate_multi_turn_conversation(payload)

    with pytest.raises(MultiTurnValidationError, match='unknown field'):
        validate_multi_turn_conversation(
            {'conversation': _approved(), 'config': {'unknown_switch': True}}
        )

    canonical = _tool_conversation()
    for key in ('include_think', 'graph_scope', 'scenario_snapshot_id'):
        canonical.pop(key)
    canonical['schemaVersion'] = canonical.pop('schema_version')
    wrapped = validate_multi_turn_conversation(
        {
            'conversation': canonical,
            'include_think': True,
            'graph_scope': 'books-graph',
            'scenario_snapshot_id': 'scenario-1:3',
        }
    )
    assert wrapped.tools[0].name == 'search'
    assert wrapped.include_think is True


def test_clarification_turns_require_matching_request_pair_and_consistent_sources():
    conv = validate_multi_turn_conversation(_clarification_conversation())
    assert conv.turns[1].clarification_trigger_id == 'clarify-scope'
    assert isinstance(conv.turns[2].clarification, dict)

    mismatch = _clarification_conversation()
    mismatch['turns'][1]['clarification_trigger_id'] = 'other-scope'
    with pytest.raises(MultiTurnValidationError, match='matching user turn'):
        validate_multi_turn_conversation(mismatch)

    dangling = _clarification_conversation()
    del dangling['turns'][2:]
    dangling['clarification_enabled'] = False
    with pytest.raises(MultiTurnValidationError, match='clarification_enabled'):
        validate_multi_turn_conversation(dangling)

    dangling_user = _clarification_conversation()
    dangling_user['turns'][1].pop('clarification_trigger_id')
    with pytest.raises(MultiTurnValidationError, match='preceding assistant trigger'):
        validate_multi_turn_conversation(dangling_user)

    tool_request = _clarification_conversation()
    tool_request['turns'][1]['tool_calls'] = [
        {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'term'}}
    ]
    with pytest.raises(MultiTurnValidationError, match='must not include tool_calls'):
        validate_multi_turn_conversation(tool_request)

    conflict_source = _clarification_conversation()
    conflict_source['turns'][2]['response_source'] = 'scenario_field'
    with pytest.raises(MultiTurnValidationError, match='conflicts with user_source kind'):
        validate_multi_turn_conversation(conflict_source)

    legacy = _clarification_conversation()
    legacy['turns'][2].pop('clarification')
    legacy['turns'][2].pop('user_source')
    legacy['turns'][2].pop('clarification_trigger_id')
    legacy['turns'][2]['clarification'] = True
    legacy['turns'][2]['response_source'] = 'user'
    legacy['turns'][1].pop('clarification_trigger_id')
    assert validate_multi_turn_conversation(legacy).turns[2].response_source == 'user'


def test_turn_evidence_citations_and_stage_provenance_are_validated():
    for turn_index in (0, 1):
        payload = _approved()
        payload['turns'][turn_index]['evidence'] = []
        with pytest.raises(MultiTurnValidationError, match='requires at least one evidence'):
            validate_multi_turn_conversation(payload)

    invalid_reference = _approved()
    invalid_reference['turns'][1]['evidence'] = [
        {'kind': 'document_chunk', 'source_id': 'books:book-1:0', 'excerpt': 'x'}
    ]
    with pytest.raises(
        MultiTurnValidationError, match='identify a document page or scenario field'
    ):
        validate_multi_turn_conversation(invalid_reference)

    non_finite = _approved()
    non_finite['turns'][1]['answer_provenance']['parameters'] = {'temperature': float('nan')}
    with pytest.raises(MultiTurnValidationError, match='non-finite'):
        validate_multi_turn_conversation(non_finite)


def test_configured_step_evidence_rules_and_tool_bindings_are_enforced():
    def step_conversation(*, evidence_required: bool = False) -> dict[str, Any]:
        turns = _base_turns()
        turns[1]['step_id'] = 'final'
        turns[2]['step_id'] = 'final'
        if not evidence_required:
            turns[1]['evidence'] = []
            turns[2]['evidence'] = []
            turns[0]['evidence'] = []
        else:
            turns[2]['evidence'] = []
        turns[1]['decision_chain_step_ids'] = ['chain-final']
        turns[2]['decision_chain_step_ids'] = ['chain-final']
        return _approved(
            turns=turns,
            steps=[
                {
                    'step_id': 'final',
                    'kind': 'assistant',
                    'purpose': '给出最终回答。',
                    'evidence_required': evidence_required,
                    'decision_chain_step_ids': ['chain-final'],
                }
            ],
        )

    conv = validate_multi_turn_conversation(step_conversation(evidence_required=False))
    assert [turn.step_id for turn in conv.turns] == [None, 'final', 'final']

    with pytest.raises(MultiTurnValidationError, match='requires at least one evidence'):
        validate_multi_turn_conversation(step_conversation(evidence_required=True))

    missing_step = _approved(
        turns=_base_turns(),
        steps=[{'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'}],
    )
    with pytest.raises(MultiTurnValidationError, match='requires a configured step_id'):
        validate_multi_turn_conversation(missing_step)

    duplicate_steps = step_conversation(evidence_required=False)
    duplicate_steps['steps'].append(copy.deepcopy(duplicate_steps['steps'][0]))
    with pytest.raises(MultiTurnValidationError, match='duplicate configured step id'):
        validate_multi_turn_conversation(duplicate_steps)

    tool_turns = _tool_turns()
    tool_turns[1]['step_id'] = 'lookup-step'
    tool_turns[1]['tool_calls'][0]['step_id'] = 'lookup-step'
    tool_turns[2]['step_id'] = 'lookup-step'
    tool_turns[3]['step_id'] = 'final'
    steps = [
        {
            'step_id': 'lookup-step',
            'kind': 'tool_call',
            'purpose': '调用受控模拟工具。',
            'tool_name': 'search',
            'tool_arguments': {'q': 'term'},
        },
        {'step_id': 'final', 'kind': 'assistant', 'purpose': '给出最终回答。'},
    ]
    bound = validate_multi_turn_conversation(_tool_conversation(turns=tool_turns, steps=steps))
    assert bound.turns[1].tool_calls[0].step_id == 'lookup-step'

    wrong_arguments = copy.deepcopy(tool_turns)
    wrong_arguments[1]['tool_calls'][0]['arguments'] = {'q': 'other'}
    with pytest.raises(MultiTurnValidationError, match='do not match its configured step'):
        validate_multi_turn_conversation(_tool_conversation(turns=wrong_arguments, steps=steps))


def test_deterministic_tool_ordering_and_canonical_jsonl_serialization():
    calls = [
        {'id': 'call-1', 'name': 'search', 'arguments': {'q': 'a'}},
        {'id': 'call-2', 'name': 'search', 'arguments': {'q': 'b'}},
    ]
    results = [
        {
            'role': 'tool',
            'tool_call_id': 'call-2',
            'content': '{"r": "b"}',
            'provenance': {'origin': 'controlled_simulation'},
        },
        {
            'role': 'tool',
            'tool_call_id': 'call-1',
            'content': '{"r": "a"}',
            'provenance': {'origin': 'controlled_simulation'},
        },
    ]
    reordered = _tool_conversation(turns=_tool_turns(calls=calls, results=results))
    with pytest.raises(MultiTurnValidationError, match='order of their tool calls'):
        validate_multi_turn_conversation(reordered)

    for field_name in ('call_index',):
        payload = _approved()
        payload['turns'][1][field_name] = True
        with pytest.raises(MultiTurnValidationError, match='integer'):
            validate_multi_turn_conversation(payload)

    tool_payload = _tool_conversation()
    tool_payload['turns'][1]['call_index'] = False
    with pytest.raises(MultiTurnValidationError, match='integer'):
        validate_multi_turn_conversation(tool_payload)

    payload = _clarification_conversation()
    first = serialize_multi_turn_jsonl([payload])
    second = serialize_multi_turn_jsonl([_reverse_mapping_keys(payload)])
    assert first == second
    record = read_multi_turn_jsonl(first)[0]
    assert [turn['turn_id'] for turn in record['turns']] == [
        'turn-0',
        'turn-1',
        'turn-2',
        'turn-3',
    ]
