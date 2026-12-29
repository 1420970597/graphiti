import json

import pytest

from business_core.multiturn_validation import (
    MultiTurnValidationError,
    read_multi_turn_jsonl,
    validate_clarification_switch,
    validate_multi_turn_conversation,
    validate_multi_turn_export,
    validate_response_provenance,
    validate_scenario_snapshot,
    validate_tool_calls,
    validate_tool_pairing,
    validate_turn_sequence,
)


def _base_payload(**overrides):
    payload = {
        'schema_version': 'multiturn.v1',
        'scenario_snapshot_id': 'snapshot-1',
        'clarification_enabled': False,
        'tools': [
            {
                'name': 'search',
                'parameters': {
                    'type': 'object',
                    'properties': {'q': {'type': 'string'}},
                    'required': ['q'],
                },
                'response': {
                    'type': 'object',
                    'properties': {'r': {'type': 'string'}},
                    'required': ['r'],
                },
            }
        ],
        'turns': [
            {'role': 'system', 'content': 'system prompt'},
            {'role': 'user', 'content': 'question'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'call-1', 'name': 'search', 'arguments': {'q': 'term'}}],
            },
            {
                'role': 'tool',
                'tool_call_id': 'call-1',
                'content': '{"r": "result"}',
                'response_source': 'provided',
            },
            {'role': 'assistant', 'content': 'final answer'},
        ],
    }
    payload.update(overrides)
    return payload


def test_valid_conversation():
    conv = validate_multi_turn_conversation(_base_payload())
    assert conv.scenario_snapshot_id == 'snapshot-1'
    assert len(conv.turns) == 5


def test_schema_version_required_and_invalid():
    bad = _base_payload()
    del bad['schema_version']
    with pytest.raises(MultiTurnValidationError, match='schema_version'):
        validate_multi_turn_conversation(bad)
    bad2 = _base_payload(schema_version='')
    with pytest.raises(MultiTurnValidationError, match='schema_version'):
        validate_multi_turn_conversation(bad2)
    bad3 = _base_payload(schema_version='not-a-real-version')
    with pytest.raises(MultiTurnValidationError, match='schema_version'):
        validate_multi_turn_conversation(bad3)


def test_ordered_turn_sequence():
    payload = _base_payload()
    payload['turns'] = payload['turns'][:3] + payload['turns'][4:]
    with pytest.raises(
        MultiTurnValidationError, match='assistant tool call has no matching tool response'
    ):
        validate_multi_turn_conversation(payload)
    # wrong order indices
    payload2 = _base_payload()
    payload2['turns'][1]['turn_index'] = 5
    payload2['turns'][2]['turn_index'] = 1
    with pytest.raises(MultiTurnValidationError, match='ordered'):
        validate_multi_turn_conversation(payload2)


def test_tool_pairing_missing_response():
    payload = _base_payload()
    # remove tool response turn
    payload['turns'] = [t for t in payload['turns'] if t.get('role') != 'tool']
    with pytest.raises(MultiTurnValidationError, match='no matching tool response'):
        validate_multi_turn_conversation(payload)


def test_tool_pairing_unknown_tool():
    payload = _base_payload()
    payload['turns'][2]['tool_calls'][0]['name'] = 'missing'
    with pytest.raises(MultiTurnValidationError, match='unknown tool reference'):
        validate_multi_turn_conversation(payload)


def test_tool_schema_and_arguments():
    payload = _base_payload()
    payload['turns'][2]['tool_calls'][0]['arguments'] = {'x': 1}
    with pytest.raises(MultiTurnValidationError, match='missing required field'):
        validate_multi_turn_conversation(payload)
    # bad argument type
    payload2 = _base_payload()
    payload2['turns'][2]['tool_calls'][0]['arguments'] = {'q': 123}
    with pytest.raises(MultiTurnValidationError, match='type must be string'):
        validate_multi_turn_conversation(payload2)


def test_tool_response_schema():
    payload = _base_payload()
    payload['turns'][3]['content'] = '{"r": 5}'
    with pytest.raises(MultiTurnValidationError, match='type must be string'):
        validate_multi_turn_conversation(payload)


def test_response_provenance_required():
    payload = _base_payload()
    payload['turns'][3].pop('response_source')
    payload['turns'][3]['content'] = '{"r": "result"}'
    with pytest.raises(MultiTurnValidationError, match='provenance is required'):
        validate_multi_turn_conversation(payload)


def test_stable_scenario_snapshot():
    payload = _base_payload()
    payload['turns'][3]['scenario_snapshot_id'] = 'other'
    with pytest.raises(MultiTurnValidationError, match='scenario snapshot'):
        validate_multi_turn_conversation(payload)


def test_clarification_disabled_rejects_extra_user():
    payload = _base_payload(clarification_enabled=False)
    payload['turns'].insert(4, {'role': 'user', 'content': 'clarify'})
    with pytest.raises(MultiTurnValidationError, match='clarification is disabled'):
        validate_multi_turn_conversation(payload)


def test_clarification_enabled_allows_user_with_source():
    payload = _base_payload(clarification_enabled=True)
    payload['turns'].insert(
        4, {'role': 'user', 'content': 'clarify', 'clarification': True, 'response_source': 'user'}
    )
    conv = validate_multi_turn_conversation(payload)
    assert any(t.role == 'user' and t.clarification for t in conv.turns)


def test_clarification_enabled_requires_source():
    payload = _base_payload(clarification_enabled=True)
    payload['turns'].insert(4, {'role': 'user', 'content': 'clarify'})
    with pytest.raises(
        MultiTurnValidationError, match='clarification user turn must declare source'
    ):
        validate_multi_turn_conversation(payload)


def test_normal_conversation_no_tools():
    payload = {
        'schema_version': 'multiturn.v1',
        'scenario_snapshot_id': 'snap-2',
        'clarification_enabled': False,
        'tools': [],
        'turns': [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': 'hi'},
            {'role': 'assistant', 'content': 'hello'},
        ],
    }
    conv = validate_multi_turn_conversation(payload)
    assert conv.turns[-1].role == 'assistant'


def test_unknown_fields_rejected():
    payload = _base_payload()
    payload['foo'] = 'bar'
    with pytest.raises(MultiTurnValidationError, match='unknown field'):
        validate_multi_turn_conversation(payload)
    payload2 = _base_payload()
    payload2['turns'][1]['bar'] = 1
    with pytest.raises(MultiTurnValidationError, match='Extra inputs are not permitted'):
        validate_multi_turn_conversation(payload2)


def test_invalid_references():
    payload = _base_payload()
    payload['turns'][4]['content'] = ''
    # empty final content still allowed? content optional; but last turn assistant ok
    # invalid role
    payload2 = _base_payload()
    payload2['turns'][1]['role'] = 'robot'
    with pytest.raises(MultiTurnValidationError):
        validate_multi_turn_conversation(payload2)


def test_read_multi_turn_jsonl():
    payload = _base_payload()
    line = json.dumps(payload)
    records = read_multi_turn_jsonl(line)
    assert len(records) == 1
    bad = json.dumps(_base_payload(schema_version='bad-version'))
    with pytest.raises(MultiTurnValidationError):
        read_multi_turn_jsonl(bad)


def test_aliases_callable():
    for fn in (
        validate_turn_sequence,
        validate_tool_calls,
        validate_tool_pairing,
        validate_response_provenance,
        validate_scenario_snapshot,
        validate_clarification_switch,
        validate_multi_turn_export,
    ):
        conv = fn(_base_payload())
        assert conv is not None
