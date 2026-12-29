import json

import pytest

from business_core.multiturn_validation import (
    SUPPORTED_SCHEMA_VERSIONS,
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


def _approved_payload(**overrides):
    return _base_payload(status='approved', **overrides)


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
    for bogus in (
        'not-a-real-version',
        'my-turn-schema.v9',
        'weird-multi-format.v1',
        'conversation.unknown.v1',
    ):
        with pytest.raises(MultiTurnValidationError, match='schema_version'):
            validate_multi_turn_conversation(_base_payload(schema_version=bogus))
    for supported in SUPPORTED_SCHEMA_VERSIONS:
        conv = validate_multi_turn_conversation(_base_payload(schema_version=supported))
        assert conv.schema_version == supported
    conv = validate_multi_turn_conversation(
        _base_payload(schema_version='custom.v1'), allowed_schema_versions=('custom.v1',)
    )
    assert conv.schema_version == 'custom.v1'


def test_ordered_turn_sequence():
    payload = _base_payload()
    payload['turns'] = payload['turns'][:3] + payload['turns'][4:]
    with pytest.raises(
        MultiTurnValidationError, match='assistant tool call has no matching tool response'
    ):
        validate_multi_turn_conversation(payload)

    duplicate_indices = _base_payload()
    for index, turn in enumerate(duplicate_indices['turns']):
        turn['turn_index'] = 0 if index == 3 else index
    with pytest.raises(MultiTurnValidationError, match='distinct turn_index'):
        validate_multi_turn_conversation(duplicate_indices)

    unordered = _base_payload()
    for index, turn in enumerate(unordered['turns']):
        turn['turn_index'] = [0, 3, 2, 1, 4][index]
    with pytest.raises(MultiTurnValidationError, match='ordered'):
        validate_multi_turn_conversation(unordered)

    bool_index = _base_payload()
    bool_index['turns'][1]['turn_index'] = True
    with pytest.raises(MultiTurnValidationError, match='turn_index must be an integer'):
        validate_multi_turn_conversation(bool_index)


def test_tool_pairing_missing_response():
    payload = _base_payload()
    payload['turns'] = [t for t in payload['turns'] if t.get('role') != 'tool']
    with pytest.raises(MultiTurnValidationError, match='no matching tool response'):
        validate_multi_turn_conversation(payload)

    orphan = _base_payload()
    orphan['turns'].insert(
        3, {'role': 'tool', 'tool_call_id': 'missing', 'content': '{}', 'response_source': 'user'}
    )
    with pytest.raises(MultiTurnValidationError, match='tool response has no matching tool call'):
        validate_multi_turn_conversation(orphan)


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
    with pytest.raises(MultiTurnValidationError, match='provenance is required'):
        validate_multi_turn_conversation(payload)


def test_stable_scenario_snapshot():
    payload = _base_payload()
    payload['turns'][3]['scenario_snapshot_id'] = 'other'
    with pytest.raises(MultiTurnValidationError, match='scenario snapshot'):
        validate_multi_turn_conversation(payload)
    top = _base_payload(provenance={'scenario_snapshot_id': 'other'})
    with pytest.raises(MultiTurnValidationError, match='scenario snapshot'):
        validate_multi_turn_conversation(top)


def test_clarification_disabled_rejects_extra_user():
    payload = _base_payload(clarification_enabled=False)
    payload['turns'].insert(4, {'role': 'user', 'content': 'clarify'})
    with pytest.raises(MultiTurnValidationError, match='clarification is disabled'):
        validate_multi_turn_conversation(payload)


def test_clarification_enabled_allows_user_with_source():
    payload = _base_payload(clarification_enabled=True)
    payload['turns'].insert(
        4,
        {
            'role': 'user',
            'content': 'clarify',
            'clarification': True,
            'response_source': 'user',
        },
    )
    conv = validate_multi_turn_conversation(payload)
    assert any(t.role == 'user' and t.clarification for t in conv.turns)


def test_clarification_enabled_requires_source():
    payload = _base_payload(clarification_enabled=True)
    payload['turns'].insert(4, {'role': 'user', 'content': 'clarify'})
    with pytest.raises(MultiTurnValidationError, match='clarification user turn must declare'):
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


def test_alias_normalization_is_consumed():
    payload = {
        'schemaVersion': 'multiturn.v1',
        'scenarioSnapshotId': 'snap-alias',
        'clarification': False,
        'tool_schemas': [
            {
                'tool_name': 'lookup',
                'input_schema': {
                    'type': 'object',
                    'properties': {'q': {'type': 'string'}},
                    'required': ['q'],
                },
                'output_schema': {
                    'type': 'object',
                    'properties': {'r': {'type': 'string'}},
                    'required': ['r'],
                },
            }
        ],
        'metadata': {
            'schema_version': 'multiturn.v1',
            'status': 'approved',
            'provenance': {'scenario_snapshot_id': 'snap-alias'},
        },
        'turns': [
            {'from': 'system', 'value': 'sys'},
            {'from': 'human', 'value': 'q'},
            {
                'from': 'gpt',
                'value': '',
                'calls': [
                    {
                        'tool_call_id': 'alias-call',
                        'function': {'name': 'lookup', 'arguments': {'q': 'x'}},
                    }
                ],
            },
            {
                'from': 'tool',
                'call_id': 'alias-call',
                'value': '{"r": "ok"}',
                'source': {'response_source': 'provided'},
            },
            {'from': 'gpt', 'value': 'done'},
        ],
    }
    conv = validate_multi_turn_conversation(payload, require_approved=True)
    assert conv.status.value == 'approved'
    assert conv.provenance == {'scenario_snapshot_id': 'snap-alias'}
    assert [turn.role for turn in conv.turns] == [
        'system',
        'user',
        'assistant',
        'tool',
        'assistant',
    ]
    assert conv.turns[3].provenance == {'response_source': 'provided'}


def test_globally_unique_tool_call_ids():
    duplicate_same_turn = _base_payload()
    duplicate_same_turn['turns'].insert(
        3,
        {
            'role': 'assistant',
            'tool_calls': [{'id': 'call-1', 'name': 'search', 'arguments': {'q': 'again'}}],
        },
    )
    with pytest.raises(MultiTurnValidationError, match='duplicate tool call id'):
        validate_multi_turn_conversation(duplicate_same_turn)

    reuse_after_response = _base_payload()
    reuse_after_response['turns'].insert(
        4,
        {
            'role': 'assistant',
            'tool_calls': [{'id': 'call-1', 'name': 'search', 'arguments': {'q': 'again'}}],
        },
    )
    reuse_after_response['turns'].insert(
        5,
        {
            'role': 'tool',
            'tool_call_id': 'call-1',
            'content': '{"r": "again"}',
            'response_source': 'provided',
        },
    )
    with pytest.raises(MultiTurnValidationError, match='duplicate tool call id'):
        validate_multi_turn_conversation(reuse_after_response)


def test_review_status_and_approval_gate_extracted_from_metadata():
    payload = _approved_payload()
    payload['turns'][1]['role'] = 'robot'
    with pytest.raises(MultiTurnValidationError):
        validate_multi_turn_conversation(payload)

    payload = _approved_payload()
    payload['turns'][3]['content'] = '{"r": "ok"}'
    conv = validate_multi_turn_conversation(payload, require_approved=True)
    assert conv.status.value == 'approved'

    metadata_payload = _base_payload()
    metadata_payload.pop('status', None)
    metadata_payload['metadata'] = {'status': 'approved'}
    conv = validate_multi_turn_conversation(metadata_payload, require_approved=True)
    assert conv.status.value == 'approved'

    for status in ('draft', 'needs_review', 'rejected'):
        with pytest.raises(MultiTurnValidationError, match='status must be approved'):
            validate_multi_turn_conversation(_base_payload(status=status), require_approved=True)


def test_deterministic_jsonl_serialization_and_read_back():
    payload = _approved_payload()
    content = serialize_multi_turn_jsonl([payload])
    assert content == serialize_multi_turn_jsonl([payload])
    assert content.endswith(b'\n')
    lines = content.decode('utf-8').splitlines()
    assert len(lines) == 1
    decoded = json.loads(lines[0])
    assert list(decoded) == sorted(decoded)
    assert decoded['status'] == 'approved'
    assert [turn['role'] for turn in decoded['turns']] == [
        'system',
        'user',
        'assistant',
        'tool',
        'assistant',
    ]

    records = read_multi_turn_jsonl(content)
    assert len(records) == 1
    assert records[0]['status'] == 'approved'
    assert records[0]['turns'] == decoded['turns']
    assert read_multi_turn_jsonl(content, require_approved=True)[0] == records[0]

    metadata_payload = _base_payload()
    metadata_payload['metadata'] = {'status': 'approved'}
    metadata_content = serialize_multi_turn_jsonl([metadata_payload])
    assert json.loads(metadata_content)['status'] == 'approved'
    assert read_multi_turn_jsonl(metadata_content)[0]['status'] == 'approved'


def test_jsonl_reader_approval_gate_and_opt_out():
    draft_content = serialize_multi_turn_jsonl([_base_payload()])
    with pytest.raises(MultiTurnValidationError, match='status must be approved'):
        read_multi_turn_jsonl(draft_content)
    records = read_multi_turn_jsonl(draft_content, require_approved=False)
    assert records[0]['status'] == 'draft'

    for status in ('needs_review', 'rejected'):
        content = serialize_multi_turn_jsonl([_base_payload(status=status)])
        with pytest.raises(MultiTurnValidationError, match='status must be approved'):
            read_multi_turn_jsonl(content)
        assert read_multi_turn_jsonl(content, require_approved=False)[0]['status'] == status

    with pytest.raises(MultiTurnValidationError, match='schema_version'):
        read_multi_turn_jsonl(
            json.dumps(_approved_payload(schema_version='turnish.v1')),
            require_approved=False,
        )
    with pytest.raises(MultiTurnValidationError, match='invalid JSON'):
        read_multi_turn_jsonl('{not-json')


def test_read_multi_turn_jsonl():
    payload = _approved_payload()
    line = json.dumps(payload)
    records = read_multi_turn_jsonl(line)
    assert len(records) == 1
    bad = json.dumps(_approved_payload(schema_version='bad-version'))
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
        validate_turn_export,
        validate_conversation,
        validate_multi_turn,
        validate_turns,
    ):
        conv = fn(_base_payload())
        assert conv is not None
