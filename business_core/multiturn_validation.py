"""Focused validation for multi-turn, tool, and clarification export payloads.

This module is intentionally separate from ``business_core.datasets`` so the
existing single-turn readers remain untouched.  It exposes a small, explicit
validation API that later exporter wiring can call before serialising a
multi-turn artifact.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from business_core.datasets import DatasetValidationError


class MultiTurnValidationError(DatasetValidationError):
    """Validation failure raised for invalid multi-turn export payloads."""


class ToolSchema(BaseModel):
    """Declared schema for one tool available to a multi-turn conversation."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    name: str = Field(min_length=1)
    description: str = ''
    parameters: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] | None = None

    @staticmethod
    def _name_not_blank(value: str) -> str:
        if not value.strip():
            raise ValueError('tool name must not be blank')
        return value


class ToolCall(BaseModel):
    """One assistant tool call."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    id: str = Field(min_length=1, alias='tool_call_id')
    name: str = Field(min_length=1)
    arguments: Any = None


class Turn(BaseModel):
    """One ordered message/turn in a multi-turn conversation."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    role: Literal['system', 'user', 'assistant', 'tool']
    content: str | None = None
    turn_index: int | None = Field(default=None, alias='index')
    think: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    clarification: bool = False
    response_source: str | None = None
    source: str | None = None
    provenance: dict[str, Any] | None = None
    scenario_snapshot_id: str | None = None
    evidence: list[Any] = Field(default_factory=list)

    @staticmethod
    def _coerce_turn_index(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            try:
                return int(value)
            except (TypeError, ValueError):
                return value
        return value

    @model_validator(mode='after')
    def _turn_index_nonnegative(self) -> Turn:
        if self.turn_index is not None and self.turn_index < 0:
            raise ValueError('turn_index must be non-negative')
        return self


class MultiTurnConversation(BaseModel):
    """Canonical multi-turn conversation payload used by validation."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    schema_version: str = Field(min_length=1)
    clarification_enabled: bool = False
    scenario_snapshot_id: str = Field(min_length=1)
    scenario_version: str | None = None
    provenance: dict[str, Any] | None = None
    tools: list[ToolSchema] = Field(default_factory=list)
    turns: list[Turn] = Field(default_factory=list, alias='messages')
    turn_sequence: list[Turn] | None = Field(default=None, alias='conversations')

    @model_validator(mode='before')
    @classmethod
    def _accept_conversations_alias(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if 'turns' not in data and 'messages' not in data and 'conversations' in data:
                data = dict(data)
                data['turns'] = data.pop('conversations')
            if 'turn_sequence' in data and 'turns' not in data and 'messages' not in data:
                data = dict(data)
                data['turns'] = data.pop('turn_sequence')
        return data

    @model_validator(mode='after')
    def _merge_turn_sequence(self) -> MultiTurnConversation:
        if self.turn_sequence:
            if self.turns:
                raise ValueError('turns and turn_sequence cannot both be provided')
            self.turns = self.turn_sequence
        self.turn_sequence = None
        return self


_DEFAULT_ALLOWED_SCHEMA_VERSIONS: tuple[str, ...] = (
    'multiturn.v1',
    'multi-turn.v1',
    'multi_turn.v1',
    'conversation.multi-turn.v1',
    'conversation.multiturn.v1',
    'sharegpt.multi-turn.v1',
    'sharegpt.multiturn.v1',
    'turns.v1',
    'turn-export.v1',
    'multi-turn-export.v1',
)


def _looks_like_schema_version(value: str) -> bool:
    lowered = value.lower()
    if value in _DEFAULT_ALLOWED_SCHEMA_VERSIONS:
        return True
    return any(token in lowered for token in ('turn', 'multi', 'conversation'))


def _normalize_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, bytes | bytearray):
        text = bytes(payload).decode('utf-8')
        payload = json.loads(text)
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise MultiTurnValidationError('multi-turn payload must be a mapping')
    data = dict(payload)

    # schema version
    if 'schema_version' not in data:
        for candidate in ('schemaVersion', 'version'):
            if candidate in data:
                data['schema_version'] = data[candidate]
                break
        if 'schema_version' not in data and isinstance(data.get('metadata'), dict):
            md = data['metadata']
            if 'schema_version' in md:
                data['schema_version'] = md['schema_version']
    if 'schema_version' not in data or data.get('schema_version') is None:
        raise MultiTurnValidationError('schema_version is required')

    # clarification switch
    if 'clarification_enabled' not in data:
        for key in (
            'clarification',
            'allow_clarification',
            'clarification_switch',
            'clarificationSwitch',
        ):
            if key in data:
                data['clarification_enabled'] = data[key]
                break
        if 'clarification_enabled' not in data and isinstance(data.get('config'), dict):
            cfg = data['config']
            for key in ('clarification_enabled', 'clarification', 'allow_clarification'):
                if key in cfg:
                    data['clarification_enabled'] = cfg[key]
                    break
        if 'clarification_enabled' not in data and isinstance(data.get('metadata'), dict):
            md = data['metadata']
            for key in ('clarification_enabled', 'clarification', 'allow_clarification'):
                if key in md:
                    data['clarification_enabled'] = md[key]
                    break
    if 'clarification_enabled' not in data:
        data['clarification_enabled'] = False

    # scenario snapshot
    if 'scenario_snapshot_id' not in data:
        for key in ('scenario_snapshot', 'snapshot_id', 'scenarioSnapshotId', 'scenarioSnapshot'):
            if key in data:
                data['scenario_snapshot_id'] = data[key]
                break
    if 'scenario_snapshot_id' not in data and isinstance(data.get('provenance'), dict) and 'scenario_snapshot_id' in data['provenance']:
        data['scenario_snapshot_id'] = data['provenance']['scenario_snapshot_id']
    if 'scenario_snapshot_id' not in data and isinstance(data.get('metadata'), dict):
        md = data['metadata']
        if 'scenario_snapshot_id' in md:
            data['scenario_snapshot_id'] = md['scenario_snapshot_id']
    if 'scenario_snapshot_id' not in data or not data.get('scenario_snapshot_id'):
        raise MultiTurnValidationError('scenario_snapshot_id is required')

    # provenance
    if 'provenance' not in data and isinstance(data.get('metadata'), dict) and 'provenance' in data['metadata']:
        data['provenance'] = data['metadata']['provenance']

    # tools
    if 'tools' not in data:
        for key in ('tool_schemas', 'declared_tools', 'toolSchema', 'available_tools'):
            if key in data:
                data['tools'] = data[key]
                break
    if 'tools' not in data:
        data['tools'] = []

    # turns
    if not any(k in data for k in ('turns', 'messages', 'conversations', 'turn_sequence')):
        for key in ('dialogue', 'history', 'chat'):
            if key in data:
                data['turns'] = data[key]
                break
    if not any(k in data for k in ('turns', 'messages', 'conversations', 'turn_sequence')):
        raise MultiTurnValidationError('turns are required')

    # normalize tools
    normalized_tools = []
    for tool in data.get('tools') or []:
        if isinstance(tool, dict):
            item = dict(tool)
            if 'parameters' not in item and 'input_schema' in item:
                item['parameters'] = item.pop('input_schema')
            if 'response' not in item and 'output_schema' in item:
                item['response'] = item.pop('output_schema')
            if 'name' not in item and 'tool_name' in item:
                item['name'] = item.pop('tool_name')
            normalized_tools.append(item)
        else:
            normalized_tools.append(tool)
    data['tools'] = normalized_tools

    # normalize turns
    raw_turns = data.get('turns') or data.get('messages') or data.get('conversations') or []
    normalized_turns = []
    for idx, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            raise MultiTurnValidationError('each turn must be a mapping')
        item = dict(turn)
        if 'role' not in item:
            for key in ('from', 'speaker', 'type', 'author', 'role_name'):
                if key in item:
                    item['role'] = item[key]
                    break
        role_map = {'human': 'user', 'gpt': 'assistant'}
        if item.get('role') in role_map:
            item['role'] = role_map[item['role']]
        if 'content' not in item:
            for key in ('value', 'text', 'message', 'output'):
                if key in item:
                    item['content'] = item[key]
                    break
        if 'tool_calls' not in item:
            for key in ('tool_calls', 'function_call', 'functions', 'calls'):
                if key in item:
                    item['tool_calls'] = item[key]
                    break
        if 'tool_call_id' not in item:
            for key in ('call_id', 'id'):
                if key in item and item.get('role') == 'tool':
                    item['tool_call_id'] = item[key]
                    break
        if 'turn_index' not in item and 'index' not in item:
            for key in ('order', 'sequence', 'turn', 'position'):
                if key in item:
                    item['turn_index'] = item[key]
                    break
        if 'turn_index' not in item and 'index' not in item:
            item['turn_index'] = idx
        tcs = item.get('tool_calls')
        if isinstance(tcs, dict):
            tcs = [tcs]
        if isinstance(tcs, list):
            norm_tcs = []
            for tc in tcs:
                if isinstance(tc, dict):
                    x = dict(tc)
                    if 'id' not in x and 'tool_call_id' in x:
                        x['id'] = x.pop('tool_call_id')
                    if 'name' not in x and 'function' in x and isinstance(x['function'], dict):
                        x['name'] = x['function'].get('name')
                        if 'arguments' not in x:
                            x['arguments'] = x['function'].get('arguments')
                    if 'arguments' not in x and 'parameters' in x:
                        x['arguments'] = x.pop('parameters')
                    norm_tcs.append(x)
                else:
                    norm_tcs.append(tc)
            item['tool_calls'] = norm_tcs
        if 'provenance' not in item and 'source' in item and isinstance(item['source'], dict):
            item['provenance'] = item['source']
        if 'scenario_snapshot_id' not in item and isinstance(item.get('provenance'), dict) and 'scenario_snapshot_id' in item['provenance']:
            item['scenario_snapshot_id'] = item['provenance']['scenario_snapshot_id']
        if 'response_source' not in item:
            for key in ('source_type', 'origin', 'provenance_source'):
                if key in item:
                    item['response_source'] = item[key]
                    break
        normalized_turns.append(item)
    data['turns'] = normalized_turns
    for key in ('messages', 'conversations', 'turn_sequence', 'dialogue', 'history', 'chat'):
        data.pop(key, None)

    # top-level unknown fields
    allowed_top = {
        'schema_version',
        'clarification_enabled',
        'scenario_snapshot_id',
        'scenario_version',
        'provenance',
        'tools',
        'turns',
    }
    for key in list(data.keys()):
        if key not in allowed_top:
            raise MultiTurnValidationError(f'unknown field: {key}')

    return data


def _basic_type_ok(value: Any, schema_type: str | None) -> bool:
    if schema_type is None:
        return True
    if schema_type == 'string':
        return isinstance(value, str)
    if schema_type == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == 'number':
        return isinstance(value, int | float) and not isinstance(value, bool)
    if schema_type == 'boolean':
        return isinstance(value, bool)
    if schema_type == 'array':
        return isinstance(value, list)
    if schema_type == 'object':
        return isinstance(value, dict)
    return True


def _validate_against_schema(value: Any, schema: dict[str, Any] | None, *, context: str) -> None:
    if not schema or not isinstance(schema, dict):
        return
    schema_type = schema.get('type')
    if not _basic_type_ok(value, schema_type):
        raise MultiTurnValidationError(f'{context} type must be {schema_type}')
    if isinstance(value, dict):
        properties = schema.get('properties')
        required = schema.get('required') or []
        if isinstance(required, list):
            for field in required:
                if field not in value:
                    raise MultiTurnValidationError(f'{context} missing required field {field}')
        if isinstance(properties, dict):
            for key, val in value.items():
                if key in properties and isinstance(properties[key], dict):
                    _validate_against_schema(val, properties[key], context=f'{context}.{key}')
            if schema.get('additionalProperties') is False:
                for key in value:
                    if key not in properties:
                        raise MultiTurnValidationError(f'{context} contains unknown field {key}')
    if isinstance(value, list):
        item_schema = schema.get('items')
        if isinstance(item_schema, dict):
            for item in value:
                _validate_against_schema(item, item_schema, context=context)
def validate_multi_turn_conversation(
    payload, *, clarification_enabled=None, allowed_schema_versions=None, require_provenance=True
):
    data = _normalize_payload(payload)
    if clarification_enabled is not None:
        data['clarification_enabled'] = bool(clarification_enabled)
    for tool in data.get('tools') or []:
        if isinstance(tool, dict) and 'name' in tool and not str(tool['name']).strip():
            raise MultiTurnValidationError('tool name must not be blank')
    # coerce turn_index
    for turn in data.get('turns') or []:
        if isinstance(turn, dict) and 'turn_index' in turn and turn['turn_index'] is not None:
            with contextlib.suppress(TypeError, ValueError):
                turn['turn_index'] = int(turn['turn_index'])
    version = str(data.get('schema_version'))
    if allowed_schema_versions is not None:
        allowed = tuple(allowed_schema_versions)
        if version not in allowed:
            raise MultiTurnValidationError(
                f'schema_version must be one of {allowed}, got {version}'
            )
    else:
        if version not in _DEFAULT_ALLOWED_SCHEMA_VERSIONS and not _looks_like_schema_version(
            version
        ):
            raise MultiTurnValidationError(f'schema_version is invalid: {version}')
    try:
        conv = MultiTurnConversation.model_validate(data)
    except ValidationError as exc:
        raise MultiTurnValidationError(str(exc)) from exc

    tools_by_name = {t.name: t for t in conv.tools}
    if len(tools_by_name) != len(conv.tools):
        raise MultiTurnValidationError('duplicate tool names are not allowed')
    for tool in conv.tools:
        if not tool.name.strip():
            raise MultiTurnValidationError('tool name must not be blank')
        params = tool.parameters or {}
        if not isinstance(params, dict):
            raise MultiTurnValidationError(f'tool {tool.name}: parameters must be an object schema')
        if params and params.get('type') not in (None, 'object'):
            raise MultiTurnValidationError(f'tool {tool.name}: parameters type must be object')
        if tool.response is not None and not isinstance(tool.response, dict):
            raise MultiTurnValidationError(f'tool {tool.name}: response schema must be an object')

    if not conv.scenario_snapshot_id.strip():
        raise MultiTurnValidationError('scenario_snapshot_id must not be blank')
    for turn in conv.turns:
        if (
            turn.scenario_snapshot_id is not None
            and turn.scenario_snapshot_id != conv.scenario_snapshot_id
        ):
            raise MultiTurnValidationError('scenario snapshot must remain stable across turns')
    if conv.provenance and isinstance(conv.provenance, dict) and conv.provenance.get('scenario_snapshot_id') not in (None, conv.scenario_snapshot_id):
        raise MultiTurnValidationError('scenario snapshot must remain stable across turns')

    if not conv.turns:
        raise MultiTurnValidationError('turn sequence must not be empty')
    indices = [t.turn_index for t in conv.turns if t.turn_index is not None]
    if indices and indices != sorted(indices):
        raise MultiTurnValidationError('turn sequence must be ordered by turn_index')

    roles = [t.role for t in conv.turns]
    first_non_system = next((r for r in roles if r != 'system'), None)
    if first_non_system != 'user':
        raise MultiTurnValidationError('turn sequence must start with a user turn')
    if roles.count('system') > 1:
        raise MultiTurnValidationError('only one system turn is allowed')
    if 'system' in roles and roles.index('system') != 0:
        raise MultiTurnValidationError('system turn must be first')

    user_indices = [i for i, t in enumerate(conv.turns) if t.role == 'user']
    extra_user_turns = user_indices[1:]
    if not conv.clarification_enabled and extra_user_turns:
        raise MultiTurnValidationError('clarification is disabled: no extra user turns are allowed')
    if conv.clarification_enabled:
        for i in extra_user_turns:
            turn = conv.turns[i]
            if not (turn.clarification or turn.response_source):
                raise MultiTurnValidationError('clarification user turn must declare source')
            if turn.response_source not in (
                None,
                'user',
                'synthetic',
                'scenario_field',
                'simulated',
                'provided',
            ):
                raise MultiTurnValidationError('clarification response source must be declared')

    pending: list[str] = []
    for turn in conv.turns:
        if turn.role == 'assistant':
            for tc in turn.tool_calls:
                if tc.name not in tools_by_name:
                    raise MultiTurnValidationError(f'unknown tool reference: {tc.name}')
                tool = tools_by_name[tc.name]
                args = tc.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError as exc:
                        raise MultiTurnValidationError("tool call arguments must be valid JSON") from exc
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    raise MultiTurnValidationError('tool call arguments must be an object')
                _validate_against_schema(
                    args, tool.parameters, context=f'tool call {tc.name} arguments'
                )
                if tc.id in pending:
                    raise MultiTurnValidationError('duplicate tool call id')
                pending.append(tc.id)
        elif turn.role == 'tool':
            if not turn.tool_call_id:
                raise MultiTurnValidationError('tool response must reference a tool call id')
            if turn.tool_call_id not in pending:
                raise MultiTurnValidationError('tool response has no matching tool call')
            pending.remove(turn.tool_call_id)
            if isinstance(turn.content, str):
                try:
                    parsed = json.loads(turn.content)
                except json.JSONDecodeError:
                    parsed = turn.content
            else:
                parsed = turn.content
            tool_name = None
            for t in conv.turns:
                if t.role == 'assistant':
                    for tc in t.tool_calls:
                        if tc.id == turn.tool_call_id:
                            tool_name = tc.name
            if tool_name and tool_name in tools_by_name:
                tool = tools_by_name[tool_name]
                if tool.response is not None:
                    _validate_against_schema(
                        parsed, tool.response, context=f'tool response {tool_name}'
                    )
            if require_provenance and not (turn.provenance or turn.source or turn.response_source):
                raise MultiTurnValidationError('tool response provenance is required')
    if pending:
        raise MultiTurnValidationError('assistant tool call has no matching tool response')

    if conv.turns[-1].role != 'assistant':
        raise MultiTurnValidationError('turn sequence must end with an assistant turn')

    return conv



def validate_turn_sequence(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_tool_calls(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_tool_pairing(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_response_provenance(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_scenario_snapshot(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_clarification_switch(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_multi_turn_export(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_turn_export(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_conversation(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_multi_turn(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_turns(payload, **kwargs):
    return validate_multi_turn_conversation(payload, **kwargs)


def read_multi_turn_jsonl(content, *, require_approved=True, **kwargs):
    if isinstance(content, bytes | bytearray):
        text = bytes(content).decode('utf-8')
    else:
        text = str(content)
    records = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise MultiTurnValidationError(f'invalid JSON on line {line_no}') from exc
        validate_multi_turn_conversation(obj, **kwargs)
        records.append(obj)
    return records

__all__ = [
    'MultiTurnConversation',
    'MultiTurnValidationError',
    'ToolSchema',
    'ToolCall',
    'Turn',
    'validate_multi_turn_conversation',
    'validate_turn_sequence',
    'validate_tool_calls',
    'validate_tool_pairing',
    'validate_response_provenance',
    'validate_scenario_snapshot',
    'validate_clarification_switch',
    'validate_multi_turn_export',
    'validate_turn_export',
    'validate_conversation',
    'validate_multi_turn',
    'validate_turns',
    'read_multi_turn_jsonl',
]
