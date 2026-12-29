"""Focused validation for multi-turn, tool, and clarification export payloads.

This module is intentionally separate from ``business_core.datasets`` so the
existing single-turn readers remain untouched. It exposes a small, explicit
validation API plus a deterministic JSONL serializer/reader for the existing
multi-turn format boundary. Later exporter wiring (TODO 8.13) can call
``validate_multi_turn_conversation`` before serialising a multi-turn artifact.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from business_core.datasets import DatasetStatus, DatasetValidationError

_MISSING = object()

# Strict set of supported multi-turn schema versions. Unknown values must fail
# instead of matching loose substrings such as "turn" or "multi".
SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = (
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


class MultiTurnValidationError(DatasetValidationError):
    """Validation failure raised for invalid multi-turn export payloads."""


class ToolSchema(BaseModel):
    """Declared schema for one tool available to a multi-turn conversation."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    name: str = Field(min_length=1)
    description: str = ''
    parameters: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] | None = None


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
    status: DatasetStatus = DatasetStatus.DRAFT
    tools: list[ToolSchema] = Field(default_factory=list)
    turns: list[Turn] = Field(default_factory=list, alias='messages')
    turn_sequence: list[Turn] | None = Field(default=None, alias='conversations')


def _take_alias(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Consume the first present key and remove every alias spelling."""

    found: Any = _MISSING
    for key in keys:
        if key in data:
            value = data.pop(key)
            if found is _MISSING:
                found = value
    return found


def _first_metadata_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    return _MISSING


def _normalize_tools(raw_tools: Any) -> list[Any]:
    if raw_tools is _MISSING or raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise MultiTurnValidationError('tools must be a list')
    normalized: list[Any] = []
    for tool in raw_tools:
        if not isinstance(tool, dict):
            normalized.append(tool)
            continue
        item = dict(tool)
        if 'parameters' not in item and 'input_schema' in item:
            item['parameters'] = item.pop('input_schema')
        item.pop('input_schema', None)
        if 'response' not in item and 'output_schema' in item:
            item['response'] = item.pop('output_schema')
        item.pop('output_schema', None)
        if 'name' not in item and 'tool_name' in item:
            item['name'] = item.pop('tool_name')
        item.pop('tool_name', None)
        normalized.append(item)
    return normalized


def _normalize_tool_calls(raw_calls: Any) -> Any:
    if raw_calls is _MISSING or raw_calls is None:
        return []
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return raw_calls
    normalized: list[Any] = []
    for call in raw_calls:
        if not isinstance(call, dict):
            normalized.append(call)
            continue
        item = dict(call)
        if 'id' not in item and 'tool_call_id' in item:
            item['id'] = item.pop('tool_call_id')
        item.pop('tool_call_id', None)
        if 'function' in item:
            function = item.pop('function')
            if isinstance(function, dict):
                if 'name' not in item and 'name' in function:
                    item['name'] = function['name']
                if 'arguments' not in item and 'arguments' in function:
                    item['arguments'] = function['arguments']
        if 'arguments' not in item and 'parameters' in item:
            item['arguments'] = item.pop('parameters')
        item.pop('parameters', None)
        normalized.append(item)
    return normalized


def _normalize_turns(raw_turns: Any) -> list[Any]:
    if raw_turns is _MISSING or raw_turns is None:
        raise MultiTurnValidationError('turns are required')
    if not isinstance(raw_turns, list):
        raise MultiTurnValidationError('turns must be a list')
    role_map = {'human': 'user', 'gpt': 'assistant'}
    normalized: list[Any] = []
    for index, raw_turn in enumerate(raw_turns):
        if not isinstance(raw_turn, dict):
            raise MultiTurnValidationError('each turn must be a mapping')
        item = dict(raw_turn)
        if 'role' not in item:
            role = _take_alias(item, ('from', 'speaker', 'type', 'author', 'role_name'))
            if role is not _MISSING:
                item['role'] = role
        else:
            _take_alias(item, ('from', 'speaker', 'type', 'author', 'role_name'))
        if item.get('role') in role_map:
            item['role'] = role_map[item['role']]

        if 'content' not in item:
            content = _take_alias(item, ('value', 'text', 'message', 'output'))
            if content is not _MISSING:
                item['content'] = content
        else:
            _take_alias(item, ('value', 'text', 'message', 'output'))

        if 'tool_calls' not in item:
            calls = _take_alias(item, ('function_call', 'functions', 'calls'))
            if calls is not _MISSING:
                item['tool_calls'] = calls
        else:
            _take_alias(item, ('function_call', 'functions', 'calls'))
        if 'tool_calls' in item:
            item['tool_calls'] = _normalize_tool_calls(item['tool_calls'])

        if 'turn_index' not in item:
            turn_index = _take_alias(item, ('index', 'order', 'sequence', 'turn', 'position'))
            if turn_index is not _MISSING:
                item['turn_index'] = turn_index
        else:
            _take_alias(item, ('index', 'order', 'sequence', 'turn', 'position'))
        if 'turn_index' not in item:
            item['turn_index'] = index

        if 'tool_call_id' not in item:
            call_id = _take_alias(item, ('call_id', 'id'))
            if call_id is not _MISSING and item.get('role') == 'tool':
                item['tool_call_id'] = call_id
        elif item.get('role') == 'tool':
            _take_alias(item, ('call_id', 'id'))
        if item.get('role') == 'tool':
            item.pop('call_id', None)
            item.pop('id', None)

        if 'provenance' not in item:
            source = item.get('source', _MISSING)
            if isinstance(source, dict):
                item['provenance'] = item.pop('source')
        elif isinstance(item.get('source'), dict):
            item.pop('source')
        if (
            'scenario_snapshot_id' not in item
            and isinstance(item.get('provenance'), dict)
            and 'scenario_snapshot_id' in item['provenance']
        ):
            item['scenario_snapshot_id'] = item['provenance']['scenario_snapshot_id']

        if 'response_source' not in item:
            response_source = _take_alias(item, ('source_type', 'origin', 'provenance_source'))
            if response_source is not _MISSING:
                item['response_source'] = response_source
        else:
            _take_alias(item, ('source_type', 'origin', 'provenance_source'))
        normalized.append(item)
    return normalized


def _normalize_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, bytes | bytearray):
        original = json.loads(bytes(payload).decode('utf-8'))
    elif isinstance(payload, str):
        original = json.loads(payload)
    else:
        original = payload
    if not isinstance(original, dict):
        raise MultiTurnValidationError('multi-turn payload must be a mapping')
    data = dict(original)

    metadata_raw = data.pop('metadata', _MISSING)
    if metadata_raw is not _MISSING and not isinstance(metadata_raw, dict):
        raise MultiTurnValidationError('metadata must be an object')
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}

    config_raw = data.pop('config', _MISSING)
    if config_raw is not _MISSING and not isinstance(config_raw, dict):
        raise MultiTurnValidationError('config must be an object')
    config: dict[str, Any] = config_raw if isinstance(config_raw, dict) else {}

    # schema version
    schema_version = _take_alias(data, ('schema_version', 'schemaVersion', 'version'))
    if schema_version is _MISSING:
        schema_version = metadata.get('schema_version', _MISSING)
    if schema_version is _MISSING or schema_version is None:
        raise MultiTurnValidationError('schema_version is required')
    data['schema_version'] = schema_version

    # clarification switch
    clarification = _take_alias(
        data,
        (
            'clarification_enabled',
            'clarification',
            'allow_clarification',
            'clarification_switch',
            'clarificationSwitch',
        ),
    )
    if clarification is _MISSING:
        clarification = _first_metadata_value(
            config, ('clarification_enabled', 'clarification', 'allow_clarification')
        )
    if clarification is _MISSING:
        clarification = _first_metadata_value(
            metadata, ('clarification_enabled', 'clarification', 'allow_clarification')
        )
    data['clarification_enabled'] = False if clarification is _MISSING else clarification

    # review status
    status = _take_alias(data, ('status', 'review_status', 'approval_status'))
    if status is _MISSING:
        status = _first_metadata_value(metadata, ('status', 'review_status', 'approval_status'))
    if status is _MISSING:
        status = DatasetStatus.DRAFT.value
    data['status'] = status

    # provenance and scenario snapshot
    provenance = _take_alias(data, ('provenance',))
    if provenance is _MISSING:
        provenance = metadata.get('provenance', _MISSING)
    if provenance is not _MISSING:
        data['provenance'] = provenance

    snapshot = _take_alias(
        data,
        (
            'scenario_snapshot_id',
            'scenario_snapshot',
            'snapshot_id',
            'scenarioSnapshotId',
            'scenarioSnapshot',
        ),
    )
    if (
        snapshot is _MISSING
        and isinstance(data.get('provenance'), dict)
        and 'scenario_snapshot_id' in data['provenance']
    ):
        snapshot = data['provenance']['scenario_snapshot_id']
    if snapshot is _MISSING:
        snapshot = metadata.get('scenario_snapshot_id', _MISSING)
    if snapshot is _MISSING or not snapshot:
        raise MultiTurnValidationError('scenario_snapshot_id is required')
    data['scenario_snapshot_id'] = snapshot

    # tools
    tools = _take_alias(
        data, ('tools', 'tool_schemas', 'declared_tools', 'toolSchema', 'available_tools')
    )
    data['tools'] = _normalize_tools(tools)

    # turns
    turns = _take_alias(
        data,
        (
            'turns',
            'messages',
            'conversations',
            'turn_sequence',
            'dialogue',
            'history',
            'chat',
        ),
    )
    data['turns'] = _normalize_turns(turns)

    allowed_top = {
        'schema_version',
        'clarification_enabled',
        'scenario_snapshot_id',
        'scenario_version',
        'provenance',
        'status',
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
    payload: Any,
    *,
    clarification_enabled: bool | None = None,
    allowed_schema_versions: Iterable[str] | None = None,
    require_provenance: bool = True,
    require_approved: bool = False,
) -> MultiTurnConversation:
    """Validate a multi-turn conversation payload and return the parsed model."""

    data = _normalize_payload(payload)
    if clarification_enabled is not None:
        data['clarification_enabled'] = bool(clarification_enabled)

    for tool in data.get('tools') or []:
        if isinstance(tool, dict) and 'name' in tool and not str(tool['name']).strip():
            raise MultiTurnValidationError('tool name must not be blank')

    for turn in data.get('turns') or []:
        if isinstance(turn, dict) and 'turn_index' in turn:
            raw_index = turn['turn_index']
            if isinstance(raw_index, bool):
                raise MultiTurnValidationError('turn_index must be an integer')
            if raw_index is not None:
                with contextlib.suppress(TypeError, ValueError):
                    turn['turn_index'] = int(raw_index)

    supported = (
        tuple(allowed_schema_versions)
        if allowed_schema_versions is not None
        else SUPPORTED_SCHEMA_VERSIONS
    )
    version = str(data.get('schema_version'))
    if version not in supported:
        raise MultiTurnValidationError(f'schema_version must be one of {supported}, got {version}')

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

    if require_approved and conv.status is not DatasetStatus.APPROVED:
        raise MultiTurnValidationError(f'status must be approved, got {conv.status.value}')

    if not conv.scenario_snapshot_id.strip():
        raise MultiTurnValidationError('scenario_snapshot_id must not be blank')
    for turn in conv.turns:
        if (
            turn.scenario_snapshot_id is not None
            and turn.scenario_snapshot_id != conv.scenario_snapshot_id
        ):
            raise MultiTurnValidationError('scenario snapshot must remain stable across turns')
    if (
        conv.provenance
        and isinstance(conv.provenance, dict)
        and conv.provenance.get('scenario_snapshot_id') not in (None, conv.scenario_snapshot_id)
    ):
        raise MultiTurnValidationError('scenario snapshot must remain stable across turns')

    if not conv.turns:
        raise MultiTurnValidationError('turn sequence must not be empty')
    indices = [t.turn_index for t in conv.turns]
    if any(index is None for index in indices):
        raise MultiTurnValidationError('every turn must have a turn_index')
    numeric_indices = [int(index) for index in indices if index is not None]
    if len(numeric_indices) != len(set(numeric_indices)):
        raise MultiTurnValidationError('turn sequence must have distinct turn_index values')
    if numeric_indices != sorted(numeric_indices):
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

    seen_call_ids: set[str] = set()
    pending: list[str] = []
    call_tool_names: dict[str, str] = {}
    for turn in conv.turns:
        if turn.role == 'assistant':
            for tc in turn.tool_calls:
                if not tc.id.strip():
                    raise MultiTurnValidationError('tool call id must not be blank')
                if tc.name not in tools_by_name:
                    raise MultiTurnValidationError(f'unknown tool reference: {tc.name}')
                if tc.id in seen_call_ids:
                    raise MultiTurnValidationError(f'duplicate tool call id: {tc.id}')
                tool = tools_by_name[tc.name]
                args = tc.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError as exc:
                        raise MultiTurnValidationError(
                            'tool call arguments must be valid JSON'
                        ) from exc
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    raise MultiTurnValidationError('tool call arguments must be an object')
                _validate_against_schema(
                    args, tool.parameters, context=f'tool call {tc.name} arguments'
                )
                seen_call_ids.add(tc.id)
                call_tool_names[tc.id] = tc.name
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
            tool_name = call_tool_names.get(turn.tool_call_id)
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


def validate_turn_sequence(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_tool_calls(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_tool_pairing(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_response_provenance(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_scenario_snapshot(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_clarification_switch(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_multi_turn_export(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_turn_export(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_conversation(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_multi_turn(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def validate_turns(payload: Any, **kwargs: Any) -> MultiTurnConversation:
    return validate_multi_turn_conversation(payload, **kwargs)


def serialize_multi_turn_jsonl(records: Iterable[Any]) -> bytes:
    """Validate and serialize multi-turn records as deterministic JSONL bytes."""

    lines: list[str] = []
    for record in records:
        if isinstance(record, MultiTurnConversation):
            raw = record.model_dump(mode='json', by_alias=False, exclude_none=True)
        else:
            raw = record
        conv = validate_multi_turn_conversation(raw)
        payload = conv.model_dump(mode='json', by_alias=False, exclude_none=True)
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
    if not lines:
        return b''
    return ('\n'.join(lines) + '\n').encode('utf-8')


def read_multi_turn_jsonl(
    content: bytes | str,
    *,
    require_approved: bool = True,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Read and validate deterministic multi-turn JSONL records.

    Production/default reads require an approved review status. Callers doing
    preview or testing work may explicitly pass ``require_approved=False``.
    """

    if isinstance(content, bytes | bytearray):
        text = bytes(content).decode('utf-8')
    else:
        text = str(content)
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise MultiTurnValidationError(f'invalid JSON on line {line_no}') from exc
        validate_multi_turn_conversation(obj, require_approved=require_approved, **kwargs)
        records.append(obj)
    return records


__all__ = [
    'MultiTurnConversation',
    'MultiTurnValidationError',
    'SUPPORTED_SCHEMA_VERSIONS',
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
    'serialize_multi_turn_jsonl',
    'read_multi_turn_jsonl',
]
