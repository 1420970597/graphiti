"""Focused validation for multi-turn, tool, and clarification export payloads.

The canonical conversation contract is ``conversation.multi-turn.v1`` from
``business_core.datasets`` (``DatasetConversation``/``DatasetConversationTurn``).
This module validates export-boundary payloads for ordered turns, tool schema and
call/result pairing, explicit ``tool_result_source`` provenance, clarification
turns and ``user_source`` provenance, review approval state, and provides a
deterministic strict-JSONL serializer/reader. It also preserves the extended
TODO 6.11/6.12 canonical fields (tool schema versions, call indexes, step/decision
chain bindings, clarification context) while the ShareGPT and Alpaca
exporter/reader implementations in ``business_core.datasets`` wire the versioned
multi-turn record contracts; GRPO, DPO and LLaMA-Factory packages reject
multi-turn samples explicitly.

Supported JSON Schema subset for declared tool parameters/response:
``type`` (string/integer/number/boolean/array/object/null), ``properties``,
``required``, boolean ``additionalProperties`` (``false`` rejects undeclared
properties), ``enum``, and ``items``. Only these keywords are supported;
unsupported keywords or malformed schema values are rejected before calls or
responses are validated.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    MAX_CONVERSATION_STEPS,
    MAX_CONVERSATION_TOOLS,
    MAX_CONVERSATION_TURNS,
    MAX_MULTI_TURN_CONFIG_BYTES,
    ConversationMode,
    ConversationTurnRole,
    DatasetConversation,
    DatasetConversationTurn,
    DatasetStatus,
    DatasetValidationError,
    GenerationStageProvenance,
    MultiTurnStep,
    MultiTurnStepKind,
    _has_non_finite_json_number,
    _is_nonblank,
    _read_jsonl,
    _strict_json_dumps,
    _strict_json_loads,
    _validate_evidence_reference_payload,
)
from business_core.documents import EvidenceRef
from business_core.tool_schemas import ToolSchemaError, canonical_json_text
from business_core.tool_schemas import (
    validate_tool_payload as validate_canonical_tool_payload,
)
from business_core.tool_schemas import (
    validate_tool_schema_definition as validate_canonical_tool_schema,
)

_MISSING = object()

_CLARIFICATION_SWITCH_KEYS: tuple[str, ...] = (
    'clarification_enabled',
    'clarification',
    'allow_clarification',
    'clarification_switch',
    'clarificationSwitch',
)

# Strict supported multi-turn conversation schema versions. The current base
# contract defines conversation.multi-turn.v1; unknown versions fail closed.
SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = (CONVERSATION_SCHEMA_VERSION,)

CLARIFICATION_RESPONSE_SOURCES: tuple[str, ...] = (
    'user',
    'synthetic',
    'synthetic_user',
    'scenario_field',
)

TOOL_RESULT_PROVENANCE_ORIGINS: tuple[str, ...] = (
    'user_provided',
    'controlled_simulation',
    'approved_read_only_source',
)

CANONICAL_TOOL_RESULT_SOURCE_KINDS: tuple[str, ...] = (
    'user_provided',
    'controlled_simulation',
    'approved_read_only',
)

CANONICAL_CLARIFICATION_USER_SOURCE_KINDS: tuple[str, ...] = (
    'user_provided',
    'synthetic_user_simulator',
    'scenario_field',
)

_JSON_SCHEMA_TYPES = frozenset(
    {'string', 'integer', 'number', 'boolean', 'array', 'object', 'null'}
)


class MultiTurnValidationError(DatasetValidationError):
    """Validation failure raised for invalid multi-turn export payloads."""


class ToolSchema(BaseModel):
    """Declared schema for one tool available to a multi-turn conversation."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    name: str = Field(min_length=1)
    schema_version: str | None = None
    description: str = ''
    parameters: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] | None = None


class ToolCall(BaseModel):
    """One assistant tool call, normalized from flat or OpenAI/ShareGPT shapes."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    id: str = Field(min_length=1, alias='tool_call_id')
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    schema_version: str | None = None
    call_index: int | None = Field(default=None, ge=0)
    step_id: str | None = None
    decision_chain_step_ids: list[str] | None = None


class Turn(BaseModel):
    """One ordered turn aligned with DatasetConversationTurn plus export fields."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    turn_index: int = Field(ge=0)
    turn_id: str = Field(min_length=1, max_length=200)
    role: ConversationTurnRole
    question: str | None = None
    think: str | None = None
    answer: str | None = None
    content: str | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    depends_on: list[int] = Field(default_factory=list)
    think_provenance: GenerationStageProvenance | None = None
    answer_provenance: GenerationStageProvenance | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    schema_version: str | None = None
    call_index: int | None = Field(default=None, ge=0)
    tool_result_source: dict[str, Any] | None = None
    step_id: str | None = None
    decision_chain_step_ids: list[str] | None = None
    response_source: str | None = None
    clarification: bool | dict[str, Any] = False
    clarification_trigger_id: str | None = None
    user_source: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None


class MultiTurnConversation(BaseModel):
    """Versioned conversation aligned with DatasetConversation.multi-turn.v1."""

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    schema_version: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1, max_length=200)
    mode: ConversationMode = ConversationMode.MULTI_TURN
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario_snapshot_id: str = Field(min_length=1, max_length=300)
    graph_scope: str = Field(min_length=1, max_length=200)
    include_think: bool
    clarification_enabled: bool = False
    status: DatasetStatus = DatasetStatus.DRAFT
    decision_chain_id: str | None = None
    decision_chain_version: int | None = Field(default=None, ge=1)
    scenario_chain_pair_id: str | None = None
    tools: list[ToolSchema] = Field(default_factory=list)
    steps: list[dict[str, Any]] | None = None
    turns: list[Turn] = Field(default_factory=list)
    _status_provided: bool = PrivateAttr(default=False)

    @model_validator(mode='after')
    def _turns_bounds(self) -> MultiTurnConversation:
        if len(self.turns) < 2 or len(self.turns) > MAX_CONVERSATION_TURNS:
            raise ValueError(
                f'conversation must contain between 2 and {MAX_CONVERSATION_TURNS} turns'
            )
        return self


def _take_alias(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Consume aliases and reject conflicting values for the same canonical key."""

    found: Any = _MISSING
    found_key: str | None = None
    for key in keys:
        if key not in data:
            continue
        value = data.pop(key)
        if found is _MISSING:
            found = value
            found_key = key
        elif value != found:
            raise MultiTurnValidationError(f'conflicting alias fields: {found_key} and {key}')
    return found


def _merge_alias_pair(label: str, left: Any, right: Any) -> Any:
    if left is _MISSING:
        return right
    if right is _MISSING:
        return left
    if left != right:
        raise MultiTurnValidationError(f'conflicting alias fields for {label}')
    return left


def _metadata_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> Any:
    found: Any = _MISSING
    found_key: str | None = None
    for key in keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if found is _MISSING:
            found = value
            found_key = key
        elif value != found:
            raise MultiTurnValidationError(
                f'conflicting metadata alias fields: {found_key} and {key}'
            )
    return found


def _keep_same_value(label: str, primary: Any, secondary: Any) -> Any:
    if primary is _MISSING:
        return secondary
    if secondary is _MISSING:
        return primary
    if primary != secondary:
        raise MultiTurnValidationError(f'conflicting alias fields for {label}')
    return primary


def _clarification_switch_value(
    data: dict[str, Any],
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> Any:
    """Resolve the clarification switch aliases across payload layers."""

    value = _take_alias(data, _CLARIFICATION_SWITCH_KEYS)
    for layer in (config, metadata):
        layer_value = _metadata_value(layer, _CLARIFICATION_SWITCH_KEYS)
        value = _keep_same_value('clarification_enabled', value, layer_value)
    return value


def _inject_wrapper_alias(
    wrapper: dict[str, Any],
    key: str,
    value: Any,
    *,
    label: str,
) -> None:
    if value is _MISSING:
        return
    if key not in wrapper:
        wrapper[key] = value
    elif wrapper[key] != value:
        raise MultiTurnValidationError(f'conflicting alias fields for {label}')


def _parse_json_value_strict(value: str, *, context: str) -> Any:
    try:
        return _strict_json_loads(value, context=context)
    except MultiTurnValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise MultiTurnValidationError(f'{context} is not valid JSON') from exc
    except DatasetValidationError as exc:
        raise MultiTurnValidationError(str(exc)) from exc


def _normalize_tool_calls(raw_calls: Any) -> list[Any]:
    if raw_calls is _MISSING or raw_calls is None:
        return []
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return raw_calls
    normalized: list[Any] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict):
            normalized.append(raw_call)
            continue
        item = dict(raw_call)
        call_id = _take_alias(item, ('id', 'tool_call_id'))
        nested = _take_alias(item, ('function',))
        nested_name: Any = _MISSING
        nested_arguments: Any = _MISSING
        if nested is not _MISSING:
            if not isinstance(nested, dict):
                raise MultiTurnValidationError('tool call function must be an object')
            function = dict(nested)
            nested_name = _take_alias(function, ('name',))
            nested_arguments = _take_alias(function, ('arguments', 'parameters'))
            function.pop('type', None)
            if function:
                raise MultiTurnValidationError(
                    f'unknown tool call function fields: {sorted(function)}'
                )
        flat_name = _take_alias(item, ('name', 'tool_name'))
        flat_arguments = _take_alias(item, ('arguments', 'parameters'))
        name = _merge_alias_pair('tool call name', flat_name, nested_name)
        arguments = _merge_alias_pair('tool call arguments', flat_arguments, nested_arguments)
        call_type = _take_alias(item, ('type',))
        if call_type is not _MISSING and call_type != 'function':
            raise MultiTurnValidationError('tool call type must be function')
        schema_version = _take_alias(item, ('schema_version',))
        call_index = _take_alias(item, ('call_index',))
        step_id = _take_alias(item, ('step_id',))
        chain_ids = _take_alias(item, ('decision_chain_step_ids',))
        if item:
            raise MultiTurnValidationError(f'unknown tool call fields: {sorted(item)}')
        if call_id is _MISSING or not isinstance(call_id, str) or not call_id.strip():
            raise MultiTurnValidationError('tool call id must be a nonblank string')
        if name is _MISSING or not isinstance(name, str) or not name.strip():
            raise MultiTurnValidationError('tool call name must be a nonblank string')
        if arguments is _MISSING or arguments is None:
            parsed_arguments: Any = {}
        elif isinstance(arguments, str):
            parsed_arguments = _parse_json_value_strict(
                arguments, context=f'tool call {name} arguments'
            )
            if parsed_arguments is None:
                parsed_arguments = {}
        else:
            parsed_arguments = arguments
        if not isinstance(parsed_arguments, dict):
            raise MultiTurnValidationError('tool call arguments must be a JSON object')
        normalized_call: dict[str, Any] = {
            'id': call_id,
            'name': name,
            'arguments': parsed_arguments,
        }
        if schema_version is not _MISSING and schema_version is not None:
            normalized_call['schema_version'] = schema_version
        if call_index is not _MISSING and call_index is not None:
            normalized_call['call_index'] = call_index
        if step_id is not _MISSING and step_id is not None:
            normalized_call['step_id'] = step_id
        if chain_ids is not _MISSING and chain_ids is not None:
            normalized_call['decision_chain_step_ids'] = chain_ids
        normalized.append(normalized_call)
    return normalized


def _normalize_tools(raw_tools: Any) -> list[Any]:
    if raw_tools is _MISSING or raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise MultiTurnValidationError('tools must be a list')
    normalized: list[Any] = []
    for raw_tool in raw_tools:
        if not isinstance(raw_tool, dict):
            normalized.append(raw_tool)
            continue
        item = dict(raw_tool)
        name = _take_alias(item, ('name', 'tool_name'))
        parameters = _take_alias(
            item, ('parameters', 'parameters_schema', 'input_schema', 'inputSchema')
        )
        response = _take_alias(
            item, ('response', 'response_schema', 'output_schema', 'outputSchema')
        )
        if name is not _MISSING:
            item['name'] = name
        if parameters is not _MISSING:
            item['parameters'] = parameters
        if response is not _MISSING:
            item['response'] = response
        normalized.append(item)
    return normalized


def _normalize_role_and_fields(raw_turn: dict[str, Any]) -> Any:
    item = dict(raw_turn)
    # Canonical DatasetConversationTurn dumps carry optional fields that are
    # absent from this export-boundary schema until their dedicated slice lands;
    # drop only their empty defaults.
    for optional_key in (
        'step_id',
        'tool_name',
        'schema_version',
        'call_index',
        'tool_result_source',
        'clarification_trigger_id',
    ):
        if optional_key in item and item[optional_key] is None:
            item.pop(optional_key)
    clarification = item.get('clarification')
    if 'clarification' in item and clarification is None:
        item.pop('clarification')
    elif 'clarification' in item and not isinstance(clarification, (bool, dict)):
        raise MultiTurnValidationError('clarification must be a boolean or object')
    user_source = item.get('user_source', _MISSING)
    if user_source is _MISSING or user_source is None:
        item.pop('user_source', None)
    elif not isinstance(user_source, dict):
        raise MultiTurnValidationError('user_source must be an object or null')
    if item.get('decision_chain_step_ids') == []:
        item.pop('decision_chain_step_ids')
    role = _take_alias(item, ('role', 'from', 'speaker', 'author', 'role_name'))
    if role is not _MISSING:
        role_map = {'human': 'user', 'gpt': 'assistant'}
        if isinstance(role, str) and role in role_map:
            role = role_map[role]
        item['role'] = role
    role_value = item.get('role')
    turn_id = _take_alias(item, ('turn_id', 'turnId'))
    if turn_id is not _MISSING:
        item['turn_id'] = turn_id

    turn_index = _take_alias(item, ('turn_index', 'index', 'order', 'sequence', 'turn', 'position'))
    if turn_index is not _MISSING:
        item['turn_index'] = turn_index

    if role_value == 'user':
        question = _take_alias(item, ('question', 'value', 'text', 'message', 'output'))
        if question is not _MISSING:
            item['question'] = question
    elif role_value == 'assistant':
        answer = _take_alias(item, ('answer', 'value', 'output', 'text', 'message'))
        if answer is not _MISSING:
            item['answer'] = answer
    else:
        content = _take_alias(item, ('content', 'value', 'text', 'message', 'output'))
        if content is not _MISSING:
            item['content'] = content

    calls = _take_alias(item, ('tool_calls', 'toolCalls', 'function_call', 'functions', 'calls'))
    if calls is not _MISSING:
        item['tool_calls'] = _normalize_tool_calls(calls)

    if role_value == 'tool':
        call_id = _take_alias(item, ('tool_call_id', 'call_id', 'id'))
        if call_id is not _MISSING:
            item['tool_call_id'] = call_id
        else:
            item.pop('tool_call_id', None)
    else:
        call_id = _take_alias(item, ('tool_call_id', 'call_id'))
        if call_id is not _MISSING:
            item['tool_call_id'] = call_id

    response_source = _take_alias(
        item, ('response_source', 'source_type', 'origin', 'provenance_source')
    )
    if response_source is not _MISSING:
        item['response_source'] = response_source

    provenance = _take_alias(item, ('provenance',))
    source = _take_alias(item, ('source',))
    if isinstance(source, dict):
        provenance = _keep_same_value('turn provenance', provenance, source)
    elif isinstance(source, str):
        if role_value == 'tool':
            provenance = _keep_same_value('turn provenance', provenance, {'origin': source})
        elif role_value == 'user' and response_source is _MISSING:
            response_source = source
            item['response_source'] = response_source
        elif source != '':
            raise MultiTurnValidationError('source alias is not applicable to this turn')
    elif source is not _MISSING and source is not None:
        raise MultiTurnValidationError('turn source must be a string or object')
    if provenance is not _MISSING:
        item['provenance'] = provenance
    return item


def _normalize_turns(raw_turns: Any) -> list[Any]:
    if raw_turns is _MISSING or raw_turns is None:
        raise MultiTurnValidationError('turns are required')
    if not isinstance(raw_turns, list):
        raise MultiTurnValidationError('turns must be a list')
    normalized: list[Any] = []
    for raw_turn in raw_turns:
        if not isinstance(raw_turn, dict):
            raise MultiTurnValidationError('each turn must be a mapping')
        item = _normalize_role_and_fields(raw_turn)
        normalized.append(item)
    return normalized


def _looks_like_full_canonical_conversation(value: Any) -> bool:
    """Return whether *value* carries full conversation.multi-turn.v1 fields.

    The older export-boundary payloads carry only the minimal conversation
    fields; full canonical conversation dumps also carry tool schema versions,
    step/chain bindings, tool result sources, or structured clarification
    metadata. Those full payloads are validated through the canonical Pydantic
    contract before normalization so all tool/clarification invariants apply.
    """

    if not isinstance(value, dict):
        return False
    tools = value.get('tools')
    if isinstance(tools, list) and any(
        isinstance(tool, dict) and ('parameters_schema' in tool or 'response_schema' in tool)
        for tool in tools
    ):
        return True
    turns = value.get('turns')
    if not isinstance(turns, list):
        return False
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        calls = turn.get('tool_calls')
        if isinstance(calls, list) and any(
            isinstance(call, dict) and 'tool_call_id' in call and 'tool_name' in call
            for call in calls
        ):
            return True
    return False


def _normalize_payload(payload: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode='json')
    if isinstance(payload, bytes | bytearray):
        try:
            text = bytes(payload).decode('utf-8')
        except UnicodeDecodeError as exc:
            raise MultiTurnValidationError('multi-turn payload must be valid UTF-8') from exc
        original = _parse_json_value_strict(text, context='multi-turn payload')
    elif isinstance(payload, str):
        original = _parse_json_value_strict(payload, context='multi-turn payload')
    else:
        original = payload
    if not isinstance(original, dict):
        raise MultiTurnValidationError('multi-turn payload must be a mapping')
    canonical_candidate = original.get('conversation', original)
    if (
        isinstance(canonical_candidate, dict)
        and _looks_like_full_canonical_conversation(canonical_candidate)
        and canonical_candidate.get('schema_version') == CONVERSATION_SCHEMA_VERSION
        and all(
            key in canonical_candidate
            for key in (
                'conversation_id',
                'scenario_id',
                'scenario_version',
                'scenario_snapshot_id',
                'graph_scope',
                'include_think',
                'turns',
            )
        )
    ):
        try:
            DatasetConversation.model_validate(canonical_candidate)
        except (ValidationError, ValueError) as exc:
            raise MultiTurnValidationError(str(exc)) from exc
    data = dict(original)

    outer_metadata = data.pop('metadata', _MISSING)
    if outer_metadata is not _MISSING and not isinstance(outer_metadata, dict):
        raise MultiTurnValidationError('metadata must be an object')
    metadata: dict[str, Any] = outer_metadata if isinstance(outer_metadata, dict) else {}

    config_raw = data.pop('config', _MISSING)
    if config_raw is not _MISSING and not isinstance(config_raw, dict):
        raise MultiTurnValidationError('config must be an object')
    config: dict[str, Any] = config_raw if isinstance(config_raw, dict) else {}

    if 'conversation' in data:
        conversation_raw = data.pop('conversation')
        if not isinstance(conversation_raw, dict):
            raise MultiTurnValidationError('conversation must be an object')
        wrapper = dict(conversation_raw)
        # Canonical DatasetConversation dumps include optional fields that are
        # absent from this export-boundary schema until their dedicated slice
        # lands; drop only their empty defaults so existing payload validation
        # stays unchanged.
        for optional_key in (
            'decision_chain_id',
            'decision_chain_version',
            'scenario_chain_pair_id',
            'steps',
        ):
            if optional_key in wrapper and wrapper[optional_key] in (None, []):
                wrapper.pop(optional_key)
        outer_status = _keep_same_value(
            'status',
            _take_alias(data, ('status', 'review_status', 'approval_status')),
            _metadata_value(metadata, ('status', 'review_status', 'approval_status')),
        )
        _inject_wrapper_alias(wrapper, 'status', outer_status, label='status')
        outer_graph_scope = _keep_same_value(
            'graph_scope',
            _take_alias(data, ('graph_scope', 'graphScope')),
            _metadata_value(metadata, ('graph_scope', 'graphScope')),
        )
        _inject_wrapper_alias(wrapper, 'graph_scope', outer_graph_scope, label='graph_scope')
        outer_include_think = _keep_same_value(
            'include_think',
            _take_alias(data, ('include_think', 'includeThink')),
            _metadata_value(metadata, ('include_think', 'includeThink')),
        )
        _inject_wrapper_alias(wrapper, 'include_think', outer_include_think, label='include_think')
        outer_clarification = _clarification_switch_value(data, metadata, config)
        _inject_wrapper_alias(
            wrapper,
            'clarification_enabled',
            outer_clarification,
            label='clarification_enabled',
        )
        outer_scenario_id = _keep_same_value(
            'scenario_id',
            _take_alias(data, ('scenario_id', 'scenarioId')),
            _metadata_value(metadata, ('scenario_id', 'scenarioId')),
        )
        _inject_wrapper_alias(wrapper, 'scenario_id', outer_scenario_id, label='scenario_id')
        outer_scenario_version = _keep_same_value(
            'scenario_version',
            _take_alias(data, ('scenario_version', 'scenarioVersion')),
            _metadata_value(metadata, ('scenario_version', 'scenarioVersion')),
        )
        _inject_wrapper_alias(
            wrapper, 'scenario_version', outer_scenario_version, label='scenario_version'
        )
        outer_snapshot = _keep_same_value(
            'scenario_snapshot_id',
            _take_alias(
                data,
                (
                    'scenario_snapshot_id',
                    'scenarioSnapshotId',
                    'scenario_snapshot',
                    'snapshot_id',
                ),
            ),
            _metadata_value(
                metadata,
                (
                    'scenario_snapshot_id',
                    'scenarioSnapshotId',
                    'scenario_snapshot',
                    'snapshot_id',
                ),
            ),
        )
        _inject_wrapper_alias(
            wrapper,
            'scenario_snapshot_id',
            outer_snapshot,
            label='scenario_snapshot_id',
        )
        outer_output_mode = _keep_same_value(
            'output_mode',
            _take_alias(data, ('output_mode',)),
            _metadata_value(metadata, ('output_mode',)),
        )
        if outer_output_mode is not _MISSING and outer_output_mode != 'multi_turn':
            raise MultiTurnValidationError('output_mode must be multi_turn')
        allowed_config = set(_CLARIFICATION_SWITCH_KEYS)
        unknown_config = set(config) - allowed_config
        if unknown_config:
            raise MultiTurnValidationError(f'unknown field: {sorted(unknown_config)[0]}')
        data = wrapper
        metadata = {}
        config = {}

    # schema version
    schema_version = _keep_same_value(
        'schema_version',
        _take_alias(data, ('schema_version', 'schemaVersion', 'version')),
        metadata.get('schema_version', _MISSING),
    )
    if schema_version is _MISSING or schema_version is None:
        raise MultiTurnValidationError('schema_version is required')
    data['schema_version'] = schema_version

    # clarification switch
    clarification = _clarification_switch_value(data, metadata, config)
    data['clarification_enabled'] = False if clarification is _MISSING else clarification

    # review status
    status = _keep_same_value(
        'status',
        _take_alias(data, ('status', 'review_status', 'approval_status')),
        _metadata_value(metadata, ('status', 'review_status', 'approval_status')),
    )
    status_provided = status is not _MISSING
    if not status_provided:
        status = DatasetStatus.DRAFT.value
    data['status'] = status

    # conversation metadata
    conversation_id = _take_alias(data, ('conversation_id', 'conversationId'))
    if conversation_id is not _MISSING:
        data['conversation_id'] = conversation_id
    mode = _take_alias(data, ('mode',))
    if mode is not _MISSING:
        data['mode'] = mode
    scenario_id = _take_alias(data, ('scenario_id', 'scenarioId'))
    if scenario_id is not _MISSING:
        data['scenario_id'] = scenario_id
    scenario_version = _take_alias(data, ('scenario_version', 'scenarioVersion'))
    if scenario_version is not _MISSING:
        data['scenario_version'] = scenario_version
    snapshot = _keep_same_value(
        'scenario_snapshot_id',
        _take_alias(
            data,
            (
                'scenario_snapshot_id',
                'scenarioSnapshotId',
                'scenario_snapshot',
                'snapshot_id',
            ),
        ),
        _metadata_value(
            metadata,
            (
                'scenario_snapshot_id',
                'scenarioSnapshotId',
                'scenario_snapshot',
                'snapshot_id',
            ),
        ),
    )
    if snapshot is not _MISSING:
        data['scenario_snapshot_id'] = snapshot
    graph_scope = _keep_same_value(
        'graph_scope',
        _take_alias(data, ('graph_scope', 'graphScope')),
        _metadata_value(metadata, ('graph_scope', 'graphScope')),
    )
    if graph_scope is not _MISSING:
        data['graph_scope'] = graph_scope
    include_think = _keep_same_value(
        'include_think',
        _take_alias(data, ('include_think', 'includeThink')),
        _metadata_value(metadata, ('include_think', 'includeThink')),
    )
    if include_think is not _MISSING:
        data['include_think'] = include_think

    # tools
    tools = _take_alias(
        data,
        ('tools', 'tool_schemas', 'declared_tools', 'toolSchema', 'available_tools'),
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
        'conversation_id',
        'mode',
        'scenario_id',
        'scenario_version',
        'scenario_snapshot_id',
        'graph_scope',
        'include_think',
        'clarification_enabled',
        'status',
        'decision_chain_id',
        'decision_chain_version',
        'scenario_chain_pair_id',
        'tools',
        'steps',
        'turns',
    }
    for key in list(data.keys()):
        if key not in allowed_top:
            raise MultiTurnValidationError(f'unknown field: {key}')

    if isinstance(metadata, dict) and metadata and 'conversation' not in original:
        # Direct conversation payloads may carry metadata.status/schema fields
        # only; reject unrelated metadata fields instead of silently dropping.
        allowed_metadata = {
            'schema_version',
            'status',
            'review_status',
            'approval_status',
            'graph_scope',
            'include_think',
            'includeThink',
            'scenario_snapshot_id',
            'scenarioSnapshotId',
            'scenario_snapshot',
            'snapshot_id',
            *_CLARIFICATION_SWITCH_KEYS,
        }
        unknown_metadata = set(metadata) - allowed_metadata
        if unknown_metadata:
            raise MultiTurnValidationError(f'unknown field: {sorted(unknown_metadata)[0]}')
    if config:
        allowed_config = set(_CLARIFICATION_SWITCH_KEYS)
        unknown_config = set(config) - allowed_config
        if unknown_config:
            raise MultiTurnValidationError(f'unknown field: {sorted(unknown_config)[0]}')
    return data, status_provided


def _require_exact_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MultiTurnValidationError(f'{label} must be an integer')
    if value < 0:
        raise MultiTurnValidationError(f'{label} must be non-negative')
    return value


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
    if schema_type == 'null':
        return value is None
    return False


def _enum_contains(enum: list[Any], value: Any) -> bool:
    for candidate in enum:
        if isinstance(value, bool) != isinstance(candidate, bool):
            continue
        if value == candidate:
            return True
    return False


def _validate_against_schema(value: Any, schema: dict[str, Any] | None, *, context: str) -> None:
    if schema is None:
        return
    if not isinstance(schema, dict):
        raise MultiTurnValidationError(f'{context} schema must be an object')
    if 'enum' in schema:
        enum_values = schema['enum']
        if not isinstance(enum_values, list):
            raise MultiTurnValidationError(f'{context} schema enum must be a list')
        if not _enum_contains(enum_values, value):
            raise MultiTurnValidationError(f'{context} must be one of {enum_values}')
    schema_type = schema.get('type')
    if schema_type is not None:
        if not isinstance(schema_type, str) or schema_type not in _JSON_SCHEMA_TYPES:
            raise MultiTurnValidationError(f'{context} schema has unsupported type {schema_type!r}')
        if not _basic_type_ok(value, schema_type):
            raise MultiTurnValidationError(f'{context} type must be {schema_type}')
    if isinstance(value, dict):
        properties = schema.get('properties', {})
        if properties is None:
            properties = {}
        if not isinstance(properties, dict):
            raise MultiTurnValidationError(f'{context} schema properties must be an object')
        required = schema.get('required', [])
        if required is None:
            required = []
        if not isinstance(required, list) or any(not isinstance(field, str) for field in required):
            raise MultiTurnValidationError(f'{context} schema required must be a list of strings')
        for field in required:
            if field not in value:
                raise MultiTurnValidationError(f'{context} missing required field {field}')
        additional = schema.get('additionalProperties', True)
        for key, item in value.items():
            if key in properties:
                property_schema = properties[key]
                if not isinstance(property_schema, dict):
                    raise MultiTurnValidationError(
                        f'{context} schema property {key} must be an object schema'
                    )
                _validate_against_schema(item, property_schema, context=f'{context}.{key}')
            elif additional is False:
                raise MultiTurnValidationError(f'{context} contains unknown field {key}')
    if isinstance(value, list):
        item_schema = schema.get('items')
        if item_schema is not None:
            if not isinstance(item_schema, dict):
                raise MultiTurnValidationError(f'{context} schema items must be an object')
            for item in value:
                _validate_against_schema(item, item_schema, context=context)


_SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {'type', 'properties', 'required', 'additionalProperties', 'enum', 'items'}
)


def _validate_schema_definition(schema: Any, *, context: str) -> None:
    if not isinstance(schema, dict):
        raise MultiTurnValidationError(f'{context} schema must be an object')
    unsupported = sorted(set(schema) - _SUPPORTED_SCHEMA_KEYWORDS)
    if unsupported:
        raise MultiTurnValidationError(
            f'{context} schema uses unsupported keyword(s): {unsupported}'
        )
    schema_type = schema.get('type', _MISSING)
    if schema_type is not _MISSING and (
        not isinstance(schema_type, str) or schema_type not in _JSON_SCHEMA_TYPES
    ):
        raise MultiTurnValidationError(f'{context} schema has unsupported type {schema_type!r}')
    if 'properties' in schema:
        if schema_type is not _MISSING and schema_type != 'object':
            raise MultiTurnValidationError(f'{context} schema properties requires object type')
        properties = schema['properties']
        if not isinstance(properties, dict):
            raise MultiTurnValidationError(f'{context} schema properties must be an object')
        for key, subschema in properties.items():
            if not isinstance(key, str):
                raise MultiTurnValidationError(f'{context} schema property names must be strings')
            _validate_schema_definition(subschema, context=f'{context}.properties.{key}')
    if 'required' in schema:
        if schema_type is not _MISSING and schema_type != 'object':
            raise MultiTurnValidationError(f'{context} schema required requires object type')
        required = schema['required']
        if not isinstance(required, list) or any(
            not isinstance(field, str) or not field.strip() for field in required
        ):
            raise MultiTurnValidationError(
                f'{context} schema required must be a list of nonblank strings'
            )
    if 'additionalProperties' in schema:
        if schema_type is not _MISSING and schema_type != 'object':
            raise MultiTurnValidationError(
                f'{context} schema additionalProperties requires object type'
            )
        if not isinstance(schema['additionalProperties'], bool):
            raise MultiTurnValidationError(
                f'{context} schema additionalProperties must be a boolean'
            )
    if 'enum' in schema:
        enum_values = schema['enum']
        if not isinstance(enum_values, list) or not enum_values:
            raise MultiTurnValidationError(f'{context} schema enum must be a non-empty list')
    if 'items' in schema:
        if schema_type is not _MISSING and schema_type != 'array':
            raise MultiTurnValidationError(f'{context} schema items requires array type')
        _validate_schema_definition(schema['items'], context=f'{context}.items')


def _validate_tool_schema_definition(tool: ToolSchema) -> None:
    if not tool.name.strip():
        raise MultiTurnValidationError('tool name must not be blank')
    if tool.schema_version is not None and not tool.schema_version.strip():
        raise MultiTurnValidationError(f'tool {tool.name}: schema_version must not be blank')
    params = tool.parameters or {}
    if not isinstance(params, dict):
        raise MultiTurnValidationError(f'tool {tool.name}: parameters must be an object schema')
    if tool.schema_version is not None:
        try:
            validate_canonical_tool_schema(params, context=f'tool {tool.name} parameters')
            if tool.response is not None:
                if not isinstance(tool.response, dict):
                    raise MultiTurnValidationError(
                        f'tool {tool.name}: response schema must be an object'
                    )
                validate_canonical_tool_schema(tool.response, context=f'tool {tool.name} response')
        except ToolSchemaError as exc:
            raise MultiTurnValidationError(str(exc)) from exc
        return
    if params and params.get('type') not in (None, 'object'):
        raise MultiTurnValidationError(f'tool {tool.name}: parameters type must be object')
    _validate_schema_definition(params, context=f'tool {tool.name} parameters')
    if tool.response is not None:
        if not isinstance(tool.response, dict):
            raise MultiTurnValidationError(f'tool {tool.name}: response schema must be an object')
        _validate_schema_definition(tool.response, context=f'tool {tool.name} response')


def _validate_stage_provenance(stage: GenerationStageProvenance | None, *, label: str) -> None:
    if stage is None:
        return
    if not stage.model_id.strip() or not stage.prompt_version.strip():
        raise MultiTurnValidationError(f'{label} requires nonblank model_id and prompt_version')
    if _has_non_finite_json_number(stage.parameters):
        raise MultiTurnValidationError(
            f'{label} parameters must not contain non-finite JSON numbers (NaN or Infinity)'
        )


def _validate_tool_payload_for_tool(
    value: Any,
    tool: ToolSchema,
    *,
    context: str,
) -> None:
    if tool.schema_version is not None:
        try:
            validate_canonical_tool_payload(value, tool.parameters, context=context)
        except ToolSchemaError as exc:
            raise MultiTurnValidationError(str(exc)) from exc
        return
    _validate_against_schema(value, tool.parameters, context=context)


def _validate_tool_provenance(turn: Turn, *, require_provenance: bool) -> None:
    if turn.tool_result_source is not None:
        source = turn.tool_result_source
        if not isinstance(source, dict):
            raise MultiTurnValidationError('tool result source must be an object')
        kind = source.get('kind')
        if not isinstance(kind, str) or kind not in CANONICAL_TOOL_RESULT_SOURCE_KINDS:
            raise MultiTurnValidationError(
                'tool result source kind must be one of '
                f'{CANONICAL_TOOL_RESULT_SOURCE_KINDS}, got {kind}'
            )
        source_ref = source.get('source_ref')
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise MultiTurnValidationError('tool result source requires a nonblank source_ref')
        if turn.provenance is not None:
            _validate_legacy_tool_provenance(turn, require_provenance=require_provenance)
        return
    _validate_legacy_tool_provenance(turn, require_provenance=require_provenance)


def _validate_legacy_tool_provenance(turn: Turn, *, require_provenance: bool) -> None:
    provenance = turn.provenance
    if provenance is None:
        if require_provenance:
            raise MultiTurnValidationError('tool response provenance is required')
        return
    if not isinstance(provenance, dict):
        raise MultiTurnValidationError('tool response provenance must be an object')
    origin = provenance.get('origin')
    if not isinstance(origin, str) or not origin.strip():
        raise MultiTurnValidationError('tool response provenance requires a nonblank origin')
    if origin not in TOOL_RESULT_PROVENANCE_ORIGINS:
        raise MultiTurnValidationError(
            'tool response provenance origin must be one of '
            f'{TOOL_RESULT_PROVENANCE_ORIGINS}, got {origin}'
        )


def _base_turn_payload(
    turn: Turn,
    *,
    tool_call_name: str | None = None,
    tool_call_index: int = 0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'turn_index': turn.turn_index,
        'turn_id': turn.turn_id,
        'role': turn.role,
        'question': turn.question,
        'think': turn.think,
        'answer': turn.answer,
        'content': turn.content,
        'evidence': [ref.model_dump(mode='python') for ref in turn.evidence],
        'depends_on': list(turn.depends_on),
        'think_provenance': (
            turn.think_provenance.model_dump(mode='python')
            if turn.think_provenance is not None
            else None
        ),
        'answer_provenance': (
            turn.answer_provenance.model_dump(mode='python')
            if turn.answer_provenance is not None
            else None
        ),
    }
    if turn.step_id is not None:
        payload['step_id'] = turn.step_id
    if turn.decision_chain_step_ids is not None:
        payload['decision_chain_step_ids'] = list(turn.decision_chain_step_ids)
    if turn.role is ConversationTurnRole.ASSISTANT and turn.tool_calls:
        canonical_calls: list[dict[str, Any]] = []
        for fallback_index, call in enumerate(turn.tool_calls):
            call_payload: dict[str, Any] = {
                'tool_call_id': call.id,
                'tool_name': call.name,
                'schema_version': call.schema_version or 'export.v1',
                'arguments': call.arguments,
                'call_index': (call.call_index if call.call_index is not None else fallback_index),
                'decision_chain_step_ids': (
                    list(call.decision_chain_step_ids)
                    if call.decision_chain_step_ids is not None
                    else list(turn.decision_chain_step_ids or [])
                ),
            }
            if call.step_id is not None:
                call_payload['step_id'] = call.step_id
            elif turn.step_id is not None:
                call_payload['step_id'] = turn.step_id
            canonical_calls.append(call_payload)
        payload['tool_calls'] = canonical_calls
    if turn.role is ConversationTurnRole.USER and (
        isinstance(turn.clarification, dict)
        or turn.user_source is not None
        or turn.clarification_trigger_id is not None
    ):
        if isinstance(turn.clarification, dict):
            payload['clarification'] = turn.clarification
        if turn.user_source is not None:
            payload['user_source'] = turn.user_source
        if turn.clarification_trigger_id is not None:
            payload['clarification_trigger_id'] = turn.clarification_trigger_id
    if turn.role is ConversationTurnRole.TOOL:
        source = turn.tool_result_source
        if not isinstance(source, dict):
            # Legacy tool payloads predate the canonical conversation.multi-turn.v1
            # pairing fields; derive a structurally complete tool result source so
            # the canonical turn model can validate the turn itself.
            provenance = turn.provenance if isinstance(turn.provenance, dict) else {}
            origin = provenance.get('origin')
            source_kind = {
                'approved_read_only_source': 'approved_read_only',
                'user_provided': 'user_provided',
                'controlled_simulation': 'controlled_simulation',
            }.get(origin, 'controlled_simulation')
            source_ref: Any = (
                provenance.get('source_id')
                or provenance.get('source_ref')
                or provenance.get('origin')
                or 'export-provenance'
            )
            if not isinstance(source_ref, str) or not source_ref.strip():
                source_ref = 'export-provenance'
            source = {'kind': source_kind, 'source_ref': source_ref}
        tool_call_id = (
            turn.tool_call_id
            if isinstance(turn.tool_call_id, str) and turn.tool_call_id.strip()
            else 'export-tool-call'
        )
        payload.update(
            {
                'tool_call_id': tool_call_id,
                'tool_name': turn.tool_name or tool_call_name or 'export-tool',
                'schema_version': turn.schema_version or 'export.v1',
                'call_index': (turn.call_index if turn.call_index is not None else tool_call_index),
                'tool_result_source': source,
            }
        )
    return payload


def _validate_conversation(conv: MultiTurnConversation, *, require_provenance: bool) -> None:
    if not conv.conversation_id.strip():
        raise MultiTurnValidationError('conversation id must not be blank')
    if conv.mode is not ConversationMode.MULTI_TURN:
        raise MultiTurnValidationError('conversation mode must be multi_turn')
    for label, value in (
        ('scenario_id', conv.scenario_id),
        ('scenario_version', conv.scenario_version),
        ('scenario_snapshot_id', conv.scenario_snapshot_id),
        ('graph_scope', conv.graph_scope),
    ):
        if not value.strip():
            raise MultiTurnValidationError(f'conversation {label} must not be blank')
    expected_snapshot = f'{conv.scenario_id}:{conv.scenario_version}'
    if conv.scenario_snapshot_id != expected_snapshot:
        raise MultiTurnValidationError(
            'conversation scenario_snapshot_id must match scenario id and version'
        )
    if (conv.decision_chain_id is None) != (conv.decision_chain_version is None):
        raise MultiTurnValidationError(
            'conversation decision_chain_id and decision_chain_version must be paired'
        )
    if conv.decision_chain_id is not None and not conv.decision_chain_id.strip():
        raise MultiTurnValidationError('conversation decision_chain_id must not be blank')
    if conv.scenario_chain_pair_id is not None and not conv.scenario_chain_pair_id.strip():
        raise MultiTurnValidationError('conversation scenario_chain_pair_id must not be blank')
    if len(conv.tools) > MAX_CONVERSATION_TOOLS:
        raise MultiTurnValidationError(
            f'conversation tools exceed the supported count of {MAX_CONVERSATION_TOOLS}'
        )
    raw_steps = conv.steps or []
    if len(raw_steps) > MAX_CONVERSATION_STEPS:
        raise MultiTurnValidationError(
            f'conversation steps exceed the supported count of {MAX_CONVERSATION_STEPS}'
        )
    steps: list[MultiTurnStep] = []
    step_index_by_id: dict[str, int] = {}
    for raw_step in raw_steps:
        try:
            step = MultiTurnStep.model_validate(raw_step)
        except (ValidationError, ValueError) as exc:
            raise MultiTurnValidationError(str(exc)) from exc
        if step.step_id in step_index_by_id:
            raise MultiTurnValidationError(f'duplicate configured step id: {step.step_id}')
        step_index_by_id[step.step_id] = len(steps)
        steps.append(step)

    tools_by_name: dict[str, ToolSchema] = {}
    for tool in conv.tools:
        if tool.name in tools_by_name:
            raise MultiTurnValidationError(f'duplicate tool name: {tool.name}')
        _validate_tool_schema_definition(tool)
        tools_by_name[tool.name] = tool

    if conv.tools or steps:
        try:
            config_size = len(
                canonical_json_text(
                    {
                        'tools': [tool.model_dump(mode='json') for tool in conv.tools],
                        'steps': [step.model_dump(mode='json') for step in steps],
                    },
                    context='conversation configuration',
                ).encode('utf-8')
            )
        except ToolSchemaError as exc:
            raise MultiTurnValidationError(str(exc)) from exc
        if config_size > MAX_MULTI_TURN_CONFIG_BYTES:
            raise MultiTurnValidationError(
                'conversation tools and steps exceed the allowed configuration size of '
                f'{MAX_MULTI_TURN_CONFIG_BYTES} bytes'
            )

    if steps:
        system_steps = [step for step in steps if step.kind is MultiTurnStepKind.SYSTEM]
        if len(system_steps) > 1 or (
            system_steps and steps[0].kind is not MultiTurnStepKind.SYSTEM
        ):
            raise MultiTurnValidationError(
                'configured system step is only allowed once at the start'
            )
        if steps[-1].kind is not MultiTurnStepKind.ASSISTANT:
            raise MultiTurnValidationError(
                'configured conversation steps must end with an assistant step'
            )
        for step in steps:
            if step.kind is not MultiTurnStepKind.TOOL_CALL:
                continue
            if not step.tool_name or step.tool_name not in tools_by_name:
                raise MultiTurnValidationError(
                    f'configured tool_call step {step.step_id} references unknown tool'
                )
            if step.tool_arguments is not None:
                _validate_tool_payload_for_tool(
                    step.tool_arguments,
                    tools_by_name[step.tool_name],
                    context=f'configured step {step.step_id} tool_arguments',
                )

    tool_call_names: dict[str, str] = {}
    tool_call_indices: dict[str, int] = {}
    for turn in conv.turns:
        if turn.role is not ConversationTurnRole.ASSISTANT:
            continue
        for call in turn.tool_calls:
            if call.id not in tool_call_names:
                tool_call_indices[call.id] = len(tool_call_names)
                tool_call_names[call.id] = call.name
    prechecked_call_ids: set[str] = set()
    for turn in conv.turns:
        if turn.role is not ConversationTurnRole.ASSISTANT:
            continue
        for call in turn.tool_calls:
            if call.id in prechecked_call_ids:
                raise MultiTurnValidationError(f'duplicate tool call id: {call.id}')
            prechecked_call_ids.add(call.id)
    seen_turn_ids: set[str] = set()
    for position, turn in enumerate(conv.turns):
        if not turn.turn_id.strip():
            raise MultiTurnValidationError('conversation turn id must not be blank')
        if turn.turn_index != position:
            raise MultiTurnValidationError(
                'conversation turns must be ordered with contiguous turn_index values from 0'
            )
        if turn.turn_id in seen_turn_ids:
            raise MultiTurnValidationError('conversation turn ids must be unique')
        seen_turn_ids.add(turn.turn_id)
        if turn.turn_index == 0 and turn.depends_on:
            raise MultiTurnValidationError(
                'initial conversation turn must not depend on earlier turns'
            )
        if len(turn.depends_on) != len(set(turn.depends_on)):
            raise MultiTurnValidationError(
                'conversation turn depends_on must not contain duplicates'
            )
        if turn.depends_on != sorted(turn.depends_on):
            raise MultiTurnValidationError('conversation turn depends_on must be ordered')
        if any(index < 0 or index >= turn.turn_index for index in turn.depends_on):
            raise MultiTurnValidationError(
                'conversation turn depends_on must reference earlier turns'
            )
        if turn.turn_index > 0 and turn.turn_index - 1 not in turn.depends_on:
            raise MultiTurnValidationError(
                'conversation turn must depend on the immediately preceding turn'
            )
        for reference in turn.evidence:
            try:
                _validate_evidence_reference_payload(
                    reference.model_dump(mode='json'),
                    context=f'conversation turn {turn.turn_id} evidence',
                )
            except DatasetValidationError as exc:
                raise MultiTurnValidationError(str(exc)) from exc
        call_id = turn.tool_call_id if turn.role is ConversationTurnRole.TOOL else None
        try:
            DatasetConversationTurn.model_validate(
                _base_turn_payload(
                    turn,
                    tool_call_name=tool_call_names.get(call_id or ''),
                    tool_call_index=tool_call_indices.get(call_id or '', 0),
                )
            )
        except ValidationError as exc:
            raise MultiTurnValidationError(str(exc)) from exc

    roles = [turn.role for turn in conv.turns]
    if roles.count(ConversationTurnRole.SYSTEM) > 1 or (
        ConversationTurnRole.SYSTEM in roles and roles[0] is not ConversationTurnRole.SYSTEM
    ):
        raise MultiTurnValidationError(
            'system turn is only allowed once at the start of a conversation'
        )
    non_system_positions = [
        index for index, role in enumerate(roles) if role is not ConversationTurnRole.SYSTEM
    ]
    if not non_system_positions:
        raise MultiTurnValidationError('conversation requires user and assistant turns')
    first_dialogue_position = non_system_positions[0]
    if roles[first_dialogue_position] is not ConversationTurnRole.USER:
        raise MultiTurnValidationError('conversation must start with a user turn')
    if roles[-1] is not ConversationTurnRole.ASSISTANT:
        raise MultiTurnValidationError('conversation must end with an assistant turn')
    if ConversationTurnRole.ASSISTANT not in roles:
        raise MultiTurnValidationError('conversation requires at least one assistant turn')

    user_positions = [
        index for index, role in enumerate(roles) if role is ConversationTurnRole.USER
    ]
    extra_user_positions: set[int] = set()
    if not conv.clarification_enabled:
        if len(user_positions) != 1 or user_positions[0] != first_dialogue_position:
            raise MultiTurnValidationError(
                'extra user turns are not allowed when clarification_enabled is false'
            )
        for turn in conv.turns:
            if (
                turn.role is ConversationTurnRole.ASSISTANT
                and turn.clarification_trigger_id is not None
            ):
                raise MultiTurnValidationError(
                    'clarification request turn requires clarification_enabled'
                )
    else:
        for position in user_positions:
            if position == first_dialogue_position:
                continue
            if position == 0 or roles[position - 1] is not ConversationTurnRole.ASSISTANT:
                raise MultiTurnValidationError(
                    'clarification user turn must follow an assistant turn'
                )
            extra_user_positions.add(position)

    for position, turn in enumerate(conv.turns):
        if turn.role is not ConversationTurnRole.ASSISTANT and turn.tool_calls:
            raise MultiTurnValidationError('tool_calls are only allowed on assistant turns')
        if (
            turn.role is ConversationTurnRole.ASSISTANT
            and turn.clarification_trigger_id is not None
        ):
            if not _is_nonblank(turn.clarification_trigger_id):
                raise MultiTurnValidationError('clarification_trigger_id must not be blank')
            if turn.tool_calls:
                raise MultiTurnValidationError(
                    'clarification request turn must not include tool_calls'
                )
            if position + 1 >= len(conv.turns):
                raise MultiTurnValidationError(
                    'clarification request turn must be followed by its matching user turn'
                )
            next_turn = conv.turns[position + 1]
            if (
                next_turn.role is not ConversationTurnRole.USER
                or next_turn.clarification_trigger_id != turn.clarification_trigger_id
                or position + 1 not in extra_user_positions
            ):
                raise MultiTurnValidationError(
                    'clarification request turn must be followed by its matching user turn'
                )
        if turn.role is not ConversationTurnRole.TOOL:
            if turn.tool_call_id is not None:
                raise MultiTurnValidationError('tool_call_id is only allowed on tool turns')
            if (
                turn.tool_name is not None
                or turn.schema_version is not None
                or turn.call_index is not None
                or turn.tool_result_source is not None
            ):
                raise MultiTurnValidationError('tool result fields are only allowed on tool turns')
            if turn.provenance is not None:
                raise MultiTurnValidationError(
                    'tool result provenance is only allowed on tool turns'
                )
        if turn.role not in (ConversationTurnRole.USER, ConversationTurnRole.ASSISTANT) and (
            turn.clarification_trigger_id is not None
        ):
            raise MultiTurnValidationError(
                'clarification_trigger_id is only allowed on assistant or user turns'
            )
        if turn.role is not ConversationTurnRole.USER and (
            turn.clarification or turn.user_source is not None
        ):
            raise MultiTurnValidationError('clarification context is only allowed on user turns')
        if position not in extra_user_positions:
            if turn.response_source is not None:
                raise MultiTurnValidationError(
                    'response_source is only allowed on clarification user turns'
                )
            if turn.user_source is not None:
                raise MultiTurnValidationError(
                    'user_source is only allowed on clarification user turns'
                )
            if turn.clarification:
                raise MultiTurnValidationError(
                    'clarification flag is only allowed on clarification user turns'
                )
        else:
            if turn.user_source is not None:
                if not isinstance(turn.user_source, dict):
                    raise MultiTurnValidationError('user_source must be an object')
                kind = turn.user_source.get('kind')
                if kind not in CANONICAL_CLARIFICATION_USER_SOURCE_KINDS:
                    raise MultiTurnValidationError(
                        'clarification user_source kind must be one of '
                        f'{CANONICAL_CLARIFICATION_USER_SOURCE_KINDS}, got {kind}'
                    )
                if not _is_nonblank(turn.user_source.get('source_ref')):
                    raise MultiTurnValidationError(
                        'clarification user_source requires a nonblank source_ref'
                    )
            elif not _is_nonblank(turn.response_source):
                raise MultiTurnValidationError(
                    'clarification user turn requires a nonblank response_source'
                )
            if turn.response_source is not None and (
                turn.response_source not in CLARIFICATION_RESPONSE_SOURCES
            ):
                raise MultiTurnValidationError(
                    'clarification response_source must be one of '
                    f'{CLARIFICATION_RESPONSE_SOURCES}, got {turn.response_source}'
                )
            if turn.response_source is not None and turn.user_source is not None:
                kind = turn.user_source.get('kind')
                compatible_sources = {
                    'user_provided': {'user'},
                    'synthetic_user_simulator': {'synthetic', 'synthetic_user'},
                    'scenario_field': {'scenario_field'},
                }
                if turn.response_source not in compatible_sources.get(kind, set()):
                    raise MultiTurnValidationError(
                        'clarification response_source conflicts with user_source kind'
                    )
            if turn.clarification_trigger_id is not None or isinstance(turn.clarification, dict):
                previous_turn = conv.turns[position - 1]
                if (
                    previous_turn.role is not ConversationTurnRole.ASSISTANT
                    or previous_turn.clarification_trigger_id != turn.clarification_trigger_id
                ):
                    raise MultiTurnValidationError(
                        'clarification user turn must match the preceding assistant trigger'
                    )
        if turn.role is ConversationTurnRole.TOOL:
            if turn.response_source is not None:
                raise MultiTurnValidationError(
                    'response_source is only allowed on clarification user turns'
                )
            if turn.clarification:
                raise MultiTurnValidationError(
                    'clarification flag is only allowed on clarification user turns'
                )

    for turn in conv.turns:
        if turn.role is not ConversationTurnRole.ASSISTANT:
            continue
        if conv.include_think:
            if not _is_nonblank(turn.think):
                raise MultiTurnValidationError(
                    'assistant turn think is required when include_think is enabled'
                )
            if turn.think_provenance is None:
                raise MultiTurnValidationError(
                    'assistant turn think_provenance is required when include_think is enabled'
                )
        else:
            if turn.think is not None or turn.think_provenance is not None:
                raise MultiTurnValidationError(
                    'assistant turn think must be omitted when include_think is disabled'
                )

    all_calls = [
        call
        for turn in conv.turns
        if turn.role is ConversationTurnRole.ASSISTANT
        for call in turn.tool_calls
    ]
    if any(call.call_index is not None for call in all_calls):
        if any(call.call_index is None for call in all_calls):
            raise MultiTurnValidationError(
                'tool calls must declare call_index consistently when any call does'
            )
        for expected_index, call in enumerate(all_calls):
            if call.call_index != expected_index:
                raise MultiTurnValidationError(
                    'tool call order must use contiguous call_index values from 0'
                )

    seen_call_ids: set[str] = set()
    pending: list[str] = []
    call_details: dict[str, ToolCall] = {}
    for turn in conv.turns:
        if pending and turn.role is not ConversationTurnRole.TOOL:
            raise MultiTurnValidationError(
                'tool call must be immediately followed by matching tool response turns'
            )
        if turn.role is ConversationTurnRole.ASSISTANT:
            for call in turn.tool_calls:
                if not call.id.strip():
                    raise MultiTurnValidationError('tool call id must not be blank')
                if call.id in seen_call_ids:
                    raise MultiTurnValidationError(f'duplicate tool call id: {call.id}')
                if call.name not in tools_by_name:
                    raise MultiTurnValidationError(f'unknown tool reference: {call.name}')
                if call.schema_version is not None and not call.schema_version.strip():
                    raise MultiTurnValidationError('tool call schema_version must not be blank')
                tool = tools_by_name[call.name]
                if (
                    tool.schema_version is not None
                    and call.schema_version is not None
                    and tool.schema_version != call.schema_version
                ):
                    raise MultiTurnValidationError(
                        f'tool call {call.name} schema_version does not match the declared tool'
                    )
                _validate_tool_payload_for_tool(
                    call.arguments,
                    tool,
                    context=f'tool call {call.name} arguments',
                )
                if steps:
                    configured_step_id = call.step_id or turn.step_id
                    configured_step = step_index_by_id.get(configured_step_id or '')
                    if configured_step is None:
                        raise MultiTurnValidationError(
                            'assistant tool call step_id must reference a configured step'
                        )
                    configured = steps[configured_step]
                    if configured.kind is not MultiTurnStepKind.TOOL_CALL:
                        raise MultiTurnValidationError(
                            'assistant tool call step must be a tool_call step'
                        )
                    if configured.tool_name != call.name:
                        raise MultiTurnValidationError(
                            'assistant tool call tool_name does not match its configured step'
                        )
                    if configured.tool_arguments is not None:
                        try:
                            configured_arguments = canonical_json_text(
                                configured.tool_arguments,
                                context=f'configured step {configured.step_id} tool_arguments',
                            )
                            call_arguments = canonical_json_text(
                                call.arguments,
                                context=f'tool call {call.id} arguments',
                            )
                        except ToolSchemaError as exc:
                            raise MultiTurnValidationError(str(exc)) from exc
                        if configured_arguments != call_arguments:
                            raise MultiTurnValidationError(
                                'assistant tool call arguments do not match its configured step'
                            )
                seen_call_ids.add(call.id)
                call_details[call.id] = call
                pending.append(call.id)
        elif turn.role is ConversationTurnRole.TOOL:
            if not pending:
                raise MultiTurnValidationError('tool response has no matching tool call')
            if not _is_nonblank(turn.tool_call_id):
                raise MultiTurnValidationError('tool response must reference a tool call id')
            assert turn.tool_call_id is not None
            if turn.tool_call_id not in pending:
                raise MultiTurnValidationError('tool response has no matching tool call')
            if pending[0] != turn.tool_call_id:
                raise MultiTurnValidationError(
                    'tool results must match the order of their tool calls'
                )
            pending.pop(0)
            call = call_details.get(turn.tool_call_id)
            if call is not None:
                if turn.tool_name is not None and turn.tool_name != call.name:
                    raise MultiTurnValidationError(
                        'tool response tool_name must match its tool call'
                    )
                if (
                    turn.schema_version is not None
                    and call.schema_version is not None
                    and turn.schema_version != call.schema_version
                ):
                    raise MultiTurnValidationError(
                        'tool response schema_version must match its tool call'
                    )
                if (
                    turn.call_index is not None
                    and call.call_index is not None
                    and turn.call_index != call.call_index
                ):
                    raise MultiTurnValidationError(
                        'tool response call_index must match its tool call'
                    )
                if (
                    turn.step_id is not None
                    and call.step_id is not None
                    and turn.step_id != call.step_id
                ):
                    raise MultiTurnValidationError('tool response step_id must match its tool call')
                if (
                    turn.decision_chain_step_ids is not None
                    and call.decision_chain_step_ids is not None
                    and turn.decision_chain_step_ids != call.decision_chain_step_ids
                ):
                    raise MultiTurnValidationError(
                        'tool response decision_chain_step_ids must match its tool call'
                    )
            if isinstance(turn.content, str):
                try:
                    parsed = _strict_json_loads(turn.content, context='tool response content')
                except json.JSONDecodeError:
                    parsed = turn.content
                except DatasetValidationError as exc:
                    raise MultiTurnValidationError(str(exc)) from exc
            else:
                parsed = turn.content
            if call is not None and call.name in tools_by_name:
                tool = tools_by_name[call.name]
                if tool.response is not None:
                    _validate_tool_payload_for_tool(
                        parsed,
                        ToolSchema(
                            name=tool.name,
                            schema_version=tool.schema_version,
                            description=tool.description,
                            parameters=tool.response,
                        ),
                        context=f'tool response {call.name}',
                    )
            _validate_tool_provenance(turn, require_provenance=require_provenance)
    if pending:
        raise MultiTurnValidationError('assistant tool call has no matching tool response')

    if steps:
        used_steps: set[str] = set()
        previous_step_index = -1
        for position, turn in enumerate(conv.turns):
            if turn.step_id is None:
                if position == first_dialogue_position and turn.role is ConversationTurnRole.USER:
                    continue
                if turn.role is ConversationTurnRole.USER and turn.clarification:
                    continue
                if (
                    turn.role is ConversationTurnRole.ASSISTANT
                    and turn.clarification_trigger_id is not None
                ):
                    continue
                raise MultiTurnValidationError('conversation turn requires a configured step_id')
            if turn.step_id not in step_index_by_id:
                raise MultiTurnValidationError(
                    f'conversation turn references unknown configured step {turn.step_id!r}'
                )
            step_index = step_index_by_id[turn.step_id]
            if step_index < previous_step_index:
                raise MultiTurnValidationError(
                    'conversation turns must preserve configured step order'
                )
            previous_step_index = step_index
            used_steps.add(turn.step_id)
            step = steps[step_index]
            expected_kinds = {
                ConversationTurnRole.SYSTEM: {MultiTurnStepKind.SYSTEM},
                ConversationTurnRole.USER: set(),
                ConversationTurnRole.TOOL: {MultiTurnStepKind.TOOL_CALL},
                ConversationTurnRole.ASSISTANT: (
                    {MultiTurnStepKind.TOOL_CALL}
                    if turn.tool_calls
                    else {MultiTurnStepKind.ASSISTANT}
                ),
            }[turn.role]
            if (
                turn.role is ConversationTurnRole.ASSISTANT
                and not turn.tool_calls
                and any(
                    next_turn.step_id == turn.step_id
                    and next_turn.role is ConversationTurnRole.TOOL
                    for next_turn in conv.turns[position + 1 :]
                )
            ):
                expected_kinds = {MultiTurnStepKind.TOOL_CALL}
            if step.kind not in expected_kinds:
                raise MultiTurnValidationError(
                    f'conversation turn role does not match configured step {turn.step_id!r}'
                )
            if list(turn.decision_chain_step_ids or []) != list(step.decision_chain_step_ids):
                raise MultiTurnValidationError(
                    'conversation turn decision chain steps must match its step config'
                )
        missing_steps = [step.step_id for step in steps if step.step_id not in used_steps]
        if missing_steps:
            raise MultiTurnValidationError('configured conversation steps must all be represented')
    else:
        for turn in conv.turns:
            if turn.step_id is not None:
                raise MultiTurnValidationError(
                    'conversation turn step_id requires configured steps'
                )

    any_step_requires_evidence = any(step.evidence_required for step in steps)
    for position, turn in enumerate(conv.turns):
        if steps and turn.step_id is not None:
            step = steps[step_index_by_id[turn.step_id]]
            if step.evidence_required and not turn.evidence:
                raise MultiTurnValidationError(
                    f'conversation turn for configured step {step.step_id!r} requires '
                    'at least one evidence reference'
                )
            continue
        if turn.role is ConversationTurnRole.USER:
            if steps and not any_step_requires_evidence and position == first_dialogue_position:
                continue
            if not turn.evidence:
                raise MultiTurnValidationError('user turn requires at least one evidence reference')
        elif turn.role in (ConversationTurnRole.ASSISTANT, ConversationTurnRole.TOOL):
            if not turn.evidence:
                raise MultiTurnValidationError(
                    f'{turn.role.value} turn requires at least one evidence reference'
                )

    for turn in conv.turns:
        _validate_stage_provenance(
            turn.think_provenance, label=f'turn {turn.turn_id} think_provenance'
        )
        _validate_stage_provenance(
            turn.answer_provenance, label=f'turn {turn.turn_id} answer_provenance'
        )


def validate_multi_turn_conversation(
    payload: Any,
    *,
    clarification_enabled: bool | None = None,
    allowed_schema_versions: Iterable[str] | None = None,
    require_provenance: bool = True,
    require_approved: bool = True,
) -> MultiTurnConversation:
    """Validate a multi-turn conversation payload and return the parsed model.

    Export validation is approved-by-default; pass ``require_approved=False``
    explicitly for preview or testing.
    """

    data, status_provided = _normalize_payload(payload)
    if clarification_enabled is not None:
        if not isinstance(clarification_enabled, bool):
            raise MultiTurnValidationError('clarification_enabled must be a boolean')
        data['clarification_enabled'] = clarification_enabled
    if not isinstance(data.get('include_think'), bool):
        raise MultiTurnValidationError('include_think must be a boolean')
    if not isinstance(data.get('clarification_enabled'), bool):
        raise MultiTurnValidationError('clarification_enabled must be a boolean')

    turns = data.get('turns')
    if not isinstance(turns, list):
        raise MultiTurnValidationError('turns must be a list')
    for position, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise MultiTurnValidationError('each turn must be a mapping')
        if 'turn_index' not in turn:
            raise MultiTurnValidationError(f'turn {position} turn_index is required')
        _require_exact_int(turn.get('turn_index'), label=f'turn {position} turn_index')
        if turn.get('call_index') is not None:
            _require_exact_int(turn.get('call_index'), label=f'turn {position} call_index')
        depends_on = turn.get('depends_on', [])
        if not isinstance(depends_on, list):
            raise MultiTurnValidationError(f'turn {position} depends_on must be a list')
        for dependency in depends_on:
            _require_exact_int(dependency, label=f'turn {position} depends_on entry')
        tool_calls = turn.get('tool_calls')
        if isinstance(tool_calls, list):
            for call_position, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    continue
                if call.get('call_index') is not None:
                    _require_exact_int(
                        call.get('call_index'),
                        label=f'turn {position} tool call {call_position} call_index',
                    )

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
    conv._status_provided = status_provided

    if require_approved and conv.status is not DatasetStatus.APPROVED:
        raise MultiTurnValidationError(f'status must be approved, got {conv.status.value}')

    _validate_conversation(conv, require_provenance=require_provenance)
    return conv


def _canonical_record(conv: MultiTurnConversation) -> dict[str, Any]:
    payload = conv.model_dump(mode='json', by_alias=False, exclude_none=True)
    if not conv._status_provided:
        payload.pop('status', None)
    if not payload.get('tools'):
        payload.pop('tools', None)
    for turn in payload.get('turns', []):
        if not turn.get('tool_calls'):
            turn.pop('tool_calls', None)
        if turn.get('clarification') is False:
            turn.pop('clarification', None)
        if not turn.get('evidence'):
            turn.pop('evidence', None)
    return payload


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


def serialize_multi_turn_jsonl(
    records: Iterable[Any],
    *,
    require_approved: bool = True,
    **validate_kwargs: Any,
) -> bytes:
    """Validate and serialize approved multi-turn records as deterministic JSONL.

    U+2028 and U+2029 are emitted literally and lines are delimited by ``\\n`` only.
    """

    lines: list[str] = []
    for record in records:
        conv = validate_multi_turn_conversation(
            record, require_approved=require_approved, **validate_kwargs
        )
        canonical = _canonical_record(conv)
        try:
            line = _strict_json_dumps(
                canonical,
                context='multi-turn export',
                ensure_ascii=False,
                sort_keys=True,
                separators=(',', ':'),
            )
        except DatasetValidationError as exc:
            raise MultiTurnValidationError(str(exc)) from exc
        lines.append(line)
    if not lines:
        raise MultiTurnValidationError('multi-turn export must contain at least one record')
    return ('\n'.join(lines) + '\n').encode('utf-8')


def read_multi_turn_jsonl(
    content: bytes | str,
    *,
    require_approved: bool = True,
    **validate_kwargs: Any,
) -> list[dict[str, Any]]:
    """Read strict JSONL and return canonical normalized multi-turn records.

    Production/default reads require an approved review status. Pass
    ``require_approved=False`` explicitly for preview or testing.
    """

    try:
        raw_records = _read_jsonl(content, format_name='multi-turn export')
    except MultiTurnValidationError:
        raise
    except DatasetValidationError as exc:
        raise MultiTurnValidationError(str(exc)) from exc
    records: list[dict[str, Any]] = []
    for record in raw_records:
        conv = validate_multi_turn_conversation(
            record, require_approved=require_approved, **validate_kwargs
        )
        records.append(_canonical_record(conv))
    return records


__all__ = [
    'CLARIFICATION_RESPONSE_SOURCES',
    'MultiTurnConversation',
    'MultiTurnValidationError',
    'SUPPORTED_SCHEMA_VERSIONS',
    'TOOL_RESULT_PROVENANCE_ORIGINS',
    'ToolSchema',
    'ToolCall',
    'Turn',
    'read_multi_turn_jsonl',
    'serialize_multi_turn_jsonl',
    'validate_clarification_switch',
    'validate_conversation',
    'validate_multi_turn',
    'validate_multi_turn_conversation',
    'validate_multi_turn_export',
    'validate_response_provenance',
    'validate_scenario_snapshot',
    'validate_tool_calls',
    'validate_tool_pairing',
    'validate_turn_export',
    'validate_turn_sequence',
    'validate_turns',
]
