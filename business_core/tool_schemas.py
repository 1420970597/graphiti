"""Deterministic, dependency-free validation for tool JSON schemas.

Multi-turn training data carries simulated tool calls and responses. The
business application never executes those tools, so the only safety boundary it
can enforce is structural: declared tool schemas must be valid JSON schema
objects and simulated arguments/responses must match the declared schema. This
module intentionally supports a bounded, explicit subset of JSON Schema instead
of silently accepting unsupported validation keywords.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import regex

SUPPORTED_JSON_SCHEMA_TYPES = frozenset(
    {'object', 'array', 'string', 'integer', 'number', 'boolean', 'null'}
)
ANNOTATION_KEYWORDS = frozenset({'$schema', '$id', 'title', 'description', 'default', 'examples'})
VALIDATION_KEYWORDS = frozenset(
    {
        'type',
        'properties',
        'required',
        'additionalProperties',
        'items',
        'enum',
        'minLength',
        'maxLength',
        'minItems',
        'maxItems',
        'minimum',
        'maximum',
        'pattern',
    }
)
SUPPORTED_JSON_SCHEMA_KEYWORDS = ANNOTATION_KEYWORDS | VALIDATION_KEYWORDS
MAX_TOOL_SCHEMA_BYTES = 64 * 1024
MAX_TOOL_SCHEMA_DEPTH = 16
MAX_TOOL_PAYLOAD_DEPTH = 64
MAX_TOOL_PATTERN_LENGTH = 512
MAX_TOOL_PATTERN_INPUT_LENGTH = 4096
TOOL_PATTERN_TIMEOUT_SECONDS = 0.01


class ToolSchemaError(ValueError):
    """A tool schema or simulated tool payload does not satisfy the contract."""


def _is_finite_json_value(value: Any) -> bool:
    """Return whether *value* is bounded finite UTF-8 JSON without recursion."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                return False
        elif isinstance(item, Mapping):
            if depth >= MAX_TOOL_PAYLOAD_DEPTH:
                return False
            for key, nested in item.items():
                if not isinstance(key, str):
                    return False
                stack.append((nested, depth + 1))
        elif isinstance(item, list | tuple):
            if depth >= MAX_TOOL_PAYLOAD_DEPTH:
                return False
            for nested in item:
                stack.append((nested, depth + 1))
        elif isinstance(item, str):
            try:
                item.encode('utf-8')
            except UnicodeEncodeError:
                return False
        elif item is None or isinstance(item, int | bool):
            continue
        else:
            return False
    return True


def _is_finite_json_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _json_size(value: Any) -> int:
    try:
        return len(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode(
                'utf-8'
            )
        )
    except (TypeError, ValueError, OverflowError, UnicodeEncodeError, RecursionError) as exc:
        raise ToolSchemaError('tool schema must encode as strict UTF-8 JSON') from exc


def _validate_schema_node(schema: Any, *, depth: int, location: str) -> None:
    if depth > MAX_TOOL_SCHEMA_DEPTH:
        raise ToolSchemaError(f'{location}: tool schema nesting exceeds the supported depth')
    if not isinstance(schema, Mapping):
        raise ToolSchemaError(f'{location}: tool schema must be a JSON object')
    if not _is_finite_json_value(schema):
        raise ToolSchemaError(
            f'{location}: tool schema must contain finite UTF-8 JSON values within the '
            'supported nesting depth'
        )
    unknown = sorted(set(schema) - SUPPORTED_JSON_SCHEMA_KEYWORDS)
    if unknown:
        raise ToolSchemaError(f'{location}: unsupported tool schema keyword {unknown[0]!r}')
    if 'type' in schema:
        schema_types = schema['type']
        if isinstance(schema_types, str):
            type_names = (schema_types,)
        elif isinstance(schema_types, list) and schema_types:
            type_names = tuple(schema_types)
        else:
            raise ToolSchemaError(
                f'{location}: tool schema type must be a string or non-empty list'
            )
        for type_name in type_names:
            if not isinstance(type_name, str) or type_name not in SUPPORTED_JSON_SCHEMA_TYPES:
                raise ToolSchemaError(f'{location}: unsupported tool schema type {type_name!r}')
        if len(set(type_names)) != len(type_names):
            raise ToolSchemaError(f'{location}: tool schema type list must not contain duplicates')

    if 'properties' in schema:
        properties = schema['properties']
        if not isinstance(properties, Mapping):
            raise ToolSchemaError(f'{location}: tool schema properties must be an object')
        for name, child in properties.items():
            if not isinstance(name, str) or not name.strip():
                raise ToolSchemaError(f'{location}: tool schema property names must be nonblank')
            _validate_schema_node(child, depth=depth + 1, location=f'{location}.properties.{name}')

    if 'required' in schema:
        required = schema['required']
        if not isinstance(required, list) or any(
            not isinstance(item, str) or not item.strip() for item in required
        ):
            raise ToolSchemaError(f'{location}: tool schema required must be a list of names')
        if len(set(required)) != len(required):
            raise ToolSchemaError(f'{location}: tool schema required names must be unique')

    if 'additionalProperties' in schema:
        additional = schema['additionalProperties']
        if not isinstance(additional, bool):
            _validate_schema_node(
                additional,
                depth=depth + 1,
                location=f'{location}.additionalProperties',
            )

    if 'items' in schema:
        items = schema['items']
        if isinstance(items, list):
            if not items:
                raise ToolSchemaError(f'{location}: tool schema tuple items must not be empty')
            for index, child in enumerate(items):
                _validate_schema_node(
                    child,
                    depth=depth + 1,
                    location=f'{location}.items[{index}]',
                )
        else:
            _validate_schema_node(items, depth=depth + 1, location=f'{location}.items')

    if 'enum' in schema:
        enum = schema['enum']
        if not isinstance(enum, list) or not enum:
            raise ToolSchemaError(f'{location}: tool schema enum must be a non-empty list')

    for keyword, minimum in (('minLength', 0), ('maxLength', 0), ('minItems', 0), ('maxItems', 0)):
        if keyword not in schema:
            continue
        value = schema[keyword]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ToolSchemaError(
                f'{location}: tool schema {keyword} must be a non-negative integer'
            )

    for keyword in ('minimum', 'maximum'):
        if keyword not in schema:
            continue
        value = schema[keyword]
        if not _is_finite_json_number(value):
            raise ToolSchemaError(f'{location}: tool schema {keyword} must be a finite number')

    if 'pattern' in schema:
        pattern = schema['pattern']
        if not isinstance(pattern, str) or not pattern:
            raise ToolSchemaError(f'{location}: tool schema pattern must be a non-empty string')
        if len(pattern) > MAX_TOOL_PATTERN_LENGTH:
            raise ToolSchemaError(
                f'{location}: tool schema pattern exceeds the allowed length of '
                f'{MAX_TOOL_PATTERN_LENGTH} characters'
            )
        try:
            regex.compile(pattern)
        except regex.error as exc:
            raise ToolSchemaError(f'{location}: tool schema pattern is invalid') from exc

    if (
        'properties' in schema or 'required' in schema or schema.get('type') == 'object'
    ) and 'type' in schema:
        declared = {schema['type']} if isinstance(schema['type'], str) else set(schema['type'])
        if 'object' not in declared:
            raise ToolSchemaError(f'{location}: object keywords require object type')


def validate_tool_schema_definition(schema: Any, *, context: str = 'tool schema') -> None:
    """Validate one bounded JSON-schema object used for tool I/O."""
    if not isinstance(schema, Mapping):
        raise ToolSchemaError(f'{context} must be a JSON object')
    if not _is_finite_json_value(schema):
        raise ToolSchemaError(
            f'{context} must contain finite UTF-8 JSON values within the supported nesting depth'
        )
    if _json_size(schema) > MAX_TOOL_SCHEMA_BYTES:
        raise ToolSchemaError(f'{context} exceeds the allowed schema size')
    _validate_schema_node(schema, depth=0, location=context)
    if schema.get('type') != 'object':
        raise ToolSchemaError(f'{context} must declare type "object"')


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, int | float) and isinstance(right, int | float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        return set(left) == set(right) and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == 'object':
        return isinstance(value, Mapping)
    if type_name == 'array':
        return isinstance(value, list)
    if type_name == 'string':
        return isinstance(value, str)
    if type_name == 'integer':
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        return isinstance(value, float) and math.isfinite(value) and value.is_integer()
    if type_name == 'number':
        return _is_finite_json_number(value)
    if type_name == 'boolean':
        return isinstance(value, bool)
    if type_name == 'null':
        return value is None
    return False


def _type_label(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, Mapping):
        return 'object'
    if isinstance(value, list):
        return 'array'
    return type(value).__name__


def _validate_value(
    value: Any,
    schema: Mapping[str, Any],
    *,
    path: str,
) -> None:
    if not _is_finite_json_value(value):
        raise ToolSchemaError(
            f'{path}: tool payload must contain finite UTF-8 JSON values within the '
            'supported nesting depth'
        )
    if 'type' in schema:
        schema_types = schema['type']
        type_names = (schema_types,) if isinstance(schema_types, str) else tuple(schema_types)
        if not any(_matches_type(value, type_name) for type_name in type_names):
            expected = ' or '.join(type_names)
            raise ToolSchemaError(f'{path}: type must be {expected}, got {_type_label(value)}')
    if 'enum' in schema and not any(_json_equal(value, item) for item in schema['enum']):
        raise ToolSchemaError(f'{path}: value must be one of the declared enum values')
    if isinstance(value, str):
        if 'minLength' in schema and len(value) < schema['minLength']:
            raise ToolSchemaError(f'{path}: string is shorter than minLength')
        if 'maxLength' in schema and len(value) > schema['maxLength']:
            raise ToolSchemaError(f'{path}: string is longer than maxLength')
        if 'pattern' in schema:
            if len(value) > MAX_TOOL_PATTERN_INPUT_LENGTH:
                raise ToolSchemaError(
                    f'{path}: string exceeds the regex validation length bound of '
                    f'{MAX_TOOL_PATTERN_INPUT_LENGTH} characters'
                )
            try:
                matched = regex.search(
                    schema['pattern'], value, timeout=TOOL_PATTERN_TIMEOUT_SECONDS
                )
            except TimeoutError as exc:
                raise ToolSchemaError(
                    f'{path}: tool schema pattern validation exceeded the time bound'
                ) from exc
            except regex.error as exc:
                raise ToolSchemaError(f'{path}: tool schema pattern is invalid') from exc
            if matched is None:
                raise ToolSchemaError(f'{path}: string does not match the declared pattern')
    if isinstance(value, Mapping):
        properties = schema.get('properties', {})
        required = schema.get('required', [])
        for name in required:
            if name not in value:
                raise ToolSchemaError(f'{path}: missing required field {name!r}')
        additional = schema.get('additionalProperties', True)
        for name, item in value.items():
            if name in properties:
                _validate_value(item, properties[name], path=f'{path}.{name}')
            elif additional is False:
                raise ToolSchemaError(f'{path}: unexpected field {name!r}')
            elif isinstance(additional, Mapping):
                _validate_value(item, additional, path=f'{path}.{name}')
    if isinstance(value, list):
        if 'minItems' in schema and len(value) < schema['minItems']:
            raise ToolSchemaError(f'{path}: array has fewer than minItems items')
        if 'maxItems' in schema and len(value) > schema['maxItems']:
            raise ToolSchemaError(f'{path}: array has more than maxItems items')
        items = schema.get('items')
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                _validate_value(item, items, path=f'{path}[{index}]')
        elif isinstance(items, list):
            if len(value) > len(items):
                raise ToolSchemaError(f'{path}: array has more items than tuple schema allows')
            for index, item in enumerate(value):
                _validate_value(item, items[index], path=f'{path}[{index}]')
    if _is_finite_json_number(value):
        if 'minimum' in schema and value < schema['minimum']:
            raise ToolSchemaError(f'{path}: number is below minimum')
        if 'maximum' in schema and value > schema['maximum']:
            raise ToolSchemaError(f'{path}: number is above maximum')


def validate_tool_payload(
    value: Any,
    schema: Any,
    *,
    context: str = 'tool payload',
) -> None:
    """Validate one JSON value against a previously declared tool schema."""
    validate_tool_schema_definition(schema, context=f'{context} schema')
    _validate_value(value, schema, path=context)


def canonical_json_text(value: Any, *, context: str = 'tool payload') -> str:
    """Serialize a validated tool payload deterministically for turn ``content``."""
    if not _is_finite_json_value(value):
        raise ToolSchemaError(
            f'{context} must contain finite UTF-8 JSON values within the supported nesting depth'
        )
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, UnicodeEncodeError, RecursionError) as exc:
        raise ToolSchemaError(f'{context} must encode as strict UTF-8 JSON') from exc
