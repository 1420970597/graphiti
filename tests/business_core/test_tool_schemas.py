from __future__ import annotations

import time

import pytest

from business_core.tool_schemas import (
    MAX_TOOL_PATTERN_INPUT_LENGTH,
    MAX_TOOL_PATTERN_LENGTH,
    ToolSchemaError,
    validate_tool_payload,
    validate_tool_schema_definition,
)


def test_json_integer_schema_accepts_finite_integral_numbers_and_huge_integers() -> None:
    schema = {
        'type': 'object',
        'properties': {
            'count': {'type': 'integer', 'minimum': 0},
            'huge': {'type': 'integer', 'minimum': 10**400, 'maximum': 10**401},
        },
        'required': ['count', 'huge'],
        'additionalProperties': False,
    }
    validate_tool_schema_definition(schema)
    validate_tool_payload({'count': 1, 'huge': 10**400}, schema)
    validate_tool_payload({'count': 1.0, 'huge': 10**401}, schema)
    validate_tool_payload({'count': -0.0, 'huge': 10**400}, schema)

    with pytest.raises(ToolSchemaError, match='type must be integer'):
        validate_tool_payload({'count': 1.5, 'huge': 10**400}, schema)
    with pytest.raises(ToolSchemaError, match='type must be integer'):
        validate_tool_payload({'count': True, 'huge': 10**400}, schema)
    with pytest.raises(ToolSchemaError, match='below minimum'):
        validate_tool_payload({'count': 1, 'huge': 10**400 - 1}, schema)


def test_huge_schema_minimum_and_maximum_do_not_overflow() -> None:
    schema = {
        'type': 'object',
        'properties': {
            'value': {
                'type': 'number',
                'minimum': -(10**400),
                'maximum': 10**400,
            }
        },
        'required': ['value'],
    }
    validate_tool_schema_definition(schema)
    validate_tool_payload({'value': 10**400}, schema)
    validate_tool_payload({'value': 1.5}, schema)

    too_large = {
        'type': 'object',
        'properties': {'value': {'type': 'number', 'maximum': 10**400}},
        'required': ['value'],
    }
    validate_tool_schema_definition(too_large)
    with pytest.raises(ToolSchemaError, match='above maximum'):
        validate_tool_payload({'value': 10**400 + 1}, too_large)
    invalid_schema = {
        'type': 'object',
        'properties': {'value': {'type': 'number', 'minimum': float('inf')}},
    }
    with pytest.raises(ToolSchemaError, match='finite'):
        validate_tool_schema_definition(invalid_schema)


def test_regex_pattern_validation_is_bounded_and_returns_promptly() -> None:
    schema = {
        'type': 'object',
        'properties': {'value': {'type': 'string', 'pattern': '^(a+)+$'}},
        'required': ['value'],
        'additionalProperties': False,
    }
    validate_tool_schema_definition(schema)
    started = time.monotonic()
    with pytest.raises(ToolSchemaError, match='time bound'):
        validate_tool_payload({'value': 'a' * 2000 + '!'}, schema)
    assert time.monotonic() - started < 1.0

    long_pattern = {
        'type': 'object',
        'properties': {'value': {'type': 'string', 'pattern': 'a' * (MAX_TOOL_PATTERN_LENGTH + 1)}},
    }
    with pytest.raises(ToolSchemaError, match='pattern exceeds the allowed length'):
        validate_tool_schema_definition(long_pattern)

    long_value_schema = {
        'type': 'object',
        'properties': {'value': {'type': 'string', 'pattern': '^a+$'}},
    }
    with pytest.raises(ToolSchemaError, match='regex validation length bound'):
        validate_tool_payload(
            {'value': 'a' * (MAX_TOOL_PATTERN_INPUT_LENGTH + 1)}, long_value_schema
        )
    validate_tool_payload({'value': 'aaa'}, long_value_schema)
