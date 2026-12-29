"""Bounds for JSON request payloads accepted by the business API.

The limits are enforced on request-only models. Stored models and payload
hydration keep their previous lenient validation so existing scenario
templates, snapshots and generation jobs remain readable.

Per-field/per-entry bounds (Unicode code points, like the other Pydantic
``max_length`` fields in this package):

- ``GenerationRequest.coverage_goals``: 30 entries (existing), 2,000
  characters per goal, 64 KiB of UTF-8 text in total.
- ``GenerationRequest.coverage_targets``: 50 explicit target units, 100 members
  per selector list, 200-character unit IDs, 500-character labels and 256 KiB
  of compact UTF-8 JSON in total.
- ``SampleReview.chosen``/``rejected``: 50,000 characters each, matching the
  scoring candidate answer/think bound.
- ``ExportRequest`` filter lists (``sample_ids``, ``coverage_units``,
  ``corpus_ids``, ``graph_scopes``): 500 characters per entry and 1 MiB of
  UTF-8 text per list; ``sample_id_start`` and ``sample_id_end`` are limited to
  500 characters each; ``task_id`` is limited to 200 characters.
- Scenario text lists (``objectives``, ``constraints``): 100 entries,
  2,000 characters per entry, 64 KiB of UTF-8 text in total.
- Scenario ``forces``: 100 entries, 1 MiB of UTF-8 JSON in total. Scenario
  ``stages`` have the same 100-entry and 1 MiB bounds. Scenario ``units``
  nested under all forces have a 1,000-unit total bound, checked before
  domain validation so oversized hierarchies never enter expensive traversal.

Aggregate bounds for arbitrary JSON maps (``initial_situation``,
``parameters``, ``units``, ``source``, ``input_parameters``, ``overrides`` and
each force or stage): 256 KiB of compact UTF-8 JSON, at most 10 nested
containers (the root counts as one) and at most 20,000 JSON values. Byte counts use ``ensure_ascii=False`` so a
non-ASCII character is measured by its real UTF-8 length rather than its
``\\uXXXX`` escape. Request rubrics are bounded at 64 KiB of compact UTF-8
JSON and 6 nested containers.

These are compatibility changes for API writes only: a payload accepted
before may now be rejected with 422, while data already persisted stays
readable and instantiable through the lenient stored models. Limit errors
carry the ``business_request_limit`` type so the business app can return
bounded metadata without echoing the rejected value or the whole request
body. The separate ``MAX_BUSINESS_JSON_BODY_BYTES`` cap applies to the bytes
the application reads from any ``/api/v1`` request body regardless of its
declared media type (see ``request_body_limit``); the document registration
route's multipart upload keeps the larger ``MAX_BUSINESS_UPLOAD_BODY_BYTES``
bound and its own 512 MiB per-file limit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic_core import PydanticCustomError

# Errors raised for these limits carry a dedicated type so the business app can
# return bounded metadata without echoing the rejected value or the whole body.
BUSINESS_REQUEST_LIMIT_ERROR_TYPE = 'business_request_limit'

# The largest bounded JSON DTO is a scoring request with 20 candidates of
# 50,000-character answers and think fields; even at four UTF-8 bytes per
# character that is 8 MB, leaving room for the rubric and JSON overhead.
# The document registration multipart upload uses MAX_BUSINESS_UPLOAD_BODY_BYTES.
MAX_BUSINESS_JSON_BODY_BYTES = 16 * 1024 * 1024
# Document registration (POST /api/v1/documents) is the only multipart upload
# route. The route streams one file bounded at 512 MiB, and the web proxy
# admits 513 MiB for the file plus multipart framing and metadata. The ASGI
# body gate mirrors that outer bound for this route only.
MAX_BUSINESS_UPLOAD_BODY_BYTES = 513 * 1024 * 1024

MAX_SCENARIO_JSON_BYTES = 256 * 1024
MAX_SCENARIO_JSON_DEPTH = 10
MAX_SCENARIO_JSON_NODES = 20_000
MAX_SCENARIO_FORCE_COUNT = 100
MAX_SCENARIO_FORCES_BYTES = 1024 * 1024
MAX_SCENARIO_UNIT_COUNT = 1_000
MAX_SCENARIO_STAGE_COUNT = 100
MAX_SCENARIO_STAGES_BYTES = 1024 * 1024
MAX_SCENARIO_TEXT_ENTRIES = 100
MAX_SCENARIO_TEXT_LENGTH = 2_000
MAX_SCENARIO_TEXT_BYTES = 64 * 1024

MAX_COVERAGE_GOALS = 30
MAX_COVERAGE_GOAL_LENGTH = 2_000
MAX_COVERAGE_GOALS_BYTES = 64 * 1024
MAX_COVERAGE_TARGETS = 50
MAX_COVERAGE_TARGET_ID_LENGTH = 200
MAX_COVERAGE_TARGET_LABEL_LENGTH = 500
MAX_COVERAGE_TARGET_MEMBER_COUNT = 100
MAX_COVERAGE_TARGET_MEMBER_LENGTH = 300
MAX_COVERAGE_TARGETS_BYTES = 256 * 1024
MAX_COVERAGE_TARGETS_DEPTH = 5
MAX_COVERAGE_TARGETS_NODES = 50_000
MAX_SAMPLE_PREFERENCE_LENGTH = 50_000
MAX_EXPORT_FILTER_ENTRY_LENGTH = 500
MAX_EXPORT_FILTER_BYTES = 1024 * 1024
MAX_EXPORT_TASK_ID_LENGTH = 200
MAX_RUBRIC_JSON_BYTES = 64 * 1024
MAX_RUBRIC_JSON_DEPTH = 6
MAX_RUBRIC_JSON_NODES = 5_000
MAX_RUBRIC_VERSION_LENGTH = 100

_JSON_SCALARS = (str, int, float, bool, type(None))


def request_limit_error(message: str) -> PydanticCustomError:
    """Build a tagged limit error whose message never embeds request values."""

    return PydanticCustomError(
        BUSINESS_REQUEST_LIMIT_ERROR_TYPE,
        '{message}',
        {'message': message},
    )


@dataclass
class _JsonMeasure:
    nodes: int = 0


def _bytes_message(field_name: str, max_bytes: int) -> str:
    return f'{field_name} must serialize to at most {max_bytes} UTF-8 bytes'


def _depth_message(field_name: str, max_depth: int) -> str:
    return f'{field_name} must be nested at most {max_depth} levels deep'


def _nodes_message(field_name: str, max_nodes: int) -> str:
    return f'{field_name} must contain at most {max_nodes} JSON values'


def _utf8_size(text: str, *, field_name: str) -> int:
    try:
        return len(text.encode('utf-8'))
    except UnicodeEncodeError as error:
        raise request_limit_error(f'{field_name} must contain only valid Unicode text') from error


def _scalar_json_size(value: Any, *, field_name: str) -> int:
    if not isinstance(value, _JSON_SCALARS):
        raise request_limit_error(f'{field_name} must contain only JSON values')
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(',', ':'),
        )
    except (TypeError, ValueError) as error:
        raise request_limit_error(f'{field_name} must contain only finite JSON numbers') from error
    return _utf8_size(encoded, field_name=field_name)


def _measure_json(
    value: Any,
    *,
    field_name: str,
    max_bytes: int,
    max_depth: int,
    max_nodes: int,
    depth: int,
    measure: _JsonMeasure,
) -> int:
    measure.nodes += 1
    if measure.nodes > max_nodes:
        raise request_limit_error(_nodes_message(field_name, max_nodes))
    if isinstance(value, dict):
        if depth > max_depth:
            raise request_limit_error(_depth_message(field_name, max_depth))
        total = 2
        for index, (key, item) in enumerate(value.items()):
            if not isinstance(key, str):
                raise request_limit_error(f'{field_name} must contain only string object keys')
            if index:
                total += 1
            total += _scalar_json_size(key, field_name=field_name) + 1
            total += _measure_json(
                item,
                field_name=field_name,
                max_bytes=max_bytes,
                max_depth=max_depth,
                max_nodes=max_nodes,
                depth=depth + 1,
                measure=measure,
            )
            if total > max_bytes:
                raise request_limit_error(_bytes_message(field_name, max_bytes))
        return total
    if isinstance(value, list | tuple):
        if depth > max_depth:
            raise request_limit_error(_depth_message(field_name, max_depth))
        total = 2
        for index, item in enumerate(value):
            if index:
                total += 1
            total += _measure_json(
                item,
                field_name=field_name,
                max_bytes=max_bytes,
                max_depth=max_depth,
                max_nodes=max_nodes,
                depth=depth + 1,
                measure=measure,
            )
            if total > max_bytes:
                raise request_limit_error(_bytes_message(field_name, max_bytes))
        return total
    return _scalar_json_size(value, field_name=field_name)


def validate_json_value(
    value: Any,
    *,
    field_name: str,
    max_bytes: int,
    max_depth: int,
    max_nodes: int,
) -> None:
    """Reject JSON values that exceed a byte, nesting or node budget.

    ``max_bytes`` measures compact JSON with non-ASCII text kept as UTF-8
    (``ensure_ascii=False``). ``max_depth`` counts nested containers with the
    root container at depth one. Scalars never count against the depth.
    """

    _measure_json(
        value,
        field_name=field_name,
        max_bytes=max_bytes,
        max_depth=max_depth,
        max_nodes=max_nodes,
        depth=1,
        measure=_JsonMeasure(),
    )


def validate_text_list(
    values: list[str],
    *,
    field_name: str,
    max_entries: int,
    max_entry_length: int,
    max_bytes: int,
) -> None:
    """Bound a list of text entries by count, per-entry length and UTF-8 bytes."""

    if len(values) > max_entries:
        raise request_limit_error(f'{field_name} must contain at most {max_entries} entries')
    total_bytes = 0
    for index, value in enumerate(values):
        if len(value) > max_entry_length:
            raise request_limit_error(
                f'{field_name}[{index}] must be at most {max_entry_length} characters'
            )
        total_bytes += _utf8_size(value, field_name=f'{field_name}[{index}]')
    if total_bytes > max_bytes:
        raise request_limit_error(_bytes_message(field_name, max_bytes))
