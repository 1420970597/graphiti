"""Versioned scenario template schema and domain validation.

The scenario template payload is a versioned JSON document (TODO 2.1/2.4).
Known fields are validated for required text, types, units, references,
constraints and cross-field consistency. Unknown keys inside extension
objects remain allowed so domain-specific extensions do not require an
admission gate; values inside those extensions are preserved unchanged.
"""

from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Any

SCENARIO_TEMPLATE_SCHEMA_VERSION = 'scenario.template.v1'
SUPPORTED_SCENARIO_TEMPLATE_SCHEMA_VERSIONS = frozenset({SCENARIO_TEMPLATE_SCHEMA_VERSION})

_TIME_KEYS = {
    'time',
    'timestamp',
    'start_time',
    'end_time',
    'valid_from',
    'valid_to',
}
_START_TIME_KEYS = {'start_time', 'valid_from'}
_END_TIME_KEYS = {'end_time', 'valid_to'}
_TIME_PAIRS = (('start_time', 'end_time'), ('valid_from', 'valid_to'))

_FORCE_TEXT_FIELDS = (
    'name',
    'title',
    'type',
    'category',
    'role',
    'status',
    'description',
    'echelon',
    'caliber',
    'domain',
    'side',
    'faction',
    'source_reference',
)
_UNIT_TEXT_FIELDS = _FORCE_TEXT_FIELDS
_STAGE_TEXT_FIELDS = (
    'name',
    'title',
    'label',
    'description',
    'status',
    'type',
    'category',
    'objective',
    'source_reference',
)
_SOURCE_TEXT_FIELDS = (
    'reference',
    'title',
    'name',
    'url',
    'publisher',
    'license',
    'usage_note',
    'description',
    'source_reference',
    'note',
)
_STAGE_ORDER_KEYS = ('order', 'sequence', 'index', 'stage_order', 'ordinal')
_STAGE_FORCE_REFERENCE_KEYS = ('force_ids', 'active_force_ids')
_STAGE_UNIT_REFERENCE_KEYS = ('unit_ids', 'active_unit_ids')
_FORCE_UNIT_REFERENCE_KEYS = ('unit_ids', 'active_unit_ids')
_INITIAL_SITUATION_FORCE_REFERENCE_KEYS = ('force_ids', 'active_force_ids', 'opposing_force_ids')
_INITIAL_SITUATION_UNIT_REFERENCE_KEYS = ('unit_ids', 'active_unit_ids')


def _parse_scenario_time(value: Any, field_name: str) -> datetime:
    if isinstance(value, bool):
        raise ValueError(f'{field_name} must be an ISO-8601 timestamp or a finite number')
    if isinstance(value, int | float):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError(f'{field_name} must be finite')
        try:
            return datetime.fromtimestamp(value, UTC)
        except (OverflowError, OSError, ValueError) as error:
            raise ValueError(f'{field_name} is outside the supported timestamp range') from error
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
        except ValueError as error:
            raise ValueError(f'{field_name} must be an ISO-8601 timestamp') from error
    raise ValueError(f'{field_name} must be an ISO-8601 timestamp or a finite number')


def _validate_time_fields(value: dict[str, Any], context: str) -> None:
    parsed: dict[str, datetime] = {}
    for key in _TIME_KEYS.intersection(value):
        if value[key] is None:
            raise ValueError(f'{context}.{key} cannot be null')
        parsed[key] = _parse_scenario_time(value[key], f'{context}.{key}')
    has_complete_pair = False
    for start_key, end_key in _TIME_PAIRS:
        if start_key not in parsed or end_key not in parsed:
            continue
        has_complete_pair = True
        if parsed[start_key] > parsed[end_key]:
            raise ValueError(
                f'{context} start time must not be after end time: {start_key} is after {end_key}'
            )
    if has_complete_pair:
        return
    starts = [parsed[key] for key in _START_TIME_KEYS if key in parsed]
    ends = [parsed[key] for key in _END_TIME_KEYS if key in parsed]
    if starts and ends and min(starts) > max(ends):
        raise ValueError(f'{context} start time must not be after end time')


def _validate_nested_time_range(record: dict[str, Any], context: str) -> None:
    if 'time_range' not in record or record['time_range'] is None:
        return
    value = record['time_range']
    if not isinstance(value, dict):
        raise ValueError(f'{context}.time_range must be an object')
    _validate_time_fields(value, f'{context}.time_range')


def _time_boundaries(
    record: dict[str, Any], context: str
) -> tuple[datetime | None, datetime | None]:
    starts = [
        _parse_scenario_time(record[key], f'{context}.{key}')
        for key in sorted(_START_TIME_KEYS)
        if key in record and record[key] is not None
    ]
    ends = [
        _parse_scenario_time(record[key], f'{context}.{key}')
        for key in sorted(_END_TIME_KEYS)
        if key in record and record[key] is not None
    ]
    return (min(starts) if starts else None, max(ends) if ends else None)


def _validate_non_negative_number(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f'{field_name} must be a non-negative number')
    if not isfinite(float(value)) or value < 0:
        raise ValueError(f'{field_name} must be a non-negative number')


def _validate_positive_number(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f'{field_name} must be a positive number')
    if not isfinite(float(value)) or value <= 0:
        raise ValueError(f'{field_name} must be a positive number')


def _validate_strength(value: Any, field_name: str) -> None:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{field_name} must be non-empty text or a non-negative number')
        return
    _validate_non_negative_number(value, field_name)


def _require_non_blank_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field_name} must be a non-empty string')
    return value.strip()


def _validate_optional_version(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        raise ValueError(f'{field_name} must be non-empty text or a non-negative integer')
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{field_name} must be non-empty text or a non-negative integer')
        return
    if isinstance(value, int) and value >= 0:
        return
    raise ValueError(f'{field_name} must be non-empty text or a non-negative integer')


def _validate_text_fields(record: dict[str, Any], context: str, keys: tuple[str, ...]) -> None:
    for key in keys:
        if key in record and record[key] is not None:
            _require_non_blank_string(record[key], f'{context}.{key}')


def _identifier_from_aliases(
    record: dict[str, Any], keys: tuple[str, ...], context: str
) -> str | None:
    identified: list[str] = []
    for key in keys:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{context}.id must be a non-empty string')
        identified.append(value.strip())
    if not identified:
        return None
    if len(set(identified)) > 1:
        raise ValueError(f'{context}.id aliases must match')
    return identified[0]


def _optional_identifier_aliases(
    record: dict[str, Any], keys: tuple[str, ...], context: str, label: str
) -> tuple[str, str] | None:
    values: list[tuple[str, str]] = []
    for key in keys:
        if key not in record or record[key] is None:
            continue
        value = _require_non_blank_string(record[key], f'{context}.{key}')
        values.append((key, value))
    if not values:
        return None
    if len({value for _, value in values}) > 1:
        raise ValueError(f'{context} {label} aliases must match')
    return values[0]


def _present_reference_keys(record: dict[str, Any], declared_keys: tuple[str, ...]) -> list[str]:
    return [key for key in declared_keys if key in record]


def _validate_active_subset(
    reference_sets: dict[str, set[str]],
    *,
    context: str,
    base_key: str,
    active_key: str,
) -> None:
    if base_key not in reference_sets or active_key not in reference_sets:
        return
    outside = sorted(reference_sets[active_key] - reference_sets[base_key])
    if outside:
        raise ValueError(
            f'{context}.{active_key} must be a subset of {context}.{base_key}: '
            f'{", ".join(outside)}'
        )


def _validate_reference_list(
    record: dict[str, Any],
    key: str,
    known_ids: set[str],
    context: str,
    kind: str,
) -> set[str]:
    if key not in record or record[key] is None:
        return set()
    value = record[key]
    if not isinstance(value, list):
        raise ValueError(f'{context}.{key} must be an array of non-empty strings')
    seen: set[str] = set()
    for reference_index, reference in enumerate(value):
        reference_context = f'{context}.{key}[{reference_index}]'
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f'{reference_context} must be a non-empty string')
        normalized = reference.strip()
        if normalized in seen:
            raise ValueError(f'{reference_context} duplicates {kind} id reference: {normalized}')
        seen.add(normalized)
    missing = sorted(seen - known_ids)
    if missing:
        raise ValueError(f'{context}.{key} references unknown {kind} ids: {", ".join(missing)}')
    return seen


def _validate_string_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f'{field_name} must be an array of non-empty strings')
    normalized: list[str] = []
    for index, item in enumerate(value):
        normalized.append(_require_non_blank_string(item, f'{field_name}[{index}]'))
    return normalized


def _validate_measurement_reference(
    record: dict[str, Any],
    context: str,
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    for key in ('unit', 'unit_symbol'):
        if key not in record or record[key] is None:
            continue
        token = _require_non_blank_string(record[key], f'{context}.{key}')
        if allowed_units and token not in allowed_units:
            raise ValueError(f'{context}.{key} references unknown unit: {token}')
    if 'unit_system' in record and record['unit_system'] is not None:
        system = _require_non_blank_string(record['unit_system'], f'{context}.unit_system')
        if unit_system is not None and system != unit_system:
            raise ValueError(f'{context}.unit_system must match {unit_system}')


def _validate_record_source_value(
    source: Any,
    context: str,
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    if isinstance(source, str):
        _require_non_blank_string(source, context)
        return
    if isinstance(source, dict):
        _validate_source_metadata(source, context, allowed_units, unit_system)
        return
    raise ValueError(f'{context} must be non-empty text or an object')


def _validate_field_descriptions(
    value: Any,
    context: str,
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    if not isinstance(value, dict):
        raise ValueError(f'{context} must be an object')
    for raw_key, entry in value.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f'{context} keys must be non-empty strings')
        entry_context = f'{context}.{raw_key.strip()}'
        if isinstance(entry, str):
            _require_non_blank_string(entry, entry_context)
            continue
        if not isinstance(entry, dict):
            raise ValueError(f'{entry_context} must be non-empty text or an object')
        recognized = False
        for key in ('description', 'label', 'name', 'notes'):
            if key in entry and entry[key] is not None:
                _require_non_blank_string(entry[key], f'{entry_context}.{key}')
                recognized = True
        if 'source' in entry and entry['source'] is not None:
            _validate_record_source_value(
                entry['source'], f'{entry_context}.source', allowed_units, unit_system
            )
            recognized = True
        if 'source_reference' in entry and entry['source_reference'] is not None:
            _require_non_blank_string(entry['source_reference'], f'{entry_context}.source_reference')
            recognized = True
        if 'version' in entry and entry['version'] is not None:
            _validate_optional_version(entry['version'], f'{entry_context}.version')
            recognized = True
        _validate_measurement_reference(entry, entry_context, allowed_units, unit_system)
        if any(key in entry and entry[key] is not None for key in ('unit', 'unit_symbol')):
            recognized = True
        if not recognized:
            raise ValueError(f'{entry_context} must include a non-empty description or unit')


def _validate_source_metadata(
    source: dict[str, Any],
    context: str,
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    if not isinstance(source, dict):
        raise ValueError(f'{context} must be an object')
    _validate_time_fields(source, context)
    _validate_nested_time_range(source, context)
    for key in _SOURCE_TEXT_FIELDS:
        if key in source and source[key] is not None:
            _require_non_blank_string(source[key], f'{context}.{key}')
    if 'version' in source and source['version'] is not None:
        _validate_optional_version(source['version'], f'{context}.version')
    for key in ('applicable_scenarios', 'scenarios', 'tags'):
        if key in source and source[key] is not None:
            _validate_string_list(source[key], f'{context}.{key}')
    for key in ('field_descriptions', 'fields'):
        if key in source and source[key] is not None:
            _validate_field_descriptions(
                source[key], f'{context}.{key}', allowed_units, unit_system
            )
    _validate_measurement_reference(source, context, allowed_units, unit_system)


def _validate_record_provenance(
    record: dict[str, Any],
    context: str,
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    _validate_nested_time_range(record, context)
    _validate_measurement_reference(record, context, allowed_units, unit_system)
    if 'source_reference' in record and record['source_reference'] is not None:
        _require_non_blank_string(record['source_reference'], f'{context}.source_reference')
    if 'source' in record and record['source'] is not None:
        _validate_record_source_value(
            record['source'], f'{context}.source', allowed_units, unit_system
        )
    if 'version' in record and record['version'] is not None:
        _validate_optional_version(record['version'], f'{context}.version')


def _validate_bounds(record: dict[str, Any], context: str) -> None:
    for base in ('count', 'quantity', 'strength'):
        lower_bounds: dict[str, int | float] = {}
        upper_bounds: dict[str, int | float] = {}
        for key in (f'min_{base}', f'minimum_{base}'):
            if key in record and record[key] is not None:
                _validate_non_negative_number(record[key], f'{context}.{key}')
                lower_bounds[key] = record[key]
        for key in (f'max_{base}', f'maximum_{base}'):
            if key in record and record[key] is not None:
                _validate_non_negative_number(record[key], f'{context}.{key}')
                upper_bounds[key] = record[key]
        if len(set(lower_bounds.values())) > 1:
            raise ValueError(f'{context}.{base} minimum bounds disagree')
        if len(set(upper_bounds.values())) > 1:
            raise ValueError(f'{context}.{base} maximum bounds disagree')
        lower = next(iter(lower_bounds.values()), None)
        upper = next(iter(upper_bounds.values()), None)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f'{context}.{base} minimum must not exceed maximum')
        if base not in record or record[base] is None:
            continue
        if lower is None and upper is None:
            continue
        value = record[base]
        if isinstance(value, str):
            raise ValueError(f'{context}.{base} bounds require a numeric value')
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f'{context}.{base} must be a non-negative number')
        if not isfinite(float(value)) or value < 0:
            raise ValueError(f'{context}.{base} must be a non-negative number')
        if lower is not None and value < lower:
            raise ValueError(f'{context}.{base} is below its minimum')
        if upper is not None and value > upper:
            raise ValueError(f'{context}.{base} is above its maximum')


def _validate_unit_definitions(
    units: dict[str, Any],
    unit_system: str,
) -> tuple[set[str], str | None]:
    if not isinstance(units, dict):
        raise ValueError('units must be an object')
    if not isinstance(unit_system, str):
        raise ValueError('unit_system must be text')
    top_system = unit_system.strip() or None
    if unit_system and top_system is None:
        raise ValueError('unit_system must be a non-empty string when provided')
    tokens: set[str] = set()
    systems: set[str] = set()
    pending: list[tuple[str, dict[str, Any]]] = []
    for raw_key, entry in units.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError('units keys must be non-empty strings')
        key = raw_key.strip()
        if key == 'system':
            systems.add(_require_non_blank_string(entry, 'units.system'))
            continue
        entry_context = f'units.{key}'
        tokens.add(key)
        if isinstance(entry, str):
            tokens.add(_require_non_blank_string(entry, entry_context))
            continue
        if not isinstance(entry, dict):
            raise ValueError(f'{entry_context} must be a unit symbol string or an object')
        label_found = False
        for label_key in ('id', 'unit_id', 'symbol', 'name', 'label', 'unit'):
            if label_key in entry and entry[label_key] is not None:
                label = _require_non_blank_string(entry[label_key], f'{entry_context}.{label_key}')
                tokens.add(label)
                label_found = True
        if not label_found:
            raise ValueError(
                f'{entry_context} must include a non-empty symbol, name, label, id or unit'
            )
        for text_key in ('dimension', 'quantity', 'description', 'source_reference'):
            if text_key in entry and entry[text_key] is not None:
                _require_non_blank_string(entry[text_key], f'{entry_context}.{text_key}')
        if 'system' in entry and entry['system'] is not None:
            systems.add(_require_non_blank_string(entry['system'], f'{entry_context}.system'))
        if 'unit_system' in entry and entry['unit_system'] is not None:
            systems.add(
                _require_non_blank_string(entry['unit_system'], f'{entry_context}.unit_system')
            )
        if 'version' in entry and entry['version'] is not None:
            _validate_optional_version(entry['version'], f'{entry_context}.version')
        for scale_key in ('scale', 'factor'):
            if scale_key in entry and entry[scale_key] is not None:
                _validate_positive_number(entry[scale_key], f'{entry_context}.{scale_key}')
        _validate_time_fields(entry, entry_context)
        _validate_nested_time_range(entry, entry_context)
        pending.append((entry_context, entry))
    if top_system is not None:
        for system in sorted(systems):
            if system != top_system:
                raise ValueError(f'units unit system must match unit_system: {system}')
        effective_system = top_system
    elif len(systems) > 1:
        raise ValueError('units definitions must use a single unit system')
    else:
        effective_system = next(iter(systems), None)
    for entry_context, entry in pending:
        if 'source' in entry and entry['source'] is not None:
            _validate_record_source_value(
                entry['source'], f'{entry_context}.source', tokens, effective_system
            )
        _validate_measurement_reference(entry, entry_context, tokens, effective_system)
    return tokens, effective_system


def _validate_parent_links(links: dict[str, str], *, context: str) -> None:
    resolved: set[str] = set()
    for node in sorted(links):
        if node in resolved:
            continue
        path: list[str] = []
        positions: dict[str, int] = {}
        current: str | None = node
        while current is not None and current in links:
            if current in resolved:
                break
            position = positions.get(current)
            if position is not None:
                cycle = path[position:] + [current]
                raise ValueError(f'{context} contains a cycle: {" -> ".join(cycle)}')
            positions[current] = len(path)
            path.append(current)
            current = links[current]
        resolved.update(path)


def _validate_stages(
    stages: list[dict[str, Any]],
    *,
    force_ids: set[str],
    unit_ids: set[str],
    initial_situation: dict[str, Any],
    allowed_units: set[str],
    unit_system: str | None,
) -> None:
    if not isinstance(stages, list):
        raise ValueError('stages must be an array of objects')
    stage_ids: set[str] = set()
    stage_orders: dict[int, str] = {}
    parsed: list[tuple[str, str, int, dict[str, Any]]] = []
    for stage_index, stage in enumerate(stages):
        context = f'stages[{stage_index}]'
        if not isinstance(stage, dict):
            raise ValueError(f'{context} must be an object')
        _validate_time_fields(stage, context)
        _validate_nested_time_range(stage, context)
        _validate_text_fields(stage, context, _STAGE_TEXT_FIELDS)
        _validate_record_provenance(stage, context, allowed_units, unit_system)
        stage_id = _identifier_from_aliases(stage, ('id', 'stage_id'), context)
        if stage_id is None:
            raise ValueError(f'{context} must include a non-empty id or stage_id')
        if stage_id in stage_ids:
            raise ValueError(f'duplicate stage id: {stage_id}')
        stage_ids.add(stage_id)
        if not any(key in stage and stage[key] is not None for key in ('name', 'title', 'label')):
            raise ValueError(f'{context} must include a non-empty name, title or label')
        order_values: list[tuple[str, int]] = []
        for key in _STAGE_ORDER_KEYS:
            if key not in stage or stage[key] is None:
                continue
            value = stage[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{context}.{key} must be a non-negative integer')
            order_values.append((key, value))
        if not order_values:
            raise ValueError(f'{context} must include a non-negative order')
        if len({value for _, value in order_values}) > 1:
            raise ValueError(f'{context} order aliases must match')
        order = order_values[0][1]
        if order in stage_orders:
            raise ValueError(
                f'duplicate stage order: {order} ({stage_orders[order]}, {stage_id})'
            )
        stage_orders[order] = stage_id
        parsed.append((context, stage_id, order, stage))

    scenario_start, scenario_end = _time_boundaries(initial_situation, 'initial_situation')
    for context, stage_id, _, stage in parsed:
        force_reference_sets: dict[str, set[str]] = {}
        for key in _present_reference_keys(stage, _STAGE_FORCE_REFERENCE_KEYS):
            force_reference_sets[key] = _validate_reference_list(
                stage, key, force_ids, context, 'force'
            )
        _validate_active_subset(
            force_reference_sets,
            context=context,
            base_key='force_ids',
            active_key='active_force_ids',
        )
        unit_reference_sets: dict[str, set[str]] = {}
        for key in _present_reference_keys(stage, _STAGE_UNIT_REFERENCE_KEYS):
            unit_reference_sets[key] = _validate_reference_list(
                stage, key, unit_ids, context, 'unit'
            )
        _validate_active_subset(
            unit_reference_sets,
            context=context,
            base_key='unit_ids',
            active_key='active_unit_ids',
        )
        for key in ('previous_stage_id', 'next_stage_id'):
            if key not in stage or stage[key] is None:
                continue
            reference = _require_non_blank_string(stage[key], f'{context}.{key}')
            if reference == stage_id:
                raise ValueError(f'{context}.{key} must not reference itself: {reference}')
            if reference not in stage_ids:
                raise ValueError(f'{context}.{key} references unknown stage id: {reference}')
        for key in (
            'depends_on',
            'depends_on_stage_ids',
            'previous_stage_ids',
            'next_stage_ids',
        ):
            references = _validate_reference_list(stage, key, stage_ids, context, 'stage')
            if stage_id in references:
                raise ValueError(f'{context}.{key} must not reference itself: {stage_id}')
        stage_start, stage_end = _time_boundaries(stage, context)
        if (
            scenario_start is not None
            and stage_start is not None
            and stage_start < scenario_start
        ):
            raise ValueError(
                f'{context} start time must not be before initial_situation start time'
            )
        if scenario_end is not None and stage_end is not None and stage_end > scenario_end:
            raise ValueError(f'{context} end time must not be after initial_situation end time')

    ordered_stages = sorted(
        ((order, context, stage, stage_id) for context, stage_id, order, stage in parsed),
        key=lambda item: item[0],
    )
    previous_stage: tuple[str, datetime] | None = None
    for _, context, stage, stage_id in ordered_stages:
        stage_start, _ = _time_boundaries(stage, context)
        if stage_start is None:
            continue
        if previous_stage is not None and stage_start < previous_stage[1]:
            raise ValueError(
                'stage order conflicts with start times: '
                f'{previous_stage[0]} starts after {stage_id}'
            )
        previous_stage = (stage_id, stage_start)


def validate_scenario_payload(
    *,
    initial_situation: dict[str, Any],
    forces: list[dict[str, Any]],
    objectives: list[str],
    constraints: list[str],
    parameters: dict[str, Any],
    stages: list[dict[str, Any]] | None = None,
    units: dict[str, Any] | None = None,
    unit_system: str = '',
    source: dict[str, Any] | None = None,
    schema_version: str = SCENARIO_TEMPLATE_SCHEMA_VERSION,
    name: str | None = None,
) -> None:
    """Validate schema, field types, references and cross-field consistency."""
    if not isinstance(schema_version, str) or (
        schema_version.strip() not in SUPPORTED_SCENARIO_TEMPLATE_SCHEMA_VERSIONS
    ):
        raise ValueError(f'schema_version must be {SCENARIO_TEMPLATE_SCHEMA_VERSION}')
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError('name must contain non-empty text')

    allowed_units, effective_unit_system = _validate_unit_definitions(
        {} if units is None else units, unit_system
    )

    _validate_time_fields(initial_situation, 'initial_situation')
    _validate_nested_time_range(initial_situation, 'initial_situation')
    _validate_time_fields(parameters, 'parameters')
    _validate_nested_time_range(parameters, 'parameters')

    for field_name, values in (('objectives', objectives), ('constraints', constraints)):
        for index, value in enumerate(values):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{field_name}[{index}] must be a non-empty string')

    force_ids: set[str] = set()
    unit_ids: set[str] = set()
    force_parent_refs: list[tuple[str | None, str, str, str]] = []
    unit_parent_force_refs: list[tuple[str, str]] = []
    for force_index, force in enumerate(forces):
        context = f'forces[{force_index}]'
        if not isinstance(force, dict):
            raise ValueError(f'{context} must be an object')
        _validate_time_fields(force, context)
        _validate_text_fields(force, context, _FORCE_TEXT_FIELDS)
        _validate_record_provenance(force, context, allowed_units, effective_unit_system)
        force_id = _identifier_from_aliases(force, ('id', 'force_id'), context)
        if force_id is not None:
            if force_id in force_ids:
                raise ValueError(f'duplicate force id: {force_id}')
            force_ids.add(force_id)
        parent_force = _optional_identifier_aliases(
            force, ('parent_id', 'parent_force_id'), context, 'parent force'
        )
        if parent_force is not None:
            parent_key, parent_value = parent_force
            if force_id is not None and parent_value == force_id:
                raise ValueError(f'{context} parent force must not reference itself: {parent_value}')
            force_parent_refs.append((force_id, context, parent_key, parent_value))

        for count_key in ('count', 'quantity'):
            if count_key in force and force[count_key] is not None:
                _validate_non_negative_number(force[count_key], f'{context}.{count_key}')
        if force.get('strength') is not None:
            _validate_strength(force['strength'], f'{context}.strength')
        _validate_bounds(force, context)

        force_unit_ids: set[str] = set()
        unit_parent_refs: list[tuple[str | None, str, str, str]] = []
        units_value = force.get('units')
        if units_value is not None:
            if not isinstance(units_value, list):
                raise ValueError(f'{context}.units must be an array')
            for unit_index, unit in enumerate(units_value):
                unit_context = f'{context}.units[{unit_index}]'
                if not isinstance(unit, dict):
                    raise ValueError(f'{unit_context} must be an object')
                _validate_time_fields(unit, unit_context)
                _validate_text_fields(unit, unit_context, _UNIT_TEXT_FIELDS)
                _validate_record_provenance(
                    unit, unit_context, allowed_units, effective_unit_system
                )
                unit_id = _identifier_from_aliases(unit, ('id', 'unit_id'), unit_context)
                if unit_id is not None:
                    if unit_id in unit_ids:
                        raise ValueError(f'duplicate unit id: {unit_id}')
                    unit_ids.add(unit_id)
                    force_unit_ids.add(unit_id)
                parent_unit = _optional_identifier_aliases(
                    unit, ('parent_id', 'parent_unit_id'), unit_context, 'parent unit'
                )
                if parent_unit is not None:
                    parent_key, parent_value = parent_unit
                    unit_parent_refs.append((unit_id, unit_context, parent_key, parent_value))
                parent_force_ref = _optional_identifier_aliases(
                    unit,
                    ('parent_force_id',),
                    unit_context,
                    'parent force',
                )
                if parent_force_ref is not None:
                    unit_parent_force_refs.append(
                        (f'{unit_context}.{parent_force_ref[0]}', parent_force_ref[1])
                    )
                for count_key in ('count', 'quantity'):
                    if count_key in unit and unit[count_key] is not None:
                        _validate_non_negative_number(
                            unit[count_key], f'{unit_context}.{count_key}'
                        )
                if unit.get('strength') is not None:
                    _validate_strength(unit['strength'], f'{unit_context}.strength')
                _validate_bounds(unit, unit_context)

        force_unit_reference_sets: dict[str, set[str]] = {}
        for key in _present_reference_keys(force, _FORCE_UNIT_REFERENCE_KEYS):
            force_unit_reference_sets[key] = _validate_reference_list(
                force, key, force_unit_ids, context, 'unit'
            )
        _validate_active_subset(
            force_unit_reference_sets,
            context=context,
            base_key='unit_ids',
            active_key='active_unit_ids',
        )
        unit_links: dict[str, str] = {}
        for unit_id, unit_context, parent_key, parent_value in unit_parent_refs:
            if parent_value not in force_unit_ids:
                raise ValueError(
                    f'{unit_context}.{parent_key} references unknown unit id: {parent_value}'
                )
            if unit_id == parent_value:
                raise ValueError(
                    f'{unit_context} parent unit must not reference itself: {parent_value}'
                )
            if unit_id is not None:
                unit_links[unit_id] = parent_value
        _validate_parent_links(unit_links, context=f'{context}.units hierarchy')

    for _force_id, context, parent_key, parent_value in force_parent_refs:
        if parent_value not in force_ids:
            raise ValueError(f'{context}.{parent_key} references unknown force id: {parent_value}')
    force_parent_links = {
        force_id: parent_value
        for force_id, _, _, parent_value in force_parent_refs
        if force_id is not None
    }
    _validate_parent_links(force_parent_links, context='force hierarchy')
    for context, parent_value in unit_parent_force_refs:
        if parent_value not in force_ids:
            raise ValueError(f'{context} references unknown force id: {parent_value}')

    force_reference_sets: dict[str, set[str]] = {}
    for key in _present_reference_keys(
        initial_situation, _INITIAL_SITUATION_FORCE_REFERENCE_KEYS
    ):
        force_reference_sets[key] = _validate_reference_list(
            initial_situation, key, force_ids, 'initial_situation', 'force'
        )
    _validate_active_subset(
        force_reference_sets,
        context='initial_situation',
        base_key='force_ids',
        active_key='active_force_ids',
    )
    unit_reference_sets: dict[str, set[str]] = {}
    for key in _present_reference_keys(initial_situation, _INITIAL_SITUATION_UNIT_REFERENCE_KEYS):
        unit_reference_sets[key] = _validate_reference_list(
            initial_situation, key, unit_ids, 'initial_situation', 'unit'
        )
    _validate_active_subset(
        unit_reference_sets,
        context='initial_situation',
        base_key='unit_ids',
        active_key='active_unit_ids',
    )
    _validate_record_provenance(
        initial_situation, 'initial_situation', allowed_units, effective_unit_system
    )
    _validate_measurement_reference(
        parameters, 'parameters', allowed_units, effective_unit_system
    )

    _validate_stages(
        [] if stages is None else stages,
        force_ids=force_ids,
        unit_ids=unit_ids,
        initial_situation=initial_situation,
        allowed_units=allowed_units,
        unit_system=effective_unit_system,
    )

    if source is not None:
        _validate_source_metadata(source, 'source', allowed_units, effective_unit_system)
