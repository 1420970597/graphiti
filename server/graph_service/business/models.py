from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from typing import Annotated, Any
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from graph_service.business.request_limits import (
    MAX_SCENARIO_FORCE_COUNT,
    MAX_SCENARIO_FORCES_BYTES,
    MAX_SCENARIO_JSON_BYTES,
    MAX_SCENARIO_JSON_DEPTH,
    MAX_SCENARIO_JSON_NODES,
    MAX_SCENARIO_TEXT_BYTES,
    MAX_SCENARIO_TEXT_ENTRIES,
    MAX_SCENARIO_TEXT_LENGTH,
    request_limit_error,
    validate_json_value,
    validate_text_list,
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class TemplateStatus(StrEnum):
    DRAFT = 'draft'
    IN_REVIEW = 'in_review'
    APPROVED = 'approved'
    REJECTED = 'rejected'
    PUBLISHED = 'published'
    INACTIVE = 'inactive'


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


def _parse_scenario_time(value: Any, field_name: str) -> datetime:
    if isinstance(value, bool):
        raise ValueError(f'{field_name} must be an ISO-8601 timestamp or a finite number')
    if isinstance(value, int | float):
        timestamp = float(value)
        if not isfinite(timestamp):
            raise ValueError(f'{field_name} must be finite')
        try:
            return datetime.fromtimestamp(timestamp, UTC)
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


def _validate_non_negative_number(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f'{field_name} must be a non-negative number')
    if not isfinite(float(value)) or value < 0:
        raise ValueError(f'{field_name} must be a non-negative number')


def _validate_strength(value: Any, field_name: str) -> None:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{field_name} must be non-empty text or a non-negative number')
        return
    _validate_non_negative_number(value, field_name)


def _identifier(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field_name} must be a non-empty string')
    return value.strip()


def validate_scenario_payload(
    *,
    initial_situation: dict[str, Any],
    forces: list[dict[str, Any]],
    objectives: list[str],
    constraints: list[str],
    parameters: dict[str, Any],
) -> None:
    """Validate optional structured scenario fields without constraining extensions."""
    _validate_time_fields(initial_situation, 'initial_situation')
    _validate_time_fields(parameters, 'parameters')

    for field_name, values in (('objectives', objectives), ('constraints', constraints)):
        for index, value in enumerate(values):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{field_name}[{index}] must be a non-empty string')

    force_ids: set[str] = set()
    unit_ids: set[str] = set()
    for force_index, force in enumerate(forces):
        context = f'forces[{force_index}]'
        if not isinstance(force, dict):
            raise ValueError(f'{context} must be an object')
        _validate_time_fields(force, context)
        force_id = _identifier(force.get('id', force.get('force_id')), f'{context}.id')
        if force_id is not None:
            if force_id in force_ids:
                raise ValueError(f'duplicate force id: {force_id}')
            force_ids.add(force_id)

        for count_key in ('count', 'quantity'):
            if count_key in force and force[count_key] is not None:
                _validate_non_negative_number(force[count_key], f'{context}.{count_key}')
        if force.get('strength') is not None:
            _validate_strength(force['strength'], f'{context}.strength')

        force_unit_ids: set[str] = set()
        units = force.get('units')
        if units is not None:
            if not isinstance(units, list):
                raise ValueError(f'{context}.units must be an array')
            for unit_index, unit in enumerate(units):
                unit_context = f'{context}.units[{unit_index}]'
                if not isinstance(unit, dict):
                    raise ValueError(f'{unit_context} must be an object')
                _validate_time_fields(unit, unit_context)
                unit_id = _identifier(unit.get('id', unit.get('unit_id')), f'{unit_context}.id')
                if unit_id is not None:
                    if unit_id in unit_ids:
                        raise ValueError(f'duplicate unit id: {unit_id}')
                    unit_ids.add(unit_id)
                    force_unit_ids.add(unit_id)
                for count_key in ('count', 'quantity'):
                    if count_key in unit and unit[count_key] is not None:
                        _validate_non_negative_number(
                            unit[count_key], f'{unit_context}.{count_key}'
                        )
                if unit.get('strength') is not None:
                    _validate_strength(unit['strength'], f'{unit_context}.strength')

        references = force.get('unit_ids')
        if references is not None:
            if not isinstance(references, list):
                raise ValueError(f'{context}.unit_ids must be an array of non-empty strings')
            referenced_unit_ids: set[str] = set()
            for reference_index, reference in enumerate(references):
                reference_context = f'{context}.unit_ids[{reference_index}]'
                if not isinstance(reference, str) or not reference.strip():
                    raise ValueError(f'{reference_context} must be a non-empty string')
                unit_reference = reference.strip()
                if unit_reference in referenced_unit_ids:
                    raise ValueError(
                        f'{reference_context} duplicates unit id reference: {unit_reference}'
                    )
                referenced_unit_ids.add(unit_reference)
            missing = sorted(referenced_unit_ids - force_unit_ids)
            if missing:
                raise ValueError(
                    f'{context}.unit_ids references unknown unit ids: {", ".join(missing)}'
                )

    for key in ('force_ids', 'active_force_ids'):
        references = initial_situation.get(key)
        if references is None:
            continue
        if not isinstance(references, list):
            raise ValueError(f'initial_situation.{key} must be an array of non-empty strings')
        referenced_force_ids: set[str] = set()
        for reference_index, reference in enumerate(references):
            reference_context = f'initial_situation.{key}[{reference_index}]'
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f'{reference_context} must be a non-empty string')
            force_reference = reference.strip()
            if force_reference in referenced_force_ids:
                raise ValueError(
                    f'{reference_context} duplicates force id reference: {force_reference}'
                )
            referenced_force_ids.add(force_reference)
        missing = sorted(referenced_force_ids - force_ids)
        if missing:
            raise ValueError(
                f'initial_situation.{key} references unknown force ids: {", ".join(missing)}'
            )


class TaskStatus(StrEnum):
    QUEUED = 'queued'
    PARSING = 'parsing'
    INGESTING = 'ingesting'
    QUESTION_GENERATION = 'question_generation'
    THINK_GENERATION = 'think_generation'
    ANSWER_GENERATION = 'answer_generation'
    SCORING = 'scoring'
    REVIEW = 'review'
    EXPORT = 'export'
    COMPLETED = 'completed'
    CANCELLED = 'cancelled'
    FAILED = 'failed'


class BusinessModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ScenarioTemplateFields(BusinessModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
    initial_situation: dict[str, Any] = Field(default_factory=dict)
    forces: list[dict[str, Any]] = Field(default_factory=list)
    objectives: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    source_reference: str = Field(default='', max_length=500)

    @model_validator(mode='before')
    @classmethod
    def discard_legacy_marker(cls, value: Any) -> Any:
        if isinstance(value, dict):
            value = value.copy()
            value.pop('simulated', None)
        return value


class ScenarioTemplateInput(ScenarioTemplateFields):
    @model_validator(mode='after')
    def validate_structured_data(self) -> ScenarioTemplateInput:
        validate_scenario_payload(
            initial_situation=self.initial_situation,
            forces=self.forces,
            objectives=self.objectives,
            constraints=self.constraints,
            parameters=self.parameters,
        )
        return self


class ScenarioTemplateCreate(ScenarioTemplateInput):
    template_id: UUID | None = None


def _validate_scenario_template_request_limits(
    request: ScenarioTemplateCreate,
) -> ScenarioTemplateCreate:
    validate_text_list(
        request.objectives,
        field_name='objectives',
        max_entries=MAX_SCENARIO_TEXT_ENTRIES,
        max_entry_length=MAX_SCENARIO_TEXT_LENGTH,
        max_bytes=MAX_SCENARIO_TEXT_BYTES,
    )
    validate_text_list(
        request.constraints,
        field_name='constraints',
        max_entries=MAX_SCENARIO_TEXT_ENTRIES,
        max_entry_length=MAX_SCENARIO_TEXT_LENGTH,
        max_bytes=MAX_SCENARIO_TEXT_BYTES,
    )
    if len(request.forces) > MAX_SCENARIO_FORCE_COUNT:
        raise request_limit_error(f'forces must contain at most {MAX_SCENARIO_FORCE_COUNT} entries')
    for index, force in enumerate(request.forces):
        validate_json_value(
            force,
            field_name=f'forces[{index}]',
            max_bytes=MAX_SCENARIO_JSON_BYTES,
            max_depth=MAX_SCENARIO_JSON_DEPTH,
            max_nodes=MAX_SCENARIO_JSON_NODES,
        )
    validate_json_value(
        request.forces,
        field_name='forces',
        max_bytes=MAX_SCENARIO_FORCES_BYTES,
        max_depth=MAX_SCENARIO_JSON_DEPTH,
        max_nodes=MAX_SCENARIO_JSON_NODES,
    )
    for field_name in ('initial_situation', 'parameters'):
        validate_json_value(
            getattr(request, field_name),
            field_name=field_name,
            max_bytes=MAX_SCENARIO_JSON_BYTES,
            max_depth=MAX_SCENARIO_JSON_DEPTH,
            max_nodes=MAX_SCENARIO_JSON_NODES,
        )
    return request


BoundedScenarioTemplateCreate = Annotated[
    ScenarioTemplateCreate, AfterValidator(_validate_scenario_template_request_limits)
]


class ScenarioTemplate(ScenarioTemplateFields):
    template_id: UUID
    version: int = Field(ge=1)
    status: TemplateStatus
    created_at: datetime
    updated_at: datetime
    submitted_at: datetime | None = None
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None
    review_note: str | None = None
    published_at: datetime | None = None


class ScenarioTemplateReviewDecision(BusinessModel):
    approved: bool
    note: str = Field(default='', max_length=2000)

    @model_validator(mode='after')
    def require_rejection_note(self) -> ScenarioTemplateReviewDecision:
        if not self.approved and not self.note.strip():
            raise ValueError('a review note is required when rejecting a scenario template')
        return self


class ScenarioTemplateFieldChange(BusinessModel):
    path: str
    before: Any = None
    after: Any = None
    before_present: bool
    after_present: bool


class ScenarioTemplateDiff(BusinessModel):
    template_id: UUID
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=1)
    changes: list[ScenarioTemplateFieldChange]


class ScenarioTemplateList(BaseModel):
    items: list[ScenarioTemplate]
    total: int


class ScenarioInstanceCreate(BusinessModel):
    template_id: UUID
    template_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    input_parameters: dict[str, Any] = Field(default_factory=dict)
    overrides: dict[str, Any] = Field(default_factory=dict)
    scenario_id: UUID | None = None


def _validate_scenario_instance_request_limits(
    request: ScenarioInstanceCreate,
) -> ScenarioInstanceCreate:
    for field_name in ('input_parameters', 'overrides'):
        validate_json_value(
            getattr(request, field_name),
            field_name=field_name,
            max_bytes=MAX_SCENARIO_JSON_BYTES,
            max_depth=MAX_SCENARIO_JSON_DEPTH,
            max_nodes=MAX_SCENARIO_JSON_NODES,
        )
    return request


BoundedScenarioInstanceCreate = Annotated[
    ScenarioInstanceCreate, AfterValidator(_validate_scenario_instance_request_limits)
]


class ScenarioSnapshot(BusinessModel):
    scenario_id: UUID
    template_id: UUID
    template_version: int
    snapshot_version: int
    graph_scope: str | None = Field(default=None, min_length=1, max_length=200)
    data: dict[str, Any]
    has_instantiation: bool
    created_at: datetime


class ScenarioInstance(BusinessModel):
    scenario_id: UUID
    template_id: UUID
    template_version: int = Field(ge=1)
    snapshot_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    input_parameters: dict[str, Any]
    overrides: dict[str, Any]
    diff: list[ScenarioTemplateFieldChange]
    snapshot: ScenarioSnapshot
    created_at: datetime


class TaskCreate(BusinessModel):
    task_type: str = Field(min_length=1, max_length=100)
    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, max_length=200)

    @field_validator('idempotency_key')
    @classmethod
    def reject_blank_idempotency_key(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('idempotency_key must contain 1 to 200 characters')
        return value


class DatasetTask(BusinessModel):
    task_id: UUID
    task_type: str
    scenario_id: UUID
    scenario_snapshot_version: int
    graph_scope: str
    status: TaskStatus
    progress: int = Field(ge=0, le=100)
    error: str | None = None
    idempotency_key: str | None = None
    created_at: datetime
    updated_at: datetime
