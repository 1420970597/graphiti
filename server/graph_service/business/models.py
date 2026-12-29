from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from graph_service.business.request_limits import (
    MAX_SCENARIO_FORCE_COUNT,
    MAX_SCENARIO_FORCES_BYTES,
    MAX_SCENARIO_JSON_BYTES,
    MAX_SCENARIO_JSON_DEPTH,
    MAX_SCENARIO_JSON_NODES,
    MAX_SCENARIO_STAGE_COUNT,
    MAX_SCENARIO_STAGES_BYTES,
    MAX_SCENARIO_TEXT_BYTES,
    MAX_SCENARIO_TEXT_ENTRIES,
    MAX_SCENARIO_TEXT_LENGTH,
    MAX_SCENARIO_UNIT_COUNT,
    request_limit_error,
    validate_json_value,
    validate_text_list,
)
from graph_service.business.scenario_schema import (
    SCENARIO_TEMPLATE_SCHEMA_VERSION,
    validate_scenario_payload,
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
    schema_version: str = Field(
        default=SCENARIO_TEMPLATE_SCHEMA_VERSION, min_length=1, max_length=100
    )
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
    scenario_type: str = Field(default='', max_length=200)
    initial_situation: dict[str, Any] = Field(default_factory=dict)
    forces: list[dict[str, Any]] = Field(default_factory=list)
    objectives: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    stages: list[dict[str, Any]] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    units: dict[str, Any] = Field(default_factory=dict)
    unit_system: str = Field(default='', max_length=100)
    source: dict[str, Any] = Field(default_factory=dict)
    source_reference: str = Field(default='', max_length=500)

    @field_validator('scenario_type')
    @classmethod
    def normalize_scenario_type(cls, value: str) -> str:
        normalized = value.strip()
        if value and not normalized:
            raise ValueError('scenario_type must not be blank when provided')
        return normalized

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
            name=self.name,
            schema_version=self.schema_version,
            initial_situation=self.initial_situation,
            forces=self.forces,
            objectives=self.objectives,
            constraints=self.constraints,
            stages=self.stages,
            parameters=self.parameters,
            units=self.units,
            unit_system=self.unit_system,
            source=self.source,
        )
        return self


class ScenarioTemplateCreate(ScenarioTemplateInput):
    template_id: UUID | None = None


def _validate_scenario_template_request_limit_fields(
    *,
    objectives: Any,
    constraints: Any,
    forces: Any,
    stages: Any,
    initial_situation: Any,
    parameters: Any,
    units: Any,
    source: Any,
) -> None:
    for field_name, values in (('objectives', objectives), ('constraints', constraints)):
        if not isinstance(values, list):
            continue
        if len(values) > MAX_SCENARIO_TEXT_ENTRIES:
            raise request_limit_error(
                f'{field_name} must contain at most {MAX_SCENARIO_TEXT_ENTRIES} entries'
            )
        if all(isinstance(value, str) for value in values):
            validate_text_list(
                values,
                field_name=field_name,
                max_entries=MAX_SCENARIO_TEXT_ENTRIES,
                max_entry_length=MAX_SCENARIO_TEXT_LENGTH,
                max_bytes=MAX_SCENARIO_TEXT_BYTES,
            )
    if isinstance(forces, list):
        if len(forces) > MAX_SCENARIO_FORCE_COUNT:
            raise request_limit_error(
                f'forces must contain at most {MAX_SCENARIO_FORCE_COUNT} entries'
            )
        unit_count = 0
        for force in forces:
            if not isinstance(force, Mapping):
                continue
            force_units = force.get('units')
            if not isinstance(force_units, list):
                continue
            unit_count += len(force_units)
            if unit_count > MAX_SCENARIO_UNIT_COUNT:
                raise request_limit_error(
                    f'units must contain at most {MAX_SCENARIO_UNIT_COUNT} entries'
                )
        for index, force in enumerate(forces):
            validate_json_value(
                force,
                field_name=f'forces[{index}]',
                max_bytes=MAX_SCENARIO_JSON_BYTES,
                max_depth=MAX_SCENARIO_JSON_DEPTH,
                max_nodes=MAX_SCENARIO_JSON_NODES,
            )
        validate_json_value(
            forces,
            field_name='forces',
            max_bytes=MAX_SCENARIO_FORCES_BYTES,
            max_depth=MAX_SCENARIO_JSON_DEPTH,
            max_nodes=MAX_SCENARIO_JSON_NODES,
        )
    if isinstance(stages, list):
        if len(stages) > MAX_SCENARIO_STAGE_COUNT:
            raise request_limit_error(
                f'stages must contain at most {MAX_SCENARIO_STAGE_COUNT} entries'
            )
        for index, stage in enumerate(stages):
            validate_json_value(
                stage,
                field_name=f'stages[{index}]',
                max_bytes=MAX_SCENARIO_JSON_BYTES,
                max_depth=MAX_SCENARIO_JSON_DEPTH,
                max_nodes=MAX_SCENARIO_JSON_NODES,
            )
        validate_json_value(
            stages,
            field_name='stages',
            max_bytes=MAX_SCENARIO_STAGES_BYTES,
            max_depth=MAX_SCENARIO_JSON_DEPTH,
            max_nodes=MAX_SCENARIO_JSON_NODES,
        )
    for field_name, value in (
        ('initial_situation', initial_situation),
        ('parameters', parameters),
        ('units', units),
        ('source', source),
    ):
        if isinstance(value, Mapping):
            validate_json_value(
                value,
                field_name=field_name,
                max_bytes=MAX_SCENARIO_JSON_BYTES,
                max_depth=MAX_SCENARIO_JSON_DEPTH,
                max_nodes=MAX_SCENARIO_JSON_NODES,
            )


def _validate_scenario_template_request_limits_before(value: Any) -> Any:
    if isinstance(value, Mapping):
        _validate_scenario_template_request_limit_fields(
            objectives=value.get('objectives', []),
            constraints=value.get('constraints', []),
            forces=value.get('forces', []),
            stages=value.get('stages', []),
            initial_situation=value.get('initial_situation', {}),
            parameters=value.get('parameters', {}),
            units=value.get('units', {}),
            source=value.get('source', {}),
        )
    return value


def _validate_scenario_template_request_limits(
    request: ScenarioTemplateCreate,
) -> ScenarioTemplateCreate:
    _validate_scenario_template_request_limit_fields(
        objectives=request.objectives,
        constraints=request.constraints,
        forces=request.forces,
        stages=request.stages,
        initial_situation=request.initial_situation,
        parameters=request.parameters,
        units=request.units,
        source=request.source,
    )
    return request


BoundedScenarioTemplateCreate = Annotated[
    ScenarioTemplateCreate,
    BeforeValidator(_validate_scenario_template_request_limits_before),
    AfterValidator(_validate_scenario_template_request_limits),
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


class GenerationTemplateKind(StrEnum):
    THINK = 'think'
    ANSWER = 'answer'


class GenerationTemplateReference(BusinessModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    template_id: UUID
    version: int = Field(ge=1)


class GenerationTemplateFields(BusinessModel):
    template_kind: GenerationTemplateKind
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
    content: str = Field(min_length=1, max_length=10_000)
    reviewer: str | None = Field(default=None, max_length=200)

    @field_validator('name', 'content')
    @classmethod
    def require_nonblank_generation_template_text(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f'{info.field_name} must not be blank')
        return value

    @field_validator('reviewer')
    @classmethod
    def normalize_generation_template_reviewer(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError('reviewer must not be blank when provided')
        return normalized


class GenerationTemplateCreate(GenerationTemplateFields):
    template_id: UUID | None = None


class GenerationTemplate(GenerationTemplateFields):
    template_id: UUID
    version: int = Field(ge=1)
    status: TemplateStatus
    enabled: bool
    created_at: datetime
    updated_at: datetime
    submitted_at: datetime | None = None
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None
    review_note: str | None = None
    published_at: datetime | None = None


class GenerationTemplateReviewDecision(BusinessModel):
    approved: bool
    note: str = Field(default='', max_length=2000)

    @model_validator(mode='after')
    def require_rejection_note(self) -> GenerationTemplateReviewDecision:
        if not self.approved and not self.note.strip():
            raise ValueError('a review note is required when rejecting a generation template')
        return self


class GenerationTemplateDiff(BusinessModel):
    template_id: UUID
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=1)
    changes: list[ScenarioTemplateFieldChange]


class GenerationTemplateList(BaseModel):
    items: list[GenerationTemplate]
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
