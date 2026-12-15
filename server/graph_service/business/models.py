from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class TemplateStatus(StrEnum):
    DRAFT = 'draft'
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


class ScenarioTemplateInput(BusinessModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
    initial_situation: dict[str, Any] = Field(default_factory=dict)
    forces: list[dict[str, Any]] = Field(default_factory=list)
    objectives: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    source_reference: str = Field(default='', max_length=500)
    simulated: bool

    @field_validator('simulated')
    @classmethod
    def require_simulated_data(cls, value: bool) -> bool:
        if not value:
            raise ValueError('scenario data must be explicitly marked as simulated')
        return value


class ScenarioTemplateCreate(ScenarioTemplateInput):
    template_id: UUID | None = None


class ScenarioTemplate(ScenarioTemplateInput):
    template_id: UUID
    version: int = Field(ge=1)
    status: TemplateStatus
    created_at: datetime
    updated_at: datetime
    published_at: datetime | None = None


class ScenarioTemplateList(BaseModel):
    items: list[ScenarioTemplate]
    total: int


class ScenarioInstanceCreate(BusinessModel):
    template_id: UUID
    template_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    overrides: dict[str, Any] = Field(default_factory=dict)
    scenario_id: UUID | None = None


class ScenarioSnapshot(BusinessModel):
    scenario_id: UUID
    template_id: UUID
    template_version: int
    snapshot_version: int
    graph_scope: str | None = Field(default=None, min_length=1, max_length=200)
    data: dict[str, Any]
    simulated: bool
    created_at: datetime


class TaskCreate(BusinessModel):
    task_type: str = Field(min_length=1, max_length=100)
    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, max_length=200)


class TaskUpdate(BusinessModel):
    status: TaskStatus
    progress: int = Field(ge=0, le=100)
    error: str | None = None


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
