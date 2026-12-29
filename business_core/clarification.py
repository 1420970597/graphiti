"""Deterministic clarification/confirmation user-turn contracts.

When the clarification switch is enabled, a multi-turn template may insert an
explicit user clarification or confirmation turn. The trigger contract is
deterministic: it evaluates configured JSON-pointer fields in the immutable
scenario snapshot or normalized question terms, never a model guess. User turns
carry explicit origin provenance so real user-provided content is never
confused with synthetic simulator output or scenario field values.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CLARIFICATION_CONTRACT_VERSION = 'clarification-contract.v1'
MAX_CLARIFICATION_TRIGGERS = 8
MAX_CLARIFICATION_PENDING_FIELDS = 32
MAX_CLARIFICATION_MATCH_TERMS = 16
MAX_CLARIFICATION_FIELD_PATH_LENGTH = 500
MAX_CLARIFICATION_TEXT_LENGTH = 10_000
_MAX_WHITESPACE = re.compile(r'\s+')


class ClarificationTriggerKind(StrEnum):
    MISSING_REQUIREMENT = 'missing_requirement'
    AMBIGUOUS_REQUIREMENT = 'ambiguous_requirement'
    REQUIREMENT_CONFIRMATION = 'requirement_confirmation'


class ClarificationTriggerPredicate(StrEnum):
    SCENARIO_FIELD_MISSING_OR_BLANK = 'scenario_field_missing_or_blank'
    SCENARIO_FIELD_HAS_MULTIPLE_VALUES = 'scenario_field_has_multiple_values'
    SCENARIO_FIELD_PRESENT = 'scenario_field_present'
    QUESTION_CONTAINS_ANY = 'question_contains_any'


class UserTurnSourceKind(StrEnum):
    USER_PROVIDED = 'user_provided'
    SYNTHETIC_USER_SIMULATOR = 'synthetic_user_simulator'
    SCENARIO_FIELD = 'scenario_field'


_KIND_PREDICATES: dict[ClarificationTriggerKind, frozenset[ClarificationTriggerPredicate]] = {
    ClarificationTriggerKind.MISSING_REQUIREMENT: frozenset(
        {
            ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK,
            ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY,
        }
    ),
    ClarificationTriggerKind.AMBIGUOUS_REQUIREMENT: frozenset(
        {
            ClarificationTriggerPredicate.SCENARIO_FIELD_HAS_MULTIPLE_VALUES,
            ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY,
        }
    ),
    ClarificationTriggerKind.REQUIREMENT_CONFIRMATION: frozenset(
        {ClarificationTriggerPredicate.SCENARIO_FIELD_PRESENT}
    ),
}
_FIELD_PREDICATES = frozenset(
    {
        ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK,
        ClarificationTriggerPredicate.SCENARIO_FIELD_HAS_MULTIPLE_VALUES,
        ClarificationTriggerPredicate.SCENARIO_FIELD_PRESENT,
    }
)
_QUESTION_PREDICATES = frozenset({ClarificationTriggerPredicate.QUESTION_CONTAINS_ANY})


def _require_kind_predicate_compatible(
    kind: ClarificationTriggerKind,
    predicate: ClarificationTriggerPredicate,
    *,
    context: str,
) -> None:
    if predicate not in _KIND_PREDICATES[kind]:
        raise ValueError(
            f'{context} predicate {predicate.value!r} is not valid for kind {kind.value!r}'
        )


def _require_nonblank(value: str, *, field: str) -> str:
    if not value.strip():
        raise ValueError(f'{field} must not be blank')
    return value


def _validate_finite_json(value: Any, *, context: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f'{context} must not contain non-finite JSON numbers')
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f'{context} keys must be strings')
            _validate_finite_json(item, context=context)
        return
    if isinstance(value, list | tuple):
        for item in value:
            _validate_finite_json(item, context=context)
        return
    if value is None or isinstance(value, str | int | bool):
        return
    raise ValueError(f'{context} must contain JSON values')


def validate_scenario_field_path(value: str) -> str:
    """Validate a JSON-pointer-like scenario snapshot path.

    ``#`` is the root value, matching ``snapshot-fields.v2``. Every other path
    starts with ``/`` and uses ``~0``/``~1`` escapes for ``~`` and ``/``.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError('clarification field_path must not be blank')
    if len(value) > MAX_CLARIFICATION_FIELD_PATH_LENGTH:
        raise ValueError('clarification field_path exceeds the supported length')
    if value == '#':
        return value
    if not value.startswith('/'):
        raise ValueError('clarification field_path must be # or start with /')
    for token in value[1:].split('/'):
        index = 0
        while index < len(token):
            if token[index] == '~':
                if index + 1 >= len(token) or token[index + 1] not in {'0', '1'}:
                    raise ValueError('clarification field_path contains an invalid escape')
                index += 2
                continue
            index += 1
    return value


def resolve_scenario_field_path(data: Any, field_path: str) -> tuple[bool, Any]:
    """Resolve a validated scenario field path, returning ``(found, value)``."""

    validate_scenario_field_path(field_path)
    if field_path == '#':
        return True, data
    current = data
    for raw_token in field_path[1:].split('/'):
        token = raw_token.replace('~1', '/').replace('~0', '~')
        if isinstance(current, Mapping):
            if token not in current:
                return False, None
            current = current[token]
            continue
        if isinstance(current, list):
            if not token.isdigit():
                return False, None
            index = int(token)
            if index >= len(current):
                return False, None
            current = current[index]
            continue
        return False, None
    return True, current


def _is_blank_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list | tuple | Mapping):
        return len(value) == 0
    return False


def _nonblank_candidates(value: Any) -> list[Any]:
    if isinstance(value, list | tuple):
        return [item for item in value if not _is_blank_value(item)]
    if isinstance(value, Mapping):
        return [item for item in value.values() if not _is_blank_value(item)]
    return []


def _normalize_text(value: str) -> str:
    return _MAX_WHITESPACE.sub(' ', value.strip()).casefold()


class UserTurnSource(BaseModel):
    """Explicit origin of one user turn, including model provenance if simulated."""

    model_config = ConfigDict(extra='forbid')

    kind: UserTurnSourceKind
    source_ref: str = Field(min_length=1, max_length=500)
    note: str = Field(default='', max_length=2_000)
    model_id: str | None = Field(default=None, max_length=200)
    prompt_version: str | None = Field(default=None, max_length=500)
    parameters: dict[str, Any] = Field(default_factory=dict)
    scenario_field_path: str | None = Field(default=None, max_length=500)

    @field_validator('source_ref')
    @classmethod
    def validate_source_ref(cls, value: str) -> str:
        return _require_nonblank(value, field='user turn source_ref')

    @field_validator('note')
    @classmethod
    def validate_note(cls, value: str) -> str:
        return value

    @field_validator('model_id', 'prompt_version')
    @classmethod
    def validate_optional_model_fields(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _require_nonblank(value, field=f'user turn source {info.field_name}')
        return value

    @field_validator('scenario_field_path')
    @classmethod
    def validate_scenario_path(cls, value: str | None) -> str | None:
        if value is not None:
            validate_scenario_field_path(value)
        return value

    @model_validator(mode='after')
    def validate_source_provenance(self) -> UserTurnSource:
        _validate_finite_json(self.parameters, context='user turn source parameters')
        if self.kind is UserTurnSourceKind.USER_PROVIDED:
            if (
                self.model_id is not None
                or self.prompt_version is not None
                or self.parameters
                or self.scenario_field_path is not None
            ):
                raise ValueError(
                    'user_provided user turns must not claim model, prompt or scenario provenance'
                )
        elif self.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR:
            if not self.model_id or not self.prompt_version:
                raise ValueError(
                    'synthetic_user_simulator user turns require model_id and prompt_version'
                )
            if self.scenario_field_path is not None:
                raise ValueError(
                    'synthetic_user_simulator user turns must not declare scenario_field_path'
                )
        else:
            if not self.scenario_field_path:
                raise ValueError('scenario_field user turns require scenario_field_path')
            if self.model_id is not None or self.prompt_version is not None or self.parameters:
                raise ValueError(
                    'scenario_field user turns must not claim model or prompt provenance'
                )
        return self


class ClarificationResponseSource(BaseModel):
    """Request-level source used to fill one clarification user response."""

    model_config = ConfigDict(extra='forbid')

    kind: UserTurnSourceKind
    source_ref: str | None = Field(default=None, max_length=500)
    note: str = Field(default='', max_length=2_000)
    content: str | None = Field(default=None, max_length=MAX_CLARIFICATION_TEXT_LENGTH)
    scenario_field_path: str | None = Field(default=None, max_length=500)
    simulator_prompt: str | None = Field(default=None, max_length=MAX_CLARIFICATION_TEXT_LENGTH)
    simulator_prompt_version: str | None = Field(default=None, max_length=100)

    @field_validator('source_ref')
    @classmethod
    def validate_source_ref(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='clarification response source_ref')
        return value

    @field_validator('scenario_field_path')
    @classmethod
    def validate_scenario_path(cls, value: str | None) -> str | None:
        if value is not None:
            validate_scenario_field_path(value)
        return value

    @field_validator('simulator_prompt_version')
    @classmethod
    def validate_prompt_version(cls, value: str | None) -> str | None:
        if value is not None:
            _require_nonblank(value, field='clarification simulator_prompt_version')
        return value

    @model_validator(mode='after')
    def validate_response_source(self) -> ClarificationResponseSource:
        if self.kind is UserTurnSourceKind.USER_PROVIDED:
            if not self.source_ref:
                raise ValueError('user_provided clarification response requires source_ref')
            if self.content is None or not self.content.strip():
                raise ValueError('user_provided clarification response requires nonblank content')
            if (
                self.scenario_field_path is not None
                or self.simulator_prompt is not None
                or self.simulator_prompt_version is not None
            ):
                raise ValueError(
                    'user_provided clarification response must not configure simulator '
                    'or scenario field sources'
                )
        elif self.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR:
            if not self.source_ref:
                raise ValueError('synthetic_user_simulator requires source_ref')
            if (
                self.simulator_prompt is None
                or not self.simulator_prompt.strip()
                or not self.simulator_prompt_version
            ):
                raise ValueError(
                    'synthetic_user_simulator requires simulator_prompt and '
                    'simulator_prompt_version'
                )
            if self.content is not None or self.scenario_field_path is not None:
                raise ValueError(
                    'synthetic_user_simulator must not configure content or scenario_field_path'
                )
        else:
            if self.source_ref is not None:
                raise ValueError(
                    'scenario_field clarification response must not configure source_ref; '
                    'user turn provenance binds the scenario evidence source id'
                )
            if not self.scenario_field_path:
                raise ValueError(
                    'scenario_field clarification response requires scenario_field_path'
                )
            if (
                self.content is not None
                or self.simulator_prompt is not None
                or self.simulator_prompt_version is not None
            ):
                raise ValueError(
                    'scenario_field clarification response must not configure content or '
                    'a simulator prompt'
                )
        return self


class ClarificationTrigger(BaseModel):
    """One deterministic trigger rule and its explicit clarification response source."""

    model_config = ConfigDict(extra='forbid')

    trigger_id: str = Field(min_length=1, max_length=200)
    kind: ClarificationTriggerKind
    reason: str = Field(min_length=1, max_length=2_000)
    pending_fields: list[str] = Field(min_length=1, max_length=MAX_CLARIFICATION_PENDING_FIELDS)
    predicate: ClarificationTriggerPredicate
    field_path: str | None = Field(default=None, max_length=500)
    match_terms: list[str] = Field(default_factory=list, max_length=MAX_CLARIFICATION_MATCH_TERMS)
    response: ClarificationResponseSource

    @field_validator('trigger_id')
    @classmethod
    def validate_trigger_id(cls, value: str) -> str:
        return _require_nonblank(value, field='clarification trigger_id')

    @field_validator('reason')
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return _require_nonblank(value, field='clarification trigger reason')

    @field_validator('pending_fields')
    @classmethod
    def validate_pending_fields(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError('clarification pending_fields items must not be blank')
            if len(item) > 200:
                raise ValueError('clarification pending_fields items exceed the supported length')
        if len(set(value)) != len(value):
            raise ValueError('clarification pending_fields must not contain duplicates')
        return value

    @field_validator('match_terms')
    @classmethod
    def validate_match_terms(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError('clarification match_terms items must not be blank')
            if len(item) > 200:
                raise ValueError('clarification match_terms items exceed the supported length')
        if len(set(value)) != len(value):
            raise ValueError('clarification match_terms must not contain duplicates')
        return value

    @field_validator('field_path')
    @classmethod
    def validate_field_path(cls, value: str | None) -> str | None:
        if value is not None:
            validate_scenario_field_path(value)
        return value

    @model_validator(mode='after')
    def validate_trigger_contract(self) -> ClarificationTrigger:
        _require_kind_predicate_compatible(
            self.kind, self.predicate, context='clarification trigger'
        )
        if self.predicate in _FIELD_PREDICATES:
            if self.field_path is None:
                raise ValueError('clarification field predicate requires field_path')
            if self.match_terms:
                raise ValueError('clarification field predicate must not configure match_terms')
        elif self.predicate in _QUESTION_PREDICATES:
            if self.field_path is not None:
                raise ValueError('clarification question predicate must not configure field_path')
            if not self.match_terms:
                raise ValueError('clarification question predicate requires match_terms')
        return self


class ClarificationTurnContext(BaseModel):
    """Stored trigger contract and context effect for one clarification user turn."""

    model_config = ConfigDict(extra='forbid')

    schema_version: str = Field(default=CLARIFICATION_CONTRACT_VERSION, min_length=1)
    trigger_id: str = Field(min_length=1, max_length=200)
    kind: ClarificationTriggerKind
    reason: str = Field(min_length=1, max_length=2_000)
    pending_fields: list[str] = Field(min_length=1, max_length=MAX_CLARIFICATION_PENDING_FIELDS)
    predicate: ClarificationTriggerPredicate
    field_path: str | None = Field(default=None, max_length=500)
    matched_terms: list[str] = Field(default_factory=list, max_length=MAX_CLARIFICATION_MATCH_TERMS)
    context_update: str = Field(min_length=1, max_length=MAX_CLARIFICATION_TEXT_LENGTH)

    @field_validator('schema_version')
    @classmethod
    def validate_schema_version(cls, value: str) -> str:
        if value != CLARIFICATION_CONTRACT_VERSION:
            raise ValueError(
                f'clarification turn schema_version must be {CLARIFICATION_CONTRACT_VERSION}'
            )
        return value

    @field_validator('trigger_id', 'reason', 'context_update')
    @classmethod
    def validate_required_text(cls, value: str, info: Any) -> str:
        return _require_nonblank(value, field=f'clarification turn {info.field_name}')

    @field_validator('pending_fields')
    @classmethod
    def validate_pending_fields(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError('clarification turn pending_fields items must not be blank')
        if len(set(value)) != len(value):
            raise ValueError('clarification turn pending_fields must not contain duplicates')
        return value

    @field_validator('field_path')
    @classmethod
    def validate_field_path(cls, value: str | None) -> str | None:
        if value is not None:
            validate_scenario_field_path(value)
        return value

    @model_validator(mode='after')
    def validate_turn_context(self) -> ClarificationTurnContext:
        _require_kind_predicate_compatible(self.kind, self.predicate, context='clarification turn')
        if self.predicate in _FIELD_PREDICATES:
            if self.field_path is None:
                raise ValueError('clarification turn field predicate requires field_path')
            if self.matched_terms:
                raise ValueError(
                    'clarification turn field predicate must not include matched_terms'
                )
        elif self.predicate in _QUESTION_PREDICATES:
            if self.field_path is not None:
                raise ValueError(
                    'clarification turn question predicate must not include field_path'
                )
            if not self.matched_terms:
                raise ValueError('clarification turn question predicate requires matched_terms')
        return self


class ClarificationEvaluation(BaseModel):
    """Deterministic result of evaluating one configured trigger for a question."""

    model_config = ConfigDict(extra='forbid')

    trigger_id: str = Field(min_length=1, max_length=200)
    kind: ClarificationTriggerKind
    matched: bool
    predicate: ClarificationTriggerPredicate
    field_path: str | None = Field(default=None, max_length=500)
    matched_terms: list[str] = Field(default_factory=list, max_length=MAX_CLARIFICATION_MATCH_TERMS)

    @model_validator(mode='after')
    def validate_evaluation_contract(self) -> ClarificationEvaluation:
        _require_kind_predicate_compatible(
            self.kind, self.predicate, context='clarification evaluation'
        )
        return self


def evaluate_clarification_trigger(
    trigger: ClarificationTrigger,
    *,
    question: str,
    scenario_data: Mapping[str, Any],
) -> ClarificationEvaluation:
    """Evaluate one trigger deterministically without calling a model."""

    matched_terms: list[str] = []
    if trigger.predicate in _QUESTION_PREDICATES:
        normalized_question = _normalize_text(question)
        matched_terms = [
            term
            for term in trigger.match_terms
            if _normalize_text(term) and _normalize_text(term) in normalized_question
        ]
        matched = bool(matched_terms)
    else:
        assert trigger.field_path is not None
        found, value = resolve_scenario_field_path(scenario_data, trigger.field_path)
        if trigger.predicate is ClarificationTriggerPredicate.SCENARIO_FIELD_MISSING_OR_BLANK:
            matched = not found or _is_blank_value(value)
        elif trigger.predicate is ClarificationTriggerPredicate.SCENARIO_FIELD_HAS_MULTIPLE_VALUES:
            matched = found and len(_nonblank_candidates(value)) >= 2
        else:
            matched = found and not _is_blank_value(value)
    return ClarificationEvaluation(
        trigger_id=trigger.trigger_id,
        kind=trigger.kind,
        matched=matched,
        predicate=trigger.predicate,
        field_path=trigger.field_path,
        matched_terms=matched_terms,
    )


def clarification_context_update_for(
    *,
    trigger_id: str,
    kind: ClarificationTriggerKind,
    pending_fields: list[str],
    source_kind: UserTurnSourceKind,
) -> str:
    pending = ', '.join(pending_fields)
    return (
        f'clarification trigger {trigger_id} ({kind.value}) resolved pending '
        f'fields: {pending}; source: {source_kind.value}; subsequent assistant turns include '
        'this user response in conversation history'
    )


def clarification_context_update(
    trigger: ClarificationTrigger, source_kind: UserTurnSourceKind
) -> str:
    """Build the deterministic context-effect summary stored on the user turn."""

    return clarification_context_update_for(
        trigger_id=trigger.trigger_id,
        kind=trigger.kind,
        pending_fields=trigger.pending_fields,
        source_kind=source_kind,
    )


def scenario_field_text(value: Any) -> str:
    """Render a scenario field value deterministically as user clarification text."""

    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError('scenario field clarification value is not valid JSON') from error
