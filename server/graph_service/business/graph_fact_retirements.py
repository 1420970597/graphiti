"""Versioned, append-only retirement and substitution records for graph facts.

A retirement record is scoped to one graph and one fact (a source ``episode``
or a ``relation`` edge).  Every revision is immutable, references the previous
revision through ``expected_revision``, and is written with a hash-chained
audit event in the same SQLite transaction.  An absent record means the legacy
active contract: callers that never recorded a retirement keep their original
behavior.
"""

from __future__ import annotations

import sqlite3
from contextlib import suppress
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

FactKind = Literal['episode', 'relation']
RetirementAction = Literal['retire', 'supersede', 'restore']
LifecycleStatus = Literal['active', 'retired', 'superseded']

FACT_RETIREMENT_RECORD_VERSION = 1
GRAPH_FACT_RETIREMENT_AUDIT_ACTION = 'graph_fact_retirement_recorded'
FACT_RETIREMENT_MAX_REASON_LENGTH = 2_000

_TABLE = 'graph_fact_retirements'
_MAX_IDENTIFIER_LENGTH = 500
_SQLITE_BATCH_SIZE = 400
_RECORD_COLUMNS = (
    'graph_scope',
    'fact_kind',
    'fact_uuid',
    'revision',
    'record_version',
    'action',
    'replacement_fact_kind',
    'replacement_fact_uuid',
    'actor',
    'reason',
    'created_at',
)
_SELECT_COLUMNS = ', '.join(_RECORD_COLUMNS)


class GraphFactRetirementConflict(ValueError):
    """Raised when a retirement revision guard or lifecycle transition conflicts."""


def _require_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f'{field_name} must be a non-blank identifier')
    if (
        not value
        or len(value) > _MAX_IDENTIFIER_LENGTH
        or value != value.strip()
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in value
        )
    ):
        raise ValueError(f'{field_name} must be a non-blank identifier without whitespace')
    return value


def _require_scope(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError('graph_scope must be a non-blank string')
    if len(value) > _MAX_IDENTIFIER_LENGTH or any(
        ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise ValueError('graph_scope contains invalid characters')
    return value


def _require_fact_kind(value: Any) -> FactKind:
    if value in ('episode', 'relation'):
        return cast(FactKind, value)
    raise ValueError('fact_kind must be episode or relation')


def _require_action(value: Any) -> RetirementAction:
    if value in ('retire', 'supersede', 'restore'):
        return cast(RetirementAction, value)
    raise ValueError('action must be retire, supersede, or restore')


def _require_revision(value: Any, field_name: str = 'expected_revision') -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{field_name} must be a non-negative integer')
    return value


def _require_actor(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('actor must be non-empty')
    normalized = value.strip()
    if len(normalized) > _MAX_IDENTIFIER_LENGTH or any(
        ord(character) < 32 or ord(character) == 127 for character in normalized
    ):
        raise ValueError('actor contains invalid characters')
    return normalized


def _normalize_reason(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError('reason must be a string')
    normalized = value.strip()
    if not normalized:
        raise ValueError('reason must be non-empty')
    if '\x00' in normalized:
        raise ValueError('reason must not contain NUL characters')
    try:
        normalized.encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError('reason must be valid Unicode text') from error
    if len(normalized) > FACT_RETIREMENT_MAX_REASON_LENGTH:
        raise ValueError(f'reason must be at most {FACT_RETIREMENT_MAX_REASON_LENGTH} characters')
    return normalized


def _optional_identifier(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_identifier(value, field_name)


def lifecycle_status_for_action(action: RetirementAction) -> LifecycleStatus:
    if action == 'restore':
        return 'active'
    if action == 'retire':
        return 'retired'
    return 'superseded'


class GraphFactRetirementRecord(BaseModel):
    """One immutable revision of a graph fact retirement/substitution record."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    version: Literal[1] = FACT_RETIREMENT_RECORD_VERSION
    graph_scope: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    fact_kind: FactKind
    fact_uuid: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    revision: int = Field(ge=1)
    action: RetirementAction
    replacement_fact_kind: FactKind | None = None
    replacement_fact_uuid: str | None = Field(default=None, max_length=_MAX_IDENTIFIER_LENGTH)
    actor: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    reason: str = Field(min_length=1, max_length=FACT_RETIREMENT_MAX_REASON_LENGTH)
    created_at: str = Field(min_length=1)

    @field_validator('version', mode='before')
    @classmethod
    def validate_version(cls, value: Any) -> int:
        if type(value) is not int or value != FACT_RETIREMENT_RECORD_VERSION:
            raise ValueError('graph fact retirement record version must be the integer 1')
        return value

    @field_validator('graph_scope')
    @classmethod
    def validate_scope(cls, value: str) -> str:
        return _require_scope(value)

    @field_validator('fact_kind', mode='before')
    @classmethod
    def validate_fact_kind(cls, value: Any) -> FactKind:
        return _require_fact_kind(value)

    @field_validator('fact_uuid')
    @classmethod
    def validate_fact_uuid(cls, value: str) -> str:
        return _require_identifier(value, 'fact_uuid')

    @field_validator('revision', mode='before')
    @classmethod
    def validate_record_revision(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('revision must be a positive integer')
        return value

    @field_validator('action', mode='before')
    @classmethod
    def validate_action(cls, value: Any) -> RetirementAction:
        return _require_action(value)

    @field_validator('replacement_fact_kind', mode='before')
    @classmethod
    def validate_replacement_kind(cls, value: Any) -> FactKind | None:
        if value is None:
            return None
        return _require_fact_kind(value)

    @field_validator('replacement_fact_uuid')
    @classmethod
    def validate_replacement_uuid(cls, value: str | None) -> str | None:
        return _optional_identifier(value, 'replacement_fact_uuid')

    @field_validator('actor')
    @classmethod
    def validate_actor(cls, value: str) -> str:
        return _require_actor(value)

    @field_validator('reason')
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return _normalize_reason(value)

    @model_validator(mode='after')
    def validate_replacement_fields(self) -> GraphFactRetirementRecord:
        has_replacement = (
            self.replacement_fact_kind is not None or self.replacement_fact_uuid is not None
        )
        if self.action == 'supersede':
            if self.replacement_fact_kind is None or self.replacement_fact_uuid is None:
                raise ValueError(
                    'supersede records require both replacement_fact_kind and '
                    'replacement_fact_uuid'
                )
            if self.replacement_fact_kind != self.fact_kind:
                raise ValueError('replacement fact kind must match the retired fact kind')
            if self.replacement_fact_uuid == self.fact_uuid:
                raise ValueError('replacement fact must differ from the retired fact')
        elif has_replacement:
            raise ValueError('replacement fields are only allowed for supersede records')
        return self

    @property
    def lifecycle_status(self) -> LifecycleStatus:
        return lifecycle_status_for_action(self.action)


def _record_from_row(row: Any) -> GraphFactRetirementRecord:
    values = dict(
        zip(
            _RECORD_COLUMNS,
            (row[index] for index in range(len(_RECORD_COLUMNS))),
            strict=True,
        )
    )
    return GraphFactRetirementRecord(
        version=values['record_version'],
        graph_scope=values['graph_scope'],
        fact_kind=values['fact_kind'],
        fact_uuid=values['fact_uuid'],
        revision=values['revision'],
        action=values['action'],
        replacement_fact_kind=values['replacement_fact_kind'],
        replacement_fact_uuid=values['replacement_fact_uuid'],
        actor=values['actor'],
        reason=values['reason'],
        created_at=values['created_at'],
    )


def _latest_from_connection(
    connection: sqlite3.Connection, graph_scope: str, fact_kind: FactKind, fact_uuid: str
) -> GraphFactRetirementRecord | None:
    row = connection.execute(
        f'SELECT {_SELECT_COLUMNS} FROM {_TABLE} '
        'WHERE graph_scope = ? AND fact_kind = ? AND fact_uuid = ? '
        'ORDER BY revision DESC LIMIT 1',
        (graph_scope, fact_kind, fact_uuid),
    ).fetchone()
    if row is None:
        return None
    try:
        return _record_from_row(row)
    except ValidationError as error:
        raise ValueError('corrupt graph fact retirement record') from error


def get_latest_fact_retirement(
    repository: BusinessRepository, graph_scope: str, fact_kind: FactKind, fact_uuid: str
) -> GraphFactRetirementRecord | None:
    """Return the latest retirement revision, or None when no marker exists."""
    graph_scope = _require_scope(graph_scope)
    fact_kind = _require_fact_kind(fact_kind)
    fact_uuid = _require_identifier(fact_uuid, 'fact_uuid')
    with repository._lock:
        return _latest_from_connection(
            repository._connection, graph_scope, fact_kind, fact_uuid
        )


def get_fact_retirement_history(
    repository: BusinessRepository, graph_scope: str, fact_kind: FactKind, fact_uuid: str
) -> list[GraphFactRetirementRecord]:
    """Return immutable retirement revisions for one fact, newest first."""
    graph_scope = _require_scope(graph_scope)
    fact_kind = _require_fact_kind(fact_kind)
    fact_uuid = _require_identifier(fact_uuid, 'fact_uuid')
    with repository._lock:
        rows = repository._connection.execute(
            f'SELECT {_SELECT_COLUMNS} FROM {_TABLE} '
            'WHERE graph_scope = ? AND fact_kind = ? AND fact_uuid = ? '
            'ORDER BY revision DESC',
            (graph_scope, fact_kind, fact_uuid),
        ).fetchall()
    try:
        return [_record_from_row(row) for row in rows]
    except ValidationError as error:
        raise ValueError('corrupt graph fact retirement record') from error


def get_fact_retirements(
    repository: BusinessRepository,
    graph_scope: str,
    facts: list[tuple[FactKind, str]],
) -> dict[tuple[FactKind, str], GraphFactRetirementRecord]:
    """Return the latest retirement record for each requested fact in one scope."""
    graph_scope = _require_scope(graph_scope)
    if not isinstance(facts, list):
        raise ValueError('facts must be a list')
    if not facts:
        return {}
    normalized: list[tuple[FactKind, str]] = []
    seen: set[tuple[FactKind, str]] = set()
    for fact_kind, fact_uuid in facts:
        key = (
            _require_fact_kind(fact_kind),
            _require_identifier(fact_uuid, 'fact_uuid'),
        )
        if key not in seen:
            seen.add(key)
            normalized.append(key)
    latest: dict[tuple[FactKind, str], GraphFactRetirementRecord] = {}
    with repository._lock:
        connection = repository._connection
        for start in range(0, len(normalized), _SQLITE_BATCH_SIZE):
            batch = normalized[start : start + _SQLITE_BATCH_SIZE]
            clauses = ' OR '.join('(fact_kind = ? AND fact_uuid = ?)' for _ in batch)
            parameters: list[Any] = [graph_scope]
            for fact_kind, fact_uuid in batch:
                parameters.extend((fact_kind, fact_uuid))
            rows = connection.execute(
                f'SELECT {_SELECT_COLUMNS} FROM ('
                f'SELECT {_SELECT_COLUMNS}, ROW_NUMBER() OVER ('
                'PARTITION BY fact_kind, fact_uuid ORDER BY revision DESC) AS _rn '
                f'FROM {_TABLE} WHERE graph_scope = ? AND ({clauses})'
                ') WHERE _rn = 1',
                tuple(parameters),
            ).fetchall()
            try:
                for row in rows:
                    record = _record_from_row(row)
                    latest[(record.fact_kind, record.fact_uuid)] = record
            except ValidationError as error:
                raise ValueError('corrupt graph fact retirement record') from error
    return latest


def is_fact_retired(record: GraphFactRetirementRecord | None) -> bool:
    """Whether a fact is currently retired or superseded.

    The absence of a record preserves legacy behavior: the fact is active.
    """
    return record is not None and record.lifecycle_status != 'active'


def save_fact_retirement(
    repository: BusinessRepository,
    *,
    graph_scope: str,
    fact_kind: FactKind,
    fact_uuid: str,
    expected_revision: int,
    action: RetirementAction,
    actor: str,
    reason: str,
    replacement_fact_kind: FactKind | None = None,
    replacement_fact_uuid: str | None = None,
) -> GraphFactRetirementRecord:
    """Append one immutable retirement/substitution revision and its audit event."""
    graph_scope = _require_scope(graph_scope)
    fact_kind = _require_fact_kind(fact_kind)
    fact_uuid = _require_identifier(fact_uuid, 'fact_uuid')
    expected_revision = _require_revision(expected_revision)
    action = _require_action(action)
    actor = _require_actor(actor)
    reason = _normalize_reason(reason)
    replacement_fact_kind = (
        _require_fact_kind(replacement_fact_kind)
        if replacement_fact_kind is not None
        else None
    )
    replacement_fact_uuid = _optional_identifier(
        replacement_fact_uuid, 'replacement_fact_uuid'
    )
    if action == 'supersede':
        if replacement_fact_kind is None or replacement_fact_uuid is None:
            raise ValueError(
                'supersede records require both replacement_fact_kind and replacement_fact_uuid'
            )
        if replacement_fact_kind != fact_kind:
            raise ValueError('replacement fact kind must match the retired fact kind')
        if replacement_fact_uuid == fact_uuid:
            raise ValueError('replacement fact must differ from the retired fact')
    elif replacement_fact_kind is not None or replacement_fact_uuid is not None:
        raise ValueError('replacement fields are only allowed for supersede records')

    connection = repository._connection
    with repository._lock:
        owns_transaction = not connection.in_transaction
        savepoint_name: str | None = None
        try:
            if owns_transaction:
                connection.execute('BEGIN IMMEDIATE')
            else:
                savepoint_name = f'graph_fact_retirement_{uuid4().hex}'
                connection.execute(f'SAVEPOINT {savepoint_name}')
            latest = _latest_from_connection(connection, graph_scope, fact_kind, fact_uuid)
            current_revision = latest.revision if latest is not None else 0
            if expected_revision != current_revision:
                raise GraphFactRetirementConflict(
                    'graph fact retirement revision conflict: '
                    f'expected {expected_revision}, current {current_revision}'
                )
            current_status = latest.lifecycle_status if latest is not None else 'active'
            if action in ('retire', 'supersede'):
                if current_status != 'active':
                    raise GraphFactRetirementConflict(
                        'graph fact is already retired or superseded '
                        f'at revision {current_revision}'
                    )
            elif current_status == 'active':
                raise GraphFactRetirementConflict('graph fact is not retired')
            if action == 'supersede':
                assert replacement_fact_kind is not None
                assert replacement_fact_uuid is not None
                replacement_latest = _latest_from_connection(
                    connection, graph_scope, replacement_fact_kind, replacement_fact_uuid
                )
                if is_fact_retired(replacement_latest):
                    raise GraphFactRetirementConflict(
                        'replacement graph fact is already retired or superseded'
                    )
            new_revision = current_revision + 1
            created_at = utc_now().isoformat()
            placeholders = ', '.join('?' for _ in _RECORD_COLUMNS)
            connection.execute(
                f'INSERT INTO {_TABLE} ({_SELECT_COLUMNS}) VALUES ({placeholders})',
                (
                    graph_scope,
                    fact_kind,
                    fact_uuid,
                    new_revision,
                    FACT_RETIREMENT_RECORD_VERSION,
                    action,
                    replacement_fact_kind,
                    replacement_fact_uuid,
                    actor,
                    reason,
                    created_at,
                ),
            )
            record = GraphFactRetirementRecord(
                graph_scope=graph_scope,
                fact_kind=fact_kind,
                fact_uuid=fact_uuid,
                revision=new_revision,
                action=action,
                replacement_fact_kind=replacement_fact_kind,
                replacement_fact_uuid=replacement_fact_uuid,
                actor=actor,
                reason=reason,
                created_at=created_at,
            )
            repository.record_audit(
                actor=actor,
                action=GRAPH_FACT_RETIREMENT_AUDIT_ACTION,
                object_ref=f'{graph_scope}:{fact_kind}:{fact_uuid}',
                method='PUT',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': graph_scope,
                    'fact_kind': fact_kind,
                    'fact_uuid': fact_uuid,
                    'previous_revision': current_revision,
                    'revision': new_revision,
                    'action': action,
                    'lifecycle_status': record.lifecycle_status,
                    'replacement_fact_kind': replacement_fact_kind,
                    'replacement_fact_uuid': replacement_fact_uuid,
                    'reason': reason,
                },
            )
            if owns_transaction:
                try:
                    connection.commit()
                except BaseException:
                    if connection.in_transaction:
                        connection.rollback()
                    raise
            elif savepoint_name is not None:
                connection.execute(f'RELEASE SAVEPOINT {savepoint_name}')
                savepoint_name = None
            return record
        except BaseException:
            if owns_transaction:
                if connection.in_transaction:
                    connection.rollback()
            elif savepoint_name is not None and connection.in_transaction:
                with suppress(sqlite3.Error):
                    connection.execute(f'ROLLBACK TO SAVEPOINT {savepoint_name}')
                with suppress(sqlite3.Error):
                    connection.execute(f'RELEASE SAVEPOINT {savepoint_name}')
            raise
