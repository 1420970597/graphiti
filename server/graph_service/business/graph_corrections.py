from __future__ import annotations

import json
import re
import sqlite3
from contextlib import suppress
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

Action = Literal['merge', 'split', 'restore']
Endpoint = Literal['source', 'target']

CORRECTION_AUDIT_ACTION = 'graph_relation_endpoint_corrected'

_TABLE = 'graph_relation_endpoint_corrections'
_PROVENANCE_TABLE = 'graph_relation_endpoint_provenance'
_MAX_IDENTIFIER_LENGTH = 500
_SQLITE_BATCH_SIZE = 500
_SHA256_PATTERN = re.compile(r'^[0-9a-f]{64}$')
_CORRECTION_COLUMNS = (
    'graph_scope',
    'edge_uuid',
    'revision',
    'action',
    'endpoint',
    'original_source_node_uuid',
    'original_target_node_uuid',
    'source_node_uuid',
    'target_node_uuid',
    'raw_evidence_sha256',
    'actor',
    'reason',
    'created_at',
)
_SELECT_COLUMNS = ', '.join(_CORRECTION_COLUMNS)


class CorrectionConflict(ValueError):
    """Raised when a correction is stale or no longer matches the raw relation."""


class EndpointCorrection(BaseModel):
    model_config = ConfigDict(extra='forbid')

    graph_scope: str = Field(min_length=1)
    edge_uuid: str = Field(min_length=1)
    revision: int = Field(ge=0)
    action: Action
    endpoint: Endpoint
    original_source_node_uuid: str = Field(min_length=1)
    original_target_node_uuid: str = Field(min_length=1)
    source_node_uuid: str = Field(min_length=1)
    target_node_uuid: str = Field(min_length=1)
    raw_evidence_sha256: str = Field(min_length=1)
    actor: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    source_document_ids: tuple[str, ...] = Field(default=(), exclude=True)
    target_document_ids: tuple[str, ...] = Field(default=(), exclude=True)
    source_alias_uuid: str | None = Field(default=None, exclude=True)
    target_alias_uuid: str | None = Field(default=None, exclude=True)


ProvenanceSide = tuple[tuple[str, ...], str | None]
ProvenanceSides = dict[str, ProvenanceSide]


def correction_document_ids(correction: EndpointCorrection | None) -> tuple[str, ...]:
    """Return stable deduplicated document dependencies across both endpoints."""
    if correction is None:
        return ()
    return tuple(dict.fromkeys((*correction.source_document_ids, *correction.target_document_ids)))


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


def _require_sha256(value: Any, field_name: str = 'raw_evidence_sha256') -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f'{field_name} must be a lowercase SHA-256 hex digest')
    return value


def _require_revision(value: Any, field_name: str = 'expected_revision') -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{field_name} must be a non-negative integer')
    return value


def _require_action(value: Any) -> Action:
    if value in ('merge', 'split', 'restore'):
        return cast(Action, value)
    raise ValueError('action must be merge, split, or restore')


def _require_endpoint(value: Any) -> Endpoint:
    if value in ('source', 'target'):
        return cast(Endpoint, value)
    raise ValueError('endpoint must be source or target')


def _require_scope(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError('graph_scope must be a non-blank string')
    if len(value) > _MAX_IDENTIFIER_LENGTH or any(
        ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise ValueError('graph_scope contains invalid characters')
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


def _require_reason(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('reason must be non-empty')
    return value.strip()


def _row_values(row: Any) -> tuple[Any, ...]:
    return tuple(row[index] for index in range(len(_CORRECTION_COLUMNS)))


def _correction_data(row: Any) -> dict[str, Any]:
    return dict(zip(_CORRECTION_COLUMNS, _row_values(row), strict=True))


def _require_document_ids(value: Any) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ValueError('merge_document_ids must be a tuple of identifiers')
    document_ids: list[str] = []
    seen: set[str] = set()
    for value_item in value:
        identifier = _require_identifier(value_item, 'merge_document_ids')
        if identifier not in seen:
            seen.add(identifier)
            document_ids.append(identifier)
    return tuple(document_ids)


def _require_optional_identifier(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_identifier(value, field_name)


def _corrupt_provenance(
    graph_scope: str, edge_uuid: str, revision: int, side: str = '*'
) -> ValueError:
    return ValueError(
        'corrupt graph relation endpoint provenance for '
        f'{graph_scope}:{edge_uuid} revision {revision} side {side}'
    )


def _legacy_provenance(data: dict[str, Any]) -> ProvenanceSides:
    source_alias_uuid: str | None = None
    target_alias_uuid: str | None = None
    if data['action'] == 'split':
        if data['endpoint'] == 'source':
            source_alias_uuid = data['original_source_node_uuid']
        else:
            target_alias_uuid = data['original_target_node_uuid']
    return {
        'source': ((), source_alias_uuid),
        'target': ((), target_alias_uuid),
    }


def _decode_document_ids(
    raw: Any, *, graph_scope: str, edge_uuid: str, revision: int, side: str
) -> tuple[str, ...]:
    if not isinstance(raw, str):
        raise _corrupt_provenance(graph_scope, edge_uuid, revision, side)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise _corrupt_provenance(graph_scope, edge_uuid, revision, side) from error
    if not isinstance(parsed, list):
        raise _corrupt_provenance(graph_scope, edge_uuid, revision, side)
    document_ids: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        try:
            identifier = _require_identifier(item, 'document_id')
        except ValueError as error:
            raise _corrupt_provenance(graph_scope, edge_uuid, revision, side) from error
        if identifier in seen:
            raise _corrupt_provenance(graph_scope, edge_uuid, revision, side)
        seen.add(identifier)
        document_ids.append(identifier)
    return tuple(document_ids)


def _decode_alias_uuid(
    raw: Any, *, graph_scope: str, edge_uuid: str, revision: int, side: str
) -> str | None:
    if raw is None:
        return None
    try:
        return _require_identifier(raw, 'alias_uuid')
    except ValueError as error:
        raise _corrupt_provenance(graph_scope, edge_uuid, revision, side) from error


def _decode_provenance_sides(
    rows: list[Any], *, graph_scope: str, edge_uuid: str, revision: int
) -> ProvenanceSides:
    if len(rows) != 2:
        raise _corrupt_provenance(graph_scope, edge_uuid, revision)
    sides: ProvenanceSides = {}
    for row in rows:
        side = row[0]
        if side not in ('source', 'target') or side in sides:
            raise _corrupt_provenance(graph_scope, edge_uuid, revision)
        sides[side] = (
            _decode_document_ids(
                row[1],
                graph_scope=graph_scope,
                edge_uuid=edge_uuid,
                revision=revision,
                side=side,
            ),
            _decode_alias_uuid(
                row[2],
                graph_scope=graph_scope,
                edge_uuid=edge_uuid,
                revision=revision,
                side=side,
            ),
        )
    if set(sides) != {'source', 'target'}:
        raise _corrupt_provenance(graph_scope, edge_uuid, revision)
    return sides


def _build_correction(data: dict[str, Any], sides: ProvenanceSides) -> EndpointCorrection:
    return EndpointCorrection(
        **data,
        source_document_ids=sides['source'][0],
        target_document_ids=sides['target'][0],
        source_alias_uuid=sides['source'][1],
        target_alias_uuid=sides['target'][1],
    )


def _encode_document_ids(document_ids: tuple[str, ...]) -> str:
    return json.dumps(list(document_ids), ensure_ascii=False)


def _latest_correction(
    connection: sqlite3.Connection, graph_scope: str, edge_uuid: str
) -> EndpointCorrection | None:
    row = connection.execute(
        f'SELECT {_SELECT_COLUMNS} FROM {_TABLE} '
        'WHERE graph_scope = ? AND edge_uuid = ? '
        'ORDER BY revision DESC LIMIT 1',
        (graph_scope, edge_uuid),
    ).fetchone()
    if row is None:
        orphan = connection.execute(
            f'SELECT 1 FROM {_PROVENANCE_TABLE} WHERE graph_scope = ? AND edge_uuid = ? LIMIT 1',
            (graph_scope, edge_uuid),
        ).fetchone()
        if orphan is not None:
            raise ValueError(
                'corrupt graph relation endpoint provenance: correction row is missing'
            )
        return None
    data = _correction_data(row)
    revision = data['revision']
    provenance_rows = connection.execute(
        f'SELECT side, document_ids_json, alias_uuid FROM {_PROVENANCE_TABLE} '
        'WHERE graph_scope = ? AND edge_uuid = ? AND revision = ?',
        (graph_scope, edge_uuid, revision),
    ).fetchall()
    if provenance_rows:
        sides = _decode_provenance_sides(
            provenance_rows,
            graph_scope=graph_scope,
            edge_uuid=edge_uuid,
            revision=revision,
        )
        orphan = connection.execute(
            f'SELECT 1 FROM {_PROVENANCE_TABLE} '
            'WHERE graph_scope = ? AND edge_uuid = ? AND revision > ? LIMIT 1',
            (graph_scope, edge_uuid, revision),
        ).fetchone()
        if orphan is not None:
            raise ValueError('corrupt graph relation endpoint provenance: unknown revision')
    else:
        older = connection.execute(
            f'SELECT 1 FROM {_PROVENANCE_TABLE} WHERE graph_scope = ? AND edge_uuid = ? LIMIT 1',
            (graph_scope, edge_uuid),
        ).fetchone()
        if older is not None:
            raise ValueError(
                'corrupt graph relation endpoint provenance: latest revision is incomplete'
            )
        sides = _legacy_provenance(data)
    return _build_correction(data, sides)


def get_corrections(
    repository: BusinessRepository, graph_scope: str, edge_uuids: list[str]
) -> dict[str, EndpointCorrection]:
    """Return the latest endpoint correction for each requested edge in one graph scope."""
    graph_scope = _require_scope(graph_scope)
    if not isinstance(edge_uuids, list):
        raise ValueError('edge_uuids must be a list')
    if not edge_uuids:
        return {}
    unique_edge_uuids = list(
        dict.fromkeys(_require_identifier(edge_uuid, 'edge_uuid') for edge_uuid in edge_uuids)
    )
    latest: dict[str, EndpointCorrection] = {}
    with repository._lock:
        connection = repository._connection
        for start in range(0, len(unique_edge_uuids), _SQLITE_BATCH_SIZE):
            batch = unique_edge_uuids[start : start + _SQLITE_BATCH_SIZE]
            placeholders = ', '.join('?' for _ in batch)
            rows = connection.execute(
                f'SELECT {_SELECT_COLUMNS} FROM ('
                f'SELECT {_SELECT_COLUMNS}, '
                'ROW_NUMBER() OVER (PARTITION BY edge_uuid ORDER BY revision DESC) AS _rn '
                f'FROM {_TABLE} '
                f'WHERE graph_scope = ? AND edge_uuid IN ({placeholders})'
                ') WHERE _rn = 1',
                (graph_scope, *batch),
            ).fetchall()
            if not rows:
                orphan = connection.execute(
                    f'SELECT 1 FROM {_PROVENANCE_TABLE} '
                    f'WHERE graph_scope = ? AND edge_uuid IN ({placeholders}) LIMIT 1',
                    (graph_scope, *batch),
                ).fetchone()
                if orphan is not None:
                    raise ValueError(
                        'corrupt graph relation endpoint provenance: correction row is missing'
                    )
                continue
            correction_data: dict[str, dict[str, Any]] = {}
            for row in rows:
                data = _correction_data(row)
                correction_data[data['edge_uuid']] = data
            provenance_rows = connection.execute(
                'SELECT p.edge_uuid, p.revision, p.side, p.document_ids_json, p.alias_uuid '
                f'FROM {_PROVENANCE_TABLE} p '
                'JOIN ('
                'SELECT edge_uuid, MAX(revision) AS revision '
                f'FROM {_TABLE} '
                f'WHERE graph_scope = ? AND edge_uuid IN ({placeholders}) '
                'GROUP BY edge_uuid'
                ') latest ON latest.edge_uuid = p.edge_uuid '
                'AND latest.revision = p.revision '
                'WHERE p.graph_scope = ?',
                (graph_scope, *batch, graph_scope),
            ).fetchall()
            grouped: dict[str, dict[int, list[tuple[Any, Any, Any]]]] = {}
            for provenance_row in provenance_rows:
                grouped.setdefault(provenance_row[0], {}).setdefault(provenance_row[1], []).append(
                    (provenance_row[2], provenance_row[3], provenance_row[4])
                )
            missing_edges: list[str] = []
            for edge_uuid, data in correction_data.items():
                revision = data['revision']
                revisions = grouped.get(edge_uuid)
                if revisions and revision in revisions:
                    if set(revisions) != {revision}:
                        raise ValueError(
                            'corrupt graph relation endpoint provenance: unexpected revision'
                        )
                    sides = _decode_provenance_sides(
                        revisions[revision],
                        graph_scope=graph_scope,
                        edge_uuid=edge_uuid,
                        revision=revision,
                    )
                else:
                    if revisions:
                        raise ValueError(
                            'corrupt graph relation endpoint provenance: unexpected revision'
                        )
                    missing_edges.append(edge_uuid)
                    sides = _legacy_provenance(data)
                latest[edge_uuid] = _build_correction(data, sides)
            if missing_edges:
                missing_placeholders = ', '.join('?' for _ in missing_edges)
                older = connection.execute(
                    f'SELECT 1 FROM {_PROVENANCE_TABLE} '
                    f'WHERE graph_scope = ? AND edge_uuid IN ({missing_placeholders}) LIMIT 1',
                    (graph_scope, *missing_edges),
                ).fetchone()
                if older is not None:
                    raise ValueError(
                        'corrupt graph relation endpoint provenance: latest revision is incomplete'
                    )
    return latest


def get_correction_history(
    repository: BusinessRepository, graph_scope: str, edge_uuid: str
) -> list[EndpointCorrection]:
    """Return all immutable correction revisions for one edge, newest first."""
    graph_scope = _require_scope(graph_scope)
    edge_uuid = _require_identifier(edge_uuid, 'edge_uuid')
    with repository._lock:
        connection = repository._connection
        rows = connection.execute(
            f'SELECT {_SELECT_COLUMNS} FROM {_TABLE} '
            'WHERE graph_scope = ? AND edge_uuid = ? ORDER BY revision DESC',
            (graph_scope, edge_uuid),
        ).fetchall()
        provenance_rows = connection.execute(
            'SELECT revision, side, document_ids_json, alias_uuid '
            f'FROM {_PROVENANCE_TABLE} '
            'WHERE graph_scope = ? AND edge_uuid = ? ORDER BY revision DESC',
            (graph_scope, edge_uuid),
        ).fetchall()
    if not rows:
        if provenance_rows:
            raise ValueError(
                'corrupt graph relation endpoint provenance: correction row is missing'
            )
        return []
    correction_data = [_correction_data(row) for row in rows]
    correction_revisions = {data['revision'] for data in correction_data}
    grouped: dict[int, list[tuple[Any, Any, Any]]] = {}
    for provenance_row in provenance_rows:
        revision = provenance_row[0]
        if revision not in correction_revisions:
            raise _corrupt_provenance(graph_scope, edge_uuid, revision)
        grouped.setdefault(revision, []).append(
            (provenance_row[1], provenance_row[2], provenance_row[3])
        )
    missing_revisions = correction_revisions - set(grouped)
    if grouped and missing_revisions and max(missing_revisions) > min(grouped):
        raise ValueError('corrupt graph relation endpoint provenance: missing revision rows')
    history: list[EndpointCorrection] = []
    for data in correction_data:
        revision = data['revision']
        if revision in grouped:
            sides = _decode_provenance_sides(
                grouped[revision],
                graph_scope=graph_scope,
                edge_uuid=edge_uuid,
                revision=revision,
            )
        else:
            sides = _legacy_provenance(data)
        history.append(_build_correction(data, sides))
    return history


def effective_endpoints(
    correction: EndpointCorrection | None,
    *,
    raw_evidence_sha256: str,
    source_node_uuid: str,
    target_node_uuid: str,
) -> tuple[str, str]:
    """Resolve current endpoints, refusing to apply a stale correction silently."""
    if correction is None:
        return source_node_uuid, target_node_uuid
    if (
        correction.raw_evidence_sha256 != raw_evidence_sha256
        or correction.original_source_node_uuid != source_node_uuid
        or correction.original_target_node_uuid != target_node_uuid
    ):
        raise CorrectionConflict(
            'relation evidence changed since the endpoint correction was recorded; '
            'an explicit restore is required'
        )
    return correction.source_node_uuid, correction.target_node_uuid


def save_correction(
    repository: BusinessRepository,
    *,
    graph_scope: str,
    edge_uuid: str,
    expected_revision: int,
    raw_evidence_sha256: str,
    source_node_uuid: str,
    target_node_uuid: str,
    action: Action,
    endpoint: Endpoint,
    target_uuid: str | None,
    actor: str,
    reason: str,
    target_edge_uuid: str | None = None,
    expected_target_revision: int | None = None,
    merge_document_ids: tuple[str, ...] = (),
    merge_alias_uuid: str | None = None,
) -> EndpointCorrection:
    """Append one immutable endpoint correction and invalidate the current review."""
    graph_scope = _require_scope(graph_scope)
    edge_uuid = _require_identifier(edge_uuid, 'edge_uuid')
    expected_revision = _require_revision(expected_revision)
    raw_evidence_sha256 = _require_sha256(raw_evidence_sha256)
    source_node_uuid = _require_identifier(source_node_uuid, 'source_node_uuid')
    target_node_uuid = _require_identifier(target_node_uuid, 'target_node_uuid')
    action = _require_action(action)
    endpoint = _require_endpoint(endpoint)
    actor = _require_actor(actor)
    reason = _require_reason(reason)
    normalized_merge_document_ids = _require_document_ids(merge_document_ids)
    normalized_merge_alias_uuid = _require_optional_identifier(merge_alias_uuid, 'merge_alias_uuid')
    if action != 'merge' and (
        normalized_merge_document_ids or normalized_merge_alias_uuid is not None
    ):
        raise ValueError(
            'merge_document_ids and merge_alias_uuid are only allowed for merge corrections'
        )
    if action == 'merge':
        merge_target_uuid = _require_identifier(target_uuid, 'target_uuid')
    else:
        if target_uuid is not None:
            raise ValueError(f'target_uuid is only allowed for merge corrections, not {action}')
        merge_target_uuid = None
    has_target_guard = target_edge_uuid is not None or expected_target_revision is not None
    target_edge: str | None = None
    target_expected_revision: int | None = None
    if has_target_guard:
        if action != 'merge':
            raise ValueError('target_edge_uuid is only allowed for merge corrections')
        if target_edge_uuid is None or expected_target_revision is None:
            raise ValueError(
                'target_edge_uuid and expected_target_revision must be provided together'
            )
        target_edge = _require_identifier(target_edge_uuid, 'target_edge_uuid')
        target_expected_revision = _require_revision(
            expected_target_revision, 'expected_target_revision'
        )
        if target_edge == edge_uuid:
            raise ValueError('merge target edge must differ from the corrected edge')

    connection = repository._connection
    with repository._lock:
        owns_transaction = not connection.in_transaction
        savepoint_name: str | None = None
        try:
            if owns_transaction:
                connection.execute('BEGIN IMMEDIATE')
            else:
                savepoint_name = f'graph_relation_endpoint_correction_{uuid4().hex}'
                connection.execute(f'SAVEPOINT {savepoint_name}')

            latest = _latest_correction(connection, graph_scope, edge_uuid)
            current_revision = latest.revision if latest is not None else 0
            if expected_revision != current_revision:
                raise CorrectionConflict(
                    'graph relation endpoint correction revision conflict: '
                    f'expected {expected_revision}, current {current_revision}'
                )
            observed_target_revision: int | None = None
            if target_edge is not None:
                latest_target = _latest_correction(connection, graph_scope, target_edge)
                observed_target_revision = (
                    latest_target.revision if latest_target is not None else 0
                )
                if observed_target_revision != target_expected_revision:
                    raise CorrectionConflict(
                        'merge target relation endpoint correction revision conflict: '
                        f'expected {target_expected_revision}, current {observed_target_revision}'
                    )

            if latest is None:
                stale = False
                original_source = source_node_uuid
                original_target = target_node_uuid
                current_source = source_node_uuid
                current_target = target_node_uuid
                previous_source_documents: tuple[str, ...] = ()
                previous_source_alias_uuid: str | None = None
                previous_target_documents: tuple[str, ...] = ()
                previous_target_alias_uuid: str | None = None
            else:
                original_source = latest.original_source_node_uuid
                original_target = latest.original_target_node_uuid
                current_source = latest.source_node_uuid
                current_target = latest.target_node_uuid
                previous_source_documents = latest.source_document_ids
                previous_source_alias_uuid = latest.source_alias_uuid
                previous_target_documents = latest.target_document_ids
                previous_target_alias_uuid = latest.target_alias_uuid
                stale = (
                    latest.raw_evidence_sha256 != raw_evidence_sha256
                    or original_source != source_node_uuid
                    or original_target != target_node_uuid
                )

            previous_source = current_source
            previous_target = current_target
            new_revision = current_revision + 1
            if stale:
                if action != 'restore':
                    raise CorrectionConflict(
                        'relation evidence changed since the endpoint correction was recorded; '
                        'only an explicit restore is allowed'
                    )
                original_source = source_node_uuid
                original_target = target_node_uuid
                candidate_source = source_node_uuid
                candidate_target = target_node_uuid
            else:
                if action == 'merge':
                    assert merge_target_uuid is not None
                    new_value = merge_target_uuid
                elif action == 'split':
                    new_value = str(uuid4())
                    while new_value in {current_source, current_target}:
                        new_value = str(uuid4())
                else:
                    new_value = source_node_uuid if endpoint == 'source' else target_node_uuid
                if endpoint == 'source':
                    candidate_source = new_value
                    candidate_target = current_target
                else:
                    candidate_source = current_source
                    candidate_target = new_value
                if candidate_source == current_source and candidate_target == current_target:
                    raise ValueError('correction does not change relation endpoints')

            if candidate_source == candidate_target:
                raise ValueError('correction must not introduce a self-loop')

            if stale:
                candidate_source_documents: tuple[str, ...] = ()
                candidate_source_alias_uuid: str | None = None
                candidate_target_documents: tuple[str, ...] = ()
                candidate_target_alias_uuid: str | None = None
            else:
                candidate_source_documents = previous_source_documents
                candidate_source_alias_uuid = previous_source_alias_uuid
                candidate_target_documents = previous_target_documents
                candidate_target_alias_uuid = previous_target_alias_uuid
                if endpoint == 'source':
                    if action == 'merge':
                        candidate_source_documents = normalized_merge_document_ids
                        candidate_source_alias_uuid = normalized_merge_alias_uuid
                    elif action == 'split':
                        candidate_source_documents = ()
                        candidate_source_alias_uuid = original_source
                    else:
                        candidate_source_documents = ()
                        candidate_source_alias_uuid = None
                else:
                    if action == 'merge':
                        candidate_target_documents = normalized_merge_document_ids
                        candidate_target_alias_uuid = normalized_merge_alias_uuid
                    elif action == 'split':
                        candidate_target_documents = ()
                        candidate_target_alias_uuid = original_target
                    else:
                        candidate_target_documents = ()
                        candidate_target_alias_uuid = None

            created_at = utc_now().isoformat()
            placeholders = ', '.join('?' for _ in _CORRECTION_COLUMNS)
            connection.execute(
                f'INSERT INTO {_TABLE} ({_SELECT_COLUMNS}) VALUES ({placeholders})',
                (
                    graph_scope,
                    edge_uuid,
                    new_revision,
                    action,
                    endpoint,
                    original_source,
                    original_target,
                    candidate_source,
                    candidate_target,
                    raw_evidence_sha256,
                    actor,
                    reason,
                    created_at,
                ),
            )
            connection.executemany(
                f'INSERT INTO {_PROVENANCE_TABLE} '
                '(graph_scope, edge_uuid, revision, side, document_ids_json, alias_uuid) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (
                    (
                        graph_scope,
                        edge_uuid,
                        new_revision,
                        'source',
                        _encode_document_ids(candidate_source_documents),
                        candidate_source_alias_uuid,
                    ),
                    (
                        graph_scope,
                        edge_uuid,
                        new_revision,
                        'target',
                        _encode_document_ids(candidate_target_documents),
                        candidate_target_alias_uuid,
                    ),
                ),
            )
            connection.execute(
                'DELETE FROM graph_relation_reviews WHERE graph_scope = ? AND edge_uuid = ?',
                (graph_scope, edge_uuid),
            )
            audit_details: dict[str, object] = {
                'action': action,
                'endpoint': endpoint,
                'previous_revision': current_revision,
                'revision': new_revision,
                'previous_source_node_uuid': previous_source,
                'previous_target_node_uuid': previous_target,
                'original_source_node_uuid': original_source,
                'original_target_node_uuid': original_target,
                'source_node_uuid': candidate_source,
                'target_node_uuid': candidate_target,
                'raw_evidence_sha256': raw_evidence_sha256,
                'reason': reason,
                'stale_evidence_reset': stale,
            }
            if target_edge is not None:
                audit_details['target_edge_uuid'] = target_edge
                audit_details['expected_target_revision'] = target_expected_revision
                audit_details['target_revision'] = observed_target_revision
            repository.record_audit(
                actor=actor,
                action=CORRECTION_AUDIT_ACTION,
                object_ref=f'{graph_scope}:{edge_uuid}',
                method='PUT',
                status_code=200,
                commit=False,
                details=audit_details,
            )
            correction = EndpointCorrection(
                graph_scope=graph_scope,
                edge_uuid=edge_uuid,
                revision=new_revision,
                action=action,
                endpoint=endpoint,
                original_source_node_uuid=original_source,
                original_target_node_uuid=original_target,
                source_node_uuid=candidate_source,
                target_node_uuid=candidate_target,
                raw_evidence_sha256=raw_evidence_sha256,
                actor=actor,
                reason=reason,
                created_at=created_at,
                source_document_ids=candidate_source_documents,
                target_document_ids=candidate_target_documents,
                source_alias_uuid=candidate_source_alias_uuid,
                target_alias_uuid=candidate_target_alias_uuid,
            )
            if owns_transaction:
                connection.commit()
            elif savepoint_name is not None:
                connection.execute(f'RELEASE SAVEPOINT {savepoint_name}')
                savepoint_name = None
            return correction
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
