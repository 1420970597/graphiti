from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import StoredDocument
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import BusinessRepositoryDep

SOURCE_EXPORT_POLICY_TABLE = 'source_export_policies'
DEFAULT_EXPORT_POLICY_REASON = 'exports enabled by default'

_CREATE_SOURCE_EXPORT_POLICY_TABLE = f"""
CREATE TABLE IF NOT EXISTS {SOURCE_EXPORT_POLICY_TABLE} (
    document_id TEXT PRIMARY KEY,
    export_enabled INTEGER NOT NULL CHECK (export_enabled IN (0, 1)),
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


class SourceExportPolicy(BaseModel):
    document_id: str
    export_enabled: bool
    reason: str
    updated_by: str | None = None
    updated_at: str | None = None


class SourceExportPolicyUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    export_enabled: StrictBool
    reason: str = Field(min_length=1, max_length=2_000)

    @field_validator('reason')
    @classmethod
    def require_nonempty_reason(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError('reason must be non-empty')
        return normalized


def _table_exists(connection) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (SOURCE_EXPORT_POLICY_TABLE,),
    ).fetchone()
    return row is not None


def ensure_source_policy_schema(repository: BusinessRepository) -> None:
    """Create the source export policy table without disturbing existing databases."""

    connection = repository._connection
    with repository._lock:
        started_transaction = not connection.in_transaction
        if started_transaction:
            connection.execute('BEGIN IMMEDIATE')
        try:
            connection.execute(_CREATE_SOURCE_EXPORT_POLICY_TABLE)
            if started_transaction:
                connection.commit()
        except BaseException:
            if started_transaction and connection.in_transaction:
                connection.rollback()
            raise


def get_source_export_policy(
    repository: BusinessRepository, document_id: str
) -> SourceExportPolicy:
    """Read one source export policy. Missing records mean exports remain enabled."""

    connection = repository._connection
    with repository._lock:
        if not _table_exists(connection):
            return SourceExportPolicy(
                document_id=document_id,
                export_enabled=True,
                reason=DEFAULT_EXPORT_POLICY_REASON,
            )
        row = connection.execute(
            'SELECT document_id, export_enabled, reason, updated_by, updated_at '
            f'FROM {SOURCE_EXPORT_POLICY_TABLE} WHERE document_id = ?',
            (document_id,),
        ).fetchone()
    if row is None:
        return SourceExportPolicy(
            document_id=document_id,
            export_enabled=True,
            reason=DEFAULT_EXPORT_POLICY_REASON,
        )
    return SourceExportPolicy(
        document_id=row['document_id'],
        export_enabled=bool(row['export_enabled']),
        reason=row['reason'],
        updated_by=row['updated_by'],
        updated_at=row['updated_at'],
    )


def disabled_export_sources(repository: BusinessRepository, document_ids: set[str]) -> set[str]:
    """Return disabled document IDs among the requested sources, read-only.

    The helper performs SELECT statements only and never begins, commits, or rolls back a
    transaction. Callers can therefore use it inside an existing export transaction, and a
    newly initialized repository without the optional policy table safely defaults to enabled.
    """

    normalized_ids = {document_id for document_id in document_ids if document_id}
    if not normalized_ids:
        return set()
    connection = repository._connection
    with repository._lock:
        if not _table_exists(connection):
            return set()
        placeholders = ', '.join('?' for _ in normalized_ids)
        rows = connection.execute(
            f'SELECT document_id FROM {SOURCE_EXPORT_POLICY_TABLE} '
            f'WHERE export_enabled = 0 AND document_id IN ({placeholders})',
            tuple(sorted(normalized_ids)),
        ).fetchall()
    return {row['document_id'] for row in rows}


def _manifest_source_document_ids(manifest: dict[str, object]) -> set[str]:
    source_ids: set[str] = set()
    for key in ('source_document_ids', 'secondary_source_document_ids'):
        values = manifest.get(key)
        if isinstance(values, list):
            source_ids.update(value for value in values if isinstance(value, str) and value)
    for key in ('source_document_versions', 'source_documents'):
        entries = manifest.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for id_key in ('document_id', 'source_document_id', 'id'):
                value = entry.get(id_key)
                if isinstance(value, str) and value:
                    source_ids.add(value)
    return source_ids


def _revoke_exports_for_source(
    connection,
    repository: BusinessRepository,
    *,
    source_document_id: str,
    actor: str,
    reason: str,
    disabled_at: str,
) -> list[str]:
    rows = connection.execute(
        'SELECT export_id, payload, archived_at, length(content) AS content_length '
        'FROM dataset_exports'
    ).fetchall()
    revoked_ids: list[str] = []
    for row in rows:
        try:
            manifest = json.loads(row['payload'])
        except (TypeError, ValueError):
            continue
        if not isinstance(manifest, dict):
            continue
        if source_document_id not in _manifest_source_document_ids(manifest):
            continue
        export_id = row['export_id']
        active = row['archived_at'] is None
        content_length = row['content_length'] or 0
        payload_updated = False
        newly_revoked = False
        if active and manifest.get('revoked_at') is None:
            manifest['revoked_at'] = disabled_at
            manifest['revoked_by'] = actor
            manifest['revocation_reason'] = reason
            payload_updated = True
            newly_revoked = True
        if payload_updated or content_length > 0:
            if payload_updated:
                connection.execute(
                    'UPDATE dataset_exports SET content = zeroblob(0), payload = ? '
                    'WHERE export_id = ?',
                    (
                        json.dumps(manifest, ensure_ascii=False, separators=(',', ':')),
                        export_id,
                    ),
                )
            else:
                connection.execute(
                    'UPDATE dataset_exports SET content = zeroblob(0) WHERE export_id = ?',
                    (export_id,),
                )
        if newly_revoked:
            revoked_ids.append(export_id)
            repository.record_audit(
                actor=actor,
                action='dataset_export_revoked',
                object_ref=export_id,
                method='PUT',
                status_code=200,
                commit=False,
                details={'reason': reason},
            )
    return revoked_ids


def set_source_export_policy(
    repository: BusinessRepository,
    document_id: str,
    *,
    export_enabled: bool,
    reason: str,
    actor: str,
) -> SourceExportPolicy:
    """Persist a source policy and revoke existing exports when disabling it.

    The policy update, payload revocation/zeroing, and audit records share one transaction.
    Re-enabling only changes the policy record; revoked payloads are never restored.
    """

    if not isinstance(export_enabled, bool):
        raise ValueError('export_enabled must be a boolean')
    normalized_reason = reason.strip() if isinstance(reason, str) else ''
    if not normalized_reason:
        raise ValueError('reason must be non-empty')
    if not isinstance(document_id, str) or not document_id:
        raise ValueError('document_id must be non-empty')
    if not isinstance(actor, str) or not actor:
        raise ValueError('actor must be non-empty')
    now = utc_now().isoformat()
    connection = repository._connection
    with repository._lock:
        connection.execute('BEGIN IMMEDIATE')
        try:
            connection.execute(_CREATE_SOURCE_EXPORT_POLICY_TABLE)
            connection.execute(
                f'INSERT INTO {SOURCE_EXPORT_POLICY_TABLE} '
                '(document_id, export_enabled, reason, updated_by, updated_at) '
                'VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(document_id) DO UPDATE SET '
                'export_enabled = excluded.export_enabled, '
                'reason = excluded.reason, '
                'updated_by = excluded.updated_by, '
                'updated_at = excluded.updated_at',
                (document_id, int(export_enabled), normalized_reason, actor, now),
            )
            revoked_export_ids: list[str] = []
            if not export_enabled:
                revoked_export_ids = _revoke_exports_for_source(
                    connection,
                    repository,
                    source_document_id=document_id,
                    actor=actor,
                    reason=normalized_reason,
                    disabled_at=now,
                )
            repository.record_audit(
                actor=actor,
                action='source_export_policy_updated',
                object_ref=document_id,
                method='PUT',
                status_code=200,
                commit=False,
                details={
                    'document_id': document_id,
                    'export_enabled': export_enabled,
                    'reason': normalized_reason,
                    'revoked_export_ids': revoked_export_ids,
                },
            )
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
    return SourceExportPolicy(
        document_id=document_id,
        export_enabled=export_enabled,
        reason=normalized_reason,
        updated_by=actor,
        updated_at=now,
    )


router = APIRouter(
    prefix='/api/v1', tags=['documents'], dependencies=[Depends(get_business_principal)]
)


def _require_document_scope(
    document_id: str, document_store: DocumentStoreDep, principal: BusinessPrincipalDep
) -> StoredDocument:
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    return document


@router.get('/documents/{document_id}/export-policy', response_model=SourceExportPolicy)
async def get_document_export_policy(
    document_id: str,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> SourceExportPolicy:
    _require_document_scope(document_id, document_store, principal)
    return get_source_export_policy(repository, document_id)


@router.put(
    '/documents/{document_id}/export-policy',
    response_model=SourceExportPolicy,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def update_document_export_policy(
    document_id: str,
    request: SourceExportPolicyUpdate,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> SourceExportPolicy:
    _require_document_scope(document_id, document_store, principal)
    try:
        return set_source_export_policy(
            repository,
            document_id,
            export_enabled=request.export_enabled,
            reason=request.reason,
            actor=principal.subject,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
