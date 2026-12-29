from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.export_limits import (
    MAX_ACTIVE_EXPORTS_PER_ACTOR,
    MAX_EXPORT_ARTIFACT_BYTES,
    MAX_EXPORT_SAMPLES,
    MAX_RETAINED_EXPORT_BYTES_PER_ACTOR,
)
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

EXPORT_RETENTION = timedelta(days=7)
DEFAULT_EXPORT_DOWNLOAD_VALIDITY_DAYS = 7
MAX_EXPORT_DOWNLOAD_VALIDITY_DAYS = 3650
_EXPORT_ID_NAMESPACE = UUID('75b8de62-e10f-40ed-9e80-0aca31b2f317')
_EXPORT_INITIAL_AUDIT_ACTIONS = ('dataset_export_created', 'dataset_export_downloaded')


class DatasetExportQuotaExceededError(RuntimeError):
    """Raised when an account has no active export slot or retained bytes left."""


class DatasetExportManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    export_id: UUID
    actor: str
    format: str
    schema_version: str
    sample_count: int = Field(ge=1)
    sample_ids: list[str]
    filters: dict[str, Any]
    graph_scopes: list[str]
    corpus_ids: list[str]
    source_document_ids: list[str]
    source_document_versions: list[dict[str, str]]
    scenario_snapshot_versions: list[str]
    scenario_snapshot_hashes: list[dict[str, str]]
    template_versions: list[str]
    code_version: str | None = None
    validation: dict[str, Any]
    file_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    file_name: str
    media_type: str
    created_at: datetime
    expires_at: datetime
    archived_at: datetime | None = None
    revoked_at: datetime | None = None
    revoked_by: str | None = None
    revocation_reason: str | None = None


def _export_request_sha256(manifest: DatasetExportManifest) -> str:
    identity = manifest.model_dump(
        mode='json',
        exclude={
            'export_id',
            'created_at',
            'expires_at',
            'archived_at',
            'revoked_at',
            'revoked_by',
            'revocation_reason',
        },
    )
    canonical = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    ).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def _validate_export_content(manifest: DatasetExportManifest, content: bytes) -> None:
    if hashlib.sha256(content).hexdigest() != manifest.file_sha256:
        raise ValueError('export content does not match manifest file_sha256 hash')


class DatasetExportRepository:
    def __init__(self, business_repository: BusinessRepository) -> None:
        self.business_repository = business_repository
        self.connection = business_repository._connection

    @property
    def export_download_validity_days(self):
        return self.business_repository.export_download_validity_days

    @property
    def download_validity_days(self):
        return self.export_download_validity_days

    @property
    def export_download_validity(self):
        return self.business_repository.export_download_validity

    def _record_initial_audits(self, manifest: DatasetExportManifest) -> None:
        for action in _EXPORT_INITIAL_AUDIT_ACTIONS:
            self.business_repository.record_audit(
                actor=manifest.actor,
                action=action,
                object_ref=str(manifest.export_id),
                method='POST',
                status_code=200,
                commit=False,
            )

    def _archive_payload(
        self,
        export_id: str,
        manifest: DatasetExportManifest,
        archived_at: datetime,
        *,
        record_purge_audit: bool,
    ) -> DatasetExportManifest:
        archived = manifest.model_copy(update={'archived_at': archived_at})
        self.connection.execute(
            'UPDATE dataset_exports '
            'SET content = zeroblob(0), archived_at = ?, payload = ? '
            'WHERE export_id = ? AND archived_at IS NULL',
            (archived_at.isoformat(), archived.model_dump_json(), export_id),
        )
        if record_purge_audit and manifest.revoked_at is None:
            self.business_repository.record_audit(
                actor='system',
                action='dataset_export_payload_purged',
                object_ref=export_id,
                method='SYSTEM',
                status_code=200,
                commit=False,
                details={
                    'reason': 'expired',
                    'archived_at': archived_at.isoformat(),
                    'expires_at': manifest.expires_at.isoformat(),
                    'file_sha256': manifest.file_sha256,
                },
            )
        return archived

    def _active_equivalent(
        self, request_sha256: str, *, now: datetime
    ) -> tuple[DatasetExportManifest, bytes] | None:
        cursor = self.connection.execute(
            'SELECT export_id, payload FROM dataset_exports WHERE archived_at IS NULL '
            'ORDER BY created_at DESC, export_id DESC'
        )
        while rows := cursor.fetchmany(64):
            for row in rows:
                manifest = DatasetExportManifest.model_validate_json(row['payload'])
                if manifest.revoked_at is not None or manifest.expires_at <= now:
                    continue
                if _export_request_sha256(manifest) != request_sha256:
                    continue
                content_row = self.connection.execute(
                    'SELECT content FROM dataset_exports WHERE export_id = ?',
                    (row['export_id'],),
                ).fetchone()
                if content_row is not None:
                    return manifest, bytes(content_row['content'])
        return None

    def _has_revoked_equivalent(self, request_sha256: str) -> bool:
        cursor = self.connection.execute(
            'SELECT payload FROM dataset_exports ORDER BY created_at DESC, export_id DESC'
        )
        while rows := cursor.fetchmany(64):
            for row in rows:
                manifest = DatasetExportManifest.model_validate_json(row['payload'])
                if manifest.revoked_at is None:
                    continue
                if _export_request_sha256(manifest) == request_sha256:
                    return True
        # Archived manifests are represented by replay tombstones. A revoked
        # request stays unavailable after its manifest is archived.
        tombstone = self.connection.execute(
            'SELECT 1 FROM dataset_export_manifest_tombstones '
            'WHERE request_sha256 = ? AND revoked_at IS NOT NULL LIMIT 1',
            (request_sha256,),
        ).fetchone()
        return tombstone is not None

    def _replacement_export_id(self, manifest: DatasetExportManifest, request_sha256: str) -> UUID:
        seed = (
            f'{request_sha256}:{manifest.created_at.isoformat()}:{manifest.expires_at.isoformat()}'
        )
        attempt = 0
        while True:
            candidate = uuid5(_EXPORT_ID_NAMESPACE, seed if attempt == 0 else f'{seed}:{attempt}')
            exists = self.connection.execute(
                'SELECT 1 FROM dataset_exports WHERE export_id = ? '
                'UNION ALL '
                'SELECT 1 FROM dataset_export_manifest_tombstones WHERE export_id = ? '
                'LIMIT 1',
                (str(candidate), str(candidate)),
            ).fetchone()
            if exists is None:
                return candidate
            attempt += 1

    def _active_usage(self, actor: str, *, now: datetime) -> tuple[int, int]:
        """Return active export count and retained bytes for one account.

        Expired and revoked rows still awaiting purge are excluded by reading the stored
        manifest, matching ``purge_expired`` so quota is released as soon as an export
        stops being downloadable.
        """

        row = self.connection.execute(
            """SELECT COUNT(*) AS export_count,
                      COALESCE(SUM(LENGTH(content)), 0) AS content_bytes
               FROM dataset_exports
               WHERE archived_at IS NULL
                 AND CASE WHEN json_valid(payload) THEN
                     CASE WHEN json_extract(payload, '$.revoked_at') IS NOT NULL
                              OR julianday(json_extract(payload, '$.expires_at'))
                                 <= julianday(?)
                          THEN 0 ELSE 1 END
                     ELSE 1 END = 1
                 AND CASE WHEN json_valid(payload) THEN
                     CASE WHEN json_extract(payload, '$.actor') = ? THEN 1 ELSE 0 END
                     ELSE 0 END = 1""",
            (now.isoformat(), actor),
        ).fetchone()
        return int(row['export_count']), int(row['content_bytes'])

    def _check_quota(self, actor: str, content_bytes: int, *, now: datetime) -> None:
        """Enforce the per-account export count and retained-byte quotas.

        Counting and insertion share the caller's ``BEGIN IMMEDIATE`` transaction, so
        concurrent requests cannot both admit the last slot. Equivalent retries resolve
        to the stored manifest before this check and never consume quota twice.
        """

        active_count, retained_bytes = self._active_usage(actor, now=now)
        if active_count >= MAX_ACTIVE_EXPORTS_PER_ACTOR:
            raise DatasetExportQuotaExceededError(
                f'dataset export quota exceeded: at most {MAX_ACTIVE_EXPORTS_PER_ACTOR} '
                'active exports per account'
            )
        if retained_bytes + content_bytes > MAX_RETAINED_EXPORT_BYTES_PER_ACTOR:
            raise DatasetExportQuotaExceededError(
                'dataset export quota exceeded: at most '
                f'{MAX_RETAINED_EXPORT_BYTES_PER_ACTOR} retained bytes per account'
            )

    def _resolve_replay(
        self,
        *,
        manifest: DatasetExportManifest,
        content: bytes,
        request_sha256: str,
        now: datetime,
        revoked: bool = False,
    ) -> DatasetExportManifest:
        """Resolve a replay whose stored export is archived or tombstoned.

        Both replay paths share this policy: a revoked request stays unavailable,
        an equivalent live export is returned without consuming quota, an expired
        request stays expired, and only a still-valid request is issued a fresh id
        after the baseline quota check. The caller runs inside ``BEGIN IMMEDIATE``
        so counting, insertion and audits are one transaction.
        """

        if revoked:
            raise ValueError('dataset export request is no longer available: revoked')
        active = self._active_equivalent(request_sha256, now=now)
        if active is not None:
            active_manifest, active_content = active
            if active_content != content:
                raise ValueError('export request content differs from the archived content')
            return active_manifest
        if self._has_revoked_equivalent(request_sha256):
            raise ValueError('dataset export request is no longer available: revoked')
        if manifest.expires_at <= now:
            raise ValueError('dataset export request is no longer available: expired')
        replacement = manifest.model_copy(
            update={'export_id': self._replacement_export_id(manifest, request_sha256)}
        )
        self._check_quota(replacement.actor, len(content), now=now)
        self.connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content) '
            'VALUES (?, ?, ?, ?)',
            (
                str(replacement.export_id),
                replacement.created_at.isoformat(),
                replacement.model_dump_json(),
                content,
            ),
        )
        self._record_initial_audits(replacement)
        return replacement

    def create(
        self,
        manifest: DatasetExportManifest,
        content: bytes,
        *,
        before_persist: Callable[[], None] | None = None,
    ) -> DatasetExportManifest:
        """Persist one archive and its initial request audits atomically.

        Initial POST audits are written only when a new archive row is inserted, so equivalent
        retries return the stored manifest without duplicating audit history. Expired requests
        are archived and a fresh export is issued a new ID so expiry cannot lock out later valid
        requests; revoked archives are never resurrected.
        """

        if manifest.sample_count > MAX_EXPORT_SAMPLES or (
            len(manifest.sample_ids) > MAX_EXPORT_SAMPLES
        ):
            raise ValueError(
                f'dataset export exceeds the allowed sample count of {MAX_EXPORT_SAMPLES}'
            )
        if len(content) > MAX_EXPORT_ARTIFACT_BYTES:
            raise ValueError(
                'dataset export exceeds the allowed artifact size of '
                f'{MAX_EXPORT_ARTIFACT_BYTES} bytes'
            )
        _validate_export_content(manifest, content)
        request_sha256 = _export_request_sha256(manifest)
        with self.business_repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                if before_persist is not None:
                    before_persist()
                now = utc_now()
                row = self.connection.execute(
                    'SELECT payload, content, archived_at FROM dataset_exports WHERE export_id = ?',
                    (str(manifest.export_id),),
                ).fetchone()
                if row is None:
                    tombstone = self.connection.execute(
                        'SELECT request_sha256, revoked_at '
                        'FROM dataset_export_manifest_tombstones WHERE export_id = ?',
                        (str(manifest.export_id),),
                    ).fetchone()
                    if tombstone is None:
                        stored = manifest
                        self._check_quota(stored.actor, len(content), now=now)
                        self.connection.execute(
                            'INSERT INTO dataset_exports '
                            '(export_id, created_at, payload, content) '
                            'VALUES (?, ?, ?, ?)',
                            (
                                str(stored.export_id),
                                stored.created_at.isoformat(),
                                stored.model_dump_json(),
                                content,
                            ),
                        )
                        self._record_initial_audits(stored)
                    else:
                        if tombstone['request_sha256'] != request_sha256:
                            raise ValueError(
                                'export ID is already bound to a different export request'
                            )
                        stored = self._resolve_replay(
                            manifest=manifest,
                            content=content,
                            request_sha256=request_sha256,
                            now=now,
                            revoked=tombstone['revoked_at'] is not None,
                        )
                else:
                    stored = DatasetExportManifest.model_validate_json(row['payload'])
                    if _export_request_sha256(stored) != request_sha256:
                        raise ValueError('export ID is already bound to a different export request')
                    if stored.revoked_at is not None:
                        raise ValueError('dataset export request is no longer available: revoked')
                    if row['archived_at'] is None and stored.expires_at > now:
                        if bytes(row['content']) != content:
                            raise ValueError(
                                'export request content differs from the archived content'
                            )
                    else:
                        if row['archived_at'] is None:
                            self._archive_payload(
                                str(stored.export_id),
                                stored,
                                now,
                                record_purge_audit=True,
                            )
                        stored = self._resolve_replay(
                            manifest=manifest,
                            content=content,
                            request_sha256=request_sha256,
                            now=now,
                        )
                self.connection.commit()
                return stored
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                raise

    def get(self, export_id: UUID | str) -> tuple[DatasetExportManifest, bytes] | None:
        with self.business_repository._lock:
            row = self.connection.execute(
                'SELECT payload, content FROM dataset_exports '
                'WHERE export_id = ? AND archived_at IS NULL',
                (str(export_id),),
            ).fetchone()
            if row is None:
                return None
            manifest = DatasetExportManifest.model_validate_json(row['payload'])
            content = bytes(row['content'])
            now = utc_now()
            if manifest.revoked_at is not None or manifest.expires_at <= now:
                self.purge_expired(now=now)
                archived_row = self.connection.execute(
                    'SELECT payload FROM dataset_exports WHERE export_id = ?', (str(export_id),)
                ).fetchone()
                if archived_row is not None:
                    manifest = DatasetExportManifest.model_validate_json(archived_row['payload'])
                content = b''
            return manifest, content

    def list(
        self,
        *,
        can_access_all_scopes: bool = True,
        graph_scopes: set[str] | None = None,
        corpus_ids: set[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[DatasetExportManifest]:
        if limit is not None and limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        with self.business_repository._lock:
            self.purge_expired()
            if not can_access_all_scopes and (not graph_scopes or not corpus_ids):
                return []
            clauses: list[str] = []
            parameters: list[object] = []
            if not can_access_all_scopes:
                clauses.append(
                    """CASE WHEN json_valid(payload) THEN
                    CASE WHEN json_type(payload, '$.graph_scopes') = 'array'
                        AND json_array_length(payload, '$.graph_scopes') > 0
                        AND json_type(payload, '$.corpus_ids') = 'array'
                        AND json_array_length(payload, '$.corpus_ids') > 0
                        AND NOT EXISTS (
                            SELECT 1
                            FROM json_each(payload, '$.graph_scopes') AS graph_scope_item
                            WHERE graph_scope_item.type != 'text'
                               OR graph_scope_item.value NOT IN (
                                   SELECT value FROM json_each(?)
                               )
                        )
                        AND NOT EXISTS (
                            SELECT 1
                            FROM json_each(payload, '$.corpus_ids') AS corpus_item
                            WHERE corpus_item.type != 'text'
                               OR corpus_item.value NOT IN (
                                   SELECT value FROM json_each(?)
                               )
                        )
                    THEN 1 ELSE 0 END
                    ELSE 0 END = 1"""
                )
                parameters.append(json.dumps(sorted(graph_scopes or set())))
                parameters.append(json.dumps(sorted(corpus_ids or set())))
            where = f' WHERE {" AND ".join(clauses)}' if clauses else ''
            query = (
                'SELECT payload FROM dataset_exports'
                f'{where} ORDER BY created_at DESC, export_id DESC'
            )
            if limit is not None:
                query += ' LIMIT ? OFFSET ?'
                parameters.extend((limit, offset))
            elif offset:
                query += ' LIMIT -1 OFFSET ?'
                parameters.append(offset)
            rows = self.connection.execute(query, parameters).fetchall()
            return [DatasetExportManifest.model_validate_json(row['payload']) for row in rows]

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Remove expired or revoked bytes while retaining manifests for export history."""

        current = now or utc_now()
        with self.business_repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                rows = self.connection.execute(
                    """SELECT export_id, payload FROM dataset_exports
                       WHERE archived_at IS NULL
                         AND CASE WHEN json_valid(payload) THEN
                             CASE WHEN json_extract(payload, '$.revoked_at') IS NOT NULL
                                     OR julianday(json_extract(payload, '$.expires_at'))
                                        <= julianday(?)
                                  THEN 1 ELSE 0 END
                         ELSE 0 END = 1""",
                    (current.isoformat(),),
                ).fetchall()
                removed = 0
                for row in rows:
                    manifest = DatasetExportManifest.model_validate_json(row['payload'])
                    if manifest.revoked_at is None and manifest.expires_at > current:
                        continue
                    self._archive_payload(
                        row['export_id'],
                        manifest,
                        current,
                        record_purge_audit=manifest.revoked_at is None,
                    )
                    removed += 1
                self.connection.commit()
                return removed
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                raise

    def revoke(
        self, export_id: UUID | str, *, actor: str, reason: str
    ) -> DatasetExportManifest | None:
        with self.business_repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                row = self.connection.execute(
                    'SELECT payload FROM dataset_exports '
                    'WHERE export_id = ? AND archived_at IS NULL',
                    (str(export_id),),
                ).fetchone()
                if row is None:
                    self.connection.commit()
                    return None
                manifest = DatasetExportManifest.model_validate_json(row['payload'])
                if manifest.revoked_at is not None:
                    raise ValueError('dataset export is already revoked')
                revoked = manifest.model_copy(
                    update={
                        'revoked_at': utc_now(),
                        'revoked_by': actor,
                        'revocation_reason': reason,
                    }
                )
                self.connection.execute(
                    'UPDATE dataset_exports SET payload = ?, content = zeroblob(0) '
                    'WHERE export_id = ? AND archived_at IS NULL',
                    (revoked.model_dump_json(), str(export_id)),
                )
                self.business_repository.record_audit(
                    actor=actor,
                    action='dataset_export_revoked',
                    object_ref=str(export_id),
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={'reason': reason},
                )
                self.connection.commit()
                return revoked
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                raise


def new_export_manifest(
    *,
    actor: str,
    format: str,
    schema_version: str,
    sample_ids: list[str],
    filters: dict[str, Any],
    graph_scopes: set[str],
    corpus_ids: set[str],
    source_document_ids: set[str],
    source_document_versions: list[dict[str, str]],
    scenario_snapshot_versions: set[str],
    scenario_snapshot_hashes: list[dict[str, str]],
    template_versions: set[str],
    code_version: str | None,
    validation: dict[str, Any],
    file_name: str,
    media_type: str,
    content: bytes,
    download_validity_days: int | None = None,
    export_download_validity_days: int | None = None,
    download_validity: int | timedelta | None = None,
    export_download_validity: int | timedelta | None = None,
    export_retention: timedelta | None = None,
    business_repository: Any | None = None,
    repository: Any | None = None,
    export_repository: Any | None = None,
) -> DatasetExportManifest:
    created_at = utc_now()

    def _coerce_days(value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, timedelta):
            return max(1, int(value.total_seconds() // 86400))
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    resolved_days: int | None = None
    for candidate in (
        download_validity_days,
        export_download_validity_days,
        download_validity,
        export_download_validity,
    ):
        resolved_days = _coerce_days(candidate)
        if resolved_days is not None:
            break
    if resolved_days is None and export_retention is not None:
        resolved_days = _coerce_days(export_retention)
    if resolved_days is None:
        repo = business_repository or repository
        if repo is None and export_repository is not None:
            repo = getattr(export_repository, 'business_repository', None)
        if repo is not None:
            for attr in (
                'export_download_validity_days',
                'download_validity_days',
            ):
                getter = getattr(repo, attr, None)
                if callable(getter):
                    try:
                        resolved_days = _coerce_days(getter())
                        if resolved_days is not None:
                            break
                    except Exception:
                        resolved_days = None
                elif getter is not None:
                    resolved_days = _coerce_days(getter)
                    if resolved_days is not None:
                        break
    if resolved_days is None:
        resolved_days = max(
            1, int(EXPORT_RETENTION.total_seconds() // 86400)
        ) if EXPORT_RETENTION.total_seconds() >= 86400 else DEFAULT_EXPORT_DOWNLOAD_VALIDITY_DAYS
    if resolved_days < 1 or resolved_days > MAX_EXPORT_DOWNLOAD_VALIDITY_DAYS:
        raise ValueError(
            'export download validity must be between 1 and '
            f'{MAX_EXPORT_DOWNLOAD_VALIDITY_DAYS} days'
        )

    manifest = DatasetExportManifest(
        export_id=UUID(int=0),
        actor=actor,
        format=format,
        schema_version=schema_version,
        sample_count=len(sample_ids),
        sample_ids=sample_ids,
        filters=filters,
        graph_scopes=sorted(graph_scopes),
        corpus_ids=sorted(corpus_ids),
        source_document_ids=sorted(source_document_ids),
        source_document_versions=source_document_versions,
        scenario_snapshot_versions=sorted(scenario_snapshot_versions),
        scenario_snapshot_hashes=scenario_snapshot_hashes,
        template_versions=sorted(template_versions),
        code_version=code_version,
        validation=validation,
        file_sha256=hashlib.sha256(content).hexdigest(),
        file_name=file_name,
        media_type=media_type,
        created_at=created_at,
        expires_at=created_at + timedelta(days=resolved_days),
    )
    return manifest.model_copy(
        update={'export_id': uuid5(_EXPORT_ID_NAMESPACE, _export_request_sha256(manifest))}
    )
