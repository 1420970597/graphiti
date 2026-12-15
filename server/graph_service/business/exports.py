from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

EXPORT_RETENTION = timedelta(days=7)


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
    revoked_at: datetime | None = None
    revoked_by: str | None = None
    revocation_reason: str | None = None


class DatasetExportRepository:
    def __init__(self, business_repository: BusinessRepository) -> None:
        self.business_repository = business_repository
        self.connection = business_repository._connection
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS dataset_exports (
                export_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL,
                content BLOB NOT NULL
            )"""
        )
        self.connection.execute(
            'CREATE INDEX IF NOT EXISTS dataset_exports_created_at '
            'ON dataset_exports(created_at DESC)'
        )
        self.connection.commit()

    def create(self, manifest: DatasetExportManifest, content: bytes) -> None:
        self.connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content) '
            'VALUES (?, ?, ?, ?)',
            (
                str(manifest.export_id),
                manifest.created_at.isoformat(),
                manifest.model_dump_json(),
                content,
            ),
        )
        self.connection.commit()

    def get(self, export_id: UUID | str) -> tuple[DatasetExportManifest, bytes] | None:
        row = self.connection.execute(
            'SELECT payload, content FROM dataset_exports WHERE export_id = ?',
            (str(export_id),),
        ).fetchone()
        if row is None:
            return None
        return DatasetExportManifest.model_validate_json(row['payload']), bytes(row['content'])

    def list(self) -> list[DatasetExportManifest]:
        rows = self.connection.execute(
            'SELECT payload FROM dataset_exports ORDER BY created_at DESC, export_id DESC'
        ).fetchall()
        return [DatasetExportManifest.model_validate_json(row['payload']) for row in rows]

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Physically remove expired or revoked export payloads.

        Audit records remain append-only in the business repository. This method only removes
        the export manifest and its associated file bytes after the retention gate has passed.
        """

        current = now or utc_now()
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            rows = self.connection.execute(
                'SELECT export_id, payload FROM dataset_exports'
            ).fetchall()
            removable: list[str] = []
            for row in rows:
                manifest = DatasetExportManifest.model_validate_json(row['payload'])
                if manifest.revoked_at is not None or manifest.expires_at <= current:
                    removable.append(row['export_id'])
            if removable:
                self.connection.executemany(
                    'DELETE FROM dataset_exports WHERE export_id = ?',
                    [(export_id,) for export_id in removable],
                )
            self.connection.commit()
            return len(removable)
        except BaseException:
            self.connection.rollback()
            raise

    def revoke(
        self, export_id: UUID | str, *, actor: str, reason: str
    ) -> DatasetExportManifest | None:
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            row = self.connection.execute(
                'SELECT payload FROM dataset_exports WHERE export_id = ?', (str(export_id),)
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
                'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
                (revoked.model_dump_json(), str(export_id)),
            )
            self.connection.commit()
            return revoked
        except BaseException:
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
) -> DatasetExportManifest:
    created_at = utc_now()
    return DatasetExportManifest(
        export_id=uuid4(),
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
        expires_at=created_at + EXPORT_RETENTION,
    )
