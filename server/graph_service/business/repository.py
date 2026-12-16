from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from graph_service.business.models import (
    DatasetTask,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
    utc_now,
    validate_scenario_payload,
)


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused for different task input."""


class TemplateVersionConflictError(ValueError):
    """Raised when a scenario template changed since an edit was opened."""


class BusinessRepository:
    """SQLite-backed metadata repository for the first business application slice."""

    def __init__(self, database_path: str = 'business.db') -> None:
        self.database_path = database_path
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute('PRAGMA foreign_keys = ON')
        self.initialize()

    def initialize(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scenario_templates (
                template_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                published_at TEXT,
                PRIMARY KEY (template_id, version)
            );
            CREATE TABLE IF NOT EXISTS scenario_snapshots (
                scenario_id TEXT NOT NULL,
                snapshot_version INTEGER NOT NULL,
                template_id TEXT NOT NULL,
                template_version INTEGER NOT NULL,
                graph_scope TEXT,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (scenario_id, snapshot_version),
                FOREIGN KEY (template_id, template_version)
                    REFERENCES scenario_templates (template_id, version)
            );
            CREATE TABLE IF NOT EXISTS dataset_tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                graph_scope TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL,
                error TEXT,
                idempotency_key TEXT UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_samples (
                sample_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS dataset_samples_task_status
                ON dataset_samples(task_id, status);
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                object_ref TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                method TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            );
            CREATE TRIGGER IF NOT EXISTS audit_events_no_update
            BEFORE UPDATE ON audit_events BEGIN
                SELECT RAISE(ABORT, 'audit events are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
            BEFORE DELETE ON audit_events BEGIN
                SELECT RAISE(ABORT, 'audit events are append-only');
            END;
            """
        )
        audit_columns = {
            row['name'] for row in self._connection.execute('PRAGMA table_info(audit_events)')
        }
        if 'details_json' not in audit_columns:
            self._connection.execute(
                "ALTER TABLE audit_events ADD COLUMN details_json TEXT NOT NULL DEFAULT '{}'"
            )
        self._connection.execute(
            'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (1, ?)',
            (utc_now().isoformat(),),
        )
        snapshot_columns = {
            row['name'] for row in self._connection.execute('PRAGMA table_info(scenario_snapshots)')
        }
        if 'graph_scope' not in snapshot_columns:
            self._connection.execute('ALTER TABLE scenario_snapshots ADD COLUMN graph_scope TEXT')
        self._connection.execute(
            """UPDATE scenario_snapshots
               SET graph_scope = (
                   SELECT MIN(task.graph_scope)
                   FROM dataset_tasks AS task
                   WHERE task.scenario_id = scenario_snapshots.scenario_id
                     AND task.scenario_snapshot_version = scenario_snapshots.snapshot_version
                   GROUP BY task.scenario_id, task.scenario_snapshot_version
                   HAVING COUNT(DISTINCT task.graph_scope) = 1
               )
               WHERE graph_scope IS NULL
                 AND EXISTS (
                   SELECT 1
                   FROM dataset_tasks AS task
                   WHERE task.scenario_id = scenario_snapshots.scenario_id
                     AND task.scenario_snapshot_version = scenario_snapshots.snapshot_version
                   GROUP BY task.scenario_id, task.scenario_snapshot_version
                   HAVING COUNT(DISTINCT task.graph_scope) = 1
               )"""
        )
        self._connection.execute(
            'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (2, ?)',
            (utc_now().isoformat(),),
        )
        self._connection.execute(
            'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (3, ?)',
            (utc_now().isoformat(),),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def record_audit(
        self,
        *,
        actor: str,
        action: str,
        object_ref: str,
        method: str,
        status_code: int,
        commit: bool = True,
        details: dict[str, object] | None = None,
    ) -> None:
        now = utc_now().isoformat()
        previous = self._connection.execute(
            'SELECT event_hash FROM audit_events ORDER BY event_id DESC LIMIT 1'
        ).fetchone()
        previous_hash = previous['event_hash'] if previous else ''
        event = {
            'actor': actor,
            'action': action,
            'object_ref': object_ref,
            'method': method,
            'status_code': status_code,
            'created_at': now,
            'previous_hash': previous_hash,
            'details': details or {},
        }
        event_hash = hashlib.sha256(
            json.dumps(event, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
        self._connection.execute(
            'INSERT INTO audit_events '
            '(actor, action, object_ref, details_json, method, status_code, created_at, '
            'previous_hash, event_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                actor,
                action,
                object_ref,
                json.dumps(details or {}, sort_keys=True, separators=(',', ':')),
                method,
                status_code,
                now,
                previous_hash,
                event_hash,
            ),
        )
        if commit:
            self._connection.commit()

    def create_template(self, request: ScenarioTemplateCreate) -> ScenarioTemplate:
        template_id = request.template_id or uuid4()
        now = utc_now()
        payload = request.model_dump(exclude={'template_id'})
        self._connection.execute(
            'INSERT INTO scenario_templates VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                str(template_id),
                1,
                TemplateStatus.DRAFT.value,
                json.dumps(payload),
                now.isoformat(),
                now.isoformat(),
                None,
            ),
        )
        self._connection.commit()
        return self._template_from_row(
            self._connection.execute(
                'SELECT * FROM scenario_templates WHERE template_id = ? AND version = 1',
                (str(template_id),),
            ).fetchone()
        )

    def list_templates(
        self, status: TemplateStatus | None = None, search: str | None = None
    ) -> list[ScenarioTemplate]:
        clauses: list[str] = []
        values: list[str] = []
        if status:
            clauses.append('status = ?')
            values.append(status.value)
        if search:
            clauses.append("json_extract(payload, '$.name') LIKE ?")
            values.append(f'%{search}%')
        where = f' WHERE {" AND ".join(clauses)}' if clauses else ''
        rows = self._connection.execute(
            f'SELECT * FROM scenario_templates{where} ORDER BY updated_at DESC', values
        ).fetchall()
        return [self._template_from_row(row) for row in rows]

    def get_template(
        self, template_id: UUID, version: int | None = None
    ) -> ScenarioTemplate | None:
        if version is None:
            row = self._connection.execute(
                'SELECT * FROM scenario_templates WHERE template_id = ? '
                'ORDER BY version DESC LIMIT 1',
                (str(template_id),),
            ).fetchone()
        else:
            row = self._connection.execute(
                'SELECT * FROM scenario_templates WHERE template_id = ? AND version = ?',
                (str(template_id), version),
            ).fetchone()
        return self._template_from_row(row) if row else None

    def create_template_version(
        self,
        template_id: UUID,
        request: ScenarioTemplateCreate,
        *,
        expected_version: int | None = None,
    ) -> ScenarioTemplate:
        if request.template_id is not None and request.template_id != template_id:
            raise ValueError('template_id cannot be changed when creating a template version')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = self.get_template(template_id)
                if current is None:
                    raise KeyError('scenario template not found')
                if expected_version is not None and current.version != expected_version:
                    raise TemplateVersionConflictError(
                        f'scenario template changed from version {expected_version} '
                        f'to version {current.version}'
                    )
                version = current.version + 1
                now = utc_now()
                payload = request.model_dump(exclude={'template_id'})
                self._connection.execute(
                    'INSERT INTO scenario_templates VALUES (?, ?, ?, ?, ?, ?, ?)',
                    (
                        str(template_id),
                        version,
                        TemplateStatus.DRAFT.value,
                        json.dumps(payload),
                        now.isoformat(),
                        now.isoformat(),
                        None,
                    ),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
            return self.get_template(template_id, version)  # type: ignore[return-value]

    def set_template_status(
        self, template_id: UUID, version: int, status: TemplateStatus
    ) -> ScenarioTemplate:
        template = self.get_template(template_id, version)
        if template is None:
            raise KeyError('scenario template version not found')
        now = utc_now()
        published_at = (
            now.isoformat() if status is TemplateStatus.PUBLISHED else template.published_at
        )
        self._connection.execute(
            'UPDATE scenario_templates SET status = ?, updated_at = ?, published_at = ? '
            'WHERE template_id = ? AND version = ?',
            (status.value, now.isoformat(), published_at, str(template_id), version),
        )
        self._connection.commit()
        return self.get_template(template_id, version)  # type: ignore[return-value]

    def create_snapshot(self, request: ScenarioInstanceCreate) -> ScenarioSnapshot:
        template = self.get_template(request.template_id, request.template_version)
        if template is None or template.status is not TemplateStatus.PUBLISHED:
            raise ValueError('scenario instances require a published template version')
        scenario_id = request.scenario_id or uuid4()
        existing = self._connection.execute(
            'SELECT MAX(snapshot_version) AS version FROM scenario_snapshots WHERE scenario_id = ?',
            (str(scenario_id),),
        ).fetchone()
        snapshot_version = int(existing['version'] or 0) + 1
        data = template.model_dump(mode='json')
        allowed_overrides = {
            'description',
            'initial_situation',
            'forces',
            'objectives',
            'constraints',
            'parameters',
        }
        if set(request.overrides) - allowed_overrides:
            raise ValueError('scenario override contains a non-editable field')
        data.update(request.overrides)
        validate_scenario_payload(
            initial_situation=data.get('initial_situation', {}),
            forces=data.get('forces', []),
            objectives=data.get('objectives', []),
            constraints=data.get('constraints', []),
            parameters=data.get('parameters', {}),
        )
        now = utc_now()
        self._connection.execute(
            'INSERT INTO scenario_snapshots '
            '(scenario_id, snapshot_version, template_id, template_version, graph_scope, payload, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                str(scenario_id),
                snapshot_version,
                str(request.template_id),
                request.template_version,
                request.graph_scope,
                json.dumps(data),
                now.isoformat(),
            ),
        )
        self._connection.commit()
        return ScenarioSnapshot(
            scenario_id=scenario_id,
            template_id=request.template_id,
            template_version=request.template_version,
            snapshot_version=snapshot_version,
            graph_scope=request.graph_scope,
            data=data,
            simulated=data.get('simulated') is True,
            created_at=now,
        )

    def get_snapshot(self, scenario_id: UUID, version: int) -> ScenarioSnapshot | None:
        row = self._connection.execute(
            'SELECT * FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
            (str(scenario_id), version),
        ).fetchone()
        if not row:
            return None
        data = json.loads(row['payload'])
        return ScenarioSnapshot(
            scenario_id=UUID(row['scenario_id']),
            template_id=UUID(row['template_id']),
            template_version=row['template_version'],
            snapshot_version=row['snapshot_version'],
            graph_scope=row['graph_scope'],
            data=data,
            simulated=data.get('simulated') is True,
            created_at=datetime.fromisoformat(row['created_at']),
        )

    def create_task(self, request: TaskCreate) -> DatasetTask:
        snapshot = self.get_snapshot(request.scenario_id, request.scenario_snapshot_version)
        if snapshot is None:
            raise ValueError('scenario snapshot not found')
        if snapshot.graph_scope is None:
            raise ValueError('scenario snapshot has no graph scope; create a new scoped instance')
        if snapshot.graph_scope != request.graph_scope:
            raise ValueError('task graph scope does not match scenario snapshot graph scope')
        if request.idempotency_key:
            existing = self._connection.execute(
                'SELECT task_id FROM dataset_tasks WHERE idempotency_key = ?',
                (request.idempotency_key,),
            ).fetchone()
            if existing:
                task = self.get_task(UUID(existing['task_id']))
                if task is None:
                    raise RuntimeError('idempotency record references a missing task')
                if (
                    task.task_type != request.task_type
                    or task.scenario_id != request.scenario_id
                    or task.scenario_snapshot_version != request.scenario_snapshot_version
                    or task.graph_scope != request.graph_scope
                ):
                    raise IdempotencyConflictError(
                        'idempotency key has already been used with different task input'
                    )
                return task
        task_id = uuid4()
        now = utc_now()
        self._connection.execute(
            'INSERT INTO dataset_tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(task_id),
                request.task_type,
                str(request.scenario_id),
                request.scenario_snapshot_version,
                request.graph_scope,
                TaskStatus.QUEUED.value,
                0,
                None,
                request.idempotency_key,
                now.isoformat(),
                now.isoformat(),
            ),
        )
        self._connection.commit()
        return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: UUID) -> DatasetTask | None:
        row = self._connection.execute(
            'SELECT * FROM dataset_tasks WHERE task_id = ?', (str(task_id),)
        ).fetchone()
        return self._task_from_row(row) if row else None

    def list_tasks(self, graph_scopes: list[str] | set[str] | None = None) -> list[DatasetTask]:
        if graph_scopes is None:
            rows = self._connection.execute(
                'SELECT * FROM dataset_tasks ORDER BY created_at DESC'
            ).fetchall()
        else:
            scopes = sorted(set(graph_scopes))
            if not scopes:
                return []
            placeholders = ', '.join('?' for _ in scopes)
            rows = self._connection.execute(
                f'SELECT * FROM dataset_tasks WHERE graph_scope IN ({placeholders}) '
                'ORDER BY created_at DESC',
                scopes,
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def update_task(
        self, task_id: UUID, status: TaskStatus, progress: int, error: str | None = None
    ) -> DatasetTask:
        if not 0 <= progress <= 100:
            raise ValueError('progress must be between 0 and 100')
        current = self.get_task(task_id)
        if current is None:
            raise KeyError('dataset task not found')
        if current.status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED}:
            raise ValueError('terminal task state cannot be changed')
        if status is TaskStatus.COMPLETED and progress != 100:
            raise ValueError('completed task progress must be 100')
        now = utc_now()
        self._connection.execute(
            'UPDATE dataset_tasks SET status = ?, progress = ?, error = ?, updated_at = ? WHERE task_id = ?',
            (status.value, progress, error, now.isoformat(), str(task_id)),
        )
        self._connection.commit()
        return self.get_task(task_id)  # type: ignore[return-value]

    @staticmethod
    def _template_from_row(row: sqlite3.Row) -> ScenarioTemplate:
        payload = json.loads(row['payload'])
        return ScenarioTemplate(
            **payload,
            template_id=UUID(row['template_id']),
            version=row['version'],
            status=row['status'],
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
            published_at=datetime.fromisoformat(row['published_at'])
            if row['published_at']
            else None,
        )

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> DatasetTask:
        return DatasetTask(
            task_id=UUID(row['task_id']),
            task_type=row['task_type'],
            scenario_id=UUID(row['scenario_id']),
            scenario_snapshot_version=row['scenario_snapshot_version'],
            graph_scope=row['graph_scope'],
            status=row['status'],
            progress=row['progress'],
            error=row['error'],
            idempotency_key=row['idempotency_key'],
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
        )
