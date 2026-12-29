from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from graph_service.business.jobs import (
    GENERATION_JOB_TYPE,
    GENERATION_TASK_JOB_FILTER,
    generation_resource_key,
)
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstance,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    ScenarioTemplateFieldChange,
    ScenarioTemplateFields,
    ScenarioTemplateInput,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
    utc_now,
)

SCENARIO_OVERRIDABLE_FIELDS = {
    'description',
    'initial_situation',
    'forces',
    'objectives',
    'constraints',
    'parameters',
}
SCENARIO_INSTANTIATION_COLUMNS = (
    'input_parameters',
    'overrides',
    'instantiation_diff',
)
GENERATION_OWNED_TASK_STATUSES = frozenset(
    {
        TaskStatus.QUEUED,
        TaskStatus.QUESTION_GENERATION,
        TaskStatus.THINK_GENERATION,
        TaskStatus.ANSWER_GENERATION,
    }
)
SCENARIO_REVIEW_SEPARATION_SETTING = 'scenario_review_separation'
SYSTEM_SETTING_KEYS = frozenset({SCENARIO_REVIEW_SEPARATION_SETTING})
SYSTEM_SETTING_ENABLED = 'true'
SYSTEM_SETTING_DISABLED = 'false'


def _has_persisted_instantiation(row: sqlite3.Row) -> bool:
    return all(row[column] is not None for column in SCENARIO_INSTANTIATION_COLUMNS)


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused for different task input."""


class TemplateConflictError(ValueError):
    """Raised when a scenario template identifier already exists."""


class TemplateVersionConflictError(ValueError):
    """Raised when a scenario template changed since an edit was opened."""


class TemplateTransitionError(ValueError):
    """Raised when a scenario template lifecycle transition is not allowed."""


class TemplateReviewSeparationError(TemplateTransitionError):
    """Raised when review separation blocks a scenario template review decision."""


class TemplateSubmitterUnknownError(TemplateTransitionError):
    """Raised when a review needs a recorded submitter but the submission has none."""


class BusinessRepository:
    """SQLite-backed metadata repository for the first business application slice."""

    def __init__(
        self,
        database_path: str = 'business.db',
        *,
        scenario_review_separation: bool = False,
        read_only: bool = False,
    ) -> None:
        self.database_path = database_path
        self.scenario_review_separation = scenario_review_separation
        self.read_only = read_only
        self._lock = threading.RLock()
        if read_only:
            if database_path == ':memory:':
                raise ValueError('read_only requires a file database')
            resolved = Path(database_path).expanduser().resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f'business database not found: {database_path}')
            # No parent creation and no migrations: a read-only command must
            # never create or upgrade the database it inspects.
            self._connection = sqlite3.connect(
                f'{resolved.as_uri()}?mode=ro', uri=True, check_same_thread=False
            )
            self._connection.row_factory = sqlite3.Row
            return
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute('PRAGMA foreign_keys = ON')
        self.initialize()

    def initialize(self) -> None:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                for statement in (
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS scenario_templates (
                        template_id TEXT NOT NULL,
                        version INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        published_at TEXT,
                        PRIMARY KEY (template_id, version)
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS scenario_snapshots (
                        scenario_id TEXT NOT NULL,
                        snapshot_version INTEGER NOT NULL,
                        template_id TEXT NOT NULL,
                        template_version INTEGER NOT NULL,
                        graph_scope TEXT,
                        payload TEXT NOT NULL,
                        input_parameters TEXT,
                        overrides TEXT,
                        instantiation_diff TEXT,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (scenario_id, snapshot_version),
                        FOREIGN KEY (template_id, template_version)
                            REFERENCES scenario_templates (template_id, version)
                    )
                    """,
                    """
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
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS dataset_samples (
                        sample_id TEXT PRIMARY KEY,
                        task_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_samples_task_status
                        ON dataset_samples(task_id, status)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_samples_created
                        ON dataset_samples(created_at, sample_id)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS dataset_sample_returns (
                        return_id TEXT PRIMARY KEY,
                        request_key TEXT UNIQUE,
                        request_sha256 TEXT NOT NULL,
                        parent_sample_id TEXT NOT NULL UNIQUE,
                        root_sample_id TEXT NOT NULL,
                        original_task_id TEXT NOT NULL,
                        previous_return_id TEXT,
                        generation_job_id TEXT NOT NULL,
                        generation_request_hash TEXT NOT NULL,
                        generation_result_sha256 TEXT NOT NULL,
                        pre_revision TEXT NOT NULL,
                        post_revision TEXT NOT NULL,
                        input_manifest_json TEXT NOT NULL,
                        input_manifest_sha256 TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (previous_return_id)
                            REFERENCES dataset_sample_returns (return_id)
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_sample_returns_root
                        ON dataset_sample_returns(root_sample_id, created_at)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_sample_returns_task
                        ON dataset_sample_returns(original_task_id, created_at)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_sample_returns_actor
                        ON dataset_sample_returns(actor, created_at)
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_dataset_sample_returns_update
                    BEFORE UPDATE ON dataset_sample_returns BEGIN
                        SELECT RAISE(ABORT, 'dataset sample returns are append-only');
                    END
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_dataset_sample_returns_delete
                    BEFORE DELETE ON dataset_sample_returns BEGIN
                        SELECT RAISE(ABORT, 'dataset sample returns are append-only');
                    END
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS dataset_sample_return_children (
                        child_sample_id TEXT PRIMARY KEY,
                        return_id TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (return_id)
                            REFERENCES dataset_sample_returns (return_id)
                    )
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_dataset_sample_return_children_update
                    BEFORE UPDATE ON dataset_sample_return_children BEGIN
                        SELECT RAISE(ABORT, 'dataset sample return children are append-only');
                    END
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_dataset_sample_return_children_delete
                    BEFORE DELETE ON dataset_sample_return_children BEGIN
                        SELECT RAISE(ABORT, 'dataset sample return children are append-only');
                    END
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS dataset_exports (
                        export_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        content BLOB NOT NULL,
                        archived_at TEXT
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS graph_relation_reviews (
                        graph_scope TEXT NOT NULL,
                        edge_uuid TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (status IN (
                            'supported', 'partially_supported', 'unsupported'
                        )),
                        reviewer TEXT NOT NULL,
                        note TEXT NOT NULL,
                        evidence_sha256 TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (graph_scope, edge_uuid)
                    )
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS graph_relation_endpoint_corrections (
                        graph_scope TEXT NOT NULL,
                        edge_uuid TEXT NOT NULL,
                        revision INTEGER NOT NULL CHECK (revision >= 1),
                        action TEXT NOT NULL CHECK (action IN ('merge', 'split', 'restore')),
                        endpoint TEXT NOT NULL CHECK (endpoint IN ('source', 'target')),
                        original_source_node_uuid TEXT NOT NULL,
                        original_target_node_uuid TEXT NOT NULL,
                        source_node_uuid TEXT NOT NULL,
                        target_node_uuid TEXT NOT NULL,
                        raw_evidence_sha256 TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (graph_scope, edge_uuid, revision)
                    )
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_graph_relation_endpoint_corrections_update
                    BEFORE UPDATE ON graph_relation_endpoint_corrections BEGIN
                        SELECT RAISE(ABORT, 'graph relation endpoint corrections are append-only');
                    END
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_graph_relation_endpoint_corrections_delete
                    BEFORE DELETE ON graph_relation_endpoint_corrections BEGIN
                        SELECT RAISE(ABORT, 'graph relation endpoint corrections are append-only');
                    END
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS graph_relation_endpoint_provenance (
                        graph_scope TEXT NOT NULL,
                        edge_uuid TEXT NOT NULL,
                        revision INTEGER NOT NULL CHECK (revision >= 1),
                        side TEXT NOT NULL CHECK (side IN ('source', 'target')),
                        document_ids_json TEXT NOT NULL,
                        alias_uuid TEXT,
                        PRIMARY KEY (graph_scope, edge_uuid, revision, side)
                    )
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_graph_relation_endpoint_provenance_update
                    BEFORE UPDATE ON graph_relation_endpoint_provenance BEGIN
                        SELECT RAISE(ABORT, 'graph relation endpoint provenance is append-only');
                    END
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_graph_relation_endpoint_provenance_delete
                    BEFORE DELETE ON graph_relation_endpoint_provenance BEGIN
                        SELECT RAISE(ABORT, 'graph relation endpoint provenance is append-only');
                    END
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_exports_created_at
                        ON dataset_exports(created_at DESC)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS business_model_call_admissions (
                        admission_id TEXT PRIMARY KEY,
                        idempotency_key TEXT UNIQUE,
                        actor_subject TEXT NOT NULL,
                        operation TEXT NOT NULL,
                        request_hash TEXT NOT NULL,
                        resource_ref TEXT NOT NULL,
                        status TEXT NOT NULL,
                        outcome TEXT,
                        lease_token TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS business_model_call_admissions_running
                        ON business_model_call_admissions(status, expires_at)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS business_model_call_admissions_actor
                        ON business_model_call_admissions(actor_subject, status)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS business_model_call_admissions_updated
                        ON business_model_call_admissions(updated_at)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS business_model_call_attempts (
                        attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        admission_id TEXT NOT NULL,
                        actor_subject TEXT NOT NULL,
                        started_at TEXT NOT NULL
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS business_model_call_attempts_actor_window
                        ON business_model_call_attempts(actor_subject, started_at)
                    """,
                    """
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
                    )
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS audit_events_no_update
                    BEFORE UPDATE ON audit_events BEGIN
                        SELECT RAISE(ABORT, 'audit events are append-only');
                    END
                    """,
                    """
                    CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
                    BEFORE DELETE ON audit_events BEGIN
                        SELECT RAISE(ABORT, 'audit events are append-only');
                    END
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS audit_events_created_at
                        ON audit_events(created_at, event_id)
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS audit_events_action_object
                        ON audit_events(action, object_ref, event_id DESC)
                    """,
                    # Runtime policy values changed from the system settings
                    # page. The deployment environment only supplies the
                    # fallback used while a key has no stored value.
                    """
                    CREATE TABLE IF NOT EXISTS system_settings (
                        setting_key TEXT PRIMARY KEY,
                        setting_value TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        updated_by TEXT
                    )
                    """,
                    # Operator maintenance in retention.py. Archive metadata and
                    # export replay tombstones survive after archived export
                    # manifests leave dataset_exports; the archive files keep
                    # the full manifests for restore.
                    """
                    CREATE TABLE IF NOT EXISTS business_retention_archives (
                        archive_id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        cutoff TEXT NOT NULL,
                        path TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        row_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        restored_at TEXT
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS business_retention_archives_kind
                        ON business_retention_archives(kind, created_at)
                    """,
                    """
                    CREATE TABLE IF NOT EXISTS dataset_export_manifest_tombstones (
                        export_id TEXT PRIMARY KEY,
                        request_sha256 TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        archived_at TEXT NOT NULL,
                        revoked_at TEXT,
                        revoked_by TEXT,
                        revocation_reason TEXT,
                        archive_id TEXT NOT NULL
                            REFERENCES business_retention_archives(archive_id)
                    )
                    """,
                    """
                    CREATE INDEX IF NOT EXISTS dataset_export_manifest_tombstones_request
                        ON dataset_export_manifest_tombstones(request_sha256, revoked_at)
                    """,
                ):
                    self._connection.execute(statement)
                export_columns = {
                    row['name']
                    for row in self._connection.execute('PRAGMA table_info(dataset_exports)')
                }
                if 'archived_at' not in export_columns:
                    self._connection.execute(
                        'ALTER TABLE dataset_exports ADD COLUMN archived_at TEXT'
                    )
                # After the column migration so a legacy database without
                # archived_at can start; retention only scans archived rows.
                self._connection.execute(
                    'CREATE INDEX IF NOT EXISTS dataset_exports_archived_at '
                    'ON dataset_exports(archived_at, export_id) '
                    'WHERE archived_at IS NOT NULL'
                )
                audit_columns = {
                    row['name']
                    for row in self._connection.execute('PRAGMA table_info(audit_events)')
                }
                if 'details_json' not in audit_columns:
                    self._connection.execute(
                        "ALTER TABLE audit_events ADD COLUMN details_json TEXT NOT NULL DEFAULT '{}'"
                    )
                template_columns = {
                    row['name']
                    for row in self._connection.execute('PRAGMA table_info(scenario_templates)')
                }
                for column in (
                    'submitted_at',
                    'submitted_by_user_id',
                    'reviewed_at',
                    'reviewed_by',
                    'review_note',
                ):
                    if column not in template_columns:
                        self._connection.execute(
                            f'ALTER TABLE scenario_templates ADD COLUMN {column} TEXT'
                        )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (1, ?)',
                    (utc_now().isoformat(),),
                )
                snapshot_columns = {
                    row['name']
                    for row in self._connection.execute('PRAGMA table_info(scenario_snapshots)')
                }
                if 'graph_scope' not in snapshot_columns:
                    self._connection.execute(
                        'ALTER TABLE scenario_snapshots ADD COLUMN graph_scope TEXT'
                    )
                for column in ('input_parameters', 'overrides', 'instantiation_diff'):
                    if column not in snapshot_columns:
                        self._connection.execute(
                            f'ALTER TABLE scenario_snapshots ADD COLUMN {column} TEXT'
                        )
                self._connection.execute(
                    'DROP TRIGGER IF EXISTS immutable_scenario_snapshots_update'
                )
                self._connection.execute(
                    'DROP TRIGGER IF EXISTS immutable_scenario_snapshots_delete'
                )
                self._connection.execute(
                    """UPDATE scenario_snapshots
                       SET graph_scope = (
                           SELECT MIN(task.graph_scope)
                           FROM dataset_tasks AS task
                           WHERE task.scenario_id = scenario_snapshots.scenario_id
                             AND task.scenario_snapshot_version =
                                 scenario_snapshots.snapshot_version
                           GROUP BY task.scenario_id, task.scenario_snapshot_version
                           HAVING COUNT(DISTINCT task.graph_scope) = 1
                       )
                       WHERE graph_scope IS NULL
                         AND EXISTS (
                           SELECT 1
                           FROM dataset_tasks AS task
                           WHERE task.scenario_id = scenario_snapshots.scenario_id
                             AND task.scenario_snapshot_version =
                                 scenario_snapshots.snapshot_version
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
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (4, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (5, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_scenario_snapshots_update
                    BEFORE UPDATE ON scenario_snapshots
                    BEGIN
                        SELECT RAISE(ABORT, 'scenario snapshots are immutable');
                    END
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_scenario_snapshots_delete
                    BEFORE DELETE ON scenario_snapshots
                    BEGIN
                        SELECT RAISE(ABORT, 'scenario snapshots are immutable');
                    END
                    """
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (6, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (7, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS decision_chains (
                        chain_id TEXT NOT NULL,
                        version INTEGER NOT NULL CHECK (version >= 1),
                        graph_scope TEXT NOT NULL,
                        status TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (chain_id, version)
                    )
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_decision_chains_update
                    BEFORE UPDATE ON decision_chains BEGIN
                        SELECT RAISE(ABORT, 'decision chain versions are immutable');
                    END
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_decision_chains_delete
                    BEFORE DELETE ON decision_chains BEGIN
                        SELECT RAISE(ABORT, 'decision chain versions are immutable');
                    END
                    """
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (8, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS combination_plans (
                        plan_id TEXT NOT NULL PRIMARY KEY,
                        graph_scope TEXT NOT NULL,
                        request_hash TEXT,
                        created_by TEXT,
                        requester_key TEXT,
                        idempotency_key TEXT,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                plan_columns = {
                    row['name']
                    for row in self._connection.execute('PRAGMA table_info(combination_plans)')
                }
                for column in (
                    'request_hash',
                    'created_by',
                    'requester_key',
                    'idempotency_key',
                ):
                    if column not in plan_columns:
                        self._connection.execute(
                            f'ALTER TABLE combination_plans ADD COLUMN {column} TEXT'
                        )
                self._connection.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS combination_plans_idempotency_key
                    ON combination_plans(idempotency_key)
                    WHERE idempotency_key IS NOT NULL
                    """
                )
                self._connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS combination_plans_request_lookup
                    ON combination_plans(graph_scope, request_hash, created_at DESC, plan_id DESC)
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_combination_plans_update
                    BEFORE UPDATE ON combination_plans BEGIN
                        SELECT RAISE(ABORT, 'combination plans are immutable');
                    END
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_combination_plans_delete
                    BEFORE DELETE ON combination_plans BEGIN
                        SELECT RAISE(ABORT, 'combination plans are immutable');
                    END
                    """
                )
                self._connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scenario_chain_pairs (
                        pair_id TEXT NOT NULL,
                        plan_id TEXT NOT NULL,
                        graph_scope TEXT NOT NULL,
                        chain_id TEXT NOT NULL,
                        chain_version INTEGER NOT NULL,
                        scenario_id TEXT NOT NULL,
                        scenario_snapshot_version INTEGER NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (plan_id, pair_id),
                        FOREIGN KEY (plan_id) REFERENCES combination_plans (plan_id)
                    )
                    """
                )
                pair_columns = [
                    row['name']
                    for row in sorted(
                        (
                            row
                            for row in self._connection.execute(
                                'PRAGMA table_info(scenario_chain_pairs)'
                            )
                            if row['pk']
                        ),
                        key=lambda row: row['pk'],
                    )
                ]
                if pair_columns != ['plan_id', 'pair_id']:
                    # The stale TODO 5.10 generation table referenced the old
                    # single-column pair key. Preserve its rows in an
                    # unconstrained staging table before rebuilding the parent
                    # pair table so the drop does not fail on foreign keys.
                    legacy_generation = self._connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'chain_scenario_question_generations'"
                    ).fetchone()
                    if legacy_generation is not None:
                        self._connection.execute(
                            'DROP TABLE IF EXISTS legacy_chain_scenario_question_generations'
                        )
                        self._connection.execute(
                            'CREATE TABLE legacy_chain_scenario_question_generations AS '
                            'SELECT * FROM chain_scenario_question_generations'
                        )
                        self._connection.execute('DROP TABLE chain_scenario_question_generations')
                    # Version 9 used pair_id alone as the primary key, so a
                    # stable combination ID could only belong to one plan.
                    # Rebuild the append-only ledger around (plan_id, pair_id)
                    # so each immutable plan keeps its own pair outcome.
                    self._connection.execute(
                        'DROP TRIGGER IF EXISTS immutable_scenario_chain_pairs_update'
                    )
                    self._connection.execute(
                        'DROP TRIGGER IF EXISTS immutable_scenario_chain_pairs_delete'
                    )
                    self._connection.execute(
                        """
                        CREATE TABLE scenario_chain_pairs_migrated (
                            pair_id TEXT NOT NULL,
                            plan_id TEXT NOT NULL,
                            graph_scope TEXT NOT NULL,
                            chain_id TEXT NOT NULL,
                            chain_version INTEGER NOT NULL,
                            scenario_id TEXT NOT NULL,
                            scenario_snapshot_version INTEGER NOT NULL,
                            payload TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            PRIMARY KEY (plan_id, pair_id),
                            FOREIGN KEY (plan_id) REFERENCES combination_plans (plan_id)
                        )
                        """
                    )
                    self._connection.execute(
                        """
                        INSERT INTO scenario_chain_pairs_migrated
                            (pair_id, plan_id, graph_scope, chain_id, chain_version,
                             scenario_id, scenario_snapshot_version, payload, created_at)
                        SELECT pair_id, plan_id, graph_scope, chain_id, chain_version,
                               scenario_id, scenario_snapshot_version, payload, created_at
                        FROM scenario_chain_pairs
                        """
                    )
                    self._connection.execute('DROP TABLE scenario_chain_pairs')
                    self._connection.execute(
                        'ALTER TABLE scenario_chain_pairs_migrated RENAME TO scenario_chain_pairs'
                    )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_scenario_chain_pairs_update
                    BEFORE UPDATE ON scenario_chain_pairs BEGIN
                        SELECT RAISE(ABORT, 'scenario chain pairs are immutable');
                    END
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_scenario_chain_pairs_delete
                    BEFORE DELETE ON scenario_chain_pairs BEGIN
                        SELECT RAISE(ABORT, 'scenario chain pairs are immutable');
                    END
                    """
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (9, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (10, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (11, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chain_scenario_question_generations (
                        generation_id TEXT NOT NULL PRIMARY KEY,
                        plan_id TEXT NOT NULL,
                        pair_id TEXT NOT NULL,
                        graph_scope TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        status TEXT NOT NULL,
                        review_status TEXT NOT NULL DEFAULT 'needs_review',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (plan_id, pair_id),
                        FOREIGN KEY (plan_id, pair_id)
                            REFERENCES scenario_chain_pairs (plan_id, pair_id)
                    )
                    """
                )
                generation_columns = {
                    row['name']
                    for row in self._connection.execute(
                        'PRAGMA table_info(chain_scenario_question_generations)'
                    )
                }
                generation_pair_fks = sorted(
                    (
                        row
                        for row in self._connection.execute(
                            'PRAGMA foreign_key_list(chain_scenario_question_generations)'
                        )
                        if row['table'] == 'scenario_chain_pairs'
                    ),
                    key=lambda row: row['seq'],
                )
                generation_unique_indexes = []
                for index_row in self._connection.execute(
                    'PRAGMA index_list(chain_scenario_question_generations)'
                ).fetchall():
                    if not index_row['unique']:
                        continue
                    index_name = index_row['name']
                    generation_unique_indexes.append(
                        [
                            column['name']
                            for column in sorted(
                                self._connection.execute(
                                    f'PRAGMA index_info({index_name!r})'
                                ).fetchall(),
                                key=lambda column: column['seqno'],
                            )
                        ]
                    )
                if (
                    'review_status' not in generation_columns
                    or [row['from'] for row in generation_pair_fks] != ['plan_id', 'pair_id']
                    or [row['to'] for row in generation_pair_fks] != ['plan_id', 'pair_id']
                    or ['plan_id', 'pair_id'] not in generation_unique_indexes
                ):
                    # The first TODO 5.10 slice used a pair_id-only foreign key
                    # against the old v9 single-column pair key. Rebuild around
                    # the TODO 5.9 composite (plan_id, pair_id) identity and
                    # plan-scoped uniqueness, dropping orphaned or duplicate
                    # rows that no longer satisfy the ledger.
                    self._connection.execute(
                        'DROP TABLE IF EXISTS chain_scenario_question_generations_migrated'
                    )
                    self._connection.execute(
                        """
                        CREATE TABLE chain_scenario_question_generations_migrated (
                            generation_id TEXT NOT NULL PRIMARY KEY,
                            plan_id TEXT NOT NULL,
                            pair_id TEXT NOT NULL,
                            graph_scope TEXT NOT NULL,
                            payload TEXT NOT NULL,
                            status TEXT NOT NULL,
                            review_status TEXT NOT NULL DEFAULT 'needs_review',
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            UNIQUE (plan_id, pair_id),
                            FOREIGN KEY (plan_id, pair_id)
                                REFERENCES scenario_chain_pairs (plan_id, pair_id)
                        )
                        """
                    )
                    review_expression = (
                        'g.review_status'
                        if 'review_status' in generation_columns
                        else "'needs_review'"
                    )
                    self._connection.execute(
                        f"""
                        INSERT OR IGNORE INTO chain_scenario_question_generations_migrated
                            (generation_id, plan_id, pair_id, graph_scope, payload, status,
                             review_status, created_at, updated_at)
                        SELECT g.generation_id, g.plan_id, g.pair_id, g.graph_scope,
                               g.payload, g.status, {review_expression},
                               g.created_at, g.updated_at
                        FROM chain_scenario_question_generations AS g
                        WHERE EXISTS (
                            SELECT 1 FROM scenario_chain_pairs AS pair
                            WHERE pair.plan_id = g.plan_id
                              AND pair.pair_id = g.pair_id
                        )
                        AND NOT EXISTS (
                            SELECT 1 FROM chain_scenario_question_generations AS newer
                            WHERE newer.plan_id = g.plan_id
                              AND newer.pair_id = g.pair_id
                              AND (
                                  newer.updated_at > g.updated_at
                                  OR (
                                      newer.updated_at = g.updated_at
                                      AND newer.generation_id > g.generation_id
                                  )
                              )
                        )
                        """
                    )
                    self._connection.execute('DROP TABLE chain_scenario_question_generations')
                    self._connection.execute(
                        'ALTER TABLE chain_scenario_question_generations_migrated '
                        'RENAME TO chain_scenario_question_generations'
                    )
                legacy_generation = self._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'legacy_chain_scenario_question_generations'"
                ).fetchone()
                if legacy_generation is not None:
                    legacy_columns = {
                        row['name']
                        for row in self._connection.execute(
                            'PRAGMA table_info(legacy_chain_scenario_question_generations)'
                        )
                    }
                    legacy_review_expression = (
                        'g.review_status' if 'review_status' in legacy_columns else "'needs_review'"
                    )
                    self._connection.execute(
                        f"""
                        INSERT OR IGNORE INTO chain_scenario_question_generations
                            (generation_id, plan_id, pair_id, graph_scope, payload, status,
                             review_status, created_at, updated_at)
                        SELECT g.generation_id, g.plan_id, g.pair_id, g.graph_scope,
                               g.payload, g.status, {legacy_review_expression},
                               g.created_at, g.updated_at
                        FROM legacy_chain_scenario_question_generations AS g
                        WHERE EXISTS (
                            SELECT 1 FROM scenario_chain_pairs AS pair
                            WHERE pair.plan_id = g.plan_id
                              AND pair.pair_id = g.pair_id
                        )
                        AND NOT EXISTS (
                            SELECT 1 FROM chain_scenario_question_generations AS newer
                            WHERE newer.plan_id = g.plan_id
                              AND newer.pair_id = g.pair_id
                        )
                        """
                    )
                    self._connection.execute(
                        'DROP TABLE legacy_chain_scenario_question_generations'
                    )
                self._connection.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS chain_scenario_question_generations_plan_pair
                    ON chain_scenario_question_generations(plan_id, pair_id)
                    """
                )
                self._connection.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS immutable_question_generation_identity_update
                    BEFORE UPDATE OF generation_id, plan_id, pair_id, graph_scope, created_at
                    ON chain_scenario_question_generations
                    WHEN NEW.generation_id != OLD.generation_id
                      OR NEW.plan_id != OLD.plan_id
                      OR NEW.pair_id != OLD.pair_id
                      OR NEW.graph_scope != OLD.graph_scope
                      OR NEW.created_at != OLD.created_at
                    BEGIN
                        SELECT RAISE(ABORT, 'question generation identity is immutable');
                    END
                    """
                )
                # Global migration versions are allocated across open PRs:
                # 9-11 combination planning, 12-13 actor-scoped idempotency,
                # and 14 chain-derived rubric. Question generation owns 15
                # and must leave 12-14 unapplied until those migrations land.
                self._connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (15, ?)',
                    (utc_now().isoformat(),),
                )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    def close(self) -> None:
        self._connection.close()

    def check_readiness(self) -> bool:
        try:
            with self._lock:
                self._connection.execute('SELECT 1 FROM schema_migrations LIMIT 1').fetchone()
            return True
        except sqlite3.Error:
            return False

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
        with self._lock:
            owns_transaction = False
            if commit and not self._connection.in_transaction:
                self._connection.execute('BEGIN IMMEDIATE')
                owns_transaction = True
            try:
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
                if owns_transaction:
                    self._connection.commit()
            except BaseException:
                if owns_transaction and self._connection.in_transaction:
                    self._connection.rollback()
                raise

    def get_system_settings(self) -> dict[str, dict[str, str | None]]:
        """Return stored runtime settings keyed by name.

        A read-only repository opens an existing database without running
        migrations, so an older file may not have the settings table yet; that
        is treated as "no stored settings" instead of a hard failure.
        """

        with self._lock:
            exists = self._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'system_settings'"
            ).fetchone()
            if not exists:
                return {}
            rows = self._connection.execute(
                'SELECT setting_key, setting_value, updated_at, updated_by '
                'FROM system_settings ORDER BY setting_key'
            ).fetchall()
        return {
            row['setting_key']: {
                'value': row['setting_value'],
                'updated_at': row['updated_at'],
                'updated_by': row['updated_by'],
            }
            for row in rows
        }

    def scenario_review_separation_enabled(self) -> bool:
        """Resolve the four-eyes policy: stored setting, then deployment default."""

        stored = self.get_system_settings().get(SCENARIO_REVIEW_SEPARATION_SETTING)
        if stored is None:
            return self.scenario_review_separation
        return stored['value'] == SYSTEM_SETTING_ENABLED

    def update_system_settings(
        self,
        values: dict[str, bool],
        *,
        actor: str,
    ) -> dict[str, dict[str, str | None]]:
        """Persist runtime settings and audit the change in one transaction."""

        unknown = set(values) - SYSTEM_SETTING_KEYS
        if unknown:
            raise ValueError(f'unknown system setting: {sorted(unknown)[0]}')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                before = self.get_system_settings()
                now = utc_now().isoformat()
                changed: dict[str, dict[str, str | None]] = {}
                for key, enabled in values.items():
                    previous = before.get(key, {}).get('value')
                    value = SYSTEM_SETTING_ENABLED if enabled else SYSTEM_SETTING_DISABLED
                    self._connection.execute(
                        'INSERT INTO system_settings '
                        '(setting_key, setting_value, updated_at, updated_by) '
                        'VALUES (?, ?, ?, ?) '
                        'ON CONFLICT(setting_key) DO UPDATE SET '
                        'setting_value = excluded.setting_value, '
                        'updated_at = excluded.updated_at, '
                        'updated_by = excluded.updated_by',
                        (key, value, now, actor),
                    )
                    if previous != value:
                        changed[key] = {'from': previous, 'to': value}
                if changed:
                    self.record_audit(
                        actor=actor,
                        action='business_system_settings_updated',
                        object_ref='/api/v1/system-settings',
                        method='PATCH',
                        status_code=200,
                        commit=False,
                        details={'changed': changed},
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_system_settings()

    def get_graph_relation_reviews(
        self, graph_scope: str, edge_uuids: list[str]
    ) -> dict[str, dict[str, str]]:
        if not edge_uuids:
            return {}
        placeholders = ', '.join('?' for _ in edge_uuids)
        with self._lock:
            rows = self._connection.execute(
                'SELECT edge_uuid, status, reviewer, note, evidence_sha256, updated_at '
                'FROM graph_relation_reviews '
                f'WHERE graph_scope = ? AND edge_uuid IN ({placeholders})',
                (graph_scope, *edge_uuids),
            ).fetchall()
        return {
            row['edge_uuid']: {
                'status': row['status'],
                'reviewer': row['reviewer'],
                'note': row['note'],
                'evidence_sha256': row['evidence_sha256'],
                'updated_at': row['updated_at'],
            }
            for row in rows
        }

    def get_graph_relation_review_history(
        self,
        graph_scope: str,
        edge_uuids: list[str],
        per_edge_limit: int = 20,
        *,
        document_store: Any | None = None,
        allowed_corpus_ids: set[str] | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        if not edge_uuids:
            return {}
        object_refs = [f'{graph_scope}:{edge_uuid}' for edge_uuid in edge_uuids]
        placeholders = ', '.join('?' for _ in object_refs)
        with self._lock:
            rows = self._connection.execute(
                'SELECT object_ref, actor, details_json, created_at '
                f'FROM audit_events WHERE action = ? AND object_ref IN ({placeholders}) '
                'ORDER BY object_ref, event_id DESC',
                ('graph_relation_reviewed', *object_refs),
            ).fetchall()
        result: dict[str, list[dict[str, str]]] = {edge_uuid: [] for edge_uuid in edge_uuids}
        limit = max(1, min(per_edge_limit, 100))
        document_cache: dict[str, Any | None] = {}

        def dependencies_visible(details: dict[str, Any]) -> bool:
            if allowed_corpus_ids is None or 'correction_document_ids' not in details:
                return True
            raw_dependencies = details['correction_document_ids']
            if not isinstance(raw_dependencies, list):
                return False
            seen: set[str] = set()
            for document_id in raw_dependencies:
                if (
                    not isinstance(document_id, str)
                    or not document_id
                    or document_id != document_id.strip()
                    or any(
                        character.isspace() or ord(character) < 32 or ord(character) == 127
                        for character in document_id
                    )
                    or document_id in seen
                ):
                    return False
                seen.add(document_id)
                if document_store is None:
                    return False
                if document_id not in document_cache:
                    try:
                        document_cache[document_id] = document_store.get(document_id)
                    except Exception:
                        document_cache[document_id] = None
                document = document_cache[document_id]
                if (
                    document is None
                    or getattr(document, 'group_id', None) != graph_scope
                    or getattr(document, 'ingest_status', None) != 'completed'
                    or not getattr(document, 'corpus_id', None)
                    or document.corpus_id not in allowed_corpus_ids
                ):
                    return False
            return True

        for row in rows:
            edge_uuid = row['object_ref'][len(graph_scope) + 1 :]
            if edge_uuid not in result or len(result[edge_uuid]) >= limit:
                continue
            try:
                details = json.loads(row['details_json'])
            except (TypeError, ValueError):
                if allowed_corpus_ids is not None:
                    continue
                raise
            if not isinstance(details, dict):
                if allowed_corpus_ids is not None:
                    continue
                details = {}
            if not dependencies_visible(details):
                continue
            result[edge_uuid].append(
                {
                    'status': str(details.get('status', 'unsupported')),
                    'reviewer': row['actor'],
                    'note': str(details.get('note', '')),
                    'evidence_sha256': str(details.get('evidence_sha256', '')),
                    'updated_at': row['created_at'],
                }
            )
        return result

    def save_graph_relation_review(
        self,
        *,
        graph_scope: str,
        edge_uuid: str,
        status: str,
        reviewer: str,
        note: str,
        evidence_sha256: str,
        expected_correction_revision: int | None = None,
        correction_document_ids: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, str]:
        if status not in {'supported', 'partially_supported', 'unsupported'}:
            raise ValueError('invalid graph relation review status')
        if expected_correction_revision is not None and (
            isinstance(expected_correction_revision, bool)
            or not isinstance(expected_correction_revision, int)
            or expected_correction_revision < 0
        ):
            raise ValueError('expected_correction_revision must be a non-negative integer')
        normalized_document_ids: list[str] | None = None
        if correction_document_ids is not None:
            if not isinstance(correction_document_ids, list | tuple):
                raise ValueError('correction_document_ids must be a list or tuple')
            normalized_document_ids = []
            seen_document_ids: set[str] = set()
            for document_id in correction_document_ids:
                if (
                    not isinstance(document_id, str)
                    or not document_id
                    or document_id != document_id.strip()
                    or any(
                        character.isspace() or ord(character) < 32 or ord(character) == 127
                        for character in document_id
                    )
                ):
                    raise ValueError('correction_document_ids must contain document identifiers')
                if document_id not in seen_document_ids:
                    seen_document_ids.add(document_id)
                    normalized_document_ids.append(document_id)
        now = utc_now().isoformat()
        record = {
            'status': status,
            'reviewer': reviewer,
            'note': note,
            'evidence_sha256': evidence_sha256,
            'updated_at': now,
        }
        with self._lock:
            try:
                self._connection.execute('BEGIN IMMEDIATE')
                if expected_correction_revision is not None:
                    row = self._connection.execute(
                        'SELECT COALESCE(MAX(revision), 0) AS revision '
                        'FROM graph_relation_endpoint_corrections '
                        'WHERE graph_scope = ? AND edge_uuid = ?',
                        (graph_scope, edge_uuid),
                    ).fetchone()
                    current_revision = int(row['revision']) if row is not None else 0
                    if current_revision != expected_correction_revision:
                        from graph_service.business.graph_corrections import CorrectionConflict

                        raise CorrectionConflict(
                            'graph relation endpoint correction changed from revision '
                            f'{expected_correction_revision} to {current_revision}'
                        )
                self._connection.execute(
                    'INSERT INTO graph_relation_reviews '
                    '(graph_scope, edge_uuid, status, reviewer, note, evidence_sha256, updated_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?) '
                    'ON CONFLICT(graph_scope, edge_uuid) DO UPDATE SET '
                    'status = excluded.status, reviewer = excluded.reviewer, '
                    'note = excluded.note, evidence_sha256 = excluded.evidence_sha256, '
                    'updated_at = excluded.updated_at',
                    (
                        graph_scope,
                        edge_uuid,
                        status,
                        reviewer,
                        note,
                        evidence_sha256,
                        now,
                    ),
                )
                audit_details: dict[str, object] = {
                    'status': status,
                    'note': note,
                    'evidence_sha256': evidence_sha256,
                }
                if normalized_document_ids is not None:
                    audit_details['correction_document_ids'] = normalized_document_ids
                self.record_audit(
                    actor=reviewer,
                    action='graph_relation_reviewed',
                    object_ref=f'{graph_scope}:{edge_uuid}',
                    method='PUT',
                    status_code=200,
                    commit=False,
                    details=audit_details,
                )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
        return record

    def create_template(self, request: ScenarioTemplateCreate) -> ScenarioTemplate:
        template_id = request.template_id or uuid4()
        template: ScenarioTemplate | None = None
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                existing = self._connection.execute(
                    'SELECT 1 FROM scenario_templates WHERE template_id = ? LIMIT 1',
                    (str(template_id),),
                ).fetchone()
                if existing is not None:
                    raise TemplateConflictError('scenario template already exists')
                now = utc_now()
                payload = request.model_dump(exclude={'template_id'})
                self._connection.execute(
                    'INSERT INTO scenario_templates '
                    '(template_id, version, status, payload, created_at, updated_at, published_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?)',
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
                row = self._connection.execute(
                    'SELECT * FROM scenario_templates WHERE template_id = ? AND version = 1',
                    (str(template_id),),
                ).fetchone()
                if row is None:
                    raise RuntimeError('created scenario template could not be read')
                template = self._template_from_row(row)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        if template is None:
            raise RuntimeError('created scenario template could not be read')
        return template

    @staticmethod
    def _template_filter_sql(
        status: TemplateStatus | None,
        search: str | None,
        allowed_statuses: set[TemplateStatus] | None,
    ) -> tuple[str, list[str]] | None:
        clauses: list[str] = []
        values: list[str] = []
        if allowed_statuses is not None:
            if not allowed_statuses:
                return None
            placeholders = ', '.join('?' for _ in allowed_statuses)
            clauses.append(f'status IN ({placeholders})')
            values.extend(template_status.value for template_status in sorted(allowed_statuses))
        if status:
            clauses.append('status = ?')
            values.append(status.value)
        if search:
            clauses.append(
                '('
                "instr(lower(COALESCE(json_extract(payload, '$.name'), '')), lower(?)) > 0"
                ' OR '
                "instr(lower(COALESCE(json_extract(payload, '$.description'), '')), lower(?)) > 0"
                ')'
            )
            values.extend((search, search))
        where = f' WHERE {" AND ".join(clauses)}' if clauses else ''
        return where, values

    def list_templates(
        self, status: TemplateStatus | None = None, search: str | None = None
    ) -> list[ScenarioTemplate]:
        items, _ = self.list_templates_page(status, search)
        return items

    def list_templates_page(
        self,
        status: TemplateStatus | None = None,
        search: str | None = None,
        *,
        allowed_statuses: set[TemplateStatus] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[ScenarioTemplate], int]:
        """Filter, count, order, and page templates in SQL before hydrating rows."""

        if limit is not None and limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        filter_sql = self._template_filter_sql(status, search, allowed_statuses)
        if filter_sql is None:
            return [], 0
        where, values = filter_sql
        total = int(
            self._connection.execute(
                f'SELECT COUNT(*) AS template_count FROM scenario_templates{where}', values
            ).fetchone()['template_count']
        )
        query = (
            'SELECT * FROM scenario_templates'
            f'{where} ORDER BY updated_at DESC, template_id DESC, version DESC'
        )
        page_values: list[object] = list(values)
        if limit is not None:
            query += ' LIMIT ? OFFSET ?'
            page_values.extend((limit, offset))
        elif offset:
            query += ' LIMIT -1 OFFSET ?'
            page_values.append(offset)
        rows = self._connection.execute(query, page_values).fetchall()
        return [self._template_from_row(row) for row in rows], total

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

    def diff_template_versions(
        self, template_id: UUID, from_version: int, to_version: int
    ) -> list[ScenarioTemplateFieldChange] | None:
        before_row = self._connection.execute(
            'SELECT payload FROM scenario_templates WHERE template_id = ? AND version = ?',
            (str(template_id), from_version),
        ).fetchone()
        after_row = self._connection.execute(
            'SELECT payload FROM scenario_templates WHERE template_id = ? AND version = ?',
            (str(template_id), to_version),
        ).fetchone()
        if before_row is None or after_row is None:
            return None

        before_payload = json.loads(before_row['payload'])
        after_payload = json.loads(after_row['payload'])
        return self._diff_scenario_data(before_payload, after_payload)

    @staticmethod
    def _diff_scenario_data(
        before_payload: dict[str, object], after_payload: dict[str, object]
    ) -> list[ScenarioTemplateFieldChange]:
        changes: list[ScenarioTemplateFieldChange] = []

        def collect(
            path: str,
            before: object,
            after: object,
            before_present: bool = True,
            after_present: bool = True,
        ) -> None:
            if (
                before_present
                and after_present
                and isinstance(before, dict)
                and isinstance(after, dict)
            ):
                for key in sorted(before.keys() | after.keys()):
                    child_path = f'{path}/{str(key).replace("~", "~0").replace("/", "~1")}'
                    before_has_key = key in before
                    after_has_key = key in after
                    collect(
                        child_path,
                        before[key] if before_has_key else None,
                        after[key] if after_has_key else None,
                        before_has_key,
                        after_has_key,
                    )
                return
            if (
                not before_present
                or not after_present
                or not BusinessRepository._same_json_value(before, after)
            ):
                changes.append(
                    ScenarioTemplateFieldChange(
                        path=path,
                        before=before,
                        after=after,
                        before_present=before_present,
                        after_present=after_present,
                    )
                )

        collect('', before_payload, after_payload)
        return changes

    @staticmethod
    def _same_json_value(before: object, after: object) -> bool:
        if before is None or after is None:
            return before is after
        if isinstance(before, bool) or isinstance(after, bool):
            return isinstance(before, bool) and isinstance(after, bool) and before is after
        if isinstance(before, int | float) and isinstance(after, int | float):
            return before == after
        if type(before) is not type(after):
            return False
        if isinstance(before, list) and isinstance(after, list):
            return len(before) == len(after) and all(
                BusinessRepository._same_json_value(left, right)
                for left, right in zip(before, after, strict=True)
            )
        if isinstance(before, dict) and isinstance(after, dict):
            return before.keys() == after.keys() and all(
                BusinessRepository._same_json_value(before[key], after[key]) for key in before
            )
        return before == after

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
                    'INSERT INTO scenario_templates '
                    '(template_id, version, status, payload, created_at, updated_at, published_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?)',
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

    def submit_template_for_review(
        self,
        template_id: UUID,
        version: int,
        *,
        actor: str,
        actor_id: str | None = None,
    ) -> ScenarioTemplate:
        return self._transition_template(
            template_id,
            version,
            TemplateStatus.IN_REVIEW,
            actor=actor,
            actor_id=actor_id,
        )

    def review_template(
        self,
        template_id: UUID,
        version: int,
        *,
        approved: bool,
        actor: str,
        actor_id: str | None = None,
        note: str = '',
    ) -> ScenarioTemplate:
        if not approved and not note.strip():
            raise ValueError('a review note is required when rejecting a scenario template')
        target = TemplateStatus.APPROVED if approved else TemplateStatus.REJECTED
        return self._transition_template(
            template_id,
            version,
            target,
            actor=actor,
            actor_id=actor_id,
            review_note=note.strip(),
        )

    def set_template_status(
        self,
        template_id: UUID,
        version: int,
        status: TemplateStatus,
        *,
        actor: str = 'system',
    ) -> ScenarioTemplate:
        if status not in (TemplateStatus.PUBLISHED, TemplateStatus.INACTIVE):
            raise ValueError('use the submission and review operations for this template state')
        return self._transition_template(template_id, version, status, actor=actor)

    def _transition_template(
        self,
        template_id: UUID,
        version: int,
        target: TemplateStatus,
        *,
        actor: str,
        actor_id: str | None = None,
        review_note: str = '',
    ) -> ScenarioTemplate:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                template = self.get_template(template_id, version)
                if template is None:
                    raise KeyError('scenario template version not found')
                submitter_row = self._connection.execute(
                    'SELECT submitted_by_user_id FROM scenario_templates '
                    'WHERE template_id = ? AND version = ?',
                    (str(template_id), version),
                ).fetchone()
                recorded_submitter = (
                    submitter_row['submitted_by_user_id'] if submitter_row else None
                )
                # Read inside the transaction so a settings change cannot
                # interleave with the decision it governs.
                review_separation = self.scenario_review_separation_enabled()
                allowed_sources = {
                    TemplateStatus.IN_REVIEW: {TemplateStatus.DRAFT, TemplateStatus.REJECTED},
                    TemplateStatus.APPROVED: {TemplateStatus.IN_REVIEW},
                    TemplateStatus.REJECTED: {TemplateStatus.IN_REVIEW},
                    TemplateStatus.PUBLISHED: {TemplateStatus.APPROVED, TemplateStatus.INACTIVE},
                    TemplateStatus.INACTIVE: {TemplateStatus.PUBLISHED},
                }
                allowed = set(allowed_sources.get(target, set()))
                if (
                    target is TemplateStatus.IN_REVIEW
                    and template.status is TemplateStatus.IN_REVIEW
                    and review_separation
                    and recorded_submitter is None
                ):
                    # A submission recorded before trusted submitter tracking can be
                    # resubmitted once so the current submitter is recorded explicitly.
                    allowed.add(TemplateStatus.IN_REVIEW)
                if template.status not in allowed:
                    raise TemplateTransitionError(
                        f'cannot transition scenario template from {template.status.value} '
                        f'to {target.value}'
                    )
                if target is TemplateStatus.IN_REVIEW and review_separation and actor_id is None:
                    raise TemplateReviewSeparationError(
                        'scenario template submission requires a stable authenticated user id'
                    )
                if (
                    target in (TemplateStatus.APPROVED, TemplateStatus.REJECTED)
                    and review_separation
                ):
                    if recorded_submitter is None:
                        raise TemplateSubmitterUnknownError(
                            'scenario template submission has no trusted submitter record; '
                            'a data administrator must resubmit this version for review'
                        )
                    if actor_id is None:
                        raise TemplateReviewSeparationError(
                            'scenario template review requires a stable authenticated user id'
                        )
                    if recorded_submitter == actor_id:
                        raise TemplateReviewSeparationError(
                            'scenario template review separation is enabled: the submitter '
                            'cannot review this submission; ask another reviewer'
                        )

                now = utc_now().isoformat()
                submitted_at = (
                    now
                    if target is TemplateStatus.IN_REVIEW
                    else (template.submitted_at.isoformat() if template.submitted_at else None)
                )
                submitted_by_user_id = (
                    actor_id if target is TemplateStatus.IN_REVIEW else recorded_submitter
                )
                reviewed_at = template.reviewed_at.isoformat() if template.reviewed_at else None
                reviewed_by = template.reviewed_by
                stored_review_note = template.review_note
                published_at = template.published_at.isoformat() if template.published_at else None
                if target is TemplateStatus.IN_REVIEW:
                    reviewed_at = None
                    reviewed_by = None
                    stored_review_note = None
                elif target in (TemplateStatus.APPROVED, TemplateStatus.REJECTED):
                    reviewed_at = now
                    reviewed_by = actor
                    stored_review_note = review_note
                elif target is TemplateStatus.PUBLISHED:
                    published_at = now

                cursor = self._connection.execute(
                    'UPDATE scenario_templates SET status = ?, updated_at = ?, published_at = ?, '
                    'submitted_at = ?, submitted_by_user_id = ?, reviewed_at = ?, reviewed_by = ?, '
                    'review_note = ? '
                    'WHERE template_id = ? AND version = ? AND status = ? '
                    'AND submitted_by_user_id IS ?',
                    (
                        target.value,
                        now,
                        published_at,
                        submitted_at,
                        submitted_by_user_id,
                        reviewed_at,
                        reviewed_by,
                        stored_review_note,
                        str(template_id),
                        version,
                        template.status.value,
                        recorded_submitter,
                    ),
                )
                if cursor.rowcount != 1:
                    raise TemplateTransitionError('scenario template status changed concurrently')
                self.record_audit(
                    actor=actor,
                    action='scenario_template_status_changed',
                    object_ref=f'scenario-template:{template_id}:v{version}',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={
                        'from_status': template.status.value,
                        'to_status': target.value,
                        'review_note': review_note,
                    },
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_template(template_id, version)  # type: ignore[return-value]

    def create_instance(self, request: ScenarioInstanceCreate) -> ScenarioInstance:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                template = self.get_template(request.template_id, request.template_version)
                if template is None or template.status is not TemplateStatus.PUBLISHED:
                    raise ValueError('scenario instances require a published template version')
                if set(request.overrides) - SCENARIO_OVERRIDABLE_FIELDS:
                    raise ValueError('scenario override contains a non-editable field')

                scenario_fields = set(ScenarioTemplateFields.model_fields)
                template_data = template.model_dump(mode='json', include=scenario_fields)
                instance_data = template_data.copy()
                instance_data['parameters'] = {
                    **template_data['parameters'],
                    **request.input_parameters,
                }
                instance_data.update(request.overrides)
                validated = ScenarioTemplateInput.model_validate(instance_data)
                data = validated.model_dump(mode='json')
                diff = self._diff_scenario_data(template_data, data)

                scenario_id = request.scenario_id or uuid4()
                previous_snapshots = self._connection.execute(
                    'SELECT graph_scope, template_id, template_version, snapshot_version '
                    'FROM scenario_snapshots '
                    'WHERE scenario_id = ?',
                    (str(scenario_id),),
                ).fetchall()
                if any(row['graph_scope'] != request.graph_scope for row in previous_snapshots):
                    raise ValueError(
                        'scenario instances with the same scenario_id must use the same graph scope'
                    )
                if any(
                    row['template_id'] != str(request.template_id)
                    or row['template_version'] != request.template_version
                    for row in previous_snapshots
                ):
                    raise ValueError(
                        'scenario instances with the same scenario_id must use '
                        'the same template version'
                    )
                snapshot_version = (
                    max(row['snapshot_version'] for row in previous_snapshots) + 1
                    if previous_snapshots
                    else 1
                )
                now = utc_now()
                self._connection.execute(
                    'INSERT INTO scenario_snapshots '
                    '(scenario_id, snapshot_version, template_id, template_version, graph_scope, '
                    'payload, input_parameters, overrides, instantiation_diff, created_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (
                        str(scenario_id),
                        snapshot_version,
                        str(request.template_id),
                        request.template_version,
                        request.graph_scope,
                        json.dumps(data),
                        json.dumps(request.input_parameters),
                        json.dumps(request.overrides),
                        json.dumps([change.model_dump(mode='json') for change in diff]),
                        now.isoformat(),
                    ),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

        instance = self.get_instance(scenario_id, snapshot_version)
        if instance is None:
            raise RuntimeError('created scenario instance could not be read')
        return instance

    def create_snapshot(self, request: ScenarioInstanceCreate) -> ScenarioSnapshot:
        return self.create_instance(request).snapshot

    def get_instance(self, scenario_id: UUID, version: int) -> ScenarioInstance | None:
        row = self._connection.execute(
            'SELECT * FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
            (str(scenario_id), version),
        ).fetchone()
        if row is None or not _has_persisted_instantiation(row):
            return None
        snapshot = self._snapshot_from_row(row)
        return ScenarioInstance(
            scenario_id=snapshot.scenario_id,
            template_id=snapshot.template_id,
            template_version=snapshot.template_version,
            snapshot_version=snapshot.snapshot_version,
            graph_scope=row['graph_scope'],
            input_parameters=json.loads(row['input_parameters'] or '{}'),
            overrides=json.loads(row['overrides'] or '{}'),
            diff=[
                ScenarioTemplateFieldChange.model_validate(change)
                for change in json.loads(row['instantiation_diff'] or '[]')
            ],
            snapshot=snapshot,
            created_at=snapshot.created_at,
        )

    def get_snapshot(self, scenario_id: UUID, version: int) -> ScenarioSnapshot | None:
        row = self._connection.execute(
            'SELECT * FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
            (str(scenario_id), version),
        ).fetchone()
        return self._snapshot_from_row(row) if row else None

    @staticmethod
    def _snapshot_from_row(row: sqlite3.Row) -> ScenarioSnapshot:
        data = json.loads(row['payload'])
        data.pop('simulated', None)
        return ScenarioSnapshot(
            scenario_id=UUID(row['scenario_id']),
            template_id=UUID(row['template_id']),
            template_version=row['template_version'],
            snapshot_version=row['snapshot_version'],
            graph_scope=row['graph_scope'],
            data=data,
            has_instantiation=_has_persisted_instantiation(row),
            created_at=datetime.fromisoformat(row['created_at']),
        )

    def create_task(self, request: TaskCreate) -> DatasetTask:
        idempotency_key = request.idempotency_key
        if idempotency_key is not None and (
            not idempotency_key.strip() or len(idempotency_key) > 200
        ):
            raise ValueError('idempotency_key must contain 1 to 200 characters')
        created: DatasetTask | None = None
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                snapshot = self.get_snapshot(request.scenario_id, request.scenario_snapshot_version)
                if snapshot is None:
                    raise ValueError('scenario snapshot not found')
                if snapshot.graph_scope is None:
                    raise ValueError(
                        'scenario snapshot has no graph scope; create a new scoped instance'
                    )
                if snapshot.graph_scope != request.graph_scope:
                    raise ValueError(
                        'task graph scope does not match scenario snapshot graph scope'
                    )
                if idempotency_key is not None:
                    existing = self._connection.execute(
                        'SELECT task_id FROM dataset_tasks WHERE idempotency_key = ?',
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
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
                        self._connection.commit()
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
                        idempotency_key,
                        now.isoformat(),
                        now.isoformat(),
                    ),
                )
                row = self._connection.execute(
                    'SELECT * FROM dataset_tasks WHERE task_id = ?', (str(task_id),)
                ).fetchone()
                if row is None:
                    raise RuntimeError('created dataset task could not be read')
                created = self._task_from_row(row)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        if created is None:
            raise RuntimeError('created dataset task could not be read')
        return created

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

    def reconcile_generation_task(
        self,
        task_id: UUID,
        *,
        job_id: UUID,
        task_status: TaskStatus,
        progress: int | None = None,
        error: str | None = None,
        required_job_status: str | None = None,
        required_job_attempt: int | None = None,
    ) -> DatasetTask | None:
        """Apply one generation job outcome to its task atomically.

        Re-reads the task and the generation job history for ``task_id`` on this
        repository's SQLite connection inside one ``BEGIN IMMEDIATE`` write
        transaction. ``job_id`` must still be the newest job for the task, so a
        stale terminal job cannot overwrite newer job progress or committed
        ``review``/``completed`` output. ``required_job_status`` and
        ``required_job_attempt`` fence retry-wait synchronization: when a newer
        attempt of the same job has already been claimed, the stored status or
        attempt no longer matches and the task is left untouched.

        The queue connection and its mutex are never used here, so ownership is
        checked without inverting the queue/repository lock order. State that
        has left generation ownership is preserved and returned unchanged.
        Unexpected database errors propagate so the caller can keep the job
        unreconciled and retry.
        """
        if progress is not None and not 0 <= progress <= 100:
            raise ValueError('progress must be between 0 and 100')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                row = self._connection.execute(
                    'SELECT * FROM dataset_tasks WHERE task_id = ?', (str(task_id),)
                ).fetchone()
                if row is None:
                    self._connection.commit()
                    return None
                task = self._task_from_row(row)
                if task.status not in GENERATION_OWNED_TASK_STATUSES:
                    self._connection.commit()
                    return task
                owning_job = self._connection.execute(
                    'SELECT job_id, status, attempt FROM business_jobs '
                    f'WHERE {GENERATION_TASK_JOB_FILTER} '
                    'ORDER BY created_at DESC, job_id DESC LIMIT 1',
                    (
                        GENERATION_JOB_TYPE,
                        generation_resource_key(str(task_id)),
                        str(task_id),
                    ),
                ).fetchone()
                if owning_job is None or owning_job['job_id'] != str(job_id):
                    self._connection.commit()
                    return task
                if (
                    required_job_status is not None and owning_job['status'] != required_job_status
                ) or (
                    required_job_attempt is not None
                    and owning_job['attempt'] != required_job_attempt
                ):
                    self._connection.commit()
                    return task
                updated = self._connection.execute(
                    'UPDATE dataset_tasks SET status = ?, progress = ?, error = ?, '
                    'updated_at = ? WHERE task_id = ? AND status = ?',
                    (
                        task_status.value,
                        task.progress if progress is None else progress,
                        error,
                        utc_now().isoformat(),
                        str(task_id),
                        task.status.value,
                    ),
                )
                if updated.rowcount != 1:
                    self._connection.commit()
                    return task
                row = self._connection.execute(
                    'SELECT * FROM dataset_tasks WHERE task_id = ?', (str(task_id),)
                ).fetchone()
                self._connection.commit()
                return self._task_from_row(row) if row is not None else None
            except BaseException:
                self._connection.rollback()
                raise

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
            submitted_at=datetime.fromisoformat(row['submitted_at'])
            if row['submitted_at']
            else None,
            reviewed_at=datetime.fromisoformat(row['reviewed_at']) if row['reviewed_at'] else None,
            reviewed_by=row['reviewed_by'],
            review_note=row['review_note'],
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
