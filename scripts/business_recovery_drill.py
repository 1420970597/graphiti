#!/usr/bin/env python3
"""Repeatable isolated business SQLite recovery and queue replay drill.

This rehearsal uses generated, neutral data in a temporary directory and needs
no deployment credentials or data volumes. The recovery worker never starts
a model, a Graphiti graph client or a network connection.

The drill:

1. builds a fresh source ``/data``-shaped tree with the real business SQLite
   stores: jobs/domain rows, a registered document and its original file, a
   verified retention archive and the durable graph-ingestion state database;
2. leaves one generation job with a persisted final result and an expired
   lease (a crashed worker) and one succeeded but domain-unreconciled job;
3. stops every writer, checkpoints WAL, and takes the documented stopped-writer
   tar snapshot (``.partial`` -> verified -> rename);
4. restores it into a distinct empty destination and verifies every database
   with ``PRAGMA integrity_check`` plus a SHA-256 manifest of all files;
5. runs the recovery worker in a fresh process (guarded against network and
   model/graph construction) and checks that it reclaims the expired lease,
   finalizes the persisted success without duplicating samples, reconciles the
   terminal job, and leaves a second replay a no-op;
6. verifies the source tree is byte-for-byte unchanged.

Exit status is non-zero if any check fails. ``--keep`` preserves the work
directory and ``--json-out`` writes the evidence summary.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = REPO_ROOT / 'server'
for _entry in (str(REPO_ROOT), str(SERVER_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from graph_service.business import worker as worker_module
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.generation import (
    CoverageResult,
    DatasetSampleRepository,
    GenerationRequest,
    GenerationResult,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.job_authorization import authorize_job
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.retention import BusinessRetention
from graph_service.business.worker import BusinessJobWorker

from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import DocumentChunk, EvidenceRef, PageContent, SourceLocator
from graphiti_core.ingestion.sqlite_state_store import SQLiteIngestionStateStore

DRILL_NAME = 'business-sqlite-backup-restore-queue-replay'
DRILL_WORK_PREFIX = 'graphiti-business-recovery-drill-'
DRILL_SCHEMA_VERSION = 1
FACTS_FILE_NAME = 'facts.json'
EVIDENCE_FILE_NAME = 'recovery-evidence.json'
SOURCE_DIRECTORY_NAME = 'source'
BACKUP_DIRECTORY_NAME = 'backup'
RESTORE_DIRECTORY_NAME = 'restore'
DRILL_PRINCIPAL_USERNAME = 'drill-preparer'
DRILL_CORPUS_ID = 'drill-corpus'
DOCUMENT_ID = 'drill-document-1'
DOCUMENT_STORAGE_KEY = 'drill-document-1.pdf'
DOCUMENT_BYTES = b'%PDF-1.4\n% synthetic neutral recovery drill document\n%%EOF\n'
INGESTION_GROUP_ID = 'drill-graph'
INGESTION_UNIT_ID = 'drill-unit-1'
EXPIRED_LEASE = '2000-01-01T00:00:00.000000+00:00'


class DrillError(RuntimeError):
    """A recovery drill check failed."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise DrillError(message)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _tree_manifest(root: Path) -> dict[str, dict[str, Any]]:
    """Return a stable path -> hash/size manifest for every regular file."""
    manifest: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob('*')):
        entry = path.lstat()
        if stat.S_ISDIR(entry.st_mode):
            continue
        _require(stat.S_ISREG(entry.st_mode), f'the drill tree requires regular files: {path}')
        _require(entry.st_nlink == 1, f'the drill tree must not contain hard links: {path}')
        manifest[path.relative_to(root).as_posix()] = {
            'sha256': _sha256_file(path),
            'size': entry.st_size,
        }
    return manifest


def _database_files(root: Path) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob('*'))
        if path.is_file() and path.suffix in {'.db', '.sqlite3'}
    ]


def _integrity_check(database: Path) -> None:
    # The snapshot is taken after a stopped-writer checkpoint, so an immutable
    # read-only connection is safe and leaves no -wal/-shm side files behind
    # (a plain mode=ro connection would create them and pollute the manifest).
    connection = sqlite3.connect(f'{database.resolve().as_uri()}?mode=ro&immutable=1', uri=True)
    try:
        row = connection.execute('PRAGMA integrity_check').fetchone()
    finally:
        connection.close()
    _require(row is not None and row[0] == 'ok', f'SQLite integrity check failed: {database}')


def _checkpoint_databases(root: Path) -> None:
    """Merge WAL contents after every writer is closed, as the stopped-writer snapshot needs."""
    for database in _database_files(root):
        connection = sqlite3.connect(database)
        try:
            connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        finally:
            connection.close()
        wal = Path(f'{database}-wal')
        if wal.exists() and wal.stat().st_size:
            raise DrillError(f'uncheckpointed SQLite WAL remains: {wal.name}')


def _sample(task: Any, snapshot: Any, sample_id: str) -> DatasetSample:
    return DatasetSample(
        sample_id=sample_id,
        task_id=str(task.task_id),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='What relationship does the drill evidence describe?',
        answer='The drill evidence describes the documented relationship.',
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id=f'chunk-{sample_id}',
                document_id='drill-book-1',
                page_start=1,
                page_end=1,
                excerpt='Synthetic drill excerpt.',
            )
        ],
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='drill-graph-v1',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='drill-model',
            prompt_version='drill-prompt-v1',
            generator_version='drill-generator-v1',
            schema_version='dataset.sample.v1',
        ),
    )


def _generation_result(
    task: Any, samples: list[DatasetSample], coverage_goals: list[str]
) -> dict[str, Any]:
    uncovered = [goal for goal in coverage_goals if goal != 'goal-a']
    result = GenerationResult(
        task_id=str(task.task_id),
        sample_ids=[sample.sample_id for sample in samples],
        status=TaskStatus.REVIEW,
        question_count=len(samples),
        retrieved_evidence_count=3,
        duplicate_question_count=1,
        unsupported_question_count=1,
        coverage_goals=list(coverage_goals),
        coverage=[
            CoverageResult(
                goal=goal,
                matched=goal == 'goal-a',
                evidence_count=2 if goal == 'goal-a' else 0,
                generated_question_count=1 if goal == 'goal-a' else 0,
                duplicate_question_count=1 if goal == 'goal-a' else 0,
                unsupported_question_count=1 if goal == 'goal-a' else 0,
                supported_sample_count=len(samples) if goal == 'goal-a' else 0,
                status='covered' if goal == 'goal-a' else 'no_evidence',
                candidate_coverage_unit_ids=['graph_edge:drill-edge-1'] if goal == 'goal-a' else [],
                covered_coverage_unit_ids=['graph_edge:drill-edge-1'] if goal == 'goal-a' else [],
            )
            for goal in coverage_goals
        ],
        uncovered_goals=uncovered,
        stop_reason='coverage_goals_unresolved' if uncovered else 'question_budget_exhausted',
        coverage_note='Synthetic drill coverage report.',
    )
    return result.model_dump(mode='json')


def _seed_generation_job(
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    *,
    label: str,
    actor_user_id: str,
) -> dict[str, Any]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name=f'Drill recovery scenario {label}',
            initial_situation={'area': f'drill-area-{label}'},
            forces=[{'unit': f'drill-unit-{label}'}],
        )
    )
    repository.submit_template_for_review(template.template_id, 1, actor='drill-admin')
    repository.review_template(template.template_id, 1, approved=True, actor='drill-reviewer')
    repository.set_template_status(
        template.template_id, 1, TemplateStatus.PUBLISHED, actor='drill-admin'
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope=f'drill-graph-{label}',
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=f'drill-graph-{label}',
        )
    )
    request = GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=2,
        coverage_goals=['goal-a', 'goal-b'],
        think_template_version='drill-think-v1',
        think_template='Explain the synthetic drill evidence step by step.',
        answer_template_version='drill-answer-v1',
        answer_template='Provide a structured synthetic drill answer.',
    )
    queue.enqueue(
        'dataset_generation',
        {
            'task_id': str(task.task_id),
            'request': request.model_dump(mode='json'),
            'graph_scope': f'drill-graph-{label}',
            'corpus_ids': [DRILL_CORPUS_ID],
            'all_scopes': False,
            'generation_parameters': {'temperature': 0.2},
            'model_id': 'drill-model',
            'base_url': 'https://drill.invalid/v1',
            'actor': 'drill-preparer',
            'actor_user_id': actor_user_id,
        },
        max_attempts=1,
    )
    claimed = queue.claim_next(f'drill-crashed-worker-{label}', lease_seconds=60)
    _require(claimed is not None, f'could not claim the drill {label} job')
    _require(claimed.lease_token is not None, f'the drill {label} job has no lease token')
    samples = [_sample(task, snapshot, f'{label}-sample-{index}') for index in range(2)]
    result = _generation_result(task, samples, coverage_goals=['goal-a', 'goal-b'])
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=result,
    )
    return {
        'job_id': str(claimed.job_id),
        'task_id': str(task.task_id),
        'sample_ids': sorted(sample.sample_id for sample in samples),
        'result': result,
    }


def _seed_source(root: Path) -> dict[str, Any]:
    """Build the fresh source tree and return the facts the recovery must reproduce."""
    root.mkdir(parents=True, exist_ok=False)
    database = str(root / 'business.db')
    documents_dir = root / 'documents'
    archive_dir = root / 'business-retention-archive'
    ingestion_database = root / 'business.db.graphiti-ingestion.sqlite3'

    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    store = DocumentStore(database, str(documents_dir))
    try:
        # A synthetic preparer lives in the same source SQLite database as the
        # jobs, so the verified snapshot restores the identity that authorizes
        # them. Its password is random drill data, never a deployment secret.
        user_store = BusinessUserStore(database, audit_repository=repository)
        principal = user_store.create_user(
            username=DRILL_PRINCIPAL_USERNAME,
            password=f'drill-{uuid4().hex}',
            roles=['data_preparer'],
            corpus_ids={DRILL_CORPUS_ID},
            graph_scopes={'drill-graph-lease', 'drill-graph-terminal'},
        )
        text = 'A synthetic source-backed drill statement.'
        store.save(
            StoredDocument(
                document_id=DOCUMENT_ID,
                corpus_id=DRILL_CORPUS_ID,
                group_id='drill-graph',
                storage_key=DOCUMENT_STORAGE_KEY,
                file_name=DOCUMENT_STORAGE_KEY,
                file_sha256=hashlib.sha256(DOCUMENT_BYTES).hexdigest(),
                parser_version='drill-parser-v1',
                page_count=1,
                pages=[PageContent(document_id=DOCUMENT_ID, page_number=1, text=text)],
                chunks=[
                    DocumentChunk(
                        chunk_id='drill-corpus:drill-document-1:0',
                        document_id=DOCUMENT_ID,
                        corpus_id=DRILL_CORPUS_ID,
                        group_id='drill-graph',
                        text=text,
                        page_start=1,
                        page_end=1,
                        source_locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
                        sequence=0,
                        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        parser_version='drill-parser-v1',
                    )
                ],
            )
        )
        (documents_dir / DOCUMENT_STORAGE_KEY).write_bytes(DOCUMENT_BYTES)

        for index in range(4):
            repository.record_audit(
                actor='drill',
                action='drill_read',
                object_ref=f'/api/v1/drill/{index}',
                method='GET',
                status_code=200,
            )
        retention = BusinessRetention(repository, archive_dir=archive_dir)
        archived = retention.archive_audit_events(limit=2)
        _require(archived.archived == 2, 'the drill retention archive did not archive two events')

        lease_job = _seed_generation_job(
            queue, repository, label='lease', actor_user_id=principal['user_id']
        )
        terminal_job = _seed_generation_job(
            queue, repository, label='terminal', actor_user_id=principal['user_id']
        )
        terminal = queue.get(terminal_job['job_id'])
        _require(terminal.lease_token is not None, 'the terminal drill job has no lease token')
        completed = queue.complete(
            terminal.job_id, terminal.lease_token, result=terminal_job['result']
        )
        _require(
            completed.status is JobStatus.SUCCEEDED and not completed.domain_reconciled,
            'the terminal drill job must be succeeded and unreconciled',
        )
    finally:
        store.close()
        repository.close()
        queue.close()

    # A crashed worker leaves a persisted final result behind an expired lease.
    connection = sqlite3.connect(database)
    try:
        cursor = connection.execute(
            'UPDATE business_jobs SET lease_expires_at = ? WHERE job_id = ?',
            (EXPIRED_LEASE, lease_job['job_id']),
        )
        _require(cursor.rowcount == 1, 'could not expire the drill lease')
        connection.commit()
    finally:
        connection.close()

    # Durable graph-ingestion state: one admitted unit, as a real ingestion would leave it.
    async def seed_ingestion() -> None:
        ingestion = SQLiteIngestionStateStore(str(ingestion_database))
        try:
            admission = await ingestion.begin_admit(INGESTION_GROUP_ID, INGESTION_UNIT_ID, 3600)
            if admission is None:
                raise DrillError('the drill ingestion admission was refused')
            await ingestion.end_admit(INGESTION_GROUP_ID, admission.seq)
        finally:
            await ingestion.close()

    asyncio.run(seed_ingestion())

    _checkpoint_databases(root)
    return {
        'parent_pid': os.getpid(),
        'principal': {
            'user_id': principal['user_id'],
            'username': principal['username'],
            'roles': sorted(principal['roles']),
            'corpus_ids': sorted(principal['corpus_ids'] or []),
            'graph_scopes': sorted(principal['graph_scopes'] or []),
        },
        'lease_replay': lease_job,
        'terminal_reconcile': terminal_job,
        'document': {
            'document_id': DOCUMENT_ID,
            'storage_key': DOCUMENT_STORAGE_KEY,
            'sha256': hashlib.sha256(DOCUMENT_BYTES).hexdigest(),
        },
        'retention': {'archive_id': archived.archive_ids[0], 'row_count': archived.archived},
        'ingestion': {
            'group_id': INGESTION_GROUP_ID,
            'unit_id': INGESTION_UNIT_ID,
            'status': 'admitted',
        },
    }


def _archive_member_path(member: tarfile.TarInfo) -> PurePosixPath:
    """Return a normalized relative member path or reject the member."""
    _require('\x00' not in member.name, f'archive member contains a NUL byte: {member.name!r}')
    path = PurePosixPath(member.name)
    _require(not path.is_absolute(), f'archive member is absolute: {member.name}')
    _require('..' not in path.parts, f'archive member escapes the destination: {member.name}')
    parts = tuple(part for part in path.parts if part not in ('', '.'))
    if not parts:
        _require(member.isdir(), 'the archive root member must be a directory')
        return PurePosixPath('.')
    return PurePosixPath(*parts)


def _inspect_archive(
    archive: tarfile.TarFile, *, expected_manifest: dict[str, dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    """Validate every archive member and hash the regular files it contains.

    Only directories and regular files are accepted; links, devices and other
    special members are rejected before anything is written. The returned
    manifest maps relative path to SHA-256 and size, so a caller can compare the
    archived data (not just the member names) with the source tree.
    """
    manifest: dict[str, dict[str, Any]] = {}
    members = archive.getmembers()
    _require(bool(members), 'the drill snapshot is empty')
    seen: set[str] = set()
    for member in members:
        path = _archive_member_path(member)
        key = path.as_posix()
        _require(key not in seen, f'duplicate archive member: {member.name}')
        seen.add(key)
        _require(
            not (member.issym() or member.islnk()),
            f'archive links are not accepted: {member.name}',
        )
        _require(
            member.isdir() or member.isfile(),
            f'unsupported archive member type: {member.name}',
        )
        if member.isdir():
            continue
        handle = archive.extractfile(member)
        _require(handle is not None, f'archive file member is unreadable: {member.name}')
        digest = hashlib.sha256()
        size = 0
        with handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
                size += len(block)
        _require(size == member.size, f'archive member size changed while reading: {member.name}')
        manifest[key] = {'sha256': digest.hexdigest(), 'size': size}

    file_keys = set(manifest)
    for key in seen:
        for parent in PurePosixPath(key).parents:
            _require(
                parent.as_posix() not in file_keys,
                f'archive member is nested under a regular file: {key}',
            )
    if expected_manifest is not None:
        _require(
            manifest == expected_manifest,
            'the drill snapshot data does not match the source manifest',
        )
    return manifest


def create_snapshot(source: Path, backup_dir: Path) -> Path:
    """Take the documented stopped-writer archive, publishing only a verified file.

    The archive stays ``.partial`` until every member has been validated and
    each regular file's SHA-256 and size match the source tree, so a consumer
    only ever sees a complete, data-verified snapshot.
    """
    source_manifest = _tree_manifest(source)
    _require(bool(source_manifest), 'the drill source tree has no regular files')
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    partial = backup_dir / f'business_data-{stamp}-{uuid4().hex[:8]}.tgz.partial'
    try:
        with tarfile.open(partial, 'w:gz') as archive:
            archive.add(source, arcname='.')
        with tarfile.open(partial, 'r:gz') as archive:
            _inspect_archive(archive, expected_manifest=source_manifest)
        final = partial.with_suffix('')
        partial.rename(final)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return final


def restore_snapshot(
    archive_path: Path,
    destination: Path,
    *,
    expected_manifest: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Restore a snapshot into a fresh destination through validated members.

    Nothing is extracted until the whole archive has been validated, and files
    are then written one regular member at a time, so a rejected archive leaves
    the destination empty and any pre-existing files untouched. There is no
    ``extractall`` fallback.
    """
    if destination.is_symlink():
        raise DrillError(f'restore destination must not be a symlink: {destination}')
    if destination.exists():
        if not destination.is_dir():
            raise DrillError(f'restore destination is not a directory: {destination}')
        if any(destination.iterdir()):
            raise DrillError(f'restore destination is not empty: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    if resolved_destination != destination:
        raise DrillError(f'restore destination must not traverse a symlink: {destination}')

    with tarfile.open(archive_path, 'r:gz') as archive:
        manifest = _inspect_archive(archive, expected_manifest=expected_manifest)
        for member in archive.getmembers():
            relative = _archive_member_path(member)
            target = destination / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            _require(member.isfile(), f'unsupported archive member type: {member.name}')
            _require(not target.is_symlink(), f'restore target must not be a symlink: {relative}')
            _require(not target.exists(), f'restore target already exists: {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            _require(
                target.resolve().is_relative_to(resolved_destination),
                f'archive member escapes the restore destination: {member.name}',
            )
            handle = archive.extractfile(member)
            _require(handle is not None, f'archive file member is unreadable: {member.name}')
            with handle, target.open('xb') as output:
                shutil.copyfileobj(handle, output)
    return manifest


def verify_restored_tree(source: Path, restore: Path) -> dict[str, Any]:
    """Require an exact file manifest match and healthy SQLite databases."""
    source_manifest = _tree_manifest(source)
    restored_manifest = _tree_manifest(restore)
    if source_manifest != restored_manifest:
        missing = sorted(set(source_manifest) - set(restored_manifest))
        extra = sorted(set(restored_manifest) - set(source_manifest))
        changed = sorted(
            name
            for name in set(source_manifest) & set(restored_manifest)
            if source_manifest[name] != restored_manifest[name]
        )
        raise DrillError(
            'restored tree does not match the source snapshot: '
            f'missing={missing} extra={extra} changed={changed}'
        )
    databases = _database_files(restore)
    for database in databases:
        _integrity_check(database)
    return {
        'files': len(restored_manifest),
        'databases': [database.relative_to(restore).as_posix() for database in databases],
    }


def _forbid_network() -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise DrillError('the recovery drill must not open a network connection')

    socket.create_connection = fail  # type: ignore[assignment]
    socket.socket.connect = fail  # type: ignore[method-assign]
    socket.socket.connect_ex = fail  # type: ignore[method-assign]


def _forbid_model_services() -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise DrillError('the recovery drill must not construct a model or graph client')

    worker_module._create_graphiti_client = fail  # type: ignore[assignment]
    worker_module.OpenAICompatibleGenerator = fail  # type: ignore[assignment]


def _worker_settings() -> Any:
    return SimpleNamespace(
        openai_api_key='drill-key',
        openai_base_url='https://drill.invalid/v1',
        model_name='drill-model',
        business_worker_concurrency=1,
    )


def _sample_ids(repository: BusinessRepository, task_id: str) -> list[str]:
    samples = DatasetSampleRepository(repository).list(task_id=task_id)
    return sorted(sample.sample_id for sample in samples)


def _verify_document(store: DocumentStore, expected: dict[str, Any]) -> None:
    document = store.get(expected['document_id'])
    _require(document is not None, 'the restored document metadata is missing')
    _require(
        document.storage_key == expected['storage_key'],
        'the restored document storage key changed',
    )
    original = store.read_original(expected['document_id'])
    _require(original is not None, 'the restored document original file is missing')
    _require(
        hashlib.sha256(original).hexdigest() == expected['sha256'],
        'the restored document original file changed',
    )


def _verify_retention(
    repository: BusinessRepository,
    archive_dir: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    retention = BusinessRetention(repository, archive_dir=archive_dir)
    row = repository._connection.execute(
        'SELECT * FROM business_retention_archives WHERE archive_id = ?',
        (expected['archive_id'],),
    ).fetchone()
    _require(row is not None, 'the restored retention archive row is missing')
    restored_path = archive_dir / Path(str(row['path'])).name
    _require(
        restored_path.is_file(), f'the restored retention archive file is missing: {restored_path}'
    )
    _require(
        _sha256_file(restored_path) == row['sha256'],
        'the restored retention archive file does not match its recorded hash',
    )
    # Reuse the production archive reader on the restored copy; the stored row path
    # points at the source root, so the file is resolved by name in the restored dir.
    manifest = retention._read_archive_manifest(restored_path)
    records = list(retention._iter_archive_records(restored_path, manifest))
    _require(
        len(records) == expected['row_count'],
        'the restored retention archive record count changed',
    )
    return {'archive_id': expected['archive_id'], 'records': len(records)}


def _verify_ingestion(database: Path, expected: dict[str, Any]) -> None:
    connection = sqlite3.connect(database)
    try:
        row = connection.execute(
            'SELECT status FROM graphiti_ingest_unit WHERE group_id = ? AND unit_id = ?',
            (expected['group_id'], expected['unit_id']),
        ).fetchone()
    finally:
        connection.close()
    _require(row is not None, 'the restored ingestion state unit is missing')
    _require(row[0] == expected['status'], 'the restored ingestion state unit changed')


def _require_real_directory(path: Path, label: str) -> None:
    _require(not path.is_symlink(), f'{label} must not be a symlink: {path}')
    _require(path.is_dir(), f'{label} is not a directory: {path}')


def _validate_recovery_workspace(restore_dir: Path, facts_path: Path, evidence_path: Path) -> Path:
    """Prove the recovery paths are the fixed children of a private drill workspace.

    The workspace is created by ``run_drill`` with ``mkdtemp`` (private mode)
    and a drill-specific prefix. Only the exact fixed layout is accepted, so the
    internal recovery phase cannot be pointed at an arbitrary directory.
    """
    restore_dir = Path(restore_dir)
    facts_path = Path(facts_path)
    evidence_path = Path(evidence_path)
    workspace = restore_dir.parent
    _require(
        restore_dir.name == RESTORE_DIRECTORY_NAME,
        f'recovery must run on the drill {RESTORE_DIRECTORY_NAME} directory',
    )
    _require(
        facts_path == workspace / FACTS_FILE_NAME,
        f'recovery facts must be the drill workspace {FACTS_FILE_NAME}',
    )
    _require(
        evidence_path == workspace / EVIDENCE_FILE_NAME,
        f'recovery evidence must be the drill workspace {EVIDENCE_FILE_NAME}',
    )
    _require(
        workspace.name.startswith(DRILL_WORK_PREFIX),
        f'recovery workspace is not a drill workspace: {workspace}',
    )
    _require_real_directory(workspace, 'drill workspace')
    workspace_stat = workspace.stat()
    _require(
        workspace_stat.st_uid == os.getuid(),
        'the drill workspace must be owned by the current user',
    )
    _require(
        stat.S_IMODE(workspace_stat.st_mode) & 0o077 == 0,
        'the drill workspace must not be accessible by other users',
    )
    for name in (SOURCE_DIRECTORY_NAME, BACKUP_DIRECTORY_NAME, RESTORE_DIRECTORY_NAME):
        _require_real_directory(workspace / name, f'drill {name} directory')
    _require(
        not facts_path.is_symlink() and facts_path.is_file(),
        f'recovery facts are missing: {facts_path}',
    )
    _require(
        not evidence_path.exists() and not evidence_path.is_symlink(),
        'the recovery evidence path must be unused',
    )
    return workspace


def _recover(restore_dir: Path, facts_path: Path, evidence_path: Path) -> None:
    """Fresh-process recovery inside a verified, drill-owned workspace.

    The workspace layout, the recorded fixture identity and both tree manifests
    are checked before any SQLite store is opened writable. A mismatched
    directory is rejected without touching its contents, and the PID check is
    only an additional fresh-process witness, never the identity proof.
    """
    workspace = _validate_recovery_workspace(restore_dir, facts_path, evidence_path)
    facts = json.loads(facts_path.read_text())
    _require(isinstance(facts, dict), 'the drill facts are not a JSON object')
    _require(
        facts.get('schema_version') == DRILL_SCHEMA_VERSION,
        'the drill facts schema version changed',
    )
    drill_id = facts.get('drill_id')
    _require(
        isinstance(drill_id, str) and len(drill_id) == 32,
        'the drill facts have no fixture identity',
    )
    source_manifest = _tree_manifest(workspace / SOURCE_DIRECTORY_NAME)
    _require(
        source_manifest == facts.get('source_manifest'),
        'the drill source does not match its recorded manifest',
    )
    restored_manifest = _tree_manifest(restore_dir)
    _require(
        restored_manifest == facts.get('restore_manifest'),
        'the restore directory is not the verified drill restore',
    )
    _require(
        facts.get('restore_manifest') == facts.get('source_manifest'),
        'the recorded restore manifest does not match the source manifest',
    )
    parent_pid = facts.get('parent_pid')
    _require(isinstance(parent_pid, int), 'the drill facts have no parent process identity')

    _forbid_network()
    _forbid_model_services()
    _require(os.getpid() != parent_pid, 'recovery must run in a fresh process')

    database = str(restore_dir / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    store = DocumentStore(database, str(restore_dir / 'documents'))
    user_store = BusinessUserStore(database, audit_repository=repository)
    evidence: dict[str, Any] = {
        'fresh_process': True,
        'pid': os.getpid(),
        'network_forbidden': True,
        'model_services_forbidden': True,
        'workspace_verified': True,
        'fixture_id': drill_id,
    }
    try:
        lease_expected = facts['lease_replay']
        terminal_expected = facts['terminal_reconcile']

        lease_job = queue.get(lease_expected['job_id'])
        _require(lease_job.status is JobStatus.RUNNING, 'the restored lease job is not running')
        _require(lease_job.lease_expires_at is not None, 'the restored lease job has no expiry')
        _require(
            lease_job.lease_expires_at <= datetime.now(UTC),
            'the restored lease job lease is not expired',
        )
        _require(
            _canonical(lease_job.result) == _canonical(lease_expected['result']),
            'the restored persisted generation result changed',
        )
        _require(
            _sample_ids(repository, lease_expected['task_id']) == lease_expected['sample_ids'],
            'the restored generation samples changed',
        )
        evidence['lease_was_expired'] = True

        # Live authorization against the restored account row: the queued job
        # must resolve a real principal, never the synthetic fixture bypass.
        authorization = authorize_job(lease_job, user_store)
        _require(
            authorization.synthetic_fixture is False,
            'the drill job was authorized as a synthetic fixture instead of a principal',
        )
        _require(
            authorization.actor_user_id == facts['principal']['user_id'],
            'the drill job was authorized for a different principal',
        )
        evidence['live_authorization'] = {
            'actor_user_id': authorization.actor_user_id,
            'principal_user_id': facts['principal']['user_id'],
            'synthetic_fixture': authorization.synthetic_fixture,
            'graph_scope': authorization.graph_scope,
        }

        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=store,
            settings=_worker_settings(),
            worker_id='drill-recovery-worker',
            user_store=user_store,
        )

        processed = asyncio.run(worker.run_once())
        _require(processed is True, 'the fresh worker did not process the recovered job')

        recovered = queue.get(lease_expected['job_id'])
        _require(recovered.status is JobStatus.SUCCEEDED, 'the replayed job did not succeed')
        _require(recovered.attempt == 1, 'the lease replay changed the attempt count')
        _require(recovered.stage == 'review', 'the lease replay changed the final stage')
        _require(recovered.error is None, 'the replayed job recorded an error')
        _require(recovered.domain_reconciled, 'the replayed job was not domain reconciled')
        _require(
            _canonical(recovered.result) == _canonical(lease_expected['result']),
            'the replayed job result changed',
        )
        _require(
            _sample_ids(repository, lease_expected['task_id']) == lease_expected['sample_ids'],
            'the lease replay duplicated or dropped generation samples',
        )
        task = repository.get_task(UUID(lease_expected['task_id']))
        _require(task is not None, 'the replayed generation task is missing')
        _require(task.status is TaskStatus.REVIEW, 'the replayed task is not in review')
        _require(task.progress == 90, 'the replayed task progress changed')
        events = queue.list_events(lease_expected['job_id'])
        event_types = [event.event_type for event in events]
        _require(
            event_types.count('lease_reclaimed') == 1,
            'the lease replay did not record exactly one lease_reclaimed event',
        )
        _require(event_types[-1] == 'succeeded', 'the lease replay did not end in success')
        _require(
            {'failed', 'cancelled', 'retry_scheduled'}.isdisjoint(event_types),
            'the lease replay recorded a failure, cancellation or retry',
        )
        evidence['lease_replay'] = {
            'job_id': lease_expected['job_id'],
            'status': recovered.status.value,
            'attempt': recovered.attempt,
            'stage': recovered.stage,
            'sample_ids': lease_expected['sample_ids'],
            'lease_reclaimed_events': event_types.count('lease_reclaimed'),
        }

        terminal = queue.get(terminal_expected['job_id'])
        _require(terminal.status is JobStatus.SUCCEEDED, 'the terminal drill job changed status')
        _require(terminal.domain_reconciled, 'the terminal drill job was not reconciled')
        _require(
            _canonical(terminal.result) == _canonical(terminal_expected['result']),
            'the terminal drill job result changed',
        )
        _require(
            _sample_ids(repository, terminal_expected['task_id'])
            == terminal_expected['sample_ids'],
            'the terminal reconciliation duplicated or dropped samples',
        )
        evidence['terminal_reconcile'] = {
            'job_id': terminal_expected['job_id'],
            'status': terminal.status.value,
            'domain_reconciled': terminal.domain_reconciled,
            'sample_ids': terminal_expected['sample_ids'],
        }

        _require(
            queue.claim_next('drill-duplicate-worker') is None,
            'a duplicate worker could still claim recovered work',
        )
        _require(
            asyncio.run(worker.run_once()) is False,
            'a second replay still processed work',
        )
        evidence['duplicate_claim'] = False
        evidence['second_run_processed'] = False

        # Fail-closed controls: with the restored UserStore configured, a
        # revoked principal and a job without an actor identity must be denied,
        # never fall back to the synthetic fixture bypass.
        principal_id = facts['principal']['user_id']
        _require(
            user_store.update_user(principal_id, {'is_active': False}) is not None,
            'could not revoke the drill principal',
        )
        revoked_job = queue.enqueue(
            'dataset_generation',
            {
                'actor_user_id': principal_id,
                'graph_scope': 'drill-graph-lease',
                'corpus_ids': [DRILL_CORPUS_ID],
            },
            max_attempts=1,
        )
        missing_actor_job = queue.enqueue(
            'dataset_generation',
            {'graph_scope': 'drill-graph-lease', 'corpus_ids': [DRILL_CORPUS_ID]},
            max_attempts=1,
        )
        for _ in range(2):
            _require(
                asyncio.run(worker.run_once()) is True,
                'the fail-closed worker did not process a synthetic job',
            )

        def authorization_reasons(job_id: Any) -> list[str]:
            return [
                str((event.detail or {}).get('reason'))
                for event in queue.list_events(job_id)
                if event.event_type == 'authorization_revoked'
            ]

        _require(
            queue.get(revoked_job.job_id).status is JobStatus.CANCELLED,
            'a revoked principal could still execute a queued job',
        )
        _require(
            queue.get(missing_actor_job.job_id).status is JobStatus.CANCELLED,
            'a job without an actor identity could still execute',
        )
        _require(
            authorization_reasons(revoked_job.job_id) == ['account_inactive'],
            'the revoked principal was not denied for an inactive account',
        )
        _require(
            authorization_reasons(missing_actor_job.job_id) == ['missing_actor_identity'],
            'the missing actor identity was not denied',
        )
        evidence['fail_closed'] = {
            'revoked_principal': 'account_inactive',
            'missing_actor': 'missing_actor_identity',
        }

        _verify_document(store, facts['document'])
        evidence['document_original_matches'] = True
        evidence['retention_archive'] = _verify_retention(
            repository, restore_dir / 'business-retention-archive', facts['retention']
        )
        _verify_ingestion(
            restore_dir / 'business.db.graphiti-ingestion.sqlite3', facts['ingestion']
        )
        evidence['ingestion_witness_matches'] = True
    finally:
        store.close()
        repository.close()
        queue.close()

    with evidence_path.open('x') as output:
        output.write(json.dumps(evidence, indent=2, sort_keys=True) + '\n')


def _recovery_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment['GRAPHITI_TELEMETRY_ENABLED'] = 'false'
    existing = [entry for entry in environment.get('PYTHONPATH', '').split(os.pathsep) if entry]
    environment['PYTHONPATH'] = os.pathsep.join(
        dict.fromkeys([str(REPO_ROOT), str(SERVER_ROOT), *existing])
    )
    return environment


def run_recovery_subprocess(
    restore_dir: Path, facts_path: Path, evidence_path: Path
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        '_recover',
        '--restore-dir',
        str(restore_dir),
        '--facts',
        str(facts_path),
        '--evidence',
        str(evidence_path),
    ]
    completed = subprocess.run(
        command,
        env=_recovery_environment(),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise DrillError(f'recovery subprocess failed: {detail[-4000:]}')
    return json.loads(evidence_path.read_text())


def run_drill(work_root: Path | None = None, *, keep: bool = False) -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix=DRILL_WORK_PREFIX, dir=work_root))
    source = root / SOURCE_DIRECTORY_NAME
    backup = root / BACKUP_DIRECTORY_NAME
    restore = root / RESTORE_DIRECTORY_NAME
    try:
        facts = _seed_source(source)
        source_manifest = _tree_manifest(source)

        archive_path = create_snapshot(source, backup)
        restore_snapshot(archive_path, restore, expected_manifest=source_manifest)
        restored = verify_restored_tree(source, restore)

        # Record the fixture identity and both verified manifests only after the
        # restore matched the source, so the recovery phase can re-prove it.
        facts['schema_version'] = DRILL_SCHEMA_VERSION
        facts['drill_id'] = uuid4().hex
        facts['source_manifest'] = source_manifest
        facts['restore_manifest'] = _tree_manifest(restore)
        facts_path = root / FACTS_FILE_NAME
        facts_path.write_text(json.dumps(facts, indent=2, sort_keys=True) + '\n')

        evidence_path = root / EVIDENCE_FILE_NAME
        recovery = run_recovery_subprocess(restore, facts_path, evidence_path)

        _require(
            _tree_manifest(source) == source_manifest,
            'the source tree changed during snapshot, restore or recovery',
        )
        summary = {
            'status': 'passed',
            'drill': DRILL_NAME,
            'generated_at': datetime.now(UTC).isoformat(),
            'snapshot_archive': archive_path.name,
            'snapshot_verified': True,
            'restored': restored,
            'source_unchanged': True,
            'recovery': recovery,
            'work_root': str(root) if keep else None,
        }
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    return summary


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'command',
        nargs='?',
        default='run',
        choices=('run', '_recover'),
        help='run the drill (default) or execute the internal recovery phase',
    )
    parser.add_argument('--work-root', type=Path, help='existing directory for the drill workspace')
    parser.add_argument('--keep', action='store_true', help='keep the drill workspace')
    parser.add_argument('--json-out', type=Path, help='write the evidence summary to this file')
    parser.add_argument('--restore-dir', type=Path, help='internal: restored business data root')
    parser.add_argument('--facts', type=Path, help='internal: drill facts file')
    parser.add_argument('--evidence', type=Path, help='internal: recovery evidence output file')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.command == '_recover':
            if args.restore_dir is None or args.facts is None or args.evidence is None:
                raise DrillError('_recover requires --restore-dir, --facts and --evidence')
            _recover(args.restore_dir, args.facts, args.evidence)
            return 0
        if args.work_root is not None and not args.work_root.is_dir():
            raise DrillError(f'work root is not a directory: {args.work_root}')
        summary = run_drill(args.work_root, keep=args.keep)
    except DrillError as error:
        print(f'recovery drill failed: {error}', file=sys.stderr)
        return 1
    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.write_text(payload + '\n')
    print(payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
