from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import pytest_asyncio
from business_core.documents import DocumentChunk, PageContent, SourceLocator
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

import graph_service.business_app as business_app_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import get_document_store
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.models import ScenarioTemplateCreate, utc_now
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.source_deletion import (
    DELETION_DOCUMENT_CONFLICT_ERROR,
    DELETION_REQUEST_CONFLICT_ERROR,
    DELETION_REQUEST_MAX_REASON_LENGTH,
    DOCUMENT_DELETION_REQUEST_TABLE,
    STALE_DOCUMENT_SOURCE_ERROR,
    DocumentDeletionConflictError,
    DocumentDeletionError,
    DocumentDeletionSourceStaleError,
    create_document_deletion_request,
    current_source_snapshot,
    ensure_source_deletion_schema,
    read_document_deletion_request,
    read_document_deletion_view,
    source_intake_summary,
)
from graph_service.business.source_deletion_router import (
    INVALID_DELETION_REQUEST_DETAIL,
    DocumentDeletionRequestCreate,
)
from graph_service.business.source_policy import (
    ensure_source_policy_schema,
    get_source_export_policy,
    set_source_export_policy,
)
from graph_service.business_app import app

ADMIN_PASSWORD = 'deletion-test-password-123'


def _save_document(
    store: DocumentStore,
    *,
    document_id: str = 'document-a',
    corpus_id: str = 'corpus-a',
    group_id: str = 'graph-a',
    page_count: int = 1,
    chunk_count: int = 1,
) -> StoredDocument:
    pages = [
        PageContent(
            document_id=document_id,
            page_number=number,
            text=f'Synthetic source text for {document_id} page {number}.',
        )
        for number in range(1, page_count + 1)
    ]
    chunks = [
        DocumentChunk(
            chunk_id=f'{corpus_id}:{document_id}:{sequence}',
            document_id=document_id,
            corpus_id=corpus_id,
            group_id=group_id,
            text=f'Synthetic chunk {sequence} for {document_id}.',
            page_start=1,
            page_end=1,
            source_locators=(SourceLocator(kind='pdf_page', page_start=1, page_end=1),),
            sequence=sequence,
            text_sha256=hashlib.sha256(
                f'Synthetic chunk {sequence} for {document_id}.'.encode()
            ).hexdigest(),
            parser_version='parser-v1',
        )
        for sequence in range(chunk_count)
    ]
    document = StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=f'{document_id}.md',
        file_name=f'{document_id}.md',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        title=f'Title for {document_id}',
        authorization_note='Synthetic authorization note.',
        parser_version='parser-v1',
        page_count=page_count,
        status='parsed',
        pages=pages,
        chunks=chunks,
    )
    saved, created = store.save(document)
    assert created
    return saved


def _audit_rows(repository: BusinessRepository, action: str | None = None) -> list[sqlite3.Row]:
    if action is None:
        return repository._connection.execute(
            'SELECT * FROM audit_events ORDER BY event_id'
        ).fetchall()
    return repository._connection.execute(
        'SELECT * FROM audit_events WHERE action = ? ORDER BY event_id', (action,)
    ).fetchall()


def _request_rows(repository: BusinessRepository) -> list[sqlite3.Row]:
    return repository._connection.execute(
        f'SELECT * FROM {DOCUMENT_DELETION_REQUEST_TABLE} ORDER BY created_at, request_id'
    ).fetchall()


def test_fresh_and_legacy_database_initialization_is_exact_and_idempotent(tmp_path):
    fresh_path = str(tmp_path / 'fresh.db')
    fresh = BusinessRepository(fresh_path)
    try:
        ensure_source_deletion_schema(fresh)
        ensure_source_deletion_schema(fresh)
        tables = {
            row['name']
            for row in fresh._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert DOCUMENT_DELETION_REQUEST_TABLE in tables
        assert _request_rows(fresh) == []
        assert fresh._connection.in_transaction is False
    finally:
        fresh.close()

    legacy_path = str(tmp_path / 'legacy.db')
    legacy = BusinessRepository(legacy_path)
    documents = DocumentStore(legacy_path, str(tmp_path / 'documents'))
    try:
        template = legacy.create_template(ScenarioTemplateCreate(name='Existing template'))
        ensure_source_policy_schema(legacy)
        set_source_export_policy(
            legacy,
            'document-a',
            export_enabled=False,
            reason='Existing rights hold',
            actor='existing-admin',
        )
        document = _save_document(documents)
        before_tables = {
            row['name']
            for row in legacy._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        before_migrations = legacy._connection.execute(
            'SELECT version, applied_at FROM schema_migrations ORDER BY version'
        ).fetchall()
        assert DOCUMENT_DELETION_REQUEST_TABLE not in before_tables

        # A read on a legacy database must not create or migrate anything.
        assert (
            read_document_deletion_request(
                legacy,
                document,
                current_source_snapshot_sha256=current_source_snapshot(
                    document, document_id=document.document_id
                ),
            )
            is None
        )
        after_read_tables = {
            row['name']
            for row in legacy._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert after_read_tables == before_tables

        ensure_source_deletion_schema(legacy)
        assert (
            legacy._connection.execute(
                'SELECT version, applied_at FROM schema_migrations ORDER BY version'
            ).fetchall()
            == before_migrations
        )
        assert legacy.get_template(template.template_id) is not None
        policy = get_source_export_policy(legacy, 'document-a')
        assert policy.export_enabled is False
        assert policy.reason == 'Existing rights hold'
        assert documents.get(document.document_id) is not None
        assert _request_rows(legacy) == []
    finally:
        documents.close()
        legacy.close()


def _document_row(repository: BusinessRepository, document_id: str) -> tuple:
    row = repository._connection.execute(
        'SELECT document_id, corpus_id, group_id, file_sha256, payload, created_at '
        'FROM business_documents WHERE document_id = ?',
        (document_id,),
    ).fetchone()
    assert row is not None
    return tuple(row)


def test_request_records_receipt_and_exact_retry_replays_single_audit(tmp_path):
    database_path = str(tmp_path / 'requests.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        intake = source_intake_summary(document)
        assert intake.page_count == 1
        assert intake.source_block_count == len(document.source_blocks)
        assert intake.chunk_count == 1
        before_document = _document_row(repository, document.document_id)

        receipt, created = create_document_deletion_request(
            repository,
            document_id=document.document_id,
            expected_source_snapshot_sha256=snapshot,
            reason='  Rights holder asked for processed copies to be removed.  ',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
        )
        assert created is True
        assert receipt.document_id == document.document_id
        assert receipt.status == 'pending'
        assert receipt.requested_by_user_id == 'user-admin-1'
        assert receipt.source_snapshot_sha256 == snapshot
        assert receipt.page_count == intake.page_count
        assert receipt.source_block_count == intake.source_block_count
        assert receipt.chunk_count == intake.chunk_count
        assert receipt.downstream_impact == 'unassessed'

        replay, created = create_document_deletion_request(
            repository,
            document_id=document.document_id,
            expected_source_snapshot_sha256=snapshot,
            reason='Rights holder asked for processed copies to be removed.',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
        )
        assert created is False
        assert replay == receipt

        with pytest.raises(DocumentDeletionConflictError, match=DELETION_REQUEST_CONFLICT_ERROR):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='A different reason for the same source.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )
        with pytest.raises(DocumentDeletionConflictError, match=DELETION_REQUEST_CONFLICT_ERROR):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='Rights holder asked for processed copies to be removed.',
                requested_by='other-admin',
                requested_by_user_id='user-admin-2',
            )
        with pytest.raises(DocumentDeletionSourceStaleError, match=STALE_DOCUMENT_SOURCE_ERROR):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256='a' * 64,
                reason='Stale source submission.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )

        rows = _request_rows(repository)
        assert len(rows) == 1
        assert rows[0]['reason'] == 'Rights holder asked for processed copies to be removed.'
        assert rows[0]['reason_sha256'] == hashlib.sha256(rows[0]['reason'].encode()).hexdigest()
        audits = _audit_rows(repository, 'document_deletion_requested')
        assert len(audits) == 1
        details = json.loads(audits[0]['details_json'])
        assert details['source_snapshot_sha256'] == snapshot
        assert details['reason_sha256'] == rows[0]['reason_sha256']
        assert details['reason_length'] == len(rows[0]['reason'])
        assert 'reason' not in details
        assert rows[0]['reason'] not in audits[0]['details_json']
        assert _document_row(repository, document.document_id) == before_document
    finally:
        documents.close()
        repository.close()


def test_stale_ocr_and_chunk_snapshots_are_rejected_without_writes(tmp_path):
    database_path = str(tmp_path / 'stale.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        original_snapshot = current_source_snapshot(document, document_id=document.document_id)

        chunk = document.chunks[0]
        changed_chunk = chunk.model_copy(
            update={
                'text': 'Changed chunk text.',
                'text_sha256': hashlib.sha256(b'Changed chunk text.').hexdigest(),
            }
        )
        documents.update(
            document.model_copy(update={'chunks': [changed_chunk, *document.chunks[1:]]})
        )
        with pytest.raises(DocumentDeletionSourceStaleError, match=STALE_DOCUMENT_SOURCE_ERROR):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=original_snapshot,
                reason='Request anchored to the pre-chunk source.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []

        updated = documents.get(document.document_id)
        assert updated is not None
        current_page = updated.pages[0]
        changed_page = current_page.model_copy(
            update={'text': 'Changed OCR text after the preview.', 'ocr_status': 'completed'}
        )
        documents.update_page(
            document_id=updated.document_id,
            expected_page=current_page,
            page=changed_page,
        )
        with pytest.raises(DocumentDeletionSourceStaleError, match=STALE_DOCUMENT_SOURCE_ERROR):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=original_snapshot,
                reason='Request anchored to the pre-OCR source.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []

        refreshed = documents.get(document.document_id)
        assert refreshed is not None
        current = current_source_snapshot(refreshed, document_id=document.document_id)
        receipt, created = create_document_deletion_request(
            repository,
            document_id=document.document_id,
            expected_source_snapshot_sha256=current,
            reason='Request anchored to the refreshed source.',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
        )
        assert created is True
        assert receipt.source_snapshot_sha256 == current
        assert len(_request_rows(repository)) == 1
    finally:
        documents.close()
        repository.close()


def test_persisted_document_identity_conflict_returns_fixed_conflict(tmp_path):
    database_path = str(tmp_path / 'identity.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        repository._connection.execute(
            'UPDATE business_documents SET corpus_id = ? WHERE document_id = ?',
            ('corpus-tampered', document.document_id),
        )
        repository._connection.commit()

        with pytest.raises(DocumentDeletionConflictError) as conflict:
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='Should not persist against a conflicting row.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )
        assert 'corpus-tampered' not in str(conflict.value)
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []
        assert repository._connection.in_transaction is False
    finally:
        documents.close()
        repository.close()


def test_authorize_callback_runs_on_the_persisted_row_before_writing(tmp_path):
    database_path = str(tmp_path / 'authorize.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        seen = []

        def reject(persisted: StoredDocument) -> None:
            seen.append((persisted.document_id, persisted.corpus_id, persisted.group_id))
            raise RuntimeError('scope rejected')

        with pytest.raises(RuntimeError, match='scope rejected'):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='Rejected by the scope callback.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
                authorize=reject,
            )
        assert seen == [(document.document_id, document.corpus_id, document.group_id)]
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []
        assert repository._connection.in_transaction is False

        allowed = []
        receipt, created = create_document_deletion_request(
            repository,
            document_id=document.document_id,
            expected_source_snapshot_sha256=snapshot,
            reason='Allowed by the scope callback.',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
            authorize=allowed.append,
        )
        assert created is True
        assert receipt.source_snapshot_sha256 == snapshot
        assert [item.document_id for item in allowed] == [document.document_id]
        assert len(_request_rows(repository)) == 1
    finally:
        documents.close()
        repository.close()


def test_concurrent_identical_requests_and_restart_replay_one_receipt(tmp_path):
    database_path = str(tmp_path / 'concurrent.db')
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    first = BusinessRepository(database_path)
    second = BusinessRepository(database_path)
    try:
        ensure_source_deletion_schema(first)
        document = _save_document(documents)
        document_id = document.document_id
        snapshot = current_source_snapshot(document, document_id=document_id)

        def submit(repository: BusinessRepository):
            return create_document_deletion_request(
                repository,
                document_id=document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='Concurrent identical rights request.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, (first, second)))
        receipts = [receipt for receipt, _ in results]
        assert [created for _, created in results].count(True) == 1
        assert [created for _, created in results].count(False) == 1
        assert receipts[0] == receipts[1]
        assert len(_request_rows(first)) == 1
        assert len(_audit_rows(first, 'document_deletion_requested')) == 1
    finally:
        second.close()
        first.close()

    restarted = BusinessRepository(database_path)
    restarted_documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(restarted)
        document = restarted_documents.get('document-a')
        assert document is not None
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        receipt, created = create_document_deletion_request(
            restarted,
            document_id=document.document_id,
            expected_source_snapshot_sha256=snapshot,
            reason='Concurrent identical rights request.',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
        )
        assert created is False
        assert receipt.request_id == receipts[0].request_id
        assert len(_request_rows(restarted)) == 1
        assert len(_audit_rows(restarted, 'document_deletion_requested')) == 1
    finally:
        restarted_documents.close()
        restarted.close()


def test_audit_failure_rolls_back_the_request_row(tmp_path):
    database_path = str(tmp_path / 'audit-rollback.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        before_document = _document_row(repository, document.document_id)
        repository._connection.execute(
            """CREATE TRIGGER inject_audit_failure
               BEFORE INSERT ON audit_events
               BEGIN
                   SELECT RAISE(ABORT, 'injected audit failure');
               END"""
        )
        repository._connection.commit()

        with pytest.raises(sqlite3.IntegrityError, match='injected audit failure'):
            create_document_deletion_request(
                repository,
                document_id=document.document_id,
                expected_source_snapshot_sha256=snapshot,
                reason='This request must roll back with its audit.',
                requested_by='deletion-admin',
                requested_by_user_id='user-admin-1',
            )

        assert repository._connection.in_transaction is False
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []
        assert _document_row(repository, document.document_id) == before_document
    finally:
        documents.close()
        repository.close()


def test_request_only_appends_intake_and_audit_without_touching_existing_state(tmp_path):
    database_path = str(tmp_path / 'no-side-effects.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database_path)
    try:
        ensure_source_deletion_schema(repository)
        ensure_source_policy_schema(repository)
        document = _save_document(documents)
        original_path = documents.storage_path / document.storage_key
        original_path.write_bytes(b'%PDF-1.4 synthetic original bytes')
        set_source_export_policy(
            repository,
            document.document_id,
            export_enabled=False,
            reason='Existing source hold',
            actor='existing-admin',
        )
        now = utc_now().isoformat()
        repository._connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content, archived_at) '
            'VALUES (?, ?, ?, ?, ?)',
            ('export-1', now, json.dumps({'source_document_ids': ['document-a']}), b'archive', now),
        )
        repository._connection.execute(
            'INSERT INTO business_retention_archives '
            '(archive_id, kind, cutoff, path, sha256, row_count, created_at, restored_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, NULL)',
            ('archive-1', 'exports', now, '/tmp/archive.jsonl', 'b' * 64, 1, now),
        )
        repository._connection.execute(
            'INSERT INTO graph_relation_endpoint_corrections '
            '(graph_scope, edge_uuid, revision, action, endpoint, '
            'original_source_node_uuid, original_target_node_uuid, source_node_uuid, '
            'target_node_uuid, raw_evidence_sha256, actor, reason, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                'graph-a',
                'edge-1',
                1,
                'merge',
                'source',
                'node-a',
                'node-b',
                'node-c',
                'node-b',
                'c' * 64,
                'reviewer-1',
                'Existing correction',
                now,
            ),
        )
        repository._connection.commit()
        job = queue.enqueue(
            'document_ingest',
            {'document_id': document.document_id, 'graph_scope': 'graph-a'},
            resource_key=f'document-ingest:{document.document_id}',
        )

        def snapshot() -> dict[str, object]:
            return {
                'document': _document_row(repository, document.document_id),
                'original': original_path.read_bytes(),
                'policy': tuple(
                    repository._connection.execute(
                        'SELECT * FROM source_export_policies WHERE document_id = ?',
                        (document.document_id,),
                    ).fetchone()
                ),
                'export': tuple(
                    repository._connection.execute(
                        'SELECT export_id, created_at, payload, content, archived_at '
                        'FROM dataset_exports WHERE export_id = ?',
                        ('export-1',),
                    ).fetchone()
                ),
                'archive': tuple(
                    repository._connection.execute(
                        'SELECT * FROM business_retention_archives WHERE archive_id = ?',
                        ('archive-1',),
                    ).fetchone()
                ),
                'correction': tuple(
                    repository._connection.execute(
                        'SELECT * FROM graph_relation_endpoint_corrections'
                    ).fetchone()
                ),
                'job': tuple(
                    repository._connection.execute(
                        'SELECT * FROM business_jobs WHERE job_id = ?', (str(job.job_id),)
                    ).fetchone()
                ),
                'model_admissions': repository._connection.execute(
                    'SELECT COUNT(*) FROM business_model_call_admissions'
                ).fetchone()[0],
                'extraction_profiles': repository._connection.execute(
                    'SELECT COUNT(*) FROM business_graph_extraction_profiles'
                ).fetchone()[0],
            }

        before = snapshot()
        receipt, created = create_document_deletion_request(
            repository,
            document_id=document.document_id,
            expected_source_snapshot_sha256=current_source_snapshot(
                document, document_id=document.document_id
            ),
            reason='Intake-only rights request.',
            requested_by='deletion-admin',
            requested_by_user_id='user-admin-1',
        )
        assert created is True
        assert receipt.status == 'pending'
        assert snapshot() == before
        assert len(_request_rows(repository)) == 1
        assert len(_audit_rows(repository, 'document_deletion_requested')) == 1
    finally:
        queue.close()
        documents.close()
        repository.close()


@asynccontextmanager
async def _business_client(
    tmp_path, monkeypatch, *, initialize_deletion_schema: bool, split_document_store: bool = False
) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'api-deletion.db')
    repository = BusinessRepository(database_path)
    if initialize_deletion_schema:
        ensure_source_deletion_schema(repository)
    documents = DocumentStore(
        str(tmp_path / 'api-separate-documents.db') if split_document_store else database_path,
        str(tmp_path / 'api-documents'),
    )
    users = BusinessUserStore(database_path, audit_repository=repository)
    document = _save_document(documents)

    def add_user(username: str, roles: list[str], corpus_ids=None, graph_scopes=None):
        user = users.create_user(
            username=username,
            password=ADMIN_PASSWORD,
            roles=roles,
            corpus_ids=set(corpus_ids) if corpus_ids is not None else None,
            graph_scopes=set(graph_scopes) if graph_scopes is not None else None,
        )
        session = users.create_session(username, ADMIN_PASSWORD)
        assert session is not None
        return user, {'Authorization': f'Bearer {session[0]}'}

    admin, admin_headers = add_user('deletion-admin', ['system_admin'])
    data_admin, data_admin_headers = add_user('deletion-data-admin', ['data_admin'])
    preparer, preparer_headers = add_user(
        'deletion-preparer',
        ['data_preparer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    reviewer, reviewer_headers = add_user(
        'deletion-reviewer',
        ['reviewer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    read_only, read_only_headers = add_user(
        'deletion-reader',
        ['read_only'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    _, wrong_corpus_headers = add_user(
        'deletion-wrong-corpus',
        ['data_preparer'],
        corpus_ids={'corpus-b'},
        graph_scopes={'graph-a'},
    )
    _, wrong_graph_headers = add_user(
        'deletion-wrong-graph',
        ['data_preparer'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-b'},
    )

    overrides = {
        get_business_user_store: lambda: users,
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://deletion.test'
        ) as client:
            yield SimpleNamespace(
                client=client,
                repository=repository,
                documents=documents,
                users=users,
                document=document,
                admin=admin,
                admin_headers=admin_headers,
                data_admin=data_admin,
                data_admin_headers=data_admin_headers,
                preparer=preparer,
                preparer_headers=preparer_headers,
                reviewer=reviewer,
                reviewer_headers=reviewer_headers,
                read_only=read_only,
                read_only_headers=read_only_headers,
                wrong_corpus_headers=wrong_corpus_headers,
                wrong_graph_headers=wrong_graph_headers,
            )
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        users.close()
        documents.close()
        repository.close()


@pytest_asyncio.fixture
async def deletion_harness(tmp_path, monkeypatch) -> AsyncIterator[SimpleNamespace]:
    async with _business_client(tmp_path, monkeypatch, initialize_deletion_schema=True) as harness:
        yield harness


@pytest_asyncio.fixture
async def legacy_deletion_harness(tmp_path, monkeypatch) -> AsyncIterator[SimpleNamespace]:
    async with _business_client(tmp_path, monkeypatch, initialize_deletion_schema=False) as harness:
        yield harness


@pytest_asyncio.fixture
async def split_deletion_harness(tmp_path, monkeypatch) -> AsyncIterator[SimpleNamespace]:
    async with _business_client(
        tmp_path, monkeypatch, initialize_deletion_schema=True, split_document_store=True
    ) as harness:
        yield harness


def _deletion_url(document_id: str) -> str:
    return f'/api/v1/documents/{document_id}/deletion-request'


@pytest.mark.asyncio
async def test_deletion_api_requires_authentication_roles_and_document_scope(deletion_harness):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)

    assert (await harness.client.get(url)).status_code == 401
    assert (
        await harness.client.post(url, json={'source_snapshot_sha256': 'a' * 64, 'reason': 'x'})
    ).status_code == 401

    for headers in (
        harness.preparer_headers,
        harness.reviewer_headers,
        harness.read_only_headers,
    ):
        response = await harness.client.get(url, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()['request'] is None
    assert (await harness.client.get(url, headers=harness.wrong_corpus_headers)).status_code == 403
    assert (await harness.client.get(url, headers=harness.wrong_graph_headers)).status_code == 403
    assert (
        await harness.client.get(_deletion_url('missing-document'), headers=harness.admin_headers)
    ).status_code == 404

    view = await harness.client.get(url, headers=harness.admin_headers)
    assert view.status_code == 200
    snapshot = view.json()['current_source_snapshot_sha256']
    assert len(snapshot) == 64
    summary = view.json()['source_summary']
    payload = {'source_snapshot_sha256': snapshot, 'reason': 'Rights request'}

    for headers in (
        harness.preparer_headers,
        harness.reviewer_headers,
        harness.read_only_headers,
    ):
        response = await harness.client.post(url, json=payload, headers=headers)
        assert response.status_code == 403, response.text

    created = await harness.client.post(url, json=payload, headers=harness.data_admin_headers)
    assert created.status_code == 201, created.text
    receipt = created.json()
    assert receipt['requested_by_user_id'] == harness.data_admin['user_id']
    assert (
        summary
        == {
            'page_count': len(harness.document.pages),
            'source_block_count': len(harness.document.source_blocks),
            'chunk_count': len(harness.document.chunks),
        }
        == {field: receipt[field] for field in summary}
    )

    replay = await harness.client.post(url, json=payload, headers=harness.data_admin_headers)
    assert replay.status_code == 200, replay.text
    assert replay.json() == receipt

    conflicting = await harness.client.post(
        url,
        json={'source_snapshot_sha256': snapshot, 'reason': 'Different reason'},
        headers=harness.data_admin_headers,
    )
    assert conflicting.status_code == 409, conflicting.text
    assert conflicting.json()['detail'] == DELETION_REQUEST_CONFLICT_ERROR

    stale = await harness.client.post(
        url,
        json={'source_snapshot_sha256': 'a' * 64, 'reason': 'Rights request'},
        headers=harness.admin_headers,
    )
    assert stale.status_code == 409, stale.text
    assert stale.json()['detail'] == STALE_DOCUMENT_SOURCE_ERROR

    invalid = await harness.client.post(
        url,
        json={'source_snapshot_sha256': snapshot, 'reason': '   '},
        headers=harness.admin_headers,
    )
    assert invalid.status_code == 422

    reader_view = await harness.client.get(url, headers=harness.reviewer_headers)
    assert reader_view.status_code == 200
    body = reader_view.json()
    assert body['current_source_snapshot_sha256'] is None
    assert body['request']['source_matches_current'] is True
    assert body['request']['status'] == 'pending'
    assert body['request']['downstream_impact'] == 'unassessed'
    serialized = json.dumps(body)
    assert 'Different reason' not in serialized
    assert 'Rights request' not in serialized
    assert harness.data_admin['username'] not in serialized
    assert harness.data_admin['user_id'] not in serialized


@pytest.mark.asyncio
async def test_legacy_database_get_is_read_only_and_post_creates_intake(
    legacy_deletion_harness,
):
    harness = legacy_deletion_harness
    url = _deletion_url(harness.document.document_id)
    assert (
        harness.repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (DOCUMENT_DELETION_REQUEST_TABLE,),
        ).fetchone()
        is None
    )

    response = await harness.client.get(url, headers=harness.read_only_headers)
    assert response.status_code == 200, response.text
    assert response.json()['request'] is None
    assert (
        harness.repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (DOCUMENT_DELETION_REQUEST_TABLE,),
        ).fetchone()
        is None
    )

    view = await harness.client.get(url, headers=harness.admin_headers)
    snapshot = view.json()['current_source_snapshot_sha256']
    created = await harness.client.post(
        url,
        json={'source_snapshot_sha256': snapshot, 'reason': 'Legacy database intake.'},
        headers=harness.admin_headers,
    )
    assert created.status_code == 201, created.text
    assert len(_request_rows(harness.repository)) == 1


@pytest.mark.asyncio
async def test_mismatched_pending_request_is_reported_and_cannot_be_overwritten(
    deletion_harness,
):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    view = await harness.client.get(url, headers=harness.admin_headers)
    snapshot = view.json()['current_source_snapshot_sha256']
    created = await harness.client.post(
        url,
        json={'source_snapshot_sha256': snapshot, 'reason': 'Original intake.'},
        headers=harness.admin_headers,
    )
    assert created.status_code == 201, created.text

    page = harness.document.pages[0]
    harness.documents.update_page(
        document_id=harness.document.document_id,
        expected_page=page,
        page=page.model_copy(
            update={'text': 'Source changed after intake.', 'ocr_status': 'completed'}
        ),
    )

    mismatched = await harness.client.get(url, headers=harness.reviewer_headers)
    assert mismatched.status_code == 200
    assert mismatched.json()['request']['source_matches_current'] is False

    current = await harness.client.get(url, headers=harness.admin_headers)
    current_snapshot = current.json()['current_source_snapshot_sha256']
    assert current_snapshot != snapshot
    conflict = await harness.client.post(
        url,
        json={'source_snapshot_sha256': current_snapshot, 'reason': 'Original intake.'},
        headers=harness.admin_headers,
    )
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()['detail'] == DELETION_REQUEST_CONFLICT_ERROR
    assert len(_request_rows(harness.repository)) == 1
    assert len(_audit_rows(harness.repository, 'document_deletion_requested')) == 1


def test_request_reason_length_is_bounded_at_the_contract():
    assert DELETION_REQUEST_MAX_REASON_LENGTH == 2_000


def test_contract_trims_before_the_reason_limit_and_rejects_nul():
    snapshot = 'a' * 64
    accepted = DocumentDeletionRequestCreate(
        source_snapshot_sha256=snapshot,
        reason=f'  {"x" * DELETION_REQUEST_MAX_REASON_LENGTH}  ',
    )
    assert accepted.reason == 'x' * DELETION_REQUEST_MAX_REASON_LENGTH
    for reason in (
        f'  {"x" * (DELETION_REQUEST_MAX_REASON_LENGTH + 1)}  ',
        'Rights\u0000holder',
        'Rights\ud800holder',
        '   ',
    ):
        with pytest.raises(ValidationError):
            DocumentDeletionRequestCreate(source_snapshot_sha256=snapshot, reason=reason)


def test_store_boundary_rejects_invalid_reason_without_writing(tmp_path):
    database_path = str(tmp_path / 'nul-reason.db')
    repository = BusinessRepository(database_path)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    try:
        ensure_source_deletion_schema(repository)
        document = _save_document(documents)
        snapshot = current_source_snapshot(document, document_id=document.document_id)
        for reason, message in (('Rights\u0000holder', 'NUL'), ('Rights\ud800holder', 'Unicode')):
            with pytest.raises(DocumentDeletionError, match=message):
                create_document_deletion_request(
                    repository,
                    document_id=document.document_id,
                    expected_source_snapshot_sha256=snapshot,
                    reason=reason,
                    requested_by='deletion-admin',
                    requested_by_user_id='user-admin-1',
                )
        assert _request_rows(repository) == []
        assert _audit_rows(repository) == []
    finally:
        documents.close()
        repository.close()


@pytest.mark.asyncio
async def test_padded_reason_is_trimmed_before_storage_and_audit(deletion_harness):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    view = await harness.client.get(url, headers=harness.admin_headers)
    snapshot = view.json()['current_source_snapshot_sha256']
    expected_reason = 'x' * DELETION_REQUEST_MAX_REASON_LENGTH

    created = await harness.client.post(
        url,
        json={
            'source_snapshot_sha256': snapshot,
            'reason': f'  {expected_reason}  ',
        },
        headers=harness.admin_headers,
    )
    assert created.status_code == 201, created.text
    rows = _request_rows(harness.repository)
    assert len(rows) == 1
    assert rows[0]['reason'] == expected_reason
    audits = _audit_rows(harness.repository, 'document_deletion_requested')
    assert len(audits) == 1
    details = json.loads(audits[0]['details_json'])
    assert details['reason_length'] == DELETION_REQUEST_MAX_REASON_LENGTH
    assert details['reason_sha256'] == hashlib.sha256(expected_reason.encode()).hexdigest()
    # One domain audit; the routine request audit is a separate middleware row.
    assert details['request_id'] == rows[0]['request_id']
    assert expected_reason not in audits[0]['details_json']


@pytest.mark.asyncio
async def test_invalid_reason_returns_one_bounded_422_without_echo(deletion_harness):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    view = await harness.client.get(url, headers=harness.admin_headers)
    snapshot = view.json()['current_source_snapshot_sha256']
    long_reason = 'sensitive-reason-' + 'x' * DELETION_REQUEST_MAX_REASON_LENGTH

    for payload in (
        {'source_snapshot_sha256': snapshot, 'reason': '   '},
        {'source_snapshot_sha256': snapshot, 'reason': long_reason},
        {'source_snapshot_sha256': snapshot, 'reason': 'sensitive-reason\u0000tail'},
        {'source_snapshot_sha256': 'not-a-snapshot', 'reason': 'sensitive-reason'},
        {'source_snapshot_sha256': snapshot, 'reason': 'ok', 'extra': 'sensitive-reason'},
    ):
        response = await harness.client.post(url, json=payload, headers=harness.admin_headers)
        assert response.status_code == 422, response.text
        assert response.json() == {'detail': INVALID_DELETION_REQUEST_DETAIL}
        assert 'sensitive-reason' not in response.text

    # Other validation keeps FastAPI's default shape: the fixed body is scoped
    # to the deletion POST only.
    overlong = await harness.client.get(_deletion_url('a' * 201), headers=harness.admin_headers)
    assert overlong.status_code == 422
    assert isinstance(overlong.json()['detail'], list)


@pytest.mark.asyncio
async def test_get_projects_the_persisted_snapshot_not_a_separate_store_read(deletion_harness):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    view = await harness.client.get(url, headers=harness.admin_headers)
    snapshot = view.json()['current_source_snapshot_sha256']
    created = await harness.client.post(
        url,
        json={'source_snapshot_sha256': snapshot, 'reason': 'Original intake.'},
        headers=harness.admin_headers,
    )
    assert created.status_code == 201, created.text

    original = harness.document
    page = original.pages[0]
    harness.documents.update_page(
        document_id=original.document_id,
        expected_page=page,
        page=page.model_copy(
            update={'text': 'Source changed after intake.', 'ocr_status': 'completed'}
        ),
    )
    updated = harness.documents.get(original.document_id)
    assert updated is not None
    expected_snapshot = current_source_snapshot(updated, document_id=updated.document_id)
    # A separate store read still returns the pre-change document. The API
    # must project the shared persisted snapshot instead of mixing the two.
    harness.documents.get = lambda _document_id: original

    mismatched = await harness.client.get(url, headers=harness.reviewer_headers)
    assert mismatched.status_code == 200, mismatched.text
    assert mismatched.json()['request']['source_matches_current'] is False

    current = await harness.client.get(url, headers=harness.admin_headers)
    assert current.status_code == 200, current.text
    assert current.json()['current_source_snapshot_sha256'] == expected_snapshot


@pytest.mark.asyncio
async def test_get_rejects_tampered_persisted_identity_like_post(deletion_harness):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    harness.repository._connection.execute(
        'UPDATE business_documents SET corpus_id = ? WHERE document_id = ?',
        ('corpus-tampered', harness.document.document_id),
    )
    harness.repository._connection.commit()

    response = await harness.client.get(url, headers=harness.admin_headers)
    assert response.status_code == 409, response.text
    assert response.json()['detail'] == DELETION_DOCUMENT_CONFLICT_ERROR
    assert 'corpus-tampered' not in response.text


@pytest.mark.asyncio
async def test_post_route_with_split_document_store_returns_documented_404(split_deletion_harness):
    harness = split_deletion_harness
    url = _deletion_url(harness.document.document_id)
    # The document exists only in the separate document store. The shared
    # business database is authoritative for both GET and POST.
    assert (await harness.client.get(url, headers=harness.admin_headers)).status_code == 404
    response = await harness.client.post(
        url,
        json={'source_snapshot_sha256': 'a' * 64, 'reason': 'Split store intake.'},
        headers=harness.admin_headers,
    )
    assert response.status_code == 404, response.text
    assert response.json() == {'detail': 'document not found'}
    assert _request_rows(harness.repository) == []


@pytest.mark.asyncio
async def test_post_route_with_malformed_shared_payload_returns_sanitized_409(
    deletion_harness,
):
    harness = deletion_harness
    url = _deletion_url(harness.document.document_id)
    harness.repository._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        ('{"document_id": "document-a", "secret": "do-not-echo"}', harness.document.document_id),
    )
    harness.repository._connection.commit()

    response = await harness.client.post(
        url,
        json={'source_snapshot_sha256': 'a' * 64, 'reason': 'Malformed shared payload.'},
        headers=harness.admin_headers,
    )
    assert response.status_code == 409, response.text
    assert response.json() == {'detail': DELETION_DOCUMENT_CONFLICT_ERROR}
    assert 'do-not-echo' not in response.text
    assert _request_rows(harness.repository) == []


def test_split_document_store_has_no_deletion_intake_view(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'shared.db'))
    documents = DocumentStore(str(tmp_path / 'separate.db'), str(tmp_path / 'documents'))
    try:
        document = _save_document(documents)
        # GET and POST both require the persisted document row in the shared
        # business database; a separate document store is explicitly unsupported.
        assert read_document_deletion_view(repository, document.document_id) is None
    finally:
        documents.close()
        repository.close()
