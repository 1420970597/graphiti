"""Document registration uniqueness is scoped to corpus, graph scope, and source digest."""

from __future__ import annotations

import json
import sqlite3
from threading import Barrier, Thread
from typing import Any

import pytest
from business_core.documents import PageContent, build_document_integrity_report

from graph_service.business.document_store import (
    DocumentScopeConflictError,
    DocumentStore,
    StoredDocument,
)

LEGACY_SCHEMA = """
    CREATE TABLE business_documents (
        document_id TEXT PRIMARY KEY,
        corpus_id TEXT NOT NULL,
        group_id TEXT NOT NULL,
        file_sha256 TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(corpus_id, file_sha256)
    )
"""


def _document(
    document_id: str,
    *,
    corpus_id: str = 'books',
    group_id: str = 'graph-a',
    file_sha256: str = 'a' * 64,
    with_integrity_report: bool = False,
) -> StoredDocument:
    pages = [PageContent(document_id=document_id, page_number=1, text='Synthetic page.')]
    document = StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=f'{document_id}.pdf',
        file_name=f'{document_id}.pdf',
        file_sha256=file_sha256,
        parser_version='synthetic-parser-v1',
        page_count=1,
        pages=pages,
        chunks=[],
    )
    if with_integrity_report:
        return document.model_copy(
            update={
                'integrity_report': build_document_integrity_report(
                    1, pages, declared_page_count_verified=False
                )
            }
        )
    return document


@pytest.fixture
def store(tmp_path):
    value = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield value
    value.close()


def test_identical_source_registers_independently_per_graph_scope(store):
    first, created = store.save(_document('doc-a', group_id='graph-a'))
    assert created is True

    second, created = store.save(_document('doc-b', group_id='graph-b'))
    assert created is True
    assert second.document_id == 'doc-b'

    duplicate, created = store.save(_document('doc-c', group_id='graph-a'))
    assert created is False
    assert duplicate.document_id == 'doc-a'

    rows = store._connection.execute(
        'SELECT document_id, group_id FROM business_documents ORDER BY group_id'
    ).fetchall()
    assert [(row['document_id'], row['group_id']) for row in rows] == [
        ('doc-a', 'graph-a'),
        ('doc-b', 'graph-b'),
    ]
    assert store.get('doc-a') is not None
    assert store.get('doc-b') is not None
    assert store.get('doc-c') is None


def test_same_scope_duplicate_returns_stored_document_unchanged(store):
    saved, created = store.save(_document('doc-a'))
    assert created is True

    duplicate, created = store.save(_document('doc-b'))

    assert created is False
    assert duplicate.document_id == saved.document_id
    assert duplicate.file_sha256 == saved.file_sha256
    assert duplicate.group_id == saved.group_id
    assert store.get('doc-b') is None


@pytest.mark.parametrize(
    ('field', 'value'), [('group_id', 'graph-b'), ('document_id', 'other-document')]
)
def test_mismatched_payload_identity_is_rejected_without_foreign_metadata(store, field, value):
    store.save(_document('doc-a'))
    stored_payload = json.loads(
        store._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?', ('doc-a',)
        ).fetchone()['payload']
    )
    stored_payload[field] = value
    store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(stored_payload), 'doc-a'),
    )
    store._connection.commit()

    with pytest.raises(DocumentScopeConflictError) as conflict:
        store.save(_document('doc-b'))

    assert 'doc-a' not in str(conflict.value)
    assert value not in str(conflict.value)
    assert store.get('doc-b') is None


def test_write_race_duplicate_resolves_in_the_full_scope(store, monkeypatch):
    winner, created = store.save(_document('winner'))
    assert created is True
    original_lookup = store._find_scoped_duplicate
    lookups: list[dict[str, str]] = []

    def stale_first_lookup(**scope: str):
        lookups.append(scope)
        if len(lookups) == 1:
            # Simulate a lookup that ran before a concurrent writer committed.
            return None
        return original_lookup(**scope)

    monkeypatch.setattr(store, '_find_scoped_duplicate', stale_first_lookup)

    duplicate, created = store.save(_document('loser'))

    assert created is False
    assert duplicate.document_id == winner.document_id
    assert len(lookups) == 2
    assert all(
        scope == {'corpus_id': 'books', 'group_id': 'graph-a', 'file_sha256': 'a' * 64}
        for scope in lookups
    )
    assert store.get('loser') is None


def test_legacy_database_is_migrated_without_losing_rows_or_storage(tmp_path):
    database_path = tmp_path / 'business.db'
    storage_path = tmp_path / 'documents'
    storage_path.mkdir()
    (storage_path / 'legacy-doc.pdf').write_bytes(b'%PDF synthetic legacy bytes')
    document = _document('legacy-doc', with_integrity_report=True)
    payload = document.model_dump_json()
    created_at = '2026-01-01T00:00:00+00:00'
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(LEGACY_SCHEMA)
        connection.execute(
            'INSERT INTO business_documents VALUES (?, ?, ?, ?, ?, ?)',
            (
                document.document_id,
                document.corpus_id,
                document.group_id,
                document.file_sha256,
                payload,
                created_at,
            ),
        )
        connection.commit()
    finally:
        connection.close()

    migrated = DocumentStore(str(database_path), str(storage_path))
    try:
        row = migrated._connection.execute(
            'SELECT document_id, corpus_id, group_id, file_sha256, payload, created_at '
            'FROM business_documents'
        ).fetchone()
        assert tuple(row) == (
            'legacy-doc',
            'books',
            'graph-a',
            'a' * 64,
            payload,
            created_at,
        )
        assert migrated.read_original('legacy-doc') == b'%PDF synthetic legacy bytes'
        assert (
            migrated._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'business_documents_legacy'"
            ).fetchone()
            is None
        )

        independent, created = migrated.save(_document('new-doc', group_id='graph-b'))
        assert created is True
        assert independent.document_id == 'new-doc'

        duplicate, created = migrated.save(_document('other-doc', group_id='graph-a'))
        assert created is False
        assert duplicate.document_id == 'legacy-doc'
    finally:
        migrated.close()

    reopened = DocumentStore(str(database_path), str(storage_path))
    try:
        assert reopened.get('legacy-doc') is not None
        assert reopened.get('new-doc') is not None
        assert (
            reopened._connection.execute('SELECT COUNT(*) FROM business_documents').fetchone()[0]
            == 2
        )
    finally:
        reopened.close()


def test_concurrent_registration_in_one_scope_creates_one_document(tmp_path):
    database_path = str(tmp_path / 'business.db')
    storage_path = str(tmp_path / 'documents')
    stores = [DocumentStore(database_path, storage_path) for _ in range(2)]
    barrier = Barrier(2)
    results: list[Any] = [None, None]
    errors: list[BaseException] = []

    def register(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            results[index] = stores[index].save(
                _document(f'concurrent-{index}', file_sha256='c' * 64)
            )
        except BaseException as error:  # surfaced in the main thread
            errors.append(error)

    threads = [Thread(target=register, args=(index,)) for index in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert errors == []
        assert all(result is not None for result in results)
        created = [result for result in results if result[1]]
        duplicates = [result for result in results if not result[1]]
        assert len(created) == 1
        assert len(duplicates) == 1
        assert duplicates[0][0].document_id == created[0][0].document_id
        rows = (
            stores[0]._connection.execute('SELECT document_id FROM business_documents').fetchall()
        )
        assert [row['document_id'] for row in rows] == [created[0][0].document_id]
    finally:
        for store in stores:
            store.close()
