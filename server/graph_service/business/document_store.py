from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Literal

from business_core.documents import DocumentChunk, DocumentManifest, PageContent


class StoredDocument(DocumentManifest):
    corpus_id: str
    group_id: str
    storage_key: str
    pages: list[PageContent]
    chunks: list[DocumentChunk]
    ingest_status: Literal['not_started', 'processing', 'completed', 'failed'] = 'not_started'
    ingest_error: str | None = None


class DocumentStore:
    """Persist document metadata and parsed evidence alongside the business database."""

    def __init__(self, database_path: str, storage_path: str) -> None:
        self.database_path = database_path
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute('PRAGMA foreign_keys = ON')
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS business_documents (
                document_id TEXT PRIMARY KEY,
                corpus_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(corpus_id, file_sha256)
            )"""
        )
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS business_graph_embedding_profiles (
                group_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def save(self, document: StoredDocument) -> tuple[StoredDocument, bool]:
        existing = self._connection.execute(
            'SELECT payload FROM business_documents WHERE corpus_id = ? AND file_sha256 = ?',
            (document.corpus_id, document.file_sha256),
        ).fetchone()
        if existing:
            return StoredDocument.model_validate_json(existing['payload']), False
        self._connection.execute(
            'INSERT INTO business_documents VALUES (?, ?, ?, ?, ?, ?) ',
            (
                document.document_id,
                document.corpus_id,
                document.group_id,
                document.file_sha256,
                document.model_dump_json(),
                datetime.now().astimezone().isoformat(),
            ),
        )
        self._connection.commit()
        return document, True

    def get(self, document_id: str) -> StoredDocument | None:
        row = self._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
        ).fetchone()
        return StoredDocument.model_validate_json(row['payload']) if row else None

    def update(self, document: StoredDocument) -> StoredDocument:
        cursor = self._connection.execute(
            'UPDATE business_documents SET payload = ? WHERE document_id = ?',
            (document.model_dump_json(), document.document_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f'document not found: {document.document_id}')
        self._connection.commit()
        return document

    def read_pdf(self, document_id: str) -> bytes | None:
        document = self.get(document_id)
        if document is None:
            return None
        storage_key = Path(document.storage_key)
        if storage_key.name != document.storage_key:
            raise ValueError('invalid document storage key')
        path = self.storage_path / storage_key
        return path.read_bytes() if path.is_file() else None

    def claim_embedding_profile(
        self,
        *,
        group_id: str,
        profile_id: str,
        model_id: str,
        dimension: int,
    ) -> None:
        existing = self._connection.execute(
            'SELECT profile_id, dimension '
            'FROM business_graph_embedding_profiles WHERE group_id = ?',
            (group_id,),
        ).fetchone()
        if existing:
            if existing['profile_id'] != profile_id or existing['dimension'] != dimension:
                raise ValueError(
                    'graph scope is pinned to a different embedding model or dimension; '
                    'use a new graph scope or rebuild the existing graph'
                )
            return

        previously_ingested = self._connection.execute(
            'SELECT payload FROM business_documents WHERE group_id = ?', (group_id,)
        ).fetchall()
        if any(
            StoredDocument.model_validate_json(row['payload']).ingest_status != 'not_started'
            for row in previously_ingested
        ):
            raise ValueError(
                'graph scope contains data without a recorded embedding profile; '
                'use a new graph scope or rebuild the existing graph'
            )
        self._connection.execute(
            'INSERT INTO business_graph_embedding_profiles VALUES (?, ?, ?, ?, ?)',
            (group_id, profile_id, model_id, dimension, datetime.now().astimezone().isoformat()),
        )
        self._connection.commit()

    def list(self, corpus_id: str | None = None) -> list[StoredDocument]:
        if corpus_id:
            rows = self._connection.execute(
                'SELECT payload FROM business_documents WHERE corpus_id = ? ORDER BY created_at DESC',
                (corpus_id,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                'SELECT payload FROM business_documents ORDER BY created_at DESC'
            ).fetchall()
        return [StoredDocument.model_validate_json(row['payload']) for row in rows]

    def set_ingest_status(
        self,
        document_id: str,
        status: Literal['not_started', 'processing', 'completed', 'failed'],
        error: str | None = None,
    ) -> StoredDocument | None:
        document = self.get(document_id)
        if document is None:
            return None
        updated = document.model_copy(update={'ingest_status': status, 'ingest_error': error})
        self._connection.execute(
            'UPDATE business_documents SET payload = ? WHERE document_id = ?',
            (updated.model_dump_json(), document_id),
        )
        self._connection.commit()
        return updated

    def recover_interrupted_ingestions(self) -> int:
        rows = self._connection.execute(
            'SELECT document_id, payload FROM business_documents '
            "WHERE json_extract(payload, '$.ingest_status') = 'processing'"
        ).fetchall()
        for row in rows:
            document = StoredDocument.model_validate_json(row['payload'])
            recovered = document.model_copy(
                update={
                    'ingest_status': 'failed',
                    'ingest_error': 'Ingestion interrupted by service restart; retry available',
                }
            )
            self._connection.execute(
                'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                (recovered.model_dump_json(), row['document_id']),
            )
        self._connection.commit()
        return len(rows)
