from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from business_core.documents import (
    CorpusScope,
    DOCUMENT_INTEGRITY_REPORT_VERSION,
    DocumentChunk,
    DocumentIntegrityReport,
    DocumentManifest,
    DocumentSourceBlock,
    PageContent,
    build_document_integrity_report,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    source_blocks_from_pages,
    source_blocks_sha256,
)
from graph_service.business.jobs import JobCancelledError, LeaseLostError


class StoredDocument(DocumentManifest):
    corpus_id: str
    group_id: str
    storage_key: str
    pages: list[PageContent]
    source_blocks: list[DocumentSourceBlock] = Field(default_factory=list)
    chunks: list[DocumentChunk]
    integrity_report: DocumentIntegrityReport | None = None
    ingest_status: Literal['not_started', 'processing', 'completed', 'failed'] = 'not_started'
    ingest_error: str | None = None
    ingest_job_id: str | None = None
    ingest_lease_token: str | None = None


class DocumentIngestionPreconditionError(ValueError):
    """Raised when a document cannot be atomically claimed for ingestion."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class DocumentChunkProfilePreconditionError(ValueError):
    """Raised when a proposed chunk profile targets a stale or locked document."""


class DocumentStore:
    """Persist document metadata and parsed evidence alongside the business database."""

    def __init__(self, database_path: str, storage_path: str) -> None:
        self.database_path = database_path
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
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
        self._migrate_integrity_reports()
        self._connection.commit()

    def _migrate_integrity_reports(self) -> None:
        rows = self._connection.execute(
            'SELECT document_id, payload FROM business_documents'
        ).fetchall()
        for row in rows:
            payload = json.loads(row['payload'])
            report_payload = payload.get('integrity_report')
            if (
                isinstance(report_payload, dict)
                and report_payload.get('algorithm_version') == DOCUMENT_INTEGRITY_REPORT_VERSION
            ):
                continue
            document = StoredDocument.model_validate(payload)
            previous_report = document.integrity_report
            report = build_document_integrity_report(
                previous_report.declared_page_count if previous_report else document.page_count,
                document.pages,
                declared_page_count_verified=(
                    previous_report.declared_page_count_verified if previous_report else False
                ),
            )
            migrated = document.model_copy(update={'integrity_report': report})
            self._connection.execute(
                'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                (migrated.model_dump_json(), row['document_id']),
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def save(self, document: StoredDocument) -> tuple[StoredDocument, bool]:
        with self._lock:
            existing = self._connection.execute(
                'SELECT payload FROM business_documents WHERE corpus_id = ? AND file_sha256 = ?',
                (document.corpus_id, document.file_sha256),
            ).fetchone()
            if existing:
                return StoredDocument.model_validate_json(existing['payload']), False
            document = self._with_integrity_report(document)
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
        with self._lock:
            row = self._connection.execute(
                'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
            ).fetchone()
            return StoredDocument.model_validate_json(row['payload']) if row else None

    def update(self, document: StoredDocument) -> StoredDocument:
        document = self._with_integrity_report(document)
        with self._lock:
            cursor = self._connection.execute(
                'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                (document.model_dump_json(), document.document_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f'document not found: {document.document_id}')
            self._connection.commit()
            return document

    def adopt_chunk_profile(
        self,
        document_id: str,
        *,
        chunk_min_characters: int,
        chunk_max_characters: int,
        chunk_overlap_characters: int,
        expected_source_blocks_sha256: str,
        expected_preview_sha256: str,
    ) -> StoredDocument:
        """Atomically adopt a previewed profile against the current source snapshot."""

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                row = self._connection.execute(
                    'SELECT payload FROM business_documents WHERE document_id = ?',
                    (document_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f'document not found: {document_id}')
                document = StoredDocument.model_validate_json(row['payload'])
                if document.ingest_status != 'not_started':
                    raise DocumentChunkProfilePreconditionError(
                        'chunk profiles can only be adopted before graph ingestion starts'
                    )
                current_source_digest = source_blocks_sha256(document.source_blocks)
                if current_source_digest != expected_source_blocks_sha256:
                    raise DocumentChunkProfilePreconditionError(
                        'document source blocks changed after chunk preview; generate a new preview'
                    )
                current_preview_digest = chunk_profile_preview_sha256(
                    current_source_digest,
                    chunk_min_characters=chunk_min_characters,
                    chunk_max_characters=chunk_max_characters,
                    chunk_overlap_characters=chunk_overlap_characters,
                    current_chunk_min_characters=document.chunk_min_characters,
                    current_chunk_max_characters=document.chunk_max_characters,
                    current_chunk_overlap_characters=document.chunk_overlap_characters,
                )
                if current_preview_digest != expected_preview_sha256:
                    raise DocumentChunkProfilePreconditionError(
                        'chunk profile changed after preview; generate a new preview'
                    )

                scope = CorpusScope(
                    corpus_id=document.corpus_id,
                    group_id=document.group_id,
                    display_name=document.corpus_id,
                )
                updated = StoredDocument.model_validate(
                    document.model_copy(
                        update={
                            'chunk_min_characters': chunk_min_characters,
                            'chunk_max_characters': chunk_max_characters,
                            'chunk_overlap_characters': chunk_overlap_characters,
                            'chunks': chunk_source_blocks(
                                document.source_blocks,
                                scope=scope,
                                parser_version=document.parser_version,
                                max_characters=chunk_max_characters,
                                overlap_characters=chunk_overlap_characters,
                                min_characters=chunk_min_characters,
                            ),
                        }
                    ).model_dump()
                )
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (updated.model_dump_json(), document_id),
                )
                self._connection.commit()
                return updated
            except BaseException:
                self._connection.rollback()
                raise

    def update_page_for_job(
        self,
        *,
        document_id: str,
        expected_page: PageContent,
        page: PageContent,
        job_id: str,
        lease_token: str,
    ) -> tuple[StoredDocument, bool]:
        return self.update_page(
            document_id=document_id,
            expected_page=expected_page,
            page=page,
            job_id=job_id,
            lease_token=lease_token,
        )

    def update_page(
        self,
        *,
        document_id: str,
        expected_page: PageContent,
        page: PageContent,
        job_id: str | None = None,
        lease_token: str | None = None,
    ) -> tuple[StoredDocument, bool]:
        """Persist a page update, optionally requiring an active worker lease."""

        if (job_id is None) != (lease_token is None):
            raise ValueError('job_id and lease_token must be supplied together')

        current = datetime.now(UTC).isoformat(timespec='microseconds')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                if job_id is not None and lease_token is not None:
                    job = self._connection.execute(
                        'SELECT status, lease_token, lease_expires_at, cancellation_requested '
                        'FROM business_jobs WHERE job_id = ?',
                        (job_id,),
                    ).fetchone()
                    if (
                        job is None
                        or job['status'] != 'running'
                        or job['lease_token'] != lease_token
                        or job['lease_expires_at'] is None
                        or job['lease_expires_at'] <= current
                    ):
                        raise LeaseLostError('job execution lease was lost before page persistence')
                    if job['cancellation_requested']:
                        raise JobCancelledError(
                            'job cancellation requested before page persistence'
                        )

                row = self._connection.execute(
                    'SELECT payload FROM business_documents WHERE document_id = ?',
                    (document_id,),
                ).fetchone()
                if row is None:
                    raise KeyError('document not found')
                document = StoredDocument.model_validate_json(row['payload'])
                if document.ingest_status != 'not_started':
                    raise ValueError(
                        'page enrichment is only allowed before graph ingestion starts'
                    )
                if page.document_id != document_id or page.page_number != expected_page.page_number:
                    raise ValueError('page enrichment result does not match its source page')
                page_index = expected_page.page_number - 1
                if page_index >= len(document.pages):
                    raise ValueError('page enrichment page number is outside the stored document')

                current_page = document.pages[page_index]
                if current_page != expected_page:
                    if not page_needs_enrichment(current_page):
                        self._connection.commit()
                        return document, False
                    raise RuntimeError('page changed while enrichment was running; retry available')

                if page.text != current_page.text and page.text_blocks == current_page.text_blocks:
                    page = page.model_copy(update={'text_blocks': ()})

                pages = list(document.pages)
                pages[page_index] = page
                scope = CorpusScope(
                    corpus_id=document.corpus_id,
                    group_id=document.group_id,
                    display_name=document.corpus_id,
                )
                source_blocks = source_blocks_from_pages(pages)
                updated = document.model_copy(
                    update={
                        'pages': pages,
                        'source_blocks': source_blocks,
                        'integrity_report': build_document_integrity_report(
                            document.integrity_report.declared_page_count
                            if document.integrity_report
                            else document.page_count,
                            pages,
                            declared_page_count_verified=(
                                document.integrity_report.declared_page_count_verified
                                if document.integrity_report
                                else False
                            ),
                        ),
                        'chunks': chunk_source_blocks(
                            source_blocks,
                            scope=scope,
                            parser_version=document.parser_version,
                            max_characters=document.chunk_max_characters,
                            overlap_characters=document.chunk_overlap_characters,
                            min_characters=document.chunk_min_characters,
                        ),
                    }
                )
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (updated.model_dump_json(), document_id),
                )
                self._connection.commit()
                return updated, True
            except BaseException:
                self._connection.rollback()
                raise

    def read_pdf(self, document_id: str) -> bytes | None:
        """Read the original file for a registered PDF document."""

        return self.read_original(document_id)

    def read_original(self, document_id: str) -> bytes | None:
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
        with self._lock:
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
                (
                    group_id,
                    profile_id,
                    model_id,
                    dimension,
                    datetime.now().astimezone().isoformat(),
                ),
            )
            self._connection.commit()

    def list(self, corpus_id: str | None = None) -> list[StoredDocument]:
        with self._lock:
            if corpus_id:
                rows = self._connection.execute(
                    'SELECT payload FROM business_documents '
                    'WHERE corpus_id = ? ORDER BY created_at DESC',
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
        *,
        expected_job_id: str | None = None,
        expected_lease_token: str | None = None,
        only_if_unclaimed: bool = False,
        allow_cancelled_lease: bool = False,
    ) -> StoredDocument | None:
        if (expected_job_id is None) != (expected_lease_token is None):
            raise ValueError('expected job ID and lease token must be supplied together')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                row = self._connection.execute(
                    'SELECT payload FROM business_documents WHERE document_id = ?',
                    (document_id,),
                ).fetchone()
                if row is None:
                    self._connection.commit()
                    return None
                document = StoredDocument.model_validate_json(row['payload'])
                if expected_job_id is not None and expected_lease_token is not None:
                    if (
                        document.ingest_status != 'processing'
                        or document.ingest_job_id != expected_job_id
                        or document.ingest_lease_token != expected_lease_token
                    ):
                        self._connection.commit()
                        return None
                    job = self._connection.execute(
                        'SELECT status, lease_token, lease_expires_at '
                        'FROM business_jobs WHERE job_id = ?',
                        (expected_job_id,),
                    ).fetchone()
                    lease_is_current = bool(
                        job is not None
                        and job['status'] == 'running'
                        and job['lease_token'] == expected_lease_token
                        and job['lease_expires_at'] is not None
                        and job['lease_expires_at']
                        > datetime.now(UTC).isoformat(timespec='microseconds')
                    )
                    cancelled_lease = bool(
                        allow_cancelled_lease and job is not None and job['status'] == 'cancelled'
                    )
                    if not lease_is_current and not cancelled_lease:
                        self._connection.commit()
                        return None
                elif only_if_unclaimed and (
                    document.ingest_status not in {'not_started', 'failed'}
                    or document.ingest_job_id is not None
                    or document.ingest_lease_token is not None
                ):
                    self._connection.commit()
                    return None
                updated = document.model_copy(
                    update={
                        'ingest_status': status,
                        'ingest_error': error,
                        'ingest_job_id': document.ingest_job_id if status == 'processing' else None,
                        'ingest_lease_token': (
                            document.ingest_lease_token if status == 'processing' else None
                        ),
                    }
                )
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (updated.model_dump_json(), document_id),
                )
                self._connection.commit()
                return updated
            except BaseException:
                self._connection.rollback()
                raise

    def claim_ingestion(
        self,
        document_id: str,
        *,
        allow_unresolved_pages: bool,
        job_id: str | None = None,
        lease_token: str | None = None,
    ) -> StoredDocument | None:
        """Atomically fence page writes and return the current ingestion snapshot."""

        if (job_id is None) != (lease_token is None):
            raise ValueError('job ID and lease token must be supplied together')
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                row = self._connection.execute(
                    'SELECT payload FROM business_documents WHERE document_id = ?',
                    (document_id,),
                ).fetchone()
                if row is None:
                    self._connection.commit()
                    return None
                document = StoredDocument.model_validate_json(row['payload'])
                if job_id is not None and lease_token is not None:
                    now = datetime.now(UTC).isoformat(timespec='microseconds')
                    job = self._connection.execute(
                        'SELECT status, lease_token, lease_expires_at '
                        'FROM business_jobs WHERE job_id = ?',
                        (job_id,),
                    ).fetchone()
                    if (
                        job is None
                        or job['status'] != 'running'
                        or job['lease_token'] != lease_token
                        or job['lease_expires_at'] is None
                        or job['lease_expires_at'] <= now
                    ):
                        raise LeaseLostError('job execution lease was lost before ingestion claim')
                if document.ingest_status == 'completed':
                    self._connection.commit()
                    return document
                if document.ingest_status == 'processing' and (
                    job_id is None or lease_token is None or document.ingest_job_id != job_id
                ):
                    raise ValueError('document ingestion is already in progress')
                if not document.chunks:
                    raise DocumentIngestionPreconditionError(
                        'document has no extractable text chunks', status_code=422
                    )
                integrity_report = self._with_integrity_report(document).integrity_report
                if integrity_report and not integrity_report.structure_complete:
                    raise DocumentIngestionPreconditionError(
                        'document source structure is incomplete '
                        f'(missing pages: {integrity_report.missing_pages}); '
                        're-parse the document before ingestion',
                        status_code=409,
                    )
                unresolved = [
                    page.page_number
                    for page in document.pages
                    if page.ocr_status in {'pending', 'failed'}
                    or page.image_status in {'unresolved', 'failed'}
                ]
                if unresolved and not allow_unresolved_pages:
                    raise DocumentIngestionPreconditionError(
                        f'{len(unresolved)} pages still need OCR or image review; enrich them first '
                        'or explicitly set allow_unresolved_pages=true to ingest extracted text only',
                        status_code=409,
                    )

                claimed = document.model_copy(
                    update={
                        'ingest_status': 'processing',
                        'ingest_error': None,
                        'ingest_job_id': job_id,
                        'ingest_lease_token': lease_token,
                    }
                )
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (claimed.model_dump_json(), document_id),
                )
                self._connection.commit()
                return claimed
            except BaseException:
                self._connection.rollback()
                raise

    def recover_interrupted_ingestions(self) -> int:
        with self._lock:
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
                        'ingest_job_id': None,
                        'ingest_lease_token': None,
                    }
                )
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (recovered.model_dump_json(), row['document_id']),
                )
            self._connection.commit()
            return len(rows)

    @staticmethod
    def _with_integrity_report(document: StoredDocument) -> StoredDocument:
        report = document.integrity_report
        return document.model_copy(
            update={
                'integrity_report': build_document_integrity_report(
                    report.declared_page_count if report else document.page_count,
                    document.pages,
                    declared_page_count_verified=(
                        report.declared_page_count_verified if report else False
                    ),
                )
            }
        )


def page_needs_enrichment(page: PageContent) -> bool:
    has_content = bool(page.text.strip() or page.image_description.strip())
    return (
        not has_content
        or page.ocr_status in {'pending', 'failed'}
        or page.image_status in {'unresolved', 'failed'}
    )
