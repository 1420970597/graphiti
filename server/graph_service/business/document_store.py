from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, cast, get_args

from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    DOCUMENT_INTEGRITY_REPORT_VERSION,
    LEGACY_CHUNKING_STRATEGY_VERSION,
    ChunkingStrategyVersion,
    CorpusScope,
    DocumentChunk,
    DocumentIntegrityReport,
    DocumentManifest,
    DocumentSourceBlock,
    PageContent,
    PageVisualDescription,
    build_document_integrity_report,
    chunk_profile_preview_sha256,
    chunk_source_blocks,
    sha256_bytes,
    source_blocks_from_pages,
    source_blocks_sha256,
)
from pydantic import ConfigDict, Field

from graph_service.business.document_integrity import (
    MISSING_SOURCE_SNAPSHOT,
    DocumentIntegrityError,
    validate_document_pages,
    validate_document_source,
)
from graph_service.business.graph_extraction_profiles import (
    DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
    GraphExtractionProfile,
    profile_sha256,
)
from graph_service.business.ingestion_diagnostics import IngestionDiagnostic
from graph_service.business.jobs import JobCancelledError, LeaseLostError

SUPPORTED_CHUNKING_STRATEGY_VERSIONS: tuple[str, ...] = get_args(ChunkingStrategyVersion)
INGESTION_CANCELLED_ERROR = 'Ingestion cancelled by user'


def resolve_chunking_strategy_version(
    requested: str | None,
    *,
    current: str | None = None,
) -> ChunkingStrategyVersion:
    """Resolve an optional strategy request without silently rewriting stored versions."""
    if requested is not None:
        if requested not in SUPPORTED_CHUNKING_STRATEGY_VERSIONS:
            raise ValueError(f'unsupported chunking_strategy_version: {requested!r}')
        return cast(ChunkingStrategyVersion, requested)
    if current is None:
        return CHUNKING_STRATEGY_VERSION
    if current in SUPPORTED_CHUNKING_STRATEGY_VERSIONS:
        return cast(ChunkingStrategyVersion, current)
    if current == LEGACY_CHUNKING_STRATEGY_VERSION:
        return CHUNKING_STRATEGY_VERSION
    raise ValueError(f'stored chunking_strategy_version is not supported: {current!r}')


class DocumentResponse(DocumentManifest):
    """Public document DTO shared by storage and API responses."""

    model_config = ConfigDict(frozen=True)

    corpus_id: str
    group_id: str
    pages: list[PageContent]
    source_blocks: list[DocumentSourceBlock] = Field(default_factory=list)
    chunks: list[DocumentChunk]
    integrity_report: DocumentIntegrityReport | None = None
    ingest_status: Literal['not_started', 'processing', 'completed', 'failed'] = 'not_started'
    ingest_error: str | None = None
    ingest_diagnostic: IngestionDiagnostic | None = None
    ingest_job_id: str | None = None

    @classmethod
    def from_stored(cls, document: StoredDocument) -> DocumentResponse:
        return cls.model_validate({name: getattr(document, name) for name in cls.model_fields})


class StoredDocument(DocumentResponse):
    storage_key: str
    ingest_lease_token: str | None = None


class DocumentIngestionPreconditionError(ValueError):
    """Raised when a document cannot be atomically claimed for ingestion."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class DocumentChunkProfilePreconditionError(ValueError):
    """Raised when a proposed chunk profile targets a stale or locked document."""


class DocumentIdentityMismatchError(ValueError):
    """Raised when stored document data belongs to a different document."""


class DocumentScopeConflictError(ValueError):
    """Raised when a stored document's persisted scope identity conflicts with a request."""


class StoredOriginalMissingError(ValueError):
    """The stored original file is not available."""


class StoredOriginalIntegrityError(ValueError):
    """The stored original no longer matches its registered digest."""


def require_matching_document_identity(
    document: StoredDocument,
    document_id: str,
    *,
    require_source_blocks: bool = False,
) -> None:
    if document.document_id != document_id:
        raise DocumentIdentityMismatchError(
            'stored document identity does not match the requested document'
        )
    if require_source_blocks and any(
        block.document_id != document_id for block in document.source_blocks
    ):
        raise DocumentIdentityMismatchError(
            'stored document source blocks do not match the requested document'
        )


def read_verified_original(store: DocumentStore, document: StoredDocument) -> bytes:
    """Read the stored original and verify it still matches its registered digest."""
    original = store.read_pdf(document.document_id)
    if original is None:
        raise StoredOriginalMissingError('stored PDF is missing')
    expected_digest = getattr(document, 'file_sha256', None)
    if not expected_digest or sha256_bytes(original) != expected_digest:
        raise StoredOriginalIntegrityError('stored PDF does not match the registered source digest')
    return original


def _document_payload_text_sql(field: str) -> str:
    return (
        'CASE WHEN json_valid(payload) THEN '
        "CASE WHEN json_type(payload) = 'object' "
        f"AND json_type(payload, '$.{field}') = 'text' "
        f"THEN json_extract(payload, '$.{field}') END END"
    )


_VALID_DOCUMENT_PAYLOAD_SQL = (
    'CASE WHEN json_valid(payload) THEN CASE WHEN '
    "json_type(payload) = 'object' "
    "AND json_type(payload, '$.document_id') = 'text' "
    "AND json_type(payload, '$.corpus_id') = 'text' "
    "AND json_type(payload, '$.group_id') = 'text' "
    "AND json_type(payload, '$.file_sha256') = 'text' "
    'THEN 1 ELSE 0 END ELSE 0 END = 1'
)


class GraphExtractionProfileSnapshot(TypedDict):
    version: int | None
    sha256: str
    profile: dict[str, object] | None


class GraphExtractionProfileState(TypedDict):
    profile_version: int | None
    profile_hash: str | None
    profile: dict[str, object] | None
    pinned: bool
    locked: bool
    history: list[dict[str, object]]


class DocumentStore:
    """Persist document metadata and parsed evidence alongside the business database."""

    def __init__(self, database_path: str, storage_path: str) -> None:
        self.database_path = database_path
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
        self.storage_path.mkdir(parents=True, exist_ok=True)
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            database_path,
            check_same_thread=False,
            timeout=30.0,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute('PRAGMA foreign_keys = ON')
        needs_profile_hash_migration = self._has_unique_profile_hash_index()
        self._connection.execute('BEGIN IMMEDIATE')
        try:
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS business_documents (
                    document_id TEXT PRIMARY KEY,
                    corpus_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(corpus_id, group_id, file_sha256)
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
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS business_graph_extraction_profiles (
                    group_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    profile_hash TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(group_id, version)
                )"""
            )
            self._migrate_document_scope_uniqueness()
            if needs_profile_hash_migration:
                self._migrate_graph_extraction_profile_hash_uniqueness()
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS business_graph_extraction_profile_pins (
                    group_id TEXT PRIMARY KEY,
                    version INTEGER,
                    profile_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            self._connection.execute(
                """CREATE TRIGGER IF NOT EXISTS immutable_graph_extraction_profiles_update
                BEFORE UPDATE ON business_graph_extraction_profiles
                BEGIN
                    SELECT RAISE(ABORT, 'graph extraction profile versions are immutable');
                END"""
            )
            self._connection.execute(
                """CREATE TRIGGER IF NOT EXISTS immutable_graph_extraction_profiles_delete
                BEFORE DELETE ON business_graph_extraction_profiles
                BEGIN
                    SELECT RAISE(ABORT, 'graph extraction profile versions are immutable');
                END"""
            )
            self._migrate_integrity_reports()
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise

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

    _DOCUMENT_SCOPE_UNIQUE_COLUMNS = ('corpus_id', 'group_id', 'file_sha256')
    _LEGACY_DOCUMENT_SCOPE_UNIQUE_COLUMNS = ('corpus_id', 'file_sha256')

    def _document_scope_uniqueness_needs_migration(self) -> bool:
        unique_column_sets = {
            tuple(
                row['name']
                for row in self._connection.execute(
                    'SELECT name FROM pragma_index_info(?) ORDER BY seqno',
                    (index['name'],),
                ).fetchall()
            )
            for index in self._connection.execute(
                'SELECT name, "unique" FROM pragma_index_list(\'business_documents\')'
            ).fetchall()
            if index['unique']
        }
        return (
            self._DOCUMENT_SCOPE_UNIQUE_COLUMNS not in unique_column_sets
            or self._LEGACY_DOCUMENT_SCOPE_UNIQUE_COLUMNS in unique_column_sets
        )

    def _migrate_document_scope_uniqueness(self) -> None:
        # Check while holding the schema write transaction, so a concurrent
        # constructor that already migrated the table is a no-op.
        if not self._document_scope_uniqueness_needs_migration():
            return
        self._connection.execute(
            'ALTER TABLE business_documents RENAME TO business_documents_legacy'
        )
        self._connection.execute(
            """CREATE TABLE business_documents (
                document_id TEXT PRIMARY KEY,
                corpus_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(corpus_id, group_id, file_sha256)
            )"""
        )
        self._connection.execute(
            'INSERT INTO business_documents '
            '(document_id, corpus_id, group_id, file_sha256, payload, created_at) '
            'SELECT document_id, corpus_id, group_id, file_sha256, payload, created_at '
            'FROM business_documents_legacy'
        )
        self._connection.execute('DROP TABLE business_documents_legacy')

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _find_scoped_duplicate(
        self, *, corpus_id: str, group_id: str, file_sha256: str
    ) -> StoredDocument | None:
        row = self._connection.execute(
            'SELECT document_id, payload FROM business_documents '
            'WHERE corpus_id = ? AND group_id = ? AND file_sha256 = ?',
            (corpus_id, group_id, file_sha256),
        ).fetchone()
        if row is None:
            return None
        document = StoredDocument.model_validate_json(row['payload'])
        if (
            document.document_id,
            document.corpus_id,
            document.group_id,
            document.file_sha256,
        ) != (
            row['document_id'],
            corpus_id,
            group_id,
            file_sha256,
        ):
            raise DocumentScopeConflictError(
                'stored document metadata does not match the requested scope'
            )
        return document

    def save(self, document: StoredDocument) -> tuple[StoredDocument, bool]:
        with self._lock:
            existing = self._find_scoped_duplicate(
                corpus_id=document.corpus_id,
                group_id=document.group_id,
                file_sha256=document.file_sha256,
            )
            if existing is not None:
                return existing, False
            document = self._with_integrity_report(document)
            try:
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
            except sqlite3.IntegrityError:
                # A concurrent writer may have registered the same source in this
                # exact scope after our lookup. Resolve only that scope; any other
                # integrity failure is a real error.
                self._connection.rollback()
                existing = self._find_scoped_duplicate(
                    corpus_id=document.corpus_id,
                    group_id=document.group_id,
                    file_sha256=document.file_sha256,
                )
                if existing is None:
                    raise
                return existing, False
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
            try:
                cursor = self._connection.execute(
                    'UPDATE business_documents '
                    'SET corpus_id = ?, group_id = ?, file_sha256 = ?, payload = ? '
                    'WHERE document_id = ?',
                    (
                        document.corpus_id,
                        document.group_id,
                        document.file_sha256,
                        document.model_dump_json(),
                        document.document_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f'document not found: {document.document_id}')
                self._connection.commit()
                return document
            except BaseException:
                self._connection.rollback()
                raise

    def adopt_chunk_profile(
        self,
        document_id: str,
        *,
        chunk_min_characters: int,
        chunk_max_characters: int,
        chunk_overlap_characters: int,
        expected_source_blocks_sha256: str,
        expected_preview_sha256: str,
        chunking_strategy_version: str | None = None,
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
                try:
                    require_matching_document_identity(
                        document, document_id, require_source_blocks=True
                    )
                    validate_document_pages(document, requested_document_id=document_id)
                except (DocumentIdentityMismatchError, DocumentIntegrityError) as error:
                    raise DocumentChunkProfilePreconditionError(str(error)) from error
                if document.ingest_status != 'not_started':
                    raise DocumentChunkProfilePreconditionError(
                        'chunk profiles can only be adopted before graph ingestion starts'
                    )
                resolved_strategy_version = resolve_chunking_strategy_version(
                    chunking_strategy_version,
                    current=document.chunking_strategy_version,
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
                    current_chunking_strategy_version=document.chunking_strategy_version,
                    proposed_chunking_strategy_version=resolved_strategy_version,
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
                            'chunking_strategy_version': resolved_strategy_version,
                            'chunks': chunk_source_blocks(
                                document.source_blocks,
                                scope=scope,
                                parser_version=document.parser_version,
                                max_characters=chunk_max_characters,
                                overlap_characters=chunk_overlap_characters,
                                min_characters=chunk_min_characters,
                                chunking_strategy_version=resolved_strategy_version,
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
        commit: bool = True,
    ) -> tuple[StoredDocument, bool]:
        """Persist a page update, optionally requiring an active worker lease.

        ``commit=False`` leaves the write transaction open on this store's
        connection so a caller that shares the same SQLite database can settle
        its own fenced bookkeeping (for example a model-call receipt) in the
        same transaction. The caller then owns commit or rollback.
        """

        if (job_id is None) != (lease_token is None):
            raise ValueError('job_id and lease_token must be supplied together')

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = datetime.now(UTC).isoformat(timespec='microseconds')
                if job_id is not None and lease_token is not None:
                    self._require_active_job_lease(job_id, lease_token, current)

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
                        if commit:
                            self._connection.commit()
                        return document, False
                    raise RuntimeError('page changed while enrichment was running; retry available')

                page = self._page_for_storage(current_page, page)
                pages = list(document.pages)
                pages[page_index] = page
                updated = self._rebuild_document_with_pages(document, pages)
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (updated.model_dump_json(), document_id),
                )
                if commit:
                    self._connection.commit()
                return updated, True
            except BaseException:
                self._connection.rollback()
                raise

    def update_pages_for_job(
        self,
        *,
        document_id: str,
        updates: list[tuple[PageContent, PageContent]],
        job_id: str,
        lease_token: str,
    ) -> tuple[StoredDocument, list[int]]:
        """Apply bounded page updates in one fenced transaction and rebuild once."""

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = datetime.now(UTC).isoformat(timespec='microseconds')
                self._require_active_job_lease(job_id, lease_token, current)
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

                pages = list(document.pages)
                applied_pages: list[int] = []
                seen_pages: set[int] = set()
                for expected_page, page in updates:
                    if (
                        page.document_id != document_id
                        or page.page_number != expected_page.page_number
                    ):
                        raise ValueError('page enrichment result does not match its source page')
                    if page.page_number in seen_pages:
                        raise ValueError('page enrichment batch contains duplicate page numbers')
                    seen_pages.add(page.page_number)
                    page_index = expected_page.page_number - 1
                    if page_index >= len(pages):
                        raise ValueError(
                            'page enrichment page number is outside the stored document'
                        )
                    current_page = pages[page_index]
                    if current_page != expected_page:
                        if not page_needs_enrichment(current_page):
                            continue
                        raise RuntimeError(
                            'page changed while enrichment was running; retry available'
                        )
                    pages[page_index] = self._page_for_storage(current_page, page)
                    applied_pages.append(page.page_number)

                if not applied_pages:
                    self._connection.commit()
                    return document, []

                updated = self._rebuild_document_with_pages(document, pages)
                self._connection.execute(
                    'UPDATE business_documents SET payload = ? WHERE document_id = ?',
                    (updated.model_dump_json(), document_id),
                )
                self._connection.commit()
                return updated, applied_pages
            except BaseException:
                self._connection.rollback()
                raise

    def _require_active_job_lease(self, job_id: str, lease_token: str, current: str) -> None:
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
            raise JobCancelledError('job cancellation requested before page persistence')

    @staticmethod
    def _page_for_storage(current_page: PageContent, page: PageContent) -> PageContent:
        if page.text == current_page.text:
            return page
        layout_updates: dict[str, object] = {}
        if page.text_blocks == current_page.text_blocks:
            layout_updates['text_blocks'] = ()
        if page.layout_regions == current_page.layout_regions:
            layout_updates['layout_regions'] = ()
        if page.layout_items == current_page.layout_items or not page.layout_items:
            layout_updates['layout_items'] = ()
        return page.model_copy(update=layout_updates) if layout_updates else page

    def _rebuild_document_with_pages(
        self, document: StoredDocument, pages: list[PageContent]
    ) -> StoredDocument:
        scope = CorpusScope(
            corpus_id=document.corpus_id,
            group_id=document.group_id,
            display_name=document.corpus_id,
        )
        source_blocks = source_blocks_from_pages(pages)
        strategy_version = resolve_chunking_strategy_version(
            None, current=document.chunking_strategy_version
        )
        return document.model_copy(
            update={
                'pages': pages,
                'source_blocks': source_blocks,
                'chunking_strategy_version': strategy_version,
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
                    chunking_strategy_version=strategy_version,
                ),
            }
        )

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

    def get_graph_extraction_profile(self, group_id: str) -> GraphExtractionProfileState:
        """Return the pinned profile, or the latest draft profile before graph writes begin."""

        with self._lock:
            pin = self._connection.execute(
                'SELECT version, profile_hash FROM business_graph_extraction_profile_pins '
                'WHERE group_id = ?',
                (group_id,),
            ).fetchone()
            version = pin['version'] if pin else None
            if pin and version is None:
                row = None
            elif pin:
                row = self._connection.execute(
                    'SELECT version, profile_hash, payload, created_at '
                    'FROM business_graph_extraction_profiles WHERE group_id = ? AND version = ?',
                    (group_id, version),
                ).fetchone()
            else:
                row = self._connection.execute(
                    'SELECT version, profile_hash, payload, created_at '
                    'FROM business_graph_extraction_profiles WHERE group_id = ? '
                    'ORDER BY version DESC LIMIT 1',
                    (group_id,),
                ).fetchone()
            history_rows = self._connection.execute(
                'SELECT version, profile_hash, created_at '
                'FROM business_graph_extraction_profiles WHERE group_id = ? ORDER BY version DESC',
                (group_id,),
            ).fetchall()
            previously_ingested = self._scope_has_ingestion(group_id)
            return {
                'profile_version': row['version'] if row else None,
                'profile_hash': row['profile_hash']
                if row
                else (pin['profile_hash'] if pin else None),
                'profile': json.loads(row['payload']) if row else None,
                'pinned': pin is not None,
                'locked': pin is not None or previously_ingested,
                'history': [dict(history_row) for history_row in history_rows],
            }

    def get_graph_extraction_profile_snapshot(
        self, group_id: str
    ) -> GraphExtractionProfileSnapshot:
        profile = self.get_graph_extraction_profile(group_id)
        version = profile['profile_version']
        profile_hash = profile['profile_hash']
        snapshot = profile['profile']
        return {
            'version': version,
            'sha256': profile_hash or DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
            'profile': snapshot,
        }

    def create_graph_extraction_profile(
        self, group_id: str, profile: GraphExtractionProfile
    ) -> GraphExtractionProfileState:
        """Persist a new profile version while the graph scope is still editable."""

        profile_hash = profile_sha256(profile)
        payload = json.dumps(
            profile.model_dump(mode='json'),
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                if self._scope_is_locked(group_id):
                    raise ValueError(
                        'graph scope is already pinned or contains ingested data; '
                        'use a new graph scope to change extraction configuration'
                    )
                existing = self._connection.execute(
                    'SELECT version, profile_hash, payload, created_at '
                    'FROM business_graph_extraction_profiles WHERE group_id = ? '
                    'ORDER BY version DESC LIMIT 1',
                    (group_id,),
                ).fetchone()
                if existing and existing['profile_hash'] == profile_hash:
                    self._connection.commit()
                    return {
                        'profile_version': existing['version'],
                        'profile_hash': existing['profile_hash'],
                        'profile': json.loads(existing['payload']),
                        'pinned': False,
                        'locked': False,
                        'history': self._graph_extraction_profile_history(group_id),
                    }
                row = self._connection.execute(
                    'SELECT COALESCE(MAX(version), 0) AS latest_version '
                    'FROM business_graph_extraction_profiles WHERE group_id = ?',
                    (group_id,),
                ).fetchone()
                version = row['latest_version'] + 1
                created_at = datetime.now(UTC).isoformat()
                self._connection.execute(
                    'INSERT INTO business_graph_extraction_profiles '
                    '(group_id, version, profile_hash, payload, created_at) VALUES (?, ?, ?, ?, ?)',
                    (group_id, version, profile_hash, payload, created_at),
                )
                self._connection.commit()
                return {
                    'profile_version': version,
                    'profile_hash': profile_hash,
                    'profile': json.loads(payload),
                    'pinned': False,
                    'locked': False,
                    'history': self._graph_extraction_profile_history(group_id),
                }
            except BaseException:
                self._connection.rollback()
                raise

    def claim_graph_extraction_profile(
        self,
        *,
        group_id: str,
        version: int | None,
        profile_hash: str,
        connection: sqlite3.Connection | None = None,
    ) -> None:
        """Pin the selected immutable profile before an ingestion job is accepted.

        When ``connection`` is supplied the caller owns the surrounding write
        transaction and connection synchronization. This lets a queue enqueue
        insert the pin and the accepted job in one SQLite transaction.
        """

        if connection is not None:
            self._claim_graph_extraction_profile_in_transaction(
                connection,
                group_id=group_id,
                version=version,
                profile_hash=profile_hash,
            )
            return

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                self._claim_graph_extraction_profile_in_transaction(
                    self._connection,
                    group_id=group_id,
                    version=version,
                    profile_hash=profile_hash,
                )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    def _claim_graph_extraction_profile_in_transaction(
        self,
        connection: sqlite3.Connection,
        *,
        group_id: str,
        version: int | None,
        profile_hash: str,
    ) -> None:
        if version is None:
            if profile_hash != DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH:
                raise ValueError('default graph extraction profile snapshot is invalid')
        else:
            stored = connection.execute(
                'SELECT profile_hash FROM business_graph_extraction_profiles '
                'WHERE group_id = ? AND version = ?',
                (group_id, version),
            ).fetchone()
            if stored is None or stored['profile_hash'] != profile_hash:
                raise ValueError('graph extraction profile changed after this job was queued')

        existing = connection.execute(
            'SELECT version, profile_hash '
            'FROM business_graph_extraction_profile_pins WHERE group_id = ?',
            (group_id,),
        ).fetchone()
        if existing:
            if existing['version'] != version or existing['profile_hash'] != profile_hash:
                raise ValueError(
                    'graph scope is pinned to a different extraction profile; '
                    'use a new graph scope or rebuild the existing graph'
                )
            return
        latest = connection.execute(
            'SELECT MAX(version) AS latest_version '
            'FROM business_graph_extraction_profiles WHERE group_id = ?',
            (group_id,),
        ).fetchone()
        if latest['latest_version'] != version:
            raise ValueError('graph extraction profile changed after this job was queued')
        if self._scope_has_ingestion(group_id, connection=connection) and version is not None:
            raise ValueError(
                'graph scope contains data without a recorded extraction profile; '
                'only the default extraction profile can continue this graph scope; '
                'use a new graph scope to apply a custom profile'
            )
        connection.execute(
            'INSERT INTO business_graph_extraction_profile_pins '
            '(group_id, version, profile_hash, created_at) VALUES (?, ?, ?, ?)',
            (group_id, version, profile_hash, datetime.now(UTC).isoformat()),
        )

    def _scope_has_ingestion(
        self, group_id: str, *, connection: sqlite3.Connection | None = None
    ) -> bool:
        target = connection if connection is not None else self._connection
        rows = target.execute(
            'SELECT payload FROM business_documents WHERE group_id = ?', (group_id,)
        ).fetchall()
        return any(
            StoredDocument.model_validate_json(row['payload']).ingest_status != 'not_started'
            for row in rows
        )

    def _has_unique_profile_hash_index(self, *, recheck: bool = False) -> bool:
        if recheck:
            indexes = self._connection.execute(
                'SELECT name, "unique", origin '
                "FROM pragma_index_list('business_graph_extraction_profiles')"
            ).fetchall()
        else:
            indexes = self._connection.execute(
                "PRAGMA index_list('business_graph_extraction_profiles')"
            ).fetchall()
        return any(index['unique'] and index['origin'] == 'u' for index in indexes)

    def _migrate_graph_extraction_profile_hash_uniqueness(self) -> None:
        # The caller holds the schema write transaction. Recheck after acquiring the
        # write lock so a concurrent constructor that already migrated is a no-op.
        if not self._has_unique_profile_hash_index(recheck=True):
            return

        self._connection.execute(
            'DROP TRIGGER IF EXISTS immutable_graph_extraction_profiles_update'
        )
        self._connection.execute(
            'DROP TRIGGER IF EXISTS immutable_graph_extraction_profiles_delete'
        )
        self._connection.execute(
            'ALTER TABLE business_graph_extraction_profiles '
            'RENAME TO business_graph_extraction_profiles_legacy'
        )
        self._connection.execute(
            """CREATE TABLE business_graph_extraction_profiles (
                group_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                profile_hash TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(group_id, version)
            )"""
        )
        self._connection.execute(
            'INSERT INTO business_graph_extraction_profiles '
            'SELECT group_id, version, profile_hash, payload, created_at '
            'FROM business_graph_extraction_profiles_legacy'
        )
        self._connection.execute('DROP TABLE business_graph_extraction_profiles_legacy')

    def _scope_is_locked(self, group_id: str) -> bool:
        pin = self._connection.execute(
            'SELECT 1 FROM business_graph_extraction_profile_pins WHERE group_id = ?',
            (group_id,),
        ).fetchone()
        return pin is not None or self._scope_has_ingestion(group_id)

    def _graph_extraction_profile_history(self, group_id: str) -> list[dict[str, object]]:
        rows = self._connection.execute(
            'SELECT version, profile_hash, created_at '
            'FROM business_graph_extraction_profiles WHERE group_id = ? ORDER BY version DESC',
            (group_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    _DOCUMENT_SUMMARY_SQL = f"""
        SELECT
            {_document_payload_text_sql('document_id')} AS document_id,
            {_document_payload_text_sql('corpus_id')} AS corpus_id,
            {_document_payload_text_sql('group_id')} AS group_id,
            {_document_payload_text_sql('file_sha256')} AS file_sha256,
            json_extract(payload, '$.file_name') AS file_name,
            COALESCE(json_extract(payload, '$.source_format'), 'pdf') AS source_format,
            COALESCE(json_extract(payload, '$.content_type'), 'application/pdf')
                AS content_type,
            json_extract(payload, '$.text_encoding') AS text_encoding,
            COALESCE(json_extract(payload, '$.title'), '') AS title,
            COALESCE(json_extract(payload, '$.author'), '') AS author,
            COALESCE(json_extract(payload, '$.source_url'), '') AS source_url,
            COALESCE(json_extract(payload, '$.authorization_note'), '')
                AS authorization_note,
            COALESCE(json_extract(payload, '$.usage_note'), '') AS usage_note,
            json_extract(payload, '$.page_count') AS page_count,
            COALESCE(json_array_length(payload, '$.chunks'), 0) AS chunk_count,
            COALESCE(json_extract(payload, '$.chunk_min_characters'), 0)
                AS chunk_min_characters,
            COALESCE(json_extract(payload, '$.chunk_max_characters'), 4000)
                AS chunk_max_characters,
            COALESCE(json_extract(payload, '$.chunk_overlap_characters'), 400)
                AS chunk_overlap_characters,
            COALESCE(
                json_extract(payload, '$.chunking_strategy_version'),
                'unversioned-legacy'
            ) AS chunking_strategy_version,
            COALESCE(json_array_length(payload, '$.source_blocks'), 0)
                AS source_block_count,
            COALESCE(json_extract(payload, '$.status'), 'registered') AS parse_status,
            COALESCE(json_extract(payload, '$.ingest_status'), 'not_started')
                AS ingest_status,
            json_extract(payload, '$.ingest_error') AS ingest_error,
            CASE
                WHEN json_type(payload, '$.ingest_diagnostic') = 'object'
                THEN json_extract(payload, '$.ingest_diagnostic')
                ELSE NULL
            END AS ingest_diagnostic,
            COALESCE((
                SELECT json_group_array(page_number)
                FROM (
                    SELECT CASE WHEN page.type = 'object'
                                THEN json_extract(page.value, '$.page_number')
                           END AS page_number
                    FROM json_each(payload, '$.pages') AS page
                    WHERE (
                        CASE WHEN page.type = 'object'
                             THEN json_extract(page.value, '$.ocr_status')
                        END
                    ) IN ('pending', 'failed')
                       OR (
                        CASE WHEN page.type = 'object'
                             THEN json_extract(page.value, '$.image_status')
                        END
                    ) IN ('unresolved', 'failed')
                    ORDER BY CAST(page.key AS INTEGER)
                )
                WHERE page_number IS NOT NULL
            ), '[]') AS unresolved_pages,
            CASE
                WHEN json_type(payload, '$.integrity_report') = 'object'
                THEN json_extract(payload, '$.integrity_report')
                ELSE NULL
            END AS integrity_report,
            CASE
                WHEN json_type(payload, '$.integrity_report') = 'object'
                THEN NULL
                ELSE json_extract(payload, '$.pages')
            END AS fallback_pages
        FROM business_documents
    """

    @staticmethod
    def _document_scope_filter(
        corpus_id: str | None,
        *,
        corpus_ids: set[str] | None,
        group_ids: set[str] | None,
        group_id: str | None = None,
        search: str | None = None,
    ) -> tuple[str, list[object]] | None:
        clauses: list[str] = [_VALID_DOCUMENT_PAYLOAD_SQL]
        parameters: list[object] = []
        corpus_payload = _document_payload_text_sql('corpus_id')
        group_payload = _document_payload_text_sql('group_id')
        if corpus_id:
            clauses.append(f'{corpus_payload} = ?')
            parameters.append(corpus_id)
        if group_id:
            clauses.append(f'{group_payload} = ?')
            parameters.append(group_id)
        if corpus_ids is not None:
            if not corpus_ids:
                return None
            clauses.append(f'{corpus_payload} IN (SELECT value FROM json_each(?))')
            parameters.append(json.dumps(sorted(corpus_ids)))
        if group_ids is not None:
            if not group_ids:
                return None
            clauses.append(f'{group_payload} IN (SELECT value FROM json_each(?))')
            parameters.append(json.dumps(sorted(group_ids)))
        if search:
            # Match the same fields the workspace search used to filter on the
            # loaded page, but over the full authorized row set.
            searchable = [
                _document_payload_text_sql(field)
                for field in ('title', 'file_name', 'corpus_id', 'group_id')
            ]
            clauses.append(
                '('
                + ' OR '.join(
                    f"instr(lower(COALESCE({expression}, '')), lower(?)) > 0"
                    for expression in searchable
                )
                + ')'
            )
            parameters.extend([search] * len(searchable))
        where = f' WHERE {" AND ".join(clauses)}'
        return where, parameters

    def list(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
    ) -> list[StoredDocument]:
        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids
        )
        if filter_sql is None:
            return []
        where, parameters = filter_sql
        with self._lock:
            rows = self._connection.execute(
                f'SELECT payload FROM business_documents{where} '
                'ORDER BY created_at DESC, document_id DESC',
                parameters,
            ).fetchall()
            return [StoredDocument.model_validate_json(row['payload']) for row in rows]

    def overview_stats(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
    ) -> dict[str, int]:
        """Aggregate authorized document work counts in SQL without hydrating rows."""

        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids
        )
        if filter_sql is None:
            return {
                'total': 0,
                'documents_ready_for_ingestion': 0,
                'documents_failed_ingestion': 0,
                'unresolved_page_count': 0,
            }
        where, parameters = filter_sql
        unresolved_count_sql = """
            (
                SELECT COUNT(*)
                FROM json_each(
                    CASE WHEN json_type(payload, '$.pages') = 'array'
                         THEN json_extract(payload, '$.pages') ELSE '[]' END
                ) AS page
                WHERE page.type = 'object'
                  AND (
                    CASE WHEN json_type(page.value, '$.ocr_status') = 'text'
                         THEN json_extract(page.value, '$.ocr_status') END
                        IN ('pending', 'failed')
                    OR CASE WHEN json_type(page.value, '$.image_status') = 'text'
                            THEN json_extract(page.value, '$.image_status') END
                        IN ('unresolved', 'failed')
                  )
            )
        """
        with self._lock:
            row = self._connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(
                        CASE WHEN parse_status = 'parsed'
                              AND ingest_status NOT IN ('completed', 'processing', 'failed')
                              AND unresolved_count = 0 THEN 1 ELSE 0 END
                    ), 0) AS documents_ready_for_ingestion,
                    COALESCE(SUM(
                        CASE WHEN parse_status = 'parsed'
                              AND ingest_status = 'failed' THEN 1 ELSE 0 END
                    ), 0) AS documents_failed_ingestion,
                    COALESCE(SUM(unresolved_count), 0) AS unresolved_page_count
                FROM (
                    SELECT
                        COALESCE(json_extract(payload, '$.status'), 'registered') AS parse_status,
                        COALESCE(json_extract(payload, '$.ingest_status'), 'not_started')
                            AS ingest_status,
                        {unresolved_count_sql} AS unresolved_count
                    FROM business_documents{where}
                )
                """,
                parameters,
            ).fetchone()
        return {
            'total': int(row['total']) if row is not None else 0,
            'documents_ready_for_ingestion': int(row['documents_ready_for_ingestion'])
            if row is not None
            else 0,
            'documents_failed_ingestion': int(row['documents_failed_ingestion'])
            if row is not None
            else 0,
            'unresolved_page_count': int(row['unresolved_page_count']) if row is not None else 0,
        }

    def filter_options(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return bounded distinct scope options for authorized documents."""

        if limit < 1:
            raise ValueError('limit must be positive')
        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids
        )
        if filter_sql is None:
            return {
                'corpus_ids': [],
                'corpus_ids_total': 0,
                'graph_scopes': [],
                'graph_scopes_total': 0,
            }
        where, parameters = filter_sql
        corpus_expr = _document_payload_text_sql('corpus_id')
        graph_expr = _document_payload_text_sql('group_id')
        base = f'SELECT {corpus_expr} AS corpus_id, {graph_expr} AS graph_scope FROM business_documents{where}'

        def distinct_values(column: str) -> tuple[list[str], int]:
            query = (
                f'SELECT DISTINCT {column} AS value FROM ({base}) '
                "WHERE value IS NOT NULL AND TRIM(value) != ''"
            )
            with self._lock:
                rows = self._connection.execute(
                    f'{query} ORDER BY value LIMIT ?', [*parameters, limit]
                ).fetchall()
                total_row = self._connection.execute(
                    f'SELECT COUNT(*) AS value_count FROM ({query})', parameters
                ).fetchone()
            return (
                [str(row['value']) for row in rows],
                int(total_row['value_count']) if total_row is not None else 0,
            )

        corpus_values, corpus_total = distinct_values('corpus_id')
        graph_values, graph_total = distinct_values('graph_scope')
        return {
            'corpus_ids': corpus_values,
            'corpus_ids_total': corpus_total,
            'graph_scopes': graph_values,
            'graph_scopes_total': graph_total,
        }

    def graph_scope_options(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
    ) -> list[str]:
        """Return every distinct authorized document graph scope using SQL only."""

        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids
        )
        if filter_sql is None:
            return []
        where, parameters = filter_sql
        graph_expr = _document_payload_text_sql('group_id')
        base = f'SELECT {graph_expr} AS value FROM business_documents{where}'
        query = (
            f'SELECT DISTINCT value FROM ({base}) '
            "WHERE value IS NOT NULL AND TRIM(value) != '' ORDER BY value"
        )
        with self._lock:
            rows = self._connection.execute(query, parameters).fetchall()
        return [str(row['value']) for row in rows]

    def count_summaries(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
        search: str | None = None,
    ) -> int:
        """Count rows with the same predicates as :meth:`list_summaries`."""

        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids, search=search
        )
        if filter_sql is None:
            return 0
        where, parameters = filter_sql
        with self._lock:
            row = self._connection.execute(
                f'SELECT COUNT(*) AS document_count FROM business_documents{where}',
                parameters,
            ).fetchone()
        return int(row['document_count']) if row is not None else 0

    def list_summaries(
        self,
        corpus_id: str | None = None,
        *,
        corpus_ids: set[str] | None = None,
        group_ids: set[str] | None = None,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Project list summaries in SQL without hydrating full document payloads."""

        if limit is not None and limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        filter_sql = self._document_scope_filter(
            corpus_id, corpus_ids=corpus_ids, group_ids=group_ids, search=search
        )
        if filter_sql is None:
            return []
        where, parameters = filter_sql
        with self._lock:
            if limit is None and not offset:
                rows = self._connection.execute(
                    f'{self._DOCUMENT_SUMMARY_SQL}{where} '
                    'ORDER BY created_at DESC, document_id DESC',
                    parameters,
                ).fetchall()
            else:
                # Select the page's row ids first so SQLite never projects the
                # summary expressions for rows outside the requested page.
                rows = self._connection.execute(
                    f'{self._DOCUMENT_SUMMARY_SQL} '
                    'WHERE rowid IN ('
                    f'SELECT rowid FROM business_documents{where} '
                    'ORDER BY created_at DESC, document_id DESC LIMIT ? OFFSET ?'
                    ') ORDER BY created_at DESC, document_id DESC',
                    [*parameters, limit if limit is not None else -1, offset],
                ).fetchall()
        summaries: list[dict[str, Any]] = []
        for row in rows:
            report_payload = row['integrity_report']
            if report_payload is None:
                fallback_pages = row['fallback_pages']
                if fallback_pages is None:
                    raise ValueError('stored document pages are missing')
                pages_payload = json.loads(fallback_pages)
                if not isinstance(pages_payload, list):
                    raise ValueError('stored document pages are invalid')
                pages = [PageContent.model_validate(page) for page in pages_payload]
                report = build_document_integrity_report(
                    row['page_count'],
                    pages,
                    declared_page_count_verified=False,
                ).model_dump(mode='json')
            else:
                report = json.loads(report_payload)
            unresolved_payload = row['unresolved_pages']
            unresolved_pages = json.loads(unresolved_payload) if unresolved_payload else []
            diagnostic_payload = row['ingest_diagnostic']
            try:
                diagnostic = json.loads(diagnostic_payload) if diagnostic_payload else None
                if diagnostic is not None:
                    diagnostic = IngestionDiagnostic.model_validate(diagnostic).model_dump(
                        mode='json'
                    )
            except ValueError:
                diagnostic = None
            summaries.append(
                {
                    'document_id': row['document_id'],
                    'corpus_id': row['corpus_id'],
                    'group_id': row['group_id'],
                    'file_name': row['file_name'],
                    'source_format': row['source_format'],
                    'content_type': row['content_type'],
                    'text_encoding': row['text_encoding'],
                    'file_sha256': row['file_sha256'],
                    'title': row['title'],
                    'author': row['author'],
                    'source_url': row['source_url'],
                    'authorization_note': row['authorization_note'],
                    'usage_note': row['usage_note'],
                    'page_count': row['page_count'],
                    'chunk_count': row['chunk_count'],
                    'chunk_min_characters': row['chunk_min_characters'],
                    'chunk_max_characters': row['chunk_max_characters'],
                    'chunk_overlap_characters': row['chunk_overlap_characters'],
                    'chunking_strategy_version': row['chunking_strategy_version'],
                    'source_block_count': row['source_block_count'],
                    'parse_status': row['parse_status'],
                    'ingest_status': row['ingest_status'],
                    'ingest_error': row['ingest_error'],
                    'ingest_diagnostic': diagnostic,
                    'unresolved_pages': unresolved_pages,
                    'integrity_report': report,
                }
            )
        return summaries

    def list_visual_descriptions(
        self,
        *,
        corpus_id: str | None = None,
        corpus_ids: set[str] | None = None,
        group_id: str | None = None,
        group_ids: set[str] | None = None,
        document_id: str | None = None,
        page_number: int | None = None,
        kind: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List accepted visual descriptions from documents visible in the caller scope.

        Scope filters run against the stored payload before only the matching
        visual-description objects are projected, so hidden documents and
        non-matching records are not hydrated or returned.
        """

        if limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        filter_sql = self._document_scope_filter(
            corpus_id,
            corpus_ids=corpus_ids,
            group_id=group_id,
            group_ids=group_ids,
        )
        if filter_sql is None:
            return []
        where, parameters = filter_sql
        clauses = [where.removeprefix(' WHERE ')]
        query_parameters: list[object] = list(parameters)
        if document_id is not None:
            clauses.append(f'{_document_payload_text_sql("document_id")} = ?')
            query_parameters.append(document_id)
        if page_number is not None:
            clauses.append(
                "page.type = 'object' AND json_type(page.value, '$.page_number') = 'integer' "
                "AND json_extract(page.value, '$.page_number') = ?"
            )
            query_parameters.append(page_number)
        if kind is not None:
            clauses.append(
                "description.type = 'object' AND json_extract(description.value, '$.kind') = ?"
            )
            query_parameters.append(kind)
        document_id_payload = _document_payload_text_sql('document_id')
        corpus_id_payload = _document_payload_text_sql('corpus_id')
        group_id_payload = _document_payload_text_sql('group_id')
        query = f"""
            SELECT
                {document_id_payload} AS document_id,
                {corpus_id_payload} AS corpus_id,
                {group_id_payload} AS group_id,
                CASE
                    WHEN page.type = 'object'
                     AND json_type(page.value, '$.page_number') = 'integer'
                    THEN json_extract(page.value, '$.page_number')
                END AS page_number,
                description.value AS description_payload
            FROM business_documents
            JOIN json_each(
                CASE
                    WHEN json_valid(payload) THEN
                        CASE
                            WHEN json_type(payload) = 'object'
                             AND json_type(payload, '$.pages') = 'array'
                            THEN payload
                            ELSE '{{"pages":[]}}'
                        END
                    ELSE '{{"pages":[]}}'
                END,
                '$.pages'
            ) AS page
            JOIN json_each(
                CASE
                    WHEN page.type = 'object' THEN
                        CASE
                            WHEN json_type(page.value, '$.visual_descriptions') = 'array'
                            THEN page.value
                            ELSE '{{"visual_descriptions":[]}}'
                        END
                    ELSE '{{"visual_descriptions":[]}}'
                END,
                '$.visual_descriptions'
            ) AS description
            WHERE {' AND '.join(clauses)}
                AND page.type = 'object'
                AND description.type = 'object'
                AND json_type(page.value, '$.document_id') = 'text'
                AND json_extract(page.value, '$.document_id') = {document_id_payload}
            ORDER BY business_documents.created_at DESC,
                business_documents.document_id DESC,
                page_number ASC,
                CAST(description.key AS INTEGER) ASC
            LIMIT ? OFFSET ?
        """
        with self._lock:
            rows = self._connection.execute(
                query,
                [*query_parameters, limit, offset],
            ).fetchall()
        records: list[dict[str, Any]] = []
        for row in rows:
            page_value = row['page_number']
            if (
                not isinstance(page_value, int)
                or isinstance(page_value, bool)
                or page_value < 1
                or not isinstance(row['document_id'], str)
                or not isinstance(row['corpus_id'], str)
                or not isinstance(row['group_id'], str)
            ):
                continue
            try:
                payload = json.loads(row['description_payload'])
                if not isinstance(payload, dict):
                    continue
                description = PageVisualDescription.model_validate(payload)
            except (TypeError, ValueError):
                continue
            records.append(
                {
                    'document_id': row['document_id'],
                    'corpus_id': row['corpus_id'],
                    'group_id': row['group_id'],
                    'page_number': page_value,
                    **description.model_dump(mode='json'),
                }
            )
        return records

    def set_ingest_status(
        self,
        document_id: str,
        status: Literal['not_started', 'processing', 'completed', 'failed'],
        error: str | None = None,
        *,
        diagnostic: IngestionDiagnostic | None = None,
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
                        'ingest_diagnostic': diagnostic if status == 'failed' else None,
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
        expected_source_snapshot_sha256: object = MISSING_SOURCE_SNAPSHOT,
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
                try:
                    validate_document_source(
                        document,
                        requested_document_id=document_id,
                        expected_source_snapshot_sha256=expected_source_snapshot_sha256,
                        compute_snapshot=expected_source_snapshot_sha256
                        is not MISSING_SOURCE_SNAPSHOT,
                    )
                except DocumentIntegrityError as error:
                    raise DocumentIngestionPreconditionError(
                        str(error),
                        status_code=409,
                    ) from error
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
                        'ingest_diagnostic': None,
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

    def reconcile_failed_ingestion(
        self,
        job_id: str,
        *,
        error: str,
    ) -> StoredDocument | None:
        """Release a processing document only when this failed job still owns it."""

        return self._reconcile_terminal_ingestion(
            job_id,
            expected_status='failed',
            error=error,
            release_unclaimed=False,
            release_failed=False,
        )

    def reconcile_cancelled_ingestion(
        self,
        job_id: str,
        *,
        error: str = INGESTION_CANCELLED_ERROR,
        release_unclaimed: bool = True,
        release_failed: bool = False,
    ) -> StoredDocument | None:
        """Release a cancelled ingestion job's document without overwriting later work."""

        return self._reconcile_terminal_ingestion(
            job_id,
            expected_status='cancelled',
            error=error,
            release_unclaimed=release_unclaimed,
            release_failed=release_failed,
        )

    def _reconcile_terminal_ingestion(
        self,
        job_id: str,
        *,
        expected_status: Literal['failed', 'cancelled'],
        error: str,
        release_unclaimed: bool,
        release_failed: bool,
    ) -> StoredDocument | None:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                job = self._connection.execute(
                    'SELECT job_type, status, payload, lease_token '
                    'FROM business_jobs WHERE job_id = ?',
                    (job_id,),
                ).fetchone()
                if (
                    job is None
                    or job['job_type'] != 'document_ingest'
                    or job['status'] != expected_status
                ):
                    self._connection.commit()
                    return None
                try:
                    payload = json.loads(job['payload'])
                except (TypeError, ValueError):
                    self._connection.commit()
                    return None
                if not isinstance(payload, dict):
                    self._connection.commit()
                    return None
                document_id = payload.get('document_id')
                graph_scope = payload.get('graph_scope')
                corpus_id = payload.get('corpus_id')
                if (
                    not isinstance(document_id, str)
                    or not document_id
                    or not isinstance(graph_scope, str)
                    or not graph_scope
                    or not isinstance(corpus_id, str)
                    or not corpus_id
                ):
                    self._connection.commit()
                    return None
                row = self._connection.execute(
                    'SELECT payload FROM business_documents WHERE document_id = ?',
                    (document_id,),
                ).fetchone()
                if row is None:
                    self._connection.commit()
                    return None
                try:
                    document = StoredDocument.model_validate_json(row['payload'])
                except ValueError:
                    self._connection.commit()
                    return None
                if (
                    document.document_id != document_id
                    or document.group_id != graph_scope
                    or document.corpus_id != corpus_id
                ):
                    self._connection.commit()
                    return None
                if document.ingest_status == 'processing':
                    if document.ingest_job_id != job_id:
                        self._connection.commit()
                        return None
                else:
                    allowed_unclaimed = {'not_started'}
                    if release_failed:
                        allowed_unclaimed.add('failed')
                    if (
                        not release_unclaimed
                        or job['lease_token'] is not None
                        or document.ingest_status not in allowed_unclaimed
                        or document.ingest_job_id is not None
                        or document.ingest_lease_token is not None
                    ):
                        self._connection.commit()
                        return None
                    if 'source_snapshot_sha256' in payload:
                        try:
                            validate_document_source(
                                document,
                                requested_document_id=document_id,
                                expected_source_snapshot_sha256=payload.get(
                                    'source_snapshot_sha256'
                                ),
                            )
                        except DocumentIntegrityError:
                            self._connection.commit()
                            return None
                updated = document.model_copy(
                    update={
                        'ingest_status': 'failed',
                        'ingest_error': error,
                        'ingest_diagnostic': None,
                        'ingest_job_id': None,
                        'ingest_lease_token': None,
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
                        'ingest_diagnostic': None,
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
