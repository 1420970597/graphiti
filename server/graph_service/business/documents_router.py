from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from contextlib import suppress
from functools import lru_cache
from hashlib import sha256
from typing import Annotated, Any
from uuid import uuid4

from business_core.documents import (
    CorpusScope,
    DocumentChunk,
    DocumentIntegrityReport,
    DocumentManifest,
    PageContent,
    build_document_integrity_report,
    chunk_pages,
    sha256_bytes,
)
from business_core.parsers import PyMuPdfPageParser
from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool
from graphiti_core.embedder.client import EMBEDDING_DIM
from graphiti_core.llm_client.errors import RefusalError
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import (
    DocumentIngestionPreconditionError,
    DocumentStore,
    StoredDocument,
    page_needs_enrichment,
)
from graph_service.business.graph_ingestion import (
    ingest_document_chunk,
    validate_graph_embedding_dimension,
)
from graph_service.business.jobs import (
    IdempotencyConflictError,
    JobCancelledError,
    LeaseLostError,
)
from graph_service.business.jobs_router import JobQueueDep, JobResponse
from graph_service.business.page_enrichment import OpenAICompatiblePageEnricher
from graph_service.config import ZepEnvDep, get_settings
from graph_service.zep_graphiti import ZepGraphiti

router = APIRouter(
    prefix='/api/v1', tags=['documents'], dependencies=[Depends(get_business_principal)]
)
logger = logging.getLogger(__name__)
MAX_PDF_BYTES = 512 * 1024 * 1024
MAX_PAGE_ENRICHMENT_CONCURRENCY = 4


class DocumentSummary(BaseModel):
    document_id: str
    corpus_id: str
    group_id: str
    file_name: str
    file_sha256: str
    title: str
    page_count: int
    chunk_count: int
    parse_status: str
    ingest_status: str
    ingest_error: str | None = None
    unresolved_pages: list[int] = Field(default_factory=list)
    integrity_report: DocumentIntegrityReport


class PageEnrichmentJobsRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    page_numbers: list[StrictInt] = Field(default_factory=list, max_length=500)

    @field_validator('page_numbers')
    @classmethod
    def validate_page_numbers(cls, value: list[int]) -> list[int]:
        if any(page_number < 1 for page_number in value):
            raise ValueError('page numbers must be positive integers')
        if len(value) != len(set(value)):
            raise ValueError('page numbers must be unique')
        return value


@lru_cache
def get_document_store() -> DocumentStore:
    settings = get_settings()
    return DocumentStore(settings.business_database_path, settings.business_storage_path)


DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]


def _summary(document: StoredDocument) -> DocumentSummary:
    unresolved = [
        page.page_number
        for page in document.pages
        if page.ocr_status in {'pending', 'failed'} or page.image_status in {'unresolved', 'failed'}
    ]
    return DocumentSummary(
        document_id=document.document_id,
        corpus_id=document.corpus_id,
        group_id=document.group_id,
        file_name=document.file_name,
        file_sha256=document.file_sha256,
        title=document.title,
        page_count=document.page_count,
        chunk_count=len(document.chunks),
        parse_status=document.status,
        ingest_status=document.ingest_status,
        ingest_error=document.ingest_error,
        unresolved_pages=unresolved,
        integrity_report=(
            document.integrity_report
            or build_document_integrity_report(
                document.page_count,
                document.pages,
                declared_page_count_verified=False,
            )
        ),
    )


@router.post(
    '/documents',
    response_model=DocumentSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def register_document(
    file: Annotated[UploadFile, File()],
    corpus_id: Annotated[str, Query(min_length=1, max_length=200)],
    group_id: Annotated[str, Query(min_length=1, max_length=200)],
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    authorization_note: Annotated[str, Query(min_length=1, max_length=2_000)],
    title: Annotated[str, Query(max_length=500)] = '',
    author: Annotated[str, Query(max_length=500)] = '',
    source_url: Annotated[str, Query(max_length=2_000)] = '',
) -> DocumentSummary:
    require_corpus_scope(principal, corpus_id)
    require_graph_scope(principal, group_id)
    if not authorization_note.strip():
        raise HTTPException(status_code=422, detail='authorization_note must not be blank')
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail='PDF exceeds the 512 MiB upload limit')
    if not content.startswith(b'%PDF-'):
        raise HTTPException(status_code=415, detail='uploaded file is not a PDF')

    document_id = str(uuid4())
    file_hash = sha256_bytes(content)
    file_name = (file.filename or 'document.pdf').replace('/', '_').replace('\\', '_')[:500]
    try:
        parser = PyMuPdfPageParser()
        pages = await run_in_threadpool(parser.parse, content, document_id=document_id)
        declared_page_count = await run_in_threadpool(parser.declared_page_count, content)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=422, detail=f'PDF parsing failed: {error}') from error

    scope = CorpusScope(corpus_id=corpus_id, group_id=group_id, display_name=corpus_id)
    chunks = chunk_pages(pages, scope=scope, parser_version='pymupdf-text-v1')
    storage_key = f'{document_id}.pdf'
    storage_path = repository.storage_path / storage_key
    await run_in_threadpool(storage_path.write_bytes, content)
    manifest = DocumentManifest(
        document_id=document_id,
        file_name=file_name,
        file_sha256=file_hash,
        title=title,
        author=author,
        source_url=source_url,
        authorization_note=authorization_note,
        parser_version='pymupdf-text-v1',
        page_count=len(pages),
        status='parsed',
    )
    document = StoredDocument(
        **manifest.model_dump(),
        corpus_id=corpus_id,
        group_id=group_id,
        storage_key=storage_key,
        pages=pages,
        chunks=chunks,
        integrity_report=build_document_integrity_report(declared_page_count, pages),
    )
    try:
        saved, created = repository.save(document)
    except Exception:
        storage_path.unlink(missing_ok=True)
        raise
    if not created:
        storage_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=f'duplicate PDF: {saved.document_id}')
    return _summary(saved)


@router.get('/documents', response_model=list[DocumentSummary])
async def list_documents(
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    corpus_id: str | None = Query(default=None, max_length=200),
) -> list[DocumentSummary]:
    if corpus_id is not None:
        require_corpus_scope(principal, corpus_id)
    documents = repository.list(corpus_id)
    if not principal.can_access_all_scopes:
        documents = [
            document
            for document in documents
            if document.corpus_id in (principal.corpus_ids or set())
            and document.group_id in (principal.graph_scopes or set())
        ]
    return [_summary(document) for document in documents]


@router.get('/documents/{document_id}', response_model=StoredDocument)
async def get_document(
    document_id: str, repository: DocumentStoreDep, principal: BusinessPrincipalDep
) -> StoredDocument:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    return document


@router.get('/documents/{document_id}/pages/{page_number}/image')
async def get_document_page_image(
    document_id: str,
    page_number: int,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> Response:
    """Render one stored PDF page after enforcing the document's scope."""
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=404, detail='PDF page not found')
    pdf_bytes = await run_in_threadpool(repository.read_pdf, document_id)
    if pdf_bytes is None:
        raise HTTPException(status_code=410, detail='stored PDF is missing')
    try:
        _, page_png, _ = await run_in_threadpool(
            PyMuPdfPageParser().render_page, pdf_bytes, page_number
        )
    except (IndexError, ValueError) as error:
        raise HTTPException(status_code=404, detail='PDF page not found') from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='PDF page rendering failed') from error
    return Response(
        content=page_png,
        media_type='image/png',
        headers={'Cache-Control': 'private, max-age=300'},
    )


@router.post(
    '/documents/{document_id}/pages/{page_number}/enrich',
    response_model=PageContent,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def enrich_document_page(
    document_id: str,
    page_number: int,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> PageContent:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    if document.ingest_status != 'not_started':
        raise HTTPException(
            status_code=409,
            detail='page enrichment is only allowed before graph ingestion starts',
        )
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=404, detail='PDF page not found')

    settings = get_settings()
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for page enrichment')
    pdf_bytes = await run_in_threadpool(repository.read_pdf, document_id)
    if pdf_bytes is None:
        raise HTTPException(status_code=410, detail='stored PDF is missing')

    try:
        parser = PyMuPdfPageParser()
        extracted_text, page_png, has_embedded_images = await run_in_threadpool(
            parser.render_page, pdf_bytes, page_number
        )
        result = await run_in_threadpool(
            OpenAICompatiblePageEnricher(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model_id=settings.model_name,
            ).enrich,
            document_id=document_id,
            page_number=page_number,
            extracted_text=extracted_text,
            page_png=page_png,
            has_embedded_images=has_embedded_images or not extracted_text.strip(),
        )
    except Exception as error:
        previous_page = document.pages[page_number - 1]
        failed_page = previous_page.model_copy(
            update={
                'ocr_status': 'failed' if not previous_page.text else previous_page.ocr_status,
                'image_status': (
                    'failed'
                    if previous_page.image_status == 'unresolved'
                    else previous_page.image_status
                ),
            }
        )
        with suppress(RuntimeError, ValueError):
            repository.update_page(
                document_id=document_id,
                expected_page=previous_page,
                page=failed_page,
            )
        raise HTTPException(
            status_code=502,
            detail=f'page enrichment failed for page {page_number}; retry is available',
        ) from error

    try:
        updated, persisted = repository.update_page(
            document_id=document_id,
            expected_page=document.pages[page_number - 1],
            page=result,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail='page changed; retry enrichment') from error
    return result if persisted else updated.pages[page_number - 1]


@router.post(
    '/documents/{document_id}/page-enrichment-jobs',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_page_enrichment_job(
    document_id: str,
    request: PageEnrichmentJobsRequest,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    settings: ZepEnvDep,
    queue: JobQueueDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> JobResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    if document.ingest_status != 'not_started':
        raise HTTPException(
            status_code=409,
            detail='page enrichment is only allowed before graph ingestion starts',
        )
    page_numbers = request.page_numbers
    if any(page_number > document.page_count for page_number in page_numbers):
        raise HTTPException(status_code=422, detail='page number is outside the document range')
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for page enrichment')

    try:
        job = queue.enqueue(
            'page_enrichment',
            {
                'document_id': document.document_id,
                'graph_scope': document.group_id,
                'corpus_id': document.corpus_id,
                'page_numbers': page_numbers,
                'model_id': settings.model_name,
                'base_url': settings.openai_base_url,
            },
            idempotency_key=idempotency_key,
        )
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        document_id=document.document_id,
        status=job.status.value,
        progress=job.progress,
        stage=job.stage,
        error=job.error,
        result=job.result,
    )


async def enrich_document_pages_work(
    document_id: str,
    page_numbers: list[int],
    repository: DocumentStore,
    *,
    model_id: str,
    api_key: str,
    base_url: str | None,
    job_id: str,
    lease_token: str,
    page_concurrency: int = 2,
    check_cancelled: Callable[[], None],
    on_progress: Callable[[str, int, dict[str, Any] | None], None],
) -> dict[str, list[int]]:
    if (
        isinstance(page_concurrency, bool)
        or not isinstance(page_concurrency, int)
        or not 1 <= page_concurrency <= MAX_PAGE_ENRICHMENT_CONCURRENCY
    ):
        raise ValueError(
            f'page_concurrency must be between 1 and {MAX_PAGE_ENRICHMENT_CONCURRENCY}'
        )
    document = repository.get(document_id)
    if document is None:
        raise ValueError('document not found')
    if document.ingest_status != 'not_started':
        raise ValueError('page enrichment is only allowed before graph ingestion starts')
    selected_pages = page_numbers or [
        page.page_number for page in document.pages if page_needs_enrichment(page)
    ]
    if any(page_number < 1 or page_number > document.page_count for page_number in selected_pages):
        raise ValueError('page number is outside the document range')

    pdf_bytes = await run_in_threadpool(repository.read_pdf, document_id)
    if pdf_bytes is None:
        raise ValueError('stored PDF is missing')
    parser = PyMuPdfPageParser()
    enricher = OpenAICompatiblePageEnricher(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
    )
    total = len(selected_pages)

    async def process_page(page_number: int) -> tuple[int, str]:
        check_cancelled()
        current_document = repository.get(document_id)
        if current_document is None or current_document.ingest_status != 'not_started':
            raise ValueError('document is unavailable for page enrichment')
        previous_page = current_document.pages[page_number - 1]
        if not page_needs_enrichment(previous_page):
            return page_number, 'skipped'

        try:
            extracted_text, page_png, has_embedded_images = await run_in_threadpool(
                parser.render_page, pdf_bytes, page_number
            )
            check_cancelled()
            result = await run_in_threadpool(
                enricher.enrich,
                document_id=document_id,
                page_number=page_number,
                extracted_text=extracted_text,
                page_png=page_png,
                has_embedded_images=has_embedded_images or not extracted_text.strip(),
            )
            if result.document_id != document_id or result.page_number != page_number:
                raise ValueError('vision result does not match the requested document page')
            if result.enrichment_model_id != model_id:
                raise ValueError('vision result is missing configured model provenance')
            check_cancelled()
        except (JobCancelledError, LeaseLostError):
            raise
        except Exception:
            check_cancelled()
            failed_page = previous_page.model_copy(
                update={
                    'ocr_status': (
                        'failed' if not previous_page.text.strip() else previous_page.ocr_status
                    ),
                    'image_status': (
                        'failed'
                        if previous_page.image_status in {'unresolved', 'failed'}
                        else previous_page.image_status
                    ),
                }
            )
            _, persisted = repository.update_page_for_job(
                document_id=document_id,
                expected_page=previous_page,
                page=failed_page,
                job_id=job_id,
                lease_token=lease_token,
            )
            return page_number, 'failed' if persisted else 'skipped'
        else:
            _, persisted = repository.update_page_for_job(
                document_id=document_id,
                expected_page=previous_page,
                page=result,
                job_id=job_id,
                lease_token=lease_token,
            )
            return page_number, 'completed' if persisted else 'skipped'

    results: list[tuple[int, str]] = []
    completed_count = 0
    next_page_index = 0

    async def process_pages() -> None:
        nonlocal completed_count, next_page_index
        while next_page_index < total:
            page_number = selected_pages[next_page_index]
            next_page_index += 1
            result = await process_page(page_number)
            results.append(result)
            completed_count += 1
            on_progress(
                'page_enrichment',
                max(1, completed_count * 99 // max(total, 1)),
                {
                    'page_number': page_number,
                    'page_index': completed_count,
                    'page_count': total,
                    'page_status': result[1],
                },
            )

    tasks = [asyncio.create_task(process_pages()) for _ in range(min(page_concurrency, total))]
    try:
        if tasks:
            await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    processed = sorted(page for page, state in results if state == 'completed')
    skipped = sorted(page for page, state in results if state == 'skipped')
    failed = sorted(page for page, state in results if state == 'failed')

    if failed:
        failed_text = ','.join(str(page_number) for page_number in failed)
        raise RuntimeError(f'page enrichment failed for pages {failed_text}')
    check_cancelled()
    on_progress(
        'completed',
        99,
        {'processed_pages': len(processed), 'skipped_pages': len(skipped), 'page_count': total},
    )
    return {'processed_pages': processed, 'skipped_pages': skipped, 'failed_pages': failed}


@router.post(
    '/documents/{document_id}/ingest',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def ingest_document(
    document_id: str,
    repository: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    settings: ZepEnvDep,
    queue: JobQueueDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
    allow_unresolved_pages: bool = Query(default=False),
) -> JobResponse:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    require_corpus_scope(principal, document.corpus_id)
    require_graph_scope(principal, document.group_id)
    if not document.chunks:
        raise HTTPException(status_code=422, detail='document has no extractable text chunks')
    integrity_report = _summary(document).integrity_report
    if not integrity_report.structure_complete:
        raise HTTPException(
            status_code=409,
            detail=(
                'PDF page structure is incomplete '
                f'(missing pages: {integrity_report.missing_pages}); '
                're-parse the document before ingestion'
            ),
        )
    unresolved = _summary(document).unresolved_pages
    if unresolved and not allow_unresolved_pages:
        raise HTTPException(
            status_code=409,
            detail=(
                f'{len(unresolved)} pages still need OCR or image review; enrich them first or '
                'explicitly set allow_unresolved_pages=true to ingest extracted text only'
            ),
        )
    payload = {
        'document_id': document.document_id,
        'allow_unresolved_pages': allow_unresolved_pages,
        'graph_scope': document.group_id,
        'corpus_id': document.corpus_id,
        'actor': principal.subject,
        'embedding_profile_id': sha256(
            (
                f'{settings.embedding_base_url or "fastembed-local"}\n'
                f'{settings.embedding_model_id or settings.graphiti_embedding_model}\n'
                f'{EMBEDDING_DIM}'
            ).encode()
        ).hexdigest(),
    }
    try:
        job = queue.enqueue(
            'document_ingest',
            payload,
            idempotency_key=idempotency_key,
        )
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        document_id=document.document_id,
        status=job.status.value,
        progress=job.progress,
        stage=job.stage,
        error=job.error,
        result=job.result,
    )


async def ingest_document_work(
    document_id: str,
    repository: DocumentStore,
    graphiti: ZepGraphiti,
    *,
    allow_unresolved_pages: bool,
    expected_embedding_profile_id: str | None = None,
    ingestion_job_id: str | None = None,
    ingestion_lease_token: str | None = None,
    check_cancelled: Callable[[], None] | None = None,
    on_progress: Callable[[str, int, dict[str, int] | None], None] | None = None,
) -> DocumentSummary:
    document = repository.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail='document not found')
    if document.ingest_status == 'completed':
        return _summary(document)

    settings = get_settings()
    embedding_model_id = settings.embedding_model_id or settings.graphiti_embedding_model
    embedding_endpoint = settings.embedding_base_url or 'fastembed-local'
    embedding_profile_id = sha256(
        f'{embedding_endpoint}\n{embedding_model_id}\n{EMBEDDING_DIM}'.encode()
    ).hexdigest()
    if (
        expected_embedding_profile_id is not None
        and embedding_profile_id != expected_embedding_profile_id
    ):
        raise HTTPException(
            status_code=409,
            detail='embedding configuration changed after this job was queued; create a new job',
        )
    try:
        await validate_graph_embedding_dimension(
            graphiti, document.group_id, expected_dimension=EMBEDDING_DIM
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    try:
        repository.claim_embedding_profile(
            group_id=document.group_id,
            profile_id=embedding_profile_id,
            model_id=embedding_model_id,
            dimension=EMBEDDING_DIM,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    try:
        claimed = repository.claim_ingestion(
            document_id,
            allow_unresolved_pages=allow_unresolved_pages,
            job_id=ingestion_job_id,
            lease_token=ingestion_lease_token,
        )
    except DocumentIngestionPreconditionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if claimed is None:
        raise HTTPException(status_code=404, detail='document not found')
    if claimed.ingest_status == 'completed':
        return _summary(claimed)
    document = claimed
    failed_chunk: DocumentChunk | None = None
    try:
        total_chunks = len(document.chunks)
        if on_progress:
            on_progress('ingesting', 5, {'completed_chunks': 0, 'total_chunks': total_chunks})
        for index, chunk in enumerate(document.chunks):
            if check_cancelled:
                check_cancelled()
            failed_chunk = chunk
            await ingest_document_chunk(
                graphiti, document, chunk, ingestion_job_id=ingestion_job_id
            )
            if on_progress:
                on_progress(
                    'ingesting',
                    min(95, 5 + int((index + 1) * 90 / total_chunks)),
                    {'completed_chunks': index + 1, 'total_chunks': total_chunks},
                )
    except JobCancelledError:
        repository.set_ingest_status(
            document_id,
            'failed',
            'Ingestion cancelled by user',
            expected_job_id=ingestion_job_id,
            expected_lease_token=ingestion_lease_token,
            allow_cancelled_lease=True,
        )
        raise
    except LeaseLostError:
        raise
    except Exception as error:
        if isinstance(error, ValidationError):
            try:
                issue_summaries = []
                for issue in error.errors(include_input=False)[:8]:
                    path_parts = issue.get('loc', ())
                    safe_path = '.'.join(
                        str(part)
                        for part in path_parts
                        if isinstance(part, str | int)
                        and re.fullmatch(r'[A-Za-z0-9_-]{1,40}', str(part))
                    )
                    issue_summaries.append(f'{issue.get("type", "unknown")}@{safe_path or "root"}')
                issue_codes = ','.join(issue_summaries)
            except Exception:
                issue_codes = 'unavailable'
        else:
            issue_codes = ''
        logger.error(
            'Graphiti ingestion failed for document %s in graph scope %s: %s '
            'at chunk %s (pages %s-%s, HTTP %s, validation codes %s)',
            document_id,
            document.group_id,
            type(error).__name__,
            failed_chunk.chunk_id if failed_chunk else 'unknown',
            failed_chunk.page_start if failed_chunk else 'unknown',
            failed_chunk.page_end if failed_chunk else 'unknown',
            getattr(error, 'status_code', None),
            issue_codes,
        )
        failed_range = (
            f' for pages {failed_chunk.page_start}-{failed_chunk.page_end}' if failed_chunk else ''
        )
        if isinstance(error, RefusalError):
            detail = f'configured LLM refused to process a document chunk{failed_range}'
            failure_status = status.HTTP_422_UNPROCESSABLE_ENTITY
        else:
            detail = f'Graphiti ingestion failed{failed_range}'
            failure_status = status.HTTP_502_BAD_GATEWAY
        repository.set_ingest_status(
            document_id,
            'failed',
            detail,
            expected_job_id=ingestion_job_id,
            expected_lease_token=ingestion_lease_token,
        )
        raise HTTPException(status_code=failure_status, detail=detail) from None
    ingested = repository.set_ingest_status(
        document_id,
        'completed',
        expected_job_id=ingestion_job_id,
        expected_lease_token=ingestion_lease_token,
    )
    if ingested is None:
        if ingestion_job_id is not None and ingestion_lease_token is not None:
            raise LeaseLostError('document ingestion attempt no longer owns its lease')
        ingested = document
    if on_progress:
        on_progress(
            'completed',
            100,
            {'completed_chunks': len(document.chunks), 'total_chunks': len(document.chunks)},
        )
    return _summary(ingested or document)
