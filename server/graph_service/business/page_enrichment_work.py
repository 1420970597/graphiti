"""HTTP-free page enrichment work executed by the business queue worker.

The documents router keeps transport concerns: request validation, provider
binding, queue admission and the synchronous single-page enrichment route. This
module owns the queued multi-page work so the worker does not import an HTTP
router.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import anyio.to_thread
from business_core.documents import PageContent
from business_core.parsers import PyMuPdfPageParser

from graph_service.business.document_store import (
    DocumentStore,
    StoredOriginalIntegrityError,
    StoredOriginalMissingError,
    page_needs_enrichment,
    read_verified_original,
    require_matching_document_identity,
)
from graph_service.business.jobs import JobCancelledError, LeaseLostError
from graph_service.business.owned_work import await_owned_work
from graph_service.business.page_enrichment import OpenAICompatiblePageEnricher

MAX_PAGE_ENRICHMENT_CONCURRENCY = 4
PAGE_ENRICHMENT_PERSIST_BATCH_SIZE = 25


@dataclass
class _PageEnrichmentOutcome:
    page_number: int
    state: Literal['completed', 'failed', 'skipped']
    expected_page: PageContent | None = None
    page: PageContent | None = None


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
) -> dict[str, Any]:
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
    require_matching_document_identity(document, document_id)
    if document.ingest_status != 'not_started':
        raise ValueError('page enrichment is only allowed before graph ingestion starts')
    selected_pages = page_numbers or [
        page.page_number for page in document.pages if page_needs_enrichment(page)
    ]
    if any(page_number < 1 or page_number > document.page_count for page_number in selected_pages):
        raise ValueError('page number is outside the document range')

    try:
        pdf_bytes = await await_owned_work(
            anyio.to_thread.run_sync(read_verified_original, repository, document)
        )
    except (StoredOriginalMissingError, StoredOriginalIntegrityError) as error:
        raise ValueError(str(error)) from error
    parser = PyMuPdfPageParser()
    enricher = OpenAICompatiblePageEnricher(
        api_key=api_key,
        base_url=base_url,
        model_id=model_id,
    )
    total = len(selected_pages)

    async def process_page(page_number: int) -> _PageEnrichmentOutcome:
        check_cancelled()
        current_document = repository.get(document_id)
        if current_document is None or current_document.ingest_status != 'not_started':
            raise ValueError('document is unavailable for page enrichment')
        require_matching_document_identity(current_document, document_id)
        previous_page = current_document.pages[page_number - 1]
        if not page_needs_enrichment(previous_page):
            return _PageEnrichmentOutcome(page_number=page_number, state='skipped')

        try:
            extracted_text, page_png, has_embedded_images = await await_owned_work(
                anyio.to_thread.run_sync(parser.render_page, pdf_bytes, page_number)
            )
            check_cancelled()
            result = await await_owned_work(
                anyio.to_thread.run_sync(
                    partial(
                        enricher.enrich,
                        document_id=document_id,
                        page_number=page_number,
                        extracted_text=extracted_text,
                        page_png=page_png,
                        has_embedded_images=(has_embedded_images or not extracted_text.strip()),
                    )
                )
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
            return _PageEnrichmentOutcome(
                page_number=page_number,
                state='failed',
                expected_page=previous_page,
                page=failed_page,
            )
        return _PageEnrichmentOutcome(
            page_number=page_number,
            state='completed',
            expected_page=previous_page,
            page=result,
        )

    results: list[tuple[int, str]] = []
    completed_count = 0

    for batch_start in range(0, total, PAGE_ENRICHMENT_PERSIST_BATCH_SIZE):
        batch_pages = selected_pages[batch_start : batch_start + PAGE_ENRICHMENT_PERSIST_BATCH_SIZE]
        batch_results: list[_PageEnrichmentOutcome] = []
        next_page_index = 0

        async def process_batch_pages(
            pages: list[int], outcomes: list[_PageEnrichmentOutcome]
        ) -> None:
            nonlocal next_page_index
            while next_page_index < len(pages):
                page_number = pages[next_page_index]
                next_page_index += 1
                outcomes.append(await process_page(page_number))

        tasks = [
            asyncio.create_task(process_batch_pages(batch_pages, batch_results))
            for _ in range(min(page_concurrency, len(batch_pages)))
        ]
        try:
            if tasks:
                await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            # Each page task owns its thread-pool calls through await_owned_work, so
            # cancelling it waits for an already-running native render or SDK call
            # instead of releasing the coroutine while the thread still runs. This local
            # drain is intentionally unbounded; the worker's bounded supervisor drain
            # retains the whole task subtree when it cannot stop in time.
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        updates = [
            (outcome.expected_page, outcome.page)
            for outcome in batch_results
            if outcome.state in {'completed', 'failed'}
            and outcome.expected_page is not None
            and outcome.page is not None
        ]
        if updates:
            check_cancelled()
            _, persisted_page_numbers = repository.update_pages_for_job(
                document_id=document_id,
                updates=updates,
                job_id=job_id,
                lease_token=lease_token,
            )
            persisted = set(persisted_page_numbers)
            for outcome in batch_results:
                if (
                    outcome.state in {'completed', 'failed'}
                    and outcome.page_number not in persisted
                ):
                    outcome.state = 'skipped'

        for outcome in batch_results:
            results.append((outcome.page_number, outcome.state))
            completed_count += 1
            on_progress(
                'page_enrichment',
                max(1, completed_count * 99 // max(total, 1)),
                {
                    'page_number': outcome.page_number,
                    'page_index': completed_count,
                    'page_count': total,
                    'page_status': outcome.state,
                },
            )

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
        {
            'processed_pages': len(processed),
            'skipped_pages': len(skipped),
            'page_count': total,
            'count_scope': 'current_attempt',
        },
    )
    return {
        'processed_pages': processed,
        'skipped_pages': skipped,
        'failed_pages': failed,
        'count_scope': 'current_attempt',
    }
