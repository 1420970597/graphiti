from __future__ import annotations

import sqlite3
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool

from graph_service.business.api_dependencies import (
    BusinessRepositoryDep,
    DocumentStoreDep,
    JobQueueDep,
    get_document_store,
    get_job_queue as get_job_queue,
    validate_idempotency_key_header as validate_idempotency_key_header,
)
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import INGESTION_CANCELLED_ERROR
from graph_service.business.generation import manual_stop_termination_for_job_payload
from graph_service.business.job_contracts import (
    FORBIDDEN_RESPONSE,
    NOT_FOUND_RESPONSE,
    ErrorResponse,
    JobResponse,
    QueueDepthResponse,
    job_response,
)
from graph_service.business.jobs import (
    Job,
    JobEvent,
    JobEventPage,
    JobNotFoundError,
    JobStatus,
    QueueDepth,
    SQLiteJobQueue,
    generation_task_id,
)
from graph_service.business.models import TaskStatus
from graph_service.business.public_errors import public_cancellation_error
from graph_service.business.repository import BusinessRepository

JOB_LIST_PAGE_HEADERS = {
    'X-Total-Count': {
        'description': 'Total visible jobs matching the filters',
        'schema': {'type': 'integer', 'minimum': 0},
    },
    'X-Limit': {
        'description': 'Effective page limit',
        'schema': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
    },
    'X-Offset': {
        'description': 'Effective zero-based offset within the visible ordered jobs',
        'schema': {'type': 'integer', 'minimum': 0},
    },
    'X-Next-Offset': {
        'description': 'Offset of the next older visible page; omitted on the final page',
        'schema': {'type': 'integer', 'minimum': 0},
    },
}
JOB_EVENT_PAGE_HEADERS = {
    'X-Total-Count': {
        'description': 'Total persisted events for this visible job',
        'schema': {'type': 'integer', 'minimum': 0},
    },
    'X-Limit': {
        'description': 'Effective event window limit',
        'schema': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
    },
    'X-Has-More': {
        'description': 'Whether events older than the returned window remain',
        'schema': {'type': 'string', 'enum': ['true', 'false']},
    },
    'X-Next-Before-Event-Id': {
        'description': 'Cursor for the next older event window; omitted when no older events remain',
        'schema': {'type': 'integer', 'minimum': 1},
    },
}
router = APIRouter(
    prefix='/api/v1',
    tags=['jobs'],
    dependencies=[Depends(get_business_principal)],
    responses={
        401: {
            'model': ErrorResponse,
            'description': 'Authentication required or bearer session invalid',
            'headers': {
                'WWW-Authenticate': {
                    'description': 'Bearer authentication challenge',
                    'schema': {'type': 'string'},
                }
            },
        }
    },
)


_get_document_store = get_document_store


@router.get(
    '/jobs',
    response_model=list[JobResponse],
    responses={200: {'headers': JOB_LIST_PAGE_HEADERS}},
)
async def list_jobs(
    queue: JobQueueDep,
    principal: BusinessPrincipalDep,
    response: Response,
    status_filter: Annotated[list[JobStatus] | None, Query(alias='status')] = None,
    job_type: str | None = Query(default=None, min_length=1, max_length=100),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[JobResponse]:
    page = await run_in_threadpool(
        queue.list_jobs_page,
        statuses=set(status_filter) if status_filter else None,
        job_type=job_type,
        limit=limit,
        offset=offset,
        scope_visibility=True,
        can_access_all_scopes=principal.can_access_all_scopes,
        graph_scopes=principal.graph_scopes,
        corpus_ids=principal.corpus_ids,
    )
    visible: list[JobResponse] = []
    for job in page.jobs:
        try:
            _require_access(job, principal)
        except HTTPException as error:
            if error.status_code == 404:
                continue
            raise
        visible.append(job_response(job))
    response.headers['X-Total-Count'] = str(page.total)
    response.headers['X-Limit'] = str(limit)
    response.headers['X-Offset'] = str(offset)
    next_offset = offset + len(visible)
    if next_offset < page.total:
        response.headers['X-Next-Offset'] = str(next_offset)
    return visible


@router.get(
    '/jobs/queue-depth',
    response_model=QueueDepthResponse,
    dependencies=[Depends(require_roles('system_admin', 'data_admin'))],
    responses={403: FORBIDDEN_RESPONSE},
)
async def get_queue_depth(
    queue: JobQueueDep, principal: BusinessPrincipalDep
) -> QueueDepthResponse:
    def snapshot() -> tuple[QueueDepth, int]:
        return (
            queue.queue_depth(),
            queue.active_job_count(actor_subject=principal.subject),
        )

    depth, actor_active = await run_in_threadpool(snapshot)
    return QueueDepthResponse(
        active=depth.active,
        queued=depth.queued,
        running=depth.running,
        retry_wait=depth.retry_wait,
        oldest_claimable_waiting_age_seconds=depth.oldest_claimable_waiting_age_seconds,
        expired_running_leases=depth.expired_running_leases,
        unreconciled_terminal=depth.unreconciled_terminal,
        actor_active=actor_active,
        active_limit=queue.active_limit,
        actor_active_limit=queue.actor_active_limit,
    )


@router.get('/jobs/{job_id}', response_model=JobResponse, responses={404: NOT_FOUND_RESPONSE})
async def get_job(job_id: UUID, queue: JobQueueDep, principal: BusinessPrincipalDep) -> JobResponse:
    job = await run_in_threadpool(_get_job, queue, job_id)
    _require_access(job, principal)
    return job_response(job)


def _load_job_events(
    queue: SQLiteJobQueue,
    job_id: UUID,
    principal: BusinessPrincipal,
    limit: int,
    before_event_id: int | None,
) -> JobEventPage:
    job = _get_job(queue, job_id)
    _require_access(job, principal)
    return queue.list_events_page(job_id, limit=limit, before_event_id=before_event_id)


@router.get(
    '/jobs/{job_id}/events',
    response_model=list[JobEvent],
    responses={200: {'headers': JOB_EVENT_PAGE_HEADERS}, 404: NOT_FOUND_RESPONSE},
)
async def list_job_events(
    job_id: UUID,
    queue: JobQueueDep,
    principal: BusinessPrincipalDep,
    response: Response,
    limit: int = Query(default=100, ge=1, le=1000),
    before_event_id: int | None = Query(default=None, ge=1),
) -> list[JobEvent]:
    page = await run_in_threadpool(
        _load_job_events, queue, job_id, principal, limit, before_event_id
    )
    response.headers['X-Total-Count'] = str(page.total)
    response.headers['X-Limit'] = str(limit)
    response.headers['X-Has-More'] = 'true' if page.has_more else 'false'
    if page.next_before_event_id is not None:
        response.headers['X-Next-Before-Event-Id'] = str(page.next_before_event_id)
    return page.events


def _cancel_job_request(
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    document_store: Any,
    job_id: UUID,
    principal: BusinessPrincipal,
) -> JobResponse:
    job = _get_job(queue, job_id)
    _require_access(job, principal)
    try:
        was_terminal = job.status in {
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
        outcome = queue.request_cancel_with_outcome(job_id)
        cancelled = outcome.job
        if cancelled.status is JobStatus.CANCELLED:
            # The same atomic path as the worker: it re-checks the task and job
            # ownership in one repository transaction and preserves committed
            # review/completed output or a newer job's progress. A repeated
            # cancel still synchronizes a job an earlier DB error left pending.
            if cancelled.job_type == 'dataset_generation':
                task_id = generation_task_id(cancelled)
                if task_id is not None:
                    repository.reconcile_generation_task(
                        task_id,
                        job_id=cancelled.job_id,
                        task_status=TaskStatus.CANCELLED,
                        error=public_cancellation_error(cancelled.error, 'Cancelled by user'),
                    )
                    if cancelled.error in {None, 'cancelled'}:
                        try:
                            termination = manual_stop_termination_for_job_payload(
                                cancelled.payload,
                                stage=cancelled.stage,
                                progress=cancelled.progress,
                            )
                            queue.record_generation_termination(
                                cancelled.job_id,
                                termination.model_dump(mode='json'),
                            )
                        except (ValueError, sqlite3.Error):
                            # Cancellation and task reconciliation already committed;
                            # terminal reconciliation can still record a fallback event.
                            pass
            if cancelled.job_type == 'document_ingest':
                document_store.reconcile_cancelled_ingestion(
                    str(cancelled.job_id),
                    error=INGESTION_CANCELLED_ERROR,
                    release_unclaimed=not was_terminal or not cancelled.domain_reconciled,
                    release_failed=not was_terminal,
                )
            if not cancelled.domain_reconciled:
                queue.mark_domain_reconciled(job_id)
        return job_response(
            cancelled,
            cancellation_effective=outcome.effective,
            cancellation_reason=outcome.reason,
        )
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail='job not found') from error


@router.post(
    '/jobs/{job_id}/cancel',
    response_model=JobResponse,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
    responses={403: FORBIDDEN_RESPONSE, 404: NOT_FOUND_RESPONSE},
)
async def cancel_job(
    job_id: UUID,
    queue: JobQueueDep,
    principal: BusinessPrincipalDep,
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
) -> JobResponse:
    return await run_in_threadpool(
        _cancel_job_request,
        queue,
        repository,
        document_store,
        job_id,
        principal,
    )


def _get_job(queue: SQLiteJobQueue, job_id: UUID) -> Job:
    try:
        return queue.get(job_id)
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail='job not found') from error


def _require_access(job: Job, principal: BusinessPrincipalDep) -> None:
    graph_scope = job.payload.get('graph_scope')
    if not isinstance(graph_scope, str):
        raise HTTPException(status_code=404, detail='job not found')
    try:
        require_graph_scope(principal, graph_scope)
    except HTTPException as error:
        raise HTTPException(status_code=404, detail='job not found') from error
    if not principal.can_access_all_scopes:
        if job.payload.get('all_scopes') is True:
            raise HTTPException(status_code=404, detail='job not found')
        corpus_ids = job.payload.get('corpus_ids')
        if corpus_ids is None:
            corpus_id = job.payload.get('corpus_id')
            corpus_ids = [corpus_id] if isinstance(corpus_id, str) else None
        if (
            not isinstance(corpus_ids, list)
            or not all(isinstance(item, str) for item in corpus_ids)
            or not set(corpus_ids).issubset(principal.corpus_ids or set())
        ):
            raise HTTPException(status_code=404, detail='job not found')
