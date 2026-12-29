from __future__ import annotations

import sqlite3
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import INGESTION_CANCELLED_ERROR
from graph_service.business.generation import manual_stop_termination_for_job_payload
from graph_service.business.jobs import (
    _FINAL_STAGES,
    MAX_IDEMPOTENCY_KEY_LENGTH,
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
from graph_service.business.public_errors import public_cancellation_error, public_job_error
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.config import get_settings


class ErrorResponse(BaseModel):
    detail: str


NOT_FOUND_RESPONSE = {
    'model': ErrorResponse,
    'description': 'Job not found or not visible to the current principal',
}
FORBIDDEN_RESPONSE = {
    'model': ErrorResponse,
    'description': 'Insufficient business role',
}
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


class JobResponse(BaseModel):
    job_id: UUID
    job_type: str
    task_id: str | None = None
    document_id: str | None = None
    status: str
    progress: int
    stage: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    cancellation_requested: bool = False
    cancellation_effective: bool = False
    cancellation_reason: str | None = None
    page_numbers: list[int] | None = None
    # Server record version: the queue persists it inside the write lock on
    # every state change, so clients can order responses by it instead of by
    # the order in which their own requests were sent.
    updated_at: datetime | None = None


class QueueDepthResponse(BaseModel):
    """Aggregate queue depth for authorized operators, with no user or scope breakdown."""

    active: int
    queued: int
    running: int
    retry_wait: int
    # Seconds since the oldest currently claimable waiting job became available;
    # null when nothing is waiting. Exact aggregate counts below never carry
    # job, actor or scope identifiers.
    oldest_claimable_waiting_age_seconds: float | None
    expired_running_leases: int
    unreconciled_terminal: int
    actor_active: int
    active_limit: int | None = None
    actor_active_limit: int | None = None


@lru_cache
def get_job_queue() -> SQLiteJobQueue:
    settings = get_settings()
    return SQLiteJobQueue(
        settings.business_database_path,
        active_limit=getattr(settings, 'business_job_active_limit', None),
        actor_active_limit=getattr(settings, 'business_job_actor_active_limit', None),
    )


JobQueueDep = Annotated[SQLiteJobQueue, Depends(get_job_queue)]


def validate_idempotency_key_header(idempotency_key: str | None) -> None:
    if idempotency_key is not None and (
        not idempotency_key or len(idempotency_key) > MAX_IDEMPOTENCY_KEY_LENGTH
    ):
        raise HTTPException(
            status_code=422,
            detail=(f'Idempotency-Key must contain 1 to {MAX_IDEMPOTENCY_KEY_LENGTH} characters'),
        )


def _get_document_store():
    from graph_service.business.documents_router import get_document_store

    return get_document_store()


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
    repository: Annotated[BusinessRepository, Depends(get_business_repository)],
    document_store: Annotated[Any, Depends(_get_document_store)],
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


def job_response(job: Job, **overrides: Any) -> JobResponse:
    """Project a queue record onto the public response, reusing every field.

    Enqueue endpoints pass the identifiers they resolved from the request
    (``document_id``/``task_id``) as overrides instead of rebuilding the
    projection by hand, so a new public field such as ``updated_at`` is
    threaded through list, get, cancel and all enqueue responses at once.
    """
    page_numbers = job.payload.get('page_numbers')
    fields: dict[str, Any] = {
        'job_id': job.job_id,
        'job_type': job.job_type,
        'task_id': job.payload.get('task_id'),
        'document_id': job.payload.get('document_id'),
        'status': job.status.value,
        'progress': job.progress,
        'stage': job.stage,
        # The stored value may predate the public catalog; project it on every
        # read instead of rewriting job history.
        'error': public_job_error(job.error),
        'result': job.result,
        'cancellation_requested': job.cancellation_requested,
        'page_numbers': page_numbers if isinstance(page_numbers, list) else None,
        'updated_at': job.updated_at,
    }
    fields.update(overrides)
    if 'cancellation_effective' not in fields:
        if job.status is JobStatus.CANCELLED:
            fields['cancellation_effective'] = True
        elif job.cancellation_requested and job.stage not in _FINAL_STAGES:
            fields['cancellation_effective'] = True
        else:
            fields['cancellation_effective'] = False
    if 'cancellation_reason' not in fields:
        if job.status is JobStatus.CANCELLED:
            fields['cancellation_reason'] = 'cancelled'
        elif job.cancellation_requested and job.stage not in _FINAL_STAGES:
            fields['cancellation_reason'] = 'cancellation_requested'
        else:
            fields['cancellation_reason'] = None
    return JobResponse(**fields)
