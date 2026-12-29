"""HTTP-free public contracts for the business job API.

Routers import these response models and projections instead of importing the
jobs router. The fields and cancellation machine codes are versioned API
contracts covered by ``test_business_module_contracts.py``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from graph_service.business.jobs import _FINAL_STAGES, Job, JobStatus
from graph_service.business.public_errors import public_job_error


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
    cancellation_active = job.status is JobStatus.CANCELLED or (
        job.cancellation_requested and job.stage not in _FINAL_STAGES
    )
    if 'cancellation_effective' not in fields:
        fields['cancellation_effective'] = cancellation_active
    if 'cancellation_reason' not in fields:
        if job.status is JobStatus.CANCELLED:
            fields['cancellation_reason'] = 'cancelled'
        elif cancellation_active:
            fields['cancellation_reason'] = 'cancellation_requested'
        else:
            fields['cancellation_reason'] = None
    return JobResponse(**fields)
