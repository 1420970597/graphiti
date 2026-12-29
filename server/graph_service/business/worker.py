from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from threading import Event
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException

from graph_service.business import jobs as jobs_module
from graph_service.business.answer_validation import (
    ANSWER_VALIDATION_MAX_ATTEMPTS,
    validate_generated_answer,
    validate_generated_think,
    validation_feedback,
)
from graph_service.business.auth import get_business_user_store
from graph_service.business.credential_validation import raise_for_fatal_placeholder_settings
from graph_service.business.document_integrity import (
    DocumentIntegrityError,
    DocumentSourceSnapshotFormatError,
    DocumentSourceSnapshotMismatchError,
    validate_document_source,
)
from graph_service.business.document_store import (
    INGESTION_CANCELLED_ERROR,
    DocumentStore,
)
from graph_service.business.documents_router import (
    IngestionWorkError,
    get_document_store,
    ingest_document_work,
)
from graph_service.business.evidence_packages import (
    attach_evidence_package,
    build_evidence_package,
)
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationRequestConflictError,
    GenerationService,
    GenerationValidationError,
    OpenAICompatibleGenerator,
    _merge_evidence_sources,
    has_unverifiable_generation_stop_reason,
    is_generation_request_conflict_error,
    manual_stop_termination_for_job_payload,
    recover_existing_generation_result,
    resolve_existing_generation_request,
    validate_generation_result_owner,
    validate_stored_generation_result,
)
from graph_service.business.generation_diagnostics import (
    GEN_INTERNAL_FAILED,
    GEN_JOB_TIMEOUT,
    GEN_MODEL_AUTH_FAILED,
    GEN_MODEL_EMPTY_RESPONSE,
    GEN_MODEL_RATE_LIMITED,
    GEN_MODEL_REQUEST_REJECTED,
    GEN_NO_COVERAGE_EVIDENCE,
    GEN_NO_SUPPORTED_SAMPLES,
    GEN_NO_USABLE_QUESTIONS,
    GenerationDiagnostic,
    classify_generation_failure,
    generation_stage_for_failure,
    make_generation_diagnostic,
    public_generation_message,
)
from graph_service.business.health import (
    WORKER_HEARTBEAT_INTERVAL_SECONDS,
    ReadinessReport,
    WorkerHeartbeatTracker,
    check_readiness,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.ingestion_diagnostics import (
    INGEST_DOCUMENT_SCOPE_MISMATCH,
    INGEST_SOURCE_INTEGRITY_FAILED,
    INGEST_SOURCE_SNAPSHOT_INVALID,
    INGEST_SOURCE_SNAPSHOT_MISMATCH,
    IngestionDiagnostic,
    make_ingestion_diagnostic,
)
from graph_service.business.job_authorization import (
    JobAuthorization,
    JobAuthorizationError,
    authorize_job,
)
from graph_service.business.jobs import (
    Job,
    JobCancelledError,
    JobNotFoundError,
    JobStatus,
    LeaseLostError,
    SQLiteJobQueue,
    generation_task_id,
)
from graph_service.business.models import TaskStatus
from graph_service.business.page_enrichment_work import enrich_document_pages_work
from graph_service.business.provider_config import (
    validate_queued_document_ingest_provider_config,
    validate_queued_provider_config,
)
from graph_service.business.public_errors import (
    JOB_PUBLIC_AUTH_ERROR,
    JOB_PUBLIC_FALLBACK_ERROR,
    JOB_PUBLIC_RATE_LIMITED_ERROR,
    JOB_PUBLIC_REJECTED_ERROR,
    JOB_PUBLIC_UNVERIFIED_ERROR,
    public_cancellation_error,
    public_job_error,
    public_job_error_message,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.sample_regeneration import (
    ANSWER_STAGE,
    THINK_STAGE,
    build_regenerated_child,
    plan_regeneration,
    regeneration_result,
    require_regeneration_provider_binding,
    require_regeneration_task,
    verify_return_for_regeneration,
)
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_LINEAGE_METADATA_KEY,
    SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL,
    SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
    SampleReturnStore,
)
from graph_service.business.secret_provider import (
    SecretProviderSnapshot,
    configured_secret_values,
    environment_secret_provider,
    redact_text,
    redacting_logger,
    safe_error_type_name,
)
from graph_service.config import get_settings
from graph_service.zep_graphiti import _create_graphiti_client, initialize_graphiti

logger = redacting_logger(__name__)
LEASE_SECONDS = 180
POLL_SECONDS = 1
DEFAULT_WORKER_CONCURRENCY = 4
MAX_WORKER_CONCURRENCY = 16
QUEUE_ERROR_BACKOFF_SECONDS = 0.25
MAX_QUEUE_ERROR_BACKOFF_SECONDS = 30.0
BASE_RETRY_DELAY_SECONDS = 5.0
MAX_RETRY_DELAY_SECONDS = 60.0
WORKER_HEALTH_HOST = '127.0.0.1'
WORKER_HEALTH_PORT = 8081
WORKER_HEALTH_READ_TIMEOUT_SECONDS = 3.0
MAX_WORKER_HEALTH_REQUEST_BYTES = 8192
CANCEL_DRAIN_SECONDS = 10.0


@dataclass(frozen=True)
class JobTimeLimit:
    """Monotonic wall-clock budget for one claimed job attempt."""

    total_seconds: float
    idle_seconds: float

    def __post_init__(self) -> None:
        if self.total_seconds <= 0 or self.idle_seconds <= 0:
            raise ValueError('job time limits must be positive')


DEFAULT_JOB_TIME_LIMIT = JobTimeLimit(total_seconds=3600.0, idle_seconds=300.0)
# The total budget bounds one attempt end to end; the idle budget bounds time without
# stage or work progress. Lease heartbeats intentionally do not count.
JOB_TIME_LIMITS: dict[str, JobTimeLimit] = {
    'dataset_generation': JobTimeLimit(total_seconds=3600.0, idle_seconds=300.0),
    'document_ingest': JobTimeLimit(total_seconds=14400.0, idle_seconds=900.0),
    'page_enrichment': JobTimeLimit(total_seconds=7200.0, idle_seconds=900.0),
}
JOB_TIMEOUT_ERRORS = {
    'total': 'job timed out after exceeding its total time limit',
    'idle': 'job timed out after exceeding its no-progress time limit',
}
_COMPLETED_UNITS_BY_STAGE = {
    'ingesting': 'completed_chunks',
    'page_enrichment': 'page_index',
    'generating_questions': 'question_generation_calls',
    'generating_answers': 'completed_samples',
}
# Historical generation errors that predate the public generation catalog.
# Projection is exact-match only: the stored text is never copied to a client.
_LEGACY_GENERATION_ERRORS: tuple[tuple[str, str, str | None], ...] = (
    (JOB_PUBLIC_FALLBACK_ERROR, GEN_INTERNAL_FAILED, None),
    (JOB_PUBLIC_RATE_LIMITED_ERROR, GEN_MODEL_RATE_LIMITED, None),
    (JOB_PUBLIC_AUTH_ERROR, GEN_MODEL_AUTH_FAILED, None),
    (JOB_PUBLIC_REJECTED_ERROR, GEN_MODEL_REQUEST_REJECTED, None),
    (
        'think-generation model returned empty content',
        GEN_MODEL_EMPTY_RESPONSE,
        'think_generation',
    ),
    (
        'answer-generation model returned empty content',
        GEN_MODEL_EMPTY_RESPONSE,
        'answer_generation',
    ),
    (
        'No verified graph evidence was retrieved for any coverage goal.',
        GEN_NO_COVERAGE_EVIDENCE,
        'graph_retrieval',
    ),
    (
        'No usable questions were generated for any matched coverage goal.',
        GEN_NO_USABLE_QUESTIONS,
        'question_generation',
    ),
    (
        'No generated question had retrievable evidence for answer generation.',
        GEN_NO_SUPPORTED_SAMPLES,
        'answer_generation',
    ),
)


class _JobProgressWatch:
    """Track monotonic total and no-progress deadlines for one job attempt.

    Expiration is final: once a deadline is reached, later reports cannot
    resurrect the attempt. Within each stage, track the attempt's highest
    reported percent and completed work count so that a rounded percentage can
    stay unchanged while work advances. Repeated reports and lease heartbeats
    never touch this clock.
    """

    def __init__(
        self,
        limit: JobTimeLimit,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._limit = limit
        started = clock()
        self._total_deadline = started + limit.total_seconds
        self._last_progress_at = started
        self._stage_progress: dict[str, tuple[int, int]] = {}
        self._progress_event = asyncio.Event()

    def note_progress(self, stage: str | None, progress: int, *, completed_units: int = 0) -> bool:
        # Once a deadline has passed it is irreversible: a late report must not
        # move the no-progress clock back into the future.
        if self.expired_reason() is not None:
            return False
        key = stage or ''
        previous_progress, previous_units = self._stage_progress.get(key, (-1, -1))
        if progress <= previous_progress and completed_units <= previous_units:
            return False
        self._stage_progress[key] = (
            max(progress, previous_progress),
            max(completed_units, previous_units),
        )
        self._last_progress_at = self._clock()
        self._progress_event.set()
        return True

    def expired_reason(self) -> str | None:
        now = self._clock()
        if now >= self._total_deadline:
            return 'total'
        if now >= self._last_progress_at + self._limit.idle_seconds:
            return 'idle'
        return None

    def _remaining(self) -> float:
        now = self._clock()
        return max(
            0.0,
            min(self._total_deadline, self._last_progress_at + self._limit.idle_seconds) - now,
        )

    async def wait(self) -> str:
        while True:
            self._progress_event.clear()
            reason = self.expired_reason()
            if reason is not None:
                return reason
            try:
                await asyncio.wait_for(self._progress_event.wait(), timeout=self._remaining())
            except TimeoutError:
                continue


def _is_retryable_sqlite_error(error: sqlite3.OperationalError) -> bool:
    error_code = getattr(error, 'sqlite_errorcode', None)
    if isinstance(error_code, int):
        return (error_code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(error).lower()
    return message in {
        'database is locked',
        'database table is locked',
        'database schema is locked',
    }


def _queue_error_backoff(consecutive_errors: int) -> float:
    exponent = min(max(consecutive_errors - 1, 0), 16)
    return min(
        MAX_QUEUE_ERROR_BACKOFF_SECONDS,
        QUEUE_ERROR_BACKOFF_SECONDS * (2**exponent),
    )


def _header_value(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    value = headers.get(name)
    if value is not None:
        return str(value)
    try:
        items = headers.items()
    except AttributeError:
        return None
    for key, candidate in items:
        if isinstance(key, str) and key.lower() == name.lower():
            return str(candidate)
    return None


def _retry_delay_seconds(
    error: Exception,
    attempt: int,
    *,
    now: datetime | None = None,
) -> float:
    fallback = min(
        MAX_RETRY_DELAY_SECONDS,
        BASE_RETRY_DELAY_SECONDS * max(attempt, 1),
    )
    headers: Any = None
    if isinstance(error, httpx.HTTPStatusError):
        headers = error.response.headers
    elif isinstance(error, HTTPException):
        headers = error.headers
    retry_after = _header_value(headers, 'Retry-After')
    if retry_after is None:
        return fallback
    retry_after = retry_after.strip()
    if not retry_after:
        return fallback
    try:
        seconds = float(retry_after)
    except ValueError:
        pass
    else:
        if not isfinite(seconds) or seconds < 0:
            return fallback
        return min(MAX_RETRY_DELAY_SECONDS, seconds)
    try:
        retry_at = parsedate_to_datetime(retry_after)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if retry_at is None:
        return fallback
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    current = now or jobs_module._utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    delay = (retry_at - current).total_seconds()
    if not isfinite(delay):
        return fallback
    return max(0.0, min(MAX_RETRY_DELAY_SECONDS, delay))


def _configured_model_credentials(settings: Any) -> tuple[str, ...]:
    return environment_secret_provider(settings).credential_values()


def _redact_credentials(message: str, credentials: Iterable[str] = ()) -> str:
    values = tuple(credentials) or configured_secret_values()
    return redact_text(message, values)


class BusinessJobWorker:
    def __init__(
        self,
        *,
        queue: SQLiteJobQueue,
        business_repository: BusinessRepository,
        document_store: DocumentStore,
        settings: Any,
        worker_id: str | None = None,
        user_store: BusinessUserStore | None = None,
    ) -> None:
        self.queue = queue
        self.business_repository = business_repository
        self.document_store = document_store
        self.settings = settings
        self.secret_provider = environment_secret_provider(settings)
        self.user_store = user_store
        self.worker_id = worker_id or f'business-worker-{os.getpid()}'
        concurrency = getattr(settings, 'business_worker_concurrency', DEFAULT_WORKER_CONCURRENCY)
        if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or not 1 <= concurrency <= MAX_WORKER_CONCURRENCY
        ):
            raise ValueError(
                f'business_worker_concurrency must be between 1 and {MAX_WORKER_CONCURRENCY}'
            )
        self.concurrency = concurrency
        self._undrained_tasks: set[asyncio.Task[Any]] = set()
        self._active_dispatches: set[asyncio.Task[Any]] = set()
        self.health_tracker = WorkerHeartbeatTracker(
            f'{self.worker_id}-{slot + 1}' for slot in range(self.concurrency)
        )
        self.stop_requested = asyncio.Event()

    def secret_provider_snapshot(self) -> SecretProviderSnapshot:
        """Return safe provider metadata without any credential values."""

        return self.secret_provider.snapshot()

    def rotate_credentials(
        self,
        settings: Any | None = None,
        *,
        rotation_id: str | None = None,
    ) -> SecretProviderSnapshot:
        """Rotate the in-process credential boundary before the next job attempt.

        Callers normally pass a freshly loaded Settings object after updating the
        deployment environment. Replacing credentials at the same provider
        destination keeps queued provider bindings valid; endpoint/model drift is
        still rejected by the normal preflight check.
        """

        if settings is not None:
            self.settings = settings
        if rotation_id is None:
            self.secret_provider = self.secret_provider.rotate(self.settings)
        else:
            self.secret_provider = self.secret_provider.rotate(
                self.settings, rotation_id=rotation_id
            )
        return self.secret_provider.snapshot()

    rotate_secret_provider = rotate_credentials

    def request_stop(self) -> None:
        """Stop claiming new jobs; in-flight jobs keep running until they finish."""
        if self.stop_requested.is_set():
            return
        logger.info(
            'worker %s received a stop request; no new jobs will be claimed',
            self.worker_id,
        )
        self.stop_requested.set()

    async def _sleep_with_heartbeat(self, worker_id: str | None, duration: float) -> None:
        if duration <= 0:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + duration
        while True:
            self.health_tracker.record_heartbeat(worker_id)
            if self.stop_requested.is_set():
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    self.stop_requested.wait(),
                    timeout=min(remaining, WORKER_HEARTBEAT_INTERVAL_SECONDS),
                )

    @staticmethod
    def _token(job: Job) -> str:
        if job.lease_token is None:
            raise LeaseLostError('job lease token is missing')
        return job.lease_token

    def _update_progress(
        self,
        job: Job,
        *,
        stage: str,
        progress: int,
        detail: dict[str, Any] | None,
        watch: _JobProgressWatch | None = None,
    ) -> None:
        self.health_tracker.record_heartbeat(job.lease_owner)
        current_progress = self.queue.get(job.job_id).progress
        self.queue.update_progress(
            job.job_id,
            self._token(job),
            stage=stage,
            progress=max(current_progress, progress),
            detail=detail,
        )
        if watch is not None:
            unit_key = _COMPLETED_UNITS_BY_STAGE.get(stage)
            completed_units = detail.get(unit_key) if detail is not None and unit_key else None
            # The public percentage can carry over from a previous attempt.
            # The watchdog observes progress from this attempt's callbacks.
            watch.note_progress(
                stage,
                progress,
                completed_units=completed_units if type(completed_units) is int else 0,
            )

    def _check_job(self, job: Job, stop_requested: Event) -> None:
        self.health_tracker.record_heartbeat(job.lease_owner)
        if stop_requested.is_set():
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                raise JobCancelledError('job cancellation requested')
            raise LeaseLostError('job execution lease was lost')
        try:
            self.queue.check_cancelled(job.job_id, self._token(job))
        except LeaseLostError:
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                raise JobCancelledError('job cancellation requested') from None
            raise

    async def run_forever(self) -> None:
        raise_for_fatal_placeholder_settings(self.settings)
        await initialize_graphiti(self.settings)
        await asyncio.gather(*(self._run_slot(slot) for slot in range(self.concurrency)))

    async def _run_slot(self, slot: int) -> None:
        worker_id = f'{self.worker_id}-{slot + 1}'
        consecutive_queue_errors = 0
        while not self.stop_requested.is_set():
            self.health_tracker.record_heartbeat(worker_id)
            await self._reserve_dispatch_capacity(worker_id)
            if self.stop_requested.is_set():
                break
            try:
                processed = await self.run_once(worker_id=worker_id)
            except sqlite3.OperationalError as error:
                if not _is_retryable_sqlite_error(error):
                    raise
                consecutive_queue_errors += 1
                delay = _queue_error_backoff(consecutive_queue_errors)
                logger.warning(
                    'worker slot %s encountered a recoverable SQLite error on poll %s; '
                    'retrying in %.2f seconds',
                    worker_id,
                    consecutive_queue_errors,
                    delay,
                )
                await self._sleep_with_heartbeat(worker_id, delay)
                continue

            consecutive_queue_errors = 0
            self.health_tracker.record_heartbeat(worker_id)
            if not processed:
                await self._sleep_with_heartbeat(worker_id, POLL_SECONDS)

    @staticmethod
    def _job_time_limit(job_type: str) -> JobTimeLimit:
        return JOB_TIME_LIMITS.get(job_type, DEFAULT_JOB_TIME_LIMIT)

    async def run_once(self, *, worker_id: str | None = None) -> bool:
        self._reconcile_terminal_jobs()
        job = self.queue.claim_next(worker_id or self.worker_id, lease_seconds=LEASE_SECONDS)
        if job is None:
            return False
        self.health_tracker.record_heartbeat(job.lease_owner)
        cancelled = Event()
        watch = _JobProgressWatch(self._job_time_limit(job.job_type))
        dispatch = asyncio.create_task(self._dispatch(job, cancelled, watch))
        self._track_dispatch(dispatch)
        heartbeat = asyncio.create_task(self._maintain_lease(job, cancelled))
        watchdog = asyncio.create_task(watch.wait())
        try:
            done, _ = await asyncio.wait(
                {dispatch, heartbeat, watchdog}, return_when=asyncio.FIRST_COMPLETED
            )
            if dispatch in done:
                watchdog.cancel()
                await asyncio.gather(watchdog, return_exceptions=True)
                try:
                    result = dispatch.result()
                except JobAuthorizationError as error:
                    self._cancel_revoked_authorization(job, error)
                except (JobCancelledError, LeaseLostError, asyncio.CancelledError):
                    self._settle_cancelled_attempt(job)
                except Exception as error:
                    self._handle_attempt_error(job, error)
                else:
                    self._commit_attempt_result(job, result)
            elif heartbeat in done:
                # The lease heartbeat stopped because the job was cancelled, the lease
                # was lost or re-claimed, or renewal failed. That is its own supervisor
                # signal: do not wait for the normal watchdog deadline, and do not turn
                # an already cancelled or re-claimed job into a timeout failure.
                await self._settle_stopped_lease(job, dispatch)
            else:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                await self._handle_attempt_timeout(job, dispatch, watchdog.result())
        except asyncio.CancelledError:
            # Normal service shutdown: stop the downstream, keep the durable job running
            # so its lease can expire and another worker can reclaim it after restart.
            self._cancel_dispatch(dispatch)
            try:
                drained = await self._drain_task(dispatch, CANCEL_DRAIN_SECONDS)
            except asyncio.CancelledError:
                drained = dispatch.done()
            if not drained:
                self._retain_undrained(dispatch)
            raise
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
        return True

    async def _settle_stopped_lease(self, job: Job, dispatch: asyncio.Task[Any]) -> None:
        """Stop a dispatch whose lease heartbeat already stopped.

        The job may be cancelled, re-claimed by another worker, or terminal. The
        dispatch stays owned until it stops, so slow or absorbed cancellation is
        retained as undrained work instead of being retried in parallel.
        """
        self._cancel_dispatch(dispatch)
        drained = await self._drain_task(dispatch, CANCEL_DRAIN_SECONDS)
        if dispatch.done() and not dispatch.cancelled():
            # Late completion wins: never discard a result the dispatch committed.
            try:
                result = dispatch.result()
            except JobAuthorizationError as error:
                self._cancel_revoked_authorization(job, error)
            except (JobCancelledError, LeaseLostError, asyncio.CancelledError):
                self._settle_cancelled_attempt(job)
            except Exception as error:
                self._handle_attempt_error(job, error)
            else:
                self._commit_attempt_result(job, result)
            return
        if not drained:
            self._retain_undrained(dispatch)
            logger.warning(
                'business job %s did not stop after its lease heartbeat stopped; '
                'keeping it fenced without retrying it in parallel',
                job.job_id,
            )
        self._settle_cancelled_attempt(job)

    @staticmethod
    def _cancel_dispatch(task: asyncio.Task[Any]) -> None:
        # Owned work survives a second cancellation, but there is no reason to
        # deliver one: the first request already starts the bounded drain.
        if not task.done() and not task.cancelling():
            task.cancel()

    async def _handle_attempt_timeout(
        self, job: Job, dispatch: asyncio.Task[Any], reason: str
    ) -> None:
        logger.warning('business job %s exceeded its %s time limit', job.job_id, reason)
        self._cancel_dispatch(dispatch)
        drained = await self._drain_task(dispatch, CANCEL_DRAIN_SECONDS)
        if dispatch.done() and not dispatch.cancelled():
            # Late completion wins: never turn an already committed result into a failure.
            try:
                result = dispatch.result()
            except JobAuthorizationError as error:
                self._cancel_revoked_authorization(job, error)
            except (JobCancelledError, LeaseLostError, asyncio.CancelledError):
                self._settle_cancelled_attempt(job)
            except Exception as error:
                self._handle_attempt_error(job, error)
            else:
                self._commit_attempt_result(job, result)
            return
        if not drained:
            self._retain_undrained(dispatch)
            logger.warning(
                'business job %s did not stop after cancellation; keeping it fenced and '
                'terminal instead of retrying in parallel',
                job.job_id,
            )
        self._settle_timed_out_attempt(job, reason, retryable=drained)

    def _settle_timed_out_attempt(self, job: Job, reason: str, *, retryable: bool) -> None:
        latest = self.queue.get(job.job_id)
        if latest.status is JobStatus.CANCELLED:
            self._record_cancellation(latest)
            self.queue.mark_domain_reconciled(job.job_id)
            return
        if latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
            self._reconcile_terminal_jobs()
            return
        if latest.result is not None:
            # A previous attempt already persisted a result; the queue's recovery
            # path adjudicates it instead of a timeout turning it into a failure.
            logger.warning(
                'business job %s timed out after a result was persisted; '
                'leaving recovery to the queue',
                job.job_id,
            )
            return
        retry_delay_seconds = min(
            MAX_RETRY_DELAY_SECONDS,
            BASE_RETRY_DELAY_SECONDS * max(latest.attempt, 1),
        )
        try:
            failed = self.queue.fail(
                job.job_id,
                self._token(job),
                JOB_TIMEOUT_ERRORS[reason],
                retryable=retryable,
                retry_delay_seconds=retry_delay_seconds,
            )
        except LeaseLostError:
            self._reconcile_terminal_jobs()
            return
        self._sync_task_failure(job, failed)
        if failed.status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}:
            self._reconcile_terminal_jobs()

    def _settle_cancelled_attempt(self, job: Job) -> None:
        with suppress(JobCancelledError, LeaseLostError):
            self.queue.check_cancelled(job.job_id, self._token(job))
        latest = self.queue.get(job.job_id)
        if latest.status is JobStatus.CANCELLED:
            self._record_cancellation(latest)
            self.queue.mark_domain_reconciled(job.job_id)
        elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
            self._reconcile_terminal_jobs()

    def _commit_attempt_result(self, job: Job, result: dict[str, Any]) -> None:
        try:
            completed = self.queue.complete(job.job_id, self._token(job), result=result)
        except LeaseLostError:
            self._reconcile_terminal_jobs()
            return
        if completed.status is JobStatus.CANCELLED:
            self._record_cancellation(completed)
        self.queue.mark_domain_reconciled(job.job_id)

    def _handle_attempt_error(self, job: Job, error: Exception) -> None:
        latest = self.queue.get(job.job_id)
        if latest.status in {JobStatus.CANCELLED, JobStatus.SUCCEEDED, JobStatus.FAILED}:
            self._reconcile_terminal_jobs()
        else:
            credentials = _configured_model_credentials(self.settings)
            generation_diagnostic = _generation_diagnostic_for_failure(
                job,
                latest,
                error,
                self.business_repository,
            )
            public_error = _public_error(
                error,
                credentials,
                generation_diagnostic=generation_diagnostic,
            )
            retryable = _is_retryable(
                error,
                generation_diagnostic=generation_diagnostic,
            )
            retry_delay_seconds = _retry_delay_seconds(
                error,
                job.attempt,
                now=jobs_module._utc_now(),
            )
            try:
                failed = self.queue.fail(
                    job.job_id,
                    self._token(job),
                    public_error,
                    retryable=retryable,
                    retry_delay_seconds=retry_delay_seconds,
                    detail=_failure_event_detail(
                        error,
                        generation_diagnostic=generation_diagnostic,
                    ),
                )
            except LeaseLostError:
                self._reconcile_terminal_jobs()
            else:
                self._sync_task_failure(job, failed)
                if failed.status in {
                    JobStatus.SUCCEEDED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                }:
                    self._reconcile_terminal_jobs()
        logger.warning(
            'business job %s (%s) failed on attempt %s: error_type=%s status=%s retryable=%s',
            job.job_id,
            job.job_type,
            job.attempt,
            _bounded_error_type_name(error),
            _error_status_code(error),
            _is_retryable(error),
        )

    @staticmethod
    async def _drain_task(task: asyncio.Task[Any], timeout: float) -> bool:
        if task.done():
            return True
        done, _ = await asyncio.wait({task}, timeout=timeout)
        return task in done

    def _track_dispatch(self, task: asyncio.Task[Any]) -> None:
        if task in self._active_dispatches:
            return
        self._active_dispatches.add(task)
        task.add_done_callback(self._active_dispatches.discard)

    def _retain_undrained(self, task: asyncio.Task[Any]) -> None:
        self._track_dispatch(task)
        if task in self._undrained_tasks:
            return
        self._undrained_tasks.add(task)
        task.add_done_callback(self._release_undrained)

    def _release_undrained(self, task: asyncio.Task[Any]) -> None:
        self._undrained_tasks.discard(task)
        if task.cancelled():
            return
        with suppress(Exception):
            task.exception()

    async def _reserve_dispatch_capacity(self, worker_id: str) -> None:
        """Wait until in-flight work leaves room for another dispatch.

        Retained drain work still owns a coroutine or a native thread, so it
        keeps consuming one concurrency slot until it actually finishes. That
        bounds normal slots plus orphaned drain work at the configured
        concurrency instead of only bounding retained tasks against each other.
        Heartbeats continue while a slot is blocked so waiting for capacity does
        not make the worker look unhealthy.
        """
        while True:
            for task in list(self._active_dispatches):
                if task.done():
                    self._active_dispatches.discard(task)
            if len(self._active_dispatches) < self.concurrency:
                return
            logger.warning(
                'waiting for %s in-flight job task(s) to drain before claiming more work',
                len(self._active_dispatches),
            )
            self.health_tracker.record_heartbeat(worker_id)
            await asyncio.wait(
                set(self._active_dispatches),
                timeout=WORKER_HEARTBEAT_INTERVAL_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )

    async def _dispatch(
        self, job: Job, cancelled: Event, watch: _JobProgressWatch
    ) -> dict[str, Any]:
        # Re-resolve the persisted account for every claim and retry, before any
        # provider client is constructed or domain state is changed.
        authorization = authorize_job(job, self.user_store)
        if job.job_type == 'dataset_generation':
            return await self._generate(job, cancelled, authorization, watch)
        if job.job_type == 'document_ingest':
            return await self._ingest(job, cancelled, watch)
        if job.job_type == 'page_enrichment':
            return await self._enrich_pages(job, cancelled, watch)
        raise ValueError('unsupported business job type')

    async def _generate(
        self,
        job: Job,
        cancelled: Event,
        authorization: JobAuthorization,
        watch: _JobProgressWatch,
    ) -> dict[str, Any]:
        payload = job.payload
        task_id = UUID(payload['task_id'])
        task = self.business_repository.get_task(task_id)
        if task is None or task.graph_scope != payload['graph_scope']:
            raise ValueError('job task or graph scope is invalid')
        if 'return_id' in payload:
            return await self._regenerate_returned_sample(job, cancelled, authorization, watch)
        request = GenerationRequest.model_validate(payload['request'])
        samples = DatasetSampleRepository(self.business_repository)
        existing_ids = samples.list_sample_ids(task_id=str(task_id))
        if existing_ids:
            if task.task_type != 'dataset_generation':
                raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)
            if (
                task.scenario_id != request.scenario_id
                or task.scenario_snapshot_version != request.scenario_snapshot_version
            ):
                raise GenerationRequestConflictError(GENERATION_REQUEST_MISMATCH_ERROR)
            stored_result = job.result
            if stored_result is not None:
                if has_unverifiable_generation_stop_reason(stored_result):
                    raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)
                validate_generation_result_owner(job, task_id=str(task_id))
                recovered_result = validate_stored_generation_result(
                    stored_result,
                    task_id=str(task_id),
                    sample_ids=existing_ids,
                )
            else:
                matched_jobs = resolve_existing_generation_request(
                    queue=self.queue,
                    job=job,
                    task_id=str(task_id),
                    sample_ids=existing_ids,
                )
                recovered_result = recover_existing_generation_result(
                    matched_jobs,
                    task_id=str(task_id),
                    sample_ids=existing_ids,
                )
                if recovered_result is None:
                    raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)
            current_task = self.business_repository.get_task(task_id)
            if current_task and current_task.status not in {
                TaskStatus.REVIEW,
                TaskStatus.COMPLETED,
                TaskStatus.CANCELLED,
                TaskStatus.FAILED,
            }:
                self.business_repository.update_task(task_id, TaskStatus.REVIEW, 90)
            return recovered_result
        if job.result is not None:
            raise ValueError('stored generation result exists without persisted samples')
        provider_config = validate_queued_provider_config(payload, self.settings)
        if task.status in {
            TaskStatus.QUESTION_GENERATION,
            TaskStatus.THINK_GENERATION,
            TaskStatus.ANSWER_GENERATION,
        }:
            self.business_repository.update_task(task_id, TaskStatus.QUEUED, 0)
        model_id = provider_config.model_id
        generation_parameters = GenerationModelParameters.model_validate(
            payload.get('generation_parameters', {})
        )
        generator = OpenAICompatibleGenerator(
            api_key=self.secret_provider.openai_api_key() or '',
            base_url=provider_config.base_url,
            model_id=model_id,
            parameters=generation_parameters,
        )
        graphiti = _create_graphiti_client(self.settings)
        try:

            def check_cancelled() -> None:
                self._check_job(job, cancelled)

            def progress(stage: str, value: int, detail: dict[str, Any] | None) -> None:
                self._update_progress(
                    job,
                    stage=stage,
                    progress=value,
                    detail=detail,
                    watch=watch,
                )

            def on_termination(termination: dict[str, Any]) -> None:
                try:
                    self.queue.record_generation_termination(
                        job.job_id,
                        termination,
                        lease_token=self._token(job),
                        replace=True,
                    )
                except (LeaseLostError, JobNotFoundError, ValueError, sqlite3.Error):
                    logger.warning('could not record generation termination for job %s', job.job_id)

            service = GenerationService(
                business_repository=self.business_repository,
                sample_repository=samples,
                graphiti=graphiti,
                document_store=self.document_store,
                allowed_corpus_ids=authorization.corpus_ids,
                llm_call=generator,
                model_id=model_id,
                generation_parameters=generation_parameters,
                check_cancelled=check_cancelled,
                on_progress=progress,
                on_termination=on_termination,
                defer_task_failure=True,
                job_id=str(job.job_id),
                job_lease_token=self._token(job),
            )
            result = await service.generate(str(task_id), request)
            return result.model_dump(mode='json')
        finally:
            await graphiti.close()

    async def _regenerate_returned_sample(
        self,
        job: Job,
        cancelled: Event,
        authorization: JobAuthorization,
        watch: _JobProgressWatch,
    ) -> dict[str, Any]:
        """Regenerate think/answer for the one child of a return.

        No graph client is created: the parent's evidence and the stage source
        records are the frozen input, and the original templates, model and
        parameters are recovered from the parent's persisted provenance. The
        return manifest is revalidated before any provider call and again
        inside the child's persistence transaction.
        """

        payload = job.payload
        task_id = str(payload['task_id'])
        return_id = payload.get('return_id')
        parent_sample_id = payload.get('parent_sample_id')
        if (
            not isinstance(return_id, str)
            or not return_id
            or not isinstance(parent_sample_id, str)
            or not parent_sample_id
        ):
            raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
        task = self.business_repository.get_task(UUID(task_id))
        task = require_regeneration_task(task, return_id=return_id)
        if task.graph_scope != payload.get('graph_scope'):
            raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
        samples = DatasetSampleRepository(self.business_repository)
        store = SampleReturnStore(self.business_repository._connection)
        existing_child_id = store.find_child(return_id)
        if existing_child_id is not None:
            existing = samples.get(existing_child_id)
            lineage = (
                existing.metadata.get(SAMPLE_RETURN_LINEAGE_METADATA_KEY) if existing else None
            )
            marker_return_id = lineage.get('return_id') if isinstance(lineage, dict) else lineage
            if existing is None or existing.task_id != task_id or marker_return_id != return_id:
                raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
            return self._stored_regeneration_result(job, existing)
        if task.status in {
            TaskStatus.REVIEW,
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }:
            raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
        provider_config = validate_queued_provider_config(payload, self.settings)
        verified = verify_return_for_regeneration(
            business_repository=self.business_repository,
            queue=self.queue,
            document_store=self.document_store,
            allowed_corpus_ids=authorization.corpus_ids,
            return_id=return_id,
            parent_sample_id=parent_sample_id,
        )
        if verified.task.graph_scope != authorization.graph_scope:
            raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
        require_regeneration_provider_binding(verified.manifest, provider_config)
        plan = plan_regeneration(verified.parent, expected_model_id=provider_config.model_id)

        def progress(stage: str, value: int, detail: dict[str, Any] | None) -> None:
            self._update_progress(job, stage=stage, progress=value, detail=detail, watch=watch)

        scenario_evidence = [
            reference
            for reference in verified.parent.evidence
            if reference.kind == 'scenario_field'
        ]
        validation_evidence = _merge_evidence_sources(plan.answer.evidence, scenario_evidence)
        self.business_repository.update_task(task.task_id, TaskStatus.THINK_GENERATION, 10)
        think: str | None = None
        think_validation: dict[str, Any] | None = None
        if plan.think is not None:
            progress(THINK_STAGE, 30, {'stage': 'think'})
            think_generator = OpenAICompatibleGenerator(
                api_key=self.secret_provider.openai_api_key() or '',
                base_url=provider_config.base_url,
                model_id=provider_config.model_id,
                parameters=plan.think.parameters,
            )
            think_attempts = 0
            for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
                think_attempts = attempt
                think_prompt = plan.think.prompt(verified.parent)
                if think_validation is not None and attempt > 1:
                    think_prompt += validation_feedback(think_validation, stage='think')
                think = (await think_generator(think_prompt)).strip()
                if not think:
                    raise ValueError('think-generation model returned empty content')
                self._check_job(job, cancelled)
                think_validation = validate_generated_think(
                    think=think,
                    template=plan.think.template,
                    template_version=plan.think.template_version,
                    evidence=validation_evidence,
                    scenario_id=verified.parent.scenario_id,
                    scenario_version=verified.parent.scenario_version,
                    scenario_snapshot_id=verified.parent.provenance.scenario_snapshot_id,
                    scenario_context=verified.parent.scenario_context,
                    scenario_evidence_version=verified.parent.metadata.get(
                        'scenario_evidence_version'
                    ),
                )
                if think_validation['status'] == 'passed':
                    break
                self._check_job(job, cancelled)
            if think_validation is None:
                raise GenerationValidationError(
                    'think-generation output failed validation',
                    error_code='GEN_THINK_VALIDATION_FAILED',
                )
            think_validation['attempts'] = think_attempts
            if think_validation['status'] != 'passed':
                raise GenerationValidationError(
                    'think-generation output failed validation',
                    error_code='GEN_THINK_VALIDATION_FAILED',
                )
        self.business_repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
        progress(ANSWER_STAGE, 65, {'stage': 'answer'})
        answer_generator = OpenAICompatibleGenerator(
            api_key=self.secret_provider.openai_api_key() or '',
            base_url=provider_config.base_url,
            model_id=provider_config.model_id,
            parameters=plan.answer.parameters,
        )
        answer_validation: dict[str, Any] | None = None
        answer_attempts = 0
        answer = ''
        for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
            answer_attempts = attempt
            answer_prompt = plan.answer.prompt(verified.parent, think=think)
            if answer_validation is not None and attempt > 1:
                answer_prompt += validation_feedback(answer_validation, stage='answer')
            answer = (await answer_generator(answer_prompt)).strip()
            if not answer:
                raise ValueError('answer-generation model returned empty content')
            self._check_job(job, cancelled)
            answer_validation = validate_generated_answer(
                answer=answer,
                template=plan.answer.template,
                template_version=plan.answer.template_version,
                question=verified.parent.question,
                scenario_context=verified.parent.scenario_context,
                scenario_evidence_version=verified.parent.metadata.get('scenario_evidence_version'),
                evidence=validation_evidence,
                think_validation=think_validation,
                scenario_id=verified.parent.scenario_id,
                scenario_version=verified.parent.scenario_version,
                scenario_snapshot_id=verified.parent.provenance.scenario_snapshot_id,
            )
            if answer_validation['status'] == 'passed':
                break
            self._check_job(job, cancelled)
        if answer_validation is None:
            raise GenerationValidationError(
                'answer-generation output failed validation',
                error_code='GEN_ANSWER_VALIDATION_FAILED',
            )
        answer_validation['attempts'] = answer_attempts
        if think_validation is not None and 'think' in answer_validation:
            answer_validation['think']['attempts'] = think_validation.get('attempts')
        child = build_regenerated_child(
            verified.parent,
            record=verified.record,
            task_id=task_id,
            think=think,
            answer=answer,
            answer_validation=answer_validation,
        )
        child_package = build_evidence_package(
            sample=child,
            task=task,
            snapshot=verified.snapshot,
        )
        child = attach_evidence_package(child, child_package)
        result = regeneration_result(child, task_id=task_id)

        def revalidate() -> None:
            current = verify_return_for_regeneration(
                business_repository=self.business_repository,
                queue=self.queue,
                document_store=self.document_store,
                allowed_corpus_ids=authorization.corpus_ids,
                return_id=return_id,
                parent_sample_id=parent_sample_id,
            )
            if (
                current.record.return_id != verified.record.return_id
                or current.record.post_revision != verified.record.post_revision
            ):
                raise ValueError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
            require_regeneration_provider_binding(current.manifest, provider_config)
            plan_regeneration(current.parent, expected_model_id=provider_config.model_id)
            bound = SampleReturnStore(self.business_repository._connection).find_child(return_id)
            if bound is not None and bound != child.sample_id:
                raise ValueError(SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL)

        samples.persist_regenerated_child(
            child,
            return_id=return_id,
            job_id=str(job.job_id),
            lease_token=self._token(job),
            result=result,
            before_persist=revalidate,
            evidence_package=child_package,
            audit=lambda item: self.business_repository.record_audit(
                actor=str(payload.get('actor') or 'system'),
                action='dataset_sample_regenerated',
                object_ref=item.sample_id,
                method='POST',
                status_code=202,
                commit=False,
                details={
                    'return_id': return_id,
                    'parent_sample_id': parent_sample_id,
                    'job_id': str(job.job_id),
                },
            ),
        )
        return result.model_dump(mode='json')

    def _stored_regeneration_result(
        self,
        job: Job,
        child: Any,
    ) -> dict[str, Any]:
        """Replay a committed child without calling the provider again."""

        task_id = str(job.payload['task_id'])
        if job.result is not None:
            try:
                return validate_stored_generation_result(
                    job.result,
                    task_id=task_id,
                    sample_ids=[child.sample_id],
                )
            except ValueError:
                pass
        return regeneration_result(child, task_id=task_id).model_dump(mode='json')

    async def _ingest(self, job: Job, cancelled: Event, watch: _JobProgressWatch) -> dict[str, Any]:
        payload = job.payload
        requested_document_id = payload['document_id']
        document = self.document_store.get(requested_document_id)
        if (
            document is None
            or document.document_id != requested_document_id
            or document.group_id != payload['graph_scope']
            or document.corpus_id != payload['corpus_id']
        ):
            raise IngestionWorkError(
                make_ingestion_diagnostic(
                    INGEST_DOCUMENT_SCOPE_MISMATCH,
                    document_id=requested_document_id
                    if isinstance(requested_document_id, str)
                    else None,
                )
            )
        snapshot_present = 'source_snapshot_sha256' in payload
        expected_snapshot = payload.get('source_snapshot_sha256')
        if snapshot_present:
            try:
                validate_document_source(
                    document,
                    requested_document_id=requested_document_id,
                    expected_source_snapshot_sha256=expected_snapshot,
                )
            except DocumentIntegrityError as error:
                if isinstance(error, DocumentSourceSnapshotMismatchError):
                    code = INGEST_SOURCE_SNAPSHOT_MISMATCH
                elif isinstance(error, DocumentSourceSnapshotFormatError):
                    code = INGEST_SOURCE_SNAPSHOT_INVALID
                else:
                    code = INGEST_SOURCE_INTEGRITY_FAILED
                raise IngestionWorkError(
                    make_ingestion_diagnostic(code, document_id=requested_document_id)
                ) from error
        validate_queued_document_ingest_provider_config(payload, self.settings)

        graphiti = _create_graphiti_client(
            self.settings,
            disable_malformed_json_retries=True,
        )
        clients = getattr(graphiti, 'clients', None)
        if clients is not None:
            clients.require_entity_context = True
        try:

            def check_cancelled() -> None:
                self._check_job(job, cancelled)

            def progress(stage: str, value: int, detail: dict[str, Any] | None) -> None:
                self._update_progress(
                    job,
                    stage=stage,
                    progress=value,
                    detail=detail,
                    watch=watch,
                )

            work_kwargs: dict[str, Any] = {
                'allow_unresolved_pages': bool(payload.get('allow_unresolved_pages')),
                'expected_embedding_profile_id': payload.get('embedding_profile_id'),
                'expected_graph_extraction_profile': payload.get('graph_extraction_profile'),
                'ingestion_job_id': str(job.job_id),
                'ingestion_lease_token': self._token(job),
                'check_cancelled': check_cancelled,
                'on_progress': progress,
            }
            if snapshot_present:
                work_kwargs['expected_source_snapshot_sha256'] = expected_snapshot
            summary = await ingest_document_work(
                requested_document_id,
                self.document_store,
                graphiti,
                **work_kwargs,
            )
            return summary.model_dump(mode='json')
        finally:
            await graphiti.close()

    async def _enrich_pages(
        self, job: Job, cancelled: Event, watch: _JobProgressWatch
    ) -> dict[str, Any]:
        payload = job.payload
        requested_document_id = payload['document_id']
        document = self.document_store.get(requested_document_id)
        if (
            document is None
            or document.document_id != requested_document_id
            or document.group_id != payload['graph_scope']
            or document.corpus_id != payload['corpus_id']
        ):
            raise ValueError('job document or scope is invalid')
        provider_config = validate_queued_provider_config(payload, self.settings)

        def check_cancelled() -> None:
            self._check_job(job, cancelled)

        def progress(stage: str, value: int, detail: dict[str, Any] | None) -> None:
            self._update_progress(
                job,
                stage=stage,
                progress=value,
                detail=detail,
                watch=watch,
            )

        return await enrich_document_pages_work(
            requested_document_id,
            payload['page_numbers'],
            self.document_store,
            model_id=provider_config.model_id,
            api_key=self.secret_provider.openai_api_key() or '',
            base_url=provider_config.base_url,
            job_id=str(job.job_id),
            lease_token=self._token(job),
            page_concurrency=getattr(self.settings, 'business_page_enrichment_concurrency', 2),
            check_cancelled=check_cancelled,
            on_progress=progress,
        )

    async def _maintain_lease(self, job: Job, cancelled: Event) -> None:
        """Renew the lease until the job is cancelled, lost, or renewal fails.

        Returning is a supervisor signal: run_once stops the dispatch and
        settles the attempt against the queue's current state.
        """
        worker_id = job.lease_owner

        while True:
            await self._sleep_with_heartbeat(worker_id, LEASE_SECONDS / 3)
            self.health_tracker.record_heartbeat(worker_id)
            consecutive_queue_errors = 0
            while True:
                try:
                    await asyncio.to_thread(
                        self.queue.renew_lease,
                        job.job_id,
                        self._token(job),
                        lease_seconds=LEASE_SECONDS,
                    )
                    self.health_tracker.record_heartbeat(worker_id)
                    break
                except JobCancelledError:
                    cancelled.set()
                    return
                except LeaseLostError:
                    cancelled.set()
                    return
                except sqlite3.OperationalError as error:
                    if not _is_retryable_sqlite_error(error):
                        cancelled.set()
                        raise
                    consecutive_queue_errors += 1
                    delay = _queue_error_backoff(consecutive_queue_errors)
                    logger.warning(
                        'worker could not renew lease for job %s due to SQLite contention; '
                        'retrying in %.2f seconds',
                        job.job_id,
                        delay,
                    )
                    await self._sleep_with_heartbeat(worker_id, delay)
                except Exception:
                    cancelled.set()
                    raise

    def _cancel_revoked_authorization(self, job: Job, error: JobAuthorizationError) -> None:
        try:
            cancelled = self.queue.cancel_revoked_authorization(
                job.job_id,
                self._token(job),
                error=str(error),
                reason=error.reason.value,
            )
        except LeaseLostError:
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                self._record_cancellation(latest)
                self.queue.mark_domain_reconciled(job.job_id)
            elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
                self._reconcile_terminal_jobs()
            return
        self._record_cancellation(cancelled)
        self.queue.mark_domain_reconciled(job.job_id)
        logger.info(
            'business job %s was cancelled because its authorization no longer holds (%s)',
            job.job_id,
            error.reason.value,
        )

    def _reconcile_terminal_jobs(self) -> None:
        for job in self.queue.list_unreconciled_terminal_jobs():
            try:
                if job.status is JobStatus.CANCELLED:
                    self._record_cancellation(job)
                elif job.status is JobStatus.FAILED:
                    self._sync_failed_job(job)
                self.queue.mark_domain_reconciled(job.job_id)
            except Exception as error:
                logger.warning(
                    'could not reconcile domain state for job %s (error_type=%s)',
                    job.job_id,
                    _bounded_error_type_name(error),
                )

    def _sync_failed_job(self, job: Job) -> None:
        if job.job_type == 'dataset_generation':
            self._sync_task_failure(job, job)
        elif job.job_type == 'document_ingest':
            # Project a historical stored error the same way the public Job API
            # does; an unverified pre-fix message must not become a new public
            # document error through reconciliation.
            error = public_job_error(job.error) or 'Document ingestion failed'
            self.document_store.reconcile_failed_ingestion(str(job.job_id), error=error)

    def _record_cancellation(self, job: Job) -> None:
        if job.job_type == 'dataset_generation':
            task_id = generation_task_id(job)
            if task_id is None:
                logger.warning('could not synchronize cancellation for job %s', job.job_id)
                return
            if job.error in {None, 'cancelled'}:
                try:
                    termination = manual_stop_termination_for_job_payload(
                        job.payload,
                        stage=job.stage,
                        progress=job.progress,
                    )
                    self.queue.record_generation_termination(
                        job.job_id, termination.model_dump(mode='json')
                    )
                except (LeaseLostError, JobNotFoundError, ValueError, sqlite3.Error):
                    logger.warning('could not record generation termination for job %s', job.job_id)
            self.business_repository.reconcile_generation_task(
                task_id,
                job_id=job.job_id,
                task_status=TaskStatus.CANCELLED,
                error=public_cancellation_error(job.error, 'Cancelled by user'),
            )
        elif job.job_type == 'document_ingest':
            self.document_store.reconcile_cancelled_ingestion(
                str(job.job_id),
                error=public_cancellation_error(job.error, INGESTION_CANCELLED_ERROR),
            )

    def _sync_task_failure(self, job: Job, failed: Job) -> None:
        if job.job_type != 'dataset_generation':
            return
        if is_generation_request_conflict_error(failed.error):
            return
        required_job_status: str | None = None
        required_job_attempt: int | None = None
        if failed.status in {JobStatus.QUEUED, JobStatus.RETRY_WAIT}:
            task_status = TaskStatus.QUEUED
            progress: int | None = 0
            error = None
            # A retry may be claimed again before this reconciliation runs. Only
            # reset the task when the stored job is still the attempt that failed.
            required_job_status = failed.status.value
            required_job_attempt = failed.attempt
        elif failed.status is JobStatus.FAILED:
            task_status = TaskStatus.FAILED
            progress = None
            # The stored value may predate the public catalog; only publish text
            # the same projection accepts.
            error = (
                _public_generation_task_error(job, failed)
                if job.job_type == 'dataset_generation'
                else public_job_error(failed.error)
            )
        else:
            return
        task_id = generation_task_id(job)
        if task_id is None:
            logger.warning('could not synchronize failure for job %s', job.job_id)
            return
        self.business_repository.reconcile_generation_task(
            task_id,
            job_id=job.job_id,
            task_status=task_status,
            progress=progress,
            error=error,
            required_job_status=required_job_status,
            required_job_attempt=required_job_attempt,
        )


def _generation_diagnostic_for_failure(
    job: Job,
    latest: Job,
    error: Exception,
    repository: BusinessRepository,
) -> GenerationDiagnostic | None:
    """Classify a generation failure without changing its exception text."""
    if job.job_type != 'dataset_generation':
        return None
    # Exact trusted business messages already have a fixed public form.
    if (
        isinstance(error, ValueError)
        and public_job_error_message(error) != JOB_PUBLIC_FALLBACK_ERROR
    ):
        return None
    task_id = generation_task_id(job)
    task_status: str | None = None
    if task_id is not None:
        try:
            task = repository.get_task(task_id)
        except Exception:
            task = None
        if task is not None:
            task_status = task.status
    return classify_generation_failure(
        error,
        stage=latest.stage,
        task_status=task_status,
        task_id=str(task_id) if task_id is not None else None,
    )


def _public_generation_task_error(job: Job, failed: Job) -> str:
    """Project a stored generation error onto the public generation catalog."""
    task_id = generation_task_id(job)
    task_id_text = str(task_id) if task_id is not None else None
    stored = failed.error.strip() if isinstance(failed.error, str) else None
    parsed = public_generation_message(stored or '')
    if parsed is not None:
        return parsed
    stage = generation_stage_for_failure(failed.stage, None)
    if stored in {JOB_TIMEOUT_ERRORS['total'], JOB_TIMEOUT_ERRORS['idle']}:
        return make_generation_diagnostic(
            GEN_JOB_TIMEOUT, stage=stage, task_id=task_id_text
        ).public_message()
    for message, code, stage_override in _LEGACY_GENERATION_ERRORS:
        if stored == message:
            return make_generation_diagnostic(
                code,
                stage=stage_override or stage,
                task_id=task_id_text,
            ).public_message()
    projected = public_job_error(stored)
    if projected is not None and projected != JOB_PUBLIC_UNVERIFIED_ERROR:
        return projected
    return make_generation_diagnostic(
        GEN_INTERNAL_FAILED, stage=stage, task_id=task_id_text
    ).public_message()


def _failure_event_detail(
    error: Exception,
    *,
    generation_diagnostic: GenerationDiagnostic | None = None,
) -> dict[str, Any] | None:
    if generation_diagnostic is not None:
        return generation_diagnostic.event_detail()
    diagnostic = getattr(error, 'ingestion_diagnostic', None)
    if isinstance(diagnostic, IngestionDiagnostic):
        return diagnostic.event_detail()
    return None


def _is_retryable(
    error: Exception,
    *,
    generation_diagnostic: GenerationDiagnostic | None = None,
) -> bool:
    if generation_diagnostic is not None:
        return generation_diagnostic.retryable
    diagnostic = getattr(error, 'ingestion_diagnostic', None)
    if isinstance(diagnostic, IngestionDiagnostic):
        return diagnostic.retryable
    if isinstance(error, ValueError):
        return False
    if isinstance(error, HTTPException):
        return error.status_code >= 500 or error.status_code == 429
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500 or error.response.status_code == 429
    if isinstance(error, httpx.HTTPError):
        return True
    return not isinstance(error, KeyError | TypeError)


def _bounded_error_type_name(error: BaseException) -> str:
    return safe_error_type_name(error)


def _error_status_code(error: BaseException) -> int | None:
    status_code = getattr(error, 'status_code', None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    response = getattr(error, 'response', None)
    response_status = getattr(response, 'status_code', None)
    if isinstance(response_status, int) and not isinstance(response_status, bool):
        return response_status
    return None


def _public_error(
    error: Exception,
    credentials: Iterable[str] = (),
    *,
    generation_diagnostic: GenerationDiagnostic | None = None,
) -> str:
    """Return only a fixed public message for a failed job.

    A structured ingestion or generation diagnostic and exact trusted business
    messages are preserved. Any other exception is classified by type and
    status; its own text is never copied into the Job API error field.
    """
    message = (
        generation_diagnostic.public_message()
        if generation_diagnostic is not None
        else public_job_error_message(error)
    )
    if is_generation_request_conflict_error(message):
        return message
    return _redact_credentials(message, credentials)[:1000]


async def main() -> None:
    settings = get_settings()
    provider_metadata = environment_secret_provider(settings).snapshot()
    logger.info(
        'worker starting with secret provider %s (schema=%s, rotation=%s, revision=%s)',
        provider_metadata.provider,
        provider_metadata.provider_version,
        provider_metadata.rotation_id or 'unlabeled',
        provider_metadata.revision,
    )
    queue = SQLiteJobQueue(settings.business_database_path)
    repository = BusinessRepository(settings.business_database_path)
    document_store = get_document_store()
    try:
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=document_store,
            settings=settings,
            user_store=get_business_user_store(),
        )
        loop = asyncio.get_running_loop()
        try:
            # Docker sends SIGTERM on stop; keep the default SIGINT behavior so an
            # interactive Ctrl+C still cancels immediately.
            loop.add_signal_handler(signal.SIGTERM, worker.request_stop)
        except NotImplementedError:
            logger.warning('SIGTERM graceful shutdown is not supported on this platform')
        async with await _start_worker_health_server(worker, settings):
            await worker.run_forever()
    finally:
        queue.close()
        repository.close()


async def _start_worker_health_server(
    worker: BusinessJobWorker,
    settings: Any,
    *,
    host: str | None = None,
    port: int | None = None,
) -> asyncio.Server:
    async def readiness_check() -> ReadinessReport:
        return await check_readiness(
            settings,
            worker_heartbeats=worker.health_tracker,
            include_worker=True,
        )

    async def handle_request(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await _health_probe(reader, writer, readiness_check)

    return await asyncio.start_server(
        handle_request,
        WORKER_HEALTH_HOST if host is None else host,
        WORKER_HEALTH_PORT if port is None else port,
        limit=MAX_WORKER_HEALTH_REQUEST_BYTES,
    )


def _http_health_response(status_code: int, payload: dict[str, Any]) -> bytes:
    reasons = {
        200: 'OK',
        404: 'Not Found',
        405: 'Method Not Allowed',
        503: 'Service Unavailable',
    }
    body = json.dumps(payload, separators=(',', ':'), sort_keys=True).encode('utf-8')
    headers = (
        f'HTTP/1.1 {status_code} {reasons.get(status_code, "OK")}\r\n'
        'Content-Type: application/json\r\n'
        f'Content-Length: {len(body)}\r\n'
        'Cache-Control: no-store\r\n'
        'X-Content-Type-Options: nosniff\r\n'
        'Referrer-Policy: no-referrer\r\n'
        'X-Frame-Options: DENY\r\n'
        'Connection: close\r\n'
        '\r\n'
    ).encode('ascii')
    return headers + body


async def _health_probe(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    readiness_check: Callable[[], Awaitable[ReadinessReport]] | None = None,
) -> None:
    try:
        try:
            request = await asyncio.wait_for(
                reader.readuntil(b'\r\n\r\n'),
                timeout=WORKER_HEALTH_READ_TIMEOUT_SECONDS,
            )
        except (
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            ConnectionError,
            TimeoutError,
        ):
            return
        request_line = request.split(b'\r\n', 1)[0].decode('latin-1', errors='replace')
        parts = request_line.split()
        method = parts[0].upper() if parts else ''
        target = parts[1].split('?', 1)[0] if len(parts) >= 2 else ''
        status_code: int
        payload: dict[str, Any]
        if method != 'GET':
            status_code, payload = 405, {'status': 'method_not_allowed'}
        elif target == '/healthcheck':
            status_code, payload = 200, {'status': 'healthy'}
        elif target == '/readyz':
            report: ReadinessReport | None = None
            if readiness_check is not None:
                try:
                    report = await readiness_check()
                except Exception:
                    report = None
            if report is None:
                status_code = 503
                payload = {
                    'status': 'not_ready',
                    'checks': {'worker': 'unavailable'},
                }
            else:
                status_code, payload = report.status_code, report.as_dict()
        else:
            status_code, payload = 404, {'status': 'not_found'}
        writer.write(_http_health_response(status_code, payload))
        await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()
        with suppress(ConnectionError, OSError):
            await writer.wait_closed()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
