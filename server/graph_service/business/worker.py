from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from collections.abc import Iterable
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from threading import Event
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException

from graph_service.business import jobs as jobs_module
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
    enrich_document_pages_work,
    get_document_store,
    ingest_document_work,
)
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationService,
    OpenAICompatibleGenerator,
    validate_stored_generation_result,
)
from graph_service.business.ingestion_diagnostics import (
    INGEST_DOCUMENT_SCOPE_MISMATCH,
    INGEST_SOURCE_INTEGRITY_FAILED,
    INGEST_SOURCE_SNAPSHOT_INVALID,
    INGEST_SOURCE_SNAPSHOT_MISMATCH,
    IngestionDiagnostic,
    make_ingestion_diagnostic,
)
from graph_service.business.jobs import (
    Job,
    JobCancelledError,
    JobStatus,
    LeaseLostError,
    SQLiteJobQueue,
)
from graph_service.business.models import TaskStatus
from graph_service.business.provider_config import validate_queued_provider_config
from graph_service.business.repository import BusinessRepository
from graph_service.config import get_settings
from graph_service.zep_graphiti import _create_graphiti_client, initialize_graphiti

logger = logging.getLogger(__name__)
LEASE_SECONDS = 180
POLL_SECONDS = 1
DEFAULT_WORKER_CONCURRENCY = 4
MAX_WORKER_CONCURRENCY = 16
QUEUE_ERROR_BACKOFF_SECONDS = 0.25
MAX_QUEUE_ERROR_BACKOFF_SECONDS = 30.0
BASE_RETRY_DELAY_SECONDS = 5.0
MAX_RETRY_DELAY_SECONDS = 60.0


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


def _add_credential(values: set[str], value: Any) -> None:
    if value is None:
        return
    get_secret_value = getattr(value, 'get_secret_value', None)
    if callable(get_secret_value):
        value = get_secret_value()
    if isinstance(value, str) and value:
        values.add(value)


def _configured_model_credentials(settings: Any) -> tuple[str, ...]:
    values: set[str] = set()
    for name in (
        'openai_api_key',
        'embedding_api_key',
        'llm_api_key',
        'model_api_key',
        'api_key',
        'neo4j_password',
        'business_auth_bootstrap_password',
    ):
        _add_credential(values, getattr(settings, name, None))
    settings_dict = getattr(settings, '__dict__', None)
    if isinstance(settings_dict, dict):
        for name, value in settings_dict.items():
            if name.lower().endswith(('api_key', 'password')):
                _add_credential(values, value)
    return tuple(sorted(values, key=len, reverse=True))


def _redact_credentials(message: str, credentials: Iterable[str] = ()) -> str:
    redacted = message
    for credential in sorted(set(credentials), key=len, reverse=True):
        if credential:
            redacted = redacted.replace(credential, '[redacted]')
    return redacted


class BusinessJobWorker:
    def __init__(
        self,
        *,
        queue: SQLiteJobQueue,
        business_repository: BusinessRepository,
        document_store: DocumentStore,
        settings: Any,
        worker_id: str | None = None,
    ) -> None:
        self.queue = queue
        self.business_repository = business_repository
        self.document_store = document_store
        self.settings = settings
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
    ) -> None:
        current_progress = self.queue.get(job.job_id).progress
        self.queue.update_progress(
            job.job_id,
            self._token(job),
            stage=stage,
            progress=max(current_progress, progress),
            detail=detail,
        )

    def _check_job(self, job: Job, stop_requested: Event) -> None:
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
        await initialize_graphiti(self.settings)
        await asyncio.gather(*(self._run_slot(slot) for slot in range(self.concurrency)))

    async def _run_slot(self, slot: int) -> None:
        worker_id = f'{self.worker_id}-{slot + 1}'
        consecutive_queue_errors = 0
        while True:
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
                await asyncio.sleep(delay)
                continue

            consecutive_queue_errors = 0
            if not processed:
                await asyncio.sleep(POLL_SECONDS)

    async def run_once(self, *, worker_id: str | None = None) -> bool:
        self._reconcile_terminal_jobs()
        job = self.queue.claim_next(worker_id or self.worker_id, lease_seconds=LEASE_SECONDS)
        if job is None:
            return False
        cancelled = Event()
        heartbeat = asyncio.create_task(self._maintain_lease(job, cancelled))
        try:
            result = await self._dispatch(job, cancelled)
            completed = self.queue.complete(job.job_id, self._token(job), result=result)
            if completed.status is JobStatus.CANCELLED:
                self._record_cancellation(completed)
            self.queue.mark_domain_reconciled(job.job_id)
        except JobCancelledError:
            with suppress(JobCancelledError, LeaseLostError):
                self.queue.check_cancelled(job.job_id, self._token(job))
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                self._record_cancellation(latest)
                self.queue.mark_domain_reconciled(job.job_id)
            elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
                self._reconcile_terminal_jobs()
        except LeaseLostError:
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                self._record_cancellation(latest)
                self.queue.mark_domain_reconciled(job.job_id)
            elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
                self._reconcile_terminal_jobs()
        except Exception as error:
            latest = self.queue.get(job.job_id)
            if latest.status in {JobStatus.CANCELLED, JobStatus.SUCCEEDED, JobStatus.FAILED}:
                self._reconcile_terminal_jobs()
            else:
                credentials = _configured_model_credentials(self.settings)
                public_error = _public_error(error, credentials)
                retryable = _is_retryable(error)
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
                        detail=_failure_event_detail(error),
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
                    'business job %s failed on attempt %s with %s',
                    job.job_id,
                    job.attempt,
                    type(error).__name__,
                )
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
        return True

    async def _dispatch(self, job: Job, cancelled: Event) -> dict[str, Any]:
        if job.job_type == 'dataset_generation':
            return await self._generate(job, cancelled)
        if job.job_type == 'document_ingest':
            return await self._ingest(job, cancelled)
        if job.job_type == 'page_enrichment':
            return await self._enrich_pages(job, cancelled)
        raise ValueError('unsupported business job type')

    async def _generate(self, job: Job, cancelled: Event) -> dict[str, Any]:
        payload = job.payload
        task_id = UUID(payload['task_id'])
        task = self.business_repository.get_task(task_id)
        if task is None or task.graph_scope != payload['graph_scope']:
            raise ValueError('job task or graph scope is invalid')
        request = GenerationRequest.model_validate(payload['request'])
        samples = DatasetSampleRepository(self.business_repository)
        existing = samples.list(task_id=str(task_id))
        if existing:
            if task.task_type != 'dataset_generation':
                raise ValueError('job task type is invalid')
            if (
                task.scenario_id != request.scenario_id
                or task.scenario_snapshot_version != request.scenario_snapshot_version
            ):
                raise ValueError('job task does not match the generation request')
            existing_ids = [sample.sample_id for sample in existing]
            if any(sample.task_id != str(task_id) for sample in existing):
                raise ValueError('persisted sample task id does not match the job')
            stored_result = job.result
            if stored_result is not None:
                recovered_result = validate_stored_generation_result(
                    stored_result,
                    task_id=str(task_id),
                    sample_ids=existing_ids,
                )
            else:
                recovered_result = {
                    'task_id': str(task_id),
                    'sample_ids': existing_ids,
                    'status': TaskStatus.REVIEW.value,
                    'question_count': len(existing),
                    'retrieved_evidence_count': None,
                    'duplicate_question_count': None,
                    'unsupported_question_count': None,
                    'coverage_goals': request.coverage_goals,
                    'coverage': None,
                    'uncovered_goals': None,
                    'stop_reason': 'original_result_unavailable',
                    'coverage_note': (
                        'Recovered samples persisted before worker interruption, but the '
                        'original generation result is unavailable for this legacy job. '
                        'Coverage counts, stop reason, and uncovered goals could not be '
                        'restored.'
                    ),
                }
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
            api_key=self.settings.openai_api_key,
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
                )

            service = GenerationService(
                business_repository=self.business_repository,
                sample_repository=samples,
                graphiti=graphiti,
                document_store=self.document_store,
                allowed_corpus_ids=(
                    None if payload.get('all_scopes') else set(payload.get('corpus_ids', []))
                ),
                llm_call=generator,
                model_id=model_id,
                generation_parameters=generation_parameters,
                check_cancelled=check_cancelled,
                on_progress=progress,
                defer_task_failure=True,
                job_id=str(job.job_id),
                job_lease_token=self._token(job),
            )
            result = await service.generate(str(task_id), request)
            return result.model_dump(mode='json')
        finally:
            await graphiti.close()

    async def _ingest(self, job: Job, cancelled: Event) -> dict[str, Any]:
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
                    document_id=requested_document_id if isinstance(requested_document_id, str) else None,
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
        graphiti = _create_graphiti_client(self.settings)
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

    async def _enrich_pages(self, job: Job, cancelled: Event) -> dict[str, Any]:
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
            )

        return await enrich_document_pages_work(
            requested_document_id,
            payload['page_numbers'],
            self.document_store,
            model_id=provider_config.model_id,
            api_key=self.settings.openai_api_key,
            base_url=provider_config.base_url,
            job_id=str(job.job_id),
            lease_token=self._token(job),
            page_concurrency=getattr(self.settings, 'business_page_enrichment_concurrency', 2),
            check_cancelled=check_cancelled,
            on_progress=progress,
        )

    async def _maintain_lease(self, job: Job, cancelled: Event) -> None:
        while True:
            await asyncio.sleep(LEASE_SECONDS / 3)
            consecutive_queue_errors = 0
            while True:
                try:
                    await asyncio.to_thread(
                        self.queue.renew_lease,
                        job.job_id,
                        self._token(job),
                        lease_seconds=LEASE_SECONDS,
                    )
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
                    await asyncio.sleep(delay)
                except Exception:
                    cancelled.set()
                    raise

    def _reconcile_terminal_jobs(self) -> None:
        for job in self.queue.list_unreconciled_terminal_jobs():
            try:
                if job.status is JobStatus.CANCELLED:
                    self._record_cancellation(job)
                elif job.status is JobStatus.FAILED:
                    self._sync_failed_job(job)
                self.queue.mark_domain_reconciled(job.job_id)
            except Exception:
                logger.exception('could not reconcile domain state for job %s', job.job_id)

    def _sync_failed_job(self, job: Job) -> None:
        if job.job_type == 'dataset_generation':
            self._sync_task_failure(job, job)
        elif job.job_type == 'document_ingest':
            error = _redact_credentials(
                job.error or 'Document ingestion failed',
                _configured_model_credentials(self.settings),
            )
            self.document_store.reconcile_failed_ingestion(str(job.job_id), error=error)

    def _record_cancellation(self, job: Job) -> None:
        if job.job_type == 'dataset_generation':
            try:
                task = self.business_repository.get_task(UUID(job.payload['task_id']))
                if task and task.status not in {TaskStatus.CANCELLED, TaskStatus.FAILED}:
                    self.business_repository.update_task(
                        task.task_id, TaskStatus.CANCELLED, task.progress, 'Cancelled by user'
                    )
            except (KeyError, ValueError):
                logger.warning('could not synchronize cancellation for job %s', job.job_id)
        elif job.job_type == 'document_ingest':
            self.document_store.reconcile_cancelled_ingestion(
                str(job.job_id),
                error=INGESTION_CANCELLED_ERROR,
            )

    def _sync_task_failure(self, job: Job, failed: Job) -> None:
        if job.job_type != 'dataset_generation':
            return
        try:
            task = self.business_repository.get_task(UUID(job.payload['task_id']))
            if task is None or task.status in {TaskStatus.CANCELLED, TaskStatus.FAILED}:
                return
            if failed.status in {JobStatus.QUEUED, JobStatus.RETRY_WAIT}:
                self.business_repository.update_task(task.task_id, TaskStatus.QUEUED, 0)
            elif failed.status is JobStatus.FAILED:
                error = (
                    _redact_credentials(
                        failed.error,
                        _configured_model_credentials(self.settings),
                    )
                    if failed.error is not None
                    else None
                )
                self.business_repository.update_task(
                    task.task_id, TaskStatus.FAILED, task.progress, error
                )
        except (KeyError, ValueError):
            logger.warning('could not synchronize failure for job %s', job.job_id)


def _failure_event_detail(error: Exception) -> dict[str, Any] | None:
    diagnostic = getattr(error, 'ingestion_diagnostic', None)
    if isinstance(diagnostic, IngestionDiagnostic):
        return diagnostic.event_detail()
    return None


def _is_retryable(error: Exception) -> bool:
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


def _public_error(error: Exception, credentials: Iterable[str] = ()) -> str:
    diagnostic = getattr(error, 'ingestion_diagnostic', None)
    if isinstance(diagnostic, IngestionDiagnostic):
        message = diagnostic.public_message()
    elif isinstance(error, HTTPException) and isinstance(error.detail, str):
        message = error.detail
    elif isinstance(error, ValueError):
        message = str(error)
    elif isinstance(error, httpx.HTTPStatusError):
        message = f'external provider returned HTTP {error.response.status_code}'
    else:
        message = 'Task failed while calling the configured graph or model service'
    return _redact_credentials(message, credentials)[:1000]


async def main() -> None:
    settings = get_settings()
    queue = SQLiteJobQueue(settings.business_database_path)
    repository = BusinessRepository(settings.business_database_path)
    document_store = get_document_store()
    try:
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=document_store,
            settings=settings,
        )
        async with await asyncio.start_server(_health_probe, '127.0.0.1', 8081):
            await worker.run_forever()
    finally:
        queue.close()
        repository.close()


async def _health_probe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        await reader.read(1024)
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK')
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
