from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from contextlib import suppress
from threading import Event
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException

from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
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
)
from graph_service.business.jobs import (
    Job,
    JobCancelledError,
    JobStatus,
    LeaseLostError,
    SQLiteJobQueue,
)
from graph_service.business.models import TaskStatus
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
                self._record_cancellation(job)
            self.queue.mark_domain_reconciled(job.job_id)
        except JobCancelledError:
            with suppress(JobCancelledError, LeaseLostError):
                self.queue.check_cancelled(job.job_id, self._token(job))
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                self._record_cancellation(job)
                self.queue.mark_domain_reconciled(job.job_id)
            elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
                self._reconcile_terminal_jobs()
        except LeaseLostError:
            latest = self.queue.get(job.job_id)
            if latest.status is JobStatus.CANCELLED:
                self._record_cancellation(job)
                self.queue.mark_domain_reconciled(job.job_id)
            elif latest.status in {JobStatus.FAILED, JobStatus.SUCCEEDED}:
                self._reconcile_terminal_jobs()
        except Exception as error:
            latest = self.queue.get(job.job_id)
            if latest.status in {JobStatus.CANCELLED, JobStatus.SUCCEEDED, JobStatus.FAILED}:
                self._reconcile_terminal_jobs()
            else:
                public_error = _public_error(error)
                retryable = _is_retryable(error)
                try:
                    failed = self.queue.fail(
                        job.job_id,
                        self._token(job),
                        public_error,
                        retryable=retryable,
                        retry_delay_seconds=min(60, 5 * job.attempt),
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
        if task.status in {
            TaskStatus.QUESTION_GENERATION,
            TaskStatus.THINK_GENERATION,
            TaskStatus.ANSWER_GENERATION,
        }:
            self.business_repository.update_task(task_id, TaskStatus.QUEUED, 0)
        request = GenerationRequest.model_validate(payload['request'])
        model_id = payload['model_id']
        generation_parameters = GenerationModelParameters.model_validate(
            payload.get('generation_parameters', {})
        )
        generator = OpenAICompatibleGenerator(
            api_key=self.settings.openai_api_key,
            base_url=payload.get('base_url'),
            model_id=model_id,
            parameters=generation_parameters,
        )
        graphiti = _create_graphiti_client(self.settings)
        try:
            samples = DatasetSampleRepository(self.business_repository)
            existing = samples.list(task_id=str(task_id))
            if existing:
                current_task = self.business_repository.get_task(task_id)
                if current_task and current_task.status not in {
                    TaskStatus.REVIEW,
                    TaskStatus.COMPLETED,
                    TaskStatus.CANCELLED,
                    TaskStatus.FAILED,
                }:
                    self.business_repository.update_task(task_id, TaskStatus.REVIEW, 90)
                result = {
                    'task_id': str(task_id),
                    'sample_ids': [sample.sample_id for sample in existing],
                    'status': TaskStatus.REVIEW.value,
                    'question_count': len(existing),
                    'retrieved_evidence_count': sum(
                        1
                        for sample in existing
                        for ref in sample.evidence
                        if ref.kind != 'scenario_field'
                    ),
                    'duplicate_question_count': 0,
                    'unsupported_question_count': 0,
                    'coverage_goals': request.coverage_goals,
                    'coverage': [],
                    'uncovered_goals': [],
                    'stop_reason': 'recovered_after_worker_interruption',
                    'coverage_note': 'Recovered from samples persisted before worker interruption.',
                }
                return result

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
        document = self.document_store.get(payload['document_id'])
        if (
            document is None
            or document.group_id != payload['graph_scope']
            or document.corpus_id != payload['corpus_id']
        ):
            raise ValueError('job document or scope is invalid')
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

            summary = await ingest_document_work(
                document.document_id,
                self.document_store,
                graphiti,
                allow_unresolved_pages=bool(payload.get('allow_unresolved_pages')),
                expected_embedding_profile_id=payload.get('embedding_profile_id'),
                expected_graph_extraction_profile=payload.get('graph_extraction_profile'),
                ingestion_job_id=str(job.job_id),
                ingestion_lease_token=self._token(job),
                check_cancelled=check_cancelled,
                on_progress=progress,
            )
            return summary.model_dump(mode='json')
        finally:
            await graphiti.close()

    async def _enrich_pages(self, job: Job, cancelled: Event) -> dict[str, Any]:
        payload = job.payload
        document = self.document_store.get(payload['document_id'])
        if (
            document is None
            or document.group_id != payload['graph_scope']
            or document.corpus_id != payload['corpus_id']
        ):
            raise ValueError('job document or scope is invalid')
        model_id = payload.get('model_id') or self.settings.model_name
        if not model_id:
            raise ValueError('LLM_MODEL_ID is required for page enrichment')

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
            document.document_id,
            payload['page_numbers'],
            self.document_store,
            model_id=model_id,
            api_key=self.settings.openai_api_key,
            base_url=payload.get('base_url'),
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
            self.document_store.set_ingest_status(
                job.payload['document_id'],
                'failed',
                job.error or 'Document ingestion failed',
                only_if_unclaimed=True,
            )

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
            if job.lease_token:
                self.document_store.set_ingest_status(
                    job.payload['document_id'],
                    'failed',
                    'Ingestion cancelled by user',
                    expected_job_id=str(job.job_id),
                    expected_lease_token=job.lease_token,
                    allow_cancelled_lease=True,
                )
            else:
                self.document_store.set_ingest_status(
                    job.payload['document_id'],
                    'failed',
                    'Ingestion cancelled by user',
                    only_if_unclaimed=True,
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
                self.business_repository.update_task(
                    task.task_id, TaskStatus.FAILED, task.progress, failed.error
                )
        except (KeyError, ValueError):
            logger.warning('could not synchronize failure for job %s', job.job_id)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, ValueError):
        return False
    if isinstance(error, HTTPException):
        return error.status_code >= 500
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500 or error.response.status_code == 429
    if isinstance(error, httpx.HTTPError):
        return True
    return not isinstance(error, KeyError | TypeError)


def _public_error(error: Exception) -> str:
    if isinstance(error, HTTPException) and isinstance(error.detail, str):
        return error.detail[:1000]
    if isinstance(error, ValueError):
        return str(error)[:1000]
    if isinstance(error, httpx.HTTPStatusError):
        return f'external provider returned HTTP {error.response.status_code}'
    return 'Task failed while calling the configured graph or model service'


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
