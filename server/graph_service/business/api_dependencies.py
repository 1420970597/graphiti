"""FastAPI dependency providers shared by the business HTTP routers.

The providers live outside the routers so routers depend on explicit shared
contracts instead of importing each other. Domain and worker modules never
import this module.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException

from graph_service.business.document_store import DocumentStore
from graph_service.business.jobs import MAX_IDEMPOTENCY_KEY_LENGTH, SQLiteJobQueue
from graph_service.business.model_admission import (
    DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY,
    DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT,
    DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS,
    DEFAULT_MODEL_CALL_CONCURRENCY,
    ModelCallAdmission,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.storage import get_document_store
from graph_service.config import ZepEnvDep, get_settings


@lru_cache
def get_business_repository() -> BusinessRepository:
    settings = get_settings()
    database_path = getattr(settings, 'business_database_path', 'business.db')
    return BusinessRepository(
        database_path,
        scenario_review_separation=getattr(settings, 'business_scenario_review_separation', False),
        export_download_validity_days=settings.business_export_download_validity_days,
    )


BusinessRepositoryDep = Annotated[BusinessRepository, Depends(get_business_repository)]


DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]


def get_model_call_admission(
    business_repository: BusinessRepositoryDep,
    settings: ZepEnvDep,
) -> ModelCallAdmission:
    """Build the shared synchronous model-call ledger for the current database.

    The ledger is stateless apart from the repository connection and table, so
    one instance per request is enough and tests that override the business
    repository automatically isolate it.
    """

    return ModelCallAdmission(
        business_repository,
        global_limit=getattr(
            settings,
            'business_model_call_concurrency',
            DEFAULT_MODEL_CALL_CONCURRENCY,
        ),
        actor_limit=getattr(
            settings,
            'business_model_call_actor_concurrency',
            DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY,
        ),
        actor_window_limit=getattr(
            settings,
            'business_model_call_actor_window_limit',
            DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT,
        ),
        actor_window_seconds=getattr(
            settings,
            'business_model_call_actor_window_seconds',
            DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS,
        ),
    )


ModelCallAdmissionDep = Annotated[ModelCallAdmission, Depends(get_model_call_admission)]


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
