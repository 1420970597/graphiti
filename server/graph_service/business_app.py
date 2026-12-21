"""Business B/S API entry point, isolated from the unauthenticated reference API."""

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from graph_service.business.auth import get_business_user_store
from graph_service.business.auth_router import router as auth_router
from graph_service.business.documents_router import get_document_store
from graph_service.business.documents_router import router as documents_router
from graph_service.business.exports import DatasetExportRepository
from graph_service.business.generation_router import router as generation_router
from graph_service.business.graph_router import router as graph_router
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.router import router as business_router
from graph_service.business.source_policy import ensure_source_policy_schema
from graph_service.business.source_policy import router as source_policy_router
from graph_service.config import get_settings
from graph_service.zep_graphiti import initialize_graphiti

EXPORT_CLEANUP_INTERVAL_SECONDS = 60 * 60
logger = logging.getLogger(__name__)


async def _export_expiry_cleanup_loop(
    repository: BusinessRepository, *, interval_seconds: float | None = None
) -> None:
    """Periodically purge expired export payloads without stopping the API on failure."""

    interval = (
        float(EXPORT_CLEANUP_INTERVAL_SECONDS)
        if interval_seconds is None
        else float(interval_seconds)
    )
    if interval <= 0:
        raise ValueError('export cleanup interval must be positive')
    while True:
        await asyncio.sleep(interval)
        try:
            DatasetExportRepository(repository).purge_expired()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception('scheduled dataset export expiry cleanup failed')


@asynccontextmanager
async def lifespan(_: FastAPI):
    user_store = get_business_user_store()
    if not user_store.has_users():
        raise RuntimeError(
            'business user database is empty; configure bootstrap admin credentials for first start'
        )
    get_document_store()
    repository = get_business_repository()
    ensure_source_policy_schema(repository)
    DatasetExportRepository(repository).purge_expired()
    await initialize_graphiti(get_settings())
    cleanup_task = asyncio.create_task(_export_expiry_cleanup_loop(repository))
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


app = FastAPI(
    title='Graphiti Training Data Preparation API',
    version='1.0.0',
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.include_router(auth_router)
app.include_router(business_router)
app.include_router(documents_router)
app.include_router(generation_router)
app.include_router(jobs_router)
app.include_router(graph_router)
app.include_router(source_policy_router)


@app.middleware('http')
async def audit_business_request(request: Request, call_next):
    response = await call_next(request)
    principal = getattr(request.state, 'business_principal', None)
    if principal is not None and request.url.path.startswith('/api/v1/'):
        try:
            get_business_repository().record_audit(
                actor=principal.subject,
                action=request.method,
                object_ref=request.url.path,
                method=request.method,
                status_code=response.status_code,
            )
        except Exception:
            return JSONResponse(
                content={'detail': 'business audit record could not be persisted'},
                status_code=503,
            )
    return response


@app.get('/healthcheck')
async def healthcheck() -> JSONResponse:
    get_business_repository()
    get_document_store()
    return JSONResponse(content={'status': 'healthy'}, status_code=200)
