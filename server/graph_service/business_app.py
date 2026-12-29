"""Business B/S API entry point, isolated from the unauthenticated reference API."""

import asyncio
import random
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import PlainTextResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graph_service.business.auth import get_business_user_store
from graph_service.business.auth_router import (
    INVALID_PASSWORD_CHANGE_DETAIL,
    PASSWORD_CHANGE_PATH,
)
from graph_service.business.auth_router import (
    router as auth_router,
)
from graph_service.business.chain_rubric_router import router as chain_rubric_router
from graph_service.business.credential_validation import (
    provider_placeholder_setting_names,
    raise_for_fatal_placeholder_settings,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.documents_router import router as documents_router
from graph_service.business.exports import DatasetExportRepository
from graph_service.business.generation_router import router as generation_router
from graph_service.business.governance_router import router as governance_router
from graph_service.business.graph_router import router as graph_router
from graph_service.business.health import (
    CHECK_UNAVAILABLE,
    ReadinessReport,
    check_readiness,
)
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_body_limit import (
    BusinessDocumentRegistrationAuthMiddleware,
    BusinessRequestBodyLimitMiddleware,
    DocumentRegistrationAdmissionMiddleware,
)
from graph_service.business.request_limits import BUSINESS_REQUEST_LIMIT_ERROR_TYPE
from graph_service.business.retention import (
    BusinessRetention,
    RetentionPolicy,
    RetentionReport,
    available_retention_kinds,
    policy_from_settings,
)
from graph_service.business.router import get_business_repository
from graph_service.business.router import router as business_router
from graph_service.business.secret_provider import (
    configured_secret_values,
    environment_secret_provider,
    redact_data,
    redacting_logger,
    safe_error_type_name,
)
from graph_service.business.source_deletion import ensure_source_deletion_schema
from graph_service.business.source_deletion_router import (
    INVALID_DELETION_REQUEST_DETAIL,
    is_document_deletion_request_path,
)
from graph_service.business.source_deletion_router import router as source_deletion_router
from graph_service.business.source_policy import ensure_source_policy_schema
from graph_service.business.source_policy import router as source_policy_router
from graph_service.business.system_settings_router import router as system_settings_router
from graph_service.config import get_settings
from graph_service.zep_graphiti import initialize_graphiti

EXPORT_CLEANUP_INTERVAL_SECONDS = 60 * 60
BUSINESS_AUDIT_DEGRADED_HEADER = 'X-Business-Audit'
BUSINESS_AUDIT_DEGRADED_VALUE = 'degraded'
_SAFE_HTTP_METHODS = frozenset({'GET', 'HEAD', 'OPTIONS', 'TRACE'})
# Exact allowlist of authenticated, successful, non-sensitive metadata reads
# that an operator may opt into sampling. Nothing else is ever sampled.
_SAMPLEABLE_READ_AUDIT_PATHS = frozenset({'/api/v1/documents/formats'})
logger = redacting_logger(__name__)
_LOGIN_PATH = '/api/v1/auth/login'
_SENSITIVE_VALIDATION_FIELD_MARKERS = (
    'password',
    'secret',
    'token',
    'api_key',
    'credential',
    'authorization',
    'cookie',
)


def _maintenance_sweep_interval(settings: object | None, interval_seconds: float | None) -> float:
    if interval_seconds is not None:
        interval = float(interval_seconds)
    else:
        configured = (
            getattr(settings, 'business_retention_sweep_interval_seconds', None)
            if settings is not None
            else None
        )
        interval = (
            float(EXPORT_CLEANUP_INTERVAL_SECONDS) if configured is None else float(configured)
        )
    if interval <= 0:
        raise ValueError('maintenance sweep interval must be positive')
    return interval


def _run_scheduled_retention(
    repository: BusinessRepository,
    *,
    settings: object | None = None,
    policy: RetentionPolicy | None = None,
    archive_dir: str | None = None,
) -> RetentionReport | None:
    """Run one bounded retention pass for every table family present.

    Missing tables are skipped because the API starts before lazily created
    queue/identity stores may exist. Existing tables only ever clear rows via
    the same verified archive transaction used by the CLI, so concurrent API
    writers, worker restarts and multiple worker replicas stay serialized by
    SQLite ``BEGIN IMMEDIATE`` and in-process locks.
    """

    kinds = available_retention_kinds(repository)
    if not kinds:
        return None
    applied_policy = (
        policy
        if policy is not None
        else (policy_from_settings(settings) if settings is not None else RetentionPolicy())
    )
    resolved_archive_dir = archive_dir
    if resolved_archive_dir is None and settings is not None:
        configured_archive = getattr(settings, 'business_retention_archive_path', None)
        if isinstance(configured_archive, str) and configured_archive.strip():
            resolved_archive_dir = configured_archive
    return BusinessRetention(
        repository, archive_dir=resolved_archive_dir, policy=applied_policy
    ).run(kinds=kinds)


def _run_scheduled_maintenance_once(
    repository: BusinessRepository,
    *,
    settings: object | None = None,
    policy: RetentionPolicy | None = None,
    archive_dir: str | None = None,
) -> None:
    """Run export expiry cleanup and retention independently; failures are logged."""

    try:
        DatasetExportRepository(repository).purge_expired()
    except asyncio.CancelledError:
        raise
    except Exception as error:
        logger.warning(
            'scheduled dataset export expiry cleanup failed (error_type=%s)',
            safe_error_type_name(error),
        )
    try:
        _run_scheduled_retention(
            repository,
            settings=settings,
            policy=policy,
            archive_dir=archive_dir,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        logger.warning(
            'scheduled business retention sweep failed (error_type=%s)',
            safe_error_type_name(error),
        )


async def _export_expiry_cleanup_loop(
    repository: BusinessRepository,
    *,
    interval_seconds: float | None = None,
    settings: object | None = None,
    policy: RetentionPolicy | None = None,
    archive_dir: str | None = None,
) -> None:
    """Periodically purge export payloads and run bounded retention.

    The business API is the single scheduled-maintenance owner. One iteration
    runs export expiry cleanup and the verified retention sweep independently so
    a transient failure in either does not stop the other or later retries.
    """

    interval = _maintenance_sweep_interval(settings, interval_seconds)
    while True:
        await asyncio.sleep(interval)
        await run_in_threadpool(
            _run_scheduled_maintenance_once,
            repository,
            settings=settings,
            policy=policy,
            archive_dir=archive_dir,
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    provider_snapshot = environment_secret_provider(settings).snapshot()
    logger.info(
        'business API starting with secret provider %s (schema=%s, rotation=%s, revision=%s)',
        provider_snapshot.provider,
        provider_snapshot.provider_version,
        provider_snapshot.rotation_id or 'unlabeled',
        provider_snapshot.revision,
    )
    raise_for_fatal_placeholder_settings(settings)
    for name in provider_placeholder_setting_names(settings):
        logger.warning(
            'published example placeholder detected in %s; readiness stays unavailable '
            'until a real provider value is configured',
            name,
        )
    user_store = get_business_user_store()
    if not user_store.has_users():
        raise RuntimeError(
            'business user database is empty; configure bootstrap admin credentials for first start'
        )
    get_document_store()
    repository = get_business_repository()
    ensure_source_policy_schema(repository)
    ensure_source_deletion_schema(repository)
    _run_scheduled_maintenance_once(repository, settings=settings)
    await initialize_graphiti(settings)
    cleanup_task = asyncio.create_task(_export_expiry_cleanup_loop(repository, settings=settings))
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
app.include_router(system_settings_router)
app.include_router(business_router)
app.include_router(documents_router)
app.include_router(chain_rubric_router)
app.include_router(generation_router)
app.include_router(jobs_router)
app.include_router(graph_router)
app.include_router(source_policy_router)
app.include_router(source_deletion_router)
app.include_router(governance_router)

# Starlette wraps middleware in reverse registration order: the body limit is
# registered after auth/admission so it stays outside both. Declared oversized
# requests are rejected with 413 before authentication or a semaphore wait, and
# unauthenticated uploads are rejected with 401 before admission or multipart
# spooling. The audit middleware is added after these so it wraps them, letting
# the framework render body-limit rejections as the fixed 413 instead of a
# generic 400. The header middleware is added last so it stays outermost and
# decorates every rejection.
app.add_middleware(DocumentRegistrationAdmissionMiddleware)
app.add_middleware(BusinessDocumentRegistrationAuthMiddleware)
app.add_middleware(BusinessRequestBodyLimitMiddleware)


_INVALID_LOGIN_REQUEST_DETAIL = 'invalid login request'
_VALIDATION_ERROR_MAX_ITEMS = 64


def _validation_loc_is_sensitive(loc: object) -> bool:
    if not isinstance(loc, list | tuple):
        return False
    return any(
        isinstance(part, str)
        and any(marker in part.casefold() for marker in _SENSITIVE_VALIDATION_FIELD_MARKERS)
        for part in loc
    )


def _sanitize_validation_error(
    error: dict[str, object],
    *,
    strip_body_values: bool,
    secrets: tuple[str, ...],
) -> dict[str, object]:
    if error.get('type') == BUSINESS_REQUEST_LIMIT_ERROR_TYPE:
        bounded = {
            'type': error.get('type', ''),
            'loc': error.get('loc', ()),
            'msg': error.get('msg', ''),
        }
        redacted = redact_data(bounded, secrets)
        return redacted if isinstance(redacted, dict) else bounded
    cleaned = dict(error)
    if strip_body_values or _validation_loc_is_sensitive(cleaned.get('loc')):
        cleaned.pop('input', None)
        cleaned.pop('ctx', None)
    redacted = redact_data(cleaned, secrets)
    return redacted if isinstance(redacted, dict) else cleaned


@app.exception_handler(RequestValidationError)
async def bounded_business_validation_error(
    request: Request, exc: RequestValidationError
) -> Response:
    """Omit raw values from bounded limits and credential-bearing request bodies.

    Pydantic attaches the rejected field or whole request body to each
    validation error as ``input`` (and context as ``ctx``). Request-limit
    errors keep only bounded metadata, credential-bearing routes never echo
    their body values, and any configured secret value is scrubbed from the
    remaining error payload. Fixed messages are returned for password-change,
    login and document-deletion-intake validation failures.
    """

    path = request.url.path
    if request.method == 'POST' and path == PASSWORD_CHANGE_PATH:
        return JSONResponse(
            status_code=422,
            content={'detail': INVALID_PASSWORD_CHANGE_DETAIL},
        )
    if request.method == 'POST' and path == _LOGIN_PATH:
        return JSONResponse(
            status_code=422,
            content={'detail': _INVALID_LOGIN_REQUEST_DETAIL},
        )
    if request.method == 'POST' and is_document_deletion_request_path(path):
        return JSONResponse(
            status_code=422,
            content={'detail': INVALID_DELETION_REQUEST_DETAIL},
        )
    strip_body_values = path == '/api/v1/users' or path.startswith('/api/v1/users/')
    secrets = configured_secret_values()
    errors = exc.errors()
    sanitized = [
        _sanitize_validation_error(
            error,
            strip_body_values=strip_body_values,
            secrets=secrets,
        )
        for error in errors
    ]
    # Preserve FastAPI's default shape while bounding the response size.
    if len(sanitized) > _VALIDATION_ERROR_MAX_ITEMS:
        sanitized = sanitized[:_VALIDATION_ERROR_MAX_ITEMS]
    encoded = redact_data(jsonable_encoder(sanitized), secrets)
    return JSONResponse(status_code=422, content={'detail': encoded})


@app.exception_handler(StarletteHTTPException)
async def sanitized_business_http_error(request: Request, exc: StarletteHTTPException) -> Response:
    """Scrub configured credentials from every HTTP error detail."""

    detail = redact_data(exc.detail, configured_secret_values())
    return JSONResponse(
        status_code=exc.status_code,
        content={'detail': detail},
        headers=exc.headers,
    )


def _skip_sampled_read_audit(request: Request, response: Response) -> bool:
    """Decide whether an opt-in sampled metadata read skips the request audit.

    Sampling is off by default (rate 1.0 keeps full audit). It is restricted to
    an exact allowlist of successful safe-method reads whose response carries no
    user, credential or document material; every write, failure, login and
    transactional audit keeps its unconditional record. A settings failure
    falls back to full audit.
    """

    if request.method not in _SAFE_HTTP_METHODS:
        return False
    if response.status_code >= 400:
        return False
    if request.url.path not in _SAMPLEABLE_READ_AUDIT_PATHS:
        return False
    try:
        rate = float(get_settings().business_audit_read_sample_rate)
    except Exception:
        return False
    if rate >= 1.0:
        return False
    if rate <= 0.0:
        return True
    return random.random() >= rate


@app.middleware('http')
async def audit_business_request(request: Request, call_next):
    """Audit authenticated business requests after their handler has responded.

    This request-level audit is not the transactional audit that protects a
    domain write: handlers such as login, user/role management, exports and
    graph corrections write their own audit inside the same transaction and
    fail closed there. Once a handler has produced a response, replacing it
    with a generic 503 would invite clients to retry an operation that may
    already have committed, so non-safe methods keep the real response and
    expose the audit degradation through a fixed header instead.

    High-frequency read-only metadata may be sampled only when an operator
    opts in; writes, failures and every non-allowlisted read stay fully audited.
    """
    response = await call_next(request)
    principal = getattr(request.state, 'business_principal', None)
    if principal is not None and request.url.path.startswith('/api/v1/'):
        if _skip_sampled_read_audit(request, response):
            return response
        try:
            repository = get_business_repository()
            await run_in_threadpool(
                repository.record_audit,
                actor=principal.subject,
                action=request.method,
                object_ref=request.url.path,
                method=request.method,
                status_code=response.status_code,
            )
        except Exception:
            logger.warning(
                'business request audit could not be persisted (method=%s, status=%s)',
                request.method,
                response.status_code,
            )
            if request.method in _SAFE_HTTP_METHODS:
                return JSONResponse(
                    content={'detail': 'business audit record could not be persisted'},
                    status_code=503,
                )
            response.headers[BUSINESS_AUDIT_DEGRADED_HEADER] = BUSINESS_AUDIT_DEGRADED_VALUE
    return response


def _is_business_api_path(path: str) -> bool:
    return path == '/api/v1' or path.startswith('/api/v1/')


_BUSINESS_HEALTH_PATHS = frozenset({'/healthcheck', '/readyz'})


def _is_business_response_path(path: str) -> bool:
    return _is_business_api_path(path) or path in _BUSINESS_HEALTH_PATHS


def _ensure_cache_control(headers: list[tuple[bytes, bytes]]) -> None:
    cache_control_indexes = [
        index for index, (name, _) in enumerate(headers) if name.lower() == b'cache-control'
    ]
    if not cache_control_indexes:
        headers.append((b'cache-control', b'no-store'))
        return
    has_no_store = any(
        directive.strip().lower() == b'no-store'
        for index in cache_control_indexes
        for directive in headers[index][1].split(b',')
    )
    if has_no_store:
        return
    index = cache_control_indexes[0]
    name, value = headers[index]
    stripped = value.strip()
    if stripped:
        headers[index] = (name, stripped + b', no-store')
    else:
        headers[index] = (name, b'no-store')


def _set_single_header(headers: list[tuple[bytes, bytes]], name: bytes, value: bytes) -> None:
    indexes = [
        index for index, (header_name, _) in enumerate(headers) if header_name.lower() == name
    ]
    if not indexes:
        headers.append((name, value))
        return
    first_index = indexes[0]
    headers[first_index] = (headers[first_index][0], value)
    for index in reversed(indexes[1:]):
        del headers[index]


def _apply_business_api_headers(message: Message) -> None:
    raw_headers = message.get('headers') or []
    headers = [(bytes(name), bytes(value)) for name, value in raw_headers]
    _ensure_cache_control(headers)
    _set_single_header(headers, b'x-content-type-options', b'nosniff')
    _set_single_header(headers, b'referrer-policy', b'no-referrer')
    _set_single_header(headers, b'x-frame-options', b'DENY')
    message['headers'] = headers


class BusinessAPIResponseHeadersMiddleware:
    """Apply uniform caching and security headers to business responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get('type') != 'http' or not _is_business_response_path(
            str(scope.get('path', ''))
        ):
            await self.app(scope, receive, send)
            return

        response_started = False

        async def send_with_business_headers(message: Message) -> None:
            nonlocal response_started
            if message.get('type') == 'http.response.start':
                response_started = True
                _apply_business_api_headers(message)
            await send(message)

        try:
            await self.app(scope, receive, send_with_business_headers)
        except Exception as error:
            if response_started:
                raise
            logger.warning(
                'unhandled exception while serving business response (error_type=%s)',
                safe_error_type_name(error),
            )
            await PlainTextResponse('Internal Server Error', status_code=500)(
                scope, receive, send_with_business_headers
            )


# Added after the audit middleware so it wraps audit-generated failures as well.
app.add_middleware(BusinessAPIResponseHeadersMiddleware)


@app.get('/healthcheck')
async def healthcheck() -> JSONResponse:
    return JSONResponse(content={'status': 'healthy'}, status_code=200)


@app.get('/readyz')
async def readiness() -> JSONResponse:
    try:
        settings = get_settings()
        report = await check_readiness(settings)
    except Exception:
        report = ReadinessReport(
            checks={
                'sqlite': CHECK_UNAVAILABLE,
                'neo4j': CHECK_UNAVAILABLE,
                'llm': CHECK_UNAVAILABLE,
                'embedding': CHECK_UNAVAILABLE,
            }
        )
    return JSONResponse(content=report.as_dict(), status_code=report.status_code)
