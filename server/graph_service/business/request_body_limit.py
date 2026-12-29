"""Scoped ASGI request-body limit for calls to the business API.

The middleware counts the bytes the application actually pulls from the ASGI
``receive`` channel, so it applies to every declared media type and does not
buffer or copy a body that a handler never reads (ordinary reads are
unaffected). A missing, understated or unreliable ``Content-Length`` cannot
bypass the cap because the received bytes are counted as they are consumed.

The only exception is the document registration route
(``POST /api/v1/documents``) with its legitimate ``multipart/form-data``
upload: that route keeps the larger upload bound that matches the web proxy
and streams the file to disk under its own per-file limit. JSON and any other
media type sent to that path, and multipart bodies sent anywhere else, keep the
ordinary business JSON body cap.

Oversized requests receive a fixed 413 ``{"detail": "request body too large"}``
response, which the outer ``BusinessAPIResponseHeadersMiddleware`` decorates
with the normal business API security headers.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from typing import Annotated

from fastapi import Depends
from fastapi.dependencies.models import Dependant
from fastapi.dependencies.utils import get_dependant, solve_dependencies
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graph_service.business.auth import BusinessPrincipal, get_business_principal
from graph_service.business.request_limits import (
    MAX_BUSINESS_JSON_BODY_BYTES,
    MAX_BUSINESS_UPLOAD_BODY_BYTES,
)

BUSINESS_API_PREFIX = '/api/v1'
DOCUMENT_REGISTRATION_PATH = f'{BUSINESS_API_PREFIX}/documents'
REQUEST_BODY_TOO_LARGE_DETAIL = 'request body too large'
INVALID_CONTENT_LENGTH_DETAIL = 'invalid content length'
_MAX_BODY_STATUS = 413
_INVALID_CONTENT_LENGTH_STATUS = 400
_MULTIPART_MEDIA_TYPE = b'multipart/form-data'


class _RequestBodyTooLarge(HTTPException, OSError):
    """Signal from the counting receive for an oversized body.

    It is an ``HTTPException`` so framework body parsing re-raises it instead
    of wrapping it in a generic 400. It also signals a stream read failure
    through ``OSError``, which makes Starlette's multipart parser close any
    files it already opened. The middleware only sends the response itself
    when the framework did not handle the exception.
    """

    def __init__(self) -> None:
        super().__init__(status_code=_MAX_BODY_STATUS, detail=REQUEST_BODY_TOO_LARGE_DETAIL)


def is_business_api_path(path: str) -> bool:
    return path == BUSINESS_API_PREFIX or path.startswith(f'{BUSINESS_API_PREFIX}/')


def _header_values(scope: Scope, name: bytes) -> list[bytes]:
    return [
        bytes(value)
        for header_name, value in scope.get('headers', [])
        if bytes(header_name).lower() == name
    ]


def _first_media_type(scope: Scope) -> bytes:
    """Return the media type FastAPI will see, without parameters.

    Starlette's ``Headers.get`` returns the first occurrence, so inspect the
    same value for every media-type decision.
    """

    values = _header_values(scope, b'content-type')
    if not values:
        return b''
    return values[0].split(b';', 1)[0].strip().lower()


def _is_multipart_content_type(scope: Scope) -> bool:
    return _first_media_type(scope) == _MULTIPART_MEDIA_TYPE


def _is_document_registration(scope: Scope) -> bool:
    """Match the one multipart route exactly as the business router serves it.

    ``POST /api/v1/documents/`` is not the registration route: the router
    redirects the trailing-slash path and the web proxy only raises its body
    cap for the exact registration location, so it keeps the ordinary cap.
    """

    return (
        scope.get('method') == 'POST'
        and str(scope.get('path', '')) == DOCUMENT_REGISTRATION_PATH
        and _is_multipart_content_type(scope)
    )


def _declared_content_length(scope: Scope) -> int | None:
    """Return a trustworthy Content-Length, or None when it must be counted.

    A transfer-encoded body makes Content-Length unreliable (RFC 9112), so the
    middleware falls back to counting received bytes in that case.
    """

    if _header_values(scope, b'transfer-encoding'):
        return None
    values = _header_values(scope, b'content-length')
    if not values:
        return None
    normalized = {value.strip() for value in values}
    if len(normalized) != 1:
        raise ValueError(INVALID_CONTENT_LENGTH_DETAIL)
    raw = normalized.pop()
    if not raw or not raw.isdigit():
        raise ValueError(INVALID_CONTENT_LENGTH_DETAIL)
    return int(raw)


async def _send_json_error(
    send: Send,
    *,
    status_code: int,
    detail: object,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({'detail': detail}, separators=(',', ':')).encode('utf-8')
    response_headers = [
        (b'content-type', b'application/json'),
        (b'content-length', str(len(body)).encode('ascii')),
    ]
    if headers:
        response_headers.extend(headers)
    await send(
        {
            'type': 'http.response.start',
            'status': status_code,
            'headers': response_headers,
        }
    )
    await send({'type': 'http.response.body', 'body': body})


class BusinessRequestBodyLimitMiddleware:
    """Bound business request bodies of any media type as they are received."""

    def __init__(
        self,
        app: ASGIApp,
        max_body_bytes: int = MAX_BUSINESS_JSON_BODY_BYTES,
        max_upload_body_bytes: int = MAX_BUSINESS_UPLOAD_BODY_BYTES,
    ):
        if max_body_bytes <= 0:
            raise ValueError('max_body_bytes must be positive')
        if max_upload_body_bytes < max_body_bytes:
            raise ValueError('max_upload_body_bytes must not be smaller than max_body_bytes')
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.max_upload_body_bytes = max_upload_body_bytes

    def _limit_for(self, scope: Scope) -> int | None:
        if scope.get('type') != 'http' or not is_business_api_path(str(scope.get('path', ''))):
            return None
        if _is_document_registration(scope):
            return self.max_upload_body_bytes
        return self.max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limit = self._limit_for(scope)
        if limit is None:
            await self.app(scope, receive, send)
            return
        try:
            declared_length = _declared_content_length(scope)
        except ValueError:
            await _send_json_error(
                send,
                status_code=_INVALID_CONTENT_LENGTH_STATUS,
                detail=INVALID_CONTENT_LENGTH_DETAIL,
            )
            return
        if declared_length is not None and declared_length > limit:
            await _send_json_error(
                send,
                status_code=_MAX_BODY_STATUS,
                detail=REQUEST_BODY_TOO_LARGE_DETAIL,
            )
            return

        received = 0
        response_started = False

        async def counted_receive() -> Message:
            nonlocal received
            message = await receive()
            if message.get('type') == 'http.request':
                received += len(message.get('body', b''))
                if received > limit:
                    raise _RequestBodyTooLarge
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message.get('type') == 'http.response.start':
                response_started = True
            await send(message)

        try:
            await self.app(scope, counted_receive, tracked_send)
        except _RequestBodyTooLarge:
            # The body was rejected while the application was reading it. A
            # response may only be replaced when nothing has been sent yet;
            # otherwise the committed response is left alone (no double send).
            if response_started:
                return
            await _send_json_error(
                send,
                status_code=_MAX_BODY_STATUS,
                detail=REQUEST_BODY_TOO_LARGE_DETAIL,
            )
        except ClientDisconnect:
            # The peer stopped sending while the application was reading the
            # body. There is nobody left to receive a response, so finish
            # quietly instead of leaking the framework signal or sending a
            # second response after a committed one.
            if response_started:
                raise


# Bounded wait for an upload admission slot before returning an overload
# response. The wait is intentionally short so an overloaded request is rejected
# promptly instead of holding a connection and (potentially) spooling a body.
DOCUMENT_REGISTRATION_ADMISSION_WAIT_SECONDS = 0.1
DOCUMENT_REGISTRATION_CAPACITY_DETAIL = 'document registration is at capacity; retry later'
DOCUMENT_REGISTRATION_RETRY_AFTER_SECONDS = 1


async def _resolve_document_registration_principal(
    principal: Annotated[BusinessPrincipal, Depends(get_business_principal)],
) -> BusinessPrincipal:
    """Expose the login principal as one solvable FastAPI dependency."""

    return principal


_DOCUMENT_REGISTRATION_AUTH_DEPENDANT: Dependant = get_dependant(
    path=DOCUMENT_REGISTRATION_PATH,
    call=_resolve_document_registration_principal,
)


class BusinessDocumentRegistrationAuthMiddleware:
    """Authenticate and authorize document uploads before admission or multipart parsing.

    FastAPI resolves authentication dependencies only after it has read and
    spooled a multipart body. Running the same principal and role checks at the
    ASGI layer first ensures unauthenticated or insufficiently privileged slow
    uploads are rejected without acquiring an upload permit or spooling data.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get('type') != 'http' or not _is_document_registration(scope):
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        try:
            await _resolve_authorized_document_registration_principal(request)
        except HTTPException as error:
            await _send_json_error(
                send,
                status_code=error.status_code,
                detail=error.detail,
                headers=_http_exception_headers(error),
            )
            return
        await self.app(scope, receive, send)


def _http_exception_headers(error: HTTPException) -> list[tuple[bytes, bytes]]:
    if not error.headers:
        return []
    return [
        (name.lower().encode('latin-1'), str(value).encode('latin-1'))
        for name, value in error.headers.items()
    ]


async def _resolve_authorized_document_registration_principal(
    request: Request,
) -> BusinessPrincipal:
    from graph_service.business.documents_router import DOCUMENT_REGISTRATION_ROLES

    scope = request.scope
    previous_inner = scope.get('fastapi_inner_astack')
    previous_function = scope.get('fastapi_function_astack')
    async with AsyncExitStack() as inner_stack, AsyncExitStack() as function_stack:
        scope['fastapi_inner_astack'] = inner_stack
        scope['fastapi_function_astack'] = function_stack
        try:
            solved = await solve_dependencies(
                request=request,
                dependant=_DOCUMENT_REGISTRATION_AUTH_DEPENDANT,
                dependency_overrides_provider=scope.get('app'),
                async_exit_stack=inner_stack,
                embed_body_fields=False,
            )
        finally:
            if previous_inner is None:
                scope.pop('fastapi_inner_astack', None)
            else:
                scope['fastapi_inner_astack'] = previous_inner
            if previous_function is None:
                scope.pop('fastapi_function_astack', None)
            else:
                scope['fastapi_function_astack'] = previous_function
    if solved.errors:
        raise HTTPException(status_code=400, detail='invalid authentication request')
    principal = solved.values.get('principal')
    if not isinstance(principal, BusinessPrincipal):
        raise HTTPException(status_code=503, detail='business API role configuration is invalid')
    if not principal.roles.intersection(DOCUMENT_REGISTRATION_ROLES):
        raise HTTPException(status_code=403, detail='insufficient business role')
    return principal


class DocumentRegistrationAdmissionMiddleware:
    """Admit document uploads before Starlette spools their multipart body.

    Starlette parses multipart uploads before the route handler runs, so the
    per-process registration slot in ``documents_router`` is acquired too late
    to prevent multiple large uploads from being spooled to ``/tmp`` at once.
    This middleware acquires the same single process-local permit before
    calling the downstream application and returns a bounded overload response
    when no slot becomes available in time. It is registered inside the
    body-size limiter and the authentication middleware so declared oversized
    requests are rejected with 413 and unauthenticated requests with 401 before
    any permit is acquired. The downstream handler observes the admission
    marker on ``request.state`` and does not acquire the semaphore again.
    """

    def __init__(
        self,
        app: ASGIApp,
        wait_seconds: float = DOCUMENT_REGISTRATION_ADMISSION_WAIT_SECONDS,
        retry_after_seconds: int = DOCUMENT_REGISTRATION_RETRY_AFTER_SECONDS,
    ) -> None:
        if wait_seconds < 0:
            raise ValueError('wait_seconds must be non-negative')
        if retry_after_seconds < 1:
            raise ValueError('retry_after_seconds must be positive')
        self.app = app
        self.wait_seconds = wait_seconds
        self.retry_after_seconds = retry_after_seconds

    async def _acquire(self, semaphore: asyncio.Semaphore) -> bool:
        if self.wait_seconds == 0:
            # ``asyncio.wait_for(..., timeout=0)`` can cancel an acquire that
            # would succeed immediately, so handle the zero-wait case without
            # waiting and only reject when no permit is actually free.
            if semaphore.locked():
                return False
            await semaphore.acquire()
            return True
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=self.wait_seconds)
        except TimeoutError:
            return False
        return True

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get('type') != 'http' or not _is_document_registration(scope):
            await self.app(scope, receive, send)
            return

        from graph_service.business.documents_router import _registration_semaphore

        semaphore = _registration_semaphore()
        acquired = False
        try:
            acquired = await self._acquire(semaphore)
            if not acquired:
                await _send_json_error(
                    send,
                    status_code=429,
                    detail=DOCUMENT_REGISTRATION_CAPACITY_DETAIL,
                    headers=[
                        (
                            b'retry-after',
                            str(self.retry_after_seconds).encode('ascii'),
                        )
                    ],
                )
                return
            scope.setdefault('state', {})['document_registration_admitted'] = True
            await self.app(scope, receive, send)
        finally:
            if acquired:
                semaphore.release()
