"""Scoped ASGI request-body limit for JSON calls to the business API.

The middleware runs before FastAPI decodes a JSON body. It skips multipart and
form bodies so document uploads keep their existing streaming limits, and it
counts the bytes actually received, so a missing or understated
``Content-Length`` cannot bypass the cap. Oversized requests receive a fixed
413 ``{"detail": "request body too large"}`` response, which the outer
``BusinessAPIResponseHeadersMiddleware`` decorates with the normal business API
security headers.
"""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graph_service.business.request_limits import MAX_BUSINESS_JSON_BODY_BYTES

BUSINESS_API_PREFIX = '/api/v1'
REQUEST_BODY_TOO_LARGE_DETAIL = 'request body too large'
INVALID_CONTENT_LENGTH_DETAIL = 'invalid content length'
_MAX_BODY_STATUS = 413
_INVALID_CONTENT_LENGTH_STATUS = 400


def is_business_api_path(path: str) -> bool:
    return path == BUSINESS_API_PREFIX or path.startswith(f'{BUSINESS_API_PREFIX}/')


def _header_values(scope: Scope, name: bytes) -> list[bytes]:
    return [
        bytes(value)
        for header_name, value in scope.get('headers', [])
        if bytes(header_name).lower() == name
    ]


def _is_json_content_type(scope: Scope) -> bool:
    values = _header_values(scope, b'content-type')
    if not values:
        # FastAPI decodes a body without a content type as JSON.
        return True
    # Starlette's Headers.get returns the first occurrence, so inspect the
    # same value FastAPI will use.
    media_type = values[0].split(b';', 1)[0].strip().lower()
    if not media_type:
        return True
    if media_type == b'application/json':
        return True
    main_type, separator, sub_type = media_type.partition(b'/')
    return bool(separator) and main_type == b'application' and sub_type.endswith(b'+json')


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


async def _send_json_error(send: Send, *, status_code: int, detail: str) -> None:
    body = json.dumps({'detail': detail}, separators=(',', ':')).encode('utf-8')
    await send(
        {
            'type': 'http.response.start',
            'status': status_code,
            'headers': [
                (b'content-type', b'application/json'),
                (b'content-length', str(len(body)).encode('ascii')),
            ],
        }
    )
    await send({'type': 'http.response.body', 'body': body})


class BusinessJSONBodyLimitMiddleware:
    """Bound JSON request bodies on ``/api/v1`` before they are decoded."""

    def __init__(self, app: ASGIApp, max_body_bytes: int = MAX_BUSINESS_JSON_BODY_BYTES):
        if max_body_bytes <= 0:
            raise ValueError('max_body_bytes must be positive')
        self.app = app
        self.max_body_bytes = max_body_bytes

    def _applies_to(self, scope: Scope) -> bool:
        return (
            scope.get('type') == 'http'
            and is_business_api_path(str(scope.get('path', '')))
            and _is_json_content_type(scope)
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._applies_to(scope):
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
        if declared_length is not None and declared_length > self.max_body_bytes:
            await _send_json_error(
                send,
                status_code=_MAX_BODY_STATUS,
                detail=REQUEST_BODY_TOO_LARGE_DETAIL,
            )
            return

        body = bytearray()
        while True:
            message = await receive()
            if message.get('type') != 'http.request':
                return
            chunk = message.get('body', b'')
            if len(body) + len(chunk) > self.max_body_bytes:
                await _send_json_error(
                    send,
                    status_code=_MAX_BODY_STATUS,
                    detail=REQUEST_BODY_TOO_LARGE_DETAIL,
                )
                return
            body.extend(chunk)
            if not message.get('more_body', False):
                break

        replayed = False

        async def replay_receive() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    'type': 'http.request',
                    'body': bytes(body),
                    'more_body': False,
                }
            # Match a normal server: once the body is consumed, wait for the
            # client instead of fabricating an immediate disconnect.
            return await receive()

        await self.app(scope, replay_receive, send)
