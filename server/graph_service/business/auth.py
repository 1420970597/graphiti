from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from graph_service.business import authorization
from graph_service.business.authorization import (
    JOB_EXECUTION_ROLES,
    BusinessPrincipal,
    BusinessRole,
    ScopeAuthorizationError,
    narrow_corpus_scope,
)
from graph_service.business.identity import BusinessUserStore, get_business_user_store
from graph_service.config import get_settings

_UNSAFE_HTTP_METHODS = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})

__all__ = [
    'JOB_EXECUTION_ROLES',
    'BusinessPrincipal',
    'BusinessPrincipalDep',
    'BusinessRole',
    'bearer_scheme',
    'get_business_principal',
    'get_business_user_store',
    'narrow_corpus_scope',
    'require_corpus_scope',
    'require_graph_scope',
    'require_roles',
]

bearer_scheme = HTTPBearer(auto_error=False)


def require_corpus_scope(principal: BusinessPrincipal, corpus_id: str) -> None:
    try:
        authorization.require_corpus_scope(principal, corpus_id)
    except ScopeAuthorizationError as error:
        raise HTTPException(status_code=error.status_code, detail=error.detail) from None


def require_graph_scope(principal: BusinessPrincipal, graph_scope: str) -> None:
    try:
        authorization.require_graph_scope(principal, graph_scope)
    except ScopeAuthorizationError as error:
        raise HTTPException(status_code=error.status_code, detail=error.detail) from None


def _cookie_value(request: Request, name: str) -> str | None:
    value = request.cookies.get(name)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


async def get_business_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    user_store: Annotated[BusinessUserStore, Depends(get_business_user_store)],
) -> BusinessPrincipal:
    settings = get_settings()
    cookie_token = _cookie_value(request, settings.business_session_cookie_name)
    bearer_token = None
    if credentials is not None and credentials.scheme.lower() == 'bearer':
        bearer_token = credentials.credentials

    # Prefer an explicitly presented bearer token so API/old clients keep
    # working without CSRF even when a session cookie happens to be present.
    if bearer_token is not None:
        auth_source = 'bearer'
        token = bearer_token
    elif cookie_token is not None:
        auth_source = 'cookie'
        token = cookie_token
    else:
        auth_source = 'bearer'
        token = None
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business login required',
            headers={'WWW-Authenticate': 'Bearer'},
        )

    # CSRF defense for cookie-authenticated requests: a browser-attached
    # session cookie must be accompanied by a matching custom header that a
    # cross-site attacker cannot set. Bearer-authenticated requests are not
    # automatically attached by browsers and do not need this check.
    if auth_source == 'cookie' and request.method.upper() in _UNSAFE_HTTP_METHODS:
        csrf_cookie = _cookie_value(request, settings.business_csrf_cookie_name)
        csrf_header = request.headers.get('x-csrf-token')
        if (
            csrf_cookie is None
            or not isinstance(csrf_header, str)
            or not csrf_header.strip()
            or csrf_cookie != csrf_header.strip()
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail='business CSRF validation failed',
            )
        origin = request.headers.get('origin')
        if origin:
            try:
                from urllib.parse import urlparse

                origin_host = urlparse(origin).netloc
            except Exception:
                origin_host = ''
            if not origin_host or origin_host != request.headers.get('host', ''):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail='business CSRF validation failed',
                )

    user_data = await run_in_threadpool(user_store.get_session_user, token)
    if user_data is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business session is invalid or expired',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    try:
        principal = BusinessPrincipal(
            user_id=user_data['user_id'],
            subject=user_data['username'],
            roles=user_data['roles'],
            corpus_ids=user_data['corpus_ids'],
            graph_scopes=user_data['graph_scopes'],
        )
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='business API role configuration is invalid'
        ) from error
    request.state.business_principal = principal
    request.state.business_session_token = token
    request.state.business_auth_source = auth_source
    return principal


def require_roles(*roles: str) -> Callable[..., Awaitable[BusinessPrincipal]]:
    async def check_roles(
        principal: Annotated[BusinessPrincipal, Depends(get_business_principal)],
    ) -> BusinessPrincipal:
        if not principal.roles.intersection(roles):
            raise HTTPException(status_code=403, detail='insufficient business role')
        return principal

    return check_roles


BusinessPrincipalDep = Annotated[BusinessPrincipal, Depends(get_business_principal)]
