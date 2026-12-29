from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from graph_service.business.identity import BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.config import get_settings

_UNSAFE_HTTP_METHODS = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})

bearer_scheme = HTTPBearer(auto_error=False)


class BusinessRole(StrEnum):
    DATA_ADMIN = 'data_admin'
    DATA_PREPARER = 'data_preparer'
    REVIEWER = 'reviewer'
    READ_ONLY = 'read_only'
    SYSTEM_ADMIN = 'system_admin'


JOB_EXECUTION_ROLES = frozenset(
    {BusinessRole.DATA_ADMIN, BusinessRole.DATA_PREPARER, BusinessRole.SYSTEM_ADMIN}
)


class BusinessPrincipal(BaseModel):
    subject: str = Field(min_length=1)
    roles: set[BusinessRole] = Field(min_length=1)
    corpus_ids: set[str] | None = None
    graph_scopes: set[str] | None = None
    user_id: str | None = None

    @property
    def can_access_all_scopes(self) -> bool:
        return bool(self.roles.intersection({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}))


def require_corpus_scope(principal: BusinessPrincipal, corpus_id: str) -> None:
    if principal.can_access_all_scopes:
        return
    if not principal.corpus_ids or corpus_id not in principal.corpus_ids:
        raise HTTPException(status_code=403, detail='corpus scope is not assigned')


def require_graph_scope(principal: BusinessPrincipal, graph_scope: str) -> None:
    if principal.can_access_all_scopes:
        return
    if not principal.graph_scopes or graph_scope not in principal.graph_scopes:
        raise HTTPException(status_code=403, detail='graph scope is not assigned')


def narrow_corpus_scope(
    principal: BusinessPrincipal, requested: set[str] | None
) -> set[str] | None:
    """Narrow queued corpus scope to current grants without ever broadening it.

    ``requested`` and the return value use ``None`` for all scopes. A queued
    all-scope request is limited to the current assignments after a demotion,
    while a queued explicit selection stays explicit even for an all-scope
    account.
    """
    if principal.can_access_all_scopes:
        return requested
    assigned = set(principal.corpus_ids or set())
    if requested is None:
        return assigned
    return requested & assigned


@lru_cache
def get_business_user_store() -> BusinessUserStore:
    settings = get_settings()
    bootstrap_password = (
        settings.business_auth_bootstrap_password.get_secret_value()
        if settings.business_auth_bootstrap_password is not None
        else None
    )
    return BusinessUserStore(
        settings.business_database_path,
        bootstrap_username=settings.business_auth_bootstrap_username,
        bootstrap_password=bootstrap_password,
        audit_repository=BusinessRepository(settings.business_database_path),
    )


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
