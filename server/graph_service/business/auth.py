from __future__ import annotations

import hmac
import json
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from graph_service.config import get_settings

bearer_scheme = HTTPBearer(auto_error=False)


class BusinessRole(StrEnum):
    DATA_ADMIN = 'data_admin'
    DATA_PREPARER = 'data_preparer'
    REVIEWER = 'reviewer'
    READ_ONLY = 'read_only'
    SYSTEM_ADMIN = 'system_admin'


class BusinessPrincipal(BaseModel):
    subject: str = Field(min_length=1)
    roles: set[BusinessRole] = Field(min_length=1)
    corpus_ids: set[str] | None = None
    graph_scopes: set[str] | None = None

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


async def get_business_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> BusinessPrincipal:
    if credentials is None or credentials.scheme.lower() != 'bearer':
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business API token required',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    try:
        configured = json.loads(get_settings().business_api_tokens)
    except (json.JSONDecodeError, TypeError) as error:
        raise HTTPException(
            status_code=503, detail='business API token configuration is invalid'
        ) from error
    if (
        not isinstance(configured, dict)
        or not configured
        or not all(
            isinstance(candidate, str) and isinstance(value, dict)
            for candidate, value in configured.items()
        )
    ):
        raise HTTPException(status_code=503, detail='business API authentication is not configured')

    token = credentials.credentials
    user_data = next(
        (value for candidate, value in configured.items() if hmac.compare_digest(token, candidate)),
        None,
    )
    if not isinstance(user_data, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='business API token is invalid',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    try:
        principal = BusinessPrincipal.model_validate(user_data)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='business API role configuration is invalid'
        ) from error
    request.state.business_principal = principal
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
