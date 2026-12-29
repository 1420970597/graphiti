"""HTTP-free business roles, principals and scope authorization rules.

Routers keep their FastAPI dependency adapters in :mod:`auth`; the queued worker
reuses these same role/scope rules without importing FastAPI. HTTP adapters map
``ScopeAuthorizationError`` to the fixed 403 responses at their boundary.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from graph_service.business.models import TemplateStatus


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


class ScopeAuthorizationError(Exception):
    """Denied corpus or graph scope access with a fixed public detail."""

    status_code = 403

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def require_corpus_scope(principal: BusinessPrincipal, corpus_id: str) -> None:
    if principal.can_access_all_scopes:
        return
    if not principal.corpus_ids or corpus_id not in principal.corpus_ids:
        raise ScopeAuthorizationError('corpus scope is not assigned')


def require_graph_scope(principal: BusinessPrincipal, graph_scope: str) -> None:
    if principal.can_access_all_scopes:
        return
    if not principal.graph_scopes or graph_scope not in principal.graph_scopes:
        raise ScopeAuthorizationError('graph scope is not assigned')


def generation_template_visible_statuses(
    principal: BusinessPrincipal,
) -> set[TemplateStatus] | None:
    if principal.can_access_all_scopes:
        return None
    allowed: set[TemplateStatus] = set()
    if BusinessRole.DATA_PREPARER in principal.roles or BusinessRole.READ_ONLY in principal.roles:
        allowed.add(TemplateStatus.PUBLISHED)
    if BusinessRole.REVIEWER in principal.roles:
        allowed.add(TemplateStatus.IN_REVIEW)
    return allowed


def can_access_snapshot(principal: BusinessPrincipal, graph_scope: str | None) -> bool:
    if principal.can_access_all_scopes:
        return True
    return graph_scope is not None and graph_scope in (principal.graph_scopes or set())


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
