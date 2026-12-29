"""Re-authorize claimed business jobs against the current account grants.

Jobs persist the server-issued stable account id when they are accepted. The
worker resolves that account again for every claim and retry, before any
provider client is constructed or domain state is changed. Mutable account
names are never used to recover ownership, and a queued scope is only ever
narrowed, never broadened.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from graph_service.business.authorization import (
    JOB_EXECUTION_ROLES,
    BusinessPrincipal,
    ScopeAuthorizationError,
    narrow_corpus_scope,
    require_graph_scope,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import Job

JOB_AUTHORIZATION_REVOKED_ERROR = 'Job authorization is no longer valid; submit a new request'
LEGACY_JOB_AUTHORIZATION_ERROR = 'Legacy job has no stable account identity; submit a new request'


class JobAuthorizationFailureReason(StrEnum):
    INVALID_JOB_SCOPE = 'invalid_job_scope'
    MISSING_ACTOR_IDENTITY = 'missing_actor_identity'
    INVALID_ACTOR_IDENTITY = 'invalid_actor_identity'
    IDENTITY_UNAVAILABLE = 'identity_unavailable'
    ACCOUNT_INACTIVE = 'account_inactive'
    ACCOUNT_CONFIGURATION_INVALID = 'account_configuration_invalid'
    ROLE_REVOKED = 'role_revoked'
    GRAPH_SCOPE_REVOKED = 'graph_scope_revoked'
    CORPUS_SCOPE_REVOKED = 'corpus_scope_revoked'


class JobAuthorizationError(Exception):
    """Non-retryable denial; the claimed job must not perform any work."""

    def __init__(self, reason: JobAuthorizationFailureReason):
        self.reason = reason
        message = (
            LEGACY_JOB_AUTHORIZATION_ERROR
            if reason is JobAuthorizationFailureReason.MISSING_ACTOR_IDENTITY
            else JOB_AUTHORIZATION_REVOKED_ERROR
        )
        super().__init__(message)


@dataclass(frozen=True)
class JobAuthorization:
    actor_user_id: str | None
    graph_scope: str | None
    corpus_ids: set[str] | None
    synthetic_fixture: bool = False


def _strict_queued_corpus_scope(payload: dict[str, Any]) -> set[str] | None:
    if payload.get('all_scopes') is True:
        return None
    corpus_ids = payload.get('corpus_ids')
    if corpus_ids is None:
        corpus_id = payload.get('corpus_id')
        if isinstance(corpus_id, str) and corpus_id:
            return {corpus_id}
        return set()
    if not isinstance(corpus_ids, list) or not all(
        isinstance(item, str) and item for item in corpus_ids
    ):
        raise JobAuthorizationError(JobAuthorizationFailureReason.INVALID_JOB_SCOPE)
    return set(corpus_ids)


def _fixture_corpus_scope(payload: dict[str, Any]) -> set[str] | None:
    """Preserve the pre-authorization harness behavior for synthetic fixtures."""
    if payload.get('all_scopes'):
        return None
    corpus_ids = payload.get('corpus_ids')
    if isinstance(corpus_ids, list):
        return {item for item in corpus_ids if isinstance(item, str)}
    corpus_id = payload.get('corpus_id')
    if isinstance(corpus_id, str) and corpus_id:
        return {corpus_id}
    return None


def _principal_for_user(user: dict[str, Any]) -> BusinessPrincipal:
    try:
        return BusinessPrincipal(
            user_id=user['user_id'],
            subject=user['username'],
            roles=set(user['roles']),
            corpus_ids=set(user['corpus_ids']) if user['corpus_ids'] is not None else None,
            graph_scopes=(set(user['graph_scopes']) if user['graph_scopes'] is not None else None),
        )
    except (KeyError, TypeError, ValueError):
        raise JobAuthorizationError(
            JobAuthorizationFailureReason.ACCOUNT_CONFIGURATION_INVALID
        ) from None


def authorize_job(job: Job, user_store: BusinessUserStore | None) -> JobAuthorization:
    """Return the narrowed execution authorization for one claimed job.

    ``user_store`` is always configured by the deployed worker. It is optional
    only so isolated synthetic test harnesses can enqueue provider-double work
    without a business identity database; those fixtures are never authorized
    when they name an account.
    """
    payload = job.payload
    graph_scope = payload.get('graph_scope')
    actor_user_id = payload.get('actor_user_id')

    if actor_user_id is None:
        if user_store is None:
            return JobAuthorization(
                actor_user_id=None,
                graph_scope=graph_scope if isinstance(graph_scope, str) else None,
                corpus_ids=_fixture_corpus_scope(payload),
                synthetic_fixture=True,
            )
        raise JobAuthorizationError(JobAuthorizationFailureReason.MISSING_ACTOR_IDENTITY)
    if not isinstance(actor_user_id, str) or not actor_user_id:
        raise JobAuthorizationError(JobAuthorizationFailureReason.INVALID_ACTOR_IDENTITY)
    if user_store is None:
        raise JobAuthorizationError(JobAuthorizationFailureReason.IDENTITY_UNAVAILABLE)
    if not isinstance(graph_scope, str) or not graph_scope:
        raise JobAuthorizationError(JobAuthorizationFailureReason.INVALID_JOB_SCOPE)

    user = user_store.get_user(actor_user_id)
    if user is None or not user.get('is_active'):
        raise JobAuthorizationError(JobAuthorizationFailureReason.ACCOUNT_INACTIVE)
    principal = _principal_for_user(user)
    if not principal.roles.intersection(JOB_EXECUTION_ROLES):
        raise JobAuthorizationError(JobAuthorizationFailureReason.ROLE_REVOKED)

    try:
        require_graph_scope(principal, graph_scope)
    except ScopeAuthorizationError:
        raise JobAuthorizationError(JobAuthorizationFailureReason.GRAPH_SCOPE_REVOKED) from None

    requested = _strict_queued_corpus_scope(payload)
    effective = narrow_corpus_scope(principal, requested)
    if effective is not None and not effective and (requested is None or requested):
        raise JobAuthorizationError(JobAuthorizationFailureReason.CORPUS_SCOPE_REVOKED)
    if job.job_type in {'document_ingest', 'page_enrichment'}:
        corpus_id = payload.get('corpus_id')
        if not isinstance(corpus_id, str) or not corpus_id:
            raise JobAuthorizationError(JobAuthorizationFailureReason.INVALID_JOB_SCOPE)
        if effective is not None and corpus_id not in effective:
            raise JobAuthorizationError(JobAuthorizationFailureReason.CORPUS_SCOPE_REVOKED)

    return JobAuthorization(
        actor_user_id=actor_user_id,
        graph_scope=graph_scope,
        corpus_ids=effective,
    )
