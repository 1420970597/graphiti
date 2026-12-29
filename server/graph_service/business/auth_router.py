from __future__ import annotations

import ipaddress
import secrets
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationInfo, field_validator

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    BusinessRole,
    get_business_user_store,
    require_roles,
)
from graph_service.business.identity import (
    LOGIN_AUDIT_ANONYMOUS_ACTOR,
    LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS,
    LOGIN_AUDIT_OUTCOME_RATE_LIMITED,
    LOGIN_AUDIT_OUTCOME_SUCCESS,
    USERNAME_MAX_LENGTH,
    USERNAME_MIN_LENGTH,
    BusinessAuditPersistenceError,
    BusinessLoginThrottled,
    BusinessPasswordPolicyError,
    BusinessSessionInvalidError,
    BusinessUserStore,
    validate_new_username,
    validate_scope_assignment,
)
from graph_service.business.request_limits import request_limit_error
from graph_service.config import get_settings

router = APIRouter(prefix='/api/v1', tags=['authentication'])
UserStoreDep = Annotated[BusinessUserStore, Depends(get_business_user_store)]

# The password-change body carries credentials, so every rejected shape is
# answered with this one fixed message by the app's validation handler.
PASSWORD_CHANGE_PATH = f'{router.prefix}/auth/password'
INVALID_PASSWORD_CHANGE_DETAIL = 'invalid password change request'


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'
    expires_at: datetime
    csrf_token: str


class PasswordChangeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=12, max_length=1024)


class SessionSummary(BaseModel):
    session_id: str
    created_at: datetime
    expires_at: datetime
    current: bool


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary]
    total: int


class RevokeOtherSessionsResponse(BaseModel):
    revoked: int


def _validate_user_scope_input(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, list | tuple | set | frozenset):
        try:
            validate_scope_assignment(value, field_name=info.field_name or 'scope')
        except ValueError as error:
            raise request_limit_error(str(error)) from error
    return value


UserScopeAssignment = Annotated[set[str], BeforeValidator(_validate_user_scope_input)]


class UserCreateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    username: str = Field(min_length=USERNAME_MIN_LENGTH, max_length=USERNAME_MAX_LENGTH)
    password: str = Field(min_length=12, max_length=1024)
    roles: set[BusinessRole] = Field(min_length=1)
    corpus_ids: UserScopeAssignment | None = None
    graph_scopes: UserScopeAssignment | None = None

    @field_validator('username', mode='before')
    @classmethod
    def validate_username(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if not USERNAME_MIN_LENGTH <= len(value) <= USERNAME_MAX_LENGTH:
            raise request_limit_error(
                f'username must be between {USERNAME_MIN_LENGTH} and {USERNAME_MAX_LENGTH} characters'
            )
        try:
            return validate_new_username(value)
        except ValueError as error:
            raise request_limit_error(str(error)) from error


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    password: str | None = Field(default=None, min_length=12, max_length=1024)
    roles: set[BusinessRole] | None = Field(default=None, min_length=1)
    corpus_ids: UserScopeAssignment | None = None
    graph_scopes: UserScopeAssignment | None = None
    is_active: bool | None = None


class UserSummary(BaseModel):
    user_id: str
    username: str
    roles: set[BusinessRole]
    corpus_ids: set[str] | None
    graph_scopes: set[str] | None
    is_active: bool
    created_at: datetime
    updated_at: datetime


def _invalid_credentials_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail='username or password is invalid',
        headers={'WWW-Authenticate': 'Bearer'},
    )


def _login_throttled_error(retry_after_seconds: int) -> HTTPException:
    """The fixed 429 shared by every throttled login, known account or not."""

    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail='too many login attempts',
        headers={'Retry-After': str(retry_after_seconds)},
    )


def _login_source_address(http_request: Request) -> str:
    """Resolve the client identity only at the configured proxy boundary.

    The direct peer is the source by default. When the operator declares that
    this API is reached through the fronting proxy, that proxy overwrites
    ``X-Real-IP`` with the client address, so this single validated value is
    used instead. No other forwarding header is read, and a malformed value
    (including a list, a non-address, or an IPv6 zone id) falls back to the peer
    rather than being trusted. The store then normalizes the value: mapped
    IPv6 collapses to IPv4, IPv6 text is compressed, and every client behind
    one NAT or proxy shares that source bucket.
    """

    peer_address = http_request.client.host if http_request.client is not None else 'unknown'
    if not get_settings().business_trust_proxy_headers:
        return peer_address
    forwarded_address = http_request.headers.get('x-real-ip')
    if not forwarded_address:
        return peer_address
    try:
        address = ipaddress.ip_address(forwarded_address.strip())
    except ValueError:
        return peer_address
    if getattr(address, 'scope_id', None) is not None:
        return peer_address
    return str(address)


def _audit_persistence_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail='business audit record could not be persisted',
    )


async def _record_login_audit(
    user_store: BusinessUserStore,
    *,
    actor: str,
    outcome: str,
    status_code: int,
    target: str | None = None,
    source: str | None = None,
) -> None:
    try:
        await run_in_threadpool(
            user_store.record_login_audit,
            actor=actor,
            outcome=outcome,
            status_code=status_code,
            target=target,
            source=source,
        )
    except BusinessAuditPersistenceError:
        raise _audit_persistence_error() from None


@router.post('/auth/login', response_model=LoginResponse)
async def login(
    request: LoginRequest,
    user_store: UserStoreDep,
    http_request: Request,
    response: Response,
) -> LoginResponse:
    # Reject cross-origin login attempts when an Origin is supplied. Browsers
    # always send Origin for cross-site POSTs, so this blocks login CSRF while
    # leaving same-origin and Origin-less (API client) requests untouched.
    origin = http_request.headers.get('origin')
    if origin:
        try:
            from urllib.parse import urlparse

            origin_host = urlparse(origin).netloc
        except Exception:
            origin_host = ''
        if not origin_host or origin_host != http_request.headers.get('host', ''):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail='business CSRF validation failed',
            )
    source_address = _login_source_address(http_request)
    try:
        reservation = await run_in_threadpool(
            user_store.begin_login_attempt, request.username, source_address
        )
    except BusinessLoginThrottled as throttled:
        await _record_login_audit(
            user_store,
            actor=LOGIN_AUDIT_ANONYMOUS_ACTOR,
            outcome=LOGIN_AUDIT_OUTCOME_RATE_LIMITED,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            target=request.username,
            source=source_address,
        )
        raise _login_throttled_error(throttled.retry_after_seconds) from None
    session = None
    attempt_succeeded: bool | None = None

    def record_issued_session_audit(user: dict[str, Any]) -> None:
        user_store.record_login_audit(
            actor=user['user_id'],
            outcome=LOGIN_AUDIT_OUTCOME_SUCCESS,
            status_code=status.HTTP_200_OK,
            commit=False,
        )

    try:
        try:
            session = await run_in_threadpool(
                user_store.create_session,
                request.username,
                request.password,
                ttl_seconds=get_settings().business_auth_token_ttl_seconds,
                audit_callback=record_issued_session_audit,
            )
            attempt_succeeded = session is not None
        except BusinessAuditPersistenceError:
            raise _audit_persistence_error() from None
    finally:
        await run_in_threadpool(
            user_store.finish_login_attempt,
            reservation,
            succeeded=attempt_succeeded,
        )
    if session is None:
        await _record_login_audit(
            user_store,
            actor=LOGIN_AUDIT_ANONYMOUS_ACTOR,
            outcome=LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS,
            status_code=status.HTTP_401_UNAUTHORIZED,
            target=request.username,
            source=source_address,
        )
        raise _invalid_credentials_error()
    token, expires_at = session
    settings = get_settings()
    csrf_token = secrets.token_urlsafe(32)
    cookie_secure = settings.business_session_cookie_secure
    cookie_samesite = settings.business_session_cookie_samesite
    ttl_seconds = get_settings().business_auth_token_ttl_seconds
    response.set_cookie(
        key=settings.business_session_cookie_name,
        value=token,
        max_age=ttl_seconds,
        expires=expires_at,
        path='/',
        httponly=True,
        secure=cookie_secure,
        samesite=cookie_samesite,
    )
    response.set_cookie(
        key=settings.business_csrf_cookie_name,
        value=csrf_token,
        max_age=ttl_seconds,
        expires=expires_at,
        path='/',
        httponly=False,
        secure=cookie_secure,
        samesite=cookie_samesite,
    )
    return LoginResponse(access_token=token, expires_at=expires_at, csrf_token=csrf_token)


@router.post('/auth/logout', status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    response: Response,
    principal: BusinessPrincipalDep,
    user_store: UserStoreDep,
):
    token = getattr(request.state, 'business_session_token', None)
    if token is not None:
        await run_in_threadpool(user_store.revoke_session, token)
    settings = get_settings()
    for cookie_name in (settings.business_session_cookie_name, settings.business_csrf_cookie_name):
        response.delete_cookie(
            key=cookie_name,
            path='/',
            secure=settings.business_session_cookie_secure,
            samesite=settings.business_session_cookie_samesite,
            httponly=(cookie_name == settings.business_session_cookie_name),
        )


def _session_invalid_error() -> HTTPException:
    """The fixed 401 shared by the dependency and the in-transaction re-check."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail='business session is invalid or expired',
        headers={'WWW-Authenticate': 'Bearer'},
    )


def _principal_user_id(principal: BusinessPrincipal) -> str:
    if not principal.user_id:
        raise _session_invalid_error()
    return principal.user_id


def _require_current_session_token(request: Request) -> str:
    token = getattr(request.state, 'business_session_token', None)
    if not isinstance(token, str) or not token:
        raise _session_invalid_error()
    return token


@router.get('/auth/sessions', response_model=SessionListResponse)
async def list_own_sessions(
    request: Request,
    principal: BusinessPrincipalDep,
    user_store: UserStoreDep,
) -> SessionListResponse:
    sessions = await run_in_threadpool(
        user_store.list_own_sessions,
        _principal_user_id(principal),
        current_token=_require_current_session_token(request),
    )
    return SessionListResponse(
        sessions=[SessionSummary.model_validate(session) for session in sessions],
        total=len(sessions),
    )


@router.delete('/auth/sessions/{session_id}', status_code=status.HTTP_204_NO_CONTENT)
async def revoke_own_session(
    session_id: Annotated[str, Path(min_length=1, max_length=64)],
    request: Request,
    principal: BusinessPrincipalDep,
    user_store: UserStoreDep,
) -> None:
    user_id = _principal_user_id(principal)

    def record_revocation_audit(revoked: dict[str, Any]) -> None:
        user_store.record_audit(
            actor=principal.subject,
            action='business_session_revoked',
            object_ref=f'business-session:{revoked["session_id"]}',
            method='DELETE',
            status_code=204,
            details={'current_session': revoked['current']},
        )

    try:
        revoked = await run_in_threadpool(
            user_store.revoke_own_session,
            user_id,
            session_id,
            current_token=_require_current_session_token(request),
            audit_callback=record_revocation_audit,
        )
    except BusinessSessionInvalidError:
        raise _session_invalid_error() from None
    except BusinessAuditPersistenceError:
        raise _audit_persistence_error() from None
    if revoked is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='session not found')


@router.post(
    '/auth/sessions/revoke-others',
    response_model=RevokeOtherSessionsResponse,
)
async def revoke_other_sessions(
    request: Request,
    principal: BusinessPrincipalDep,
    user_store: UserStoreDep,
) -> RevokeOtherSessionsResponse:
    user_id = _principal_user_id(principal)
    token = _require_current_session_token(request)

    def record_revocation_audit(result: dict[str, Any]) -> None:
        user_store.record_audit(
            actor=principal.subject,
            action='business_sessions_revoked',
            object_ref='/api/v1/auth/sessions/revoke-others',
            method='POST',
            status_code=200,
            details={'operation': 'revoke_other_sessions', 'revoked_count': result['revoked']},
        )

    try:
        revoked = await run_in_threadpool(
            user_store.revoke_other_sessions,
            user_id,
            current_token=token,
            audit_callback=record_revocation_audit,
        )
    except BusinessSessionInvalidError:
        raise _session_invalid_error() from None
    except BusinessAuditPersistenceError:
        raise _audit_persistence_error() from None
    return RevokeOtherSessionsResponse(revoked=revoked)


@router.post('/auth/password', status_code=status.HTTP_204_NO_CONTENT)
async def change_own_password(
    request: PasswordChangeRequest,
    http_request: Request,
    principal: BusinessPrincipalDep,
    user_store: UserStoreDep,
) -> None:
    user_id = _principal_user_id(principal)
    token = _require_current_session_token(http_request)

    def record_password_audit(_user: dict[str, Any]) -> None:
        user_store.record_audit(
            actor=principal.subject,
            action='business_password_changed',
            object_ref=f'business-user:{user_id}',
            method='POST',
            status_code=204,
            details={'operation': 'self_service_password_change'},
        )

    try:
        changed = await run_in_threadpool(
            user_store.change_own_password,
            user_id,
            current_password=request.current_password,
            new_password=request.new_password,
            current_token=token,
            audit_callback=record_password_audit,
        )
    except BusinessSessionInvalidError:
        raise _session_invalid_error() from None
    except BusinessAuditPersistenceError:
        raise _audit_persistence_error() from None
    except BusinessPasswordPolicyError as error:
        # Only fixed policy text, never a raw codec/ValueError message.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    if not changed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='current password is invalid',
        )


@router.get(
    '/users',
    response_model=list[UserSummary],
    dependencies=[Depends(require_roles('system_admin'))],
)
async def list_users(
    user_store: UserStoreDep,
    response: Response,
    limit: int | None = Query(default=None, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[UserSummary]:
    users, total = await run_in_threadpool(
        user_store.list_users_page,
        limit=limit,
        offset=offset,
    )
    response.headers['X-Total-Count'] = str(total)
    response.headers['X-Offset'] = str(offset)
    if limit is not None:
        response.headers['X-Limit'] = str(limit)
    next_offset = offset + len(users)
    if next_offset < total:
        response.headers['X-Next-Offset'] = str(next_offset)
    return [UserSummary.model_validate(user) for user in users]


@router.post(
    '/users',
    response_model=UserSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles('system_admin'))],
)
async def create_user(
    request: UserCreateRequest,
    user_store: UserStoreDep,
    principal: BusinessPrincipalDep,
) -> UserSummary:
    def record_creation_audit(user: dict[str, object]) -> None:
        user_store.record_audit(
            actor=principal.subject,
            action='business_user_created',
            object_ref=f'business-user:{user["user_id"]}',
            method='POST',
            status_code=201,
            details={
                'username': user['username'],
                'roles': user['roles'],
                'corpus_ids': user['corpus_ids'],
                'graph_scopes': user['graph_scopes'],
            },
        )

    try:
        user = await run_in_threadpool(
            user_store.create_user,
            username=request.username,
            password=request.password,
            roles=sorted(role.value for role in request.roles),
            corpus_ids=request.corpus_ids,
            graph_scopes=request.graph_scopes,
            audit_callback=record_creation_audit,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return UserSummary.model_validate(user)


@router.patch(
    '/users/{user_id}',
    response_model=UserSummary,
    dependencies=[Depends(require_roles('system_admin'))],
)
async def update_user(
    user_id: str,
    request: UserUpdateRequest,
    user_store: UserStoreDep,
    principal: BusinessPrincipalDep,
) -> UserSummary:
    updates = request.model_dump(exclude_unset=True)
    if any(key in updates and updates[key] is None for key in ('password', 'roles', 'is_active')):
        raise HTTPException(status_code=422, detail='password, roles, and is_active cannot be null')
    if 'roles' in updates and updates['roles'] is not None:
        updates['roles'] = sorted(role.value for role in updates['roles'])

    def record_update_audit(user: dict[str, object]) -> None:
        user_store.record_audit(
            actor=principal.subject,
            action='business_user_updated',
            object_ref=f'business-user:{user_id}',
            method='PATCH',
            status_code=200,
            details={
                'username': user['username'],
                'updated_fields': sorted(
                    ('password_reset' if key == 'password' else key) for key in updates
                ),
                'roles': user['roles'],
                'corpus_ids': user['corpus_ids'],
                'graph_scopes': user['graph_scopes'],
                'is_active': user['is_active'],
            },
        )

    try:
        user = await run_in_threadpool(
            user_store.update_user,
            user_id,
            updates,
            audit_callback=record_update_audit,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if user is None:
        raise HTTPException(status_code=404, detail='user not found')
    return UserSummary.model_validate(user)
