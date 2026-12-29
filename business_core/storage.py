"""Local storage layout and access policy contracts for business artifacts.

The layout is a dependency-free description of how local storage keys are
formed and authorized; it does not move artifacts into a new object store.
Every object lives under one category and one scope namespace:

``<category>/<scope_digest>/<object_token>/<file_name>``

Categories cover raw document originals, page resources, parsed artifacts,
temporary files and export files. Scope identifiers are hashed into a stable
scope namespace, while object identifiers are encoded into safe single path
segments. File names are restricted to safe ASCII basenames. Path resolution
rejects traversal, symlinks and paths that resolve outside the storage root.

Access policy is exact-scope and fail-closed. Records carry provenance that
binds content to its scope, object identity, digest, byte length and source
document references. Lifecycle states distinguish pending writes from active
reads, and terminal states (archived, expired, revoked, deleted) deny access
unless explicitly allowed by the requested operation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

STORAGE_LAYOUT_VERSION = 'storage-layout.v1'
MAX_IDENTIFIER_LENGTH = 200
MAX_FILE_NAME_LENGTH = 200
MAX_RELATIVE_KEY_LENGTH = 1_024
_SHA256_PATTERN = re.compile(r'^[0-9a-f]{64}$')
_SAFE_FILE_NAME_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$')
_SAFE_OBJECT_TOKEN_PATTERN = re.compile(r'^[eh]-[A-Za-z0-9_-]{1,200}$')


class StoragePolicyError(ValueError):
    """Base error for storage layout and access policy violations."""


class StoragePathError(StoragePolicyError):
    """A storage key or path is malformed or escapes its permitted root."""


class StorageProvenanceError(StoragePolicyError):
    """A storage record or its content does not satisfy provenance rules."""


class StorageLifecycleError(StoragePolicyError):
    """The requested operation is not valid for the object's lifecycle state."""


class StorageAccessDenied(StoragePolicyError):
    """The caller scope is not authorized for the requested storage object."""


class StorageCategory(str, Enum):
    """Artifact categories covered by the business storage layout."""

    DOCUMENT_ORIGINAL = 'documents'
    PAGE_RESOURCE = 'pages'
    PARSED_ARTIFACT = 'parsed'
    TEMPORARY = 'temporary'
    EXPORT = 'exports'


class StorageLifecycle(str, Enum):
    """Lifecycle state of a stored object."""

    PENDING = 'pending'
    ACTIVE = 'active'
    ARCHIVED = 'archived'
    EXPIRED = 'expired'
    REVOKED = 'revoked'
    DELETED = 'deleted'


class StorageOperation(str, Enum):
    """Operations evaluated by the access policy."""

    READ = 'read'
    WRITE = 'write'
    DELETE = 'delete'


_ALLOWED_LIFECYCLES: dict[StorageCategory, frozenset[StorageLifecycle]] = {
    StorageCategory.DOCUMENT_ORIGINAL: frozenset(
        {
            StorageLifecycle.PENDING,
            StorageLifecycle.ACTIVE,
            StorageLifecycle.ARCHIVED,
            StorageLifecycle.DELETED,
        }
    ),
    StorageCategory.PAGE_RESOURCE: frozenset(
        {
            StorageLifecycle.PENDING,
            StorageLifecycle.ACTIVE,
            StorageLifecycle.ARCHIVED,
            StorageLifecycle.DELETED,
        }
    ),
    StorageCategory.PARSED_ARTIFACT: frozenset(
        {
            StorageLifecycle.PENDING,
            StorageLifecycle.ACTIVE,
            StorageLifecycle.ARCHIVED,
            StorageLifecycle.DELETED,
        }
    ),
    StorageCategory.TEMPORARY: frozenset(
        {
            StorageLifecycle.PENDING,
            StorageLifecycle.ACTIVE,
            StorageLifecycle.EXPIRED,
            StorageLifecycle.DELETED,
        }
    ),
    StorageCategory.EXPORT: frozenset(
        {
            StorageLifecycle.PENDING,
            StorageLifecycle.ACTIVE,
            StorageLifecycle.ARCHIVED,
            StorageLifecycle.EXPIRED,
            StorageLifecycle.REVOKED,
            StorageLifecycle.DELETED,
        }
    ),
}
_REQUIRED_EXPIRY_CATEGORIES = frozenset({StorageCategory.TEMPORARY, StorageCategory.EXPORT})


def _is_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and _SHA256_PATTERN.fullmatch(value) is not None


def _validate_identifier(
    value: object,
    name: str,
    *,
    error_type: type[StoragePolicyError] = StoragePathError,
) -> str:
    if not isinstance(value, str) or not value:
        raise error_type(f'{name} must be a non-empty string')
    if len(value) > MAX_IDENTIFIER_LENGTH:
        raise error_type(f'{name} must be at most {MAX_IDENTIFIER_LENGTH} characters')
    if not value.strip() or any(ord(character) < 32 for character in value):
        raise error_type(f'{name} must not contain control characters or be blank')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as error:
        raise error_type(f'{name} must be valid UTF-8 text') from error
    return value


def _validate_file_name(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) > MAX_FILE_NAME_LENGTH
        or _SAFE_FILE_NAME_PATTERN.fullmatch(value) is None
        or value.endswith('.')
    ):
        raise StoragePathError(
            'storage file_name must be a safe ASCII basename without path separators'
        )
    return value


def _validate_timestamp(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise StorageProvenanceError(f'{name} must be a timezone-aware datetime')
    return value


def _encode_segment(value: str) -> str:
    raw = value.encode('utf-8')
    encoded = base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')
    if len(encoded) <= 160:
        return f'e-{encoded}'
    return f'h-{hashlib.sha256(raw).hexdigest()}'


def _normalize_scope_ids(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise StoragePathError(f'{name} must be an iterable of identifiers')
    normalized: list[str] = []
    for value in values:
        normalized.append(_validate_identifier(value, name))
    if not normalized:
        raise StoragePathError(f'{name} must contain at least one identifier')
    return tuple(sorted(set(normalized)))


@dataclass(frozen=True)
class StorageScope:
    """An isolated storage namespace for one document or export scope."""

    corpus_ids: tuple[str, ...]
    graph_scopes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'corpus_ids', _normalize_scope_ids(self.corpus_ids, 'corpus_id'))
        object.__setattr__(
            self, 'graph_scopes', _normalize_scope_ids(self.graph_scopes, 'graph_scope')
        )

    @classmethod
    def document(cls, corpus_id: str, group_id: str) -> StorageScope:
        """Build the exact scope for one registered document."""

        return cls(corpus_ids=(corpus_id,), graph_scopes=(group_id,))

    @classmethod
    def export(cls, *, corpus_ids: Iterable[str], graph_scopes: Iterable[str]) -> StorageScope:
        """Build the scope set fixed by one export manifest."""

        return cls(corpus_ids=tuple(corpus_ids), graph_scopes=tuple(graph_scopes))

    @property
    def key(self) -> str:
        """Return a deterministic, safe directory token for this scope."""

        canonical = json.dumps(
            {'corpus_ids': self.corpus_ids, 'graph_scopes': self.graph_scopes},
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class StorageRecord:
    """Content identity, provenance and lifecycle metadata for one object."""

    scope: StorageScope
    category: StorageCategory
    object_id: str
    file_name: str
    sha256: str
    byte_count: int
    created_at: datetime
    lifecycle: StorageLifecycle = StorageLifecycle.ACTIVE
    expires_at: datetime | None = None
    archived_at: datetime | None = None
    revoked_at: datetime | None = None
    source_document_ids: tuple[str, ...] = ()
    source_snapshot_versions: tuple[str, ...] = ()
    source_sha256: str | None = None


def _validate_source_identifiers(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise StorageProvenanceError(f'{name} must be a tuple of identifiers')
    seen: set[str] = set()
    validated: list[str] = []
    for identifier in value:
        normalized = _validate_identifier(
            identifier, name.removesuffix('s'), error_type=StorageProvenanceError
        )
        if normalized in seen:
            raise StorageProvenanceError(f'{name} must not contain duplicates')
        seen.add(normalized)
        validated.append(normalized)
    return tuple(validated)


def validate_storage_record(record: StorageRecord) -> None:
    """Validate record identity, provenance, timestamps and lifecycle metadata."""

    if not isinstance(record, StorageRecord):
        raise StorageProvenanceError('record must be a StorageRecord')
    if not isinstance(record.scope, StorageScope):
        raise StorageProvenanceError('record scope must be a StorageScope')
    if not isinstance(record.category, StorageCategory):
        raise StorageProvenanceError('record category must be a StorageCategory')
    if not isinstance(record.lifecycle, StorageLifecycle):
        raise StorageProvenanceError('record lifecycle must be a StorageLifecycle')
    _validate_identifier(record.object_id, 'object_id', error_type=StorageProvenanceError)
    try:
        _validate_file_name(record.file_name)
    except StoragePathError as error:
        raise StorageProvenanceError(str(error)) from error
    if not _is_sha256_hex(record.sha256):
        raise StorageProvenanceError('record sha256 must be 64 lowercase hex characters')
    if (
        not isinstance(record.byte_count, int)
        or isinstance(record.byte_count, bool)
        or record.byte_count < 0
    ):
        raise StorageProvenanceError('record byte_count must be a non-negative integer')
    if record.source_sha256 is not None and not _is_sha256_hex(record.source_sha256):
        raise StorageProvenanceError('record source_sha256 must be 64 lowercase hex characters')

    created_at = _validate_timestamp(record.created_at, 'created_at')
    if record.expires_at is not None:
        expires_at = _validate_timestamp(record.expires_at, 'expires_at')
        if expires_at <= created_at:
            raise StorageProvenanceError('expires_at must be later than created_at')
    if record.archived_at is not None:
        archived_at = _validate_timestamp(record.archived_at, 'archived_at')
        if archived_at < created_at:
            raise StorageProvenanceError('archived_at must not be earlier than created_at')
    if record.revoked_at is not None:
        revoked_at = _validate_timestamp(record.revoked_at, 'revoked_at')
        if revoked_at < created_at:
            raise StorageProvenanceError('revoked_at must not be earlier than created_at')

    lifecycle = record.lifecycle
    if lifecycle not in _ALLOWED_LIFECYCLES[record.category]:
        raise StorageLifecycleError(
            f'{lifecycle.value} lifecycle is not allowed for {record.category.value} storage'
        )
    if (
        record.category in _REQUIRED_EXPIRY_CATEGORIES or lifecycle is StorageLifecycle.EXPIRED
    ) and record.expires_at is None:
        raise StorageLifecycleError(
            'expires_at is required for temporary, export or expired objects'
        )
    if lifecycle in {StorageLifecycle.PENDING, StorageLifecycle.ACTIVE}:
        if record.archived_at is not None or record.revoked_at is not None:
            raise StorageLifecycleError(
                'pending or active storage objects must not be archived or revoked'
            )
    elif lifecycle is StorageLifecycle.ARCHIVED:
        if record.archived_at is None:
            raise StorageLifecycleError('archived storage objects require archived_at')
        if record.revoked_at is not None:
            raise StorageLifecycleError('archived storage objects must not be revoked')
    elif lifecycle is StorageLifecycle.REVOKED:
        if record.revoked_at is None:
            raise StorageLifecycleError('revoked storage objects require revoked_at')
    elif lifecycle is StorageLifecycle.EXPIRED and record.revoked_at is not None:
        raise StorageLifecycleError('expired storage objects must not be revoked')

    source_document_ids = _validate_source_identifiers(
        record.source_document_ids, 'source_document_ids'
    )
    source_snapshot_versions = _validate_source_identifiers(
        record.source_snapshot_versions, 'source_snapshot_versions'
    )
    if record.category is StorageCategory.DOCUMENT_ORIGINAL:
        if source_document_ids != (record.object_id,):
            raise StorageProvenanceError(
                'document original provenance must reference exactly its document_id'
            )
        if record.source_sha256 != record.sha256:
            raise StorageProvenanceError(
                'document original provenance source_sha256 must match its content sha256'
            )
    elif record.category in {StorageCategory.PAGE_RESOURCE, StorageCategory.PARSED_ARTIFACT}:
        if record.object_id not in source_document_ids:
            raise StorageProvenanceError(
                'page and parsed artifact provenance must include their document_id'
            )
        if record.source_sha256 is None:
            raise StorageProvenanceError(
                'page and parsed artifact provenance requires source_sha256'
            )
    elif (
        record.category is StorageCategory.EXPORT
        and not source_document_ids
        and not source_snapshot_versions
    ):
        raise StorageProvenanceError(
            'export provenance requires a source document or scenario snapshot version'
        )


def verify_storage_content(record: StorageRecord, content: bytes | bytearray | memoryview) -> None:
    """Verify content length and SHA-256 against a validated storage record."""

    validate_storage_record(record)
    if not isinstance(content, bytes | bytearray | memoryview):
        raise StorageProvenanceError('storage content must be bytes')
    raw = content.tobytes() if isinstance(content, memoryview) else content
    if len(raw) != record.byte_count:
        raise StorageProvenanceError('storage content length does not match record byte_count')
    if hashlib.sha256(raw).hexdigest() != record.sha256:
        raise StorageProvenanceError('storage content digest does not match record sha256')


def _parse_relative_key(relative_key: object) -> tuple[str, ...]:
    if (
        not isinstance(relative_key, str)
        or not relative_key
        or len(relative_key) > MAX_RELATIVE_KEY_LENGTH
    ):
        raise StoragePathError('storage key must be a bounded non-empty string')
    if '\x00' in relative_key or '\\' in relative_key or relative_key.startswith('/'):
        raise StoragePathError('storage key must be a relative POSIX path without backslashes')
    parts = relative_key.split('/')
    if len(parts) != 4:
        raise StoragePathError('storage key must use <category>/<scope>/<object>/<file> layout')
    category, scope_digest, object_token, file_name = parts
    try:
        StorageCategory(category)
    except ValueError as error:
        raise StoragePathError(f'unknown storage category: {category!r}') from error
    if not _is_sha256_hex(scope_digest):
        raise StoragePathError('storage key scope segment must be a SHA-256 hex digest')
    if _SAFE_OBJECT_TOKEN_PATTERN.fullmatch(object_token) is None:
        raise StoragePathError('storage key object segment is invalid')
    _validate_file_name(file_name)
    return tuple(parts)


class StorageLayout:
    """Safe local filesystem layout for business storage categories."""

    def __init__(self, root: str | Path) -> None:
        if not isinstance(root, str | Path) or not str(root).strip():
            raise StoragePathError('storage root must be a non-empty path')
        self.root = Path(root).expanduser().resolve()

    def relative_key(
        self,
        category: StorageCategory,
        scope: StorageScope,
        object_id: str,
        file_name: str,
    ) -> str:
        """Return the deterministic relative key for one stored object."""

        if not isinstance(category, StorageCategory):
            raise StoragePathError('category must be a StorageCategory')
        if not isinstance(scope, StorageScope):
            raise StoragePathError('scope must be a StorageScope')
        _validate_identifier(object_id, 'object_id')
        _validate_file_name(file_name)
        return '/'.join((category.value, scope.key, _encode_segment(object_id), file_name))

    def key_for(self, record: StorageRecord) -> str:
        """Return the canonical key after validating the record."""

        validate_storage_record(record)
        return self.relative_key(record.category, record.scope, record.object_id, record.file_name)

    def verify_key(self, record: StorageRecord, relative_key: object) -> str:
        """Bind a stored key to a record and reject cross-scope mismatches."""

        expected = self.key_for(record)
        if not isinstance(relative_key, str) or relative_key != expected:
            raise StorageProvenanceError(
                'storage key does not match the record scope, category, object and file name'
            )
        _parse_relative_key(relative_key)
        return expected

    def resolve_key(self, relative_key: object) -> Path:
        """Resolve a relative key under the root without traversal or symlinks."""

        parts = _parse_relative_key(relative_key)
        candidate = self.root.joinpath(*parts)
        current = self.root
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise StoragePathError('storage path must not traverse symbolic links')
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError) as error:
            raise StoragePathError('storage path could not be resolved safely') from error
        if resolved == self.root or self.root not in resolved.parents:
            raise StoragePathError('storage path escapes the configured storage root')
        if resolved != candidate:
            raise StoragePathError('storage path must not resolve through symbolic links')
        return candidate

    def path_for(self, record: StorageRecord) -> Path:
        """Return the validated absolute path for a storage record."""

        return self.resolve_key(self.key_for(record))


class StorageAccessPolicy:
    """Fail-closed scope, provenance and lifecycle authorization."""

    def validate_record(self, record: StorageRecord) -> None:
        validate_storage_record(record)

    def verify_content(
        self, record: StorageRecord, content: bytes | bytearray | memoryview
    ) -> None:
        verify_storage_content(record, content)

    def authorize(
        self,
        record: StorageRecord,
        *,
        scope: StorageScope,
        operation: StorageOperation,
        now: datetime | None = None,
    ) -> None:
        """Authorize one operation for an exact caller scope at ``now``."""

        validate_storage_record(record)
        if not isinstance(scope, StorageScope):
            raise StorageAccessDenied('caller scope must be a StorageScope')
        if not isinstance(operation, StorageOperation):
            raise StorageAccessDenied('operation must be a StorageOperation')
        current = datetime.now(UTC) if now is None else _validate_timestamp(now, 'now')
        if record.scope != scope:
            raise StorageAccessDenied('cross-scope storage access denied')
        if record.lifecycle is StorageLifecycle.DELETED:
            raise StorageLifecycleError('storage object is deleted')

        if operation is StorageOperation.DELETE:
            return
        if operation is StorageOperation.WRITE:
            if record.lifecycle is not StorageLifecycle.PENDING:
                raise StorageLifecycleError('only pending storage objects can be written')
            if record.expires_at is not None and current >= record.expires_at:
                raise StorageLifecycleError('storage object has expired')
            return
        if record.lifecycle is not StorageLifecycle.ACTIVE:
            raise StorageLifecycleError(f'storage object is {record.lifecycle.value}, not active')
        if record.expires_at is not None and current >= record.expires_at:
            raise StorageLifecycleError('storage object has expired')

    def authorize_path(
        self,
        layout: StorageLayout,
        record: StorageRecord,
        *,
        scope: StorageScope,
        operation: StorageOperation,
        now: datetime | None = None,
    ) -> Path:
        """Authorize an operation and return its verified local path."""

        self.authorize(record, scope=scope, operation=operation, now=now)
        return layout.path_for(record)
