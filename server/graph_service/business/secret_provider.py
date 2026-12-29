"""Versioned environment-backed secret loading, rotation metadata and redaction.

This is intentionally a small boundary rather than a vault integration. Secret
values still come from deployment environment variables (or an injected
settings object in tests), while callers consume them through a versioned
provider that can be rotated and can produce safe metadata and redaction sets.
No secret value is stored in snapshots, audit metadata or job payloads.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

# Keep these version labels in sync with graph_service.config; the boundary
# module stays free of FastAPI/HTTP imports for pure-module dependency checks.
SECRET_PROVIDER_SCHEMA_VERSION = 'secret-provider.v1'
SECRET_PROVIDER_VERSION = SECRET_PROVIDER_SCHEMA_VERSION
SECRET_ROTATION_SCHEMA_VERSION = 'secret-rotation.v1'
ENVIRONMENT_SECRET_PROVIDER = 'env-settings.v1'
SUPPORTED_SECRET_PROVIDERS = frozenset({ENVIRONMENT_SECRET_PROVIDER})
UNSUPPORTED_SECRET_PROVIDER_ERROR = (
    'unsupported secret provider; configure BUSINESS_SECRET_PROVIDER=env-settings.v1'
)
REDACTED_VALUE = '[redacted]'
_ROTATION_ID_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$')
_SAFE_ERROR_TYPE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,80}$')

# Canonical settings field -> deployment environment aliases. The first
# present alias wins for settings loaded from the environment.
SECRET_SETTING_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    'openai_api_key': ('LLM_API_KEY', 'OPENAI_API_KEY'),
    'llm_api_key': ('LLM_API_KEY',),
    'model_api_key': ('LLM_API_KEY', 'OPENAI_API_KEY'),
    'api_key': ('LLM_API_KEY', 'OPENAI_API_KEY'),
    'embedding_api_key': ('EMBEDDING_API_KEY',),
    'neo4j_password': ('NEO4J_PASSWORD',),
    'business_auth_bootstrap_password': ('BUSINESS_AUTH_BOOTSTRAP_PASSWORD',),
    'password': ('BUSINESS_AUTH_BOOTSTRAP_PASSWORD', 'NEO4J_PASSWORD'),
}
SECRET_SETTING_NAMES = (
    'openai_api_key',
    'embedding_api_key',
    'neo4j_password',
    'business_auth_bootstrap_password',
)
_SECRET_FIELD_SUFFIXES = (
    'api_key',
    '_secret',
    'password',
    '_token',
    '_credential',
    'private_key',
)


def _is_secret_field_name(name: str) -> bool:
    normalized = name.casefold()
    return any(normalized.endswith(suffix) for suffix in _SECRET_FIELD_SUFFIXES)


_UNSET = object()


class SecretProviderUnsupportedError(ValueError):
    """The configured secret-provider version is not available in this build."""


def plain_secret_value(value: Any) -> str | None:
    """Return a configured secret value without stringifying SecretStr wrappers."""

    if value is None:
        return None
    get_secret_value = getattr(value, 'get_secret_value', None)
    if callable(get_secret_value):
        value = get_secret_value()
    if not isinstance(value, str):
        return None
    return value


def safe_rotation_id(value: Any) -> str | None:
    """Keep only a bounded, log-safe rotation label (never a secret)."""

    text = plain_secret_value(value)
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    if not _ROTATION_ID_PATTERN.fullmatch(text):
        return None
    return text


def safe_error_type_name(error: BaseException) -> str:
    name = type(error).__name__
    return name if _SAFE_ERROR_TYPE_NAME.fullmatch(name) else 'UnknownError'


def redact_text(text: str, secrets: Iterable[str]) -> str:
    redacted = text
    for value in sorted(
        {secret for secret in secrets if isinstance(secret, str) and secret},
        key=len,
        reverse=True,
    ):
        redacted = redacted.replace(value, REDACTED_VALUE)
    return redacted


def redact_data(value: Any, secrets: Iterable[str]) -> Any:
    """Recursively redact configured secret strings from JSON-like data."""

    secret_values = tuple(secrets)
    if not secret_values:
        return value
    if isinstance(value, str):
        return redact_text(value, secret_values)
    if isinstance(value, Mapping):
        return {
            redact_data(key, secret_values) if isinstance(key, str) else key: redact_data(
                item, secret_values
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_data(item, secret_values) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_data(item, secret_values) for item in value)
    if isinstance(value, set):
        return {redact_data(item, secret_values) for item in value}
    return value


class SecretProviderSnapshot(BaseModel):
    """Serializable metadata for a provider instance, with no secret values."""

    model_config = ConfigDict(frozen=True)

    provider_version: str = SECRET_PROVIDER_VERSION
    rotation_version: str = SECRET_ROTATION_SCHEMA_VERSION
    provider: str = ENVIRONMENT_SECRET_PROVIDER
    revision: int = Field(default=0, ge=0)
    rotation_id: str | None = None
    configured: tuple[str, ...] = ()


class SecretProvider(Protocol):
    version: str

    def get(self, name: str) -> str | None: ...

    def credential_values(self) -> tuple[str, ...]: ...

    def redact(self, text: str) -> str: ...

    def snapshot(self) -> SecretProviderSnapshot: ...


class EnvironmentSecretProvider:
    """Secret provider backed by existing Settings/environment configuration."""

    version = SECRET_PROVIDER_VERSION
    provider = ENVIRONMENT_SECRET_PROVIDER

    def __init__(
        self,
        settings: Any = None,
        *,
        rotation_id: str | None = None,
        revision: int = 0,
    ) -> None:
        self._settings = settings
        self._explicit_rotation_id = safe_rotation_id(rotation_id)
        self.revision = revision if isinstance(revision, int) and revision >= 0 else 0
        self._configured_provider = self._read_configured_provider()
        if self._configured_provider not in SUPPORTED_SECRET_PROVIDERS:
            raise SecretProviderUnsupportedError(UNSUPPORTED_SECRET_PROVIDER_ERROR)

    def _settings_object(self) -> Any:
        if callable(self._settings):
            return self._settings()
        return self._settings

    def _read_configured_provider(self) -> str:
        if self._settings is None:
            configured = plain_secret_value(os.environ.get('BUSINESS_SECRET_PROVIDER'))
        else:
            try:
                settings = self._settings_object()
            except Exception:
                settings = None
            configured = plain_secret_value(
                getattr(settings, 'business_secret_provider', None)
                if settings is not None
                else None
            )
        if configured is None or not configured.strip():
            return ENVIRONMENT_SECRET_PROVIDER
        return configured.strip()

    @staticmethod
    def _env_value(name: str) -> str | None:
        for alias in SECRET_SETTING_ENV_ALIASES.get(name, ()):
            if alias in os.environ:
                value = os.environ[alias]
                if value:
                    return value
        return None

    @staticmethod
    def _object_value(settings: Any, name: str) -> tuple[bool, str | None]:
        if settings is None:
            return False, None
        if isinstance(settings, Mapping):
            if name in settings:
                return True, plain_secret_value(settings[name])
            return False, None
        if hasattr(settings, name):
            return True, plain_secret_value(getattr(settings, name))
        return False, None

    def get(self, name: str) -> str | None:
        if not isinstance(name, str) or not name:
            return None
        try:
            settings = self._settings_object()
        except Exception:
            settings = None
        found, value = self._object_value(settings, name)
        if found:
            return value
        return self._env_value(name)

    def openai_api_key(self) -> str | None:
        return self.get('openai_api_key')

    def embedding_api_key(self) -> str | None:
        return self.get('embedding_api_key')

    def neo4j_password(self) -> str | None:
        return self.get('neo4j_password')

    def bootstrap_password(self) -> str | None:
        return self.get('business_auth_bootstrap_password')

    def _candidate_fields(self) -> tuple[str, ...]:
        names: set[str] = set(SECRET_SETTING_NAMES)
        names.update(SECRET_SETTING_ENV_ALIASES)
        try:
            settings = self._settings_object()
        except Exception:
            settings = None
        if settings is not None:
            model_fields = getattr(type(settings), 'model_fields', None)
            if isinstance(model_fields, Mapping):
                names.update(model_fields)
            settings_dict = getattr(settings, '__dict__', None)
            if isinstance(settings_dict, Mapping):
                names.update(settings_dict)
            if isinstance(settings, Mapping):
                names.update(settings)
        return tuple(
            sorted(
                name
                for name in names
                if isinstance(name, str)
                and (name in SECRET_SETTING_NAMES or _is_secret_field_name(name))
            )
        )

    def credential_values(self) -> tuple[str, ...]:
        values: set[str] = set()
        for name in self._candidate_fields():
            try:
                value = self.get(name)
            except Exception:
                continue
            if value:
                values.add(value)
        for aliases in SECRET_SETTING_ENV_ALIASES.values():
            for alias in aliases:
                value = os.environ.get(alias)
                if value:
                    values.add(value)
        return tuple(sorted(values, key=len, reverse=True))

    def redact(self, text: str) -> str:
        return redact_text(text, self.credential_values())

    def redact_data(self, value: Any) -> Any:
        return redact_data(value, self.credential_values())

    @property
    def rotation_id(self) -> str | None:
        if self._explicit_rotation_id is not None:
            return self._explicit_rotation_id
        try:
            settings = self._settings_object()
        except Exception:
            settings = None
        if settings is None:
            return None
        return safe_rotation_id(getattr(settings, 'business_secret_rotation_id', None))

    def snapshot(self) -> SecretProviderSnapshot:
        configured: list[str] = []
        for name in SECRET_SETTING_NAMES:
            try:
                if self.get(name):
                    configured.append(name)
            except Exception:
                continue
        return SecretProviderSnapshot(
            provider_version=self.version,
            rotation_version=SECRET_ROTATION_SCHEMA_VERSION,
            provider=self._configured_provider,
            revision=self.revision,
            rotation_id=self.rotation_id,
            configured=tuple(sorted(configured)),
        )

    def rotate(
        self,
        settings: Any = _UNSET,
        *,
        rotation_id: Any = _UNSET,
        revision: int | None = None,
    ) -> EnvironmentSecretProvider:
        new_settings = self._settings if settings is _UNSET else settings
        new_rotation_id = (
            self._explicit_rotation_id if rotation_id is _UNSET else safe_rotation_id(rotation_id)
        )
        new_revision = (
            self.revision + 1
            if revision is None
            else (revision if isinstance(revision, int) and revision >= 0 else 0)
        )
        return EnvironmentSecretProvider(
            new_settings,
            rotation_id=new_rotation_id,
            revision=new_revision,
        )

    def replace_settings(self, settings: Any) -> EnvironmentSecretProvider:
        return self.rotate(settings)


SettingsSecretProvider = EnvironmentSecretProvider


def environment_secret_provider(
    settings: Any = None,
    *,
    rotation_id: str | None = None,
    revision: int = 0,
) -> EnvironmentSecretProvider:
    return EnvironmentSecretProvider(settings, rotation_id=rotation_id, revision=revision)


# Short alias used by callers that only need the configured provider.
get_secret_provider = environment_secret_provider


def _environment_secret_values() -> tuple[str, ...]:
    values: set[str] = set()
    for aliases in SECRET_SETTING_ENV_ALIASES.values():
        for alias in aliases:
            value = os.environ.get(alias)
            if value:
                values.add(value)
    return tuple(sorted(values, key=len, reverse=True))


def configured_secret_values(settings: Any = None) -> tuple[str, ...]:
    """Collect configured credentials (values only) for redaction boundaries."""

    if settings is not None:
        try:
            return EnvironmentSecretProvider(settings).credential_values()
        except Exception:
            return _environment_secret_values()
    values = set(_environment_secret_values())
    with suppress(Exception):
        values.update(EnvironmentSecretProvider().credential_values())
    try:
        from graph_service.config import get_settings

        loaded = get_settings()
    except Exception:
        loaded = None
    if loaded is not None:
        with suppress(Exception):
            values.update(EnvironmentSecretProvider(loaded).credential_values())
    return tuple(sorted(values, key=len, reverse=True))


def secret_debug_snapshot(settings: Any = None) -> dict[str, Any]:
    """Return safe provider metadata only; secret values are never included."""

    if settings is not None:
        return environment_secret_provider(settings).snapshot().model_dump(mode='json')
    return environment_secret_provider().snapshot().model_dump(mode='json')


class SecretRedactionFilter(logging.Filter):
    """Scrub configured credentials from log messages and exception tracebacks."""

    _graphiti_secret_filter = True

    def __init__(
        self,
        settings: Any = None,
        *,
        secrets_provider: Callable[[], Iterable[str]] | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._secrets_provider = secrets_provider

    def _secrets(self) -> tuple[str, ...]:
        if self._secrets_provider is not None:
            try:
                return tuple(self._secrets_provider())
            except Exception:
                return ()
        try:
            return configured_secret_values(self._settings)
        except Exception:
            return ()

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = self._secrets()
        if not secrets:
            return True
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        redacted_message = redact_text(message, secrets)
        if redacted_message != message:
            record.msg = redacted_message
            record.args = ()
        if record.exc_info:
            try:
                exception_text = logging.Formatter().formatException(record.exc_info)
            except Exception:
                exception_text = '[exception]'
            record.exc_text = redact_text(exception_text, secrets)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_text(record.exc_text, secrets)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info, secrets)
        return True


def redacting_logger(name: str, *, settings: Any = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(getattr(existing, '_graphiti_secret_filter', False) for existing in logger.filters):
        logger.addFilter(SecretRedactionFilter(settings))
    return logger
