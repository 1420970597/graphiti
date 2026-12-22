from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

DEFAULT_PROVIDER_BASE_URL = 'https://api.openai.com/v1'
PROVIDER_CONFIG_FINGERPRINT_KEY = 'provider_config_fingerprint'
_PROVIDER_CONFIG_FINGERPRINT_VERSION = 'provider-config.v1'

PROVIDER_CONFIG_DRIFT_ERROR = (
    'queued job provider configuration differs from current settings; re-enqueue the job'
)
PROVIDER_CONFIG_UNVERIFIABLE_ERROR = (
    'queued job provider configuration cannot be verified against current settings; '
    're-enqueue the job'
)


class ProviderConfigError(ValueError):
    """A queued job cannot safely use current provider credentials."""


class ProviderConfigDriftError(ProviderConfigError):
    """The queued provider configuration differs from current settings."""


class ProviderConfigUnverifiableError(ProviderConfigError):
    """The queued provider configuration cannot be verified."""


@dataclass(frozen=True)
class ProviderConfigBinding:
    base_url: str
    model_id: str
    fingerprint: str

    def payload_fields(self) -> dict[str, str]:
        return {
            'base_url': self.base_url,
            'model_id': self.model_id,
            PROVIDER_CONFIG_FINGERPRINT_KEY: self.fingerprint,
        }


def _normalize_model_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def canonical_provider_base_url(value: Any) -> str | None:
    """Resolve the effective base URL, including the OpenAI-compatible default."""

    if value is None:
        return DEFAULT_PROVIDER_BASE_URL
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        parts = urlsplit(stripped)
    except ValueError:
        return stripped.rstrip('/')
    if not parts.scheme or not parts.netloc:
        return stripped.rstrip('/')
    try:
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return stripped.rstrip('/')
    if hostname is None:
        return stripped.rstrip('/')
    host_literal = f'[{hostname.lower()}]' if ':' in hostname else hostname.lower()
    userinfo = ''
    if '@' in parts.netloc:
        userinfo = f'{parts.netloc.rsplit("@", 1)[0]}@'
    netloc = f'{userinfo}{host_literal}{f":{port}" if port is not None else ""}'
    return urlunsplit(
        (
            parts.scheme.lower(),
            netloc,
            parts.path.rstrip('/'),
            parts.query,
            parts.fragment,
        )
    )


def provider_config_fingerprint(base_url: str | None, model_id: str) -> str:
    canonical_base_url = canonical_provider_base_url(base_url)
    normalized_model_id = _normalize_model_id(model_id)
    if canonical_base_url is None or normalized_model_id is None:
        raise ValueError('provider configuration is incomplete')
    payload = json.dumps(
        {
            'version': _PROVIDER_CONFIG_FINGERPRINT_VERSION,
            'base_url': canonical_base_url,
            'model_id': normalized_model_id,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def bind_provider_config(settings: Any) -> ProviderConfigBinding:
    """Capture the effective non-secret LLM destination and model for a queued job."""

    base_url = canonical_provider_base_url(getattr(settings, 'openai_base_url', None))
    model_id = _normalize_model_id(getattr(settings, 'model_name', None))
    if base_url is None or model_id is None:
        raise ValueError('provider configuration is incomplete')
    return ProviderConfigBinding(
        base_url=base_url,
        model_id=model_id,
        fingerprint=provider_config_fingerprint(base_url, model_id),
    )


def validate_queued_provider_config(payload: Any, settings: Any) -> ProviderConfigBinding:
    """Validate queued provider config and return the verified current destination.

    Jobs created with the current payload binding carry an explicit effective base URL,
    model ID and non-secret config fingerprint. Historical legacy payloads without a
    fingerprint are accepted only when their explicitly recorded effective base URL and
    model ID verifiably match current settings; missing or malformed fields are treated
    as unverifiable. Credentials are never part of the binding or fingerprint, so key
    rotation at the same destination remains allowed.
    """

    if not isinstance(payload, Mapping):
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    current_base_url = canonical_provider_base_url(getattr(settings, 'openai_base_url', None))
    current_model_id = _normalize_model_id(getattr(settings, 'model_name', None))
    if current_base_url is None or current_model_id is None:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    current_fingerprint = provider_config_fingerprint(current_base_url, current_model_id)

    if 'base_url' not in payload:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    recorded_base_url = canonical_provider_base_url(payload.get('base_url'))
    recorded_model_id = _normalize_model_id(payload.get('model_id'))
    if recorded_base_url is None or recorded_model_id is None:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    recorded_fingerprint = provider_config_fingerprint(recorded_base_url, recorded_model_id)

    if PROVIDER_CONFIG_FINGERPRINT_KEY in payload:
        stored_fingerprint = payload.get(PROVIDER_CONFIG_FINGERPRINT_KEY)
        if not isinstance(stored_fingerprint, str) or stored_fingerprint != recorded_fingerprint:
            raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
        if stored_fingerprint != current_fingerprint:
            raise ProviderConfigDriftError(PROVIDER_CONFIG_DRIFT_ERROR)
    elif recorded_fingerprint != current_fingerprint:
        raise ProviderConfigDriftError(PROVIDER_CONFIG_DRIFT_ERROR)

    return ProviderConfigBinding(
        base_url=current_base_url,
        model_id=current_model_id,
        fingerprint=current_fingerprint,
    )
