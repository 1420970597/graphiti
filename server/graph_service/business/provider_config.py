from __future__ import annotations

import hashlib
import ipaddress
import json
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import idna

DEFAULT_PROVIDER_BASE_URL = 'https://api.openai.com/v1'
PROVIDER_CONFIG_FINGERPRINT_KEY = 'provider_config_fingerprint'
PROVIDER_CONFIG_PAYLOAD_KEYS = frozenset({'base_url', 'model_id', PROVIDER_CONFIG_FINGERPRINT_KEY})
_PROVIDER_CONFIG_FINGERPRINT_VERSION = 'provider-config.v1'
_ALLOWED_PROVIDER_SCHEMES = frozenset({'http', 'https'})
_FORBIDDEN_URL_CHARACTER_CATEGORIES = frozenset({'Cc', 'Cf'})

PROVIDER_CONFIG_INVALID_ERROR = 'LLM provider configuration is invalid'
PROVIDER_CONFIG_DRIFT_ERROR = (
    'queued job provider configuration differs from current settings; re-enqueue the job'
)
PROVIDER_CONFIG_UNVERIFIABLE_ERROR = (
    'queued job provider configuration cannot be verified against current settings; '
    're-enqueue the job'
)


class ProviderConfigError(ValueError):
    """A queued job cannot safely use current provider credentials."""


class ProviderConfigInvalidError(ProviderConfigError):
    """The current provider configuration is not a valid endpoint configuration."""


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


def _has_forbidden_url_character(value: str) -> bool:
    return any(
        unicodedata.category(character) in _FORBIDDEN_URL_CHARACTER_CATEGORIES
        for character in value
    )


def _canonical_host_literal(netloc: str) -> str | None:
    if not netloc or '@' in netloc:
        return None
    if netloc.startswith('['):
        closing = netloc.find(']')
        if closing <= 1:
            return None
        host_text = netloc[1:closing]
        remainder = netloc[closing + 1 :]
        if remainder and not remainder.startswith(':'):
            return None
        raw_port = remainder[1:] if remainder else None
        if '%' in host_text:
            return None
        try:
            ipaddress.IPv6Address(host_text)
        except ValueError:
            return None
        host_literal = f'[{host_text.lower()}]'
    else:
        if '[' in netloc or ']' in netloc:
            return None
        if ':' in netloc:
            host_text, _, raw_port = netloc.partition(':')
            if ':' in raw_port or not raw_port:
                return None
        else:
            host_text, raw_port = netloc, None
        if not host_text or '%' in host_text:
            return None
        if '.' in host_text and all(
            character.isdigit() or character == '.' for character in host_text
        ):
            try:
                ipaddress.IPv4Address(host_text)
            except ValueError:
                return None
            host_literal = host_text
        else:
            try:
                host_literal = idna.encode(host_text, uts46=True, std3_rules=True).decode('ascii')
            except UnicodeError:
                return None
    if raw_port is not None:
        if not raw_port.isascii() or not raw_port.isdigit() or len(raw_port) > 5:
            return None
        try:
            port = int(raw_port)
        except ValueError:
            return None
        if not 1 <= port <= 65535:
            return None
        host_literal = f'{host_literal}:{port}'
    return host_literal


def canonical_provider_base_url(value: Any) -> str | None:
    """Resolve and validate the effective HTTP(S) base URL, including the default.

    Explicit HTTP/HTTPS scheme, path, and port are preserved while scheme, IDNA host
    name, outer spaces, and trailing slashes normalize for endpoint equivalence.
    Credentials, query/fragment delimiters, controls, internal whitespace, malformed
    DNS labels/ports, and scoped IPv6 literals are rejected instead of being copied
    or silently stripped.
    """

    if value is None:
        return DEFAULT_PROVIDER_BASE_URL
    if not isinstance(value, str) or _has_forbidden_url_character(value):
        return None
    stripped = value.strip()
    if not stripped or any(character.isspace() for character in stripped):
        return None
    if '\\' in stripped or '?' in stripped or '#' in stripped:
        return None
    try:
        parts = urlsplit(stripped)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_PROVIDER_SCHEMES:
        return None
    host_literal = _canonical_host_literal(parts.netloc)
    if host_literal is None:
        return None
    path = parts.path.rstrip('/')
    return f'{scheme}://{host_literal}{path}'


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


def recorded_provider_config(payload: Any) -> ProviderConfigBinding:
    """Recover the non-secret provider binding a queued job recorded.

    Unlike :func:`validate_queued_provider_config` this never compares the
    recorded destination with current settings: a return manifest freezes the
    configuration that actually produced the parent. The endpoint/model pair
    must be present and valid, and a recorded fingerprint must match it.
    Historical payloads without a fingerprint derive the same digest instead
    of being rejected, so legacy jobs still freeze a verifiable binding.
    """

    if not isinstance(payload, Mapping) or 'base_url' not in payload:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    base_url = canonical_provider_base_url(payload.get('base_url'))
    model_id = _normalize_model_id(payload.get('model_id'))
    if base_url is None or model_id is None:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    fingerprint = provider_config_fingerprint(base_url, model_id)
    if PROVIDER_CONFIG_FINGERPRINT_KEY in payload:
        stored_fingerprint = payload.get(PROVIDER_CONFIG_FINGERPRINT_KEY)
        if not isinstance(stored_fingerprint, str) or stored_fingerprint != fingerprint:
            raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    return ProviderConfigBinding(base_url=base_url, model_id=model_id, fingerprint=fingerprint)


def bind_provider_config(settings: Any) -> ProviderConfigBinding:
    """Capture the effective non-secret LLM destination and model for a queued job."""

    base_url = canonical_provider_base_url(getattr(settings, 'openai_base_url', None))
    model_id = _normalize_model_id(getattr(settings, 'model_name', None))
    if base_url is None or model_id is None:
        raise ProviderConfigInvalidError(PROVIDER_CONFIG_INVALID_ERROR)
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


def validate_queued_document_ingest_provider_config(
    payload: Any, settings: Any
) -> ProviderConfigBinding:
    """Validate provider binding for a queued document-ingest job.

    Document-ingest jobs created after provider binding carry the effective base
    URL, model ID and fingerprint and must match current settings exactly under
    :func:`validate_queued_provider_config`. Pre-upgrade document-ingest payloads
    recorded none of those keys; they remain runnable only while current settings
    form a valid provider configuration, and otherwise fail with the fixed
    unverifiable error before any provider or graph client is constructed. A
    payload with only some binding keys is treated as malformed, never as legacy.
    """

    if not isinstance(payload, Mapping):
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    if any(key in payload for key in PROVIDER_CONFIG_PAYLOAD_KEYS):
        return validate_queued_provider_config(payload, settings)
    if not all(key in payload for key in ('document_id', 'graph_scope', 'corpus_id')):
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR)
    try:
        return bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise ProviderConfigUnverifiableError(PROVIDER_CONFIG_UNVERIFIABLE_ERROR) from error
