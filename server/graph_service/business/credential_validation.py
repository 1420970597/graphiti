"""Reject published example placeholders before they become working credentials.

The tracked deployment templates ship recognizable ``replace-with-...`` values.
A partially edited copy would otherwise authenticate an administrator with a
public password or keep a provider endpoint that rejects every model call while
the stack still looks healthy. These checks are pure string comparisons: they
never echo a configured value, never contact a provider, and never rewrite a
valid custom endpoint.
"""

from __future__ import annotations

from typing import Any

PUBLISHED_PLACEHOLDER_PREFIX = 'replace-with-'


def _plain_text(value: Any) -> str | None:
    if value is None:
        return None
    get_secret_value = getattr(value, 'get_secret_value', None)
    if callable(get_secret_value):
        value = get_secret_value()
    if not isinstance(value, str):
        return None
    return value


def is_published_placeholder(value: Any) -> bool:
    """Return True for an unmistakable published template placeholder.

    Matching is anchored at the start of the stripped, case-folded value so a
    real credential that merely contains the same text still passes.
    """
    text = _plain_text(value)
    if text is None:
        return False
    return text.strip().casefold().startswith(PUBLISHED_PLACEHOLDER_PREFIX)


def _placeholder(settings: Any, attribute: str) -> bool:
    return is_published_placeholder(getattr(settings, attribute, None))


def _remote_embedding_configured(settings: Any) -> bool:
    model_id = _plain_text(getattr(settings, 'embedding_model_id', None))
    return bool(model_id and model_id.strip())


def provider_placeholder_setting_names(settings: Any) -> tuple[str, ...]:
    """Return safe environment names whose provider values are placeholders.

    Only names are returned, never configured values. Embedding settings are
    reported only when a remote embedding model is configured; leftover values
    next to the local FastEmbed fallback do not affect valid deployments.
    """
    names: list[str] = []
    if _placeholder(settings, 'openai_api_key'):
        names.append('LLM_API_KEY')
    if _placeholder(settings, 'model_name'):
        names.append('LLM_MODEL_ID')
    if _placeholder(settings, 'openai_base_url'):
        names.append('LLM_BASE_URL')
    if _remote_embedding_configured(settings):
        for attribute, name in (
            ('embedding_model_id', 'EMBEDDING_MODEL_ID'),
            ('embedding_api_key', 'EMBEDDING_API_KEY'),
            ('embedding_base_url', 'EMBEDDING_BASE_URL'),
        ):
            if _placeholder(settings, attribute):
                names.append(name)
    return tuple(names)


def database_placeholder_setting_names(settings: Any) -> tuple[str, ...]:
    """Return required database credential names that are still placeholders."""
    if str(getattr(settings, 'db_backend', 'neo4j')) != 'neo4j':
        return ()
    if _placeholder(settings, 'neo4j_password'):
        return ('NEO4J_PASSWORD',)
    return ()


def raise_for_fatal_placeholder_settings(settings: Any) -> None:
    """Refuse to start when a required database credential is a placeholder.

    The message lists only environment names so a log line can never carry the
    configured value. Provider placeholders are reported by readiness instead
    of aborting startup, so the stack stays observable while it is not healthy.
    """
    names = database_placeholder_setting_names(settings)
    if not names:
        return
    raise RuntimeError(
        'refusing to start with published example placeholder credentials: '
        + ', '.join(names)
        + '; configure unique real values in the deployment environment'
    )
