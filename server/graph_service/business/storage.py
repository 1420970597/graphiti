"""Shared process-wide business storage factories.

The HTTP app, its routers and the queue worker must resolve the same cached
``DocumentStore`` instance. Importing the factory from a router would make the
worker depend on the HTTP adapter, so it lives beside the storage it builds.
"""

from __future__ import annotations

from functools import lru_cache

from graph_service.business.document_store import DocumentStore
from graph_service.config import get_settings


@lru_cache
def get_document_store() -> DocumentStore:
    settings = get_settings()
    return DocumentStore(settings.business_database_path, settings.business_storage_path)
