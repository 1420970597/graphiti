"""Process-local admission coordination for document uploads.

The request-body limit middleware and the documents router share one
process-local upload permit per event loop. Keeping the coordination here lets
the HTTP middleware avoid importing a router module while both layers still
hold the same permit.
"""

from __future__ import annotations

import asyncio
from weakref import WeakKeyDictionary

MAX_CONCURRENT_DOCUMENT_REGISTRATIONS = 1
DOCUMENT_REGISTRATION_ROLES = ('data_admin', 'data_preparer', 'system_admin')

_registration_semaphores: WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = WeakKeyDictionary()


def registration_semaphore() -> asyncio.Semaphore:
    """Return this event loop's process-local document upload semaphore."""

    loop = asyncio.get_running_loop()
    limit = MAX_CONCURRENT_DOCUMENT_REGISTRATIONS
    entry = _registration_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        semaphore = asyncio.Semaphore(limit)
        _registration_semaphores[loop] = (limit, semaphore)
        return semaphore
    return entry[1]
