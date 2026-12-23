"""Keep ownership of native work awaited from async code until it really finishes.

An awaited ``run_in_threadpool`` call can stop waiting when the awaiting task is
cancelled while its worker thread keeps running. These helpers drain that owned
worker before re-raising cancellation, so callers never release capacity or
storage while a native call still uses it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from contextlib import suppress
from typing import Any, TypeVar

import anyio

_WorkResult = TypeVar('_WorkResult')


async def await_owned_work(work: Coroutine[Any, Any, _WorkResult]) -> _WorkResult:
    """Keep owning thread-pool work until completion even if the caller is cancelled.

    A direct asyncio task cancellation can finish an awaited Starlette/AnyIO
    run_in_threadpool call while its worker thread is still running. Waiting for the
    owned worker before re-raising cancellation prevents releasing caller capacity or
    deleting/closing a staging file while that worker is still using it.
    """
    worker = asyncio.create_task(work)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Starlette middleware runs requests inside AnyIO cancel scopes, which keep
        # re-delivering cancellation at every await until their scope exits. Shield the
        # drain with AnyIO's cancel scope so waiting for the owned worker does not spin,
        # and suppress late worker failures so request cancellation remains authoritative.
        with anyio.CancelScope(shield=True):
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            with suppress(Exception, asyncio.CancelledError):
                worker.result()
        raise
