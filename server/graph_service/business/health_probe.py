"""HTTP readiness probe for the shared business API/worker container image."""

from __future__ import annotations

import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path

API_READINESS_URL = 'http://127.0.0.1:8000/readyz'
WORKER_READINESS_URL = 'http://127.0.0.1:8081/readyz'
WORKER_ENTRYPOINT = 'graph_service.business.worker'
PROBE_TIMEOUT_SECONDS = 3.0


def resolve_probe_url(cmdline: Sequence[str]) -> str:
    command = ' '.join(str(part) for part in cmdline)
    if WORKER_ENTRYPOINT in command:
        return WORKER_READINESS_URL
    return API_READINESS_URL


def read_process_cmdline(pid: int = 1) -> list[str]:
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return []
    return [part.decode('utf-8', errors='replace') for part in raw.split(b'\0') if part]


def probe_url(url: str, *, timeout_seconds: float = PROBE_TIMEOUT_SECONDS) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout_seconds) as response:
            response.read(4096)
            return response.status == 200
    except Exception:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        url = resolve_probe_url(read_process_cmdline())
    elif len(args) == 2 and args[0] == '--url':
        url = args[1]
    elif len(args) == 2 and args[0] == '--role':
        if args[1] == 'api':
            url = API_READINESS_URL
        elif args[1] == 'worker':
            url = WORKER_READINESS_URL
        else:
            return 2
    else:
        return 2
    return 0 if probe_url(url) else 1


if __name__ == '__main__':
    raise SystemExit(main())
