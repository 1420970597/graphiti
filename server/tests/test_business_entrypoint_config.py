"""Regression for the normal business API entry points.

Unit tests call the ASGI app directly, so they cannot observe the uvicorn CLI
configuration. These checks keep server-level proxy header parsing disabled in
the production image and the development Compose command, while the app-level
``X-Real-IP`` boundary stays the only trusted source and the listen address
stays ``0.0.0.0``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from graph_service.business.health_probe import API_READINESS_URL, WORKER_READINESS_URL

ROOT = Path(__file__).resolve().parents[2]


def _production_api_command() -> list[str]:
    text = (ROOT / 'server' / 'Dockerfile.business').read_text(encoding='utf-8')
    match = re.search(r'^CMD (\[.*\])$', text, re.MULTILINE)
    assert match is not None
    command = json.loads(match.group(1))
    assert isinstance(command, list)
    return command


def _development_api_command() -> list[str]:
    text = (ROOT / 'docker-compose.dev.yml').read_text(encoding='utf-8')
    match = re.search(
        r'\[[^\[\]]*"graph_service\.business_app:app"[^\[\]]*\]',
        text,
        re.DOTALL,
    )
    assert match is not None
    command = json.loads(match.group(0))
    assert isinstance(command, list)
    return command


def _assert_business_uvicorn_entry(command: list[str]) -> None:
    assert command[1:3] == ['-m', 'uvicorn']
    assert 'graph_service.business_app:app' in command
    assert command[command.index('--host') + 1] == '0.0.0.0'
    assert '--no-proxy-headers' in command
    assert '--proxy-headers' not in command
    assert '--forwarded-allow-ips' not in command


def test_production_image_disables_uvicorn_proxy_headers() -> None:
    _assert_business_uvicorn_entry(_production_api_command())


def test_development_compose_disables_uvicorn_proxy_headers() -> None:
    _assert_business_uvicorn_entry(_development_api_command())


def test_dev_vite_sets_the_single_app_level_real_ip() -> None:
    configs = sorted((ROOT / 'frontend').glob('vite.config.*'))
    assert len(configs) == 1
    text = configs[0].read_text(encoding='utf-8')
    assert "'X-Real-IP'" in text
    assert 'request.socket.remoteAddress' in text
    assert 'X-Forwarded-For' not in text


def test_reference_service_and_business_probes_keep_their_contracts() -> None:
    # The independent Graphiti reference server keeps its own entry point.
    reference = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    assert 'graph_service.main:app' in reference
    assert 'business_app' not in reference
    # The shared API/worker image resolves readiness from the process command.
    assert API_READINESS_URL == 'http://127.0.0.1:8000/readyz'
    assert WORKER_READINESS_URL == 'http://127.0.0.1:8081/readyz'
