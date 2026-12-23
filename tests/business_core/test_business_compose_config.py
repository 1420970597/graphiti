from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BUSINESS_COMPOSE = REPO_ROOT / 'docker-compose.business.yml'

# Docker defaults to 10s between SIGTERM and SIGKILL, which is not enough for
# uvicorn to drain a large upload, a worker job to finish, or Neo4j to close its
# store. Keep every value explicit and bounded so `docker compose stop/down`
# cannot hang indefinitely.
EXPECTED_STOP_GRACE_SECONDS = {
    'business-api': 120,
    'business-worker': 120,
    'web': 30,
    'neo4j': 120,
}


def _seconds(value: str) -> int:
    match = re.fullmatch(r'(\d+)([smh])', value)
    assert match is not None, f'unsupported Compose duration: {value!r}'
    amount, unit = match.groups()
    return int(amount) * {'s': 1, 'm': 60, 'h': 3600}[unit]


def _business_services() -> dict[str, dict[str, str]]:
    document = yaml.load(BUSINESS_COMPOSE.read_text(), Loader=yaml.BaseLoader)
    services = document['services']
    assert isinstance(services, dict)
    return services


def test_every_business_service_declares_a_bounded_stop_grace_period():
    services = _business_services()

    assert set(services) == set(EXPECTED_STOP_GRACE_SECONDS)
    for name, service in services.items():
        assert 'stop_grace_period' in service, f'{name} must declare stop_grace_period'
        seconds = _seconds(service['stop_grace_period'])
        # Longer than Docker's 10s default, short enough to bound a deployment stop.
        assert 10 < seconds <= 300, f'{name} stop_grace_period is not bounded: {seconds}s'


def test_stop_grace_period_values_cover_request_job_and_database_drain():
    services = _business_services()

    actual = {name: _seconds(service['stop_grace_period']) for name, service in services.items()}
    assert actual == EXPECTED_STOP_GRACE_SECONDS
    # The issue asks for 60-120s on the API and worker so in-flight requests and
    # jobs can drain, while the lease (180s, renewed every 60s) recovers leftovers.
    for name in ('business-api', 'business-worker'):
        assert 60 <= actual[name] <= 120
