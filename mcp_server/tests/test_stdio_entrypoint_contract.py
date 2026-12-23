"""Offline contract checks for MCP stdio test wiring.

These tests never launch the MCP server, connect to a database, or call a
model: stdio and the client session are faked, and only the resolved entry
point, configuration path, and pytest fixture discovery are asserted.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

import tests.test_comprehensive_integration as comprehensive
import tests.test_fixtures as fixtures

pytestmark = pytest.mark.unit

MCP_SERVER_ROOT = Path(__file__).resolve().parent.parent
ENTRYPOINT = MCP_SERVER_ROOT / 'main.py'
CONFIG = MCP_SERVER_ROOT / 'config' / 'config.yaml'


class FakeSession:
    """Minimal stand-in for an initialized MCP ClientSession."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def initialize(self) -> None:
        pass

    async def call_tool(self, _name: str, _arguments: dict[str, Any]) -> None:
        return None


def fake_stdio_client(captured: list[Any]):
    """Build a stdio_client replacement that records server parameters."""

    @asynccontextmanager
    async def stdio(server_params):
        captured.append(server_params)
        yield object(), object()

    return stdio


def resolve_entrypoint(server_params) -> Path:
    """Resolve the script uv would run exactly like the operating system."""
    assert server_params.command == 'uv'
    assert server_params.args[:3] == ['run', 'main.py', '--transport']
    cwd = Path(server_params.cwd or '.')
    return (cwd / server_params.args[1]).resolve()


@pytest.mark.parametrize(
    'caller_cwd',
    [MCP_SERVER_ROOT, MCP_SERVER_ROOT / 'tests'],
    ids=['module-pytest', 'bundled-runner'],
)
def test_entrypoint_and_config_are_independent_of_caller_cwd(monkeypatch, caller_cwd):
    """Both invocation routes must resolve the same main.py and config.yaml."""
    monkeypatch.chdir(caller_cwd)

    server_params = fixtures.mcp_server_stdio_params()

    assert Path(server_params.cwd or '.').resolve() == MCP_SERVER_ROOT
    assert resolve_entrypoint(server_params) == ENTRYPOINT
    # main.py defaults --config to <mcp_server>/config/config.yaml.
    assert (Path(server_params.cwd or '.') / 'config' / 'config.yaml').resolve() == CONFIG


async def test_fixtures_client_uses_the_shared_entrypoint(monkeypatch):
    """graphiti_test_client must launch main.py from the mcp_server root."""
    captured: list[Any] = []
    monkeypatch.setattr(fixtures, 'stdio_client', fake_stdio_client(captured))
    monkeypatch.setattr(fixtures, 'ClientSession', lambda _read, _write: FakeSession())

    async with fixtures.graphiti_test_client(use_mock_llm=True) as (_session, _group_id):
        pass

    (server_params,) = captured
    assert Path(server_params.cwd or '.').resolve() == MCP_SERVER_ROOT
    assert resolve_entrypoint(server_params) == ENTRYPOINT


async def test_comprehensive_client_uses_the_shared_entrypoint(monkeypatch):
    """GraphitiTestClient must launch the same main.py as test_fixtures."""
    captured: list[Any] = []
    monkeypatch.setattr(comprehensive, 'stdio_client', fake_stdio_client(captured))
    monkeypatch.setattr(comprehensive, 'ClientSession', lambda _read, _write: FakeSession())

    async with comprehensive.GraphitiTestClient() as client:
        assert client.session is not None

    (server_params,) = captured
    assert Path(server_params.cwd or '.').resolve() == MCP_SERVER_ROOT
    assert resolve_entrypoint(server_params) == ENTRYPOINT


@pytest.mark.parametrize(
    ('caller_cwd', 'target'),
    [
        (MCP_SERVER_ROOT, 'tests/test_async_operations.py'),
        (MCP_SERVER_ROOT / 'tests', 'test_async_operations.py'),
    ],
    ids=['module-pytest', 'bundled-runner'],
)
def test_performance_benchmark_fixture_is_discovered(caller_cwd, target):
    """pytest must expose the shared fixture to the async performance tests."""
    env = os.environ.copy()
    env['GRAPHITI_TELEMETRY_ENABLED'] = 'false'

    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '--fixtures', '-q', target],
        cwd=caller_cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert 'performance_benchmark' in output, output
