"""Tests for MCP configuration file path precedence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import graphiti_mcp_server as server
from config import schema as schema_module

CLI_PORT = 18471
ENV_PORT = 18472
DEFAULT_PORT = 18473


class _FakeGraphitiService:
    def __init__(self, config, semaphore_limit):
        self.config = config
        self.semaphore_limit = semaphore_limit

    async def initialize(self):
        return None

    async def get_client(self):
        return object()


class _FakeQueueService:
    def initialize(self, client):
        return None


def _write_config(path: Path, port: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'server:\n  port: {port}\n', encoding='utf-8')
    return path


def _set_config_path(monkeypatch: pytest.MonkeyPatch, env_config: str | None) -> None:
    """Set CONFIG_PATH so teardown also restores an initially absent value.

    ``monkeypatch.delenv(..., raising=False)`` registers no undo when the variable
    is already absent, so a later assignment would leak into subsequent tests.
    """
    monkeypatch.setenv('CONFIG_PATH', env_config or '')
    if env_config is None:
        monkeypatch.delenv('CONFIG_PATH')


def _synthetic_config_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    cli_config = _write_config(tmp_path / 'cli.yaml', CLI_PORT)
    env_config = _write_config(tmp_path / 'env.yaml', ENV_PORT)
    default_config = _write_config(tmp_path / 'mcp_server' / 'config' / 'config.yaml', DEFAULT_PORT)
    return cli_config, env_config, default_config


async def _initialize_server_with_configs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    default_config: Path,
    cli_config: Path | None = None,
    env_config: str | None = None,
    cwd: Path | None = None,
):
    # The old CLI default was computed from graphiti_mcp_server.__file__; the
    # schema fallback is module-relative. Point both at the synthetic default.
    monkeypatch.setattr(
        server, '__file__', str(tmp_path / 'mcp_server' / 'src' / 'graphiti_mcp_server.py')
    )
    monkeypatch.setattr(schema_module, 'DEFAULT_CONFIG_PATH', default_config, raising=False)
    monkeypatch.delenv('SERVER__PORT', raising=False)
    _set_config_path(monkeypatch, env_config)

    argv = ['graphiti_mcp_server.py']
    if cli_config is not None:
        argv.extend(['--config', str(cli_config)])
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(server, 'GraphitiService', _FakeGraphitiService)
    monkeypatch.setattr(server, 'QueueService', _FakeQueueService)
    if cwd is not None:
        monkeypatch.chdir(cwd)

    return await server.initialize_server()


async def test_explicit_config_argument_overrides_env_and_default(tmp_path, monkeypatch):
    cli_config, env_config, default_config = _synthetic_config_paths(tmp_path)

    server_config = await _initialize_server_with_configs(
        monkeypatch,
        tmp_path,
        default_config=default_config,
        cli_config=cli_config,
        env_config=str(env_config),
    )

    assert server_config.port == CLI_PORT


async def test_config_path_env_var_overrides_default_without_cli_argument(tmp_path, monkeypatch):
    _, env_config, default_config = _synthetic_config_paths(tmp_path)

    server_config = await _initialize_server_with_configs(
        monkeypatch,
        tmp_path,
        default_config=default_config,
        env_config=str(env_config),
    )

    assert server_config.port == ENV_PORT


@pytest.mark.parametrize('env_config', [None, ''])
async def test_module_relative_default_used_when_no_override_from_other_cwd(
    tmp_path, monkeypatch, env_config
):
    _, _, default_config = _synthetic_config_paths(tmp_path)
    other_cwd = tmp_path / 'other-cwd'
    other_cwd.mkdir()

    server_config = await _initialize_server_with_configs(
        monkeypatch,
        tmp_path,
        default_config=default_config,
        env_config=env_config,
        cwd=other_cwd,
    )

    assert server_config.port == DEFAULT_PORT


@pytest.mark.parametrize('env_config', [None, ''])
def test_graphiti_config_fallback_is_module_relative_from_other_cwd(
    tmp_path, monkeypatch, env_config
):
    _, _, default_config = _synthetic_config_paths(tmp_path)
    monkeypatch.setattr(schema_module, 'DEFAULT_CONFIG_PATH', default_config, raising=False)
    monkeypatch.delenv('SERVER__PORT', raising=False)
    _set_config_path(monkeypatch, env_config)
    other_cwd = tmp_path / 'other-cwd'
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    config = schema_module.GraphitiConfig()

    assert config.server.port == DEFAULT_PORT
