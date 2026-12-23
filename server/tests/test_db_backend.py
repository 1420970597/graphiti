from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from graph_service import zep_graphiti
from graph_service.config import Settings


def make_settings(**overrides: Any) -> Settings:
    return Settings(openai_api_key='test-key', **overrides)


def test_db_backend_defaults_to_neo4j(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('DB_BACKEND', raising=False)

    assert make_settings().db_backend == 'neo4j'


@pytest.mark.parametrize('backend', ['neo4j', 'falkordb'])
def test_db_backend_accepts_established_names(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv('DB_BACKEND', backend)

    assert make_settings().db_backend == backend


@pytest.mark.parametrize('backend', ['falkor', 'FalkorDB', 'Neo4j', 'neo4j '])
def test_db_backend_rejects_typos_and_casing(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setenv('DB_BACKEND', backend)

    with pytest.raises(ValidationError) as excinfo:
        make_settings()

    message = str(excinfo.value)
    assert 'DB_BACKEND' in message
    assert repr(backend) in message
    assert "'neo4j'" in message
    assert "'falkordb'" in message


def test_invalid_db_backend_is_rejected_before_driver_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_driver(**_kwargs: object) -> None:
        raise AssertionError('a driver must not be created for an invalid DB_BACKEND')

    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', fail_driver)
    monkeypatch.setattr(
        zep_graphiti,
        '_create_llm_runtime',
        lambda _settings: pytest.fail('LLM runtime must not be created for an invalid DB_BACKEND'),
    )
    # Bypass Settings validation to exercise the driver dispatch boundary directly.
    settings = Settings.model_construct(db_backend='falkor')

    with pytest.raises(ValueError, match='DB_BACKEND'):
        zep_graphiti._create_graphiti_client(settings)


@pytest.mark.parametrize(
    ('backend', 'driver_name'),
    [('neo4j', 'Neo4jDriver'), ('falkordb', 'FalkorDriver')],
)
def test_configured_db_backend_dispatches_to_its_driver(
    monkeypatch: pytest.MonkeyPatch, backend: str, driver_name: str
) -> None:
    created_drivers: list[str] = []

    class FakeDriver:
        def __init__(self, **_kwargs: object) -> None:
            created_drivers.append(driver_name)

    class FakeGraphiti:
        def __init__(self, **_kwargs: object) -> None:
            pass

    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', FakeDriver)
    if driver_name == 'FalkorDriver':
        from graphiti_core.driver import falkordb_driver

        monkeypatch.setattr(falkordb_driver, 'FalkorDriver', FakeDriver)
    monkeypatch.setattr(zep_graphiti, 'ZepGraphiti', FakeGraphiti)
    monkeypatch.setattr(zep_graphiti, '_create_llm_runtime', lambda _settings: object())
    settings = make_settings(
        db_backend=backend,
        neo4j_uri='bolt://neo4j.example:7687',
        neo4j_user='neo4j',
        neo4j_password='test-password',
    )

    zep_graphiti._create_graphiti_client(settings)

    assert created_drivers == [driver_name]
