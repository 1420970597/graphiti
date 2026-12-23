"""Parity between the shipped Docker configs and the default MCP config."""

from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config'
DEFAULT_CONFIG = CONFIG_DIR / 'config.yaml'
FALKORDB_DOCKER_CONFIGS = [
    'config-docker-falkordb.yaml',
    'config-docker-falkordb-combined.yaml',
]


def load_entity_types(config_path: Path) -> list[dict]:
    with config_path.open(encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file) or {}
    return config['graphiti']['entity_types']


@pytest.mark.parametrize('config_name', FALKORDB_DOCKER_CONFIGS)
def test_falkordb_docker_config_entity_types_match_default(config_name):
    default_entity_types = load_entity_types(DEFAULT_CONFIG)

    assert default_entity_types
    assert load_entity_types(CONFIG_DIR / config_name) == default_entity_types
