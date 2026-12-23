from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BUSINESS_COMPOSE = REPO_ROOT / 'docker-compose.business.yml'
BUSINESS_ENV_EXAMPLE = REPO_ROOT / '.env.business.example'

_MIB = 1024**2
_GIB = 1024**3
_SIZE = re.compile(r'(?P<amount>\d+)(?P<unit>[KMGT]?)', re.IGNORECASE)
_INTERPOLATION = re.compile(r'\$\{[A-Z0-9_]+:-([^}]*)\}')


def _document() -> dict:
    return yaml.load(BUSINESS_COMPOSE.read_text(), Loader=yaml.BaseLoader)


def _services() -> dict[str, dict]:
    services = _document()['services']
    assert isinstance(services, dict)
    return services


def _size(value: str) -> int:
    match = _SIZE.fullmatch(value.strip())
    assert match is not None, f'unsupported size: {value!r}'
    amount = int(match.group('amount'))
    unit = match.group('unit').upper()
    return amount * {'': 1, 'K': 1024, 'M': _MIB, 'G': _GIB, 'T': 1024 * _GIB}[unit]


def _default(value: str) -> str:
    match = _INTERPOLATION.fullmatch(value)
    return match.group(1) if match else value


def _neo4j_environment() -> dict[str, str]:
    environment = _services()['neo4j']['environment']
    assert isinstance(environment, dict)
    return environment


def test_neo4j_memory_defaults_fit_the_4g_cgroup_with_headroom():
    environment = _neo4j_environment()
    limits = _services()['neo4j']['deploy']['resources']['limits']

    limit = _size(limits['memory'])
    heap_initial = _size(_default(environment['NEO4J_server_memory_heap_initial__size']))
    heap_max = _size(_default(environment['NEO4J_server_memory_heap_max__size']))
    page_cache = _size(_default(environment['NEO4J_server_memory_pagecache_size']))

    assert limit == 4 * _GIB
    # Matches `neo4j-admin server memory-recommendation --memory=4g`.
    assert heap_initial == heap_max == 2 * _GIB
    assert page_cache == 512 * _MIB
    # Always leave at least 1 GiB for JVM native memory, Lucene/Netty buffers,
    # and the OS; the vendor default leaves about 1.5 GiB.
    assert heap_max + page_cache <= limit - 1 * _GIB


def test_neo4j_memory_settings_use_entrypoint_names_and_allow_overrides():
    environment = _neo4j_environment()

    # Neo4j's Docker entrypoint maps NEO4J_<setting> with dots as single
    # underscores and literal underscores doubled, hence `initial__size`.
    assert environment['NEO4J_server_memory_heap_initial__size'] == (
        '${BUSINESS_NEO4J_HEAP_SIZE:-2G}'
    )
    assert environment['NEO4J_server_memory_heap_max__size'] == ('${BUSINESS_NEO4J_HEAP_SIZE:-2G}')
    assert environment['NEO4J_server_memory_pagecache_size'] == (
        '${BUSINESS_NEO4J_PAGE_CACHE_SIZE:-512M}'
    )

    example = BUSINESS_ENV_EXAMPLE.read_text()
    assert 'BUSINESS_NEO4J_HEAP_SIZE=2G' in example
    assert 'BUSINESS_NEO4J_PAGE_CACHE_SIZE=512M' in example


def test_neo4j_logs_are_persisted_on_a_named_volume_and_rotated():
    document = _document()
    neo4j = document['services']['neo4j']
    environment = neo4j['environment']

    assert 'neo4j_data:/data' in neo4j['volumes']
    assert 'neo4j_logs:/logs' in neo4j['volumes']
    assert 'neo4j_logs' in document['volumes']

    # Docker's json-file rotation bounds stdout/stderr; the image log4j config
    # bounds the files under /logs, and the GC appender is explicit here.
    assert neo4j['logging'] == {
        'driver': 'json-file',
        'options': {'max-size': '10m', 'max-file': '3'},
    }
    assert environment['NEO4J_server_logs_gc_rotation_size'] == (
        '${BUSINESS_NEO4J_GC_LOG_MAX_SIZE:-20M}'
    )
    assert environment['NEO4J_server_logs_gc_rotation_keep__number'] == (
        '${BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER:-5}'
    )

    example = BUSINESS_ENV_EXAMPLE.read_text()
    assert 'BUSINESS_NEO4J_GC_LOG_MAX_SIZE=20M' in example
    assert 'BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER=5' in example
