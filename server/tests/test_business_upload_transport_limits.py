from __future__ import annotations

import re
from pathlib import Path

import yaml

from graph_service.business.documents_router import (
    MAX_CONCURRENT_DOCUMENT_REGISTRATIONS,
    MAX_DOCUMENT_BYTES,
    DocumentRegistrationFields,
)
from graph_service.business.request_limits import MAX_BUSINESS_UPLOAD_BODY_BYTES

ROOT = Path(__file__).resolve().parents[2]
NGINX_CONF = ROOT / 'frontend' / 'nginx.conf'
BUSINESS_COMPOSE = ROOT / 'docker-compose.business.yml'

MIB = 1024 * 1024
NGINX_UPLOAD_ROUTE_CAP = 513 * MIB
_NGINX_SIZE = re.compile(r'^(?P<number>\d+)(?P<suffix>[kKmMgG]?)$')
_NGINX_SIZE_FACTORS = {'': 1, 'k': 1024, 'm': 1024**2, 'g': 1024**3}


def _nginx_size(value: str) -> int:
    match = _NGINX_SIZE.match(value.strip())
    assert match is not None, f'unsupported nginx size {value!r}'
    return int(match.group('number')) * _NGINX_SIZE_FACTORS[match.group('suffix').lower()]


def _block(text: str, header: str) -> str:
    start = text.index(header)
    opening = text.index('{', start)
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == '{':
            depth += 1
        elif text[position] == '}':
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    raise AssertionError(f'unbalanced nginx block for {header!r}')


def _directive_values(block: str, name: str) -> list[str]:
    values = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped.startswith(f'{name} '):
            values.append(stripped[len(name) :].strip().rstrip(';').strip())
    return values


def _multipart_metadata_budget_bytes() -> int:
    """Budget for the registration fields and standard multipart framing.

    Pydantic bounds string lengths in characters, each requiring up to four
    UTF-8 bytes. Numeric and enum values use short tokens.
    """
    fields = DocumentRegistrationFields.model_fields
    field_bytes = 0
    for field in fields.values():
        max_length = 0
        for metadata in field.metadata:
            candidate = getattr(metadata, 'max_length', None)
            if isinstance(candidate, int):
                max_length = max(max_length, candidate)
        field_bytes += 4 * max_length if max_length else 32
    framing_bytes = (len(fields) + 1) * 256 + 1024
    return field_bytes + framing_bytes


def test_nginx_upload_route_admits_the_file_limit_plus_multipart_overhead():
    text = NGINX_CONF.read_text()
    api_block = _block(text, 'location /api/ {')
    upload_block = _block(api_block, 'location = /api/v1/documents {')

    assert _directive_values(text, 'client_max_body_size') == ['512m', '513m']
    assert _directive_values(api_block, 'client_max_body_size') == ['513m']
    upload_caps = _directive_values(upload_block, 'client_max_body_size')
    assert upload_caps == ['513m']
    assert _nginx_size(upload_caps[0]) == NGINX_UPLOAD_ROUTE_CAP
    assert _multipart_metadata_budget_bytes() <= NGINX_UPLOAD_ROUTE_CAP - MAX_DOCUMENT_BYTES

    # The upload route streams the body instead of buffering it in the web
    # container's tmpfs; no other route changes its buffering behavior.
    assert _directive_values(upload_block, 'proxy_request_buffering') == ['off']
    assert _directive_values(text, 'proxy_request_buffering') == ['off']
    assert _directive_values(upload_block, 'proxy_http_version') == ['1.1']
    assert _directive_values(text, 'proxy_http_version') == ['1.1']

    # URI, host, and client address semantics stay with the enclosing route.
    parent_block = api_block.replace(upload_block, '')
    assert _directive_values(upload_block, 'proxy_pass') == ['http://business-api:8000']
    assert _directive_values(parent_block, 'proxy_pass') == ['http://business-api:8000/api/']
    assert _directive_values(parent_block, 'proxy_set_header') == [
        'Host $host',
        'X-Real-IP $remote_addr',
        'X-Forwarded-For ""',
        'X-Forwarded-Proto ""',
    ]
    # nginx timeouts stay strictly above the frontend long-request budget
    # (10 minutes) and the bounded upload budget cap (30 minutes); see the
    # frontend timeout policy tests and frontend/nginx.conf comments.
    assert _directive_values(text, 'client_body_timeout') == ['630s', '1860s']
    assert _directive_values(parent_block, 'proxy_read_timeout') == ['630s']
    assert _directive_values(parent_block, 'proxy_send_timeout') == ['630s']
    assert _directive_values(upload_block, 'client_body_timeout') == ['1860s']
    assert _directive_values(upload_block, 'proxy_read_timeout') == ['1860s']
    assert _directive_values(upload_block, 'proxy_send_timeout') == ['1860s']


def test_business_api_tmpfs_holds_one_maximum_multipart_spool():
    compose = yaml.safe_load(BUSINESS_COMPOSE.read_text())
    tmpfs = compose['services']['business-api']['tmpfs']
    sizes = {}
    for entry in tmpfs:
        path, _, options = entry.partition(':')
        for option in options.split(','):
            if option.startswith('size='):
                sizes[path] = _nginx_size(option[len('size=') :])

    # FastAPI/Starlette spools multipart files into the process temporary
    # directory before the route runs. One admitted registration per API
    # process keeps the whole 513 MiB request cap within that process's 600 MiB
    # /tmp tmpfs contract.
    assert MAX_CONCURRENT_DOCUMENT_REGISTRATIONS == 1
    assert sizes['/tmp'] >= MAX_BUSINESS_UPLOAD_BODY_BYTES
    assert sizes['/tmp'] >= MAX_DOCUMENT_BYTES + _multipart_metadata_budget_bytes()
