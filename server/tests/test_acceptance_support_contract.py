"""Narrow regression proof for the acceptance support contracts.

The fixture must reject a wrong bearer token or a model id outside the
per-shape allowlist and count that failure without storing the credential, and
the API/worker child environment must not inherit local settings. Without these
checks the cross-process acceptance could stay green while the stack talked to
the wrong provider settings.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from acceptance_support import (
    FIXTURE_API_KEY,
    BusinessProcessStack,
    FixtureModelServer,
)


def _post(
    port: int,
    path: str,
    payload: dict[str, object],
    authorization: str | None,
) -> tuple[int, dict[str, object]]:
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}{path}',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    if authorization is not None:
        request.add_header('Authorization', authorization)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - loopback
            return response.status, json.loads(response.read() or b'{}')
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b'{}')


def test_fixture_rejects_wrong_authorization_without_echoing_it() -> None:
    with FixtureModelServer() as fixture:
        status, _ = _post(
            fixture.port,
            '/v1/chat/completions',
            {'model': 'catalog-fixture', 'messages': []},
            'Bearer not-the-fixture-key',
        )
        assert status == 401
        status, _ = _post(
            fixture.port,
            '/v1/chat/completions',
            {'model': 'catalog-fixture', 'messages': []},
            None,
        )
        assert status == 401
        assert fixture.state.auth_failures == ['chat', 'chat']
        assert all('not-the-fixture-key' not in failure for failure in fixture.state.auth_failures)
        assert fixture.state.model_failures == []


def test_fixture_rejects_model_outside_each_shape_allowlist() -> None:
    authorization = f'Bearer {FIXTURE_API_KEY}'
    with FixtureModelServer() as fixture:
        status, _ = _post(
            fixture.port,
            '/v1/chat/completions',
            {'model': 'some-other-model', 'messages': []},
            authorization,
        )
        assert status == 400
        status, _ = _post(
            fixture.port,
            '/v1/embeddings',
            {'model': 'catalog-fixture', 'input': ['catalog text']},
            authorization,
        )
        assert status == 400
        assert fixture.state.model_failures == [
            "chat: 'some-other-model'",
            "embeddings: 'catalog-fixture'",
        ]
        assert fixture.state.auth_failures == []


def test_fixture_accepts_only_the_exact_contract() -> None:
    authorization = f'Bearer {FIXTURE_API_KEY}'
    with FixtureModelServer() as fixture:
        status, embedding_body = _post(
            fixture.port,
            '/v1/embeddings',
            {'model': 'catalog-fixture-embedding', 'input': ['catalog text']},
            authorization,
        )
        assert status == 200
        assert len(embedding_body['data']) == 1  # type: ignore[arg-type]
        status, _ = _post(
            fixture.port,
            '/v1/chat/completions',
            {'model': 'catalog-fixture', 'messages': [{'role': 'user', 'content': 'unmatched'}]},
            authorization,
        )
        assert status == 200
        assert fixture.state.auth_failures == []
        assert fixture.state.model_failures == []
        assert fixture.state.records[-1].kind == 'unknown'


def test_child_environment_does_not_inherit_local_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('LLM_API_KEY', 'inherited-key-that-must-not-leak')
    monkeypatch.setenv('NEO4J_URI', 'bolt://inherited:7687')
    monkeypatch.setenv('HOME', '/inherited-home')
    stack = BusinessProcessStack(
        run_dir=tmp_path,
        fixture_base_url='http://127.0.0.1:1/v1',
        embedding_dim=8,
        code_version='test-version',
        bootstrap_username='bootstrap',
        bootstrap_password='bootstrap-password',
        extra_env={
            'NEO4J_URI': 'bolt://explicit:7687',
            'NEO4J_USER': 'neo4j',
            'NEO4J_PASSWORD': 'explicit-test-password',
        },
    )
    environment = stack.service_environment()
    assert environment['LLM_API_KEY'] == FIXTURE_API_KEY
    assert environment['OPENAI_API_KEY'] == FIXTURE_API_KEY
    assert environment['NEO4J_URI'] == 'bolt://explicit:7687'
    assert environment['HOME'] == str(tmp_path / 'home')
    assert 'inherited-key-that-must-not-leak' not in environment.values()
    assert '/inherited-home' not in environment.values()
