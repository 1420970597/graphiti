from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from graph_service import business_app as business_app_module
from graph_service.business import health as health_module
from graph_service.business.credential_validation import (
    is_published_placeholder,
    provider_placeholder_setting_names,
    raise_for_fatal_placeholder_settings,
)
from graph_service.business.health import (
    CHECK_NOT_CONFIGURED,
    CHECK_READY,
    CHECK_UNAVAILABLE,
    check_readiness,
)
from graph_service.business.identity import BusinessPasswordPolicyError, BusinessUserStore
from graph_service.business.repository import BusinessRepository

ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER = 'replace-with-secret'


class _FakeNeo4jResult:
    records = [{'ok': 1}]


class _FakeNeo4jDriver:
    async def execute_query(self, _query: str, **_kwargs: Any) -> _FakeNeo4jResult:
        return _FakeNeo4jResult()

    async def close(self) -> None:
        return None


@pytest.fixture
def fake_neo4j(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        health_module,
        '_create_neo4j_driver',
        lambda _settings, _timeout: _FakeNeo4jDriver(),
    )


def _settings(database_path: Path, **overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        'business_database_path': str(database_path),
        'db_backend': 'neo4j',
        'neo4j_uri': 'bolt://synthetic.test:7687',
        'neo4j_user': 'neo4j',
        'neo4j_password': 'synthetic-neo4j-password',
        'openai_api_key': 'synthetic-llm-key',
        'openai_base_url': 'https://synthetic-llm.test/v1',
        'model_name': 'synthetic-model',
        'embedding_model_id': None,
        'embedding_api_key': None,
        'embedding_base_url': None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _ready_database(tmp_path: Path) -> str:
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    repository.close()
    return str(database_path)


@pytest.mark.parametrize(
    'value',
    (
        PLACEHOLDER,
        '  Replace-With-Supported-Model  ',
        SecretStr('replace-with-a-unique-password-at-least-12-characters'),
    ),
)
def test_published_placeholder_values_are_detected(value: Any) -> None:
    assert is_published_placeholder(value) is True


@pytest.mark.parametrize(
    'value',
    (None, '', '   ', 'ci-placeholder', 'sk-replace-with-', 'real-secret-replace-with-tail', 123),
)
def test_narrow_placeholder_detection_accepts_ordinary_values(value: Any) -> None:
    assert is_published_placeholder(value) is False


@pytest.mark.parametrize(
    'password',
    (
        PLACEHOLDER,
        'REPLACE-WITH-ADMIN-PASSWORD',
        'replace-with-a-unique-password-at-least-12-characters',
    ),
)
def test_bootstrap_rejects_every_published_placeholder_prefix(
    tmp_path: Path, password: str
) -> None:
    database_path = str(tmp_path / 'bootstrap.db')
    with pytest.raises(ValueError) as error:
        BusinessUserStore(
            database_path,
            bootstrap_username='business-admin',
            bootstrap_password=password,
        )

    message = str(error.value)
    assert 'published placeholder' in message
    assert password not in message
    assert 'business-admin' not in message
    reopened = BusinessUserStore(database_path)
    try:
        assert reopened.has_users() is False
        assert reopened.list_users() == []
        assert reopened.create_session('business-admin', password) is None
    finally:
        reopened.close()


def test_bootstrap_accepts_real_password_and_existing_users_ignore_placeholder(
    tmp_path: Path,
) -> None:
    database_path = str(tmp_path / 'existing.db')
    created = BusinessUserStore(
        database_path,
        bootstrap_username='original-admin',
        bootstrap_password='a-strong-original-password',
    )
    try:
        assert created.has_users() is True
    finally:
        created.close()

    restarted = BusinessUserStore(
        database_path,
        bootstrap_username='replacement-admin',
        bootstrap_password=PLACEHOLDER,
    )
    try:
        assert [user['username'] for user in restarted.list_users()] == ['original-admin']
        assert restarted.create_session('original-admin', 'a-strong-original-password') is not None
    finally:
        restarted.close()


def test_account_password_paths_and_legacy_login_reject_published_placeholders(
    tmp_path: Path,
) -> None:
    store = BusinessUserStore(str(tmp_path / 'accounts.db'))
    try:
        with pytest.raises(ValueError, match='published example placeholder'):
            store.create_user(
                username='account-admin',
                password=PLACEHOLDER,
                roles=['read_only'],
                corpus_ids=None,
                graph_scopes=None,
            )
        admin = store.create_user(
            username='account-admin',
            password='a-strong-account-password',
            roles=['system_admin'],
            corpus_ids=None,
            graph_scopes=None,
        )
        with pytest.raises(ValueError, match='published example placeholder'):
            store.update_user(admin['user_id'], {'password': PLACEHOLDER})

        session = store.create_session('account-admin', 'a-strong-account-password')
        assert session is not None
        token, _ = session
        with pytest.raises(BusinessPasswordPolicyError):
            store.change_own_password(
                admin['user_id'],
                current_password='a-strong-account-password',
                new_password=PLACEHOLDER,
                current_token=token,
            )

        # A legacy database may already have stored the public placeholder; the
        # hash verifies, but login must still refuse the published value.
        stored_hash = store._password_hash(PLACEHOLDER)
        store._connection.execute(
            'UPDATE business_users SET password_hash = ? WHERE user_id = ?',
            (stored_hash, admin['user_id']),
        )
        store._connection.commit()
        assert store._verify_password(PLACEHOLDER, stored_hash) is True
        assert store.create_session('account-admin', PLACEHOLDER) is None
    finally:
        store.close()


def test_provider_placeholder_names_cover_llm_and_only_configured_remote_embedding() -> None:
    settings = _settings(
        Path('/unused'),
        openai_api_key=PLACEHOLDER,
        model_name='replace-with-supported-model',
        embedding_model_id='',
        embedding_api_key=PLACEHOLDER,
        embedding_base_url='replace-with-endpoint',
    )
    # Local FastEmbed ignores leftover embedding values, so only LLM names appear.
    assert provider_placeholder_setting_names(settings) == ('LLM_API_KEY', 'LLM_MODEL_ID')

    settings.embedding_model_id = 'replace-with-embedding-model'
    assert provider_placeholder_setting_names(settings) == (
        'LLM_API_KEY',
        'LLM_MODEL_ID',
        'EMBEDDING_MODEL_ID',
        'EMBEDDING_API_KEY',
        'EMBEDDING_BASE_URL',
    )

    settings.embedding_model_id = 'remote-embedding-model'
    assert provider_placeholder_setting_names(settings) == (
        'LLM_API_KEY',
        'LLM_MODEL_ID',
        'EMBEDDING_API_KEY',
        'EMBEDDING_BASE_URL',
    )

    settings.openai_api_key = 'real-llm-key'
    settings.model_name = 'real-model'
    settings.embedding_api_key = 'real-embedding-key'
    settings.embedding_base_url = 'https://embedding.example.test/v1'
    assert provider_placeholder_setting_names(settings) == ()


def test_fatal_placeholder_database_credential_is_rejected_without_leaking_value() -> None:
    with pytest.raises(RuntimeError) as error:
        raise_for_fatal_placeholder_settings(_settings(Path('/unused'), neo4j_password=PLACEHOLDER))
    message = str(error.value)
    assert 'NEO4J_PASSWORD' in message
    assert PLACEHOLDER not in message

    # FalkorDB does not use the Neo4j password, and a real password is accepted.
    raise_for_fatal_placeholder_settings(
        _settings(Path('/unused'), db_backend='falkordb', neo4j_password=PLACEHOLDER)
    )
    raise_for_fatal_placeholder_settings(
        _settings(Path('/unused'), neo4j_password='a-real-neo4j-password')
    )


@pytest.mark.asyncio
async def test_readiness_reports_placeholder_provider_config_truthfully(
    tmp_path: Path, fake_neo4j: None
) -> None:
    database_path = _ready_database(tmp_path)
    settings = _settings(Path(database_path), openai_api_key=PLACEHOLDER)

    report = await check_readiness(settings)
    assert report.ready is False
    assert report.status_code == 503
    assert report.as_dict()['checks'] == {
        'sqlite': CHECK_READY,
        'neo4j': CHECK_READY,
        'llm': CHECK_UNAVAILABLE,
        'embedding': CHECK_NOT_CONFIGURED,
    }
    assert PLACEHOLDER not in str(report.as_dict())

    settings.openai_api_key = 'real-llm-key'
    settings.embedding_model_id = 'remote-embedding-model'
    settings.embedding_api_key = PLACEHOLDER
    settings.embedding_base_url = 'https://embedding.example.test/v1'
    report = await check_readiness(settings)
    assert report.ready is False
    assert report.as_dict()['checks']['embedding'] == CHECK_UNAVAILABLE

    settings.embedding_api_key = 'real-embedding-key'
    report = await check_readiness(settings)
    assert report.ready is True
    assert report.status_code == 200
    assert report.as_dict()['checks']['embedding'] == CHECK_READY


@pytest.mark.asyncio
async def test_readiness_never_treats_placeholder_database_password_as_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = _ready_database(tmp_path)
    drivers: list[Any] = []

    def factory(_settings: Any, _timeout: float) -> Any:
        drivers.append(object())
        raise AssertionError('a placeholder password must not create a driver')

    monkeypatch.setattr(health_module, '_create_neo4j_driver', factory)

    report = await check_readiness(_settings(Path(database_path), neo4j_password=PLACEHOLDER))

    assert report.as_dict()['checks']['neo4j'] == CHECK_UNAVAILABLE
    assert drivers == []


@pytest.mark.asyncio
async def test_readiness_keeps_local_embedding_and_custom_endpoint_accepted(
    tmp_path: Path, fake_neo4j: None
) -> None:
    database_path = _ready_database(tmp_path)
    settings = _settings(
        Path(database_path),
        openai_base_url='http://127.0.0.1:11434/v1',
        embedding_model_id='',
        embedding_api_key=PLACEHOLDER,
        embedding_base_url='replace-with-endpoint',
    )

    report = await check_readiness(settings)

    assert report.ready is True
    assert report.as_dict()['checks']['llm'] == CHECK_READY
    assert report.as_dict()['checks']['embedding'] == CHECK_NOT_CONFIGURED


@pytest.mark.asyncio
async def test_api_readyz_exposes_placeholder_checks_without_values(
    tmp_path: Path, fake_neo4j: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = _ready_database(tmp_path)
    settings = _settings(Path(database_path), openai_api_key=PLACEHOLDER)
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)

    async with AsyncClient(
        transport=ASGITransport(app=business_app_module.app),
        base_url='http://business.test',
    ) as client:
        response = await client.get('/readyz')

    assert response.status_code == 503
    payload = response.json()
    assert payload['checks']['llm'] == CHECK_UNAVAILABLE
    assert payload['checks']['embedding'] == CHECK_NOT_CONFIGURED
    assert PLACEHOLDER not in response.text


@pytest.mark.asyncio
async def test_api_startup_refuses_placeholder_database_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(Path('/unused'), neo4j_password=PLACEHOLDER)
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)

    with pytest.raises(RuntimeError, match='NEO4J_PASSWORD'):
        async with business_app_module.lifespan(business_app_module.app):
            pass


def test_business_example_env_ships_no_published_placeholders() -> None:
    lines = (ROOT / '.env.business.example').read_text(encoding='utf-8').splitlines()
    configured = [line for line in lines if line.strip() and not line.lstrip().startswith('#')]

    assert all('replace-with-' not in line.casefold() for line in configured)
    assert 'LLM_API_KEY=' in configured
    assert 'LLM_MODEL_ID=' in configured
