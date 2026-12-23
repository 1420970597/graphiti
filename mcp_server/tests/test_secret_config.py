"""Secrets stay masked in reprs/dumps and obviously fake credentials fail at config load.

Regression tests for issue #97: the MCP ``api_key``/``password`` fields were plain
``str`` (so ``repr`` and ``model_dump`` exposed raw values) and validation only
checked non-empty, so whitespace-only and sample-placeholder values slipped through
to provider calls instead of failing at startup.
"""

import json
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

# Add the src directory to the path (mirrors the other factory tests)
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from config.schema import (
    DatabaseConfig,
    DatabaseProvidersConfig,
    FalkorDBProviderConfig,
    GraphitiConfig,
    LLMConfig,
    LLMProvidersConfig,
    Neo4jProviderConfig,
    OpenAIProviderConfig,
)
from services.factories import DatabaseDriverFactory, LLMClientFactory

RAW_LLM_KEY = 'sk-live-fixture-key-123456'
RAW_DB_PASSWORD = 'fixture-db-password-abc789'
LOCAL_ENDPOINT = 'http://localhost:11434/v1'


def _load_config_from_yaml(tmp_path: Path, monkeypatch, body: str) -> GraphitiConfig:
    """Load GraphitiConfig the way startup does: from a CONFIG_PATH YAML file."""
    path = tmp_path / 'config.yaml'
    path.write_text(body, encoding='utf-8')
    monkeypatch.setenv('CONFIG_PATH', str(path))
    return GraphitiConfig()


def _config_with_secrets() -> GraphitiConfig:
    return GraphitiConfig(
        llm=LLMConfig(
            providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key=RAW_LLM_KEY))
        ),
        database=DatabaseConfig(
            provider='neo4j',
            providers=DatabaseProvidersConfig(neo4j=Neo4jProviderConfig(password=RAW_DB_PASSWORD)),
        ),
    )


class TestSecretsAreMasked:
    """repr/model_dump/logging surfaces must never expose raw credential bytes."""

    def test_secrets_are_masked_in_repr_and_dumps(self):
        config = _config_with_secrets()

        assert RAW_LLM_KEY not in repr(config)
        assert RAW_DB_PASSWORD not in repr(config)
        assert RAW_LLM_KEY not in str(config)
        assert RAW_LLM_KEY not in str(config.model_dump())
        assert RAW_LLM_KEY not in json.dumps(config.model_dump(mode='json'))
        assert RAW_LLM_KEY not in config.model_dump_json()
        assert RAW_DB_PASSWORD not in config.model_dump_json()

        # The raw value is still available explicitly, at the unwrap boundary.
        assert config.llm.providers.openai.api_key.get_secret_value() == RAW_LLM_KEY
        assert config.database.providers.neo4j.password.get_secret_value() == RAW_DB_PASSWORD

    def test_secret_field_assignment_stays_masked(self):
        config = GraphitiConfig()
        config.llm.providers = LLMProvidersConfig(openai=OpenAIProviderConfig())

        config.llm.providers.openai.api_key = RAW_LLM_KEY

        assert isinstance(config.llm.providers.openai.api_key, SecretStr)
        assert RAW_LLM_KEY not in repr(config)


class TestConfigLoadRejectsBadSecrets:
    """Blank and unmistakable placeholder secrets fail at startup, not at the provider."""

    @pytest.mark.parametrize('bad_secret', ['   ', ' ', '\t'])
    def test_whitespace_secrets_rejected_at_config_load(self, bad_secret, tmp_path, monkeypatch):
        body = f'llm:\n  providers:\n    openai:\n      api_key: {json.dumps(bad_secret)}\n'

        with pytest.raises(ValidationError, match='blank'):
            _load_config_from_yaml(tmp_path, monkeypatch, body)

    @pytest.mark.parametrize(
        'placeholder',
        [
            'your_openai_api_key_here',  # the value from the issue report
            'your_api_key',
            'changeme',
            '<api-key>',
            'sk-XXXXXXXX',
        ],
    )
    def test_placeholder_secrets_rejected_at_config_load(self, placeholder, tmp_path, monkeypatch):
        body = f'llm:\n  providers:\n    openai:\n      api_key: {json.dumps(placeholder)}\n'

        with pytest.raises(ValidationError, match='placeholder'):
            _load_config_from_yaml(tmp_path, monkeypatch, body)

    def test_placeholder_database_password_rejected_at_config_load(self, tmp_path, monkeypatch):
        body = 'database:\n  providers:\n    neo4j:\n      password: "changeme"\n'

        with pytest.raises(ValidationError, match='placeholder'):
            _load_config_from_yaml(tmp_path, monkeypatch, body)

    def test_env_expanded_whitespace_secret_rejected_at_config_load(self, tmp_path, monkeypatch):
        # The default config expands ${OPENAI_API_KEY}; a blank env value must not load.
        body = 'llm:\n  providers:\n    openai:\n      api_key: ${OPENAI_API_KEY}\n'
        monkeypatch.setenv('OPENAI_API_KEY', '   ')

        with pytest.raises(ValidationError, match='blank'):
            _load_config_from_yaml(tmp_path, monkeypatch, body)

    @pytest.mark.parametrize('env_password', ['   ', 'changeme'])
    def test_database_factory_rejects_bad_env_password(self, env_password, monkeypatch):
        monkeypatch.setenv('FALKORDB_PASSWORD', env_password)
        config = DatabaseConfig(
            provider='falkordb',
            providers=DatabaseProvidersConfig(falkordb=FalkorDBProviderConfig()),
        )

        with pytest.raises(ValueError, match='FALKORDB_PASSWORD'):
            DatabaseDriverFactory.create_config(config)


class TestSecretStrInputsAreValidated:
    """SecretStr-wrapped values get the same policy as raw strings (#97)."""

    @pytest.mark.parametrize('bad_secret', ['   ', ' ', '\t'])
    def test_wrapped_whitespace_secret_rejected_at_construction(self, bad_secret):
        with pytest.raises(ValidationError, match='blank'):
            OpenAIProviderConfig(api_key=SecretStr(bad_secret))

    @pytest.mark.parametrize(
        'placeholder',
        ['changeme', 'your_api_key', '<api-key>', 'sk-XXXXXXXX'],
    )
    def test_wrapped_placeholder_secret_rejected_at_construction(self, placeholder):
        with pytest.raises(ValidationError, match='placeholder'):
            OpenAIProviderConfig(api_key=SecretStr(placeholder))

    @pytest.mark.parametrize(
        ('bad_secret', 'message'),
        [('   ', 'blank'), ('changeme', 'placeholder')],
    )
    def test_wrapped_bad_secret_rejected_at_assignment(self, bad_secret, message):
        provider = OpenAIProviderConfig()

        with pytest.raises(ValidationError, match=message):
            provider.api_key = SecretStr(bad_secret)

        assert provider.api_key is None

    def test_valid_wrapped_secret_accepted_and_masked(self):
        provider = OpenAIProviderConfig(api_key=SecretStr(RAW_LLM_KEY))

        assert isinstance(provider.api_key, SecretStr)
        assert provider.api_key.get_secret_value() == RAW_LLM_KEY
        assert RAW_LLM_KEY not in repr(provider)
        assert RAW_LLM_KEY not in provider.model_dump_json()

        provider.api_key = SecretStr(RAW_DB_PASSWORD)

        assert provider.api_key.get_secret_value() == RAW_DB_PASSWORD
        assert RAW_DB_PASSWORD not in repr(provider)


class TestValidSecretsStillWork:
    """The denylist stays narrow: real-looking keys and local-endpoint keys load."""

    @pytest.mark.parametrize(
        'real_key',
        [
            RAW_LLM_KEY,
            # Words like 'here' inside a credential must not trip the denylist.
            'sk-herenow-not-a-placeholder-42',
            'dummy_value_for_testing',
        ],
    )
    def test_real_looking_keys_load(self, real_key):
        config = GraphitiConfig(
            llm=LLMConfig(
                providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key=real_key))
            )
        )

        assert config.llm.providers.openai.api_key.get_secret_value() == real_key

    def test_local_endpoint_placeholder_key_still_allowed(self):
        # OpenAI-compatible local servers (Ollama, LM Studio, vLLM) accept a
        # placeholder key; the reranker factory tests rely on this.
        provider = OpenAIProviderConfig(api_key='ollama', api_url=LOCAL_ENDPOINT)

        assert provider.api_key.get_secret_value() == 'ollama'

        client = LLMClientFactory.create(
            LLMConfig(
                provider='openai',
                providers=LLMProvidersConfig(openai=provider),
            )
        )

        assert client.config.api_key == 'ollama'
        assert client.config.base_url == LOCAL_ENDPOINT

    def test_factory_receives_raw_credential_bytes(self):
        client = LLMClientFactory.create(
            LLMConfig(
                provider='openai',
                providers=LLMProvidersConfig(
                    openai=OpenAIProviderConfig(api_key=RAW_LLM_KEY, api_url=LOCAL_ENDPOINT)
                ),
            )
        )

        assert client.config.api_key == RAW_LLM_KEY

    def test_optional_secret_fields_stay_optional(self):
        assert OpenAIProviderConfig().api_key is None
        assert Neo4jProviderConfig().password is None
        assert FalkorDBProviderConfig().password is None

    def test_database_password_unwrapped_to_str_at_driver_boundary(self, monkeypatch):
        monkeypatch.delenv('FALKORDB_PASSWORD', raising=False)
        config = DatabaseConfig(
            provider='falkordb',
            providers=DatabaseProvidersConfig(
                falkordb=FalkorDBProviderConfig(password=RAW_DB_PASSWORD)
            ),
        )

        db_config = DatabaseDriverFactory.create_config(config)

        assert type(db_config['password']) is str
        assert db_config['password'] == RAW_DB_PASSWORD
