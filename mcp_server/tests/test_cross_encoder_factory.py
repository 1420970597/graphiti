#!/usr/bin/env python3
"""Unit tests for CrossEncoderFactory reranker selection."""

import builtins
import logging
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

# Add the src directory to the path (mirrors the other factory tests)
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

import graphiti_mcp_server
from config.schema import (
    AnthropicProviderConfig,
    AzureOpenAIProviderConfig,
    DatabaseConfig,
    EmbedderConfig,
    EmbedderProvidersConfig,
    GeminiProviderConfig,
    GraphitiConfig,
    LLMConfig,
    LLMProvidersConfig,
    OpenAIProviderConfig,
    VoyageProviderConfig,
)
from services.factories import CrossEncoderFactory


class TestCrossEncoderFactory:
    """The reranker is inferred from the providers, so a non-OpenAI setup does not need OPENAI_API_KEY."""

    def test_openai_llm_uses_openai_reranker(self):
        llm = LLMConfig(
            provider='openai',
            providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='openai',
            providers=EmbedderProvidersConfig(openai=OpenAIProviderConfig(api_key='test-key')),
        )
        assert isinstance(CrossEncoderFactory.create(llm, embedder), OpenAIRerankerClient)

    def test_anthropic_llm_falls_back_to_gemini_embedder(self):
        # Anthropic has no native reranker, so the factory should pick up the Gemini embedder's
        # key instead of defaulting to OpenAIRerankerClient (which would need OPENAI_API_KEY).
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )
        assert isinstance(CrossEncoderFactory.create(llm, embedder), GeminiRerankerClient)

    def test_missing_local_reranker_dependency_is_actionable(self, monkeypatch, caplog):
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='voyage',
            providers=EmbedderProvidersConfig(voyage=VoyageProviderConfig(api_key='test-key')),
        )
        real_import = builtins.__import__

        def import_without_bge(name, *args, **kwargs):
            if name == 'graphiti_core.cross_encoder.bge_reranker_client':
                raise ImportError('sentence-transformers is not installed')
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', import_without_bge)
        caplog.set_level(logging.INFO)

        with pytest.raises(ValueError, match="MCP server's 'providers' extra"):
            CrossEncoderFactory.create(llm, embedder)

        assert '~2.3 GB' in caplog.text


@pytest.mark.asyncio
async def test_graphiti_service_does_not_swallow_reranker_configuration_error(monkeypatch):
    error = ValueError('reranker setup failed')

    def fail_reranker_setup(*_args):
        raise error

    fake_client = Mock()
    fake_client.build_indices_and_constraints = AsyncMock()
    monkeypatch.setattr(CrossEncoderFactory, 'create', fail_reranker_setup)
    monkeypatch.setattr(graphiti_mcp_server, 'Graphiti', Mock(return_value=fake_client))
    service = graphiti_mcp_server.GraphitiService(
        GraphitiConfig(database=DatabaseConfig(provider='neo4j'))
    )

    with pytest.raises(ValueError, match='reranker setup failed'):
        await service.initialize()


@pytest.mark.asyncio
async def test_graphiti_service_initializes_with_valid_reranker_configuration(
    monkeypatch, reranker_spies
):
    import graphiti_core.driver.neo4j_driver as neo4j_driver

    fake_client = Mock()
    fake_client.build_indices_and_constraints = AsyncMock()
    monkeypatch.setattr(graphiti_mcp_server, 'Graphiti', Mock(return_value=fake_client))
    monkeypatch.setattr(neo4j_driver, 'Neo4jDriver', Mock(return_value=Mock()))

    service = graphiti_mcp_server.GraphitiService(
        GraphitiConfig(
            llm=LLMConfig(
                provider='anthropic',
                providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
            ),
            embedder=EmbedderConfig(
                provider='gemini',
                providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
            ),
            database=DatabaseConfig(provider='neo4j'),
        )
    )

    await service.initialize()

    assert service.client is fake_client
    fake_client.build_indices_and_constraints.assert_awaited_once()
    assert len(reranker_spies['gemini']) == 1


@pytest.fixture
def reranker_spies(monkeypatch):
    """Replace every reranker client with a recorder so nothing real is constructed."""
    import graphiti_core.cross_encoder.gemini_reranker_client as gemini_module
    import graphiti_core.cross_encoder.openai_reranker_client as openai_module

    calls = {'openai': [], 'gemini': [], 'bge': []}

    class FakeOpenAIRerankerClient:
        def __init__(self, *args, **kwargs):
            calls['openai'].append({'args': args, 'kwargs': kwargs})

    class FakeGeminiRerankerClient:
        def __init__(self, *args, **kwargs):
            calls['gemini'].append({'args': args, 'kwargs': kwargs})

    class FakeBGERerankerClient:
        def __init__(self, *args, **kwargs):
            calls['bge'].append({'args': args, 'kwargs': kwargs})

    monkeypatch.setattr(openai_module, 'OpenAIRerankerClient', FakeOpenAIRerankerClient)
    monkeypatch.setattr(gemini_module, 'GeminiRerankerClient', FakeGeminiRerankerClient)

    # sentence-transformers is optional, so inject a stub module for the local fallback.
    bge_module = types.ModuleType('graphiti_core.cross_encoder.bge_reranker_client')
    monkeypatch.setattr(bge_module, 'BGERerankerClient', FakeBGERerankerClient, raising=False)
    monkeypatch.setitem(sys.modules, 'graphiti_core.cross_encoder.bge_reranker_client', bge_module)

    return calls


class TestCrossEncoderFactoryFailFast:
    """Invalid provider configuration must fail before any client or local model is built."""

    def test_unknown_provider_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(provider='opneai')
        embedder = EmbedderConfig(provider='voygae')

        with pytest.raises(ValueError, match='opneai'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_unknown_llm_provider_does_not_fall_through_to_embedder(self, reranker_spies):
        llm = LLMConfig(provider='opneai')
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )

        with pytest.raises(ValueError, match='opneai'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies['gemini'] == []
        assert reranker_spies['bge'] == []

    def test_unknown_embedder_provider_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(provider='voygae')

        with pytest.raises(ValueError, match='voygae'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies['bge'] == []

    def test_llm_only_provider_as_embedder_raises_instead_of_bge(self, reranker_spies):
        # groq is a valid LLM provider, but it is not a valid embedder provider.
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(provider='groq')

        with pytest.raises(ValueError, match="'groq'.*embedder"):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_embedder_only_provider_as_llm_raises_before_embedder_reranker(self, reranker_spies):
        # voyage is a valid embedder provider, but it is not a valid LLM provider.
        llm = LLMConfig(provider='voyage')
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )

        with pytest.raises(ValueError, match="'voyage'.*LLM"):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_valid_llm_reranker_does_not_hide_unknown_embedder(self, reranker_spies):
        llm = LLMConfig(
            provider='openai',
            providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(provider='voygae')

        with pytest.raises(ValueError, match="'voygae'.*embedder"):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_missing_openai_key_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(
            provider='openai',
            providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key=None)),
        )
        embedder = EmbedderConfig(
            provider='voyage',
            providers=EmbedderProvidersConfig(voyage=VoyageProviderConfig(api_key='test-key')),
        )

        with pytest.raises(ValueError, match='OpenAI API key'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_missing_llm_key_does_not_fall_through_to_embedder(self, reranker_spies):
        llm = LLMConfig(
            provider='openai',
            providers=LLMProvidersConfig(openai=OpenAIProviderConfig(api_key='')),
        )
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )

        with pytest.raises(ValueError, match='OpenAI API key'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies['gemini'] == []
        assert reranker_spies['bge'] == []

    def test_missing_provider_config_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(provider='openai')  # providers.openai is not configured
        embedder = EmbedderConfig(
            provider='voyage',
            providers=EmbedderProvidersConfig(voyage=VoyageProviderConfig(api_key='test-key')),
        )

        with pytest.raises(ValueError, match='OpenAI provider configuration'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_missing_gemini_key_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key=None)),
        )

        with pytest.raises(ValueError, match='Gemini API key'):
            CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_missing_azure_key_raises_instead_of_bge(self, reranker_spies):
        llm = LLMConfig(
            provider='azure_openai',
            providers=LLMProvidersConfig(
                azure_openai=AzureOpenAIProviderConfig(
                    api_url='https://example.openai.azure.com', api_key=None
                )
            ),
        )

        with pytest.raises(ValueError, match='Azure OpenAI API key'):
            CrossEncoderFactory.create(llm, EmbedderConfig())

        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_azure_missing_url_raises_without_echoing_key(self, reranker_spies):
        secret = 'sk-azure-secret-value'
        llm = LLMConfig(
            provider='azure_openai',
            providers=LLMProvidersConfig(azure_openai=AzureOpenAIProviderConfig(api_key=secret)),
        )

        with pytest.raises(ValueError, match='Azure OpenAI API URL') as excinfo:
            CrossEncoderFactory.create(llm, EmbedderConfig())

        assert secret not in str(excinfo.value)
        assert reranker_spies == {'openai': [], 'gemini': [], 'bge': []}

    def test_valid_openai_uses_placeholder_key_with_local_endpoint(self, reranker_spies):
        # OpenAI-compatible local servers (Ollama, LM Studio, vLLM) accept a placeholder key.
        llm = LLMConfig(
            provider='OpenAI',
            providers=LLMProvidersConfig(
                openai=OpenAIProviderConfig(api_key='ollama', api_url='http://localhost:11434/v1')
            ),
        )

        CrossEncoderFactory.create(llm, EmbedderConfig())

        assert reranker_spies['bge'] == []
        assert len(reranker_spies['openai']) == 1
        config = reranker_spies['openai'][0]['kwargs']['config']
        assert config.api_key == 'ollama'
        assert config.base_url == 'http://localhost:11434/v1'

    def test_valid_gemini_from_llm_provider(self, reranker_spies):
        llm = LLMConfig(
            provider='gemini',
            providers=LLMProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )

        CrossEncoderFactory.create(llm, EmbedderConfig())

        assert reranker_spies['bge'] == []
        assert len(reranker_spies['gemini']) == 1
        assert reranker_spies['gemini'][0]['kwargs']['config'].api_key == 'test-key'

    def test_valid_azure_uses_validated_key(self, reranker_spies, monkeypatch):
        import openai

        created_clients = []

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs):
                created_clients.append(kwargs)

        monkeypatch.setattr(openai, 'AsyncOpenAI', FakeAsyncOpenAI)
        llm = LLMConfig(
            provider='azure_openai',
            providers=LLMProvidersConfig(
                azure_openai=AzureOpenAIProviderConfig(
                    api_url='https://example.openai.azure.com', api_key='test-key'
                )
            ),
        )

        CrossEncoderFactory.create(llm, EmbedderConfig())

        assert reranker_spies['bge'] == []
        assert len(reranker_spies['openai']) == 1
        assert created_clients == [
            {'base_url': 'https://example.openai.azure.com/openai/v1/', 'api_key': 'test-key'}
        ]

    def test_llm_without_native_reranker_falls_through_to_embedder(self, reranker_spies):
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='gemini',
            providers=EmbedderProvidersConfig(gemini=GeminiProviderConfig(api_key='test-key')),
        )

        CrossEncoderFactory.create(llm, embedder)

        assert reranker_spies['gemini'] != []
        assert reranker_spies['bge'] == []

    def test_no_native_provider_still_uses_local_bge(self, reranker_spies):
        llm = LLMConfig(
            provider='anthropic',
            providers=LLMProvidersConfig(anthropic=AnthropicProviderConfig(api_key='test-key')),
        )
        embedder = EmbedderConfig(
            provider='voyage',
            providers=EmbedderProvidersConfig(voyage=VoyageProviderConfig(api_key='test-key')),
        )

        CrossEncoderFactory.create(llm, embedder)

        assert len(reranker_spies['bge']) == 1
        assert reranker_spies['openai'] == []
        assert reranker_spies['gemini'] == []
