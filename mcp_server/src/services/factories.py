"""Factory classes for creating LLM, Embedder, and Database clients."""

import re
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient, OpenAIEmbedder
from graphiti_core.llm_client import LLMClient, OpenAIClient
from graphiti_core.llm_client.config import LLMConfig as GraphitiLLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from pydantic import SecretStr

from config.schema import (
    DatabaseConfig,
    EmbedderConfig,
    EmbedderProvidersConfig,
    LLMConfig,
    LLMProvidersConfig,
    validate_secret_text,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI


# Try to import FalkorDriver if available
try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: F401

    HAS_FALKOR = True
except ImportError:
    HAS_FALKOR = False

# Try to import additional providers if available
try:
    from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient

    HAS_AZURE_EMBEDDER = True
except ImportError:
    HAS_AZURE_EMBEDDER = False

try:
    from graphiti_core.embedder.gemini import GeminiEmbedder

    HAS_GEMINI_EMBEDDER = True
except ImportError:
    HAS_GEMINI_EMBEDDER = False

try:
    from graphiti_core.embedder.voyage import VoyageAIEmbedder

    HAS_VOYAGE_EMBEDDER = True
except ImportError:
    HAS_VOYAGE_EMBEDDER = False

try:
    from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient

    HAS_AZURE_LLM = True
except ImportError:
    HAS_AZURE_LLM = False

try:
    from graphiti_core.llm_client.anthropic_client import AnthropicClient

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

try:
    from graphiti_core.llm_client.gemini_client import GeminiClient

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


def _validate_api_key(provider_name: str, api_key: SecretStr | str | None, logger) -> str:
    """Validate API key presence and unwrap it for the provider client.

    Config fields are ``SecretStr`` so reprs and dumps stay masked; provider
    clients need the actual credential bytes, so the raw value is unwrapped here,
    at the provider boundary.

    Args:
        provider_name: Name of the provider (e.g., 'OpenAI', 'Anthropic')
        api_key: The API key to validate (SecretStr from config, or a raw string)
        logger: Logger instance for output

    Returns:
        The unwrapped API key as a plain string

    Raises:
        ValueError: If API key is None or empty
    """
    raw_key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
    if not raw_key:
        raise ValueError(
            f'{provider_name} API key is not configured. Please set the appropriate environment variable.'
        )

    logger.info(f'Creating {provider_name} client')

    return raw_key


def _azure_v1_client(api_url: str, api_key: str | None) -> tuple['AsyncOpenAI', str]:
    from openai import AsyncOpenAI

    base_url = api_url
    if not base_url.endswith('/'):
        base_url += '/'
    if not base_url.endswith('openai/v1/'):
        base_url += 'openai/v1/'

    return AsyncOpenAI(base_url=base_url, api_key=api_key), base_url


def is_non_openai_provider(base_url: str | None) -> bool:
    """
    Detect if the base_url points to a non-OpenAI provider.

    Returns True if base_url is set and doesn't point to OpenAI's official API.
    This includes Ollama, LM Studio, vLLM, and other OpenAI-compatible providers.

    The parsed hostname is compared exactly (case-insensitively) against the official
    hosts, so lookalikes such as ``api.openai.com.evil.example`` are not mistaken for
    OpenAI. Azure OpenAI resources live under ``<resource>.openai.azure.com``. A value
    without a parseable hostname is treated as non-OpenAI so it gets the generic client.
    """
    if not base_url:
        return False

    try:
        hostname = urlparse(base_url).hostname
    except ValueError:
        # Malformed URL (e.g. an invalid IPv6 literal): use the generic client.
        return True

    host = (hostname or '').lower()
    is_official = host in ('api.openai.com', 'openai.azure.com') or host.endswith(
        '.openai.azure.com'
    )
    return not is_official


def reasoning_effort_for_model(model: str) -> str | None:
    """Select the reasoning effort for an OpenAI-compatible model.

    GPT-5.1 and later versions use 'none'. Earlier GPT-5 versions and o3 models use 'minimal'.
    """
    if model.startswith('o3'):
        return 'minimal'
    version = re.match(r'gpt-(\d+)(?:\.(\d+))?', model)
    if version is None or int(version.group(1)) < 5:
        return None
    major = int(version.group(1))
    minor = version.group(2)
    if major > 5 or (major == 5 and minor is not None and int(minor) >= 1):
        return 'none'
    return 'minimal'


class LLMClientFactory:
    """Factory for creating LLM clients based on configuration."""

    @staticmethod
    def create(config: LLMConfig) -> LLMClient:
        """Create an LLM client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = _validate_api_key('OpenAI', config.providers.openai.api_key, logger)

                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                # Use the same model for both main and small model slots
                small_model = config.model

                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    small_model=small_model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                    base_url=config.providers.openai.api_url,
                )

                # Detect if we're using a non-OpenAI provider (Ollama, LM Studio, etc)
                use_generic_client = is_non_openai_provider(config.providers.openai.api_url)

                if use_generic_client:
                    # Use OpenAIGenericClient for Ollama and other OpenAI-compatible providers
                    # This uses the standard Chat Completions API instead of Responses API
                    return OpenAIGenericClient(
                        config=llm_config,
                        max_tokens=config.max_tokens,
                        structured_output_mode=config.structured_output_mode,
                    )
                else:
                    # Use OpenAIClient for official OpenAI API (supports Responses API).
                    # Reasoning models get a reasoning effort; others must not.
                    effort = reasoning_effort_for_model(config.model)
                    if effort is not None:
                        return OpenAIClient(config=llm_config, reasoning=effort, verbosity='low')
                    return OpenAIClient(config=llm_config)

            case 'azure_openai':
                if not HAS_AZURE_LLM:
                    raise ValueError(
                        'Azure OpenAI LLM client not available in current graphiti-core version'
                    )
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai

                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')

                # Currently using API key authentication
                api_key = _validate_api_key('Azure OpenAI', azure_config.api_key, logger)

                azure_client, base_url = _azure_v1_client(azure_config.api_url, api_key)

                # Then create the LLMConfig
                from graphiti_core.llm_client.config import LLMConfig as CoreLLMConfig

                llm_config = CoreLLMConfig(
                    api_key=api_key,
                    base_url=base_url,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )

                # Apply the same model-tied reasoning effort as the OpenAI branch
                # (e.g. a gpt-5.5 Azure deployment runs with reasoning off).
                effort = reasoning_effort_for_model(config.model)
                return AzureOpenAILLMClient(
                    azure_client=azure_client,
                    config=llm_config,
                    max_tokens=config.max_tokens,
                    reasoning=effort,
                    verbosity='low' if effort is not None else None,
                )

            case 'anthropic':
                if not HAS_ANTHROPIC:
                    raise ValueError(
                        'Anthropic client not available in current graphiti-core version'
                    )
                if not config.providers.anthropic:
                    raise ValueError('Anthropic provider configuration not found')

                api_key = _validate_api_key('Anthropic', config.providers.anthropic.api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return AnthropicClient(config=llm_config)

            case 'gemini':
                if not HAS_GEMINI:
                    raise ValueError('Gemini client not available in current graphiti-core version')
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')

                api_key = _validate_api_key('Gemini', config.providers.gemini.api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return GeminiClient(config=llm_config)

            case 'groq':
                if not config.providers.groq:
                    raise ValueError('Groq provider configuration not found')

                api_key = _validate_api_key('Groq', config.providers.groq.api_key, logger)

                llm_config = GraphitiLLMConfig(
                    api_key=api_key,
                    base_url=config.providers.groq.api_url,
                    model=config.model,
                    # None is intentional for reasoning models; core LLMConfig stores it
                    # verbatim and downstream clients omit temperature when it is None.
                    temperature=config.temperature,  # type: ignore[arg-type]
                    max_tokens=config.max_tokens,
                )
                return OpenAIGenericClient(
                    config=llm_config,
                    max_tokens=config.max_tokens,
                    structured_output_mode='json_object',
                )

            case _:
                raise ValueError(f'Unsupported LLM provider: {provider}')


class EmbedderFactory:
    """Factory for creating Embedder clients based on configuration."""

    @staticmethod
    def create(config: EmbedderConfig) -> EmbedderClient:
        """Create an Embedder client based on the configured provider."""
        import logging

        logger = logging.getLogger(__name__)

        provider = config.provider.lower()

        match provider:
            case 'openai':
                if not config.providers.openai:
                    raise ValueError('OpenAI provider configuration not found')

                api_key = _validate_api_key(
                    'OpenAI Embedder', config.providers.openai.api_key, logger
                )

                from graphiti_core.embedder.openai import OpenAIEmbedderConfig

                embedder_config = OpenAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model,
                    base_url=config.providers.openai.api_url,  # Support custom endpoints like Ollama
                    embedding_dim=config.dimensions,  # Support custom embedding dimensions
                )
                return OpenAIEmbedder(config=embedder_config)

            case 'azure_openai':
                if not HAS_AZURE_EMBEDDER:
                    raise ValueError(
                        'Azure OpenAI embedder not available in current graphiti-core version'
                    )
                if not config.providers.azure_openai:
                    raise ValueError('Azure OpenAI provider configuration not found')
                azure_config = config.providers.azure_openai

                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')

                # Currently using API key authentication
                api_key = _validate_api_key('Azure OpenAI Embedder', azure_config.api_key, logger)

                azure_client, _ = _azure_v1_client(azure_config.api_url, api_key)

                return AzureOpenAIEmbedderClient(
                    azure_client=azure_client,
                    model=config.model or 'text-embedding-3-small',
                )

            case 'gemini':
                if not HAS_GEMINI_EMBEDDER:
                    raise ValueError(
                        'Gemini embedder not available in current graphiti-core version'
                    )
                if not config.providers.gemini:
                    raise ValueError('Gemini provider configuration not found')

                api_key = _validate_api_key(
                    'Gemini Embedder', config.providers.gemini.api_key, logger
                )

                from graphiti_core.embedder.gemini import GeminiEmbedderConfig

                gemini_config = GeminiEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'gemini-embedding-001',
                    embedding_dim=config.dimensions or 768,
                )
                return GeminiEmbedder(config=gemini_config)

            case 'voyage':
                if not HAS_VOYAGE_EMBEDDER:
                    raise ValueError(
                        'Voyage embedder not available in current graphiti-core version'
                    )
                if not config.providers.voyage:
                    raise ValueError('Voyage provider configuration not found')

                api_key = _validate_api_key(
                    'Voyage Embedder', config.providers.voyage.api_key, logger
                )

                from graphiti_core.embedder.voyage import VoyageAIEmbedderConfig

                voyage_config = VoyageAIEmbedderConfig(
                    api_key=api_key,
                    embedding_model=config.model or 'voyage-3',
                    embedding_dim=config.dimensions or 1024,
                )
                return VoyageAIEmbedder(config=voyage_config)

            case _:
                raise ValueError(f'Unsupported Embedder provider: {provider}')


class CrossEncoderFactory:
    """Factory for creating cross-encoder (reranker) clients based on configuration.

    Graphiti defaults the cross_encoder to OpenAIRerankerClient, which needs an OpenAI API key.
    To keep the server usable on non-OpenAI setups, pick a reranker from the LLM provider, then
    the embedder provider, and fall back to the local BGE reranker only when no provider has a
    native reranker.

    A provider with a native reranker that is missing its required configuration raises
    instead of silently falling back to the local model, and an unknown provider name raises
    instead of being mistaken for "no native reranker". Both provider settings are validated
    against their own role before any reranker is created, so a valid LLM reranker cannot hide
    a mistyped embedder provider.
    """

    @staticmethod
    def create(llm_config: LLMConfig, embedder_config: EmbedderConfig) -> CrossEncoderClient:
        """Create a cross-encoder client based on the configured providers."""
        import logging

        logger = logging.getLogger(__name__)

        # Validate both provider names against their own role before creating any client.
        # A name that is valid for one role is not necessarily valid for the other, and a
        # valid LLM reranker must not hide a mistyped embedder provider.
        CrossEncoderFactory._validate_provider('LLM', llm_config)
        CrossEncoderFactory._validate_provider('embedder', embedder_config)

        # Try the LLM provider first, then the embedder, before falling back to a local model.
        for source, config in (('LLM', llm_config), ('embedder', embedder_config)):
            reranker = CrossEncoderFactory._reranker_for_provider(source, config, logger)
            if reranker is not None:
                return reranker

        # No provider reranker available (e.g. Anthropic LLM + Voyage embedder), so use the
        # local BGE cross-encoder, which needs no API key.
        logger.warning(
            'No provider reranker available, using local BGERerankerClient '
            '(downloads BAAI/bge-reranker-v2-m3, ~2.3 GB, on first run)'
        )
        try:
            from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
        except ImportError as e:
            raise ValueError(
                'No provider reranker is available for this configuration, and the local '
                'BGE fallback requires the optional sentence-transformers dependency. '
                "Install the MCP server's 'providers' extra (uv sync --extra providers), "
                "install graphiti-core's 'sentence-transformers' extra "
                "(pip install 'graphiti-core[sentence-transformers]'), or configure the "
                'LLM or embedder provider as OpenAI or Gemini with a valid API key.'
            ) from e

        return BGERerankerClient()

    @staticmethod
    def _providers_for(config: LLMConfig | EmbedderConfig) -> frozenset[str]:
        """Provider names declared by this role's configuration schema."""
        if isinstance(config, LLMConfig):
            return frozenset(LLMProvidersConfig.model_fields)
        return frozenset(EmbedderProvidersConfig.model_fields)

    @staticmethod
    def _validate_provider(source: str, config: LLMConfig | EmbedderConfig) -> None:
        """Raise when the provider name is not valid for this role's configuration."""
        provider = config.provider.lower()
        supported = CrossEncoderFactory._providers_for(config)
        if provider not in supported:
            supported_names = ', '.join(sorted(supported))
            raise ValueError(
                f"Unsupported cross-encoder provider: '{provider}' is not a valid {source} "
                f'provider. Supported {source} providers: {supported_names}. Providers '
                'without a native reranker fall back to the local BGE reranker.'
            )

    @staticmethod
    def _reranker_for_provider(
        source: str, config: LLMConfig | EmbedderConfig, logger
    ) -> CrossEncoderClient | None:
        """Return a reranker for this provider.

        Returns None when the provider is known but has no native reranker, so the caller can
        try the next provider or the local BGE fallback. Raises when a native reranker's
        required configuration is missing.
        """
        provider = config.provider.lower()

        match provider:
            case 'openai':
                openai_config = config.providers.openai
                if not openai_config:
                    raise ValueError('OpenAI provider configuration not found')
                api_key = _validate_api_key('OpenAI', openai_config.api_key, logger)

                from graphiti_core.cross_encoder.openai_reranker_client import (
                    OpenAIRerankerClient,
                )

                logger.info(f'Using OpenAIRerankerClient from {source} provider')
                return OpenAIRerankerClient(
                    config=GraphitiLLMConfig(
                        api_key=api_key,
                        base_url=openai_config.api_url,
                    )
                )

            case 'azure_openai':
                azure_config = config.providers.azure_openai
                if not azure_config:
                    raise ValueError('Azure OpenAI provider configuration not found')
                if not azure_config.api_url:
                    raise ValueError('Azure OpenAI API URL is required')
                api_key = _validate_api_key('Azure OpenAI', azure_config.api_key, logger)

                from openai import AsyncOpenAI

                base_url = azure_config.api_url
                if not base_url.endswith('/'):
                    base_url += '/'
                if not base_url.endswith('openai/v1/'):
                    base_url += 'openai/v1/'
                from graphiti_core.cross_encoder.openai_reranker_client import (
                    OpenAIRerankerClient,
                )

                logger.info(f'Using OpenAIRerankerClient (Azure) from {source} provider')
                return OpenAIRerankerClient(client=AsyncOpenAI(base_url=base_url, api_key=api_key))

            case 'gemini':
                gemini_config = config.providers.gemini
                if not gemini_config:
                    raise ValueError('Gemini provider configuration not found')
                api_key = _validate_api_key('Gemini', gemini_config.api_key, logger)

                from graphiti_core.cross_encoder.gemini_reranker_client import (
                    GeminiRerankerClient,
                )

                logger.info(f'Using GeminiRerankerClient from {source} provider')
                return GeminiRerankerClient(config=GraphitiLLMConfig(api_key=api_key))

            case _:
                # Known providers without a native reranker in graphiti-core (anthropic,
                # groq, voyage, ...): let the caller try the next provider or local BGE.
                return None


class DatabaseDriverFactory:
    """Factory for creating Database drivers based on configuration.

    Note: This returns configuration dictionaries that can be passed to Graphiti(),
    not driver instances directly, as the drivers require complex initialization.
    """

    @staticmethod
    def create_config(config: DatabaseConfig) -> dict:
        """Create database configuration dictionary based on the configured provider."""
        provider = config.provider.lower()

        match provider:
            case 'neo4j':
                # Use Neo4j config if provided, otherwise use defaults
                if config.providers.neo4j:
                    neo4j_config = config.providers.neo4j
                else:
                    # Create default Neo4j configuration
                    from config.schema import Neo4jProviderConfig

                    neo4j_config = Neo4jProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os

                uri = os.environ.get('NEO4J_URI', neo4j_config.uri)
                username = os.environ.get('NEO4J_USER', neo4j_config.username)
                password = os.environ.get('NEO4J_PASSWORD')
                if password is not None:
                    # Environment overrides bypass Pydantic, so validate them here.
                    password = validate_secret_text(password, field='NEO4J_PASSWORD')
                elif neo4j_config.password is not None:
                    # Unwrap at the driver boundary: drivers need real credentials.
                    password = neo4j_config.password.get_secret_value()
                else:
                    password = None
                database = os.environ.get('NEO4J_DATABASE', neo4j_config.database)

                return {
                    'uri': uri,
                    'user': username,
                    'password': password,
                    'database': database,
                }

            case 'falkordb':
                if not HAS_FALKOR:
                    raise ValueError(
                        'FalkorDB driver not available in current graphiti-core version'
                    )

                # Use FalkorDB config if provided, otherwise use defaults
                if config.providers.falkordb:
                    falkor_config = config.providers.falkordb
                else:
                    # Create default FalkorDB configuration
                    from config.schema import FalkorDBProviderConfig

                    falkor_config = FalkorDBProviderConfig()

                # Check for environment variable overrides (for CI/CD compatibility)
                import os

                uri = os.environ.get('FALKORDB_URI', falkor_config.uri)
                username = os.environ.get('FALKORDB_USERNAME')
                password = os.environ.get('FALKORDB_PASSWORD')
                if password is not None:
                    # Environment overrides bypass Pydantic, so validate them here.
                    password = validate_secret_text(password, field='FALKORDB_PASSWORD')
                elif falkor_config.password is not None:
                    # Unwrap at the driver boundary: drivers need real credentials.
                    password = falkor_config.password.get_secret_value()
                else:
                    password = None
                database = os.environ.get('FALKORDB_DATABASE', falkor_config.database)

                # Parse the URI to extract host and port
                parsed = urlparse(uri)
                host = parsed.hostname or 'localhost'
                port = parsed.port or 6379
                username = username or parsed.username or falkor_config.username

                return {
                    'host': host,
                    'port': port,
                    'username': username,
                    'password': password,
                    'database': database,
                }

            case _:
                raise ValueError(f'Unsupported Database provider: {provider}')
