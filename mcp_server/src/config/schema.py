"""Configuration schemas with pydantic-settings and YAML support."""

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config' / 'config.yaml'

# Sample-placeholder credentials rejected at config load. Deliberately narrow and
# anchored: only unmistakable copy-paste values are rejected, never substrings that
# can appear in real credentials (a key merely containing "here" must still load).
_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # your_openai_api_key_here, your-api-key, Your_Key — doc-style fill-ins
    re.compile(r'^your[_-]', re.IGNORECASE),
    # changeme, change-me, placeholder, sample-key, example-key (whole value only)
    re.compile(r'^(?:change[-_]?me|placeholder|sample[-_]?key|example[-_]?key)$', re.IGNORECASE),
    # <api-key>, <your-key-here> — angle-bracket fill-ins
    re.compile(r'^<[^<>]+>$'),
    # xxx, sk-XXXXXXXX — masked/example runs
    re.compile(r'^(?:sk[-_]?)?x{3,}$', re.IGNORECASE),
)


def validate_secret_text(value: str, *, field: str | None = None) -> str:
    """Reject blank and unmistakable placeholder credential values.

    Empty strings are allowed: an empty value means "not configured" and stays
    falsy for the factory-level presence checks.

    Args:
        value: The raw credential text to check.
        field: Optional name (e.g. ``NEO4J_PASSWORD``) included in the error for
            non-Pydantic callers such as environment overrides.

    Returns:
        The value unchanged when it passes.

    Raises:
        ValueError: If the value is whitespace-only or an obvious sample placeholder.
    """
    prefix = f'{field} ' if field else ''
    if value and not value.strip():
        raise ValueError(f'{prefix}must not be blank or whitespace-only')
    for pattern in _PLACEHOLDER_PATTERNS:
        if pattern.match(value):
            raise ValueError(
                f'{prefix}looks like a sample placeholder, not a real credential; '
                'set an actual secret or leave the field unset'
            )
    return value


def _reject_invalid_secret(value: Any) -> Any:
    """Pydantic before-validator: validate raw text, then let SecretStr wrap it."""
    if isinstance(value, SecretStr):
        validate_secret_text(value.get_secret_value())
    elif isinstance(value, str):
        validate_secret_text(value)
    return value


# Optional secret fields: None (unset) or a SecretStr that masks repr/model_dump.
SecretStrField = Annotated[SecretStr | None, BeforeValidator(_reject_invalid_secret)]


class SecretConfigModel(BaseModel):
    """Base for provider configs that hold secrets.

    ``validate_assignment`` keeps the invariant on direct assignment (tests and
    callers assign ``api_key`` in place), so a raw ``str`` can never stick to a
    field that is supposed to be masked.
    """

    model_config = ConfigDict(validate_assignment=True)


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Custom settings source for loading from YAML files."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: Path | None = None):
        super().__init__(settings_cls)
        self.config_path = config_path or Path('config.yaml')

    def _expand_env_vars(self, value: Any) -> Any:
        """Recursively expand environment variables in configuration values."""
        if isinstance(value, str):
            # Support ${VAR} and ${VAR:default} syntax
            def replacer(match):
                var_name = match.group(1)
                default_value = match.group(3) if match.group(3) is not None else ''
                return os.environ.get(var_name, default_value)

            pattern = r'\$\{([^:}]+)(:([^}]*))?\}'

            # Check if the entire value is a single env var expression
            full_match = re.fullmatch(pattern, value)
            if full_match:
                result = replacer(full_match)
                # Convert boolean-like strings to actual booleans
                if isinstance(result, str):
                    lower_result = result.lower().strip()
                    if lower_result in ('true', '1', 'yes', 'on'):
                        return True
                    elif lower_result in ('false', '0', 'no', 'off'):
                        return False
                    elif result == '':
                        # Empty string means env var not set - return None for optional fields.
                        # Whitespace-only values are NOT treated as unset: they reach the
                        # field validators, which reject blank secrets at startup.
                        return None
                return result
            else:
                # Otherwise, do string substitution (keep as strings for partial replacements)
                return re.sub(pattern, replacer, value)
        elif isinstance(value, dict):
            return {k: self._expand_env_vars(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._expand_env_vars(item) for item in value]
        return value

    def get_field_value(self, field_name: str, field_info: Any) -> Any:
        """Get field value from YAML config."""
        return None

    def __call__(self) -> dict[str, Any]:
        """Load and parse YAML configuration."""
        if not self.config_path.exists():
            return {}

        with open(self.config_path) as f:
            raw_config = yaml.safe_load(f) or {}

        # Expand environment variables
        return self._expand_env_vars(raw_config)


class ServerConfig(BaseModel):
    """Server configuration."""

    # The removed 'sse' value fails validation when the configuration loads, before CLI
    # overrides apply. This is intended: a configuration that sets 'sse' must be changed.
    transport: Literal['http', 'stdio'] = Field(
        default='http',
        description='Transport type: http (default, recommended) or stdio',
    )
    host: str = Field(default='127.0.0.1', description='Server host')
    port: int = Field(default=8000, description='Server port')


class OpenAIProviderConfig(SecretConfigModel):
    """OpenAI provider configuration."""

    api_key: SecretStrField = None
    api_url: str = 'https://api.openai.com/v1'


class AzureOpenAIProviderConfig(SecretConfigModel):
    """Azure OpenAI provider configuration."""

    api_key: SecretStrField = None
    api_url: str | None = None


class AnthropicProviderConfig(SecretConfigModel):
    """Anthropic provider configuration."""

    api_key: SecretStrField = None


class GeminiProviderConfig(SecretConfigModel):
    """Gemini provider configuration."""

    api_key: SecretStrField = None


class GroqProviderConfig(SecretConfigModel):
    """Groq provider configuration."""

    api_key: SecretStrField = None
    api_url: str = 'https://api.groq.com/openai/v1'


class VoyageProviderConfig(SecretConfigModel):
    """Voyage AI provider configuration."""

    api_key: SecretStrField = None


class LLMProvidersConfig(BaseModel):
    """LLM providers configuration."""

    openai: OpenAIProviderConfig | None = None
    azure_openai: AzureOpenAIProviderConfig | None = None
    anthropic: AnthropicProviderConfig | None = None
    gemini: GeminiProviderConfig | None = None
    groq: GroqProviderConfig | None = None


class LLMConfig(BaseModel):
    """LLM configuration."""

    provider: str = Field(default='openai', description='LLM provider')
    model: str = Field(default='gpt-6-luna', description='Model name')
    temperature: float | None = Field(
        default=None, description='Temperature (optional, defaults to None for reasoning models)'
    )
    max_tokens: int = Field(default=4096, description='Max tokens')
    structured_output_mode: Literal['json_schema', 'json_object'] = Field(
        default='json_schema',
        description=(
            'Structured output mode for OpenAIGenericClient: json_schema requests native '
            'schema enforcement; json_object injects the schema into the prompt for '
            'OpenAI-compatible providers that do not reliably honor json_schema.'
        ),
    )
    providers: LLMProvidersConfig = Field(default_factory=LLMProvidersConfig)


class EmbedderProvidersConfig(BaseModel):
    """Embedder providers configuration."""

    openai: OpenAIProviderConfig | None = None
    azure_openai: AzureOpenAIProviderConfig | None = None
    gemini: GeminiProviderConfig | None = None
    voyage: VoyageProviderConfig | None = None


class EmbedderConfig(BaseModel):
    """Embedder configuration."""

    provider: str = Field(default='openai', description='Embedder provider')
    model: str = Field(default='text-embedding-3-small', description='Model name')
    dimensions: int = Field(default=1536, description='Embedding dimensions')
    providers: EmbedderProvidersConfig = Field(default_factory=EmbedderProvidersConfig)


class Neo4jProviderConfig(SecretConfigModel):
    """Neo4j provider configuration."""

    uri: str = 'bolt://localhost:7687'
    username: str = 'neo4j'
    password: SecretStrField = None
    database: str = 'neo4j'


class FalkorDBProviderConfig(SecretConfigModel):
    """FalkorDB provider configuration."""

    uri: str = 'redis://localhost:6379'
    username: str | None = None
    password: SecretStrField = None
    database: str = 'default_db'


class DatabaseProvidersConfig(BaseModel):
    """Database providers configuration."""

    neo4j: Neo4jProviderConfig | None = None
    falkordb: FalkorDBProviderConfig | None = None


class DatabaseConfig(BaseModel):
    """Database configuration."""

    provider: str = Field(default='falkordb', description='Database provider')
    providers: DatabaseProvidersConfig = Field(default_factory=DatabaseProvidersConfig)


class EntityTypeConfig(BaseModel):
    """Entity type configuration.

    If ``name`` matches a model registered in ``models.entity_types.ENTITY_TYPES``,
    the rich Pydantic model (with its attributes and extraction instructions) is
    registered with graphiti-core. Otherwise a documentation-only model is built
    from ``name`` + ``description``.
    """

    name: str
    description: str


class EdgeTypeConfig(BaseModel):
    """Edge (fact) type configuration.

    Mirrors :class:`EntityTypeConfig`. If ``name`` matches a model registered in
    ``models.edge_types.EDGE_TYPES``, the rich Pydantic model is registered with
    graphiti-core. Otherwise a documentation-only model is built from
    ``name`` + ``description``.
    """

    name: str
    description: str


class EdgeTypeMapEntry(BaseModel):
    """Maps an ordered (source entity type, target entity type) pair to the edge
    type names permitted between them.

    Use ``'Entity'`` as a wildcard for either endpoint, matching graphiti-core's
    ``edge_type_map`` convention.
    """

    source: str = Field(default='Entity', description='Source entity type name')
    target: str = Field(default='Entity', description='Target entity type name')
    edge_types: list[str] = Field(
        default_factory=list, description='Edge type names allowed for this pair'
    )


class GraphitiAppConfig(BaseModel):
    """Graphiti-specific configuration."""

    entity_types: list[EntityTypeConfig] = Field(default_factory=list)
    edge_types: list[EdgeTypeConfig] = Field(default_factory=list)
    edge_type_map: list[EdgeTypeMapEntry] = Field(default_factory=list)


class GraphitiConfig(BaseSettings):
    """Graphiti configuration with YAML and environment support."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    graphiti: GraphitiAppConfig = Field(default_factory=GraphitiAppConfig)

    # Additional server options
    destroy_graph: bool = Field(default=False, description='Clear graph on startup')

    model_config = SettingsConfigDict(
        env_prefix='',
        env_nested_delimiter='__',
        case_sensitive=False,
        extra='ignore',
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Customize settings sources to include YAML."""
        config_path = Path(os.environ.get('CONFIG_PATH') or DEFAULT_CONFIG_PATH)
        yaml_settings = YamlSettingsSource(settings_cls, config_path)
        # Priority: CLI args (init) > env vars > yaml > defaults
        return (init_settings, env_settings, yaml_settings, dotenv_settings)

    def apply_cli_overrides(self, args) -> None:
        """Apply CLI argument overrides to configuration."""
        # Override server settings
        if getattr(args, 'transport', None):
            self.server.transport = args.transport
        if getattr(args, 'host', None):
            self.server.host = args.host
        if getattr(args, 'port', None) is not None:
            self.server.port = args.port

        # Override LLM settings
        if getattr(args, 'llm_provider', None):
            self.llm.provider = args.llm_provider
        if getattr(args, 'model', None):
            self.llm.model = args.model
        if getattr(args, 'temperature', None) is not None:
            self.llm.temperature = args.temperature

        # Override embedder settings
        if getattr(args, 'embedder_provider', None):
            self.embedder.provider = args.embedder_provider
        if getattr(args, 'embedder_model', None):
            self.embedder.model = args.embedder_model

        # Override database settings
        if getattr(args, 'database_provider', None):
            self.database.provider = args.database_provider

        if getattr(args, 'destroy_graph', None) is not None:
            self.destroy_graph = args.destroy_graph
