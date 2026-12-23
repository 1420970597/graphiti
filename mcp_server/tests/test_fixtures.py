"""
Shared test fixtures and utilities for Graphiti MCP integration tests.
"""

import contextlib
import json
import os
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from faker import Faker
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

fake = Faker()

# Entry point and configuration root shared by every MCP stdio test client.
# Pinning the subprocess cwd here keeps `pytest` from mcp_server and the
# bundled runner from mcp_server/tests on the same main.py and config.yaml.
MCP_SERVER_ROOT = Path(__file__).resolve().parent.parent


def mcp_server_stdio_params(env: dict[str, Any] | None = None) -> StdioServerParameters:
    """Build stdio parameters that launch mcp_server/main.py from its own root."""
    return StdioServerParameters(
        command='uv',
        args=['run', 'main.py', '--transport', 'stdio'],
        env=env,
        cwd=str(MCP_SERVER_ROOT),
    )


def tool_result_text(result: Any) -> str:
    """Return the concatenated text blocks of an MCP CallToolResult."""
    content = getattr(result, 'content', None) or []
    return '\n'.join(
        block.text for block in content if isinstance(getattr(block, 'text', None), str)
    )


def tool_result_payload(result: Any) -> Any:
    """Decode a CallToolResult payload from its text content or structured content."""
    text = tool_result_text(result)
    if text:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return text
    structured = getattr(result, 'structured_content', None)
    # MCPServer wraps a tool's return value in {"result": ...} for structured output.
    if isinstance(structured, dict) and set(structured) == {'result'}:
        return structured['result']
    return structured


def tool_result_error(result: Any) -> str | None:
    """Return the error message when an MCP tool call was unsuccessful.

    Tests count both tool execution failures and operation errors:

    - ``CallToolResult.is_error`` (wire name ``isError``), set by the server when
      the call itself failed, e.g. argument validation or a tool exception;
    - a normal result with an ``ErrorResponse`` (``{"error": ...}``) or a
      ``StatusResponse`` with ``status: error``.
    """
    if result is None:
        return 'tool returned no result'

    payload = tool_result_payload(result)
    if isinstance(payload, dict):
        payload_error = payload.get('error')
        if payload.get('status') == 'error' and not payload_error:
            payload_error = payload.get('message') or 'tool returned status=error'
    else:
        payload_error = getattr(payload, 'error', None)

    is_error = getattr(result, 'is_error', False) or getattr(result, 'isError', False)
    if is_error:
        message = payload_error or tool_result_text(result)
        return str(message).strip() or 'tool returned isError=True'
    if payload_error:
        return str(payload_error)
    return None


class TestDataGenerator:
    """Generate realistic test data for various scenarios."""

    @staticmethod
    def generate_company_profile() -> dict[str, Any]:
        """Generate a realistic company profile."""
        return {
            'company': {
                'name': fake.company(),
                'founded': random.randint(1990, 2023),
                'industry': random.choice(['Tech', 'Finance', 'Healthcare', 'Retail']),
                'employees': random.randint(10, 10000),
                'revenue': f'${random.randint(1, 1000)}M',
                'headquarters': fake.city(),
            },
            'products': [
                {
                    'id': fake.uuid4()[:8],
                    'name': fake.catch_phrase(),
                    'category': random.choice(['Software', 'Hardware', 'Service']),
                    'price': random.randint(10, 10000),
                }
                for _ in range(random.randint(1, 5))
            ],
            'leadership': {
                'ceo': fake.name(),
                'cto': fake.name(),
                'cfo': fake.name(),
            },
        }

    @staticmethod
    def generate_conversation(turns: int = 3) -> str:
        """Generate a realistic conversation."""
        topics = [
            'product features',
            'pricing',
            'technical support',
            'integration',
            'documentation',
            'performance',
        ]

        conversation = []
        for _ in range(turns):
            topic = random.choice(topics)
            user_msg = f'user: {fake.sentence()} about {topic}?'
            assistant_msg = f'assistant: {fake.paragraph(nb_sentences=2)}'
            conversation.extend([user_msg, assistant_msg])

        return '\n'.join(conversation)

    @staticmethod
    def generate_technical_document() -> str:
        """Generate technical documentation content."""
        sections = [
            f'# {fake.catch_phrase()}\n\n{fake.paragraph()}',
            f'## Architecture\n{fake.paragraph()}',
            f'## Implementation\n{fake.paragraph()}',
            f'## Performance\n- Latency: {random.randint(1, 100)}ms\n- Throughput: {random.randint(100, 10000)} req/s',
            f'## Dependencies\n- {fake.word()}\n- {fake.word()}\n- {fake.word()}',
        ]
        return '\n\n'.join(sections)

    @staticmethod
    def generate_news_article() -> str:
        """Generate a news article."""
        company = fake.company()
        return f"""
        {company} Announces {fake.catch_phrase()}

        {fake.city()}, {fake.date()} - {company} today announced {fake.paragraph()}.

        "This is a significant milestone," said {fake.name()}, CEO of {company}.
        "{fake.sentence()}"

        The announcement comes after {fake.paragraph()}.

        Industry analysts predict {fake.paragraph()}.
        """

    @staticmethod
    def generate_user_profile() -> dict[str, Any]:
        """Generate a user profile."""
        return {
            'user_id': fake.uuid4(),
            'name': fake.name(),
            'email': fake.email(),
            'joined': fake.date_time_this_year().isoformat(),
            'preferences': {
                'theme': random.choice(['light', 'dark', 'auto']),
                'notifications': random.choice([True, False]),
                'language': random.choice(['en', 'es', 'fr', 'de']),
            },
            'activity': {
                'last_login': fake.date_time_this_month().isoformat(),
                'total_sessions': random.randint(1, 1000),
                'average_duration': f'{random.randint(1, 60)} minutes',
            },
        }


@asynccontextmanager
async def graphiti_test_client(
    group_id: str | None = None,
    database: str = 'falkordb',
    use_mock_llm: bool = False,
    config_overrides: dict[str, Any] | None = None,
):
    """
    Context manager for creating test clients with various configurations.

    Args:
        group_id: Test group identifier
        database: Database backend (neo4j, falkordb)
        use_mock_llm: Whether to use mock LLM for faster tests
        config_overrides: Additional config overrides
    """
    test_group_id = group_id or f'test_{int(time.time())}_{random.randint(1000, 9999)}'

    env = {
        'DATABASE_PROVIDER': database,
        'OPENAI_API_KEY': os.environ.get('OPENAI_API_KEY', 'test_key' if use_mock_llm else None),
    }

    # Database-specific configuration
    if database == 'neo4j':
        env.update(
            {
                'NEO4J_URI': os.environ.get('NEO4J_URI', 'bolt://localhost:7687'),
                'NEO4J_USER': os.environ.get('NEO4J_USER', 'neo4j'),
                'NEO4J_PASSWORD': os.environ.get('NEO4J_PASSWORD', 'graphiti'),
            }
        )
    elif database == 'falkordb':
        env['FALKORDB_URI'] = os.environ.get('FALKORDB_URI', 'redis://localhost:6379')

    # Apply config overrides
    if config_overrides:
        env.update(config_overrides)

    # Add mock LLM flag if needed
    if use_mock_llm:
        env['USE_MOCK_LLM'] = 'true'

    server_params = mcp_server_stdio_params(env=env)

    async with stdio_client(server_params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        try:
            yield session, test_group_id
        finally:
            with contextlib.suppress(Exception):
                await session.call_tool('clear_graph', {'group_ids': test_group_id})


class PerformanceBenchmark:
    """Track and analyze performance benchmarks."""

    def __init__(self):
        self.measurements: dict[str, list[float]] = {}

    def record(self, operation: str, duration: float):
        """Record a performance measurement."""
        if operation not in self.measurements:
            self.measurements[operation] = []
        self.measurements[operation].append(duration)

    def get_stats(self, operation: str) -> dict[str, float]:
        """Get statistics for an operation."""
        if operation not in self.measurements or not self.measurements[operation]:
            return {}

        durations = self.measurements[operation]
        return {
            'count': len(durations),
            'mean': sum(durations) / len(durations),
            'min': min(durations),
            'max': max(durations),
            'median': sorted(durations)[len(durations) // 2],
        }

    def report(self) -> str:
        """Generate a performance report."""
        lines = ['Performance Benchmark Report', '=' * 40]

        for operation in sorted(self.measurements.keys()):
            stats = self.get_stats(operation)
            lines.append(f'\n{operation}:')
            lines.append(f'  Samples: {stats["count"]}')
            lines.append(f'  Mean: {stats["mean"]:.3f}s')
            lines.append(f'  Median: {stats["median"]:.3f}s')
            lines.append(f'  Min: {stats["min"]:.3f}s')
            lines.append(f'  Max: {stats["max"]:.3f}s')

        return '\n'.join(lines)
