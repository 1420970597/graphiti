"""Offline contract regressions for MCP tool-call results and test call sites.

These tests never start a server over stdio, connect to a database, or call a
model. They pin:

- the two legitimate failure envelopes of an MCP tool call: ``CallToolResult``
  with ``isError`` set, and a normal result carrying Graphiti's in-band
  ``{"error": ...}`` payload;
- the argument names the MCP tools accept, so the stress/comprehensive/async
  suites cannot regress to invalid calls;
- the success accounting of the stress and comprehensive test helpers.
"""

from __future__ import annotations

import asyncio
import inspect
from contextlib import asynccontextmanager, suppress
from typing import Any, cast

import pytest
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import CallToolResult, TextContent

import graphiti_mcp_server as server
import tests.test_stress_load as stress_load
from tests.test_comprehensive_integration import GraphitiTestClient
from tests.test_fixtures import tool_result_error, tool_result_payload, tool_result_text
from tests.test_stress_load import LoadTestConfig, LoadTester

pytestmark = pytest.mark.unit


def make_result(
    text: str | None = None,
    *,
    is_error: bool = False,
    structured: Any = None,
) -> CallToolResult:
    """Build a synthetic CallToolResult without any transport."""
    content: list[Any] = [] if text is None else [TextContent(type='text', text=text)]
    return CallToolResult(
        content=content,
        is_error=is_error,
        structured_content=structured,
    )


@asynccontextmanager
async def connected_session():
    """Run the real MCP server over an in-memory transport (no sockets, no DB)."""
    lowlevel = server.mcp._lowlevel_server
    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        ClientSession(*client_streams) as session,
    ):
        task = asyncio.create_task(
            lowlevel.run(
                server_streams[0],
                server_streams[1],
                lowlevel.create_initialization_options(),
            )
        )
        try:
            await session.initialize()
            yield session
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


class TestTransportEnvelope:
    """MCP reports tool failures in two different but legitimate envelopes."""

    async def test_invalid_arguments_are_reported_as_is_error(self):
        async with connected_session() as session:
            result = await session.call_tool('delete_episode', {'episode_uuid': 'episode'})

        assert result.is_error is True
        # isError is the wire name; is_error is the Python attribute in MCP SDK 2.x.
        assert result.model_dump(by_alias=True)['isError'] is True
        assert tool_result_error(result) is not None
        message = tool_result_text(result)
        assert 'uuid' in message
        assert 'group_id' in message

    async def test_returned_error_response_is_unsuccessful_without_is_error(self, monkeypatch):
        monkeypatch.setattr(server, 'graphiti_service', None)
        async with connected_session() as session:
            result = await session.call_tool('get_episodes', {'group_ids': 'group-a'})

        # The tool ran and returned ErrorResponse: the protocol call succeeded,
        # so isError stays unset even though the operation failed.
        assert result.is_error is False
        assert tool_result_payload(result).get('error')
        assert tool_result_error(result)

    async def test_status_error_is_unsuccessful_without_is_error(self, monkeypatch):
        monkeypatch.setattr(server, 'graphiti_service', None)
        async with connected_session() as session:
            result = await session.call_tool('get_status', {})

        assert result.is_error is False
        assert tool_result_payload(result)['status'] == 'error'
        assert tool_result_error(result) == 'Graphiti service not initialized'


class TestCallToolResultEnvelope:
    """The pure helper that all metrics use must honour both envelopes."""

    def test_is_error_flag_marks_the_call_unsuccessful(self):
        result = make_result('{"message": "queued"}', is_error=True)
        assert tool_result_error(result)

    def test_error_payload_marks_the_call_unsuccessful(self):
        result = make_result('{"error": "group_id is required"}')
        assert tool_result_error(result) == 'group_id is required'

    def test_structured_error_payload_is_detected_without_text(self):
        result = make_result(structured={'result': {'error': 'boom'}})
        assert tool_result_error(result) == 'boom'

    def test_success_payloads_are_not_errors(self):
        assert tool_result_error(make_result('{"message": "queued"}')) is None
        assert tool_result_error(make_result('plain text')) is None


class TestToolArgumentContracts:
    """The tests may only call tools with arguments the tools declare."""

    @pytest.mark.parametrize(
        ('tool', 'required', 'rejected'),
        [
            (server.delete_episode, {'uuid', 'group_id'}, 'episode_uuid'),
            (server.get_episodes, {'group_ids'}, 'group_id'),
            (server.add_memory, {'name', 'episode_body', 'group_id'}, 'reference_id'),
        ],
    )
    def test_signature_exposes_only_real_argument_names(self, tool, required, rejected):
        parameters = set(inspect.signature(tool).parameters)
        assert required <= parameters
        assert rejected not in parameters

    def test_old_argument_names_raise_type_error(self):
        with pytest.raises(TypeError, match='episode_uuid'):
            server.delete_episode(episode_uuid='episode')
        with pytest.raises(TypeError, match='group_id'):
            server.get_episodes(group_id='group-a')
        with pytest.raises(TypeError, match='reference_id'):
            server.add_memory(
                name='episode',
                episode_body='body',
                group_id='group-a',
                reference_id='seq_0',
            )


class FakeSession:
    """Minimal stand-in for an MCP ClientSession."""

    def __init__(self, result: CallToolResult):
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, arguments))
        return self.result


def make_client(result: CallToolResult) -> GraphitiTestClient:
    """Create a comprehensive-test client backed by a fake in-memory session."""
    client = GraphitiTestClient()
    client.session = cast(ClientSession, FakeSession(result))
    return client


class TestStressSuccessAccounting:
    """Stress metrics must count error envelopes as failures and use valid args."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize('operation', ['add_memory', 'search_nodes', 'get_episodes'])
    async def test_workload_calls_each_operation_with_valid_arguments(self, operation, monkeypatch):
        session = FakeSession(make_result('{"message": "ok"}'))
        monkeypatch.setattr(stress_load.random, 'choice', lambda values: operation)
        tester = LoadTester(
            LoadTestConfig(
                num_clients=1,
                operations_per_client=1,
                ramp_up_time=0,
                test_duration=60,
                think_time=0,
            )
        )

        stats = await tester.run_client_workload(0, session, 'group-a')

        assert stats == {'success': 1, 'failure': 0}
        name, arguments = session.calls[0]
        assert name == operation
        if operation == 'get_episodes':
            assert arguments == {'group_ids': 'group-a', 'max_episodes': 10}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'result',
        [
            make_result('{"message": "queued"}', is_error=True),
            make_result('{"error": "group_id is required"}'),
        ],
        ids=['is-error', 'error-payload'],
    )
    async def test_workload_counts_error_envelopes_as_failures(self, result, monkeypatch):
        monkeypatch.setattr(stress_load.random, 'choice', lambda values: 'get_episodes')
        tester = LoadTester(
            LoadTestConfig(
                num_clients=1,
                operations_per_client=1,
                ramp_up_time=0,
                test_duration=60,
                think_time=0,
            )
        )

        stats = await tester.run_client_workload(0, FakeSession(result), 'group-a')

        assert stats == {'success': 0, 'failure': 1}
        assert tester.metrics[0][2] is False


class TestComprehensiveSuccessAccounting:
    """Comprehensive metrics must separate expected errors from successes."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('result', 'expected_success'),
        [
            (make_result('{"message": "queued"}'), True),
            (make_result('{"message": "queued"}', is_error=True), False),
            (make_result('{"error": "group_id is required"}'), False),
        ],
        ids=['success', 'is-error', 'error-payload'],
    )
    async def test_call_tool_with_metrics_follows_the_envelope(self, result, expected_success):
        client = make_client(result)

        _, metric = await client.call_tool_with_metrics('add_memory', {})

        assert metric.success is expected_success
        if expected_success:
            assert 'error' not in metric.details
        else:
            assert 'error' in metric.details

    @pytest.mark.asyncio
    async def test_expected_error_calls_stay_out_of_success_metrics(self):
        client = make_client(make_result('{"error": "missing fields"}'))

        metric = await client.call_tool_expecting_error('add_memory', {'name': 'Incomplete'})

        assert not metric.success
        assert client.metrics == []
        assert client.expected_error_metrics == [metric]

    async def test_expected_tool_error_rejects_transport_failure(self, monkeypatch):
        async def disconnected(*args, **kwargs):
            raise ConnectionError('synthetic disconnected session')

        client = make_client(make_result('{"message": "queued"}'))
        monkeypatch.setattr(client.session, 'call_tool', disconnected)

        with pytest.raises(AssertionError, match='tool returned no error response'):
            await client.call_tool_expecting_error('add_memory', {'name': 'Incomplete'})
