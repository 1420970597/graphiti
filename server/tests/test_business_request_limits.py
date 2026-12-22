from __future__ import annotations

import json
from typing import Annotated, Any
from uuid import uuid4

import pytest
from business_core.datasets import DatasetStatus, Rubric
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter, ValidationError
from starlette.types import Message, Scope

from graph_service.business.generation import (
    BoundedGenerationRequest,
    ExportRequest,
    GenerationRequest,
    SampleReview,
    ScoreCandidatesRequest,
    ScoringCandidateInput,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    ScenarioTemplateInput,
    TemplateStatus,
    utc_now,
)
from graph_service.business.request_body_limit import (
    INVALID_CONTENT_LENGTH_DETAIL,
    REQUEST_BODY_TOO_LARGE_DETAIL,
    BusinessJSONBodyLimitMiddleware,
)
from graph_service.business.request_limits import (
    MAX_BUSINESS_JSON_BODY_BYTES,
    MAX_SCENARIO_FORCE_COUNT,
    MAX_SCENARIO_JSON_BYTES,
    MAX_SCENARIO_JSON_DEPTH,
    MAX_SCENARIO_JSON_NODES,
    MAX_SCENARIO_TEXT_ENTRIES,
    MAX_SCENARIO_TEXT_LENGTH,
    validate_json_value,
)
from graph_service.business_app import BusinessAPIResponseHeadersMiddleware

BODY_LIMIT = 15
VALID_BODY = b'{"value":"aaa"}'
assert len(VALID_BODY) == BODY_LIMIT


def _nested(depth: int) -> Any:
    value: Any = 'leaf'
    for _ in range(depth):
        value = {'nested': value}
    return value


def _json_size(value: Any) -> int:
    return len(
        json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode(
            'utf-8'
        )
    )


def _assert_json_rejected(
    value: Any,
    *,
    message: str,
    max_bytes: int = MAX_SCENARIO_JSON_BYTES,
    max_depth: int = MAX_SCENARIO_JSON_DEPTH,
    max_nodes: int = MAX_SCENARIO_JSON_NODES,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_json_value(
            value,
            field_name='payload',
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )


# ---------------------------------------------------------------------------
# Aggregate JSON bounds
# ---------------------------------------------------------------------------


def test_json_bounds_accept_legitimate_nested_value() -> None:
    value = {
        'time': '2026-01-01T00:00:00Z',
        'force_ids': ['blue', 'red'],
        'units': [{'id': 'u1', 'strength': 2, 'tags': ['air', None, True]}],
        'parameters': {'depth': {'two': {'three': 3}}},
    }
    validate_json_value(
        value,
        field_name='payload',
        max_bytes=MAX_SCENARIO_JSON_BYTES,
        max_depth=MAX_SCENARIO_JSON_DEPTH,
        max_nodes=MAX_SCENARIO_JSON_NODES,
    )


def test_json_bounds_enforce_byte_boundary_at_and_above() -> None:
    value = {'text': 'abc' * 10}
    size = _json_size(value)

    validate_json_value(
        value,
        field_name='payload',
        max_bytes=size,
        max_depth=MAX_SCENARIO_JSON_DEPTH,
        max_nodes=MAX_SCENARIO_JSON_NODES,
    )
    _assert_json_rejected(value, message='must serialize to at most', max_bytes=size - 1)


def test_json_bounds_measure_unicode_as_utf8_bytes() -> None:
    value = {'text': '中文'}
    size = _json_size(value)
    assert size == len('{"text":"中文"}'.encode())

    _assert_json_rejected(value, message='must serialize to at most', max_bytes=size - 1)


def test_json_bounds_enforce_depth_boundary_at_and_above() -> None:
    validate_json_value(
        _nested(MAX_SCENARIO_JSON_DEPTH),
        field_name='payload',
        max_bytes=MAX_SCENARIO_JSON_BYTES,
        max_depth=MAX_SCENARIO_JSON_DEPTH,
        max_nodes=MAX_SCENARIO_JSON_NODES,
    )
    _assert_json_rejected(_nested(MAX_SCENARIO_JSON_DEPTH + 1), message='must be nested at most')


def test_json_bounds_enforce_node_budget() -> None:
    value = {f'key-{index}': index for index in range(MAX_SCENARIO_JSON_NODES)}

    _assert_json_rejected(value, message='must contain at most', max_bytes=10 * 1024 * 1024)


def test_json_bounds_reject_non_json_values() -> None:
    _assert_json_rejected({'bad': object()}, message='must contain only JSON values')
    _assert_json_rejected({'bad': float('nan')}, message='must contain only finite JSON numbers')
    _assert_json_rejected({'bad': '\ud800'}, message='must contain only valid Unicode text')


# ---------------------------------------------------------------------------
# Scenario request DTOs
# ---------------------------------------------------------------------------


def test_scenario_template_request_bounds_text_entries() -> None:
    ScenarioTemplateCreate(
        name='scenario',
        objectives=['x' * MAX_SCENARIO_TEXT_LENGTH],
    )
    with pytest.raises(ValidationError, match=r'objectives\[0\] must be at most'):
        ScenarioTemplateCreate(name='scenario', objectives=['x' * (MAX_SCENARIO_TEXT_LENGTH + 1)])
    with pytest.raises(ValidationError, match='objectives must contain at most'):
        ScenarioTemplateCreate(name='scenario', objectives=['x'] * (MAX_SCENARIO_TEXT_ENTRIES + 1))
    with pytest.raises(ValidationError, match='constraints must serialize to at most'):
        ScenarioTemplateCreate(
            name='scenario',
            constraints=['中' * MAX_SCENARIO_TEXT_LENGTH] * 40,
        )
    with pytest.raises(ValidationError, match=r'objectives\[0\] must contain only valid Unicode'):
        ScenarioTemplateCreate(name='scenario', objectives=['\ud800'])


def test_scenario_template_request_bounds_aggregate_json() -> None:
    ScenarioTemplateCreate(
        name='scenario',
        initial_situation={'text': '中' * 80_000},
    )
    with pytest.raises(ValidationError, match='initial_situation must serialize to at most'):
        ScenarioTemplateCreate(
            name='scenario',
            initial_situation={'text': '中' * 100_000},
        )
    with pytest.raises(ValidationError, match='parameters must be nested at most'):
        ScenarioTemplateCreate(name='scenario', parameters=_nested(MAX_SCENARIO_JSON_DEPTH + 1))


def test_scenario_template_request_bounds_forces() -> None:
    ScenarioTemplateCreate(
        name='scenario',
        forces=[{'id': f'force-{index}'} for index in range(MAX_SCENARIO_FORCE_COUNT)],
    )
    with pytest.raises(ValidationError, match='forces must contain at most'):
        ScenarioTemplateCreate(
            name='scenario',
            forces=[{'id': f'force-{index}'} for index in range(MAX_SCENARIO_FORCE_COUNT + 1)],
        )
    with pytest.raises(ValidationError, match=r'forces\[0\] must serialize to at most'):
        ScenarioTemplateCreate(
            name='scenario',
            forces=[{'text': '中' * 100_000}],
        )


def test_scenario_instance_request_bounds_json_maps() -> None:
    valid = ScenarioInstanceCreate(
        template_id=uuid4(),
        template_version=1,
        graph_scope='scope',
        input_parameters={'a': [1, {'b': None}]},
        overrides={'initial_situation': {'area': 'north'}},
    )
    assert valid.input_parameters == {'a': [1, {'b': None}]}

    with pytest.raises(ValidationError, match='input_parameters must serialize to at most'):
        ScenarioInstanceCreate(
            template_id=uuid4(),
            template_version=1,
            graph_scope='scope',
            input_parameters={'text': '中' * 100_000},
        )
    with pytest.raises(ValidationError, match='overrides must be nested at most'):
        ScenarioInstanceCreate(
            template_id=uuid4(),
            template_version=1,
            graph_scope='scope',
            overrides=_nested(MAX_SCENARIO_JSON_DEPTH + 1),
        )


def test_stored_scenario_models_keep_accepting_legacy_large_values() -> None:
    # ScenarioTemplateInput is the hydration model used when an instance is
    # created from an already persisted template.
    hydrated = ScenarioTemplateInput(
        name='legacy',
        objectives=['x' * (MAX_SCENARIO_TEXT_LENGTH + 1)],
        initial_situation={'text': '中' * 100_000},
    )
    assert hydrated.initial_situation == {'text': '中' * 100_000}

    now = utc_now()
    stored = ScenarioTemplate(
        template_id=uuid4(),
        version=1,
        status=TemplateStatus.PUBLISHED,
        created_at=now,
        updated_at=now,
        name='legacy',
        objectives=['x' * (MAX_SCENARIO_TEXT_LENGTH + 1)],
    )
    assert len(stored.objectives[0]) == MAX_SCENARIO_TEXT_LENGTH + 1

    snapshot = ScenarioSnapshot(
        scenario_id=uuid4(),
        template_id=stored.template_id,
        template_version=1,
        snapshot_version=1,
        graph_scope='scope',
        data={'text': '中' * 100_000},
        has_instantiation=True,
        created_at=now,
    )
    assert len(snapshot.data['text']) == 100_000


# ---------------------------------------------------------------------------
# Generation and scoring request DTOs
# ---------------------------------------------------------------------------


def _generation_request(**overrides: Any) -> GenerationRequest:
    values: dict[str, Any] = {
        'scenario_id': uuid4(),
        'scenario_snapshot_version': 1,
        'answer_template': 'Answer: {answer}',
        'answer_template_version': 'v1',
        'think_template': 'Think: {think}',
        'think_template_version': 'v1',
    }
    values.update(overrides)
    return GenerationRequest(**values)


def test_generation_request_keeps_stored_payload_compatibility() -> None:
    stored = _generation_request(coverage_goals=['x' * 200_000])
    assert len(stored.coverage_goals[0]) == 200_000

    adapter = TypeAdapter(BoundedGenerationRequest)
    adapter.validate_python(_generation_request(coverage_goals=['x' * 2_000]).model_dump())
    with pytest.raises(ValidationError, match='coverage_goals'):
        adapter.validate_python(_generation_request(coverage_goals=['x' * 2_001]).model_dump())


@pytest.mark.asyncio
async def test_generation_route_applies_coverage_goal_bounds() -> None:
    bounded = FastAPI()

    @bounded.post('/generate')
    async def generate(request: BoundedGenerationRequest) -> dict[str, list[str]]:
        return {'goals': request.coverage_goals}

    payload = _generation_request(coverage_goals=['x' * 2_000]).model_dump(mode='json')
    async with AsyncClient(transport=ASGITransport(app=bounded), base_url='http://test') as client:
        accepted = await client.post('/generate', json=payload)
        rejected = await client.post('/generate', json={**payload, 'coverage_goals': ['x' * 2_001]})

    assert accepted.status_code == 200
    assert rejected.status_code == 422
    assert 'coverage_goals' in rejected.text


def test_sample_review_bounds_preference_text() -> None:
    SampleReview(
        status=DatasetStatus.NEEDS_REVIEW,
        chosen='x' * 50_000,
        rejected='y' * 50_000,
    )
    with pytest.raises(ValidationError, match='chosen'):
        SampleReview(status=DatasetStatus.NEEDS_REVIEW, chosen='x' * 50_001)


def _candidates() -> list[ScoringCandidateInput]:
    return [
        ScoringCandidateInput(completion_id='one', answer='first answer'),
        ScoringCandidateInput(completion_id='two', answer='second answer'),
    ]


def test_score_candidates_bounds_rubric() -> None:
    valid = ScoreCandidatesRequest(
        rubric=Rubric(version='v1', dimensions={'accuracy': 'stays on topic'}),
        candidates=_candidates(),
    )
    assert valid.rubric.version == 'v1'

    with pytest.raises(ValidationError, match='rubric must serialize to at most'):
        ScoreCandidatesRequest(
            rubric=Rubric(version='v1', dimensions={'accuracy': 'x' * 70_000}),
            candidates=_candidates(),
        )
    with pytest.raises(ValidationError, match='rubric.version must be at most'):
        ScoreCandidatesRequest(
            rubric=Rubric(version='v' * 101, dimensions={'accuracy': 'ok'}),
            candidates=_candidates(),
        )
    # Rubric itself is a stored model and keeps its previous lenient shape.
    stored = Rubric(version='v1', dimensions={'accuracy': 'x' * 100_000})
    assert len(stored.dimensions['accuracy']) == 100_000


def test_export_request_bounds_filter_entries() -> None:
    ExportRequest(format='alpaca', sample_ids=['x' * 500])
    with pytest.raises(ValidationError, match=r'sample_ids\[0\] must be at most'):
        ExportRequest(format='alpaca', sample_ids=['x' * 501])
    with pytest.raises(ValidationError, match='task_id must be at most'):
        ExportRequest(format='alpaca', task_id='x' * 201)


# ---------------------------------------------------------------------------
# Scoped request-body limit middleware
# ---------------------------------------------------------------------------


async def _require_header(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if authorization != 'Bearer test-token':
        raise HTTPException(
            status_code=401,
            detail='business login required',
            headers={'WWW-Authenticate': 'Bearer'},
        )


def _limited_app(max_body_bytes: int = BODY_LIMIT) -> FastAPI:
    limited = FastAPI()
    limited.add_middleware(BusinessJSONBodyLimitMiddleware, max_body_bytes=max_body_bytes)
    limited.add_middleware(BusinessAPIResponseHeadersMiddleware)

    @limited.post('/api/v1/echo')
    async def echo(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        return {
            'received': payload,
            'content_length': request.headers.get('content-length'),
        }

    @limited.post('/api/v1/text')
    async def text(request: Request) -> dict[str, int]:
        return {'size': len(await request.body())}

    @limited.post('/api/v1/upload')
    async def upload(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        return {'filename': file.filename, 'size': len(await file.read())}

    @limited.post('/api/v1/protected', dependencies=[Depends(_require_header)])
    async def protected() -> dict[str, bool]:
        return {'ok': True}

    @limited.post('/outside/echo')
    async def outside(payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    return limited


class _RawResponse:
    def __init__(self, messages: list[Message]) -> None:
        self.status = 0
        self.headers: dict[str, str] = {}
        self.body = b''
        for message in messages:
            if message['type'] == 'http.response.start':
                self.status = int(message['status'])
                self.headers = {
                    name.decode('latin-1').lower(): value.decode('latin-1')
                    for name, value in message.get('headers', [])
                }
            elif message['type'] == 'http.response.body':
                self.body += message.get('body', b'')

    @property
    def detail(self) -> Any:
        return json.loads(self.body)['detail']


async def _raw_request(
    app: Any,
    *,
    path: str = '/api/v1/echo',
    headers: list[tuple[bytes, bytes]] | None = None,
    messages: list[Message] | None = None,
) -> _RawResponse:
    queue = list(
        messages
        if messages is not None
        else [{'type': 'http.request', 'body': b'', 'more_body': False}]
    )

    async def receive() -> Message:
        if queue:
            return queue.pop(0)
        return {'type': 'http.disconnect'}

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': 'POST',
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode('ascii'),
        'query_string': b'',
        'root_path': '',
        'headers': headers or [],
        'client': ('127.0.0.1', 1234),
        'server': ('testserver', 80),
    }
    await app(scope, receive, send)
    return _RawResponse(sent)


def _body_messages(body: bytes, *, chunk_size: int | None = None) -> list[Message]:
    if chunk_size is None:
        return [{'type': 'http.request', 'body': body, 'more_body': False}]
    chunks = [body[index : index + chunk_size] for index in range(0, len(body), chunk_size)]
    return [
        {
            'type': 'http.request',
            'body': chunk,
            'more_body': index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ]


@pytest.mark.asyncio
async def test_body_limit_accepts_below_and_at_boundary() -> None:
    app = _limited_app()
    below = await _raw_request(
        app,
        headers=[(b'content-type', b'application/json')],
        messages=_body_messages(b'{"value":"aa"}'),
    )
    at = await _raw_request(
        app,
        headers=[(b'content-type', b'application/json')],
        messages=_body_messages(VALID_BODY),
    )

    assert below.status == 200
    assert at.status == 200
    assert json.loads(at.body)['received'] == {'value': 'aaa'}


@pytest.mark.asyncio
async def test_body_limit_rejects_above_boundary_with_fixed_error_and_headers() -> None:
    response = await _raw_request(
        _limited_app(),
        headers=[(b'content-type', b'application/json')],
        messages=_body_messages(b'{"value":"aaaa"}'),
    )

    assert response.status == 413
    assert response.detail == REQUEST_BODY_TOO_LARGE_DETAIL
    assert response.headers['content-type'] == 'application/json'
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'


@pytest.mark.asyncio
async def test_body_limit_counts_actual_bytes_without_content_length() -> None:
    headers = [(b'content-type', b'application/json')]
    at = await _raw_request(
        _limited_app(),
        headers=headers,
        messages=_body_messages(VALID_BODY, chunk_size=4),
    )
    above = await _raw_request(
        _limited_app(),
        headers=headers,
        messages=_body_messages(b'{"value":"aaaa"}', chunk_size=4),
    )

    assert at.status == 200
    assert above.status == 413
    assert above.detail == REQUEST_BODY_TOO_LARGE_DETAIL


@pytest.mark.asyncio
async def test_body_limit_counts_actual_bytes_when_content_length_lies() -> None:
    response = await _raw_request(
        _limited_app(),
        headers=[
            (b'content-type', b'application/json'),
            (b'content-length', b'5'),
        ],
        messages=_body_messages(b'{"value":"aaaa"}'),
    )

    assert response.status == 413
    assert response.detail == REQUEST_BODY_TOO_LARGE_DETAIL


@pytest.mark.asyncio
async def test_body_limit_rejects_declared_oversize_before_reading() -> None:
    async def receive() -> Message:
        raise AssertionError('oversized declared body must not be read')

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': 'POST',
        'scheme': 'http',
        'path': '/api/v1/echo',
        'raw_path': b'/api/v1/echo',
        'query_string': b'',
        'root_path': '',
        'headers': [
            (b'content-type', b'application/json'),
            (b'content-length', b'1000'),
        ],
        'client': ('127.0.0.1', 1234),
        'server': ('testserver', 80),
    }
    await _limited_app()(scope, receive, send)

    response = _RawResponse(sent)
    assert response.status == 413
    assert response.detail == REQUEST_BODY_TOO_LARGE_DETAIL


@pytest.mark.asyncio
async def test_body_limit_ignores_content_length_when_transfer_encoded() -> None:
    headers = [
        (b'content-type', b'application/json'),
        (b'transfer-encoding', b'chunked'),
        (b'content-length', b'1000'),
    ]
    at = await _raw_request(
        _limited_app(),
        headers=headers,
        messages=_body_messages(VALID_BODY, chunk_size=5),
    )
    above = await _raw_request(
        _limited_app(),
        headers=headers,
        messages=_body_messages(b'{"value":"aaaa"}', chunk_size=5),
    )

    assert at.status == 200
    assert above.status == 413


@pytest.mark.asyncio
async def test_body_limit_rejects_invalid_content_length() -> None:
    invalid = await _raw_request(
        _limited_app(),
        headers=[
            (b'content-type', b'application/json'),
            (b'content-length', b'abc'),
        ],
    )
    conflicting = await _raw_request(
        _limited_app(),
        headers=[
            (b'content-type', b'application/json'),
            (b'content-length', b'1'),
            (b'content-length', b'2'),
        ],
    )

    assert invalid.status == 400
    assert invalid.detail == INVALID_CONTENT_LENGTH_DETAIL
    assert invalid.headers['cache-control'] == 'no-store'
    assert invalid.headers['x-content-type-options'] == 'nosniff'
    assert conflicting.status == 400
    assert conflicting.detail == INVALID_CONTENT_LENGTH_DETAIL


@pytest.mark.asyncio
async def test_body_limit_applies_to_json_content_types_and_missing_type() -> None:
    body = b'{"value":"aaaa"}'
    for headers in (
        [(b'content-type', b'application/json; charset=utf-8')],
        [(b'content-type', b'application/vnd.api+json')],
        [(b'content-type', b'')],
        [],
    ):
        response = await _raw_request(
            _limited_app(), headers=headers, messages=_body_messages(body)
        )
        assert response.status == 413, headers


@pytest.mark.asyncio
async def test_body_limit_skips_non_json_and_non_business_paths() -> None:
    text = await _raw_request(
        _limited_app(),
        path='/api/v1/text',
        headers=[(b'content-type', b'text/plain')],
        messages=_body_messages(b'x' * 100),
    )
    outside = await _raw_request(
        _limited_app(),
        path='/outside/echo',
        headers=[(b'content-type', b'application/json')],
        messages=_body_messages(b'{"value":"' + b'x' * 100 + b'"}'),
    )

    assert text.status == 200
    assert json.loads(text.body) == {'size': 100}
    assert outside.status == 200


@pytest.mark.asyncio
async def test_body_limit_skips_multipart_uploads() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=_limited_app()), base_url='http://test'
    ) as client:
        response = await client.post(
            '/api/v1/upload',
            files={'file': ('note.txt', b'x' * 200, 'text/plain')},
        )

    assert response.status_code == 200
    assert response.json() == {'filename': 'note.txt', 'size': 200}


@pytest.mark.asyncio
async def test_body_limit_runs_before_auth_without_changing_normal_auth() -> None:
    app = _limited_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        unauthenticated = await client.post('/api/v1/protected', json={'v': 1})
        oversized = await client.post(
            '/api/v1/protected',
            content=b'{"value":"aaaa"}',
            headers={'content-type': 'application/json'},
        )
        authenticated = await client.post(
            '/api/v1/protected',
            json={'v': 1},
            headers={'Authorization': 'Bearer test-token'},
        )

    assert unauthenticated.status_code == 401
    assert unauthenticated.headers['www-authenticate'] == 'Bearer'
    assert oversized.status_code == 413
    assert authenticated.status_code == 200


def test_business_app_installs_scoped_body_limit_inside_header_middleware() -> None:
    from graph_service.business_app import app

    middleware = [entry.cls for entry in app.user_middleware]
    assert BusinessJSONBodyLimitMiddleware in middleware
    assert BusinessAPIResponseHeadersMiddleware in middleware
    header_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessAPIResponseHeadersMiddleware
    )
    body_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessJSONBodyLimitMiddleware
    )
    assert header_index < body_index
    assert MAX_BUSINESS_JSON_BODY_BYTES == 16 * 1024 * 1024
