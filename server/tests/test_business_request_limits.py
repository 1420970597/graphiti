from __future__ import annotations

import asyncio
import json
from contextlib import ExitStack
from tempfile import SpooledTemporaryFile
from typing import Annotated, Any
from uuid import uuid4

import pytest
import pytest_asyncio
from business_core.datasets import DatasetStatus, Rubric
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter, ValidationError
from starlette import formparsers
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.types import Message, Scope

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.documents_router import MAX_DOCUMENT_BYTES, get_document_store
from graph_service.business.generation import (
    BoundedGenerationRequest,
    ExportRequest,
    GenerationRequest,
    SampleQuestionLockUpdate,
    SampleQuestionUpdate,
    SampleReview,
    ScoreCandidatesRequest,
    ScoringCandidateInput,
)
from graph_service.business.models import (
    BoundedScenarioInstanceCreate,
    BoundedScenarioTemplateCreate,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    ScenarioTemplateInput,
    TemplateStatus,
    utc_now,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_body_limit import (
    DOCUMENT_REGISTRATION_PATH,
    INVALID_CONTENT_LENGTH_DETAIL,
    REQUEST_BODY_TOO_LARGE_DETAIL,
    BusinessRequestBodyLimitMiddleware,
)
from graph_service.business.request_limits import (
    BUSINESS_REQUEST_LIMIT_ERROR_TYPE,
    MAX_BUSINESS_JSON_BODY_BYTES,
    MAX_BUSINESS_UPLOAD_BODY_BYTES,
    MAX_SCENARIO_FORCE_COUNT,
    MAX_SCENARIO_JSON_BYTES,
    MAX_SCENARIO_JSON_DEPTH,
    MAX_SCENARIO_JSON_NODES,
    MAX_SCENARIO_TEXT_ENTRIES,
    MAX_SCENARIO_TEXT_LENGTH,
    validate_json_value,
)
from graph_service.business.router import get_business_repository
from graph_service.business_app import (
    BusinessAPIResponseHeadersMiddleware,
)
from graph_service.business_app import (
    app as business_app,
)
from graph_service.zep_graphiti import get_graphiti

BODY_LIMIT = 15
UPLOAD_LIMIT = 256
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


def _bounded_template(**values: Any) -> ScenarioTemplateCreate:
    return TypeAdapter(BoundedScenarioTemplateCreate).validate_python(values)


def _bounded_instance(**values: Any) -> ScenarioInstanceCreate:
    return TypeAdapter(BoundedScenarioInstanceCreate).validate_python(values)


def test_scenario_template_request_bounds_text_entries() -> None:
    _bounded_template(
        name='scenario',
        objectives=['x' * MAX_SCENARIO_TEXT_LENGTH],
    )
    with pytest.raises(ValidationError, match=r'objectives\[0\] must be at most'):
        _bounded_template(name='scenario', objectives=['x' * (MAX_SCENARIO_TEXT_LENGTH + 1)])
    with pytest.raises(ValidationError, match='objectives must contain at most'):
        _bounded_template(name='scenario', objectives=['x'] * (MAX_SCENARIO_TEXT_ENTRIES + 1))
    with pytest.raises(ValidationError, match='constraints must serialize to at most'):
        _bounded_template(
            name='scenario',
            constraints=['中' * MAX_SCENARIO_TEXT_LENGTH] * 40,
        )
    with pytest.raises(ValidationError, match=r'objectives\[0\] must contain only valid Unicode'):
        _bounded_template(name='scenario', objectives=['\ud800'])


def test_scenario_template_request_bounds_aggregate_json() -> None:
    _bounded_template(
        name='scenario',
        initial_situation={'text': '中' * 80_000},
    )
    with pytest.raises(ValidationError, match='initial_situation must serialize to at most'):
        _bounded_template(
            name='scenario',
            initial_situation={'text': '中' * 100_000},
        )
    with pytest.raises(ValidationError, match='parameters must be nested at most'):
        _bounded_template(name='scenario', parameters=_nested(MAX_SCENARIO_JSON_DEPTH + 1))


def test_scenario_template_request_bounds_forces() -> None:
    _bounded_template(
        name='scenario',
        forces=[{'id': f'force-{index}'} for index in range(MAX_SCENARIO_FORCE_COUNT)],
    )
    with pytest.raises(ValidationError, match='forces must contain at most'):
        _bounded_template(
            name='scenario',
            forces=[{'id': f'force-{index}'} for index in range(MAX_SCENARIO_FORCE_COUNT + 1)],
        )
    with pytest.raises(ValidationError, match=r'forces\[0\] must serialize to at most'):
        _bounded_template(
            name='scenario',
            forces=[{'text': '中' * 100_000}],
        )


def test_scenario_instance_request_bounds_json_maps() -> None:
    valid = _bounded_instance(
        template_id=uuid4(),
        template_version=1,
        graph_scope='scope',
        input_parameters={'a': [1, {'b': None}]},
        overrides={'initial_situation': {'area': 'north'}},
    )
    assert valid.input_parameters == {'a': [1, {'b': None}]}

    with pytest.raises(ValidationError, match='input_parameters must serialize to at most'):
        _bounded_instance(
            template_id=uuid4(),
            template_version=1,
            graph_scope='scope',
            input_parameters={'text': '中' * 100_000},
        )
    with pytest.raises(ValidationError, match='overrides must be nested at most'):
        _bounded_instance(
            template_id=uuid4(),
            template_version=1,
            graph_scope='scope',
            overrides=_nested(MAX_SCENARIO_JSON_DEPTH + 1),
        )


def test_stored_scenario_models_keep_accepting_legacy_large_values() -> None:
    historical = _nested(MAX_SCENARIO_JSON_DEPTH + 1)
    assert ScenarioTemplateCreate(
        name='legacy', initial_situation=historical
    ).initial_situation == (historical)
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


def test_sample_question_update_bounds_and_trims_text() -> None:
    assert SampleQuestionUpdate(question='  有效问题？  ').question == '有效问题？'
    SampleQuestionUpdate(question='x' * 50_000)
    with pytest.raises(ValidationError, match='question must be at most'):
        SampleQuestionUpdate(question='x' * 50_001)
    with pytest.raises(ValidationError, match='question must not be empty'):
        SampleQuestionUpdate(question='   ')
    with pytest.raises(ValidationError, match='reason'):
        SampleQuestionUpdate(question='有效问题？', reason='x' * 2_001)
    SampleQuestionLockUpdate(locked=True, reason='已复核')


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


def _limited_app(
    max_body_bytes: int = BODY_LIMIT,
    max_upload_body_bytes: int = UPLOAD_LIMIT,
) -> FastAPI:
    limited = FastAPI()
    limited.add_middleware(
        BusinessRequestBodyLimitMiddleware,
        max_body_bytes=max_body_bytes,
        max_upload_body_bytes=max_upload_body_bytes,
    )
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

    @limited.post(DOCUMENT_REGISTRATION_PATH)
    async def register(request: Request) -> dict[str, int]:
        form = await request.form()
        upload = form['file']
        assert isinstance(upload, StarletteUploadFile)
        return {'size': len(await upload.read())}

    @limited.post('/api/v1/upload')
    async def upload(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        return {'filename': file.filename, 'size': len(await file.read())}

    @limited.post('/api/v1/protected', dependencies=[Depends(_require_header)])
    async def protected() -> dict[str, bool]:
        return {'ok': True}

    @limited.get('/api/v1/read')
    async def read() -> dict[str, bool]:
        return {'ok': True}

    @limited.post('/outside/echo')
    async def outside(payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    return limited


class _RawResponse:
    def __init__(self, messages: list[Message]) -> None:
        self.messages = messages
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

    @property
    def response_starts(self) -> int:
        return sum(1 for message in self.messages if message['type'] == 'http.response.start')


def _scope(
    *,
    path: str = '/api/v1/echo',
    method: str = 'POST',
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    return {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': method,
        'scheme': 'http',
        'path': path,
        'raw_path': path.encode('ascii'),
        'query_string': b'',
        'root_path': '',
        'headers': headers or [],
        'client': ('127.0.0.1', 1234),
        'server': ('testserver', 80),
    }


async def _raw_request(
    app: Any,
    *,
    path: str = '/api/v1/echo',
    method: str = 'POST',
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

    await app(_scope(path=path, method=method, headers=headers), receive, send)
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


MULTIPART_BOUNDARY = b'test-boundary'
MULTIPART_CONTENT_TYPE = b'multipart/form-data; boundary=' + MULTIPART_BOUNDARY


def _multipart_body(file_content: bytes) -> bytes:
    return (
        b'--' + MULTIPART_BOUNDARY + b'\r\n'
        b'Content-Disposition: form-data; name="file"; filename="note.txt"\r\n'
        b'Content-Type: text/plain\r\n\r\n'
        + file_content
        + b'\r\n--'
        + MULTIPART_BOUNDARY
        + b'--\r\n'
    )


def _multipart_body_of_size(size: int) -> bytes:
    overhead = len(_multipart_body(b''))
    assert size >= overhead
    return _multipart_body(b'x' * (size - overhead))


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
    assert response.response_starts == 1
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

    scope = _scope(
        path='/api/v1/echo',
        headers=[
            (b'content-type', b'application/json'),
            (b'content-length', b'1000'),
        ],
    )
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
    assert invalid.response_starts == 1
    assert invalid.headers['cache-control'] == 'no-store'
    assert invalid.headers['x-content-type-options'] == 'nosniff'
    assert conflicting.status == 400
    assert conflicting.detail == INVALID_CONTENT_LENGTH_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'content_type',
    [
        b'application/json; charset=utf-8',
        b'application/vnd.api+json',
        b'text/plain',
        b'application/octet-stream',
        b'application/x-www-form-urlencoded',
        b'multipart/form-data; boundary=test-boundary',
        b'',
        None,
    ],
)
async def test_body_limit_applies_to_every_declared_media_type(
    content_type: bytes | None,
) -> None:
    headers = [] if content_type is None else [(b'content-type', content_type)]
    response = await _raw_request(
        _limited_app(), headers=headers, messages=_body_messages(b'x' * 100)
    )

    assert response.status == 413, content_type
    assert response.detail == REQUEST_BODY_TOO_LARGE_DETAIL


@pytest.mark.asyncio
async def test_body_limit_skips_non_business_paths() -> None:
    outside = await _raw_request(
        _limited_app(),
        path='/outside/echo',
        headers=[(b'content-type', b'application/json')],
        messages=_body_messages(b'{"value":"' + b'x' * 100 + b'"}'),
    )

    assert outside.status == 200


@pytest.mark.asyncio
async def test_body_limit_does_not_read_bodies_handlers_never_receive() -> None:
    reads = 0

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        return {'type': 'http.request', 'body': b'x' * 1000, 'more_body': False}

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    await _limited_app()(_scope(path='/api/v1/read', method='GET'), receive, send)

    assert reads == 0
    assert _RawResponse(sent).status == 200


@pytest.mark.asyncio
async def test_body_limit_exempts_only_registration_multipart() -> None:
    body = _multipart_body_of_size(150)
    assert BODY_LIMIT < len(body) < UPLOAD_LIMIT
    headers = [(b'content-type', MULTIPART_CONTENT_TYPE)]

    registered = await _raw_request(
        _limited_app(),
        path=DOCUMENT_REGISTRATION_PATH,
        headers=headers,
        messages=_body_messages(body, chunk_size=7),
    )
    other_route = await _raw_request(
        _limited_app(),
        path='/api/v1/upload',
        headers=headers,
        messages=_body_messages(body, chunk_size=7),
    )
    json_on_registration = await _raw_request(
        _limited_app(),
        path=DOCUMENT_REGISTRATION_PATH,
        headers=[
            (b'content-type', b'application/json'),
            (b'content-length', b'16'),
        ],
        messages=_body_messages(b'{"value":"aaaa"}'),
    )

    assert registered.status == 200
    assert json.loads(registered.body) == {'size': 150 - len(_multipart_body(b''))}
    assert other_route.status == 413
    assert other_route.detail == REQUEST_BODY_TOO_LARGE_DETAIL
    assert json_on_registration.status == 413


@pytest.mark.asyncio
async def test_body_limit_requires_exact_registration_path_and_method() -> None:
    headers = [
        (b'content-type', MULTIPART_CONTENT_TYPE),
        (b'content-length', b'1000'),
    ]
    for path, method in (
        (DOCUMENT_REGISTRATION_PATH, 'GET'),
        (f'{DOCUMENT_REGISTRATION_PATH}/', 'POST'),
        ('/api/v1/upload', 'POST'),
    ):
        response = await _raw_request(_limited_app(), path=path, method=method, headers=headers)
        assert response.status == 413, (path, method)


@pytest.mark.asyncio
async def test_body_limit_accepts_registration_multipart_at_upload_bound() -> None:
    at = await _raw_request(
        _limited_app(),
        path=DOCUMENT_REGISTRATION_PATH,
        headers=[(b'content-type', MULTIPART_CONTENT_TYPE)],
        messages=_body_messages(_multipart_body_of_size(UPLOAD_LIMIT), chunk_size=11),
    )
    above = await _raw_request(
        _limited_app(),
        path=DOCUMENT_REGISTRATION_PATH,
        headers=[(b'content-type', MULTIPART_CONTENT_TYPE)],
        messages=_body_messages(_multipart_body_of_size(UPLOAD_LIMIT + 1), chunk_size=11),
    )

    assert at.status == 200
    assert above.status == 413
    assert above.detail == REQUEST_BODY_TOO_LARGE_DETAIL


@pytest.mark.asyncio
async def test_registration_releases_spooled_file_when_body_exceeds_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spools: list[SpooledTemporaryFile[bytes]] = []
    with ExitStack() as cleanup:

        def tracking_spool(**kwargs: Any) -> SpooledTemporaryFile[bytes]:
            spool = cleanup.enter_context(SpooledTemporaryFile(**kwargs))
            spools.append(spool)
            return spool

        monkeypatch.setattr(formparsers, 'SpooledTemporaryFile', tracking_spool)
        response = await _raw_request(
            _limited_app(),
            path=DOCUMENT_REGISTRATION_PATH,
            headers=[(b'content-type', MULTIPART_CONTENT_TYPE)],
            messages=_body_messages(_multipart_body_of_size(UPLOAD_LIMIT + 1), chunk_size=11),
        )
        assert response.status == 413
        assert len(spools) == 1
        assert spools[0].closed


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


@pytest.mark.asyncio
async def test_body_limit_closes_quietly_on_disconnect_without_a_response() -> None:
    async def receive() -> Message:
        return {'type': 'http.disconnect'}

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    await _limited_app()(_scope(path='/api/v1/text'), receive, send)

    assert sent == []


@pytest.mark.asyncio
async def test_body_limit_preserves_task_cancellation() -> None:
    started = asyncio.Event()

    async def receive() -> Message:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    task = asyncio.create_task(_limited_app()(_scope(path='/api/v1/text'), receive, send))
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert sent == []


# ---------------------------------------------------------------------------
# Installed business application
# ---------------------------------------------------------------------------


def test_business_app_installs_body_limit_inside_header_middleware() -> None:
    middleware = [entry.cls for entry in business_app.user_middleware]
    assert BusinessRequestBodyLimitMiddleware in middleware
    assert BusinessAPIResponseHeadersMiddleware in middleware
    header_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessAPIResponseHeadersMiddleware
    )
    body_index = next(
        index
        for index, middleware_class in enumerate(middleware)
        if middleware_class is BusinessRequestBodyLimitMiddleware
    )
    assert header_index < body_index
    assert MAX_BUSINESS_JSON_BODY_BYTES == 16 * 1024 * 1024
    assert MAX_BUSINESS_UPLOAD_BODY_BYTES == 513 * 1024 * 1024
    assert MAX_BUSINESS_UPLOAD_BODY_BYTES >= MAX_DOCUMENT_BYTES + 1024 * 1024


def test_document_registration_is_the_only_multipart_route() -> None:
    registration_routes = [
        route
        for route in business_app.routes
        if getattr(route, 'path', None) == DOCUMENT_REGISTRATION_PATH
        and 'POST' in getattr(route, 'methods', set())
    ]
    trailing_slash_routes = [
        route
        for route in business_app.routes
        if getattr(route, 'path', None) == f'{DOCUMENT_REGISTRATION_PATH}/'
    ]

    assert len(registration_routes) == 1
    assert not trailing_slash_routes


@pytest_asyncio.fixture
async def business_client(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    overrides = {
        get_business_repository: lambda: repository,
        get_business_principal: lambda: BusinessPrincipal(
            subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
        ),
        get_document_store: lambda: object(),
        get_graphiti: lambda: object(),
    }
    business_app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=business_app), base_url='http://test'
        ) as client:
            yield client
    finally:
        for dependency in overrides:
            business_app.dependency_overrides.pop(dependency, None)
        repository.close()


@pytest.mark.asyncio
async def test_business_route_accepts_scenario_text_at_the_limit(business_client) -> None:
    response = await business_client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'scenario', 'objectives': ['x' * MAX_SCENARIO_TEXT_LENGTH]},
    )

    assert response.status_code == 201, response.text


@pytest.mark.asyncio
async def test_business_route_rejects_oversized_scenario_text_without_echo(
    business_client,
) -> None:
    oversized = 'x' * (MAX_SCENARIO_TEXT_LENGTH + 1)
    response = await business_client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'scenario', 'objectives': [oversized]},
    )

    assert response.status_code == 422, response.text
    body = response.json()
    assert len(body['detail']) == 1
    error = body['detail'][0]
    assert error['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
    assert error['loc'] == ['body']
    assert 'objectives[0] must be at most' in error['msg']
    assert 'input' not in error
    assert 'ctx' not in error
    assert oversized not in response.text


@pytest.mark.asyncio
async def test_business_route_rejects_json_budget_without_echo(business_client) -> None:
    oversized = 'x' * (MAX_SCENARIO_JSON_BYTES + 1)
    response = await business_client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'scenario', 'initial_situation': {'text': oversized}},
    )

    assert response.status_code == 422, response.text
    error = response.json()['detail'][0]
    assert error['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
    assert error['loc'] == ['body']
    assert 'initial_situation must serialize to at most' in error['msg']
    assert 'input' not in error
    assert oversized not in response.text


@pytest.mark.asyncio
async def test_business_route_keeps_unserializable_rejection_serializable(
    business_client,
) -> None:
    # A JSON escape decodes to a lone surrogate; echoing it back would make the
    # 422 response itself unencodable.
    response = await business_client.post(
        '/api/v1/scenarios/templates',
        content=b'{"name":"scenario","initial_situation":{"text":"\\ud800"}}',
        headers={'content-type': 'application/json'},
    )

    assert response.status_code == 422, response.text
    error = response.json()['detail'][0]
    assert error['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
    assert 'initial_situation must contain only valid Unicode text' in error['msg']
    assert 'input' not in error


@pytest.mark.asyncio
async def test_business_export_route_rejects_surrogate_filter_without_echo(
    business_client,
) -> None:
    response = await business_client.post(
        '/api/v1/datasets/export/preview',
        content=b'{"format":"alpaca","sample_ids":["\\ud800"]}',
        headers={'content-type': 'application/json'},
    )

    assert response.status_code == 422, response.text
    error = response.json()['detail'][0]
    assert error['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
    assert error['loc'] == ['body']
    assert 'sample_ids[0] must contain only valid Unicode text' in error['msg']
    assert 'input' not in error


@pytest.mark.asyncio
async def test_business_route_preserves_default_shape_for_other_validation_errors(
    business_client,
) -> None:
    response = await business_client.post('/api/v1/scenarios/templates', json={})

    assert response.status_code == 422
    error = response.json()['detail'][0]
    assert error['type'] == 'missing'
    assert error['loc'] == ['body', 'name']
    assert 'input' in error


@pytest.mark.asyncio
async def test_business_app_rejects_chunked_json_body_above_limit(business_client) -> None:
    async def chunks():
        for _ in range(17):
            yield b'x' * (1024 * 1024)

    response = await business_client.post(
        '/api/v1/scenarios/templates',
        content=chunks(),
        headers={'content-type': 'application/json'},
    )

    assert response.status_code == 413
    assert response.json() == {'detail': REQUEST_BODY_TOO_LARGE_DETAIL}
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'


@pytest.mark.asyncio
async def test_business_app_admits_registration_multipart_above_json_limit() -> None:
    body = _multipart_body(b'x' * (17 * 1024 * 1024))
    headers = {'content-type': MULTIPART_CONTENT_TYPE.decode('latin-1')}
    async with AsyncClient(
        transport=ASGITransport(app=business_app), base_url='http://test'
    ) as client:
        registered = await client.post(DOCUMENT_REGISTRATION_PATH, content=body, headers=headers)
        redirected_path = await client.post(
            f'{DOCUMENT_REGISTRATION_PATH}/', content=body, headers=headers
        )
        other_route = await client.post(
            '/api/v1/scenarios/templates', content=body, headers=headers
        )

    # Admitted by the body gate, then rejected by the normal auth contract.
    assert registered.status_code == 401
    assert registered.headers['www-authenticate'] == 'Bearer'
    # Only the exact registration path gets the larger multipart bound.
    assert redirected_path.status_code == 413
    assert other_route.status_code == 413
