"""Local deterministic OpenAI-compatible fixture for the cross-process acceptance test.

The fixture speaks the two HTTP endpoints the business stack uses at its external
model boundary: ``/v1/chat/completions`` and ``/v1/embeddings``. It is deliberately
deterministic and offline: no request leaves the test host, and every response is
derived from the request body.

Graphiti structured prompts are dispatched on the JSON schema name that the
OpenAI-compatible client sends in ``response_format.json_schema.name``. Business
prompts (question, think, answer, teacher scoring) and the cross-encoder boolean
prompt have no schema name and are dispatched on their stable prompt text.

The catalog data is fictional. The fixture never invents operational content; it
only echoes configured catalog entities and facts that actually appear in the
request text.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Fictional library-catalog fixture. All names are invented.
CATALOG_ENTITIES: tuple[str, ...] = (
    'Oakridge Community Library',
    'Harvest Notes Almanac',
    'Northwind Press',
    'Mara Ellison',
    'Reference Room',
)


@dataclass(frozen=True)
class CatalogFact:
    source: str
    target: str
    relation_type: str
    fact: str


CATALOG_FACTS: tuple[CatalogFact, ...] = (
    CatalogFact(
        source='Harvest Notes Almanac',
        target='Northwind Press',
        relation_type='PUBLISHED_BY',
        fact='Harvest Notes Almanac is published by Northwind Press.',
    ),
    CatalogFact(
        source='Mara Ellison',
        target='Reference Room',
        relation_type='MANAGES',
        fact='Mara Ellison manages the Reference Room collection.',
    ),
)

CATALOG_ENTITY_SUMMARIES: dict[str, str] = {
    'Oakridge Community Library': 'A community library in the fictional town of Oakridge.',
    'Harvest Notes Almanac': 'A reference almanac held by the Oakridge Community Library.',
    'Northwind Press': 'The fictional publisher of the Harvest Notes Almanac.',
    'Mara Ellison': 'The librarian who manages the Reference Room collection.',
    'Reference Room': 'The reference collection area of the Oakridge Community Library.',
}

PAGE_OCR_TEXT = (
    'Oakridge Community Library inventory sheet. The Harvest Notes Almanac is published '
    'by Northwind Press and shelved in the Reference Room. Librarian Mara Ellison manages '
    'the Reference Room collection.'
)

# Test-only synthetic credentials and model identifiers. The fixture rejects any
# other Authorization header or model id, so a stray real provider setting cannot
# be routed here and silently accepted.
FIXTURE_API_KEY = 'acceptance-fixture-key'
CHAT_MODEL_IDS = frozenset({'catalog-fixture'})
EMBEDDING_MODEL_IDS = frozenset({'catalog-fixture-embedding'})


@dataclass(frozen=True)
class FixtureContract:
    """Exact request contract the fixture accepts, per request shape."""

    api_key: str = FIXTURE_API_KEY
    chat_model_ids: frozenset[str] = CHAT_MODEL_IDS
    embedding_model_ids: frozenset[str] = EMBEDDING_MODEL_IDS


@dataclass
class FixtureRecord:
    kind: str
    schema_name: str | None
    prompt_excerpt: str
    response: Any
    image_sha256: list[str] = field(default_factory=list)


class FixtureState:
    """Thread-safe request log shared by the fixture handler and the test."""

    def __init__(self, catalog: FixtureCatalog, contract: FixtureContract) -> None:
        self.catalog = catalog
        self.contract = contract
        self._lock = threading.Lock()
        self.records: list[FixtureRecord] = []
        self.embedding_inputs: list[list[str]] = []
        self.unknown_prompts: list[str] = []
        # Only the request shape and model id are kept; the Authorization value
        # is never stored so a failure cannot echo a credential.
        self.auth_failures: list[str] = []
        self.model_failures: list[str] = []

    def record(self, record: FixtureRecord) -> None:
        with self._lock:
            self.records.append(record)
            if record.kind == 'unknown':
                self.unknown_prompts.append(record.prompt_excerpt)

    def record_auth_failure(self, shape: str) -> None:
        with self._lock:
            self.auth_failures.append(shape)

    def record_model_failure(self, shape: str, model: object) -> None:
        with self._lock:
            self.model_failures.append(f'{shape}: {model!r}')

    def record_embeddings(self, inputs: list[str]) -> None:
        with self._lock:
            self.embedding_inputs.append(inputs)

    def snapshot(self) -> list[FixtureRecord]:
        with self._lock:
            return list(self.records)

    def schema_names(self) -> list[str]:
        return [record.schema_name for record in self.snapshot() if record.schema_name]

    def records_for(self, kind: str) -> list[FixtureRecord]:
        return [record for record in self.snapshot() if record.kind == kind]


@dataclass(frozen=True)
class FixtureCatalog:
    entities: tuple[str, ...] = CATALOG_ENTITIES
    facts: tuple[CatalogFact, ...] = CATALOG_FACTS
    entity_summaries: dict[str, str] = field(default_factory=lambda: dict(CATALOG_ENTITY_SUMMARIES))
    page_ocr_text: str = PAGE_OCR_TEXT
    embedding_dim: int = 32


def deterministic_embedding(text: str, dimension: int) -> list[float]:
    """Bag-of-tokens hashed embedding: identical text is identical, shared tokens align."""

    vector = [0.0] * dimension
    tokens = re.findall(r'[a-z0-9]+', text.casefold())
    if not tokens:
        vector[0] = 1.0
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode('utf-8')).digest()
        index = int.from_bytes(digest[:4], 'big') % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0:
        vector[0] = 1.0
        return vector
    return [value / norm for value in vector]


def _found_entities(text: str, catalog: FixtureCatalog) -> list[str]:
    lowered = text.casefold()
    return [name for name in catalog.entities if name.casefold() in lowered]


def _found_facts(text: str, catalog: FixtureCatalog) -> list[CatalogFact]:
    lowered = text.casefold()
    return [
        fact
        for fact in catalog.facts
        if fact.source.casefold() in lowered and fact.target.casefold() in lowered
    ]


def _extract_entities_response(text: str, catalog: FixtureCatalog) -> dict[str, Any]:
    return {
        'extracted_entities': [
            {
                'name': name,
                'entity_type_id': 0,
                'episode_indices': [0],
            }
            for name in _found_entities(text, catalog)
        ]
    }


def _extract_edges_response(text: str, catalog: FixtureCatalog) -> dict[str, Any]:
    return {
        'edges': [
            {
                'source_entity_name': fact.source,
                'target_entity_name': fact.target,
                'relation_type': fact.relation_type,
                'fact': fact.fact,
                'valid_at': None,
                'invalid_at': None,
                'episode_indices': [0],
            }
            for fact in _found_facts(text, catalog)
        ]
    }


def _combined_extraction_response(text: str, catalog: FixtureCatalog) -> dict[str, Any]:
    return {
        'extracted_entities': [
            {'name': name, 'entity_type_id': 0} for name in _found_entities(text, catalog)
        ],
        'edges': [
            {
                'source_entity_name': fact.source,
                'target_entity_name': fact.target,
                'relation_type': fact.relation_type,
                'fact': fact.fact,
                'episode_indices': [0],
            }
            for fact in _found_facts(text, catalog)
        ],
    }


def _summaries_response(text: str, catalog: FixtureCatalog) -> dict[str, Any]:
    # Summarize exactly the entities listed in the prompt, never extras from the
    # surrounding episode text (Graphiti logs unknown summary names).
    names: list[str] = []
    for match in re.finditer(r'"name":\s*("(?:[^"\\]|\\.)*")', text):
        try:
            name = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return {
        'summaries': [
            {
                'name': name,
                'summary': catalog.entity_summaries.get(name, f'{name} appears in the catalog.'),
            }
            for name in names
        ]
    }


def _dedupe_nodes_response(text: str) -> dict[str, Any]:
    match = re.search(r'<ENTITIES>\s*(.*?)\s*</ENTITIES>', text, re.DOTALL)
    entries: list[dict[str, Any]] = []
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, list):
                entries = [entry for entry in parsed if isinstance(entry, dict)]
        except ValueError:
            entries = []
    resolutions = [
        {
            'id': entry.get('id', index),
            'name': entry.get('name', f'entity-{index}'),
            'duplicate_candidate_id': -1,
        }
        for index, entry in enumerate(entries)
    ]
    return {'entity_resolutions': resolutions}


def _timestamp_response() -> dict[str, Any]:
    return {'valid_at': None, 'invalid_at': None}


def _batch_timestamp_response(text: str) -> dict[str, Any]:
    # One null timestamp entry per fact shown in the batch prompt.
    fact_count = text.count('<FACT>') or 1
    return {'timestamps': [{'valid_at': None, 'invalid_at': None} for _ in range(fact_count)]}


def _cross_encoder_response(selected: bool) -> dict[str, Any]:
    """Minimal chat completion carrying logprobs, as the reranker reads them."""

    token = 'True' if selected else 'False'
    return {
        'id': 'chatcmpl-fixture-rank',
        'object': 'chat.completion',
        'created': 0,
        'model': 'catalog-fixture',
        'choices': [
            {
                'index': 0,
                'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': token},
                'logprobs': {
                    'content': [
                        {
                            'token': token,
                            'logprob': 0.0,
                            'bytes': list(token.encode('utf-8')),
                            'top_logprobs': [
                                {
                                    'token': token,
                                    'logprob': 0.0,
                                    'bytes': list(token.encode('utf-8')),
                                },
                                {
                                    'token': 'False' if selected else 'True',
                                    'logprob': -20.0,
                                    'bytes': [70, 97, 108, 115, 101],
                                },
                            ],
                        }
                    ]
                },
            }
        ],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    }


_RESPONSE_SCHEMA_MARKER = 'Respond with a JSON object in the following format:'


def _appended_schema(text: str) -> tuple[str | None, frozenset[str]]:
    """Return (schema label, property names) for the schema appended in json_object mode.

    The OpenAI-compatible client runs with ``structured_output_mode='json_object'``, so
    Graphiti appends ``response_model.model_json_schema()`` to the last message instead
    of sending ``response_format.json_schema``. The property set identifies the prompt.
    """

    marker_index = text.rfind(_RESPONSE_SCHEMA_MARKER)
    if marker_index < 0:
        return None, frozenset()
    raw_schema = text[marker_index + len(_RESPONSE_SCHEMA_MARKER) :].strip()
    try:
        schema = json.loads(raw_schema)
    except ValueError:
        return None, frozenset()
    if not isinstance(schema, dict):
        return None, frozenset()
    properties = schema.get('properties')
    if not isinstance(properties, dict):
        return None, frozenset()
    labels = {
        frozenset({'extracted_entities'}): 'ExtractedEntities',
        frozenset({'edges'}): 'ExtractedEdges',
        frozenset({'extracted_entities', 'edges'}): 'CombinedExtraction',
        frozenset({'entity_resolutions'}): 'NodeResolutions',
        frozenset({'duplicate_facts', 'contradicted_facts'}): 'EdgeDuplicate',
        frozenset({'valid_at', 'invalid_at'}): 'EdgeTimestamps',
        frozenset({'timestamps'}): 'BatchEdgeTimestamps',
        frozenset({'summaries'}): 'SummarizedEntities',
        frozenset({'subtype_index'}): 'SubtypeClassification',
    }
    names = frozenset(properties)
    return labels.get(names), names


def _rubric_dimensions(prompt: str) -> list[str]:
    match = re.search(r'Rubric: (\{.*?\})\nQuestion:', prompt, re.DOTALL)
    if not match:
        return []
    try:
        rubric = json.loads(match.group(1))
    except ValueError:
        return []
    dimensions = rubric.get('dimensions') if isinstance(rubric, dict) else None
    if isinstance(dimensions, dict):
        return [name for name in dimensions if isinstance(name, str)]
    if not isinstance(dimensions, list):
        return []
    names: list[str] = []
    for dimension in dimensions:
        if isinstance(dimension, dict) and isinstance(dimension.get('name'), str):
            names.append(dimension['name'])
    return names


def _business_response(prompt: str, catalog: FixtureCatalog) -> tuple[str, str] | None:
    """Return (kind, plain content) for a business model prompt, or None."""

    if '你是离线训练数据的教师评分模型' in prompt:
        dimensions = _rubric_dimensions(prompt)
        # Deterministic per candidate answer: stable across processes and runs.
        answer_match = re.search(r'Candidate answer: (.*?)\nCandidate think:', prompt, re.DOTALL)
        answer = answer_match.group(1) if answer_match else ''
        seed = int(hashlib.sha256(answer.encode('utf-8')).hexdigest()[:8], 16)
        scores = {
            name: round(0.55 + ((seed >> (index % 24)) % 40) / 100.0, 3)
            for index, name in enumerate(dimensions)
        }
        payload = {
            'dimensions': scores,
            'rationale': 'Fixture teacher rationale: the candidate stays within the catalog evidence.',
        }
        return 'scoring', json.dumps(payload)

    if '仅依据提供的场景信息和图谱证据' in prompt:
        goal_match = re.search(r'覆盖目标：(\[.*?\])\n', prompt, re.DOTALL)
        goal = 'the requested coverage goal'
        if goal_match:
            try:
                goals = json.loads(goal_match.group(1))
                if isinstance(goals, list) and goals and isinstance(goals[0], str):
                    goal = goals[0]
            except ValueError:
                pass
        evidence_match = re.search(r'证据：(\[.*\])$', prompt, re.DOTALL)
        excerpt = ''
        if evidence_match:
            try:
                references = json.loads(evidence_match.group(1))
                if isinstance(references, list) and references:
                    excerpt = str(references[0].get('excerpt') or '')
            except (ValueError, AttributeError):
                excerpt = ''
        question = (
            f'关于覆盖目标“{goal}”，证据“{excerpt[:80]}”支持哪些可核对的事实？'
            if excerpt
            else f'关于覆盖目标“{goal}”，现有图谱证据支持哪些可核对的事实？'
        )
        return 'question', json.dumps([question], ensure_ascii=False)

    if '输出内容用于离线训练数据制备' in prompt:
        if '思维过程字段：' in prompt:
            return (
                'think',
                '思考：先核对图谱证据与场景字段，再归纳可追溯的结论。',
            )
        citation = ''
        evidence_marker = '图谱证据：\n'
        evidence_start = prompt.find(evidence_marker)
        if evidence_start != -1:
            try:
                references, _ = json.JSONDecoder().raw_decode(
                    prompt[evidence_start + len(evidence_marker) :]
                )
            except ValueError:
                references = []
            if isinstance(references, list) and references:
                first = references[0]
                if isinstance(first, dict):
                    kind = first.get('kind')
                    source_id = first.get('source_id')
                    if isinstance(kind, str) and isinstance(source_id, str):
                        citation = f'[{kind}:{source_id}]'
        answer = (
            'Conclusion: 依据所提供的图谱证据与场景信息，Catalog fixture 整理出可追溯要点。\n'
            'Evidence: 图谱证据与场景信息支持该结论。\n'
            f'Sources: {citation or "图谱证据"}'
        )
        return 'answer', answer

    return None


class _FixtureHandler(BaseHTTPRequestHandler):
    server_version = 'CatalogFixture/1.0'
    protocol_version = 'HTTP/1.1'

    @property
    def state(self) -> FixtureState:
        return self.server.fixture_state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        # Keep fixture noise out of the acceptance log; the request records are the log.
        return

    def _read_json(self) -> Any:
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length) if length else b'{}'
        return json.loads(raw.decode('utf-8'))

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        if self.path == '/health':
            self._send_json({'status': 'ok'})
        else:
            self._send_json({'error': 'not found'}, status=404)

    def _authorized(self) -> bool:
        header = self.headers.get('Authorization')
        expected = f'Bearer {self.state.contract.api_key}'
        return isinstance(header, str) and hmac.compare_digest(header, expected)

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        try:
            payload = self._read_json()
        except (ValueError, UnicodeDecodeError):
            self._send_json({'error': 'invalid json'}, status=400)
            return
        path = self.path.rstrip('/')
        if path.endswith('/chat/completions'):
            shape = 'chat'
        elif path.endswith('/embeddings'):
            shape = 'embeddings'
        else:
            self._send_json({'error': 'not found'}, status=404)
            return
        if not self._authorized():
            self.state.record_auth_failure(shape)
            self._send_json({'error': 'unauthorized'}, status=401)
            return
        model = payload.get('model') if isinstance(payload, dict) else None
        allowed_models = (
            self.state.contract.chat_model_ids
            if shape == 'chat'
            else self.state.contract.embedding_model_ids
        )
        if not isinstance(model, str) or model not in allowed_models:
            self.state.record_model_failure(shape, model)
            self._send_json({'error': 'model not allowed'}, status=400)
            return
        if shape == 'chat':
            self._handle_chat(payload)
        else:
            self._handle_embeddings(payload)

    def _handle_embeddings(self, payload: dict[str, Any]) -> None:
        raw_input = payload.get('input')
        texts = raw_input if isinstance(raw_input, list) else [raw_input]
        texts = [text if isinstance(text, str) else json.dumps(text) for text in texts]
        self.state.record_embeddings(texts)
        dimension = self.state.catalog.embedding_dim
        self._send_json(
            {
                'object': 'list',
                'model': payload.get('model', 'catalog-fixture-embedding'),
                'data': [
                    {
                        'object': 'embedding',
                        'index': index,
                        'embedding': deterministic_embedding(text, dimension),
                    }
                    for index, text in enumerate(texts)
                ],
                'usage': {'prompt_tokens': 1, 'total_tokens': 1},
            }
        )

    def _handle_chat(self, payload: dict[str, Any]) -> None:
        messages = payload.get('messages') or []
        text_parts: list[str] = []
        image_sha256: list[str] = []
        for message in messages:
            message_content = message.get('content') if isinstance(message, dict) else None
            if isinstance(message_content, str):
                text_parts.append(message_content)
            elif isinstance(message_content, list):
                for part in message_content:
                    if not isinstance(part, dict):
                        continue
                    text_value = part.get('text')
                    if part.get('type') == 'text' and isinstance(text_value, str):
                        text_parts.append(text_value)
                    elif part.get('type') == 'image_url':
                        image_url = part.get('image_url')
                        url = image_url.get('url', '') if isinstance(image_url, dict) else ''
                        if isinstance(url, str) and url.startswith('data:'):
                            encoded = url.split(',', 1)[1] if ',' in url else ''
                            try:
                                image_bytes = base64.b64decode(encoded)
                            except (ValueError, TypeError):
                                image_bytes = b''
                            image_sha256.append(hashlib.sha256(image_bytes).hexdigest())
        text = '\n'.join(text_parts)
        schema_name, _schema_properties = _appended_schema(text)
        logprobs_requested = bool(payload.get('logprobs'))
        catalog = self.state.catalog

        response_payload: dict[str, Any]
        kind: str
        content: str

        if logprobs_requested:
            kind = 'cross_encoder'
            # A catalog-relevant passage is ranked True; otherwise False.
            relevant = any(entity.casefold() in text.casefold() for entity in catalog.entities)
            response_payload = _cross_encoder_response(relevant)
            content = response_payload['choices'][0]['message']['content']
        elif image_sha256:
            kind = 'vision'
            digest = image_sha256[0]
            content = json.dumps(
                {
                    'ocr_text': catalog.page_ocr_text,
                    'image_description': (
                        'Fixture visual description for the rendered catalog page raster '
                        f'sha256:{digest}'
                    ),
                    'confidence': 0.93,
                }
            )
            response_payload = self._chat_payload(payload, content)
        else:
            business = _business_response(text, catalog)
            if business is not None:
                kind, content = business
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'ExtractedEntities':
                kind = 'extract_nodes'
                content = json.dumps(_extract_entities_response(text, catalog))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'ExtractedEdges':
                kind = 'extract_edges'
                content = json.dumps(_extract_edges_response(text, catalog))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'CombinedExtraction':
                kind = 'combined_extraction'
                content = json.dumps(_combined_extraction_response(text, catalog))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'NodeResolutions':
                kind = 'dedupe_nodes'
                content = json.dumps(_dedupe_nodes_response(text))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'EdgeDuplicate':
                kind = 'dedupe_edges'
                content = json.dumps({'duplicate_facts': [], 'contradicted_facts': []})
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'EdgeTimestamps':
                kind = 'edge_timestamps'
                content = json.dumps(_timestamp_response())
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'BatchEdgeTimestamps':
                kind = 'batch_edge_timestamps'
                content = json.dumps(_batch_timestamp_response(text))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'SummarizedEntities':
                kind = 'summarize_nodes'
                content = json.dumps(_summaries_response(text, catalog))
                response_payload = self._chat_payload(payload, content)
            elif schema_name == 'SubtypeClassification':
                kind = 'subtype_classification'
                content = json.dumps({'subtype_index': 0})
                response_payload = self._chat_payload(payload, content)
            elif 'attribute extraction specialist' in text:
                # Dynamic per-type attribute schemas: no configured types in this
                # acceptance, so an empty object preserves prior attributes.
                kind = 'extract_attributes'
                content = '{}'
                response_payload = self._chat_payload(payload, content)
            else:
                kind = 'unknown'
                content = '{}'
                response_payload = self._chat_payload(payload, content)

        self.state.record(
            FixtureRecord(
                kind=kind,
                schema_name=schema_name,
                prompt_excerpt=text[:4_000],
                response=content,
                image_sha256=image_sha256,
            )
        )
        self._send_json(response_payload)

    @staticmethod
    def _chat_payload(payload: dict[str, Any], content: str) -> dict[str, Any]:
        return {
            'id': 'chatcmpl-fixture',
            'object': 'chat.completion',
            'created': 0,
            'model': payload.get('model', 'catalog-fixture'),
            'choices': [
                {
                    'index': 0,
                    'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': content},
                }
            ],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        }


class FixtureModelServer:
    """Background threaded HTTP server implementing the fixture model boundary."""

    def __init__(
        self, catalog: FixtureCatalog | None = None, contract: FixtureContract | None = None
    ) -> None:
        self.catalog = catalog or FixtureCatalog()
        self.contract = contract or FixtureContract()
        self.state = FixtureState(self.catalog, self.contract)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), _FixtureHandler)
        self.httpd.daemon_threads = True
        self.httpd.fixture_state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name='fixture-model-server', daemon=True
        )

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f'http://127.0.0.1:{self.port}/v1'

    def start(self) -> FixtureModelServer:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=10)

    def __enter__(self) -> FixtureModelServer:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def raster_catalog_pdf() -> bytes:
    """One-page image-only PDF: a rendered catalog table with no text layer."""

    import pymupdf as fitz

    source = fitz.open()
    try:
        source_page = source.new_page(width=240, height=160)
        source_page.insert_text((12, 24), 'Oakridge catalog inventory')
        source_page.insert_text((12, 48), 'Harvest Notes Almanac')
        source_page.insert_text((12, 72), 'Northwind Press')
        source_page.insert_text((12, 96), 'Reference Room')
        source_page.draw_rect(fitz.Rect(8, 8, 230, 110), color=(0.2, 0.3, 0.5), width=1)
        raster_png = source_page.get_pixmap(alpha=False).tobytes('png')
    finally:
        source.close()

    pdf = fitz.open()
    try:
        page = pdf.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(72, 72, 72 + 400, 72 + 266), stream=raster_png)
        return pdf.tobytes()
    finally:
        pdf.close()


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def wait_for_http_json(
    url: str,
    *,
    timeout: float = 180.0,
    interval: float = 0.25,
    expected_status: int = 200,
) -> dict[str, Any]:
    """Poll a local HTTP endpoint until it answers, bounded by ``timeout``."""

    deadline = time.monotonic() + timeout
    last_error = 'no attempt made'
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - loopback only
                status = response.status
                body = response.read()
            if status == expected_status:
                return json.loads(body.decode('utf-8')) if body else {}
            last_error = f'unexpected status {status}: {body[:500]!r}'
        except (urllib.error.URLError, ConnectionError, TimeoutError, ValueError) as error:
            last_error = f'{type(error).__name__}: {error}'
        time.sleep(interval)
    raise TimeoutError(f'timed out waiting for {url}: {last_error}')


@dataclass
class ManagedProcess:
    name: str
    process: subprocess.Popen[bytes]
    log_path: Path
    log_handle: Any

    def log_tail(self, limit: int = 8_000) -> str:
        try:
            text = self.log_path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return ''
        return text[-limit:]


class BusinessProcessStack:
    """The real business API and worker as separate processes over one disposable store.

    Both processes share one SQLite business database, one document storage
    directory, and one Graphiti ingestion state file. The API listens only on
    loopback inside the test container; nothing is published to the host.
    """

    API_STARTUP_TIMEOUT = 180.0
    WORKER_STARTUP_TIMEOUT = 180.0
    SHUTDOWN_TIMEOUT = 20.0

    def __init__(
        self,
        *,
        run_dir: Path,
        fixture_base_url: str,
        embedding_dim: int,
        code_version: str,
        bootstrap_username: str,
        bootstrap_password: str,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.fixture_base_url = fixture_base_url
        self.embedding_dim = embedding_dim
        self.code_version = code_version
        self.bootstrap_username = bootstrap_username
        self.bootstrap_password = bootstrap_password
        self.extra_env = extra_env or {}
        self.api_port = free_loopback_port()
        self.worker_health_port = 8081
        self.logs_dir = run_dir / 'logs'
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.home_path = run_dir / 'home'
        self.tmp_path = run_dir / 'tmp'
        self.home_path.mkdir(parents=True, exist_ok=True)
        self.tmp_path.mkdir(parents=True, exist_ok=True)
        self.database_path = run_dir / 'business.db'
        self.storage_path = run_dir / 'documents'
        self.ingestion_state_path = run_dir / 'graph-ingestion.sqlite3'
        self.processes: list[ManagedProcess] = []

    @property
    def api_base_url(self) -> str:
        return f'http://127.0.0.1:{self.api_port}'

    def service_environment(self) -> dict[str, str]:
        """Minimal explicit environment for the API and worker children.

        Nothing is inherited from the pytest process, so a developer's shell,
        ``.env`` or ``.llm_config`` cannot influence the run. ``HOME`` and the
        child working directory are inside the unique run directory, where no
        dotenv file exists.
        """

        environment = dict(self.extra_env)
        environment.update(
            {
                'PATH': '/usr/local/bin:/usr/bin:/bin',
                'HOME': str(self.home_path),
                'TMPDIR': str(self.tmp_path),
                'LANG': 'C.UTF-8',
                'LC_ALL': 'C.UTF-8',
                'PYTHONPATH': ':'.join(
                    [
                        str(Path(__file__).resolve().parents[1]),
                        str(Path(__file__).resolve().parents[2]),
                    ]
                ),
                'PYTHONUNBUFFERED': '1',
                'PYTHONDONTWRITEBYTECODE': '1',
                'GRAPHITI_TELEMETRY_ENABLED': 'false',
                'LLM_API_KEY': FIXTURE_API_KEY,
                'OPENAI_API_KEY': FIXTURE_API_KEY,
                'LLM_BASE_URL': self.fixture_base_url,
                'LLM_MODEL_ID': 'catalog-fixture',
                'EMBEDDING_MODEL_ID': 'catalog-fixture-embedding',
                'EMBEDDING_API_KEY': FIXTURE_API_KEY,
                'EMBEDDING_BASE_URL': self.fixture_base_url,
                'EMBEDDING_DIM': str(self.embedding_dim),
                'DB_BACKEND': 'neo4j',
                'BUSINESS_DATABASE_PATH': str(self.database_path),
                'BUSINESS_STORAGE_PATH': str(self.storage_path),
                'BUSINESS_GRAPH_INGESTION_STATE_PATH': str(self.ingestion_state_path),
                'BUSINESS_AUTH_BOOTSTRAP_USERNAME': self.bootstrap_username,
                'BUSINESS_AUTH_BOOTSTRAP_PASSWORD': self.bootstrap_password,
                'BUSINESS_CODE_VERSION': self.code_version,
                'BUSINESS_SCENARIO_REVIEW_SEPARATION': 'true',
                'BUSINESS_WORKER_CONCURRENCY': '1',
                'BUSINESS_PAGE_ENRICHMENT_CONCURRENCY': '1',
                'BUSINESS_MODEL_CALL_CONCURRENCY': '2',
                'BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY': '1',
                'BUSINESS_TRUST_PROXY_HEADERS': 'false',
            }
        )
        return environment

    def _spawn(self, name: str, command: list[str]) -> ManagedProcess:
        log_path = self.logs_dir / f'{name}.log'
        log_handle = log_path.open('wb')
        process = subprocess.Popen(  # noqa: S603 - fixed local command
            command,
            cwd=str(self.run_dir),
            env=self.service_environment(),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        managed = ManagedProcess(
            name=name, process=process, log_path=log_path, log_handle=log_handle
        )
        self.processes.append(managed)
        return managed

    def start(self) -> BusinessProcessStack:
        self._spawn(
            'api',
            [
                sys.executable,
                '-m',
                'uvicorn',
                'graph_service.business_app:app',
                '--host',
                '127.0.0.1',
                '--port',
                str(self.api_port),
                '--no-proxy-headers',
                '--log-level',
                'warning',
            ],
        )
        self._spawn(
            'worker',
            [sys.executable, '-m', 'graph_service.business.worker'],
        )
        return self

    def _assert_alive(self) -> None:
        for managed in self.processes:
            returncode = managed.process.poll()
            if returncode is not None:
                raise RuntimeError(
                    f'{managed.name} exited early with code {returncode}:\n{managed.log_tail()}'
                )

    def wait_ready(self) -> None:
        try:
            wait_for_http_json(f'{self.api_base_url}/readyz', timeout=self.API_STARTUP_TIMEOUT)
        except TimeoutError:
            self._assert_alive()
            raise
        wait_for_http_json(
            f'http://127.0.0.1:{self.worker_health_port}/readyz',
            timeout=self.WORKER_STARTUP_TIMEOUT,
        )

    def stop(self) -> None:
        for managed in reversed(self.processes):
            if managed.process.poll() is None:
                managed.process.terminate()
        deadline = time.monotonic() + self.SHUTDOWN_TIMEOUT
        for managed in reversed(self.processes):
            remaining = max(0.0, deadline - time.monotonic())
            try:
                managed.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                managed.process.kill()
                managed.process.wait(timeout=10)
            managed.log_handle.close()
        self.processes.clear()

    def logs(self) -> str:
        parts = []
        for name in ('api', 'worker'):
            path = self.logs_dir / f'{name}.log'
            if path.exists():
                parts.append(f'--- {name} log ---\n{path.read_text(errors="replace")[-20_000:]}')
        return '\n'.join(parts)
