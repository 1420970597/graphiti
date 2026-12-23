"""Bounded versioned metrics artifact for the synthetic business acceptance run.

The artifact describes one synthetic golden-path run: neutral input sizes, the
observed monotonic elapsed time of the measured phases and the completed counts.
Queued phase durations include the enqueue request, queue wait and client
polling, so they are not provider compute time. The fixture has no real token
counters, so real token consumption is reported as unavailable instead of being
estimated.

The report carries no document names, raw text, prompts, credentials, session
material or operator paths: only fixed labels, counts, byte sizes, durations and
the code revision.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 'business-acceptance-metrics.v1'
METRICS_FILENAME = 'business-acceptance-metrics.v1.json'
MAX_METRICS_BYTES = 8_192
MAX_COUNT = 1_000_000_000
MAX_SECONDS = 86_400.0

# The golden path measures these phases in order. Queued phases cover the job
# request, queue wait and polling; upload/parse is synchronous; export/download
# covers the approved export response and the downloaded bytes.
PHASE_NAMES: tuple[str, ...] = (
    'upload_parse',
    'visual_enrichment_queued',
    'graph_ingestion_queued',
    'generation_queued',
    'approved_export_download',
)

_REVISION = re.compile(r'[0-9a-f]{40}')

SCOPE_NOTE = (
    'One synthetic run in an isolated container against local deterministic '
    'fixtures; not production load, concurrency, provider token usage or an SLA.'
)
QUEUED_PHASE_NOTE = (
    'Queued phase durations include the enqueue request, queue wait and client '
    'polling until the terminal job state; they are not provider compute time.'
)
TOKEN_REASON = 'The fixture returns a synthetic constant usage block, not measured token counters.'


def _bounded_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_COUNT:
        raise ValueError(f'count out of bounds: {value!r}')
    return value


def _bounded_seconds(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'duration is not numeric: {value!r}')
    seconds = float(value)
    if not math.isfinite(seconds) or not 0.0 <= seconds <= MAX_SECONDS:
        raise ValueError(f'duration out of bounds: {value!r}')
    return round(seconds, 6)


@dataclass
class AcceptanceMetrics:
    code_version: str
    pdf_bytes: int = 0
    pages: int = 0
    visual_pages: int = 0
    fragments: int = 0
    completed_visual_pages: int = 0
    graph_ingestions: int = 0
    generated_samples: int = 0
    approved_samples: int = 0
    export_records: int = 0
    export_bytes: int = 0
    download_bytes: int = 0
    phases_seconds: dict[str, float] = field(default_factory=dict)

    def record_phase(self, name: str, seconds: float) -> None:
        if name not in PHASE_NAMES:
            raise ValueError(f'unknown phase: {name!r}')
        if name in self.phases_seconds:
            raise ValueError(f'phase recorded twice: {name!r}')
        self.phases_seconds[name] = _bounded_seconds(seconds)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = time.monotonic()
        try:
            yield
        finally:
            self.record_phase(name, time.monotonic() - started)

    def to_payload(self) -> dict[str, object]:
        missing = [name for name in PHASE_NAMES if name not in self.phases_seconds]
        if missing:
            raise ValueError('missing phases: ' + ', '.join(missing))
        revision = self.code_version if _REVISION.fullmatch(self.code_version) else 'unavailable'
        payload: dict[str, object] = {
            'schema_version': SCHEMA_VERSION,
            'kind': 'synthetic_golden_path_acceptance',
            'code_version': revision,
            'clock': 'time.monotonic',
            'scope_note': SCOPE_NOTE,
            'queued_phase_note': QUEUED_PHASE_NOTE,
            'input': {
                'pdf_bytes': _bounded_count(self.pdf_bytes),
                'pages': _bounded_count(self.pages),
                'visual_pages': _bounded_count(self.visual_pages),
                'fragments': _bounded_count(self.fragments),
            },
            'completed': {
                'visual_pages': _bounded_count(self.completed_visual_pages),
                'graph_ingestions': _bounded_count(self.graph_ingestions),
                'generated_samples': _bounded_count(self.generated_samples),
                'approved_samples': _bounded_count(self.approved_samples),
                'export_records': _bounded_count(self.export_records),
            },
            'phases_seconds': {
                name: _bounded_seconds(self.phases_seconds[name]) for name in PHASE_NAMES
            },
            'artifacts_bytes': {
                'export': _bounded_count(self.export_bytes),
                'download': _bounded_count(self.download_bytes),
            },
            'tokens': {
                'real_token_usage': 'unavailable',
                'reason': TOKEN_REASON,
            },
        }
        if len(json.dumps(payload, ensure_ascii=False).encode('utf-8')) > MAX_METRICS_BYTES:
            raise ValueError('metrics payload exceeds the bounded size')
        return payload

    def write(self, directory: Path) -> Path:
        """Write the artifact into a run directory, never overwriting a prior run."""

        payload = self.to_payload()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / METRICS_FILENAME
        with path.open('x', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True))
            handle.write('\n')
        return path
