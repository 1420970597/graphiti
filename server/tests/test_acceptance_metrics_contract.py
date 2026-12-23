"""Contract proof for the bounded acceptance metrics artifact.

The artifact must stay versioned, bounded, free of document text/credentials or
operator paths, and must reject missing, duplicate or unbounded phase values.
No wall-clock threshold is asserted: the timer contract only requires a finite
non-negative duration from the monotonic clock.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from acceptance_metrics import (
    MAX_METRICS_BYTES,
    METRICS_FILENAME,
    PHASE_NAMES,
    SCHEMA_VERSION,
    AcceptanceMetrics,
)

REVISION = 'c95cabe850b044693f427b2be87206e1c224c2fe'
TOP_LEVEL_KEYS = {
    'schema_version',
    'kind',
    'code_version',
    'clock',
    'scope_note',
    'queued_phase_note',
    'input',
    'completed',
    'phases_seconds',
    'artifacts_bytes',
    'tokens',
}


def _complete_metrics() -> AcceptanceMetrics:
    metrics = AcceptanceMetrics(code_version=REVISION)
    metrics.pdf_bytes = 1_234
    metrics.pages = 1
    metrics.visual_pages = 1
    metrics.fragments = 2
    metrics.completed_visual_pages = 1
    metrics.graph_ingestions = 1
    metrics.generated_samples = 1
    metrics.approved_samples = 1
    metrics.export_records = 1
    metrics.export_bytes = 890
    metrics.download_bytes = 890
    for index, name in enumerate(PHASE_NAMES):
        metrics.record_phase(name, 0.5 + index)
    return metrics


def test_payload_shape_is_versioned_and_bounded() -> None:
    payload = _complete_metrics().to_payload()
    assert payload['schema_version'] == SCHEMA_VERSION
    assert payload['code_version'] == REVISION
    assert payload['clock'] == 'time.monotonic'
    assert set(payload) == TOP_LEVEL_KEYS
    phases = payload['phases_seconds']
    assert isinstance(phases, dict)
    assert set(phases) == set(PHASE_NAMES)
    serialized = json.dumps(payload)
    assert len(serialized.encode('utf-8')) <= MAX_METRICS_BYTES


def test_payload_values_are_finite_non_negative_and_explicitly_units_named() -> None:
    payload = _complete_metrics().to_payload()
    assert 'phases_seconds' in payload
    assert 'artifacts_bytes' in payload
    phases = payload['phases_seconds']
    assert isinstance(phases, dict)
    for name, seconds in phases.items():
        assert name in PHASE_NAMES
        assert isinstance(seconds, float) and not isinstance(seconds, bool)
        assert math.isfinite(seconds)
        assert seconds >= 0.0
    for section in ('input', 'completed', 'artifacts_bytes'):
        counts = payload[section]
        assert isinstance(counts, dict)
        for name, value in counts.items():
            assert isinstance(value, int) and not isinstance(value, bool), name
            assert value >= 0, name
    tokens = payload['tokens']
    assert isinstance(tokens, dict)
    assert tokens['real_token_usage'] == 'unavailable'


def test_payload_has_no_document_text_credentials_or_paths() -> None:
    serialized = json.dumps(_complete_metrics().to_payload(), ensure_ascii=False)
    for forbidden in (
        'Oakridge',
        'Northwind',
        'Harvest',
        'almanac',
        'Bearer',
        'JWT',
        '/root',
        '/tmp',
        '/workspace',
        'run-',
        'oakridge-catalog.pdf',
        'acceptance-bootstrap-password',
        'catalog-corpus',
    ):
        assert forbidden not in serialized, forbidden
    assert 'prompt' not in serialized.casefold()


def test_invalid_revision_is_reported_as_unavailable() -> None:
    metrics = _complete_metrics()
    metrics.code_version = '/root/checkout'
    assert metrics.to_payload()['code_version'] == 'unavailable'


def test_missing_duplicate_unknown_or_unbounded_phase_is_rejected() -> None:
    metrics = AcceptanceMetrics(code_version=REVISION)
    with pytest.raises(ValueError):
        metrics.to_payload()
    metrics.record_phase('upload_parse', 0.1)
    with pytest.raises(ValueError):
        metrics.record_phase('upload_parse', 0.2)
    with pytest.raises(ValueError):
        metrics.record_phase('not-a-phase', 0.1)
    with pytest.raises(ValueError):
        metrics.record_phase('visual_enrichment_queued', math.inf)
    with pytest.raises(ValueError):
        metrics.record_phase('generation_queued', -1.0)


def test_phase_timer_yields_finite_non_negative_seconds() -> None:
    metrics = AcceptanceMetrics(code_version=REVISION)
    with metrics.phase('upload_parse'):
        pass
    seconds = metrics.phases_seconds['upload_parse']
    assert math.isfinite(seconds)
    assert seconds >= 0.0


def test_write_is_exclusive_and_named(tmp_path: Path) -> None:
    metrics = _complete_metrics()
    path = metrics.write(tmp_path)
    assert path.name == METRICS_FILENAME
    assert json.loads(path.read_text(encoding='utf-8')) == metrics.to_payload()
    with pytest.raises(FileExistsError):
        metrics.write(tmp_path)
