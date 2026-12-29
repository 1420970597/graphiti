"""Immutable lineage anchors for returned dataset samples.

A return is a review decision plus a durable anchor. The sample itself only
changes status (to the existing public ``rejected`` value); the private reason,
the exact pre/post revisions, the original task and generation ownership, and a
verifiable digest of the inputs a later regeneration must reproduce all live in
the append-only return record. Nothing here appends to the original task: a
later stack creates one dedicated task and commits at most one child per return
through :meth:`SampleReturnStore.record_regenerated_child`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Final, Literal
from uuid import NAMESPACE_URL, uuid5

from business_core.datasets import DatasetSample
from pydantic import BaseModel, ConfigDict

from graph_service.business.models import utc_now
from graph_service.business.provider_config import ProviderConfigBinding

SAMPLE_RETURN_VERSION: Final = 'dataset-sample-return.v1'
SAMPLE_RETURN_MANIFEST_VERSION: Final = 'dataset-sample-return-input.v2'
SAMPLE_RETURN_REASON_MAX_LENGTH: Final = 500
SAMPLE_RETURN_MANIFEST_MAX_BYTES: Final = 256 * 1024
SAMPLE_RETURN_LINEAGE_METADATA_KEY: Final = 'sample_return_lineage'

SAMPLE_RETURN_ALREADY_RETURNED_DETAIL: Final = (
    'dataset sample has already been returned for regeneration'
)
SAMPLE_RETURN_STATUS_DETAIL: Final = 'only samples awaiting review can be returned'
SAMPLE_RETURN_KEY_REUSED_DETAIL: Final = (
    'Idempotency-Key was reused with a different return request'
)
SAMPLE_RETURN_PROVENANCE_DETAIL: Final = 'dataset sample generation provenance cannot be verified'
SAMPLE_RETURN_LINEAGE_DETAIL: Final = 'dataset sample return lineage cannot be verified'
SAMPLE_RETURN_REASON_DETAIL: Final = (
    f'return reason must contain 1 to {SAMPLE_RETURN_REASON_MAX_LENGTH} characters after trimming'
)

# The queued regeneration path reuses the return record as its only authority.
# Task identities are derived from the return so a retry can never fork work,
# and every denial is one of these fixed strings: stored values, source names
# and provider text never reach a caller through an error.
SAMPLE_RETURN_REGENERATION_TASK_TYPE: Final = 'sample_return_regeneration'
SAMPLE_RETURN_REGENERATION_TASK_KEY_PREFIX: Final = 'sample-return-regeneration'
SAMPLE_RETURN_REGENERATION_JOB_KEY_PREFIX: Final = 'sample-return-regeneration-job'
SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL: Final = (
    'dataset sample has not been returned for regeneration'
)
SAMPLE_RETURN_REGENERATION_CHILD_EXISTS_DETAIL: Final = (
    'dataset sample return already has a regenerated child'
)
SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL: Final = (
    'dataset sample return already has a regeneration job'
)
SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL: Final = (
    'dataset sample return provenance cannot be verified'
)
SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL: Final = (
    'dataset sample return generation configuration cannot be reproduced'
)
SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL: Final = 'dataset sample return source cannot be verified'
SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL: Final = (
    'dataset sample return child conflicts with the deterministic regeneration'
)


def regeneration_task_id(return_id: str) -> str:
    """Derive the one dedicated task a return may regenerate into."""
    return str(uuid5(NAMESPACE_URL, f'{SAMPLE_RETURN_VERSION}:regeneration:{return_id}'))


def regeneration_task_key(return_id: str) -> str:
    """Derive the unique task marker that bounds one regeneration per return."""
    return f'{SAMPLE_RETURN_REGENERATION_TASK_KEY_PREFIX}:{return_id}'


def regeneration_idempotency_key(return_id: str) -> str:
    """Derive the queue key that replays the one regeneration job for a return."""
    return f'{SAMPLE_RETURN_REGENERATION_JOB_KEY_PREFIX}:{return_id}'


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8', 'surrogatepass')).hexdigest()


def _digest(value: Any) -> str:
    return _sha256_text(_canonical_json(value))


def sample_return_request_key(idempotency_key: str, *, actor: str | None = None) -> str:
    """Hash a caller retry key with an unambiguous canonical encoding.

    The key is scoped to the acting account so two accounts can reuse the same
    client key without colliding or replaying each other's return receipt. JSON
    encoding keeps actor and key boundaries unambiguous even when either value
    contains the delimiter characters used by the pre-actor legacy format.
    """
    return _sha256_text(
        _canonical_json(
            {
                'version': SAMPLE_RETURN_VERSION,
                'kind': 'key',
                'actor': actor,
                'idempotency_key': idempotency_key,
            }
        )
    )


def legacy_sample_return_request_key(idempotency_key: str) -> str:
    """Hash a pre-actor-scoped retry key for legacy receipt lookup only.

    New rows always use :func:`sample_return_request_key`. This legacy digest
    exists solely so a pre-upgrade return record can still be found and then
    replayed only when its stored ``actor`` matches the caller.
    """
    return _sha256_text(f'{SAMPLE_RETURN_VERSION}:key:{idempotency_key}')


def sample_return_request_sha256(
    *,
    sample_id: str,
    pre_revision: str,
    reason: str,
    actor: str,
) -> str:
    """Identify one return decision, including its private reason and actor."""
    return _digest(
        {
            'version': SAMPLE_RETURN_VERSION,
            'sample_id': sample_id,
            'pre_revision': pre_revision,
            'reason': reason,
            'actor': actor,
        }
    )


def new_sample_return_id(parent_sample_id: str, pre_revision: str) -> str:
    """Derive a stable return identity so a retried job cannot fork lineage."""
    return str(uuid5(NAMESPACE_URL, f'{SAMPLE_RETURN_VERSION}:{parent_sample_id}:{pre_revision}'))


def child_sample_id_for_return(return_id: str) -> str:
    """Derive the single child identity a later regeneration task may commit."""
    return str(uuid5(NAMESPACE_URL, f'{SAMPLE_RETURN_VERSION}:child:{return_id}'))


@dataclass(frozen=True)
class GenerationOwnership:
    """The persisted generation result that owns the task's current samples."""

    job_id: str
    request_hash: str
    result_sha256: str
    provider: ProviderConfigBinding


class SampleReturnReceipt(BaseModel):
    """Public, retry-stable receipt. It never contains the private reason."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    return_id: str
    parent_sample_id: str
    root_sample_id: str
    original_task_id: str
    previous_return_id: str | None = None
    sample_status: Literal['rejected'] = 'rejected'
    pre_revision: str
    post_revision: str
    input_manifest_sha256: str
    returned_at: str


class SampleReturnRecord(BaseModel):
    """One immutable row of ``dataset_sample_returns``."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    return_id: str
    request_key: str | None
    request_sha256: str
    parent_sample_id: str
    root_sample_id: str
    original_task_id: str
    previous_return_id: str | None
    generation_job_id: str
    generation_request_hash: str
    generation_result_sha256: str
    pre_revision: str
    post_revision: str
    input_manifest_json: str
    input_manifest_sha256: str
    reason: str
    actor: str
    created_at: str

    def receipt(self) -> SampleReturnReceipt:
        return SampleReturnReceipt(
            return_id=self.return_id,
            parent_sample_id=self.parent_sample_id,
            root_sample_id=self.root_sample_id,
            original_task_id=self.original_task_id,
            previous_return_id=self.previous_return_id,
            pre_revision=self.pre_revision,
            post_revision=self.post_revision,
            input_manifest_sha256=self.input_manifest_sha256,
            returned_at=self.created_at,
        )


def build_return_input_manifest(
    *,
    sample: DatasetSample,
    task: Any,
    snapshot: Any,
    ownership: GenerationOwnership,
    root_sample_id: str,
    original_task_id: str,
    previous_return_id: str | None,
) -> dict[str, Any]:
    """Freeze the identities a later regeneration must reproduce.

    Only digests and stable references are stored. The exact content remains in
    the protected parent sample, the immutable scenario snapshot and the
    persisted generation result, so the manifest can be re-verified without
    copying text into the return record.
    """
    metadata = sample.metadata
    stage_sources = metadata.get('stage_sources')
    template_snapshots: dict[str, str] = {}
    for name, field in (
        ('think', 'think_template_snapshot'),
        ('answer', 'answer_template_snapshot'),
    ):
        value = metadata.get(field)
        if isinstance(value, str):
            template_snapshots[name] = value
    generation_stages = {
        name: {
            'model_id': stage.model_id,
            'prompt_version': stage.prompt_version,
            'parameters_sha256': _digest(stage.parameters),
        }
        for name, stage in sorted(sample.provenance.generation_stages.items())
    }
    task_binding = {
        'task_id': str(getattr(task, 'task_id', '')),
        'scenario_id': str(getattr(task, 'scenario_id', '')),
        'scenario_snapshot_version': getattr(task, 'scenario_snapshot_version', None),
        'graph_scope': getattr(task, 'graph_scope', None),
    }
    scenario_binding = {
        'scenario_id': str(getattr(snapshot, 'scenario_id', '')),
        'snapshot_version': getattr(snapshot, 'snapshot_version', None),
        'snapshot_sha256': _digest(getattr(snapshot, 'data', None)),
    }
    return {
        'schema': SAMPLE_RETURN_MANIFEST_VERSION,
        'sample': {
            'sample_id': sample.sample_id,
            'task_id': sample.task_id,
            'scenario_id': sample.scenario_id,
            'scenario_version': sample.scenario_version,
            'payload_sha256': _digest(sample.model_dump(mode='json')),
            'question_sha256': _sha256_text(sample.question),
            'instruction_sha256': _sha256_text(sample.instruction),
            'scenario_context_sha256': _sha256_text(sample.scenario_context),
            'think_sha256': _sha256_text(sample.think) if sample.think is not None else None,
            'answer_sha256': _sha256_text(sample.answer),
            'evidence_sha256': _digest(
                [reference.model_dump(mode='json') for reference in sample.evidence]
            ),
            'coverage_units': list(sample.coverage_units),
            'provenance_sha256': _digest(sample.provenance.model_dump(mode='json')),
            'graph_version': sample.provenance.graph_version,
            'model_id': sample.provenance.model_id,
            'prompt_version': sample.provenance.prompt_version,
            'generator_version': sample.provenance.generator_version,
            'schema_version': sample.provenance.schema_version,
            'generation_stages': generation_stages,
            'stage_sources_sha256': _digest(stage_sources),
            'template_snapshots_sha256': {
                name: _sha256_text(value) for name, value in sorted(template_snapshots.items())
            },
            'include_think': metadata.get('include_think'),
            'coverage_goals': metadata.get('coverage_goals'),
        },
        'task': task_binding,
        'scenario': scenario_binding,
        'lineage': {
            'root_sample_id': root_sample_id,
            'original_task_id': original_task_id,
            'previous_return_id': previous_return_id,
        },
        'generation': {
            'job_id': ownership.job_id,
            'request_hash': ownership.request_hash,
            'result_sha256': ownership.result_sha256,
        },
        # The non-secret destination that actually produced the parent. A later
        # regeneration must not reuse current credentials against another
        # endpoint, even when the model ID is unchanged.
        'provider': ownership.provider.payload_fields(),
    }


def return_input_manifest_sha256(manifest: dict[str, Any]) -> str:
    return _digest(manifest)


def canonical_return_manifest(manifest: dict[str, Any]) -> str:
    return _canonical_json(manifest)


def freeze_return_manifest(manifest: dict[str, Any]) -> tuple[str, str]:
    """Serialize the manifest once and return ``(json, sha256)`` within bounds."""
    payload = canonical_return_manifest(manifest)
    if len(payload.encode('utf-8')) > SAMPLE_RETURN_MANIFEST_MAX_BYTES:
        raise ValueError('return input manifest exceeds the stored bound')
    return payload, _sha256_text(payload)


class SampleReturnStore:
    """Read and append the immutable return records on the business connection."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    @staticmethod
    def _record(row: sqlite3.Row) -> SampleReturnRecord:
        return SampleReturnRecord(
            return_id=row['return_id'],
            request_key=row['request_key'],
            request_sha256=row['request_sha256'],
            parent_sample_id=row['parent_sample_id'],
            root_sample_id=row['root_sample_id'],
            original_task_id=row['original_task_id'],
            previous_return_id=row['previous_return_id'],
            generation_job_id=row['generation_job_id'],
            generation_request_hash=row['generation_request_hash'],
            generation_result_sha256=row['generation_result_sha256'],
            pre_revision=row['pre_revision'],
            post_revision=row['post_revision'],
            input_manifest_json=row['input_manifest_json'],
            input_manifest_sha256=row['input_manifest_sha256'],
            reason=row['reason'],
            actor=row['actor'],
            created_at=row['created_at'],
        )

    def find_by_request_key(self, request_key: str | None) -> SampleReturnRecord | None:
        if request_key is None:
            return None
        row = self.connection.execute(
            'SELECT * FROM dataset_sample_returns WHERE request_key = ?', (request_key,)
        ).fetchone()
        return self._record(row) if row is not None else None

    def find_by_parent(self, parent_sample_id: str) -> SampleReturnRecord | None:
        row = self.connection.execute(
            'SELECT * FROM dataset_sample_returns WHERE parent_sample_id = ?',
            (parent_sample_id,),
        ).fetchone()
        return self._record(row) if row is not None else None

    def find_by_id(self, return_id: str) -> SampleReturnRecord | None:
        row = self.connection.execute(
            'SELECT * FROM dataset_sample_returns WHERE return_id = ?',
            (return_id,),
        ).fetchone()
        return self._record(row) if row is not None else None

    def find_child(self, return_id: str) -> str | None:
        """Return the one committed child id for a return, if any."""
        row = self.connection.execute(
            'SELECT child_sample_id FROM dataset_sample_return_children WHERE return_id = ?',
            (return_id,),
        ).fetchone()
        return row['child_sample_id'] if row is not None else None

    def find_for_child(self, child_sample_id: str) -> SampleReturnRecord | None:
        """Resolve lineage only through the fenced child table, never metadata."""
        row = self.connection.execute(
            'SELECT returned.* FROM dataset_sample_return_children AS child '
            'JOIN dataset_sample_returns AS returned ON returned.return_id = child.return_id '
            'WHERE child.child_sample_id = ?',
            (child_sample_id,),
        ).fetchone()
        return self._record(row) if row is not None else None

    def insert(self, record: SampleReturnRecord) -> None:
        self.connection.execute(
            'INSERT INTO dataset_sample_returns '
            '(return_id, request_key, request_sha256, parent_sample_id, root_sample_id, '
            'original_task_id, previous_return_id, generation_job_id, '
            'generation_request_hash, generation_result_sha256, pre_revision, post_revision, '
            'input_manifest_json, input_manifest_sha256, reason, actor, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                record.return_id,
                record.request_key,
                record.request_sha256,
                record.parent_sample_id,
                record.root_sample_id,
                record.original_task_id,
                record.previous_return_id,
                record.generation_job_id,
                record.generation_request_hash,
                record.generation_result_sha256,
                record.pre_revision,
                record.post_revision,
                record.input_manifest_json,
                record.input_manifest_sha256,
                record.reason,
                record.actor,
                record.created_at,
            ),
        )

    def record_regenerated_child(self, *, return_id: str, child_sample_id: str) -> None:
        """Bind the one child a later dedicated task committed for this return.

        A retry that deterministically derives the same child for the same
        return is a no-op. The unique ``return_id`` still rejects a second
        distinct child, and the primary key rejects one child bound to two
        returns, so divergent lineage keeps failing.
        """
        if child_sample_id != child_sample_id_for_return(return_id):
            raise ValueError('child sample id does not belong to the return')
        existing = self.connection.execute(
            'SELECT child_sample_id FROM dataset_sample_return_children WHERE return_id = ?',
            (return_id,),
        ).fetchone()
        if existing is not None and existing['child_sample_id'] == child_sample_id:
            return
        self.connection.execute(
            'INSERT INTO dataset_sample_return_children '
            '(child_sample_id, return_id, created_at) VALUES (?, ?, ?)',
            (child_sample_id, return_id, utc_now().isoformat()),
        )


__all__ = [
    'GenerationOwnership',
    'SampleReturnReceipt',
    'SampleReturnRecord',
    'SampleReturnStore',
    'build_return_input_manifest',
    'canonical_return_manifest',
    'child_sample_id_for_return',
    'freeze_return_manifest',
    'legacy_sample_return_request_key',
    'new_sample_return_id',
    'regeneration_idempotency_key',
    'regeneration_task_id',
    'regeneration_task_key',
    'return_input_manifest_sha256',
    'sample_return_request_key',
    'sample_return_request_sha256',
]
