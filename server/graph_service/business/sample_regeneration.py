"""Bounded regeneration of one returned dataset sample.

A return record is the only authority for this path. It freezes the parent
revision, the original generation ownership and a manifest of every input the
child must reproduce. Regeneration therefore never retrieves graph evidence,
never changes the question or source references, and commits at most one
deterministic child through the existing return-child table.

The module is transport free. The API enqueues one dedicated task and the
worker executes it; both revalidate the same manifest before provider work and
again inside the final SQLite write transaction.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationStageProvenance,
    validate_sample,
)
from business_core.documents import EvidenceRef
from pydantic import ValidationError

from graph_service.business.evidence_packages import (
    EVIDENCE_PACKAGE_METADATA_KEYS,
    sample_evidence_package_errors,
)
from graph_service.business.generation import (
    GenerationModelParameters,
    GenerationResult,
    _content_digest,
    _evidence_context,
    _evidence_digest,
    _generation_job_identity_verifiable,
    _generation_job_result_matches_samples,
    _source_key,
    _template_prompt,
    pinned_correction_document_ids,
    sample_correction_dependency_errors,
    sample_correction_document_ids,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.model_admission import content_digest
from graph_service.business.models import DatasetTask, ScenarioSnapshot, TaskStatus, utc_now
from graph_service.business.provenance import verified_stored_episode_reference
from graph_service.business.provider_config import (
    ProviderConfigBinding,
    ProviderConfigError,
    recorded_provider_config,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_LINEAGE_METADATA_KEY,
    SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL,
    SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL,
    SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
    SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL,
    SAMPLE_RETURN_REGENERATION_TASK_TYPE,
    GenerationOwnership,
    SampleReturnRecord,
    SampleReturnStore,
    build_return_input_manifest,
    child_sample_id_for_return,
    freeze_return_manifest,
    regeneration_task_id,
    regeneration_task_key,
)
from graph_service.business.sample_revision import dataset_sample_revision

# Fixed stage labels persisted as job progress. They carry no sample text.
THINK_STAGE: Final = 'regenerating_think'
ANSWER_STAGE: Final = 'regenerating_answer'
RESULT_STOP_REASON: Final = 'regenerated_from_return'
RESULT_COVERAGE_NOTE: Final = (
    'Regenerated one returned sample from its frozen return manifest. This result does not '
    'retrieve new graph evidence, change the question or sources, or assert coverage.'
)

_SCORING_METADATA_KEYS: Final = frozenset(
    {
        'teacher_scoring',
        'preference_source',
        'chosen_completion_id',
        'rejected_completion_id',
        'preference_reviewer',
        'preference_decided_at',
        'preference_reason',
    }
)


class SampleRegenerationError(ValueError):
    """A fixed-message denial on the regeneration path.

    ``detail`` always names one of the public constants in ``sample_returns``;
    it never includes a stored value, source name or provider response.
    """

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class RegenerationStage:
    """One frozen think or answer stage, resolved from persisted provenance."""

    name: str
    model_id: str
    template: str
    template_version: str
    prompt_version: str
    parameters: GenerationModelParameters
    evidence: list[EvidenceRef]

    def prompt(self, sample: DatasetSample, *, think: str | None = None) -> str:
        return _template_prompt(
            self.template,
            sample.question,
            sample.scenario_context,
            _evidence_context(self.evidence),
            think=think,
        )


@dataclass(frozen=True)
class RegenerationPlan:
    """The exact persisted configuration a child regenerates from."""

    model_id: str
    include_think: bool
    think: RegenerationStage | None
    answer: RegenerationStage


@dataclass(frozen=True)
class VerifiedReturn:
    """A return record revalidated against the current parent and sources."""

    record: SampleReturnRecord
    parent: DatasetSample
    task: DatasetTask
    snapshot: ScenarioSnapshot
    ownership: GenerationOwnership
    manifest: dict[str, Any]


def plan_regeneration(
    sample: DatasetSample,
    *,
    expected_model_id: str | None = None,
) -> RegenerationPlan:
    """Resolve the original templates, model and parameters without retrieval.

    The parent metadata snapshots the exact template text, and its stage
    provenance records the prompt version, model id and parameters that produced
    each stage. Every value is recomputed and compared before it is used, so a
    tampered or legacy-incomplete sample fails closed instead of silently
    regenerating with different configuration.
    """

    metadata = sample.metadata
    include_think = metadata.get('include_think')
    if not isinstance(include_think, bool):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    answer_template = metadata.get('answer_template_snapshot')
    answer_template_version = metadata.get('answer_template_version')
    if (
        not isinstance(answer_template, str)
        or not answer_template.strip()
        or not isinstance(answer_template_version, str)
        or not answer_template_version.strip()
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    stages = sample.provenance.generation_stages
    answer_stage = stages.get('answer')
    if answer_stage is None:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    answer = _resolve_stage(
        sample,
        name='answer',
        stage=answer_stage,
        template=answer_template,
        template_version=answer_template_version,
    )
    think: RegenerationStage | None = None
    if include_think:
        think_template = metadata.get('think_template_snapshot')
        think_template_version = metadata.get('think_template_version')
        think_stage = stages.get('think')
        if (
            not isinstance(think_template, str)
            or not think_template.strip()
            or not isinstance(think_template_version, str)
            or not think_template_version.strip()
            or think_stage is None
            or sample.think is None
        ):
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
        think = _resolve_stage(
            sample,
            name='think',
            stage=think_stage,
            template=think_template,
            template_version=think_template_version,
        )
    elif sample.think is not None or 'think' in stages:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    model_id = sample.provenance.model_id
    if any(stage.model_id != model_id for stage in (answer, think) if stage is not None):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    if expected_model_id is not None and model_id != expected_model_id:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    return RegenerationPlan(
        model_id=model_id,
        include_think=include_think,
        think=think,
        answer=answer,
    )


def _resolve_stage(
    sample: DatasetSample,
    *,
    name: str,
    stage: GenerationStageProvenance,
    template: str,
    template_version: str,
) -> RegenerationStage:
    expected_prompt_version = f'{template_version}.{_content_digest(template)}'
    if stage.prompt_version != expected_prompt_version:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    try:
        parameters = GenerationModelParameters.model_validate(stage.parameters)
    except ValidationError as error:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL) from error
    evidence = _stage_evidence(sample, name=name, stage=stage)
    return RegenerationStage(
        name=name,
        model_id=stage.model_id,
        template=template,
        template_version=template_version,
        prompt_version=stage.prompt_version,
        parameters=parameters,
        evidence=evidence,
    )


def _stage_evidence(
    sample: DatasetSample,
    *,
    name: str,
    stage: GenerationStageProvenance,
) -> list[EvidenceRef]:
    """Recover exactly the evidence a persisted stage recorded.

    ``stage_sources`` stores the ordered source keys and a digest of the
    references used for the call. Selecting those keys from the parent's
    unchanged evidence and rechecking the digest reproduces the frozen input
    without querying the graph again.
    """

    stage_sources = sample.metadata.get('stage_sources')
    record = stage_sources.get(name) if isinstance(stage_sources, dict) else None
    if not isinstance(record, dict):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    if record.get('prompt_version') != stage.prompt_version:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    source_keys = record.get('source_keys')
    if not isinstance(source_keys, list) or any(
        not isinstance(source_key, str) or not source_key for source_key in source_keys
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    if len(source_keys) != len(set(source_keys)):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    by_key = {_source_key(reference): reference for reference in sample.evidence}
    if any(source_key not in by_key for source_key in source_keys):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    evidence = [by_key[source_key] for source_key in source_keys]
    if _evidence_digest(evidence) != record.get('source_sha256'):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    return evidence


def verified_generation_ownership(
    queue: SQLiteJobQueue,
    *,
    task_id: str,
    sample_ids: list[str],
) -> GenerationOwnership | None:
    """Re-derive the one verifiable generation owner of a task's samples.

    Returns ``None`` for every unverifiable case instead of raising, so the API
    can map it to its fixed detail while the worker and persistence can fail
    closed without importing HTTP types.
    """

    anchored = [
        job
        for job in queue.list_generation_jobs(task_id)
        if _generation_job_result_matches_samples(job, task_id=task_id, sample_ids=sample_ids)
    ]
    if not anchored or any(not _generation_job_identity_verifiable(job) for job in anchored):
        return None
    request_hashes = {job.request_hash for job in anchored}
    if len(request_hashes) != 1:
        return None
    bindings: list[ProviderConfigBinding] = []
    for job in anchored:
        try:
            bindings.append(recorded_provider_config(job.payload))
        except ProviderConfigError:
            return None
    if len(set(bindings)) != 1:
        return None
    owner = anchored[0]
    if owner.result is None:
        return None
    return GenerationOwnership(
        job_id=str(owner.job_id),
        request_hash=owner.request_hash,
        result_sha256=content_digest(owner.result),
        provider=bindings[0],
    )


def verify_return_for_regeneration(
    *,
    business_repository: BusinessRepository,
    queue: SQLiteJobQueue,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
    return_id: str,
    parent_sample_id: str,
) -> VerifiedReturn:
    """Revalidate the current parent and sources against the frozen manifest.

    The parent must still be the exact ``rejected`` row the return committed,
    the original task and scenario snapshot must still match the manifest, the
    original generation owner must still be verifiable, and every source must
    still be authorized and enabled. Rebuilding the whole manifest and
    comparing its canonical bytes catches any single changed field.
    """

    connection = business_repository._connection
    store = SampleReturnStore(connection)
    record = store.find_by_id(return_id)
    if record is None or record.parent_sample_id != parent_sample_id:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL)
    row = connection.execute(
        'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?',
        (parent_sample_id,),
    ).fetchone()
    if row is None:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    parent = DatasetSample.model_validate_json(row['payload'])
    if (
        parent.sample_id != parent_sample_id
        or parent.status is not DatasetStatus.REJECTED
        or dataset_sample_revision(row['payload'], row['updated_at']) != record.post_revision
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    task_row = connection.execute(
        'SELECT * FROM dataset_tasks WHERE task_id = ?', (record.original_task_id,)
    ).fetchone()
    if task_row is None:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    task = BusinessRepository._task_from_row(task_row)
    snapshot_row = connection.execute(
        'SELECT * FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
        (str(task.scenario_id), task.scenario_snapshot_version),
    ).fetchone()
    if snapshot_row is None:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    snapshot = BusinessRepository._snapshot_from_row(snapshot_row)
    if snapshot.graph_scope != task.graph_scope:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    sample_ids = [
        sample_row['sample_id']
        for sample_row in connection.execute(
            'SELECT sample_id FROM dataset_samples WHERE task_id = ? ORDER BY sample_id',
            (record.original_task_id,),
        ).fetchall()
    ]
    ownership = verified_generation_ownership(
        queue, task_id=record.original_task_id, sample_ids=sample_ids
    )
    if ownership is None:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    normalized = parent.model_copy(update={'status': DatasetStatus.NEEDS_REVIEW})
    manifest = build_return_input_manifest(
        sample=normalized,
        task=task,
        snapshot=snapshot,
        ownership=ownership,
        root_sample_id=record.root_sample_id,
        original_task_id=record.original_task_id,
        previous_return_id=record.previous_return_id,
    )
    try:
        manifest_json, manifest_sha256 = freeze_return_manifest(manifest)
    except ValueError as error:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL) from error
    try:
        stored_manifest = json.loads(record.input_manifest_json)
    except (TypeError, ValueError) as error:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL) from error
    if not isinstance(stored_manifest, dict):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    frozen_provider = _frozen_provider_binding(stored_manifest)
    if frozen_provider != _frozen_provider_binding(manifest):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)
    if (
        manifest_json != record.input_manifest_json
        or manifest_sha256 != record.input_manifest_sha256
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    package_errors = sample_evidence_package_errors(
        connection,
        sample=parent,
        task=task,
        snapshot=snapshot,
    )
    if package_errors:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    _verify_source_identity(
        parent,
        business_repository=business_repository,
        document_store=document_store,
        graph_scope=task.graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    return VerifiedReturn(
        record=record,
        parent=parent,
        task=task,
        snapshot=snapshot,
        ownership=ownership,
        manifest=manifest,
    )


def _frozen_provider_binding(manifest: Mapping[str, Any]) -> ProviderConfigBinding:
    """Read and validate the non-secret provider binding frozen by a return."""

    try:
        return recorded_provider_config(manifest.get('provider'))
    except ProviderConfigError as error:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL) from error


def require_regeneration_provider_binding(
    manifest: Mapping[str, Any], current: ProviderConfigBinding
) -> None:
    """Require the current provider destination to equal the frozen original.

    The return manifest records the endpoint, model and fingerprint of the
    generation owner that produced the parent. Regeneration must not send
    current credentials to a different endpoint even when the model ID is
    unchanged, so a missing, malformed or different binding fails closed before
    admission and again before any provider call.
    """

    frozen = _frozen_provider_binding(manifest)
    if (
        current.base_url != frozen.base_url
        or current.model_id != frozen.model_id
        or current.fingerprint != frozen.fingerprint
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL)


def _verify_source_identity(
    sample: DatasetSample,
    *,
    business_repository: BusinessRepository,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
) -> None:
    """Revalidate every direct and correction source the frozen sample names."""

    document_ids: set[str] = set()
    for reference in sample.evidence:
        if reference.kind == 'scenario_field':
            continue
        if reference.document_id is None:
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
        document = document_store.get(reference.document_id) if document_store is not None else None
        if document is None or getattr(document, 'group_id', None) != graph_scope:
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
        if (
            allowed_corpus_ids is not None
            and getattr(document, 'corpus_id', None) not in allowed_corpus_ids
        ):
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
        if reference.kind in {'episode', 'document_chunk'} and not (
            verified_stored_episode_reference(
                reference,
                document_store=document_store,
                graph_scope=graph_scope,
                allowed_corpus_ids=allowed_corpus_ids,
            )
        ):
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
        document_ids.add(reference.document_id)
    try:
        dependency_errors = sample_correction_dependency_errors(sample, business_repository)
        current_document_ids = sample_correction_document_ids(sample, business_repository)
        pinned_document_ids = pinned_correction_document_ids(sample)
    except ValueError as error:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL) from error
    if dependency_errors:
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
    document_ids.update(current_document_ids)
    if pinned_document_ids:
        document_ids.update(pinned_document_ids)
    for document_id in sorted(document_ids):
        document = document_store.get(document_id) if document_store is not None else None
        if (
            document is None
            or getattr(document, 'group_id', None) != graph_scope
            or getattr(document, 'ingest_status', None) != 'completed'
            or not getattr(document, 'corpus_id', None)
            or (allowed_corpus_ids is not None and document.corpus_id not in allowed_corpus_ids)
        ):
            raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)
    if _disabled_source_document_ids(business_repository._connection, document_ids):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL)


def _disabled_source_document_ids(
    connection: sqlite3.Connection, document_ids: set[str]
) -> set[str]:
    """Read the optional source policy without starting a transaction."""

    if not document_ids:
        return set()
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'source_export_policies'"
    ).fetchone()
    if table is None:
        return set()
    placeholders = ','.join('?' for _ in document_ids)
    rows = connection.execute(
        'SELECT document_id FROM source_export_policies '
        f'WHERE export_enabled = 0 AND document_id IN ({placeholders})',
        tuple(sorted(document_ids)),
    ).fetchall()
    return {row['document_id'] for row in rows}


def build_regenerated_child(
    parent: DatasetSample,
    *,
    record: SampleReturnRecord,
    task_id: str,
    think: str | None,
    answer: str,
    answer_validation: Mapping[str, Any] | None = None,
) -> DatasetSample:
    """Create the deterministic child, preserving every frozen input exactly.

    Question, evidence, coverage units, instruction, scenario context and the
    scenario binding are copied unchanged. Only think/answer content changes;
    the lineage marker names the fenced return, and stale scoring or preference
    artifacts are dropped because they describe the parent's old answer.
    """

    if think is not None and not think.strip():
        raise ValueError('think-generation model returned empty content')
    if not answer.strip():
        raise ValueError('answer-generation model returned empty content')
    metadata = {
        key: value
        for key, value in parent.metadata.items()
        if key not in _SCORING_METADATA_KEYS and key not in EVIDENCE_PACKAGE_METADATA_KEYS
    }
    metadata[SAMPLE_RETURN_LINEAGE_METADATA_KEY] = {
        'return_id': record.return_id,
        'parent_sample_id': parent.sample_id,
        'root_sample_id': record.root_sample_id,
        'original_task_id': record.original_task_id,
    }
    if answer_validation is not None:
        metadata['answer_validation_version'] = answer_validation.get('version')
        metadata['answer_validation'] = dict(answer_validation)
    child = parent.model_copy(
        update={
            'sample_id': child_sample_id_for_return(record.return_id),
            'task_id': task_id,
            'think': think,
            'answer': answer,
            'status': DatasetStatus.NEEDS_REVIEW,
            'completions': [],
            'rubric': None,
            'chosen': None,
            'rejected': None,
            'review_reason': None,
            'metadata': metadata,
        }
    )
    validate_sample(child, require_approved=False)
    return child


def regeneration_result(
    child: DatasetSample,
    *,
    task_id: str,
) -> GenerationResult:
    """Build the stored result that owns exactly the one regenerated child."""

    raw_goals = child.metadata.get('coverage_goals')
    goals = (
        [goal for goal in raw_goals if isinstance(goal, str)] if isinstance(raw_goals, list) else []
    )
    return GenerationResult(
        task_id=task_id,
        sample_ids=[child.sample_id],
        status=TaskStatus.REVIEW,
        question_count=1,
        retrieved_evidence_count=len(child.evidence),
        duplicate_question_count=0,
        unsupported_question_count=0,
        coverage_goals=goals,
        coverage=[],
        uncovered_goals=[],
        stop_reason=RESULT_STOP_REASON,
        coverage_note=RESULT_COVERAGE_NOTE,
        question_generation_call_count=0,
        candidate_attempt_count=0,
        candidate_attempt_limit=0,
    )


def create_regeneration_task(
    connection: sqlite3.Connection,
    *,
    verified: VerifiedReturn,
) -> str:
    """Insert the one dedicated task inside the caller's queue transaction.

    The task id and unique marker are derived from the return, so a replay can
    only find the same row. An existing row must match exactly; anything else
    fails closed. The caller's transaction is never committed here, so a failed
    admission leaves neither a job nor an orphan task.
    """

    task_id = regeneration_task_id(verified.record.return_id)
    now = utc_now().isoformat()
    connection.execute(
        'INSERT INTO dataset_tasks '
        '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, status, '
        'progress, error, idempotency_key, created_at, updated_at) '
        "VALUES (?, ?, ?, ?, ?, 'queued', 0, NULL, ?, ?, ?) "
        'ON CONFLICT(task_id) DO NOTHING',
        (
            task_id,
            SAMPLE_RETURN_REGENERATION_TASK_TYPE,
            str(verified.task.scenario_id),
            verified.task.scenario_snapshot_version,
            verified.task.graph_scope,
            regeneration_task_key(verified.record.return_id),
            now,
            now,
        ),
    )
    row = connection.execute(
        'SELECT task_type, scenario_id, scenario_snapshot_version, graph_scope, '
        'idempotency_key FROM dataset_tasks WHERE task_id = ?',
        (task_id,),
    ).fetchone()
    if (
        row is None
        or row['task_type'] != SAMPLE_RETURN_REGENERATION_TASK_TYPE
        or row['scenario_id'] != str(verified.task.scenario_id)
        or row['scenario_snapshot_version'] != verified.task.scenario_snapshot_version
        or row['graph_scope'] != verified.task.graph_scope
        or row['idempotency_key'] != regeneration_task_key(verified.record.return_id)
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    return task_id


def require_regeneration_task(task: DatasetTask | None, *, return_id: str) -> DatasetTask:
    """Require the dedicated task shape a claimed regeneration job names."""

    if (
        task is None
        or task.task_type != SAMPLE_RETURN_REGENERATION_TASK_TYPE
        or task.idempotency_key != regeneration_task_key(return_id)
        or str(task.task_id) != regeneration_task_id(return_id)
    ):
        raise SampleRegenerationError(SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL)
    return task


__all__ = [
    'ANSWER_STAGE',
    'RegenerationPlan',
    'RegenerationStage',
    'RESULT_COVERAGE_NOTE',
    'RESULT_STOP_REASON',
    'SampleRegenerationError',
    'THINK_STAGE',
    'VerifiedReturn',
    'build_regenerated_child',
    'create_regeneration_task',
    'plan_regeneration',
    'regeneration_result',
    'require_regeneration_provider_binding',
    'require_regeneration_task',
    'verified_generation_ownership',
    'verify_return_for_regeneration',
]
