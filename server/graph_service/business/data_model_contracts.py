"""Canonical data-model contract registry and legacy payload migration helpers.

TODO 1.2 established the base data models across several modules and tables.
This module records the canonical contract for each required entity and offers
projection helpers that upgrade existing persisted JSON payloads into the newer
immutable versioned models without changing the stored schema or rewriting
existing rows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from business_core.data_models import (
    COMPLETION_SCHEMA_VERSION,
    CORPUS_SCHEMA_VERSION,
    DATASET_JOB_SCHEMA_VERSION,
    PREFERENCE_PAIR_SCHEMA_VERSION,
    QUESTION_SCHEMA_VERSION,
    Completion,
    Corpus,
    DatasetJob,
    PreferencePair,
    Question,
)
from business_core.datasets import (
    DPO_PREFERENCE_SOURCE,
    DatasetSample,
    RewardScore,
    Rubric,
    grpo_prompt_text,
)
from business_core.documents import DocumentChunk, EvidenceRef

from graph_service.business.document_store import DocumentResponse
from graph_service.business.exports import DatasetExportManifest
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstance,
    ScenarioSnapshot,
    ScenarioTemplate,
)
from graph_service.business.scenario_schema import SCENARIO_TEMPLATE_SCHEMA_VERSION

DATA_MODEL_CONTRACT_VERSION = 'business-data-model-contracts.v1'
DOCUMENT_CONTRACT_VERSION = 'document.v1'
DOCUMENT_CHUNK_CONTRACT_VERSION = 'document-chunk.v1'
EVIDENCE_REF_CONTRACT_VERSION = 'evidence-ref.v1'
SCENARIO_INSTANCE_CONTRACT_VERSION = 'scenario.instance.v1'
SCENARIO_SNAPSHOT_CONTRACT_VERSION = 'scenario.snapshot.v1'
RUBRIC_CONTRACT_VERSION = 'rubric.v1'
REWARD_CONTRACT_VERSION = 'reward.v1'
DATASET_EXPORT_CONTRACT_VERSION = 'dataset-export.v1'


@dataclass(frozen=True)
class DataModelContract:
    name: str
    schema_version: str
    model: str
    storage: str
    versioning: str
    immutability: str


DATA_MODEL_CONTRACTS: tuple[DataModelContract, ...] = (
    DataModelContract(
        name='Corpus',
        schema_version=CORPUS_SCHEMA_VERSION,
        model='business_core.data_models.Corpus',
        storage='business_corpora (business.db)',
        versioning='Explicit integer version per corpus_id; unique (corpus_id, version).',
        immutability='Frozen DTO; UPDATE/DELETE rejected by immutable_business_corpora triggers.',
    ),
    DataModelContract(
        name='Document',
        schema_version=DOCUMENT_CONTRACT_VERSION,
        model='business_core.documents.DocumentManifest / DocumentResponse',
        storage='business_documents JSON payload (business.db), original file on local storage',
        versioning='Parser/chunking strategy versions plus immutable source blocks and chunks.',
        immutability='Frozen manifest/response DTOs; parser/enrichment writes replace validated state.',
    ),
    DataModelContract(
        name='DocumentChunk',
        schema_version=DOCUMENT_CHUNK_CONTRACT_VERSION,
        model='business_core.documents.DocumentChunk',
        storage='Embedded in DocumentResponse.chunks JSON payload',
        versioning='Stable chunk_id plus parser_version and chunking_strategy_version.',
        immutability='Frozen DTO with content digest and immutable source locators.',
    ),
    DataModelContract(
        name='EvidenceRef',
        schema_version=EVIDENCE_REF_CONTRACT_VERSION,
        model='business_core.documents.EvidenceRef',
        storage='Embedded in dataset sample payloads and graph provenance',
        versioning='Document/chunk/parser/chunking versions carried on the reference.',
        immutability='Frozen DTO validated independently of the referencing object.',
    ),
    DataModelContract(
        name='ScenarioTemplate',
        schema_version=SCENARIO_TEMPLATE_SCHEMA_VERSION,
        model='graph_service.business.models.ScenarioTemplate',
        storage='scenario_templates (template_id, version)',
        versioning='Explicit version per template_id; edits create a new version row.',
        immutability='Frozen DTO; version content changed only by inserting a new version.',
    ),
    DataModelContract(
        name='ScenarioInstance',
        schema_version=SCENARIO_INSTANCE_CONTRACT_VERSION,
        model='graph_service.business.models.ScenarioInstance',
        storage='scenario_snapshots with input_parameters/overrides/instantiation_diff',
        versioning='Snapshot version per scenario_id; pinned template version retained.',
        immutability='Frozen DTO backed by immutable scenario_snapshots triggers.',
    ),
    DataModelContract(
        name='ScenarioSnapshot',
        schema_version=SCENARIO_TEMPLATE_SCHEMA_VERSION,
        model='graph_service.business.models.ScenarioSnapshot',
        storage='scenario_snapshots (scenario_id, snapshot_version)',
        versioning='Monotonic snapshot_version with pinned template version and graph_scope.',
        immutability='Frozen DTO; UPDATE/DELETE rejected by immutable_scenario_snapshots triggers.',
    ),
    DataModelContract(
        name='DatasetJob',
        schema_version=DATASET_JOB_SCHEMA_VERSION,
        model='business_core.data_models.DatasetJob',
        storage='dataset_tasks (task queue details in business_jobs)',
        versioning='dataset-job.v1 immutable task DTO projected over legacy task payloads.',
        immutability='Frozen DTO; task identity/payload rows are not overwritten by queue state.',
    ),
    DataModelContract(
        name='Question',
        schema_version=QUESTION_SCHEMA_VERSION,
        model='business_core.data_models.Question',
        storage='Embedded in dataset_samples JSON payload (question metadata)',
        versioning='question.v1 with scenario/decision-chain/evidence version bindings.',
        immutability='Frozen DTO; sample revision updates create review revisions, not silent edits.',
    ),
    DataModelContract(
        name='Completion',
        schema_version=COMPLETION_SCHEMA_VERSION,
        model='business_core.data_models.Completion / CandidateCompletion',
        storage='Embedded in dataset_samples fields (answer/think/completions/conversation)',
        versioning='completion.v1 plus per-turn provenance and rubric/reward references.',
        immutability='Frozen DTOs; review state changes are explicit sample status transitions.',
    ),
    DataModelContract(
        name='Rubric',
        schema_version=RUBRIC_CONTRACT_VERSION,
        model='business_core.datasets.Rubric',
        storage='Embedded in dataset sample payload; chain rubric table is TODO 7.9',
        versioning='Explicit version (and optional rubric_id/rubric_hash) on the rubric object.',
        immutability='Frozen DTO; rubric hashes bind exported metadata to definition.',
    ),
    DataModelContract(
        name='Reward',
        schema_version=REWARD_CONTRACT_VERSION,
        model='business_core.datasets.RewardScore',
        storage='Embedded in dataset sample completions (and GRPO export rows)',
        versioning='reward_model_version, rubric id/version/hash and teacher scoring metadata.',
        immutability='Frozen DTO; invalid/absent rewards are explicit reward_status states.',
    ),
    DataModelContract(
        name='PreferencePair',
        schema_version=PREFERENCE_PAIR_SCHEMA_VERSION,
        model='business_core.data_models.PreferencePair',
        storage='Projection of dataset_samples chosen/rejected plus DPO review metadata',
        versioning='preference-pair.v1 with chosen/rejected completion ids and source.',
        immutability='Frozen DTO; human/teacher preference provenance is mandatory.',
    ),
    DataModelContract(
        name='DatasetExport',
        schema_version=DATASET_EXPORT_CONTRACT_VERSION,
        model='graph_service.business.exports.DatasetExportManifest',
        storage='dataset_exports (export_id, manifest payload, artifact content BLOB)',
        versioning='Manifest records format schema_version, code_version and content SHA-256.',
        immutability='Frozen manifest DTO; archive/revocation transitions are explicit fields.',
    ),
)

DATA_MODEL_CONTRACTS_BY_NAME = {contract.name: contract for contract in DATA_MODEL_CONTRACTS}


def get_data_model_contract(name: str) -> DataModelContract:
    try:
        return DATA_MODEL_CONTRACTS_BY_NAME[name]
    except KeyError as error:
        raise KeyError(f'unknown data model contract: {name}') from error


def migrate_dataset_job_payload(
    payload: Mapping[str, Any] | DatasetTask,
) -> DatasetJob:
    """Project a legacy ``dataset_tasks`` row/DTO into ``DatasetJob``."""

    return DatasetJob.from_task(payload)


def _validated_sample_payload(payload: Mapping[str, Any]) -> DatasetSample:
    return DatasetSample.model_validate(dict(payload))


def migrate_question_payload(payload: Mapping[str, Any]) -> Question:
    """Project an existing dataset sample payload into a canonical Question."""

    sample = _validated_sample_payload(payload)
    return Question.from_sample_payload(sample.model_dump(mode='python'))


def migrate_completion_payload(
    payload: Mapping[str, Any], *, completion_id: str | None = None
) -> Completion:
    """Project an existing dataset sample payload into a canonical Completion."""

    sample = _validated_sample_payload(payload)
    return Completion.from_sample_payload(
        sample.model_dump(mode='python'), completion_id=completion_id
    )


def migrate_preference_pair_payload(payload: Mapping[str, Any]) -> PreferencePair:
    """Project a stored DPO sample payload into a canonical PreferencePair.

    Legacy samples without ``chosen``/``rejected`` or the required human-review
    metadata fail closed instead of inventing preference provenance.
    """

    sample = _validated_sample_payload(payload)
    if not sample.chosen or not sample.rejected:
        raise ValueError('preference pair payload requires chosen and rejected values')
    metadata = dict(sample.metadata)
    source = metadata.get('preference_source')
    chosen_id = metadata.get('chosen_completion_id')
    rejected_id = metadata.get('rejected_completion_id')
    reviewer = metadata.get('preference_reviewer')
    reason = metadata.get('preference_reason')
    if source != DPO_PREFERENCE_SOURCE:
        raise ValueError(
            f'preference pair payload requires preference_source {DPO_PREFERENCE_SOURCE}'
        )
    if not all(isinstance(value, str) and value.strip() for value in (chosen_id, rejected_id)):
        raise ValueError('preference pair payload requires chosen/rejected completion ids')
    if not all(isinstance(value, str) and value.strip() for value in (reviewer, reason)):
        raise ValueError('preference pair payload requires reviewer and reason metadata')
    teacher_model_version = None
    for completion in sample.completions:
        if completion.completion_id in {chosen_id, rejected_id} and completion.reward is not None:
            teacher_model_version = completion.reward.reward_model_version
            break
    return PreferencePair.model_validate(
        {
            'preference_pair_id': metadata.get('preference_pair_id')
            or f'{sample.sample_id}:preference',
            'sample_id': sample.sample_id,
            'question_id': sample.sample_id,
            'prompt': grpo_prompt_text(sample),
            'prompt_id': sample.sample_id,
            'chosen': sample.chosen,
            'rejected': sample.rejected,
            'chosen_completion_id': chosen_id,
            'rejected_completion_id': rejected_id,
            'scenario_id': sample.scenario_id,
            'scenario_version': sample.scenario_version,
            'preference_source': source,
            'reason': reason,
            'reviewer': reviewer,
            'teacher_model_version': teacher_model_version,
            'review_status': sample.status,
            'metadata': metadata,
        }
    )


_LEGACY_MIGRATORS: dict[str, Callable[[Mapping[str, Any]], Any]] = {
    'Corpus': Corpus.model_validate,
    'DatasetJob': migrate_dataset_job_payload,
    'Question': migrate_question_payload,
    'Completion': migrate_completion_payload,
    'PreferencePair': migrate_preference_pair_payload,
    'Rubric': Rubric.model_validate,
    'Reward': RewardScore.model_validate,
    'EvidenceRef': EvidenceRef.model_validate,
    'DocumentChunk': DocumentChunk.model_validate,
    'ScenarioSnapshot': ScenarioSnapshot.model_validate,
    'ScenarioTemplate': ScenarioTemplate.model_validate,
    'ScenarioInstance': ScenarioInstance.model_validate,
    'DatasetExport': DatasetExportManifest.model_validate,
}


def migrate_legacy_model_payload(model_name: str, payload: Mapping[str, Any]) -> Any:
    """Validate/migrate a persisted model payload using its registered contract."""

    if model_name == 'Document':
        data = {
            field: payload[field] for field in DocumentResponse.model_fields if field in payload
        }
        return DocumentResponse.model_validate(data)
    try:
        migrator = _LEGACY_MIGRATORS[model_name]
    except KeyError as error:
        raise KeyError(f'unknown data model contract: {model_name}') from error
    return migrator(payload)


__all__ = [
    'DATA_MODEL_CONTRACTS',
    'DATA_MODEL_CONTRACTS_BY_NAME',
    'DATA_MODEL_CONTRACT_VERSION',
    'DATASET_EXPORT_CONTRACT_VERSION',
    'DOCUMENT_CHUNK_CONTRACT_VERSION',
    'DOCUMENT_CONTRACT_VERSION',
    'EVIDENCE_REF_CONTRACT_VERSION',
    'REWARD_CONTRACT_VERSION',
    'RUBRIC_CONTRACT_VERSION',
    'SCENARIO_INSTANCE_CONTRACT_VERSION',
    'SCENARIO_SNAPSHOT_CONTRACT_VERSION',
    'DataModelContract',
    'get_data_model_contract',
    'migrate_completion_payload',
    'migrate_dataset_job_payload',
    'migrate_legacy_model_payload',
    'migrate_preference_pair_payload',
    'migrate_question_payload',
]
