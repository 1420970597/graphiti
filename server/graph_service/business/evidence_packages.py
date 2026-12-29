"""Versioned immutable evidence-package snapshots for generation inputs.

A generated dataset sample is reproducible only if the exact evidence it was
conditioned on, the scenario snapshot version it used, and the generation
provenance are frozen together. This module defines the versioned,
transport-free contract for those packages, deterministic canonical hashing,
SQLite persistence helpers, and validation against a persisted sample, task
and scenario snapshot. It does not import the HTTP layer, graph client, or
generation service so readers, exports, regeneration and persistence can all
use the same checks.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final
from uuid import NAMESPACE_URL, uuid5

from business_core.datasets import (
    MAX_SAMPLE_EVIDENCE_COUNT,
    DatasetSample,
    GenerationProvenance,
)
from business_core.documents import EvidenceRef
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from graph_service.business.models import ScenarioSnapshot, utc_now

EVIDENCE_PACKAGE_SCHEMA_VERSION: Final = 'evidence-package.v1'
EVIDENCE_PACKAGE_SCHEMA_VERSIONS: Final = frozenset({EVIDENCE_PACKAGE_SCHEMA_VERSION})

EVIDENCE_PACKAGE_METADATA_VERSION_KEY: Final = 'evidence_package_version'
EVIDENCE_PACKAGE_METADATA_ID_KEY: Final = 'evidence_package_id'
EVIDENCE_PACKAGE_METADATA_SHA256_KEY: Final = 'evidence_package_sha256'
EVIDENCE_PACKAGE_METADATA_KEYS: Final = frozenset(
    {
        EVIDENCE_PACKAGE_METADATA_VERSION_KEY,
        EVIDENCE_PACKAGE_METADATA_ID_KEY,
        EVIDENCE_PACKAGE_METADATA_SHA256_KEY,
    }
)

EVIDENCE_PACKAGE_TABLE: Final = 'evidence_packages'

EVIDENCE_PACKAGE_INVALID: Final = 'sample evidence package is invalid'
EVIDENCE_PACKAGE_MISSING: Final = 'sample evidence package is missing'
EVIDENCE_PACKAGE_VERSION_INVALID: Final = (
    'sample evidence package version is unknown or unsupported'
)
EVIDENCE_PACKAGE_REFERENCE_INVALID: Final = 'sample evidence package reference is invalid'
EVIDENCE_PACKAGE_HASH_MISMATCH: Final = 'sample evidence package hash does not match its payload'
EVIDENCE_PACKAGE_BINDING_INVALID: Final = 'sample evidence package does not match its sample'
EVIDENCE_PACKAGE_CONFLICT: Final = 'evidence package conflicts with its persisted snapshot'

_SHA256_PATTERN = r'^[0-9a-f]{64}$'
MAX_EVIDENCE_PACKAGE_BYTES: Final = 9 * 1024 * 1024
MAX_INSTRUCTION_LENGTH: Final = 5_000


class EvidencePackageError(ValueError):
    """A fixed-message evidence-package denial.

    Messages never contain stored evidence text, identifiers or payloads so
    they can be returned through the business API and logs unchanged.
    """


class EvidencePackageIntegrityError(EvidencePackageError):
    """A persisted evidence package failed reload or hash validation."""


class EvidencePackageConflictError(EvidencePackageError):
    """An immutable evidence package id or sample binding was reused."""


def canonical_json(value: Any) -> str:
    """Serialize JSON deterministically with sorted keys and no extra spacing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def content_digest(content: str) -> str:
    """Digest free text using the generation/prompt convention."""
    return hashlib.sha256(content.encode()).hexdigest()


def evidence_digest(evidence: list[EvidenceRef] | tuple[EvidenceRef, ...]) -> str:
    """Digest an ordered evidence list exactly as sample provenance records it."""
    payload = canonical_json([reference.model_dump(mode='json') for reference in evidence])
    return hashlib.sha256(payload.encode()).hexdigest()


def source_key(reference: EvidenceRef) -> str:
    return f'{reference.kind}:{reference.source_id}'


def scenario_snapshot_digest(snapshot: ScenarioSnapshot) -> str:
    """Digest snapshot data using the same canonical form as export manifests."""
    return sha256_text(canonical_json(snapshot.data))


def evidence_package_id(task_id: str, sample_id: str) -> str:
    """Derive the stable package identity bound to one task sample."""
    return str(
        uuid5(
            NAMESPACE_URL,
            f'{EVIDENCE_PACKAGE_SCHEMA_VERSION}:{task_id}:{sample_id}',
        )
    )


def _validate_schema_version(value: str) -> str:
    if value not in EVIDENCE_PACKAGE_SCHEMA_VERSIONS:
        raise ValueError('schema_version is unknown or unsupported')
    return value


def _validate_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError('value must not be blank')
    return value


class EvidencePackageScenarioBinding(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    scenario_id: str = Field(min_length=1, max_length=200)
    snapshot_version: int = Field(ge=1)
    snapshot_id: str = Field(min_length=1, max_length=300)
    template_id: str = Field(min_length=1, max_length=200)
    template_version: int = Field(ge=1)
    graph_scope: str = Field(min_length=1, max_length=200)
    snapshot_sha256: str = Field(pattern=_SHA256_PATTERN)

    @field_validator('snapshot_sha256')
    @classmethod
    def validate_snapshot_sha256(cls, value: str) -> str:
        return value


class EvidencePackage(BaseModel):
    """Immutable versioned snapshot of one sample's generation evidence inputs."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    schema_version: str = EVIDENCE_PACKAGE_SCHEMA_VERSION
    package_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    sample_id: str = Field(min_length=1, max_length=200)
    graph_scope: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    scenario: EvidencePackageScenarioBinding
    scenario_evidence_version: str | None = Field(default=None, max_length=100)
    evidence: list[EvidenceRef] = Field(min_length=1, max_length=MAX_SAMPLE_EVIDENCE_COUNT)
    evidence_sha256: str = Field(pattern=_SHA256_PATTERN)
    graph_evidence_sha256: str = Field(pattern=_SHA256_PATTERN)
    stage_sources_version: str = Field(min_length=1, max_length=100)
    stage_sources: dict[str, Any]
    stage_sources_sha256: str = Field(pattern=_SHA256_PATTERN)
    provenance: GenerationProvenance
    provenance_sha256: str = Field(pattern=_SHA256_PATTERN)
    include_think: bool
    output_mode: str = Field(min_length=1, max_length=100)
    coverage_goals: list[str] = Field(default_factory=list)
    instruction: str = Field(default='', max_length=MAX_INSTRUCTION_LENGTH)
    answer_template_version: str = Field(min_length=1, max_length=100)
    answer_template_sha256: str = Field(pattern=_SHA256_PATTERN)
    think_template_version: str | None = Field(default=None, max_length=100)
    think_template_sha256: str | None = Field(default=None, pattern=_SHA256_PATTERN)

    @field_validator('schema_version')
    @classmethod
    def validate_schema_version(cls, value: str) -> str:
        return _validate_schema_version(value)

    @field_validator('package_id')
    @classmethod
    def validate_package_id(cls, value: str) -> str:
        return _validate_nonblank(value)

    @field_validator('stage_sources_version')
    @classmethod
    def validate_stage_sources_version(cls, value: str) -> str:
        return _validate_nonblank(value)

    @field_validator('answer_template_version')
    @classmethod
    def validate_answer_template_version(cls, value: str) -> str:
        return _validate_nonblank(value)


@dataclass(frozen=True)
class EvidencePackageSnapshot:
    """One canonical package payload and its content hash."""

    package: EvidencePackage
    payload: str
    sha256: str

    def metadata_reference(self) -> dict[str, str]:
        return {
            EVIDENCE_PACKAGE_METADATA_VERSION_KEY: self.package.schema_version,
            EVIDENCE_PACKAGE_METADATA_ID_KEY: self.package.package_id,
            EVIDENCE_PACKAGE_METADATA_SHA256_KEY: self.sha256,
        }


@dataclass(frozen=True)
class EvidencePackageReference:
    schema_version: str
    package_id: str
    sha256: str


def _strict_json_loads(text: str) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)

    try:
        value = json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )
    except EvidencePackageIntegrityError:
        raise
    except (TypeError, ValueError, RecursionError) as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    try:
        text.encode('utf-8')
    except UnicodeEncodeError as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    return value


def package_snapshot(
    package: EvidencePackage, *, schema_version: str = EVIDENCE_PACKAGE_SCHEMA_VERSION
) -> EvidencePackageSnapshot:
    """Build and hash the canonical snapshot for one already validated package."""
    if package.schema_version != schema_version:
        raise EvidencePackageError(EVIDENCE_PACKAGE_VERSION_INVALID)
    payload_value = package.model_dump(mode='json')
    try:
        payload = canonical_json(payload_value)
    except (TypeError, ValueError) as error:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID) from error
    encoded = payload.encode('utf-8')
    if len(encoded) > MAX_EVIDENCE_PACKAGE_BYTES:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    return EvidencePackageSnapshot(
        package=package,
        payload=payload,
        sha256=hashlib.sha256(encoded).hexdigest(),
    )


def _validate_package_internal(package: EvidencePackage) -> None:
    if package.schema_version not in EVIDENCE_PACKAGE_SCHEMA_VERSIONS:
        raise EvidencePackageError(EVIDENCE_PACKAGE_VERSION_INVALID)
    if evidence_digest(package.evidence) != package.evidence_sha256:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    graph_evidence = [
        reference for reference in package.evidence if reference.kind != 'scenario_field'
    ]
    if evidence_digest(graph_evidence) != package.graph_evidence_sha256:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    try:
        stage_sources_digest = sha256_text(canonical_json(package.stage_sources))
        provenance_digest = sha256_text(canonical_json(package.provenance.model_dump(mode='json')))
    except (TypeError, ValueError) as error:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID) from error
    if stage_sources_digest != package.stage_sources_sha256:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    if provenance_digest != package.provenance_sha256:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    if package.scenario.snapshot_id != (
        f'{package.scenario.scenario_id}:{package.scenario.snapshot_version}'
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    if (
        package.scenario.scenario_id != package.scenario_id
        or str(package.scenario.snapshot_version) != package.scenario_version
        or package.scenario.graph_scope != package.graph_scope
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    if package.include_think:
        if not package.think_template_version or not package.think_template_sha256:
            raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    elif package.think_template_version is not None or package.think_template_sha256 is not None:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)


def build_evidence_package(
    *,
    sample: DatasetSample,
    task: Any,
    snapshot: ScenarioSnapshot,
) -> EvidencePackageSnapshot:
    """Create the immutable evidence package for one generated sample.

    New generation always records stage-source provenance, template snapshots
    and a scenario snapshot binding. Builders fail closed instead of persisting
    a package that could not later be verified against the sample.
    """
    metadata = sample.metadata
    graph_scope = metadata.get('graph_scope')
    if (
        not isinstance(graph_scope, str)
        or not graph_scope
        or snapshot.graph_scope is None
        or snapshot.graph_scope != graph_scope
        or snapshot.graph_scope != str(getattr(task, 'graph_scope', ''))
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_BINDING_INVALID)
    task_id = str(getattr(task, 'task_id', ''))
    if (
        not task_id
        or sample.task_id != task_id
        or sample.scenario_id != str(snapshot.scenario_id)
        or sample.scenario_version != str(snapshot.snapshot_version)
        or str(getattr(task, 'scenario_id', '')) != str(snapshot.scenario_id)
        or getattr(task, 'scenario_snapshot_version', None) != snapshot.snapshot_version
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_BINDING_INVALID)
    scenario_id_text = f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    if sample.provenance.scenario_snapshot_id != scenario_id_text:
        raise EvidencePackageError(EVIDENCE_PACKAGE_BINDING_INVALID)

    stage_sources_version = metadata.get('stage_sources_version')
    stage_sources = metadata.get('stage_sources')
    if (
        not isinstance(stage_sources_version, str)
        or not stage_sources_version.strip()
        or not isinstance(stage_sources, Mapping)
        or not all(isinstance(key, str) for key in stage_sources)
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    include_think = metadata.get('include_think')
    if not isinstance(include_think, bool):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    coverage_goals = metadata.get('coverage_goals')
    if not isinstance(coverage_goals, list) or any(
        not isinstance(goal, str) or not goal.strip() for goal in coverage_goals
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)

    evidence = list(sample.evidence)
    if not evidence:
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    graph_evidence = [reference for reference in evidence if reference.kind != 'scenario_field']
    graph_evidence_sha256 = evidence_digest(graph_evidence)
    if sample.provenance.graph_version != f'evidence-sha256:{graph_evidence_sha256}':
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)

    stage_sources_digest = hashlib.sha256(canonical_json(dict(stage_sources)).encode()).hexdigest()
    provenance_sha256 = hashlib.sha256(
        canonical_json(sample.provenance.model_dump(mode='json')).encode()
    ).hexdigest()

    answer_template_version = metadata.get('answer_template_version')
    answer_template_sha256 = metadata.get('answer_template_sha256')
    if (
        not isinstance(answer_template_version, str)
        or not answer_template_version.strip()
        or not isinstance(answer_template_sha256, str)
        or not _is_sha256(answer_template_sha256)
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    if include_think:
        think_template_version = metadata.get('think_template_version')
        think_template_sha256 = metadata.get('think_template_sha256')
        if (
            not isinstance(think_template_version, str)
            or not think_template_version.strip()
            or not isinstance(think_template_sha256, str)
            or not _is_sha256(think_template_sha256)
        ):
            raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
    else:
        think_template_version = metadata.get('think_template_version')
        think_template_sha256 = metadata.get('think_template_sha256')
        if think_template_version is not None and (
            not isinstance(think_template_version, str) or not think_template_version.strip()
        ):
            raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
        if think_template_sha256 is not None and (
            not isinstance(think_template_sha256, str) or not _is_sha256(think_template_sha256)
        ):
            raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)

    scenario_evidence_version = metadata.get('scenario_evidence_version')
    if scenario_evidence_version is not None and (
        not isinstance(scenario_evidence_version, str) or not scenario_evidence_version.strip()
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)

    package = EvidencePackage(
        schema_version=EVIDENCE_PACKAGE_SCHEMA_VERSION,
        package_id=evidence_package_id(task_id, sample.sample_id),
        task_id=task_id,
        sample_id=sample.sample_id,
        graph_scope=graph_scope,
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        scenario=EvidencePackageScenarioBinding(
            scenario_id=str(snapshot.scenario_id),
            snapshot_version=snapshot.snapshot_version,
            snapshot_id=scenario_id_text,
            template_id=str(snapshot.template_id),
            template_version=snapshot.template_version,
            graph_scope=graph_scope,
            snapshot_sha256=scenario_snapshot_digest(snapshot),
        ),
        scenario_evidence_version=scenario_evidence_version,
        evidence=evidence,
        evidence_sha256=evidence_digest(evidence),
        graph_evidence_sha256=graph_evidence_sha256,
        stage_sources_version=stage_sources_version,
        stage_sources=dict(stage_sources),
        stage_sources_sha256=stage_sources_digest,
        provenance=sample.provenance,
        provenance_sha256=provenance_sha256,
        include_think=include_think,
        output_mode=sample.output_mode.value,
        coverage_goals=list(coverage_goals),
        instruction=sample.instruction,
        answer_template_version=answer_template_version,
        answer_template_sha256=answer_template_sha256,
        think_template_version=think_template_version,
        think_template_sha256=think_template_sha256,
    )
    _validate_package_internal(package)
    return package_snapshot(package)


def attach_evidence_package(
    sample: DatasetSample, snapshot: EvidencePackageSnapshot
) -> DatasetSample:
    """Attach the package reference to a sample without changing its package digest."""
    metadata = {
        **sample.metadata,
        **snapshot.metadata_reference(),
    }
    return sample.model_copy(update={'metadata': metadata})


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in '0123456789abcdef' for character in value)
    )


def read_evidence_package_reference(sample: DatasetSample) -> EvidencePackageReference | None:
    """Read and validate the metadata marker naming a sample's package.

    A legacy sample with none of the three markers returns ``None``. Partial,
    unknown-version or malformed markers fail closed.
    """
    metadata = sample.metadata
    present = sorted(key for key in EVIDENCE_PACKAGE_METADATA_KEYS if key in metadata)
    if not present:
        return None
    if len(present) != len(EVIDENCE_PACKAGE_METADATA_KEYS):
        raise EvidencePackageError(EVIDENCE_PACKAGE_REFERENCE_INVALID)
    schema_version = metadata.get(EVIDENCE_PACKAGE_METADATA_VERSION_KEY)
    package_id = metadata.get(EVIDENCE_PACKAGE_METADATA_ID_KEY)
    sha256 = metadata.get(EVIDENCE_PACKAGE_METADATA_SHA256_KEY)
    if (
        not isinstance(schema_version, str)
        or schema_version not in EVIDENCE_PACKAGE_SCHEMA_VERSIONS
    ):
        raise EvidencePackageError(EVIDENCE_PACKAGE_VERSION_INVALID)
    if not isinstance(package_id, str) or not package_id.strip():
        raise EvidencePackageError(EVIDENCE_PACKAGE_REFERENCE_INVALID)
    if not _is_sha256(sha256):
        raise EvidencePackageError(EVIDENCE_PACKAGE_REFERENCE_INVALID)
    return EvidencePackageReference(
        schema_version=schema_version,
        package_id=package_id,
        sha256=sha256,
    )


def validate_evidence_package(
    package: EvidencePackage,
    *,
    sample: DatasetSample,
    task: Any,
    snapshot: ScenarioSnapshot,
) -> list[str]:
    """Check a package against its sample, task and immutable scenario snapshot.

    Returns bounded, fixed error strings; an empty list means the package is
    internally hash-valid and exactly matches the sample generation inputs.
    """
    errors: list[str] = []
    try:
        _validate_package_internal(package)
    except (EvidencePackageError, ValidationError):
        return [EVIDENCE_PACKAGE_INVALID]
    metadata = sample.metadata
    expected_task_id = str(getattr(task, 'task_id', ''))
    expected_scenario_id = str(snapshot.scenario_id)
    expected_scenario_version = str(snapshot.snapshot_version)
    expected_snapshot_id = f'{expected_scenario_id}:{expected_scenario_version}'
    expected_graph_scope = metadata.get('graph_scope')
    if (
        package.package_id != evidence_package_id(expected_task_id, sample.sample_id)
        or package.task_id != expected_task_id
        or package.sample_id != sample.sample_id
        or package.graph_scope != expected_graph_scope
        or package.graph_scope != str(getattr(task, 'graph_scope', ''))
        or package.graph_scope != snapshot.graph_scope
        or package.scenario_id != expected_scenario_id
        or package.scenario_version != expected_scenario_version
        or sample.task_id != expected_task_id
        or sample.scenario_id != expected_scenario_id
        or sample.scenario_version != expected_scenario_version
        or sample.provenance.scenario_snapshot_id != expected_snapshot_id
        or str(getattr(task, 'scenario_id', '')) != expected_scenario_id
        or getattr(task, 'scenario_snapshot_version', None) != snapshot.snapshot_version
    ):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if snapshot.graph_scope is None:
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    else:
        try:
            expected_scenario = EvidencePackageScenarioBinding(
                scenario_id=expected_scenario_id,
                snapshot_version=snapshot.snapshot_version,
                snapshot_id=expected_snapshot_id,
                template_id=str(snapshot.template_id),
                template_version=snapshot.template_version,
                graph_scope=snapshot.graph_scope,
                snapshot_sha256=scenario_snapshot_digest(snapshot),
            )
        except (ValidationError, ValueError):
            errors.append(EVIDENCE_PACKAGE_INVALID)
        else:
            if package.scenario != expected_scenario:
                errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.evidence != sample.evidence:
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.evidence_sha256 != evidence_digest(sample.evidence):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    graph_evidence = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    graph_digest = evidence_digest(graph_evidence)
    if (
        package.graph_evidence_sha256 != graph_digest
        or sample.provenance.graph_version != f'evidence-sha256:{graph_digest}'
    ):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if (
        package.provenance != sample.provenance
        or package.provenance_sha256
        != hashlib.sha256(
            canonical_json(sample.provenance.model_dump(mode='json')).encode()
        ).hexdigest()
    ):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.scenario_evidence_version != metadata.get('scenario_evidence_version'):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.stage_sources_version != metadata.get('stage_sources_version'):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    sample_stage_sources = metadata.get('stage_sources')
    if not isinstance(sample_stage_sources, Mapping):
        errors.append(EVIDENCE_PACKAGE_INVALID)
    else:
        try:
            stage_digest = hashlib.sha256(
                canonical_json(dict(sample_stage_sources)).encode()
            ).hexdigest()
        except (TypeError, ValueError):
            errors.append(EVIDENCE_PACKAGE_INVALID)
        else:
            if (
                package.stage_sources != dict(sample_stage_sources)
                or package.stage_sources_sha256 != stage_digest
                or package.stage_sources_sha256
                != hashlib.sha256(canonical_json(package.stage_sources).encode()).hexdigest()
            ):
                errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if (
        package.include_think != metadata.get('include_think')
        or package.include_think != ('think' in sample.provenance.generation_stages)
        or package.output_mode != sample.output_mode.value
        or package.coverage_goals != metadata.get('coverage_goals')
        or package.instruction != sample.instruction
    ):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.answer_template_version != metadata.get(
        'answer_template_version'
    ) or package.answer_template_sha256 != metadata.get('answer_template_sha256'):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    if package.include_think:
        if package.think_template_version != metadata.get(
            'think_template_version'
        ) or package.think_template_sha256 != metadata.get('think_template_sha256'):
            errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    elif package.think_template_version != metadata.get(
        'think_template_version'
    ) or package.think_template_sha256 != metadata.get('think_template_sha256'):
        errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)

    reference: EvidencePackageReference | None = None
    try:
        reference = read_evidence_package_reference(sample)
    except EvidencePackageError as error:
        errors.append(str(error))
    if reference is not None:
        try:
            expected_package_sha = package_snapshot(package).sha256
        except EvidencePackageError:
            errors.append(EVIDENCE_PACKAGE_INVALID)
        else:
            if (
                reference.schema_version != package.schema_version
                or reference.package_id != package.package_id
                or reference.sha256 != expected_package_sha
            ):
                errors.append(EVIDENCE_PACKAGE_BINDING_INVALID)
    return sorted(set(errors))[:20]


def sample_evidence_package_errors(
    connection: sqlite3.Connection,
    *,
    sample: DatasetSample,
    task: Any,
    snapshot: ScenarioSnapshot,
) -> list[str]:
    """Return package/reload errors for one sample using its persisted package.

    Legacy rows with neither metadata markers nor a stored package remain
    compatible (empty list), including rows that predate versioned stage
    sources and therefore have neither stage-source marker. Any other stored
    package must be hash-valid and match the sample's markers, current task
    and immutable scenario snapshot.
    """
    metadata = sample.metadata
    if 'stage_sources' not in metadata and 'stage_sources_version' not in metadata:
        return []
    try:
        reference = read_evidence_package_reference(sample)
        stored = EvidencePackageStore(connection).get_for_sample(sample.sample_id)
    except EvidencePackageError as error:
        return [str(error)]
    if stored is None:
        return [] if reference is None else [EVIDENCE_PACKAGE_MISSING]
    if reference is None:
        return [EVIDENCE_PACKAGE_MISSING]
    if (
        reference.schema_version != stored.package.schema_version
        or reference.package_id != stored.package.package_id
        or reference.sha256 != stored.sha256
    ):
        return [EVIDENCE_PACKAGE_REFERENCE_INVALID]
    return validate_evidence_package_snapshot(
        stored,
        sample=sample,
        task=task,
        scenario_snapshot=snapshot,
    )


def validate_evidence_package_snapshot(
    snapshot: EvidencePackageSnapshot,
    *,
    sample: DatasetSample,
    task: Any,
    scenario_snapshot: ScenarioSnapshot,
) -> list[str]:
    """Validate a saved snapshot payload and its package binding together."""
    errors: list[str] = []
    if not _is_sha256(snapshot.sha256):
        return [EVIDENCE_PACKAGE_HASH_MISMATCH]
    try:
        expected = package_snapshot(snapshot.package)
    except (EvidencePackageError, ValidationError):
        return [EVIDENCE_PACKAGE_INVALID]
    if (
        snapshot.sha256 != expected.sha256
        or snapshot.payload != expected.payload
        or snapshot.sha256 != sha256_text(snapshot.payload)
    ):
        errors.append(EVIDENCE_PACKAGE_HASH_MISMATCH)
    errors.extend(
        validate_evidence_package(
            snapshot.package,
            sample=sample,
            task=task,
            snapshot=scenario_snapshot,
        )
    )
    return sorted(set(errors))[:20]


def decode_evidence_package(
    payload: str,
    *,
    expected_sha256: str | None = None,
    schema_version: str | None = None,
) -> EvidencePackageSnapshot:
    """Decode one canonical package payload and verify its content hash.

    This is the reload boundary: malformed JSON, duplicate keys, non-finite
    numbers, unknown versions, non-canonical bytes and hash mismatches all
    raise a fixed ``EvidencePackageIntegrityError``.
    """
    if not isinstance(payload, str):
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
    try:
        encoded = payload.encode('utf-8')
    except UnicodeEncodeError as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    if len(encoded) > MAX_EVIDENCE_PACKAGE_BYTES:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
    digest = hashlib.sha256(encoded).hexdigest()
    if expected_sha256 is not None and (
        not _is_sha256(expected_sha256) or digest != expected_sha256
    ):
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_HASH_MISMATCH)
    value = _strict_json_loads(payload)
    if not isinstance(value, dict):
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
    if schema_version is not None and value.get('schema_version') != schema_version:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_VERSION_INVALID)
    try:
        package = EvidencePackage.model_validate(value)
    except ValidationError as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    try:
        canonical = canonical_json(package.model_dump(mode='json'))
    except (TypeError, ValueError) as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    if canonical != payload:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
    try:
        _validate_package_internal(package)
    except EvidencePackageError as error:
        raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
    return EvidencePackageSnapshot(package=package, payload=payload, sha256=digest)


def evidence_package_store(connection: sqlite3.Connection) -> EvidencePackageStore:
    return EvidencePackageStore(connection)


class EvidencePackageStore:
    """SQLite persistence and hash-validated reload for immutable packages."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def _table_exists(self) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (EVIDENCE_PACKAGE_TABLE,),
            ).fetchone()
            is not None
        )

    def insert(self, snapshot: EvidencePackageSnapshot, *, created_at: str | None = None) -> None:
        if not self._table_exists():
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_TABLE + ' is unavailable')
        if not isinstance(snapshot, EvidencePackageSnapshot):
            raise EvidencePackageError(EVIDENCE_PACKAGE_INVALID)
        try:
            _validate_package_internal(snapshot.package)
            expected = package_snapshot(snapshot.package)
        except (EvidencePackageError, ValidationError) as error:
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
        if (
            snapshot.payload != expected.payload
            or snapshot.sha256 != expected.sha256
            or snapshot.sha256 != sha256_text(snapshot.payload)
        ):
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_HASH_MISMATCH)
        existing = self.get(snapshot.package.package_id)
        if existing is not None:
            if (
                existing.payload != snapshot.payload
                or existing.sha256 != snapshot.sha256
                or existing.package.sample_id != snapshot.package.sample_id
            ):
                raise EvidencePackageConflictError(EVIDENCE_PACKAGE_CONFLICT)
            return
        by_sample = self.get_for_sample(snapshot.package.sample_id)
        if by_sample is not None and by_sample.package.package_id != snapshot.package.package_id:
            raise EvidencePackageConflictError(EVIDENCE_PACKAGE_CONFLICT)
        if created_at is None:
            created_at = utc_now().isoformat()
        self.connection.execute(
            'INSERT INTO evidence_packages '
            '(package_id, schema_version, task_id, sample_id, sha256, payload, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                snapshot.package.package_id,
                snapshot.package.schema_version,
                snapshot.package.task_id,
                snapshot.package.sample_id,
                snapshot.sha256,
                snapshot.payload,
                created_at,
            ),
        )
        stored = self.get(snapshot.package.package_id)
        if stored is None or stored.payload != snapshot.payload or stored.sha256 != snapshot.sha256:
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)

    @staticmethod
    def _from_row(row: sqlite3.Row | Any) -> EvidencePackageSnapshot:
        try:
            payload = row['payload']
            expected_sha256 = row['sha256']
            stored_schema = row['schema_version']
            package_id = row['package_id']
            task_id = row['task_id']
            sample_id = row['sample_id']
        except (KeyError, IndexError, TypeError) as error:
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID) from error
        if not isinstance(stored_schema, str):
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
        snapshot = decode_evidence_package(
            payload,
            expected_sha256=expected_sha256,
            schema_version=stored_schema,
        )
        package = snapshot.package
        if (
            package.package_id != package_id
            or package.task_id != task_id
            or package.sample_id != sample_id
            or package.schema_version != stored_schema
        ):
            raise EvidencePackageIntegrityError(EVIDENCE_PACKAGE_INVALID)
        return snapshot

    def get(self, package_id: str) -> EvidencePackageSnapshot | None:
        if not self._table_exists():
            return None
        row = self.connection.execute(
            'SELECT package_id, schema_version, task_id, sample_id, sha256, payload, created_at '
            'FROM evidence_packages WHERE package_id = ?',
            (package_id,),
        ).fetchone()
        return None if row is None else self._from_row(row)

    def get_for_sample(self, sample_id: str) -> EvidencePackageSnapshot | None:
        if not self._table_exists():
            return None
        row = self.connection.execute(
            'SELECT package_id, schema_version, task_id, sample_id, sha256, payload, created_at '
            'FROM evidence_packages WHERE sample_id = ?',
            (sample_id,),
        ).fetchone()
        return None if row is None else self._from_row(row)

    def list_for_task(self, task_id: str) -> list[EvidencePackageSnapshot]:
        if not self._table_exists():
            return []
        rows = self.connection.execute(
            'SELECT package_id, schema_version, task_id, sample_id, sha256, payload, created_at '
            'FROM evidence_packages WHERE task_id = ? ORDER BY sample_id, package_id',
            (task_id,),
        ).fetchall()
        return [self._from_row(row) for row in rows]


__all__ = [
    'EVIDENCE_PACKAGE_BINDING_INVALID',
    'EVIDENCE_PACKAGE_CONFLICT',
    'EVIDENCE_PACKAGE_HASH_MISMATCH',
    'EVIDENCE_PACKAGE_INVALID',
    'EVIDENCE_PACKAGE_METADATA_ID_KEY',
    'EVIDENCE_PACKAGE_METADATA_KEYS',
    'EVIDENCE_PACKAGE_METADATA_SHA256_KEY',
    'EVIDENCE_PACKAGE_METADATA_VERSION_KEY',
    'EVIDENCE_PACKAGE_MISSING',
    'EVIDENCE_PACKAGE_REFERENCE_INVALID',
    'EVIDENCE_PACKAGE_SCHEMA_VERSION',
    'EVIDENCE_PACKAGE_SCHEMA_VERSIONS',
    'EVIDENCE_PACKAGE_TABLE',
    'EVIDENCE_PACKAGE_VERSION_INVALID',
    'EvidencePackage',
    'EvidencePackageConflictError',
    'EvidencePackageError',
    'EvidencePackageIntegrityError',
    'EvidencePackageReference',
    'EvidencePackageScenarioBinding',
    'EvidencePackageSnapshot',
    'EvidencePackageStore',
    'attach_evidence_package',
    'build_evidence_package',
    'canonical_json',
    'content_digest',
    'decode_evidence_package',
    'evidence_digest',
    'evidence_package_id',
    'evidence_package_store',
    'package_snapshot',
    'read_evidence_package_reference',
    'sample_evidence_package_errors',
    'scenario_snapshot_digest',
    'sha256_text',
    'source_key',
    'validate_evidence_package',
    'validate_evidence_package_snapshot',
]
