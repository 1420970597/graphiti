"""Read-only source, usage and deletion-status disclosure across governed resources.

The service exposes the declarations already stored for documents, scenarios,
graph scopes and dataset exports together with the lifecycle state that is
actually tracked for each resource. It is intentionally read-only: it never
creates policy or deletion-intake tables, never executes deletion and never
returns reasons, actor identities, stored file paths, content or other
sensitive fields.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from graph_service.business.document_integrity import DocumentIntegrityError
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.exports import DatasetExportManifest, DatasetExportRepository
from graph_service.business.models import TemplateStatus, utc_now
from graph_service.business.repository import BusinessRepository
from graph_service.business.source_deletion import (
    current_source_snapshot,
    read_document_deletion_request,
)

GovernanceResourceType = Literal['document', 'scenario', 'graph_scope', 'export']
GovernanceDeletionStatus = Literal[
    'none',
    'pending_review',
    'active',
    'expired',
    'revoked',
    'not_tracked',
]
SCENARIO_TEMPLATE_READ_ROLES = frozenset(
    {'data_admin', 'data_preparer', 'reviewer', 'system_admin'}
)
SCENARIO_SNAPSHOT_READ_ROLES = frozenset({'data_admin', 'data_preparer', 'system_admin'})
GOVERNANCE_RESOURCE_TYPES: tuple[GovernanceResourceType, ...] = (
    'document',
    'scenario',
    'graph_scope',
    'export',
)
GOVERNANCE_DOCUMENT_CONFLICT_ERROR = 'stored document is inconsistent'
SCENARIO_SOURCE_SAFE_FIELDS: tuple[str, ...] = (
    'url',
    'license',
    'usage_note',
    'source_reference',
)
EXPORT_SOURCE_DOCUMENT_VERSION_SAFE_FIELDS: tuple[str, ...] = (
    'document_id',
    'corpus_id',
    'graph_scope',
    'title',
    'author',
    'source_url',
    'authorization_note',
    'usage_note',
    'file_sha256',
    'parser_version',
    'chunking_strategy_version',
)
EXPORT_SCENARIO_SNAPSHOT_HASH_SAFE_FIELDS: tuple[str, ...] = ('snapshot', 'sha256')


class GovernanceStatusConflictError(ValueError):
    """A persisted document can no longer be matched to its source snapshot."""


class SourceDocumentDisclosure(BaseModel):
    """Safe document source/usage declaration included in aggregate disclosures."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    document_id: str
    title: str = ''
    source_url: str = ''
    authorization_note: str = ''
    usage_note: str = ''


class SourceUsageDisclosure(BaseModel):
    """Stored source and usage declaration without internal or secret fields."""

    model_config = ConfigDict(extra='forbid')

    source_url: str | None = None
    authorization_note: str | None = None
    usage_note: str | None = None
    source_reference: str | None = None
    source: dict[str, str] | None = None
    source_document_ids: list[str] = Field(default_factory=list)
    source_document_versions: list[dict[str, str]] = Field(default_factory=list)
    scenario_snapshot_versions: list[str] = Field(default_factory=list)
    scenario_snapshot_hashes: list[dict[str, str]] = Field(default_factory=list)
    source_documents: list[SourceDocumentDisclosure] = Field(default_factory=list)


class DeletionDisclosure(BaseModel):
    """Tracked deletion or lifecycle state, never private reasons or actors."""

    model_config = ConfigDict(extra='forbid')

    status: GovernanceDeletionStatus
    downstream_impact: Literal['unassessed'] = 'unassessed'
    request_id: str | None = None
    requested_at: str | None = None
    source_matches_current: bool | None = None
    expires_at: str | None = None
    revoked_at: str | None = None
    archived_at: str | None = None
    payload_available: bool | None = None


class GovernanceStatusItem(BaseModel):
    """One authorized resource with its source/usage and deletion disclosure."""

    model_config = ConfigDict(extra='forbid')

    resource_type: GovernanceResourceType
    resource_id: str
    resource_version: int | None = None
    scenario_kind: Literal['template', 'snapshot'] | None = None
    template_id: str | None = None
    template_version: int | None = None
    corpus_ids: list[str] = Field(default_factory=list)
    graph_scopes: list[str] = Field(default_factory=list)
    title: str | None = None
    lifecycle_status: str | None = None
    export_enabled: bool | None = None
    declaration: SourceUsageDisclosure
    deletion: DeletionDisclosure


class GovernanceStatusList(BaseModel):
    """Deterministically ordered page of governance disclosures."""

    model_config = ConfigDict(extra='forbid')

    items: list[GovernanceStatusItem]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


def _document_declaration(document: StoredDocument) -> SourceDocumentDisclosure:
    return SourceDocumentDisclosure(
        document_id=document.document_id,
        title=document.title,
        source_url=document.source_url,
        authorization_note=document.authorization_note,
        usage_note=document.usage_note,
    )


def _document_source(document: StoredDocument) -> SourceUsageDisclosure:
    return SourceUsageDisclosure(
        source_url=document.source_url,
        authorization_note=document.authorization_note,
        usage_note=document.usage_note,
    )


def _document_deletion(
    repository: BusinessRepository, document: StoredDocument
) -> DeletionDisclosure:
    try:
        snapshot = current_source_snapshot(document, document_id=document.document_id)
    except DocumentIntegrityError as error:
        raise GovernanceStatusConflictError(GOVERNANCE_DOCUMENT_CONFLICT_ERROR) from error
    pending = read_document_deletion_request(
        repository,
        document,
        current_source_snapshot_sha256=snapshot,
    )
    if pending is None:
        return DeletionDisclosure(status='none')
    return DeletionDisclosure(
        status='pending_review',
        request_id=pending.request_id,
        requested_at=pending.requested_at,
        source_matches_current=pending.source_matches_current,
    )


def _safe_string_fields(raw: object, fields: tuple[str, ...]) -> dict[str, str]:
    """Keep only explicitly allowed string fields from a persisted mapping."""

    if not isinstance(raw, Mapping):
        return {}
    safe: dict[str, str] = {}
    for field in fields:
        value = raw.get(field)
        if isinstance(value, str):
            safe[field] = value
    return safe


def _scenario_source(data: Mapping[str, Any]) -> tuple[SourceUsageDisclosure, str | None]:
    source = _safe_string_fields(data.get('source'), SCENARIO_SOURCE_SAFE_FIELDS)
    source_reference = data.get('source_reference')
    if not isinstance(source_reference, str):
        source_reference = ''
    declaration = SourceUsageDisclosure(
        source_url=source.get('url'),
        authorization_note=source.get('license'),
        usage_note=source.get('usage_note'),
        source_reference=source_reference,
        source=source,
    )
    name = data.get('name')
    return declaration, name if isinstance(name, str) else None


def _visible_template_statuses(
    roles: set[str], *, can_access_all_scopes: bool
) -> set[TemplateStatus] | None:
    if can_access_all_scopes:
        return None
    allowed: set[TemplateStatus] = set()
    if 'data_preparer' in roles:
        allowed.add(TemplateStatus.PUBLISHED)
    if 'reviewer' in roles:
        allowed.add(TemplateStatus.IN_REVIEW)
    return allowed


def _scenario_items(
    repository: BusinessRepository,
    *,
    roles: set[str],
    can_access_all_scopes: bool,
    snapshot_scopes: set[str] | None,
    requested_corpus_id: str | None,
    requested_graph_scope: str | None,
) -> list[GovernanceStatusItem]:
    items: list[GovernanceStatusItem] = []
    include_templates = bool(roles.intersection(SCENARIO_TEMPLATE_READ_ROLES))
    if include_templates and requested_corpus_id is None and requested_graph_scope is None:
        allowed_statuses = _visible_template_statuses(
            roles, can_access_all_scopes=can_access_all_scopes
        )
        templates, _ = repository.list_templates_page(allowed_statuses=allowed_statuses)
        for template in templates:
            declaration, _ = _scenario_source(template.model_dump(mode='json'))
            items.append(
                GovernanceStatusItem(
                    resource_type='scenario',
                    resource_id=str(template.template_id),
                    resource_version=template.version,
                    scenario_kind='template',
                    template_id=str(template.template_id),
                    template_version=template.version,
                    title=template.name,
                    lifecycle_status=template.status.value,
                    declaration=declaration,
                    deletion=DeletionDisclosure(status='not_tracked'),
                )
            )

    include_snapshots = bool(roles.intersection(SCENARIO_SNAPSHOT_READ_ROLES))
    if include_snapshots and requested_corpus_id is None:
        for snapshot in repository.list_snapshots(graph_scopes=snapshot_scopes):
            if (
                requested_graph_scope is not None
                and snapshot.graph_scope != requested_graph_scope
            ):
                continue
            declaration, title = _scenario_source(snapshot.data)
            graph_scopes = [snapshot.graph_scope] if snapshot.graph_scope else []
            items.append(
                GovernanceStatusItem(
                    resource_type='scenario',
                    resource_id=str(snapshot.scenario_id),
                    resource_version=snapshot.snapshot_version,
                    scenario_kind='snapshot',
                    template_id=str(snapshot.template_id),
                    template_version=snapshot.template_version,
                    graph_scopes=graph_scopes,
                    title=title,
                    declaration=declaration,
                    deletion=DeletionDisclosure(status='not_tracked'),
                )
            )
    return items


def _export_deletion(
    manifest: DatasetExportManifest, *, now: datetime
) -> DeletionDisclosure:
    if manifest.revoked_at is not None:
        status: GovernanceDeletionStatus = 'revoked'
    elif manifest.expires_at <= now:
        status = 'expired'
    else:
        status = 'active'
    payload_available = (
        manifest.revoked_at is None
        and manifest.expires_at > now
        and manifest.archived_at is None
    )
    return DeletionDisclosure(
        status=status,
        expires_at=manifest.expires_at.isoformat(),
        revoked_at=manifest.revoked_at.isoformat() if manifest.revoked_at else None,
        archived_at=manifest.archived_at.isoformat() if manifest.archived_at else None,
        payload_available=payload_available,
    )


def _safe_mapping_entries(
    entries: list[dict[str, str]], fields: tuple[str, ...]
) -> list[dict[str, str]]:
    safe_entries: list[dict[str, str]] = []
    for entry in entries:
        safe = _safe_string_fields(entry, fields)
        if safe:
            safe_entries.append(safe)
    return safe_entries


def _export_item(
    manifest: DatasetExportManifest,
    *,
    documents_by_id: Mapping[str, StoredDocument],
    now: datetime,
) -> GovernanceStatusItem:
    source_documents = [
        _document_declaration(documents_by_id[document_id])
        for document_id in sorted(manifest.source_document_ids)
        if document_id in documents_by_id
    ]
    return GovernanceStatusItem(
        resource_type='export',
        resource_id=str(manifest.export_id),
        corpus_ids=list(manifest.corpus_ids),
        graph_scopes=list(manifest.graph_scopes),
        declaration=SourceUsageDisclosure(
            source_document_ids=list(manifest.source_document_ids),
            source_document_versions=_safe_mapping_entries(
                manifest.source_document_versions,
                EXPORT_SOURCE_DOCUMENT_VERSION_SAFE_FIELDS,
            ),
            scenario_snapshot_versions=list(manifest.scenario_snapshot_versions),
            scenario_snapshot_hashes=_safe_mapping_entries(
                manifest.scenario_snapshot_hashes,
                EXPORT_SCENARIO_SNAPSHOT_HASH_SAFE_FIELDS,
            ),
            source_documents=source_documents,
        ),
        deletion=_export_deletion(manifest, now=now),
    )


def _graph_scope_items(
    documents: Iterable[StoredDocument],
    snapshots: Iterable[GovernanceStatusItem],
) -> list[GovernanceStatusItem]:
    documents_by_scope: dict[str, list[StoredDocument]] = {}
    for document in documents:
        documents_by_scope.setdefault(document.group_id, []).append(document)
    scopes = set(documents_by_scope)
    for snapshot in snapshots:
        scopes.update(snapshot.graph_scopes)

    items: list[GovernanceStatusItem] = []
    for scope in sorted(scopes):
        scope_documents = sorted(
            documents_by_scope.get(scope, []), key=lambda document: document.document_id
        )
        items.append(
            GovernanceStatusItem(
                resource_type='graph_scope',
                resource_id=scope,
                corpus_ids=sorted({document.corpus_id for document in scope_documents}),
                graph_scopes=[scope],
                declaration=SourceUsageDisclosure(
                    source_document_ids=[
                        document.document_id for document in scope_documents
                    ],
                    source_documents=[
                        _document_declaration(document) for document in scope_documents
                    ],
                ),
                deletion=DeletionDisclosure(status='not_tracked'),
            )
        )
    return items


def list_governance_status(
    repository: BusinessRepository,
    document_store: DocumentStore,
    *,
    roles: set[str],
    can_access_all_scopes: bool,
    corpus_ids: set[str] | None,
    graph_scopes: set[str] | None,
    requested_resource_type: GovernanceResourceType | None = None,
    requested_corpus_id: str | None = None,
    requested_graph_scope: str | None = None,
    limit: int = 100,
    offset: int = 0,
    now: datetime | None = None,
    export_enabled_for_document: Callable[[str], bool] | None = None,
) -> GovernanceStatusList:
    """Collect one authorized, deterministic page of resource disclosures.

    Resource visibility mirrors the existing APIs: documents follow corpus and
    graph scope assignments, scenario templates follow existing role/status
    visibility, scenario snapshots follow graph scope assignments, and exports
    require every manifest corpus and graph scope to be assigned. Requested
    filters only narrow the already-authorized set.
    """

    if requested_resource_type is not None and (
        requested_resource_type not in GOVERNANCE_RESOURCE_TYPES
    ):
        raise ValueError('unsupported governance resource_type')
    if limit < 1 or limit > 500:
        raise ValueError('limit must be between 1 and 500')
    if offset < 0:
        raise ValueError('offset must be non-negative')

    all_corpus_ids = None if can_access_all_scopes else set(corpus_ids or set())
    all_graph_scopes = None if can_access_all_scopes else set(graph_scopes or set())
    if requested_corpus_id is not None and all_corpus_ids is not None:
        all_corpus_ids &= {requested_corpus_id}
    if requested_graph_scope is not None and all_graph_scopes is not None:
        all_graph_scopes &= {requested_graph_scope}

    accessible_documents = document_store.list(
        corpus_ids=all_corpus_ids,
        group_ids=all_graph_scopes,
    )
    documents_by_id = {document.document_id: document for document in accessible_documents}
    filtered_documents = [
        document
        for document in accessible_documents
        if (requested_corpus_id is None or document.corpus_id == requested_corpus_id)
        and (requested_graph_scope is None or document.group_id == requested_graph_scope)
    ]

    snapshot_scopes: set[str] | None
    if can_access_all_scopes:
        snapshot_scopes = (
            {requested_graph_scope} if requested_graph_scope is not None else None
        )
    else:
        snapshot_scopes = set(all_graph_scopes or set())
    scenario_items = _scenario_items(
        repository,
        roles=roles,
        can_access_all_scopes=can_access_all_scopes,
        snapshot_scopes=snapshot_scopes,
        requested_corpus_id=requested_corpus_id,
        requested_graph_scope=requested_graph_scope,
    )

    graph_scope_items = _graph_scope_items(
        filtered_documents,
        [
            item
            for item in scenario_items
            if item.scenario_kind == 'snapshot' and requested_corpus_id is None
        ],
    )

    export_repository = DatasetExportRepository(repository)
    manifests = export_repository.list_manifests(
        can_access_all_scopes=can_access_all_scopes,
        graph_scopes=graph_scopes,
        corpus_ids=corpus_ids,
    )
    current_time = now or utc_now()
    export_items = [
        _export_item(manifest, documents_by_id=documents_by_id, now=current_time)
        for manifest in manifests
        if (
            requested_corpus_id is None or requested_corpus_id in manifest.corpus_ids
        )
        and (
            requested_graph_scope is None
            or requested_graph_scope in manifest.graph_scopes
        )
    ]

    document_items: list[GovernanceStatusItem] = []
    for document in filtered_documents:
        export_enabled = (
            export_enabled_for_document(document.document_id)
            if export_enabled_for_document is not None
            else None
        )
        document_items.append(
            GovernanceStatusItem(
                resource_type='document',
                resource_id=document.document_id,
                corpus_ids=[document.corpus_id],
                graph_scopes=[document.group_id],
                title=document.title,
                export_enabled=export_enabled,
                declaration=_document_source(document),
                deletion=_document_deletion(repository, document),
            )
        )

    items = [*document_items, *scenario_items, *graph_scope_items, *export_items]
    if requested_resource_type is not None:
        items = [item for item in items if item.resource_type == requested_resource_type]
    type_order = {name: index for index, name in enumerate(GOVERNANCE_RESOURCE_TYPES)}
    items.sort(
        key=lambda item: (
            type_order[item.resource_type],
            item.resource_id,
            item.resource_version or 0,
            item.scenario_kind or '',
        )
    )
    total = len(items)
    return GovernanceStatusList(
        items=items[offset : offset + limit],
        total=total,
        limit=limit,
        offset=offset,
    )
