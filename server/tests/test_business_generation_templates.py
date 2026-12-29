from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID

import pytest
from business_core.datasets import EXPORT_METADATA_KEYS
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    _generation_job_identity_verifiable,
    generation_request_identity_payload,
    generation_template_version_label,
    resolve_generation_request_templates,
)
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.models import (
    GenerationTemplate,
    GenerationTemplateCreate,
    GenerationTemplateKind,
    GenerationTemplateReference,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    GenerationTemplateConflictError,
    GenerationTemplateReviewSeparationError,
    GenerationTemplateSubmitterUnknownError,
    GenerationTemplateTransitionError,
    GenerationTemplateVersionConflictError,
)
from graph_service.business.router import get_business_repository
from graph_service.business.sample_regeneration import plan_regeneration
from graph_service.business_app import app
from tests.test_business_generation_api import (
    FakeDocumentStore,
    FakeGraphiti,
    FakeSettings,
    create_snapshot_and_task,
    save_relation_review_for_test,
)


def _publish_generation_template(
    repository: BusinessRepository,
    template: GenerationTemplate,
) -> GenerationTemplate:
    repository.submit_generation_template_for_review(
        template.template_id,
        template.version,
        actor='template-submitter',
        actor_id='user-submitter',
    )
    repository.review_generation_template(
        template.template_id,
        template.version,
        approved=True,
        actor='template-reviewer',
        actor_id='user-reviewer',
    )
    return repository.enable_generation_template(
        template.template_id,
        template.version,
        actor='template-admin',
    )


def _create_published_template(
    repository: BusinessRepository,
    *,
    kind: GenerationTemplateKind = GenerationTemplateKind.THINK,
    name: str = 'Synthetic think template',
    content: str = '按步骤整理证据依据。',
    reviewer: str | None = 'template-reviewer',
) -> GenerationTemplate:
    template = repository.create_generation_template(
        GenerationTemplateCreate(
            template_kind=kind,
            name=name,
            description='Synthetic template description',
            content=content,
            reviewer=reviewer,
        ),
        actor='template-admin',
    )
    return _publish_generation_template(repository, template)


def _principal(
    *,
    role: BusinessRole = BusinessRole.DATA_PREPARER,
    subject: str = 'template-preparer',
    graph_scopes: set[str] | None = None,
) -> BusinessPrincipal:
    return BusinessPrincipal(
        subject=subject,
        user_id=f'user-{role.value}',
        roles={role},
        graph_scopes={'books-graph'} if graph_scopes is None else graph_scopes,
        corpus_ids={'books'},
    )


def _template_request(
    snapshot: Any,
    think_template: GenerationTemplate,
    answer_template: GenerationTemplate,
) -> GenerationRequest:
    return GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=1,
        coverage_goals=['关系识别'],
        think_template_ref=GenerationTemplateReference(
            template_id=think_template.template_id,
            version=think_template.version,
        ),
        answer_template_ref=GenerationTemplateReference(
            template_id=answer_template.template_id,
            version=answer_template.version,
        ),
        instruction='仅使用给定图谱与场景信息。',
    )


@asynccontextmanager
async def _template_api(
    repository: BusinessRepository,
    principal: BusinessPrincipal,
) -> AsyncIterator[tuple[AsyncClient, dict[str, BusinessPrincipal]]]:
    current = {'principal': principal}
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: current['principal']
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://generation-templates.test'
        ) as client:
            yield client, current
    finally:
        app.dependency_overrides.pop(get_business_repository, None)
        app.dependency_overrides.pop(get_business_principal, None)


def test_generation_template_models_validate_kind_text_and_reviewer() -> None:
    template = GenerationTemplateCreate(
        template_kind='think',
        name='Think v1',
        content='按步骤整理证据。',
        reviewer='  reviewer-a  ',
    )
    assert template.reviewer == 'reviewer-a'
    assert GenerationTemplateKind.THINK.value == 'think'
    assert GenerationTemplateKind.ANSWER.value == 'answer'

    for changes in (
        {'template_kind': 'unknown'},
        {'name': ''},
        {'name': '   '},
        {'content': ''},
        {'content': '   '},
        {'reviewer': '   '},
        {'name': 'x' * 201},
        {'content': 'x' * 10_001},
    ):
        with pytest.raises(ValidationError):
            GenerationTemplateCreate.model_validate(
                {
                    'template_kind': 'think',
                    'name': 'Think v1',
                    'content': '按步骤整理证据。',
                    **changes,
                }
            )


def test_repository_versions_generation_templates_and_audits_lifecycle(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'generation-templates.db'))
    try:
        think_template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Think step template',
                description='Versioned think steps',
                content='按步骤整理证据。',
                reviewer='reviewer-a',
            ),
            actor='admin-a',
        )
        assert think_template.version == 1
        assert think_template.status is TemplateStatus.DRAFT
        assert think_template.enabled is False
        assert think_template.reviewer == 'reviewer-a'
        assert think_template.reviewed_by is None
        assert think_template.template_kind is GenerationTemplateKind.THINK

        with pytest.raises(GenerationTemplateConflictError):
            repository.create_generation_template(
                GenerationTemplateCreate(
                    template_id=think_template.template_id,
                    template_kind=GenerationTemplateKind.THINK,
                    name='Duplicate template',
                    content='重复模板内容。',
                )
            )

        answer_template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.ANSWER,
                name='Military official answer template',
                content='按军事公文结构形成回答。',
            ),
            actor='admin-a',
        )
        assert answer_template.template_kind is GenerationTemplateKind.ANSWER
        assert repository.list_generation_templates(kind=GenerationTemplateKind.THINK) == [
            think_template
        ]
        assert repository.list_generation_templates(kind=GenerationTemplateKind.ANSWER) == [
            answer_template
        ]

        version_two = repository.create_generation_template_version(
            think_template.template_id,
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Think step template',
                description='Versioned think steps',
                content='按步骤整理证据并标注限制。',
                reviewer='reviewer-b',
            ),
            expected_version=1,
            actor='admin-b',
        )
        assert version_two.version == 2
        assert version_two.template_id == think_template.template_id
        assert version_two.reviewer == 'reviewer-b'
        with pytest.raises(GenerationTemplateVersionConflictError):
            repository.create_generation_template_version(
                think_template.template_id,
                GenerationTemplateCreate(
                    template_kind=GenerationTemplateKind.THINK,
                    name='Stale edit',
                    content='过时编辑。',
                ),
                expected_version=1,
                actor='admin-c',
            )
        with pytest.raises(ValueError, match='template_kind cannot be changed'):
            repository.create_generation_template_version(
                think_template.template_id,
                GenerationTemplateCreate(
                    template_kind=GenerationTemplateKind.ANSWER,
                    name='Kind change',
                    content='不得更换模板类型。',
                ),
                expected_version=2,
                actor='admin-c',
            )
        diff = repository.diff_generation_template_versions(think_template.template_id, 1, 2)
        assert diff is not None
        changes = {change.path: change for change in diff}
        assert changes['/content'].before == '按步骤整理证据。'
        assert changes['/content'].after == '按步骤整理证据并标注限制。'
        assert changes['/reviewer'].before == 'reviewer-a'
        assert changes['/reviewer'].after == 'reviewer-b'

        with pytest.raises(sqlite3.DatabaseError, match='immutable'):
            repository._connection.execute(
                'UPDATE generation_templates SET payload = ? WHERE template_id = ? AND version = 1',
                (json.dumps({'tampered': True}), str(think_template.template_id)),
            )
        repository._connection.rollback()
        with pytest.raises(sqlite3.DatabaseError, match='immutable'):
            repository._connection.execute(
                'DELETE FROM generation_templates WHERE template_id = ? AND version = 1',
                (str(think_template.template_id),),
            )
        repository._connection.rollback()

        submitted = repository.submit_generation_template_for_review(
            think_template.template_id,
            1,
            actor='submitter-a',
            actor_id='user-submitter',
        )
        assert submitted.status is TemplateStatus.IN_REVIEW
        assert submitted.enabled is False
        assert submitted.submitted_at is not None
        with pytest.raises(ValueError, match='review note'):
            repository.review_generation_template(
                think_template.template_id,
                1,
                approved=False,
                actor='reviewer-a',
                note='   ',
            )
        rejected = repository.review_generation_template(
            think_template.template_id,
            1,
            approved=False,
            actor='reviewer-a',
            actor_id='user-reviewer',
            note='需要补充引用要求。',
        )
        assert rejected.status is TemplateStatus.REJECTED
        assert rejected.reviewed_by == 'reviewer-a'
        assert rejected.review_note == '需要补充引用要求。'
        resubmitted = repository.submit_generation_template_for_review(
            think_template.template_id,
            1,
            actor='submitter-a',
            actor_id='user-submitter',
        )
        assert resubmitted.status is TemplateStatus.IN_REVIEW
        assert resubmitted.reviewed_by is None
        approved = repository.review_generation_template(
            think_template.template_id,
            1,
            approved=True,
            actor='reviewer-b',
            actor_id='user-reviewer-b',
        )
        assert approved.status is TemplateStatus.APPROVED
        assert approved.reviewed_by == 'reviewer-b'
        published = repository.enable_generation_template(
            think_template.template_id, 1, actor='admin-publisher'
        )
        assert published.status is TemplateStatus.PUBLISHED
        assert published.enabled is True
        assert published.published_at is not None
        inactive = repository.disable_generation_template(
            think_template.template_id, 1, actor='admin-publisher'
        )
        assert inactive.status is TemplateStatus.INACTIVE
        assert inactive.enabled is False
        republished = repository.set_generation_template_status(
            think_template.template_id, 1, TemplateStatus.PUBLISHED, actor='admin-publisher'
        )
        assert republished.enabled is True

        with pytest.raises(GenerationTemplateTransitionError, match='cannot transition'):
            repository.set_generation_template_status(
                answer_template.template_id,
                1,
                TemplateStatus.PUBLISHED,
                actor='admin-publisher',
            )

        published_list, total = repository.list_generation_templates_page(
            TemplateStatus.PUBLISHED,
            kind=GenerationTemplateKind.THINK,
            enabled=True,
            limit=10,
        )
        assert total == 1
        assert [item.template_id for item in published_list] == [think_template.template_id]
        assert repository.list_generation_templates(
            kind=GenerationTemplateKind.THINK, enabled=False
        ) == [version_two]
        assert repository.list_generation_templates(
            search='军事公文', kind=GenerationTemplateKind.ANSWER
        ) == [answer_template]

        audit_rows = repository._connection.execute(
            'SELECT action, actor, object_ref, details_json FROM audit_events ORDER BY event_id'
        ).fetchall()
        actions = [row['action'] for row in audit_rows]
        assert actions[:2] == [
            'generation_template_created',
            'generation_template_created',
        ]
        assert actions[2] == 'generation_template_version_created'
        assert actions.count('generation_template_status_changed') == 7
        status_events = [
            row for row in audit_rows if row['action'] == 'generation_template_status_changed'
        ]
        assert status_events[0]['actor'] == 'submitter-a'
        assert status_events[1]['actor'] == 'reviewer-a'
        assert json.loads(status_events[1]['details_json'])['review_note'] == '需要补充引用要求。'
        assert json.loads(status_events[-1]['details_json'])['enabled'] is True
        assert status_events[-1]['object_ref'] == (
            f'generation-template:{think_template.template_id}:v1'
        )
        migration = repository._connection.execute(
            'SELECT version FROM schema_migrations WHERE version = 14'
        ).fetchone()
        assert migration is not None
    finally:
        repository.close()


def test_generation_template_transition_rolls_back_when_audit_write_fails(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'generation-template-audit-rollback.db'))
    try:
        template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Atomic template',
                content='按步骤整理证据。',
            )
        )
        repository._connection.execute(
            """CREATE TRIGGER fail_generation_template_audit
               BEFORE INSERT ON audit_events
               WHEN NEW.action = 'generation_template_status_changed'
               BEGIN
                   SELECT RAISE(ABORT, 'synthetic audit failure');
               END"""
        )
        repository._connection.commit()
        with pytest.raises(sqlite3.DatabaseError, match='synthetic audit failure'):
            repository.submit_generation_template_for_review(
                template.template_id, 1, actor='submitter-a', actor_id='user-submitter'
            )
        current = repository.get_generation_template(template.template_id, 1)
        assert current is not None
        assert current.status is TemplateStatus.DRAFT
        audit_count = repository._connection.execute(
            'SELECT COUNT(*) AS total FROM audit_events '
            "WHERE action = 'generation_template_status_changed'"
        ).fetchone()['total']
        assert audit_count == 0
        assert repository._connection.in_transaction is False
    finally:
        repository.close()


def test_generation_template_review_separation_is_atomic_and_requires_distinct_ids(
    tmp_path,
) -> None:
    repository = BusinessRepository(
        str(tmp_path / 'generation-template-separation.db'),
        scenario_review_separation=True,
    )
    try:
        template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Separated template',
                content='按步骤整理证据。',
            ),
            actor='admin-a',
        )

        def status_audit_count() -> int:
            return int(
                repository._connection.execute(
                    'SELECT COUNT(*) AS total FROM audit_events '
                    "WHERE action = 'generation_template_status_changed'"
                ).fetchone()['total']
            )

        assert status_audit_count() == 0
        for missing_actor_id in (None, '   '):
            with pytest.raises(
                GenerationTemplateReviewSeparationError,
                match='submission requires a stable authenticated user id',
            ):
                repository.submit_generation_template_for_review(
                    template.template_id,
                    1,
                    actor='submitter-a',
                    actor_id=missing_actor_id,
                )
            current = repository.get_generation_template(template.template_id, 1)
            assert current is not None
            assert current.status is TemplateStatus.DRAFT
            assert current.submitted_at is None
            assert status_audit_count() == 0
            assert repository._connection.in_transaction is False

        submitted = repository.submit_generation_template_for_review(
            template.template_id,
            1,
            actor='submitter-a',
            actor_id='user-submitter',
        )
        assert submitted.status is TemplateStatus.IN_REVIEW
        assert status_audit_count() == 1

        for missing_actor_id in (None, '   '):
            with pytest.raises(
                GenerationTemplateReviewSeparationError,
                match='review requires a stable authenticated user id',
            ):
                repository.review_generation_template(
                    template.template_id,
                    1,
                    approved=True,
                    actor='reviewer-a',
                    actor_id=missing_actor_id,
                )
            current = repository.get_generation_template(template.template_id, 1)
            assert current is not None
            assert current.status is TemplateStatus.IN_REVIEW
            assert current.reviewed_by is None
            assert status_audit_count() == 1
            assert repository._connection.in_transaction is False

        with pytest.raises(
            GenerationTemplateReviewSeparationError,
            match='submitter cannot review this submission',
        ):
            repository.review_generation_template(
                template.template_id,
                1,
                approved=True,
                actor='same-actor',
                actor_id='user-submitter',
            )
        current = repository.get_generation_template(template.template_id, 1)
        assert current is not None
        assert current.status is TemplateStatus.IN_REVIEW
        assert current.reviewed_by is None
        assert status_audit_count() == 1
        assert repository._connection.in_transaction is False

        approved = repository.review_generation_template(
            template.template_id,
            1,
            approved=True,
            actor='distinct-reviewer',
            actor_id='user-reviewer',
            note='已核对模板。',
        )
        assert approved.status is TemplateStatus.APPROVED
        assert approved.reviewed_by == 'distinct-reviewer'
        assert approved.review_note == '已核对模板。'
        assert status_audit_count() == 2

        legacy = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Missing submitter template',
                content='按步骤整理证据。',
            )
        )
        repository.submit_generation_template_for_review(
            legacy.template_id,
            1,
            actor='submitter-b',
            actor_id='user-submitter-b',
        )
        repository._connection.execute(
            'UPDATE generation_templates SET submitted_by_user_id = NULL '
            'WHERE template_id = ? AND version = 1',
            (str(legacy.template_id),),
        )
        repository._connection.commit()
        with pytest.raises(GenerationTemplateSubmitterUnknownError, match='no trusted submitter'):
            repository.review_generation_template(
                legacy.template_id,
                1,
                approved=True,
                actor='reviewer-b',
                actor_id='user-reviewer-b',
            )
        current_legacy = repository.get_generation_template(legacy.template_id, 1)
        assert current_legacy is not None
        assert current_legacy.status is TemplateStatus.IN_REVIEW
        assert current_legacy.reviewed_by is None
        assert repository._connection.in_transaction is False

        resubmitted = repository.submit_generation_template_for_review(
            legacy.template_id,
            1,
            actor='submitter-c',
            actor_id='user-submitter-c',
        )
        assert resubmitted.status is TemplateStatus.IN_REVIEW
        decided = repository.review_generation_template(
            legacy.template_id,
            1,
            approved=True,
            actor='reviewer-b',
            actor_id='user-reviewer-b',
        )
        assert decided.status is TemplateStatus.APPROVED
        assert decided.reviewed_by == 'reviewer-b'
    finally:
        repository.close()


def test_generation_template_review_separation_follows_shared_setting(tmp_path) -> None:
    default_repository = BusinessRepository(
        str(tmp_path / 'generation-template-default-separation.db')
    )
    try:
        template = default_repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Default separation template',
                content='按步骤整理证据。',
            )
        )
        submitted = default_repository.submit_generation_template_for_review(
            template.template_id,
            1,
            actor='submitter-a',
            actor_id=None,
        )
        assert submitted.status is TemplateStatus.IN_REVIEW
        reviewed = default_repository.review_generation_template(
            template.template_id,
            1,
            approved=True,
            actor='reviewer-a',
            actor_id=None,
        )
        assert reviewed.status is TemplateStatus.APPROVED
        assert reviewed.reviewed_by == 'reviewer-a'
    finally:
        default_repository.close()

    enabled_repository = BusinessRepository(
        str(tmp_path / 'generation-template-enabled-setting.db'),
        scenario_review_separation=True,
    )
    try:
        template = enabled_repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.ANSWER,
                name='Configured separation template',
                content='按公文结构回答。',
            )
        )
        with pytest.raises(GenerationTemplateReviewSeparationError):
            enabled_repository.submit_generation_template_for_review(
                template.template_id, 1, actor='submitter', actor_id=None
            )
        enabled_repository.submit_generation_template_for_review(
            template.template_id, 1, actor='submitter', actor_id='user-submitter'
        )
        with pytest.raises(GenerationTemplateReviewSeparationError):
            enabled_repository.review_generation_template(
                template.template_id,
                1,
                approved=True,
                actor='same-user',
                actor_id='user-submitter',
            )
        approved = enabled_repository.review_generation_template(
            template.template_id,
            1,
            approved=True,
            actor='reviewer',
            actor_id='user-reviewer',
        )
        assert approved.status is TemplateStatus.APPROVED

        enabled_repository.update_system_settings(
            {'scenario_review_separation': False}, actor='settings-admin'
        )
        disabled_template = enabled_repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Disabled by setting template',
                content='按步骤整理证据。',
            )
        )
        enabled_repository.submit_generation_template_for_review(
            disabled_template.template_id, 1, actor='submitter', actor_id=None
        )
        disabled_review = enabled_repository.review_generation_template(
            disabled_template.template_id,
            1,
            approved=True,
            actor='self-reviewer',
            actor_id='user-submitter',
        )
        assert disabled_review.status is TemplateStatus.APPROVED
        assert disabled_review.reviewed_by == 'self-reviewer'
    finally:
        enabled_repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('operation', 'role', 'expected_status'),
    [
        ('create', BusinessRole.DATA_ADMIN, 201),
        ('create', BusinessRole.DATA_PREPARER, 403),
        ('create', BusinessRole.SYSTEM_ADMIN, 201),
        ('create', BusinessRole.REVIEWER, 403),
        ('create', BusinessRole.READ_ONLY, 403),
        ('edit', BusinessRole.DATA_ADMIN, 201),
        ('edit', BusinessRole.DATA_PREPARER, 403),
        ('edit', BusinessRole.REVIEWER, 403),
        ('submit', BusinessRole.DATA_ADMIN, 200),
        ('submit', BusinessRole.DATA_PREPARER, 403),
        ('review', BusinessRole.REVIEWER, 200),
        ('review', BusinessRole.SYSTEM_ADMIN, 200),
        ('review', BusinessRole.DATA_ADMIN, 403),
        ('review', BusinessRole.DATA_PREPARER, 403),
        ('publish', BusinessRole.DATA_ADMIN, 200),
        ('publish', BusinessRole.SYSTEM_ADMIN, 200),
        ('publish', BusinessRole.DATA_PREPARER, 403),
        ('deactivate', BusinessRole.DATA_ADMIN, 200),
        ('deactivate', BusinessRole.DATA_PREPARER, 403),
        ('read', BusinessRole.DATA_PREPARER, 200),
        ('read', BusinessRole.READ_ONLY, 200),
        ('read', BusinessRole.REVIEWER, 404),
    ],
)
async def test_generation_template_operation_role_matrix(
    tmp_path, operation, role, expected_status
) -> None:
    repository = BusinessRepository(str(tmp_path / f'matrix-{operation}-{role.value}.db'))
    ensure_published = operation in {'deactivate', 'read'}
    if operation == 'review':
        template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Role matrix template',
                content='按步骤整理证据。',
            )
        )
        repository.submit_generation_template_for_review(
            template.template_id, 1, actor='submitter', actor_id='user-submitter'
        )
    elif operation == 'publish':
        template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Role matrix template',
                content='按步骤整理证据。',
            )
        )
        repository.submit_generation_template_for_review(
            template.template_id, 1, actor='submitter', actor_id='user-submitter'
        )
        repository.review_generation_template(
            template.template_id, 1, approved=True, actor='reviewer', actor_id='user-reviewer'
        )
    elif ensure_published:
        template = _create_published_template(repository, content='按步骤整理证据。')
    elif operation in {'submit', 'edit'}:
        template = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Role matrix template',
                content='按步骤整理证据。',
            )
        )
    else:
        template = None
    base = (
        f'/api/v1/generation/templates/{template.template_id}/versions/1'
        if template is not None
        else ''
    )
    try:
        async with _template_api(
            repository, _principal(role=role, subject=f'actor-{role.value}')
        ) as (client, _):
            if operation == 'create':
                response = await client.post(
                    '/api/v1/generation/templates',
                    json={
                        'template_kind': 'think',
                        'name': 'API role template',
                        'content': '按步骤整理证据。',
                    },
                )
            elif operation == 'edit':
                response = await client.post(
                    f'/api/v1/generation/templates/{template.template_id}/versions',
                    params={'expected_version': 1},
                    json={
                        'template_kind': 'think',
                        'name': 'API role template v2',
                        'content': '更新后的步骤。',
                    },
                )
            elif operation == 'submit':
                response = await client.post(f'{base}/submit')
            elif operation == 'review':
                response = await client.post(f'{base}/review', json={'approved': True})
            elif operation == 'publish':
                response = await client.post(f'{base}/publish')
            elif operation == 'deactivate':
                response = await client.post(f'{base}/deactivate')
            elif operation == 'read':
                response = await client.get(
                    f'/api/v1/generation/templates/{template.template_id}',
                    params={'version': 1},
                )
            else:
                raise AssertionError(operation)
        assert response.status_code == expected_status, response.text
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_template_api_enforces_submitter_reviewer_separation(tmp_path) -> None:
    repository = BusinessRepository(
        str(tmp_path / 'generation-template-api-separation.db'),
        scenario_review_separation=True,
    )
    admin = _principal(
        role=BusinessRole.SYSTEM_ADMIN,
        subject='api-admin',
        graph_scopes=None,
    )
    try:
        async with _template_api(repository, admin) as (client, current):
            created = await client.post(
                '/api/v1/generation/templates',
                json={
                    'template_kind': 'answer',
                    'name': 'Separated answer template',
                    'content': '按公文结构回答。',
                },
            )
            assert created.status_code == 201, created.text
            template_id = created.json()['template_id']
            missing_id_admin = BusinessPrincipal(
                subject='admin-without-id',
                user_id=None,
                roles={BusinessRole.SYSTEM_ADMIN},
                graph_scopes=None,
                corpus_ids=None,
            )
            current['principal'] = missing_id_admin
            missing_submit_id = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/submit'
            )
            assert missing_submit_id.status_code == 403
            assert 'submission requires a stable authenticated user id' in missing_submit_id.text
            assert (
                repository.get_generation_template(UUID(template_id), 1).status
                is TemplateStatus.DRAFT
            )

            same_actor = BusinessPrincipal(
                subject='same-actor',
                user_id='user-same',
                roles={BusinessRole.DATA_ADMIN, BusinessRole.REVIEWER},
                graph_scopes=None,
                corpus_ids=None,
            )
            current['principal'] = same_actor
            submitted = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/submit'
            )
            assert submitted.status_code == 200, submitted.text
            assert submitted.json()['status'] == 'in_review'

            self_review = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/review',
                json={'approved': True},
            )
            assert self_review.status_code == 403
            assert 'submitter cannot review this submission' in self_review.text
            pending = repository.get_generation_template(UUID(template_id), 1)
            assert pending is not None
            assert pending.status is TemplateStatus.IN_REVIEW
            assert pending.reviewed_by is None

            missing_id_reviewer = BusinessPrincipal(
                subject='reviewer-without-id',
                user_id=None,
                roles={BusinessRole.REVIEWER},
                graph_scopes={'books-graph'},
                corpus_ids={'books'},
            )
            current['principal'] = missing_id_reviewer
            missing_review_id = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/review',
                json={'approved': True},
            )
            assert missing_review_id.status_code == 403
            assert 'review requires a stable authenticated user id' in missing_review_id.text

            same_id_reviewer = BusinessPrincipal(
                subject='same-user-reviewer',
                user_id='user-same',
                roles={BusinessRole.REVIEWER},
                graph_scopes={'books-graph'},
                corpus_ids={'books'},
            )
            current['principal'] = same_id_reviewer
            same_user_review = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/review',
                json={'approved': True},
            )
            assert same_user_review.status_code == 403
            assert 'submitter cannot review this submission' in same_user_review.text

            distinct_reviewer = BusinessPrincipal(
                subject='distinct-reviewer',
                user_id='user-reviewer',
                roles={BusinessRole.REVIEWER},
                graph_scopes={'books-graph'},
                corpus_ids={'books'},
            )
            current['principal'] = distinct_reviewer
            reviewed = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/review',
                json={'approved': True, 'note': '独立审核通过。'},
            )
            assert reviewed.status_code == 200, reviewed.text
            assert reviewed.json()['status'] == 'approved'
            assert reviewed.json()['reviewed_by'] == 'distinct-reviewer'

            current['principal'] = admin
            legacy_created = await client.post(
                '/api/v1/generation/templates',
                json={
                    'template_kind': 'think',
                    'name': 'Missing submitter answer template',
                    'content': '按步骤整理证据。',
                },
            )
            assert legacy_created.status_code == 201, legacy_created.text
            legacy_id = legacy_created.json()['template_id']
            current['principal'] = admin
            legacy_submitted = await client.post(
                f'/api/v1/generation/templates/{legacy_id}/versions/1/submit'
            )
            assert legacy_submitted.status_code == 200, legacy_submitted.text
            repository._connection.execute(
                'UPDATE generation_templates SET submitted_by_user_id = NULL '
                'WHERE template_id = ? AND version = 1',
                (legacy_id,),
            )
            repository._connection.commit()
            current['principal'] = distinct_reviewer
            missing_submitter = await client.post(
                f'/api/v1/generation/templates/{legacy_id}/versions/1/review',
                json={'approved': True},
            )
            assert missing_submitter.status_code == 409
            assert 'no trusted submitter record' in missing_submitter.text
            pending_legacy = repository.get_generation_template(UUID(legacy_id), 1)
            assert pending_legacy is not None
            assert pending_legacy.status is TemplateStatus.IN_REVIEW
            assert pending_legacy.reviewed_by is None

            current['principal'] = admin
            recovered = await client.post(
                f'/api/v1/generation/templates/{legacy_id}/versions/1/submit'
            )
            assert recovered.status_code == 200, recovered.text
            current['principal'] = distinct_reviewer
            recovered_review = await client.post(
                f'/api/v1/generation/templates/{legacy_id}/versions/1/review',
                json={'approved': True},
            )
            assert recovered_review.status_code == 200, recovered_review.text
            assert recovered_review.json()['status'] == 'approved'

            audit_rows = repository._connection.execute(
                'SELECT action, actor FROM audit_events ORDER BY event_id'
            ).fetchall()
            assert [row['action'] for row in audit_rows].count(
                'generation_template_status_changed'
            ) == 5
            assert repository._connection.in_transaction is False
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_template_api_disabled_separation_keeps_compatible_behavior(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'generation-template-api-default-separation.db'))
    admin = BusinessPrincipal(
        subject='admin-without-id',
        user_id=None,
        roles={BusinessRole.SYSTEM_ADMIN},
        graph_scopes=None,
        corpus_ids=None,
    )
    try:
        async with _template_api(repository, admin) as (client, current):
            created = await client.post(
                '/api/v1/generation/templates',
                json={
                    'template_kind': 'think',
                    'name': 'Default separation API template',
                    'content': '按步骤整理证据。',
                },
            )
            assert created.status_code == 201, created.text
            template_id = created.json()['template_id']
            submitted = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/submit'
            )
            assert submitted.status_code == 200, submitted.text
            assert submitted.json()['status'] == 'in_review'

            current['principal'] = BusinessPrincipal(
                subject='same-reviewer',
                user_id=None,
                roles={BusinessRole.REVIEWER},
                graph_scopes={'books-graph'},
                corpus_ids={'books'},
            )
            reviewed = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/1/review',
                json={'approved': True},
            )
            assert reviewed.status_code == 200, reviewed.text
            assert reviewed.json()['status'] == 'approved'
            assert reviewed.json()['reviewed_by'] == 'same-reviewer'
            assert repository._connection.in_transaction is False
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_template_api_scope_filters_diff_and_enable_disable(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'generation-template-api.db'))
    admin = _principal(
        role=BusinessRole.SYSTEM_ADMIN,
        subject='api-admin',
        graph_scopes=None,
    )
    try:
        async with _template_api(repository, admin) as (client, current):
            created = await client.post(
                '/api/v1/generation/templates',
                json={
                    'template_kind': 'answer',
                    'name': '军事公文答案模板',
                    'description': '军队公文结构',
                    'content': '按军事公文结构形成回答。',
                    'reviewer': 'assigned-reviewer',
                },
            )
            assert created.status_code == 201, created.text
            created_body = created.json()
            template_id = created_body['template_id']
            assert created_body['status'] == 'draft'
            assert created_body['enabled'] is False
            assert created_body['reviewer'] == 'assigned-reviewer'

            version_two = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions',
                params={'expected_version': 1},
                json={
                    'template_kind': 'answer',
                    'name': '军事公文答案模板',
                    'content': '按军事公文结构形成回答并标注依据。',
                },
            )
            assert version_two.status_code == 201
            stale_retry = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions',
                params={'expected_version': 1},
                json={
                    'template_kind': 'answer',
                    'name': '军事公文答案模板',
                    'content': '过时编辑。',
                },
            )
            assert stale_retry.status_code == 409
            changed_kind = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions',
                params={'expected_version': 2},
                json={
                    'template_kind': 'think',
                    'name': '错误类型',
                    'content': '不得更换类型。',
                },
            )
            assert changed_kind.status_code == 422

            diff = await client.get(
                f'/api/v1/generation/templates/{template_id}/versions/diff',
                params={'from_version': 1, 'to_version': 2},
            )
            assert diff.status_code == 200
            assert any(change['path'] == '/content' for change in diff.json()['changes'])

            submitted = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/submit'
            )
            assert submitted.status_code == 200
            assert submitted.json()['status'] == 'in_review'
            rejected_without_note = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/review',
                json={'approved': False},
            )
            assert rejected_without_note.status_code == 422

            current['principal'] = _principal(role=BusinessRole.REVIEWER, subject='api-reviewer')
            review_list = await client.get('/api/v1/generation/templates')
            assert review_list.status_code == 200
            assert [item['version'] for item in review_list.json()['items']] == [2]
            reviewed = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/review',
                json={'approved': True, 'note': '已核对公文结构。'},
            )
            assert reviewed.status_code == 200
            assert reviewed.json()['reviewed_by'] == 'api-reviewer'
            assert reviewed.json()['review_note'] == '已核对公文结构。'

            current['principal'] = admin
            published = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/publish'
            )
            assert published.status_code == 200
            assert published.json()['status'] == 'published'
            assert published.json()['enabled'] is True
            disabled = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/disable'
            )
            assert disabled.status_code == 200
            assert disabled.json()['status'] == 'inactive'
            assert disabled.json()['enabled'] is False
            enabled = await client.post(
                f'/api/v1/generation/templates/{template_id}/versions/2/enable'
            )
            assert enabled.status_code == 200
            assert enabled.json()['enabled'] is True

            listed = await client.get(
                '/api/v1/generation/templates',
                params={
                    'kind': 'answer',
                    'status': 'published',
                    'enabled': 'true',
                    'search': '公文',
                },
            )
            assert listed.status_code == 200
            assert listed.json()['total'] == 1
            assert listed.json()['items'][0]['template_id'] == template_id

            current['principal'] = _principal(
                role=BusinessRole.DATA_PREPARER,
                subject='scoped-preparer',
                graph_scopes={'books-graph'},
            )
            scoped_list = await client.get('/api/v1/generation/templates')
            assert scoped_list.status_code == 200
            assert [item['template_id'] for item in scoped_list.json()['items']] == [template_id]
            assert scoped_list.json()['items'][0]['version'] == 2
            hidden_draft = await client.get(
                f'/api/v1/generation/templates/{template_id}', params={'version': 1}
            )
            assert hidden_draft.status_code == 404
            wrong_scope = await client.get(
                '/api/v1/generation/templates', params={'graph_scope': 'other-graph'}
            )
            assert wrong_scope.status_code == 403

            current['principal'] = _principal(role=BusinessRole.REVIEWER, subject='api-reviewer')
            reviewer_list = await client.get('/api/v1/generation/templates')
            assert reviewer_list.status_code == 200
            assert reviewer_list.json()['items'] == []
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_request_resolution_validates_refs_and_keeps_legacy_identity(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'resolution.db'))
    try:
        snapshot, _ = create_snapshot_and_task(repository)
        think_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.THINK,
            content='按步骤整理证据。',
        )
        answer_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按公文结构回答。',
        )
        request = _template_request(snapshot, think_template, answer_template)
        payload = request.model_dump(mode='json')
        assert 'think_template_ref' in payload
        assert request.answer_template is None
        resolved = resolve_generation_request_templates(repository, request)
        assert resolved.think_template == '按步骤整理证据。'
        assert resolved.think_template_version == generation_template_version_label(
            think_template.template_id, 1
        )
        assert resolved.answer_template == '按公文结构回答。'
        assert resolved.answer_template_version == generation_template_version_label(
            answer_template.template_id, 1
        )
        assert resolved.answer_template_ref == request.answer_template_ref

        legacy = GenerationRequest(
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            coverage_goals=['关系识别'],
            think_template_version='think-v1',
            think_template='旧版思维模板。',
            answer_template_version='answer-v1',
            answer_template='旧版答案模板。',
        )
        legacy_identity = generation_request_identity_payload(legacy)
        assert 'think_template_ref' not in legacy_identity
        assert 'answer_template_ref' not in legacy_identity

        mismatch = request.model_copy(update={'answer_template': '不一致的正文模板。'})
        with pytest.raises(ValueError, match='does not match referenced'):
            resolve_generation_request_templates(repository, mismatch)

        wrong_kind = request.model_copy(update={'answer_template_ref': request.think_template_ref})
        with pytest.raises(ValueError, match='answer template reference'):
            resolve_generation_request_templates(repository, wrong_kind)

        with pytest.raises(ValueError, match='was not found'):
            resolve_generation_request_templates(
                repository,
                request.model_copy(
                    update={
                        'answer_template_ref': GenerationTemplateReference(
                            template_id=answer_template.template_id, version=2
                        )
                    }
                ),
            )

        draft = repository.create_generation_template(
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Draft template',
                content='草稿模板。',
            )
        )
        with pytest.raises(ValueError, match='published and enabled'):
            resolve_generation_request_templates(
                repository,
                request.model_copy(
                    update={
                        'think_template_ref': GenerationTemplateReference(
                            template_id=draft.template_id, version=1
                        )
                    }
                ),
            )

        disabled = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Disabled template',
            content='停用模板。',
        )
        repository.disable_generation_template(disabled.template_id, 1, actor='admin')
        with pytest.raises(ValueError, match='published and enabled'):
            resolve_generation_request_templates(
                repository,
                request.model_copy(
                    update={
                        'answer_template_ref': GenerationTemplateReference(
                            template_id=disabled.template_id, version=1
                        )
                    }
                ),
            )

        with pytest.raises(ValidationError, match='think_template_ref'):
            GenerationRequest(
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                coverage_goals=['关系识别'],
                include_think=False,
                think_template_ref=request.think_template_ref,
                answer_template_ref=request.answer_template_ref,
            )
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_pins_resolved_templates_and_stays_reproducible_after_changes(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'pinning.db'))
    samples = DatasetSampleRepository(repository)
    snapshot, task = create_snapshot_and_task(repository)
    try:
        think_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.THINK,
            content='按步骤整理证据依据。',
        )
        answer_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按训练公文结构生成答案。',
        )
        request = resolve_generation_request_templates(
            repository,
            _template_request(snapshot, think_template, answer_template),
        )
        graphiti = FakeGraphiti()
        document_store = FakeDocumentStore()
        save_relation_review_for_test(repository, graphiti, document_store)
        outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '最终答案。'])

        async def llm_call(prompt: str) -> str:
            return next(outputs)

        service = GenerationService(
            business_repository=repository,
            sample_repository=samples,
            graphiti=graphiti,
            document_store=cast(DocumentStore, document_store),
            allowed_corpus_ids={'books'},
            llm_call=llm_call,
            model_id='test-model',
        )
        result = await service.generate(str(task.task_id), request)
        sample = samples.get(result.sample_ids[0])
        assert sample is not None

        think_label = generation_template_version_label(think_template.template_id, 1)
        answer_label = generation_template_version_label(answer_template.template_id, 1)
        assert sample.metadata['think_template_id'] == str(think_template.template_id)
        assert sample.metadata['think_template_registry_version'] == 1
        assert sample.metadata['think_template_version'] == think_label
        assert sample.metadata['think_template_snapshot'] == '按步骤整理证据依据。'
        assert (
            sample.metadata['think_template_sha256']
            == hashlib.sha256('按步骤整理证据依据。'.encode()).hexdigest()
        )
        assert sample.metadata['think_template_ref'] == {
            'template_id': str(think_template.template_id),
            'version': 1,
        }
        assert sample.metadata['answer_template_id'] == str(answer_template.template_id)
        assert sample.metadata['answer_template_registry_version'] == 1
        assert sample.metadata['answer_template_version'] == answer_label
        assert sample.metadata['answer_template_snapshot'] == '按训练公文结构生成答案。'
        assert (
            sample.metadata['answer_template_sha256']
            == hashlib.sha256('按训练公文结构生成答案。'.encode()).hexdigest()
        )
        assert sample.metadata['answer_template_ref'] == {
            'template_id': str(answer_template.template_id),
            'version': 1,
        }
        assert sample.provenance.generation_stages['think'].prompt_version == (
            f'{think_label}.{hashlib.sha256("按步骤整理证据依据。".encode()).hexdigest()}'
        )
        assert sample.provenance.generation_stages['answer'].prompt_version == (
            f'{answer_label}.{hashlib.sha256("按训练公文结构生成答案。".encode()).hexdigest()}'
        )
        assert {
            'answer_template_id',
            'answer_template_ref',
            'answer_template_registry_version',
            'answer_template_sha256',
            'think_template_id',
            'think_template_ref',
            'think_template_registry_version',
            'think_template_sha256',
        } <= EXPORT_METADATA_KEYS

        version_two = repository.create_generation_template_version(
            think_template.template_id,
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.THINK,
                name='Think template',
                content='新的版本内容。',
                reviewer='reviewer-b',
            ),
            expected_version=1,
            actor='admin',
        )
        _publish_generation_template(repository, version_two)
        repository.disable_generation_template(think_template.template_id, 1, actor='admin')
        with pytest.raises(ValueError, match='published and enabled'):
            resolve_generation_request_templates(
                repository,
                _template_request(snapshot, think_template, answer_template),
            )
        changed_request = resolve_generation_request_templates(
            repository,
            _template_request(snapshot, version_two, answer_template),
        )
        assert changed_request.think_template == '新的版本内容。'
        unchanged = samples.get(result.sample_ids[0])
        assert unchanged is not None
        assert unchanged.metadata['think_template_registry_version'] == 1
        assert unchanged.metadata['think_template_snapshot'] == '按步骤整理证据依据。'
        plan = plan_regeneration(unchanged)
        assert plan.think is not None
        assert plan.think.template == '按步骤整理证据依据。'
        assert plan.answer.template == '按训练公文结构生成答案。'
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_endpoint_snapshots_template_version_before_registry_changes(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'enqueue-template.db')
    repository = BusinessRepository(database_path)
    queue = SQLiteJobQueue(database_path)
    try:
        snapshot, task = create_snapshot_and_task(repository)
        think_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.THINK,
            content='按步骤整理证据依据。',
        )
        answer_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按训练公文结构生成答案。',
        )
        request = _template_request(snapshot, think_template, answer_template)
        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            cast(Any, FakeSettings()),
            _principal(),
            queue,
        )
        queued = queue.get(response.job_id)
        assert queued.status is JobStatus.QUEUED
        queued_request = GenerationRequest.model_validate(queued.payload['request'])
        assert queued_request.think_template == '按步骤整理证据依据。'
        assert queued_request.answer_template == '按训练公文结构生成答案。'
        assert queued_request.answer_template_version == generation_template_version_label(
            answer_template.template_id, 1
        )
        assert _generation_job_identity_verifiable(queued)
        queued_payload_before = json.dumps(queued.payload, sort_keys=True)

        version_two = repository.create_generation_template_version(
            answer_template.template_id,
            GenerationTemplateCreate(
                template_kind=GenerationTemplateKind.ANSWER,
                name='Answer template',
                content='新的答案模板内容。',
            ),
            expected_version=1,
            actor='admin',
        )
        _publish_generation_template(repository, version_two)
        repository.disable_generation_template(answer_template.template_id, 1, actor='admin')
        reloaded = queue.get(response.job_id)
        assert json.dumps(reloaded.payload, sort_keys=True) == queued_payload_before
        resolved_from_snapshot = GenerationRequest.model_validate(reloaded.payload['request'])
        assert resolved_from_snapshot.answer_template == '按训练公文结构生成答案。'

        samples = DatasetSampleRepository(repository)
        graphiti = FakeGraphiti()
        document_store = FakeDocumentStore()
        save_relation_review_for_test(repository, graphiti, document_store)
        outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '最终答案。'])

        async def llm_call(prompt: str) -> str:
            return next(outputs)

        service = GenerationService(
            business_repository=repository,
            sample_repository=samples,
            graphiti=graphiti,
            document_store=cast(DocumentStore, document_store),
            allowed_corpus_ids={'books'},
            llm_call=llm_call,
            model_id='test-model',
        )
        result = await service.generate(str(task.task_id), resolved_from_snapshot)
        sample = samples.get(result.sample_ids[0])
        assert sample is not None
        assert sample.metadata['answer_template_registry_version'] == 1
        assert sample.metadata['answer_template_snapshot'] == '按训练公文结构生成答案。'
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_generation_endpoint_rejects_invalid_template_references(tmp_path) -> None:
    database_path = str(tmp_path / 'invalid-template-ref.db')
    repository = BusinessRepository(database_path)
    queue = SQLiteJobQueue(database_path)
    try:
        snapshot, task = create_snapshot_and_task(repository)
        think_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.THINK,
            content='按步骤整理证据依据。',
        )
        answer_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按训练公文结构生成答案。',
        )
        wrong_kind = _template_request(snapshot, think_template, answer_template)
        wrong_kind = wrong_kind.model_copy(
            update={'answer_template_ref': wrong_kind.think_template_ref}
        )
        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                wrong_kind,
                repository,
                cast(Any, FakeSettings()),
                _principal(),
                queue,
            )
        assert error.value.status_code == 422
        assert 'answer template reference' in str(error.value.detail)
        assert queue.list_jobs(job_type='dataset_generation') == []
        assert repository.get_task(task.task_id).status is TaskStatus.QUEUED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_multi_turn_generation_uses_resolved_registry_templates(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'multi-turn-template.db'))
    samples = DatasetSampleRepository(repository)
    snapshot, task = create_snapshot_and_task(repository)
    try:
        think_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.THINK,
            content='逐步核对证据并标注限制。',
        )
        answer_template = _create_published_template(
            repository,
            kind=GenerationTemplateKind.ANSWER,
            name='Answer template',
            content='按公文结构形成最终回答。',
        )
        request = resolve_generation_request_templates(
            repository,
            _template_request(snapshot, think_template, answer_template).model_copy(
                update={
                    'output_mode': 'multi_turn',
                    'multi_turn_assistant_turns': 1,
                }
            ),
        )
        graphiti = FakeGraphiti()
        document_store = FakeDocumentStore()
        save_relation_review_for_test(repository, graphiti, document_store)
        prompts: list[str] = []
        outputs = iter(['["实体甲与实体乙有什么关系？"]', '多轮思维内容。', '多轮最终答案。'])

        async def llm_call(prompt: str) -> str:
            prompts.append(prompt)
            return next(outputs)

        service = GenerationService(
            business_repository=repository,
            sample_repository=samples,
            graphiti=graphiti,
            document_store=cast(DocumentStore, document_store),
            allowed_corpus_ids={'books'},
            llm_call=llm_call,
            model_id='test-model',
        )
        result = await service.generate(str(task.task_id), request)
        sample = samples.get(result.sample_ids[0])
        assert sample is not None
        assert any('逐步核对证据并标注限制。' in prompt for prompt in prompts)
        assert any('按公文结构形成最终回答。' in prompt for prompt in prompts)
        assert sample.metadata['think_template_registry_version'] == 1
        assert sample.metadata['answer_template_registry_version'] == 1
        assert (
            sample.metadata['think_template_sha256']
            == hashlib.sha256('逐步核对证据并标注限制。'.encode()).hexdigest()
        )
        assert (
            sample.metadata['answer_template_sha256']
            == hashlib.sha256('按公文结构形成最终回答。'.encode()).hexdigest()
        )
        assert sample.provenance.generation_stages['think'].prompt_version.startswith(
            f'{generation_template_version_label(think_template.template_id, 1)}.'
        )
    finally:
        repository.close()
