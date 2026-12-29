from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient, Response

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    TemplateReviewSeparationError,
    TemplateSubmitterUnknownError,
    TemplateTransitionError,
)
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import Settings

SUBMITTER_ID = 'user-00000000-0000-4000-8000-000000000001'
REVIEWER_ID = 'user-00000000-0000-4000-8000-000000000002'
OTHER_REVIEWER_ID = 'user-00000000-0000-4000-8000-000000000003'

SELF_REVIEW_DETAIL = (
    'scenario template review separation is enabled: the submitter cannot review '
    'this submission; ask another reviewer'
)
LEGACY_SUBMITTER_DETAIL = (
    'scenario template submission has no trusted submitter record; '
    'a data administrator must resubmit this version for review'
)


@pytest.fixture
def repository(tmp_path) -> Iterator[BusinessRepository]:
    value = BusinessRepository(
        str(tmp_path / 'review-separation.db'), scenario_review_separation=True
    )
    yield value
    value.close()


def create_in_review(
    repository: BusinessRepository,
    *,
    name: str = 'Synthetic scenario template',
    actor: str = 'synthetic-submitter',
    actor_id: str | None = SUBMITTER_ID,
) -> ScenarioTemplate:
    template = repository.create_template(ScenarioTemplateCreate(name=name))
    return repository.submit_template_for_review(
        template.template_id, template.version, actor=actor, actor_id=actor_id
    )


def stored_submitter(repository: BusinessRepository, template: ScenarioTemplate) -> str | None:
    row = repository._connection.execute(
        'SELECT submitted_by_user_id FROM scenario_templates WHERE template_id = ? AND version = ?',
        (str(template.template_id), template.version),
    ).fetchone()
    return row['submitted_by_user_id']


def scenario_template_audit_count(repository: BusinessRepository) -> int:
    row = repository._connection.execute(
        'SELECT COUNT(*) AS total FROM audit_events '
        "WHERE action = 'scenario_template_status_changed'"
    ).fetchone()
    return row['total']


def test_settings_review_separation_defaults_off_and_reads_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('LLM_API_KEY', 'synthetic-test-key')
    monkeypatch.delenv('BUSINESS_SCENARIO_REVIEW_SEPARATION', raising=False)

    assert Settings(_env_file=None).business_scenario_review_separation is False  # type: ignore[call-arg]

    monkeypatch.setenv('BUSINESS_SCENARIO_REVIEW_SEPARATION', 'true')

    assert Settings(_env_file=None).business_scenario_review_separation is True  # type: ignore[call-arg]


def test_router_builds_repository_with_configured_review_separation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from graph_service.business import api_dependencies as dependencies_module

    captured: dict[str, object] = {}

    class CapturingRepository:
        def __init__(self, database_path: str, **kwargs: object) -> None:
            captured['database_path'] = database_path
            captured['kwargs'] = kwargs

    monkeypatch.setattr(dependencies_module, 'BusinessRepository', CapturingRepository)
    monkeypatch.setattr(
        dependencies_module,
        'get_settings',
        lambda: SimpleNamespace(
            business_database_path=':memory:',
            business_scenario_review_separation=True,
            business_export_download_validity_days=14,
        ),
    )
    get_business_repository.cache_clear()
    try:
        dependencies_module.get_business_repository()
    finally:
        get_business_repository.cache_clear()

    assert captured == {
        'database_path': ':memory:',
        'kwargs': {
            'scenario_review_separation': True,
            'export_download_validity_days': 14,
        },
    }


def test_default_configuration_keeps_self_review_compatible(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'default-review.db'))
    try:
        template = create_in_review(repository)
        reviewed = repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-submitter',
            actor_id=SUBMITTER_ID,
        )
        published = repository.set_template_status(
            template.template_id,
            template.version,
            TemplateStatus.PUBLISHED,
            actor='synthetic-submitter',
        )

        assert reviewed.status is TemplateStatus.APPROVED
        assert published.status is TemplateStatus.PUBLISHED
        assert stored_submitter(repository, template) == SUBMITTER_ID
    finally:
        repository.close()


def test_enabling_separation_enforces_previously_recorded_submitter(tmp_path) -> None:
    database_path = str(tmp_path / 'upgraded-review.db')
    before_upgrade = BusinessRepository(database_path)
    try:
        template = create_in_review(before_upgrade)
    finally:
        before_upgrade.close()

    after_upgrade = BusinessRepository(database_path, scenario_review_separation=True)
    try:
        with pytest.raises(TemplateReviewSeparationError):
            after_upgrade.review_template(
                template.template_id,
                template.version,
                approved=True,
                actor='synthetic-submitter',
                actor_id=SUBMITTER_ID,
            )
        approved = after_upgrade.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )
        assert approved.status is TemplateStatus.APPROVED
    finally:
        after_upgrade.close()


def test_default_configuration_reviews_legacy_submission_without_submitter(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'default-legacy-review.db'))
    try:
        template = create_in_review(repository)
        repository._connection.execute(
            'UPDATE scenario_templates SET submitted_by_user_id = NULL '
            'WHERE template_id = ? AND version = ?',
            (str(template.template_id), template.version),
        )
        repository._connection.commit()

        approved = repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )

        assert approved.status is TemplateStatus.APPROVED
    finally:
        repository.close()


def test_enabled_separation_fails_closed_without_stable_actor_id(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)

    with pytest.raises(TemplateReviewSeparationError, match='stable authenticated user id'):
        repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-reviewer',
        )
    repository._connection.execute(
        'UPDATE scenario_templates SET submitted_by_user_id = NULL '
        'WHERE template_id = ? AND version = ?',
        (str(template.template_id), template.version),
    )
    repository._connection.commit()
    with pytest.raises(TemplateReviewSeparationError, match='stable authenticated user id'):
        repository.submit_template_for_review(
            template.template_id,
            template.version,
            actor='synthetic-submitter',
        )

    current = repository.get_template(template.template_id, template.version)
    assert current is not None
    assert current.status is TemplateStatus.IN_REVIEW
    assert current.reviewed_by is None


def test_enabled_separation_rejects_self_approval_without_state_change(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)
    audit_count = scenario_template_audit_count(repository)

    with pytest.raises(TemplateReviewSeparationError, match='submitter cannot review'):
        repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-submitter',
            actor_id=SUBMITTER_ID,
        )

    current = repository.get_template(template.template_id, template.version)
    assert current is not None
    assert current.status is TemplateStatus.IN_REVIEW
    assert current.reviewed_at is None
    assert current.reviewed_by is None
    assert current.review_note is None
    assert scenario_template_audit_count(repository) == audit_count


def test_enabled_separation_rejects_self_rejection_without_state_change(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)
    audit_count = scenario_template_audit_count(repository)

    with pytest.raises(TemplateReviewSeparationError, match='submitter cannot review'):
        repository.review_template(
            template.template_id,
            template.version,
            approved=False,
            actor='synthetic-submitter',
            actor_id=SUBMITTER_ID,
            note='Synthetic revision request.',
        )

    current = repository.get_template(template.template_id, template.version)
    assert current is not None
    assert current.status is TemplateStatus.IN_REVIEW
    assert current.reviewed_by is None
    assert current.review_note is None
    assert scenario_template_audit_count(repository) == audit_count


def test_enabled_separation_allows_independent_review_and_keeps_lifecycle(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)

    reviewed = repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
    )
    published = repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-submitter',
    )
    deactivated = repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.INACTIVE,
        actor='synthetic-submitter',
    )
    republished = repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-submitter',
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope='synthetic-graph',
        )
    )
    copied = repository.create_template_version(
        template.template_id,
        ScenarioTemplateCreate(name='Synthetic scenario template copy'),
        expected_version=template.version,
    )

    assert reviewed.status is TemplateStatus.APPROVED
    assert published.status is TemplateStatus.PUBLISHED
    assert deactivated.status is TemplateStatus.INACTIVE
    assert republished.status is TemplateStatus.PUBLISHED
    assert snapshot.template_version == template.version
    assert copied.version == template.version + 1


def test_separation_uses_stable_user_id_not_display_username(
    repository: BusinessRepository,
) -> None:
    same_name_different_user = create_in_review(repository, actor='shared-display-name')
    reviewed = repository.review_template(
        same_name_different_user.template_id,
        same_name_different_user.version,
        approved=True,
        actor='shared-display-name',
        actor_id=REVIEWER_ID,
    )

    another_template = create_in_review(repository, name='Second synthetic template', actor='alice')
    with pytest.raises(TemplateReviewSeparationError):
        repository.review_template(
            another_template.template_id,
            another_template.version,
            approved=True,
            actor='bob',
            actor_id=SUBMITTER_ID,
        )

    assert reviewed.reviewed_by == 'shared-display-name'


def test_separation_tracks_the_latest_resubmission_of_one_version(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)
    repository.review_template(
        template.template_id,
        template.version,
        approved=False,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
        note='Synthetic revision request.',
    )
    resubmitted = repository.submit_template_for_review(
        template.template_id,
        template.version,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
    )
    reviewed_by_original_submitter = repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-submitter',
        actor_id=SUBMITTER_ID,
    )

    assert resubmitted.submitted_at is not None
    assert stored_submitter(repository, template) == REVIEWER_ID
    assert reviewed_by_original_submitter.status is TemplateStatus.APPROVED

    second = create_in_review(repository, name='Second synthetic template')
    repository.review_template(
        second.template_id,
        second.version,
        approved=False,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
        note='Synthetic revision request.',
    )
    repository.submit_template_for_review(
        second.template_id,
        second.version,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
    )
    with pytest.raises(TemplateReviewSeparationError):
        repository.review_template(
            second.template_id,
            second.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )


def test_legacy_in_review_submission_without_submitter_requires_resubmission(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)
    repository._connection.execute(
        'UPDATE scenario_templates SET submitted_by_user_id = NULL '
        'WHERE template_id = ? AND version = ?',
        (str(template.template_id), template.version),
    )
    repository._connection.commit()

    with pytest.raises(TemplateSubmitterUnknownError) as blocked:
        repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )
    assert str(blocked.value) == LEGACY_SUBMITTER_DETAIL
    current = repository.get_template(template.template_id, template.version)
    assert current is not None
    assert current.status is TemplateStatus.IN_REVIEW

    recovered = repository.submit_template_for_review(
        template.template_id,
        template.version,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
    )
    assert recovered.status is TemplateStatus.IN_REVIEW
    assert stored_submitter(repository, template) == REVIEWER_ID

    with pytest.raises(TemplateReviewSeparationError):
        repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )
    approved = repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-other-reviewer',
        actor_id=OTHER_REVIEWER_ID,
    )
    assert approved.status is TemplateStatus.APPROVED


def test_legacy_published_template_without_submitter_remains_usable(
    repository: BusinessRepository,
) -> None:
    template = create_in_review(repository)
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
        actor_id=REVIEWER_ID,
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='synthetic-admin'
    )
    repository._connection.execute(
        'UPDATE scenario_templates SET submitted_by_user_id = NULL '
        'WHERE template_id = ? AND version = ?',
        (str(template.template_id), template.version),
    )
    repository._connection.commit()

    listed = repository.list_templates()
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope='synthetic-graph',
        )
    )

    assert [item.template_id for item in listed] == [template.template_id]
    assert snapshot.template_id == template.template_id


def test_submitted_by_column_migrates_from_legacy_template_table(tmp_path) -> None:
    database_path = str(tmp_path / 'legacy-template-review.db')
    legacy_connection = sqlite3.connect(database_path)
    legacy_connection.execute(
        """CREATE TABLE scenario_templates (
            template_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            status TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            published_at TEXT,
            PRIMARY KEY (template_id, version)
        )"""
    )
    legacy_connection.execute(
        'INSERT INTO scenario_templates VALUES (?, ?, ?, ?, ?, ?, ?)',
        (
            '10000000-0000-4000-8000-000000000001',
            1,
            'published',
            json.dumps(
                {
                    'name': 'Synthetic legacy template',
                    'description': '',
                    'initial_situation': {},
                    'forces': [],
                    'objectives': [],
                    'constraints': [],
                    'parameters': {},
                    'source_reference': '',
                }
            ),
            '2026-01-01T00:00:00+00:00',
            '2026-01-02T00:00:00+00:00',
            '2026-01-02T00:00:00+00:00',
        ),
    )
    legacy_connection.commit()
    legacy_connection.close()

    migrated = BusinessRepository(database_path, scenario_review_separation=True)
    try:
        template = migrated.get_template(UUID('10000000-0000-4000-8000-000000000001'), 1)
        assert template is not None
        columns = {
            row['name']
            for row in migrated._connection.execute('PRAGMA table_info(scenario_templates)')
        }
        snapshot = migrated.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=template.version,
                graph_scope='synthetic-graph',
            )
        )

        assert template.status is TemplateStatus.PUBLISHED
        assert 'submitted_by_user_id' in columns
        assert stored_submitter(migrated, template) is None
        assert snapshot.template_version == 1
    finally:
        migrated.close()


def test_concurrent_self_and_independent_review_are_serialized(tmp_path) -> None:
    database_path = str(tmp_path / 'concurrent-review.db')
    first = BusinessRepository(database_path, scenario_review_separation=True)
    second = BusinessRepository(database_path, scenario_review_separation=True)
    try:
        template = create_in_review(first)
        barrier = threading.Barrier(2)

        def review(repository: BusinessRepository, actor: str, actor_id: str):
            barrier.wait(timeout=5)
            try:
                return repository.review_template(
                    template.template_id,
                    template.version,
                    approved=True,
                    actor=actor,
                    actor_id=actor_id,
                )
            except (TemplateReviewSeparationError, TemplateTransitionError) as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(review, first, 'synthetic-submitter', SUBMITTER_ID),
                executor.submit(review, second, 'synthetic-reviewer', REVIEWER_ID),
            ]
            outcomes = [future.result() for future in futures]

        approved = [value for value in outcomes if isinstance(value, ScenarioTemplate)]
        blocked = [value for value in outcomes if isinstance(value, Exception)]
        current = first.get_template(template.template_id, template.version)

        assert len(approved) == 1
        assert len(blocked) == 1
        assert current is not None
        assert current.status is TemplateStatus.APPROVED
        assert current.reviewed_by == 'synthetic-reviewer'
    finally:
        second.close()
        first.close()


def test_concurrent_legacy_recovery_submissions_record_one_submitter(tmp_path) -> None:
    database_path = str(tmp_path / 'concurrent-recovery.db')
    first = BusinessRepository(database_path, scenario_review_separation=True)
    second = BusinessRepository(database_path, scenario_review_separation=True)
    try:
        template = create_in_review(first)
        first._connection.execute(
            'UPDATE scenario_templates SET submitted_by_user_id = NULL '
            'WHERE template_id = ? AND version = ?',
            (str(template.template_id), template.version),
        )
        first._connection.commit()
        barrier = threading.Barrier(2)

        def resubmit(repository: BusinessRepository, actor_id: str):
            barrier.wait(timeout=5)
            try:
                return repository.submit_template_for_review(
                    template.template_id,
                    template.version,
                    actor=actor_id,
                    actor_id=actor_id,
                )
            except TemplateTransitionError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                REVIEWER_ID: executor.submit(resubmit, first, REVIEWER_ID),
                OTHER_REVIEWER_ID: executor.submit(resubmit, second, OTHER_REVIEWER_ID),
            }
            outcomes = {actor_id: future.result() for actor_id, future in futures.items()}

        recorded = stored_submitter(first, template)
        successes = [
            actor_id for actor_id, value in outcomes.items() if isinstance(value, ScenarioTemplate)
        ]
        conflicts = [
            actor_id
            for actor_id, value in outcomes.items()
            if isinstance(value, TemplateTransitionError)
        ]

        assert len(successes) == 1
        assert len(conflicts) == 1
        assert recorded == successes[0]
    finally:
        second.close()
        first.close()


@asynccontextmanager
async def review_api(
    tmp_path, *, separation: bool, principal: BusinessPrincipal
) -> AsyncIterator[tuple[AsyncClient, dict[str, BusinessPrincipal], BusinessRepository]]:
    repository = BusinessRepository(
        str(tmp_path / ('api-separation.db' if separation else 'api-default.db')),
        scenario_review_separation=separation,
    )
    current = {'principal': principal}
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: current['principal']
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://review-separation.test'
        ) as client:
            yield client, current, repository
    finally:
        app.dependency_overrides.pop(get_business_repository, None)
        app.dependency_overrides.pop(get_business_principal, None)
        repository.close()


def principal(subject: str, user_id: str, role: BusinessRole) -> BusinessPrincipal:
    return BusinessPrincipal(subject=subject, user_id=user_id, roles={role})


@pytest.mark.asyncio
async def test_api_rejects_self_review_with_actionable_detail_and_no_state_change(
    tmp_path,
) -> None:
    submitter = principal('synthetic-submitter', SUBMITTER_ID, BusinessRole.SYSTEM_ADMIN)
    async with review_api(tmp_path, separation=True, principal=submitter) as (client, current, _):
        created = await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Synthetic API template'}
        )
        template_id = created.json()['template_id']
        submitted = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/submit'
        )
        self_review = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )
        pending = await client.get(f'/api/v1/scenarios/templates/{template_id}')

        current['principal'] = principal('synthetic-reviewer', REVIEWER_ID, BusinessRole.REVIEWER)
        reviewed = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )
        current['principal'] = submitter
        published = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/publish'
        )

    assert created.status_code == 201
    assert submitted.status_code == 200
    assert self_review.status_code == 403
    assert self_review.json() == {'detail': SELF_REVIEW_DETAIL}
    assert pending.json()['status'] == 'in_review'
    assert pending.json()['reviewed_by'] is None
    assert reviewed.status_code == 200
    assert reviewed.json()['status'] == 'approved'
    assert published.status_code == 200
    assert published.json()['status'] == 'published'


@pytest.mark.asyncio
async def test_api_default_configuration_still_allows_self_review(tmp_path) -> None:
    submitter = principal('synthetic-submitter', SUBMITTER_ID, BusinessRole.SYSTEM_ADMIN)
    async with review_api(tmp_path, separation=False, principal=submitter) as (client, _, _):
        created = await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Synthetic default template'}
        )
        template_id = created.json()['template_id']
        submitted = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/submit'
        )
        reviewed = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )

    assert submitted.status_code == 200
    assert reviewed.status_code == 200
    assert reviewed.json()['status'] == 'approved'


@pytest.mark.asyncio
async def test_api_legacy_submission_recovery_is_explicit_and_legal(tmp_path) -> None:
    admin = principal('synthetic-admin', SUBMITTER_ID, BusinessRole.SYSTEM_ADMIN)
    async with review_api(tmp_path, separation=True, principal=admin) as (client, current, repo):
        created = await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Synthetic legacy API template'}
        )
        template_id = created.json()['template_id']
        await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/submit')
        repo._connection.execute(
            'UPDATE scenario_templates SET submitted_by_user_id = NULL '
            'WHERE template_id = ? AND version = 1',
            (template_id,),
        )
        repo._connection.commit()

        current['principal'] = principal('synthetic-reviewer', REVIEWER_ID, BusinessRole.REVIEWER)
        blocked = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )

        current['principal'] = admin
        recovered = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/submit'
        )
        self_review = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )

        current['principal'] = principal(
            'synthetic-other-reviewer', OTHER_REVIEWER_ID, BusinessRole.REVIEWER
        )
        approved = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )

    assert blocked.status_code == 409
    assert blocked.json() == {'detail': LEGACY_SUBMITTER_DETAIL}
    assert recovered.status_code == 200
    assert self_review.status_code == 403
    assert approved.status_code == 200
    assert approved.json()['status'] == 'approved'


# Distinct single-role identities and one control identity, disjoint from the
# fixture submitter/reviewer ids above, so review separation never decides a
# matrix cell: only the role under test (or the permitted control) does.
ROLE_USER_IDS = {
    BusinessRole.DATA_ADMIN: 'user-00000000-0000-4000-8000-000000000011',
    BusinessRole.DATA_PREPARER: 'user-00000000-0000-4000-8000-000000000012',
    BusinessRole.REVIEWER: 'user-00000000-0000-4000-8000-000000000013',
    BusinessRole.READ_ONLY: 'user-00000000-0000-4000-8000-000000000014',
    BusinessRole.SYSTEM_ADMIN: 'user-00000000-0000-4000-8000-000000000015',
}
CONTROL_USER_ID = 'user-00000000-0000-4000-8000-000000000020'
INSUFFICIENT_ROLE_DETAIL = {'detail': 'insufficient business role'}
TRANSITION_OPERATIONS = frozenset({'submit', 'review', 'publish', 'disable'})


@dataclass(frozen=True)
class TemplateWriteOperation:
    """Expected scenario-template write contract, declared independently of the router.

    Permissions follow the documented product contract: ``data_admin`` and
    ``system_admin`` create, copy, submit, publish and deactivate templates,
    ``reviewer`` and ``system_admin`` review them, and ``data_preparer`` and
    ``read_only`` hold no template write permission.
    """

    name: str
    fixture_status: TemplateStatus | None
    permitted_roles: frozenset[BusinessRole]
    success_code: int
    result_status: TemplateStatus


TEMPLATE_WRITE_OPERATIONS = {
    'create': TemplateWriteOperation(
        'create',
        None,
        frozenset({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}),
        201,
        TemplateStatus.DRAFT,
    ),
    'copy': TemplateWriteOperation(
        'copy',
        TemplateStatus.DRAFT,
        frozenset({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}),
        201,
        TemplateStatus.DRAFT,
    ),
    'submit': TemplateWriteOperation(
        'submit',
        TemplateStatus.DRAFT,
        frozenset({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}),
        200,
        TemplateStatus.IN_REVIEW,
    ),
    'review': TemplateWriteOperation(
        'review',
        TemplateStatus.IN_REVIEW,
        frozenset({BusinessRole.REVIEWER, BusinessRole.SYSTEM_ADMIN}),
        200,
        TemplateStatus.APPROVED,
    ),
    'publish': TemplateWriteOperation(
        'publish',
        TemplateStatus.APPROVED,
        frozenset({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}),
        200,
        TemplateStatus.PUBLISHED,
    ),
    'disable': TemplateWriteOperation(
        'disable',
        TemplateStatus.PUBLISHED,
        frozenset({BusinessRole.DATA_ADMIN, BusinessRole.SYSTEM_ADMIN}),
        200,
        TemplateStatus.INACTIVE,
    ),
}

TEMPLATE_WRITE_MATRIX = [
    pytest.param(operation, role, id=f'{name}-{role.value}')
    for name, operation in TEMPLATE_WRITE_OPERATIONS.items()
    for role in BusinessRole
]


def prepare_template_for(
    repository: BusinessRepository, operation: TemplateWriteOperation
) -> ScenarioTemplate | None:
    if operation.fixture_status is None:
        return None
    if operation.fixture_status is TemplateStatus.DRAFT:
        return repository.create_template(ScenarioTemplateCreate(name='Synthetic matrix template'))
    template = create_in_review(repository, name='Synthetic matrix template')
    if operation.fixture_status is TemplateStatus.IN_REVIEW:
        return template
    template = repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='fixture-reviewer',
        actor_id=REVIEWER_ID,
    )
    if operation.fixture_status is TemplateStatus.APPROVED:
        return template
    assert operation.fixture_status is TemplateStatus.PUBLISHED
    return repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='fixture-publisher',
    )


def template_catalog_state(repository: BusinessRepository) -> tuple[object, ...]:
    templates = [
        tuple(row)
        for row in repository._connection.execute(
            'SELECT template_id, version, status, payload, created_at, updated_at, '
            'published_at, submitted_at, submitted_by_user_id, reviewed_at, '
            'reviewed_by, review_note FROM scenario_templates '
            'ORDER BY template_id, version'
        )
    ]
    audit = repository._connection.execute(
        'SELECT COUNT(*) AS total, COALESCE(MAX(event_id), 0) AS last_event_id FROM audit_events'
    ).fetchone()
    return (
        templates,
        audit['total'],
        audit['last_event_id'],
        scenario_template_audit_count(repository),
    )


async def perform_template_operation(
    client: AsyncClient, operation: TemplateWriteOperation, template: ScenarioTemplate | None
) -> Response:
    if operation.name == 'create':
        return await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Synthetic matrix template'}
        )
    assert template is not None
    base = f'/api/v1/scenarios/templates/{template.template_id}/versions'
    if operation.name == 'copy':
        return await client.post(
            base,
            params={'expected_version': template.version},
            json={'name': 'Synthetic matrix template copy'},
        )
    endpoint = {
        'submit': 'submit',
        'review': 'review',
        'publish': 'publish',
        'disable': 'deactivate',
    }[operation.name]
    if operation.name == 'review':
        return await client.post(f'{base}/{template.version}/{endpoint}', json={'approved': True})
    return await client.post(f'{base}/{template.version}/{endpoint}')


@pytest.mark.asyncio
@pytest.mark.parametrize(('operation', 'role'), TEMPLATE_WRITE_MATRIX)
async def test_single_role_template_write_permission_matrix(
    tmp_path, operation: TemplateWriteOperation, role: BusinessRole
) -> None:
    actor = principal(f'synthetic-{role.value}', ROLE_USER_IDS[role], role)
    async with review_api(tmp_path, separation=True, principal=actor) as (
        client,
        current,
        repository,
    ):
        template = prepare_template_for(repository, operation)
        audit_before = scenario_template_audit_count(repository)
        state_before = template_catalog_state(repository)

        response = await perform_template_operation(client, operation, template)

        if role in operation.permitted_roles:
            assert response.status_code == operation.success_code
            assert response.json()['status'] == operation.result_status.value
            stored_version = 1 if template is None else template.version
            if operation.name == 'copy':
                stored_version += 1
            stored = repository.get_template(UUID(response.json()['template_id']), stored_version)
            assert stored is not None
            assert stored.status is operation.result_status
            if operation.name in TRANSITION_OPERATIONS:
                assert template is not None
                assert operation.fixture_status is not None
                assert scenario_template_audit_count(repository) == audit_before + 1
                event = repository._connection.execute(
                    'SELECT actor, object_ref, details_json FROM audit_events '
                    "WHERE action = 'scenario_template_status_changed' "
                    'ORDER BY event_id DESC LIMIT 1'
                ).fetchone()
                assert event is not None
                assert event['actor'] == actor.subject
                assert event['object_ref'] == (
                    f'scenario-template:{template.template_id}:v{template.version}'
                )
                assert json.loads(event['details_json']) == {
                    'from_status': operation.fixture_status.value,
                    'to_status': operation.result_status.value,
                    'review_note': '',
                }
            else:
                # Creation and copying are not status transitions; the contract
                # writes no scenario-template audit event for them.
                assert scenario_template_audit_count(repository) == audit_before
        else:
            assert response.status_code == 403
            assert response.json() == INSUFFICIENT_ROLE_DETAIL
            assert template_catalog_state(repository) == state_before
            assert scenario_template_audit_count(repository) == audit_before

            # A permitted control principal accepts the same fixture, proving the
            # denied operation was otherwise a legal transition.
            control_role = (
                BusinessRole.REVIEWER if operation.name == 'review' else BusinessRole.DATA_ADMIN
            )
            current['principal'] = principal(
                'synthetic-matrix-control', CONTROL_USER_ID, control_role
            )
            control = await perform_template_operation(client, operation, template)
            assert control.status_code == operation.success_code


def system_settings_audit_count(repository: BusinessRepository) -> int:
    row = repository._connection.execute(
        'SELECT COUNT(*) AS total FROM audit_events '
        "WHERE action = 'business_system_settings_updated'"
    ).fetchone()
    return row['total']


def test_stored_review_separation_setting_defaults_off_and_overrides_environment(tmp_path) -> None:
    database_path = str(tmp_path / 'stored-setting.db')
    repository = BusinessRepository(database_path)
    try:
        assert repository.scenario_review_separation_enabled() is False
        assert repository.get_system_settings() == {}

        repository.update_system_settings(
            {'scenario_review_separation': True}, actor='synthetic-admin'
        )
        stored = repository.get_system_settings()['scenario_review_separation']

        assert repository.scenario_review_separation_enabled() is True
        assert stored['value'] == 'true'
        assert stored['updated_by'] == 'synthetic-admin'
        assert stored['updated_at']
    finally:
        repository.close()

    environment_default = BusinessRepository(database_path, scenario_review_separation=True)
    try:
        # A saved value wins over the deployment default in both directions.
        assert environment_default.scenario_review_separation_enabled() is True
        environment_default.update_system_settings(
            {'scenario_review_separation': False}, actor='synthetic-admin'
        )
        assert environment_default.scenario_review_separation_enabled() is False
    finally:
        environment_default.close()


def test_runtime_setting_blocks_self_review_and_allows_another_reviewer(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'runtime-review.db'))
    try:
        default_off = create_in_review(repository, name='Synthetic default-off template')
        self_approved = repository.review_template(
            default_off.template_id,
            default_off.version,
            approved=True,
            actor='synthetic-submitter',
            actor_id=SUBMITTER_ID,
        )
        assert self_approved.status is TemplateStatus.APPROVED

        enabled = create_in_review(repository, name='Synthetic enabled template')
        repository.update_system_settings(
            {'scenario_review_separation': True}, actor='synthetic-admin'
        )
        with pytest.raises(TemplateReviewSeparationError, match='submitter cannot review'):
            repository.review_template(
                enabled.template_id,
                enabled.version,
                approved=True,
                actor='synthetic-submitter',
                actor_id=SUBMITTER_ID,
            )
        approved = repository.review_template(
            enabled.template_id,
            enabled.version,
            approved=True,
            actor='synthetic-reviewer',
            actor_id=REVIEWER_ID,
        )
        assert approved.status is TemplateStatus.APPROVED

        repository.update_system_settings(
            {'scenario_review_separation': False}, actor='synthetic-admin'
        )
        disabled_again = create_in_review(repository, name='Synthetic disabled-again template')
        compatible = repository.review_template(
            disabled_again.template_id,
            disabled_again.version,
            approved=True,
            actor='synthetic-submitter',
            actor_id=SUBMITTER_ID,
        )
        assert compatible.status is TemplateStatus.APPROVED
    finally:
        repository.close()


def test_runtime_setting_update_is_audited_only_when_the_value_changes(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'setting-audit.db'))
    try:
        repository.update_system_settings(
            {'scenario_review_separation': True}, actor='synthetic-admin'
        )
        assert system_settings_audit_count(repository) == 1
        event = repository._connection.execute(
            'SELECT actor, object_ref, details_json FROM audit_events '
            "WHERE action = 'business_system_settings_updated' ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
        assert event is not None
        assert event['actor'] == 'synthetic-admin'
        assert event['object_ref'] == '/api/v1/system-settings'
        assert json.loads(event['details_json']) == {
            'changed': {'scenario_review_separation': {'from': None, 'to': 'true'}}
        }

        repository.update_system_settings(
            {'scenario_review_separation': True}, actor='synthetic-admin'
        )
        assert system_settings_audit_count(repository) == 1

        repository.update_system_settings(
            {'scenario_review_separation': False}, actor='synthetic-other-admin'
        )
        assert system_settings_audit_count(repository) == 2
    finally:
        repository.close()


def test_runtime_setting_rejects_unknown_keys_without_partial_write(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'setting-validation.db'))
    try:
        with pytest.raises(ValueError, match='unknown system setting'):
            repository.update_system_settings(
                {'scenario_review_separation': True, 'unknown_setting': True},
                actor='synthetic-admin',
            )
        assert repository.get_system_settings() == {}
        assert system_settings_audit_count(repository) == 0
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_api_system_settings_defaults_off_and_requires_system_admin(tmp_path) -> None:
    admin = principal('synthetic-admin', SUBMITTER_ID, BusinessRole.SYSTEM_ADMIN)
    async with review_api(tmp_path, separation=False, principal=admin) as (client, current, _):
        initial = await client.get('/api/v1/system-settings')
        current['principal'] = principal('synthetic-reviewer', REVIEWER_ID, BusinessRole.REVIEWER)
        denied_read = await client.get('/api/v1/system-settings')
        denied_write = await client.patch(
            '/api/v1/system-settings', json={'scenario_review_separation': True}
        )
        current['principal'] = admin
        updated = await client.patch(
            '/api/v1/system-settings', json={'scenario_review_separation': True}
        )
        after = await client.get('/api/v1/system-settings')
        unknown = await client.patch('/api/v1/system-settings', json={'unknown_setting': True})
        null_value = await client.patch(
            '/api/v1/system-settings', json={'scenario_review_separation': None}
        )

    assert initial.status_code == 200
    assert initial.json()['scenario_review_separation'] is False
    assert initial.json()['scenario_review_separation_override'] is None
    assert denied_read.status_code == 403
    assert denied_write.status_code == 403
    assert updated.status_code == 200
    assert updated.json()['scenario_review_separation'] is True
    assert updated.json()['scenario_review_separation_override'] is True
    assert updated.json()['scenario_review_separation_updated_by'] == 'synthetic-admin'
    assert after.json()['scenario_review_separation'] is True
    assert unknown.status_code == 422
    assert null_value.status_code == 422


@pytest.mark.asyncio
async def test_api_four_eyes_setting_blocks_self_review_after_toggle(tmp_path) -> None:
    admin = principal('synthetic-admin', SUBMITTER_ID, BusinessRole.SYSTEM_ADMIN)
    async with review_api(tmp_path, separation=False, principal=admin) as (client, current, _):
        created = await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Synthetic toggle template'}
        )
        template_id = created.json()['template_id']
        submitted = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/submit'
        )
        enabled = await client.patch(
            '/api/v1/system-settings', json={'scenario_review_separation': True}
        )
        self_review = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )
        current['principal'] = principal('synthetic-reviewer', REVIEWER_ID, BusinessRole.REVIEWER)
        other_review = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
            json={'approved': True},
        )

    assert submitted.status_code == 200
    assert enabled.status_code == 200
    assert self_review.status_code == 403
    assert self_review.json() == {'detail': SELF_REVIEW_DETAIL}
    assert other_review.status_code == 200
    assert other_review.json()['status'] == 'approved'


def test_read_only_legacy_database_without_settings_table_uses_deployment_default(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'legacy-read-only.db')
    legacy = sqlite3.connect(database_path)
    legacy.execute('CREATE TABLE unrelated (value TEXT)')
    legacy.commit()
    legacy.close()

    repository = BusinessRepository(database_path, read_only=True, scenario_review_separation=True)
    try:
        assert repository.get_system_settings() == {}
        assert repository.scenario_review_separation_enabled() is True
    finally:
        repository.close()
