from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import pytest

from graph_service.business.models import (
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository, TemplateTransitionError

Operation = Literal['approve', 'reject', 'publish', 'disable']

TARGET_STATUS: dict[Operation, TemplateStatus] = {
    'approve': TemplateStatus.APPROVED,
    'reject': TemplateStatus.REJECTED,
    'publish': TemplateStatus.PUBLISHED,
    'disable': TemplateStatus.INACTIVE,
}
ACTOR: dict[Operation, str] = {
    'approve': 'synthetic-approver',
    'reject': 'synthetic-reviewer',
    'publish': 'synthetic-publisher',
    'disable': 'synthetic-publisher',
}
REVIEW_NOTE: dict[Operation, str] = {
    'approve': '',
    'reject': 'Synthetic rejection note.',
    'publish': '',
    'disable': '',
}


@dataclass(frozen=True)
class TransitionRace:
    source: TemplateStatus
    left: Operation
    right: Operation


@pytest.mark.parametrize(
    'race',
    [
        pytest.param(
            TransitionRace(TemplateStatus.IN_REVIEW, 'approve', 'reject'),
            id='review-approve-vs-reject',
        ),
        pytest.param(
            TransitionRace(TemplateStatus.APPROVED, 'approve', 'publish'),
            id='approve-vs-publish',
        ),
        pytest.param(
            TransitionRace(TemplateStatus.PUBLISHED, 'approve', 'disable'),
            id='approve-vs-disable',
        ),
    ],
)
def test_two_connection_transition_race_commits_once_with_matching_audit(
    tmp_path, race: TransitionRace
) -> None:
    database_path = str(tmp_path / 'template-transition-race.db')
    setup = BusinessRepository(database_path)
    try:
        template = _template_at(setup, race.source)
        baseline_event_id = setup._connection.execute(
            'SELECT COALESCE(MAX(event_id), 0) AS last_event_id FROM audit_events'
        ).fetchone()['last_event_id']
    finally:
        setup.close()

    first = BusinessRepository(database_path)
    second = BusinessRepository(database_path)
    assert first._connection is not second._connection
    try:
        barrier = threading.Barrier(2)

        def attempt(
            repository: BusinessRepository, operation: Operation
        ) -> tuple[Operation, ScenarioTemplate | TemplateTransitionError]:
            barrier.wait(timeout=15)
            try:
                return operation, _perform(repository, template, operation)
            except TemplateTransitionError as error:
                return operation, error

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(attempt, first, race.left),
                executor.submit(attempt, second, race.right),
            ]
            outcomes = [future.result(timeout=30) for future in futures]

        winners: list[tuple[Operation, ScenarioTemplate]] = [
            (operation, value)
            for operation, value in outcomes
            if isinstance(value, ScenarioTemplate)
        ]
        conflicts: list[tuple[Operation, TemplateTransitionError]] = [
            (operation, value)
            for operation, value in outcomes
            if isinstance(value, TemplateTransitionError)
        ]
        assert len(winners) == 1
        assert len(conflicts) == 1
        winner_operation, winner = winners[0]
        assert winner.status is TARGET_STATUS[winner_operation]

        persisted = first.get_template(template.template_id, template.version)
        assert persisted is not None
        assert persisted.status is winner.status
        assert persisted.updated_at == winner.updated_at

        audit_rows = first._connection.execute(
            'SELECT actor, object_ref, details_json FROM audit_events '
            "WHERE action = 'scenario_template_status_changed' AND event_id > ? "
            'ORDER BY event_id',
            (baseline_event_id,),
        ).fetchall()
        assert len(audit_rows) == 1
        event = audit_rows[0]
        assert event['actor'] == ACTOR[winner_operation]
        assert event['object_ref'] == (
            f'scenario-template:{template.template_id}:v{template.version}'
        )
        assert json.loads(event['details_json']) == {
            'from_status': race.source.value,
            'to_status': persisted.status.value,
            'review_note': REVIEW_NOTE[winner_operation],
        }

        if persisted.status is TemplateStatus.PUBLISHED:
            assert persisted.published_at is not None
        else:
            assert persisted.published_at == template.published_at
        if persisted.status in (TemplateStatus.APPROVED, TemplateStatus.REJECTED):
            assert persisted.reviewed_by == ACTOR[winner_operation]
            assert persisted.review_note == REVIEW_NOTE[winner_operation]
        assert first._connection.in_transaction is False
        assert second._connection.in_transaction is False
    finally:
        second.close()
        first.close()


def _template_at(repository: BusinessRepository, status: TemplateStatus) -> ScenarioTemplate:
    template = repository.create_template(
        ScenarioTemplateCreate(name='Synthetic transition race template')
    )
    if status is TemplateStatus.DRAFT:
        return template
    template = repository.submit_template_for_review(
        template.template_id, template.version, actor='synthetic-submitter'
    )
    if status is TemplateStatus.IN_REVIEW:
        return template
    template = repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
    )
    if status is TemplateStatus.APPROVED:
        return template
    template = repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-publisher',
    )
    if status is TemplateStatus.PUBLISHED:
        return template
    assert status is TemplateStatus.INACTIVE
    return repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.INACTIVE,
        actor='synthetic-publisher',
    )


def _perform(
    repository: BusinessRepository, template: ScenarioTemplate, operation: Operation
) -> ScenarioTemplate:
    if operation in ('approve', 'reject'):
        return repository.review_template(
            template.template_id,
            template.version,
            approved=operation == 'approve',
            actor=ACTOR[operation],
            note=REVIEW_NOTE[operation],
        )
    return repository.set_template_status(
        template.template_id,
        template.version,
        TARGET_STATUS[operation],
        actor=ACTOR[operation],
    )
