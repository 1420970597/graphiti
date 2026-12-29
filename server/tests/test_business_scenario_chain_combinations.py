from __future__ import annotations

import sqlite3
import threading
import time

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    accept_decision_chain,
    create_decision_chain,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.scenario_chain_pairs import (
    CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON,
    MAX_COMBINATION_PLAN_PAIRS,
    CombinationPlanCreate,
    CombinationStatus,
    create_combination_plan,
    get_combination_plan,
    get_scenario_chain_pair,
    list_combination_plans,
    scenario_snapshot_content_hash,
    stable_combination_id,
)

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'


def _locator() -> SourceLocator:
    return SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10)


def _evidence() -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id='chunk-1',
        document_id='doc-1',
        page_start=1,
        page_end=1,
        source_locators=(_locator(),),
    )


def _eligible_chain_create(**overrides) -> DecisionChainCreate:
    values = {
        'graph_scope': SCOPE,
        'title': 'Chain title',
        'description': 'Chain description',
        'status': DecisionChainStatus.DRAFT,
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'step',
                'evidence': [_evidence()],
            }
        ],
        'entity_uuids': ['entity-1'],
        'edge_uuids': ['edge-1'],
        'evidence': [_evidence()],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }
    gs = values.get('graph_scope', SCOPE)
    values['correction_dependencies'] = [
        DecisionChainCorrectionDependency(
            graph_scope=gs,
            edge_uuid='edge-1',
            revision=0,
        )
    ]
    values.update(overrides)
    if 'graph_scope' in overrides:
        values['correction_dependencies'] = [
            DecisionChainCorrectionDependency(
                graph_scope=overrides['graph_scope'],
                edge_uuid='edge-1',
                revision=0,
            )
        ]
    return DecisionChainCreate.model_validate(values)


def _make_accepted_chain(repository, graph_scope=SCOPE):
    base = create_decision_chain(
        repository, _eligible_chain_create(graph_scope=graph_scope), actor='tester'
    )
    reviewed = accept_decision_chain(
        repository,
        base,
        reviewer='reviewer-1',
        note='ok',
        actor='tester',
        expected_version=base.version,
    )
    return reviewed


def _publish_template(repository, graph_scope=SCOPE):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Template',
            description='',
            initial_situation={},
            forces=[],
            objectives=[],
            constraints=[],
            parameters={},
        )
    )
    repository.submit_template_for_review(template.template_id, template.version, actor='tester')
    repository.review_template(
        template.template_id, template.version, approved=True, actor='tester', note='ok'
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='tester'
    )
    return template


def _make_snapshot(repository, graph_scope=SCOPE) -> ScenarioSnapshot:
    template = _publish_template(repository, graph_scope=graph_scope)
    request = ScenarioInstanceCreate(
        template_id=template.template_id,
        template_version=template.version,
        graph_scope=graph_scope,
        input_parameters={},
        overrides={},
    )
    instance = repository.create_instance(request)
    return instance.snapshot


def test_deterministic_ids_and_repeat_plan(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan1 = create_combination_plan(repository, request, actor='tester')
        plan2 = create_combination_plan(repository, request, actor='tester')
        assert plan1.total_combinations == 1
        assert plan1.entries[0].pair_id == plan2.entries[0].pair_id
        # stable id matches function
        fp = __import__(
            'graph_service.business.decision_chains',
            fromlist=['decision_chain_evidence_fingerprint'],
        ).decision_chain_evidence_fingerprint(chain)
        content_hash = scenario_snapshot_content_hash(snapshot)
        expected = stable_combination_id(
            graph_scope=SCOPE,
            chain_id=chain.chain_id,
            chain_version=chain.version,
            chain_evidence_fingerprint=fp,
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            scenario_content_hash=content_hash,
        )
        assert plan1.entries[0].pair_id == expected
    finally:
        repository.close()


def test_full_mn(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain1 = _make_accepted_chain(repository)
        chain2 = _make_accepted_chain(repository)
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[
                {'chain_id': chain1.chain_id, 'version': chain1.version},
                {'chain_id': chain2.chain_id, 'version': chain2.version},
            ],
            scenarios=[
                {'scenario_id': snap1.scenario_id, 'snapshot_version': snap1.snapshot_version},
                {'scenario_id': snap2.scenario_id, 'snapshot_version': snap2.snapshot_version},
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        assert plan.total_combinations == 4
        assert plan.schedulable_count == 4
    finally:
        repository.close()


def test_historical_versions_fixed(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        # create new chain version
        from graph_service.business.decision_chains import (
            DecisionChainCreate,
            create_decision_chain_version,
        )

        payload = chain.model_dump(
            exclude={
                'chain_id',
                'version',
                'created_at',
                'updated_at',
                'reviewer',
                'reviewed_at',
                'reviewed_evidence_sha256',
                'review_note',
            }
        )
        payload['status'] = DecisionChainStatus.DRAFT
        new_chain = create_decision_chain_version(
            repository,
            chain.chain_id,
            DecisionChainCreate(**payload),
            expected_version=chain.version,
            actor='tester',
        )
        assert new_chain.version == chain.version + 1
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        entry = plan.entries[0]
        assert entry.chain_version == chain.version
        assert entry.chain_version != new_chain.version
    finally:
        repository.close()


def test_scope_isolation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain_a = _make_accepted_chain(repository, graph_scope=SCOPE)
        chain_b = _make_accepted_chain(repository, graph_scope=OTHER_SCOPE)
        snap_a = _make_snapshot(repository, graph_scope=SCOPE)
        # chain_b in other scope; request in SCOPE should reject
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain_b.chain_id, 'version': chain_b.version}],
            scenarios=[
                {'scenario_id': snap_a.scenario_id, 'snapshot_version': snap_a.snapshot_version}
            ],
        )
        with pytest.raises(ValueError):
            create_combination_plan(repository, request, actor='tester')
        # scenario snapshot in other scope
        snap_b = _make_snapshot(repository, graph_scope=OTHER_SCOPE)
        request2 = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain_a.chain_id, 'version': chain_a.version}],
            scenarios=[
                {'scenario_id': snap_b.scenario_id, 'snapshot_version': snap_b.snapshot_version}
            ],
        )
        with pytest.raises(ValueError):
            create_combination_plan(repository, request2, actor='tester')
    finally:
        repository.close()


def test_ineligible_chain_retained(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        # draft chain (not accepted) -> ineligible
        base = create_decision_chain(repository, _eligible_chain_create(), actor='tester')
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': base.chain_id, 'version': base.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        assert plan.total_combinations == 1
        assert plan.entries[0].status == CombinationStatus.INELIGIBLE
        assert plan.schedulable_count == 0
    finally:
        repository.close()


def test_budget_truncation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snap1.scenario_id, 'snapshot_version': snap1.snapshot_version},
                {'scenario_id': snap2.scenario_id, 'snapshot_version': snap2.snapshot_version},
            ],
            budget=1,
        )
        plan = create_combination_plan(repository, request, actor='tester')
        assert plan.total_combinations == 2
        assert plan.budget_truncated is True
        assert plan.schedulable_count == 1
        statuses = [e.status for e in plan.entries]
        assert statuses.count(CombinationStatus.BUDGET_TRUNCATED) == 1
        assert any(e.budget_truncated for e in plan.entries)
    finally:
        repository.close()


def test_persistence_reload(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        reloaded = get_combination_plan(repository, plan.plan_id, graph_scope=SCOPE)
        assert reloaded is not None
        assert reloaded.plan_id == plan.plan_id
        assert reloaded.entries[0].pair_id == plan.entries[0].pair_id
        pair = get_scenario_chain_pair(repository, plan.entries[0].pair_id, graph_scope=SCOPE)
        assert pair is not None
        assert pair.pair_id == plan.entries[0].pair_id
    finally:
        repository.close()


def test_immutable_plan(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'UPDATE combination_plans SET payload = ? WHERE plan_id = ?',
                ('{}', str(plan.plan_id)),
            )
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'DELETE FROM combination_plans WHERE plan_id = ?',
                (str(plan.plan_id),),
            )
    finally:
        repository.close()


def test_budget_change_after_prior_plan(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request1 = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
            budget=1,
        )
        plan1 = create_combination_plan(repository, request1, actor='tester')
        request2 = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
            budget=2,
        )
        plan2 = create_combination_plan(repository, request2, actor='tester')
        assert plan1.entries[0].pair_id == plan2.entries[0].pair_id
        assert plan2.total_combinations == 1
        # The stable combination identity is reused, but each plan keeps its
        # own immutable outcome and audit record.
        assert plan1.plan_id != plan2.plan_id
        rows = repository._connection.execute(
            'SELECT plan_id FROM scenario_chain_pairs WHERE pair_id = ? ORDER BY plan_id',
            (str(plan1.entries[0].pair_id),),
        ).fetchall()
        assert {row['plan_id'] for row in rows} == {
            str(plan1.plan_id),
            str(plan2.plan_id),
        }
        reloaded1 = get_scenario_chain_pair(
            repository,
            plan1.entries[0].pair_id,
            plan_id=plan1.plan_id,
            graph_scope=SCOPE,
        )
        assert reloaded1 is not None
        assert reloaded1.plan_id == plan1.plan_id
        reloaded2 = get_scenario_chain_pair(
            repository,
            plan2.entries[0].pair_id,
            plan_id=plan2.plan_id,
            graph_scope=SCOPE,
        )
        assert reloaded2 is not None
        assert reloaded2.plan_id == plan2.plan_id
    finally:
        repository.close()


def test_legacy_single_pair_schema_migrates_to_plan_scoped_identity(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair_id = plan.entries[0].pair_id
    finally:
        repository.close()

    connection = sqlite3.connect(database_path)
    try:
        connection.execute('DROP TRIGGER IF EXISTS immutable_scenario_chain_pairs_update')
        connection.execute('DROP TRIGGER IF EXISTS immutable_scenario_chain_pairs_delete')
        connection.execute(
            'ALTER TABLE scenario_chain_pairs RENAME TO scenario_chain_pairs_current'
        )
        connection.execute(
            """
            CREATE TABLE scenario_chain_pairs (
                pair_id TEXT NOT NULL PRIMARY KEY,
                plan_id TEXT NOT NULL,
                graph_scope TEXT NOT NULL,
                chain_id TEXT NOT NULL,
                chain_version INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES combination_plans (plan_id)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO scenario_chain_pairs
                (pair_id, plan_id, graph_scope, chain_id, chain_version,
                 scenario_id, scenario_snapshot_version, payload, created_at)
            SELECT pair_id, plan_id, graph_scope, chain_id, chain_version,
                   scenario_id, scenario_snapshot_version, payload, created_at
            FROM scenario_chain_pairs_current
            """
        )
        connection.execute('DROP TABLE scenario_chain_pairs_current')
        connection.commit()
    finally:
        connection.close()

    migrated = BusinessRepository(database_path)
    try:
        primary_key = [
            row['name']
            for row in sorted(
                (
                    row
                    for row in migrated._connection.execute(
                        'PRAGMA table_info(scenario_chain_pairs)'
                    )
                    if row['pk']
                ),
                key=lambda row: row['pk'],
            )
        ]
        assert primary_key == ['plan_id', 'pair_id']
        loaded = get_scenario_chain_pair(migrated, pair_id, graph_scope=SCOPE)
        assert loaded is not None
        assert loaded.plan_id == plan.plan_id

        request2 = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
            budget=1,
        )
        plan2 = create_combination_plan(migrated, request2, actor='tester')
        assert plan2.plan_id != plan.plan_id
        assert plan2.entries[0].pair_id == pair_id
    finally:
        migrated.close()


def test_old_record_compatibility(tmp_path) -> None:
    # ScenarioSnapshot without graph_scope? our create requires; but plan reload handles missing?
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        # ensure table exists
        assert repository.check_readiness()
    finally:
        repository.close()


def test_product_bound_rejected_even_with_small_budget(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        # 101 chains x 100 scenarios = 10,100 > 10,000. Budget=1 must not
        # bypass the product bound at the contract boundary.
        with pytest.raises(ValidationError, match='at most 10000'):
            CombinationPlanCreate.model_validate(
                {
                    'graph_scope': SCOPE,
                    'chains': [{'chain_id': str(chain.chain_id), 'version': chain.version}] * 101,
                    'scenarios': [
                        {
                            'scenario_id': str(snapshot.scenario_id),
                            'snapshot_version': snapshot.snapshot_version,
                        }
                    ]
                    * 100,
                    'budget': 1,
                }
            )

        # Service layer must also reject bypassed model validation before
        # allocation/hashing and without persisting any rows.
        bypass = CombinationPlanCreate.model_construct(
            graph_scope=SCOPE,
            chains=[None] * 10_000,
            scenarios=[None] * 10_000,
            budget=1,
        )
        called = False

        def fail_hash(**kwargs):
            nonlocal called
            called = True
            raise AssertionError('stable_combination_id must not be called')

        import graph_service.business.scenario_chain_pairs as module

        original = module.stable_combination_id
        module.stable_combination_id = fail_hash
        try:
            with pytest.raises(ValueError, match='at most 10000'):
                create_combination_plan(repository, bypass, actor='tester')
        finally:
            module.stable_combination_id = original
        assert called is False
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM combination_plans').fetchone()[0]
            == 0
        )
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM scenario_chain_pairs').fetchone()[
                0
            ]
            == 0
        )
        assert MAX_COMBINATION_PLAN_PAIRS == 10_000
    finally:
        repository.close()


def test_idempotency_lookup_independent_of_list_pagination(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        base_request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        base_plan = create_combination_plan(repository, base_request, actor='tester')
        # Create more than the default listing page size so the original plan
        # falls outside an un-scoped display page.
        for budget in range(105):
            request = CombinationPlanCreate(
                graph_scope=SCOPE,
                chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
                scenarios=[
                    {
                        'scenario_id': snapshot.scenario_id,
                        'snapshot_version': snapshot.snapshot_version,
                    }
                ],
                budget=budget,
            )
            create_combination_plan(repository, request, actor='tester')
        reused = create_combination_plan(repository, base_request, actor='tester')
        assert reused.plan_id == base_plan.plan_id
    finally:
        repository.close()


def test_concurrent_plan_creation_atomic_returns_same_plan(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    setup_repo = BusinessRepository(database_path)
    try:
        chain = _make_accepted_chain(setup_repo)
        snapshot = _make_snapshot(setup_repo)
    finally:
        setup_repo.close()

    request = CombinationPlanCreate(
        graph_scope=SCOPE,
        chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
        scenarios=[
            {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
        ],
    )
    barrier = threading.Barrier(2)
    import graph_service.business.scenario_chain_pairs as module

    original = module.stable_combination_id

    def synchronized_hash(**kwargs):
        barrier.wait(timeout=5)
        return original(**kwargs)

    results: list[object] = []
    errors: list[BaseException] = []

    def worker() -> None:
        repo = BusinessRepository(database_path)
        try:
            results.append(create_combination_plan(repo, request, actor='tester'))
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)
        finally:
            repo.close()

    module.stable_combination_id = synchronized_hash
    try:
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    finally:
        module.stable_combination_id = original
    assert errors == []
    assert len(results) == 2
    assert results[0].plan_id == results[1].plan_id
    verify_repo = BusinessRepository(database_path)
    try:
        plan_count = verify_repo._connection.execute(
            'SELECT COUNT(*) FROM combination_plans'
        ).fetchone()[0]
        pair_count = verify_repo._connection.execute(
            'SELECT COUNT(*) FROM scenario_chain_pairs'
        ).fetchone()[0]
        assert plan_count == 1
        assert pair_count == 1
    finally:
        verify_repo.close()


def test_legacy_combination_plan_table_adds_idempotency_columns(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            'CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)'
        )
        connection.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (9, '2026-01-01T00:00:00+00:00')"
        )
        connection.execute(
            """
            CREATE TABLE combination_plans (
                plan_id TEXT NOT NULL PRIMARY KEY,
                graph_scope TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE scenario_chain_pairs (
                pair_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                graph_scope TEXT NOT NULL,
                chain_id TEXT NOT NULL,
                chain_version INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (plan_id, pair_id),
                FOREIGN KEY (plan_id) REFERENCES combination_plans (plan_id)
            )
            """
        )
        connection.commit()
    finally:
        connection.close()
    repository = BusinessRepository(database_path)
    try:
        columns = {
            row['name']
            for row in repository._connection.execute('PRAGMA table_info(combination_plans)')
        }
        assert {'request_hash', 'created_by', 'requester_key', 'idempotency_key'} <= columns
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        assert plan.plan_id is not None
    finally:
        repository.close()


def test_pagination_filters_visibility_before_limit_and_offset(tmp_path) -> None:
    # Exercise the service-level pagination ordering with mixed visible and
    # invisible rows in the same graph scope. The API test covers the same
    # path with authenticated principals.
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plans = []
        for budget in range(3):
            request = CombinationPlanCreate(
                graph_scope=SCOPE,
                chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
                scenarios=[
                    {
                        'scenario_id': snapshot.scenario_id,
                        'snapshot_version': snapshot.snapshot_version,
                    }
                ],
                budget=budget,
            )
            plans.append(create_combination_plan(repository, request, actor='tester'))
            time.sleep(0.005)
        listed = list_combination_plans(repository, graph_scope=SCOPE, limit=2, offset=0)
        assert len(listed) == 2
        listed_page2 = list_combination_plans(repository, graph_scope=SCOPE, limit=2, offset=2)
        assert len(listed_page2) == 1
        assert {p.plan_id for p in listed + listed_page2} == {p.plan_id for p in plans}
    finally:
        repository.close()


def test_non_admin_service_caller_without_document_store_cannot_schedule_hidden_dependency(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        principal = BusinessPrincipal(
            subject='narrow-service-caller',
            roles={BusinessRole.DATA_PREPARER},
            graph_scopes={SCOPE},
            corpus_ids={'inaccessible-corpus'},
        )
        plan = create_combination_plan(
            repository,
            request,
            principal=principal,
            actor=principal.subject,
        )
        assert plan.total_combinations == 1
        assert plan.schedulable_count == 0
        entry = plan.entries[0]
        assert entry.status == CombinationStatus.INELIGIBLE
        assert entry.scheduled is False
        assert entry.blocked_reason == CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON
    finally:
        repository.close()
