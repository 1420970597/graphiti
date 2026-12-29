from __future__ import annotations

import pytest

from graph_service.business.decision_chains import (
    DecisionChainCreate,
    DecisionChainVersionConflictError,
    create_decision_chain,
    create_decision_chain_version,
    get_decision_chain,
    list_decision_chains,
    merge_decision_chain,
    split_decision_chain,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'


def _chain(steps, *, title='Chain'):
    return DecisionChainCreate.model_validate(
        {
            'graph_scope': SCOPE,
            'title': title,
            'steps': steps,
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
            'evidence': [],
            'extraction_profile_version': 1,
            'extraction_profile_hash': 'a' * 64,
        }
    )


def test_split_preserves_steps_and_evidence(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = create_decision_chain(
            repository,
            _chain(
                [
                    {'step_id': 's1', 'order_index': 0, 'title': 'Step one', 'evidence': []},
                    {
                        'step_id': 's2',
                        'order_index': 1,
                        'title': 'Step two',
                        'prerequisite_step_ids': ['s1'],
                        'evidence': [],
                    },
                ]
            ),
            actor='tester',
        )
        # Add a relation through a version edit is not needed; use chain with relation by recreating.
        result = split_decision_chain(
            repository, chain, step_id='s2', actor='tester', expected_version=chain.version
        )
        assert isinstance(result, list | tuple)
        assert len(result) == 2
        primary, split = result
        assert {s.step_id for s in primary.steps} == {'s1'}
        assert {s.step_id for s in split.steps} == {'s2'}
        all_steps = [s.step_id for c in result for s in c.steps]
        assert sorted(all_steps) == ['s1', 's2']
        # both persisted
        assert get_decision_chain(repository, primary.chain_id, graph_scope=SCOPE) is not None
        assert get_decision_chain(repository, split.chain_id, graph_scope=SCOPE) is not None
        assert len({c.chain_id for c in list_decision_chains(repository, graph_scope=SCOPE)}) == 2
    finally:
        repository.close()


def test_split_stale_expected_version_conflicts(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = create_decision_chain(
            repository,
            _chain([{'step_id': 's1', 'order_index': 0}, {'step_id': 's2', 'order_index': 1}]),
            actor='tester',
        )
        with pytest.raises(DecisionChainVersionConflictError):
            split_decision_chain(
                repository, chain, step_id='s2', actor='tester', expected_version=chain.version + 99
            )
    finally:
        repository.close()


def test_merge_duplicate_step_ids_and_self_merge(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = create_decision_chain(
            repository,
            _chain(
                [
                    {'step_id': 's1', 'order_index': 0, 'title': 'Primary step'},
                ],
                title='Primary',
            ),
            actor='tester',
        )
        other = create_decision_chain(
            repository,
            _chain(
                [
                    {'step_id': 's1', 'order_index': 0, 'title': 'Other step', 'prerequisite_step_ids': []},
                ],
                title='Other',
            ),
            actor='tester',
        )
        merged = merge_decision_chain(
            repository, primary, other_chain=other, actor='tester', expected_version=primary.version
        )
        ids = [s.step_id for s in merged.steps]
        assert 's1' in ids
        assert 's1__merged' in ids
        # self merge rejected
        with pytest.raises(ValueError):
            merge_decision_chain(
                repository, primary, other_chain=primary, actor='tester', expected_version=primary.version
            )
    finally:
        repository.close()


def test_split_sorts_unsorted_steps_and_preserves_prerequisites_and_relations(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(
                {
                    'graph_scope': SCOPE,
                    'title': 'Unsorted steps',
                    'steps': [
                        {
                            'step_id': 's3',
                            'order_index': 2,
                            'title': 'Third',
                            'prerequisite_step_ids': ['s1'],
                            'evidence': [],
                        },
                        {'step_id': 's1', 'order_index': 0, 'title': 'First', 'evidence': []},
                        {
                            'step_id': 's2',
                            'order_index': 1,
                            'title': 'Second',
                            'prerequisite_step_ids': ['s1'],
                            'evidence': [],
                        },
                    ],
                    'step_relations': [
                        {
                            'source_step_id': 's1',
                            'target_step_id': 's2',
                            'relation_type': 'prerequisite',
                        },
                        {
                            'source_step_id': 's1',
                            'target_step_id': 's3',
                            'relation_type': 'prerequisite',
                        },
                        {
                            'source_step_id': 's2',
                            'target_step_id': 's3',
                            'relation_type': 'prerequisite',
                        },
                    ],
                    'entity_uuids': ['entity-1'],
                    'edge_uuids': ['edge-1'],
                    'evidence': [],
                    'extraction_profile_version': 1,
                    'extraction_profile_hash': 'a' * 64,
                }
            ),
            actor='tester',
        )
        result = split_decision_chain(
            repository, chain, step_id='s2', actor='tester', expected_version=chain.version
        )
        primary, split = result
        assert [(step.step_id, step.order_index) for step in primary.steps] == [
            ('s1', 0),
            ('s3', 1),
        ]
        primary_s3 = next(step for step in primary.steps if step.step_id == 's3')
        assert primary_s3.prerequisite_step_ids == ['s1']
        assert [(step.step_id, step.order_index) for step in split.steps] == [('s2', 0)]
        assert split.steps[0].prerequisite_step_ids == []
        assert [
            (relation.source_step_id, relation.target_step_id)
            for relation in primary.step_relations
        ] == [('s1', 's3')]
    finally:
        repository.close()


def test_merge_preserves_prerequisites_with_unsorted_step_arrays(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = create_decision_chain(
            repository,
            _chain(
                [
                    {'step_id': 'p2', 'order_index': 1, 'title': 'Primary later', 'prerequisite_step_ids': ['p1']},
                    {'step_id': 'p1', 'order_index': 0, 'title': 'Primary first'},
                ],
                title='Primary',
            ),
            actor='tester',
        )
        other = create_decision_chain(
            repository,
            _chain(
                [
                    {'step_id': 'o2', 'order_index': 1, 'title': 'Other later', 'prerequisite_step_ids': ['o1']},
                    {'step_id': 'o1', 'order_index': 0, 'title': 'Other first'},
                ],
                title='Other',
            ),
            actor='tester',
        )
        from graph_service.business.decision_chains import DecisionChainStepRelation

        primary_rel = DecisionChainStepRelation(source_step_id='p1', target_step_id='p2', relation_type='prerequisite')
        other_rel = DecisionChainStepRelation(source_step_id='o1', target_step_id='o2', relation_type='prerequisite')
        # Attach relations via version edit is not needed; recreate chains with relations by updating payload.
        primary_v = create_decision_chain_version(
            repository,
            primary.chain_id,
            DecisionChainCreate.model_validate(
                {
                    **primary.model_dump(exclude={'chain_id', 'version', 'created_at', 'updated_at'}),
                    'step_relations': [primary_rel.model_dump(mode='json')],
                }
            ),
            expected_version=primary.version,
            actor='tester',
        )
        other_v = create_decision_chain_version(
            repository,
            other.chain_id,
            DecisionChainCreate.model_validate(
                {
                    **other.model_dump(exclude={'chain_id', 'version', 'created_at', 'updated_at'}),
                    'step_relations': [other_rel.model_dump(mode='json')],
                }
            ),
            expected_version=other.version,
            actor='tester',
        )
        merged = merge_decision_chain(
            repository, primary_v, other_chain=other_v, actor='tester', expected_version=primary_v.version
        )
        ids = [s.step_id for s in merged.steps]
        assert 'p1' in ids and 'p2' in ids
        assert 'o1' in ids and 'o2' in ids
        # p2 prerequisite p1 retained
        p2 = next(s for s in merged.steps if s.step_id == 'p2')
        assert 'p1' in p2.prerequisite_step_ids
        o2 = next(s for s in merged.steps if s.step_id == 'o2')
        assert 'o1' in o2.prerequisite_step_ids
        # relations retained
        rel_keys = {(r.source_step_id, r.target_step_id, r.relation_type) for r in merged.step_relations}
        assert ('p1', 'p2', 'prerequisite') in rel_keys
        assert ('o1', 'o2', 'prerequisite') in rel_keys
    finally:
        repository.close()