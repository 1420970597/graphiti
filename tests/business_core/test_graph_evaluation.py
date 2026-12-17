"""Evaluator unit tests and a single real retrieval trace, not corpus accuracy results."""

import json
from pathlib import Path
from typing import Literal

import pytest

from business_core.documents import SourceLocator
from business_core.graph_evaluation import (
    EvidenceLocator,
    RelationTriple,
    RetrievalCase,
    evaluate_graph,
)

FILE_A = 'a' * 64
FILE_B = 'b' * 64


def _locator(
    *,
    file_sha256: str = FILE_A,
    kind: Literal['pdf_page', 'table_row'] = 'pdf_page',
    page_start: int = 5,
    page_end: int = 5,
    block_start: int = 10,
    block_end: int = 10,
    char_start: int = 30,
    char_end: int = 40,
    table_index: int | None = None,
    row_index: int | None = None,
) -> EvidenceLocator:
    return EvidenceLocator(
        file_sha256=file_sha256,
        locator=SourceLocator(
            kind=kind,
            page_start=page_start,
            page_end=page_end,
            block_start=block_start,
            block_end=block_end,
            char_start=char_start,
            char_end=char_end,
            table_index=table_index,
            row_index=row_index,
        ),
    )


def test_entity_metrics_use_unicode_normalization_and_explicit_aliases() -> None:
    report = evaluate_graph(
        gold_entities=['Alpha', 'Beta', 'Gamma'],
        predicted_entities=[' alpha ', 'BETA', 'Delta'],
        gold_relations=[],
        predicted_relations=[],
        entity_aliases={'BETA': 'Beta'},
    )

    assert report.entities.true_positive == 2
    assert report.entities.predicted == 3
    assert report.entities.gold == 3
    assert report.entities.precision == pytest.approx(2 / 3)
    assert report.entities.recall == pytest.approx(2 / 3)
    assert report.entities.f1 == pytest.approx(2 / 3)


def test_relation_metrics_normalize_triples_and_measure_locator_coverage() -> None:
    gold = [
        RelationTriple('Alpha', 'supports', 'Beta', (_locator(),)),
        RelationTriple('Beta', 'opposes', 'Gamma', (_locator(page_start=6, page_end=6),)),
    ]
    predicted = [
        RelationTriple(
            'Ａlpha',
            'supporting',
            'BETA',
            (
                _locator(
                    page_start=5,
                    page_end=7,
                    char_start=28,
                    char_end=45,
                ),
            ),
        ),
        RelationTriple('Delta', 'supports', 'Alpha'),
    ]

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=gold,
        predicted_relations=predicted,
        entity_aliases={'BETA': 'Beta'},
        predicate_aliases={'supporting': 'supports'},
    )

    assert report.relations.true_positive == 1
    assert report.relations.predicted == 2
    assert report.relations.gold == 2
    assert report.relations.precision == pytest.approx(0.5)
    assert report.relations.recall == pytest.approx(0.5)
    assert report.relations.f1 == pytest.approx(0.5)
    assert report.evidence_locators.hits == 1
    assert report.evidence_locators.evaluated_relations == 2
    assert report.evidence_locators.hit_rate == 0.5


@pytest.mark.parametrize(
    'prediction',
    [
        _locator(file_sha256=FILE_B),
        _locator(block_start=11, block_end=11),
        _locator(char_start=41, char_end=48),
        _locator(kind='table_row', table_index=2, row_index=3),
    ],
    ids=[
        'different-file',
        'different-block',
        'different-character-range',
        'different-table-row',
    ],
)
def test_locator_hit_requires_same_file_and_covering_source_range(
    prediction: EvidenceLocator,
) -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (_locator(),))],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (prediction,))],
    )

    assert report.relations.f1 == 1.0
    assert report.evidence_locators.hits == 0
    assert report.evidence_locators.evaluated_relations == 1
    assert report.evidence_locators.hit_rate == 0.0


def test_missing_predicted_evidence_counts_as_locator_miss() -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (_locator(),))],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta')],
    )

    assert report.evidence_locators.evaluated_relations == 1
    assert report.evidence_locators.hit_rate == 0.0


def test_table_locator_hit_requires_the_annotated_table_row() -> None:
    gold = _locator(kind='table_row', table_index=2, row_index=4)
    prediction = _locator(kind='table_row', table_index=2, row_index=3)

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold,))],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (prediction,))],
    )

    assert report.evidence_locators.hit_rate == 0.0


def test_retrieval_metrics_average_recall_at_k_and_reciprocal_rank() -> None:
    cases = [
        RetrievalCase(
            query_id='q1',
            relevant_source_ids=frozenset({'a', 'b'}),
            ranked_source_ids=('x', 'a', 'b'),
        ),
        RetrievalCase(
            query_id='q2',
            relevant_source_ids=frozenset({'c'}),
            ranked_source_ids=('c',),
        ),
    ]

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
        retrieval_cases=cases,
        recall_at=(1, 2, 3),
    )

    assert report.retrieval.query_count == 2
    assert report.retrieval.recall_at_k == {1: 0.5, 2: 0.75, 3: 1.0}
    assert report.retrieval.mean_reciprocal_rank == pytest.approx(0.75)


def test_retrieval_deduplicates_ranked_ids_and_empty_case_set_is_explicit() -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
        retrieval_cases=[
            RetrievalCase(
                query_id='q1',
                relevant_source_ids=frozenset({'target'}),
                ranked_source_ids=('noise', 'noise', 'target'),
            )
        ],
        recall_at=(1, 3),
    )
    empty = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
    )

    assert report.retrieval.mean_reciprocal_rank == pytest.approx(1 / 3)
    assert report.retrieval.recall_at_k == {1: 0.0, 3: 1.0}
    assert empty.retrieval.query_count == 0
    assert empty.retrieval.mean_reciprocal_rank == 0.0


def test_invalid_evaluation_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match='positive integers'):
        evaluate_graph(
            gold_entities=[],
            predicted_entities=[],
            gold_relations=[],
            predicted_relations=[],
            recall_at=(0,),
        )
    with pytest.raises(ValueError, match='positive integers'):
        evaluate_graph(
            gold_entities=[],
            predicted_entities=[],
            gold_relations=[],
            predicted_relations=[],
            recall_at=(),
        )
    for invalid_cutoff in (True, False, 1.0, '1'):
        with pytest.raises(ValueError, match='positive integers'):
            evaluate_graph(
                gold_entities=[],
                predicted_entities=[],
                gold_relations=[],
                predicted_relations=[],
                recall_at=(invalid_cutoff,),  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match='labels must not be empty'):
        evaluate_graph(
            gold_entities=['  '],
            predicted_entities=[],
            gold_relations=[],
            predicted_relations=[],
        )
    with pytest.raises(ValueError, match='at least one relevant source'):
        RetrievalCase(query_id='q', relevant_source_ids=frozenset(), ranked_source_ids=())
    with pytest.raises(ValueError, match='lowercase SHA-256'):
        EvidenceLocator(
            file_sha256='invalid', locator=SourceLocator(kind='pdf_page', page_start=1, page_end=1)
        )


def test_missed_gold_relation_remains_in_evidence_locator_denominator() -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[
            RelationTriple('Alpha', 'supports', 'Beta', (_locator(),)),
            RelationTriple('Gamma', 'opposes', 'Delta', (_locator(page_start=6, page_end=6),)),
        ],
        predicted_relations=[RelationTriple('Gamma', 'opposes', 'Delta')],
    )

    assert report.evidence_locators.hits == 0
    assert report.evidence_locators.evaluated_relations == 2
    assert report.evidence_locators.hit_rate == 0.0


def test_real_single_query_retrieval_and_evidence_locator_baseline() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[2] / 'spec' / 'graph_retrieval_evaluation_real_trace.json'
    )
    fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
    relevant_edge = fixture['relevant_edge']

    def evidence_locator(locator_data: dict[str, object]) -> EvidenceLocator:
        return EvidenceLocator(
            file_sha256=str(locator_data['file_sha256']),
            locator=SourceLocator(
                kind='pdf_page',
                page_start=int(locator_data['page_start']),
                page_end=int(locator_data['page_end']),
            ),
        )

    gold_relation = RelationTriple(
        subject=relevant_edge['subject_name'],
        predicate=relevant_edge['predicate'],
        object=relevant_edge['object_name'],
        evidence=(evidence_locator(fixture['gold_evidence_locator']),),
    )
    predicted_relation = RelationTriple(
        subject=relevant_edge['subject_name'],
        predicate=relevant_edge['predicate'],
        object=relevant_edge['object_name'],
        evidence=(evidence_locator(fixture['predicted_evidence_locator']),),
    )
    retrieval = RetrievalCase(
        query_id=fixture['query'],
        relevant_source_ids=frozenset({relevant_edge['uuid']}),
        ranked_source_ids=tuple(fixture['ranked_edge_uuids']),
    )

    assert len(fixture['ranked_edge_uuids']) == fixture['search_trace']['result_count']
    assert fixture['ranked_edge_uuids'][relevant_edge['rank'] - 1] == relevant_edge['uuid']
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[gold_relation],
        predicted_relations=[predicted_relation],
        retrieval_cases=[retrieval],
        recall_at=(1, 3, 5),
    )

    assert report.retrieval.query_count == 1
    assert report.retrieval.recall_at_k == {1: 0.0, 3: 1.0, 5: 1.0}
    assert report.retrieval.mean_reciprocal_rank == pytest.approx(0.5)
    assert report.evidence_locators.hits == 1
    assert report.evidence_locators.evaluated_relations == 1
    assert report.evidence_locators.hit_rate == 1.0
    baseline = fixture['preliminary_metrics']
    assert report.retrieval.query_count == baseline['query_count']
    assert report.retrieval.recall_at_k[1] == baseline['recall_at_1']
    assert report.retrieval.recall_at_k[3] == baseline['recall_at_3']
    assert report.retrieval.recall_at_k[5] == baseline['recall_at_5']
    assert report.retrieval.mean_reciprocal_rank == baseline['mrr']
    assert report.evidence_locators.hits == baseline['evidence_locator_hits']
    assert report.evidence_locators.evaluated_relations == baseline['evidence_locator_evaluated']
    assert report.evidence_locators.hit_rate == baseline['evidence_locator_hit_rate']


def test_real_cross_book_trace_retrieves_two_sources_through_one_shared_entity() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[2] / 'spec' / 'graph_retrieval_cross_book_trace.json'
    )
    fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
    relevant_edges = fixture['relevant_edges']
    shared_entity = fixture['shared_entity']

    assert len(relevant_edges) == 2
    assert relevant_edges[0]['subject_uuid'] == shared_entity['uuid']
    assert relevant_edges[1]['object_uuid'] == shared_entity['uuid']
    assert relevant_edges[0]['subject_name'] == shared_entity['name']
    assert relevant_edges[1]['object_name'] == shared_entity['name']

    def source_locator(evidence: dict[str, object], key: str) -> EvidenceLocator:
        pages = evidence[key]
        assert isinstance(pages, list) and len(pages) == 2
        return EvidenceLocator(
            file_sha256=str(evidence['excerpt_sha256']),
            locator=SourceLocator(
                kind='pdf_page',
                page_start=int(pages[0]),
                page_end=int(pages[1]),
            ),
        )

    gold_relations = []
    predicted_relations = []
    for edge in relevant_edges:
        evidence = edge['evidence']
        gold_relations.append(
            RelationTriple(
                subject=edge['subject_name'],
                predicate=edge['predicate'],
                object=edge['object_name'],
                evidence=(source_locator(evidence, 'gold_locator_pages'),),
            )
        )
        predicted_relations.append(
            RelationTriple(
                subject=edge['subject_name'],
                predicate=edge['predicate'],
                object=edge['object_name'],
                evidence=(source_locator(evidence, 'predicted_locator_pages'),),
            )
        )

    retrieval = RetrievalCase(
        query_id=fixture['query'],
        relevant_source_ids=frozenset(edge['uuid'] for edge in relevant_edges),
        ranked_source_ids=tuple(fixture['ranked_edge_uuids']),
    )
    assert len(fixture['ranked_edge_uuids']) == fixture['search_trace']['result_count']
    for edge in relevant_edges:
        assert fixture['ranked_edge_uuids'][edge['rank'] - 1] == edge['uuid']

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=gold_relations,
        predicted_relations=predicted_relations,
        retrieval_cases=[retrieval],
        recall_at=(1, 3, 5),
    )

    baseline = fixture['preliminary_metrics']
    assert report.retrieval.recall_at_k[1] == baseline['recall_at_1']
    assert report.retrieval.recall_at_k[3] == baseline['recall_at_3']
    assert report.retrieval.recall_at_k[5] == baseline['recall_at_5']
    assert report.retrieval.mean_reciprocal_rank == baseline['mrr']
    assert report.evidence_locators.hits == baseline['evidence_locator_hits']
    assert report.evidence_locators.evaluated_relations == baseline['evidence_locator_evaluated']
    assert report.evidence_locators.hit_rate == baseline['evidence_locator_hit_rate']


def test_real_full_book_trace_retrieval_metrics_expose_wide_legacy_locators() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[2] / 'spec' / 'graph_retrieval_full_book_trace.json'
    )
    fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
    document = fixture['document']
    relevant_edges = fixture['relevant_edges']

    def source_locator(pages: list[int]) -> EvidenceLocator:
        return EvidenceLocator(
            file_sha256=document['file_sha256'],
            locator=SourceLocator(
                kind='pdf_page',
                page_start=pages[0],
                page_end=pages[1],
            ),
        )

    gold_relations = []
    predicted_relations = []
    for edge in relevant_edges:
        gold_relations.append(
            RelationTriple(
                subject=edge['subject_name'],
                predicate=edge['predicate'],
                object=edge['object_name'],
                evidence=(source_locator(edge['gold_locator_pages']),),
            )
        )
        predicted_relations.append(
            RelationTriple(
                subject=edge['subject_name'],
                predicate=edge['predicate'],
                object=edge['object_name'],
                evidence=(source_locator(edge['chunk_page_range']),),
            )
        )

    retrieval = RetrievalCase(
        query_id=fixture['query'],
        relevant_source_ids=frozenset(edge['uuid'] for edge in relevant_edges),
        ranked_source_ids=tuple(fixture['ranked_edge_uuids']),
    )
    assert document['page_count'] == 170
    assert document['ingest_status'] == 'completed'
    assert len(fixture['ranked_edge_uuids']) == fixture['search_trace']['result_count']
    for edge in relevant_edges:
        assert fixture['ranked_edge_uuids'][edge['rank'] - 1] == edge['uuid']

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=gold_relations,
        predicted_relations=predicted_relations,
        retrieval_cases=[retrieval],
        recall_at=(1, 3, 5, 10),
    )

    baseline = fixture['preliminary_metrics']
    assert report.retrieval.recall_at_k[1] == pytest.approx(baseline['recall_at_1'])
    assert report.retrieval.recall_at_k[3] == pytest.approx(baseline['recall_at_3'])
    assert report.retrieval.recall_at_k[5] == pytest.approx(baseline['recall_at_5'])
    assert report.retrieval.recall_at_k[10] == pytest.approx(baseline['recall_at_10'])
    assert report.retrieval.mean_reciprocal_rank == baseline['mrr']
    assert report.evidence_locators.hits == baseline['evidence_locator_hits']
    assert report.evidence_locators.evaluated_relations == baseline['evidence_locator_evaluated']
    assert report.evidence_locators.hit_rate == baseline['evidence_locator_hit_rate']
    assert all(
        edge['chunk_page_range'][1] - edge['chunk_page_range'][0] + 1 >= 7
        for edge in relevant_edges
    )
