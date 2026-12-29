"""Evaluator unit tests and a single real retrieval trace, not corpus accuracy results."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest

from business_core.documents import SourceLocator
from business_core.graph_evaluation import (
    MAX_GRAPH_GOLD_SET_BYTES,
    EntityPrediction,
    EvidenceLocator,
    GoldAnnotationProtocol,
    GoldEntityAnnotation,
    GoldRelationAnnotation,
    GoldRetrievalQuery,
    GoldReviewCalibrationRecord,
    GoldSourceDocument,
    GoldSplitRole,
    GoldStratification,
    GraphExamplePrediction,
    GraphGoldExample,
    GraphGoldSet,
    RelationTriple,
    RetrievalCase,
    evaluate_graph,
    evaluate_graph_gold_set,
    graph_evaluation_report_to_dict,
    graph_gold_set_sha256,
    load_graph_gold_set,
    save_graph_gold_set,
)


def _gold_set_with_duplicate_names() -> GraphGoldSet:
    base = _reviewed_gold_set()
    original = base.examples[0]
    alpha_copy = original.entities[0].model_copy(update={'entity_id': 'entity-a2', 'aliases': ()})
    beta_copy = original.entities[1].model_copy(update={'entity_id': 'entity-b2'})
    entities = (*original.entities, alpha_copy, beta_copy)
    exact_duplicate = original.relations[0].model_copy(update={'relation_id': 'relation-a-copy'})
    same_names_different_identities = original.relations[0].model_copy(
        update={
            'relation_id': 'relation-other-identities',
            'subject_entity_id': 'entity-a2',
            'object_entity_id': 'entity-b2',
        }
    )
    example = original.model_copy(
        update={
            'annotation_completeness': 'exhaustive',
            'entities': entities,
            'relations': (
                *original.relations,
                exact_duplicate,
                same_names_different_identities,
            ),
            'retrieval_queries': (),
        }
    )
    return base.model_copy(update={'examples': (example,)})


def _gold_set_with_duplicate_entity_annotations() -> GraphGoldSet:
    base = _reviewed_gold_set()
    example = base.examples[0].model_copy(
        update={
            'annotation_completeness': 'exhaustive',
            'entities': (
                GoldEntityAnnotation(
                    entity_id='entity-a1',
                    name='Alpha',
                    entity_type='Unit',
                    aliases=('A',),
                    evidence=(_locator(page_start=5, page_end=5),),
                ),
                GoldEntityAnnotation(
                    entity_id='entity-a2',
                    name='Alpha',
                    entity_type='Event',
                    evidence=(_locator(page_start=6, page_end=6),),
                ),
            ),
            'relations': (),
            'retrieval_queries': (),
        }
    )
    return base.model_copy(update={'examples': (example,)})


FILE_A = 'a' * 64
FILE_B = 'b' * 64


def _locator(
    *,
    file_sha256: str = FILE_A,
    kind: Literal['pdf_page', 'table_row'] = 'pdf_page',
    page_start: int | None = 5,
    page_end: int | None = 5,
    block_start: int | None = 10,
    block_end: int | None = 10,
    char_start: int | None = 30,
    char_end: int | None = 40,
    table_index: int | None = None,
    row_index: int | None = None,
    section_path: tuple[str, ...] = (),
    enrichment_model_ids: tuple[str, ...] = (),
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
            section_path=section_path,
            enrichment_model_ids=enrichment_model_ids,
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
    assert report.entity_types is None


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


def test_locator_hit_requires_matching_section_path_when_gold_specifies_it() -> None:
    gold = _locator(section_path=('Chapter 1', 'Evidence'))
    matching = _locator(section_path=('Chapter 1', 'Evidence'))
    mismatch = _locator(section_path=('Chapter 1', 'Appendix'))

    def report_for(prediction: EvidenceLocator):
        return evaluate_graph(
            gold_entities=[],
            predicted_entities=[],
            gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold,))],
            predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (prediction,))],
        )

    assert report_for(matching).evidence_locators.hits == 1
    assert report_for(mismatch).evidence_locators.hits == 0
    assert report_for(mismatch).evidence_locators.hit_rate == 0.0


def test_entity_evidence_hits_require_a_predicted_entity() -> None:
    report = evaluate_graph(
        gold_entities=['Alpha'],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
        gold_entity_evidence={'Alpha': (_locator(),)},
        predicted_entity_evidence={'Alpha': (_locator(),)},
    )

    assert report.entity_evidence_locators.hits == 0
    assert report.entity_evidence_locators.evaluated_items == 1
    assert report.entity_evidence_locators.hit_rate == 0.0


def test_complete_no_answer_retrieval_cases_are_tracked_separately() -> None:
    with pytest.raises(ValueError, match='at least one relevant source'):
        RetrievalCase(query_id='q-empty', relevant_source_ids=frozenset(), ranked_source_ids=())
    with pytest.raises(ValueError, match='at least one relevant relation'):
        GoldRetrievalQuery(query_id='q-empty', query='No answer?', relevant_relation_ids=())

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
        retrieval_cases=[
            RetrievalCase(
                query_id='q1',
                relevant_source_ids=frozenset({'target'}),
                ranked_source_ids=('noise', 'target'),
                relevance_complete=True,
            ),
            RetrievalCase(
                query_id='q-empty-correct',
                relevant_source_ids=frozenset(),
                ranked_source_ids=(),
                relevance_complete=True,
            ),
            RetrievalCase(
                query_id='q-empty-false-positive',
                relevant_source_ids=frozenset(),
                ranked_source_ids=('unexpected',),
                relevance_complete=True,
            ),
        ],
        recall_at=(1, 2),
    )

    assert report.retrieval.query_count == 3
    assert report.retrieval.scored_query_count == 1
    assert report.retrieval.no_answer_query_count == 2
    assert report.retrieval.no_answer_empty_return_count == 1
    assert report.retrieval.no_answer_empty_return_rate == 0.5
    assert report.retrieval.recall_at_k == {1: 0.0, 2: 1.0}
    assert report.retrieval.mean_reciprocal_rank == pytest.approx(0.5)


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

    assert report.retrieval.scored_query_count == 1
    assert report.retrieval.no_answer_query_count == 0
    assert report.retrieval.no_answer_empty_return_rate is None
    assert report.retrieval.mean_reciprocal_rank == pytest.approx(1 / 3)
    assert report.retrieval.recall_at_k == {1: 0.0, 3: 1.0}
    assert empty.retrieval.query_count == 0
    assert empty.retrieval.scored_query_count == 0
    assert empty.retrieval.no_answer_query_count == 0
    assert empty.retrieval.no_answer_empty_return_rate is None
    assert empty.retrieval.recall_at_k == {1: None, 3: None, 5: None}
    assert empty.retrieval.mean_reciprocal_rank is None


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


@pytest.mark.parametrize('ranking', ['relation-a', b'relation-a'])
def test_gold_set_rejects_string_like_ranked_retrieval_values(ranking: object) -> None:
    with pytest.raises(ValueError, match='ranked retrieval values'):
        evaluate_graph_gold_set(
            _reviewed_gold_set(),
            predictions_by_example={'example-a': GraphExamplePrediction()},
            ranked_retrieval_ids={'query-a': ranking},  # type: ignore[dict-item]
        )


def test_gold_set_rejects_non_string_ranked_retrieval_ids() -> None:
    with pytest.raises(ValueError, match='ranked retrieval values'):
        evaluate_graph_gold_set(
            _reviewed_gold_set(),
            predictions_by_example={'example-a': GraphExamplePrediction()},
            ranked_retrieval_ids={'query-a': ('relation-a', 3)},  # type: ignore[dict-item]
        )


def test_gold_set_rejects_non_sequence_ranked_retrieval_values() -> None:
    class RankedIds:
        def __init__(self, values: list[object]) -> None:
            self.values = values

        def __getitem__(self, index: object) -> object:
            return self.values[index]  # type: ignore[index]

        def __len__(self) -> int:
            return len(self.values)

    with pytest.raises(ValueError, match='ranked retrieval values'):
        evaluate_graph_gold_set(
            _reviewed_gold_set(),
            predictions_by_example={'example-a': GraphExamplePrediction()},
            ranked_retrieval_ids={'query-a': RankedIds(['relation-a'])},  # type: ignore[dict-item]
        )


def test_zero_denominator_metrics_and_offsets_are_not_evaluated() -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[],
        predicted_relations=[],
    )
    gold_set = _reviewed_gold_set()
    gold_set_without_queries = gold_set.model_copy(
        update={'examples': (gold_set.examples[0].model_copy(update={'retrieval_queries': ()}),)}
    )
    gold_set_report = evaluate_graph_gold_set(
        gold_set_without_queries,
        predictions_by_example={'example-a': GraphExamplePrediction()},
        ranked_retrieval_ids={},
    )

    assert report.entities.true_positive == 0
    assert (report.entities.precision, report.entities.recall, report.entities.f1) == (
        None,
        None,
        None,
    )
    assert report.evidence_locators.hit_rate is None
    assert report.entity_evidence_locators.hit_rate is None
    assert gold_set_report.structure.relation_endpoint_count == 0
    assert gold_set_report.structure.endpoint_entity_coverage is None
    assert gold_set_report.metrics.retrieval.query_count == 0
    serialized = graph_evaluation_report_to_dict(gold_set_report)
    assert serialized['retrieval_metric_status'] == 'not_evaluated_no_queries'
    assert serialized['classification_metric_status'] == 'diagnostic_only_incomplete_labels'
    assert gold_set_report.metrics.retrieval.recall_at_k == {1: None, 3: None, 5: None}
    assert gold_set_report.metrics.retrieval.mean_reciprocal_rank is None


def test_zero_precision_recall_sum_has_undefined_f1() -> None:
    report = evaluate_graph(
        gold_entities=['Alpha'],
        predicted_entities=['Beta'],
        gold_relations=[],
        predicted_relations=[],
    )
    locator_free_gold_set = _reviewed_gold_set().model_copy(
        update={
            'examples': (
                _reviewed_gold_set()
                .examples[0]
                .model_copy(
                    update={
                        'annotation_completeness': 'exhaustive',
                        'retrieval_queries': (),
                        'entities': (),
                        'relations': (),
                    }
                ),
            )
        }
    )
    no_gold_items = evaluate_graph_gold_set(
        locator_free_gold_set,
        predictions_by_example={'example-a': GraphExamplePrediction()},
        ranked_retrieval_ids={},
    )
    serialized = graph_evaluation_report_to_dict(no_gold_items)

    assert (report.entities.precision, report.entities.recall, report.entities.f1) == (
        0.0,
        0.0,
        None,
    )
    assert no_gold_items.metrics.entities.precision is None
    assert no_gold_items.metrics.relations.recall is None
    assert no_gold_items.metrics.entity_types is not None
    assert no_gold_items.metrics.entity_types.f1 is None
    assert not no_gold_items.classification_metrics_are_valid
    assert serialized['classification_metric_status'] == 'not_evaluated_no_annotations'
    assert serialized['retrieval_metric_status'] == 'not_evaluated_no_queries'


def test_retrieval_only_gold_set_keeps_classification_metrics_explicitly_empty() -> None:
    base = _reviewed_gold_set()
    example = base.examples[0].model_copy(
        update={
            'annotation_completeness': 'exhaustive',
            'entities': (),
            'relations': (),
            'retrieval_queries': (
                GoldRetrievalQuery(
                    query_id='query-only',
                    query='Which relation is absent?',
                    relevant_relation_ids=(),
                    relevance_complete=True,
                ),
            ),
        }
    )
    gold_set = base.model_copy(update={'examples': (example,)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={'example-a': GraphExamplePrediction()},
        ranked_retrieval_ids={'query-only': []},
    )

    assert not report.classification_metrics_are_valid
    assert report.retrieval_relevance_is_complete
    serialized = graph_evaluation_report_to_dict(report)
    assert serialized['classification_metric_status'] == 'not_evaluated_no_annotations'
    assert serialized['retrieval_metric_status'] == 'complete'


def test_exhaustive_negative_gold_set_with_false_positives_reports_valid_precision() -> None:
    base = _reviewed_gold_set()
    gold_set = base.model_copy(
        update={
            'examples': (
                base.examples[0].model_copy(
                    update={
                        'annotation_completeness': 'exhaustive',
                        'entities': (),
                        'relations': (),
                        'retrieval_queries': (),
                    }
                ),
            )
        }
    )
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(EntityPrediction('False Entity', 'Unit'),),
                relations=(RelationTriple('False Entity', 'supports', 'Other Entity'),),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.classification_metrics_are_valid
    assert report.metrics.entities.true_positive == 0
    assert report.metrics.entities.predicted == 1
    assert report.metrics.entities.gold == 0
    assert report.metrics.entities.precision == 0.0
    assert report.metrics.entities.recall is None
    assert report.metrics.entities.f1 is None
    assert report.metrics.relations.true_positive == 0
    assert report.metrics.relations.predicted == 1
    assert report.metrics.relations.gold == 0
    assert report.metrics.relations.precision == 0.0
    assert report.metrics.relations.recall is None
    assert report.metrics.relations.f1 is None
    assert report.metrics.entity_types is not None
    assert report.metrics.entity_types.extra == 1
    assert report.metrics.entity_types.precision == 0.0
    assert report.metrics.entity_types.recall is None
    assert report.metrics.entity_types.f1 is None
    serialized = graph_evaluation_report_to_dict(report)
    assert serialized['classification_metric_status'] == 'valid'
    assert serialized['retrieval_metric_status'] == 'not_evaluated_no_queries'


def test_incomplete_negative_gold_set_with_false_positives_stays_diagnostic() -> None:
    base = _reviewed_gold_set()
    gold_set = base.model_copy(
        update={
            'examples': (
                base.examples[0].model_copy(
                    update={
                        'annotation_completeness': 'targeted',
                        'entities': (),
                        'relations': (),
                        'retrieval_queries': (),
                    }
                ),
            )
        }
    )
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('False Entity',),
                relations=(RelationTriple('False Entity', 'supports', 'Other Entity'),),
            )
        },
        ranked_retrieval_ids={},
    )

    assert not report.classification_metrics_are_valid
    assert report.metrics.entities.precision == 0.0
    assert report.metrics.entities.recall is None
    assert report.metrics.relations.precision == 0.0
    assert report.metrics.relations.recall is None
    serialized = graph_evaluation_report_to_dict(report)
    assert serialized['classification_metric_status'] == 'diagnostic_only_incomplete_labels'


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
        page_start = locator_data['page_start']
        page_end = locator_data['page_end']
        assert isinstance(page_start, int) and not isinstance(page_start, bool)
        assert isinstance(page_end, int) and not isinstance(page_end, bool)
        return EvidenceLocator(
            file_sha256=str(locator_data['file_sha256']),
            locator=SourceLocator(
                kind='pdf_page',
                page_start=page_start,
                page_end=page_end,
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
    gold_pages = fixture['gold_evidence_locator']
    predicted_pages = fixture['predicted_evidence_locator']
    assert (
        predicted_pages['file_sha256'],
        predicted_pages['page_start'],
        predicted_pages['page_end'],
    ) == (
        gold_pages['file_sha256'],
        gold_pages['page_start'],
        gold_pages['page_end'] + 1,
    )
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

    def source_locator_pages(evidence: dict[str, object], key: str) -> tuple[int, int]:
        pages = evidence[key]
        assert isinstance(pages, list) and len(pages) == 2
        page_start, page_end = pages
        assert isinstance(page_start, int) and not isinstance(page_start, bool)
        assert isinstance(page_end, int) and not isinstance(page_end, bool)
        return page_start, page_end

    def source_locator(evidence: dict[str, object], key: str) -> EvidenceLocator:
        page_start, page_end = source_locator_pages(evidence, key)
        return EvidenceLocator(
            file_sha256=str(evidence['excerpt_sha256']),
            locator=SourceLocator(
                kind='pdf_page',
                page_start=page_start,
                page_end=page_end,
            ),
        )

    gold_relations = []
    predicted_relations = []
    for edge in relevant_edges:
        evidence = edge['evidence']
        gold_pages = source_locator_pages(evidence, 'gold_locator_pages')
        predicted_pages = source_locator_pages(evidence, 'predicted_locator_pages')
        assert predicted_pages[0] == gold_pages[0]
        assert predicted_pages[1] > gold_pages[1]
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
        edge['gold_locator_pages'][0] == edge['gold_locator_pages'][1] for edge in relevant_edges
    )
    assert all(
        edge['chunk_page_range'][0] <= edge['gold_locator_pages'][0]
        and edge['chunk_page_range'][1] >= edge['gold_locator_pages'][1]
        and edge['chunk_page_range'] != edge['gold_locator_pages']
        for edge in relevant_edges
    )
    assert all(
        edge['chunk_page_range'][1] - edge['chunk_page_range'][0] + 1 >= 7
        for edge in relevant_edges
    )


def _reviewed_gold_set(*, status: Literal['draft', 'reviewed'] = 'reviewed') -> GraphGoldSet:
    return GraphGoldSet(
        dataset_id='unit-gold-set',
        revision=1,
        title='Synthetic graph-evaluation fixture',
        annotation_protocol_version='protocol-1',
        status=status,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        reviewed_at=datetime(2026, 1, 2, tzinfo=UTC) if status == 'reviewed' else None,
        reviewed_by=('test-reviewer',) if status == 'reviewed' else (),
        graph_scope='test-scope',
        graph_snapshot_id='snapshot-1',
        source_documents=(
            GoldSourceDocument(
                document_id='doc-a',
                title='Synthetic source',
                file_sha256=FILE_A,
                source_format='pdf',
            ),
        ),
        predicate_aliases=(('supporting', 'supports'),),
        examples=(
            GraphGoldExample(
                example_id='example-a',
                split='test',
                modality='pdf_text',
                scope='single_chunk',
                document_ids=('doc-a',),
                entities=(
                    GoldEntityAnnotation(
                        entity_id='entity-a',
                        name='Alpha',
                        entity_type='Unit',
                        aliases=('A',),
                        evidence=(_locator(),),
                    ),
                    GoldEntityAnnotation(
                        entity_id='entity-b',
                        name='Beta',
                        entity_type='Event',
                        evidence=(_locator(char_start=42, char_end=48),),
                    ),
                ),
                relations=(
                    GoldRelationAnnotation(
                        relation_id='relation-a',
                        subject_entity_id='entity-a',
                        predicate='supports',
                        object_entity_id='entity-b',
                        evidence=(_locator(),),
                    ),
                ),
                retrieval_queries=(
                    GoldRetrievalQuery(
                        query_id='query-a',
                        query='Which event is supported?',
                        relevant_relation_ids=('relation-a',),
                    ),
                ),
            ),
        ),
    )


def _gold_set_with_entity_type_cases() -> GraphGoldSet:
    base = _reviewed_gold_set()
    example = base.examples[0]
    example = example.model_copy(
        update={
            'entities': (
                *example.entities,
                GoldEntityAnnotation(
                    entity_id='entity-gamma',
                    name='Gamma',
                    entity_type='Location',
                    evidence=(_locator(char_start=50, char_end=55),),
                ),
                GoldEntityAnnotation(
                    entity_id='entity-delta',
                    name='Delta',
                    entity_type='Person',
                    evidence=(_locator(char_start=56, char_end=61),),
                ),
            ),
        }
    )
    return base.model_copy(update={'examples': (example,)})


@pytest.mark.parametrize(
    ('subject_id', 'object_id', 'expected_true_positive'),
    [
        (None, None, 0),
        ('entity-a', 'entity-b', 1),
        ('entity-a2', 'entity-b', 0),
        ('entity-a', None, 0),
    ],
    ids=['ambiguous-legacy', 'correct-identities', 'wrong-subject', 'ambiguous-object'],
)
def test_duplicate_gold_names_require_unambiguous_relation_identities(
    subject_id: str | None,
    object_id: str | None,
    expected_true_positive: int,
) -> None:
    predicted_relation = RelationTriple(
        'Alpha',
        'supports',
        'Beta',
        (_locator(),),
        subject_entity_id=subject_id,
        object_entity_id=object_id,
    )
    report = evaluate_graph_gold_set(
        _gold_set_with_duplicate_names(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b2'),
                ),
                relations=(predicted_relation,),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.metrics.relations.true_positive == expected_true_positive
    assert report.metrics.relations.gold == 3
    assert report.metrics.relations.predicted == 1
    assert report.metrics.relations.recall == expected_true_positive / 3


def test_one_prediction_cannot_satisfy_duplicate_gold_relation_evidence() -> None:
    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[
            RelationTriple('Alpha', 'supports', 'Beta', (_locator(),)),
            RelationTriple('Alpha', 'supports', 'Beta', (_locator(page_start=6, page_end=6),)),
        ],
        predicted_relations=[
            RelationTriple(
                'Alpha',
                'supports',
                'Beta',
                (_locator(page_start=5, page_end=7),),
            )
        ],
    )

    assert report.relations.true_positive == 1
    assert report.relations.recall == 0.5
    assert report.evidence_locators.evaluated_relations == 2
    assert report.evidence_locators.hits == 1
    assert report.evidence_locators.hit_rate == 0.5


def test_duplicate_gold_identity_selection_also_allocates_evidence_once() -> None:
    report = evaluate_graph_gold_set(
        _gold_set_with_duplicate_names(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b2'),
                ),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='entity-a',
                        object_entity_id='entity-b',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.metrics.relations.true_positive == 1
    assert report.metrics.relations.recall == 1 / 3
    assert report.metrics.evidence_locators.evaluated_relations == 3
    assert report.metrics.evidence_locators.hits == 1
    assert report.metrics.evidence_locators.hit_rate == 1 / 3
    assert report.metrics.entity_evidence_locators.evaluated_items == 4


def test_duplicate_same_name_entity_evidence_preserves_denominator_and_avoids_pooling() -> None:
    gold_set = _gold_set_with_duplicate_entity_annotations()
    one_prediction = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),),
                entity_evidence={
                    'entity-a1': (_locator(page_start=5, page_end=7),),
                },
            )
        },
        ranked_retrieval_ids={},
    )
    distinct_predictions = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),
                    EntityPrediction('Alpha', 'Event', entity_id='entity-a2'),
                ),
                entity_evidence={
                    'entity-a1': (_locator(page_start=5, page_end=5),),
                    'entity-a2': (_locator(page_start=6, page_end=6),),
                },
            )
        },
        ranked_retrieval_ids={},
    )

    assert one_prediction.metrics.entity_evidence_locators.evaluated_items == 2
    assert one_prediction.metrics.entity_evidence_locators.hits == 1
    assert one_prediction.metrics.entity_evidence_locators.hit_rate == 0.5
    assert distinct_predictions.metrics.entity_evidence_locators.evaluated_items == 2
    assert distinct_predictions.metrics.entity_evidence_locators.hits == 2
    assert distinct_predictions.metrics.entity_evidence_locators.hit_rate == 1.0


def test_duplicate_same_name_entity_types_respect_supplied_identities() -> None:
    gold_set = _gold_set_with_duplicate_entity_annotations()
    correct = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),
                    EntityPrediction('Alpha', 'Event', entity_id='entity-a2'),
                )
            )
        },
        ranked_retrieval_ids={},
    )
    swapped = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Event', entity_id='entity-a1'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
                )
            )
        },
        ranked_retrieval_ids={},
    )

    assert correct.metrics.entity_types is not None
    assert correct.metrics.entity_types.correct == 2
    assert correct.metrics.entity_types.incorrect == 0
    assert swapped.metrics.entity_types is not None
    assert swapped.metrics.entity_types.correct == 0
    assert swapped.metrics.entity_types.incorrect == 2


def test_duplicate_same_name_endpoints_use_identity_for_coverage_and_self_loops() -> None:
    gold_set = _gold_set_with_duplicate_entity_annotations()
    wrong_endpoint = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),
                    EntityPrediction('Alpha', 'Event', entity_id='entity-a2'),
                ),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'relates_to',
                        'Alpha',
                        subject_entity_id='entity-a1',
                        object_entity_id='entity-a2',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )
    missing_endpoint = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'relates_to',
                        'Alpha',
                        subject_entity_id='entity-a2',
                        object_entity_id='entity-a1',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert wrong_endpoint.structure.self_loop_count == 0
    assert wrong_endpoint.structure.self_loops_unmatched_to_gold == 0
    assert wrong_endpoint.structure.endpoint_entity_coverage == 1.0
    assert missing_endpoint.structure.self_loop_count == 0
    assert missing_endpoint.structure.endpoints_missing_from_entity_set == 1
    assert missing_endpoint.structure.endpoint_entity_coverage == 0.5


def test_duplicate_same_name_relation_evidence_uses_one_to_one_max_matching() -> None:
    gold_relations = [
        RelationTriple('Alpha', 'supports', 'Beta', (_locator(page_start=5, page_end=5),)),
        RelationTriple('Alpha', 'supports', 'Beta', (_locator(page_start=6, page_end=6),)),
    ]
    predicted_relations = [
        RelationTriple('Alpha', 'supports', 'Beta', (_locator(page_start=6, page_end=6),)),
        RelationTriple('Alpha', 'supports', 'Beta', (_locator(page_start=5, page_end=5),)),
    ]

    report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=gold_relations,
        predicted_relations=predicted_relations,
    )

    assert report.relations.true_positive == 2
    assert report.evidence_locators.evaluated_relations == 2
    assert report.evidence_locators.hits == 2
    assert report.evidence_locators.hit_rate == 1.0


@pytest.mark.parametrize(
    'entity_id',
    [None, 'wrong-entity'],
    ids=['absent-id', 'wrong-id'],
)
def test_duplicate_same_name_entities_reject_unmatched_ids_for_entity_type_and_evidence(
    entity_id: str | None,
) -> None:
    report = evaluate_graph_gold_set(
        _gold_set_with_duplicate_entity_annotations(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id=entity_id,
                        evidence=(_locator(page_start=5, page_end=5),),
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.metrics.entities.true_positive == 0
    assert report.metrics.entities.predicted == 1
    assert report.metrics.entities.gold == 2
    assert report.metrics.entity_types is not None
    assert report.metrics.entity_types.correct == 0
    assert report.metrics.entity_types.incorrect == 0
    assert report.metrics.entity_types.missing == 2
    assert report.metrics.entity_types.extra == 1
    assert report.metrics.entity_evidence_locators.evaluated_items == 2
    assert report.metrics.entity_evidence_locators.hits == 0
    assert report.metrics.entity_evidence_locators.hit_rate == 0.0


def test_duplicate_same_name_endpoints_reject_wrong_or_absent_ids() -> None:
    gold_set = _gold_set_with_duplicate_entity_annotations()
    valid_entities = (
        EntityPrediction('Alpha', 'Unit', entity_id='entity-a1'),
        EntityPrediction('Alpha', 'Event', entity_id='entity-a2'),
    )

    absent_endpoint_ids = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=valid_entities,
                relations=(RelationTriple('Alpha', 'relates_to', 'Alpha'),),
            )
        },
        ranked_retrieval_ids={},
    )
    partial_endpoint_ids = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=valid_entities,
                relations=(
                    RelationTriple(
                        'Alpha',
                        'relates_to',
                        'Alpha',
                        subject_entity_id='entity-a1',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )
    wrong_endpoint_id = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=valid_entities,
                relations=(
                    RelationTriple(
                        'Alpha',
                        'relates_to',
                        'Alpha',
                        subject_entity_id='wrong-entity',
                        object_entity_id='entity-a2',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert absent_endpoint_ids.structure.self_loop_count == 0
    assert absent_endpoint_ids.structure.endpoints_missing_from_entity_set == 2
    assert absent_endpoint_ids.structure.endpoint_entity_coverage == 0.0
    assert partial_endpoint_ids.structure.self_loop_count == 0
    assert partial_endpoint_ids.structure.endpoints_missing_from_entity_set == 1
    assert partial_endpoint_ids.structure.endpoint_entity_coverage == 0.5
    assert wrong_endpoint_id.structure.self_loop_count == 0
    assert wrong_endpoint_id.structure.endpoints_missing_from_entity_set == 1
    assert wrong_endpoint_id.structure.endpoint_entity_coverage == 0.5


@pytest.mark.parametrize(
    ('subject_id', 'object_id'),
    [
        (None, None),
        ('wrong-a', 'wrong-b'),
        ('entity-a', None),
        (None, 'entity-b'),
    ],
    ids=['absent-ids', 'wrong-ids', 'absent-object-id', 'absent-subject-id'],
)
def test_duplicate_gold_relations_reject_wrong_or_absent_ids_for_matching_and_locators(
    subject_id: str | None,
    object_id: str | None,
) -> None:
    report = evaluate_graph_gold_set(
        _gold_set_with_duplicate_names(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b2'),
                ),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id=subject_id,
                        object_entity_id=object_id,
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.metrics.relations.true_positive == 0
    assert report.metrics.evidence_locators.evaluated_items == 3
    assert report.metrics.evidence_locators.hits == 0
    assert report.metrics.evidence_locators.hit_rate == 0.0


def test_duplicate_relation_locator_hits_remain_one_to_one_per_prediction() -> None:
    report = evaluate_graph_gold_set(
        _gold_set_with_duplicate_names(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b2'),
                ),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='entity-a',
                        object_entity_id='entity-b',
                    ),
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='entity-a',
                        object_entity_id='entity-b',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    assert report.metrics.relations.true_positive == 2
    assert report.metrics.relations.gold == 3
    assert report.metrics.evidence_locators.evaluated_items == 3
    assert report.metrics.evidence_locators.hits == 2
    assert report.metrics.evidence_locators.hit_rate == 2 / 3


def test_relation_identity_matching_requires_matching_endpoint_names_and_ids() -> None:
    report = evaluate_graph_gold_set(
        _reviewed_gold_set(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                ),
                relations=(
                    RelationTriple(
                        'Beta',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='entity-a',
                        object_entity_id='entity-b',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.metrics.relations.true_positive == 0
    assert report.metrics.evidence_locators.evaluated_items == 1
    assert report.metrics.evidence_locators.hits == 0


def test_relation_endpoint_coverage_rejects_wrong_predicted_entity_id() -> None:
    report = evaluate_graph_gold_set(
        _reviewed_gold_set(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='wrong-entity-a'),
                    EntityPrediction('Beta', 'Event', entity_id='entity-b'),
                ),
                relations=(RelationTriple('Alpha', 'supports', 'Beta'),),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.structure.endpoints_missing_from_entity_set == 1
    assert report.structure.endpoint_entity_coverage == 0.5


def test_locator_metrics_report_containment_coverage_not_exact_localization() -> None:
    gold = _locator()
    wider = _locator(page_start=4, page_end=6, char_start=28, char_end=45)
    narrower = _locator(page_start=5, page_end=5, char_start=31, char_end=42)

    def report_for(predicted: EvidenceLocator):
        return evaluate_graph(
            gold_entities=[],
            predicted_entities=[],
            gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold,))],
            predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (predicted,))],
        )

    wider_report = report_for(wider)
    narrower_report = report_for(narrower)
    assert wider_report.evidence_locators.covered_items == 1
    assert wider_report.evidence_locators.coverage_rate == 1.0
    assert wider_report.evidence_locator_coverage is wider_report.evidence_locators
    assert narrower_report.evidence_locators.hits == 0
    assert narrower_report.evidence_locators.coverage_rate == 0.0


def test_entity_type_metrics_cover_aliases_wrong_missing_untyped_and_extra_types() -> None:
    report = evaluate_graph_gold_set(
        _gold_set_with_entity_type_cases(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Ａ', ' ＵＮＩＴ '),
                    EntityPrediction('Beta', 'Incident'),
                    'Gamma',
                    EntityPrediction('Epsilon', 'Other'),
                ),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.metrics.entities.true_positive == 3
    assert report.metrics.entities.precision == pytest.approx(3 / 4)
    assert report.metrics.entities.recall == pytest.approx(3 / 4)
    assert report.metrics.entity_types is not None
    type_metrics = report.metrics.entity_types
    assert type_metrics.correct == 1
    assert type_metrics.incorrect == 2
    assert type_metrics.untyped == 1
    assert type_metrics.missing == 1
    assert type_metrics.extra == 1
    assert type_metrics.predicted == 4
    assert type_metrics.gold == 4
    assert type_metrics.precision == pytest.approx(1 / 4)
    assert type_metrics.recall == pytest.approx(1 / 4)
    assert type_metrics.f1 == pytest.approx(1 / 4)


def test_entity_type_metrics_count_all_legacy_string_predictions_as_untyped() -> None:
    report = evaluate_graph_gold_set(
        _reviewed_gold_set(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('Alpha', 'Beta', 'Extra'),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.metrics.entity_types is not None
    type_metrics = report.metrics.entity_types
    assert type_metrics.correct == 0
    assert type_metrics.incorrect == 2
    assert type_metrics.untyped == 3
    assert type_metrics.missing == 0
    assert type_metrics.extra == 1
    assert type_metrics.predicted == 3
    assert type_metrics.gold == 2
    assert type_metrics.precision == 0.0
    assert type_metrics.recall == 0.0
    assert type_metrics.f1 is None


def test_entity_type_metrics_serialize_separately_from_name_metrics() -> None:
    report = evaluate_graph_gold_set(
        _reviewed_gold_set(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('A', 'Unit'),
                    EntityPrediction('Beta', 'event'),
                ),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.metrics.entities.f1 == 1.0
    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    assert serialized['metrics']['entities']['f1'] == 1.0
    assert serialized['metrics']['entity_types'] == {
        'correct': 2,
        'incorrect': 0,
        'untyped': 0,
        'missing': 0,
        'extra': 0,
        'predicted': 2,
        'gold': 2,
        'precision': 1.0,
        'recall': 1.0,
        'f1': 1.0,
    }


def test_reviewed_gold_set_round_trip_is_immutable_and_evaluable(tmp_path: Path) -> None:
    gold_set = _reviewed_gold_set()
    path = tmp_path / 'unit-gold-set-v1.json'
    digest = save_graph_gold_set(path, gold_set)
    loaded = load_graph_gold_set(path, require_reviewed=True)
    assert loaded == gold_set
    assert digest == graph_gold_set_sha256(loaded)
    with pytest.raises(FileExistsError, match='new revision'):
        save_graph_gold_set(path, gold_set)

    report = evaluate_graph_gold_set(
        loaded,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('A', 'Beta', 'Gamma'),
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supporting',
                        'Beta',
                        (_locator(page_start=5, page_end=7, char_start=28, char_end=50),),
                    ),
                ),
                entity_evidence={
                    'A': (_locator(page_start=5, page_end=7, char_start=28, char_end=50),),
                    'Beta': (_locator(char_start=42, char_end=48),),
                },
            )
        },
        ranked_retrieval_ids={'query-a': ['irrelevant', 'relation-a']},
        recall_at=(1, 2),
        split='test',
        modality='pdf_text',
        scope='single_chunk',
    )
    serialized = graph_evaluation_report_to_dict(report)
    assert report.dataset_id == 'unit-gold-set'
    assert report.revision == 1
    assert (report.split, report.modality, report.scope) == ('test', 'pdf_text', 'single_chunk')
    assert report.gold_set_sha256 == digest
    assert report.metrics.entities.precision == pytest.approx(2 / 3)
    assert report.metrics.entities.recall == 1.0
    assert report.metrics.relations.f1 == 1.0
    assert report.metrics.evidence_locators.hit_rate == 1.0
    assert report.metrics.entity_evidence_locators.hit_rate == 1.0
    assert report.metrics.retrieval.recall_at_k == {1: 0.0, 2: 1.0}
    assert report.metrics.retrieval.mean_reciprocal_rank == pytest.approx(0.5)
    assert not report.classification_metrics_are_valid
    assert not report.retrieval_relevance_is_complete
    assert report.structure.endpoint_entity_coverage == 1.0
    serialized_metrics = serialized['metrics']
    assert isinstance(serialized_metrics, dict)
    serialized_retrieval = serialized_metrics['retrieval']
    assert isinstance(serialized_retrieval, dict)
    assert serialized_retrieval['recall_at_k'] == {'1': 0.0, '2': 1.0}
    assert serialized['classification_metrics_are_valid'] is False
    assert serialized['classification_metric_status'] == 'diagnostic_only_incomplete_labels'
    assert serialized['retrieval_metric_status'] == 'known_relevant_items_only'
    json.dumps(serialized)


def test_targeted_gold_set_reports_self_loops_without_claiming_exhaustive_accuracy() -> None:
    gold_set = _reviewed_gold_set()
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('Alpha', 'Beta'),
                relations=(
                    RelationTriple('Alpha', 'supports', 'Alpha'),
                    RelationTriple('Alpha', 'supports', 'Unlisted endpoint'),
                ),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    assert report.structure.predicted_relation_count == 2
    assert report.structure.self_loop_count == 1
    assert report.structure.self_loops_unmatched_to_gold == 1
    assert report.structure.endpoints_missing_from_entity_set == 1
    assert report.structure.endpoint_entity_coverage == pytest.approx(0.75)
    assert report.classification_metrics_are_valid is False

    with pytest.raises(ValueError, match='exactly the selected examples'):
        evaluate_graph_gold_set(
            gold_set,
            predictions_by_example={},
            ranked_retrieval_ids={'query-a': []},
        )


def test_exhaustive_gold_set_and_complete_relevance_enable_valid_metrics() -> None:
    gold_set = _reviewed_gold_set()
    example = gold_set.examples[0].model_copy(
        update={
            'annotation_completeness': 'exhaustive',
            'retrieval_queries': (
                gold_set.examples[0]
                .retrieval_queries[0]
                .model_copy(update={'relevance_complete': True}),
            ),
        }
    )
    exhaustive = gold_set.model_copy(update={'examples': (example,)})
    report = evaluate_graph_gold_set(
        exhaustive,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('Alpha', 'Beta'),
                relations=(RelationTriple('Alpha', 'supports', 'Beta'),),
            )
        },
        ranked_retrieval_ids={'query-a': ['relation-a']},
    )

    assert report.classification_metrics_are_valid
    assert report.retrieval_relevance_is_complete


def test_gold_set_refuses_draft_evaluation_and_unpinned_retrieval_labels() -> None:
    draft = _reviewed_gold_set(status='draft')
    with pytest.raises(ValueError, match='manually reviewed'):
        evaluate_graph_gold_set(
            draft,
            predictions_by_example={'example-a': GraphExamplePrediction()},
            ranked_retrieval_ids={'query-a': []},
        )

    values = _reviewed_gold_set().model_dump(mode='python')
    values['graph_snapshot_id'] = None
    with pytest.raises(ValueError, match='graph_snapshot_id'):
        GraphGoldSet.model_validate(values)


@pytest.mark.parametrize(
    'example_updates',
    [
        pytest.param(
            {'relations': [], 'retrieval_queries': []},
            id='entity-annotation',
        ),
        pytest.param(
            {'retrieval_queries': []},
            id='relation-annotation',
        ),
        pytest.param(
            {
                'entities': [],
                'relations': [],
                'retrieval_queries': [
                    {
                        'query_id': 'query-empty',
                        'query': 'Which relation does not exist?',
                        'relevant_relation_ids': [],
                        'relevance_complete': True,
                    }
                ],
            },
            id='retrieval-query-annotation',
        ),
    ],
)
def test_reviewed_gold_set_accepts_each_annotation_category(
    example_updates: dict[str, object],
) -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0].update(example_updates)
    gold_set = GraphGoldSet.model_validate(values)
    assert gold_set.status == 'reviewed'


def test_reviewed_gold_set_rejects_zero_gold_annotations(tmp_path: Path) -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0].update({'entities': [], 'relations': [], 'retrieval_queries': []})
    with pytest.raises(
        ValueError, match='at least one entity, relation, or retrieval query annotation'
    ):
        GraphGoldSet.model_validate(values)

    path = tmp_path / 'empty-reviewed-gold-set.json'
    path.write_text(json.dumps(values), encoding='utf-8')
    with pytest.raises(
        ValueError, match='at least one entity, relation, or retrieval query annotation'
    ):
        load_graph_gold_set(path, require_reviewed=True)


def test_draft_gold_set_may_keep_zero_gold_annotations() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values.update({'status': 'draft', 'reviewed_at': None, 'reviewed_by': []})
    values['examples'][0].update({'entities': [], 'relations': [], 'retrieval_queries': []})
    draft = GraphGoldSet.model_validate(values)
    assert draft.status == 'draft'

    with pytest.raises(ValueError, match='manually reviewed'):
        evaluate_graph_gold_set(
            draft,
            predictions_by_example={'example-a': GraphExamplePrediction()},
        )


def test_gold_set_scores_repeated_labels_per_example_without_collapsing() -> None:
    base = _reviewed_gold_set()
    first = base.examples[0].model_copy(
        update={
            'annotation_completeness': 'exhaustive',
            'retrieval_queries': (),
        }
    )
    second = first.model_copy(
        update={
            'example_id': 'example-b',
            'entities': (
                first.entities[0].model_copy(update={'entity_id': 'entity-c', 'aliases': ()}),
                first.entities[1].model_copy(update={'entity_id': 'entity-d'}),
            ),
            'relations': (
                first.relations[0].model_copy(
                    update={
                        'relation_id': 'relation-b',
                        'subject_entity_id': 'entity-c',
                        'object_entity_id': 'entity-d',
                    }
                ),
            ),
        }
    )
    gold_set = base.model_copy(update={'examples': (first, second)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit'),
                    EntityPrediction('Beta', 'Event'),
                ),
                relations=(RelationTriple('Alpha', 'supports', 'Beta', (_locator(),)),),
                entity_evidence={
                    'Alpha': (_locator(),),
                    'Beta': (_locator(char_start=42, char_end=48),),
                },
            ),
            'example-b': GraphExamplePrediction(),
        },
    )

    assert report.metrics.entities.gold == 4
    assert report.metrics.entities.true_positive == 2
    assert report.metrics.entities.precision == 1.0
    assert report.metrics.entities.recall == 0.5
    assert report.metrics.relations.gold == 2
    assert report.metrics.relations.true_positive == 1
    assert report.metrics.relations.recall == 0.5
    assert report.metrics.evidence_locators.evaluated_items == 2
    assert report.metrics.evidence_locators.hits == 1
    assert report.metrics.evidence_locators.hit_rate == 0.5
    assert report.metrics.entity_evidence_locators.evaluated_items == 4
    assert report.metrics.entity_evidence_locators.hits == 2
    assert report.metrics.entity_evidence_locators.hit_rate == 0.5
    assert report.metrics.entity_types is not None
    assert report.metrics.entity_types.correct == 2
    assert report.metrics.entity_types.incorrect == 0
    assert report.metrics.entity_types.untyped == 0
    assert report.metrics.entity_types.missing == 2
    assert report.metrics.entity_types.extra == 0
    assert report.metrics.entity_types.precision == 1.0
    assert report.metrics.entity_types.recall == 0.5


def test_gold_set_complete_no_answer_query_is_evaluated_without_division_by_zero() -> None:
    base = _reviewed_gold_set()
    example = base.examples[0].model_copy(
        update={
            'retrieval_queries': (
                GoldRetrievalQuery(
                    query_id='query-empty',
                    query='Which relation does not exist?',
                    relevant_relation_ids=(),
                    relevance_complete=True,
                ),
                GoldRetrievalQuery(
                    query_id='query-empty-correct',
                    query='Which other relation does not exist?',
                    relevant_relation_ids=(),
                    relevance_complete=True,
                ),
            ),
        }
    )
    gold_set = base.model_copy(update={'examples': (example,)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={'example-a': GraphExamplePrediction()},
        ranked_retrieval_ids={'query-empty': ['unexpected'], 'query-empty-correct': []},
    )

    assert report.retrieval_relevance_is_complete is True
    assert report.query_count == 2
    assert report.metrics.retrieval.query_count == 2
    assert report.metrics.retrieval.scored_query_count == 0
    assert report.metrics.retrieval.no_answer_query_count == 2
    assert report.metrics.retrieval.no_answer_empty_return_count == 1
    assert report.metrics.retrieval.no_answer_empty_return_rate == 0.5
    assert report.metrics.retrieval.recall_at_k == {1: None, 3: None, 5: None}
    assert report.metrics.retrieval.mean_reciprocal_rank is None

    serialized = graph_evaluation_report_to_dict(report)
    serialized_metrics = serialized['metrics']
    assert isinstance(serialized_metrics, dict)
    serialized_retrieval = serialized_metrics['retrieval']
    assert isinstance(serialized_retrieval, dict)
    assert serialized_retrieval['no_answer_query_count'] == 2
    assert serialized_retrieval['no_answer_empty_return_count'] == 1
    assert serialized_retrieval['no_answer_empty_return_rate'] == 0.5
    assert serialized_retrieval['recall_at_k'] == {
        '1': None,
        '3': None,
        '5': None,
    }
    assert serialized_retrieval['mean_reciprocal_rank'] is None
    json.dumps(serialized)


def test_gold_set_rejects_unknown_evidence_source_and_entity_reference() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['relations'][0]['evidence'][0]['file_sha256'] = FILE_B
    with pytest.raises(ValueError, match='document listed'):
        GraphGoldSet.model_validate(values)

    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['relations'][0]['subject_entity_id'] = 'missing'
    with pytest.raises(ValueError, match='unknown entity'):
        GraphGoldSet.model_validate(values)


def test_gold_set_rejects_duplicate_source_document_ids() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['source_documents'].append(dict(values['source_documents'][0]))
    with pytest.raises(ValueError, match='source document ids must be unique'):
        GraphGoldSet.model_validate(values)


def test_gold_set_rejects_ambiguous_entity_aliases() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['entities'][0]['aliases'] = ['Shared alias']
    values['examples'][0]['entities'][1]['aliases'] = ['Shared alias']
    with pytest.raises(ValueError, match='entity alias is ambiguous'):
        GraphGoldSet.model_validate(values)

    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['entities'][0]['aliases'] = [' Shared alias ']
    values['examples'][0]['entities'][1]['aliases'] = ['SHARED ALIAS']
    with pytest.raises(ValueError, match='entity alias is ambiguous'):
        GraphGoldSet.model_validate(values)


def test_gold_set_alias_validation_preserves_canonical_precedence() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['entities'][0]['aliases'] = ['  BETA  ']
    with pytest.raises(ValueError, match='entity alias conflicts with a canonical name'):
        GraphGoldSet.model_validate(values)

    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['entities'][0]['aliases'] = ['  alpha  ']
    validated = GraphGoldSet.model_validate(values)
    assert validated.examples[0].entities[0].aliases == ('  alpha  ',)


def test_gold_set_alias_validation_normalizes_linearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import business_core.graph_evaluation as graph_evaluation

    base = _reviewed_gold_set()
    example = base.examples[0]
    entity_count = 80
    entities = tuple(
        GoldEntityAnnotation(
            entity_id=f'entity-{index}',
            name=f'Entity {index}',
            entity_type='Unit',
            aliases=(f'Alias {index}', f'Alt {index}'),
            evidence=(_locator(page_start=5, page_end=5),),
        )
        for index in range(entity_count)
    )
    gold_set = base.model_copy(
        update={
            'examples': (
                example.model_copy(
                    update={
                        'entities': entities,
                        'relations': (),
                        'retrieval_queries': (),
                    }
                ),
            )
        }
    )
    payload = gold_set.model_dump(mode='json')
    calls = 0
    original_normalize = graph_evaluation.normalize_label

    def counting_normalize(value: str) -> str:
        nonlocal calls
        calls += 1
        return original_normalize(value)

    monkeypatch.setattr(graph_evaluation, 'normalize_label', counting_normalize)
    validated = GraphGoldSet.model_validate(payload)
    alias_count = sum(len(entity.aliases) for entity in validated.examples[0].entities)
    linear_budget = 4 * (entity_count + alias_count + len(validated.predicate_aliases))
    assert calls <= linear_budget


def test_load_graph_gold_set_rejects_oversized_file(tmp_path: Path) -> None:
    path = tmp_path / 'oversized-gold-set.json'
    with path.open('wb') as file:
        file.truncate(MAX_GRAPH_GOLD_SET_BYTES + 1)
    with pytest.raises(ValueError, match='size limit'):
        load_graph_gold_set(path)


def test_save_graph_gold_set_matches_byte_limit_before_creating_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    import business_core.graph_evaluation as graph_evaluation

    gold_set = _reviewed_gold_set()
    payload = (
        json.dumps(
            gold_set.model_dump(mode='json'),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + '\n'
    ).encode('utf-8')
    monkeypatch.setattr(graph_evaluation, 'MAX_GRAPH_GOLD_SET_BYTES', len(payload))

    exact_path = tmp_path / 'exact-gold-set.json'
    digest = save_graph_gold_set(exact_path, gold_set)
    assert exact_path.read_bytes() == payload
    assert load_graph_gold_set(exact_path) == gold_set
    assert digest == graph_gold_set_sha256(gold_set)

    monkeypatch.setattr(graph_evaluation, 'MAX_GRAPH_GOLD_SET_BYTES', len(payload) - 1)
    with pytest.raises(ValueError, match='size limit'):
        load_graph_gold_set(exact_path)

    oversized_dir = tmp_path / 'oversized'
    oversized_dir.mkdir()
    oversized_path = oversized_dir / 'oversized-gold-set.json'

    def forbidden_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        raise AssertionError('size-limited save must not create a temporary file')

    monkeypatch.setattr(tempfile, 'mkstemp', forbidden_mkstemp)
    with pytest.raises(ValueError, match='size limit'):
        save_graph_gold_set(oversized_path, gold_set)
    assert not oversized_path.exists()
    assert list(oversized_dir.iterdir()) == []


def test_gold_set_rejects_example_referencing_unknown_document() -> None:
    values = _reviewed_gold_set().model_dump(mode='json')
    values['examples'][0]['document_ids'] = ['doc-a', 'doc-missing']
    with pytest.raises(ValueError, match='references an unknown document'):
        GraphGoldSet.model_validate(values)


def _multi_file_entity_gold_set() -> GraphGoldSet:
    base = _reviewed_gold_set()
    documents = (
        *base.source_documents,
        GoldSourceDocument(
            document_id='doc-b',
            title='Synthetic second source',
            file_sha256=FILE_B,
            source_format='pdf',
        ),
    )
    example = base.examples[0].model_copy(
        update={
            'document_ids': ('doc-a', 'doc-b'),
            'entities': (
                GoldEntityAnnotation(
                    entity_id='entity-a',
                    name='Alpha',
                    entity_type='Unit',
                    aliases=(),
                    evidence=(
                        _locator(file_sha256=FILE_A),
                        _locator(file_sha256=FILE_B),
                    ),
                ),
            ),
            'relations': (),
            'retrieval_queries': (),
        }
    )
    return base.model_copy(update={'source_documents': documents, 'examples': (example,)})


def _multi_file_relation_gold_set(*, duplicate_relations: bool = False) -> GraphGoldSet:
    base = _reviewed_gold_set()
    documents = (
        *base.source_documents,
        GoldSourceDocument(
            document_id='doc-b',
            title='Synthetic second source',
            file_sha256=FILE_B,
            source_format='pdf',
        ),
    )
    relation = GoldRelationAnnotation(
        relation_id='relation-a',
        subject_entity_id='entity-a',
        predicate='supports',
        object_entity_id='entity-b',
        evidence=(
            _locator(file_sha256=FILE_A),
            _locator(file_sha256=FILE_B),
        ),
    )
    relations = (
        (relation, relation.model_copy(update={'relation_id': 'relation-b'}))
        if duplicate_relations
        else (relation,)
    )
    example = base.examples[0].model_copy(
        update={
            'document_ids': ('doc-a', 'doc-b'),
            'relations': relations,
            'retrieval_queries': (),
        }
    )
    return base.model_copy(update={'source_documents': documents, 'examples': (example,)})


def test_relation_source_metrics_require_complete_single_prediction_and_exact_all_files() -> None:
    gold_a = _locator(file_sha256=FILE_A)
    gold_b = _locator(file_sha256=FILE_B)
    wide_b = _locator(
        file_sha256=FILE_B,
        page_start=4,
        page_end=6,
        char_start=28,
        char_end=45,
    )
    gold = RelationTriple('Alpha', 'supports', 'Beta', (gold_a, gold_b))
    partial_report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[gold],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold_a,))],
    )
    wide_report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[gold],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold_a, wide_b))],
    )
    exact_report = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[gold],
        predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold_a, gold_b))],
    )

    for report in (partial_report, wide_report, exact_report):
        assert report.evidence_locators.hits == 1
        assert report.evidence_locators.evaluated_relations == 1
        assert report.evidence_locators.hit_rate == 1.0
        metrics = report.evidence_locator_sources
        assert metrics is not None
        assert metrics.evaluated_items == 1
        assert metrics.multi_file_evaluated_items == 1

    partial = partial_report.evidence_locator_sources
    assert partial is not None
    assert partial.full_source_hits == 0
    assert partial.full_source_hit_rate == 0.0
    assert partial.exact_hits == 0
    assert partial.exact_hit_rate == 0.0
    assert partial.multi_file_full_source_hits == 0
    assert partial.multi_file_full_source_hit_rate == 0.0
    assert partial.multi_file_exact_hits == 0
    assert partial.multi_file_exact_hit_rate == 0.0

    wide = wide_report.evidence_locator_sources
    assert wide is not None
    assert wide.full_source_hits == 1
    assert wide.full_source_hit_rate == 1.0
    assert wide.exact_hits == 0
    assert wide.exact_hit_rate == 0.0
    assert wide.multi_file_full_source_hit_rate == 1.0
    assert wide.multi_file_exact_hit_rate == 0.0

    exact = exact_report.evidence_locator_sources
    assert exact is not None
    assert exact.full_source_hits == 1
    assert exact.exact_hits == 1
    assert exact.multi_file_full_source_hit_rate == 1.0
    assert exact.multi_file_exact_hit_rate == 1.0


def test_relation_source_metrics_no_stitching_or_same_file_multi_file() -> None:
    gold_a = _locator(file_sha256=FILE_A)
    gold_b = _locator(file_sha256=FILE_B)
    stitched = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold_a, gold_b))],
        predicted_relations=[
            RelationTriple('Alpha', 'supports', 'Beta', (gold_a,)),
            RelationTriple('Alpha', 'supports', 'Beta', (gold_b,)),
        ],
    )

    assert stitched.evidence_locators.hits == 1
    stitched_metrics = stitched.evidence_locator_sources
    assert stitched_metrics is not None
    assert stitched_metrics.evaluated_items == 1
    assert stitched_metrics.full_source_hits == 0
    assert stitched_metrics.exact_hits == 0
    assert stitched_metrics.multi_file_evaluated_items == 1
    assert stitched_metrics.multi_file_full_source_hits == 0
    assert stitched_metrics.multi_file_exact_hits == 0
    assert stitched_metrics.multi_file_full_source_hit_rate == 0.0
    assert stitched_metrics.multi_file_exact_hit_rate == 0.0

    same_file = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[
            RelationTriple(
                'Alpha',
                'supports',
                'Beta',
                (
                    _locator(file_sha256=FILE_A, page_start=5, page_end=5),
                    _locator(file_sha256=FILE_A, page_start=8, page_end=9),
                ),
            )
        ],
        predicted_relations=[
            RelationTriple(
                'Alpha',
                'supports',
                'Beta',
                (_locator(file_sha256=FILE_A, page_start=5, page_end=5),),
            )
        ],
    )
    same_file_metrics = same_file.evidence_locator_sources
    assert same_file_metrics is not None
    assert same_file_metrics.evaluated_items == 1
    assert same_file_metrics.full_source_hits == 1
    assert same_file_metrics.exact_hits == 1
    assert same_file_metrics.multi_file_evaluated_items == 0
    assert same_file_metrics.multi_file_full_source_hits == 0
    assert same_file_metrics.multi_file_full_source_hit_rate is None
    assert same_file_metrics.multi_file_exact_hits == 0
    assert same_file_metrics.multi_file_exact_hit_rate is None


def test_relation_source_metrics_keep_duplicate_multi_source_facts_distinct() -> None:
    gold_set = _multi_file_relation_gold_set(duplicate_relations=True)
    evidence = (_locator(file_sha256=FILE_A), _locator(file_sha256=FILE_B))
    entities = (
        EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
        EntityPrediction('Beta', 'Event', entity_id='entity-b'),
    )
    prediction = RelationTriple(
        'Alpha',
        'supports',
        'Beta',
        evidence,
        subject_entity_id='entity-a',
        object_entity_id='entity-b',
    )
    one_prediction = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(entities=entities, relations=(prediction,))
        },
        ranked_retrieval_ids={},
    )
    two_predictions = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=entities,
                relations=(prediction, prediction),
            )
        },
        ranked_retrieval_ids={},
    )

    assert one_prediction.metrics.relations.gold == 2
    assert one_prediction.metrics.relations.true_positive == 1
    assert one_prediction.metrics.evidence_locators.evaluated_items == 2
    assert one_prediction.metrics.evidence_locators.hits == 1
    metrics = one_prediction.metrics.evidence_locator_sources
    assert metrics is not None
    assert metrics.evaluated_items == 2
    assert metrics.full_source_hits == 1
    assert metrics.exact_hits == 1
    assert metrics.multi_file_evaluated_items == 2
    assert metrics.multi_file_full_source_hits == 1
    assert metrics.multi_file_full_source_hit_rate == 0.5
    assert metrics.multi_file_exact_hits == 1
    assert metrics.multi_file_exact_hit_rate == 0.5

    two_metrics = two_predictions.metrics.evidence_locator_sources
    assert two_metrics is not None
    assert two_metrics.full_source_hits == 2
    assert two_metrics.exact_hits == 2
    assert two_metrics.multi_file_full_source_hit_rate == 1.0
    assert two_metrics.multi_file_exact_hit_rate == 1.0


def test_exact_locator_metrics_check_declared_gold_dimensions() -> None:
    page_only_gold = EvidenceLocator(
        file_sha256=FILE_A,
        locator=SourceLocator(kind='pdf_page', page_start=5, page_end=5),
    )
    extra_dimension_prediction = _locator(
        file_sha256=FILE_A,
        page_start=5,
        page_end=5,
        block_start=11,
        block_end=11,
        char_start=30,
        char_end=45,
        table_index=2,
        row_index=3,
        section_path=('Chapter 1',),
    )

    def report_for(gold: EvidenceLocator, predicted: EvidenceLocator):
        return evaluate_graph(
            gold_entities=[],
            predicted_entities=[],
            gold_relations=[RelationTriple('Alpha', 'supports', 'Beta', (gold,))],
            predicted_relations=[RelationTriple('Alpha', 'supports', 'Beta', (predicted,))],
        )

    relaxed = report_for(page_only_gold, extra_dimension_prediction)
    assert relaxed.evidence_locators.hits == 1
    relaxed_metrics = relaxed.evidence_locator_sources
    assert relaxed_metrics is not None
    assert relaxed_metrics.full_source_hits == 1
    assert relaxed_metrics.exact_hits == 1
    assert relaxed_metrics.multi_file_evaluated_items == 0
    assert relaxed_metrics.multi_file_full_source_hit_rate is None
    assert relaxed_metrics.multi_file_exact_hit_rate is None

    structured_gold = _locator(
        file_sha256=FILE_A,
        kind='table_row',
        table_index=2,
        row_index=4,
        section_path=('Chapter 1', 'Evidence'),
    )
    matching = _locator(
        file_sha256=FILE_A,
        kind='table_row',
        table_index=2,
        row_index=4,
        section_path=('Chapter 1', 'Evidence'),
    )
    wrong_section = _locator(
        file_sha256=FILE_A,
        kind='table_row',
        table_index=2,
        row_index=4,
        section_path=('Chapter 1', 'Appendix'),
    )
    wrong_row = _locator(
        file_sha256=FILE_A,
        kind='table_row',
        table_index=2,
        row_index=3,
        section_path=('Chapter 1', 'Evidence'),
    )

    def exact_hits_for(gold: EvidenceLocator, predicted: EvidenceLocator) -> int:
        report = report_for(gold, predicted)
        metrics = report.evidence_locator_sources
        assert metrics is not None
        return metrics.exact_hits

    assert exact_hits_for(structured_gold, matching) == 1
    assert exact_hits_for(structured_gold, wrong_section) == 0
    assert exact_hits_for(structured_gold, wrong_row) == 0

    modeled_gold = _locator(enrichment_model_ids=('vision-model',))
    modeled_match = _locator(enrichment_model_ids=('vision-model',))
    modeled_mismatch = _locator(enrichment_model_ids=('other-model',))
    unmodeled_prediction = _locator()
    assert exact_hits_for(modeled_gold, modeled_match) == 1
    assert exact_hits_for(modeled_gold, modeled_mismatch) == 0
    assert exact_hits_for(modeled_gold, unmodeled_prediction) == 0


def test_entity_source_metrics_require_complete_single_prediction_and_exact_all_files() -> None:
    gold_set = _multi_file_entity_gold_set()
    exact_evidence = (_locator(file_sha256=FILE_A), _locator(file_sha256=FILE_B))
    wide_evidence = (
        _locator(file_sha256=FILE_A),
        _locator(
            file_sha256=FILE_B,
            page_start=4,
            page_end=6,
            char_start=28,
            char_end=45,
        ),
    )

    def report_for(evidence: tuple[EvidenceLocator, ...]):
        return evaluate_graph_gold_set(
            gold_set,
            predictions_by_example={
                'example-a': GraphExamplePrediction(
                    entities=(
                        EntityPrediction(
                            'Alpha',
                            'Unit',
                            entity_id='entity-a',
                            evidence=evidence,
                        ),
                    ),
                )
            },
            ranked_retrieval_ids={},
        )

    partial_report = report_for((_locator(file_sha256=FILE_A),))
    wide_report = report_for(wide_evidence)
    exact_report = report_for(exact_evidence)
    for report in (partial_report, wide_report, exact_report):
        assert report.metrics.entity_evidence_locators.evaluated_items == 1
        assert report.metrics.entity_evidence_locators.hits == 1
        metrics = report.metrics.entity_evidence_locator_sources
        assert metrics is not None
        assert metrics.evaluated_items == 1
        assert metrics.multi_file_evaluated_items == 1

    partial = partial_report.metrics.entity_evidence_locator_sources
    assert partial is not None
    assert partial.full_source_hits == 0
    assert partial.full_source_hit_rate == 0.0
    assert partial.exact_hits == 0
    assert partial.exact_hit_rate == 0.0
    assert partial.multi_file_full_source_hit_rate == 0.0
    assert partial.multi_file_exact_hit_rate == 0.0

    wide = wide_report.metrics.entity_evidence_locator_sources
    assert wide is not None
    assert wide.full_source_hits == 1
    assert wide.full_source_hit_rate == 1.0
    assert wide.exact_hits == 0
    assert wide.exact_hit_rate == 0.0
    assert wide.multi_file_full_source_hit_rate == 1.0
    assert wide.multi_file_exact_hit_rate == 0.0

    exact = exact_report.metrics.entity_evidence_locator_sources
    assert exact is not None
    assert exact.full_source_hits == 1
    assert exact.exact_hits == 1
    assert exact.full_source_hit_rate == 1.0
    assert exact.exact_hit_rate == 1.0
    assert exact.multi_file_full_source_hit_rate == 1.0
    assert exact.multi_file_exact_hit_rate == 1.0


def test_entity_source_metrics_do_not_stitch_predictions_and_follow_identity() -> None:
    gold_set = _multi_file_entity_gold_set()
    stitched = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id='entity-a',
                        evidence=(_locator(file_sha256=FILE_A),),
                    ),
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id='entity-a',
                        evidence=(_locator(file_sha256=FILE_B),),
                    ),
                )
            )
        },
        ranked_retrieval_ids={},
    )
    wrong_identity = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id='wrong-entity',
                        evidence=(_locator(file_sha256=FILE_A), _locator(file_sha256=FILE_B)),
                    ),
                )
            )
        },
        ranked_retrieval_ids={},
    )

    assert stitched.metrics.entity_evidence_locators.hits == 1
    stitched_metrics = stitched.metrics.entity_evidence_locator_sources
    assert stitched_metrics is not None
    assert stitched_metrics.full_source_hits == 0
    assert stitched_metrics.exact_hits == 0
    assert stitched_metrics.multi_file_evaluated_items == 1
    assert stitched_metrics.multi_file_full_source_hit_rate == 0.0
    assert stitched_metrics.multi_file_exact_hit_rate == 0.0

    assert wrong_identity.metrics.entity_evidence_locators.hits == 0
    wrong_metrics = wrong_identity.metrics.entity_evidence_locator_sources
    assert wrong_metrics is not None
    assert wrong_metrics.evaluated_items == 1
    assert wrong_metrics.full_source_hits == 0
    assert wrong_metrics.exact_hits == 0
    assert wrong_metrics.multi_file_evaluated_items == 1
    assert wrong_metrics.multi_file_full_source_hit_rate == 0.0
    assert wrong_metrics.multi_file_exact_hit_rate == 0.0


def test_source_metrics_use_relation_identity_conventions() -> None:
    gold_set = _gold_set_with_duplicate_names()
    entities = (
        EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
        EntityPrediction('Beta', 'Event', entity_id='entity-b'),
        EntityPrediction('Alpha', 'Unit', entity_id='entity-a2'),
        EntityPrediction('Beta', 'Event', entity_id='entity-b2'),
    )
    wrong_identity = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=entities,
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='wrong-entity',
                        object_entity_id='entity-b',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )
    right_identity = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=entities,
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        (_locator(),),
                        subject_entity_id='entity-a',
                        object_entity_id='entity-b',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={},
    )

    wrong_metrics = wrong_identity.metrics.evidence_locator_sources
    assert wrong_metrics is not None
    assert wrong_metrics.evaluated_items == 3
    assert wrong_metrics.full_source_hits == 0
    assert wrong_metrics.exact_hits == 0
    assert wrong_metrics.full_source_hit_rate == 0.0
    right_metrics = right_identity.metrics.evidence_locator_sources
    assert right_metrics is not None
    assert right_metrics.evaluated_items == 3
    assert right_metrics.full_source_hits == 1
    assert right_metrics.exact_hits == 1
    assert right_metrics.multi_file_evaluated_items == 0
    assert right_metrics.multi_file_full_source_hit_rate is None
    assert right_metrics.multi_file_exact_hit_rate is None


def test_legacy_evaluate_graph_populates_entity_source_metrics() -> None:
    evidence = (_locator(file_sha256=FILE_A), _locator(file_sha256=FILE_B))
    full = evaluate_graph(
        gold_entities=['Alpha'],
        predicted_entities=['Alpha'],
        gold_relations=[],
        predicted_relations=[],
        gold_entity_evidence={'Alpha': evidence},
        predicted_entity_evidence={'Alpha': evidence},
    )
    partial = evaluate_graph(
        gold_entities=['Alpha'],
        predicted_entities=['Alpha'],
        gold_relations=[],
        predicted_relations=[],
        gold_entity_evidence={'Alpha': evidence},
        predicted_entity_evidence={'Alpha': (_locator(file_sha256=FILE_A),)},
    )

    assert full.entity_evidence_locators.hits == 1
    full_metrics = full.entity_evidence_locator_sources
    assert full_metrics is not None
    assert full_metrics.evaluated_items == 1
    assert full_metrics.full_source_hits == 1
    assert full_metrics.exact_hits == 1
    assert full_metrics.multi_file_evaluated_items == 1
    assert full_metrics.multi_file_full_source_hit_rate == 1.0
    assert full_metrics.multi_file_exact_hit_rate == 1.0
    partial_metrics = partial.entity_evidence_locator_sources
    assert partial_metrics is not None
    assert partial_metrics.full_source_hits == 0
    assert partial_metrics.exact_hits == 0
    assert partial_metrics.multi_file_full_source_hit_rate == 0.0
    assert partial_metrics.multi_file_exact_hit_rate == 0.0


def test_multi_file_source_metrics_aggregate_per_example_and_serialize_null_denominators() -> None:
    base = _multi_file_entity_gold_set()
    first = base.examples[0]
    second = first.model_copy(
        update={
            'example_id': 'example-b',
            'entities': (
                first.entities[0].model_copy(update={'entity_id': 'entity-c', 'aliases': ()}),
            ),
        }
    )
    gold_set = base.model_copy(update={'examples': (first, second)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id='entity-a',
                        evidence=(_locator(file_sha256=FILE_A), _locator(file_sha256=FILE_B)),
                    ),
                )
            ),
            'example-b': GraphExamplePrediction(
                entities=(
                    EntityPrediction(
                        'Alpha',
                        'Unit',
                        entity_id='entity-c',
                        evidence=(_locator(file_sha256=FILE_A),),
                    ),
                )
            ),
        },
        ranked_retrieval_ids={},
    )

    metrics = report.metrics.entity_evidence_locator_sources
    assert metrics is not None
    assert metrics.evaluated_items == 2
    assert metrics.full_source_hits == 1
    assert metrics.full_source_hit_rate == 0.5
    assert metrics.exact_hits == 1
    assert metrics.exact_hit_rate == 0.5
    assert metrics.multi_file_evaluated_items == 2
    assert metrics.multi_file_full_source_hits == 1
    assert metrics.multi_file_full_source_hit_rate == 0.5
    assert metrics.multi_file_exact_hits == 1
    assert metrics.multi_file_exact_hit_rate == 0.5
    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    serialized_metrics = serialized['metrics']
    assert isinstance(serialized_metrics, dict)
    assert 'evidence_locators' in serialized_metrics
    assert 'entity_evidence_locators' in serialized_metrics
    assert serialized_metrics['entity_evidence_locator_sources'] == {
        'full_source_hits': 1,
        'evaluated_items': 2,
        'full_source_hit_rate': 0.5,
        'exact_hits': 1,
        'exact_hit_rate': 0.5,
        'multi_file_evaluated_items': 2,
        'multi_file_full_source_hits': 1,
        'multi_file_full_source_hit_rate': 0.5,
        'multi_file_exact_hits': 1,
        'multi_file_exact_hit_rate': 0.5,
    }
    assert serialized_metrics['evidence_locator_sources'] == {
        'full_source_hits': 0,
        'evaluated_items': 0,
        'full_source_hit_rate': None,
        'exact_hits': 0,
        'exact_hit_rate': None,
        'multi_file_evaluated_items': 0,
        'multi_file_full_source_hits': 0,
        'multi_file_full_source_hit_rate': None,
        'multi_file_exact_hits': 0,
        'multi_file_exact_hit_rate': None,
    }


def _annotation_protocol(version: str = 'protocol-1') -> GoldAnnotationProtocol:
    return GoldAnnotationProtocol(
        version=version,
        entity_type_rules='Annotate canonical entity names and configured domain types.',
        relation_triple_rules='Annotate directed subject-predicate-object triples.',
        evidence_span_rules='Cite exact source page and character or block range.',
        normalization_rules='Use explicit canonical entities and unambiguous aliases.',
        entailment_rules='Label evidence as entailed, not entailed, or ambiguous.',
        adjudication_rules='Resolve disagreements before marking the revision reviewed.',
    )


def _stratified_gold_set() -> GraphGoldSet:
    base = _reviewed_gold_set()
    first = base.examples[0]
    second = GraphGoldExample(
        example_id='example-b',
        split='holdout',
        modality='ocr',
        scope='cross_document',
        annotation_completeness='exhaustive',
        document_ids=('doc-b',),
        entities=(
            GoldEntityAnnotation(
                entity_id='entity-c',
                name='Gamma',
                entity_type='Location',
                evidence=(_locator(file_sha256=FILE_B, page_start=8, page_end=8),),
            ),
            GoldEntityAnnotation(
                entity_id='entity-d',
                name='Delta',
                entity_type='Event',
                evidence=(_locator(file_sha256=FILE_B, page_start=8, page_end=8),),
            ),
        ),
        relations=(
            GoldRelationAnnotation(
                relation_id='relation-b',
                subject_entity_id='entity-c',
                predicate='supports',
                object_entity_id='entity-d',
                evidence=(_locator(file_sha256=FILE_B, page_start=8, page_end=8),),
            ),
        ),
        retrieval_queries=(
            GoldRetrievalQuery(
                query_id='query-b',
                query='Which event does Gamma support?',
                relevant_relation_ids=('relation-b',),
                relevance_complete=True,
            ),
        ),
    )
    documents = (
        *base.source_documents,
        GoldSourceDocument(
            document_id='doc-b',
            title='Synthetic OCR source',
            file_sha256=FILE_B,
            source_format='pdf',
        ),
    )
    return base.model_copy(
        update={
            'title': 'Synthetic stratified graph-evaluation fixture',
            'source_documents': documents,
            'examples': (first, second),
            'stratification': GoldStratification(
                split_roles=(
                    GoldSplitRole(split='test', role='tuning'),
                    GoldSplitRole(split='holdout', role='held_out'),
                ),
                required_modalities=('pdf_text', 'ocr'),
                required_scopes=('single_chunk', 'cross_document', 'cross_book'),
            ),
            'annotation_protocol': _annotation_protocol(),
            'review_calibration_records': (
                GoldReviewCalibrationRecord(
                    calibration_id='calibration-1',
                    reviewer='calibrator-1',
                    protocol_version='protocol-1',
                    reviewed_at=datetime(2026, 1, 2, 12, 0, tzinfo=UTC),
                    example_ids=('example-a',),
                    reviewed_annotation_count=3,
                    corrected_annotation_count=1,
                    notes='Synthetic calibration metadata record for contract tests.',
                ),
            ),
        }
    )


def test_stratified_gold_set_metadata_protocol_and_calibration_round_trip(
    tmp_path: Path,
) -> None:
    gold_set = _stratified_gold_set()
    path = tmp_path / 'stratified-gold-set-v1.json'
    digest = save_graph_gold_set(path, gold_set)
    loaded = load_graph_gold_set(path, require_reviewed=True)
    assert loaded == gold_set
    assert digest == graph_gold_set_sha256(loaded)

    report = evaluate_graph_gold_set(
        loaded,
        predictions_by_example={
            'example-b': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Gamma', 'Location', entity_id='entity-c'),
                    EntityPrediction('Delta', 'Event', entity_id='entity-d'),
                ),
                relations=(
                    RelationTriple(
                        'Gamma',
                        'supports',
                        'Delta',
                        evidence=(_locator(file_sha256=FILE_B, page_start=8, page_end=8),),
                        evidence_entailment='entailed',
                    ),
                ),
            )
        },
        ranked_retrieval_ids={'query-b': ['relation-b']},
        split_role='held_out',
    )

    assert report.example_count == 1
    assert report.split_role == 'held_out'
    assert report.annotation_protocol_version == 'protocol-1'
    assert report.annotation_protocol_declared is True
    stratification = report.stratification
    assert stratification is not None
    assert stratification.declared is True
    assert stratification.split_roles == (('test', 'tuning'), ('holdout', 'held_out'))
    assert stratification.required_modalities == ('pdf_text', 'ocr')
    assert stratification.missing_required_modalities == ()
    assert stratification.required_scopes == ('single_chunk', 'cross_document', 'cross_book')
    assert stratification.missing_required_scopes == ('cross_book',)
    assert stratification.required_strata_complete is False
    assert stratification.tuning_example_count == 1
    assert stratification.held_out_example_count == 1
    assert stratification.unassigned_example_count == 0
    assert [
        (stratum.split, stratum.split_role, stratum.modality, stratum.scope)
        for stratum in stratification.strata
    ] == [
        ('holdout', 'held_out', 'ocr', 'cross_document'),
        ('test', 'tuning', 'pdf_text', 'single_chunk'),
    ]
    calibration = report.review_calibration
    assert calibration is not None
    assert calibration.record_count == 1
    assert calibration.reviewed_example_count == 1
    assert calibration.uncalibrated_example_count == 1
    assert calibration.selected_reviewed_example_count == 0
    assert calibration.selected_uncalibrated_example_count == 1
    assert calibration.reviewed_annotation_count == 3
    assert calibration.corrected_annotation_count == 1
    assert calibration.records[0].calibration_id == 'calibration-1'
    assert calibration.records[0].example_ids == ('example-a',)

    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    assert serialized['selection'] == {
        'split': None,
        'split_role': 'held_out',
        'modality': None,
        'scope': None,
    }
    assert serialized['annotation_protocol'] == {
        'version': 'protocol-1',
        'declared': True,
        'status': 'structured',
    }
    assert serialized['stratification']['missing_required_scopes'] == ['cross_book']
    assert serialized['stratification']['strata'][0]['split'] == 'holdout'
    assert serialized['review_calibration']['record_count'] == 1
    assert serialized['review_calibration']['records'][0]['example_ids'] == ['example-a']
    assert serialized['metrics']['entity_normalization']['accuracy'] == 1.0
    assert serialized['metrics']['evidence_entailment']['entailed_rate'] == 1.0


def test_stratification_protocol_and_calibration_validation() -> None:
    values = _stratified_gold_set().model_dump(mode='json')
    values['stratification']['required_modalities'] = ['ocr', 'ocr']
    with pytest.raises(ValueError, match='required modalities must be unique'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['stratification']['required_scopes'] = ['bad scope']
    with pytest.raises(ValueError):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['stratification']['split_roles'] = [{'split': 'test', 'role': 'tuning'}]
    with pytest.raises(ValueError, match='declare every example split'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['stratification']['split_roles'].append({'split': 'unused', 'role': 'held_out'})
    with pytest.raises(ValueError, match='reference splits with no examples'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['annotation_protocol']['version'] = 'protocol-2'
    with pytest.raises(ValueError, match='structured annotation protocol version'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['annotation_protocol']['entailment_rules'] = '   '
    with pytest.raises(ValueError, match='must not be blank'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['review_calibration_records'][0]['example_ids'] = ['example-missing']
    with pytest.raises(ValueError, match='unknown examples'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['review_calibration_records'][0]['protocol_version'] = 'protocol-2'
    with pytest.raises(ValueError, match='protocol_version must match'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['review_calibration_records'][0]['corrected_annotation_count'] = 4
    with pytest.raises(ValueError, match='cannot exceed'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['review_calibration_records'][0]['reviewed_at'] = '2026-01-01T00:00:00'
    with pytest.raises(ValueError, match='timezone'):
        GraphGoldSet.model_validate(values)

    values = _stratified_gold_set().model_dump(mode='json')
    values['review_calibration_records'][0]['reviewed_at'] = '2025-12-31T00:00:00+00:00'
    with pytest.raises(ValueError, match='cannot precede created_at'):
        GraphGoldSet.model_validate(values)

    with pytest.raises(ValueError, match='declared stratification split roles'):
        evaluate_graph_gold_set(
            _reviewed_gold_set(),
            predictions_by_example={'example-a': GraphExamplePrediction()},
            ranked_retrieval_ids={'query-a': []},
            split_role='held_out',
        )


def test_entity_normalization_metrics_count_canonical_ids_and_ambiguity() -> None:
    base = _reviewed_gold_set()
    original = base.examples[0]
    duplicate_alpha = GoldEntityAnnotation(
        entity_id='entity-a2',
        name='Alpha',
        entity_type='Event',
        evidence=(_locator(page_start=6, page_end=6),),
    )
    gamma = GoldEntityAnnotation(
        entity_id='entity-g',
        name='Gamma',
        entity_type='Location',
        evidence=(_locator(char_start=50, char_end=55),),
    )
    example = original.model_copy(
        update={
            'entities': (*original.entities, duplicate_alpha, gamma),
            'relations': (),
            'retrieval_queries': (),
        }
    )
    gold_set = base.model_copy(update={'examples': (example,)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=(
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-a'),
                    EntityPrediction('Alpha', 'Unit', entity_id='entity-wrong'),
                    EntityPrediction('Alpha', 'Unit'),
                    EntityPrediction('Beta', 'Event'),
                    EntityPrediction('Gamma', 'Location', entity_id='entity-g'),
                    EntityPrediction('Unknown', 'Unit', entity_id='entity-x'),
                )
            )
        },
        ranked_retrieval_ids={},
    )

    normalization = report.metrics.entity_normalization
    assert normalization is not None
    assert normalization.correct == 2
    assert normalization.incorrect == 1
    assert normalization.unprovided == 1
    assert normalization.ambiguous == 1
    assert normalization.unmatched == 1
    assert normalization.evaluated_items == 3
    assert normalization.accuracy == pytest.approx(2 / 3)
    assert normalization.normalization_accuracy == normalization.accuracy

    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    assert serialized['metrics']['entity_normalization']['accuracy'] == pytest.approx(2 / 3)
    assert (
        serialized['entity_normalization_metric_status'] == 'caller_supplied_identity_labels_only'
    )

    no_ids_report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(entities=(EntityPrediction('Beta', 'Event'),))
        },
        ranked_retrieval_ids={},
    )
    no_ids = no_ids_report.metrics.entity_normalization
    assert no_ids is not None
    assert no_ids.evaluated_items == 0
    assert no_ids.accuracy is None
    assert no_ids.unprovided == 1
    serialized_no_ids = graph_evaluation_report_to_dict(no_ids_report)
    assert serialized_no_ids['entity_normalization_metric_status'] == (
        'not_evaluated_no_canonical_ids'
    )

    legacy_report = evaluate_graph(
        gold_entities=['Alpha'],
        predicted_entities=[EntityPrediction('Alpha', entity_id='entity-a')],
        gold_relations=[],
        predicted_relations=[],
    )
    assert legacy_report.entity_normalization is None


def test_evidence_entailment_metrics_use_only_caller_labels_for_matched_relations() -> None:
    base = _reviewed_gold_set()
    original = base.examples[0]
    example = original.model_copy(
        update={
            'relations': (
                *original.relations,
                GoldRelationAnnotation(
                    relation_id='relation-b',
                    subject_entity_id='entity-a',
                    predicate='opposes',
                    object_entity_id='entity-b',
                    evidence=(_locator(page_start=6, page_end=6),),
                ),
                GoldRelationAnnotation(
                    relation_id='relation-c',
                    subject_entity_id='entity-a',
                    predicate='causes',
                    object_entity_id='entity-b',
                    evidence=(_locator(page_start=7, page_end=7),),
                ),
            )
        }
    )
    gold_set = base.model_copy(update={'examples': (example,)})
    report = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                relations=(
                    RelationTriple(
                        'Alpha',
                        'supports',
                        'Beta',
                        evidence=(_locator(),),
                        evidence_entailment='entailed',
                    ),
                    RelationTriple(
                        'Alpha',
                        'opposes',
                        'Beta',
                        evidence=(_locator(page_start=6, page_end=6),),
                        evidence_entailment='ambiguous',
                    ),
                    RelationTriple(
                        'Alpha',
                        'causes',
                        'Beta',
                        evidence=(_locator(page_start=7, page_end=7),),
                    ),
                    RelationTriple(
                        'Alpha',
                        'unrelated',
                        'Beta',
                        evidence=(_locator(),),
                        evidence_entailment='not_entailed',
                    ),
                )
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    entailment = report.metrics.evidence_entailment
    assert entailment is not None
    assert entailment.entailed == 1
    assert entailment.not_entailed == 0
    assert entailment.ambiguous == 1
    assert entailment.unlabeled == 1
    assert entailment.unmatched_labeled == 1
    assert entailment.labeled_without_evidence == 0
    assert entailment.evaluated_items == 2
    assert entailment.entailed_rate == 0.5
    assert entailment.evidence_entailment_rate == 0.5

    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    assert serialized['metrics']['evidence_entailment']['entailed_rate'] == 0.5
    assert serialized['evidence_entailment_metric_status'] == (
        'caller_supplied_entailment_labels_only'
    )

    no_labels = evaluate_graph_gold_set(
        gold_set,
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                relations=(RelationTriple('Alpha', 'supports', 'Beta', evidence=(_locator(),)),)
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )
    no_labels_metrics = no_labels.metrics.evidence_entailment
    assert no_labels_metrics is not None
    assert no_labels_metrics.evaluated_items == 0
    assert no_labels_metrics.unlabeled == 1
    assert no_labels_metrics.entailed_rate is None
    serialized_no_labels = graph_evaluation_report_to_dict(no_labels)
    assert serialized_no_labels['evidence_entailment_metric_status'] == (
        'not_evaluated_no_caller_labels'
    )

    missing_evidence = evaluate_graph(
        gold_entities=[],
        predicted_entities=[],
        gold_relations=[RelationTriple('Alpha', 'supports', 'Beta')],
        predicted_relations=[
            RelationTriple(
                'Alpha',
                'supports',
                'Beta',
                evidence_entailment='entailed',
            )
        ],
    )
    assert missing_evidence.evidence_entailment is not None
    assert missing_evidence.evidence_entailment.entailed == 1
    assert missing_evidence.evidence_entailment.labeled_without_evidence == 1
    assert missing_evidence.evidence_entailment.entailed_rate == 1.0

    with pytest.raises(ValueError, match='evidence_entailment must be'):
        RelationTriple(
            'Alpha',
            'supports',
            'Beta',
            evidence_entailment='supported',  # type: ignore[arg-type]
        )


def test_default_gold_set_report_declares_missing_optional_metadata_without_claims() -> None:
    report = evaluate_graph_gold_set(
        _reviewed_gold_set(),
        predictions_by_example={
            'example-a': GraphExamplePrediction(
                entities=('A', 'Beta'),
                relations=(RelationTriple('Alpha', 'supports', 'Beta'),),
            )
        },
        ranked_retrieval_ids={'query-a': []},
    )

    serialized = json.loads(json.dumps(graph_evaluation_report_to_dict(report)))
    assert serialized['annotation_protocol'] == {
        'version': 'protocol-1',
        'declared': False,
        'status': 'version_only_not_a_review_verification',
    }
    assert serialized['stratification']['declared'] is False
    assert serialized['stratification']['required_strata_complete'] is None
    assert serialized['stratification']['unassigned_example_count'] == 1
    assert serialized['stratification']['strata'] == [
        {
            'split': 'test',
            'split_role': None,
            'modality': 'pdf_text',
            'scope': 'single_chunk',
            'example_count': 1,
            'entity_count': 2,
            'relation_count': 1,
            'query_count': 1,
        }
    ]
    assert serialized['review_calibration'] == {
        'record_count': 0,
        'reviewed_example_count': 0,
        'uncalibrated_example_count': 1,
        'selected_reviewed_example_count': 0,
        'selected_uncalibrated_example_count': 1,
        'reviewed_annotation_count': 0,
        'corrected_annotation_count': 0,
        'records': [],
    }
    assert serialized['evidence_entailment_metric_status'] == ('not_evaluated_no_caller_labels')
    assert serialized['entity_normalization_metric_status'] == ('not_evaluated_no_canonical_ids')
