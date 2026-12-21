"""Deterministic ordering contract for reciprocal rank fusion."""

import pytest

from graphiti_core.search.search_utils import rrf


def test_rrf_breaks_equal_scores_by_uuid_independent_of_result_order():
    first_uuids, first_scores = rrf([['b'], ['a']])
    second_uuids, second_scores = rrf([['a'], ['b']])

    assert first_uuids == ['a', 'b']
    assert second_uuids == ['a', 'b']
    assert first_scores == [1.0, 1.0]
    assert second_scores == [1.0, 1.0]


def test_rrf_keeps_higher_score_before_uuid_order():
    uuids, scores = rrf([['a', 'z'], ['z']])

    assert uuids == ['z', 'a']
    assert scores == [1.5, 1.0]


def test_rrf_filters_after_ordering_and_preserves_score_pairs():
    all_uuids, all_scores = rrf([['b', 'a', 'c'], ['a', 'b']], min_score=0)
    filtered_uuids, filtered_scores = rrf([['b', 'a', 'c'], ['a', 'b']], min_score=1.0)
    empty_uuids, empty_scores = rrf([['b', 'a', 'c'], ['a', 'b']], min_score=1.6)

    assert all_uuids == ['a', 'b', 'c']
    assert all_scores[:2] == [1.5, 1.5]
    assert all_scores[2] == pytest.approx(1 / 3)
    assert filtered_uuids == ['a', 'b']
    assert filtered_scores == [1.5, 1.5]
    assert empty_uuids == []
    assert empty_scores == []


def test_rrf_scores_are_insensitive_to_result_list_order():
    """Equal rank multisets must stay tied even when float additions reorder."""
    results = [
        ['a', 'b'],
        ['b', 'a'],
        ['c', 'd', 'a', 'b'],
        ['e', 'f', 'b', 'a'],
    ]
    reversed_results = list(reversed(results))

    uuids, scores = rrf(results)
    reversed_uuids, reversed_scores = rrf(reversed_results)

    assert uuids == ['a', 'b', 'c', 'e', 'd', 'f']
    assert uuids == reversed_uuids
    assert scores == reversed_scores
    assert scores[0] == scores[1]
