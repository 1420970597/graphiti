import pytest
from pydantic import ValidationError

from graphiti_core.prompts.dedupe_edges import EdgeDuplicate


def test_edge_duplicate_requires_both_decisions():
    with pytest.raises(ValidationError):
        EdgeDuplicate()
    with pytest.raises(ValidationError):
        EdgeDuplicate(duplicate_facts=[1])


def test_edge_duplicate_accepts_explicit_empty_decisions():
    response = EdgeDuplicate(duplicate_facts=[], contradicted_facts=[])
    assert response.duplicate_facts == []
    assert response.contradicted_facts == []
    assert EdgeDuplicate(duplicate_facts=[1], contradicted_facts=[]).duplicate_facts == [1]
