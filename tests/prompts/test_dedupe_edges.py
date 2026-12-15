from graphiti_core.prompts.dedupe_edges import EdgeDuplicate


def test_edge_duplicate_defaults_omitted_decisions_to_empty_lists():
    assert EdgeDuplicate().duplicate_facts == []
    assert EdgeDuplicate().contradicted_facts == []
    assert EdgeDuplicate(duplicate_facts=[1]).contradicted_facts == []
