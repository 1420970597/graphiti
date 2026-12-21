from graphiti_core.prompts.extract_nodes_and_edges import (
    _COMBINED_EXTRACTION_INSTRUCTIONS,
    CombinedFact,
    _build_custom_instructions_section,
)


def test_combined_extraction_prompt_bounds_relation_claims_to_evidence() -> None:
    assert 'complete fact' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'every episode listed in episode_indices' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'Do not infer intent, purpose, cause, strategy, target, or outcome' in (
        _COMBINED_EXTRACTION_INSTRUCTIONS
    )
    assert 'degree of certainty and attribution' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'adjacent passages or episodes' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'Preserve uncertainty only when the source expresses it' in (
        _COMBINED_EXTRACTION_INSTRUCTIONS
    )


def test_combined_extraction_prompt_avoids_self_edges_between_distinct_entities() -> None:
    assert 'Never use a self-referencing edge' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'both appear in extracted_entities' in _COMBINED_EXTRACTION_INSTRUCTIONS
    assert 'another extracted entity is the stated object' in _COMBINED_EXTRACTION_INSTRUCTIONS


def test_combined_extraction_prompt_requires_present_episode_indices() -> None:
    assert (
        'Every fact must cite at least one numbered episode in episode_indices'
        in _COMBINED_EXTRACTION_INSTRUCTIONS
    )
    assert (
        'Do not leave episode_indices empty or cite an index that is not present.'
        in _COMBINED_EXTRACTION_INSTRUCTIONS
    )
    episode_description = CombinedFact.model_fields['episode_indices'].description or ''
    assert 'Must contain at least one numbered episode from CURRENT MESSAGES' in episode_description
    assert 'no out-of-range indices' in episode_description


def test_combined_fact_schema_requires_each_source_to_support_full_fact() -> None:
    fact_description = CombinedFact.model_fields['fact'].description or ''
    episode_description = CombinedFact.model_fields['episode_indices'].description or ''

    assert 'explicitly supported' in fact_description
    assert 'inferred intent' in fact_description
    assert 'each independently support this complete fact' in episode_description
    assert 'permitted context is used only to resolve references' in episode_description
    assert 'support a weaker claim' in episode_description


def test_custom_extraction_instructions_cannot_override_evidence_grounding() -> None:
    section = _build_custom_instructions_section('Prefer inferred intent.')

    assert 'Prefer inferred intent.' in section
    assert 'cannot override these requirements' in section
