# Changelog

All notable changes to `graphiti-core` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-22

Minor release. Public Python signatures are unchanged (every new parameter has
a default), but several **default behaviors** of extraction and edge
de-duplication changed. Those changes were previously shipped under the patch
version 1.0.1, which understated their impact, so the version now moves to
1.1.0.

### Changed

- **Multi-episode attribution is explicit.**
  - *Before (1.0.1):* an omitted `episode_indices` field fell back to the
    model default `[0]`, so the fact or entity was attached to the first
    episode. Empty or out-of-range lists were clamped to the valid range, and
    an empty result was attributed to all episodes.
  - *After:* an omitted field still means `[0]` for a single-episode
    extraction, but for multiple episodes the edge or entity is dropped.
    Explicit empty lists, non-integer entries, out-of-range indices, and lists
    mixing valid and invalid indices are also dropped
    (`graphiti_core/utils/maintenance/extraction_attribution.py`,
    `graphiti_core/utils/maintenance/node_operations.py`,
    `graphiti_core/utils/maintenance/edge_operations.py`).
  - *Impact:* fewer cross-episode misattributions; extractions that relied on
    the implicit fallback lose facts instead of attaching them to the wrong
    episode.
  - *Scope:* `add_episode`, bulk ingestion, and every custom extraction prompt
    whose response omits `episode_indices`.

- **Custom extraction instructions can no longer override grounding rules.**
  - *Before (1.0.1):* `<CUSTOM INSTRUCTIONS>` stated that a custom instruction
    wins when it conflicts with a rule above.
  - *After:* custom instructions still refine extraction preferences, but they
    cannot override source grounding, evidence scope, entity endpoints,
    certainty, episode attribution, or the JSON output contract
    (`graphiti_core/prompts/extract_nodes_and_edges.py`).
  - *Impact:* graph owners who used custom instructions to force broader
    claims (for example inferred intent) now get the evidence-bounded result.
  - *Scope:* the combined node and edge extraction prompt, which is the
    default path (`use_combined_extraction=True`).

- **The combined extraction prompt is evidence-bounded for certainty and
  intent.**
  - The prompt now requires each fact to be stated or directly entailed by
    every cited episode, forbids inferring intent, purpose, cause, strategy,
    target, or outcome that the source does not state, requires preserving the
    source's certainty and attribution, and asks for the narrowest relation the
    evidence supports.
  - *Impact:* higher precision for extracted facts; recall can drop when the
    source only implies a detail. Expected, not a regression.

- **`EdgeDuplicate` requires both decisions again.**
  - *Before (1.0.1):* `duplicate_facts` and `contradicted_facts` defaulted to
    empty lists, so a response that omitted either field was silently treated
    as "no duplicates / no contradictions".
  - *After:* both fields are required (`graphiti_core/prompts/dedupe_edges.py`).
    A malformed response fails validation instead of silently skipping
    de-duplication, and the schema sent to the model marks the fields as
    required, which makes omission less likely under structured output.
  - *Decision rationale:* both fields are decisions, not optional data ("none"
    is an explicit empty list). The strict entity-context path validates the
    raw response itself and is unaffected. In-tree call paths always provide
    both keys (`graphiti_core/llm_client/decision_prompts.py`), and restoring
    the fields matches the upstream 1.0.1 contract, so no caller in the
    repository depends on a partial response.
  - *Scope:* the default edge de-duplication path; custom
    `DedupeEdgesPrompts.resolve_edge` implementations must return both keys.

### Rollback

- **Whole release:** pin `graphiti-core==1.0.1` in the consuming project.
- **Prompt behavior:** override `extract_nodes_and_edges.extract_message` (or
  `dedupe_edges.resolve_edge`) with the 1.0.1 prompt text through
  `create_prompt_library` / `LLMPromptOverrides`; prompt overrides are covered
  by `tests/utils/maintenance/test_configurable_prompts.py`.
- **Attribution:** always emit explicit `episode_indices` in extraction
  responses; a single-episode response that omits the field still defaults to
  `[0]`.
- **Edge de-duplication:** return explicit `duplicate_facts` and
  `contradicted_facts` lists (including empty lists) from any custom prompt
  implementation.

### Verification

Targeted regression tests:
`tests/utils/maintenance/test_node_episode_attribution.py`,
`tests/utils/maintenance/test_combined_extraction.py`,
`tests/utils/maintenance/test_edge_operations.py`,
`tests/prompts/test_combined_extraction_grounding.py`,
`tests/prompts/test_dedupe_edges.py`.
