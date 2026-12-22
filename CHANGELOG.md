# Changelog

All notable changes to `graphiti-core` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-22

The business branch previously carried extraction and edge de-duplication
changes under version 1.0.1. Version 1.1.0 records those default-behavior
changes. New parameters on the public graph APIs have defaults.

### Changed

- **Multi-episode attribution is explicit.**
  - *Previous fallback:* an omitted `episode_indices` field fell back to the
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
  - *Previous prompt:* `<CUSTOM INSTRUCTIONS>` stated that a custom instruction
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
  - *Impact:* the prompt targets higher precision. Recall may drop for facts
    that require interpreting an implied detail.

- **`EdgeDuplicate` requires both decisions again.**
  - *Previous business-branch behavior:* `duplicate_facts` and
    `contradicted_facts` defaulted to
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

- **Whole release:** consumers of the upstream package can pin
  [`graphiti-core==1.0.1`](https://pypi.org/project/graphiti-core/1.0.1/).
  Deployments that need the previous business build can rebuild their
  last known working business revision and use that build for both the API
  and worker.
- **Combined extraction prompt:** supply the earlier
  `extract_nodes_and_edges.extract_message` function through
  `create_prompt_library` or `LLMPromptOverrides`. The response and
  episode-index validation still run after the prompt.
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
