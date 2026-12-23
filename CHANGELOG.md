# Changelog

All notable changes to `graphiti-core` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-22

The business branch previously carried extraction and edge de-duplication
changes under version 1.0.1. Version 1.1.0 is this repository's own version
line (`pyproject.toml`) and records those default-behavior changes. The 1.0.1
references in this file, including the rollback pin, point at the upstream
`graphiti-core` release on PyPI, not at an earlier release in this 1.1.0 line.
New parameters on the public graph APIs have defaults.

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

- **Search result ordering is deterministic at score ties.**
  - *Previous behavior:* Neo4j fulltext and vector queries ordered by
    `score DESC` only, so tied rows kept an arbitrary database order and the
    final `LIMIT` could return an arbitrary subset. Reciprocal rank fusion
    also sorted by fused score only.
  - *After:* Neo4j fulltext and vector searches order by
    `score DESC, <uuid> ASC`, and edge fulltext search reads endpoints from
    the yielded relationship and applies filters, ordering and `LIMIT` before
    returning rows (`graphiti_core/driver/operations/search_ops.py`). `rrf`
    breaks equal fused scores by ascending UUID and sums contributions with
    `math.fsum`, so equal rank multisets stay tied regardless of input order
    (`graphiti_core/search/search_utils.py`).
  - *Impact:* stable order and stable selection at the `LIMIT` boundary on
    Neo4j; RRF order can change where scores are equal. Other providers keep
    `ORDER BY score DESC` in Cypher.

- **FalkorDB edge fulltext search reads endpoints from the index hit.**
  - *Previous query shape:* after `YIELD relationship AS rel, score`, the
    query re-matched `(n:Entity)-[e:RELATES_TO {uuid: rel.uuid}]->(m:Entity)`
    for every hit, which FalkorDB plans as a full `:Entity` label scan per hit
    (O(hits x entities)).
  - *After:* the query keeps the yielded relationship and derives
    `startNode(rel)`/`endNode(rel)`, applying `n:Entity AND m:Entity` as a
    predicate (`graphiti_core/driver/operations/search_ops.py`).
  - *Impact:* performance only; per the code comment, the label predicate
    keeps the result set identical to the previous pattern.

- **The Neo4j fulltext candidate limit is opt-in and off by default.**
  - *Default:* with `GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT` unset or empty,
    Neo4j fulltext procedure calls stay unbounded, so Cypher group/search
    filters, `score DESC, uuid ASC` ordering and the final `LIMIT` see every
    hit (`graphiti_core/graph_queries.py`).
  - *Opt-in:* an integer from 1 to 2,147,483,646 adds
    `{limit: $fulltext_candidate_limit}` to the node, edge, episode and
    community fulltext calls. The index applies the cap before Graphiti's
    filters, so a small cap can hide valid lower-ranked results, cut through
    score ties, and return fewer rows than the requested limit. Invalid or
    out-of-range values log one warning per process and fall back to the
    default (`graphiti_core/search/search_utils_helpers.py`,
    `graphiti_core/driver/operations/search_ops.py`).
  - *Scope:* Neo4j only; FalkorDB, Relate and Neptune query shapes are
    unchanged. Semantics, benchmark and sizing guidance:
    `docs/neo4j-fulltext-candidate-limit.md`.

### Rollback

- **Whole release:** for the upstream package, the rollback reference is
  [`graphiti-core==1.0.1`](https://pypi.org/project/graphiti-core/1.0.1/) on
  PyPI; that is an upstream version, not this repository's 1.1.0.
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
`tests/prompts/test_dedupe_edges.py`,
`tests/driver/test_neo4j_search_tiebreak_queries.py`,
`tests/utils/search/test_rrf_deterministic_order.py`,
`tests/driver/test_neo4j_fulltext_candidate_limit.py`.

Neo4j-backed integration tests:
`tests/driver/test_neo4j_search_tiebreak_int.py`,
`tests/driver/test_neo4j_fulltext_candidate_limit_int.py`.
