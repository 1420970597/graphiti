# Neo4j fulltext candidate limit

This document records the analysis behind
[issue #179](https://github.com/1420970597/graphiti/issues/179): Neo4j fulltext
search materializes every index hit before Graphiti applies search filters,
deterministic ordering and the final `LIMIT`. It also defines the opt-in
candidate cap and the reproducible synthetic benchmark used to measure the
tradeoff.

## Current query path

Graphiti's fulltext indexes (`graphiti_core/graph_queries.py`) cover:

| Index | Fields |
| --- | --- |
| `node_name_and_summary` | `n.name`, `n.summary`, `n.group_id` |
| `edge_name_and_fact` | `e.name`, `e.fact`, `e.group_id` |
| `episode_content` | `e.content`, `e.source`, `e.source_description`, `e.group_id` |
| `community_name` | `c.name`, `c.group_id` |

`graphiti_core/search/search_utils_helpers.py:fulltext_query` already pushes the
group scope into the Lucene query (`(group_id:"g1" OR group_id:"g2") AND (...)`).
The fulltext analyzer may normalize group values, so the exact Cypher
`group_id IN $group_ids` predicate on yielded records enforces group scope.

After `YIELD node|relationship, score`, `SearchOperations` applies the remaining
`SearchFilters` (labels, edge types, dates, endpoints) and then:

```cypher
WITH e, score
ORDER BY score DESC, e.uuid ASC
LIMIT $limit
```

By default the procedure call has no index-level limit, so every hit is
materialized before that filter/sort/limit. That is exact but its cost grows
with the number of hits for a hot term.

## What Neo4j 5.26 offers

The repository pins `neo4j>=5.26.0` and runs `neo4j:5.26-community`
(5.26.35 at the time of writing). For that version:

- `db.index.fulltext.queryNodes(indexName, queryString, options)` and
  `db.index.fulltext.queryRelationships(...)` accept only `skip`, `limit` and
  `analyzer` in `options`. There is no predicate or filter option.
- Results are ordered by Lucene score, with equal scores in internal document
  order (not in any Graphiti-visible property order), which is why Graphiti adds
  the UUID tie-break.
- The `limit` option bounds what the Lucene search collects and returns. It is
  applied before any Cypher `WHERE` on the yielded rows.
- Only fields present in the fulltext index can be filtered through the Lucene
  query string. `group_id` is indexed and already used. Node/edge labels,
  dates and endpoints are not indexed. Edge type is stored in the indexed
  `e.name`, but Graphiti does not translate its exact `in` filter to Lucene,
  and analyzer normalization would make that translation lossy.
- The `SEARCH` clause that can filter in the index is newer than 5.26 and is not
  available here.

So a single fixed index-level limit cannot both bound materialization and
guarantee the results that survive post-YIELD filtering: if the top hits are
rejected by a filter, a capped query returns fewer (possibly zero) valid
results, and a cap that cuts through a score tie may pick a different subset
than the UUID-ordered result. A fixed overfetch multiplier would only make that
loss less likely while still silently dropping valid low-ranked results, so it
is not the default.

## Configuration

`GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT` opts into an index-level cap:

- Unset or empty: no index-level limit. This is the default and preserves
  exact post-filter recall and ordering.
- Integer `N` from 1 through 2,147,483,646: every Neo4j fulltext procedure call for nodes, edges,
  episodes and communities uses `{limit: $fulltext_candidate_limit}` with
  `N`. Neo4j 5.26 uses bounded collection when `skip + limit` is below the
  signed 32-bit maximum. Graphiti sends no `skip`. Invalid or out-of-range
  values produce one warning per process and use the default.
- The cap applies only to Neo4j. FalkorDB, Relate and Neptune query shapes are
  unchanged.
- The cap only bounds index hits; the final `LIMIT $limit` and the
  `ORDER BY score DESC, uuid ASC` ordering are unchanged. If `N` is smaller
  than the requested limit, fewer results are returned.
- Exact Cypher group filtering still applies to every candidate. Analyzed
  group matches that the exact predicate rejects can consume the cap and
  reduce recall.

With a cap set, results are the best `N` index hits by Lucene score, filtered
and ordered afterwards. Expect missing valid results when filters reject many
top hits, and expect tie-dependent selection at the cutoff. Choose `N` from the
benchmark for your graph and filters, or leave it unset for exact semantics.

`search.py` requests `2 * limit` fulltext candidates per scope by default, so
a useful cap is at least twice the largest search limit you serve.

Set the variable in the environment of each application process that runs
Neo4j searches. `docker-compose.business.yml` forwards it from `.env.business`
to both `business-api` and `business-worker`, so no Compose override is needed
for the business deployment. Other deployments must set it in each process
environment.

## Synthetic benchmark

`scripts/benchmark_neo4j_fulltext_candidates.py` builds a deterministic
synthetic graph under unique group ids, runs the production
`SearchOperations.node_fulltext_search` and `edge_fulltext_search` paths with
and without the cap, and reports median/min/max latency, returned rows, index
hits in scope and result rows. It cleans up its groups afterwards.

```bash
# inside the development container, against a disposable Neo4j
python scripts/benchmark_neo4j_fulltext_candidates.py \
  --uri bolt://neo4j:7687 --user neo4j --password testpass \
  --entities 40000 --edges 20000 --groups 4 \
  --cap 100 1000 10000 --runs 5
```

Measured on Neo4j 5.26.35 (community), Neo4j Python driver 6.1.0, in an
isolated container on a development VM. `hot` term hits, one authorized group
of four, `Allowed`/`LEGAL_TYPE` filters, `limit=20`, median of 5 runs:

### Entity node fulltext (10 000 index hits in scope)

| Configuration | Median ms | Min ms | Max ms | Returned | Index hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| default (no cap) | 35.7 | 28.9 | 48.0 | 20 | 10000 |
| cap=100 | 7.3 | 5.9 | 15.7 | 0 | 10000 |
| cap=1000 | 8.1 | 7.1 | 13.7 | 0 | 10000 |
| cap=10000 | 24.7 | 21.2 | 30.9 | 20 | 10000 |

### RELATES_TO edge fulltext (5 000 index hits in scope)

| Configuration | Median ms | Min ms | Max ms | Returned | Index hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| default (no cap) | 30.9 | 23.7 | 43.3 | 20 | 5000 |
| cap=100 | 3.8 | 3.5 | 4.8 | 0 | 5000 |
| cap=1000 | 4.2 | 3.8 | 5.5 | 0 | 5000 |
| cap=10000 | 26.7 | 24.6 | 27.3 | 20 | 5000 |

The 90% of hits that are rejected by the filters dominate the top of the
score order, so a cap of 100 or 1000 returns zero legal results while the
unbounded query returns all 20. A cap at or above the hit count restores the
default result.

Limitations: these are single-machine timings on synthetic data with one hot
term and one authorized group; absolute values vary with hardware, Lucene
segment layout and cache state. A second run of the same command on the same
machine gave 98.6 ms for the default node query (vs 35.7 ms above), so treat
absolute numbers as order-of-magnitude while the cap-vs-default shape holds. The relative shape (cost grows with hits,
small caps lose filtered-out results) is the reproducible part. Neo4j does not
count procedure output as database hits, so the benchmark reports the
procedure's hit count from a separate count query instead of `PROFILE` dbHits.

## Verification

- Unit tests (`tests/driver/test_neo4j_fulltext_candidate_limit.py`) pin the
  default (no index limit), the opt-in parameter, invalid-value fallback,
  group scope in the Lucene query and unchanged non-Neo4j query shapes.
- Integration tests (`tests/driver/test_neo4j_fulltext_candidate_limit_int.py`)
  run against a real Neo4j: default recall and UUID ordering, the lossy opt-in
  behavior, and group isolation with a small cap. They pass together with the
  existing tie-break integration test against Neo4j 5.26.35.
