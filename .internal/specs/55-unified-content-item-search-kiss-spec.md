## Unified content item search

This KISS spec implements approved GitHub issue #55. It extends FR6 content retrieval without changing collection-pipeline inputs or outputs.

### 1. Requirement analysis

- **R1 — One search entry point.** Add `query_engine.search_content_items`. It must accept an optional keyword query, technical-challenge ID list, constraint ID list, research-topic ID list, research-question ID list, minimum and maximum influence scores, minimum relevance score, and insertion-time window. The parameter names are `keyword_query`, `technical_challenge_ids`, `constraint_ids`, `research_topic_ids`, `research_question_ids`, `min_influence_score`, `max_influence_score`, `min_relevance_score`, `inserted_since`, and `inserted_until`. A null optional value applies no filter. An empty ID list applies no filter. Empty or whitespace-only keywords continue to apply no keyword filter.
- **R2 — Compose filters in SQL.** Build one parameterized SQLite statement. Different active filter kinds must combine with AND. Within one research-attribute ID list, matching any listed ID is sufficient. Each research-attribute filter must use its item-link table. When `min_relevance_score` is set, every active research-attribute filter must require a matching link at or above that score. Influence and insertion-time bounds are inclusive. Each bound must work alone or with its paired bound.
- **R3 — Stable results and defaults.** Return each matching content item once, ordered by content-item `id`, for every filter combination. Select only `content_items` columns; do not append link-table relevance scores. With no active filters, return all content items, including items with null influence scores or insertion times. A bounded influence, relevance, or insertion-time predicate excludes null values through its SQL comparison. A query with no matches returns an empty list.
- **R4 — Validate insertion-time bounds.** Reuse the spec-53 validation semantics for `inserted_since` and `inserted_until`. Require `YYYY-MM-DDTHH:MM:SSZ` and a real UTC date and time. Raise `ValueError` with the parameter name before any SQL runs. Unbounded search includes legacy rows. Bounded search excludes rows whose insertion time is null.
- **R5 — Retain migration wrappers.** Keep the six existing `search_by_*` functions as thin wrappers over `search_content_items`. Their existing arguments retain their filter meanings. In particular, the legacy `min_relevance` argument of `search_by_keywords` retains its existing influence-score behavior. Wrapper results use the common content-item shape and id ordering from R3. Existing Python callers, including seed expansion, must continue to run without client-side changes.
- **R6 — Compose CLI filters.** Refactor `retrieve_content.py` to call only `search_content_items`. Remove `query_type` and automatic query-type selection. The Hydra config must expose `keyword_query`, the four plural research-attribute ID lists, both influence bounds, `min_relevance_score`, `inserted_since`, and `inserted_until`. Empty ID lists and null optional values are the defaults. The default invocation must return all items in id order, including items with null influence scores. Add constraint search and preserve the existing table and empty-result presentation.
- **R7 — Update user documentation.** Explain all config filters, AND composition across filter kinds, OR composition within an ID list, inclusive bounds, deterministic id ordering, and at least one combined-filter CLI example. Remove instructions for `query_type` dispatch.

Expected behavior variants:

- **B1 — Default search.** No arguments return every content item once in id order with only content-item columns.
- **B2 — Keyword and attribute search.** A keyword query and one or more research-attribute lists return only items that satisfy the keyword predicate and every active attribute-kind predicate.
- **B3 — Several IDs of one kind.** An item linked to any ID in a supplied list satisfies that attribute-kind filter. An empty list applies no filter.
- **B4 — Relevance threshold.** A minimum relevance score restricts every active research-attribute filter. It has no effect when no research-attribute filter is active.
- **B5 — Score and time ranges.** Minimum-only, maximum-only, and closed ranges include their boundaries. Different range and attribute filters combine with AND.
- **B6 — Null values.** Null influence, relevance, and insertion-time values remain visible when their corresponding filters are absent and are excluded when a comparison is active.
- **B7 — Invalid insertion bound.** A malformed or impossible non-null insertion bound raises `ValueError` before SQL execution.
- **B8 — CLI composition.** The CLI applies all populated config values instead of selecting one query type or silently dropping another criterion.

### 2. Tests

- **T1 (R1, R3, B1):** Seed items in non-lexical insertion order, including null field values. Assert that an argument-free search returns all items in id order and that result keys equal the `content_items` columns.
- **T2 (R1, R2, B2–B4):** Seed keyword matches and research-attribute links. Test each attribute kind, several IDs of one kind, empty ID lists, all attribute kinds together, and keywords combined with attributes. Assert AND composition across kinds, OR composition within one list, de-duplication, and id ordering.
- **T3 (R2, R3, B4–B6):** Test minimum relevance across combined attribute kinds. Test minimum-only, maximum-only, and closed influence ranges, including exact boundaries and null scores.
- **T4 (R2–R4, B5–B7):** Compose an insertion-time window with keyword, attribute, relevance, and influence filters. Test inclusive time boundaries and legacy-row handling. Parameterize malformed insertion bounds and assert `ValueError` with no traced SQL statement.
- **T5 (R5):** Adapt existing query-engine tests to the wrappers. Verify their arguments still select the same items, including keyword score compatibility and seed-expansion retrieval. Verify that constraint results no longer contain an extra relevance-score field.
- **T6 (R6, B8):** Replace query-dispatch tests with script-level tests for default search, every individual filter, constraint search, multiple IDs, relevance thresholds, and a combined keyword/challenge/constraint/influence/insertion-window query. Preserve empty-result and presentation checks.
- **T7 (R6, R7):** Assert that the default config has no `query_type`, contains every composable filter, and uses unconstrained defaults. Update README regression tests. Run an actual Hydra CLI query with combined filters against a temporary populated database.
- **T8 (Regression):** Run the complete pytest suite. Run Black, isort, Pylint, and mypy on changed Python files. Check the final diff for unrelated changes and sensitive information.

Final verification:

- Before implementation, the new focused run stopped after four failures. Each failure showed that `search_content_items` did not exist. The pre-change database, retrieval-script, and README tests passed 83 tests as a baseline.
- After implementation, the focused database, composable-search, retrieval-script, and README run passed 113 tests. The complete suite passed 587 tests.
- Black and isort checks passed for all changed Python files. Mypy passed for both changed runtime modules. Pylint rated those modules 10.00/10, and errors-only Pylint passed for the changed test files.
- The actual Hydra CLI composed keyword, challenge, constraint, relevance, influence, and insertion-time filters. It returned only the one expected item.
- No validation subproject exists, so full validation is not applicable.

### 3. High-level solution design

The content-retrieval producer and transformer change. The database schema, stored data, collection pipelines, and result presentation remain unchanged.

```mermaid
flowchart LR
  DB[("Database")]
  Q1["Producer<br/>Read all optional filters<br/>without query_type"] --> Q2["Transformer<br/>Compose one SQL search"]
  Q2 --> Q3["Consumer<br/>Present matching items"]
  DB -. "matching stored items" .-> Q2
  Wrapper["Existing search_by_* callers"] --> Q2
  class Q1,Q2 changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

The query-engine component builds predicates in two stages:

```mermaid
flowchart TD
  Input["Optional filter values"] --> Validate["Validate both insertion-time bounds"]
  Validate --> Keyword{"Non-empty keyword query?"}
  Keyword -->|yes| FTS["Add FTS5 predicate"]
  Keyword -->|no| Attributes
  FTS --> Attributes["Add one EXISTS predicate per active attribute kind"]
  Attributes --> Within["Use IN for IDs within each attribute kind"]
  Within --> Relevance["Add the relevance threshold to each active attribute predicate"]
  Relevance --> Ranges["Add influence and insertion-time comparisons"]
  Ranges --> SQL["Run one parameterized statement"]
  SQL --> Output["Return ci.* rows ordered by ci.id"]
```

`EXISTS` predicates avoid duplicate content rows when an item has several matching links. OR logic stays inside each attribute-kind predicate, while AND joins all active predicates. A single id ordering rule avoids ambiguity between FTS rank and several attribute relevance scores. Selecting only `ci.*` gives every caller the same result shape.

The script passes config values directly to the unified entry point. It performs no query-type resolution and no client-side joins. The compatibility wrappers only translate their legacy arguments to unified-search arguments. No new terminology, validation service, schema migration, or cross-repository dependency is needed.
