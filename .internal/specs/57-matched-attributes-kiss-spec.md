## Matched attributes in content item search

This KISS spec implements approved GitHub issue #57. It extends the FR6 content-retrieval API from spec 55 with relevance evidence while preserving its filtering and ordering semantics.

### 1. Requirement analysis

- **R1 — Conditional result field.** A research-attribute filter is active when its normalized ID list is non-empty. When at least one of `technical_challenge_ids`, `constraint_ids`, `research_topic_ids`, or `research_question_ids` is active, every returned content-item dictionary must contain `matched_attributes`. Its value is a list of dictionaries with exactly the keys `type`, `id`, `relevance_score`, and `justification`. The `type` values reuse the existing `ScoreEntry` codes: `tc` for technical challenges, `constraint` for constraints, `topic` for research topics, and `rq` for research questions.
- **R2 — Return only qualifying links.** For each active attribute kind, include every link whose attribute ID is in the supplied list and whose relevance score meets `min_relevance_score` when that threshold is set. Do not include links to unrequested IDs, links below the threshold, or links from inactive attribute kinds. The links used for match evidence must satisfy the same ID and relevance predicates as the links that qualify the content item.
- **R3 — Preserve stored evidence.** Return the stored relevance score and justification without an opt-in flag. An unscored qualifying link has `relevance_score: None` when no relevance threshold excludes it. Every entry includes its stored `justification` value.
- **R4 — Deterministic, de-duplicated output.** Sort each `matched_attributes` list lexically by `type`, then by attribute `id`. Keep one result dictionary per content item, ordered by content-item `id`, with no duplicate rows caused by link retrieval. A search with no matching items returns an empty list.
- **R5 — Preserve the no-attribute shape.** When no research-attribute filter is active, omit `matched_attributes` and return exactly the current `content_items` columns. This applies to default, keyword, influence, insertion-window, empty-ID-list, and relevance-threshold-only searches. Attribute-based `search_by_*` wrappers inherit the new field; keyword and influence wrappers retain the old shape. The Rich CLI presentation remains unchanged.
- **R6 — Document the contract.** Update the query-engine documentation and README with the conditional field, entry shape, type codes, filtering, and ordering. Add the approved term **matched attributes** to `.internal/terminology.md`.

Expected behavior variants:

- **B1 — One attribute kind.** Results contain only the qualifying links for the requested IDs of that kind, with their stored scores and justifications.
- **B2 — Several IDs and kinds.** Several matching IDs of one kind produce separate entries without duplicating the item. Active kinds appear together in deterministic type-and-ID order.
- **B3 — Relevance threshold.** Entries at or above the inclusive threshold remain; entries below it are omitted even when their attribute IDs were requested.
- **B4 — Unscored links.** Without a threshold, an unscored link is returned with a null score and its justification. A threshold excludes that link through the existing SQL comparison.
- **B5 — No active attribute filter.** The `matched_attributes` key is absent, including when `min_relevance_score` alone is supplied or all attribute ID lists are empty.
- **B6 — Existing callers.** Attribute wrappers expose the same evidence as direct search, non-attribute wrappers keep their result shape, and no-match and CLI behavior remain unchanged.

### 2. Tests

- **T1 (R1–R3, B1):** Parameterize direct searches over all four attribute kinds. Assert exact entry keys, type codes, attribute IDs, relevance scores, and stored justifications for every returned item.
- **T2 (R1, R2, R4, B2):** Search several IDs of one kind and all four kinds together. Assert that only requested links appear, entries are sorted by type and then ID, each content item occurs once, and item ID ordering is stable.
- **T3 (R2, R3, B3, B4):** Search several requested IDs with a threshold and assert that below-threshold links are absent from `matched_attributes`. Add an unscored link and verify its null score and justification without a threshold, then verify exclusion with a threshold.
- **T4 (R5, B5):** Assert exact content-item-only keys for default search and the absence of `matched_attributes` for keyword, influence, insertion-window, empty-ID-list, and relevance-threshold-only searches.
- **T5 (R4–R6, B6):** Adapt the constraint-wrapper regression to the new exact result shape and evidence. Preserve no-match and CLI tests. Assert that the README documents `matched_attributes` and its type codes.
- **T6 (Regression):** Run the new focused tests before implementation and confirm failures caused by the missing field. After implementation, run the complete pytest suite, Black, isort, Pylint, and mypy on changed Python files. Check the final diff for unrelated changes and sensitive information.

Final verification:

- Before implementation, the focused run had 11 expected failures and 28 passes. The failures showed the missing `matched_attributes` field, wrapper shape, and README contract.
- After implementation, the same focused run passed 39 tests. The complete suite passed 594 tests.
- Black and isort checks passed for all changed Python files. Mypy passed for the query engine. Pylint rated it 10.00/10, and errors-only Pylint passed for the changed test files.
- No validation subproject exists, so full validation is not applicable.

### 3. High-level solution design

The content-retrieval transformer changes. The producer, database schema, stored data, collection pipelines, and CLI presentation remain unchanged.

```mermaid
flowchart LR
  DB[("Database")]
  Q1["Producer<br/>Build query from keywords or research needs"] --> Q2["Transformer<br/>Search items and collect matched links"]
  Q2 --> Q3["Consumer<br/>Present matching items"]
  DB -. "matching stored items and links" .-> Q2
  class Q2 changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

The query engine normalizes attribute IDs once and reuses the resulting active-filter definitions for item selection and evidence retrieval:

```mermaid
flowchart TD
  Input["Optional filter values"] --> Validate["Validate insertion-time bounds"]
  Validate --> Normalize["Normalize the four attribute ID lists"]
  Normalize --> Items["Run the existing parameterized content-item query"]
  Items --> Active{"Active attribute filters and returned items?"}
  Active -->|no| Plain["Return the current content-item shape"]
  Active -->|yes| Links["Run one bulk UNION ALL query<br/>with the same IDs and relevance threshold"]
  Links --> Group["Group link rows by content ID"]
  Group --> Sort["Sort by attribute type and ID"]
  Sort --> Attach["Attach matched_attributes to each item"]
```

The existing `EXISTS` predicates continue to select content items without multiplicative joins. When needed, a second parameterized statement retrieves only qualifying links for the returned item IDs. Hard-coded table and column names select the four link tables; all values remain bound parameters. Python grouping attaches the evidence without per-item queries or duplicate content rows. No validation subproject, schema migration, or cross-repository dependency is involved.
