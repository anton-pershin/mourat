## Reliable content retrieval

### 1. Requirement analysis

The default retrieval configuration passes an empty string to SQLite FTS5. SQLite rejects that string as a `MATCH` expression. The default configuration also forces keyword mode, so a `technical_challenge_id` supplied without `query_type` is ignored. This specification fixes both failure modes in issue #45 without changing the database schema or the existing explicit query types.

- **R1 — Empty keyword queries:** `search_by_keywords` must treat an empty or whitespace-only query as no keyword filter. It must return all stored content items, subject to the existing optional score filter, and must not pass the empty expression to FTS5.
- **R2 — Automatic query selection:** When `query_type` is null or absent, `retrieve_content.py` must select the query from the populated query argument. A non-empty `keyword_query` selects keyword search. Otherwise, a non-empty research-question, technical-challenge, or research-topic ID selects its matching search in that order. With none of these arguments, the script uses an empty keyword search and returns all stored items.
- **R3 — Explicit query selection:** A non-empty `query_type` must remain authoritative. The five existing explicit query types, their arguments, their score filters, and their result presentation must retain their current behavior, except for the empty-keyword behavior in R1.
- **R4 — Configuration and documentation:** The default configuration must enable automatic query selection. The README must explain empty keyword searches and automatic selection so that the documented commands match the implementation.

Expected behavior variants:

- **B1 — Default invocation:** No query type and no query arguments returns every stored content item without an SQLite exception.
- **B2 — Technical challenge only:** A populated `technical_challenge_id`, with no explicit query type, returns only items linked to that challenge and applies `min_relevance_score` when set.
- **B3 — Other automatic selections:** A keyword query, research-question ID, or research-topic ID selects its corresponding search when no earlier argument in R2 is populated.
- **B4 — Explicit selection:** An explicit query type uses its existing branch even when another query argument is also populated. An explicit empty keyword search returns all items.
- **B5 — Empty result and database lifecycle:** A valid query with no matches prints the existing `No content items found.` message. The existing connection cleanup remains in place for successful and failing queries.

### 2. Tests

- **T1 (R1, B1, B4):** Add query-engine tests showing that empty and whitespace-only keyword queries return all seeded items. Verify that the existing optional score filter still applies to an empty query and that non-empty FTS5 Boolean queries still work.
- **T2 (R2, B2):** Add a script-level regression test with linked and unlinked content items. Automatic selection with only `technical_challenge_id` populated must display the linked item and exclude the unlinked item. Include a relevance-threshold case.
- **T3 (R2, B1, B5):** Add a script-level test for the default arguments. It must display all seeded items without an exception. Also verify the existing empty-result message on an empty database.
- **T4 (R2, B3):** Add parametrized script-level tests for automatic keyword, research-question, and research-topic selection. Verify that automatic selection follows the stated priority when more than one argument is populated.
- **T5 (R3, B4):** Add script-level tests proving that explicit query types remain authoritative and that explicit empty keyword search returns all items.
- **T6 (R4):** Add a test requiring the default `query_type` to be null. Review the README retrieval section against the implementation and perform an end-to-end CLI invocation against a temporary populated database with the default query configuration and with only `technical_challenge_id` supplied.
- **T7 (Regression):** Run the complete pytest suite and applicable formatting, pylint, and mypy checks.

Final verification:

- Before implementation, the focused run had 13 failures and 37 passes. The failures reproduced `sqlite3.OperationalError: fts5: syntax error near ""` for empty keyword queries and showed that research-attribute arguments were ignored in default keyword mode.
- After implementation, the complete suite passed with 536 tests. The retrieval tests cover T1 through T6, including the null default configuration and all explicit query types.
- Black and isort checks passed for all changed Python files. Focused pylint rated the two changed runtime modules 10.00/10, and focused mypy reported no issues. Repository-wide pylint and mypy still report existing diagnostics in unchanged files.
- The actual Hydra CLI returned two seeded items with default query arguments. With only `technical_challenge_id=tc1`, it returned only the linked item. Both commands completed without an SQLite exception.

### 3. High-level solution design

The change stays inside the existing content-retrieval pipeline. The query engine handles the empty-keyword case. The script orchestrator resolves an omitted query type before dispatch. No collection pipeline, storage schema, or public result shape changes.

```mermaid
flowchart LR
  DB[("Database")]
  Q1["Producer<br/>Resolve automatic selection<br/>and build query"] --> Q2["Transformer<br/>Search database<br/>including empty keywords"] --> Q3["Consumer<br/>Present matching items"]
  DB -. "matching stored items" .-> Q2
  class Q1,Q2 changed;
  classDef changed fill:#fff2cc,stroke:#d6b656,stroke-width:2px;
```

Component behavior:

```mermaid
flowchart TD
  Start["Read query_type and query arguments"] --> Explicit{"query_type populated?"}
  Explicit -- "Yes" --> Dispatch["Use the explicit query type"]
  Explicit -- "No" --> Keyword{"keyword_query non-empty?"}
  Keyword -- "Yes" --> Keywords["Select keywords"]
  Keyword -- "No" --> Question{"research_question_id non-empty?"}
  Question -- "Yes" --> QuestionSearch["Select research_question"]
  Question -- "No" --> Challenge{"technical_challenge_id non-empty?"}
  Challenge -- "Yes" --> ChallengeSearch["Select technical_challenge"]
  Challenge -- "No" --> Topic{"research_topic_id non-empty?"}
  Topic -- "Yes" --> TopicSearch["Select research_topic"]
  Topic -- "No" --> All["Select empty keyword search"]
  Keywords --> Dispatch
  QuestionSearch --> Dispatch
  ChallengeSearch --> Dispatch
  TopicSearch --> Dispatch
  All --> Dispatch
  Dispatch --> Empty{"Selected keyword query<br/>empty or whitespace?"}
  Empty -- "Yes" --> ReadAll["Read content_items without FTS5 MATCH"]
  Empty -- "No" --> FTS["Use existing FTS5 search"]
  ReadAll --> Output["Apply existing filters and present results"]
  FTS --> Output
```

The default `query_type` becomes null. Automatic selection is a small dispatch concern in `retrieve_content.py`; the query engine remains responsible for SQL. Existing non-empty keyword queries continue to use FTS5 syntax directly.
