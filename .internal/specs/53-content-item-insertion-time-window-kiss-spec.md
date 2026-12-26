## Content item insertion-time window

This KISS spec implements approved GitHub issue #53. It extends FR6 content retrieval without changing collection-pipeline inputs or outputs.

### 1. Requirement analysis

- **R1 — Record insertion time.** Add a nullable `content_items.inserted_at` text column. SQLite must assign a UTC timestamp in `YYYY-MM-DDTHH:MM:SSZ` format whenever a content item is inserted without an explicit value. This applies to the CRUD helper and direct SQL insertion paths on new and upgraded databases. Updating other content-item fields must not change the timestamp.
- **R2 — Upgrade existing databases.** `apply_schema` must add `inserted_at` when an existing `content_items` table lacks it. Rows inserted before the upgrade retain `NULL`; the upgrade must not invent insertion times or remove existing content. Schema application remains idempotent. Add an index on `inserted_at` to support database-side window filtering.
- **R3 — Retrieve an insertion-time window.** Extend `list_content_items` with optional `inserted_since` and `inserted_until` string parameters. Bounds are lexicographically comparable ISO 8601 UTC timestamps in the R1 format. Apply both predicates in SQLite with bound parameters. The lower and upper bounds are inclusive. Each bound must work alone or with the other bound. A malformed bound, including an invalid calendar date or time, must raise `ValueError` before SQL execution.
- **R4 — Preserve unbounded and legacy behavior.** With neither bound, return all rows ordered by `id`, including rows whose insertion time is `NULL`. With either bound, exclude `NULL` insertion times because their position in the requested window is unknown. An empty intersection returns an empty list. Do not use `published_at` as a substitute for insertion time.
- **R5 — Preserve full-text search.** The insertion-time mechanism must not corrupt or bypass the existing external-content FTS5 table. FTS maintenance triggers must run for name and description changes, but not for the internal timestamp-only update. Existing retrieval functions and their result fields remain compatible, with `inserted_at` added to content-item rows.

Expected behavior variants:

- **B1 — New insertion.** A new content item receives a database-generated UTC insertion timestamp without caller input.
- **B2 — Legacy row.** A row present before the schema upgrade has `inserted_at = NULL` and remains visible only in an unbounded listing.
- **B3 — Lower bound.** `inserted_since = T` returns rows with insertion times greater than or equal to `T` and excludes older and legacy rows.
- **B4 — Upper bound.** `inserted_until = T` returns rows with insertion times less than or equal to `T` and excludes newer and legacy rows.
- **B5 — Closed window.** Supplying both bounds returns only rows inside the inclusive window. Bounds equal to a stored timestamp include that row.
- **B6 — No bounds or no matches.** No bounds preserves the current id-ordered full listing. A valid window with no matching rows returns `[]`.
- **B7 — Invalid bound.** A non-empty bound with the wrong shape, an empty bound, or a date or time that does not exist raises `ValueError` and does not run a query.

### 2. Tests

- **T1 (R1, B1):** Create a content item and assert that `inserted_at` is a valid UTC timestamp in the specified format. Update its name and metadata and verify that the timestamp does not change.
- **T2 (R2, R5, B2):** Reproduce a database whose `content_items` table and FTS update trigger predate this spec. Apply the schema. Assert that existing content survives with `NULL` insertion time, the column and index exist, a second schema application is harmless, and new direct or CRUD inserts receive timestamps. Verify keyword search before and after a name update.
- **T3 (R3, R4, B2–B6):** Seed items with controlled timestamps at adjacent window boundaries and one `NULL` timestamp. Test lower-only, upper-only, closed, exact-boundary, no-match, and unbounded calls. Assert id ordering, inclusive boundaries, legacy-row handling, and the unchanged full-listing behavior.
- **T4 (R3, B7):** Parameterize malformed shapes, empty strings, invalid calendar dates, and invalid times for both bound names. Assert `ValueError` with the bound name and verify that no SQL statement runs.
- **T5 (R1–R5):** Run the complete pytest suite. Run Black, isort, Pylint, and mypy on all changed Python files. Check the final diff for unrelated changes and sensitive information.

Final verification:

- Before implementation, `tests/test_database.py` had **3 failures and 34 passes**. The failures showed the missing `inserted_at` field, missing window filtering, and missing upgrade trigger.
- Before the review revision, the six new malformed-bound cases failed because the old implementation did not raise `ValueError`.
- After implementation and bound validation, the focused file passes **43 tests**, and the complete suite passes **557 tests**.
- Black and isort checks pass for all changed Python files. Mypy passes for both changed runtime modules. Pylint rates those modules **10.00/10**, and errors-only Pylint passes for the changed test file. Full test-file Pylint reports only its standard pytest `redefined-outer-name` fixture warnings.
- No validation subproject exists, so full validation is not applicable.

### 3. High-level solution design

The database writer and content retrieval components change. Collection data flow and query orchestration remain unchanged.

```mermaid
flowchart LR
  DB[("Database<br/>inserted_at column and trigger")]
  Q1["Producer<br/>Build query from keywords or research needs"] --> Q2["Transformer<br/>Search database"]
  Q2 --> Q3["Consumer<br/>Present matching items"]
  Writer["Existing database writers"] -->|"insert"| DB
  Caller["Insertion-time caller"] -->|"inserted_since / inserted_until"| Validate["Validate timestamp shape and value"]
  Validate --> List["list_content_items"]
  DB -. "matching stored items" .-> Q2
  List -->|"SQL window predicates"| DB
  DB -->|"id-ordered rows"| List
  class DB,Validate,List changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

The component behavior is:

```mermaid
flowchart TD
  Upgrade{"content_items.inserted_at missing?"} -->|yes| Add["ALTER TABLE; existing rows remain NULL"]
  Upgrade -->|no| Triggers["Install insertion and FTS triggers idempotently"]
  Add --> Triggers
  Triggers --> Insert["Insert content item"]
  Insert --> Stamp["Set inserted_at once when omitted"]
  Stamp --> Validate{"Provided bounds valid?"}
  Validate -->|no| Error["Raise ValueError before SQL"]
  Validate -->|yes| Window{"Any insertion-time bound?"}
  Window -->|no| All["Return every row ordered by id"]
  Window -->|yes| Filter["Apply inclusive SQL comparisons"]
  Filter --> Exclude["SQL comparisons exclude NULL and out-of-window rows"]
```

SQLite owns timestamp assignment so every insertion path has the same behavior. `list_content_items` validates both the exact timestamp shape and the calendar value before it builds or runs a query. The FTS update trigger becomes `AFTER UPDATE OF name, description`; schema application replaces the earlier broad trigger. This prevents the insertion trigger's timestamp-only update from invoking FTS delete/reinsert commands. No new public result model, collection setting, CLI query type, or cross-repository dependency is needed.
