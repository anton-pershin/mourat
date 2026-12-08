## Continue seed expansion after per-seed request failure

This spec implements GitHub issue #47. It extends the terminal-failure containment policy in spec 41 to individual seeds while preserving the bounded-retry requirement in spec 13 NFR2.

### 1. Requirement analysis

Implementation repositories:

- `anton-pershin/mourat`: management repository, pipeline adapter, pipeline regression tests, and documentation.
- `anton-pershin/comourat`: `SeedExpanderCore` and its focused tests. This change is a required dependency because the core owns the per-seed generator loop and is the only layer that can identify the active generator without changing provider clients. [Comourat issue #34](https://github.com/anton-pershin/comourat/issues/34) was resolved by [PR #35](https://github.com/anton-pershin/comourat/pull/35), merged at commit `6a33c7116fabecd01460c15e5152bfab01d2cd81`.

Requirements:

- **R1 — Per-seed failure containment:** An ordinary exception that terminates a seed's graph operation, including `requests.exceptions.HTTPError` after Semantic Scholar exhausts its configured retries, must not escape `SeedExpanderCore.expand` and abort the run. The containment boundary must surround graph-operation invocation only. `KeyboardInterrupt`, `SystemExit`, and other `BaseException` subclasses must retain their existing propagation behavior.
- **R2 — Actionable warning:** Each contained failure must produce one warning that identifies the affected seed by its title, `content_item_id` when available, `arxiv_id`, and `doi`; names the active operation (`forward_citations`, `relevance_search`, or `backward_references`); includes the error; and states that the seed's remaining expansion will be skipped while other seeds continue. Warning level is appropriate because one seed is skipped and the expansion step can still succeed, unlike the whole-source failure logged at error level in spec 41. The warning must not add credentials or credential values.
- **R3 — Skip only the failed seed:** After a graph operation fails, no later generator may run for that seed. Records already obtained from earlier generators for that seed must not be merged, establishing an explicit all-generators-before-merge boundary so failed-seed partial records are excluded. Candidates already merged from earlier seeds must remain, and later seeds must still run. If every seed fails, expansion must return an empty candidate collection.
- **R4 — Existing candidate semantics:** Successful seeds must retain the existing generator order, budgets, canonical-identity deduplication, and provenance merging. Per-generator counts must include only records merged from successful seeds. Monitoring must accurately report successful and skipped seed counts in addition to the existing candidate counts.
- **R5 — Downstream continuation:** Candidates from successful seeds must pass through the existing resolution, influence assessment, seed influence floor, PDF verification, scoring, filtering, and enabled writers without a failure-specific pipeline branch. Existing deduplication, provenance, and writer behavior must remain unchanged.
- **R6 — Scope and failure boundaries:** Semantic Scholar and other provider clients must retain their current request and bounded-retry policies. This increment adds no configuration, data-model fields, or provider-specific branches. Candidate conversion failures must propagate. Monitoring, seed-resolution, downstream processing, and writer behavior must remain unchanged. Other pipelines must remain unchanged.

Expected behavior variants:

- **B1 — All seeds succeed:** Existing expansion, deduplication, provenance, and downstream behavior remain unchanged. Monitoring adds an explicit zero skipped-seed count.
- **B2 — One generator fails for one seed:** The warning names that generator and the seed's available identifiers, no remaining generator runs for that seed, no partial candidates from that seed are returned, and all other seeds are expanded normally.
- **B3 — An early seed fails:** Its failure does not discard candidates already merged from earlier seeds or prevent later seeds from running.
- **B4 — Every seed fails:** Expansion returns an empty collection with accurate skipped-seed monitoring, and the existing empty-candidate pipeline path continues.
- **B5 — A failure occurs outside a graph operation:** Candidate conversion, monitoring, downstream processing, and writer failures are not converted into skipped seeds.
- **B6 — A `BaseException` occurs:** Interruption and process-exit behavior remain unchanged.

### 2. Tests

- **T1 (R1, R2, R3, R4, B2, B3) — Failed middle seed:** In Comourat, expand three seeds with a mocked graph client. Return distinct records for the first and third seeds, including a shared record to verify deduplication and provenance, and raise `requests.exceptions.HTTPError` for the middle seed. Parameterize the failure over forward citation, relevance search, and backward reference operations. Verify that the run returns only successful-seed candidates, no later generator runs for the failed seed, earlier partial records from that seed are absent, and one warning contains the title, available content-item/arXiv/DOI identifiers, active generator, HTTP 429 error, and continuation. Verify successful and skipped seed counts.
- **T2 (R1, R6, B2) — Retry-exhaustion boundary:** In Comourat, connect `SeedExpanderCore` to a `SemanticScholarClient` with a scripted HTTP transport, a small retry limit, and disabled retry delays. Return HTTP 429 until retry exhaustion for one seed and a successful citation page for another. Verify that the existing number of attempts occurs, the terminal HTTP error is contained, and the successful seed still produces a candidate. Existing recovery-before-exhaustion and bounded-backoff tests must remain green.
- **T3 (R1, R2, R3, R4, B1, B4) — Adapter and empty-result regressions:** In Mourat, run the real `SeedExpander` adapter over the updated core. Cover a successful multi-seed run, one failed seed with available and missing optional identifiers, and all seeds failing. Verify returned candidates, provenance, warnings, and monitoring. Existing generator-budget and OpenAlex expansion tests must pass without live requests.
- **T4 (R5, R6, B2, B4, B5) — Pipeline and writer continuation:** Run the seed-based script with two resolved seeds and a terminal Semantic Scholar HTTP 429 for one seed. Verify that the other seed's candidate reaches the configured JSONL and SQLite writers with its existing identity and provenance and that the run completes. Add an all-seeds-failed case to verify the existing empty-candidate path. Existing tests for downstream and writer failure propagation must pass.
- **T5 (R6, B5, B6) — Unrelated failures retain their policy:** Verify that an ordinary candidate-conversion exception and a `BaseException` subclass raised by a graph operation propagate. Existing seed-resolution, provider retry, downstream, writer, and other-pipeline tests must pass.
- **T6 (R2, R3, R5, R6) — Documentation and complete checks:** Document the per-seed warning, skipped-seed behavior, unchanged retry policy, and downstream continuation in the README and documentation tests. Run the complete Mourat and Comourat suites without live network access. Run formatting, import-order, lint, and type checks required by each repository on touched files without new findings.

### 3. High-level solution design

#### 3.1 Seed-based pipeline

This diagram copies the seed-based design from the constitution. Green marks the modified expansion transformer; all downstream stages retain their current contracts.

```mermaid
flowchart LR
  DB[("Database")]
  E1["Producer\nRetrieve seed items"] --> E2["Transformer\nResolve seeds"] --> E3["Transformer\nExpand seed papers"] --> E4["Transformer\nResolve candidates"] --> E5["Map\nAssess influence"] --> E6["Sieve\nApply seed influence floor"] --> E7["Map\nVerify arXiv PDF"] --> E8["Map\nScore research relevance"] --> E9["Sieve\nFilter by score"]
  E9 --> EDB["Consumer\nDatabase writer"]
  E9 --> EJ["Consumer\nJSONL writer"]
  DB -. "seed items / research context" .-> E1
  DB -. "research context" .-> E8
  EDB -->|"store on request"| DB
  EJ --> EFILE[("JSONL output")]
  class E3 changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

#### 3.2 Per-seed containment in Comourat

Green marks the new terminal-failure path and skip accounting. The existing Mourat `SeedExpander` adapter continues to call `SeedExpanderCore.expand` once with the complete seed list.

```mermaid
flowchart TD
  Seeds["Resolved seeds"] --> Next["Select next seed"]
  Next --> Invoke["Invoke forward, search, and backward generators in order\nStage records without merging"]
  Invoke -->|all succeed| Merge["Existing canonical merge, deduplication,\nprovenance, and generator counts"]
  Invoke -->|terminal ordinary graph-operation exception| Warn["Log warning with seed identifiers,\nactive operation, error, and continuation"]
  Warn --> Skip["Discard staged records for this seed\nand increment skipped count"]
  Merge --> More{"More seeds?"}
  Skip --> More
  More -->|yes| Next
  More -->|no| Summary["Candidate collection and accurate\nsuccessful/skipped seed summary"]
  Summary --> Adapter["Existing Mourat SeedExpander adapter"]
  Adapter --> Tail["Existing processing tail and enabled writers"]
  class Invoke,Warn,Skip,Summary changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

`SeedExpanderCore` will invoke each generator inside a narrow `try` block that records the active generator. It will stage a seed's records until all three generators succeed, then use the existing merge code unchanged. The exception handler will log and continue to the next seed. Candidate conversion and all adapter/downstream code stay outside this handler. The design therefore requires no new result type or cross-layer error object.

#### 3.3 Todo list

1. [x] Add spec 47 and record the required Comourat dependency on issue #47.
2. [x] Implement and review the Comourat per-seed containment change through its linked pull request; wait for the dependency issue to close through a merge to its default branch.
3. [x] Add Mourat adapter-level and pipeline regression tests and confirm that they fail against the pre-change Comourat behavior.
4. [x] Update the README and documentation tests.
5. [x] Run focused tests, both complete suites, and the required quality checks.
6. [x] Review the spec against the implementation, commit and push the assigned Mourat branch, and open one draft pull request.

#### 3.4 Modification summary

| File | Action |
|------|--------|
| `.internal/specs/47-continue-seed-expansion-after-failure-kiss-spec.md` | New: per-seed failure-isolation requirements, tests, selected design, dependency, and implementation plan. |
| `comourat/collectors/seed_expander.py` in `anton-pershin/comourat` | Modified: contain terminal graph-operation failures per seed, log contextual warnings, skip only the failed seed, and report skip counts. |
| `tests/test_comourat_seed_expander.py` in `anton-pershin/comourat` | New: cover each failed operation, retry exhaustion, continuation, logging, candidate semantics, empty results, and propagation boundaries. |
| `tests/test_comourat_collectors.py` in `anton-pershin/comourat` | Modified: retain the all-success provenance regression and verify a zero skipped-seed count. |
| `tests/test_collectors.py` | Modified: cover Mourat adapter continuation, warnings, monitoring, deduplication, and provenance with the updated core. |
| `tests/test_seed_expansion_failure.py` | New: prove successful-seed candidates reach enabled writers after another seed exhausts Semantic Scholar retries and that the all-seeds-failed empty path continues. |
| `README.md` | Modified: document per-seed continuation and unchanged bounded retries. |
| `tests/test_readme.py` | Modified: verify the documented failure-isolation behavior. |
