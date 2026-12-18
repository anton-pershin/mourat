## Null influence for unknown affiliations

This spec implements approved GitHub issue #49. It refines the authority-influence behavior in specs 14, 28, 36, 38, and 43 for the newest-paper pipeline.

### 1. Requirement analysis

- **R1 — Unknown affiliations produce no authority score.** When a candidate's affiliation mapping is absent (`None`) or empty (`{}`), `AuthorityInfluenceAssessor` must exclude that candidate from authority LLM requests and set its `influence_score` to `None`. The candidate must not enter authority retries or follow-up requests. This applies when every enabled affiliation source has no usable data and when another caller supplies an empty mapping.
- **R2 — Available affiliations retain assessment behavior.** A candidate with a non-empty affiliation mapping must retain the existing batched authority assessment. This includes partial mappings that mark some authors as `unknown`. A validated score from 0 to 100, including 0, remains a measured score. Existing retry, follow-up, malformed-response, and failure behavior remains unchanged; an unassessable candidate with available affiliations receives score 0.
- **R3 — Mixed collections remain intact.** The assessor must return every candidate in its original order. Scores and rationales must remain associated with the correct candidates when known and unknown affiliation states are mixed. Unknown affiliations must not remove a candidate from conversion, relevance scoring, filtering, or enabled writers. JSONL and SQLite outputs must represent the unknown authority influence score as null.
- **R4 — Monitoring distinguishes missing input.** Monitoring must report each unknown-affiliation paper with its stable identifier, title, `unassessable: unknown affiliations`, author list, and `Affiliations: unknown`. It must not report a rationale or assign score 0 to such a paper. Existing per-paper details and aggregate lines for assessed papers must remain. The aggregate report must state the number of papers with unknown affiliations separately from assessed failures.
- **R5 — Documentation remains coherent.** The README, terminology, and affected earlier specs must use the existing terms "unknown affiliations", "authority influence", and "influence score". They must distinguish a null score caused by unknown affiliations from a measured score of 0 and from score 0 after an assessment failure. No constitution change or Comourat change is required.

Expected behavior variants:

- **B1 — Full or partial affiliations.** The candidate is assessed and receives a validated 0-100 score, including 0.
- **B2 — Absent or empty affiliations.** The candidate receives a null influence score without an authority LLM call.
- **B3 — Mixed collection.** Known and unknown candidates retain their input order, and only known candidates consume LLM verdicts.
- **B4 — All affiliations unknown.** The authority stage makes no LLM call and returns all candidates with null scores.
- **B5 — Assessment failure with available affiliations.** Existing bounded failure handling returns score 0 and does not confuse the failure with unknown affiliations.

### 2. Tests

- **T1 (R1, R4, B2) — Unknown states.** Parameterize absent and empty affiliation mappings. Use a model that fails the test if called. Assert a null influence score, stable per-paper monitoring with author details and `unassessable: unknown affiliations`, no rationale, no zero-score assignment, and a separate unknown-affiliation count.
- **T2 (R1, R2, R3, R4, B3) — Mixed collection.** Assess known, unknown, and known candidates together. Return different scores and rationales for the two assessed candidates. Assert that only those candidates enter the prompt, output order is unchanged, scores and rationales attach to the correct candidates, and the unknown candidate has a null score.
- **T3 (R2, B1) — Partial affiliations and valid zero.** Supply a non-empty mapping containing a known institution and an author-level `unknown` value. Assert that the candidate enters the LLM request and retains a validated score of 0.
- **T4 (R1, R3, B4) — All unknown.** Assess only unknown-affiliation candidates with a model that fails if called. Assert that all candidates remain in order with null scores.
- **T5 (R2, B5) — Failure regression.** Existing transport, malformed-response, missing-verdict, follow-up, batching, stable-identifier, and valid-zero tests use available affiliations and retain their current expectations.
- **T6 (R1, R3, B2) — Pipeline null propagation.** Run the mocked Semantic Scholar newest-paper path with no usable data from either affiliation source. Assert that no authority prompt occurs, relevance scoring still occurs, JSONL contains `"influence_score": null`, SQLite stores null, and the provider-ID ledger advances after successful writes.
- **T7 (R5) — Documentation and regression.** Documentation tests check the newest-paper null behavior. The complete automated suite passes without live network access or credentials. Formatting, import-order, lint, and type checks introduce no new findings.

### 3. High-level solution design

The first diagram copies the newest-paper pipeline from the constitution. Orange marks the modified authority-influence stage. All other stages and relationships remain unchanged.

```mermaid
flowchart LR
  DB[("Database")]
  N1["Producer\nCollect and merge newest papers"] --> N2["Sieve\nRelevance triage"] --> N3["Map\nFetch affiliations"] --> N4["Map\nAssess authority influence"] --> N5["Map\nResolve candidates"] --> N6["Map\nScore research relevance"] --> N7["Sieve\nFilter by score"]
  N7 --> NDB["Consumer\nDatabase writer"]
  N7 --> NJ["Consumer\nJSONL writer"]
  DB -. "research context and collection ledger" .-> N1
  DB -. "research context" .-> N2
  DB -. "research context" .-> N6
  N1 -. "record after success" .-> DB
  NDB -->|"store on request"| DB
  NJ --> NFILE[("JSONL output")]
  style N4 fill:#fff0dc,stroke:#e67e22,stroke-width:4px
```

The component diagram shows selection inside the existing Mourat adapter. The Comourat core continues to own LLM assessment for candidates with available affiliations. The adapter combines their results with null-score candidates in the original order and produces the complete monitoring report.

```mermaid
flowchart TD
  C["Paper candidates"] --> S{"Affiliation mapping\nabsent or empty?"}
  S -->|yes| N["Set influence score to null\nReport unknown affiliations"]
  S -->|no| K["Known-affiliation subcollection"]
  K --> Core["Existing Comourat authority core\nBatching, retries, scores, rationales"]
  Core --> M["Merge by original candidate position"]
  N --> M
  M --> O["All candidates in original order"]
  M --> R["Complete per-paper and aggregate monitoring"]
  O --> P["Existing converter, relevance stages, and writers"]
  style S fill:#fff0dc,stroke:#e67e22,stroke-width:4px
  style N fill:#fff0dc,stroke:#e67e22,stroke-width:4px
  style M fill:#fff0dc,stroke:#e67e22,stroke-width:4px
  style R fill:#fff0dc,stroke:#e67e22,stroke-width:4px
```

Only `mourat/processors/authority_influence.py` changes the selection and merge logic. Its existing core remains the assessment engine. Tests supply available affiliations when they exercise core behavior and add focused unknown-state coverage. The existing candidate converter and writers already propagate nullable influence scores, so they need no implementation changes. The newest-paper script comment, README, terminology, and affected specs describe the refined behavior.
