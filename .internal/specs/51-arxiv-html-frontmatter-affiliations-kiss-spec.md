## arXiv HTML frontmatter affiliations

This spec implements approved GitHub issue #51. It extends the arXiv HTML behavior in Mourat spec 14 and Comourat spec 32. The investigation is recorded in `.internal/investigations/arxiv-html-affiliations.md`.

The maintainer selected Option B in the issue discussion: when no explicit layout supplies an affiliation, every institution extracted from a supported unmarked frontmatter layout is assigned to every candidate author. This fallback can over-assign institutions. The accepted behavior is intentional and is limited by the precedence rule in R4.

### 1. Requirement analysis

- **R1 — Existing contract and behavior.** Keep `ArxivHtmlAffiliationFetcherCore.fetch_affiliations`, its author-to-affiliations mapping, neutral data models, caller configuration, authority-assessment contract, and newest-paper pipeline unchanged. Preserve the existing inline, numbered-footnote, and nested-tabular mappings, affiliation order, exact duplicate removal, request pacing, Atom publication-date retrieval, HTTP failure behavior, and unknown-affiliation behavior. Extraction remains deterministic and does not use an LLM.
- **R2 — Candidate author names.** Use `PaperCandidate.authors` to anchor author recognition for the new layouts. The fetcher must pass these existing names to the internal extraction helper. New mappings must use clean candidate names without affiliation text, email text, superscripts, math markers, or LaTeXML error text. Existing direct helper calls that supply only HTML must remain valid. Do not infer author affiliations from author-name-to-email matching heuristics.
- **R3 — Explicit standalone layouts.** Support explicit author-to-affiliation evidence outside the containers recognized by Comourat spec 32. A standalone frontmatter table must align bold author cells with later affiliation cells by column and skip typewriter email rows. Custom bold author paragraphs must map nested numeric superscripts to numbered affiliation paragraphs. Explicit references and table columns determine the affected authors rather than the Option B fallback.
- **R4 — Option B unmarked-frontmatter fallback.** Only when the existing extractors and R3 extractors return no non-empty affiliation, support affiliation-bearing thanks notes, plain-text author and author-note blocks, centered affiliation paragraphs, and logical-block affiliation paragraphs. Scope this extraction to frontmatter, including blocks between the abstract and the first section. Assign every extracted institution to every candidate author in institution source order. Remove exact duplicates. Do not apply this fallback when an explicit mapping is already usable.
- **R5 — Text cleaning and negative controls.** Exclude superscripts, math markers, email addresses, note labels, LaTeXML error nodes, correspondence-only notes, trailing acknowledgments, and unrelated frontmatter notes from extracted affiliations. Do not scan the paper body for institution-like text. A correspondence-only note, email-only block, unrelated note, or document without supported affiliation evidence must not create an affiliation.
- **R6 — Mourat integration and source routing.** Mourat must consume the merged Comourat implementation through the existing adapter. Extracted affiliations must reach the existing authority-assessment input. ArXiv candidates must continue to use only arXiv HTML. DOI-only Semantic Scholar and OpenAlex behavior, null-influence behavior for genuinely unknown affiliations, configuration, writers, and other pipelines must remain unchanged.
- **R7 — Offline verification.** Use controlled HTML fixtures based on the seven approved examples and the five known-good examples from Comourat spec 32. Automated tests must use mocked HTTP responses and must not require live provider access or credentials. Run the complete offline tests and quality checks in both repositories.

Expected behavior variants:

- **B1 — Existing explicit layouts.** Inline spans, numbered footnotes, and nested tables retain their exact current mappings.
- **B2 — Standalone table.** For arXiv `2612.29390`, Akshat Valse, Mahdi Samani, and Ali Jannesari each receive `Department of Computer Science` and `Iowa State University` in that order.
- **B3 — Custom numbered paragraphs.** For arXiv `2612.29160`, Zhuoyu Wu receives `DAGroup, Peking University` and `Monash University`; Zhen Dong receives `UCSB`; the other eight authors receive `DAGroup, Peking University`.
- **B4 — Affiliation-bearing thanks note.** For arXiv `2612.27765`, Jun He and Deying Yu each receive `OpenKedge Research`. The following acknowledgment and citation text is excluded.
- **B5 — Mixed plain-text author block.** For arXiv `2612.28819`, Ziwen Zhao, Haowei He, Shuangyong Song, and Menglin Yang remain four clean keys. Each receives `The Hong Kong University of Science and Technology (Guangzhou)` and `Xingchen AGI Lab, China Telecom` in that source order.
- **B6 — Unmarked numbered and shared blocks.** For arXiv `2612.28182`, all six authors receive both numbered institutions. For arXiv `2612.28357`, all eight authors receive all three numbered institutions and `Peng Lu` has no `\corresponding` suffix. For arXiv `2612.28907`, all three authors receive all three affiliation lines from the University of Macau block.
- **B7 — Explicit-mapping precedence.** An unmarked frontmatter block does not add institutions to a paper for which an existing or R3 explicit layout supplies a non-empty affiliation.
- **B8 — Unknown remains unknown.** Unsupported or empty evidence produces no affiliations. The fetcher retains `affiliations=None` when every extracted list is empty or no mapping exists.

### 2. Tests

- **T1 (R1, R7, B1) — Existing-layout regression.** Keep and run the Comourat spec 32 exact fixtures for `2611.27741`, `2611.27712`, `2611.27100`, `2611.27092`, and `2611.27500`. Assert exact mappings, affiliation order, duplicate removal, email exclusion, note exclusion, and correspondence removal.
- **T2 (R2, R3, R7, B2) — Standalone table.** Use controlled markup from `2612.29390` with three author columns, two affiliation rows, and one email row. Assert the exact three mappings. Include enough surrounding frontmatter to prove that no `ltx_personname` container is required.
- **T3 (R2, R3, R7, B3) — Custom numbered paragraphs.** Use controlled markup from `2612.29160` with nested numeric superscripts, math markers, ten authors, three affiliation entries, and a correspondence note. Assert every exact mapping and clean author key.
- **T4 (R2, R4, R5, R7, B4, B5, B6) — Option B examples.** Use controlled markup from `2612.27765`, `2612.28819`, `2612.28182`, `2612.28357`, and `2612.28907`. Assert every exact mapping, institution order, clean author names, excluded emails and notes, and shared assignment to every candidate author.
- **T5 (R4, R5, R7, B7, B8) — Precedence and negative controls.** Combine a usable explicit mapping with an unmarked affiliation block and assert that the fallback does not run. Separately test a correspondence-only thanks note, an email-only block, an unrelated frontmatter note, and no affiliation markup. Assert empty extraction and the existing unknown fetch outcome.
- **T6 (R1, R2, R6, R7, B2–B8) — Fetch and Mourat authority bridge.** Comourat fetcher tests use mocked Atom and HTML responses and verify that candidate author names reach extraction while publication dates, request behavior, partial mappings, and unknown outcomes remain intact. Mourat adapter tests use the real merged Comourat core with representative standalone-explicit and Option B fixtures. A newest-paper authority-input test verifies that the resulting institutions reach the assessor without another affiliation source or a contract change.
- **T7 (R1–R7) — Complete verification.** Run all Comourat and Mourat tests, formatting, import-order, lint, type, build, whitespace, and repository CI checks. Confirm that no live network access is needed and that unrelated pipelines retain their behavior.

### 3. Implementation plan

#### 3.1 Implementation repos

- `anton-pershin/mourat`: management repository; specification, investigation, integration tests, and final review evidence.
- `anton-pershin/comourat`: implementation repository for parser changes, controlled fixtures, and its own KISS specification. [Dependency issue #38](https://github.com/anton-pershin/comourat/issues/38) closed through [PR #39](https://github.com/anton-pershin/comourat/pull/39), merged into the default branch at commit `040b73511195474c10c232bcda5290feabf3f783`. Mourat integration uses that exact commit.

#### 3.2 High-level design

The newest-paper pipeline keeps its existing stages. Green marks the affiliation stage whose Comourat internals change.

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
  class N3 changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

The component diagram shows extraction precedence. Existing and standalone explicit parsers run first. The Option B fallback runs only when all explicit results are empty.

```mermaid
flowchart TD
  Html[arXiv HTML] --> Existing[Existing inline, note, and nested-table parsers]
  Authors[Candidate author names] --> Standalone[Standalone table and custom numbered parsers]
  Html --> Standalone
  Existing --> Explicit{Any non-empty explicit affiliation?}
  Standalone --> Explicit
  Explicit -->|yes| Exact[Retain explicit author mappings]
  Explicit -->|no| Fallback[Scoped unmarked-frontmatter extraction]
  Authors --> Fallback
  Fallback --> Shared[Assign every extracted institution to every candidate author]
  Exact --> Merge[Ordered mapping with exact duplicate removal]
  Shared --> Merge
  Merge --> Known{Any non-empty affiliation?}
  Known -->|yes| Authority[Existing authority-assessment input]
  Known -->|no| Unknown[Unknown affiliations]
  class Standalone,Explicit,Fallback,Shared changed;
  classDef changed fill:#d9fdd2,stroke:#267326,stroke-width:2px;
```

Comourat owns all HTML parsing. Mourat keeps its thin Function adapter and typed authority bridge. No new source, pipeline, model field, configuration setting, or assessor prompt is introduced.

#### 3.3 Todo list

1. [x] Complete the investigation and obtain the Option B decision.
2. [x] Create the Mourat KISS specification and durable investigation record.
3. [x] Request the Comourat dependency and record its issue.
4. [x] Implement the Comourat specification with test-driven development and merge its linked PR.
5. [x] Record the merged Comourat commit and integrate it into the Mourat test environment.
6. [x] Add Mourat integration and authority-input tests.
7. [x] Run both repositories' complete offline checks and update the specification and investigation evidence.
8. [ ] Push the Mourat implementation, open a draft PR, wait for CI on the exact head, and mark it ready only after all required checks pass.

#### 3.4 Implementation evidence

- The two new Mourat integration tests failed against the old installed parser: both returned `affiliations=None`. Against merged Comourat commit `040b73511195474c10c232bcda5290feabf3f783`, both pass. The complete `test_newest_paper_pipeline.py` file passes **57 tests**.
- The complete offline suites pass **548 Mourat tests** and **713 Comourat tests**. No automated test uses live network access.
- A supplemental live diagnostic at the merged Comourat commit matched every exact approved mapping for all seven examples, including the 10,338,495-byte `2612.29390` response.
- Comourat Black and isort checks pass on all 59 Python files, mypy passes on 33 source files, and its wheel builds. Its reviewed head `d7475f140bab79c651cc3719ef7102552eb8c631` passed required CI before merge. Local Pylint 4.0.9 reports six unchanged OpenAlex `no-member` findings outside this change; the independent clean-environment review reported Pylint 10.00/10.
- Mourat Black passes for `mourat` and the touched test file (65 files). The touched test also passes isort and errors-only Pylint. The affected affiliation and authority source files pass mypy. Both package wheels build.
- Full Mourat Black, isort, Pylint, and mypy runs report only findings in unchanged base content. Black names `tests/test_classifiers.py` and `tests/test_semantic_scholar_client.py`; other findings are in existing production and test files outside this issue. The repository CI marks lint and type checks non-blocking. No unrelated file was changed to suppress these findings.

#### 3.5 Modification summary

| File | Action |
|------|--------|
| `.internal/investigations/arxiv-html-affiliations.md` | New: durable investigation context, experiments, decision, and implementation links. |
| `.internal/specs/51-arxiv-html-frontmatter-affiliations-kiss-spec.md` | New: requirements, exact behavior, test plan, dependency boundary, and implementation evidence. |
| `tests/test_newest_paper_pipeline.py` | Modified after dependency merge: real-core adapter integration and authority-input coverage. |
| `tests/test_newest_paper_script.py` | Unchanged: the real-core adapter and authority bridge are covered in `test_newest_paper_pipeline.py`; existing script coverage remains sufficient. |
| `comourat/collectors/arxiv_html_affiliations.py` in Comourat | Modified in the dependency: candidate-anchored standalone and Option B extraction with explicit precedence. |
| `tests/test_comourat_arxiv_html_affiliations.py` in Comourat | Modified in the dependency: seven new controlled layouts, regression, precedence, and negative controls. |
| Comourat KISS spec and investigation | Added or updated in the dependency according to its SDD workflow. |
