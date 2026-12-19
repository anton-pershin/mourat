## arXiv HTML affiliations

**Status**: active

### Objective

Extract available author affiliations from arXiv HTML frontmatter so that authority assessment receives institution data. Preserve all previously working affiliation layouts and the existing newest-paper contracts.

Origin: [Mourat issue #51](https://github.com/anton-pershin/mourat/issues/51).

### Current constraints

- Mourat constitution FR2 and section 5.1 require arXiv HTML affiliation collection before authority assessment.
- Mourat specs 14, 36, 38, and 49 preserve one affiliation stage, arXiv-only routing for arXiv candidates, existing provider fallbacks, and null influence only for genuinely unknown affiliations.
- Comourat spec 32 defines the current inline, numbered-footnote, and nested-tabular behavior and its exact regression corpus.
- The maintainer selected Option B: unmarked-frontmatter institutions are shared by every candidate author, but only when no explicit layout supplies a non-empty affiliation. See the [decision](https://github.com/anton-pershin/mourat/issues/51#issuecomment-7844962999) and the [scoped interpretation](https://github.com/anton-pershin/mourat/issues/51#issuecomment-7845021675).
- Automated tests must be offline and use controlled fixtures.

### Current state

The current Comourat parser supports inline `ltx_role_affiliation` spans, numbered `ltx_role_footnotetext` notes, and tables inside `ltx_personname`. Seven approved examples expose affiliations in other frontmatter layouts. The parser returns empty mappings for these examples, and the existing fetcher correctly converts them to unknown affiliations.

The implementation contract is `.internal/specs/51-arxiv-html-frontmatter-affiliations-kiss-spec.md`. Comourat [issue #38](https://github.com/anton-pershin/comourat/issues/38) closed through [PR #39](https://github.com/anton-pershin/comourat/pull/39), merged at `040b73511195474c10c232bcda5290feabf3f783`. Mourat's existing adapter passes candidate names to the merged parser. Two new integration tests verify Option B and the standalone-table authority bridge. The Mourat pull request is pending.

### Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Mourat `4306a87`; installed Comourat `6a33c7116fabecd01460c15e5152bfab01d2cd81`; parser byte-identical to Comourat HEAD `04a669c75f5ed25da68056cf326dae19bb19999e` | Focused Mourat tests and direct extraction from live arXiv v1 HTML | Python 3.12.13 on Linux; 2026-12-18 | 24 focused Mourat tests passed; all seven reported failures reproduced |
| C2 | Mourat spec commit `d0398de` plus integration tests; Comourat merge commit `040b73511195474c10c232bcda5290feabf3f783` loaded through `PYTHONPATH` | Complete offline suites, focused quality checks, package wheel builds, and supplemental live extraction | Python 3.12.13 on Linux; 2026-12-19 | 548 Mourat and 713 Comourat tests passed; all seven live mappings matched exactly |

### Current understanding

#### Supported by evidence

- All seven reported HTML pages return HTTP 200 and contain visible institution text.
- The 10,338,495-byte response for `2612.29390` also fails, so response size is not the root cause.
- The failures come from parser container restrictions, not from HTTP fetching, authority assessment, or null-influence handling.
- The arXiv Atom API supplies clean candidate author names for all seven examples.
- The five known-good pages from Comourat spec 32 retain their exact mappings under the current parser.
- Standalone tables and custom numbered paragraphs can provide explicit mappings. Unmarked blocks require the accepted Option B fallback.

#### Tentative or unresolved

- No requirement or dependency gap remains. The merged Comourat implementation satisfies all seven exact behavior variants.
- Mourat CI and independent PR review remain pending.

### Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | Reproduce the seven reported pages | C1 | Every page returned HTTP 200 and an empty or all-empty mapping. The large page returned 10,338,495 bytes and `{}`. [Investigation report](https://github.com/anton-pershin/mourat/issues/51#issuecomment-7841712650) | Treat the problem as layout coverage. Do not change transport or authority assessment. |
| E2 | Identify the markup differences | C1 | Found affiliation-bearing thanks notes, mixed plain-text author blocks, standalone tables, unmarked centered or logical blocks, and custom numbered paragraphs. Same evidence link as E1. | Add scoped standalone-explicit and unmarked-frontmatter extractors in Comourat. |
| E3 | Check known-good behavior | C1 | Exact mappings remained intact for `2611.27741`, `2611.27712`, `2611.27100`, `2611.27092`, and `2611.27500`. | Retain these as exact offline regression fixtures. |
| E4 | Determine whether clean names are available | C1 | The arXiv Atom API returned complete clean author lists for all seven examples. | Pass existing candidate names to the internal parser. Do not use name-to-email heuristics. |
| E5 | Choose behavior for unlinked institutions | C1 | The HTML does not encode exact author links for some pages. The maintainer selected Option B. [Decision](https://github.com/anton-pershin/mourat/issues/51#issuecomment-7844962999) | Share unmarked-frontmatter institutions across all candidate authors only when explicit extraction is empty. Preserve explicit mappings and public contracts. |
| E6 | Verify the merged dependency through Mourat | C2 | Two new tests failed against the old parser and passed against `040b735`. The newest-paper test file passed all 57 tests. [Comourat PR #39](https://github.com/anton-pershin/comourat/pull/39) | Keep the existing Mourat adapter and authority assessor unchanged. Add only integration regression tests. |
| E7 | Verify the complete implementation | C2 | 548 Mourat and 713 Comourat offline tests passed. Both wheels built. All seven live mappings matched the approved exact results. Focused touched-file checks passed; full quality runs also identified unchanged base findings recorded in spec 51. | Proceed to the Mourat draft PR and required CI. Do not modify unrelated files to suppress existing findings. |

### Next candidates

- [x] Implement and merge the Comourat parser dependency with all controlled fixtures.
- [x] Integrate the merged Comourat revision into Mourat and verify the authority-assessment bridge.
- [x] Run complete offline checks in both repositories and record final evidence.
- [ ] Complete Mourat CI and independent PR review.
- [ ] Close this investigation after the accepted implementation is integrated into Mourat's default branch and the objective is verified.

### Linked specs

- `.internal/specs/51-arxiv-html-frontmatter-affiliations-kiss-spec.md`: implementation contract for this issue.
- `.internal/specs/14-newest-paper-collection-kiss-spec.md`: original arXiv HTML affiliation stage and authority input.
- Comourat `.internal/specs/32-arxiv-html-affiliation-layouts-kiss-spec.md`: existing parser behavior and regression corpus.
- `.internal/specs/36-semantic-scholar-author-affiliations-kiss-spec.md` and `38-openalex-affiliation-fallback-kiss-spec.md`: source-routing boundaries that remain unchanged.
- `.internal/specs/49-null-influence-for-unknown-affiliations-kiss-spec.md`: unknown-affiliation and authority behavior that remains unchanged.
