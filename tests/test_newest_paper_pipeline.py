"""Tests for the newest-papers pipeline (spec 14): triage classifier,
affiliation fetcher, authority assessor, converter, script wiring.

Conventions (same as the rest of the suite): no test performs a real
network request — HTTP clients are mocked; LLM responses are scripted via
FunctionModel returning ModelResponse(parts=[TextPart(json)]); retry
timing is asserted with mocked time.sleep.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from comourat.models import AuthorRecord, PaperRecord
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from mourat.collectors.arxiv_html_affiliations import (
    ArxivHtmlAffiliationFetcher,
    _extract_affiliations,
)
from mourat.data_models import PaperCandidate, PaperCandidateCollection
from mourat.monitoring import MonitoringHandler
from mourat.processors.authority_influence import AuthorityInfluenceAssessor
from mourat.processors.candidate_converter import CandidateToResolvedConverter
from mourat.processors.relevance_triage import RelevanceTriageClassifier

# --- Helpers ---


def _make_monitoring_handler():
    class CapturingHandler(MonitoringHandler):
        def __init__(self):
            self.calls = []

        def __call__(self, step: str, text_for_monitoring: str) -> None:
            self.calls.append((step, text_for_monitoring))

    return CapturingHandler()


def _make_collection(n=3, with_ids=True) -> PaperCandidateCollection:
    papers = []
    for i in range(n):
        papers.append(
            PaperCandidate(
                title=f"Paper {chr(65 + i)}",
                authors=[f"Author {chr(65 + i)}"],
                description=f"Abstract of paper {chr(65 + i)}",
                urls_seen=[f"https://arxiv.org/abs/2401.0000{i}"] if with_ids else [],
                arxiv_id=f"2401.0000{i}" if with_ids else None,
                publication_date="2024-01-01",
            )
        )
    return PaperCandidateCollection(papers=papers)


def _make_authority_collection(n=3, with_ids=True) -> PaperCandidateCollection:
    """Build candidates with usable affiliations for authority-core tests."""
    collection = _make_collection(n, with_ids=with_ids)
    for index, paper in enumerate(collection.papers):
        paper.affiliations = {
            author: [f"Institution {index}"] for author in paper.authors
        }
    return collection


def _make_doi_only_semantic_scholar_collection() -> PaperCandidateCollection:
    collection = _make_collection(1, with_ids=False)
    paper = collection.papers[0]
    paper.title = "DOI-only Semantic Scholar paper"
    paper.authors = ["Alice Smith", "Bob Jones", "Carol Brown"]
    paper.author_ids = ["alice-id", None, "carol-id"]
    paper.doi = "10.1234/doi-only"
    paper.provenance = ["semantic_scholar"]
    return collection


def _ids_in_prompt(prompt: str) -> list[str]:
    """Paper ids the scripted model fn sees, extracted from the prompt."""
    import re

    return re.findall(r'"id": "(paper_\d+)"', prompt)


def _run_with_handler(component, data):
    """Run a Function stage and return (output, monitoring text)."""
    output = component(data, "t")
    return output, component.monitoring_handler.calls[-1][1]


def _verdicts_json(
    ids: list[str], score=None, relevant=None, skip=None, rationale=None
):
    """Build a TriageResult/AuthorityResult JSON for the given ids."""
    verdicts = []
    for pid in ids:
        if skip is not None and pid in skip:
            continue
        if score is not None:
            verdict = {"id": pid, "score": score(pid) if callable(score) else score}
            if rationale is not None:
                verdict["rationale"] = (
                    rationale(pid) if callable(rationale) else rationale
                )
            verdicts.append(verdict)
        else:
            verdicts.append(
                {
                    "id": pid,
                    "relevant": relevant(pid) if callable(relevant) else relevant,
                }
            )
    return json.dumps({"verdicts": verdicts})


# --- ArxivHtmlAffiliationFetcher (R3: T4, T5) ---

AFFIL_HTML = """
<span class="ltx_personname">Alice Smith</span>
<span class="ltx_contact ltx_role_affiliation"><span class="ltx_contact_name">Affiliation: </span>University of Somewhere</span>
<span class="ltx_personname">Bob Jones</span>
<span class="ltx_contact ltx_role_affiliation"><span class="ltx_contact_name">Affiliation: </span>Famous Lab</span>
<span class="ltx_contact ltx_role_affiliation"><span class="ltx_contact_name">Affiliation: </span>Other Institute</span>
"""

NO_AFFIL_HTML = "<html><body>No affiliation markup here</body></html>"

UNMARKED_FRONTMATTER_HTML = """
<article class="ltx_document">
<div class="ltx_authors">
<span class="ltx_creator ltx_role_author"><span class="ltx_personname">Alice Smith</span></span>
<span class="ltx_creator ltx_role_author"><span class="ltx_personname">Bob Jones</span>
<span class="ltx_note ltx_note_frontmatter ltx_role_thanks"><span class="ltx_note_content">
<span class="ltx_note_type">thanks: </span>Corresponding author.
</span></span></span>
</div>
<div class="ltx_abstract">Abstract</div>
<div class="ltx_para ltx_noindent ltx_align_center"><p class="ltx_p">
Shared Research Laboratory<br class="ltx_break"/>University of Integration
</p></div>
<div class="ltx_para ltx_align_center"><p class="ltx_p">
<span class="ltx_text ltx_font_typewriter">alice@example.org</span>
<span class="ltx_text ltx_font_typewriter">bob@example.org</span>
</p></div>
<section class="ltx_section"><p class="ltx_p ltx_align_center">
Body University must not be extracted.
</p></section>
</article>
"""

STANDALONE_TABLE_HTML = """
<article class="ltx_document">
<div class="ltx_abstract">Abstract</div>
<div class="ltx_para"><table class="ltx_tabular"><tbody class="ltx_tbody">
<tr class="ltx_tr">
<td class="ltx_td"><span class="ltx_text ltx_font_bold">Alice Smith</span></td>
<td class="ltx_td"><span class="ltx_text ltx_font_bold">Bob Jones</span></td>
</tr>
<tr class="ltx_tr">
<td class="ltx_td">Department of Integration</td>
<td class="ltx_td">Department of Integration</td>
</tr>
<tr class="ltx_tr">
<td class="ltx_td">University of Examples</td>
<td class="ltx_td">University of Examples</td>
</tr>
<tr class="ltx_tr">
<td class="ltx_td"><span class="ltx_font_typewriter">alice@example.org</span></td>
<td class="ltx_td"><span class="ltx_font_typewriter">bob@example.org</span></td>
</tr>
</tbody></table></div>
<section class="ltx_section">Body</section>
</article>
"""


class TestExtractAffiliations:
    def test_maps_authors_to_affiliations(self):
        # T4: each author gets their affiliation; Bob's two spans accumulate
        affs = _extract_affiliations(AFFIL_HTML)
        assert affs["Alice Smith"] == ["University of Somewhere"]
        assert affs["Bob Jones"] == ["Famous Lab", "Other Institute"]

    def test_no_nodes_gives_empty(self):
        assert _extract_affiliations(NO_AFFIL_HTML) == {}


class TestArxivHtmlAffiliationFetcher:
    def _fetcher(
        self,
        responses: dict[str, object],
        semantic_scholar_client=None,
        openalex_client=None,
        openalex_enabled=True,
    ):
        client = MagicMock()
        if openalex_client is None:
            openalex_client = MagicMock()
            openalex_client.resolve_by_doi.return_value = None

        def get(url, params=None):
            r = MagicMock()
            if "export.arxiv.org" in url:
                # Atom API date lookup keyed by id_list param
                aid = params["id_list"]
                result = responses.get(f"atom:{aid}", Exception("404"))
            else:
                result = responses.get(url, Exception("404"))
            if isinstance(result, Exception):
                raise result
            r.text = result
            r.raise_for_status = lambda: None
            return r

        client.get.side_effect = get
        return ArxivHtmlAffiliationFetcher(
            monitoring_handler=_make_monitoring_handler(),
            http_client=client,
            request_delay_seconds=0.0,
            semantic_scholar_client=semantic_scholar_client or MagicMock(),
            openalex_client=openalex_client,
            openalex_enabled=openalex_enabled,
        )

    def test_attaches_affiliations(self):
        # T4
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: AFFIL_HTML})
        coll = _make_collection(1)
        result = fetcher(coll, "t")
        assert result.papers[0].affiliations == {
            "Alice Smith": ["University of Somewhere"],
            "Bob Jones": ["Famous Lab", "Other Institute"],
        }

    def test_unmarked_frontmatter_affiliations_use_candidate_authors(self):
        # Spec 51 T6: the real Comourat core applies Option B through the adapter.
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: UNMARKED_FRONTMATTER_HTML})
        coll = _make_collection(1)
        coll.papers[0].authors = ["Alice Smith", "Bob Jones"]

        result = fetcher(coll, "t")

        expected = ["Shared Research Laboratory", "University of Integration"]
        assert result.papers[0].affiliations == {
            "Alice Smith": expected,
            "Bob Jones": expected,
        }
        assert "Body University" not in repr(result.papers[0].affiliations)
        assert "Corresponding author" not in repr(result.papers[0].affiliations)

    def test_standalone_table_affiliations_reach_authority(self):
        # Spec 51 T6: explicit table columns feed the existing authority bridge.
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: STANDALONE_TABLE_HTML})
        coll = _make_collection(1)
        coll.papers[0].authors = ["Alice Smith", "Bob Jones"]
        fetched = fetcher(coll, "t")
        expected = ["Department of Integration", "University of Examples"]
        assert fetched.papers[0].affiliations == {
            "Alice Smith": expected,
            "Bob Jones": expected,
        }

        prompts = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            prompts.append(prompt)
            return ModelResponse(
                parts=[
                    TextPart(
                        _verdicts_json(
                            _ids_in_prompt(prompt),
                            score=77,
                            rationale="Known institutions",
                        )
                    )
                ]
            )

        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=_make_monitoring_handler(),
            model=FunctionModel(model_fn),
        )
        result = assessor(fetched, "t")

        assert result.papers[0].influence_score == 77
        assert len(prompts) == 1
        assert (
            "Alice Smith: Department of Integration, University of Examples; "
            "Bob Jones: Department of Integration, University of Examples"
        ) in prompts[0]
        assert '"affiliations": "unknown"' not in prompts[0]

    def test_404_gives_unknown_not_exception(self):
        # T5a
        fetcher = self._fetcher({})
        coll = _make_collection(1)
        result = fetcher(coll, "t")
        assert result.papers[0].affiliations is None

    def test_render_without_affiliation_nodes_gives_unknown(self):
        # T5b
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: NO_AFFIL_HTML})
        coll = _make_collection(1)
        result = fetcher(coll, "t")
        assert result.papers[0].affiliations is None

    def test_sets_first_publication_date_from_atom_api(self):
        url = "https://arxiv.org/html/2401.00000v1"
        atom = (
            '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry><published>2017-06-12T06:36:04Z</published>"
            "<updated>2023-08-02T00:00:00Z</updated></entry></feed>"
        )
        fetcher = self._fetcher({url: AFFIL_HTML, "atom:2401.00000": atom})
        coll = _make_collection(1)
        coll.papers[0].publication_date = None
        result, monitoring = _run_with_handler(fetcher, coll)
        # FIRST submission date, not the revision date
        assert result.papers[0].publication_date == "2017-06-12"
        assert "dated from Atom API: 1" in monitoring

    def test_atom_api_failure_leaves_date_none(self):
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: AFFIL_HTML})  # no atom: entry -> 404
        coll = _make_collection(1)
        coll.papers[0].publication_date = None
        result, monitoring = _run_with_handler(fetcher, coll)
        assert result.papers[0].publication_date is None  # None, not a wrong date
        assert "undated: 1" in monitoring

    def test_update_count_in_monitoring(self):
        url = "https://arxiv.org/html/2401.00000v1"
        atom = (
            '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry><published>2024-01-01T00:00:00Z</published></entry></feed>"
        )
        fetcher = self._fetcher({url: AFFIL_HTML, "atom:2401.00000": atom})
        coll = _make_collection(1)
        coll.papers[0].announce_type = "replace"
        _, monitoring = _run_with_handler(fetcher, coll)
        assert "updates (announce type 'replace'): 1" in monitoring

    def test_candidate_without_arxiv_id_skipped(self):
        fetcher = self._fetcher({})
        coll = _make_collection(1, with_ids=False)
        result = fetcher(coll, "t")
        assert result.papers[0].affiliations is None

    def test_doi_only_semantic_scholar_uses_available_affiliations(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = [
            AuthorRecord(
                author_id="alice-id",
                name="",
                affiliations=["Allen Institute", "Example University"],
            ),
            AuthorRecord(
                author_id="carol-id",
                name="Carol Brown",
                affiliations=["Example Lab"],
            ),
        ]
        openalex = MagicMock()
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        coll = _make_doi_only_semantic_scholar_collection()

        result, monitoring = _run_with_handler(fetcher, coll)

        paper = result.papers[0]
        assert paper.authors == ["Alice Smith", "Bob Jones", "Carol Brown"]
        assert paper.affiliations == {
            "Alice Smith": ["Allen Institute", "Example University"],
            "Bob Jones": ["unknown"],
            "Carol Brown": ["Example Lab"],
        }
        semantic_scholar.get_authors.assert_called_once_with(["alice-id", "carol-id"])
        openalex.resolve_by_doi.assert_not_called()
        assert "Semantic Scholar DOI-only papers: 1" in monitoring
        assert "with affiliations: 1" in monitoring

    def test_doi_only_partial_response_preserves_known_data_and_unknown_states(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = [
            AuthorRecord(
                author_id="alice-id",
                name="Alice Smith",
                affiliations=["Allen Institute"],
            ),
            AuthorRecord(
                author_id="carol-id",
                name="Carol Brown",
                affiliations=[],
            ),
        ]
        openalex = MagicMock()
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        coll = _make_doi_only_semantic_scholar_collection()

        result = fetcher(coll, "t")

        assert result.papers[0].affiliations == {
            "Alice Smith": ["Allen Institute"],
            "Bob Jones": ["unknown"],
            "Carol Brown": ["unknown"],
        }
        openalex.resolve_by_doi.assert_not_called()

    def test_doi_only_without_author_ids_uses_openalex_not_semantic_scholar(self):
        semantic_scholar = MagicMock()
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = None
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        coll = _make_doi_only_semantic_scholar_collection()
        coll.papers[0].author_ids = [None, None, None]

        result = fetcher(coll, "t")

        assert result.papers[0].affiliations is None
        semantic_scholar.get_authors.assert_not_called()
        openalex.resolve_by_doi.assert_called_once_with("10.1234/doi-only")
        fetcher.core.http_client.get.assert_not_called()

    def test_doi_only_without_any_source_affiliations_retains_unknown(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = [
            AuthorRecord(
                author_id="alice-id",
                name="Alice Smith",
                affiliations=[],
            )
        ]
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = None
        fetcher = self._fetcher({}, semantic_scholar, openalex)

        result, monitoring = _run_with_handler(
            fetcher, _make_doi_only_semantic_scholar_collection()
        )

        assert result.papers[0].affiliations is None
        openalex.resolve_by_doi.assert_called_once_with("10.1234/doi-only")
        assert "OpenAlex fallback attempts: 1" in monitoring
        assert "OpenAlex papers with affiliations: 0" in monitoring
        assert "OpenAlex unresolved or empty results: 1" in monitoring
        assert (
            "DOI-only affiliations unknown after all enabled sources: 1" in monitoring
        )

    def test_openalex_fallback_supplies_affiliations_when_semantic_scholar_is_empty(
        self,
    ):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = [
            AuthorRecord(author_id="alice-id", name="Alice Smith", affiliations=[])
        ]
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = PaperRecord(
            title="DOI-only Semantic Scholar paper",
            authors=["Alice Smith", "Bob Jones", "Carol Brown"],
            author_records=[
                AuthorRecord(
                    author_id="https://openalex.org/A1",
                    name="Alice Smith",
                    affiliations=["Beijing Institute of Technology", "Raw Lab A"],
                ),
                AuthorRecord(
                    author_id=None,
                    name="Bob Jones",
                    affiliations=["Xidian University"],
                ),
                AuthorRecord(
                    author_id="https://openalex.org/A3",
                    name="Carol Brown",
                    affiliations=["Example Institute"],
                ),
            ],
        )
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        coll = _make_doi_only_semantic_scholar_collection()

        result, monitoring = _run_with_handler(fetcher, coll)

        paper = result.papers[0]
        assert paper.authors == ["Alice Smith", "Bob Jones", "Carol Brown"]
        assert paper.affiliations == {
            "Alice Smith": ["Beijing Institute of Technology", "Raw Lab A"],
            "Bob Jones": ["Xidian University"],
            "Carol Brown": ["Example Institute"],
        }
        openalex.resolve_by_doi.assert_called_once_with("10.1234/doi-only")
        assert "Semantic Scholar DOI-only papers: 1, with affiliations: 0" in monitoring
        assert "OpenAlex fallback attempts: 1" in monitoring
        assert "OpenAlex papers with affiliations: 1" in monitoring
        assert (
            "DOI-only affiliations unknown after all enabled sources: 0" in monitoring
        )

    def test_openalex_partial_response_preserves_known_data_and_unknown_states(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = []
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = PaperRecord(
            title="DOI-only Semantic Scholar paper",
            author_records=[
                AuthorRecord(name="Alice Smith", affiliations=["Institute A"]),
                AuthorRecord(name="Bob Jones", affiliations=[]),
                AuthorRecord(name="OpenAlex Carol", affiliations=["Raw Lab C"]),
            ],
        )
        fetcher = self._fetcher({}, semantic_scholar, openalex)

        result = fetcher(_make_doi_only_semantic_scholar_collection(), "t")

        assert result.papers[0].authors == ["Alice Smith", "Bob Jones", "Carol Brown"]
        assert result.papers[0].affiliations == {
            "Alice Smith": ["Institute A"],
            "Bob Jones": ["unknown"],
            "Carol Brown": ["unknown"],
            "OpenAlex Carol": ["Raw Lab C"],
        }

    @pytest.mark.parametrize(
        "openalex_record",
        [
            PaperRecord(title="No authors", author_records=[]),
            PaperRecord(
                title="No affiliations",
                author_records=[AuthorRecord(name="Alice Smith", affiliations=[])],
            ),
        ],
    )
    def test_openalex_without_usable_affiliations_retains_unknown(
        self, openalex_record
    ):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = []
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = openalex_record
        fetcher = self._fetcher({}, semantic_scholar, openalex)

        result = fetcher(_make_doi_only_semantic_scholar_collection(), "t")

        assert result.papers[0].affiliations is None

    def test_semantic_scholar_failure_can_recover_through_openalex(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.side_effect = RuntimeError("provider unavailable")
        openalex = MagicMock()
        openalex.resolve_by_doi.return_value = PaperRecord(
            title="DOI-only Semantic Scholar paper",
            author_records=[
                AuthorRecord(name="Alice Smith", affiliations=["Recovered Institute"])
            ],
        )
        fetcher = self._fetcher({}, semantic_scholar, openalex)

        result, monitoring = _run_with_handler(
            fetcher, _make_doi_only_semantic_scholar_collection()
        )

        assert result.papers[0].affiliations == {
            "Alice Smith": ["Recovered Institute"],
            "Bob Jones": ["unknown"],
            "Carol Brown": ["unknown"],
        }
        assert "Semantic Scholar affiliation failures: 1" in monitoring
        assert "OpenAlex papers with affiliations: 1" in monitoring

    def test_openalex_terminal_failure_retains_unknown_and_reports_title(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = []
        openalex = MagicMock()
        openalex.resolve_by_doi.side_effect = RuntimeError("provider unavailable")
        fetcher = self._fetcher({}, semantic_scholar, openalex)

        with patch("mourat.collectors.arxiv_html_affiliations.logger.warning") as warn:
            result, monitoring = _run_with_handler(
                fetcher, _make_doi_only_semantic_scholar_collection()
            )

        assert result.papers[0].affiliations is None
        warn.assert_called_once()
        assert "OpenAlex affiliation fetch failed" in warn.call_args.args[0]
        assert "OpenAlex affiliation failures: 1" in monitoring
        assert "DOI-only Semantic Scholar paper" in monitoring

    def test_disabled_openalex_fallback_makes_no_request(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.return_value = []
        openalex = MagicMock()
        fetcher = self._fetcher({}, semantic_scholar, openalex, openalex_enabled=False)

        result, monitoring = _run_with_handler(
            fetcher, _make_doi_only_semantic_scholar_collection()
        )

        assert result.papers[0].affiliations is None
        openalex.resolve_by_doi.assert_not_called()
        assert "OpenAlex fallback attempts: 0" in monitoring
        assert (
            "DOI-only affiliations unknown after all enabled sources: 1" in monitoring
        )

    def test_mixed_papers_keep_results_and_bound_openalex_calls(self):
        semantic_scholar = MagicMock()

        def get_authors(author_ids):
            if author_ids == ["ss-success"]:
                return [
                    AuthorRecord(
                        author_id="ss-success",
                        name="Alice Smith",
                        affiliations=["Semantic Scholar Institute"],
                    )
                ]
            return []

        semantic_scholar.get_authors.side_effect = get_authors
        openalex = MagicMock()

        def resolve_by_doi(doi):
            if doi == "10.1234/openalex-success":
                return PaperRecord(
                    title="OpenAlex success",
                    author_records=[
                        AuthorRecord(
                            name="Alice Smith", affiliations=["OpenAlex Institute"]
                        )
                    ],
                )
            if doi == "10.1234/openalex-failure":
                raise RuntimeError("provider unavailable")
            return None

        openalex.resolve_by_doi.side_effect = resolve_by_doi
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        source_paper = _make_doi_only_semantic_scholar_collection().papers[0]
        papers = []
        for title, author_id, doi in [
            ("Semantic Scholar success", "ss-success", "10.1234/ss-success"),
            ("OpenAlex success", "ss-empty", "10.1234/openalex-success"),
            ("OpenAlex unresolved", "ss-empty", "10.1234/openalex-unresolved"),
            ("OpenAlex failure", "ss-empty", "10.1234/openalex-failure"),
        ]:
            paper = source_paper.model_copy(deep=True)
            paper.title = title
            paper.authors = ["Alice Smith"]
            paper.author_ids = [author_id]
            paper.doi = doi
            papers.append(paper)

        result, monitoring = _run_with_handler(
            fetcher, PaperCandidateCollection(papers=papers)
        )

        assert [paper.affiliations for paper in result.papers] == [
            {"Alice Smith": ["Semantic Scholar Institute"]},
            {"Alice Smith": ["OpenAlex Institute"]},
            None,
            None,
        ]
        assert openalex.resolve_by_doi.call_count == 3
        assert [call.args[0] for call in openalex.resolve_by_doi.call_args_list] == [
            "10.1234/openalex-success",
            "10.1234/openalex-unresolved",
            "10.1234/openalex-failure",
        ]
        assert "OpenAlex fallback attempts: 3" in monitoring
        assert "OpenAlex papers with affiliations: 1" in monitoring
        assert "OpenAlex unresolved or empty results: 1" in monitoring
        assert "OpenAlex affiliation failures: 1" in monitoring
        assert (
            "DOI-only affiliations unknown after all enabled sources: 2" in monitoring
        )

    def test_doi_only_terminal_failure_retains_unknown_and_reports_title(self):
        semantic_scholar = MagicMock()
        semantic_scholar.get_authors.side_effect = RuntimeError("provider unavailable")
        fetcher = self._fetcher({}, semantic_scholar)
        coll = _make_doi_only_semantic_scholar_collection()

        with patch("mourat.collectors.arxiv_html_affiliations.logger.warning") as warn:
            result, monitoring = _run_with_handler(fetcher, coll)

        assert result.papers[0].affiliations is None
        assert warn.called
        assert "Semantic Scholar affiliation failures: 1" in monitoring
        assert "DOI-only Semantic Scholar paper" in monitoring

    def test_arxiv_candidate_never_uses_doi_only_fallbacks(self):
        semantic_scholar = MagicMock()
        openalex = MagicMock()
        url = "https://arxiv.org/html/2401.00000v1"
        fetcher = self._fetcher({url: AFFIL_HTML}, semantic_scholar, openalex)
        coll = _make_collection(1)
        coll.papers[0].doi = "10.1234/shared"
        coll.papers[0].author_ids = ["semantic-scholar-author"]
        coll.papers[0].provenance = ["arxiv", "semantic_scholar"]

        result = fetcher(coll, "t")

        assert result.papers[0].affiliations == {
            "Alice Smith": ["University of Somewhere"],
            "Bob Jones": ["Famous Lab", "Other Institute"],
        }
        semantic_scholar.get_authors.assert_not_called()
        openalex.resolve_by_doi.assert_not_called()

    def test_doi_only_candidate_from_another_source_is_not_sent_to_semantic_scholar(
        self,
    ):
        semantic_scholar = MagicMock()
        openalex = MagicMock()
        fetcher = self._fetcher({}, semantic_scholar, openalex)
        coll = _make_doi_only_semantic_scholar_collection()
        coll.papers[0].provenance = ["web_search"]

        result = fetcher(coll, "t")

        assert result.papers[0].affiliations is None
        semantic_scholar.get_authors.assert_not_called()
        openalex.resolve_by_doi.assert_not_called()


@patch("mourat.collectors.arxiv_html_affiliations.SemanticScholarClient")
def test_semantic_scholar_client_receives_explicit_transport_configuration(factory):
    ArxivHtmlAffiliationFetcher(
        monitoring_handler=_make_monitoring_handler(),
        http_client=MagicMock(),
        semantic_scholar_api_url="http://fake/ss/",
        semantic_scholar_api_key="test-key",
        semantic_scholar_proxy="http://proxy.example:8080",
        semantic_scholar_timeout_seconds=12.5,
        semantic_scholar_max_retries=7,
        semantic_scholar_backoff_seconds=3.0,
        semantic_scholar_regular_delay_seconds=0.0,
        semantic_scholar_jitter_seconds=0.25,
    )

    factory.assert_called_once_with(
        api_url="http://fake/ss",
        api_key="test-key",
        proxy="http://proxy.example:8080",
        timeout_seconds=12.5,
        max_retries=7,
        backoff_seconds=3.0,
        regular_delay_seconds=0.0,
        jitter_seconds=0.25,
    )


@patch("mourat.collectors.arxiv_html_affiliations.OpenAlexClient")
def test_openalex_client_receives_explicit_transport_configuration(factory):
    ArxivHtmlAffiliationFetcher(
        monitoring_handler=_make_monitoring_handler(),
        http_client=MagicMock(),
        semantic_scholar_client=MagicMock(),
        openalex_user_agent="mourat-test/0.1 (mailto:test@example.com)",
        openalex_api_key="test-key",
        openalex_timeout_seconds=12.5,
        openalex_max_retries=7,
        openalex_backoff_seconds=3.0,
        openalex_regular_delay_seconds=0.0,
    )

    factory.assert_called_once_with(
        user_agent="mourat-test/0.1 (mailto:test@example.com)",
        api_key="test-key",
        timeout_seconds=12.5,
        max_retries=7,
        backoff_seconds=3.0,
        regular_delay_seconds=0.0,
    )


# --- RelevanceTriageClassifier (R9: T16-T21) ---


ATTRS = {
    "rq_list": [
        {"id": "rq1", "name": "RQ one", "type": "rq", "description": "kv cache"}
    ],
    "tc_list": [],
    "topic_list": [],
}


class TestRelevanceTriageClassifier:
    def _classifier(self, model_fn, **kwargs):
        return RelevanceTriageClassifier(
            monitoring_handler=_make_monitoring_handler(),
            model=FunctionModel(model_fn),
            **{**ATTRS, **kwargs},
        )

    def test_verdicts_matched_and_batch_splitting(self):
        # T16: verdicts matched by id; batch size forces 2 calls
        calls = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            ids = _ids_in_prompt(prompt)
            calls.append(list(ids))
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, relevant=True))])

        clf = self._classifier(model_fn, batch_size=2)
        coll = _make_collection(3)
        result = clf(coll, "t")
        assert len(calls) == 2  # batch splitting
        assert all(p.title in {f"Paper {c}" for c in "ABC"} for p in result.papers)
        assert len(result.papers) == 3  # all true -> all kept

    def test_false_drops_paper(self):
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            relevant = lambda pid: pid != "paper_1"  # noqa: E731
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, relevant=relevant))]
            )

        handler = _make_monitoring_handler()
        clf = RelevanceTriageClassifier(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
            **ATTRS,
        )
        result = clf(_make_collection(3), "t")
        monitoring = handler.calls[-1][1]
        assert [p.title for p in result.papers] == ["Paper A", "Paper C"]
        assert "Paper B" in monitoring  # dropped titles listed

    @patch("mourat.processors.relevance_triage.time.sleep")
    def test_transport_failure_keeps_everything(self, mock_sleep):
        # T17: model raises on every attempt -> all kept, warning logged
        def model_fn(messages, agent):
            raise RuntimeError("caila down")

        clf = self._classifier(model_fn, request_retries=2)
        with patch("mourat.processors.relevance_triage.logger.warning") as warn:
            result = clf(_make_collection(3), "t")
        assert len(result.papers) == 3  # fail-open
        assert mock_sleep.call_count == 2  # bounded retries
        assert warn.called

    @patch("mourat.processors.relevance_triage.time.sleep")
    def test_malformed_json_keeps_everything(self, mock_sleep):
        # T18: malformed JSON on every attempt -> keep-everything behaviour
        def model_fn(messages, agent):
            return ModelResponse(parts=[TextPart("not json at all {")])

        clf = self._classifier(model_fn, request_retries=1)
        result = clf(_make_collection(2), "t")
        assert len(result.papers) == 2

    def test_missing_verdict_keeps_paper(self):
        # T19: one verdict omitted -> that paper kept, others matched
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            skipped = ids[-1:]
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, relevant=True, skip=skipped))]
            )

        clf = self._classifier(model_fn)
        result = clf(_make_collection(2), "t")
        assert len(result.papers) == 2  # fail-open

    def test_hallucinated_id_discarded(self):
        # T20: verdict for an id not in the batch -> discarded
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            extra = [{"id": "paper_999", "relevant": False}]
            verdicts = [{"id": pid, "relevant": True} for pid in ids] + extra
            return ModelResponse(parts=[TextPart(json.dumps({"verdicts": verdicts}))])

        clf = self._classifier(model_fn)
        result = clf(_make_collection(2), "t")
        assert len(result.papers) == 2  # bogus verdict affected nobody

    def test_constraints_excluded_from_prompt(self):
        # T21: constraint text never reaches the classifier prompt
        captured = []

        def model_fn(messages, agent):
            captured.append(messages[-1].parts[-1].content)
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, relevant=True))])

        clf = RelevanceTriageClassifier(
            monitoring_handler=_make_monitoring_handler(),
            model=FunctionModel(model_fn),
            rq_list=ATTRS["rq_list"],
            tc_list=[],
            topic_list=[],
        )
        # constraints are not even a constructor parameter — assert the
        # prompt built carries only the configured attribute kinds
        clf(_make_collection(1), "t")
        prompt = captured[0]
        assert "Research questions" in prompt
        assert "constraint" not in prompt.lower().replace("constraints excluded", "")

    def test_no_attributes_configured_keeps_all(self):
        clf = RelevanceTriageClassifier(
            monitoring_handler=_make_monitoring_handler(),
            model=FunctionModel(
                lambda m: (_ for _ in ()).throw(AssertionError("no LLM call expected"))
            ),
            rq_list=[],
            tc_list=[],
            topic_list=[],
        )
        result = clf(_make_collection(2), "t")
        assert len(result.papers) == 2


# --- AuthorityInfluenceAssessor (R4: T6-T12) ---


class TestAuthorityInfluenceAssessor:
    def _assessor(self, model_fn, **kwargs):
        return AuthorityInfluenceAssessor(
            monitoring_handler=_make_monitoring_handler(),
            model=FunctionModel(model_fn),
            **kwargs,
        )

    @pytest.mark.parametrize("affiliations", [None, {}])
    def test_unknown_affiliations_return_null_without_llm(self, affiliations):
        # Spec 49 T1: both paper-level unknown states bypass the authority LLM.
        def model_fn(messages, agent):
            raise AssertionError("unknown affiliations must not reach the LLM")

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_collection(1)
        coll.papers[0].affiliations = affiliations
        coll.papers[0].influence_score = 73

        result = assessor(coll, "t")

        assert result.papers[0].influence_score is None
        report = handler.calls[-1][1]
        assert (
            "- 2401.00000 | Paper A | unassessable: unknown affiliations\n"
            "  Authors: ['Author A']\n"
            "  Affiliations: unknown"
        ) in report
        assert "Rationale:" not in report
        assert "Zero-scored papers:" not in report
        assert (
            "Papers: 1, scored: 0, zero-scored (unassessable or failed): 0"
        ) in report
        assert "Unknown affiliations: 1" in report

    def test_mixed_affiliations_preserve_order_scores_and_rationales(self):
        # Spec 49 T2: core verdicts map back to the original candidate positions.
        prompts = []
        scores = {"paper_0": 40, "paper_1": 90}
        rationales = {"paper_0": "Known A", "paper_1": "Known C"}

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            prompts.append(prompt)
            ids = _ids_in_prompt(prompt)
            return ModelResponse(
                parts=[
                    TextPart(
                        _verdicts_json(
                            ids,
                            score=lambda pid: scores.get(pid, 0),
                            rationale=lambda pid: rationales.get(pid),
                        )
                    )
                ]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_collection(3)
        coll.papers[0].affiliations = {"Author A": ["Lab A"]}
        coll.papers[1].affiliations = None
        coll.papers[2].affiliations = {"Author C": ["Lab C"]}

        result = assessor(coll, "t")

        assert [paper.title for paper in result.papers] == [
            "Paper A",
            "Paper B",
            "Paper C",
        ]
        assert [paper.influence_score for paper in result.papers] == [40, None, 90]
        assert len(prompts) == 1
        assert "Paper A" in prompts[0]
        assert "Paper B" not in prompts[0]
        assert "Paper C" in prompts[0]
        report = handler.calls[-1][1]
        assert (
            "- 2401.00000 | Paper A | score: 40\n"
            "  Authors: ['Author A']\n"
            "  Affiliations: Author A: Lab A\n"
            "  Rationale: Known A\n"
            "- 2401.00001 | Paper B | unassessable: unknown affiliations\n"
            "  Authors: ['Author B']\n"
            "  Affiliations: unknown\n"
            "- 2401.00002 | Paper C | score: 90\n"
            "  Authors: ['Author C']\n"
            "  Affiliations: Author C: Lab C\n"
            "  Rationale: Known C"
        ) in report
        assert "Unknown affiliations: 1" in report

    def test_partial_affiliations_retain_valid_zero_score(self):
        # Spec 49 T3: author-level unknown values do not hide known institutions.
        prompts = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            prompts.append(prompt)
            ids = _ids_in_prompt(prompt)
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, score=0))])

        assessor = self._assessor(model_fn)
        coll = _make_collection(1)
        coll.papers[0].authors = ["Alice", "Bob"]
        coll.papers[0].affiliations = {
            "Alice": ["Known Lab"],
            "Bob": ["unknown"],
        }

        result = assessor(coll, "t")

        assert result.papers[0].influence_score == 0
        assert len(prompts) == 1
        assert "Alice: Known Lab; Bob: unknown" in prompts[0]
        assert "Papers: 1, scored: 1, zero-scored (unassessable or failed): 0" in (
            assessor.monitoring_handler.calls[-1][1]
        )

    def test_all_unknown_affiliations_return_all_papers_without_llm(self):
        # Spec 49 T4: an entirely unknown collection needs no authority request.
        def model_fn(messages, agent):
            raise AssertionError("unknown affiliations must not reach the LLM")

        assessor = self._assessor(model_fn)
        coll = _make_collection(2)
        coll.papers[0].affiliations = None
        coll.papers[1].affiliations = {}
        coll.papers[0].influence_score = 10
        coll.papers[1].influence_score = 20

        result = assessor(coll, "t")

        assert [paper.title for paper in result.papers] == ["Paper A", "Paper B"]
        assert [paper.influence_score for paper in result.papers] == [None, None]
        report = assessor.monitoring_handler.calls[-1][1]
        assert report.count("unassessable: unknown affiliations") == 2
        assert "Unknown affiliations: 2" in report

    def test_monitoring_reports_each_assessment_with_stable_identifier(self):
        calls = []

        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            calls.append(ids)
            if len(calls) == 1:
                return ModelResponse(parts=[TextPart(_verdicts_json(ids[:1], score=0))])
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, score=0, skip=ids))]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(2)
        coll.papers[0].arxiv_id = "2401.00000"
        coll.papers[1].arxiv_id = None
        coll.papers[1].doi = "10.1234/example"
        assessor(coll, "t")
        report = handler.calls[-1][1]
        assert "2401.00000 | Paper A | score: 0" in report
        assert "10.1234/example | Paper B | unassessable: missing verdict" in report
        assert "after retries" not in report
        assert "Papers: 2, scored: 1, zero-scored (unassessable or failed): 1" in report

    def test_monitoring_includes_authors_affiliations_and_rationales(self):
        rationales = {
            "paper_0": "Alice is a famous ML researcher.",
            "paper_1": "This industrial lab is unknown to the professional community.",
        }

        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(
                parts=[
                    TextPart(
                        _verdicts_json(
                            ids,
                            score=lambda pid: 0 if pid == "paper_0" else 85,
                            rationale=lambda pid: rationales[pid],
                        )
                    )
                ]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(2)
        coll.papers[0].authors = ["Alice", "Bob"]
        coll.papers[0].affiliations = {
            "Alice": ["Famous ML Lab", "Example University"],
            "Bob": ["Industrial Lab"],
        }
        coll.papers[1].authors = ["Carol"]
        coll.papers[1].affiliations = {"Carol": ["Industrial Lab"]}

        assessor(coll, "t")

        report = handler.calls[-1][1]
        expected = (
            "- 2401.00000 | Paper A | score: 0\n"
            "  Authors: ['Alice', 'Bob']\n"
            "  Affiliations: Alice: Famous ML Lab, Example University; "
            "Bob: Industrial Lab\n"
            "  Rationale: Alice is a famous ML researcher.\n"
            "- 2401.00001 | Paper B | score: 85\n"
            "  Authors: ['Carol']\n"
            "  Affiliations: Carol: Industrial Lab\n"
            "  Rationale: This industrial lab is unknown to the professional "
            "community."
        )
        assert expected in report

    def test_monitoring_includes_provider_only_author_affiliations(self):
        authors = [
            "Luo-Heng Yan",
            "Qiong-Yao Zhang",
            "Zhong-Min Huangfu",
            "Da-Chun Shangguan",
        ]
        provider_names = [
            "Yan Luoheng",
            "Qiongyao Zhang",
            "Zhongmin Huangfu",
            "Dachun Shangguan",
        ]
        institution = "North China University of Water Resources and Electric Power"
        rationale = (
            f"All authors are affiliated with {institution}, a legitimate but "
            "not internationally prominent institution."
        )
        prompts = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            prompts.append(prompt)
            ids = _ids_in_prompt(prompt)
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, score=35, rationale=rationale))]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(1)
        paper = coll.papers[0]
        paper.authors = authors
        paper.author_ids = [None] * len(authors)
        paper.affiliations = ArxivHtmlAffiliationFetcher._affiliations_by_author(
            paper,
            [
                AuthorRecord(name=name, affiliations=[institution])
                for name in provider_names
            ],
        )

        assessor(coll, "t")

        report = handler.calls[-1][1]
        expected_affiliations = "; ".join(
            [
                *(f"{author}: unknown" for author in authors),
                *(f"{name}: {institution}" for name in provider_names),
            ]
        )
        assert (
            f"  Authors: {authors!r}\n"
            f"  Affiliations: {expected_affiliations}\n"
            f"  Rationale: {rationale}"
        ) in report
        assert (
            f'"authors": {authors!r}, "affiliations": "{expected_affiliations}"'
        ) in prompts[0]

    @pytest.mark.parametrize("rationale", [None, " \n"])
    def test_monitoring_marks_missing_authors_and_optional_rationale(self, rationale):
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, score=35, rationale=rationale))]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(1)
        coll.papers[0].authors = []

        result = assessor(coll, "t")

        report = handler.calls[-1][1]
        assert result.papers[0].influence_score == 35
        assert (
            "- 2401.00000 | Paper A | score: 35\n"
            "  Authors: []\n"
            "  Affiliations: Author A: Institution 0\n"
            "  Rationale: not provided"
        ) in report

    def test_unassessable_paper_has_author_details_but_no_rationale(self):
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(
                parts=[TextPart(_verdicts_json(ids, score=50, skip=ids))]
            )

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(1)
        coll.papers[0].authors = ["Alice"]
        coll.papers[0].affiliations = {"Alice": ["Known Lab"]}

        assessor(coll, "t")

        report = handler.calls[-1][1]
        assert (
            "- 2401.00000 | Paper A | unassessable: missing verdict\n"
            "  Authors: ['Alice']\n"
            "  Affiliations: Alice: Known Lab"
        ) in report
        assert "Rationale:" not in report
        assert (
            "Papers: 1, scored: 0, zero-scored (unassessable or failed): 1"
        ) in report

    def test_papers_without_source_ids_get_stable_content_identifiers(self):
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, score=11))])

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        coll = _make_authority_collection(2, with_ids=False)
        coll.papers[0].title = "Duplicate title"
        coll.papers[1].title = "Duplicate title"
        coll.papers[0].authors = ["Author One"]
        coll.papers[1].authors = ["Author Two"]
        assessor(coll, "first")
        first_report = handler.calls[-1][1]
        assessor(coll, "second")
        second_report = handler.calls[-1][1]

        first_ids = [
            line.split(" | ")[0][2:]
            for line in first_report.splitlines()
            if "Duplicate title" in line
        ]
        second_ids = [
            line.split(" | ")[0][2:]
            for line in second_report.splitlines()
            if "Duplicate title" in line
        ]
        assert len(first_ids) == 2
        assert first_ids[0] != first_ids[1]
        assert all(identifier.startswith("content-sha256:") for identifier in first_ids)
        assert first_ids == second_ids

    @patch("mourat.processors.authority_influence.time.sleep")
    def test_exhausted_batch_retries_report_each_paper_as_unassessable(
        self, mock_sleep
    ):
        def model_fn(messages, agent):
            raise RuntimeError("service unavailable")

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
            request_retries=1,
        )
        assessor(_make_authority_collection(2), "t")
        report = handler.calls[-1][1]

        assert "2401.00000" in report
        assert "Paper A" in report
        assert "2401.00001" in report
        assert "Paper B" in report
        assert report.count(" | unassessable:") == 2
        assert "after retries" in report
        assert "Papers: 2, scored: 0, zero-scored (unassessable or failed): 2" in report
        assert mock_sleep.call_count == 1

    def test_scores_matched_by_id_and_batch_splitting(self):
        # T6
        calls = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            ids = _ids_in_prompt(prompt)
            calls.append(list(ids))
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, score=42))])

        assessor = self._assessor(model_fn, batch_size=2)
        coll = _make_authority_collection(3)
        result = assessor(coll, "t")
        assert len(calls) == 2
        assert all(p.influence_score == 42 for p in result.papers)

    @patch("mourat.processors.authority_influence.time.sleep")
    def test_transport_failure_zero_scores(self, mock_sleep):
        # T7: exhausted retries -> every paper score 0, warnings logged
        def model_fn(messages, agent):
            raise RuntimeError("caila down")

        assessor = self._assessor(model_fn, request_retries=2)
        with patch("mourat.processors.authority_influence.logger.warning") as warn:
            result = assessor(_make_authority_collection(3), "t")
        assert all(p.influence_score == 0 for p in result.papers)
        assert mock_sleep.call_count == 2
        assert warn.called

    def test_malformed_json_zero_scores(self):
        # T8
        def model_fn(messages, agent):
            return ModelResponse(parts=[TextPart("{broken json")])

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
            request_retries=1,
        )
        result = assessor(_make_authority_collection(2), "t")
        assert all(p.influence_score == 0 for p in result.papers)
        assert "Zero-scored papers" in handler.calls[-1][1]

    def test_missing_verdict_triggers_one_follow_up(self):
        # T9: one omitted verdict -> exactly one follow-up call with that paper
        calls = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            ids = _ids_in_prompt(prompt)
            calls.append(list(ids))
            if len(ids) == 3 and calls.count(ids) == 1:
                # first batch call: omit the last verdict
                return ModelResponse(
                    parts=[TextPart(_verdicts_json(ids, score=50, skip=[ids[-1]]))]
                )
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, score=77))])

        assessor = self._assessor(model_fn, batch_size=25)
        result = assessor(_make_authority_collection(3), "t")
        assert len(calls) == 2  # main batch + one follow-up
        assert len(calls[1]) == 1  # follow-up contains only the missing paper
        assert result.papers[0].influence_score == 50
        assert result.papers[1].influence_score == 50
        assert result.papers[2].influence_score == 77

    @patch("mourat.processors.authority_influence.time.sleep")
    def test_failed_follow_up_zero_score(self, mock_sleep):
        # T10: follow-up also fails -> that paper 0, others unaffected
        calls = []

        def model_fn(messages, agent):
            prompt = messages[-1].parts[-1].content
            ids = _ids_in_prompt(prompt)
            calls.append(list(ids))
            if len(ids) == 3:
                return ModelResponse(
                    parts=[TextPart(_verdicts_json(ids, score=50, skip=[ids[-1]]))]
                )
            raise RuntimeError("follow-up fails")

        handler = _make_monitoring_handler()
        assessor = AuthorityInfluenceAssessor(
            monitoring_handler=handler,
            model=FunctionModel(model_fn),
        )
        result = assessor(_make_authority_collection(3), "t")
        assert result.papers[0].influence_score == 50
        assert result.papers[1].influence_score == 50
        assert result.papers[2].influence_score == 0
        assert "paper_2" not in handler.calls[-1][1]
        assert "follow-up request failed after retries" in handler.calls[-1][1]

    def test_hallucinated_id_discarded(self):
        # T11
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            verdicts = [{"id": pid, "score": 30} for pid in ids]
            verdicts.append({"id": "paper_999", "score": 99})
            return ModelResponse(parts=[TextPart(json.dumps({"verdicts": verdicts}))])

        assessor = self._assessor(model_fn)
        result = assessor(_make_authority_collection(2), "t")
        assert all(p.influence_score == 30 for p in result.papers)

    def test_unmeasurable_scores_zero(self):
        # T12: "LLM recognises nobody" -> 0, not None
        def model_fn(messages, agent):
            ids = _ids_in_prompt(messages[-1].parts[-1].content)
            return ModelResponse(parts=[TextPart(_verdicts_json(ids, score=0))])

        assessor = self._assessor(model_fn)
        result = assessor(_make_authority_collection(2), "t")
        for p in result.papers:
            assert p.influence_score == 0
            assert p.influence_score is not None


# --- CandidateToResolvedConverter (option B) ---


class TestCandidateToResolvedConverter:
    def test_maps_fields(self):
        handler = _make_monitoring_handler()
        conv = CandidateToResolvedConverter(handler)
        coll = _make_collection(2)
        coll.papers[0].doi = "https://doi.org/10.1234/example"
        result = conv(coll, "t")
        assert len(result.papers) == 2
        first = result.papers[0]
        assert first.title == "Paper A"
        assert first.abstract == "Abstract of paper A"  # description -> abstract
        assert first.url == "https://arxiv.org/abs/2401.00000"
        assert first.publication_date == "2024-01-01"
        assert first.arxiv_id == "2401.00000"  # separate from content-item columns
        assert first.doi == "https://doi.org/10.1234/example"
        assert first.influence_score is None  # assessor fills it before this stage
        assert "Converted 2" in handler.calls[-1][1]


# --- Script wiring (T13, T15) ---
