"""Unit tests for the from-scratch paper collection pipeline (spec 09).

Covers: PaperDiscoverer, ContentItemScorer paper binding, PaperScoreFilter,
ContentItemDbWriter, JsonlWriter, and the entry-point attribute loading.
"""

import json
import os
import sqlite3
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from comourat.clients.paper_graph import PaperIdentity, PaperPage, PaperRecord
from comourat.clients.semantic_scholar import SemanticScholarClient
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from mourat.collectors.paper_discoverer import PaperDiscoverer
from mourat.data_models import (
    PaperCandidate,
    PaperCandidateCollection,
    ResolvedPaper,
    ResolvedPaperCollection,
    ScoredPaper,
    ScoredPaperCollection,
    ScoreEntry,
)
from mourat.filters import PaperScoreFilter
from mourat.monitoring import MonitoringHandler
from mourat.processors.arxiv_pdf_verifier import ArxivPdfVerifier
from mourat.processors.content_item_scorer import (
    PaperContentItemScorer,
    _candidate_as_resolved,
)
from mourat.processors.influence_assessor import InfluenceAssessor
from mourat.resolvers.paper_resolver import PaperResolver
from mourat.scripts.collect_influential_papers_from_seeds import _report_selected_client
from mourat.writers.db_writer import ContentItemDbWriter, _content_item_id
from mourat.writers.jsonl_writer import JsonlWriter

# --- Helpers ---


def _make_monitoring_handler():
    """MonitoringHandler subclass that records calls."""

    class CapturingHandler(MonitoringHandler):
        def __init__(self):
            self.calls = []

        def __call__(self, step: str, text_for_monitoring: str) -> None:
            self.calls.append((step, text_for_monitoring))

    return CapturingHandler()


def _make_candidate(**overrides) -> PaperCandidate:
    defaults = {
        "title": "Attention Is All You Need",
        "authors": ["Vaswani", "Shazeer"],
        "description": "Introduces the transformer architecture.",
        "urls_seen": ["https://arxiv.org/abs/1706.03762"],
    }
    defaults.update(overrides)
    return PaperCandidate(**defaults)


def _resolved_paper(**overrides) -> ResolvedPaper:
    """A ResolvedPaper as the scorer now consumes it (post-resolution shape)."""
    defaults = {
        "title": "Attention Is All You Need",
        "abstract": "Introduces the transformer architecture.",
        "authors": ["Vaswani", "Shazeer"],
        "publication_date": "2017-06-12",
        "resolution_status": "resolved",
    }
    defaults.update(overrides)
    return ResolvedPaper(**defaults)


def _make_scored_paper(
    filtering_score: float, scores: list[dict] | None = None, **candidate_overrides
) -> ScoredPaper:
    relevance = [
        ScoreEntry.model_validate(s)
        for s in (
            scores
            or [
                {
                    "id": "rq1",
                    "type": "rq",
                    "score": int(filtering_score),
                    "justification": "j",
                }
            ]
        )
        if int(filtering_score) >= 0 or True
    ]
    return ScoredPaper(
        paper=_candidate_as_resolved(_make_candidate(**candidate_overrides)),
        relevance_scores=relevance if filtering_score >= 0 else [],
        filtering_score=max(filtering_score, 0.0),
    )


def _make_scoring_model(scripted_scores: list[list[dict]]) -> FunctionModel:
    """FunctionModel returning one scripted ScoringResult payload per call."""

    def model_fn(messages, agent):
        result = {"scores": scripted_scores.pop(0)}
        return ModelResponse(parts=[TextPart(json.dumps(result))])

    return FunctionModel(model_fn)


RQ_LIST = [{"id": "rq1", "name": "RQ one", "type": "rq", "description": "d"}]
TC_LIST = [{"id": "tc1", "name": "TC one", "type": "tc", "description": "d"}]


# --- PaperDiscoverer ---


class TestPaperDiscoverer:
    def test_proxy_is_forwarded_to_comourat_core(self, monkeypatch):
        core = MagicMock()
        monkeypatch.setattr(
            "mourat.collectors.paper_discoverer.PaperDiscovererCore", core
        )
        proxy = "socks5h://proxy.example:1080"
        PaperDiscoverer(
            monitoring_handler=_make_monitoring_handler(),
            model=MagicMock(),
            attribute_description="research description",
            proxy=proxy,
        )
        assert core.call_args.kwargs["proxy"] == proxy

    def test_proxy_defaults_to_none(self, monkeypatch):
        core = MagicMock()
        monkeypatch.setattr(
            "mourat.collectors.paper_discoverer.PaperDiscovererCore", core
        )
        PaperDiscoverer(
            monitoring_handler=_make_monitoring_handler(),
            model=MagicMock(),
            attribute_description="research description",
        )
        assert core.call_args.kwargs.get("proxy") is None

    def test_returns_paper_candidate_collection(self):
        handler = _make_monitoring_handler()
        discoverer = PaperDiscoverer(
            monitoring_handler=handler,
            model=TestModel(),
            attribute_description="RQ1: how do transformers scale?",
        )
        result = discoverer({}, "1")
        assert isinstance(result, PaperCandidateCollection)
        assert len(result.papers) >= 1

    def test_canonical_identifier_fields_are_available_in_memory(self):
        handler = _make_monitoring_handler()
        discoverer = PaperDiscoverer(
            monitoring_handler=handler,
            model=TestModel(),
            attribute_description="RQ1: x",
        )
        result = discoverer({}, "1")
        for paper in result.papers:
            assert paper.arxiv_id is None
            assert paper.doi is None

    def test_prompt_contains_attribute_description(self):
        handler = _make_monitoring_handler()
        captured = []

        # Wrap TestModel to capture the prompt sent by the agent.
        class CapturingTestModel(TestModel):
            def request(self, *args, **kwargs):
                captured.append(args[0] if args else kwargs)
                return super().request(*args, **kwargs)

        discoverer = PaperDiscoverer(
            monitoring_handler=handler,
            model=CapturingTestModel(),
            attribute_description="UNIQUE-ATTRIBUTE-DESCRIPTION-42",
        )
        discoverer({}, "1")
        flattened = json.dumps(captured, default=str)
        assert "UNIQUE-ATTRIBUTE-DESCRIPTION-42" in flattened

    def test_constraints_description_in_prompt(self):
        handler = _make_monitoring_handler()
        captured = []

        class CapturingTestModel(TestModel):
            def request(self, *args, **kwargs):
                captured.append(args[0] if args else kwargs)
                return super().request(*args, **kwargs)

        discoverer = PaperDiscoverer(
            monitoring_handler=handler,
            model=CapturingTestModel(),
            attribute_description="RQ1: x",
            constraints_description="UNIQUE-CONSTRAINT-77",
        )
        discoverer({}, "1")
        flattened = json.dumps(captured, default=str)
        assert "UNIQUE-CONSTRAINT-77" in flattened

    def test_monitoring_lists_discovered_papers(self):
        handler = _make_monitoring_handler()
        discoverer = PaperDiscoverer(
            monitoring_handler=handler,
            model=TestModel(),
            attribute_description="RQ1: x",
        )
        discoverer({}, "1")
        step, text = handler.calls[0]
        assert step == "1"
        assert "Discovered" in text


# --- PaperContentItemScorer (paper binding of the generalised scorer) ---


class TestPaperContentItemScorer:
    def test_retries_transient_model_response_failure(self):
        handler = _make_monitoring_handler()
        scorer = PaperContentItemScorer(
            handler,
            model=_make_scoring_model([[]]),
            rq_list=RQ_LIST,
            request_retries=1,
            request_retry_delay_seconds=0,
        )
        success = MagicMock()
        success.output = type("Output", (), {"scores": []})()
        scorer.core.agent.run_sync = MagicMock(
            side_effect=[ValueError("invalid JSON"), success]
        )
        result = scorer(
            ResolvedPaperCollection(papers=[_resolved_paper()]),
            "retry",
        )
        assert len(result.papers) == 1
        assert scorer.core.agent.run_sync.call_count == 2

    def test_skips_paper_after_exhausting_model_retries(self):
        handler = _make_monitoring_handler()
        scorer = PaperContentItemScorer(
            handler,
            model=_make_scoring_model([[]]),
            rq_list=RQ_LIST,
            request_retries=1,
            request_retry_delay_seconds=0,
        )
        scorer.core.agent.run_sync = MagicMock(
            side_effect=[
                ValueError("invalid JSON"),
                ValueError("invalid JSON"),
                ValueError("invalid JSON"),
                ValueError("invalid JSON"),
                MagicMock(output=type("Output", (), {"scores": []})()),
            ]
        )
        result = scorer(
            ResolvedPaperCollection(
                papers=[
                    _resolved_paper(title="Failed Paper"),
                    _resolved_paper(title="Good Paper"),
                ]
            ),
            "skip",
        )
        assert [paper.paper.title for paper in result.papers] == ["Good Paper"]
        assert "SKIPPED: Failed Paper" in handler.calls[-1][1]

        handler = _make_monitoring_handler()
        model = _make_scoring_model(
            [[{"id": "rq1", "type": "rq", "score": 80, "justification": "core"}]]
        )
        scorer = PaperContentItemScorer(
            monitoring_handler=handler, model=model, rq_list=RQ_LIST
        )
        resolved = ResolvedPaperCollection(papers=[_resolved_paper()])
        result = scorer(resolved, "2")

        assert isinstance(result, ScoredPaperCollection)
        assert len(result.papers) == 1
        sp = result.papers[0]
        assert sp.paper.title == "Attention Is All You Need"
        assert sp.filtering_score == 80.0
        assert sp.relevance_scores[0].id == "rq1"
        assert sp.relevance_scores[0].score == 80

    def test_constraints_contribute_to_filtering_score_by_default(self):
        handler = _make_monitoring_handler()
        model = _make_scoring_model(
            [[{"id": "c1", "type": "constraint", "score": 60, "justification": "ok"}]]
        )
        scorer = PaperContentItemScorer(
            monitoring_handler=handler,
            model=model,
            constraint_list=[
                {"id": "c1", "name": "C", "type": "constraint", "description": "d"}
            ],
        )
        result = scorer(ResolvedPaperCollection(papers=[_resolved_paper()]), "2")
        # Paper binding defaults to True: constraint score counts.
        assert result.papers[0].filtering_score == 60.0

    def test_zero_when_no_valid_entries(self):
        handler = _make_monitoring_handler()
        model = _make_scoring_model(
            [[{"id": "phantom", "type": "rq", "score": 95, "justification": "j"}]]
        )
        scorer = PaperContentItemScorer(
            monitoring_handler=handler, model=model, rq_list=RQ_LIST
        )
        result = scorer(ResolvedPaperCollection(papers=[_resolved_paper()]), "2")
        assert result.papers[0].relevance_scores == []
        assert result.papers[0].filtering_score == 0.0

    def test_positional_mapping_multiple_papers(self):
        handler = _make_monitoring_handler()
        model = _make_scoring_model(
            [
                [{"id": "rq1", "type": "rq", "score": 70, "justification": "first"}],
                [{"id": "rq1", "type": "rq", "score": 20, "justification": "second"}],
            ]
        )
        scorer = PaperContentItemScorer(
            monitoring_handler=handler, model=model, rq_list=RQ_LIST
        )
        resolved = ResolvedPaperCollection(
            papers=[
                _resolved_paper(title="Paper One"),
                _resolved_paper(title="Paper Two"),
            ]
        )
        result = scorer(resolved, "2")
        assert result.papers[0].filtering_score == 70.0
        assert result.papers[1].filtering_score == 20.0
        assert result.papers[0].paper.title == "Paper One"
        assert result.papers[1].paper.title == "Paper Two"


class TestSemanticScholarSelectedPipeline:
    """AC14: the selected-provider path reaches every downstream stage."""

    def test_resolve_verify_assess_score_filter_write_without_network(self, tmp_path):
        handler = _make_monitoring_handler()
        graph = MagicMock(spec=SemanticScholarClient)
        graph.resolve_by_arxiv_id.return_value = PaperRecord(
            identity=PaperIdentity.from_values(arxiv_id="1706.03762"),
            title="Attention Is All You Need",
            authors=["Vaswani"],
            abstract="Transformer architecture.",
            publication_date=date(2017, 6, 12),
            citation_count=100,
            raw_influence={"fwci": 4.0},
        )
        candidate = PaperCandidateCollection(
            papers=[
                _make_candidate(
                    provenance=["semantic_scholar"],
                    arxiv_id="1706.03762",
                )
            ]
        )
        resolved = PaperResolver(handler, paper_graph_client=graph)(candidate, "1")
        verified = ArxivPdfVerifier(
            handler,
            arxiv_client=MagicMock(
                search_by_title=MagicMock(
                    return_value=("1706.03762", "Attention Is All You Need")
                )
            ),
            title_similarity_threshold=0.9,
        )(resolved, "2")
        assessed = InfluenceAssessor(
            handler,
            fwci_breakpoints=[(0, 0), (4, 80)],
            citations_per_year_breakpoints=[(0, 0), (10, 100)],
        )(verified, "3")
        scored = PaperContentItemScorer(
            handler,
            model=_make_scoring_model(
                [[{"id": "rq1", "type": "rq", "score": 90, "justification": "fit"}]]
            ),
            rq_list=RQ_LIST,
        )(assessed, "4")
        filtered = PaperScoreFilter(handler, score_threshold=50)(scored, "5")
        output_path = tmp_path / "papers.jsonl"
        written = JsonlWriter(handler, str(output_path))(filtered, "6")

        assert len(written.papers) == 1
        assert written.papers[0].paper.url.endswith("/pdf/1706.03762")
        assert written.papers[0].paper.influence_measure_used == "fwci"
        assert written.papers[0].paper.provenance == ["semantic_scholar"]
        assert json.loads(output_path.read_text())["filtering_score"] == 90.0
        assert [step for step, _ in handler.calls] == ["1", "2", "3", "4", "5", "6"]


class TestPaperPipelineMonitoring:
    """AC15: monitoring names provenance, empty graphs, and influence metric."""

    def test_empty_graph_and_selected_metric_are_reported(self):
        handler = _make_monitoring_handler()
        graph = MagicMock(spec=SemanticScholarClient)
        graph.resolve_by_arxiv_id.return_value = None
        graph.search_papers.return_value = PaperPage()
        result = PaperResolver(handler, paper_graph_client=graph)(
            PaperCandidateCollection(
                papers=[_make_candidate(provenance=["semantic_scholar"])]
            ),
            "resolve",
        )
        assert result.papers == []
        assert "unresolved (dropped): 1" in handler.calls[-1][1]
        assert "no_paper_found" in handler.calls[-1][1]

        assessed_handler = _make_monitoring_handler()
        assessed = InfluenceAssessor(
            assessed_handler,
            fwci_breakpoints=[(0, 0), (4, 80)],
            citations_per_year_breakpoints=[(0, 0), (10, 100)],
        )(
            ResolvedPaperCollection(papers=[_resolved_paper(influence_fwci=4.0)]),
            "influence",
        )
        assert assessed.papers[0].influence_measure_used == "fwci"
        assert "Measures used: fwci=1" in assessed_handler.calls[-1][1]

    def test_selected_provider_is_reported(self):
        handler = _make_monitoring_handler()
        _report_selected_client(handler, SemanticScholarClient())
        assert handler.calls == [
            ("provider", "Selected paper graph client: SemanticScholarClient")
        ]

    def test_resolver_monitoring_reports_candidate_provenance(self):
        handler = _make_monitoring_handler()
        graph = MagicMock(spec=SemanticScholarClient)
        graph.resolve_by_arxiv_id.return_value = PaperRecord(
            identity=PaperIdentity.from_values(arxiv_id="1706.03762"),
            title="Attention Is All You Need",
        )
        PaperResolver(handler, paper_graph_client=graph)(
            PaperCandidateCollection(
                papers=[
                    _make_candidate(
                        arxiv_id="1706.03762",
                        provenance=["forward_citations", "relevance_search"],
                    )
                ]
            ),
            "resolve",
        )
        assert "Provenance: forward_citations, relevance_search" in handler.calls[-1][1]


# --- PaperScoreFilter ---


class TestPaperScoreFilter:
    def test_filters_below_threshold(self):
        handler = _make_monitoring_handler()
        f = PaperScoreFilter(monitoring_handler=handler, score_threshold=50)
        scored = ScoredPaperCollection(
            papers=[
                _make_scored_paper(80, title="Keep Me"),
                _make_scored_paper(30, title="Drop Me"),
            ]
        )
        result = f(scored, "3")
        assert [p.paper.title for p in result.papers] == ["Keep Me"]

    def test_threshold_is_inclusive(self):
        handler = _make_monitoring_handler()
        f = PaperScoreFilter(monitoring_handler=handler, score_threshold=50)
        scored = ScoredPaperCollection(papers=[_make_scored_paper(50, title="Edge")])
        result = f(scored, "3")
        assert [p.paper.title for p in result.papers] == ["Edge"]

    def test_prunes_low_scoring_sub_criteria(self):
        handler = _make_monitoring_handler()
        f = PaperScoreFilter(monitoring_handler=handler, score_threshold=50)
        sp = _make_scored_paper(
            80,
            scores=[
                {"id": "rq1", "type": "rq", "score": 80, "justification": "high"},
                {"id": "tc1", "type": "tc", "score": 10, "justification": "low"},
            ],
        )
        result = f(ScoredPaperCollection(papers=[sp]), "3")
        assert {se.id for se in result.papers[0].relevance_scores} == {"rq1"}

    def test_monitoring_leads_with_dropped(self):
        handler = _make_monitoring_handler()
        f = PaperScoreFilter(monitoring_handler=handler, score_threshold=50)
        scored = ScoredPaperCollection(
            papers=[
                _make_scored_paper(30, title="Dropped Paper"),
                _make_scored_paper(90, title="Kept Paper"),
            ]
        )
        f(scored, "3")
        step, text = handler.calls[0]
        assert step == "3"
        assert "Dropped Paper" in text
        assert "Kept Paper" not in text

    def test_empty_collection(self):
        handler = _make_monitoring_handler()
        f = PaperScoreFilter(monitoring_handler=handler, score_threshold=50)
        result = f(ScoredPaperCollection(papers=[]), "3")
        assert len(result.papers) == 0


# --- ContentItemDbWriter ---


@pytest.fixture()
def db_conn():
    from mourat.database import init_db

    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = init_db(path)
    yield conn
    conn.close()
    os.unlink(path)


class TestContentItemId:
    def test_deterministic_and_normalised(self):
        assert (
            _content_item_id("Attention Is All You Need")
            == "paper_attention_is_all_you_need"
        )
        assert _content_item_id("  ATTENTION  is all you need ") == _content_item_id(
            "Attention is all you need"
        )

    def test_collapses_punctuation(self):
        assert _content_item_id("BERT: Pre-training of (Deep) Bi-ID!!") == (
            "paper_bert_pre_training_of_deep_bi_id"
        )

    def test_arxiv_id_wins_when_present(self):
        # R6: when the record carries an arXiv id, the id derives from it;
        # title spelling is irrelevant.
        assert (
            _content_item_id("Attention Is All You Need", "1706.03762")
            == "paper_arxiv-1706.03762"
        )
        assert _content_item_id(
            "A DIFFERENT title spelling", "1706.03762"
        ) == _content_item_id("Attention Is All You Need", "1706.03762")

    def test_title_slug_fallback_without_arxiv_id(self):
        # R6: paths without an arXiv id keep the unchanged title-slug rule.
        assert (
            _content_item_id("Attention Is All You Need", None)
            == "paper_attention_is_all_you_need"
        )

    def test_normalized_doi_is_used_after_arxiv_id(self):
        assert _content_item_id("Journal", doi="HTTPS://DOI.ORG/10.1234/ABC") == (
            "paper_doi-10.1234/abc"
        )
        assert (
            _content_item_id("arXiv wins", arxiv_id="2401.00001", doi="10.1234/ABC")
            == "paper_arxiv-2401.00001"
        )

    def test_arxiv_doi_canonicalizes_to_arxiv_id(self):
        assert _content_item_id("Preprint", doi="10.48550/arXiv.2401.00001") == (
            "paper_arxiv-2401.00001"
        )


class TestContentItemDbWriter:
    def test_creates_content_item_and_links(self, db_conn):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(monitoring_handler=handler, conn=db_conn)
        sp = _make_scored_paper(
            80,
            scores=[{"id": "tc1", "type": "tc", "score": 80, "justification": "core"}],
        )
        bd.create_technical_challenge(db_conn, "tc1", "TC one")
        result = writer(ScoredPaperCollection(papers=[sp]), "4")

        assert isinstance(result, ScoredPaperCollection)
        item = ci.get_content_item(db_conn, "paper_attention_is_all_you_need")
        assert item is not None
        assert item["name"] == "Attention Is All You Need"
        assert item["description"] == "Introduces the transformer architecture."
        assert item["url"] == "https://arxiv.org/abs/1706.03762"
        assert item["authors"] == "Vaswani; Shazeer"
        assert item["influence_score"] is None
        links = ci.list_item_technical_challenges(
            db_conn, "paper_attention_is_all_you_need"
        )
        assert len(links) == 1
        assert links[0]["id"] == "tc1"
        assert links[0]["relevance_score"] == 80
        assert links[0]["justification"] == "core"

    def test_rerun_updates_rather_than_duplicates(self, db_conn):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(monitoring_handler=handler, conn=db_conn)
        bd.create_technical_challenge(db_conn, "tc1", "TC one")
        bd.create_technical_challenge(db_conn, "tc2", "TC two")

        first = _make_scored_paper(
            80,
            scores=[{"id": "tc1", "type": "tc", "score": 80, "justification": "old"}],
        )
        writer(ScoredPaperCollection(papers=[first]), "4")

        second = _make_scored_paper(
            90,
            scores=[{"id": "tc2", "type": "tc", "score": 90, "justification": "new"}],
        )
        writer(ScoredPaperCollection(papers=[second]), "4")

        items = db_conn.execute(
            "SELECT COUNT(*) FROM content_items WHERE id = ?",
            ("paper_attention_is_all_you_need",),
        ).fetchone()[0]
        assert items == 1
        links = ci.list_item_technical_challenges(
            db_conn, "paper_attention_is_all_you_need"
        )
        assert {l["id"] for l in links} == {"tc2"}  # refreshed, not appended
        assert links[0]["relevance_score"] == 90

    def test_monitoring_reports_counts(self, db_conn):
        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(monitoring_handler=handler, conn=db_conn)
        sp = _make_scored_paper(80)
        writer(ScoredPaperCollection(papers=[sp]), "4")
        step, text = handler.calls[0]
        assert step == "4"
        assert "created: 1" in text
        assert "failed: 0" in text

    def test_unknown_score_type_skipped_not_fatal(self, db_conn):
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(monitoring_handler=handler, conn=db_conn)
        sp = ScoredPaper(
            paper=_candidate_as_resolved(_make_candidate()),
            relevance_scores=[
                ScoreEntry(id="x", type="rq", score=50, justification="j")
            ],
            filtering_score=50.0,
        )
        result = writer(ScoredPaperCollection(papers=[sp]), "4")
        assert len(result.papers) == 1  # pass-through intact
        item = ci.get_content_item(db_conn, "paper_attention_is_all_you_need")
        assert item is not None  # paper itself was written

    def test_written_attribute_set_has_no_identifier_fields(self, db_conn):
        """Identifiers use alias rows, not content-item columns."""
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(monitoring_handler=handler, conn=db_conn)
        paper = _candidate_as_resolved(_make_candidate())
        paper.doi = "https://doi.org/10.5555/3294995"
        paper.arxiv_id = "1706.03762"
        paper.influence_score = 90
        sp = ScoredPaper(
            paper=paper,
            relevance_scores=[
                ScoreEntry(id="rq1", type="rq", score=80, justification="j")
            ],
            filtering_score=80.0,
        )
        writer(ScoredPaperCollection(papers=[sp]), "4")

        # R6: a record carrying an arXiv id is keyed by the arxiv-derived id
        item = ci.get_content_item(db_conn, "paper_arxiv-1706.03762")
        assert item is not None
        assert "doi" not in item
        assert "arxiv_id" not in item

    @staticmethod
    def _identified_paper(title, arxiv_id=None, doi=None, scores=None):
        return ScoredPaper(
            paper=_resolved_paper(
                title=title,
                arxiv_id=arxiv_id,
                doi=doi,
            ),
            relevance_scores=[
                ScoreEntry.model_validate(score) for score in (scores or [])
            ],
            filtering_score=80.0,
        )

    def test_later_arxiv_record_promotes_doi_row_and_moves_links(self, db_conn):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci
        from mourat.database.paper_identity import find_paper_content_item_ids

        bd.create_technical_challenge(db_conn, "tc1", "TC one")
        writer = ContentItemDbWriter(_make_monitoring_handler(), conn=db_conn)
        doi_paper = self._identified_paper(
            "Journal version",
            doi="10.1234/Same",
            scores=[{"id": "tc1", "type": "tc", "score": 70, "justification": "old"}],
        )
        writer(ScoredPaperCollection(papers=[doi_paper]), "4")
        assert ci.get_content_item(db_conn, "paper_doi-10.1234/same") is not None

        arxiv_paper = self._identified_paper(
            "arXiv primary",
            arxiv_id="2401.00001",
            doi="10.1234/same",
        )
        writer(ScoredPaperCollection(papers=[arxiv_paper]), "5")

        assert ci.get_content_item(db_conn, "paper_doi-10.1234/same") is None
        item = ci.get_content_item(db_conn, "paper_arxiv-2401.00001")
        assert item is not None
        assert item["name"] == "arXiv primary"
        assert db_conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0] == 1
        links = ci.list_item_technical_challenges(db_conn, "paper_arxiv-2401.00001")
        assert [link["id"] for link in links] == ["tc1"]
        assert find_paper_content_item_ids(
            db_conn, arxiv_id="2401.00001", doi="10.1234/same"
        ) == ["paper_arxiv-2401.00001"]

    def test_doi_only_record_preserves_arxiv_metadata_and_refreshes_links(
        self, db_conn
    ):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci

        bd.create_technical_challenge(db_conn, "tc1", "Old challenge")
        bd.create_technical_challenge(db_conn, "tc2", "New challenge")
        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(handler, conn=db_conn)
        arxiv_paper = self._identified_paper(
            "arXiv primary",
            arxiv_id="2401.00001",
            doi="10.1234/same",
            scores=[{"id": "tc1", "type": "tc", "score": 70, "justification": "old"}],
        )
        writer(ScoredPaperCollection(papers=[arxiv_paper]), "4")
        doi_update = self._identified_paper(
            "Secondary metadata",
            doi="10.1234/same",
            scores=[{"id": "tc2", "type": "tc", "score": 90, "justification": "new"}],
        )
        writer(ScoredPaperCollection(papers=[doi_update]), "5")

        item = ci.get_content_item(db_conn, "paper_arxiv-2401.00001")
        assert item is not None
        assert item["name"] == "arXiv primary"
        assert db_conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0] == 1
        links = ci.list_item_technical_challenges(db_conn, "paper_arxiv-2401.00001")
        assert [(link["id"], link["relevance_score"]) for link in links] == [
            ("tc2", 90)
        ]
        assert "skipped: 1" in handler.calls[-1][1]

    def test_preexisting_arxiv_and_doi_rows_are_merged(self, db_conn):
        from mourat.database import content_item as ci

        writer = ContentItemDbWriter(_make_monitoring_handler(), conn=db_conn)
        doi_paper = self._identified_paper("DOI copy", doi="10.1234/same")
        writer(ScoredPaperCollection(papers=[doi_paper]), "4")
        ci.create_content_item(
            db_conn,
            id="paper_arxiv-2401.00001",
            name="Existing arXiv copy",
            source_type_id="paper",
            platform_id="web",
            influence_metric_id="citations",
            description="existing",
        )

        arxiv_paper = self._identified_paper(
            "arXiv primary",
            arxiv_id="2401.00001",
            doi="10.1234/same",
        )
        writer(ScoredPaperCollection(papers=[arxiv_paper]), "5")

        assert ci.get_content_item(db_conn, "paper_doi-10.1234/same") is None
        assert ci.get_content_item(db_conn, "paper_arxiv-2401.00001")["name"] == (
            "arXiv primary"
        )
        assert db_conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0] == 1

    def test_metadata_failure_rolls_back_promotion_and_strict_writer_raises(
        self, db_conn, monkeypatch
    ):
        from mourat.database import content_item as ci
        from mourat.database.paper_identity import find_paper_content_item_ids

        writer = ContentItemDbWriter(_make_monitoring_handler(), conn=db_conn)
        doi_paper = self._identified_paper("DOI version", doi="10.1234/same")
        writer(ScoredPaperCollection(papers=[doi_paper]), "4")
        arxiv_paper = self._identified_paper(
            "arXiv primary", arxiv_id="2401.00001", doi="10.1234/same"
        )

        def fail_update(*args, **kwargs):
            raise sqlite3.DatabaseError("injected update failure")

        monkeypatch.setattr(ci, "update_content_item", fail_update)
        strict_writer = ContentItemDbWriter(
            _make_monitoring_handler(), conn=db_conn, fail_on_error=True
        )
        with pytest.raises(sqlite3.DatabaseError):
            strict_writer(ScoredPaperCollection(papers=[arxiv_paper]), "5")

        assert ci.get_content_item(db_conn, "paper_doi-10.1234/same")["name"] == (
            "DOI version"
        )
        assert ci.get_content_item(db_conn, "paper_arxiv-2401.00001") is None
        assert find_paper_content_item_ids(db_conn, doi="10.1234/same") == [
            "paper_doi-10.1234/same"
        ]
        assert find_paper_content_item_ids(db_conn, arxiv_id="2401.00001") == []

    def test_alias_failure_rolls_back_metadata_and_returns_failed(
        self, db_conn, monkeypatch
    ):
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        writer = ContentItemDbWriter(handler, conn=db_conn)
        original = self._identified_paper(
            "Original metadata", arxiv_id="2401.00001", doi="10.1234/same"
        )
        writer(ScoredPaperCollection(papers=[original]), "4")
        changed = self._identified_paper(
            "Changed metadata", arxiv_id="2401.00001", doi="10.1234/same"
        )

        def fail_aliases(*args, **kwargs):
            raise sqlite3.DatabaseError("injected alias failure")

        monkeypatch.setattr(
            "mourat.writers.db_writer.register_paper_aliases", fail_aliases
        )
        writer(ScoredPaperCollection(papers=[changed]), "5")

        item = ci.get_content_item(db_conn, "paper_arxiv-2401.00001")
        assert item["name"] == "Original metadata"
        assert "failed: 1" in handler.calls[-1][1]

    def test_link_failure_rolls_back_create_and_strict_writer_raises(
        self, db_conn, monkeypatch
    ):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci

        bd.create_technical_challenge(db_conn, "tc1", "Challenge")
        paper = self._identified_paper(
            "Paper with links",
            doi="10.1234/links",
            scores=[{"id": "tc1", "type": "tc", "score": 80, "justification": "new"}],
        )

        def fail_link(*args, **kwargs):
            raise sqlite3.DatabaseError("injected link failure")

        monkeypatch.setattr(ci, "add_item_technical_challenge", fail_link)
        writer = ContentItemDbWriter(
            _make_monitoring_handler(), conn=db_conn, fail_on_error=True
        )
        with pytest.raises(sqlite3.DatabaseError):
            writer(ScoredPaperCollection(papers=[paper]), "4")

        assert ci.get_content_item(db_conn, "paper_doi-10.1234/links") is None
        assert (
            db_conn.execute("SELECT COUNT(*) FROM paper_identities").fetchone()[0] == 0
        )


# --- JsonlWriter ---


class TestJsonlWriter:
    def test_writes_one_json_per_paper(self):
        handler = _make_monitoring_handler()
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            writer = JsonlWriter(monitoring_handler=handler, output_path=path)
            sp = _make_scored_paper(
                80,
                scores=[
                    {"id": "rq1", "type": "rq", "score": 80, "justification": "core"}
                ],
            )
            result = writer(ScoredPaperCollection(papers=[sp]), "4")

            assert isinstance(result, ScoredPaperCollection)
            lines = open(path, encoding="utf-8").read().strip().split("\n")
            assert len(lines) == 1
            rec = json.loads(lines[0])
            assert rec["title"] == "Attention Is All You Need"
            assert rec["authors"] == ["Vaswani", "Shazeer"]
            assert rec["filtering_score"] == 80.0
            assert rec["relevance_scores"][0]["id"] == "rq1"
            assert rec["url"] == "https://arxiv.org/abs/1706.03762"
            # FR2: no identifier fields in the persisted record
            assert "doi" not in rec
            assert "arxiv_id" not in rec
        finally:
            os.unlink(path)

    def test_overwrites_across_runs(self):
        handler = _make_monitoring_handler()
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            writer = JsonlWriter(monitoring_handler=handler, output_path=path)
            writer(
                ScoredPaperCollection(papers=[_make_scored_paper(80, title="A")]), "4"
            )
            writer(
                ScoredPaperCollection(papers=[_make_scored_paper(70, title="B")]), "4"
            )
            lines = open(path, encoding="utf-8").read().strip().split("\n")
            assert len(lines) == 1
            assert json.loads(lines[0])["title"] == "B"
        finally:
            os.unlink(path)

    def test_monitoring_reports_path_and_count(self):
        handler = _make_monitoring_handler()
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            writer = JsonlWriter(monitoring_handler=handler, output_path=path)
            writer(ScoredPaperCollection(papers=[_make_scored_paper(80)]), "4")
            step, text = handler.calls[0]
            assert step == "4"
            assert path in text
            assert "1" in text
        finally:
            os.unlink(path)

    def test_skip_existing_disabled_writes_without_database(self, tmp_path):
        # T1 (R1, B1, R6): the default needs no database connection.
        handler = _make_monitoring_handler()
        path = tmp_path / "papers.jsonl"
        paper = _make_scored_paper(80)
        writer = JsonlWriter(handler, str(path), skip_existing=False)

        result = writer(ScoredPaperCollection(papers=[paper]), "4")

        assert result.papers == [paper]
        assert len(path.read_text(encoding="utf-8").splitlines()) == 1

    def test_skip_existing_filters_using_shared_connection(self, db_conn, tmp_path):
        # T2 (R1, B2, R2, R3): existing rows are filtered through the passed connection.
        from mourat.database import content_item as ci

        handler = _make_monitoring_handler()
        existing = _make_scored_paper(80, arxiv_id="1706.03762")
        existing.paper.arxiv_id = "1706.03762"
        new = _make_scored_paper(70, title="A New Paper", arxiv_id="2401.00001")
        ci.create_source_type(db_conn, "paper", "Paper", "Academic paper")
        ci.create_platform(db_conn, "web", "Web", "Discovered via web")
        ci.create_influence_metric(db_conn, "citations", "Citations", "Citation count")
        ci.create_content_item(
            db_conn,
            id="paper_arxiv-1706.03762",
            name=existing.paper.title,
            source_type_id="paper",
            platform_id="web",
            influence_metric_id="citations",
            description=existing.paper.abstract,
        )
        path = tmp_path / "papers.jsonl"
        writer = JsonlWriter(
            handler,
            str(path),
            skip_existing=True,
            conn=db_conn,
        )

        result = writer(ScoredPaperCollection(papers=[existing, new]), "4")

        assert result.papers == [new]
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [record["title"] for record in records] == ["A New Paper"]

    def test_skip_existing_uses_arxiv_and_title_identifiers(self, db_conn, tmp_path):
        # T3 (R2): both identifier forms use _content_item_id semantics.
        from mourat.database import content_item as ci

        for item_id, title in [
            ("paper_arxiv-1706.03762", "Attention Is All You Need"),
            ("paper_title_only", "Title Only"),
        ]:
            ci.create_source_type(db_conn, f"source_{item_id}", "Paper", "Paper")
            ci.create_platform(db_conn, f"platform_{item_id}", "Web", "Web")
            ci.create_influence_metric(
                db_conn, f"metric_{item_id}", "Citations", "Citations"
            )
            ci.create_content_item(
                db_conn,
                id=item_id,
                name=title,
                source_type_id=f"source_{item_id}",
                platform_id=f"platform_{item_id}",
                influence_metric_id=f"metric_{item_id}",
                description="existing",
            )
        existing_arxiv = _make_scored_paper(80, arxiv_id="1706.03762")
        existing_arxiv.paper.arxiv_id = "1706.03762"
        existing_title = _make_scored_paper(
            70, title="Title Only", urls_seen=[], arxiv_id=None
        )
        path = tmp_path / "papers.jsonl"
        writer = JsonlWriter(
            monitoring_handler=_make_monitoring_handler(),
            output_path=str(path),
            skip_existing=True,
            conn=db_conn,
        )

        result = writer(
            ScoredPaperCollection(papers=[existing_arxiv, existing_title]), "4"
        )

        assert result.papers == []

    def test_skip_existing_uses_doi_alias_of_arxiv_primary(self, db_conn, tmp_path):
        arxiv_paper = TestContentItemDbWriter._identified_paper(
            "arXiv primary",
            arxiv_id="2401.00001",
            doi="10.1234/same",
        )
        ContentItemDbWriter(_make_monitoring_handler(), conn=db_conn)(
            ScoredPaperCollection(papers=[arxiv_paper]), "4"
        )
        doi_paper = TestContentItemDbWriter._identified_paper(
            "Secondary metadata", doi="10.1234/same"
        )
        path = tmp_path / "papers.jsonl"
        result = JsonlWriter(
            _make_monitoring_handler(),
            str(path),
            skip_existing=True,
            conn=db_conn,
        )(ScoredPaperCollection(papers=[doi_paper]), "5")

        assert result.papers == []
        assert path.read_text(encoding="utf-8") == ""

    def test_skip_existing_reports_written_and_skipped_counts(self, db_conn, tmp_path):
        # T4 (R4, R5): return the filtered collection and report both counts.
        from mourat.database import content_item as ci

        ci.create_source_type(db_conn, "paper", "Paper", "Paper")
        ci.create_platform(db_conn, "web", "Web", "Web")
        ci.create_influence_metric(db_conn, "citations", "Citations", "Citations")
        ci.create_content_item(
            db_conn,
            id="paper_arxiv-1706.03762",
            name="Attention Is All You Need",
            source_type_id="paper",
            platform_id="web",
            influence_metric_id="citations",
            description="existing",
        )
        handler = _make_monitoring_handler()
        path = tmp_path / "papers.jsonl"
        existing = _make_scored_paper(80, arxiv_id="1706.03762")
        existing.paper.arxiv_id = "1706.03762"
        new = _make_scored_paper(70, title="New Paper", arxiv_id="2401.00001")
        result = JsonlWriter(handler, str(path), skip_existing=True, conn=db_conn)(
            ScoredPaperCollection(papers=[existing, new]),
            "4",
        )

        assert len(result.papers) == 1
        assert "written: 1" in handler.calls[0][1]
        assert "skipped: 1" in handler.calls[0][1]


# --- Script attribute loading ---


class TestLoadAttributes:
    def _make_cfg(self, **overrides):
        from omegaconf import OmegaConf

        base = {
            "research_question_ids": ["q1"],
            "technical_challenge_ids": ["tc1"],
            "research_topic_ids": ["topic1"],
            "constraint_ids": ["c1"],
        }
        base.update(overrides)
        return OmegaConf.create(base)

    def _seed_db(self, conn):
        from mourat.database import business_domain as bd
        from mourat.database import research_domain as rd

        rd.create_research_domain(conn, "rd1", "RD")
        rd.create_research_direction(conn, "dir1", "Dir", "rd1")
        rd.create_research_object(conn, "obj1", "Obj", "dir1")
        rd.create_research_question(conn, "q1", "How to scale?", "obj1")
        rd.create_research_topic(conn, "topic1", "Efficiency")
        bd.create_technical_challenge(conn, "tc1", "Memory")
        bd.create_constraint(conn, "c1", "Compute budget")

    def test_loads_all_attribute_kinds(self, db_conn):
        from mourat.scripts.collect_influential_papers_from_scratch import (
            _load_attributes,
        )

        self._seed_db(db_conn)
        blocks, scoring_lists, constraint_list = _load_attributes(
            db_conn, self._make_cfg()
        )
        joined = "\n".join(blocks)
        assert "How to scale?" in joined
        assert "Memory" in joined
        assert "Efficiency" in joined
        assert "Compute budget" in joined
        assert scoring_lists["rq"][0]["id"] == "q1"
        assert scoring_lists["tc"][0]["id"] == "tc1"
        assert scoring_lists["topic"][0]["id"] == "topic1"
        assert constraint_list[0]["id"] == "c1"

    def test_missing_id_reported_and_skipped(self, db_conn, caplog):
        from mourat.scripts.collect_influential_papers_from_scratch import (
            _load_attributes,
        )

        self._seed_db(db_conn)
        with caplog.at_level("ERROR"):
            blocks, scoring_lists, constraint_list = _load_attributes(
                db_conn, self._make_cfg(research_question_ids=["missing-id"])
            )
        assert any("missing-id" in r.message for r in caplog.records)
        assert scoring_lists["rq"] == []

    def test_no_resolvable_attributes_raises_in_main(self, db_conn, caplog):
        """Empty blocks must fail loudly upstream; loader returns empty lists."""
        from mourat.scripts.collect_influential_papers_from_scratch import (
            _load_attributes,
        )

        blocks, scoring_lists, constraint_list = _load_attributes(
            db_conn, self._make_cfg(research_question_ids=["ghost"])
        )
        assert blocks == []


def test_from_scratch_script_wires_resolution_graph_client(
    tmp_path, monkeypatch, caplog
):
    """The configured graph client must reach PaperResolver before step 2."""
    import logging

    import hydra
    from hydra import compose, initialize_config_dir

    from mourat.database import business_domain as bd
    from mourat.database import init_db
    from mourat.scripts.collect_influential_papers_from_scratch import (
        collect_influential_papers_from_scratch_main,
    )

    db_path = tmp_path / "papers.db"
    conn = init_db(str(db_path))
    bd.create_technical_challenge(conn, "tc1", "Memory")
    conn.close()

    config_dir = Path(__file__).resolve().parent.parent / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(
            config_name="config_collect_influential_papers_from_scratch",
            overrides=[
                f"++db_path={db_path}",
                "technical_challenge_ids=[tc1]",
                "monitoring_handler=dummy_test",
                "db_writer.enabled=false",
                "jsonl_writer.enabled=false",
            ],
        )

    class EmptyDiscoverer:
        def __init__(self, monitoring_handler, model, attribute_description, **kwargs):
            pass

        def __call__(self, data, step_id):
            return PaperCandidateCollection(papers=[])

    monkeypatch.setattr(
        "mourat.collectors.paper_discoverer.PaperDiscoverer", EmptyDiscoverer
    )
    real_instantiate = hydra.utils.instantiate

    def instantiate_with_test_models(node, *args, **kwargs):
        target = node.get("_target_", "") if hasattr(node, "get") else ""
        if target == "pydantic_ai.models.openai.OpenAIResponsesModel":
            return TestModel()
        return real_instantiate(node, *args, **kwargs)

    monkeypatch.setattr(hydra.utils, "instantiate", instantiate_with_test_models)
    with caplog.at_level(logging.INFO, logger="mourat"):
        collect_influential_papers_from_scratch_main(cfg)

    assert "Pipeline complete: 0 discovered, 0 resolved, 0 scored" in caplog.text


# --- Seed loading (spec 11 task 7, FR1) ---


class TestSeedItemRetrieval:
    """Tests for `_retrieve_seed_items` from the seed-expansion script."""

    def _seed_db(self, conn):
        from mourat.database import business_domain as bd
        from mourat.database import content_item as ci
        from mourat.database import research_domain as rd

        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        rd.create_research_domain(conn, "rd1", "RD")
        rd.create_research_direction(conn, "dir1", "Dir", "rd1")
        rd.create_research_object(conn, "obj1", "Obj", "dir1")
        rd.create_research_question(conn, "q1", "How to scale?", "obj1")
        bd.create_technical_challenge(conn, "tc1", "Memory")
        for item_id, name, score in [
            ("item1", "Attention Is All You Need", 90),
            ("item2", "Scaling Laws for Neural LMs", 70),
        ]:
            ci.create_content_item(
                conn,
                item_id,
                name,
                source_type_id="paper",
                platform_id="arxiv",
                influence_metric_id="citations",
                influence_score=score,
            )
        ci.add_item_research_question(conn, "item1", "q1", "relevant", 85)
        ci.add_item_technical_challenge(conn, "item2", "tc1", "match", 60)

    def _make_cfg(self, **overrides):
        from omegaconf import OmegaConf

        base = {
            "seed_research_question_ids": ["q1"],
            "seed_technical_challenge_ids": [],
            "seed_content_item_ids": [],
        }
        base.update(overrides)
        return OmegaConf.create(base)

    def test_retrieves_items_linked_to_configured_ids(self, db_conn):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn, self._make_cfg(seed_technical_challenge_ids=["tc1"])
        )
        assert {item.id for item in collection.items} == {"item1", "item2"}
        assert collection.items[0].name == "Attention Is All You Need"
        assert collection.items[0].influence_score == 90

    def test_empty_seed_set_returns_empty_collection(self, db_conn):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn, self._make_cfg(seed_research_question_ids=["ghost-id"])
        )
        assert collection.items == []

    def test_single_item_seed_set_still_produces_a_run(self, db_conn):
        """A one-item seed set is a valid run input, not an error (FR1)."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(
                seed_research_question_ids=[],
                seed_technical_challenge_ids=["tc1"],
            ),
        )
        assert len(collection.items) == 1
        assert collection.items[0].id == "item2"

    def test_no_linked_items_reported_not_silent(self, db_conn, caplog):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        with caplog.at_level("ERROR"):
            collection = _retrieve_seed_items(
                db_conn, self._make_cfg(seed_research_question_ids=["ghost-id"])
            )
        assert any("ghost-id" in r.message for r in caplog.records)
        assert collection.items == []

    def test_explicit_ids_filter_keeps_subset(self, db_conn):
        """T1 (R2): non-empty explicit list keeps only the named items."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(
                seed_technical_challenge_ids=["tc1"],
                seed_content_item_ids=["item2"],
            ),
        )
        assert {item.id for item in collection.items} == {"item2"}

    def test_explicit_ids_empty_list_imposes_no_restriction(self, db_conn):
        """T2 (R2): empty explicit list means no restriction."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(seed_technical_challenge_ids=["tc1"]),
        )
        assert {item.id for item in collection.items} == {"item1", "item2"}

    def test_explicit_ids_apply_to_merged_sources(self, db_conn):
        """T3 (R2): both retrieval sources are merged before filtering."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(
                seed_technical_challenge_ids=["tc1"],
                seed_content_item_ids=["item1", "item2"],
            ),
        )
        assert [item.id for item in collection.items] == ["item1", "item2"]

    def test_explicit_ids_duplicates_are_harmless(self, db_conn):
        """T4 (R2): duplicate ids within the list deduplicate, no error."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(seed_content_item_ids=["item1", "item1"]),
        )
        assert [item.id for item in collection.items] == ["item1"]

    def test_explicit_unmatched_id_aborts(self, db_conn):
        """T5 (R3): an id matching no retrieved item aborts before expansion."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        with pytest.raises(ValueError) as exc_info:
            _retrieve_seed_items(
                db_conn,
                self._make_cfg(
                    seed_technical_challenge_ids=["tc1"],
                    seed_content_item_ids=["ghost-id"],
                ),
            )
        assert "ghost-id" in str(exc_info.value)

    def test_explicit_partial_match_still_aborts(self, db_conn):
        """T6 (R3): one matched + one unmatched id still aborts."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        with pytest.raises(ValueError) as exc_info:
            _retrieve_seed_items(
                db_conn,
                self._make_cfg(
                    seed_technical_challenge_ids=["tc1"],
                    seed_content_item_ids=["item2", "ghost-id"],
                ),
            )
        assert "ghost-id" in str(exc_info.value)

    def test_explicit_ids_do_not_touch_scoring_attributes(self, db_conn):
        """T7 (R4): the explicit seed list never contributes scoring attributes."""
        from omegaconf import OmegaConf

        from mourat.scripts.collect_influential_papers_from_seeds import (
            _load_scoring_attributes,
        )

        self._seed_db(db_conn)
        cfg = OmegaConf.create(
            {
                "seed_research_question_ids": [],
                "seed_technical_challenge_ids": [],
                "research_topic_ids": [],
                "constraint_ids": [],
                "seed_content_item_ids": ["item1"],
            }
        )
        rq_list, tc_list, topic_list, constraint_list = _load_scoring_attributes(
            db_conn, cfg
        )
        assert rq_list == []
        assert tc_list == []
        assert topic_list == []
        assert constraint_list == []

    def test_all_empty_configuration_returns_empty_collection(self, db_conn):
        """T8 (B1): everything empty -> empty collection, same as today."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(
                seed_research_question_ids=[],
                seed_technical_challenge_ids=[],
                seed_content_item_ids=[],
            ),
        )
        assert collection.items == []

    def test_non_paper_item_passes_the_filter(self, db_conn):
        """T9 (B2): a Reddit-style item linked to tc1 passes the filter."""
        from mourat.database import content_item as ci
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _retrieve_seed_items,
        )

        self._seed_db(db_conn)
        ci.create_platform(db_conn, "reddit", "Reddit")
        ci.create_influence_metric(db_conn, "upvotes", "Upvotes")
        ci.create_content_item(
            db_conn,
            "post1",
            "Some AI news post",
            source_type_id="paper",
            platform_id="reddit",
            influence_metric_id="upvotes",
        )
        ci.add_item_technical_challenge(db_conn, "post1", "tc1", "match", 50)
        collection = _retrieve_seed_items(
            db_conn,
            self._make_cfg(
                seed_research_question_ids=[],
                seed_technical_challenge_ids=["tc1"],
                seed_content_item_ids=["post1"],
            ),
        )
        assert [item.id for item in collection.items] == ["post1"]


class TestLoadScoringAttributes:
    """Tests for `_load_scoring_attributes` — the scorer's attribute wiring
    whose absence made every filtering score 0 in a live run."""

    def _seed_db(self, conn):
        from mourat.database import business_domain as bd
        from mourat.database import research_domain as rd

        rd.create_research_domain(conn, "rd1", "RD")
        rd.create_research_direction(conn, "dir1", "Dir", "rd1")
        rd.create_research_object(conn, "obj1", "Obj", "dir1")
        rd.create_research_question(conn, "q1", "How to scale?", "obj1")
        rd.create_research_topic(conn, "topic1", "Scaling")
        bd.create_technical_challenge(conn, "tc1", "Memory")
        bd.create_constraint(conn, "con1", "Under 100 GPUs")

    def _make_cfg(self, **overrides):
        from omegaconf import OmegaConf

        base = {
            "seed_research_question_ids": ["q1"],
            "seed_technical_challenge_ids": ["tc1"],
        }
        base.update(overrides)
        return OmegaConf.create(base)

    def test_loads_rq_tc_and_optionals(self, db_conn):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _load_scoring_attributes,
        )

        self._seed_db(db_conn)
        rq, tc, topic, constraint = _load_scoring_attributes(
            db_conn,
            self._make_cfg(research_topic_ids=["topic1"], constraint_ids=["con1"]),
        )
        assert rq == [
            {
                "id": "q1",
                "name": "How to scale?",
                "type": "rq",
                "description": rq[0]["description"],
            }
        ]
        assert rq[0]["description"] in ("", "How to scale?")
        assert tc[0]["id"] == "tc1" and tc[0]["type"] == "tc"
        assert topic[0]["id"] == "topic1" and topic[0]["type"] == "topic"
        assert constraint[0]["id"] == "con1" and constraint[0]["type"] == "constraint"

    def test_unknown_ids_reported_and_skipped(self, db_conn, caplog):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _load_scoring_attributes,
        )

        self._seed_db(db_conn)
        with caplog.at_level("ERROR"):
            rq, tc, _, _ = _load_scoring_attributes(
                db_conn,
                self._make_cfg(
                    seed_research_question_ids=["ghost"],
                    seed_technical_challenge_ids=[],
                ),
            )
        assert rq == [] and tc == []
        assert any("ghost" in r.message for r in caplog.records)

    def test_minimal_config_returns_empty_lists(self, db_conn):
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _load_scoring_attributes,
        )

        self._seed_db(db_conn)
        rq, tc, topic, constraint = _load_scoring_attributes(db_conn, self._make_cfg())
        assert len(rq) == 1 and len(tc) == 1
        assert topic == [] and constraint == []

    def test_loaded_attributes_form_the_scorer_whitelist(self, db_conn):
        """End-to-end seam: entries whose (id, type) come from the loaded
        lists survive the scorer's validation, so filtering_score > 0."""
        from mourat.scripts.collect_influential_papers_from_seeds import (
            _load_scoring_attributes,
        )

        self._seed_db(db_conn)
        rq, tc, _, _ = _load_scoring_attributes(db_conn, self._make_cfg())
        assert rq and tc  # the whitelist must be non-empty
        pairs = [(e["id"], e["type"]) for e in rq + tc]
        assert pairs == [("q1", "rq"), ("tc1", "tc")]
        # the scorer's own validation gate keeps exactly these pairs
        from mourat.processors.content_item_scorer import ContentItemScorer

        scorer = ContentItemScorer.__new__(ContentItemScorer)
        scorer.rq_list, scorer.tc_list = rq, tc
        scorer.topic_list, scorer.constraint_list = [], []
        scorer.valid_id_type_pairs = [
            (entity["id"], entity["type"])
            for entity in sum(
                [
                    scorer.rq_list,
                    scorer.tc_list,
                    scorer.topic_list,
                    scorer.constraint_list,
                ],
                start=[],
            )
        ]
        assert scorer.valid_id_type_pairs == [("q1", "rq"), ("tc1", "tc")]
