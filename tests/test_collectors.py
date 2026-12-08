"""Unit tests for collector modules with mocked HTTP responses."""

import datetime
import itertools
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
from comourat.clients.openalex import OpenAlexClient
from comourat.clients.paper_graph import PaperIdentity, PaperPage, PaperRecord

from mourat.collectors.arxiv import ArxivPaperCollector
from mourat.collectors.seed_expander import SeedExpander
from mourat.collectors.semantic_scholar import SemanticScholarPaperCollector
from mourat.data_models import (
    PaperCandidateCollection,
    PaperInfoCollection,
    Seed,
    SeedCollection,
)
from mourat.monitoring import MonitoringHandler

# --- Helpers ---


def _make_monitoring_handler():
    """Create a MonitoringHandler subclass that does nothing."""

    class DummyHandler(MonitoringHandler):
        def __init__(self):
            pass

        def __call__(self, step: str, text_for_monitoring: str) -> None:
            pass

    return DummyHandler()


SAMPLE_ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Test Paper One</title>
    <link href="http://arxiv.org/abs/2401.00001"/>
    <description>arXiv:2401.00001v1 [cs.AI] Test Paper One
Abstract: Abstract of paper one</description>
    <author><name>J. Smith</name></author>
    <published>2024-01-15T00:00:00Z</published>
  </entry>
  <entry>
    <title>Test Paper Two</title>
    <link href="http://arxiv.org/abs/2401.00002"/>
    <description>arXiv:2401.00002v1 [cs.AI] Test Paper Two
Abstract: Abstract of paper two</description>
    <author><name>A. Doe</name></author>
    <published>2024-01-16T00:00:00Z</published>
  </entry>
</feed>
"""


class TestArxivPaperCollector:
    """Tests for ArxivPaperCollector newest mode."""

    @staticmethod
    def _entry(index, announce_type=None):
        return SimpleNamespace(
            title=f"Test Paper {index}",
            link=f"https://arxiv.org/abs/2401.{index:05d}",
            description=f"arXiv:2401.{index:05d}v1 [cs.AI] Test Paper {index}\nAbstract: Abstract {index}",
            authors=[{"name": "J. Smith"}],
            arxiv_announce_type=announce_type,
        )

    def test_newest_mode_parses_feed(self):
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        mock_response.text = SAMPLE_ARXIV_FEED
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = ArxivPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )

        result = collector(None, "test")  # T1

        assert isinstance(result, PaperCandidateCollection)
        assert len(result.papers) == 2
        first = result.papers[0]
        assert first.title == "Test Paper One"
        assert first.description == "Abstract of paper one"  # abstract -> description
        assert first.urls_seen == ["http://arxiv.org/abs/2401.00001"]
        assert first.arxiv_id == "2401.00001"
        assert first.authors == ["Smith"]
        # the feed carries no per-item date; publication_date stays None
        # until the affiliation fetcher sets it from the Atom API
        assert first.publication_date is None
        assert first.announce_type is None  # sample feed has no Announce Type
        assert result.papers[1].title == "Test Paper Two"

    @pytest.mark.parametrize(
        "announce_type", ["new", "replace", "cross", "replace-cross"]
    )
    def test_structured_announce_type_is_parsed(self, announce_type):
        feed = """<?xml version="1.0"?>
<rss xmlns:arxiv="http://arxiv.org/schemas/atom"
     xmlns:dc="http://purl.org/dc/elements/1.1/" version="2.0">
  <channel>
    <item>
      <title>Test Paper</title>
      <link>https://arxiv.org/abs/2401.00001v1</link>
      <description>arXiv:2401.00001v1 [cs.AI] Test Paper\nAnnounce Type: replace\nAbstract: Abstract text</description>
      <arxiv:announce_type>{announce_type}</arxiv:announce_type>
      <dc:creator>J. Smith</dc:creator>
    </item>
  </channel>
</rss>
"""
        feed = feed.replace("{announce_type}", announce_type)
        mock_handler = MagicMock()
        mock_response = MagicMock(text=feed)
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = ArxivPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )
        result = collector(None, "test")

        assert result.papers[0].announce_type == announce_type

    @patch("mourat.collectors.arxiv.feedparser.parse")
    def test_newest_mode_filters_non_new_by_default(self, parse_feed, caplog):
        entries = [
            self._entry(1, "new"),
            self._entry(2, "replace"),
            self._entry(3, "cross"),
            self._entry(4, "replace-cross"),
            self._entry(5),
            self._entry(6, "other"),
        ]
        parse_feed.return_value = SimpleNamespace(entries=entries)
        handler = MagicMock()
        client = MagicMock()
        client.get.return_value = MagicMock(text="feed")
        collector = ArxivPaperCollector(
            monitoring_handler=handler,
            http_client=client,
            api_url="http://example.com/feed",
            mode="newest",
        )

        with caplog.at_level(logging.INFO, logger="mourat.collectors.arxiv"):
            result = collector(None, "test")

        assert [paper.announce_type for paper in result.papers] == ["new"]
        monitor_text = handler.call_args.kwargs["text_for_monitoring"]
        assert "collected 6" in monitor_text.lower()
        assert "kept 1" in monitor_text.lower()
        assert "excluded 5" in monitor_text.lower()
        assert any(
            "collected 6 papers" in record.message.lower()
            and "kept 1" in record.message.lower()
            and "excluded 5" in record.message.lower()
            for record in caplog.records
        )

    @patch("mourat.collectors.arxiv.feedparser.parse")
    def test_newest_mode_keeps_all_when_filter_disabled(self, parse_feed):
        announce_types = ["new", "replace", "cross", "replace-cross", None, "other"]
        entries = [
            self._entry(index, announce_type)
            for index, announce_type in enumerate(announce_types, 1)
        ]
        parse_feed.return_value = SimpleNamespace(entries=entries)
        client = MagicMock()
        client.get.return_value = MagicMock(text="feed")
        collector = ArxivPaperCollector(
            monitoring_handler=MagicMock(),
            http_client=client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )

        result = collector(None, "test")

        assert [paper.announce_type for paper in result.papers] == announce_types

    @patch("mourat.collectors.arxiv.feedparser.parse")
    def test_most_relevant_mode_ignores_new_only_option(self, parse_feed):
        parse_feed.return_value = SimpleNamespace(
            entries=[self._entry(1, "new"), self._entry(2, "replace")]
        )
        client = MagicMock()
        client.get.return_value = MagicMock(text="feed")
        collector = ArxivPaperCollector(
            monitoring_handler=MagicMock(),
            http_client=client,
            api_url="http://example.com/feed",
            mode="most_relevant",
            start_date="2024-01-01",
            only_new_submissions=True,
        )

        result = collector(None, "test")

        assert len(result.papers) == 2

    def test_version_suffix_stripped_from_arxiv_id(self):
        # T2: link carrying a version suffix yields the base id
        feed = SAMPLE_ARXIV_FEED.replace(
            "http://arxiv.org/abs/2401.00001", "http://arxiv.org/abs/2401.00001v2"
        )
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        mock_response.text = feed
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = ArxivPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )
        result = collector(None, "test")
        assert result.papers[0].arxiv_id == "2401.00001"

    def test_announce_type_parsed(self):
        # update entries carry "Announce Type: replace" in the description
        feed = SAMPLE_ARXIV_FEED.replace(
            "Abstract: Abstract of paper one",
            "Announce Type: replace\nAbstract: Abstract of paper one",
        )
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        mock_response.text = feed
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = ArxivPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )
        result = collector(None, "test")
        assert result.papers[0].announce_type == "replace"
        assert result.papers[1].announce_type is None

    def test_provenance_is_rss(self):
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        mock_response.text = SAMPLE_ARXIV_FEED
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = ArxivPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="http://example.com/feed",
            mode="newest",
            only_new_submissions=False,
        )
        result = collector(None, "test")
        assert result.papers[0].provenance == ["arxiv_rss"]

    def test_newest_mode_raises_on_missing_start_date(self):
        mock_handler = _make_monitoring_handler()
        mock_client = MagicMock()

        try:
            ArxivPaperCollector(
                monitoring_handler=mock_handler,
                http_client=mock_client,
                api_url="http://example.com/feed",
                mode="most_relevant",
            )
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


SAMPLE_SS_RESPONSE = {
    "data": [
        {
            "title": "SS Paper One",
            "url": "https://example.com/paper1",
            "abstract": "Abstract one",
            "citationCount": 42,
            "publicationDate": "2024-01-15",
            "authors": [{"name": "J. Smith"}],
        },
        {
            "title": "SS Paper Two",
            "url": "https://example.com/paper2",
            "abstract": "Abstract two",
            "citationCount": 10,
            "publicationDate": "2024-02-20",
            "authors": [{"name": "A. Doe"}],
        },
    ],
    "token": None,
    "next": None,
}


class TestSemanticScholarPaperCollector:
    """Tests for SemanticScholarPaperCollector."""

    def test_bulk_search_parses_response(self):
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        mock_response.text = '{"data": [], "token": null}'
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = SemanticScholarPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="https://api.semanticscholar.org/graph/v1",
            mode="newest",
            start_date="2024-01-01",
            end_date="2024-12-31",
            max_results=10,
            strict_keyword_query="test query",
        )

        # Force the mock to return our sample data
        mock_response.text = (
            '{"data": '
            + str(SAMPLE_SS_RESPONSE["data"]).replace("'", '"')
            + ', "token": null}'
        )

        result = collector(None, "test")

        assert isinstance(result, PaperInfoCollection)
        assert len(result.papers) == 2
        assert result.papers[0].title == "SS Paper One"
        assert result.papers[0].citation_count == 42
        assert result.papers[0].publication_date == datetime.date(2024, 1, 15)

    def test_filters_entries_with_missing_mandatory_fields(self):
        mock_handler = _make_monitoring_handler()
        mock_response = MagicMock()
        # First entry missing title, second entry valid
        mock_response.text = (
            '{"data": ['
            '{"title": null, "url": "https://x.com", "abstract": "abs", "citationCount": 0, "publicationDate": null, "authors": []},'
            '{"title": "Valid Paper", "url": "https://x.com/2", "abstract": "abs2", "citationCount": 5, "publicationDate": "2024-03-01", "authors": [{"name": "Test"}]}'
            '], "token": null}'
        )
        mock_client = MagicMock()
        mock_client.get.return_value = mock_response

        collector = SemanticScholarPaperCollector(
            monitoring_handler=mock_handler,
            http_client=mock_client,
            api_url="https://api.semanticscholar.org/graph/v1",
            mode="newest",
            start_date="2024-01-01",
            end_date="2024-12-31",
            max_results=10,
            strict_keyword_query="test",
        )

        result = collector(None, "test")

        assert len(result.papers) == 1
        assert result.papers[0].title == "Valid Paper"


# --- Provider-neutral SeedExpander ---


def _make_seed(**overrides) -> Seed:
    values = {
        "content_item_id": "ci1",
        "arxiv_id": "1706.03762",
        "title": "Attention Is All You Need",
        "influence_value": 90.0,
    }
    values.update(overrides)
    return Seed(**values)


def _record(doi: str, title: str) -> PaperRecord:
    return PaperRecord(
        identity=PaperIdentity.from_values(doi=doi),
        title=title,
        authors=["A. Author"],
    )


def _make_expander(client=None, **kwargs) -> SeedExpander:
    return SeedExpander(
        monitoring_handler=_make_monitoring_handler(),
        paper_graph_client=client or MagicMock(),
        **kwargs,
    )


class TestSeedExpander:
    def test_openalex_client_exercises_real_reference_call_path(self):
        """AC10: expansion must call OpenAlexClient.get_references, not a stub."""
        seed_work = {
            "id": "https://openalex.org/Wseed",
            "display_name": "Attention Is All You Need",
            "doi": "10.48550/arXiv.1706.03762",
            "locations": [],
            "referenced_works": ["https://openalex.org/Wref"],
        }
        reference_work = {
            "id": "https://openalex.org/Wref",
            "display_name": "Reference Paper",
            "doi": "https://doi.org/10.1000/reference",
            "locations": [],
        }

        class Response:
            status_code = 200

            def __init__(self, payload):
                self.payload = payload

            def json(self):
                return self.payload

            def raise_for_status(self):
                raise AssertionError("unexpected HTTP error")

        class HttpClient:
            def get(self, url, params, timeout):
                if url.endswith("/Wseed"):
                    return Response(seed_work)
                if url.endswith("/Wref"):
                    return Response(reference_work)
                if params.get("filter", "").startswith("doi:"):
                    return Response({"results": [seed_work]})
                if params.get("filter", "").startswith("cites:"):
                    return Response({"meta": {"next_cursor": None}, "results": []})
                if params.get("search"):
                    return Response({"meta": {"next_cursor": None}, "results": []})
                raise AssertionError((url, params))

        client = OpenAlexClient(
            user_agent="test",
            http_client=HttpClient(),
            regular_delay_seconds=0,
        )
        result = SeedExpander(
            monitoring_handler=_make_monitoring_handler(),
            paper_graph_client=client,
            forward_budget=1,
            search_budget=1,
            backward_budget=1,
        )(SeedCollection(seeds=[_make_seed()]), "2")

        assert [paper.title for paper in result.papers] == ["Reference Paper"]
        assert result.papers[0].provenance == ["backward_references"]

    def test_runs_all_generators_and_preserves_provenance(self):
        client = MagicMock()
        client.get_citations.return_value = PaperPage(
            papers=[_record("10.1/forward", "Forward")]
        )
        client.search_papers.return_value = PaperPage(
            papers=[_record("10.1/search", "Search")]
        )
        client.get_references.return_value = [_record("10.1/backward", "Backward")]
        expander = _make_expander(client)
        result = expander(SeedCollection(seeds=[_make_seed()]), "2")
        assert {paper.title for paper in result.papers} == {
            "Forward",
            "Search",
            "Backward",
        }
        assert {paper.provenance[0] for paper in result.papers} == {
            "forward_citations",
            "relevance_search",
            "backward_references",
        }

    def test_deduplicates_by_canonical_identity(self):
        client = MagicMock()
        shared = _record("10.1/shared", "Shared")
        client.get_citations.return_value = PaperPage(papers=[shared])
        client.search_papers.return_value = PaperPage(papers=[shared])
        client.get_references.return_value = []
        result = _make_expander(client)(SeedCollection(seeds=[_make_seed()]), "2")
        assert len(result.papers) == 1
        assert result.papers[0].provenance == ["forward_citations", "relevance_search"]

    def test_terminal_failure_skips_only_the_failed_seed(self, caplog):
        """A terminal request error preserves candidates from other seeds."""
        client = MagicMock()
        failed = _make_seed(
            content_item_id="failed-content",
            arxiv_id=None,
            doi="10.1000/failed",
            title="Failed Seed",
        )
        successful = _make_seed(
            content_item_id="successful-content",
            arxiv_id="2401.00002",
            title="Successful Seed",
        )

        def citations(identity, _continuation):
            if identity.doi == "10.1000/failed":
                raise requests.exceptions.HTTPError("HTTP 429")
            return PaperPage(papers=[_record("10.1000/success", "Surviving Candidate")])

        client.get_citations.side_effect = citations
        client.search_papers.return_value = PaperPage(papers=[])
        client.get_references.return_value = []
        handler = MagicMock()
        expander = SeedExpander(
            monitoring_handler=handler,
            paper_graph_client=client,
            forward_budget=1,
            search_budget=1,
            backward_budget=1,
        )

        with caplog.at_level(
            logging.WARNING, logger="comourat.collectors.seed_expander"
        ):
            result = expander(
                SeedCollection(seeds=[failed, successful]),
                "2",
            )

        assert [paper.title for paper in result.papers] == ["Surviving Candidate"]
        assert result.papers[0].provenance == ["forward_citations"]
        client.search_papers.assert_called_once_with("Successful Seed", None)
        client.get_references.assert_called_once()
        assert client.get_references.call_args.args[0].arxiv_id == "2401.00002"
        warning = caplog.text
        for fragment in (
            "Failed Seed",
            "content_item_id=failed-content",
            "arxiv_id=None",
            "doi=10.1000/failed",
            "forward_citations",
            "HTTP 429",
            "remaining expansion is skipped",
            "other seeds continue",
        ):
            assert fragment in warning
        monitoring = handler.call_args.kwargs["text_for_monitoring"]
        assert "Seeds expanded: 1, skipped: 1, candidates out: 1" in monitoring
        assert "forward_citations: 1 candidates" in monitoring
        assert "relevance_search: 0 candidates" in monitoring
        assert "backward_references: 0 candidates" in monitoring

    def test_budgets_bound_each_generator(self):
        client = MagicMock()
        client.get_citations.side_effect = lambda identity, continuation: PaperPage(
            papers=[_record(f"10.1/f{continuation or 0}", "Forward")],
            continuation=(continuation or 0) + 1,
        )
        client.search_papers.side_effect = lambda query, continuation: PaperPage(
            papers=[_record(f"10.1/s{continuation or 0}", "Search")],
            continuation=(continuation or 0) + 1,
        )
        client.get_references.return_value = [
            _record(f"10.1/b{i}", "Backward") for i in range(20)
        ]
        result = _make_expander(
            client, forward_budget=3, search_budget=4, backward_budget=5
        )(SeedCollection(seeds=[_make_seed()]), "2")
        assert (
            len([p for p in result.papers if p.provenance == ["forward_citations"]])
            == 3
        )
        assert (
            len([p for p in result.papers if p.provenance == ["relevance_search"]]) == 4
        )
        assert (
            len([p for p in result.papers if p.provenance == ["backward_references"]])
            == 5
        )
