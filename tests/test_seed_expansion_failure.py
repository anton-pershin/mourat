"""Offline seed-pipeline regressions for terminal Semantic Scholar failures."""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import requests
from comourat.clients.paper_graph import PaperIdentity, PaperPage, PaperRecord
from comourat.clients.semantic_scholar import SemanticScholarClient
from omegaconf import OmegaConf
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from mourat.collectors.seed_expander import SeedExpander
from mourat.database import content_item as ci
from mourat.database import create_connection, init_db
from mourat.database import research_domain as rd
from mourat.filters import InfluenceFloorFilter, PaperScoreFilter
from mourat.monitoring import MonitoringHandler
from mourat.processors.arxiv_pdf_verifier import ArxivPdfVerifier
from mourat.processors.content_item_scorer import PaperContentItemScorer
from mourat.processors.influence_assessor import InfluenceAssessor
from mourat.resolvers.paper_resolver import PaperResolver
from mourat.resolvers.seed_resolver import SeedResolver
from mourat.scripts import collect_influential_papers_from_seeds as script
from mourat.writers.db_writer import ContentItemDbWriter
from mourat.writers.jsonl_writer import JsonlWriter

CORE_LOGGER = "comourat.collectors.seed_expander"
FAILING_TITLE = "Failing Seed"
SUCCESSFUL_TITLE = "Successful Seed"
CANDIDATE_TITLE = "Surviving Candidate"
CANDIDATE_ARXIV_ID = "2401.00003"


class CapturingHandler(MonitoringHandler):
    def __init__(self):
        self.calls = []

    def __call__(self, step: str, text_for_monitoring: str) -> None:
        self.calls.append((step, text_for_monitoring))


def _response(payload: dict, status_code: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.headers = {}
    response.json.return_value = payload
    if status_code >= 400:
        response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"HTTP {status_code}", response=response
        )
    return response


def _semantic_scholar_client(all_fail: bool) -> tuple[SemanticScholarClient, MagicMock]:
    http = MagicMock()
    failed_arxiv_ids = {"2401.00001"}
    if all_fail:
        failed_arxiv_ids.add("2401.00002")

    def get(url, **_kwargs):
        if url.endswith("/paper/ARXIV:2401.00001"):
            return _response({"message": "limited"}, status_code=429)
        if url.endswith("/paper/ARXIV:2401.00002"):
            if "2401.00002" in failed_arxiv_ids:
                return _response({"message": "limited"}, status_code=429)
            return _response({"paperId": "successful-seed"})
        if url.endswith("/paper/successful-seed/citations"):
            return _response(
                {
                    "data": [
                        {
                            "citingPaper": {
                                "title": CANDIDATE_TITLE,
                                "authors": [{"name": "A. Author"}],
                                "abstract": "Candidate abstract",
                                "externalIds": {"ArXiv": CANDIDATE_ARXIV_ID},
                                "citationCount": 5,
                            }
                        }
                    ],
                    "next": None,
                }
            )
        if url.endswith("/paper/search"):
            return _response({"data": [], "next": None})
        if url.endswith("/paper/successful-seed/references"):
            return _response({"data": [], "next": None})
        raise AssertionError(f"Unexpected request: {url}")

    http.get.side_effect = get
    client = SemanticScholarClient(
        api_key="test-credential",
        http_client=http,
        max_retries=1,
        backoff_seconds=0,
        regular_delay_seconds=0,
        jitter_seconds=0,
    )
    return client, http


def _resolution_client() -> MagicMock:
    client = MagicMock()
    seed_ids = {
        FAILING_TITLE: "2401.00001",
        SUCCESSFUL_TITLE: "2401.00002",
    }

    def search_papers(query, _continuation=None):
        return PaperPage(
            papers=[
                PaperRecord(
                    identity=PaperIdentity.from_values(arxiv_id=seed_ids[query]),
                    title=query,
                    authors=["Seed Author"],
                    citation_count=10,
                )
            ]
        )

    client.search_papers.side_effect = search_papers
    client.resolve_by_arxiv_id.return_value = PaperRecord(
        identity=PaperIdentity.from_values(arxiv_id=CANDIDATE_ARXIV_ID),
        title=CANDIDATE_TITLE,
        authors=["A. Author"],
        abstract="Candidate abstract",
        citation_count=5,
        raw_influence={"fwci": 2.0},
    )
    return client


def _seed_database(path: Path) -> None:
    conn = init_db(path)
    try:
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "arXiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        rd.create_research_domain(conn, "domain", "Domain")
        rd.create_research_direction(conn, "direction", "Direction", "domain")
        rd.create_research_object(conn, "object", "Object", "direction")
        rd.create_research_question(conn, "rq1", "Question", "object")
        for item_id, title, arxiv_id, score in (
            ("seed-failing", FAILING_TITLE, "2401.00001", 80),
            ("seed-successful", SUCCESSFUL_TITLE, "2401.00002", 90),
        ):
            ci.create_content_item(
                conn,
                item_id,
                title,
                source_type_id="paper",
                platform_id="arxiv",
                influence_metric_id="citations",
                url=f"https://arxiv.org/abs/{arxiv_id}",
                influence_score=score,
            )
            ci.add_item_research_question(conn, item_id, "rq1", "relevant", 90)
    finally:
        conn.close()


def _scoring_model(all_fail: bool) -> FunctionModel:
    responses = []
    if not all_fail:
        responses.append(
            {
                "scores": [
                    {
                        "id": "rq1",
                        "type": "rq",
                        "score": 90,
                        "justification": "relevant",
                    }
                ]
            }
        )

    def model_fn(_messages, _agent):
        if not responses:
            raise AssertionError("The scoring model must not run without candidates")
        return ModelResponse(parts=[TextPart(json.dumps(responses.pop(0)))])

    return FunctionModel(model_fn)


def _config(db_path: Path):
    def component(name: str, **values):
        return {"name": name, **values}

    return OmegaConf.create(
        {
            "db_path": str(db_path),
            "seed_research_question_ids": ["rq1"],
            "seed_technical_challenge_ids": [],
            "seed_content_item_ids": [],
            "research_topic_ids": [],
            "constraint_ids": [],
            "monitoring_handler": component("monitoring"),
            "expansion_graph_client": component("expansion"),
            "resolution_graph_client": component("resolution"),
            "seed_resolver": component("seed_resolver"),
            "seed_expander": component("seed_expander"),
            "paper_resolver": component("paper_resolver"),
            "influence_assessor": component("influence_assessor"),
            "influence_floor_filter": component("influence_floor_filter"),
            "arxiv_pdf_verifier": component("arxiv_pdf_verifier"),
            "scoring_llm": component("scoring_llm"),
            "content_item_scorer": component("content_item_scorer"),
            "score_filter": component("score_filter"),
            "db_writer": component("db_writer", enabled=True),
            "jsonl_writer": component("jsonl_writer", enabled=True),
        }
    )


def _run_pipeline(tmp_path: Path, monkeypatch, all_fail: bool):
    db_path = tmp_path / "papers.db"
    output_path = tmp_path / "papers.jsonl"
    _seed_database(db_path)
    handler = CapturingHandler()
    expansion_client, http = _semantic_scholar_client(all_fail)
    resolution_client = _resolution_client()
    arxiv_client = MagicMock()
    arxiv_client.search_by_title.return_value = None
    breakpoints = [(0.0, 0), (1.0, 100)]
    factories = {
        "monitoring": lambda: handler,
        "expansion": lambda: expansion_client,
        "resolution": lambda: resolution_client,
        "seed_resolver": lambda: partial(SeedResolver),
        "seed_expander": lambda: partial(
            SeedExpander,
            forward_budget=1,
            search_budget=1,
            backward_budget=1,
        ),
        "paper_resolver": lambda: partial(PaperResolver),
        "influence_assessor": lambda: partial(
            InfluenceAssessor,
            fwci_breakpoints=breakpoints,
            citations_per_year_breakpoints=breakpoints,
        ),
        "influence_floor_filter": lambda: partial(
            InfluenceFloorFilter, percentile=None
        ),
        "arxiv_pdf_verifier": lambda: partial(
            ArxivPdfVerifier,
            arxiv_client=arxiv_client,
            title_similarity_threshold=0.9,
        ),
        "scoring_llm": lambda: _scoring_model(all_fail),
        "content_item_scorer": lambda: partial(
            PaperContentItemScorer,
            request_retries=0,
            request_retry_delay_seconds=0,
        ),
        "score_filter": lambda: partial(PaperScoreFilter, score_threshold=60),
        "db_writer": lambda: partial(ContentItemDbWriter, fail_on_error=True),
        "jsonl_writer": lambda: partial(
            JsonlWriter,
            output_path=str(output_path),
            skip_existing=False,
        ),
    }

    def instantiate(cfg):
        return factories[cfg["name"]]()

    monkeypatch.setattr(script.hydra.utils, "instantiate", instantiate)
    script.collect_influential_papers_from_seeds_main(_config(db_path))
    return handler, http, output_path


def _provider_id_requests(http: MagicMock, arxiv_id: str) -> int:
    suffix = f"/paper/ARXIV:{arxiv_id}"
    return sum(call.args[0].endswith(suffix) for call in http.get.call_args_list)


def test_pipeline_writes_successful_seed_candidate_after_retry_exhaustion(
    tmp_path, monkeypatch, caplog
):
    """T4: one terminal HTTP 429 does not discard the other seed's output."""
    with caplog.at_level(logging.WARNING):
        handler, http, output_path = _run_pipeline(
            tmp_path, monkeypatch, all_fail=False
        )

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["title"] == CANDIDATE_TITLE
    assert records[0]["provenance"] == ["forward_citations"]
    assert records[0]["filtering_score"] == 90.0

    conn = create_connection(tmp_path / "papers.db")
    try:
        stored = conn.execute(
            "SELECT id FROM content_items WHERE name = ?", (CANDIDATE_TITLE,)
        ).fetchone()
        assert stored is not None
        identity = conn.execute(
            "SELECT content_item_id FROM paper_identities "
            "WHERE identity_type = 'arxiv' AND identity_value = ?",
            (CANDIDATE_ARXIV_ID,),
        ).fetchone()
        assert identity is not None
        assert identity["content_item_id"] == stored["id"]
    finally:
        conn.close()

    assert _provider_id_requests(http, "2401.00001") == 2
    # Citation and reference operations each resolve the successful provider ID.
    assert _provider_id_requests(http, "2401.00002") == 2
    assert {str(step) for step in range(1, 10)} <= {step for step, _ in handler.calls}
    expansion_monitoring = next(text for step, text in handler.calls if step == "2")
    assert "Seeds expanded: 1, skipped: 1, candidates out: 1" in expansion_monitoring
    for fragment in (
        FAILING_TITLE,
        "content_item_id=seed-failing",
        "arxiv_id=2401.00001",
        "forward_citations",
        "HTTP 429",
        "remaining expansion is skipped",
    ):
        assert fragment in caplog.text
    assert "test-credential" not in caplog.text


def test_pipeline_reaches_empty_writers_when_every_seed_fails(
    tmp_path, monkeypatch, caplog
):
    """B4: total expansion failure retains the existing empty-pipeline path."""
    with caplog.at_level(logging.WARNING, logger=CORE_LOGGER):
        handler, http, output_path = _run_pipeline(tmp_path, monkeypatch, all_fail=True)

    assert output_path.read_text(encoding="utf-8") == ""
    assert _provider_id_requests(http, "2401.00001") == 2
    assert _provider_id_requests(http, "2401.00002") == 2
    expansion_monitoring = next(text for step, text in handler.calls if step == "2")
    assert "Seeds expanded: 0, skipped: 2, candidates out: 0" in expansion_monitoring
    assert any(step == "9" for step, _ in handler.calls)
    assert "Failing Seed" in caplog.text
    assert "Successful Seed" in caplog.text

    conn = create_connection(tmp_path / "papers.db")
    try:
        count = conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0]
        assert count == 2
    finally:
        conn.close()
