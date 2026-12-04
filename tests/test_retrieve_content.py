"""Regression tests for the content-retrieval CLI query dispatch."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from rich.console import Console

from mourat.database import business_domain as bd
from mourat.database import content_item as ci
from mourat.database import init_db
from mourat.database import research_domain as rd
from mourat.scripts import retrieve_content

ITEM_NAMES = ("Alpha paper", "Beta paper")


def make_config(**overrides):
    """Create retrieval configuration with no explicit query type by default."""
    values = {
        "keyword_query": "",
        "research_question_id": "",
        "technical_challenge_id": "",
        "research_topic_id": "",
        "min_influence_score": 0,
        "max_influence_score": 100,
        "min_relevance_score": None,
    }
    values.update(overrides)
    return OmegaConf.create(values)


@pytest.fixture()
def conn(tmp_path):
    """Build a populated retrieval database."""
    connection = init_db(tmp_path / "retrieval.db")
    ci.create_source_type(connection, "paper", "Paper")
    ci.create_platform(connection, "arxiv", "arXiv")
    ci.create_influence_metric(connection, "citations", "Citations")
    ci.create_content_item(
        connection,
        "item1",
        "Alpha paper",
        source_type_id="paper",
        platform_id="arxiv",
        influence_metric_id="citations",
        influence_score=70,
    )
    ci.create_content_item(
        connection,
        "item2",
        "Beta paper",
        source_type_id="paper",
        platform_id="arxiv",
        influence_metric_id="citations",
        influence_score=30,
    )

    bd.create_technical_challenge(connection, "tc1", "Challenge")
    ci.add_item_technical_challenge(connection, "item1", "tc1", "match", 80)

    rd.create_research_domain(connection, "rd1", "Domain")
    rd.create_research_direction(connection, "dir1", "Direction", "rd1")
    rd.create_research_object(connection, "obj1", "Object", "dir1")
    rd.create_research_question(connection, "q1", "Question", "obj1")
    ci.add_item_research_question(connection, "item2", "q1", "match", 90)

    rd.create_research_topic(connection, "topic1", "Topic")
    ci.add_item_research_topic(connection, "item2", "topic1", "match", 60)

    yield connection
    connection.close()


@pytest.fixture()
def run_and_read(monkeypatch, capsys):
    """Run a query and return its Rich output."""
    monkeypatch.setattr(retrieve_content, "console", Console(width=240))

    def run(connection, config):
        retrieve_content.run_query(connection, config)
        return capsys.readouterr().out

    return run


def assert_items(output, expected):
    """Check displayed items and the result count."""
    for name in ITEM_NAMES:
        assert (name in output) == (name in expected)
    if expected:
        assert f"Found {len(expected)} content item(s)" in output
    else:
        assert "No content items found." in output


def test_default_arguments_return_all_items(conn, run_and_read):
    output = run_and_read(conn, make_config())
    assert_items(output, ITEM_NAMES)


def test_default_config_enables_automatic_query_selection():
    config_path = (
        Path(__file__).parent.parent / "config" / "config_retrieve_content.yaml"
    )
    config = OmegaConf.load(config_path)
    assert config.query_type is None


def test_default_arguments_report_an_empty_database(conn, run_and_read):
    for table in (
        "item_technical_challenges",
        "item_research_questions",
        "item_research_topics",
    ):
        conn.execute(f"DELETE FROM {table}")
    conn.execute("DELETE FROM content_items")
    output = run_and_read(conn, make_config())
    assert_items(output, ())


def test_technical_challenge_id_selects_linked_items(conn, run_and_read):
    output = run_and_read(conn, make_config(technical_challenge_id="tc1"))
    assert_items(output, ("Alpha paper",))


def test_technical_challenge_id_applies_relevance_threshold(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(technical_challenge_id="tc1", min_relevance_score=85),
    )
    assert_items(output, ())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"keyword_query": "alpha"}, ("Alpha paper",)),
        ({"research_question_id": "q1"}, ("Beta paper",)),
        ({"research_topic_id": "topic1"}, ("Beta paper",)),
    ],
)
def test_automatic_query_selection(conn, run_and_read, overrides, expected):
    output = run_and_read(conn, make_config(**overrides))
    assert_items(output, expected)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {
                "keyword_query": "alpha",
                "research_question_id": "q1",
                "technical_challenge_id": "tc1",
                "research_topic_id": "topic1",
            },
            ("Alpha paper",),
        ),
        (
            {
                "research_question_id": "q1",
                "technical_challenge_id": "tc1",
                "research_topic_id": "topic1",
            },
            ("Beta paper",),
        ),
        (
            {"technical_challenge_id": "tc1", "research_topic_id": "topic1"},
            ("Alpha paper",),
        ),
    ],
)
def test_automatic_query_selection_priority(conn, run_and_read, overrides, expected):
    output = run_and_read(conn, make_config(**overrides))
    assert_items(output, expected)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {
                "query_type": "keywords",
                "keyword_query": "alpha",
                "research_question_id": "q1",
            },
            ("Alpha paper",),
        ),
        (
            {
                "query_type": "research_question",
                "keyword_query": "alpha",
                "research_question_id": "q1",
            },
            ("Beta paper",),
        ),
        (
            {
                "query_type": "technical_challenge",
                "keyword_query": "beta",
                "technical_challenge_id": "tc1",
            },
            ("Alpha paper",),
        ),
        (
            {
                "query_type": "research_topic",
                "technical_challenge_id": "tc1",
                "research_topic_id": "topic1",
            },
            ("Beta paper",),
        ),
        (
            {"query_type": "influence_score", "keyword_query": "alpha"},
            ITEM_NAMES,
        ),
    ],
)
def test_explicit_query_type_remains_authoritative(
    conn, run_and_read, overrides, expected
):
    output = run_and_read(conn, make_config(**overrides))
    assert_items(output, expected)


def test_explicit_empty_keyword_query_returns_all_items(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(query_type="keywords", technical_challenge_id="tc1"),
    )
    assert_items(output, ITEM_NAMES)
