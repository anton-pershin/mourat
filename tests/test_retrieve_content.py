"""Regression tests for composable content-retrieval CLI filters."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from rich.console import Console

from mourat.database import business_domain as bd
from mourat.database import content_item as ci
from mourat.database import init_db
from mourat.database import research_domain as rd
from mourat.scripts import retrieve_content

ITEM_NAMES = ("Alpha paper", "Beta paper", "Gamma paper")


def make_config(**overrides):
    """Create an unconstrained retrieval configuration."""
    values = {
        "keyword_query": "",
        "research_question_ids": [],
        "technical_challenge_ids": [],
        "constraint_ids": [],
        "research_topic_ids": [],
        "min_influence_score": None,
        "max_influence_score": None,
        "min_relevance_score": None,
        "inserted_since": None,
        "inserted_until": None,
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
    for item_id, name, score, inserted_at in (
        ("item1", "Alpha paper", 70, "2026-01-02T00:00:00Z"),
        ("item2", "Beta paper", 30, "2026-01-03T00:00:00Z"),
        ("item3", "Gamma paper", None, None),
    ):
        ci.create_content_item(
            connection,
            item_id,
            name,
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=score,
        )
        connection.execute(
            "UPDATE content_items SET inserted_at = ? WHERE id = ?",
            (inserted_at, item_id),
        )

    bd.create_technical_challenge(connection, "tc1", "Challenge 1")
    bd.create_technical_challenge(connection, "tc2", "Challenge 2")
    ci.add_item_technical_challenge(connection, "item1", "tc1", "match", 80)
    ci.add_item_technical_challenge(connection, "item2", "tc2", "match", 90)

    bd.create_constraint(connection, "c1", "Constraint 1")
    bd.create_constraint(connection, "c2", "Constraint 2")
    ci.add_item_constraint(connection, "item1", "c1", "match", 75)
    ci.add_item_constraint(connection, "item2", "c2", "match", 85)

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


def test_default_arguments_return_all_items_including_null_scores(conn, run_and_read):
    output = run_and_read(conn, make_config())
    assert_items(output, ITEM_NAMES)
    assert "N/A" in output


def test_default_config_exposes_all_composable_filters_without_query_type():
    config_path = (
        Path(__file__).parent.parent / "config" / "config_retrieve_content.yaml"
    )
    config = OmegaConf.load(config_path)

    assert "query_type" not in config
    assert config.keyword_query == ""
    for key in (
        "research_question_ids",
        "technical_challenge_ids",
        "constraint_ids",
        "research_topic_ids",
    ):
        assert list(config[key]) == []
    for key in (
        "min_influence_score",
        "max_influence_score",
        "min_relevance_score",
        "inserted_since",
        "inserted_until",
    ):
        assert config[key] is None


def test_default_arguments_report_an_empty_database(conn, run_and_read):
    for table in (
        "item_technical_challenges",
        "item_constraints",
        "item_research_questions",
        "item_research_topics",
    ):
        conn.execute(f"DELETE FROM {table}")
    conn.execute("DELETE FROM content_items")
    output = run_and_read(conn, make_config())
    assert_items(output, ())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"keyword_query": "alpha"}, ("Alpha paper",)),
        ({"research_question_ids": ["q1"]}, ("Beta paper",)),
        ({"technical_challenge_ids": ["tc1"]}, ("Alpha paper",)),
        ({"constraint_ids": ["c1"]}, ("Alpha paper",)),
        ({"research_topic_ids": ["topic1"]}, ("Beta paper",)),
        ({"min_influence_score": 40}, ("Alpha paper",)),
        ({"max_influence_score": 40}, ("Beta paper",)),
        (
            {"inserted_until": "2026-01-02T00:00:00Z"},
            ("Alpha paper",),
        ),
        (
            {"inserted_since": "2026-01-03T00:00:00Z"},
            ("Beta paper",),
        ),
    ],
)
def test_individual_filters(conn, run_and_read, overrides, expected):
    output = run_and_read(conn, make_config(**overrides))
    assert_items(output, expected)


def test_multiple_ids_match_any_linked_item(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(technical_challenge_ids=["tc1", "tc2"]),
    )
    assert_items(output, ("Alpha paper", "Beta paper"))


def test_relevance_threshold_combines_attribute_filters(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(
            technical_challenge_ids=["tc1"],
            constraint_ids=["c1"],
            min_relevance_score=70,
        ),
    )
    assert_items(output, ("Alpha paper",))

    output = run_and_read(
        conn,
        make_config(
            technical_challenge_ids=["tc1"],
            constraint_ids=["c1"],
            min_relevance_score=85,
        ),
    )
    assert_items(output, ())


def test_keyword_and_attribute_filters_are_conjunctive(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(keyword_query="alpha", research_question_ids=["q1"]),
    )
    assert_items(output, ())


def test_all_cli_filters_compose_in_one_query(conn, run_and_read):
    output = run_and_read(
        conn,
        make_config(
            keyword_query="alpha",
            technical_challenge_ids=["tc1"],
            constraint_ids=["c1"],
            min_relevance_score=70,
            min_influence_score=60,
            max_influence_score=80,
            inserted_since="2026-01-02T00:00:00Z",
            inserted_until="2026-01-02T00:00:00Z",
        ),
    )
    assert_items(output, ("Alpha paper",))
