"""Tests for composable content-item search."""

import pytest

from mourat.database import business_domain as bd
from mourat.database import content_item as ci
from mourat.database import init_db
from mourat.database import query_engine as qe
from mourat.database import research_domain as rd


@pytest.fixture()
def search_conn(tmp_path):
    """Create a database that distinguishes all supported search filters."""
    conn = init_db(tmp_path / "search.db")
    ci.create_source_type(conn, "paper", "Paper")
    ci.create_platform(conn, "arxiv", "arXiv")
    ci.create_influence_metric(conn, "citations", "Citations")

    items = (
        ("item-c", "Alpha legacy", None, None),
        ("item-a", "Alpha common", 50, "2026-01-02T00:00:00Z"),
        ("item-b", "Alpha beta", 80, "2026-01-03T00:00:00Z"),
        ("item-d", "Delta", 20, "2026-01-01T00:00:00Z"),
    )
    for item_id, name, influence_score, inserted_at in items:
        ci.create_content_item(
            conn,
            item_id,
            name,
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=influence_score,
        )
        conn.execute(
            "UPDATE content_items SET inserted_at = ? WHERE id = ?",
            (inserted_at, item_id),
        )

    bd.create_technical_challenge(conn, "tc1", "Challenge 1")
    bd.create_technical_challenge(conn, "tc2", "Challenge 2")
    bd.create_constraint(conn, "c1", "Constraint 1")
    bd.create_constraint(conn, "c2", "Constraint 2")

    rd.create_research_domain(conn, "rd1", "Domain")
    rd.create_research_direction(conn, "dir1", "Direction", "rd1")
    rd.create_research_object(conn, "obj1", "Object", "dir1")
    for question_id in ("q1", "q2"):
        rd.create_research_question(conn, question_id, question_id, "obj1")
    for topic_id in ("topic1", "topic2"):
        rd.create_research_topic(conn, topic_id, topic_id)

    for item_id, challenge_id, score in (
        ("item-a", "tc1", 80),
        ("item-a", "tc2", 85),
        ("item-b", "tc2", 90),
        ("item-c", "tc1", 40),
    ):
        ci.add_item_technical_challenge(
            conn, item_id, challenge_id, "match", score, commit=False
        )
    for item_id, constraint_id, score in (
        ("item-a", "c1", 70),
        ("item-b", "c2", 40),
        ("item-c", "c1", 60),
    ):
        ci.add_item_constraint(
            conn, item_id, constraint_id, "match", score, commit=False
        )
    for item_id, topic_id, score in (
        ("item-a", "topic1", 60),
        ("item-b", "topic2", 80),
    ):
        ci.add_item_research_topic(
            conn, item_id, topic_id, "match", score, commit=False
        )
    for item_id, question_id, score in (
        ("item-a", "q1", 90),
        ("item-b", "q2", 70),
    ):
        ci.add_item_research_question(
            conn, item_id, question_id, "match", score, commit=False
        )
    conn.commit()

    yield conn
    conn.close()


def result_ids(results):
    """Return content-item IDs for concise search assertions."""
    return [item["id"] for item in results]


def matched_attribute(
    attribute_type, attribute_id, relevance_score, justification="match"
):
    """Build an expected matched-attribute entry."""
    return {
        "type": attribute_type,
        "id": attribute_id,
        "relevance_score": relevance_score,
        "justification": justification,
    }


def test_default_search_returns_all_content_columns_in_id_order(search_conn):
    results = qe.search_content_items(search_conn)

    columns = {
        row[1] for row in search_conn.execute("PRAGMA table_info(content_items)")
    }
    assert result_ids(results) == ["item-a", "item-b", "item-c", "item-d"]
    assert all(set(result) == columns for result in results)


def test_keyword_search_uses_common_id_ordering(search_conn):
    results = qe.search_content_items(search_conn, keyword_query="alpha")
    assert result_ids(results) == ["item-a", "item-b", "item-c"]


@pytest.mark.parametrize("keyword_query", [None, "", "   ", "\t\n"])
def test_empty_keyword_applies_no_filter(search_conn, keyword_query):
    results = qe.search_content_items(search_conn, keyword_query=keyword_query)
    assert result_ids(results) == ["item-a", "item-b", "item-c", "item-d"]


@pytest.mark.parametrize(
    ("filter_name", "ids", "expected", "attribute_type", "scores"),
    [
        ("technical_challenge_ids", ["tc2"], ["item-a", "item-b"], "tc", [85, 90]),
        ("constraint_ids", ["c2"], ["item-b"], "constraint", [40]),
        ("research_topic_ids", ["topic2"], ["item-b"], "topic", [80]),
        ("research_question_ids", ["q2"], ["item-b"], "rq", [70]),
    ],
)
def test_each_research_attribute_filter(
    search_conn, filter_name, ids, expected, attribute_type, scores
):
    results = qe.search_content_items(search_conn, **{filter_name: ids})
    assert result_ids(results) == expected
    assert [result["matched_attributes"] for result in results] == [
        [matched_attribute(attribute_type, ids[0], score)] for score in scores
    ]


def test_ids_within_one_attribute_kind_use_or_without_duplicates(search_conn):
    results = qe.search_content_items(
        search_conn, technical_challenge_ids=["tc1", "tc2"]
    )
    assert result_ids(results) == ["item-a", "item-b", "item-c"]
    assert [result["matched_attributes"] for result in results] == [
        [matched_attribute("tc", "tc1", 80), matched_attribute("tc", "tc2", 85)],
        [matched_attribute("tc", "tc2", 90)],
        [matched_attribute("tc", "tc1", 40)],
    ]


def test_empty_attribute_id_list_applies_no_filter(search_conn):
    results = qe.search_content_items(search_conn, technical_challenge_ids=[])
    assert result_ids(results) == ["item-a", "item-b", "item-c", "item-d"]


def test_all_filter_kinds_combine_with_and(search_conn):
    results = qe.search_content_items(
        search_conn,
        keyword_query="alpha",
        technical_challenge_ids=["tc1"],
        constraint_ids=["c1"],
        research_topic_ids=["topic1"],
        research_question_ids=["q1"],
    )
    assert result_ids(results) == ["item-a"]
    assert results[0]["matched_attributes"] == [
        matched_attribute("constraint", "c1", 70),
        matched_attribute("rq", "q1", 90),
        matched_attribute("tc", "tc1", 80),
        matched_attribute("topic", "topic1", 60),
    ]


def test_disjoint_attribute_kinds_return_no_items(search_conn):
    results = qe.search_content_items(
        search_conn,
        research_topic_ids=["topic1"],
        research_question_ids=["q2"],
    )
    assert results == []


def test_relevance_threshold_applies_to_every_active_attribute_kind(search_conn):
    results = qe.search_content_items(
        search_conn,
        technical_challenge_ids=["tc1"],
        constraint_ids=["c1"],
        min_relevance_score=65,
    )
    assert result_ids(results) == ["item-a"]
    assert results[0]["matched_attributes"] == [
        matched_attribute("constraint", "c1", 70),
        matched_attribute("tc", "tc1", 80),
    ]


def test_relevance_threshold_allows_any_qualifying_id_in_a_list(search_conn):
    results = qe.search_content_items(
        search_conn,
        technical_challenge_ids=["tc1", "tc2"],
        min_relevance_score=85,
    )
    assert result_ids(results) == ["item-a", "item-b"]
    assert [result["matched_attributes"] for result in results] == [
        [matched_attribute("tc", "tc2", 85)],
        [matched_attribute("tc", "tc2", 90)],
    ]


def test_unscored_attribute_is_returned_without_threshold_and_excluded_with_one(
    search_conn,
):
    bd.create_technical_challenge(search_conn, "tc3", "Challenge 3")
    ci.add_item_technical_challenge(
        search_conn, "item-a", "tc3", "Not scored", relevance_score=None
    )

    results = qe.search_content_items(search_conn, technical_challenge_ids=["tc3"])

    assert result_ids(results) == ["item-a"]
    assert results[0]["matched_attributes"] == [
        matched_attribute("tc", "tc3", None, "Not scored")
    ]
    assert (
        qe.search_content_items(
            search_conn,
            technical_challenge_ids=["tc3"],
            min_relevance_score=0,
        )
        == []
    )


def test_relevance_threshold_without_attributes_applies_no_filter(search_conn):
    results = qe.search_content_items(search_conn, min_relevance_score=100)
    assert result_ids(results) == ["item-a", "item-b", "item-c", "item-d"]


@pytest.mark.parametrize(
    "filters",
    [
        {"keyword_query": "alpha"},
        {"min_influence_score": 0},
        {"inserted_since": "2026-01-01T00:00:00Z"},
        {"min_relevance_score": 100},
        {"technical_challenge_ids": []},
    ],
)
def test_no_active_attribute_filter_omits_matched_attributes(search_conn, filters):
    results = qe.search_content_items(search_conn, **filters)
    assert results
    assert all("matched_attributes" not in result for result in results)


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"min_influence_score": 50}, ["item-a", "item-b"]),
        ({"max_influence_score": 50}, ["item-a", "item-d"]),
        (
            {"min_influence_score": 50, "max_influence_score": 80},
            ["item-a", "item-b"],
        ),
        ({"min_influence_score": 51, "max_influence_score": 79}, []),
    ],
)
def test_influence_range_is_inclusive_and_excludes_null(search_conn, bounds, expected):
    results = qe.search_content_items(search_conn, **bounds)
    assert result_ids(results) == expected


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"inserted_since": "2026-01-02T00:00:00Z"}, ["item-a", "item-b"]),
        ({"inserted_until": "2026-01-02T00:00:00Z"}, ["item-a", "item-d"]),
        (
            {
                "inserted_since": "2026-01-02T00:00:00Z",
                "inserted_until": "2026-01-03T00:00:00Z",
            },
            ["item-a", "item-b"],
        ),
    ],
)
def test_insertion_window_is_inclusive_and_excludes_legacy_rows(
    search_conn, bounds, expected
):
    results = qe.search_content_items(search_conn, **bounds)
    assert result_ids(results) == expected


def test_content_item_query_composes_keyword_attributes_scores_and_time(search_conn):
    statements = []
    search_conn.set_trace_callback(statements.append)

    results = qe.search_content_items(
        search_conn,
        keyword_query="alpha",
        technical_challenge_ids=["tc1"],
        constraint_ids=["c1"],
        min_relevance_score=65,
        min_influence_score=50,
        max_influence_score=50,
        inserted_since="2026-01-02T00:00:00Z",
        inserted_until="2026-01-02T00:00:00Z",
    )

    search_conn.set_trace_callback(None)
    assert result_ids(results) == ["item-a"]
    search_statements = [
        statement
        for statement in statements
        if statement.lstrip().upper().startswith("SELECT CI.* FROM CONTENT_ITEMS CI")
    ]
    assert len(search_statements) == 1


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("inserted_since", "not-a-timestamp"),
        ("inserted_until", "2026-02-30T00:00:00Z"),
        ("inserted_since", "2026-1-02T00:00:00Z"),
        ("inserted_until", "2026-01-02T00:00:00+00:00"),
        ("inserted_since", ""),
        ("inserted_until", "2026-01-02T24:00:00Z"),
    ],
)
def test_invalid_insertion_bound_raises_before_sql(search_conn, parameter, value):
    statements = []
    search_conn.set_trace_callback(statements.append)

    with pytest.raises(ValueError, match=parameter):
        qe.search_content_items(search_conn, **{parameter: value})

    search_conn.set_trace_callback(None)
    assert statements == []
