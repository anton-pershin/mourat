"""Tests for database CRUD operations and query engine."""

import os
import sqlite3
import tempfile
from datetime import datetime

import pytest

from mourat.database import apply_schema
from mourat.database import business_domain as bd
from mourat.database import content_item as ci
from mourat.database import init_db
from mourat.database import query_engine as qe
from mourat.database import research_domain as rd


@pytest.fixture()
def conn():
    """Provide a temporary in-memory database for each test."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    c = init_db(path)
    yield c
    c.close()
    os.unlink(path)


# -- Business domain CRUD --


class TestBusinessDomain:
    def test_create_and_get(self, conn):
        bd.create_business_domain(conn, "ml", "Machine Learning", "ML domain")
        result = bd.get_business_domain(conn, "ml")
        assert result["id"] == "ml"
        assert result["name"] == "Machine Learning"
        assert result["description"] == "ML domain"

    def test_update(self, conn):
        bd.create_business_domain(conn, "ml", "ML", "")
        bd.update_business_domain(conn, "ml", name="Machine Learning")
        result = bd.get_business_domain(conn, "ml")
        assert result["name"] == "Machine Learning"

    def test_delete(self, conn):
        bd.create_business_domain(conn, "ml", "ML", "")
        bd.delete_business_domain(conn, "ml")
        assert bd.get_business_domain(conn, "ml") is None

    def test_list(self, conn):
        bd.create_business_domain(conn, "a", "A")
        bd.create_business_domain(conn, "b", "B")
        result = bd.list_business_domains(conn)
        assert len(result) == 2

    def test_product_crud(self, conn):
        bd.create_business_domain(conn, "ml", "ML")
        bd.create_product(conn, "ml-prod", "ML Product", "ml")
        assert bd.get_product(conn, "ml-prod") is not None
        bd.update_product(conn, "ml-prod", name="Updated Product")
        assert bd.get_product(conn, "ml-prod")["name"] == "Updated Product"
        bd.delete_product(conn, "ml-prod")
        assert bd.get_product(conn, "ml-prod") is None

    def test_technology_challenge_link(self, conn):
        bd.create_business_domain(conn, "ml", "ML")
        bd.create_product(conn, "p1", "P1", "ml")
        bd.create_technology(conn, "t1", "Tech", "p1")
        bd.create_technical_challenge(conn, "c1", "Challenge")
        bd.add_technology_challenge(conn, "t1", "c1")
        challenges = bd.list_technology_challenges(conn, "t1")
        assert len(challenges) == 1
        assert challenges[0]["name"] == "Challenge"


# -- Business challenges --


class TestBusinessChallenge:
    def test_create_and_get(self, conn):
        bd.create_business_challenge(conn, "bc1", "Cost reduction", "Reduce costs")
        result = bd.get_business_challenge(conn, "bc1")
        assert result["id"] == "bc1"
        assert result["name"] == "Cost reduction"
        assert result["description"] == "Reduce costs"

    def test_get_missing_returns_none(self, conn):
        assert bd.get_business_challenge(conn, "missing") is None

    def test_update(self, conn):
        bd.create_business_challenge(conn, "bc1", "Cost", "")
        bd.update_business_challenge(
            conn, "bc1", name="Cost reduction", description="desc"
        )
        result = bd.get_business_challenge(conn, "bc1")
        assert result["name"] == "Cost reduction"
        assert result["description"] == "desc"

    def test_list_ordered_by_id(self, conn):
        bd.create_business_challenge(conn, "b", "B")
        bd.create_business_challenge(conn, "a", "A")
        result = bd.list_business_challenges(conn)
        assert [r["id"] for r in result] == ["a", "b"]

    def test_delete(self, conn):
        bd.create_business_challenge(conn, "bc1", "Cost")
        bd.delete_business_challenge(conn, "bc1")
        assert bd.get_business_challenge(conn, "bc1") is None

    def test_technology_business_challenge_link(self, conn):
        bd.create_business_domain(conn, "ml", "ML")
        bd.create_product(conn, "p1", "P1", "ml")
        bd.create_technology(conn, "t1", "Tech", "p1")
        bd.create_business_challenge(conn, "bc1", "BC1")
        bd.create_business_challenge(conn, "bc2", "BC2")
        bd.add_technology_business_challenge(conn, "t1", "bc1")
        bd.add_technology_business_challenge(conn, "t1", "bc2")
        challenges = bd.list_technology_business_challenges(conn, "t1")
        assert [c["id"] for c in challenges] == ["bc1", "bc2"]
        bd.remove_technology_business_challenge(conn, "t1", "bc1")
        challenges = bd.list_technology_business_challenges(conn, "t1")
        assert [c["id"] for c in challenges] == ["bc2"]

    def test_technology_business_challenge_duplicate_add(self, conn):
        bd.create_business_domain(conn, "ml", "ML")
        bd.create_product(conn, "p1", "P1", "ml")
        bd.create_technology(conn, "t1", "Tech", "p1")
        bd.create_business_challenge(conn, "bc1", "BC1")
        bd.add_technology_business_challenge(conn, "t1", "bc1")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technology_business_challenge(conn, "t1", "bc1")

    def test_technical_challenge_business_challenge_link(self, conn):
        bd.create_technical_challenge(conn, "tc1", "TC")
        bd.create_business_challenge(conn, "bc1", "BC1")
        bd.add_technical_challenge_business_challenge(conn, "tc1", "bc1")
        challenges = bd.list_technical_challenge_business_challenges(conn, "tc1")
        assert [c["id"] for c in challenges] == ["bc1"]
        bd.remove_technical_challenge_business_challenge(conn, "tc1", "bc1")
        assert bd.list_technical_challenge_business_challenges(conn, "tc1") == []

    def test_technical_challenge_business_challenge_duplicate_add(self, conn):
        bd.create_technical_challenge(conn, "tc1", "TC")
        bd.create_business_challenge(conn, "bc1", "BC1")
        bd.add_technical_challenge_business_challenge(conn, "tc1", "bc1")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technical_challenge_business_challenge(conn, "tc1", "bc1")

    def test_junction_fk_enforcement(self, conn):
        bd.create_business_domain(conn, "ml", "ML")
        bd.create_product(conn, "p1", "P1", "ml")
        bd.create_technology(conn, "t1", "Tech", "p1")
        bd.create_technical_challenge(conn, "tc1", "TC")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technology_business_challenge(conn, "t1", "missing")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technology_business_challenge(conn, "missing", "bc1")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technical_challenge_business_challenge(conn, "tc1", "missing")
        with pytest.raises(sqlite3.IntegrityError):
            bd.add_technical_challenge_business_challenge(conn, "missing", "bc1")


# -- Research domain CRUD --


class TestResearchDomain:
    def test_create_and_get(self, conn):
        rd.create_research_domain(conn, "rd1", "Research Domain", "desc")
        result = rd.get_research_domain(conn, "rd1")
        assert result["id"] == "rd1"
        assert result["name"] == "Research Domain"

    def test_hierarchy(self, conn):
        rd.create_research_domain(conn, "rd", "RD")
        rd.create_research_direction(conn, "dir", "Dir", "rd")
        rd.create_research_object(conn, "obj", "Obj", "dir")
        rd.create_research_question(conn, "q", "Q", "obj")
        rd.create_research_topic(conn, "topic", "Topic")
        rd.add_topic_research_question(conn, "topic", "q")
        questions = rd.list_topic_research_questions(conn, "topic")
        assert len(questions) == 1
        assert questions[0]["id"] == "q"


# -- Content item CRUD --


class TestContentItem:
    def test_create_and_get(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=50,
        )
        result = ci.get_content_item(conn, "item1")
        assert result["name"] == "Test Paper"
        assert result["influence_score"] == 50

    def test_insertion_time_is_automatic_and_stable(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )

        original = ci.get_content_item(conn, "item1")["inserted_at"]
        assert datetime.strptime(original, "%Y-%m-%dT%H:%M:%SZ")

        ci.update_content_item(
            conn,
            "item1",
            name="Updated Paper",
            influence_score=50,
        )
        updated = ci.get_content_item(conn, "item1")
        assert updated["inserted_at"] == original

    def test_list_content_items_filters_by_insertion_time(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        timestamps = {
            "a-old": "2026-01-01T00:00:00Z",
            "b-boundary": "2026-01-02T00:00:00Z",
            "c-new": "2026-01-03T00:00:00Z",
            "d-legacy": None,
        }
        for item_id, inserted_at in timestamps.items():
            ci.create_content_item(
                conn,
                item_id,
                item_id,
                source_type_id="paper",
                platform_id="arxiv",
                influence_metric_id="citations",
            )
            conn.execute(
                "UPDATE content_items SET inserted_at = ? WHERE id = ?",
                (inserted_at, item_id),
            )
        conn.commit()

        assert [item["id"] for item in ci.list_content_items(conn)] == list(timestamps)

        cases = [
            (
                {"inserted_since": "2026-01-02T00:00:00Z"},
                ["b-boundary", "c-new"],
            ),
            (
                {"inserted_until": "2026-01-02T00:00:00Z"},
                ["a-old", "b-boundary"],
            ),
            (
                {
                    "inserted_since": "2026-01-02T00:00:00Z",
                    "inserted_until": "2026-01-03T00:00:00Z",
                },
                ["b-boundary", "c-new"],
            ),
            (
                {
                    "inserted_since": "2026-01-02T00:00:00Z",
                    "inserted_until": "2026-01-02T00:00:00Z",
                },
                ["b-boundary"],
            ),
            (
                {
                    "inserted_since": "2026-01-04T00:00:00Z",
                    "inserted_until": "2026-01-05T00:00:00Z",
                },
                [],
            ),
        ]
        for bounds, expected_ids in cases:
            results = ci.list_content_items(conn, **bounds)
            assert [item["id"] for item in results] == expected_ids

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
    def test_list_content_items_rejects_invalid_insertion_time_bounds(
        self, conn, parameter, value
    ):
        statements = []
        conn.set_trace_callback(statements.append)

        with pytest.raises(ValueError, match=parameter):
            ci.list_content_items(conn, **{parameter: value})

        conn.set_trace_callback(None)
        assert statements == []

    def test_apply_schema_upgrades_legacy_insertion_time(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "legacy",
            "Legacy alpha",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )

        # Recreate the pre-upgrade table and broad FTS update trigger.
        conn.execute("DROP TRIGGER content_items_set_inserted_at")
        conn.execute("DROP INDEX idx_content_items_inserted_at")
        conn.execute("ALTER TABLE content_items DROP COLUMN inserted_at")
        conn.execute("DROP TRIGGER content_items_au")
        conn.executescript("""
            CREATE TRIGGER content_items_au AFTER UPDATE ON content_items BEGIN
                INSERT INTO content_items_fts(
                    content_items_fts, rowid, name, description
                ) VALUES ('delete', OLD.rowid, OLD.name, OLD.description);
                INSERT INTO content_items_fts(rowid, name, description)
                VALUES (NEW.rowid, NEW.name, NEW.description);
            END;
            """)

        apply_schema(conn)
        apply_schema(conn)

        columns = {row[1] for row in conn.execute("PRAGMA table_info(content_items)")}
        assert "inserted_at" in columns
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(content_items)")}
        assert "idx_content_items_inserted_at" in indexes
        assert ci.get_content_item(conn, "legacy")["inserted_at"] is None

        ci.create_content_item(
            conn,
            "new",
            "New beta",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        inserted_at = ci.get_content_item(conn, "new")["inserted_at"]
        assert datetime.strptime(inserted_at, "%Y-%m-%dT%H:%M:%SZ")
        assert qe.search_by_keywords(conn, "beta")[0]["id"] == "new"

        ci.update_content_item(conn, "legacy", name="Legacy gamma")
        assert qe.search_by_keywords(conn, "gamma")[0]["id"] == "legacy"
        assert ci.get_content_item(conn, "legacy")["inserted_at"] is None

    def test_relevance_scores(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        bd.create_technical_challenge(conn, "tc1", "TC")
        ci.add_item_technical_challenge(conn, "item1", "tc1", "Good match", 80)
        tc_links = ci.list_item_technical_challenges(conn, "item1")
        assert len(tc_links) == 1
        assert tc_links[0]["relevance_score"] == 80
        assert tc_links[0]["justification"] == "Good match"


# -- Query engine --


class TestQueryEngine:
    @pytest.fixture(autouse=True)
    def _seed(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Alpha beta gamma",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=70,
        )
        ci.create_content_item(
            conn,
            "item2",
            "Beta delta epsilon",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=30,
        )

    def test_search_by_keywords(self, conn):
        results = qe.search_by_keywords(conn, "alpha")
        assert len(results) == 1
        assert results[0]["id"] == "item1"

    @pytest.mark.parametrize("query", ["", "   ", "\t\n"])
    def test_search_by_empty_keywords_returns_all_items(self, conn, query):
        results = qe.search_by_keywords(conn, query)
        assert [result["id"] for result in results] == ["item1", "item2"]

    def test_search_by_empty_keywords_applies_score_filter(self, conn):
        results = qe.search_by_keywords(conn, "", min_relevance=50)
        assert [result["id"] for result in results] == ["item1"]

    def test_search_by_influence_score(self, conn):
        results = qe.search_by_influence_score(conn, 50)
        assert len(results) == 1
        assert results[0]["id"] == "item1"

    def test_search_by_research_question(self, conn):
        ci.create_content_item(
            conn,
            "item3",
            "Linked item",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
            influence_score=90,
        )
        rd.create_research_domain(conn, "rd", "RD")
        rd.create_research_direction(conn, "dir", "Dir", "rd")
        rd.create_research_object(conn, "obj", "Obj", "dir")
        rd.create_research_question(conn, "q1", "Q1", "obj")
        ci.add_item_research_question(conn, "item3", "q1", "relevant", 85)
        results = qe.search_by_research_question(conn, "q1", min_score=80)
        assert len(results) == 1
        assert results[0]["id"] == "item3"

    def test_search_by_technical_challenge(self, conn):
        bd.create_technical_challenge(conn, "tc1", "TC")
        ci.add_item_technical_challenge(conn, "item1", "tc1", "match", 60)
        results = qe.search_by_technical_challenge(conn, "tc1", min_score=50)
        assert len(results) == 1
        assert results[0]["id"] == "item1"

    def test_search_by_research_topic(self, conn):
        rd.create_research_topic(conn, "topic1", "Topic")
        ci.add_item_research_topic(conn, "item2", "topic1", "match", 40)
        results = qe.search_by_research_topic(conn, "topic1", min_score=30)
        assert len(results) == 1
        assert results[0]["id"] == "item2"

    def test_fts5_boolean_query(self, conn):
        """FTS5 should support boolean operators."""
        # Both items have "beta", only item1 has "alpha"
        results = qe.search_by_keywords(conn, "alpha AND beta")
        assert len(results) == 1
        assert results[0]["id"] == "item1"


# -- Item ↔ constraints --


class TestItemConstraints:
    def test_add_list_remove_item_constraint(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        bd.create_constraint(conn, "c1", "Memory limit")
        ci.add_item_constraint(conn, "item1", "c1", "Violates", 20)
        links = ci.list_item_constraints(conn, "item1")
        assert len(links) == 1
        assert links[0]["id"] == "c1"
        assert links[0]["relevance_score"] == 20
        assert links[0]["justification"] == "Violates"
        ci.remove_item_constraint(conn, "item1", "c1")
        assert ci.list_item_constraints(conn, "item1") == []

    def test_add_item_constraint_duplicate(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        bd.create_constraint(conn, "c1", "Memory limit")
        ci.add_item_constraint(conn, "item1", "c1", "j", 20)
        with pytest.raises(sqlite3.IntegrityError):
            ci.add_item_constraint(conn, "item1", "c1", "j2", 30)

    def test_apply_schema_creates_item_constraints_on_old_db(self, conn):
        """apply_schema on a DB missing item_constraints creates the table."""
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        conn.execute("DROP TABLE item_constraints")
        conn.commit()
        apply_schema(conn)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(item_constraints)")}
        assert cols == {
            "content_id",
            "constraint_id",
            "justification",
            "relevance_score",
        }
        # Existing data intact
        assert conn.execute("SELECT COUNT(*) FROM content_items").fetchone()[0] == 1

    def test_search_by_constraint(self, conn):
        ci.create_source_type(conn, "paper", "Paper")
        ci.create_platform(conn, "arxiv", "Arxiv")
        ci.create_influence_metric(conn, "citations", "Citations")
        ci.create_content_item(
            conn,
            "item1",
            "Test Paper",
            source_type_id="paper",
            platform_id="arxiv",
            influence_metric_id="citations",
        )
        bd.create_constraint(conn, "c1", "Memory limit")
        ci.add_item_constraint(conn, "item1", "c1", "match", 40)
        results = qe.search_by_constraint(conn, "c1", min_score=30)
        assert len(results) == 1
        assert results[0]["id"] == "item1"
        assert "relevance_score" not in results[0]
        content_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(content_items)")
        }
        assert set(results[0]) == content_columns | {"matched_attributes"}
        assert results[0]["matched_attributes"] == [
            {
                "type": "constraint",
                "id": "c1",
                "relevance_score": 40,
                "justification": "match",
            }
        ]
        # Below threshold: excluded
        assert qe.search_by_constraint(conn, "c1", min_score=50) == []
