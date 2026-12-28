"""Query engine for content retrieval."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import NamedTuple

from mourat.database.content_item import _validate_insertion_time_bound


class _AttributeFilter(NamedTuple):
    """A normalized research-attribute filter and its link-table mapping."""

    attribute_type: str
    table: str
    id_column: str
    ids: tuple[str, ...]


def _normalize_ids(ids: Iterable[str] | None) -> tuple[str, ...]:
    """Convert an ID collection to parameters and accept one legacy string ID."""
    if ids is None:
        return ()
    if isinstance(ids, str):
        return (ids,)
    return tuple(ids)


def _add_matched_attributes(
    conn: sqlite3.Connection,
    results: list[dict],
    attribute_filters: list[_AttributeFilter],
    min_relevance_score: int | None,
) -> None:
    """Attach qualifying attribute links to content-item search results."""
    if not results or not attribute_filters:
        return

    content_ids = [result["id"] for result in results]
    content_placeholders = ", ".join("?" for _ in content_ids)
    selects: list[str] = []
    params: list = []

    for attribute_filter in attribute_filters:
        id_placeholders = ", ".join("?" for _ in attribute_filter.ids)
        select = (
            f"SELECT content_id, "
            f"'{attribute_filter.attribute_type}' AS attribute_type, "
            f"{attribute_filter.id_column} AS attribute_id, "
            "relevance_score, justification "
            f"FROM {attribute_filter.table} "
            f"WHERE content_id IN ({content_placeholders}) "
            f"AND {attribute_filter.id_column} IN ({id_placeholders})"
        )
        params.extend(content_ids)
        params.extend(attribute_filter.ids)
        if min_relevance_score is not None:
            select += " AND relevance_score >= ?"
            params.append(min_relevance_score)
        selects.append(select)

    sql = " UNION ALL ".join(selects)
    sql += " ORDER BY content_id, attribute_type, attribute_id"
    matched_attributes: dict[str, list[dict]] = {
        content_id: [] for content_id in content_ids
    }
    for row in conn.execute(sql, params):
        matched_attributes[row["content_id"]].append(
            {
                "type": row["attribute_type"],
                "id": row["attribute_id"],
                "relevance_score": row["relevance_score"],
                "justification": row["justification"],
            }
        )

    for result in results:
        result["matched_attributes"] = matched_attributes[result["id"]]


def search_content_items(
    conn: sqlite3.Connection,
    keyword_query: str | None = None,
    technical_challenge_ids: Iterable[str] | None = None,
    constraint_ids: Iterable[str] | None = None,
    research_topic_ids: Iterable[str] | None = None,
    research_question_ids: Iterable[str] | None = None,
    min_influence_score: int | None = None,
    max_influence_score: int | None = None,
    min_relevance_score: int | None = None,
    inserted_since: str | None = None,
    inserted_until: str | None = None,
) -> list[dict]:
    """Return content items that satisfy every active filter.

    Different filter kinds combine with AND. IDs within one research-attribute
    list combine with OR. All bounds are inclusive. Results are ordered by
    content-item ID. Active research-attribute filters add a matched_attributes
    list containing only their qualifying links, sorted by type and attribute ID.
    """
    if inserted_since is not None:
        _validate_insertion_time_bound(inserted_since, "inserted_since")
    if inserted_until is not None:
        _validate_insertion_time_bound(inserted_until, "inserted_until")

    sql = "SELECT ci.* FROM content_items ci"
    predicates: list[str] = []
    params: list = []

    if keyword_query and keyword_query.strip():
        sql += " JOIN content_items_fts fts ON ci.rowid = fts.rowid"
        predicates.append("content_items_fts MATCH ?")
        params.append(keyword_query)

    attribute_filter_definitions = (
        (technical_challenge_ids, "tc", "item_technical_challenges", "challenge_id"),
        (constraint_ids, "constraint", "item_constraints", "constraint_id"),
        (research_topic_ids, "topic", "item_research_topics", "topic_id"),
        (research_question_ids, "rq", "item_research_questions", "question_id"),
    )
    active_attribute_filters: list[_AttributeFilter] = []
    for ids, attribute_type, table, id_column in attribute_filter_definitions:
        normalized_ids = _normalize_ids(ids)
        if not normalized_ids:
            continue
        active_attribute_filters.append(
            _AttributeFilter(attribute_type, table, id_column, normalized_ids)
        )

    for attribute_filter in active_attribute_filters:
        placeholders = ", ".join("?" for _ in attribute_filter.ids)
        predicate = (
            f"EXISTS (SELECT 1 FROM {attribute_filter.table} "
            f"WHERE content_id = ci.id "
            f"AND {attribute_filter.id_column} IN ({placeholders})"
        )
        params.extend(attribute_filter.ids)
        if min_relevance_score is not None:
            predicate += " AND relevance_score >= ?"
            params.append(min_relevance_score)
        predicate += ")"
        predicates.append(predicate)

    if min_influence_score is not None:
        predicates.append("ci.influence_score >= ?")
        params.append(min_influence_score)
    if max_influence_score is not None:
        predicates.append("ci.influence_score <= ?")
        params.append(max_influence_score)
    if inserted_since is not None:
        predicates.append("ci.inserted_at >= ?")
        params.append(inserted_since)
    if inserted_until is not None:
        predicates.append("ci.inserted_at <= ?")
        params.append(inserted_until)

    if predicates:
        sql += " WHERE " + " AND ".join(predicates)
    sql += " ORDER BY ci.id"

    rows = conn.execute(sql, params).fetchall()
    results = [dict(row) for row in rows]
    _add_matched_attributes(
        conn, results, active_attribute_filters, min_relevance_score
    )
    return results


def search_by_keywords(
    conn: sqlite3.Connection, query: str, min_relevance: int | None = None
) -> list[dict]:
    """Full-text search via FTS5 with the legacy influence-score argument."""
    return search_content_items(
        conn,
        keyword_query=query,
        min_influence_score=min_relevance,
    )


def search_by_research_question(
    conn: sqlite3.Connection, question_id: str, min_score: int | None = None
) -> list[dict]:
    """Retrieve content items linked to a research question."""
    return search_content_items(
        conn,
        research_question_ids=[question_id],
        min_relevance_score=min_score,
    )


def search_by_technical_challenge(
    conn: sqlite3.Connection, challenge_id: str, min_score: int | None = None
) -> list[dict]:
    """Retrieve content items linked to a technical challenge."""
    return search_content_items(
        conn,
        technical_challenge_ids=[challenge_id],
        min_relevance_score=min_score,
    )


def search_by_research_topic(
    conn: sqlite3.Connection, topic_id: str, min_score: int | None = None
) -> list[dict]:
    """Retrieve content items linked to a research topic."""
    return search_content_items(
        conn,
        research_topic_ids=[topic_id],
        min_relevance_score=min_score,
    )


def search_by_constraint(
    conn: sqlite3.Connection, constraint_id: str, min_score: int | None = None
) -> list[dict]:
    """Retrieve content items linked to a constraint."""
    return search_content_items(
        conn,
        constraint_ids=[constraint_id],
        min_relevance_score=min_score,
    )


def search_by_influence_score(
    conn: sqlite3.Connection, min_score: int, max_score: int = 100
) -> list[dict]:
    """Retrieve content items filtered by influence score range."""
    return search_content_items(
        conn,
        min_influence_score=min_score,
        max_influence_score=max_score,
    )
