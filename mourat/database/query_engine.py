"""Query engine for content retrieval."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable

from mourat.database.content_item import _validate_insertion_time_bound


def _normalize_ids(ids: Iterable[str] | None) -> tuple[str, ...]:
    """Convert an ID collection to parameters and accept one legacy string ID."""
    if ids is None:
        return ()
    if isinstance(ids, str):
        return (ids,)
    return tuple(ids)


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
    list combine with OR. All bounds are inclusive. Results contain only
    content-item columns and are ordered by content-item ID.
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

    attribute_filters = (
        (technical_challenge_ids, "item_technical_challenges", "challenge_id"),
        (constraint_ids, "item_constraints", "constraint_id"),
        (research_topic_ids, "item_research_topics", "topic_id"),
        (research_question_ids, "item_research_questions", "question_id"),
    )
    for ids, table, id_column in attribute_filters:
        normalized_ids = _normalize_ids(ids)
        if not normalized_ids:
            continue
        placeholders = ", ".join("?" for _ in normalized_ids)
        predicate = (
            f"EXISTS (SELECT 1 FROM {table} "
            f"WHERE content_id = ci.id AND {id_column} IN ({placeholders})"
        )
        params.extend(normalized_ids)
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
    return [dict(row) for row in rows]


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
