"""Retrieve content items from the database via CLI."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig
from rich.table import Table

from mourat.database import create_connection
from mourat.database.query_engine import search_content_items
from mourat.utils.common import get_config_path
from mourat.utils.console import console

logger = logging.getLogger("mourat")

CONFIG_NAME = "config_retrieve_content"


def run_query(conn, cfg):
    """Execute all configured search filters and display results."""
    results = search_content_items(
        conn,
        keyword_query=cfg.get("keyword_query"),
        technical_challenge_ids=cfg.get("technical_challenge_ids"),
        constraint_ids=cfg.get("constraint_ids"),
        research_topic_ids=cfg.get("research_topic_ids"),
        research_question_ids=cfg.get("research_question_ids"),
        min_influence_score=cfg.get("min_influence_score"),
        max_influence_score=cfg.get("max_influence_score"),
        min_relevance_score=cfg.get("min_relevance_score"),
        inserted_since=cfg.get("inserted_since"),
        inserted_until=cfg.get("inserted_until"),
    )

    if not results:
        console.print("No content items found.")
        return

    table = Table(title=f"Found {len(results)} content item(s)")
    table.add_column("ID", style="cyan", overflow="fold")
    table.add_column("Name", style="green")
    table.add_column("Score", justify="right")
    table.add_column("URL", overflow="fold")

    for item in results:
        score = (
            str(item["influence_score"])
            if item["influence_score"] is not None
            else "N/A"
        )
        url = item["url"] or ""
        table.add_row(item["id"], item["name"], score, url)

    console.print(table)


def retrieve_content(cfg: DictConfig) -> None:
    db_path = cfg.get("db_path")
    if db_path is None:
        logger.error(
            "Database path not set in config (db_path). "
            "Set db_path in config_retrieve_content.yaml or via Hydra override."
        )
        return

    db_path = Path(db_path)
    if not db_path.exists():
        logger.error(
            "Database not found: %s. "
            "Create the database first before running retrieve_content.",
            db_path,
        )
        return

    conn = create_connection(db_path)
    try:
        run_query(conn, cfg)
    finally:
        conn.close()


if __name__ == "__main__":
    hydra.main(
        config_path=str(get_config_path()),
        config_name=CONFIG_NAME,
        version_base="1.3",
    )(retrieve_content)()
