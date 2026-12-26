"""Database initialization and connection layer."""

import sqlite3
from pathlib import Path


def create_connection(db_path: str | Path) -> sqlite3.Connection:
    """Create and return a database connection."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_content_item_inserted_at(conn: sqlite3.Connection) -> None:
    """Add the insertion-time column before indexes that reference it."""
    columns = conn.execute("PRAGMA table_info(content_items)").fetchall()
    if columns and not any(column[1] == "inserted_at" for column in columns):
        conn.execute("ALTER TABLE content_items ADD COLUMN inserted_at TEXT")


def apply_schema(conn: sqlite3.Connection) -> None:
    """Apply the schema and upgrade existing tables without replacing their rows."""
    _ensure_content_item_inserted_at(conn)
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    conn.executescript(sql)
    conn.commit()
    # Replace trigger definitions so existing databases receive current behavior.
    for trigger_name, trigger_sql in _TRIGGERS.items():
        conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name}")
        conn.executescript(trigger_sql)
    conn.commit()


_TRIGGERS = {
    "content_items_ai": """
        CREATE TRIGGER content_items_ai AFTER INSERT ON content_items BEGIN
            INSERT INTO content_items_fts(rowid, name, description)
            VALUES (NEW.rowid, NEW.name, NEW.description);
        END;
    """,
    "content_items_ad": """
        CREATE TRIGGER content_items_ad AFTER DELETE ON content_items BEGIN
            INSERT INTO content_items_fts(content_items_fts, rowid, name, description)
            VALUES ('delete', OLD.rowid, OLD.name, OLD.description);
        END;
    """,
    "content_items_au": """
        CREATE TRIGGER content_items_au
        AFTER UPDATE OF name, description ON content_items BEGIN
            INSERT INTO content_items_fts(content_items_fts, rowid, name, description)
            VALUES ('delete', OLD.rowid, OLD.name, OLD.description);
            INSERT INTO content_items_fts(rowid, name, description)
            VALUES (NEW.rowid, NEW.name, NEW.description);
        END;
    """,
    "content_items_set_inserted_at": """
        CREATE TRIGGER content_items_set_inserted_at
        AFTER INSERT ON content_items
        FOR EACH ROW WHEN NEW.inserted_at IS NULL BEGIN
            UPDATE content_items
            SET inserted_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
            WHERE rowid = NEW.rowid;
        END;
    """,
}


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize database: create connection and apply schema if needed."""
    conn = create_connection(db_path)
    apply_schema(conn)
    return conn
