import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone


@contextmanager
def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, saved_at TEXT NOT NULL, filename TEXT NOT NULL,
                result TEXT NOT NULL, nutrition TEXT NOT NULL,
                original BLOB NOT NULL, annotated BLOB NOT NULL
            )
        """)
        yield connection


def save(path, record_id, filename, result, nutrition, original, annotated):
    with database(path) as connection:
        connection.execute(
            """INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO NOTHING""",
            (record_id, datetime.now(timezone.utc).isoformat(), filename,
             json.dumps(result, ensure_ascii=False, allow_nan=False),
             json.dumps(nutrition, ensure_ascii=False, allow_nan=False), original, annotated),
        )


def records(path):
    with database(path) as connection:
        rows = connection.execute(
            """SELECT id, saved_at, filename, result, nutrition FROM analyses
               ORDER BY saved_at DESC, id DESC"""
        )
        return [
            {**json.loads(result), "id": record_id, "saved_at": timestamp,
             "filename": name, "nutrition": json.loads(nutrition)}
            for record_id, timestamp, name, result, nutrition in rows
        ]


def photo(path, record_id):
    with database(path) as connection:
        row = connection.execute("SELECT annotated FROM analyses WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            raise LookupError("Сохранённая запись не найдена")
        return row[0]
