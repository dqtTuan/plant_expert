"""Read and append conversation turns in SQLite."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def load_turns(db_path: Path, chat_id: str) -> list[tuple[str, dict]]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS chat_turns (
            id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, question TEXT NOT NULL, advice TEXT NOT NULL
        )""")
        rows = db.execute(
            "SELECT question, advice FROM chat_turns WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()
    return [(question, json.loads(advice)) for question, advice in rows]


def append_turn(db_path: Path, chat_id: str, question: str, advice: dict) -> None:
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        db.execute(
            "INSERT INTO chat_turns (chat_id, question, advice) VALUES (?, ?, ?)",
            (chat_id, question, json.dumps(advice, ensure_ascii=False)),
        )
