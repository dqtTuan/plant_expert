"""Read, list, delete, and append conversation turns in SQLite."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def _ensure_table(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS chat_turns (
        id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, question TEXT NOT NULL, advice TEXT NOT NULL
    )""")


def load_turns(db_path: Path, chat_id: str) -> list[tuple[str, dict]]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        _ensure_table(db)
        rows = db.execute(
            "SELECT question, advice FROM chat_turns WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()
    return [(question, json.loads(advice)) for question, advice in rows]


def append_turn(db_path: Path, chat_id: str, question: str, advice: dict) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        _ensure_table(db)
        db.execute(
            "INSERT INTO chat_turns (chat_id, question, advice) VALUES (?, ?, ?)",
            (chat_id, question, json.dumps(advice, ensure_ascii=False)),
        )


def list_conversations(db_path: Path, limit: int = 30) -> list[dict]:
    """Return recent conversations ordered by latest activity."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        _ensure_table(db)
        rows = db.execute(
            """
            SELECT
                c.chat_id,
                (SELECT t.question FROM chat_turns t WHERE t.chat_id = c.chat_id ORDER BY t.id ASC LIMIT 1) AS title,
                COUNT(*) AS turn_count,
                MAX(c.id) AS last_id
            FROM chat_turns c
            GROUP BY c.chat_id
            ORDER BY last_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {"chat_id": chat_id, "title": title or "Cuộc trò chuyện", "turn_count": int(turn_count)}
        for chat_id, title, turn_count, _ in rows
    ]


def delete_conversation(db_path: Path, chat_id: str) -> None:
    """Delete all turns belonging to a conversation."""
    if not db_path.exists():
        return
    with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
        _ensure_table(db)
        db.execute("DELETE FROM chat_turns WHERE chat_id = ?", (chat_id,))
