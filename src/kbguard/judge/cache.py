import json
import sqlite3
from pathlib import Path
from typing import Any


class JudgeCache:
    """Persists judge responses keyed by request hash, as a sqlite file
    inside one snapshot's own directory.

    Scoped to one snapshot, not shared across `kbguard scan` runs — each
    scan gets a fresh cache. What this buys: re-running checks/report/diff
    against the same already-written snapshot never re-pays for a judge
    call it already made.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def get(self, key: str) -> Any | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT response FROM judge_cache WHERE key = ?", (key,)).fetchone()
        finally:
            conn.close()
        return json.loads(row[0]) if row is not None else None

    def set(self, key: str, value: Any) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO judge_cache (key, response) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.execute("CREATE TABLE IF NOT EXISTS judge_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        return conn
