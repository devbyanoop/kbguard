import json
import sqlite3
from pathlib import Path
from typing import Any


class JudgeCache:
    """Persists judge responses keyed by request hash in a sqlite file.
    The CLI uses one file for the whole project, so a re-scan only pays for
    content that changed.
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
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path)
        conn.execute("CREATE TABLE IF NOT EXISTS judge_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        return conn
