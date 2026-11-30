"""Progress ledger for resumable, unit-by-unit work (docs/ARCHITECTURE.md §3.4).

The LLM cache prevents paying twice for the same request; the ledger records which *units of work*
(a document, an entity pair, a question...) are finished, together with their outputs, so a long
generation can be resumed without recomputing or re-parsing anything.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class ProgressLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS units ("
            " namespace TEXT NOT NULL, key TEXT NOT NULL, status TEXT NOT NULL,"
            " payload TEXT, updated_at REAL NOT NULL, PRIMARY KEY (namespace, key))"
        )
        self._conn.commit()

    def mark(self, namespace: str, key: str, status: str = "done", payload: Any = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO units (namespace, key, status, payload, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (namespace, key, status, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            self._conn.commit()

    def status(self, namespace: str, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM units WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        return None if row is None else str(row[0])

    def is_done(self, namespace: str, key: str) -> bool:
        return self.status(namespace, key) == "done"

    def payload(self, namespace: str, key: str) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM units WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        return None if row is None or row[0] is None else json.loads(row[0])

    def items(self, namespace: str, status: str | None = "done") -> Iterator[tuple[str, Any]]:
        query = "SELECT key, payload FROM units WHERE namespace = ?"
        args: tuple[Any, ...] = (namespace,)
        if status is not None:
            query += " AND status = ?"
            args = (namespace, status)
        with self._lock:
            rows = self._conn.execute(query + " ORDER BY key", args).fetchall()
        for key, payload in rows:
            yield str(key), (None if payload is None else json.loads(payload))

    def count(self, namespace: str, status: str | None = "done") -> int:
        return sum(1 for _ in self.items(namespace, status))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
