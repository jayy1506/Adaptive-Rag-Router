from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class LayeredCache:
    """Independent SQLite-backed cache layers (embedding, retrieval, generation, verification) with TTL."""

    VALID_LAYERS = ("embedding", "retrieval", "generation", "verification")

    def __init__(self, db_path: str = "data/layered_cache.sqlite", default_ttl_s: int = 86400):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_s = default_ttl_s
        self._lock = threading.Lock()
        self.stats_counter: dict[str, dict[str, int]] = {
            layer: {"hits": 0, "misses": 0} for layer in self.VALID_LAYERS
        }
        self._init_db()

    def _init_db(self):
        with self._lock, sqlite3.connect(str(self.db_path), check_same_thread=False) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS layered_cache (
                    layer TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (layer, cache_key)
                )
                """
            )
            conn.commit()

    @staticmethod
    def hash_payload(payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, layer: str, key: str) -> Any | None:
        if layer not in self.VALID_LAYERS:
            raise ValueError(f"Invalid cache layer: {layer}")
        now = time.time()
        with self._lock, sqlite3.connect(str(self.db_path), check_same_thread=False) as conn:
            row = conn.execute(
                "SELECT value_json, expires_at FROM layered_cache WHERE layer = ? AND cache_key = ?",
                (layer, key),
            ).fetchone()
            if not row:
                self.stats_counter[layer]["misses"] += 1
                return None
            value_json, expires_at = row
            if expires_at < now:
                conn.execute("DELETE FROM layered_cache WHERE layer = ? AND cache_key = ?", (layer, key))
                conn.commit()
                self.stats_counter[layer]["misses"] += 1
                return None
            self.stats_counter[layer]["hits"] += 1
            return json.loads(value_json)

    def set(self, layer: str, key: str, value: Any, ttl_s: int | None = None):
        if layer not in self.VALID_LAYERS:
            raise ValueError(f"Invalid cache layer: {layer}")
        now = time.time()
        expires_at = now + (ttl_s if ttl_s is not None else self.default_ttl_s)
        with self._lock, sqlite3.connect(str(self.db_path), check_same_thread=False) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO layered_cache (layer, cache_key, value_json, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (layer, key, json.dumps(value), expires_at, now),
            )
            conn.commit()

    def invalidate_layer(self, layer: str):
        with self._lock, sqlite3.connect(str(self.db_path), check_same_thread=False) as conn:
            conn.execute("DELETE FROM layered_cache WHERE layer = ?", (layer,))
            conn.commit()

    def summary(self) -> dict[str, Any]:
        with self._lock, sqlite3.connect(str(self.db_path), check_same_thread=False) as conn:
            rows = conn.execute("SELECT layer, COUNT(*) FROM layered_cache GROUP BY layer").fetchall()
        counts = {r[0]: r[1] for r in rows}
        return {
            layer: {
                "entries": counts.get(layer, 0),
                **self.stats_counter[layer],
            }
            for layer in self.VALID_LAYERS
        }
