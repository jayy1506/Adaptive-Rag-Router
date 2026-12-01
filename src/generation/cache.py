import hashlib
import json
import sqlite3
import threading
from pathlib import Path


class GenerationCache:
    """Thread-safe persistent cache for LLM responses using SQLite."""

    def __init__(self, db_path: str = "data/llm_cache.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self):
        with self._lock, self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT,
                    k INTEGER,
                    answer TEXT,
                    tokens_in INTEGER,
                    tokens_out INTEGER,
                    latency_ms REAL,
                    metadata_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        query: str,
        k: int,
        context_passages: list[str],
        provider: str = "gemini",
        model: str = "gemini-2.5-flash",
        mode: str = "benchmark",
        prompt_version: str = "v2",
        corpus_version: str = "v1",
    ) -> str:
        """Deterministic hash incorporating query, k, provider, model, mode, prompt, corpus, and passages."""
        raw = (
            f"p={provider}::m={model}::mode={mode}::pv={prompt_version}::cv={corpus_version}"
            f"::q={query.strip().lower()}::k={k}::"
            + "||".join(context_passages)
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> dict | None:
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT answer, tokens_in, tokens_out, latency_ms, metadata_json
                FROM response_cache WHERE cache_key = ?
                """,
                (cache_key,),
            )
            row = cur.fetchone()
            if row:
                self.hits += 1
                meta = json.loads(row[4]) if row[4] else {}
                # Never serve contaminated error or fallback entries if any exist from v1
                if meta.get("status") == "error" or meta.get("is_fallback"):
                    self.misses += 1
                    self.hits -= 1
                    return None
                return {
                    "answer": row[0],
                    "tokens_in": row[1],
                    "tokens_out": row[2],
                    "latency_ms": row[3],
                    "metadata": meta,
                    "cached": True,
                    "status": "ok",
                    "error": None,
                }
        self.misses += 1
        return None

    def set(
        self,
        cache_key: str,
        query: str,
        k: int,
        answer: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        metadata: dict | None = None,
    ):
        meta = metadata or {}
        if meta.get("status") == "error" or meta.get("is_fallback"):
            return
        with self._lock, self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO response_cache
                (cache_key, query, k, answer, tokens_in, tokens_out, latency_ms, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    query,
                    k,
                    answer,
                    tokens_in,
                    tokens_out,
                    latency_ms,
                    json.dumps(meta),
                ),
            )
            conn.commit()

    def clear(self):
        with self._lock, self._get_connection() as conn:
            conn.execute("DELETE FROM response_cache")
            conn.commit()

    def count(self) -> int:
        with self._lock, self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM response_cache")
            return cur.fetchone()[0]

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "entries": self.count(),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }
