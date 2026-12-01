from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Lightweight, zero-dependency BM25Okapi sparse retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[dict[str, Any]] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.inverted_index: dict[str, list[tuple[int, int]]] = defaultdict(list)

    @classmethod
    def from_jsonl(cls, passages_path: str = "data/processed/passages.jsonl") -> "BM25Retriever":
        retriever = cls()
        p_file = Path(passages_path)
        if not p_file.exists():
            logger.warning("BM25 corpus %s not found; initialized empty.", passages_path)
            return retriever
        docs: list[dict[str, Any]] = []
        with open(p_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line))
        retriever.index_documents(docs)
        return retriever

    def index_documents(self, docs: list[dict[str, Any]]) -> int:
        self.docs = docs
        self.doc_len = []
        self.inverted_index = defaultdict(list)
        df: Counter[str] = Counter()

        for idx, doc in enumerate(docs):
            text = f"{doc.get('title', '')} {doc.get('text', '')}".strip()
            tokens = _tokenize(text)
            self.doc_len.append(len(tokens))
            tf = Counter(tokens)
            for term, freq in tf.items():
                df[term] += 1
                self.inverted_index[term].append((idx, freq))

        n_docs = len(docs)
        self.avgdl = (sum(self.doc_len) / n_docs) if n_docs > 0 else 1.0
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return n_docs

    def retrieve(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        if k <= 0 or not self.docs:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in set(q_tokens):
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for doc_idx, tf in self.inverted_index[term]:
                dl = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        results: list[dict[str, Any]] = []
        for doc_idx, score in ranked:
            doc = self.docs[doc_idx]
            results.append(
                {
                    "id": doc.get("id", f"bm25_{doc_idx}"),
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                    "is_supporting": doc.get("is_supporting", False),
                    "score": round(float(score), 4),
                    "bm25_score": round(float(score), 4),
                }
            )
        return results


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    k_rrf: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Fuse dense and sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    fused: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        pid = str(item.get("id") or hash(item.get("text", "")))
        entry = fused.setdefault(
            pid,
            {
                "id": pid,
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "is_supporting": item.get("is_supporting", False),
                "dense_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
                "retrieval_sources": [],
            },
        )
        entry["dense_score"] = round(float(item.get("score", 0.0)), 4)
        entry["rrf_score"] += dense_weight / (k_rrf + rank)
        if "dense" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("dense")

    for rank, item in enumerate(sparse_results, start=1):
        pid = str(item.get("id") or hash(item.get("text", "")))
        entry = fused.setdefault(
            pid,
            {
                "id": pid,
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "is_supporting": item.get("is_supporting", False),
                "dense_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
                "retrieval_sources": [],
            },
        )
        entry["bm25_score"] = round(float(item.get("bm25_score", item.get("score", 0.0))), 4)
        entry["rrf_score"] += sparse_weight / (k_rrf + rank)
        if "bm25" not in entry["retrieval_sources"]:
            entry["retrieval_sources"].append("bm25")

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
    for item in ranked:
        item["rrf_score"] = round(item["rrf_score"], 6)
        item["score"] = item["rrf_score"]
    return ranked


class CrossEncoderReranker:
    """Lazy-loaded lightweight cross-encoder reranker (CPU-compatible)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, passages: list[dict[str, Any]], top_k: int | None = None) -> list[dict[str, Any]]:
        if not passages:
            return []
        self._ensure_loaded()
        pairs = [(query, f"{p.get('title', '')}: {p.get('text', '')}".strip(": ")) for p in passages]
        scores = self._model.predict(pairs)
        rescored = []
        for p, s in zip(passages, scores):
            item = dict(p)
            item["rerank_score"] = round(float(s), 4)
            item["score"] = item["rerank_score"]
            rescored.append(item)
        rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return rescored[:top_k] if top_k is not None else rescored


class HybridRetriever:
    """Unified retriever supporting dense, sparse (BM25), hybrid (RRF), and optional reranking."""

    def __init__(
        self,
        dense_retriever: Any | None = None,
        sparse_retriever: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        enable_reranker: bool = False,
        k_rrf: int = 60,
        passages_path: str = "data/processed/passages.jsonl",
    ):
        self.dense = dense_retriever
        self.sparse = sparse_retriever or BM25Retriever.from_jsonl(passages_path)
        self.reranker = reranker or (CrossEncoderReranker() if enable_reranker else None)
        self.enable_reranker = enable_reranker
        self.k_rrf = k_rrf

    def retrieve(
        self,
        query: str,
        k: int = 8,
        strategy: str = "hybrid",
        candidate_multiplier: int = 2,
    ) -> list[dict[str, Any]]:
        if k <= 0:
            return []

        pool_k = max(k, k * candidate_multiplier) if (self.reranker and self.enable_reranker) else k

        if strategy == "sparse" or self.dense is None:
            results = self.sparse.retrieve(query, k=pool_k)
        elif strategy == "dense":
            results = self.dense.retrieve(query, k=pool_k)
            for r in results:
                r["dense_score"] = round(float(r.get("score", 0.0)), 4)
                r["retrieval_sources"] = ["dense"]
        else:
            dense_res = self.dense.retrieve(query, k=pool_k)
            sparse_res = self.sparse.retrieve(query, k=pool_k)
            results = reciprocal_rank_fusion(
                dense_res,
                sparse_res,
                k_rrf=self.k_rrf,
                top_k=pool_k,
            )

        if self.reranker is not None and self.enable_reranker and results:
            results = self.reranker.rerank(query, results, top_k=k)
        else:
            results = results[:k]

        return results
