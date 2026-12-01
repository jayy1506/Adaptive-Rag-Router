from __future__ import annotations

import math
from typing import Any

from src.evaluation.metrics import normalize_answer


def passage_contains_answer(passage_text: str, answers: list[str]) -> bool:
    """Check whether any normalized gold answer appears in the normalized passage text."""
    if not answers or not passage_text:
        return False
    norm_text = normalize_answer(passage_text)
    for ans in answers:
        norm_ans = normalize_answer(ans)
        if norm_ans and norm_ans in norm_text:
            return True
    return False


def answer_in_passage_recall(passages: list[dict[str, Any]], answers: list[str], k: int) -> float:
    """1.0 if any of the top-k passages contains a gold answer, else 0.0."""
    top_k = passages[:k]
    return 1.0 if any(passage_contains_answer(p.get("text", ""), answers) for p in top_k) else 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for pid in top_k if pid in relevant_ids)
    return hits / len(relevant_ids)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    for rank, pid in enumerate(retrieved_ids[:k], start=1):
        if pid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for rank, pid in enumerate(retrieved_ids[:k], start=1):
        if pid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _infer_relevant_ids(record: dict[str, Any]) -> set[str]:
    """Extract gold relevant passage IDs from a query record using explicit supporting IDs or answer containment."""
    passages = record.get("passages", [])
    answers = record.get("answers", [])
    dataset = record.get("dataset", "")
    rel_ids: set[str] = set()

    if dataset == "hotpotqa":
        rel_ids = {p["id"] for p in passages if p.get("is_supporting") and p.get("id")}
    if not rel_ids:
        rel_ids = {p["id"] for p in passages if p.get("id") and passage_contains_answer(p.get("text", ""), answers)}
    return rel_ids


def evaluate_retrieval_batch(
    retriever: Any,
    records: list[dict[str, Any]],
    k_values: list[int] = (1, 3, 5, 8, 10, 15),
) -> dict[str, Any]:
    """Evaluate retrieval quality independently of generation across multiple K cutoffs."""
    max_k = max(k_values)
    metrics_by_k: dict[int, dict[str, list[float]]] = {
        k: {"recall": [], "mrr": [], "ndcg": [], "answer_recall": []} for k in k_values
    }

    for rec in records:
        query = rec["query"]
        answers = rec.get("answers", [])
        relevant_ids = _infer_relevant_ids(rec)
        retrieved = retriever.retrieve(query, k=max_k)
        retrieved_ids = [p.get("id", "") for p in retrieved]

        for k in k_values:
            metrics_by_k[k]["answer_recall"].append(answer_in_passage_recall(retrieved, answers, k))
            metrics_by_k[k]["recall"].append(recall_at_k(retrieved_ids, relevant_ids, k))
            metrics_by_k[k]["mrr"].append(mrr_at_k(retrieved_ids, relevant_ids, k))
            metrics_by_k[k]["ndcg"].append(ndcg_at_k(retrieved_ids, relevant_ids, k))

    summary: dict[str, dict[str, float]] = {}
    for k in k_values:
        n = max(1, len(records))
        summary[f"k_{k}"] = {
            "recall": round(sum(metrics_by_k[k]["recall"]) / n, 4),
            "mrr": round(sum(metrics_by_k[k]["mrr"]) / n, 4),
            "ndcg": round(sum(metrics_by_k[k]["ndcg"]) / n, 4),
            "answer_in_passage_recall": round(sum(metrics_by_k[k]["answer_recall"]) / n, 4),
        }
    return {"num_queries": len(records), "by_k": summary}


def debug_retrieval(
    retriever: Any,
    query: str,
    answers: list[str] | None = None,
    k: int = 8,
) -> dict[str, Any]:
    """Return detailed retrieval diagnostics for a single query."""
    passages = retriever.retrieve(query, k=k)
    ans_list = answers or []
    docs_debug = []
    for idx, p in enumerate(passages, start=1):
        contains = passage_contains_answer(p.get("text", ""), ans_list) if ans_list else None
        docs_debug.append(
            {
                "rank": idx,
                "id": p.get("id"),
                "title": p.get("title", ""),
                "score": round(float(p.get("score", 0.0)), 4),
                "contains_answer": contains,
                "text_preview": p.get("text", "")[:220],
            }
        )
    return {
        "query": query,
        "k": k,
        "expected_answers": ans_list,
        "retrieval_hit": any(d["contains_answer"] for d in docs_debug) if ans_list else None,
        "retrieved": docs_debug,
    }
