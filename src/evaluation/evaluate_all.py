from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import evaluate_prediction
from src.generation.generator import RAGGenerator
from src.pipeline.adaptive import AdaptiveRetrievalPipeline
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.indexer import ChromaRetriever
from src.retrieval.metrics import answer_in_passage_recall
from src.verification.verifier import AnswerVerifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_benchmark(
    test_path: str = "data/processed/test.jsonl",
    output_json: str = "results/final_benchmark_v2.json",
    output_csv: str = "results/final_benchmark_v2.csv",
    sample_limit: int | None = None,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Run controlled benchmark separating cached vs uncached runs and tracking errors explicitly."""
    test_file = Path(test_path)
    if not test_file.exists():
        raise FileNotFoundError(f"Test split not found at {test_path}")

    records = [json.loads(line) for line in open(test_file, "r", encoding="utf-8") if line.strip()]
    if sample_limit:
        records = records[:sample_limit]

    logger.info(f"Running V2 benchmark ({'cached' if use_cache else 'uncached'}) on {len(records)} queries...")

    dense = ChromaRetriever()
    hybrid = HybridRetriever(dense_retriever=dense, enable_reranker=False)
    generator = RAGGenerator(mode="benchmark")
    verifier = AnswerVerifier()
    pipeline = AdaptiveRetrievalPipeline(retriever=hybrid, generator=generator, use_hybrid=True)

    fixed_policies = [
        (0, "baseline_k0", "dense"),
        (3, "baseline_k3", "dense"),
        (5, "baseline_k5", "dense"),
        (8, "baseline_k8", "dense"),
        (10, "baseline_k10", "dense"),
        (8, "hybrid_k8", "hybrid"),
        (15, "oracle_k15", "dense"),
    ]
    systems = [name for _, name, _ in fixed_policies] + ["adaptive_router_v2"]
    per_system: dict[str, list[dict[str, Any]]] = {s: [] for s in systems}

    for idx, rec in enumerate(records):
        query = rec["query"]
        answers = rec["answers"]
        if (idx + 1) % 50 == 0 or idx == 0:
            logger.info(f"Query {idx + 1}/{len(records)}: {query[:60]!r}")

        for k_val, sys_name, strat in fixed_policies:
            t0_ret = time.perf_counter()
            if k_val <= 0:
                passages = []
            elif strat == "hybrid":
                passages = hybrid.retrieve(query, k=k_val, strategy="hybrid")
            else:
                passages = dense.retrieve(query, k=k_val)
            ret_ms = (time.perf_counter() - t0_ret) * 1000.0

            t0_gen = time.perf_counter()
            gen_res = generator.generate(query=query, passages=passages, k=k_val, use_cache=use_cache, mode="benchmark")
            gen_ms = (time.perf_counter() - t0_gen) * 1000.0

            status = gen_res.get("status", "ok")
            m_res = evaluate_prediction(gen_res["answer"], answers) if status == "ok" else {"em": 0.0, "f1": 0.0}
            ver = verifier.verify(gen_res["answer"], passages, k_val) if status == "ok" else None

            per_system[sys_name].append({
                "em": m_res["em"],
                "f1": m_res["f1"],
                "retrieval_recall": answer_in_passage_recall(passages, answers, k_val) if k_val > 0 else 0.0,
                "faithful": float(ver.is_grounded) if ver else 0.0,
                "abstained": float(ver.abstained) if ver else 0.0,
                "api_error": float(status != "ok"),
                "cached": float(bool(gen_res.get("cached", False))),
                "tokens_in": gen_res["tokens_in"],
                "tokens_out": gen_res["tokens_out"],
                "total_tokens": gen_res["tokens_in"] + gen_res["tokens_out"],
                "executed_k": k_val,
                "total_latency_ms": ret_ms + gen_ms,
            })

        adapt = pipeline.run(query, use_cache=use_cache, mode="benchmark")
        a_m = evaluate_prediction(adapt.answer, answers) if adapt.status == "ok" else {"em": 0.0, "f1": 0.0}
        per_system["adaptive_router_v2"].append({
            "em": a_m["em"],
            "f1": a_m["f1"],
            "retrieval_recall": answer_in_passage_recall(adapt.passages, answers, max(1, adapt.executed_k)) if adapt.executed_k > 0 else 0.0,
            "faithful": float(adapt.verification.get("is_grounded", False)),
            "abstained": float(adapt.verification.get("abstained", False)),
            "api_error": float(adapt.status != "ok"),
            "cached": float(adapt.cached),
            "tokens_in": adapt.prompt_tokens,
            "tokens_out": adapt.completion_tokens,
            "total_tokens": adapt.total_tokens,
            "executed_k": adapt.executed_k,
            "total_latency_ms": adapt.total_latency_ms,
        })

    summary_rows: list[dict[str, Any]] = []
    for sys_name in systems:
        items = per_system[sys_name]
        lats = [r["total_latency_ms"] for r in items]
        summary_rows.append({
            "system": sys_name,
            "cache_mode": "cached" if use_cache else "uncached",
            "exact_match": round(float(np.mean([r["em"] for r in items])), 4),
            "token_f1": round(float(np.mean([r["f1"] for r in items])), 4),
            "retrieval_recall": round(float(np.mean([r["retrieval_recall"] for r in items])), 4),
            "faithfulness": round(float(np.mean([r["faithful"] for r in items])), 4),
            "avg_executed_k": round(float(np.mean([r["executed_k"] for r in items])), 2),
            "avg_total_tokens": round(float(np.mean([r["total_tokens"] for r in items])), 1),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
            "cache_hit_rate": round(float(np.mean([r["cached"] for r in items])), 4),
            "api_error_rate": round(float(np.mean([r["api_error"] for r in items])), 4),
            "abstention_rate": round(float(np.mean([r["abstained"] for r in items])), 4),
        })

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return {"summary": summary_rows, "num_queries": len(records)}


if __name__ == "__main__":
    cached_flag = "--cached" in sys.argv
    run_benchmark(use_cache=cached_flag)
