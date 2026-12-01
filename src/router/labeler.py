from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.data.schema import UnifiedQueryRecord
from src.evaluation.metrics import evaluate_prediction
from src.generation.generator import RAGGenerator
from src.retrieval.indexer import ChromaRetriever
from src.retrieval.metrics import answer_in_passage_recall

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

UNANSWERABLE_LABEL = -1


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assign_cheapest_k(
    k_scores: dict[int, dict[str, Any]],
    candidate_k_values: list[int],
    f1_threshold: float = 0.5,
    allow_unanswerable: bool = True,
) -> int:
    """Assign the minimal (cheapest) k that achieves correctness (F1 >= threshold or EM == 1.0).

    Does not assume monotonicity across k. If no k satisfies the quality threshold,
    returns UNANSWERABLE_LABEL (-1) when allow_unanswerable=True instead of blindly
    assigning the maximum k.
    """
    for k in sorted(candidate_k_values):
        scores = k_scores.get(k, {"em": 0.0, "f1": 0.0})
        if scores.get("status") == "error":
            continue
        if scores.get("em", 0.0) >= 1.0 or scores.get("f1", 0.0) >= f1_threshold:
            return k

    if allow_unanswerable:
        return UNANSWERABLE_LABEL

    # Legacy fallback if caller explicitly disables unanswerable
    best_k = sorted(candidate_k_values)[0]
    best_f1 = -1.0
    for k in sorted(candidate_k_values):
        f1 = k_scores.get(k, {}).get("f1", 0.0)
        if f1 > best_f1:
            best_f1 = f1
            best_k = k
    return best_k


def classify_failure_reason(
    k_evaluations: dict[int, dict[str, Any]],
    retrieval_hit_max_k: bool,
    optimal_k: int,
) -> str:
    """Distinguish between ok, generator_error, retrieval_miss, and insufficient_evidence."""
    if optimal_k != UNANSWERABLE_LABEL:
        return "ok"
    if any(ev.get("status") == "error" for ev in k_evaluations.values()):
        return "generator_error"
    if not retrieval_hit_max_k:
        return "retrieval_miss"
    return "insufficient_evidence"


def label_dataset(
    input_path: str,
    output_path: str,
    candidate_k: list[int],
    retriever: ChromaRetriever,
    generator: RAGGenerator,
    f1_threshold: float = 0.5,
    max_records: int | None = None,
    force_relabel: bool = False,
) -> dict[str, Any]:
    in_file = Path(input_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    existing_records: dict[str, dict[str, Any]] = {}
    if out_file.exists() and not force_relabel:
        with open(out_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing_records[item["query_id"]] = item
        logger.info(f"Resuming {output_path}: found {len(existing_records)} already labeled records.")

    queries: list[UnifiedQueryRecord] = []
    with open(in_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(UnifiedQueryRecord.model_validate_json(line))

    if max_records:
        queries = queries[:max_records]

    total_queries = len(queries)
    logger.info(f"Labeling {total_queries} queries from {input_path} across candidate k={candidate_k}...")

    labeled_items: list[dict[str, Any]] = list(existing_records.values()) if not force_relabel else []
    label_counts: dict[int, int] = {k: 0 for k in candidate_k}
    label_counts[UNANSWERABLE_LABEL] = 0
    failure_counts: dict[str, int] = {}

    with open(out_file, "w" if force_relabel or not existing_records else "a", encoding="utf-8") as out_f:
        for idx, q in enumerate(queries):
            existing = existing_records.get(q.query_id)
            if existing and not force_relabel:
                existing_evals = existing.get("k_evaluations", {})
                if all(str(k) in existing_evals or k in existing_evals for k in candidate_k):
                    opt_k = int(existing["optimal_k"])
                    label_counts[opt_k] = label_counts.get(opt_k, 0) + 1
                    reason = existing.get("failure_reason", "ok" if opt_k != UNANSWERABLE_LABEL else "unknown")
                    failure_counts[reason] = failure_counts.get(reason, 0) + 1
                    continue

            k_evaluations: dict[int, dict[str, Any]] = {}
            k_scores_summary: dict[int, dict[str, Any]] = {}

            max_k = max(candidate_k)
            all_retrieved = retriever.retrieve(q.query, k=max_k) if max_k > 0 else []
            retrieval_hit_max = bool(answer_in_passage_recall(all_retrieved, q.answers, max_k))

            for k in sorted(candidate_k):
                passages_k = all_retrieved[:k] if k > 0 else []
                gen_res = generator.generate(q.query, k=k, passages=passages_k, use_cache=True, mode="benchmark")
                scores = (
                    evaluate_prediction(gen_res["answer"], q.answers)
                    if gen_res.get("status", "ok") == "ok"
                    else {"em": 0.0, "f1": 0.0}
                )

                k_evaluations[k] = {
                    "answer": gen_res["answer"],
                    "em": scores["em"],
                    "f1": scores["f1"],
                    "tokens": gen_res["tokens_in"] + gen_res["tokens_out"],
                    "latency_ms": gen_res["latency_ms"],
                    "status": gen_res.get("status", "ok"),
                }
                k_scores_summary[k] = {**scores, "status": gen_res.get("status", "ok")}

            optimal_k = assign_cheapest_k(k_scores_summary, candidate_k, f1_threshold=f1_threshold, allow_unanswerable=True)
            reason = classify_failure_reason(k_evaluations, retrieval_hit_max, optimal_k)
            label_counts[optimal_k] = label_counts.get(optimal_k, 0) + 1
            failure_counts[reason] = failure_counts.get(reason, 0) + 1

            record = {
                "query_id": q.query_id,
                "query": q.query,
                "answers": q.answers,
                "dataset": q.dataset,
                "optimal_k": optimal_k,
                "failure_reason": reason,
                "retrieval_hit_max_k": retrieval_hit_max,
                "k_evaluations": k_evaluations,
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            labeled_items.append(record)

            if (idx + 1) % 50 == 0 or (idx + 1) == total_queries:
                logger.info(
                    f"Processed {idx + 1}/{total_queries} queries. "
                    f"Distribution: {label_counts} | Reasons: {failure_counts}"
                )

    return {
        "total": len(labeled_items),
        "distribution": {str(k): v for k, v in label_counts.items()},
        "failure_reasons": failure_counts,
        "output_path": str(out_file),
    }


def run_labeling(force_relabel: bool = False):
    cfg = load_config()
    candidate_k = cfg.get("router", {}).get("candidate_k_values", [0, 3, 8, 15])
    retriever = ChromaRetriever()
    generator = RAGGenerator()

    val_stats = label_dataset(
        input_path="data/processed/val.jsonl",
        output_path="data/processed/val_labeled.jsonl",
        candidate_k=candidate_k,
        retriever=retriever,
        generator=generator,
        force_relabel=force_relabel,
    )

    train_stats = label_dataset(
        input_path="data/processed/train.jsonl",
        output_path="data/processed/train_labeled.jsonl",
        candidate_k=candidate_k,
        retriever=retriever,
        generator=generator,
        force_relabel=force_relabel,
    )

    summary = {
        "candidate_k": candidate_k,
        "val": val_stats,
        "train": train_stats,
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "label_distribution.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Labeling finished! Summary saved to {summary_path}")
    return summary


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    run_labeling(force_relabel=force)
