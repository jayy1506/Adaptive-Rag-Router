from __future__ import annotations

import csv
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src.router.calibration import TemperatureScaler, expected_calibration_error, multiclass_brier_score
from src.router.features import QueryFeatureExtractor
from src.router.labeler import UNANSWERABLE_LABEL
from src.router.models import (
    LogisticRegressionRouter,
    MajorityClassRouter,
    RandomForestRouter,
    RouterInferenceWrapper,
    RuleBasedRouter,
    SmallEncoderMLPRouter,
    XGBoostRouter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cost_sensitive_score(
    f1: float,
    tokens: int,
    latency_ms: float,
    max_tokens: float = 2500.0,
    max_latency_ms: float = 5000.0,
    w_quality: float = 0.70,
    w_tokens: float = 0.20,
    w_latency: float = 0.10,
) -> float:
    """Normalized cost-sensitive objective treating answer quality as primary."""
    norm_tokens = min(1.0, max(0.0, tokens / max(1.0, max_tokens)))
    norm_latency = min(1.0, max(0.0, latency_ms / max(1.0, max_latency_ms)))
    return float(w_quality * f1 - w_tokens * norm_tokens - w_latency * norm_latency)


def load_labeled_data(path: str, exclude_unanswerable: bool = True) -> tuple[list[str], list[int]]:
    queries: list[str] = []
    labels: list[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                opt_k = int(item["optimal_k"])
                if exclude_unanswerable and opt_k == UNANSWERABLE_LABEL:
                    continue
                queries.append(item["query"])
                labels.append(opt_k)
    return queries, labels


def run_training_ablation(
    train_path: str = "data/processed/train_labeled.jsonl",
    val_path: str = "data/processed/val_labeled.jsonl",
    results_dir: str = "results",
) -> dict[str, Any]:
    cfg = load_config()
    candidate_k = sorted(cfg.get("router", {}).get("candidate_k_values", [0, 3, 8, 15]))
    model_save_path = cfg.get("router", {}).get("model_save_path", "results/router_model.joblib")
    seed = int(cfg.get("project", {}).get("seed", 42))

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_queries, y_train = load_labeled_data(train_path, exclude_unanswerable=True)
    val_queries, y_val = load_labeled_data(val_path, exclude_unanswerable=True)

    if len(train_queries) < 5 or len(val_queries) < 2:
        raise ValueError("Insufficient answerable labeled records to train router. Run labeling with a live LLM first.")

    logger.info(f"Train class distribution: {dict(Counter(y_train))}")
    logger.info(f"Val class distribution:   {dict(Counter(y_val))}")

    extractor = QueryFeatureExtractor()
    feature_cache = {
        "train": {
            "linguistic": extractor.extract_batch(train_queries, feature_type="linguistic"),
            "embedding": extractor.extract_batch(train_queries, feature_type="embedding"),
            "hybrid": extractor.extract_batch(train_queries, feature_type="hybrid"),
        },
        "val": {
            "linguistic": extractor.extract_batch(val_queries, feature_type="linguistic"),
            "embedding": extractor.extract_batch(val_queries, feature_type="embedding"),
            "hybrid": extractor.extract_batch(val_queries, feature_type="hybrid"),
        },
    }

    ablation_experiments = [
        {"id": "majority_baseline", "model_cls": MajorityClassRouter, "feature_type": "linguistic", "kwargs": {}},
        {"id": "rule_based_linguistic", "model_cls": RuleBasedRouter, "feature_type": "linguistic", "kwargs": {}},
        {"id": "logreg_linguistic", "model_cls": LogisticRegressionRouter, "feature_type": "linguistic", "kwargs": {"c": 1.0}},
        {"id": "logreg_embedding", "model_cls": LogisticRegressionRouter, "feature_type": "embedding", "kwargs": {"c": 1.0}},
        {"id": "rf_hybrid", "model_cls": RandomForestRouter, "feature_type": "hybrid", "kwargs": {"n_estimators": 120, "max_depth": 8}},
        {"id": "xgboost_linguistic", "model_cls": XGBoostRouter, "feature_type": "linguistic", "kwargs": {"n_estimators": 60, "max_depth": 3}},
        {"id": "xgboost_hybrid", "model_cls": XGBoostRouter, "feature_type": "hybrid", "kwargs": {"n_estimators": 80, "max_depth": 4}},
        {"id": "small_encoder_mlp_embedding", "model_cls": SmallEncoderMLPRouter, "feature_type": "embedding", "kwargs": {"hidden_dim": 64}},
        {"id": "small_encoder_mlp_hybrid", "model_cls": SmallEncoderMLPRouter, "feature_type": "hybrid", "kwargs": {"hidden_dim": 64}},
    ]

    ablation_results: list[dict[str, Any]] = []
    best_model_obj = None
    best_calibrator = None
    best_score = -1.0
    best_config = None
    best_row = None

    k_to_idx = {k: i for i, k in enumerate(candidate_k)}
    y_val_idx = np.array([k_to_idx[k] for k in y_val], dtype=np.int64)
    labels_present = sorted(set(y_val) | set(y_train))

    for exp in ablation_experiments:
        exp_id = exp["id"]
        feat_type = exp["feature_type"]
        X_tr = feature_cache["train"][feat_type]
        X_v = feature_cache["val"][feat_type]

        model = exp["model_cls"](candidate_k=candidate_k, **exp["kwargs"])
        t0_train = time.perf_counter()
        model.fit(X_tr, y_train)
        train_time_ms = (time.perf_counter() - t0_train) * 1000.0

        t0_inf = time.perf_counter()
        preds = model.predict(X_v)
        avg_inf_latency_ms = ((time.perf_counter() - t0_inf) * 1000.0) / len(val_queries)

        probs = model.predict_proba(X_v)
        scaler = TemperatureScaler().fit(probs, y_val_idx)
        cal_probs = scaler.transform(probs)

        acc = float(accuracy_score(y_val, preds))
        bal_acc = float(balanced_accuracy_score(y_val, preds))
        macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_val, preds, average="weighted", zero_division=0))
        cm = confusion_matrix(y_val, preds, labels=labels_present).tolist()
        ece_raw = expected_calibration_error(probs, y_val_idx)
        ece_cal = expected_calibration_error(cal_probs, y_val_idx)
        brier_cal = multiclass_brier_score(cal_probs, y_val_idx)

        row = {
            "experiment_id": exp_id,
            "model_name": model.name,
            "feature_type": feat_type,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "ece_raw": round(ece_raw, 4),
            "ece_calibrated": round(ece_cal, 4),
            "brier_calibrated": round(brier_cal, 4),
            "temperature": round(scaler.temperature, 3),
            "confusion_matrix": cm,
            "confusion_labels": labels_present,
            "latency_ms_per_query": round(avg_inf_latency_ms, 3),
            "train_time_ms": round(train_time_ms, 1),
            "feature_dim": int(X_tr.shape[1]),
        }
        ablation_results.append(row)

        # Select best learned model by macro_f1 (not weighted_f1, which rewards majority collapse)
        if exp_id not in ("majority_baseline", "rule_based_linguistic"):
            selection_score = macro_f1 + 0.01 * bal_acc
            if selection_score > best_score:
                best_score = selection_score
                best_model_obj = model
                best_calibrator = scaler
                best_config = exp
                best_row = row

    inference_wrapper = RouterInferenceWrapper(
        model=best_model_obj,
        feature_type=best_config["feature_type"],
        candidate_k=candidate_k,
        calibrator=best_calibrator,
        metadata={
            "version": "v2.0",
            "seed": seed,
            "candidate_k": candidate_k,
            "feature_dim": best_row["feature_dim"],
            "selected_experiment": best_config["id"],
            "validation_metrics": best_row,
        },
    )
    inference_wrapper.save(model_save_path)

    json_path = out_dir / "router_ablation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ablation_results, f, indent=2)

    csv_keys = [k for k in ablation_results[0].keys() if k not in ("confusion_matrix", "confusion_labels")]
    csv_path = out_dir / "router_ablation.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        for r in ablation_results:
            writer.writerow({k: r[k] for k in csv_keys})

    return {"best_experiment": best_config["id"], "ablation": ablation_results}


if __name__ == "__main__":
    run_training_ablation()
