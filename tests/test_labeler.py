import json
from pathlib import Path

from src.router.labeler import UNANSWERABLE_LABEL, assign_cheapest_k, classify_failure_reason


def test_assign_cheapest_k_prefers_cheapest():
    candidate_k = [0, 3, 8, 15]

    scores_k0 = {
        0: {"em": 1.0, "f1": 1.0},
        3: {"em": 1.0, "f1": 1.0},
        8: {"em": 1.0, "f1": 1.0},
        15: {"em": 1.0, "f1": 1.0},
    }
    assert assign_cheapest_k(scores_k0, candidate_k, f1_threshold=0.5) == 0

    scores_k3 = {
        0: {"em": 0.0, "f1": 0.2},
        3: {"em": 0.0, "f1": 0.6},
        8: {"em": 1.0, "f1": 1.0},
        15: {"em": 1.0, "f1": 1.0},
    }
    assert assign_cheapest_k(scores_k3, candidate_k, f1_threshold=0.5) == 3

    scores_k8 = {
        0: {"em": 0.0, "f1": 0.0},
        3: {"em": 0.0, "f1": 0.3},
        8: {"em": 0.0, "f1": 0.75},
        15: {"em": 0.0, "f1": 0.8},
    }
    assert assign_cheapest_k(scores_k8, candidate_k, f1_threshold=0.5) == 8

    # Non-monotonicity: k=3 passes even if k=8 drops
    scores_non_mono = {
        0: {"em": 0.0, "f1": 0.0},
        3: {"em": 0.0, "f1": 0.8},
        8: {"em": 0.0, "f1": 0.3},
        15: {"em": 0.0, "f1": 0.4},
    }
    assert assign_cheapest_k(scores_non_mono, candidate_k, f1_threshold=0.5) == 3


def test_assign_cheapest_k_returns_unanswerable_when_all_fail():
    candidate_k = [0, 3, 8, 15]
    scores_low = {
        0: {"em": 0.0, "f1": 0.1},
        3: {"em": 0.0, "f1": 0.2},
        8: {"em": 0.0, "f1": 0.35},
        15: {"em": 0.0, "f1": 0.45},
    }
    assert assign_cheapest_k(scores_low, candidate_k, f1_threshold=0.5) == UNANSWERABLE_LABEL

    # Generator error must be skipped even if f1 is mocked
    scores_err = {
        0: {"em": 0.0, "f1": 0.0, "status": "error"},
        3: {"em": 0.0, "f1": 0.0, "status": "error"},
        8: {"em": 0.0, "f1": 0.0, "status": "error"},
        15: {"em": 0.0, "f1": 0.0, "status": "error"},
    }
    assert assign_cheapest_k(scores_err, candidate_k) == UNANSWERABLE_LABEL
    assert classify_failure_reason(scores_err, retrieval_hit_max_k=True, optimal_k=UNANSWERABLE_LABEL) == "generator_error"
    assert classify_failure_reason(scores_low, retrieval_hit_max_k=False, optimal_k=UNANSWERABLE_LABEL) == "retrieval_miss"
    assert classify_failure_reason(scores_low, retrieval_hit_max_k=True, optimal_k=UNANSWERABLE_LABEL) == "insufficient_evidence"


def test_labeled_dataset_structure():
    summary_path = Path("results/label_distribution.json")
    assert summary_path.exists(), "results/label_distribution.json must exist"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert "val" in summary
    assert "train" in summary
    assert summary["val"]["total"] > 0
    assert summary["train"]["total"] > 0

    val_labeled_path = Path("data/processed/val_labeled.jsonl")
    assert val_labeled_path.exists()
    with open(val_labeled_path, "r", encoding="utf-8") as f:
        first_line = json.loads(f.readline())
        assert "optimal_k" in first_line
        assert first_line["optimal_k"] in [-1, 0, 3, 8, 15]
        assert "k_evaluations" in first_line
