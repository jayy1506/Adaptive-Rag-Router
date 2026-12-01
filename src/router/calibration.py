from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def expected_calibration_error(probs: np.ndarray, y_true_indices: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    if len(probs) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true_indices).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, y_true_indices: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error of probability vector vs one-hot)."""
    if len(probs) == 0:
        return 0.0
    n, c = probs.shape
    one_hot = np.zeros((n, c), dtype=np.float64)
    for idx, cls_idx in enumerate(y_true_indices):
        if 0 <= cls_idx < c:
            one_hot[idx, cls_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


class TemperatureScaler:
    """Post-hoc temperature scaling for multiclass probability calibration."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    @staticmethod
    def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-7, 1.0)
        return np.log(clipped)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, probs: np.ndarray, y_true_indices: np.ndarray) -> "TemperatureScaler":
        if len(probs) < 5:
            self.temperature = 1.0
            return self
        logits = self._probs_to_logits(probs)

        def nll(temp: float) -> float:
            scaled = self._softmax(logits / max(temp, 1e-3))
            eps = 1e-7
            selected = np.clip(scaled[np.arange(len(y_true_indices)), y_true_indices], eps, 1.0)
            return float(-np.mean(np.log(selected)))

        res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = self._probs_to_logits(probs)
        return self._softmax(logits / max(self.temperature, 1e-3))
