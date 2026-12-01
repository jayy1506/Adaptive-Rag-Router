from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from src.router.calibration import TemperatureScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class BaseRouterModel:
    """Base class for routing classifiers."""

    def __init__(self, name: str, candidate_k: list[int]):
        self.name = name
        self.candidate_k = sorted(candidate_k)
        self.k_to_train_idx: dict[int, int] = {}
        self.train_idx_to_k: dict[int, int] = {}
        self.classes_in_train_: list[int] = []
        self.model = None

    def _fit_label_mapping(self, y: list[int]):
        self.classes_in_train_ = sorted(set(y))
        self.k_to_train_idx = {k: i for i, k in enumerate(self.classes_in_train_)}
        self.train_idx_to_k = {i: k for i, k in enumerate(self.classes_in_train_)}

    def _encode_labels(self, y: list[int]) -> np.ndarray:
        return np.array([self.k_to_train_idx.get(k, 0) for k in y], dtype=np.int64)

    def _decode_labels(self, y_indices: np.ndarray) -> list[int]:
        return [self.train_idx_to_k.get(int(idx), self.candidate_k[-1]) for idx in y_indices]

    def fit(self, X: np.ndarray, y: list[int]):
        self._fit_label_mapping(y)
        y_enc = self._encode_labels(y)
        self.model.fit(X, y_enc)
        return self

    def predict(self, X: np.ndarray) -> list[int]:
        y_pred_idx = self.model.predict(X)
        return self._decode_labels(y_pred_idx)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_probs = self.model.predict_proba(X)
        aligned = np.zeros((len(X), len(self.candidate_k)), dtype=np.float32)
        classes = self.classes_in_train_ if self.classes_in_train_ else self.candidate_k
        for local_idx, k in enumerate(classes):
            if k in self.candidate_k:
                full_idx = self.candidate_k.index(k)
                aligned[:, full_idx] = raw_probs[:, local_idx]
        return aligned


class MajorityClassRouter(BaseRouterModel):
    """Sanity-check baseline that always predicts the most frequent training class."""

    def __init__(self, candidate_k: list[int]):
        super().__init__("MajorityClass", candidate_k)
        self.majority_k: int = self.candidate_k[0]

    def fit(self, X: np.ndarray, y: list[int]):
        self._fit_label_mapping(y)
        self.majority_k = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X: np.ndarray) -> list[int]:
        return [self.majority_k] * len(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), len(self.candidate_k)), dtype=np.float32)
        if self.majority_k in self.candidate_k:
            probs[:, self.candidate_k.index(self.majority_k)] = 1.0
        return probs


class RuleBasedRouter(BaseRouterModel):
    """Lightweight deterministic baseline using linguistic feature thresholds (14-dim input)."""

    def __init__(self, candidate_k: list[int]):
        super().__init__("RuleBased", candidate_k)

    def fit(self, X: np.ndarray, y: list[int]):
        self._fit_label_mapping(y)
        return self

    def predict(self, X: np.ndarray) -> list[int]:
        preds = []
        for row in X:
            word_norm = float(row[0])
            has_comp = float(row[3])
            if word_norm <= 0.15 and has_comp == 0.0 and 0 in self.candidate_k:
                preds.append(0)
            elif has_comp >= 1.0 or word_norm >= 0.55:
                preds.append(self.candidate_k[-1])
            elif 3 in self.candidate_k:
                preds.append(3)
            else:
                preds.append(self.candidate_k[0])
        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict(X)
        probs = np.full((len(X), len(self.candidate_k)), 0.05 / max(1, len(self.candidate_k) - 1), dtype=np.float32)
        for i, p in enumerate(preds):
            if p in self.candidate_k:
                probs[i, self.candidate_k.index(p)] = 0.95
        return probs


class LogisticRegressionRouter(BaseRouterModel):
    def __init__(self, candidate_k: list[int], max_iter: int = 500, c: float = 1.0):
        super().__init__("LogisticRegression", candidate_k)
        self.model = LogisticRegression(
            C=c,
            max_iter=max_iter,
            class_weight="balanced",
            random_state=42,
            solver="lbfgs",
        )


class RandomForestRouter(BaseRouterModel):
    def __init__(self, candidate_k: list[int], n_estimators: int = 120, max_depth: int = 8):
        super().__init__("RandomForest", candidate_k)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )


class XGBoostRouter(BaseRouterModel):
    def __init__(self, candidate_k: list[int], n_estimators: int = 80, max_depth: int = 4):
        super().__init__("XGBoost", candidate_k)
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.08,
            random_state=42,
            eval_metric="mlogloss",
            tree_method="hist",
        )


class SmallEncoderMLPRouter(BaseRouterModel):
    """Small neural classifier (2-layer MLP) acting as a lightweight encoder router."""

    def __init__(self, candidate_k: list[int], hidden_dim: int = 64):
        super().__init__("SmallEncoderMLP", candidate_k)
        self.model = MLPClassifier(
            hidden_layer_sizes=(hidden_dim, 32),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            random_state=42,
            learning_rate_init=0.003,
        )


class RouterInferenceWrapper:
    """End-to-end wrapper pairing a trained model with feature extraction, calibration, and metadata."""

    def __init__(
        self,
        model: BaseRouterModel,
        feature_type: str = "hybrid",
        candidate_k: list[int] | None = None,
        calibrator: TemperatureScaler | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.model = model
        self.feature_type = feature_type
        self.candidate_k = sorted(candidate_k or model.candidate_k)
        self.calibrator = calibrator
        self.metadata = metadata or {}

    def predict_single(self, query: str, extractor: Any) -> tuple[int, float, dict[int, float]]:
        """Returns: (predicted_k, calibrated_confidence, per_class_probabilities)."""
        feats = extractor.extract_batch([query], feature_type=self.feature_type)
        probs = self.model.predict_proba(feats)
        if self.calibrator is not None:
            probs = self.calibrator.transform(probs)
        row_probs = probs[0]
        pred_idx = int(np.argmax(row_probs))
        pred_k = self.candidate_k[pred_idx]
        max_prob = float(row_probs[pred_idx])
        prob_dict = {k: float(row_probs[i]) for i, k in enumerate(self.candidate_k)}
        return pred_k, max_prob, prob_dict

    def save(self, file_path: str):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_type": self.feature_type,
                "candidate_k": self.candidate_k,
                "calibrator": self.calibrator,
                "metadata": self.metadata,
            },
            path,
        )
        logger.info(f"Saved router model artifact to {path}")

    @classmethod
    def load(cls, file_path: str) -> "RouterInferenceWrapper":
        data = joblib.load(file_path)
        return cls(
            model=data["model"],
            feature_type=data["feature_type"],
            candidate_k=data["candidate_k"],
            calibrator=data.get("calibrator"),
            metadata=data.get("metadata", {}),
        )
