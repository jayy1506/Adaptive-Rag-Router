import numpy as np
import pytest

from src.router.calibration import TemperatureScaler, expected_calibration_error, multiclass_brier_score
from src.router.intelligence import QueryIntelligenceEngine
from src.router.models import MajorityClassRouter, RandomForestRouter, RuleBasedRouter
from src.router.train import cost_sensitive_score


def test_query_intelligence_intents_and_strategies():
    engine = QueryIntelligenceEngine()

    g = engine.analyze("hello")
    assert g.intent == "greeting"
    assert g.predicted_k == 0
    assert g.retrieval_requirement == "no_retrieval"

    m = engine.analyze("What is 24 * 7 + 3?")
    assert m.intent == "mathematical"
    assert m.predicted_k == 0
    assert "MATH_EXPRESSION_DETECTED" in m.reason_codes

    a = engine.analyze("it")
    assert a.intent == "ambiguous"
    assert a.retrieval_requirement == "clarification_required"

    mh = engine.analyze("In what city was the director of Inception born and raised?")
    assert mh.intent == "multi_hop"
    assert mh.predicted_k == 15
    assert mh.recommended_strategy == "multi_hop"

    comp = engine.analyze("Compare Python and Rust memory safety.")
    assert comp.intent == "comparison"
    assert comp.predicted_k == 8


def test_calibration_metrics_and_temperature_scaler():
    rng = np.random.default_rng(42)
    probs = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]] * 10)
    y_idx = np.array([0, 1, 2] * 10)

    ece = expected_calibration_error(probs, y_idx)
    brier = multiclass_brier_score(probs, y_idx)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 2.0

    scaler = TemperatureScaler().fit(probs, y_idx)
    cal = scaler.transform(probs)
    assert cal.shape == probs.shape
    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-4)


def test_router_baselines_and_random_forest():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 14)).astype(np.float32)
    y = [0, 3, 8, 15] * 10

    maj = MajorityClassRouter([0, 3, 8, 15]).fit(X, y)
    assert len(maj.predict(X)) == 40

    rule = RuleBasedRouter([0, 3, 8, 15]).fit(X, y)
    assert all(p in [0, 3, 8, 15] for p in rule.predict(X))

    rf = RandomForestRouter([0, 3, 8, 15], n_estimators=20, max_depth=4).fit(X, y)
    probs = rf.predict_proba(X)
    assert probs.shape == (40, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_cost_sensitive_objective():
    high_q_cheap = cost_sensitive_score(f1=0.9, tokens=300, latency_ms=200)
    high_q_exp = cost_sensitive_score(f1=0.9, tokens=2200, latency_ms=2500)
    low_q_cheap = cost_sensitive_score(f1=0.1, tokens=100, latency_ms=50)
    assert high_q_cheap > high_q_exp
    assert high_q_cheap > low_q_cheap
