import os
from pathlib import Path

import pytest

from src.evaluation.metrics import evaluate_prediction, exact_match_score, f1_score, normalize_answer
from src.generation.cache import GenerationCache
from src.generation.generator import RAGGenerator, build_prompt
from src.generation.providers import MockTestProvider, ProviderError, create_provider
from src.retrieval.metrics import (
    answer_in_passage_recall,
    debug_retrieval,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_oracle_context_generation_with_mock_provider(tmp_path: Path):
    def oracle_handler(prompt: str) -> str:
        assert "Christopher Nolan" in prompt
        return "Christopher Nolan"

    provider = MockTestProvider(handler=oracle_handler)
    gen = RAGGenerator(provider=provider)
    gen.cache = GenerationCache(db_path=str(tmp_path / "cache.sqlite"))

    passages = [
        {"id": "doc_1", "title": "Inception", "text": "Inception is a 2010 film written and directed by Christopher Nolan."}
    ]
    res = gen.generate(query="Who directed Inception?", k=1, passages=passages, mode="benchmark")
    assert res["status"] == "ok"
    assert res["error"] is None
    scores = evaluate_prediction(res["answer"], ["Christopher Nolan"])
    assert scores["em"] == 1.0
    assert scores["f1"] == 1.0


def test_provider_failure_is_explicit_and_never_cached(tmp_path: Path):
    err = ProviderError(provider="gemini", error_type="MissingCredentials", message="GEMINI_API_KEY not set", retryable=False)
    provider = MockTestProvider(raise_error=err)
    gen = RAGGenerator(provider=provider)
    cache_path = tmp_path / "cache.sqlite"
    gen.cache = GenerationCache(db_path=str(cache_path))

    passages = [{"id": "p1", "title": "T", "text": "Some context text that must NOT be heuristically extracted."}]
    res = gen.generate(query="What is the answer?", k=1, passages=passages, use_cache=True)

    assert res["status"] == "error"
    assert res["answer"] == ""
    assert res["error"]["error_type"] == "MissingCredentials"
    assert gen.cache.count() == 0


def test_cache_key_includes_provider_model_mode_and_rejects_fallback(tmp_path: Path):
    cache = GenerationCache(db_path=str(tmp_path / "cache.sqlite"))
    k1 = cache.make_key("Who directed Inception?", 3, ["ctx"], provider="gemini", model="gemini-2.5-flash", mode="benchmark")
    k2 = cache.make_key("Who directed Inception?", 3, ["ctx"], provider="gemini", model="gemini-2.5-flash", mode="conversational")
    k3 = cache.make_key("Who directed Inception?", 3, ["ctx"], provider="openai", model="gpt-4o-mini", mode="benchmark")
    assert len({k1, k2, k3}) == 3

    # Ensure contaminated fallback entries cannot be served
    cache.set(k1, "q", 3, "fallback sentence", 10, 5, 1.0, metadata={"is_fallback": True})
    assert cache.get(k1) is None


def test_generation_modes_build_distinct_prompts():
    passages = [{"id": "d1", "title": "Inception", "text": "Directed by Christopher Nolan."}]
    p_bench = build_prompt("Who directed Inception?", passages, k=1, mode="benchmark")
    p_conv = build_prompt("Who directed Inception?", passages, k=1, mode="conversational")
    p_res = build_prompt("Who directed Inception?", passages, k=1, mode="research")

    assert "short answer" in p_bench.lower()
    assert "unanswerable" in p_bench.lower()
    assert "clearly and concisely" in p_conv.lower()
    assert "synthesize" in p_res.lower()
    assert "untrusted reference text" in p_bench.lower()


def test_retrieval_metrics_and_debugger():
    retrieved_ids = ["d2", "d1", "d3"]
    relevant_ids = {"d1", "d4"}

    assert recall_at_k(retrieved_ids, relevant_ids, k=1) == 0.0
    assert recall_at_k(retrieved_ids, relevant_ids, k=2) == 0.5
    assert mrr_at_k(retrieved_ids, relevant_ids, k=3) == 0.5
    assert 0.0 < ndcg_at_k(retrieved_ids, relevant_ids, k=3) < 1.0

    passages = [
        {"id": "d2", "title": "Other", "text": "Unrelated text", "score": 0.4},
        {"id": "d1", "title": "Inception", "text": "Directed by Christopher Nolan.", "score": 0.9},
    ]
    assert answer_in_passage_recall(passages, ["Christopher Nolan"], k=1) == 0.0
    assert answer_in_passage_recall(passages, ["Christopher Nolan"], k=2) == 1.0

    class DummyRetriever:
        def retrieve(self, query: str, k: int = 3):
            return passages[:k]

    dbg = debug_retrieval(DummyRetriever(), "Who directed Inception?", ["Christopher Nolan"], k=2)
    assert dbg["retrieval_hit"] is True
    assert len(dbg["retrieved"]) == 2


def test_evaluation_metrics_edge_cases():
    assert normalize_answer("  The  Quick, Brown Fox! ") == "quick brown fox"
    assert exact_match_score("A Paris", "paris") == 1.0
    assert exact_match_score("", "") == 1.0
    assert exact_match_score("", "Paris") == 0.0
    assert f1_score("Paris France", "Paris") == pytest.approx(2 / 3)
    res = evaluate_prediction("christopher nolan", ["Nolan", "Christopher Nolan"])
    assert res["em"] == 1.0
    assert res["f1"] == 1.0


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not configured")
def test_live_gemini_smoke():
    provider = create_provider("gemini", "gemini-flash-lite-latest")
    resp = provider.generate("Output only the capital of France in one word.", temperature=0.0, max_tokens=16)
    assert resp.status == "ok", f"Live Gemini error: {resp.error}"
    assert "paris" in resp.answer.lower()
