from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.evidence.evaluator import EvidenceEvaluator
from src.generation.generator import GenerationMode, RAGGenerator
from src.pipeline.corrective import decompose_multihop_query, rewrite_query_for_missing_entities
from src.retrieval.context_optimizer import optimize_context
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.indexer import ChromaRetriever
from src.router.features import QueryFeatureExtractor
from src.router.intelligence import QueryIntelligenceEngine
from src.router.models import RouterInferenceWrapper
from src.verification.verifier import AnswerVerifier, sanitize_passage_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

UNCERTAINTY_PHRASES = (
    "i do not know",
    "i don't know",
    "not enough information",
    "cannot determine",
    "unclear",
    "no information provided",
    "cannot be answered",
    "unknown",
    "not mentioned",
    "unanswerable",
)


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class AdaptiveRoutingResult:
    """Detailed telemetry and results from the evidence-aware adaptive retrieval pipeline."""

    query: str
    predicted_k: int
    executed_k: int
    confidence: float
    probabilities: dict[int, float] = field(default_factory=dict)
    fallback_triggered: bool = False
    escalation_triggered: bool = False
    passages: list[dict[str, Any]] = field(default_factory=list)
    rejected_passages: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    router_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    escalation_retrieval_latency_ms: float = 0.0
    escalation_generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    # V2 evidence-aware & verification telemetry
    status: str = "ok"
    error: dict[str, Any] | None = None
    cached: bool = False
    intent: str = "factual_lookup"
    retrieval_requirement: str = "lightweight"
    recommended_strategy: str = "hybrid"
    reason_codes: list[str] = field(default_factory=list)
    confidence_adjusted_k: int = 0
    candidate_retrieved_count: int = 0
    retrieval_rounds: int = 0
    escalation_reason: str | None = None
    stopping_reason: str = "completed"
    evidence_quality: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdaptiveRetrievalPipeline:
    """Two-stage evidence-aware adaptive orchestrator."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        router: RouterInferenceWrapper | None = None,
        retriever: Any | None = None,
        generator: RAGGenerator | None = None,
        extractor: QueryFeatureExtractor | None = None,
        use_hybrid: bool = True,
        enable_reranker: bool = False,
        max_retrieval_rounds: int = 2,
        max_context_tokens: int = 1600,
    ):
        self.config = load_config(config_path)
        self.candidate_k = sorted(self.config["router"]["candidate_k_values"])
        self.confidence_threshold = float(self.config["router"].get("confidence_threshold", 0.65))
        self.escalation_k = int(self.config["router"].get("escalation_k", 15))
        self.max_retrieval_rounds = max_retrieval_rounds
        self.max_context_tokens = max_context_tokens

        model_path = self.config["router"].get("model_save_path", "results/router_model.joblib")
        self.extractor = extractor or QueryFeatureExtractor()

        if router:
            self.router = router
        elif Path(model_path).exists():
            self.router = RouterInferenceWrapper.load(model_path)
        else:
            logger.warning(f"Router artifact {model_path} not found. Using QueryIntelligence heuristic policy.")
            self.router = None

        self.query_engine = QueryIntelligenceEngine(
            router_wrapper=self.router,
            extractor=self.extractor,
            candidate_k=self.candidate_k,
        )

        if retriever is not None:
            self.retriever = retriever
        else:
            dense = ChromaRetriever(config_path=config_path)
            self.retriever = HybridRetriever(dense_retriever=dense, enable_reranker=enable_reranker) if use_hybrid else dense

        self.generator = generator or RAGGenerator(config_path=config_path)
        self.evidence_evaluator = EvidenceEvaluator()
        self.verifier = AnswerVerifier()

    def _get_next_higher_k(self, current_k: int) -> int:
        for k in self.candidate_k:
            if k > current_k:
                return k
        return current_k

    @staticmethod
    def _is_uncertain_answer(answer: str) -> bool:
        clean = answer.strip().lower()
        if not clean:
            return True
        return any(phrase in clean for phrase in UNCERTAINTY_PHRASES)

    def _retrieve_passages(self, query: str, k: int, strategy: str = "hybrid") -> list[dict[str, Any]]:
        if k <= 0:
            return []
        if isinstance(self.retriever, HybridRetriever):
            return self.retriever.retrieve(query, k=k, strategy=strategy)
        return self.retriever.retrieve(query, k=k)

    def run(
        self,
        query: str,
        use_cache: bool = True,
        mode: GenerationMode = "benchmark",
        strategy_override: str | None = None,
        k_override: int | None = None,
    ) -> AdaptiveRoutingResult:
        t0_total = time.perf_counter()

        # Stage 1: Query Intelligence
        t0_router = time.perf_counter()
        qi = self.query_engine.analyze(query)
        pred_k = qi.predicted_k if k_override is None else int(k_override)
        confidence = qi.calibrated_confidence
        prob_dict = qi.probabilities
        strategy = strategy_override or qi.recommended_strategy
        router_latency_ms = (time.perf_counter() - t0_router) * 1000.0

        # Handle ambiguous queries without wasting retrieval
        if qi.intent == "ambiguous" and k_override is None:
            total_ms = (time.perf_counter() - t0_total) * 1000.0
            return AdaptiveRoutingResult(
                query=query,
                predicted_k=0,
                executed_k=0,
                confidence=confidence,
                probabilities=prob_dict,
                answer="Your query is ambiguous. Could you please provide more details or specify the entity?",
                router_latency_ms=round(router_latency_ms, 2),
                total_latency_ms=round(total_ms, 2),
                intent=qi.intent,
                retrieval_requirement=qi.retrieval_requirement,
                recommended_strategy="none",
                reason_codes=qi.reason_codes,
                stopping_reason="clarification_required",
            )

        # Stage 2: Confidence-adjusted budget (step up one tier, never jump straight to max)
        fallback_triggered = False
        target_k = pred_k
        if k_override is None and pred_k > 0 and confidence < self.confidence_threshold:
            fallback_triggered = True
            target_k = self._get_next_higher_k(pred_k)

        # Stage 3: Bounded Evidence-Aware Retrieval & Corrective Loop
        t0_ret = time.perf_counter()
        passages: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        retrieval_rounds = 0
        escalation_triggered = False
        escalation_reason: str | None = None
        stopping_reason = "no_retrieval_needed" if target_k <= 0 else "initial_evidence_sufficient"
        evidence_assessment = self.evidence_evaluator.evaluate(query, [])
        executed_k = target_k
        candidate_count = 0

        if target_k > 0:
            retrieval_rounds = 1
            raw_passages = self._retrieve_passages(query, k=target_k, strategy="hybrid" if strategy == "multi_hop" else strategy)
            candidate_count += len(raw_passages)
            evidence_assessment = self.evidence_evaluator.evaluate(query, raw_passages)

            # Bounded corrective / multi-hop round if evidence is insufficient
            if not evidence_assessment.is_sufficient and self.max_retrieval_rounds > 1 and target_k < self.escalation_k:
                next_k = self._get_next_higher_k(target_k)
                extra_passages: list[dict[str, Any]] = []
                if qi.intent == "multi_hop":
                    subqs = decompose_multihop_query(query, max_subquestions=2)
                    per_sub_k = max(2, next_k // max(1, len(subqs)))
                    for sq in subqs:
                        extra_passages.extend(self._retrieve_passages(sq, k=per_sub_k, strategy="hybrid"))
                    escalation_reason = "multi_hop_decomposition"
                else:
                    rewritten = rewrite_query_for_missing_entities(query, evidence_assessment.missing_entities)
                    extra_passages = self._retrieve_passages(rewritten, k=next_k, strategy="hybrid")
                    escalation_reason = evidence_assessment.reason

                retrieval_rounds += 1
                candidate_count += len(extra_passages)
                merged = raw_passages + extra_passages
                new_assessment = self.evidence_evaluator.evaluate(query, merged)

                if new_assessment.sufficiency_score > evidence_assessment.sufficiency_score + 0.02:
                    raw_passages = merged
                    evidence_assessment = new_assessment
                    escalation_triggered = True
                    executed_k = next_k
                    stopping_reason = "corrective_evidence_improved"
                else:
                    stopping_reason = "stopped_no_evidence_gain"

            # Sanitize passages against prompt injection & optimize context budget
            sanitized = [{**p, "text": sanitize_passage_text(p.get("text", ""))} for p in raw_passages]
            passages, rejected, _ = optimize_context(
                sanitized,
                max_tokens=self.max_context_tokens,
                max_chunks=executed_k,
            )

        retrieval_latency_ms = (time.perf_counter() - t0_ret) * 1000.0

        # Stage 4: Generation
        t0_gen = time.perf_counter()
        gen_res = self.generator.generate(
            query=query,
            passages=passages,
            k=executed_k,
            use_cache=use_cache,
            mode=mode,
        )
        generation_latency_ms = (time.perf_counter() - t0_gen) * 1000.0

        answer = gen_res["answer"]
        status = gen_res.get("status", "ok")
        error = gen_res.get("error")
        verification = self.verifier.verify(answer, passages, executed_k) if status == "ok" else None

        total_latency_ms = (time.perf_counter() - t0_total) * 1000.0

        return AdaptiveRoutingResult(
            query=query,
            predicted_k=pred_k,
            executed_k=executed_k,
            confidence=round(confidence, 4),
            probabilities={k: round(v, 4) for k, v in prob_dict.items()},
            fallback_triggered=fallback_triggered,
            escalation_triggered=escalation_triggered,
            passages=passages,
            rejected_passages=rejected,
            answer=answer,
            prompt_tokens=gen_res["tokens_in"],
            completion_tokens=gen_res["tokens_out"],
            total_tokens=gen_res["tokens_in"] + gen_res["tokens_out"],
            router_latency_ms=round(router_latency_ms, 2),
            retrieval_latency_ms=round(retrieval_latency_ms, 2),
            generation_latency_ms=round(generation_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
            status=status,
            error=error,
            cached=bool(gen_res.get("cached", False)),
            intent=qi.intent,
            retrieval_requirement=qi.retrieval_requirement,
            recommended_strategy=strategy,
            reason_codes=qi.reason_codes,
            confidence_adjusted_k=target_k,
            candidate_retrieved_count=candidate_count,
            retrieval_rounds=retrieval_rounds,
            escalation_reason=escalation_reason,
            stopping_reason=stopping_reason,
            evidence_quality=evidence_assessment.to_dict(),
            verification=verification.to_dict() if verification else {},
        )

    def run_batch(self, queries: list[str], use_cache: bool = True) -> list[AdaptiveRoutingResult]:
        return [self.run(q, use_cache=use_cache) for q in queries]
