from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.router.features import QueryFeatureExtractor

GREETINGS = {"hi", "hello", "hey", "greetings", "good morning", "good evening", "good afternoon", "thanks", "thank you"}
TEMPORAL_RE = re.compile(r"\b(1\d{3}|20\d{2}|year|when|date|century|decade|before|after|during|since|until)\b", re.I)
MATH_RE = re.compile(r"(\b\d+\s*[\+\-\*\/]\s*\d+(?:\s*[\+\-\*\/]\s*\d+)*\b)")
COMPARISON_RE = re.compile(r"\b(compare|comparison|difference|differ|versus|vs\.?|both|between|same|either|neither|more than|less than|older|younger|bigger|smaller)\b", re.I)
DEFINITION_RE = re.compile(r"^(what is|what are|define|definition of|meaning of)\b", re.I)
EXPLANATION_RE = re.compile(r"^(why|how does|how do|how did|explain)\b", re.I)
SUMMARIZE_RE = re.compile(r"\b(summarize|summary|overview|tl;dr|key points)\b", re.I)
ANALYTICAL_RE = re.compile(r"\b(analyze|evaluate|assess|implications|impact|cause|effect|why would)\b", re.I)
MULTI_HOP_RE = re.compile(r"\b(and also|whose|which of the|in what city was the|director of the|born in the same|nationality of the)\b", re.I)


@dataclass
class QueryIntelligenceResult:
    """Structured routing & query-understanding output."""

    query: str
    intent: str
    retrieval_requirement: str
    complexity_estimate: float
    predicted_k: int
    calibrated_confidence: float
    probabilities: dict[int, float] = field(default_factory=dict)
    recommended_strategy: str = "hybrid"
    reason_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QueryIntelligenceEngine:
    """Modular query classifier combining linguistic signals with optional ML router + calibration."""

    def __init__(
        self,
        router_wrapper: Any | None = None,
        extractor: QueryFeatureExtractor | None = None,
        candidate_k: list[int] | None = None,
    ):
        self.router_wrapper = router_wrapper
        self.extractor = extractor
        self.candidate_k = sorted(candidate_k or [0, 3, 8, 15])

    def _classify_intent_and_signals(self, query: str) -> tuple[str, float, list[str]]:
        q_strip = query.strip()
        q_lower = q_strip.lower().strip("?!., ")
        words = re.findall(r"\w+", q_lower)
        reasons: list[str] = []

        if q_lower in GREETINGS or (len(words) <= 2 and any(g == q_lower for g in GREETINGS)):
            reasons.append("GREETING_DETECTED")
            return "greeting", 0.05, reasons

        if MATH_RE.search(q_strip):
            reasons.append("MATH_EXPRESSION_DETECTED")
            return "mathematical", 0.15, reasons

        if len(words) <= 1 or (len(words) <= 3 and all(w in {"it", "this", "that", "they", "he", "she", "what", "who"} for w in words)):
            reasons.append("AMBIGUOUS_UNDERSPECIFIED_QUERY")
            return "ambiguous", 0.30, reasons

        if SUMMARIZE_RE.search(q_strip):
            reasons.append("SUMMARIZATION_CUE")
            return "summarization", 0.65, reasons

        # Check multi-hop / comparison / analytical complexity
        has_comp = bool(COMPARISON_RE.search(q_strip))
        has_mhop = bool(MULTI_HOP_RE.search(q_strip))
        has_temp = bool(TEMPORAL_RE.search(q_strip))
        cap_entities = sum(1 for w in q_strip.split()[1:] if w and w[0].isupper())

        if has_mhop:
            reasons.append("MULTI_HOP_SYNTAX_CUE")
            if has_comp:
                reasons.append("COMPARISON_CUE")
            return "multi_hop", 0.85, reasons

        if has_comp:
            reasons.append("COMPARISON_CUE")
            return "comparison", 0.70, reasons

        if ANALYTICAL_RE.search(q_strip):
            reasons.append("ANALYTICAL_CUE")
            return "analytical", 0.75, reasons

        if DEFINITION_RE.search(q_strip):
            reasons.append("DEFINITION_CUE")
            return "definition", 0.30, reasons

        if EXPLANATION_RE.search(q_strip):
            reasons.append("EXPLANATION_CUE")
            return "explanation", 0.55, reasons

        if has_temp:
            reasons.append("TEMPORAL_CUE")
            return "temporal", 0.45, reasons

        if cap_entities >= 1 or len(words) >= 5:
            reasons.append("FACTUAL_ENTITY_LOOKUP")
            return "factual_lookup", 0.40, reasons

        reasons.append("GENERAL_KNOWLEDGE_QUERY")
        return "general_knowledge", 0.25, reasons

    @staticmethod
    def _intent_to_requirement_and_k(intent: str, complexity: float) -> tuple[str, int, str]:
        if intent in ("greeting", "conversation", "mathematical"):
            return "no_retrieval", 0, "none"
        if intent == "ambiguous":
            return "clarification_required", 0, "none"
        if intent in ("general_knowledge", "definition") and complexity <= 0.30:
            return "lightweight", 3, "hybrid"
        if intent in ("factual_lookup", "temporal", "explanation"):
            return "moderate" if complexity >= 0.50 else "lightweight", 3 if complexity < 0.50 else 8, "hybrid"
        if intent in ("comparison", "summarization", "analytical"):
            return "extensive", 8, "hybrid"
        if intent == "multi_hop":
            return "multi_stage", 15, "multi_hop"
        return "lightweight", 3, "hybrid"

    def analyze(self, query: str) -> QueryIntelligenceResult:
        intent, complexity, reasons = self._classify_intent_and_signals(query)
        req, heuristic_k, strategy = self._intent_to_requirement_and_k(intent, complexity)

        # Deterministic shortcuts for greeting/math/ambiguous never need ML routing
        if intent in ("greeting", "mathematical", "ambiguous"):
            probs = {k: (0.95 if k == 0 else 0.05 / max(1, len(self.candidate_k) - 1)) for k in self.candidate_k}
            return QueryIntelligenceResult(
                query=query,
                intent=intent,
                retrieval_requirement=req,
                complexity_estimate=round(complexity, 3),
                predicted_k=0,
                calibrated_confidence=0.95,
                probabilities=probs,
                recommended_strategy="none",
                reason_codes=reasons,
            )

        if self.router_wrapper is not None and self.extractor is not None:
            pred_k, conf, prob_dict = self.router_wrapper.predict_single(query, self.extractor)
            reasons.append("ML_ROUTER_PREDICTION")
            return QueryIntelligenceResult(
                query=query,
                intent=intent,
                retrieval_requirement=req,
                complexity_estimate=round(complexity, 3),
                predicted_k=int(pred_k),
                calibrated_confidence=round(float(conf), 4),
                probabilities={int(k): round(float(v), 4) for k, v in prob_dict.items()},
                recommended_strategy=strategy if pred_k > 0 else "none",
                reason_codes=reasons,
            )

        # Heuristic fallback when no trained ML router is loaded
        probs = {k: (0.75 if k == heuristic_k else 0.25 / max(1, len(self.candidate_k) - 1)) for k in self.candidate_k}
        reasons.append("HEURISTIC_COMPLEXITY_POLICY")
        return QueryIntelligenceResult(
            query=query,
            intent=intent,
            retrieval_requirement=req,
            complexity_estimate=round(complexity, 3),
            predicted_k=heuristic_k,
            calibrated_confidence=0.75,
            probabilities=probs,
            recommended_strategy=strategy,
            reason_codes=reasons,
        )
