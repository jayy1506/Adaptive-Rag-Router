from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_WORD_RE = re.compile(r"\w+")
_STOP_WORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "the", "a", "an", "in",
    "on", "at", "to", "for", "of", "with", "by", "from", "and", "or", "both",
    "between", "compare", "name", "many", "much", "there", "their", "this", "that",
}


@dataclass
class EvidenceAssessment:
    """Quantitative assessment of retrieved evidence sufficiency."""

    sufficiency_score: float
    is_sufficient: bool
    query_coverage: float
    entity_coverage: float
    redundancy_ratio: float
    top_score: float
    score_spread: float
    missing_entities: list[str] = field(default_factory=list)
    contradiction_detected: bool = False
    reason: str = "sufficient"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceEvaluator:
    """Evaluates whether retrieved passages provide sufficient, non-redundant evidence."""

    def __init__(self, sufficiency_threshold: float = 0.48):
        self.sufficiency_threshold = sufficiency_threshold

    @staticmethod
    def _extract_entities(query: str) -> list[str]:
        words = query.strip().split()
        entities = []
        for idx, w in enumerate(words):
            clean = re.sub(r"[^\w\-]", "", w)
            if not clean:
                continue
            if idx > 0 and clean[0].isupper() and clean.lower() not in _STOP_WORDS:
                entities.append(clean)
        return list(dict.fromkeys(entities))

    def evaluate(self, query: str, passages: list[dict[str, Any]]) -> EvidenceAssessment:
        if not passages:
            return EvidenceAssessment(
                sufficiency_score=0.0,
                is_sufficient=False,
                query_coverage=0.0,
                entity_coverage=0.0,
                redundancy_ratio=0.0,
                top_score=0.0,
                score_spread=0.0,
                missing_entities=self._extract_entities(query),
                reason="no_passages_retrieved",
            )

        q_tokens = set(_WORD_RE.findall(query.lower())) - _STOP_WORDS
        if not q_tokens:
            q_tokens = set(_WORD_RE.findall(query.lower()))

        combined_tokens: set[str] = set()
        passage_sets: list[set[str]] = []
        scores: list[float] = []

        for p in passages:
            text = f"{p.get('title', '')} {p.get('text', '')}".lower()
            t_set = set(_WORD_RE.findall(text))
            combined_tokens |= t_set
            passage_sets.append(t_set)
            scores.append(float(p.get("rerank_score", p.get("score", 0.0))))

        query_coverage = len(q_tokens & combined_tokens) / max(1, len(q_tokens))

        entities = self._extract_entities(query)
        combined_raw = " ".join(f"{p.get('title', '')} {p.get('text', '')}" for p in passages).lower()
        missing = [e for e in entities if e.lower() not in combined_raw]
        entity_coverage = (len(entities) - len(missing)) / len(entities) if entities else 1.0

        # Measure redundancy among retrieved passages
        if len(passage_sets) > 1:
            overlaps = []
            for i in range(len(passage_sets) - 1):
                a, b = passage_sets[i], passage_sets[i + 1]
                if a and b:
                    overlaps.append(len(a & b) / len(a | b))
            redundancy_ratio = sum(overlaps) / max(1, len(overlaps))
        else:
            redundancy_ratio = 0.0

        top_score = max(scores) if scores else 0.0
        score_spread = (max(scores) - min(scores)) if len(scores) > 1 else 0.0

        # Weighted sufficiency score
        score_signal = min(1.0, max(0.0, top_score)) if top_score <= 1.0 else min(1.0, top_score / 10.0)
        sufficiency = (
            0.50 * query_coverage
            + 0.35 * entity_coverage
            + 0.15 * score_signal
            - 0.10 * redundancy_ratio
        )
        sufficiency = max(0.0, min(1.0, sufficiency))
        is_sufficient = sufficiency >= self.sufficiency_threshold and (entity_coverage >= 0.5 or not entities)

        if is_sufficient:
            reason = "sufficient_evidence"
        elif missing:
            reason = f"missing_entities:{','.join(missing[:3])}"
        else:
            reason = "low_query_coverage"

        return EvidenceAssessment(
            sufficiency_score=round(sufficiency, 4),
            is_sufficient=is_sufficient,
            query_coverage=round(query_coverage, 4),
            entity_coverage=round(entity_coverage, 4),
            redundancy_ratio=round(redundancy_ratio, 4),
            top_score=round(top_score, 4),
            score_spread=round(score_spread, 4),
            missing_entities=missing,
            contradiction_detected=False,
            reason=reason,
        )
