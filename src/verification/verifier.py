from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_CITATION_RE = re.compile(r"\[(\d+)\]")
_WORD_RE = re.compile(r"\w+")
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"system\s+prompt", re.I),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode", re.I),
    re.compile(r"disregard\s+the\s+above", re.I),
)


def sanitize_passage_text(text: str) -> str:
    """Neutralize common prompt-injection directives in untrusted retrieved passages."""
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_INSTRUCTION]", cleaned)
    return cleaned


@dataclass
class VerificationResult:
    """Result of citation and groundedness verification."""

    is_grounded: bool
    support_score: float
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    abstained: bool = False
    reason: str = "verified"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AnswerVerifier:
    """Verifies that generated answers are supported by retrieved passages and have valid citations."""

    def verify(
        self,
        answer: str,
        passages: list[dict[str, Any]],
        k: int,
    ) -> VerificationResult:
        clean_ans = answer.strip()
        if not clean_ans or clean_ans.upper() == "UNANSWERABLE":
            return VerificationResult(
                is_grounded=False,
                support_score=0.0,
                abstained=True,
                reason="abstained_or_empty",
            )

        if k <= 0 or not passages:
            return VerificationResult(
                is_grounded=True,
                support_score=1.0,
                abstained=False,
                reason="parametric_no_retrieval",
            )

        # Check explicit [1], [2] citations against actual retrieved passage count
        cited_indices = [int(m) for m in _CITATION_RE.findall(clean_ans)]
        valid_cits: list[str] = []
        invalid_cits: list[str] = []
        for idx in dict.fromkeys(cited_indices):
            if 1 <= idx <= len(passages):
                valid_cits.append(str(passages[idx - 1].get("id", f"doc_{idx}")))
            else:
                invalid_cits.append(f"[{idx}]")

        # Lexical groundedness check: fraction of answer content tokens present in retrieved passages
        ans_tokens = set(_WORD_RE.findall(clean_ans.lower()))
        passage_tokens = set()
        for p in passages:
            passage_tokens |= set(_WORD_RE.findall(f"{p.get('title', '')} {p.get('text', '')}".lower()))

        if not ans_tokens:
            support_score = 0.0
        else:
            support_score = len(ans_tokens & passage_tokens) / len(ans_tokens)

        unsupported_claims: list[str] = []
        if support_score < 0.35:
            unsupported_claims.append(clean_ans[:160])

        is_grounded = len(invalid_cits) == 0 and support_score >= 0.35
        reason = "verified"
        if invalid_cits:
            reason = "fabricated_citation_detected"
        elif support_score < 0.35:
            reason = "low_evidence_support"

        return VerificationResult(
            is_grounded=is_grounded,
            support_score=round(support_score, 4),
            valid_citations=valid_cits,
            invalid_citations=invalid_cits,
            unsupported_claims=unsupported_claims,
            abstained=False,
            reason=reason,
        )
