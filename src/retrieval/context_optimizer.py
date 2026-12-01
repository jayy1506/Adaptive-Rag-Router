from __future__ import annotations

import re
from typing import Any

from src.evaluation.metrics import estimate_tokens

_WORD_RE = re.compile(r"\w+")


def _token_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def optimize_context(
    passages: list[dict[str, Any]],
    max_tokens: int = 1600,
    dedup_jaccard_threshold: float = 0.85,
    max_chunks: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate near-identical passages and enforce context token budget.

    Returns:
        (selected_passages, rejected_passages, optimization_stats)
    """
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    selected_token_sets: list[set[str]] = []
    used_tokens = 0

    for p in passages:
        text = p.get("text", "").strip()
        if not text:
            rejected.append({**p, "rejected_reason": "empty_text"})
            continue

        t_set = _token_set(text)
        if any(_jaccard(t_set, prev) >= dedup_jaccard_threshold for prev in selected_token_sets):
            rejected.append({**p, "rejected_reason": "near_duplicate"})
            continue

        p_tokens = estimate_tokens(f"{p.get('title', '')}: {text}")
        if max_chunks is not None and len(selected) >= max_chunks:
            rejected.append({**p, "rejected_reason": "max_chunks_reached"})
            continue

        if used_tokens + p_tokens > max_tokens and len(selected) > 0:
            rejected.append({**p, "rejected_reason": "token_budget_exceeded"})
            continue

        selected.append({**p, "selected": True})
        selected_token_sets.append(t_set)
        used_tokens += p_tokens

    stats = {
        "input_count": len(passages),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "estimated_context_tokens": used_tokens,
    }
    return selected, rejected, stats
