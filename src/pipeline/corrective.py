from __future__ import annotations

import re


def decompose_multihop_query(query: str, max_subquestions: int = 2) -> list[str]:
    """Bounded deterministic decomposition for multi-hop/comparison queries."""
    q = query.strip().rstrip("?")
    # Split on explicit conjunctions or comparison connectors
    parts = re.split(r"\b(?:and also|and|versus|vs\.?)\b", q, maxsplit=1, flags=re.I)
    subqs: list[str] = []
    for p in parts:
        cleaned = p.strip(" ,;:")
        if len(cleaned.split()) >= 3:
            subqs.append(cleaned + "?")
    if len(subqs) <= 1:
        # Try extracting capitalized entity phrases as focused sub-queries
        entities = re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", q)
        for ent in entities[:max_subquestions]:
            if ent.lower() not in {"what", "when", "where", "which", "who", "how", "why", "in", "the"}:
                subqs.append(ent)
    return subqs[:max_subquestions] if subqs else [query]


def rewrite_query_for_missing_entities(query: str, missing_entities: list[str]) -> str:
    """Focus a corrective retrieval query on missing entities and core terms."""
    if not missing_entities:
        # Strip common question boilerplate for cleaner keyword/dense matching
        stripped = re.sub(
            r"^(what is|what was|who is|who was|when was|where is|which|tell me about)\s+",
            "",
            query.strip(),
            flags=re.I,
        ).strip(" ?")
        return stripped or query
    return f"{' '.join(missing_entities[:3])} {query}".strip()
