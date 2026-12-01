# Research Contribution Summary

**Title:** *Evidence-Aware Adaptive Retrieval Routing for Cost-Efficient and Reliable Retrieval-Augmented Generation Systems*

1. **Failure-Mode Diagnosis of Naive Adaptive RAG:** Demonstrated empirically how silent heuristic fallbacks + monotonic tie-breaking in optimal-K labeling (`assign_cheapest_k`) + `weighted_f1` model selection cause catastrophic majority-class collapse (`k=15` on 100% of queries, 95.32% accuracy = majority baseline, 0.3253 Macro F1).
2. **Unanswerable-Aware Optimal-K Labeling:** Replaced forced `k=15` assignment on failed queries with an explicit `UNANSWERABLE_LABEL (-1)` and failure taxonomy (`generator_error`, `retrieval_miss`, `insufficient_evidence`).
3. **Two-Stage Evidence-Aware Routing:** Combines pre-retrieval Query Intelligence (intent, complexity, calibrated confidence) with post-retrieval Evidence Evaluation (query/entity coverage, redundancy, score spread) and bounded corrective/multi-hop retrieval with explicit stopping conditions.
4. **Hybrid RRF Retrieval & Grounded Verification:** Integrates Dense (ChromaDB) + Sparse (BM25) + Reciprocal Rank Fusion, context deduplication/token budgeting, prompt-injection sanitization, and citation verification.
