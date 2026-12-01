# Project Audit (`Adaptive-Rag-Router`)

## 1. Query Lifecycle Trace
1. **Frontend (`src/dashboard/app.js`)**: Submits `POST /query` with `{ query, use_cache }`.
2. **API (`src/api/server.py`)**: `execute_query` calls `AdaptiveRetrievalPipeline.run(query, use_cache)`.
3. **Stage 1 — Router (`src/pipeline/adaptive.py` -> `src/router/models.py` -> `src/router/features.py`)**: Checks `_try_evaluate_math(query)`, otherwise extracts 14 linguistic + 384d MiniLM features and calls `RouterInferenceWrapper.predict_single()`.
4. **Stage 2 — Confidence Fallback (`src/pipeline/adaptive.py`)**: If `confidence < 0.65`, steps up to next higher `k` in `[0, 3, 8, 15]`.
5. **Stage 3 — Retrieval & Generation (`src/retrieval/indexer.py`, `src/generation/generator.py`, `src/generation/cache.py`)**: Queries ChromaDB (`all-MiniLM-L6-v2`, cosine), checks SQLite `llm_cache.sqlite`, calls Gemini or falls back silently.
6. **Stage 4 — Sufficiency Escalation (`src/pipeline/adaptive.py`)**: If `target_k < 15` and `_is_uncertain_answer(answer)`, jumps directly to `k = 15`.

## 2. Identified Problems

| ID | Severity | File Location | Evidence & Root Cause | Proposed Solution | Status |
|---|---|---|---|---|---|
| AUD-01 | Critical | `src/generation/generator.py#L45-L65, L168-L181` | `GEMINI_API_KEY` unset; `_call_gemini` catches all exceptions and returns `None`; `k=0` returns `""`, `k>0` silently falls back to `_extract_best_answer_span()`. | Modular provider interface (Gemini, OpenAI-compatible, Ollama, explicit test-only Mock); structured errors; never silently substitute heuristic for failed LLM. | Pending (Phase 1) |
| AUD-02 | Critical | `src/generation/generator.py#L96` | `_extract_best_answer_span()` weights sentences by `1 / (p_idx + 1)` and returns full sentences (~31.9 tokens), causing 0% EM and identical 0.105 F1 across `k=3,5,10,15`. | Separate short-answer benchmark, conversational, and research modes; require real LLM or explicit test mock. | Pending (Phase 1) |
| AUD-03 | Critical | `src/generation/cache.py#L39-L42` | `make_key()` hashes only `query + k + passage_texts`, omitting provider, model, prompt version, corpus version, and `is_fallback`. Fallback outputs are cached as valid responses. | Layered cache with full config keys, TTL/invalidation, and strict rule never to cache failed generations. | Pending (Phase 10) |
| AUD-04 | Critical | `src/router/labeler.py#L22-L45` | `assign_cheapest_k()` breaks ties with `f1 >= best_f1` over ascending `[0,3,8,15]`, assigning `k=15` to 95.3% of queries where all `k` fail (`f1 < 0.5`). | Add explicit `unanswerable` / insufficient-evidence label (`-1`); only assign `k` when quality threshold is met. | Pending (Phase 3) |
| AUD-05 | Critical | `src/router/train.py#L160` | Selects best model by `weighted_f1`, rewarding majority-class collapse (`Acc=0.9532`, `Macro F1=0.3253`, confusion matrix all in `k=15` column). | Select by `macro_f1` / balanced accuracy, log confusion matrices, calibrate probabilities. | Pending (Phase 3) |
| AUD-06 | High | `src/pipeline/adaptive.py#L157-L175` | Sufficiency escalation jumps directly to `k=15` instead of evidence-aware staged expansion. | Two-stage evidence-aware controller with bounded rounds, token/latency budgets, and stopping conditions. | Pending (Phase 5) |
| AUD-07 | High | `src/retrieval/indexer.py` | Dense-only `all-MiniLM-L6-v2` misses 14.6% of gold answers on `test` at `k=15`; `is_supporting` metadata is `True` for all NQ passages (`download.py#L113`), inflating perceived recall. | Hybrid retrieval (Dense + BM25 + RRF), optional Cross-Encoder reranking, and independent retrieval metrics (Recall@K, MRR, nDCG). | Pending (Phase 1 & 4) |
| AUD-08 | Medium | `requirements.txt` | Missing `google-genai`, `python-dotenv`, `datasets`, `rank-bm25` (or stdlib BM25). | Update `requirements.txt` cleanly with minimal dependencies. | Pending (Phase 1) |
| AUD-09 | Medium | `src/api/server.py`, `src/dashboard/` | Hardcoded/static-only benchmark views, no `/ready`, `/models`, `/documents/*`, `/compare`, `/analytics`, or rate limiting. | Expand FastAPI backend and redesign frontend to "Adaptive RAG Intelligence". | Pending (Phase 11-12) |
