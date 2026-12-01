# Implementation Plan — Adaptive RAG Router V2

Following the **Ponytail principle** (simplest reliable implementation) and strict phase gates (`PLAN -> IMPLEMENT -> EXECUTE -> TEST -> ANALYZE -> FIX -> VERIFY -> DOCUMENT`):

1. **Phase 1 — Core RAG Pipeline Repair**: Modular LLM provider interface (Gemini, OpenAI-compatible, Ollama, explicit test-only Mock), structured errors, retry/backoff/timeout, generation modes (short-answer benchmark, conversational, research), retrieval metrics (Recall@K, MRR, nDCG) & debugger, EM/F1 & core unit tests.
2. **Phase 2 — Query Intelligence Engine**: Intent classification, retrieval requirement, complexity estimation, 14+ linguistic & embedding features, calibrated structured routing output with reason codes.
3. **Phase 3 — Router Training Rebuild**: `unanswerable` (`-1`) label in `assign_cheapest_k`, cost-sensitive objective, model ablation (Majority, Rule-based, LogReg, RandomForest, XGBoost, MLP), probability calibration (ECE, Brier, temperature/isotonic), rich model metadata.
4. **Phase 4 — Hybrid Retrieval Engine**: Dense (ChromaDB) + Sparse (BM25) + Reciprocal Rank Fusion + optional Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`) + Context Optimization (dedup, token budget, sentence extraction).
5. **Phase 5 — Evidence-Aware Adaptive Retrieval**: Two-stage policy (Query Intelligence -> Evidence Quality Controller), bounded rounds/tokens/latency, staged escalation, stopping conditions, full trace.
6. **Phase 6–8 — Multi-Hop, Self-Corrective & Verification**: Bounded query decomposition, corrective retrieval on low evidence, grounded citations, prompt-injection defense, abstention.
7. **Phase 9–11 — Ingestion, Layered Caching & FastAPI Backend**: Multi-format ingestion (TXT, MD, PDF, DOCX, CSV), isolated collections, 4-layer SQLite cache, expanded FastAPI endpoints with startup init, rate limiting & async support.
8. **Phase 12–13 — Premium Frontend & CPU Optimization**: 8-page "Adaptive RAG Intelligence" dashboard (Overview, Playground, Routing Intelligence, Retrieval Inspector, Comparison Lab, Benchmark Lab, Knowledge Base, Settings), singleton models, lazy init, profiling.
9. **Phase 14–18 — Scientific Benchmarking, Testing, Security, Deployment & Docs**: Reproducible NQ/HotpotQA/SQuAD benchmarks, ablations, Pareto plots, security hardening, Docker/Render/HF Spaces/CI, full research docs.
