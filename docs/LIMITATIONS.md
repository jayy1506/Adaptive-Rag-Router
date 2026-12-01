# Limitations & External Blockers

1. **Missing LLM API Credentials in Current Environment:** `GEMINI_API_KEY` is not configured in `.env` or environment variables. Consequently, live end-to-end LLM generation benchmarks (`final_benchmark_v2.json`) and live re-labeling of `train_labeled.jsonl` / `val_labeled.jsonl` could not be executed in this environment without fabricating results.
2. **Pre-Repair Router Artifact (`results/router_model.joblib`):** The existing saved model artifact was trained on V1 fallback-contaminated labels (95.32% class 15). Once `GEMINI_API_KEY` is provided, run `python -m src.router.labeler --force` followed by `python -m src.router.train` to rebuild `router_model.joblib` on real LLM labels.
3. **Lightweight Heuristic Verification & Evidence Scoring:** `EvidenceEvaluator` and `AnswerVerifier` use fast lexical/entity overlap and citation-index validation for CPU efficiency. They do not guarantee semantic factual correctness without an optional NLI/LLM verifier.
4. **PDF Extraction Dependency:** `.pdf` uploads require `pypdf` if not installed; `.txt`, `.md`, `.csv`, and `.docx` work with zero extra dependencies.
