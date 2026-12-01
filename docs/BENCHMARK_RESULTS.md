# Benchmark Results

## 1. Independent Retrieval Benchmark (`test.jsonl`, `n=301`, Measured)
| Retriever | Recall@3 | Recall@5 | Recall@8 | Recall@15 | Answer-in-Passage@8 | Answer-in-Passage@15 | nDCG@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense (`all-MiniLM-L6-v2`)** | 0.8007 | 0.8472 | 0.8688 | 0.8953 | 0.8272 | 0.8571 | 0.8220 |
| **Sparse (`BM25Okapi`)** | 0.7425 | 0.7990 | 0.8472 | 0.8920 | 0.7874 | 0.8472 | 0.7763 |
| **Hybrid (`Dense + BM25 + RRF`)** | 0.7957 | **0.8754** | **0.9037** | **0.9385** | **0.8538** | **0.8904** | **0.8323** |

Hybrid RRF improves Recall@15 by **+4.32 percentage points** and Answer-in-Passage@15 by **+3.33 percentage points** over dense-only retrieval.

## 2. Live Gemini Generation Verification (`gemini-flash-lite-latest`, `Hybrid RRF k=5`)
- **Live Smoke Test (`tests/test_phase1_core.py::test_live_gemini_smoke`):** `PASSED` (`"Paris"`, 11 input tokens, 1 output token).
- **Live 5-Query `test.jsonl` Sample (Uncached):** `Avg EM = 0.60`, `Avg F1 = 0.76` (3/5 exact matches, 1 partial `F1=0.80`, 1 clean `UNANSWERABLE` abstention).
- **Full 301-Query V2 Benchmark (`src/evaluation/evaluate_all.py`):** Ready to run via `python -m src.evaluation.evaluate_all` (uncached) and `python -m src.evaluation.evaluate_all --cached`.
