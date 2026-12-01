# Root-Cause Analysis

## Verified Experimental Evidence (Phase 0 Audit)

### 1. Why Exact Match = 0% and Answer F1 = 0.105 Across All Retrieval Policies
- **Environment check:** `GEMINI_API_KEY` and `GEMINI_API_KEY_FALLBACK` are unset (`len=0`, no `.env` file).
- **Code path:** `RAGGenerator._call_gemini()` returns `None`. For `k=0`, `generate()` returns `""` (`avg_tokens_out=1.0`, `EM=0.0`, `F1=0.0`). For `k>0`, `generate()` calls `_extract_best_answer_span()`, which returns a full sentence up to 200 characters (`avg_tokens_out=31.9`).
- **Why `k=3, 5, 10, 15` have identical `0.105` F1:** `_extract_best_answer_span()` scores sentences using `overlap * (1.0 / (p_idx + 1))`. Because passage 0 has weight `1.0` and passage 3+ has weight `<= 0.25`, `k=3, 5, 8, 10, 15` select the exact same sentence on **99.8%** of `train` (`1396/1399`) and **97.0%** of `val` (`290/299`).

### 2. Why Generation Latency is ~1.0–2.49 ms
- Neither `_extract_best_answer_span()` nor SQLite `llm_cache.sqlite` hits make any network call. `data/llm_cache.sqlite` contains a fallback sentence (`k=15`, `tokens_out=19`, `latency_ms=1.35`).

### 3. Why Optimal-K Labels Skewed 95.32% to K=15
- In `src/router/labeler.py`, `assign_cheapest_k()` checks `f1 >= 0.5 or em >= 1.0`. Under fallback generation, **95.3%** of queries fail (`1333/1399` train, `285/299` val; `50.5%` val have `f1 == 0.0`).
- The tie-breaker (`if f1 >= best_f1`) overwrites `best_k` with the largest `k` (`15`), yielding:
  - `train_labeled.jsonl`: `{3: 67, 8: 1, 15: 1331}` (95.14% class `15`, 0% class `0`)
  - `val_labeled.jsonl`: `{3: 9, 8: 5, 15: 285}` (95.32% class `15`, 0% class `0`)

### 4. Why 4 Classifier Architectures Reported Identical 95.32% Accuracy
- `285 / 299 = 0.953177`.
- `XGBoost (linguistic)`, `XGBoost (hybrid)`, `SmallEncoderMLP (embedding)`, and `SmallEncoderMLP (hybrid)` all collapsed to predicting `15` for 100% of queries (`299/299`).
- Confusion matrix of the saved `XGBoost` router on `val_labeled.jsonl` (labels `[3, 8, 15]`):
  ```
  [[  0,   0,   9],
   [  0,   0,   5],
   [  0,   0, 285]]
  ```
- Majority-class baseline (`always 15`): `Accuracy = 0.9532`, `Macro F1 = 0.3253` — identical to the saved router.
- `train.py` selected `xgboost_linguistic` because it optimized `weighted_f1` (`0.9303`) instead of `macro_f1` (`0.3253`, vs `logreg_embedding` `0.3756`).

### 5. Why Adaptive Average K = 15.0 and Consumes 2023.4 Tokens
- The collapsed router predicts `k=15` with `min confidence = 0.6605` (median `0.9855`), so `executed_k = 15.0` on 100% of queries.

### 6. Verified Components (No Bug Found)
- **EM & F1 Metrics (`src/evaluation/metrics.py`):** 6/6 manual test cases passed.
- **ChromaDB Index (`data/chroma_db`):** `10,929` passages match `passages.jsonl` 1:1. Answer-in-passage recall is `76.4%@3`, `82.7%@8`, `85.4%@15` on `test` (`n=301`).
