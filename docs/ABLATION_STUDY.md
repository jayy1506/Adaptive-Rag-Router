# Ablation Study

## 1. Retrieval Ablation (`test.jsonl`, `n=301`, Measured)
- **Dense-only (`ChromaRetriever`)** achieves higher top-1 MRR (`0.8670`) than BM25 (`0.8057`).
- **Sparse-only (`BM25Retriever`)** complements dense retrieval on exact entity names and dates.
- **Hybrid RRF** combines both, improving Recall@5 (`0.8472 -> 0.8754`), Recall@8 (`0.8688 -> 0.9037`), and Recall@15 (`0.8953 -> 0.9385`).

## 2. Pre-Repair Router Ablation (`results/router_ablation.json`, Diagnosed)
- `logreg_linguistic`: Acc `0.7625`, Macro F1 `0.3516`
- `logreg_embedding`: Acc `0.8562`, Macro F1 `0.3756`
- `xgboost_linguistic`, `xgboost_hybrid`, `small_encoder_mlp_embedding`, `small_encoder_mlp_hybrid`: all collapsed to majority class `15` (`Acc=0.9532`, `Macro F1=0.3253`, `Weighted F1=0.9303`).
- **Fix Implemented:** `src/router/labeler.py` now assigns `UNANSWERABLE_LABEL (-1)` instead of `15` on failed queries, and `src/router/train.py` selects models by `macro_f1` with `TemperatureScaler` calibration. Re-training awaits live LLM re-labeling.
