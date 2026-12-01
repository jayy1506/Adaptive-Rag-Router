# Experimental Methodology

## Datasets & Splits
- **Corpus:** `10,929` unique passages (`data/processed/passages.jsonl`) sampled from HotpotQA (multi-hop) and Natural Questions (single-hop).
- **Deterministic Splits:** `train` (`1,399`), `val` (`299`), `test` (`301`), deduplicated on normalized query text. The final `test` split is never used for threshold tuning or router training.

## Controlled Variables
- Fixed baselines (`k=0, 3, 5, 8, 10, 15`), hybrid retrieval (`k=8`), and `adaptive_router_v2` share the same corpus, `RAGGenerator(mode="benchmark")`, prompt template (`v2.0`), token accounting, and test split.
- Cached (`--cached`) and uncached (`--uncached`) benchmarks are strictly separated.
- Provider errors are never masked by heuristic fallbacks and are reported explicitly via `api_error_rate`.

## Metrics
- **Answer Quality:** Exact Match (EM), Token F1 (SQuAD-normalized), Faithfulness (citation + lexical support).
- **Retrieval Quality:** Recall@K, MRR@K, nDCG@K, Answer-in-Passage Recall@K.
- **Router Quality:** Macro F1, Balanced Accuracy, Weighted F1, Confusion Matrix, ECE, Brier Score.
- **Efficiency & Reliability:** Avg Executed K, Avg Total Tokens, p50/p95 Latency, Cache Hit Rate, API Error Rate, Abstention Rate.
