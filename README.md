# Adaptive RAG Router V2 — Adaptive RAG Intelligence ⚡

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-2.0.0-009688.svg)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-orange.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7.svg)](https://adaptive-rag-router.onrender.com)

**Evidence-Aware Adaptive Retrieval Routing for Cost-Efficient and Reliable Retrieval-Augmented Generation Systems**

- **Live Dashboard:** https://adaptive-rag-router.onrender.com
- **API Docs (Swagger):** https://adaptive-rag-router.onrender.com/docs

Adaptive RAG Router V2 transforms naive fixed-$k$ / classifier-only routing into a two-stage, evidence-aware RAG orchestration platform with hybrid retrieval (Dense + BM25 + RRF), bounded corrective/multi-hop retrieval, grounded citation verification, isolated document ingestion, layered SQLite caching, and an 8-page research & experimentation dashboard (**Adaptive RAG Intelligence**).

---

## 📌 Key V2 Enhancements

- **Modular LLM Provider Layer (`src/generation/providers.py`)**: Supports Google Gemini (`gemini-flash-lite-latest`), OpenAI-compatible APIs, local Ollama, and an explicit test-only `MockTestProvider`. Never silently substitutes heuristic answers when a real LLM fails; surfaces structured `ProviderError`s with bounded exponential backoff.
- **Query Intelligence Engine (`src/router/intelligence.py`)**: Classifies query intent (`greeting`, `mathematical`, `ambiguous`, `definition`, `factual_lookup`, `temporal`, `comparison`, `multi_hop`, `analytical`, `summarization`), retrieval requirement, complexity estimate, calibrated confidence, and deterministic reason codes.
- **Unanswerable-Aware Router Training (`src/router/labeler.py`, `src/router/train.py`, `src/router/calibration.py`)**: Assigns `UNANSWERABLE_LABEL (-1)` instead of blindly assigning $k=15$ to failed queries, optimizes `macro_f1` instead of `weighted_f1`, and calibrates probabilities via temperature scaling (ECE & Brier score).
- **Hybrid Retrieval & Context Optimization (`src/retrieval/hybrid.py`, `src/retrieval/context_optimizer.py`)**: Combines ChromaDB dense search (`all-MiniLM-L6-v2`) and `BM25Okapi` sparse search via Reciprocal Rank Fusion (RRF), optional `CrossEncoderReranker`, near-duplicate removal, and token budgeting.
- **Evidence-Aware Two-Stage Controller (`src/evidence/evaluator.py`, `src/pipeline/adaptive.py`, `src/pipeline/corrective.py`)**: Evaluates query/entity coverage and score spread before generation, performs bounded multi-hop decomposition or entity-focused rewriting when evidence is insufficient, and stops if evidence does not improve.
- **Verification & Prompt-Injection Defense (`src/verification/verifier.py`)**: Validates `[1]`, `[2]` citations against retrieved passages, scores lexical support, and sanitizes untrusted passage instructions.
- **Isolated Knowledge Base & Layered Caching (`src/ingestion/manager.py`, `src/cache/layered_cache.py`)**: Supports `.txt`, `.md`, `.csv`, `.docx`, and `.pdf` uploads into `user_kb_*` collections isolated from the benchmark corpus, plus 4-layer TTL caching.
- **8-Page Interactive Dashboard (`src/dashboard/`)**: Overview, AI Playground, Routing Intelligence, Retrieval Inspector, Comparison Lab, Benchmark Lab, Knowledge Base, and System Settings (dark & light themes).

---

## 🏗️ V2 Architecture

```mermaid
flowchart TD
    Q[User Query] --> QI[Query Intelligence Engine\nIntent, Complexity, Calibrated K, Reason Codes]
    QI -->|Greeting / Math / Ambiguous| GEN
    QI -->|Retrieve| RET[Hybrid Retrieval Engine\nDense Chroma + Sparse BM25 + RRF]
    RET --> RR[Optional Cross-Encoder Reranker]
    RR --> EV[Evidence Evaluator\nQuery & Entity Coverage, Score Spread]
    EV -->|Insufficient & Budget Left| COR[Bounded Corrective / Multi-Hop\nRewrite / Decompose / Step-Up K]
    COR --> RET
    EV -->|Sufficient| OPT[Context Optimizer & Injection Guard]
    EV -->|No Gain| ABS[Stop / Abstain]
    OPT --> GEN[Modular LLM Generator\nGemini / OpenAI / Ollama]
    GEN --> VER[Answer & Citation Verifier]
    VER --> OUT[Structured Response + Full Telemetry]
```

---

## 📊 Verified Results

### 1. Pre-Repair V1 Failure Diagnosis (`results/final_benchmark.json`, $n=301$)

| System Policy (V1) | Avg $k$ | Exact Match | Token $F_1$ | Avg Tokens | p50 Latency | Root Cause |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline_k0` | 0.0 | 0.0% | 0.000 | 34.6 | 1.01 ms | `GEMINI_API_KEY` unset -> returned `""` |
| `baseline_k3` | 3.0 | 0.0% | 0.105 | 470.2 | 39.58 ms | Silent heuristic sentence extractor |
| `baseline_k5` | 5.0 | 0.0% | 0.105 | 714.7 | 34.10 ms | `1/(p_idx+1)` rank bias picks same sentence |
| `baseline_k10` | 10.0 | 0.0% | 0.105 | 1376.3 | 33.00 ms | `1/(p_idx+1)` rank bias picks same sentence |
| `adaptive_router` (V1) | 15.0 | 0.0% | 0.105 | 2023.4 | 40.34 ms | Label collapse (95.32% class 15) + `weighted_f1` selection |

### 2. Independent Retrieval Benchmark (`data/processed/test.jsonl`, $n=301$)

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@8 | Recall@10 | Recall@15 | Answer@15 | MRR@15 | nDCG@15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (`all-MiniLM-L6-v2`) | **0.6047** | **0.8007** | 0.8472 | 0.8688 | 0.8787 | 0.8953 | 0.8571 | **0.8670** | 0.8220 |
| Sparse (`BM25Okapi`) | 0.5282 | 0.7425 | 0.7990 | 0.8472 | 0.8688 | 0.8920 | 0.8472 | 0.8057 | 0.7763 |
| **Hybrid (`Dense + BM25 + RRF`)** | 0.5847 | 0.7957 | **0.8754** | **0.9037** | **0.9136** | **0.9385** | **0.8904** | 0.8570 | **0.8323** |

Hybrid RRF improves **Recall@15 by +4.32 percentage points** and **Answer-in-Passage@15 by +3.33 percentage points** over dense-only retrieval.

### 3. Live Generation Verification (`gemini-flash-lite-latest`, `Hybrid RRF k=5`, Uncached)
- **V2 Live 5-Query `test.jsonl` Sample:** **`Avg EM = 0.60`**, **`Avg F1 = 0.76`** (3/5 exact matches, 1 partial `F1 = 0.80`, 1 clean `UNANSWERABLE` abstention).
- **Note:** Full 301-query live Gemini benchmark (`python -m src.evaluation.evaluate_all`) is ready to run whenever full API quota is allocated.

### 4. Pareto Frontier Plots (V1 Baseline Reference)
| Accuracy ($F_1$) vs. Inference Token Cost | Accuracy ($F_1$) vs. Total Latency (p50) |
| :---: | :---: |
| ![Pareto Accuracy vs Cost](results/pareto_accuracy_vs_cost.png) | ![Pareto Accuracy vs Latency](results/pareto_accuracy_vs_latency.png) |

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/jayy1506/Adaptive-Rag-Router.git
cd Adaptive-Rag-Router
python -m venv venv
venv\Scripts\activate  # On Unix: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
copy .env.example .env  # Add GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL)
```

### 3. Run Tests & Server
```bash
pytest -q
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` for the **Adaptive RAG Intelligence** dashboard and `http://127.0.0.1:8000/docs` for Swagger API documentation.

### 4. Re-Label, Retrain & Benchmark
```bash
python -m src.router.labeler --force
python -m src.router.train
python -m src.evaluation.evaluate_all          # uncached
python -m src.evaluation.evaluate_all --cached # cached
```

---

## 📚 Documentation
- [Project Audit](docs/PROJECT_AUDIT.md) & [Root-Cause Analysis](docs/ROOT_CAUSE_ANALYSIS.md)
- [Architecture](docs/ARCHITECTURE.md) & [API Documentation](docs/API_DOCUMENTATION.md)
- [Experimental Methodology](docs/EXPERIMENTAL_METHODOLOGY.md), [Benchmark Results](docs/BENCHMARK_RESULTS.md) & [Ablation Study](docs/ABLATION_STUDY.md)
- [Limitations](docs/LIMITATIONS.md), [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) & [Final Report](docs/FINAL_REPORT.md)
