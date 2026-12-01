# API Documentation — Adaptive RAG Intelligence V2

Base URL: `http://localhost:8000`

## Health & Metadata
- `GET /health`: Returns `{"status": "ok", "version": "2.0.0"}`.
- `GET /ready`: Checks router model, LLM provider health (without exposing secrets), and cache entry count.
- `GET /models`: Lists active provider/model, embedding model, and supported providers (`gemini`, `openai_compatible`, `ollama`).
- `GET /config`: Returns safe non-secret configuration (`retrieval`, `router`, `generation`).

## Routing & Generation
- `POST /predict`: Predicts initial `predicted_k`, `confidence`, `probabilities`, `intent`, and `reason_codes`.
- `POST /route`: Returns `predicted_k`, confidence-adjusted `executed_k`, `fallback_triggered`, `intent`, `recommended_strategy`, and `reason_codes`.
- `POST /query`: Executes the full two-stage evidence-aware pipeline. Accepts `{ query, use_cache, mode, strategy, k_override }`. Returns answer, passages, rejected passages, evidence quality, verification, and latency waterfall headers (`X-Request-Id`, `X-Router-Latency-Ms`, `X-Retrieval-Latency-Ms`, `X-Generation-Latency-Ms`, `X-Total-Latency-Ms`).
- `POST /query/stream`: Server-Sent Events (`event: telemetry`, `event: answer`).
- `POST /compare`: Runs `k=0`, `k=3`, `k=8`, `k=15`, and `adaptive` side-by-side for a single query.

## Knowledge Base & Analytics
- `POST /documents/upload`: Multipart upload (`.txt`, `.md`, `.csv`, `.docx`, `.pdf`, max 10 MB) into isolated `user_kb_*` ChromaDB collections.
- `GET /documents`: Lists uploaded user documents.
- `DELETE /documents/{doc_id}`: Deletes document chunks and registry record.
- `GET /analytics`: Live runtime query telemetry (total queries, avg latency, avg K, avg tokens, cache hit rate, failure count, sufficiency rate).
- `GET /api/benchmark`, `GET /api/ablation`, `GET /experiments`: Experiment artifacts.
- `POST /feedback`: Records user rating (`-1`..`1`) and comment into `data/feedback.sqlite`.
