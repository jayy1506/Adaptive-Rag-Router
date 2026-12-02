from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.generation.generator import GenerationMode, load_config
from src.ingestion.manager import KnowledgeBaseManager
from src.pipeline.adaptive import AdaptiveRetrievalPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_pipeline: AdaptiveRetrievalPipeline | None = None
_kb_manager: KnowledgeBaseManager | None = None
_telemetry_lock = threading.Lock()
_telemetry_log: list[dict[str, Any]] = []
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
RATE_LIMIT_RPM = 120


def get_pipeline() -> AdaptiveRetrievalPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Initializing AdaptiveRetrievalPipeline for API server...")
        _pipeline = AdaptiveRetrievalPipeline()
    return _pipeline


def get_kb_manager() -> KnowledgeBaseManager:
    global _kb_manager
    if _kb_manager is None:
        _kb_manager = KnowledgeBaseManager()
    return _kb_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up pipeline only if not in lightweight test import
    yield


app = FastAPI(
    title="Adaptive RAG Intelligence API",
    description="Evidence-aware adaptive retrieval orchestration platform (V2)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "X-Request-Id",
        "X-Router-Latency-Ms",
        "X-Retrieval-Latency-Ms",
        "X-Generation-Latency-Ms",
        "X-Total-Latency-Ms",
    ],
)


@app.middleware("http")
async def request_context_and_rate_limit(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = _rate_buckets[client_ip]
    while bucket and bucket[0] < now - 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_RPM:
        return Response(content=json.dumps({"detail": "Rate limit exceeded"}), status_code=429, media_type="application/json")
    bucket.append(now)

    response = await call_next(request)
    response.headers["X-Request-Id"] = req_id
    return response


def _record_telemetry(result_dict: dict[str, Any]):
    with _telemetry_lock:
        _telemetry_log.append(
            {
                "query_len": len(result_dict.get("query", "")),
                "predicted_k": result_dict.get("predicted_k", 0),
                "executed_k": result_dict.get("executed_k", 0),
                "total_tokens": result_dict.get("total_tokens", 0),
                "total_latency_ms": result_dict.get("total_latency_ms", 0.0),
                "cached": bool(result_dict.get("cached", False)),
                "status": result_dict.get("status", "ok"),
                "strategy": result_dict.get("recommended_strategy", "hybrid"),
                "sufficient": bool(result_dict.get("evidence_quality", {}).get("is_sufficient", True)),
            }
        )
        if len(_telemetry_log) > 2000:
            del _telemetry_log[:500]


# Request / Response Schemas
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Input question or prompt")
    use_cache: bool = Field(True, description="Whether to query the SQLite LLM cache")
    mode: GenerationMode = Field("benchmark", description="Generation mode: benchmark | conversational | research")
    strategy: str | None = Field(None, description="Optional retrieval strategy override: hybrid | dense | sparse")
    k_override: int | None = Field(None, ge=0, le=30, description="Optional fixed-K override")


class PredictResponse(BaseModel):
    query: str
    predicted_k: int
    confidence: float
    probabilities: dict[int, float]
    router_latency_ms: float
    intent: str = "factual_lookup"
    reason_codes: list[str] = []


class RouteResponse(BaseModel):
    query: str
    predicted_k: int
    executed_k: int
    confidence: float
    probabilities: dict[int, float]
    fallback_triggered: bool
    router_latency_ms: float
    intent: str = "factual_lookup"
    recommended_strategy: str = "hybrid"
    reason_codes: list[str] = []


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field("", max_length=5000)
    rating: int = Field(..., ge=-1, le=1)
    comment: str = Field("", max_length=1000)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "version": "2.0.0"}


@app.get("/ready")
def readiness_check() -> dict[str, Any]:
    try:
        cfg = load_config()
        gen_cfg = cfg.get("generation", {})
        if _pipeline is None:
            from src.generation.providers import create_provider
            provider = create_provider(
                provider_name=gen_cfg.get("provider", "gemini"),
                model_name=gen_cfg.get("model", "gemini-flash-lite-latest"),
            )
            return {
                "status": "cold",
                "router_loaded": Path(cfg.get("router", {}).get("model_save_path", "results/router_model.joblib")).exists(),
                "provider": provider.health_check(),
                "cache_entries": 0,
            }
        pipe = _pipeline
        return {
            "status": "ready",
            "router_loaded": pipe.router is not None,
            "provider": pipe.generator.health_check(),
            "cache_entries": pipe.generator.cache.count(),
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Readiness check failed")
        return {
            "status": "degraded",
            "router_loaded": False,
            "provider": {"provider": "unknown", "configured": False, "error": str(exc)},
            "cache_entries": 0,
        }


@app.get("/models")
def list_models() -> dict[str, Any]:
    cfg = load_config()
    gen_cfg = cfg.get("generation", {})
    active_provider = _pipeline.generator.provider.provider_name if _pipeline else gen_cfg.get("provider", "gemini")
    active_model = _pipeline.generator.model_name if _pipeline else gen_cfg.get("model", "gemini-flash-lite-latest")
    return {
        "active_provider": active_provider,
        "active_model": active_model,
        "embedding_model": cfg.get("retrieval", {}).get("embedding_model", "all-MiniLM-L6-v2"),
        "supported_providers": [
            {"id": "gemini", "models": ["gemini-flash-lite-latest", "gemini-3.8-flash", "gemini-2.5-pro"]},
            {"id": "openai_compatible", "models": ["gpt-4o-mini", "gpt-4o"]},
            {"id": "ollama", "models": ["llama3.2:3b", "mistral:7b"]},
        ],
    }


@app.get("/config")
def get_safe_config() -> dict[str, Any]:
    cfg = load_config()
    return {
        "retrieval": cfg.get("retrieval", {}),
        "router": {
            "candidate_k_values": cfg.get("router", {}).get("candidate_k_values", [0, 3, 8, 15]),
            "confidence_threshold": cfg.get("router", {}).get("confidence_threshold", 0.65),
            "escalation_k": cfg.get("router", {}).get("escalation_k", 15),
        },
        "generation": cfg.get("generation", {}),
    }


@app.get("/api/benchmark")
def get_benchmark() -> list[dict[str, Any]]:
    bench_file = Path("results/final_benchmark.json")
    if not bench_file.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not found")
    with open(bench_file, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/ablation")
def get_ablation() -> list[dict[str, Any]]:
    abl_file = Path("results/router_ablation.json")
    if not abl_file.exists():
        raise HTTPException(status_code=404, detail="Ablation results not found")
    with open(abl_file, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/experiments")
def list_experiments() -> dict[str, Any]:
    res_dir = Path("results")
    files = sorted(p.name for p in res_dir.glob("*.json")) if res_dir.exists() else []
    return {"results_files": files}


@app.post("/predict", response_model=PredictResponse)
def predict_k(req: QueryRequest) -> PredictResponse:
    pipe = get_pipeline()
    t0 = time.perf_counter()
    qi = pipe.query_engine.analyze(req.query)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return PredictResponse(
        query=req.query,
        predicted_k=qi.predicted_k,
        confidence=round(qi.calibrated_confidence, 4),
        probabilities={k: round(v, 4) for k, v in qi.probabilities.items()},
        router_latency_ms=round(lat_ms, 2),
        intent=qi.intent,
        reason_codes=qi.reason_codes,
    )


@app.post("/route", response_model=RouteResponse)
def route_query(req: QueryRequest) -> RouteResponse:
    pipe = get_pipeline()
    t0 = time.perf_counter()
    qi = pipe.query_engine.analyze(req.query)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    fallback_triggered = False
    target_k = qi.predicted_k
    if qi.predicted_k > 0 and qi.calibrated_confidence < pipe.confidence_threshold:
        fallback_triggered = True
        target_k = pipe._get_next_higher_k(qi.predicted_k)

    return RouteResponse(
        query=req.query,
        predicted_k=qi.predicted_k,
        executed_k=target_k,
        confidence=round(qi.calibrated_confidence, 4),
        probabilities={k: round(v, 4) for k, v in qi.probabilities.items()},
        fallback_triggered=fallback_triggered,
        router_latency_ms=round(lat_ms, 2),
        intent=qi.intent,
        recommended_strategy=qi.recommended_strategy,
        reason_codes=qi.reason_codes,
    )


@app.post("/query")
def execute_query(req: QueryRequest, response: Response) -> dict[str, Any]:
    try:
        pipe = get_pipeline()
        result = pipe.run(
            query=req.query,
            use_cache=req.use_cache,
            mode=req.mode,
            strategy_override=req.strategy,
            k_override=req.k_override,
        )
        res_dict = result.to_dict()
        _record_telemetry(res_dict)

        response.headers["X-Router-Latency-Ms"] = str(result.router_latency_ms)
        response.headers["X-Retrieval-Latency-Ms"] = str(round(result.retrieval_latency_ms + result.escalation_retrieval_latency_ms, 2))
        response.headers["X-Generation-Latency-Ms"] = str(round(result.generation_latency_ms + result.escalation_generation_latency_ms, 2))
        response.headers["X-Total-Latency-Ms"] = str(result.total_latency_ms)
        return res_dict
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error executing /query")
        return {
            "query": req.query,
            "status": "error",
            "answer": "",
            "error": {"error_type": type(exc).__name__, "message": str(exc)},
        }


@app.post("/query/stream")
def stream_query(req: QueryRequest):
    pipe = get_pipeline()

    def event_gen():
        res = pipe.run(query=req.query, use_cache=req.use_cache, mode=req.mode, strategy_override=req.strategy, k_override=req.k_override)
        res_dict = res.to_dict()
        _record_telemetry(res_dict)
        yield f"event: telemetry\ndata: {json.dumps({'intent': res.intent, 'predicted_k': res.predicted_k, 'executed_k': res.executed_k, 'status': res.status})}\n\n"
        yield f"event: answer\ndata: {json.dumps(res_dict)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/compare")
def compare_policies(req: QueryRequest) -> dict[str, Any]:
    pipe = get_pipeline()
    policies = [
        ("k0", 0),
        ("k3", 3),
        ("k8", 8),
        ("k15", 15),
        ("adaptive", None),
    ]
    comparisons = {}
    for label, k_val in policies:
        r = pipe.run(query=req.query, use_cache=req.use_cache, mode=req.mode, k_override=k_val)
        comparisons[label] = r.to_dict()
    return {"query": req.query, "results": comparisons}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), collection: str = Form("default")) -> dict[str, Any]:
    kb = get_kb_manager()
    content = await file.read()
    try:
        return kb.upload_document(filename=file.filename or "document.txt", content=content, collection=collection)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/documents")
def list_documents(collection: str | None = None) -> dict[str, Any]:
    kb = get_kb_manager()
    return {"documents": kb.list_documents(collection=collection)}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    kb = get_kb_manager()
    deleted = kb.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "doc_id": doc_id}


@app.get("/analytics")
def get_analytics() -> dict[str, Any]:
    with _telemetry_lock:
        items = list(_telemetry_log)
    n = len(items)
    if n == 0:
        return {
            "total_queries": 0,
            "avg_latency_ms": 0.0,
            "avg_k": 0.0,
            "avg_tokens": 0.0,
            "cache_hit_rate": 0.0,
            "failure_count": 0,
            "sufficiency_rate": 0.0,
            "strategy_distribution": {},
        }
    strat_dist: dict[str, int] = {}
    for it in items:
        s = it["strategy"]
        strat_dist[s] = strat_dist.get(s, 0) + 1
    return {
        "total_queries": n,
        "avg_latency_ms": round(sum(i["total_latency_ms"] for i in items) / n, 2),
        "avg_k": round(sum(i["executed_k"] for i in items) / n, 2),
        "avg_tokens": round(sum(i["total_tokens"] for i in items) / n, 1),
        "cache_hit_rate": round(sum(1 for i in items if i["cached"]) / n, 4),
        "failure_count": sum(1 for i in items if i["status"] != "ok"),
        "sufficiency_rate": round(sum(1 for i in items if i["sufficient"]) / n, 4),
        "strategy_distribution": strat_dist,
    }


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, str]:
    db_path = Path("data/feedback.sqlite")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, query TEXT, answer TEXT, rating INTEGER, comment TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute("INSERT INTO feedback (query, answer, rating, comment) VALUES (?, ?, ?, ?)", (req.query, req.answer, req.rating, req.comment))
        conn.commit()
    return {"status": "recorded"}


results_dir = Path("results").resolve()
if results_dir.exists():
    app.mount("/results", StaticFiles(directory=str(results_dir)), name="results")

dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard"
if dashboard_dir.exists():
    app.mount("/", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
