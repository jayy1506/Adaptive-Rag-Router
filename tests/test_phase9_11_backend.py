from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import app
from src.cache.layered_cache import LayeredCache
from src.ingestion.manager import KnowledgeBaseManager, sanitize_filename


def test_layered_cache_ttl_and_invalidation(tmp_path: Path):
    lc = LayeredCache(db_path=str(tmp_path / "layered.sqlite"), default_ttl_s=60)
    lc.set("retrieval", "k1", [{"id": "d1"}])
    assert lc.get("retrieval", "k1") == [{"id": "d1"}]
    lc.invalidate_layer("retrieval")
    assert lc.get("retrieval", "k1") is None
    assert lc.summary()["retrieval"]["hits"] == 1


def test_kb_manager_upload_list_delete_and_isolation(tmp_path: Path):
    kb = KnowledgeBaseManager(
        chroma_dir=str(tmp_path / "chroma"),
        registry_db=str(tmp_path / "kb.sqlite"),
    )
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"

    res = kb.upload_document("notes.md", b"# Test Doc\nChristopher Nolan directed Inception in 2010.", collection="rag_router_passages")
    # Must prevent cross-contamination with benchmark collection
    assert res["collection"] != "rag_router_passages"
    assert res["chunk_count"] >= 1

    docs = kb.list_documents()
    assert len(docs) == 1
    assert kb.delete_document(res["doc_id"]) is True
    assert kb.list_documents() == []


def test_fastapi_v2_endpoints():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["version"] == "2.0.0"
    assert "X-Request-Id" in r_health.headers

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert "provider" in r_ready.json()

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert "supported_providers" in r_models.json()

    r_cfg = client.get("/config")
    assert r_cfg.status_code == 200
    assert "router" in r_cfg.json()

    r_analytics = client.get("/analytics")
    assert r_analytics.status_code == 200
    assert "total_queries" in r_analytics.json()
