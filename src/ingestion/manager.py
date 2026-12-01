from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import sqlite3
import threading
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".docx", ".pdf"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    return re.sub(r"[^a-zA-Z0-9._\-]", "_", base)[:120]


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds max size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")

    if ext in (".txt", ".md"):
        return content.decode("utf-8", errors="replace")

    if ext == ".csv":
        text_stream = io.StringIO(content.decode("utf-8", errors="replace"))
        reader = csv.reader(text_stream)
        rows = [" | ".join(cell.strip() for cell in row if cell.strip()) for row in reader]
        return "\n".join(r for r in rows if r)

    if ext == ".docx":
        # Ponytail: stdlib zipfile + XML parser extracts DOCX paragraphs without extra dependencies
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError("Invalid DOCX archive: missing word/document.xml")
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        texts = [elem.text for elem in root.iter() if elem.tag.endswith("}t") and elem.text]
        return " ".join(texts)

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF extraction requires 'pypdf' package.") from exc
        reader = PdfReader(io.BytesIO(content))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    raise ValueError(f"Unsupported extension: {ext}")


def chunk_text(text: str, chunk_size_words: int = 120, overlap_words: int = 20) -> list[str]:
    words = text.split()
    if not words:
        return []
    if chunk_size_words <= overlap_words:
        overlap_words = max(0, chunk_size_words // 4)
    chunks: list[str] = []
    step = max(1, chunk_size_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size_words >= len(words):
            break
    return chunks


class KnowledgeBaseManager:
    """Manages user-uploaded documents in isolated ChromaDB collections."""

    def __init__(
        self,
        chroma_dir: str = "data/chroma_db",
        registry_db: str = "data/kb_registry.sqlite",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.registry_db = Path(registry_db)
        self.registry_db.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self._init_registry()

    def _init_registry(self):
        with self._lock, sqlite3.connect(str(self.registry_db)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    doc_id TEXT PRIMARY KEY,
                    collection_name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_ids_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @staticmethod
    def _safe_collection_name(collection: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", collection.strip())[:48] or "default"
        # Prevent cross-contamination with benchmark corpus
        if clean == "rag_router_passages":
            clean = "user_default"
        return f"user_kb_{clean}" if not clean.startswith("user_kb_") else clean

    def upload_document(
        self,
        filename: str,
        content: bytes,
        collection: str = "default",
        chunk_size_words: int = 120,
        overlap_words: int = 20,
    ) -> dict[str, Any]:
        safe_name = sanitize_filename(filename)
        text = extract_text_from_bytes(safe_name, content)
        if not text.strip():
            raise ValueError("Extracted document text is empty.")

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        col_name = self._safe_collection_name(collection)

        with self._lock, sqlite3.connect(str(self.registry_db)) as conn:
            dup = conn.execute(
                "SELECT doc_id, filename FROM kb_documents WHERE content_hash = ? AND collection_name = ?",
                (content_hash, col_name),
            ).fetchone()
            if dup:
                return {
                    "doc_id": dup[0],
                    "filename": dup[1],
                    "collection": col_name,
                    "duplicate": True,
                    "chunk_count": 0,
                }

        chunks = chunk_text(text, chunk_size_words=chunk_size_words, overlap_words=overlap_words)
        doc_id = f"doc_{content_hash[:12]}"
        chunk_ids = [f"{doc_id}_c{i}" for i in range(len(chunks))]
        metadatas = [{"title": safe_name, "doc_id": doc_id, "chunk_index": i, "is_supporting": False} for i in range(len(chunks))]

        col = self.client.get_or_create_collection(name=col_name, embedding_function=self.ef, metadata={"hnsw:space": "cosine"})
        col.upsert(ids=chunk_ids, documents=chunks, metadatas=metadatas)

        with self._lock, sqlite3.connect(str(self.registry_db)) as conn:
            conn.execute(
                """
                INSERT INTO kb_documents (doc_id, collection_name, filename, content_hash, chunk_count, char_count, chunk_ids_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, col_name, safe_name, content_hash, len(chunks), len(text), json.dumps(chunk_ids)),
            )
            conn.commit()

        return {
            "doc_id": doc_id,
            "filename": safe_name,
            "collection": col_name,
            "duplicate": False,
            "chunk_count": len(chunks),
            "char_count": len(text),
        }

    def list_documents(self, collection: str | None = None) -> list[dict[str, Any]]:
        with self._lock, sqlite3.connect(str(self.registry_db)) as conn:
            if collection:
                col_name = self._safe_collection_name(collection)
                rows = conn.execute(
                    "SELECT doc_id, collection_name, filename, chunk_count, char_count, created_at FROM kb_documents WHERE collection_name = ? ORDER BY created_at DESC",
                    (col_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT doc_id, collection_name, filename, chunk_count, char_count, created_at FROM kb_documents ORDER BY created_at DESC"
                ).fetchall()
        return [
            {
                "doc_id": r[0],
                "collection": r[1],
                "filename": r[2],
                "chunk_count": r[3],
                "char_count": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, sqlite3.connect(str(self.registry_db)) as conn:
            row = conn.execute(
                "SELECT collection_name, chunk_ids_json FROM kb_documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if not row:
                return False
            col_name, chunk_ids_json = row
            chunk_ids = json.loads(chunk_ids_json)
            try:
                col = self.client.get_collection(name=col_name, embedding_function=self.ef)
                if chunk_ids:
                    col.delete(ids=chunk_ids)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed deleting chunks for %s: %s", doc_id, exc)
            conn.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
        return True
