# Architecture — Adaptive RAG Router V2

```mermaid
flowchart TD
    Q[User Query] --> QI[Query Intelligence Engine\nIntent, Complexity, Initial K, Reason Codes]
    QI -->|No Retrieval / Math| GEN
    QI -->|Retrieve| RET[Hybrid Retrieval Engine\nDense Chroma + Sparse BM25 + RRF]
    RET --> RR[Cross-Encoder Reranker\nOptional MiniLM-L-6-v2]
    RR --> EV[Evidence Evaluator\nCoverage, Score Dist, Redundancy]
    EV -->|Insufficient & Budget Left| COR[Corrective / Multi-Hop\nRewrite / Decompose / Expand K]
    COR --> RET
    EV -->|Sufficient| OPT[Context Optimizer\nDedup, Token Budget]
    EV -->|Exhausted| ABS[Abstain / Insufficient Evidence]
    OPT --> GEN[Modular LLM Generator\nGemini / OpenAI / Ollama / TestMock]
    GEN --> VER[Answer Verifier & Citations\nGroundedness + Injection Guard]
    VER --> OUT[Structured Response + Full Trace]
```

## Key Design Principles
- **No silent fallbacks**: Provider errors surface explicitly as structured `ProviderError` results and are never cached.
- **Separation of concerns**: Retrieval, reranking, evidence scoring, generation, verification, and caching are independent, testable modules.
- **CPU-first efficiency**: Singleton model loading, lazy optional cross-encoder, stdlib SQLite layered caching, and lightweight BM25.
