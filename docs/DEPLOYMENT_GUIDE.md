# Deployment Guide

## Local Development
```bash
python -m venv venv
venv\Scripts\activate  # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env  # Add GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL)
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

## Docker (CPU-only, HF Spaces / Render)
```bash
docker build -t adaptive-rag-router:v2 .
docker run -p 7860:7860 -e GEMINI_API_KEY=your_key adaptive-rag-router:v2
```
- `Dockerfile` pre-installs CPU-only PyTorch, pre-caches `all-MiniLM-L6-v2`, and pre-builds the Chroma index during build.
- `render.yaml` exposes `/health` on `$PORT`.
- Never commit `.env` or expose secret API keys to the frontend.
