# FastAPI + pgvector Production RAG API

Production-grade Retrieval-Augmented Generation (RAG) backend built with FastAPI, PostgreSQL (pgvector), SQLAlchemy Async, and Google Gemini.

## Key Features
- Document Ingestion (POST /ingest): Extracts text from PDF, Markdown, and TXT files, chunks with overlap, and generates L2-normalized 768-dim Gemini embeddings (gemini-embedding-001).
- HNSW Vector Search (POST /chat): Performs cosine-similarity search in PostgreSQL (pgvector) and constrains Gemini generation strictly to retrieved context.
- Verifiable Citations: Returns exact source filenames, chunk indices, similarity scores, and text excerpts alongside every response.
- Built-in Demo UI (GET /): Interactive browser interface for document management and grounded Q&A.

## Quick Start
1. Copy .env.example to .env and add your GEMINI_API_KEY.
2. Start PostgreSQL with pgvector: docker compose up -d
3. Create venv & install deps: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
4. Run API server: uvicorn app.main:app --host 0.0.0.0 --port 8000
