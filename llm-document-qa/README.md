# llm-document-qa

A local-first RAG-style Document Q&A project built with FastAPI, Sentence Transformers, and a local vector index.

No paid APIs. No API keys. No hosted vector databases. No real external LLM calls.

This is intentionally practical: put documents in a folder, ingest them, ask questions over the indexed chunks, and get a deterministic answer with citations back.

## What it does

- Loads `.txt`, `.md`, and `.pdf` files from `data/documents/`
- Cleans and chunks document text with overlap
- Creates local embeddings with Sentence Transformers using `all-MiniLM-L6-v2`
- Stores a local FAISS index under `data/vector_store/`
- Retrieves top-k chunks for a natural language question
- Builds a deterministic, document-grounded answer from retrieved chunks
- Serves everything through a FastAPI REST API

The answer generator is not Claude, GPT, or a fake chatbot wrapper. It is a deterministic local synthesizer that uses retrieved chunks and cites filenames plus chunk indexes. If the context is weak or missing, it says:

> I don’t know based on the provided documents.

## Why this exists

This project honestly supports these bullets:

- Built a retrieval augmented generation pipeline to answer natural language queries over custom document sets.
- Implemented vector similarity search for context retrieval and prompt construction.
- Deployed as a REST API using FastAPI.

It keeps the RAG architecture without sneaking in a paid model dependency.

## Project layout

```text
llm-document-qa/
  app/
    main.py
    api/routes.py
    core/
      config.py
      rag_pipeline.py
      document_loader.py
      chunker.py
      embedder.py
      vector_store.py
      answer_generator.py
    models/schemas.py
  data/documents/
  tests/
  scripts/ingest_documents.py
  README.md
  requirements.txt
  Dockerfile
  docker-compose.yml
  .env.example
  .gitignore
```

## Setup

Use Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your files to:

```text
data/documents/
```

Supported inputs are `.txt`, `.md`, and `.pdf`.

## Model note

The app uses `sentence-transformers/all-MiniLM-L6-v2` for local embeddings.

By default, `RAG_ALLOW_MODEL_DOWNLOAD=false`. That means the application will not try to fetch the model at runtime. Use an existing local cache or point `RAG_MODEL_NAME` at a local model directory if you want a fully offline run.

If you explicitly choose to let Sentence Transformers download the open-source model once, set `RAG_ALLOW_MODEL_DOWNLOAD=true`. That is optional, and it is still not a paid API or hosted LLM call.

## Run locally

Ingest documents:

```bash
python scripts/ingest_documents.py
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://localhost:8000/docs
```

## API

Health:

```bash
curl http://localhost:8000/health
```

Ingest:

```bash
curl -X POST http://localhost:8000/ingest
```

Ask:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "top_k": 5}'
```

Example response:

```json
{
  "answer": "Based on the provided documents:\n- FastAPI serves the REST API. [api.md: chunk 0]",
  "sources": [
    {
      "filename": "api.md",
      "chunk_index": 0,
      "score": 0.82,
      "preview": "FastAPI serves the REST API."
    }
  ]
}
```

## Tests

```bash
pytest
```

The tests use lightweight fake embeddings where appropriate. They do not need a model download, an API key, or a cloud account.

## Docker

Build and run:

```bash
docker compose up --build
```

The compose file mounts `./data` and `./models` so your documents, index, and local model cache can survive container rebuilds.

## Configuration

All config is local and `.env` based.

```text
RAG_DOCUMENTS_DIR=data/documents
RAG_VECTOR_STORE_DIR=data/vector_store
RAG_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
RAG_MODEL_CACHE_DIR=models
RAG_ALLOW_MODEL_DOWNLOAD=false
RAG_CHUNK_SIZE=900
RAG_CHUNK_OVERLAP=150
RAG_DEFAULT_TOP_K=5
RAG_MIN_SIMILARITY_SCORE=0.2
```

No secret keys are needed.

## Future improvements

- Add optional Claude/OpenAI integration behind a disabled-by-default config flag.
- Add streaming answers for larger document sets.
- Add a small UI for upload, ingestion, and question history.
- Add hybrid search with keyword plus vector retrieval.
