# RAG Pipeline API

A FastAPI-based Retrieval-Augmented Generation (RAG) pipeline using:
- Qdrant for vector storage
- BGE-M3 embeddings
- Ollama (Qwen3:14b) for generation

## Features
- Add documents
- Upload and index PDFs
- Semantic search
- Ask questions with RAG

## Run Locally
```bash
uvicorn main:app --reload
