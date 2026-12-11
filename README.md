# Multi-Source RAG Pipeline with LangGraph Agents

A multi-agent RAG pipeline that answers questions over enterprise document collections.
Four LangGraph agents (Query Rewrite, Retrieval, Generation, Verification) work together
to return grounded answers with a confidence score.

> **Note:** This is my personal re-implementation of a system I built at Oranix Technologies.
> The original code is proprietary, so this version is written from scratch and uses
> public/sample documents only.

**Status:** 🚧 In progress — project setup done; ingestion and agents coming next.

## Planned architecture

```mermaid
flowchart LR
    Q[User query] --> RW[Query Rewrite Agent]
    RW --> R[Retrieval Agent<br/>Azure AI Search]
    R --> G[Generation Agent<br/>Azure OpenAI]
    G --> V{Verification Agent}
    V -- grounded --> A[Answer + confidence]
    V -- not grounded, retries left --> RW
```

## Tech stack

Python · LangGraph · LangChain · Azure OpenAI · Azure AI Search · Azure Document Intelligence ·
FastAPI · PostgreSQL · Docker · LangSmith

## Running locally

```bash
cp .env.example .env      # add your Azure keys
make install
make test
make run                  # http://localhost:8000/docs
```

Or with Docker:

```bash
docker compose up --build
```

## Project layout

```
src/rag_pipeline/
├── api/          # FastAPI app and routes
├── core/         # logging and shared utilities
└── config.py     # typed settings, grouped per Azure service
tests/
```
