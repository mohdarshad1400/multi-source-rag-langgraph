# Multi-Source RAG Pipeline with LangGraph Agents

A multi-agent RAG pipeline that answers questions over enterprise document collections.
Four LangGraph agents (Query Rewrite, Retrieval, Generation, Verification) work together
to return grounded answers with a confidence score.

> **Note:** This is my personal re-implementation of a system I built at Oranix Technologies.
> The original code is proprietary, so this version is written from scratch and uses
> public/sample documents only.

**Status:** 🚧 In progress — project setup and ingestion pipeline done; LangGraph agents coming next.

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

## Ingestion pipeline

```mermaid
flowchart LR
    F[PDF / DOCX / scans] --> DI[Azure Document Intelligence<br/>prebuilt-layout, markdown]
    DI --> C[Parent-child chunker]
    C -->|child chunks| E[Azure OpenAI embeddings]
    C -->|parent chunks| S
    E --> S[(Azure AI Search)]
```

- **Layout-aware parsing.** Document Intelligence returns markdown, so headings and tables survive.
- **Parent-child chunking.** Small child chunks (~300 tokens) are embedded for precise retrieval.
  Larger parent chunks (~1200 tokens) are stored without vectors and passed to the LLM for context.
- **Tables stay valid.** A table is never cut mid-row. A large table is split on rows, and the
  header row is repeated in every piece so the columns still make sense.
- **Metadata.** Each chunk keeps its heading path, page number and collection. The collection
  field is used later for query routing.
- **Safe re-ingestion.** Chunk ids come from the file path, and a file's old chunks are deleted
  before upload, so re-running ingestion never leaves stale chunks.

```bash
python -m rag_pipeline.ingestion --input data/hr_policies --collection hr_policies --create-index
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
├── ingestion/    # parser, chunker, embedder, indexer, pipeline, CLI
└── config.py     # typed settings, grouped per Azure service
tests/
data/             # local source documents (git-ignored)
```
