# Changelog

## v1.0.1

- Tests: test helpers renamed to `Mock*` names and `tests/agents/mocks.py`. No behaviour change.

## v1.0.0

First complete version.

- Project setup: typed settings, JSON logging with request ids, FastAPI `/health`, Docker, CI (#1)
- Ingestion: Document Intelligence parsing, parent-child chunking with table-aware splitting,
  Azure OpenAI embeddings, Azure AI Search index with HNSW vectors and a semantic config (#2)
- Query Rewrite agent with collection routing, and Retrieval agent with hybrid search and
  semantic reranking (#3)
- Generation agent with citations, Verification agent with claim-based confidence, retry loop
  and safe fallback answer (#4)
- `POST /query` API, LangSmith tracing, Postgres query logs, Postgres integration tests in CI (#5)
- CI: GitHub Actions upgraded to Node 24 versions (#6)
- Evaluation harness: case format, metrics, runner, markdown report and CLI (#7)
