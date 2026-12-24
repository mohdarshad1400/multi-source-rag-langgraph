# Multi-Source RAG Pipeline with LangGraph Agents

[![CI](https://github.com/mohdarshad1400/multi-source-rag-langgraph/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohdarshad1400/multi-source-rag-langgraph/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

A multi-agent RAG pipeline that answers questions over enterprise document collections
(HR policies, finance reports, product manuals). Four LangGraph agents rewrite and route the
question, retrieve from Azure AI Search, write a cited answer, and verify every claim
against the sources. An answer is returned only if it passes verification.

> **Note:** This is my personal re-implementation of a system I built at Oranix Technologies.
> The original code is proprietary, so this version is written from scratch and uses
> public or sample documents only.

## Contents

- [Architecture](#architecture)
- [Ingestion pipeline](#ingestion-pipeline)
- [Agents](#agents)
- [API](#api)
- [Observability](#observability)
- [Evaluation](#evaluation)
- [Design decisions](#design-decisions)
- [Things found while building](#things-found-while-building)
- [Running locally](#running-locally)
- [Configuration](#configuration)
- [Known limitations](#known-limitations)
- [Project layout](#project-layout)

## Architecture

```mermaid
flowchart LR
    Q[User query] --> RW[Query Rewrite Agent<br/>rewrite + route]
    RW --> R[Retrieval Agent<br/>Azure AI Search hybrid]
    R --> G[Generation Agent<br/>Azure OpenAI, cited]
    G --> V{Verification Agent<br/>claim check}
    V -- grounded --> A[Answer + sources + confidence]
    V -- not grounded, retries left --> RW
    V -- no retries left, or verifier failed --> F[Safe fallback answer]
```

The graph is a LangGraph `StateGraph`. Each node returns only the state keys it changes. The
retry path is a conditional edge after verification; a small `prepare_retry` node counts
retries, because routing functions must not change state.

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
  field is used for query routing.
- **Safe re-ingestion.** Chunk ids come from the file path, and a file's old chunks are deleted
  before upload, so re-running ingestion never leaves stale chunks.

## Agents

**Query Rewrite agent.** Rewrites the question into a search query (expands abbreviations, adds
the terms documents would use) and routes it to one or more collections, using the collection
descriptions from config. It uses structured output, so there is no free-text parsing.
Collection names the model makes up are dropped. If the model call fails, the original question
is searched across all collections, so a rewrite failure never fails the request. On a retry, the
agent sees why the last attempt failed and writes a different query.

**Retrieval agent.** Runs one hybrid query on Azure AI Search: keyword (BM25) and vector search
merged with Reciprocal Rank Fusion, then re-scored by the semantic ranker. It searches only child
chunks in the routed collections, keeps each parent once (at the rank of its best child), and
returns parent chunks with title, section and page for citations.

| Question | Rewritten query | Routed to |
|---|---|---|
| "how many leaves do i get??" | "annual paid leave entitlement per year" | `hr_policies` |
| "Q3 rev vs Q2" | "third quarter revenue compared to second quarter revenue" | `finance_reports` |

*Intended behaviour, not measured output.*

**Generation agent.** Answers only from the numbered sources and cites them as `[1]`, `[2]`. If
the sources do not contain the answer, it says so (`answerable: false`) instead of guessing.
Citation numbers that point to no source are dropped.

**Verification agent.** Splits the answer into claims and checks each one against the sources.
The LLM only marks each claim as supported or not; the confidence score is computed in code:

```
confidence = supported claims / total claims
```

| Claim | Supported by a source? |
|---|---|
| "Employees get 24 days of paid leave" | ✅ [1] |
| "Up to 10 days can be carried forward" | ✅ [2] |
| "Unused leave is paid out in March" | ❌ |

Confidence here is 2 / 3 = 0.67. With the default threshold of 0.7 the answer is not grounded,
so the graph retries with feedback about the failed claim. *(Illustrative example.)*

## API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many paid leave days do I get?"}'
```

```json
{
  "answer": "You get 24 days of paid leave per year [1].",
  "grounded": true,
  "confidence": 1.0,
  "sources": [{"title": "Employee Handbook", "section": "Leave Policy", "page_number": 3, "source_path": "data/hr/handbook.pdf"}],
  "rewritten_query": "annual paid leave entitlement",
  "collections": ["hr_policies"],
  "retries": 0,
  "request_id": "5f2c...",
  "latency_ms": 2140
}
```

*Response format example, not measured output.*

- `200` with `grounded: false` and a clear message when no reliable answer is found.
- `503` if an Azure service fails; internal error details are not sent to the client.
- `422` for an empty or too long question (3 to 2000 characters).
- Interactive docs at `http://localhost:8000/docs`.

## Observability

**LangSmith tracing.** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT`.
Every graph node and LLM call appears as a step in the trace; Azure AI Search and embedding
calls are added with `@traceable`. Each trace carries the API `request_id` in its metadata, so a
request seen in the logs can be found in LangSmith.

**Structured logs.** One JSON object per line, each with the `request_id` of the HTTP request.

**Query logs in Postgres.** Every query is saved to `query_logs` (question, rewritten query,
collections, answer, grounded, confidence, retries, sources, latency, error). A partial index on
`grounded = false` keeps the review query fast:

```sql
SELECT created_at, question, confidence
FROM query_logs
WHERE grounded = false
ORDER BY created_at DESC
LIMIT 50;
```

## Evaluation

```bash
python -m rag_pipeline.evaluation --cases eval/questions.jsonl
```

Runs the full graph over a question set and writes per-case results plus a markdown report.
Case format: [`eval/README.md`](eval/README.md).

| Metric | What it checks |
|---|---|
| Routing accuracy | The expected collection was among those searched |
| Source hit rate | At least one expected document was cited |
| Grounded rate | Answerable questions whose answer passed verification |
| Key facts present | Grounded answers that contain every `must_include` term |
| Correct refusal rate | Unanswerable questions that got the fallback instead of an answer |
| Latency p50 / p95 | End-to-end time per question |

Unanswerable questions are in the set on purpose: a system that always answers can score well
on grounded rate while making things up when the documents are silent.

**Results:** not run yet for this version, because it needs Azure resources. The report from the
first real run will be added here.

## Design decisions

| Decision | Why |
|---|---|
| Route each query to collections before searching | Similar text from the wrong source (a finance report) can push out the right chunks (an HR policy). |
| Hybrid search (BM25 + vector) with semantic reranking | Vectors catch paraphrases; keywords catch exact terms such as policy names and form codes. |
| Parent-child chunks | Small chunks match precisely; their parents give the LLM enough context to answer. |
| Confidence computed in code from claim checks | A number the model makes up cannot be explained or debugged; a ratio of checked claims can. |
| Fail closed when the verifier fails | Returning an unchecked answer as verified is worse than saying "not found". |
| Rewrite failure falls back to the original question | Rewriting only improves search, so it should never fail the request. |
| Query logging is best effort | Logs are useful but not needed to answer; a database outage must not take answers down. |
| Plain `def` endpoint | The graph makes blocking calls; FastAPI runs a `def` endpoint in its thread pool, so the event loop stays free. |
| Agents depend on small `Protocol`s, not Azure clients | Every agent is tested with mocks; CI runs the full suite with no Azure access. |

## Things found while building

- **Large tables were cut in half (bug caught by a test).** A table bigger than the child chunk
  size was split on words, which lost `</table>` and the header row. Fixed by splitting tables on
  rows and repeating the header row in every piece. The test that caught it stays in the suite.
- **Retries and the recursion limit.** Each retry runs rewrite, retrieval, generation and
  verification again, so a high retry count could push one request past LangGraph's default
  recursion limit of 25 steps. `max_retries` is capped at 3, and a test runs that worst case.
- **Background tasks and errors.** FastAPI background tasks do not run when an endpoint raises,
  so a failed query logged that way would never reach the database. On the error path the log
  is written directly before returning `503`, and a test checks it.
- **LangSmith reads its settings once.** The `langsmith` package caches its environment
  variables the first time it reads them, so tracing has to be configured before the app
  starts, not switched at runtime.

## Running locally

Needs Python 3.11+. The API runs without Azure (`/health` works); `/query`, ingestion and
evaluation need Azure resources in `.env`.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env      # then fill in your Azure keys
pytest -q
uvicorn rag_pipeline.api.main:app --reload
```

**Linux / macOS**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env             # then fill in your Azure keys
make test
make run
```

**Docker (API + Postgres)**

```bash
docker compose up --build
```

**Ingest documents**

```bash
python -m rag_pipeline.ingestion --input data/hr_policies --collection hr_policies --create-index
```

**Tests.** The full suite runs without Azure. The Postgres integration tests run when
`TEST_DATABASE_URL` is set; CI starts a Postgres service and runs them on every pull request.

## Configuration

All settings come from environment variables or `.env` (see [`.env.example`](.env.example)).
Nested settings use `__`, for example `AZURE_SEARCH__INDEX_NAME`.

| Variable | Default | Purpose |
|---|---|---|
| `AZURE_OPENAI__ENDPOINT`, `AZURE_OPENAI__API_KEY` | | Azure OpenAI resource |
| `AZURE_OPENAI__CHAT_DEPLOYMENT` | `gpt-4o` | Chat model for all agents |
| `AZURE_OPENAI__EMBEDDING_DEPLOYMENT` | `text-embedding-3-large` | Embedding model |
| `AZURE_SEARCH__ENDPOINT`, `AZURE_SEARCH__API_KEY` | | Azure AI Search resource |
| `AZURE_SEARCH__INDEX_NAME` | `enterprise-docs` | Index name |
| `DOC_INTELLIGENCE__ENDPOINT`, `DOC_INTELLIGENCE__API_KEY` | | Document Intelligence resource |
| `PIPELINE__MAX_RETRIES` | `2` | Retries when an answer is not grounded (max 3) |
| `PIPELINE__MIN_CONFIDENCE` | `0.7` | Share of supported claims needed to pass |
| `COLLECTIONS` | HR, finance, product | JSON map of collection name to description, used for routing |
| `DATABASE_URL` | local Postgres | Query log database |
| `QUERY_LOGGING_ENABLED` | `true` | Turn query logging off |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | off | LangSmith tracing |

## Known limitations

- Not yet evaluated end to end on Azure for this version (see [Evaluation](#evaluation)).
- No authentication on the API; it is meant to sit behind an API gateway.
- Answers are returned in one response; there is no streaming.
- Each question is answered on its own; there is no chat history.

## Project layout

```
src/rag_pipeline/
├── agents/       # LangGraph graph, state and the four agents
├── api/          # FastAPI app, /health and /query routes
├── core/         # logging, LangSmith tracing, LLM factory
├── evaluation/   # eval dataset, metrics, runner and CLI
├── ingestion/    # parser, chunker, embedder, indexer, pipeline, CLI
├── retrieval/    # Azure AI Search hybrid retriever
├── storage/      # Postgres query logs
└── config.py     # typed settings, grouped per Azure service
tests/            # unit tests with mocks, plus Postgres integration tests
data/             # local source documents (git-ignored)
eval/             # eval cases (example set included)
```

## Tech stack

Python · LangGraph · LangChain · Azure OpenAI · Azure AI Search · Azure Document Intelligence ·
FastAPI · PostgreSQL · Docker · LangSmith · GitHub Actions
