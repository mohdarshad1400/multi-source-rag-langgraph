# Multi-Source RAG Pipeline with LangGraph Agents

A multi-agent RAG pipeline that answers questions over enterprise document collections.
Four LangGraph agents (Query Rewrite, Retrieval, Generation, Verification) work together
to return grounded answers with a confidence score.

> **Note:** This is my personal re-implementation of a system I built at Oranix Technologies.
> The original code is proprietary, so this version is written from scratch and uses
> public/sample documents only.

**Status:** 🚧 In progress — pipeline, API, observability and evaluation harness are done; final docs coming next.

## Architecture

```mermaid
flowchart LR
    Q[User query] --> RW[Query Rewrite Agent]
    RW --> R[Retrieval Agent<br/>Azure AI Search]
    R --> G[Generation Agent<br/>Azure OpenAI]
    G --> V{Verification Agent}
    V -- grounded --> A[Answer + sources + confidence]
    V -- not grounded, retries left --> RW
    V -- no retries left --> F[Safe fallback answer]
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

## Agents

**Query Rewrite agent.** Rewrites the user question into a search query (expands
abbreviations, adds the terms documents would use) and routes it to one or more
collections, using the collection descriptions from config. The model returns structured
output, so there is no free-text parsing. Collection names the model makes up are dropped.
If the model call fails, the original question is searched across all collections, so a
rewrite failure never fails the request. On a retry, the agent sees why the last attempt
failed and writes a different query.

**Retrieval agent.** Runs one hybrid query on Azure AI Search: keyword (BM25) and vector
search merged with Reciprocal Rank Fusion, then re-scored by the semantic ranker. It searches
only child chunks in the routed collections, keeps each parent once (at the rank of its best
child), and returns the parent chunks with title, section and page for citations.

| Question | Rewritten query | Routed to |
|---|---|---|
| "how many leaves do i get??" | "annual paid leave entitlement per year" | `hr_policies` |
| "Q3 rev vs Q2" | "third quarter revenue compared to second quarter revenue" | `finance_reports` |

*Example of the intended behaviour, not measured output.*

**Generation agent.** Answers only from the numbered sources and cites them as `[1]`, `[2]`.
If the sources do not contain the answer, it says so instead of guessing (`answerable: false`).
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

Here confidence is 2 / 3 = 0.67. With the default threshold of 0.7, this answer is not
grounded, so the graph retries. *(Illustrative example.)*

**Retry loop.** When an answer is not grounded, the verifier writes feedback (which claims
failed, what was missing). The graph sends that feedback back to the Query Rewrite agent,
which writes a different query, and the loop runs again. It stops when the answer is
grounded or after `PIPELINE__MAX_RETRIES` retries (default 2, max 3).

**Never return an unverified answer.** If retries run out, or the verifier itself fails,
the user gets a clear "could not find a reliable answer" message instead of a possibly
wrong one.

## API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many paid leave days do I get?"}'
```

Response shape:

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

*Example of the response format, not measured output.*

- Returns `200` with `grounded: false` and a clear message when no reliable answer is found.
- Returns `503` if an Azure service fails; internal error details are not sent to the client.
- The endpoint is a plain `def`, so FastAPI runs the blocking graph call in its thread pool.

## Observability

**LangSmith tracing.** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and
`LANGSMITH_PROJECT`. Every graph node and LLM call appears as a step in the trace; Azure AI
Search and embedding calls are added with `@traceable`. Each trace carries the API
`request_id` in its metadata, so a request from the logs can be found in LangSmith.

**Query logs in Postgres.** Every query is saved to `query_logs` (question, rewritten query,
collections, answer, grounded, confidence, retries, sources, latency, error). The write
happens after the response is sent, and a database failure never fails an answer. A partial
index on `grounded = false` keeps the "show me recent failed answers" review query fast:

```sql
SELECT created_at, question, confidence
FROM query_logs
WHERE grounded = false
ORDER BY created_at DESC
LIMIT 50;
```

## Evaluation

`python -m rag_pipeline.evaluation --cases eval/questions.jsonl` runs the full graph over a
question set and writes per-case results plus a markdown report. Case format and how to
write cases: [`eval/README.md`](eval/README.md).

| Metric | What it checks |
|---|---|
| Routing accuracy | The expected collection was among those searched |
| Source hit rate | At least one expected document was cited |
| Grounded rate | Answerable questions whose answer passed verification |
| Key facts present | Grounded answers that contain every `must_include` term |
| Correct refusal rate | Unanswerable questions that got the fallback instead of an answer |
| Latency p50 / p95 | End-to-end time per question |

Unanswerable questions are part of the set on purpose: a system that always answers can
score well on grounded rate while making things up when the documents are silent.

**Results:** not run yet for this version, because it needs Azure resources. The report
from the first real run will be added here.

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
├── api/          # FastAPI app, /health and /query routes
├── core/         # logging, LangSmith tracing, LLM factory
├── evaluation/   # eval dataset, metrics, runner and CLI
├── agents/       # LangGraph graph, state and the four agents
├── ingestion/    # parser, chunker, embedder, indexer, pipeline, CLI
├── retrieval/    # Azure AI Search hybrid retriever
├── storage/      # Postgres query logs
└── config.py     # typed settings, grouped per Azure service
tests/
data/             # local source documents (git-ignored)
eval/             # eval cases (example set included)
```
