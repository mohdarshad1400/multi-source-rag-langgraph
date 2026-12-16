# eval/

Offline evaluation of the full pipeline (rewrite, routing, retrieval, generation, verification).

## Writing cases

One JSON object per line in a `.jsonl` file. See `questions.example.jsonl`.

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique id, e.g. `hr-001` |
| `question` | yes | The question as a user would type it, typos included |
| `answerable` | no (default `true`) | `false` for questions the documents cannot answer |
| `expected_collection` | no | Collection the router should pick |
| `expected_sources` | no | File names that contain the answer |
| `must_include` | no | Terms a correct answer must contain, e.g. `"24"` |

Include some unanswerable questions. A system that never refuses looks good on grounded
rate but makes things up when the documents are silent.

## Running

Needs the Azure settings in `.env` and an ingested index.

```bash
python -m rag_pipeline.evaluation --cases eval/questions.jsonl
```

Each run writes `eval/results/<timestamp>/` with `results.jsonl` (one row per case),
`summary.json` and `report.md`. Results are git-ignored; copy the report into the main
README when a run is worth sharing.
