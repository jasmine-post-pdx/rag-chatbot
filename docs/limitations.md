# Limitations and troubleshooting

## Answers and retrieval

- Default `GENERATION_PROVIDER=local` returns a placeholder (no provider call,
  empty citations).
- With `GENERATION_PROVIDER=openai` and a seeded vector store, answers are
  retrieval-grounded; citations come from chunks actually selected for the
  prompt after ID validation. Invented or budget-discarded IDs fail closed.
  ID membership is not proof of semantic groundedness.
- Oversized fixed input fails closed before a provider call
  (`ContextBudgetExceededError`).

## Search and ingest

- `POST /v1/search` is retrieval-only (no generation).
- Ingest with `python -m scripts.ingest` or lifespan seeding of `CORPUS_RAW_DIR`.
  Both use `BoundedIngestionPipeline` (`INGESTION_CONCURRENCY` default `5`,
  max `10`). The CLI is a **separate process**; with `VECTOR_STORE=memory`,
  CLI vectors are not visible to a separately started API.
- Chunking experiments:
  `python -m scripts.chunking_experiment --path data/raw --output docs/evals/chunking-experiment-results.json`
  (never clears the live `documents` collection).

## Request lifecycle

- `POST /v1/questions` awaits generation in-process, then persists a terminal
  job. There is **no** durable pending/running worker; disconnect or restart
  mid-generate leaves no in-flight job to resume. That remains a future option
  when latency or reliability requires it.
- Async generation alone does not impose app concurrency limits (Uvicorn
  workers, OS resources, and provider quotas still govern load). Ingestion
  concurrency is capped separately via `INGESTION_CONCURRENCY`.
- Per-attempt `GENERATION_TIMEOUT_SECONDS` plus retries/backoff can make total
  latency longer than one timeout. Application retries can bill another
  generation after a transport ambiguity (`possible_duplicate_generation` on
  warning logs).

## Storage

- SQLite path defaults to `data/questions.db` (`QUESTIONS_DB_PATH`). The service
  creates `data/` if missing.
- Postgres/pgvector is optional (`VECTOR_STORE=pgvector` + Compose `vector-db`).
  It is used for document vectors when configured; it is not required for the
  default memory-backed path.

## Testing gaps

- Default CI uses the fake embedder and excludes live OpenAI / pgvector markers.
- Broader answer-quality evals beyond retrieval source-id checks are still ahead.
