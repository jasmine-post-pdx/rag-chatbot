# Configuration

Settings load from environment variables and an optional `.env` file
(`cp .env.example .env`). Do not commit real credentials.

## Core

| Variable | Role |
| --- | --- |
| `LOG_LEVEL` | Logging level (default `INFO`) |
| `QUESTIONS_DB_PATH` | SQLite job database path |
| `QUESTIONS_ARCHIVE_DIR` / `QUESTIONS_BACKUP_DIR` | Archive and backup roots |
| `QUESTIONS_LIVE_RETENTION_DAYS` / `QUESTIONS_ARCHIVE_RETENTION_DAYS` | Retention windows |

## Generation

| Variable | Role |
| --- | --- |
| `GENERATION_PROVIDER` | `local` (placeholder) or `openai` |
| `GENERATION_MODEL` | Model id for OpenAI |
| `OPENAI_API_KEY` | Secret; required for live OpenAI calls; empty values fail validation |
| `GENERATION_TIMEOUT_SECONDS` | Per-attempt client timeout (default `30`) |
| `GENERATION_MAX_RETRIES` | Extra app retries for rate limits / selected 5xx (default `2`) |
| `GENERATION_MAX_OUTPUT_TOKENS` | Completion cap / budget reserve (default `1024`) |
| `GENERATION_CONTEXT_WINDOW_TOKENS` | Context window for budgeting (default `128000`) |
| `GENERATION_BUDGET_SAFETY_MARGIN_TOKENS` | Extra reserve (default `256`) |
| `GENERATION_BUDGET_DEBUG` | Extra numeric budget log fields when `true` |
| `GENERATION_INSTRUCTIONS` | Optional instructions separate from the question |

`local` returns a placeholder and does not call a provider. `openai` uses the
async Responses client. When OpenAI is configured **and** a document store is
wired (lifespan default), questions use `GroundedQuestionProcessor`: retrieve →
budget → structured `AnswerV1` → validate citations. Without a store, OpenAI
still generates structured answers but without retrieval grounding.

The shared `AsyncOpenAI` client is created with `max_retries=0`; application
code owns retries. See [limitations.md](limitations.md) for retry/billing notes.

Structured schemas (`ClassificationV1` / `AnswerV1`) are internal version
`"1"`. Public HTTP returns `answer` plus `citations` from selected evidence
after ID validation. Details: [decisions/typed-outputs.md](decisions/typed-outputs.md),
[decisions/grounded-answers.md](decisions/grounded-answers.md).

## Embeddings and vector store

| Variable | Role |
| --- | --- |
| `EMBEDDING_PROVIDER` | `fake` (default) or `local` (needs `.[embeddings]`) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | Model id / fake vector width |
| `VECTOR_STORE` | `memory` (default) or `pgvector` |
| `VECTOR_COLLECTION` | Logical collection name |
| `SIMILARITY_METRIC` | `cosine` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `CHUNKING_STRATEGY` | Chunking defaults |
| `SEARCH_DEFAULT_TOP_K` / `SEARCH_MAX_TOP_K` | Search limits |
| `CORPUS_RAW_DIR` | Markdown corpus for seed/CLI (default `data/raw`) |
| `POSTGRES_*` | DSN fields when using pgvector |

## Bounded ingestion (Step 9)

| Variable | Role |
| --- | --- |
| `INGESTION_CONCURRENCY` | Max concurrent embed calls (default `5`, range 1–10) |
| `INGESTION_TIMEOUT_SECONDS` | Overall job deadline (default `120`) |
| `INGESTION_SOURCE_TIMEOUT_SECONDS` | Per-source deadline (default `30`) |

CLI and lifespan seed share `BoundedIngestionPipeline`. See
[decisions/bounded-ingestion.md](decisions/bounded-ingestion.md).

## Document tools (Step 5)

| Variable | Role |
| --- | --- |
| `TOOL_SEARCH_MAX_LIMIT` | Hard max for `search_documents.limit` |
| `TOOL_CALL_TIMEOUT_SECONDS` | Per-tool deadline |
| `TOOL_MAX_RESULT_CHARS` | Observation size cap |
| `TOOL_MAX_TURNS` / `TOOL_MAX_CALLS` | Loop bounds |

The factory default OpenAI path uses grounded retrieval, not the tool loop.
The tool loop remains available via direct `LLMQuestionProcessor` construction.

## Docker Compose notes

Compose sets `QUESTIONS_DB_PATH` under `/app/data` and always sets
`POSTGRES_HOST=postgres` for the app service. It forwards generation settings
from the environment with application defaults when unset. A present `.env` is
loaded into the container (how `OPENAI_API_KEY` is supplied). Embedding and
ingestion vars reach the container when set in that `.env` file.
