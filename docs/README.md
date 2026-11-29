# Documentation index

Living guides for the rag-chatbot lab. Start with the root
[README](../README.md) for a one-page hub, then use this catalog.

## Run and operate

| Doc | Purpose |
| --- | --- |
| [quickstart.md](quickstart.md) | Install, run locally/Docker, ingest, tests, lint |
| [configuration.md](configuration.md) | Environment variables and provider setup |
| [operations.md](operations.md) | Job retention, archives, backups, request logging, Postgres |
| [limitations.md](limitations.md) | Known limits, troubleshooting, future durable workers |

## Architecture and APIs

| Doc | Purpose |
| --- | --- |
| [architecture.md](architecture.md) | Current request flow and package responsibilities |
| [questions-api-sequence.md](questions-api-sequence.md) | `POST`/`GET` questions lifecycle |
| [other-apis-sequence.md](other-apis-sequence.md) | Health, readiness, search |

## Decisions

| Doc | Purpose |
| --- | --- |
| [decisions/progress.md](decisions/progress.md) | Running learning log (newest first) |
| [decisions/bounded-ingestion.md](decisions/bounded-ingestion.md) | Step 9 concurrency, timeouts, CLI isolation |
| [decisions/grounded-answers.md](decisions/grounded-answers.md) | Step 8 retrieval-grounded answers |
| [decisions/embeddings-retrieval.md](decisions/embeddings-retrieval.md) | Step 6 embeddings and vector stores |
| [decisions/chunking.md](decisions/chunking.md) | Step 7 chunking experiment decision |
| [decisions/tools.md](decisions/tools.md) | Step 5 allow-listed document tools |
| [decisions/typed-outputs.md](decisions/typed-outputs.md) | Step 4 schema-constrained model outputs |

## Evals

| Doc | Purpose |
| --- | --- |
| [evals/retrieval-inspection.md](evals/retrieval-inspection.md) | Manual retrieval query inspection notes |
