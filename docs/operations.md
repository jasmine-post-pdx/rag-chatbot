# Operations

## Data and privacy

Question jobs live in SQLite (`data/questions.db` locally, or the Compose
`questions_data` volume). The default local provider does not call external
LLMs. With `GENERATION_PROVIDER=openai`, prompts go to the configured provider.

When `VECTOR_STORE=pgvector`, document vectors live in Postgres (Compose
profile `vector-db`). Job storage remains SQLite either way.

## Job retention, archives, and backups

Terminal jobs stay in the live database for 30 days by default. Idempotency
keys remain valid for at least that long (up to one extra day because archival
runs daily). After archival deletes a job, that key can be reused. Jobs older
than the live window move into monthly SQLite archives for another 365 days,
then expire. Archived jobs are for recovery and are not returned by the normal
status endpoint.

```bash
uv run python -m scripts.question_job_maintenance backup-live
uv run python -m scripts.question_job_maintenance archive --dry-run
uv run python -m scripts.question_job_maintenance archive
uv run python -m scripts.question_job_maintenance backup-archives
uv run python -m scripts.question_job_maintenance restore-check
```

`archive` snapshots the live DB, then copies and verifies old terminal rows
before deleting them. It is safe to rerun after interruption. `--vacuum-live`
can return freed pages to the OS but may block; without it, SQLite reuses
pages.

Suggested local cron:

```cron
0 * * * * cd /path/to/rag-chatbot && uv run python -m scripts.question_job_maintenance backup-live
15 2 * * * cd /path/to/rag-chatbot && uv run python -m scripts.question_job_maintenance archive
30 2 * * * cd /path/to/rag-chatbot && uv run python -m scripts.question_job_maintenance backup-archives
```

In Compose, run maintenance against the same volume as the server:

```bash
docker compose run --rm --no-deps app python -m scripts.question_job_maintenance backup-live
docker compose run --rm --no-deps app python -m scripts.question_job_maintenance archive
docker compose run --rm --no-deps app python -m scripts.question_job_maintenance backup-archives
```

For host-loss recovery, point `QUESTIONS_BACKUP_DIR` at encrypted off-host
storage and mount it into the container. `restore-check` verifies the newest
live snapshot; also practice a full restore drill with the app stopped.

## Request logging

Every request logs request ID, method, route, status, and elapsed time. Clients
may send `x-request-id`; invalid or oversized values are replaced. Validation
(`422`) and server (`500`) logs include `error_category`. Processing failures
that persist a failed job also return `x-question-id` for status polling.

Error records include request ID, category, exception type, and a bounded
summary. Credential-like patterns are redacted; tracebacks are not written to
stdout. Adapters should still avoid putting prompts or secrets in exception
messages.

## Local Postgres with pgvector

```bash
docker compose --profile vector-db up -d postgres
```

Set `VECTOR_STORE=pgvector` (and matching `POSTGRES_*` / Compose networking) so
ingestion and search use that backend. Question jobs remain in SQLite.
