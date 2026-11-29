# Quick start

## Prerequisites

- Python 3.11 or newer
- `uv` for the recommended install workflow (or pip + venv)
- Optional: Docker with Compose for containerized runs

## Install

From the repository root:

```bash
uv sync
cp .env.example .env
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

See [configuration.md](configuration.md) for environment variables.

## Run the API locally

```bash
uv run uvicorn app.main:app --reload
```

Or with an activated venv:

```bash
uvicorn app.main:app --reload
```

- API: <http://localhost:8000>
- OpenAPI UI: <http://localhost:8000/docs>

### Smoke the questions API (local placeholder)

```bash
curl -X POST http://localhost:8000/v1/questions \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

With `GENERATION_PROVIDER=local` (default), the answer is a placeholder.
With `GENERATION_PROVIDER=openai`, a seeded corpus, and `OPENAI_API_KEY`,
answers are retrieval-grounded. See [configuration.md](configuration.md) and
[questions-api-sequence.md](questions-api-sequence.md).

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Job store (+ optional pgvector) readiness |
| `POST` | `/v1/questions` | Submit a question; await terminal result |
| `GET` | `/v1/questions/{question_id}` | Fetch stored job |
| `POST` | `/v1/search` | Retrieval-only search |

## Ingest sample documents

CLI ingest runs in a **separate process** from the API (memory-store vectors
are not shared across processes):

```bash
uv run python -m scripts.ingest --path data/raw
```

Lifespan seeding also ingests `CORPUS_RAW_DIR` (`data/raw` by default) when the
API starts, using the same bounded concurrent pipeline. Details:
[decisions/bounded-ingestion.md](decisions/bounded-ingestion.md).

## Docker

```bash
docker compose up --build
```

API at <http://localhost:8000>. SQLite jobs persist in a named volume. Stop with
`Ctrl+C` or `docker compose down` (keeps the volume). Remove volumes with
`docker compose down --volumes`.

Optional Postgres/pgvector:

```bash
docker compose --profile vector-db up --build
```

Set `VECTOR_STORE=pgvector` so the app uses that backend. See
[operations.md](operations.md).

### Tests in Docker

```bash
docker build --target dev -t rag-chatbot:dev .
docker run --rm rag-chatbot:dev
```

## Tests and lint

```bash
pytest
ruff check app tests
```

Default pytest excludes `openai_smoke`, `embeddings_smoke`, and `vector_db`.
Opt in when needed:

```bash
RUN_OPENAI_SMOKE=1 pytest -m openai_smoke
RUN_VECTOR_DB=1 pytest -m vector_db
```

The OpenAI smoke test may incur API charges. Vector DB tests need a reachable
pgvector instance.

## Stack (short)

Python 3.11+, FastAPI, Pydantic, tiktoken, Uvicorn, SQLite (jobs), optional
Postgres/pgvector, pytest, Ruff, Docker Compose.
