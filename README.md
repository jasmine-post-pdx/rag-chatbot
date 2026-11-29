# rag-chatbot — RAG Engineering Lab

> Status: Phase One is complete through Step 9 (bounded concurrent ingestion and
> retrieval-grounded answers). A durable pending/completed question worker that
> survives disconnects or restarts is **not** implemented.

## Why this exists

A hands-on lab for building and evaluating retrieval-augmented generation:
ingestion, chunking, embeddings, retrieval, budgeting, grounded generation, and
service-layer design—with an emphasis on testable boundaries and honest
limitations.

## Quick start

```bash
uv sync
cp .env.example .env
uv run uvicorn app.main:app --reload
```

API: <http://localhost:8000> · Docs UI: <http://localhost:8000/docs>

Ingest sample markdown (separate process from the API):

```bash
uv run python -m scripts.ingest --path data/raw
```

With `GENERATION_PROVIDER=openai` and a seeded store, questions are
retrieval-grounded. Default `local` returns a placeholder.

More detail: [docs/quickstart.md](docs/quickstart.md) ·
[docs/configuration.md](docs/configuration.md)

## Docs

| Guide | Contents |
| --- | --- |
| [docs/README.md](docs/README.md) | Full catalog of project docs |
| [docs/architecture.md](docs/architecture.md) | Request flow and package layout |
| [docs/quickstart.md](docs/quickstart.md) | Local/Docker run, ingest, tests |
| [docs/configuration.md](docs/configuration.md) | Environment settings |
| [docs/operations.md](docs/operations.md) | Retention, logging, Postgres |
| [docs/limitations.md](docs/limitations.md) | Known limits and troubleshooting |
| [docs/questions-api-sequence.md](docs/questions-api-sequence.md) | Question API sequence |
| [docs/other-apis-sequence.md](docs/other-apis-sequence.md) | Health, ready, search sequences |
| [docs/decisions/](docs/decisions/) | Architecture decision records |

## License

This project is licensed under the MIT license.
