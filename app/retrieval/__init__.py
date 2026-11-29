"""Indexing, search, ranking, and context assembly."""

from app.retrieval.chunking import (
    ChunkingConfig,
    ChunkingStrategy,
    SourceDocument,
    chunk_document,
    normalize_text,
)
from app.retrieval.chunking_experiment import (
    ChunkingExperimentReport,
    run_chunking_experiment,
)
from app.retrieval.document_store import DocumentChunk, DocumentStore, SearchHit
from app.retrieval.ingestion import (
    BoundedIngestionPipeline,
    ConcurrentIngestResult,
    IngestResult,
    IngestSourceFailure,
    IngestionPipeline,
)
from app.retrieval.memory import InMemoryDocumentStore, sample_corpus
from app.retrieval.memory_vector import InMemoryVectorDocumentStore
from app.retrieval.vector_store import EmbeddedChunk

__all__ = [
    "BoundedIngestionPipeline",
    "ChunkingConfig",
    "ChunkingExperimentReport",
    "ChunkingStrategy",
    "ConcurrentIngestResult",
    "DocumentChunk",
    "DocumentStore",
    "EmbeddedChunk",
    "InMemoryDocumentStore",
    "InMemoryVectorDocumentStore",
    "IngestResult",
    "IngestSourceFailure",
    "IngestionPipeline",
    "SearchHit",
    "SourceDocument",
    "chunk_document",
    "normalize_text",
    "run_chunking_experiment",
    "sample_corpus",
]
