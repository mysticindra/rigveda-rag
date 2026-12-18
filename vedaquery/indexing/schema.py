"""Schemas for multi-strategy Vedic text chunking and provenance-preserving indices."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ChunkStrategy = Literal["mantra_atomic", "pada_granular", "sukta_context"]
RedistributionPolicy = Literal["local_only_nc_sa", "attributable_open"]


class ChunkProvenanceLayer(BaseModel):
    """Per-layer attribution, edition, and licensing metadata retained on every chunk."""

    model_config = ConfigDict(frozen=True)

    layer_name: str
    source_id: str
    source_name: str
    edition: str
    license_name: str
    attribution_text: str
    is_noncommercial_sharealike: bool


class CorpusChunk(BaseModel):
    """Atomic, pada-level, or sukta-context retrieval unit linked to canonical mantra IDs."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    strategy: ChunkStrategy
    corpus_id: str = "rigveda"
    recension: str = "Śākala"
    mandala: int
    sukta: int
    mantra: int | None = None
    start_mantra: int
    end_mantra: int
    primary_canonical_id: str
    canonical_ids: list[str]
    source_reference: str
    pada_index: int | None = None
    pada_label: str | None = None
    rishi: list[str] = Field(default_factory=list)
    devata: list[str] = Field(default_factory=list)
    chandas: str | None = None
    search_text: str
    lexical_text: str
    display_snippet: str
    source_ids: list[str] = Field(default_factory=list)
    license_names: list[str] = Field(default_factory=list)
    contains_nc_sa: bool = False
    redistribution_policy: RedistributionPolicy = "attributable_open"
    layer_sources: dict[str, str] = Field(default_factory=dict)
    layer_provenance: list[ChunkProvenanceLayer] = Field(default_factory=list)


class IndexManifest(BaseModel):
    """Persisted metadata and integrity verification record for a built index bundle."""

    model_config = ConfigDict(frozen=True)

    strategy: ChunkStrategy
    embedding_model: str
    embedding_dimensions: int
    normalized_vectors: bool
    chunk_count: int
    vector_count: int
    bm25_doc_count: int
    device_used: str
    batch_size: int
    build_seconds_chunking: float
    build_seconds_embedding: float
    build_seconds_faiss: float
    build_seconds_bm25: float
    peak_ram_mb: float
    peak_vram_mb: float | None = None
    faiss_index_sha256: str
    chunks_db_sha256: str
    bm25_index_sha256: str
    contains_nc_sa_content: bool
    redistribution_notice: str
    license_distribution: dict[str, int] = Field(default_factory=dict)
    sources_used: dict[str, dict[str, str]] = Field(default_factory=dict)
    created_at_utc: str

