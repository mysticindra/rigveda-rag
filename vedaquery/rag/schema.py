"""Structured Phase 3 schemas separating primary corpus evidence, translations, and AI output."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from vedaquery.core.schema import (
    AnukramaniMetadata,
    CommentaryEntry,
    ProvenanceRecord,
    ResearchView,
    TranslationEntry,
)
from vedaquery.evaluation.metrics_schema import (
    CitationCorrectnessMetrics,
    CitationExistenceMetrics,
)


class SourcePassageCitation(BaseModel):
    """Verified source passage with immutable primary Sanskrit and attributed translations."""

    canonical_id: str
    mandala: int
    sukta: int
    mantra: int
    original_devanagari: str | None = None
    original_iast: str | None = None
    padapatha: str | None = None
    anukramani: AnukramaniMetadata | None = None
    translations: list[TranslationEntry] = Field(default_factory=list)
    commentaries: list[CommentaryEntry] = Field(default_factory=list)
    primary_provenance: ProvenanceRecord | None = None
    source_licenses: list[str] = Field(default_factory=list)
    rerank_score: float | None = None
    retrieval_score: float | None = None
    cited_by_llm: bool = False
    verified_against_db: bool = True
    grounded_in_retrieved: bool = True


class CitationVerificationReport(BaseModel):
    """Audit report separating verified citations from rejected hallucinations/mismatches."""

    extracted_raw_citations: list[str] = Field(default_factory=list)
    verified_citations: list[str] = Field(default_factory=list)
    unretrieved_valid_citations: list[str] = Field(default_factory=list)
    nonexistent_citations: list[str] = Field(default_factory=list)
    rejected_citations: list[str] = Field(default_factory=list)
    unverified_quote_warnings: list[str] = Field(default_factory=list)
    metadata_mismatch_warnings: list[str] = Field(default_factory=list)
    existence_metrics: CitationExistenceMetrics
    correctness_metrics: CitationCorrectnessMetrics
    sanitized_ai_explanation: str = ""


class MetadataPaginationInfo(BaseModel):
    """Explicit result counts and pagination metadata for high-cardinality metadata queries."""

    total_matched_count: int = 0
    returned_count: int = 0
    offset: int = 0
    page_size: int | None = None
    has_more: bool = False
    remaining_count: int = 0
    all_matched_canonical_ids: list[str] = Field(default_factory=list)


class StageLatencyBreakdown(BaseModel):
    routing_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    abstention_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class RAGResearchAnswer(BaseModel):
    """Complete grounded RAG + Research Mode response keeping source layers strictly distinct."""

    query: str
    abstained: bool = False
    abstention_reason: str | None = None
    abstention_signals: dict[str, Any] = Field(default_factory=dict)
    routing_strategy: str = "semantic_hybrid"
    routed_canonical_ids: list[str] = Field(default_factory=list)
    metadata_pagination: MetadataPaginationInfo | None = None
    ai_explanation: str = ""
    raw_ai_explanation: str = ""
    cited_sources: list[SourcePassageCitation] = Field(default_factory=list)
    research_views: list[ResearchView] = Field(default_factory=list)
    citation_verification: CitationVerificationReport
    citation_compliance_enforced: bool = False
    provider_name: str = ""
    model_name: str = ""
    latency_breakdown: StageLatencyBreakdown = Field(default_factory=StageLatencyBreakdown)
    memory_telemetry: dict[str, Any] = Field(default_factory=dict)
    local_only_licenses_present: bool = False

