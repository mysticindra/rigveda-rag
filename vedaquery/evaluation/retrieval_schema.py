"""Schemas for the Rigveda Retrieval Evaluation Preparation stage (pre-Phase 3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vedaquery.indexing.schema import ChunkStrategy
from vedaquery.retrieval.hybrid import RetrievalMode

QueryLanguage = Literal["english", "devanagari", "iast", "sanskrit_oriented"]
RetrievalQueryCategory = Literal[
    "factual",
    "deity",
    "rishi",
    "chandas",
    "specific_mantra",
    "multi_mantra",
    "insufficient_evidence",
]
EvalSplit = Literal["dev", "test"]


class VerificationRecord(BaseModel):
    """Auditable verification and provenance metadata for an evaluation query."""

    model_config = ConfigDict(frozen=True)

    curated_label: Literal["manual_corpus_verified"] = "manual_corpus_verified"
    verified_against_corpus: bool = True
    verification_method: str = Field(min_length=10)
    evidence_summary: str = Field(min_length=10)
    negative_check_terms: list[str] = Field(default_factory=list)
    verified_source_ids: list[str] = Field(default_factory=list)
    source_license_names: list[str] = Field(default_factory=list)
    contains_nc_sa: bool = False
    attribution_summary: str = Field(min_length=5)


class RetrievalEvalItem(BaseModel):
    """Single verified retrieval evaluation query with expected canonical mantra IDs."""

    model_config = ConfigDict(frozen=True)

    query_id: str = Field(min_length=3)
    split: EvalSplit
    language: QueryLanguage
    category: RetrievalQueryCategory
    query: str = Field(min_length=3)
    expected_references: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    notes: str = ""
    verification: VerificationRecord

    @model_validator(mode="after")
    def _validate_item_contract(self) -> "RetrievalEvalItem":
        if self.category == "insufficient_evidence":
            if not self.should_abstain:
                raise ValueError(f"{self.query_id}: insufficient_evidence item must have should_abstain=True")
            if self.expected_references:
                raise ValueError(f"{self.query_id}: insufficient_evidence item must have empty expected_references")
            if not self.verification.negative_check_terms:
                raise ValueError(f"{self.query_id}: insufficient_evidence item must record negative_check_terms")
        else:
            if self.should_abstain:
                raise ValueError(f"{self.query_id}: answerable category {self.category} cannot set should_abstain=True")
            if not self.expected_references:
                raise ValueError(f"{self.query_id}: answerable item must declare >= 1 expected_references")
            if len(set(self.expected_references)) != len(self.expected_references):
                raise ValueError(f"{self.query_id}: duplicate expected_references found")
            if self.category == "multi_mantra" and len(self.expected_references) < 2:
                raise ValueError(f"{self.query_id}: multi_mantra item must have >= 2 expected_references")
        return self


class RetrievalEvalDataset(BaseModel):
    """Stratified dev/test Rigveda retrieval evaluation dataset with full provenance."""

    model_config = ConfigDict(frozen=True)

    dataset_name: str = "vedaquery_rigveda_retrieval_eval_v1"
    version: str = "1.0.0"
    created_at_utc: str
    corpus_id: str = "rigveda"
    corpus_db_sha256: str
    kg_db_sha256: str
    total_queries: int
    dev_count: int
    test_count: int
    contains_nc_sa_sources: bool
    redistribution_notice: str
    sources_catalog: dict[str, dict[str, str]]
    items: list[RetrievalEvalItem]


class RetrievedHitSummary(BaseModel):
    """Compact summary of a single retrieved chunk including preserved source/license info."""

    model_config = ConfigDict(frozen=True)

    rank: int
    chunk_id: str
    strategy: ChunkStrategy
    primary_canonical_id: str
    canonical_ids: list[str]
    source_reference: str
    score: float
    semantic_score: float | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    source_ids: list[str]
    license_names: list[str]
    contains_nc_sa: bool
    display_snippet: str


class QueryRetrievalResult(BaseModel):
    """Per-query measured retrieval telemetry and ranking metrics."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    split: EvalSplit
    language: QueryLanguage
    category: RetrievalQueryCategory
    strategy: ChunkStrategy
    mode: RetrievalMode
    query: str
    should_abstain: bool
    expected_references: list[str]
    latency_ms: float
    semantic_latency_ms: float
    bm25_latency_ms: float
    fusion_latency_ms: float
    retrieved_canonical_ids_top10: list[str]
    top_hits: list[RetrievedHitSummary]
    matched_expected_at_5: list[str]
    matched_expected_at_10: list[str]
    recall_at_5: float | None = None
    recall_at_10: float | None = None
    reciprocal_rank: float | None = None
    ndcg_at_5: float | None = None
    ndcg_at_10: float | None = None
    top1_score: float = 0.0
    top1_semantic_score: float | None = None
    top1_bm25_score: float | None = None
    preserved_source_ids: list[str] = Field(default_factory=list)
    preserved_license_names: list[str] = Field(default_factory=list)
    contains_nc_sa: bool = False
    all_hits_have_provenance: bool = True
    is_failure: bool = False
    failure_reason: str | None = None


class AggregateMetrics(BaseModel):
    """Mean retrieval ranking metrics over a set of answerable queries."""

    model_config = ConfigDict(frozen=True)

    query_count: int
    mean_recall_at_5: float
    mean_recall_at_10: float
    mrr: float
    mean_ndcg_at_5: float
    mean_ndcg_at_10: float
    hit_rate_at_5: float
    hit_rate_at_10: float
    mean_latency_ms: float
    p95_latency_ms: float


class AbstentionScoreStats(BaseModel):
    """Score distribution statistics on insufficient-evidence queries."""

    model_config = ConfigDict(frozen=True)

    query_count: int
    mean_top1_score: float
    median_top1_score: float
    max_top1_score: float
    min_top1_score: float
    mean_top1_semantic_score: float | None = None
    max_top1_semantic_score: float | None = None
    mean_top1_bm25_score: float | None = None
    max_top1_bm25_score: float | None = None
    abstention_threshold_used: float | None = None
    above_abstention_threshold_count: int = 0
    mean_latency_ms: float = 0.0


class StrategyModeSummary(BaseModel):
    """Evaluation summary for one (chunking_strategy, retrieval_mode) run."""

    model_config = ConfigDict(frozen=True)

    strategy: ChunkStrategy
    mode: RetrievalMode
    overall: AggregateMetrics
    by_split: dict[str, AggregateMetrics]
    by_language: dict[str, AggregateMetrics]
    by_category: dict[str, AggregateMetrics]
    insufficient_evidence_stats: AbstentionScoreStats
    provenance_preserved_rate: float


class RetrievalFailureExample(BaseModel):
    """Concrete retrieval failure observed during evaluation with diagnostic cause."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    split: EvalSplit
    language: QueryLanguage
    category: RetrievalQueryCategory
    strategy: ChunkStrategy
    mode: RetrievalMode
    query: str
    expected_references: list[str]
    top_retrieved_references: list[str]
    top1_score: float
    recall_at_10: float | None = None
    reciprocal_rank: float | None = None
    failure_type: str
    likely_cause: str


class IntegritySnapshot(BaseModel):
    """SHA-256 verification before and after evaluation proving read-only compliance."""

    model_config = ConfigDict(frozen=True)

    all_artifacts_unchanged: bool
    checksums_before: dict[str, str]
    checksums_after: dict[str, str]


class RetrievalEvaluationReport(BaseModel):
    """Complete Retrieval Evaluation Preparation stage report artifact."""

    model_config = ConfigDict(frozen=True)

    report_version: str = "1.0.0"
    generated_at_utc: str
    dataset_name: str
    dataset_version: str
    embedding_model: str
    rrf_k: int
    semantic_weight: float
    bm25_weight: float
    top_k_evaluated: int = 10
    candidate_k: int
    total_queries: int
    answerable_queries: int
    insufficient_evidence_queries: int
    contains_nc_sa_content: bool
    redistribution_notice: str
    sources_catalog: dict[str, dict[str, str]]
    integrity_check: IntegritySnapshot
    summaries: list[StrategyModeSummary]
    failure_examples: list[RetrievalFailureExample]
    limitations: list[str]
    recommendations: list[str]

