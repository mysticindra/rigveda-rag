"""Evaluation schemas distinguishing citation, faithfulness, and factual dimensions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


AnnotationProvenance = Literal["manually_curated", "model_assisted_verified"]


class EvalDatasetItem(BaseModel):
    """Verified benchmark item with explicit textual references and annotation provenance."""

    query_id: str
    query: str
    query_category: Literal[
        "factual_lookup",
        "deity_concept",
        "sanskrit_lemma",
        "comparative_translation",
        "unanswerable_abstain",
    ]
    expected_references: list[str] = Field(default_factory=list)
    verified_answer: str
    should_abstain: bool = False
    annotation_provenance: AnnotationProvenance
    source_basis: str
    verifier_notes: str | None = None


class CitationExistenceMetrics(BaseModel):
    """Dimension 1: Do cited references syntactically exist and resolve to real corpus IDs?"""

    has_any_citation: bool
    cited_ids: list[str] = Field(default_factory=list)
    valid_corpus_ids: list[str] = Field(default_factory=list)
    nonexistent_ids: list[str] = Field(default_factory=list)
    existence_rate: float = 0.0


class CitationCorrectnessMetrics(BaseModel):
    """Dimension 2: Do cited IDs belong to retrieved evidence AND match ground-truth refs?"""

    grounded_in_retrieved_rate: float = 0.0
    precision_vs_expected: float = 0.0
    recall_vs_expected: float = 0.0
    unsupported_citations: list[str] = Field(default_factory=list)


class AnswerFaithfulnessMetrics(BaseModel):
    """Dimension 3: Is the response strictly entailed by retrieved passages without hallucination?"""

    faithfulness_score: float = 0.0
    unsupported_claims: list[str] = Field(default_factory=list)
    evaluation_method: Literal["deterministic_overlap", "llm_judge", "hybrid"] = "hybrid"


class FactualCorrectnessMetrics(BaseModel):
    """Dimension 4: Does the response accurately match the curated ground-truth answer?"""

    factual_score: float = 0.0
    abstention_correct: bool | None = None
    evaluation_method: Literal["lexical_semantic", "llm_judge", "hybrid"] = "hybrid"


class SingleQueryEvaluationReport(BaseModel):
    """Complete per-query evaluation record across retrieval + all 4 answer dimensions."""

    query_id: str
    retrieval_mode: str
    embedding_model: str
    chunking_strategy: str
    top_k: int
    recall_at_k: float
    mrr: float
    context_relevance: float
    retrieval_latency_ms: float
    end_to_end_latency_ms: float
    citation_existence: CitationExistenceMetrics
    citation_correctness: CitationCorrectnessMetrics
    answer_faithfulness: AnswerFaithfulnessMetrics
    factual_correctness: FactualCorrectnessMetrics

