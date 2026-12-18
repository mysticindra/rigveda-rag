"""Grounded RAG pipeline, citation verification, and Research Mode exports."""

from vedaquery.rag.pipeline import RetrievalAndRerankBundle, VedaQueryRAGPipeline
from vedaquery.rag.research_mode import (
    build_research_view,
    build_source_passage_citation,
    partition_comparative_translations,
)
from vedaquery.rag.schema import (
    CitationVerificationReport,
    RAGResearchAnswer,
    SourcePassageCitation,
    StageLatencyBreakdown,
)
from vedaquery.rag.verifier import CitationVerifier, extract_citations_with_spans

__all__ = [
    "CitationVerificationReport",
    "CitationVerifier",
    "RAGResearchAnswer",
    "RetrievalAndRerankBundle",
    "SourcePassageCitation",
    "StageLatencyBreakdown",
    "VedaQueryRAGPipeline",
    "build_research_view",
    "build_source_passage_citation",
    "extract_citations_with_spans",
    "partition_comparative_translations",
]

