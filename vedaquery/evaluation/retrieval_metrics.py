"""Mathematical retrieval evaluation metrics and aggregation helpers (non-inflated)."""

from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from vedaquery.evaluation.retrieval_schema import (
    AbstentionScoreStats,
    AggregateMetrics,
    QueryRetrievalResult,
)


def extract_unique_ordered_canonical_ids(
    retrieved_chunk_id_sets: Sequence[Sequence[str]],
    max_chunks: int | None = None,
) -> list[str]:
    """Flatten ranked chunk canonical ID sets into unique IDs preserving first-seen rank order."""
    seen: set[str] = set()
    ordered: list[str] = []
    slice_chunks = retrieved_chunk_id_sets if max_chunks is None else retrieved_chunk_id_sets[:max_chunks]
    for cid_group in slice_chunks:
        for cid in cid_group:
            if cid and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def compute_recall_at_k(
    retrieved_chunk_id_sets: Sequence[Sequence[str]],
    expected_references: Sequence[str],
    k: int,
) -> float:
    """Fraction of expected canonical mantra IDs covered anywhere inside the top-K chunks."""
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    expected = set(expected_references)
    if not expected:
        raise ValueError("Recall@K is undefined for empty expected_references (abstain items).")
    covered = {
        cid
        for cid_group in retrieved_chunk_id_sets[:k]
        for cid in cid_group
        if cid in expected
    }
    return len(covered) / len(expected)


def compute_reciprocal_rank(
    retrieved_chunk_id_sets: Sequence[Sequence[str]],
    expected_references: Sequence[str],
    cutoff: int = 10,
) -> float:
    """Reciprocal rank (1 / r) of the first chunk matching any expected canonical ID within cutoff."""
    if cutoff <= 0:
        raise ValueError(f"cutoff must be > 0, got {cutoff}")
    expected = set(expected_references)
    if not expected:
        raise ValueError("Reciprocal Rank is undefined for empty expected_references.")
    for rank, cid_group in enumerate(retrieved_chunk_id_sets[:cutoff], start=1):
        if any(cid in expected for cid in cid_group):
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved_chunk_id_sets: Sequence[Sequence[str]],
    expected_references: Sequence[str],
    k: int,
) -> float:
    """Compute deduplicated first-coverage binary nDCG@K bounded cleanly in [0.0, 1.0].

    A chunk at rank r receives rel_r = 1.0 only if it introduces at least one expected
    canonical ID not already covered by an earlier chunk in ranks 1..(r-1). This ensures
    multiple pada-level chunks from the same mantra cannot inflate DCG above IDCG.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    expected = set(expected_references)
    if not expected:
        raise ValueError("nDCG@K is undefined for empty expected_references.")

    seen_expected: set[str] = set()
    dcg = 0.0
    for rank, cid_group in enumerate(retrieved_chunk_id_sets[:k], start=1):
        newly_covered = [cid for cid in cid_group if cid in expected and cid not in seen_expected]
        if newly_covered:
            seen_expected.update(newly_covered)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(expected))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return min(1.0, dcg / idcg)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def aggregate_answerable_metrics(results: Sequence[QueryRetrievalResult]) -> AggregateMetrics:
    """Aggregate ranking metrics over answerable queries (excluding abstain/insufficient_evidence)."""
    answerable = [r for r in results if not r.should_abstain]
    n = len(answerable)
    if n == 0:
        return AggregateMetrics(
            query_count=0,
            mean_recall_at_5=0.0,
            mean_recall_at_10=0.0,
            mrr=0.0,
            mean_ndcg_at_5=0.0,
            mean_ndcg_at_10=0.0,
            hit_rate_at_5=0.0,
            hit_rate_at_10=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    rec5 = [float(r.recall_at_5 or 0.0) for r in answerable]
    rec10 = [float(r.recall_at_10 or 0.0) for r in answerable]
    mrrs = [float(r.reciprocal_rank or 0.0) for r in answerable]
    ndcg5 = [float(r.ndcg_at_5 or 0.0) for r in answerable]
    ndcg10 = [float(r.ndcg_at_10 or 0.0) for r in answerable]
    latencies = [float(r.latency_ms) for r in answerable]

    return AggregateMetrics(
        query_count=n,
        mean_recall_at_5=round(sum(rec5) / n, 6),
        mean_recall_at_10=round(sum(rec10) / n, 6),
        mrr=round(sum(mrrs) / n, 6),
        mean_ndcg_at_5=round(sum(ndcg5) / n, 6),
        mean_ndcg_at_10=round(sum(ndcg10) / n, 6),
        hit_rate_at_5=round(sum(1 for r in answerable if r.matched_expected_at_5) / n, 6),
        hit_rate_at_10=round(sum(1 for r in answerable if r.matched_expected_at_10) / n, 6),
        mean_latency_ms=round(sum(latencies) / n, 3),
        p95_latency_ms=round(_percentile(latencies, 95.0), 3),
    )


def compute_abstention_stats(
    results: Sequence[QueryRetrievalResult],
    abstention_threshold: float | None = None,
) -> AbstentionScoreStats:
    """Summarize score distributions on insufficient-evidence queries for threshold calibration."""
    abstain = [r for r in results if r.should_abstain]
    if not abstain:
        return AbstentionScoreStats(
            query_count=0,
            mean_top1_score=0.0,
            median_top1_score=0.0,
            max_top1_score=0.0,
            min_top1_score=0.0,
            abstention_threshold_used=abstention_threshold,
            above_abstention_threshold_count=0,
            mean_latency_ms=0.0,
        )

    top1_scores = [float(r.top1_score) for r in abstain]
    sem_scores = [float(r.top1_semantic_score) for r in abstain if r.top1_semantic_score is not None]
    bm_scores = [float(r.top1_bm25_score) for r in abstain if r.top1_bm25_score is not None]
    latencies = [float(r.latency_ms) for r in abstain]
    above = (
        sum(1 for s in top1_scores if s >= abstention_threshold)
        if abstention_threshold is not None
        else 0
    )

    return AbstentionScoreStats(
        query_count=len(abstain),
        mean_top1_score=round(sum(top1_scores) / len(top1_scores), 6),
        median_top1_score=round(float(median(top1_scores)), 6),
        max_top1_score=round(max(top1_scores), 6),
        min_top1_score=round(min(top1_scores), 6),
        mean_top1_semantic_score=round(sum(sem_scores) / len(sem_scores), 6) if sem_scores else None,
        max_top1_semantic_score=round(max(sem_scores), 6) if sem_scores else None,
        mean_top1_bm25_score=round(sum(bm_scores) / len(bm_scores), 6) if bm_scores else None,
        max_top1_bm25_score=round(max(bm_scores), 6) if bm_scores else None,
        abstention_threshold_used=abstention_threshold,
        above_abstention_threshold_count=above,
        mean_latency_ms=round(sum(latencies) / len(latencies), 3),
    )


def classify_failure(result: QueryRetrievalResult) -> tuple[bool, str | None]:
    """Identify whether a single query represents a retrieval failure and categorize its symptom."""
    if result.should_abstain:
        return False, None
    rec5 = float(result.recall_at_5 or 0.0)
    rec10 = float(result.recall_at_10 or 0.0)
    mrr = float(result.reciprocal_rank or 0.0)
    if rec10 == 0.0:
        return True, "complete_miss_top10"
    if rec5 == 0.0 and rec10 > 0.0:
        return True, "missed_top5_found_6_to_10"
    if rec10 < 1.0:
        return True, "partial_multi_mantra_recall"
    if mrr < 0.34:
        return True, "low_rank_relevant_mantra"
    return False, None

