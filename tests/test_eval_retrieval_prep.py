"""Automated tests for Stage-2.5 Retrieval Evaluation dataset, metrics, splits, and reports."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.core.exceptions import VedaQueryError
from vedaquery.evaluation.dataset_verifier import (
    load_eval_dataset,
    verify_eval_dataset_against_corpus,
)
from vedaquery.evaluation.retrieval_metrics import (
    aggregate_answerable_metrics,
    classify_failure,
    compute_abstention_stats,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    extract_unique_ordered_canonical_ids,
)
from vedaquery.evaluation.retrieval_schema import (
    QueryRetrievalResult,
    RetrievalEvalDataset,
    RetrievalEvalItem,
    RetrievalEvaluationReport,
    VerificationRecord,
)


def _dummy_result(
    qid: str,
    should_abstain: bool = False,
    rec5: float | None = 1.0,
    rec10: float | None = 1.0,
    rr: float | None = 1.0,
    ndcg5: float | None = 1.0,
    ndcg10: float | None = 1.0,
    top1_score: float = 0.016,
    top1_sem: float | None = 0.85,
    top1_bm: float | None = 12.0,
) -> QueryRetrievalResult:
    return QueryRetrievalResult(
        query_id=qid,
        split="dev",
        language="english",
        category="insufficient_evidence" if should_abstain else "factual",
        strategy="mantra_atomic",
        mode="hybrid",
        query="dummy",
        should_abstain=should_abstain,
        expected_references=[] if should_abstain else ["RV 1.1.1"],
        latency_ms=10.0,
        semantic_latency_ms=6.0,
        bm25_latency_ms=2.0,
        fusion_latency_ms=2.0,
        retrieved_canonical_ids_top10=["RV 1.1.1"],
        top_hits=[],
        matched_expected_at_5=[] if (should_abstain or not rec5) else ["RV 1.1.1"],
        matched_expected_at_10=[] if (should_abstain or not rec10) else ["RV 1.1.1"],
        recall_at_5=rec5,
        recall_at_10=rec10,
        reciprocal_rank=rr,
        ndcg_at_5=ndcg5,
        ndcg_at_10=ndcg10,
        top1_score=top1_score,
        top1_semantic_score=top1_sem,
        top1_bm25_score=top1_bm,
        preserved_source_ids=["vedaweb_tei"],
        preserved_license_names=["CC BY-NC-SA 4.0"],
        contains_nc_sa=True,
        all_hits_have_provenance=True,
        is_failure=False,
    )


def test_retrieval_metrics_analytical_values() -> None:
    # Exact single-mantra hit at rank 2 inside top-5 / top-10
    ranked = [["RV 1.1.2"], ["RV 1.1.1"], ["RV 1.1.3"]]
    expected = ["RV 1.1.1"]

    assert compute_recall_at_k(ranked, expected, 5) == pytest.approx(1.0)
    assert compute_recall_at_k(ranked, expected, 1) == pytest.approx(0.0)
    assert compute_reciprocal_rank(ranked, expected, cutoff=10) == pytest.approx(0.5)
    expected_ndcg = (1.0 / math.log2(2 + 1)) / 1.0
    assert compute_ndcg_at_k(ranked, expected, 5) == pytest.approx(expected_ndcg)


def test_retrieval_metrics_multi_mantra_and_pada_dedup_no_inflation() -> None:
    # Repeated padas of RV 10.129.1 at ranks 1 and 2 must NOT earn double DCG gain;
    # RV 10.129.2 arrives at rank 4.
    pada_ranked = [
        ["RV 10.129.1"],
        ["RV 10.129.1"],
        ["RV 1.1.1"],
        ["RV 10.129.2"],
    ]
    expected = ["RV 10.129.1", "RV 10.129.2"]

    assert compute_recall_at_k(pada_ranked, expected, 5) == pytest.approx(1.0)
    assert compute_reciprocal_rank(pada_ranked, expected, cutoff=10) == pytest.approx(1.0)

    dcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(4 + 1))
    idcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))
    assert compute_ndcg_at_k(pada_ranked, expected, 5) == pytest.approx(dcg / idcg)
    assert 0.0 <= compute_ndcg_at_k(pada_ranked, expected, 5) <= 1.0

    # Unique ordered canonical extraction
    assert extract_unique_ordered_canonical_ids(pada_ranked, max_chunks=4) == [
        "RV 10.129.1",
        "RV 1.1.1",
        "RV 10.129.2",
    ]


def test_aggregate_excludes_abstain_and_computes_abstention_stats() -> None:
    ans1 = _dummy_result("q1", should_abstain=False, rec5=1.0, rec10=1.0, rr=1.0, ndcg5=1.0, ndcg10=1.0)
    ans2 = _dummy_result("q2", should_abstain=False, rec5=0.0, rec10=1.0, rr=0.125, ndcg5=0.0, ndcg10=0.315)
    abs1 = _dummy_result("a1", should_abstain=True, rec5=None, rec10=None, rr=None, ndcg5=None, ndcg10=None, top1_score=0.015, top1_sem=0.72, top1_bm=4.0)
    abs2 = _dummy_result("a2", should_abstain=True, rec5=None, rec10=None, rr=None, ndcg5=None, ndcg10=None, top1_score=0.010, top1_sem=0.68, top1_bm=0.0)

    agg = aggregate_answerable_metrics([ans1, ans2, abs1, abs2])
    assert agg.query_count == 2
    assert agg.mean_recall_at_5 == pytest.approx(0.5)
    assert agg.mean_recall_at_10 == pytest.approx(1.0)
    assert agg.mrr == pytest.approx(0.5625)

    abs_stats = compute_abstention_stats([ans1, abs1, abs2], abstention_threshold=0.012)
    assert abs_stats.query_count == 2
    assert abs_stats.max_top1_score == pytest.approx(0.015)
    assert abs_stats.min_top1_score == pytest.approx(0.010)
    assert abs_stats.above_abstention_threshold_count == 1

    fail, reason = classify_failure(ans2)
    assert fail is True
    assert reason == "missed_top5_found_6_to_10"


def test_eval_item_contract_validation() -> None:
    ver_good = VerificationRecord(
        verification_method="SQLite exact match check",
        evidence_summary="Verified in RV 1.1.1",
        negative_check_terms=[],
        verified_source_ids=["vedaweb_tei"],
        source_license_names=["CC BY-NC-SA 4.0"],
        contains_nc_sa=True,
        attribution_summary="VedaWeb TEI",
    )
    with pytest.raises(ValueError):
        RetrievalEvalItem(
            query_id="bad_abs",
            split="dev",
            language="english",
            category="insufficient_evidence",
            query="Non-existent Gita query",
            expected_references=["RV 1.1.1"],
            should_abstain=True,
            verification=ver_good,
        )
    with pytest.raises(ValueError):
        RetrievalEvalItem(
            query_id="bad_mul",
            split="dev",
            language="english",
            category="multi_mantra",
            query="Single expected ref invalid for multi_mantra",
            expected_references=["RV 1.1.1"],
            should_abstain=False,
            verification=ver_good,
        )


def test_real_dataset_verified_against_corpus_and_heldout_integrity() -> None:
    cfg = load_config()
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    eval_path = resolved["eval_dir"] / "rigveda_retrieval_eval.json"
    corpus_db = resolved["sqlite_db_path"]
    kg_db = resolved["kg_db_path"]

    assert eval_path.exists(), f"Missing dataset at {eval_path}"
    dataset: RetrievalEvalDataset = load_eval_dataset(eval_path)

    # Counts & balanced stratification
    assert dataset.total_queries >= 50
    assert dataset.dev_count == 32
    assert dataset.test_count == 32
    assert dataset.contains_nc_sa_sources is True
    assert len(dataset.sources_catalog) >= 4

    for item in dataset.items:
        assert item.verification.curated_label == "manual_corpus_verified"
        if not item.should_abstain:
            assert 1 <= len(item.expected_references) <= 10

    # Full corpus verification & disjoint held-out test split check
    summary = verify_eval_dataset_against_corpus(dataset, corpus_db, kg_db, min_total_queries=50)
    assert summary["all_verified"] is True

    # Held-out test leakage negative check: duplicating a dev query into test must raise VedaQueryError
    leaked_item = dataset.items[0].model_copy(update={"query_id": "leaked_copy", "split": "test"})
    leaked_dataset = dataset.model_copy(
        update={
            "total_queries": dataset.total_queries + 1,
            "test_count": dataset.test_count + 1,
            "items": [*dataset.items, leaked_item],
        }
    )
    with pytest.raises(VedaQueryError):
        verify_eval_dataset_against_corpus(leaked_dataset, corpus_db, kg_db, min_total_queries=50)


def test_retrieval_eval_report_and_no_extra_models_downloaded() -> None:
    cfg = load_config()
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    report_json = resolved["reports_dir"] / "retrieval_eval_report.json"
    report_md = resolved["reports_dir"] / "retrieval_eval_report.md"

    # Ensure alternative experimental embedding models were NOT downloaded prematurely
    models_dir = resolved["models_dir"]
    if models_dir.exists():
        downloaded_dirs = {p.name.lower() for p in models_dir.iterdir() if p.is_dir()}
        assert not any("qwen3-embedding" in d for d in downloaded_dirs)
        assert not any("bge-m3" in d for d in downloaded_dirs)

    if not report_json.exists():
        pytest.skip("retrieval_eval_report.json not generated yet.")

    assert report_md.exists()
    report = RetrievalEvaluationReport.model_validate(
        json.loads(report_json.read_text(encoding="utf-8"))
    )
    assert report.embedding_model == "intfloat/multilingual-e5-small"
    assert report.total_queries >= 50
    assert report.answerable_queries == 56
    assert report.insufficient_evidence_queries == 8
    assert report.integrity_check.all_artifacts_unchanged is True
    assert len(report.summaries) == 9  # 3 strategies x 3 modes
    assert report.contains_nc_sa_content is True
    assert len(report.failure_examples) >= 5

    for s in report.summaries:
        assert s.provenance_preserved_rate == pytest.approx(1.0)
        assert 0.0 <= s.overall.mean_recall_at_5 <= 1.0
        assert 0.0 <= s.overall.mean_recall_at_10 <= 1.0
        assert s.overall.mean_recall_at_5 <= s.overall.mean_recall_at_10 + 1e-6
        assert 0.0 <= s.overall.mrr <= 1.0
        assert 0.0 <= s.overall.mean_ndcg_at_5 <= 1.0
        assert 0.0 <= s.overall.mean_ndcg_at_10 <= 1.0
        assert set(s.by_split.keys()) == {"dev", "test"}
        assert set(s.by_language.keys()) == {"english", "devanagari", "iast", "sanskrit_oriented"}
        assert set(s.by_category.keys()) == {
            "factual",
            "deity",
            "rishi",
            "chandas",
            "specific_mantra",
            "multi_mantra",
        }
        assert s.insufficient_evidence_stats.query_count == 8

