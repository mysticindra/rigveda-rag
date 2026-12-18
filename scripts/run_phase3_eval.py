"""Run frozen Phase 3 end-to-end RAG benchmark across dev and held-out test splits."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import time
from typing import Any

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.evaluation.phase3_evaluator import (
    Phase3QueryEvalRecord,
    build_query_eval_record,
    summarize_phase3_records,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalDataset, RetrievalEvalItem
from vedaquery.generation.base import create_llm_provider
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.rag.pipeline import RetrievalAndRerankBundle, VedaQueryRAGPipeline
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import HybridRetriever
from vedaquery.retrieval.reranker import SequentialCrossEncoderReranker
from vedaquery.utils.hardware import inspect_hardware


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_checksums(paths: dict[str, Path]) -> dict[str, str]:
    targets = [
        paths["sqlite_db_path"],
        paths["kg_db_path"],
        paths["eval_dir"] / "rigveda_retrieval_eval.json",
    ]
    for strat in ("mantra_atomic", "pada_granular", "sukta_context"):
        sdir = paths["indices_dir"] / strat
        for fname in ("chunks.db", "faiss.index", "bm25.pkl", "manifest.json"):
            p = sdir / fname
            if p.exists():
                targets.append(p)
    return {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in targets
        if p.exists()
    }


def _group_breakdown(
    records: list[Phase3QueryEvalRecord], attr: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Phase3QueryEvalRecord]] = defaultdict(list)
    for r in records:
        grouped[str(getattr(r, attr))].append(r)
    return {key: summarize_phase3_records(vals) for key, vals in sorted(grouped.items())}


def _render_markdown_report(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    frozen = payload["frozen_config"]
    dev_s = payload["splits"]["dev"]
    test_s = payload["splits"]["test"]
    all_s = payload["overall"]

    lines = [
        "# VedaQuery Phase 3: Grounded RAG, Reranking, Citation Verification & Abstention Report",
        "",
        f"- **Generated (UTC):** {payload['generated_at_utc']}",
        f"- **Index Strategy:** `{frozen['index_strategy']}` (hybrid semantic={frozen['semantic_weight']}, bm25={frozen['bm25_weight']})",
        f"- **Reranker:** `{frozen['reranker_model']}` (top_n={frozen['top_n_candidates']} -> top_k={frozen['final_top_k']})",
        f"- **LLM Baseline:** `{payload['generation_provider']}:{payload['generation_model']}` (deterministic greedy, `max_new_tokens={frozen['max_new_tokens']}`)",
        f"- **Pre/Post Artifact Integrity:** `{'VERIFIED UNCHANGED' if payload['integrity_verified'] else 'MODIFIED!'}` ({len(payload['protected_sha256_after'])} files verified)",
        "",
        "## 1. Hardware & Sequential Memory Telemetry",
        "",
        "| Metric | Measured Value |",
        "|---|---|",
        f"| GPU | {hw.get('gpu_name')} ({hw.get('gpu_total_vram_gb')} GB VRAM total / {hw.get('gpu_free_vram_gb')} GB free) |",
        f"| System RAM | {hw.get('ram_total_gb')} GB total / {hw.get('ram_available_gb')} GB free |",
        f"| Stage 1 Embedder (`{frozen['embedding_model']}`) | device=`{payload['telemetry']['embedder_device']}`, load={payload['telemetry']['embedder_load_seconds']}s, batch_total={payload['telemetry']['stage1_retrieval_total_s']}s |",
        f"| Stage 2 Reranker (`{frozen['reranker_model']}`) | device=`{payload['telemetry']['reranker_device']}`, load={payload['telemetry']['reranker_load_seconds']}s, peak_ram={payload['telemetry']['reranker_peak_ram_mb']} MB, peak_vram={payload['telemetry']['reranker_peak_vram_mb']} MB, batch_total={payload['telemetry']['stage2_rerank_total_s']}s |",
        f"| Stage 3 Generator (`{payload['generation_model']}`) | device=`{payload['telemetry']['llm_device']}`, load={payload['telemetry']['llm_load_seconds']}s, peak_ram={payload['telemetry']['llm_peak_ram_mb']} MB, peak_vram={payload['telemetry']['llm_peak_vram_mb']} MB, batch_total={payload['telemetry']['stage3_generation_total_s']}s |",
        "",
        "## 2. Dev vs. Held-Out Test Performance Summary",
        "",
        "| Metric Dimension | Dev Split (n=32) | Held-Out Test Split (n=32) | Combined (n=64) |",
        "|---|---|---|---|",
        f"| Retrieval Recall@5 | {dev_s['retrieval']['recall_at_5']:.4f} | {test_s['retrieval']['recall_at_5']:.4f} | {all_s['retrieval']['recall_at_5']:.4f} |",
        f"| Retrieval Recall@10 | {dev_s['retrieval']['recall_at_10']:.4f} | {test_s['retrieval']['recall_at_10']:.4f} | {all_s['retrieval']['recall_at_10']:.4f} |",
        f"| Retrieval MRR@5 | {dev_s['retrieval']['mrr_top5']:.4f} | {test_s['retrieval']['mrr_top5']:.4f} | {all_s['retrieval']['mrr_top5']:.4f} |",
        f"| Retrieval nDCG@5 | {dev_s['retrieval']['ndcg_at_5']:.4f} | {test_s['retrieval']['ndcg_at_5']:.4f} | {all_s['retrieval']['ndcg_at_5']:.4f} |",
        f"| Abstention Accuracy | {dev_s['abstention']['overall_accuracy']:.4f} (TP={dev_s['abstention']['true_abstains']}, FP={dev_s['abstention']['false_abstains']}, FN={dev_s['abstention']['missed_abstains']}) | {test_s['abstention']['overall_accuracy']:.4f} (TP={test_s['abstention']['true_abstains']}, FP={test_s['abstention']['false_abstains']}, FN={test_s['abstention']['missed_abstains']}) | {all_s['abstention']['overall_accuracy']:.4f} |",
        f"| Abstention Precision / Recall / F1 | {dev_s['abstention']['precision_abstain']:.4f} / {dev_s['abstention']['recall_abstain']:.4f} / {dev_s['abstention']['f1_abstain']:.4f} | {test_s['abstention']['precision_abstain']:.4f} / {test_s['abstention']['recall_abstain']:.4f} / {test_s['abstention']['f1_abstain']:.4f} | {all_s['abstention']['precision_abstain']:.4f} / {all_s['abstention']['recall_abstain']:.4f} / {all_s['abstention']['f1_abstain']:.4f} |",
        f"| Citation Presence Rate (LLM output) | {dev_s['generation_4d']['citation_presence_rate']:.4f} | {test_s['generation_4d']['citation_presence_rate']:.4f} | {all_s['generation_4d']['citation_presence_rate']:.4f} |",
        f"| Dim 1: Citation Existence Rate | {dev_s['generation_4d']['mean_citation_existence_rate']:.4f} | {test_s['generation_4d']['mean_citation_existence_rate']:.4f} | {all_s['generation_4d']['mean_citation_existence_rate']:.4f} |",
        f"| Dim 2: Citation Grounded-in-Retrieved Rate | {dev_s['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} | {test_s['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} | {all_s['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} |",
        f"| Dim 2: Final Verified Source Recall@5 | {dev_s['generation_4d']['mean_final_source_recall_at_5']:.4f} | {test_s['generation_4d']['mean_final_source_recall_at_5']:.4f} | {all_s['generation_4d']['mean_final_source_recall_at_5']:.4f} |",
        f"| Dim 3: Answer Faithfulness (deterministic overlap) | {dev_s['generation_4d']['mean_faithfulness_score']:.4f} | {test_s['generation_4d']['mean_faithfulness_score']:.4f} | {all_s['generation_4d']['mean_faithfulness_score']:.4f} |",
        f"| Dim 4: Factual Score (all / answerable) | {dev_s['generation_4d']['mean_factual_score']:.4f} / {dev_s['generation_4d']['mean_factual_score_answerable']:.4f} | {test_s['generation_4d']['mean_factual_score']:.4f} / {test_s['generation_4d']['mean_factual_score_answerable']:.4f} | {all_s['generation_4d']['mean_factual_score']:.4f} / {all_s['generation_4d']['mean_factual_score_answerable']:.4f} |",
        f"| Rejected Hallucinated / Ungrounded Citations Stripped | {dev_s['generation_4d']['total_rejected_citations']} | {test_s['generation_4d']['total_rejected_citations']} | {all_s['generation_4d']['total_rejected_citations']} |",
        f"| Unverified Quote Warnings | {dev_s['generation_4d']['total_unverified_quote_warnings']} | {test_s['generation_4d']['total_unverified_quote_warnings']} | {all_s['generation_4d']['total_unverified_quote_warnings']} |",
        f"| Mean Per-Query Latency (Rerank / Gen ms) | {dev_s['latency_ms']['mean_rerank_ms']:.1f} / {dev_s['latency_ms']['mean_generation_ms']:.1f} | {test_s['latency_ms']['mean_rerank_ms']:.1f} / {test_s['latency_ms']['mean_generation_ms']:.1f} | {all_s['latency_ms']['mean_rerank_ms']:.1f} / {all_s['latency_ms']['mean_generation_ms']:.1f} |",
        "",
        "## 3. Held-Out Test Split Breakdown by Query Language & Category",
        "",
        "### By Language (Held-Out Test)",
        "| Language | Queries | Recall@5 | MRR@5 | Abstention Acc | Faithfulness |",
        "|---|---|---|---|---|---|",
    ]
    for lang, stats in payload["test_by_language"].items():
        lines.append(
            f"| {lang} | {stats['total_queries']} | {stats['retrieval']['recall_at_5']:.4f} | {stats['retrieval']['mrr_top5']:.4f} | {stats['abstention']['overall_accuracy']:.4f} | {stats['generation_4d']['mean_faithfulness_score']:.4f} |"
        )

    lines.extend([
        "",
        "### By Category (Held-Out Test)",
        "| Category | Queries | Recall@5 | MRR@5 | Abstention Acc | Faithfulness |",
        "|---|---|---|---|---|---|",
    ])
    for cat, stats in payload["test_by_category"].items():
        lines.append(
            f"| {cat} | {stats['total_queries']} | {stats['retrieval']['recall_at_5']:.4f} | {stats['retrieval']['mrr_top5']:.4f} | {stats['abstention']['overall_accuracy']:.4f} | {stats['generation_4d']['mean_faithfulness_score']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Per-Query Diagnostics & Failures (Combined Dev + Held-Out Test)",
        "",
        "Queries with `Recall@5 < 1.0`, incorrect abstention, or rejected citations:",
        "",
    ])
    for rec in payload["query_records"]:
        flagged = (
            (not rec["should_abstain"] and (rec["recall_at_5"] or 0.0) < 1.0)
            or not rec["abstention_correct"]
            or bool(rec["rejected_citations"])
        )
        if flagged:
            lines.append(
                f"- `{rec['query_id']}` ({rec['split']}/{rec['category']}/{rec['language']}, route=`{rec['routing_strategy']}`): "
                f"abstained={rec['abstained']} (expected={rec['should_abstain']}), "
                f"R@5={rec['recall_at_5']}, exp={rec['expected_references']}, got5={rec['post_rerank_ids_top5']}, "
                f"rejected={rec['rejected_citations']}"
            )

    lines.extend([
        "",
        "## 5. Sample Grounded Outputs (Primary Sanskrit + Attributed Translations + Isolated AI Explanation)",
        "",
    ])
    for sample in payload["sample_outputs"]:
        lines.append(f"### `{sample['query_id']}` ({sample['split']}/{sample['category']})")
        lines.append(f"- **Query:** {sample['query']}")
        lines.append(f"- **Routing:** `{sample['routing_strategy']}` | **Abstained:** `{sample['abstained']}`")
        lines.append(f"- **Verified Sources:** `{sample['verified_source_ids']}` | **Rejected Citations:** `{sample['rejected_citations']}`")
        lines.append(f"- **Isolated AI Explanation:** {sample['ai_explanation']}")
        if sample.get("primary_text_preview"):
            pt = sample["primary_text_preview"]
            lines.append(f"- **Original Devanagari (`{pt['canonical_id']}`):** {pt.get('devanagari')}")
            lines.append(f"- **Griffith (`Ralph T.H. Griffith`):** {pt.get('griffith')}")
            if pt.get("wilson"):
                lines.append(f"- **Wilson (`H.H. Wilson`):** {pt.get('wilson')}")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    cfg = load_config()
    paths = cfg.paths.resolve(PROJECT_ROOT)
    pre_hashes = collect_protected_checksums(paths)
    hw_before = inspect_hardware(str(PROJECT_ROOT))

    eval_path = paths["eval_dir"] / "rigveda_retrieval_eval.json"
    dataset = RetrievalEvalDataset.model_validate(
        json.loads(eval_path.read_text(encoding="utf-8"))
    )
    items: list[RetrievalEvalItem] = dataset.items
    print(f"Loaded {len(items)} verified queries ({sum(i.split=='dev' for i in items)} dev, {sum(i.split=='test' for i in items)} test).", flush=True)

    embedder = SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference=cfg.hardware.interactive_embedding_device,
        models_dir=paths["models_dir"],
        allow_download=False,
    )
    reranker = SequentialCrossEncoderReranker(
        model_name=cfg.reranker.default_model,
        device_preference="cuda",
        models_dir=paths["models_dir"],
        allow_download=False,
    )
    llm = create_llm_provider(cfg, provider_override="huggingface_local")

    retriever = HybridRetriever(
        index_dir=paths["indices_dir"] / "mantra_atomic",
        embedder=embedder,
        rrf_k=cfg.retrieval.rrf_k,
        semantic_weight=cfg.retrieval.semantic_weight,
        bm25_weight=cfg.retrieval.bm25_weight,
    )
    assessor = EvidenceAbstentionAssessor(
        AbstentionThresholds(min_rerank_score=cfg.retrieval.abstention_min_rerank_score)
    )
    pipeline = VedaQueryRAGPipeline(
        config=cfg,
        retriever=retriever,
        reranker=reranker,
        llm_provider=llm,
        abstention_assessor=assessor,
    )

    # --- Sequential Stage 1: Metadata Routing + Hybrid Retrieval ---
    print("Stage 1/3: Running Metadata Routing + Hybrid Retrieval...", flush=True)
    t_s1 = time.perf_counter()
    stage1_data: list[tuple[RetrievalEvalItem, Any, list[Any], float, float]] = []
    for item in items:
        t0 = time.perf_counter()
        route = pipeline.metadata_router.route(item.query)
        routing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if route.out_of_corpus_detected or route.zero_match_on_explicit_constraint:
            cands = []
            retrieval_ms = 0.0
        else:
            t1 = time.perf_counter()
            ret = retriever.retrieve(
                item.query,
                mode="hybrid",
                top_k=cfg.reranker.top_n_candidates,
                candidate_k=max(cfg.reranker.top_n_candidates * 2, 40),
                deduplicate_mantras=True,
            )
            routed = pipeline._fetch_chunks_by_canonical_ids(
                route.routed_canonical_ids, limit=max(cfg.reranker.final_top_k, 16)
            )
            cands = pipeline._merge_routed_and_hybrid_candidates(
                route, ret.results, routed, top_n=cfg.reranker.top_n_candidates
            )
            retrieval_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        stage1_data.append((item, route, cands, routing_ms, retrieval_ms))

    embedder_dev = embedder.device_used
    embedder_load_s = embedder.load_seconds
    embedder.unload()
    stage1_total_s = round(time.perf_counter() - t_s1, 2)

    # --- Sequential Stage 2: Cross-Encoder Reranking + Abstention ---
    print("Stage 2/3: Running Cross-Encoder Reranking + Evidence Abstention...", flush=True)
    t_s2 = time.perf_counter()
    bundles: list[tuple[RetrievalEvalItem, RetrievalAndRerankBundle]] = []
    for item, route, cands, routing_ms, retrieval_ms in stage1_data:
        if cands:
            rr_res = reranker.rerank(item.query, cands, top_k=len(cands))
            final_rr = pipeline._apply_metadata_priority(
                route, rr_res.results, top_k=cfg.reranker.final_top_k
            )
            rerank_ms = rr_res.rerank_latency_ms
        else:
            final_rr = []
            rerank_ms = 0.0

        t_ab = time.perf_counter()
        ab_dec = pipeline.abstention_assessor.assess(item.query, route, final_rr)
        ab_ms = round((time.perf_counter() - t_ab) * 1000.0, 2)

        bundle = RetrievalAndRerankBundle(
            query=item.query,
            route=route,
            candidates=cands,
            reranked=final_rr,
            abstention=ab_dec,
            routing_ms=routing_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            abstention_ms=ab_ms,
            memory_telemetry={},
        )
        bundles.append((item, bundle))

    rerank_dev = reranker.device_used
    rerank_load_s = reranker.load_seconds
    rerank_ram_mb = reranker.peak_ram_mb
    rerank_vram_mb = reranker.peak_vram_mb
    reranker.unload()
    stage2_total_s = round(time.perf_counter() - t_s2, 2)

    # --- Sequential Stage 3: Grounded LLM Generation + Verification ---
    print("Stage 3/3: Running Grounded Qwen2-1.5B-Instruct Generation + Citation Verification...", flush=True)
    t_s3 = time.perf_counter()
    max_new_tokens = 180
    query_records: list[Phase3QueryEvalRecord] = []
    sample_outputs: list[dict[str, Any]] = []
    sample_target_ids = {"dev_fac_01", "dev_ris_01", "dev_ins_01", "test_fac_01", "test_cha_01", "test_ins_01"}

    for idx, (item, bundle) in enumerate(bundles, start=1):
        ans = pipeline.generate_and_verify(
            bundle,
            unload_llm_after=False,
            expected_references=item.expected_references,
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
        pre_cids = [c.chunk.primary_canonical_id for c in bundle.candidates[:10]]
        post_cids = [rc.retrieved.chunk.primary_canonical_id for rc in bundle.reranked[:5]]
        rec = build_query_eval_record(item, ans, pre_cids, post_cids)
        query_records.append(rec)

        if item.query_id in sample_target_ids or len(sample_outputs) < 4:
            preview = None
            if ans.research_views:
                rv0 = ans.research_views[0]
                preview = {
                    "canonical_id": rv0.canonical_id,
                    "devanagari": rv0.original_sanskrit_devanagari,
                    "griffith": rv0.griffith_translation.text[:220] if rv0.griffith_translation else None,
                    "wilson": rv0.wilson_translation.text[:220] if rv0.wilson_translation else None,
                }
            if item.query_id in sample_target_ids:
                sample_outputs.append(
                    {
                        "query_id": item.query_id,
                        "split": item.split,
                        "category": item.category,
                        "query": item.query,
                        "routing_strategy": ans.routing_strategy,
                        "abstained": ans.abstained,
                        "verified_source_ids": [s.canonical_id for s in ans.cited_sources],
                        "rejected_citations": ans.citation_verification.rejected_citations,
                        "ai_explanation": ans.ai_explanation,
                        "primary_text_preview": preview,
                    }
                )
        if idx % 16 == 0 or idx == len(bundles):
            print(f"  Generated/verified {idx}/{len(bundles)} queries...", flush=True)

    llm_dev = getattr(llm, "loaded_device", None)
    llm_load_s = getattr(llm, "load_seconds", None)
    llm_ram_mb = getattr(llm, "peak_ram_mb", None)
    llm_vram_mb = getattr(llm, "peak_vram_mb", None)
    llm.unload()
    stage3_total_s = round(time.perf_counter() - t_s3, 2)

    post_hashes = collect_protected_checksums(paths)
    integrity_verified = pre_hashes == post_hashes

    dev_recs = [r for r in query_records if r.split == "dev"]
    test_recs = [r for r in query_records if r.split == "test"]

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation_provider": llm.provider_name,
        "generation_model": llm.model_name,
        "frozen_config": {
            "index_strategy": "mantra_atomic",
            "embedding_model": cfg.embeddings.baseline_model,
            "reranker_model": cfg.reranker.default_model,
            "rrf_k": cfg.retrieval.rrf_k,
            "semantic_weight": cfg.retrieval.semantic_weight,
            "bm25_weight": cfg.retrieval.bm25_weight,
            "top_n_candidates": cfg.reranker.top_n_candidates,
            "final_top_k": cfg.reranker.final_top_k,
            "abstention_min_rerank_score": cfg.retrieval.abstention_min_rerank_score,
            "max_new_tokens": max_new_tokens,
        },
        "hardware": asdict(hw_before),
        "telemetry": {
            "embedder_device": embedder_dev,
            "embedder_load_seconds": embedder_load_s,
            "stage1_retrieval_total_s": stage1_total_s,
            "reranker_device": rerank_dev,
            "reranker_load_seconds": rerank_load_s,
            "reranker_peak_ram_mb": rerank_ram_mb,
            "reranker_peak_vram_mb": rerank_vram_mb,
            "stage2_rerank_total_s": stage2_total_s,
            "llm_device": llm_dev,
            "llm_load_seconds": llm_load_s,
            "llm_peak_ram_mb": llm_ram_mb,
            "llm_peak_vram_mb": llm_vram_mb,
            "stage3_generation_total_s": stage3_total_s,
        },
        "integrity_verified": integrity_verified,
        "protected_sha256_before": pre_hashes,
        "protected_sha256_after": post_hashes,
        "splits": {
            "dev": summarize_phase3_records(dev_recs),
            "test": summarize_phase3_records(test_recs),
        },
        "overall": summarize_phase3_records(query_records),
        "dev_by_language": _group_breakdown(dev_recs, "language"),
        "dev_by_category": _group_breakdown(dev_recs, "category"),
        "test_by_language": _group_breakdown(test_recs, "language"),
        "test_by_category": _group_breakdown(test_recs, "category"),
        "sample_outputs": sample_outputs,
        "query_records": [asdict(r) for r in query_records],
    }

    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "phase3_rag_report.json"
    md_path = reports_dir / "phase3_rag_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    print(f"Saved Phase 3 reports to:\n  {json_path}\n  {md_path}")
    print(f"Protected artifact integrity verified: {integrity_verified}")
    assert integrity_verified, "Protected Phase 1/2/2.5 artifact SHA-256 changed unexpectedly!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

