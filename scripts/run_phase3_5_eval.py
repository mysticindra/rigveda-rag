"""Run Phase 3.5 comparative RAG evaluation: Qwen2-1.5B-Instruct vs quantized Qwen3-4B (4-bit NF4)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
from statistics import mean
import time
from typing import Any

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, VedaQueryConfig, load_config
from vedaquery.evaluation.phase3_evaluator import (
    Phase3QueryEvalRecord,
    build_query_eval_record,
    summarize_phase3_records,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalDataset, RetrievalEvalItem
from vedaquery.generation.base import HuggingFaceLocalProvider
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.rag.pipeline import RetrievalAndRerankBundle, VedaQueryRAGPipeline
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import HybridRetriever
from vedaquery.retrieval.reranker import SequentialCrossEncoderReranker
from vedaquery.utils.hardware import inspect_hardware
from scripts.run_phase3_eval import collect_protected_checksums

MODEL_A = "Qwen/Qwen2-1.5B-Instruct"
MODEL_B = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"


def _group_breakdown(
    records: list[Phase3QueryEvalRecord], attr: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Phase3QueryEvalRecord]] = defaultdict(list)
    for r in records:
        grouped[str(getattr(r, attr))].append(r)
    return {key: summarize_phase3_records(vals) for key, vals in sorted(grouped.items())}


def _evaluate_model_batch(
    model_name: str,
    cfg: VedaQueryConfig,
    pipeline: VedaQueryRAGPipeline,
    bundles: list[tuple[RetrievalEvalItem, RetrievalAndRerankBundle]],
    max_new_tokens: int,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Run strictly sequential generation & verification on identical retrieval bundles for one model."""
    print(f"\n=== Stage 3 Generation Batch: {model_name} ===", flush=True)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    provider = HuggingFaceLocalProvider(
        model_name=model_name,
        device_preference=cfg.llm.providers.huggingface_local.device,
        local_files_only=True,
        models_dir=paths["models_dir"],
    )
    ok, msg = provider.is_available()
    if not ok:
        raise RuntimeError(f"Candidate model unavailable: {msg}")
    pipeline.llm_provider = provider

    t_start = time.perf_counter()
    records: list[Phase3QueryEvalRecord] = []
    answer_samples: dict[str, dict[str, Any]] = {}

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
        records.append(rec)

        answer_samples[item.query_id] = {
            "query_id": item.query_id,
            "split": item.split,
            "category": item.category,
            "language": item.language,
            "query": item.query,
            "expected_references": list(item.expected_references),
            "should_abstain": item.should_abstain,
            "routing_strategy": ans.routing_strategy,
            "abstained": ans.abstained,
            "abstention_correct": rec.abstention_correct,
            "first_pass_cited": rec.first_pass_cited,
            "llm_post_retry_cited": rec.llm_post_retry_cited,
            "citation_compliance_enforced": ans.citation_compliance_enforced,
            "verified_citations": list(ans.citation_verification.verified_citations),
            "rejected_citations": list(ans.citation_verification.rejected_citations),
            "unverified_quote_warnings": list(ans.citation_verification.unverified_quote_warnings),
            "relationship_consistent": rec.relationship_consistent,
            "relationship_conflicts": rec.relationship_conflicts,
            "faithfulness_score": rec.faithfulness_score,
            "factual_score": rec.factual_score,
            "generation_ms": ans.latency_breakdown.generation_ms,
            "raw_ai_explanation": ans.raw_ai_explanation,
            "ai_explanation": ans.ai_explanation,
            "cited_sources": [s.canonical_id for s in ans.cited_sources],
            "metadata_pagination": (
                ans.metadata_pagination.model_dump() if ans.metadata_pagination else None
            ),
        }
        if idx % 16 == 0 or idx == len(bundles):
            print(f"  [{model_name}] Generated/verified {idx}/{len(bundles)} queries...", flush=True)

    telemetry = {
        "model_name": model_name,
        "resolved_model_path": provider.resolved_model_path,
        "device": provider.loaded_device,
        "quantization": provider.quantization_mode,
        "load_seconds": provider.load_seconds,
        "peak_ram_mb": provider.peak_ram_mb,
        "peak_vram_mb": provider.peak_vram_mb,
        "batch_total_seconds": round(time.perf_counter() - t_start, 2),
    }
    provider.unload()
    pipeline.llm_provider = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    dev_recs = [r for r in records if r.split == "dev"]
    test_recs = [r for r in records if r.split == "test"]
    return {
        "model_name": model_name,
        "telemetry": telemetry,
        "splits": {
            "dev": summarize_phase3_records(dev_recs),
            "test": summarize_phase3_records(test_recs),
        },
        "overall": summarize_phase3_records(records),
        "test_by_language": _group_breakdown(test_recs, "language"),
        "test_by_category": _group_breakdown(test_recs, "category"),
        "query_records": [asdict(r) for r in records],
        "answer_samples": answer_samples,
    }


def _run_edge_case_regression_suite(pipeline: VedaQueryRAGPipeline) -> dict[str, Any]:
    """Verify Phase 3.5 targeted edge-case fixes on non-benchmark adversarial & pagination checks."""
    out: dict[str, Any] = {}

    # 1. Longest-match Chandas resolution (Mahabrhati vs Brhati)
    maha_bundle = pipeline.retrieve_and_rerank("Which Rigveda mantras are composed in Mahabrhati chandas?")
    chandas_labels = [m.label for m in maha_bundle.route.matched_chandas]
    out["mahabrhati_vs_brhati"] = {
        "matched_chandas": chandas_labels,
        "total_matched_count": maha_bundle.route.total_matched_count,
        "passed": any("mahābṛhatī" in lbl.lower() or "mahabrhati" in lbl.lower() for lbl in chandas_labels)
        and not any(lbl.strip().lower() == "bṛhatī" for lbl in chandas_labels),
    }

    # 2. Multi-entity single-keyword non-Rigveda probes
    probes = [
        "How did Alexander the Great and Aristotle debate Indra about constitutional law?",
        "Did Gautama Buddha and Socrates discuss Agni sacrifice with Plato?",
        "What did Julius Caesar teach about quantum electrodynamics and Soma?",
    ]
    probe_results = []
    for q in probes:
        b = pipeline.retrieve_and_rerank(q)
        probe_results.append(
            {
                "query": q,
                "routing_strategy": b.route.routing_strategy,
                "abstained": b.abstention.should_abstain,
                "triggered_checks": b.abstention.triggered_checks,
            }
        )
    out["multi_entity_abstention_probes"] = {
        "all_abstained": all(p["abstained"] for p in probe_results),
        "cases": probe_results,
    }

    # 3. High-cardinality metadata pagination
    p1 = pipeline.retrieve_and_rerank(
        "Which Rigveda mantras are in Gayatri chandas?",
        metadata_offset=0,
        metadata_page_size=5,
    )
    p2 = pipeline.retrieve_and_rerank(
        "Which Rigveda mantras are in Gayatri chandas?",
        metadata_offset=5,
        metadata_page_size=5,
    )
    ids1 = [rc.retrieved.chunk.primary_canonical_id for rc in p1.reranked]
    ids2 = [rc.retrieved.chunk.primary_canonical_id for rc in p2.reranked]
    out["high_cardinality_pagination"] = {
        "page1_total_matched": p1.metadata_pagination.total_matched_count if p1.metadata_pagination else 0,
        "page1_ids": ids1,
        "page2_ids": ids2,
        "disjoint_pages": bool(ids1 and ids2 and set(ids1).isdisjoint(set(ids2))),
        "has_more_reported": bool(p1.metadata_pagination and p1.metadata_pagination.has_more),
    }
    return out


def _render_markdown(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    baseline = payload.get("phase3_frozen_baseline", {})
    res_a = payload["models"][MODEL_A]
    res_b = payload["models"][MODEL_B]

    tel_a = res_a["telemetry"]
    tel_b = res_b["telemetry"]
    da, ta, oa = res_a["splits"]["dev"], res_a["splits"]["test"], res_a["overall"]
    db, tb, ob = res_b["splits"]["dev"], res_b["splits"]["test"], res_b["overall"]

    b_test = baseline.get("splits", {}).get("test", {}) if baseline else {}

    lines = [
        "# VedaQuery Phase 3.5: Generation Quality Improvement & Comparative Model Evaluation",
        "",
        f"- **Generated (UTC):** {payload['generated_at_utc']}",
        f"- **Frozen Retrieval & Reranking:** `mantra_atomic` (`multilingual-e5-small` + BM25, 0.35/0.65) + `mmarco-mMiniLMv2-L12-H384-v1` (top_n=20 -> top_k=5)",
        f"- **Protected Artifact Integrity (Pre/Post):** `{'VERIFIED UNCHANGED' if payload['integrity_verified'] else 'MODIFIED!'}` ({len(payload['protected_sha256_after'])} files checked)",
        "",
        "> **Evaluation Method Caveat:** Automated faithfulness, citation-existence, citation-grounding, and Anukramani relationship checks measure surface grounding and database consistency only. **They do NOT claim or substitute for human-level Vedic scholarly or factual accuracy.**",
        "",
        "## 1. Hardware, Licensing & Memory Measurements",
        "",
        f"- **Machine:** {hw.get('gpu_name')} ({hw.get('gpu_total_vram_gb')} GB VRAM total / {hw.get('gpu_free_vram_gb')} GB free), {hw.get('ram_total_gb')} GB RAM ({hw.get('ram_available_gb')} GB free), Torch {hw.get('torch_version')} (CUDA {hw.get('cuda_version')})",
        "",
        "| Model | Source & License | Quantization / Precision | Device | Load Time (s) | Peak Process RAM (MB) | Peak CUDA VRAM (MB) | Mean Gen Latency (ms/query) | Batch Total (s) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| `{MODEL_A}` | HF Transformers (Apache-2.0) | `{tel_a['quantization']}` | `{tel_a['device']}` | {tel_a['load_seconds']} | {tel_a['peak_ram_mb']} | {tel_a['peak_vram_mb']} | {oa['latency_ms']['mean_generation_ms']:.1f} | {tel_a['batch_total_seconds']} |",
        f"| `{MODEL_B}` | Pre-quantized BNB 4-bit (Apache-2.0, 2.65 GB) | `{tel_b['quantization']}` | `{tel_b['device']}` | {tel_b['load_seconds']} | {tel_b['peak_ram_mb']} | {tel_b['peak_vram_mb']} | {ob['latency_ms']['mean_generation_ms']:.1f} | {tel_b['batch_total_seconds']} |",
        "",
        "## 2. Quantitative Comparative Benchmark (Dev n=32 & Held-Out Test n=32)",
        "",
        "All systems evaluated on identical 64 benchmark queries using the exact same upgraded Phase 3.5 retrieval, abstention, prompt, and verification harness:",
        "",
        "| Metric Dimension | Phase 3 Baseline Test (`Qwen2-1.5B`) | Phase 3.5 `Qwen2-1.5B` Dev / Test | Phase 3.5 `Qwen3-4B (4-bit)` Dev / Test | Combined (`Qwen2-1.5B` vs `Qwen3-4B`) |",
        "|---|---|---|---|---|",
        f"| Retrieval Recall@5 | {b_test.get('retrieval', {}).get('recall_at_5', 0):.4f} | {da['retrieval']['recall_at_5']:.4f} / {ta['retrieval']['recall_at_5']:.4f} | {db['retrieval']['recall_at_5']:.4f} / {tb['retrieval']['recall_at_5']:.4f} | {oa['retrieval']['recall_at_5']:.4f} vs {ob['retrieval']['recall_at_5']:.4f} |",
        f"| Abstention Accuracy | {b_test.get('abstention', {}).get('overall_accuracy', 0):.4f} | {da['abstention']['overall_accuracy']:.4f} / {ta['abstention']['overall_accuracy']:.4f} | {db['abstention']['overall_accuracy']:.4f} / {tb['abstention']['overall_accuracy']:.4f} | {oa['abstention']['overall_accuracy']:.4f} vs {ob['abstention']['overall_accuracy']:.4f} |",
        f"| Citation Presence (1st Pass LLM) | N/A | {da['generation_4d']['first_pass_citation_presence_rate']:.4f} / {ta['generation_4d']['first_pass_citation_presence_rate']:.4f} | {db['generation_4d']['first_pass_citation_presence_rate']:.4f} / {tb['generation_4d']['first_pass_citation_presence_rate']:.4f} | {oa['generation_4d']['first_pass_citation_presence_rate']:.4f} vs {ob['generation_4d']['first_pass_citation_presence_rate']:.4f} |",
        f"| Citation Presence (Post-Retry LLM) | {b_test.get('generation_4d', {}).get('citation_presence_rate', 0):.4f} | {da['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} / {ta['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} | {db['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} / {tb['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} | {oa['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} vs {ob['generation_4d']['llm_post_retry_citation_presence_rate']:.4f} |",
        f"| Citation Existence Rate | {b_test.get('generation_4d', {}).get('mean_citation_existence_rate', 0):.4f} | {da['generation_4d']['mean_citation_existence_rate']:.4f} / {ta['generation_4d']['mean_citation_existence_rate']:.4f} | {db['generation_4d']['mean_citation_existence_rate']:.4f} / {tb['generation_4d']['mean_citation_existence_rate']:.4f} | {oa['generation_4d']['mean_citation_existence_rate']:.4f} vs {ob['generation_4d']['mean_citation_existence_rate']:.4f} |",
        f"| Grounded-in-Retrieved Rate | {b_test.get('generation_4d', {}).get('mean_grounded_in_retrieved_rate', 0):.4f} | {da['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} / {ta['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} | {db['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} / {tb['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} | {oa['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} vs {ob['generation_4d']['mean_grounded_in_retrieved_rate']:.4f} |",
        f"| Anukramani Relationship Consistency | N/A | {da['generation_4d']['relationship_consistent_rate']:.4f} / {ta['generation_4d']['relationship_consistent_rate']:.4f} | {db['generation_4d']['relationship_consistent_rate']:.4f} / {tb['generation_4d']['relationship_consistent_rate']:.4f} | {oa['generation_4d']['relationship_consistent_rate']:.4f} vs {ob['generation_4d']['relationship_consistent_rate']:.4f} |",
        f"| Total Relationship Conflicts | N/A | {da['generation_4d']['total_relationship_conflicts']} / {ta['generation_4d']['total_relationship_conflicts']} | {db['generation_4d']['total_relationship_conflicts']} / {tb['generation_4d']['total_relationship_conflicts']} | {oa['generation_4d']['total_relationship_conflicts']} vs {ob['generation_4d']['total_relationship_conflicts']} |",
        f"| Rejected Citations (All Splits) | {baseline.get('overall', {}).get('generation_4d', {}).get('total_rejected_citations', 0)} | {oa['generation_4d']['total_rejected_citations']} total | {ob['generation_4d']['total_rejected_citations']} total | {oa['generation_4d']['total_rejected_citations']} vs {ob['generation_4d']['total_rejected_citations']} |",
        f"| Unverified Quote Warnings | {baseline.get('overall', {}).get('generation_4d', {}).get('total_unverified_quote_warnings', 0)} | {oa['generation_4d']['total_unverified_quote_warnings']} total | {ob['generation_4d']['total_unverified_quote_warnings']} total | {oa['generation_4d']['total_unverified_quote_warnings']} vs {ob['generation_4d']['total_unverified_quote_warnings']} |",
        f"| Grounding Overlap Score (Deterministic)* | {b_test.get('generation_4d', {}).get('mean_faithfulness_score', 0):.4f} | {da['generation_4d']['mean_faithfulness_score']:.4f} / {ta['generation_4d']['mean_faithfulness_score']:.4f} | {db['generation_4d']['mean_faithfulness_score']:.4f} / {tb['generation_4d']['mean_faithfulness_score']:.4f} | {oa['generation_4d']['mean_faithfulness_score']:.4f} vs {ob['generation_4d']['mean_faithfulness_score']:.4f} |",
        f"| Reference/Topic Alignment Score* | {b_test.get('generation_4d', {}).get('mean_factual_score', 0):.4f} | {da['generation_4d']['mean_factual_score']:.4f} / {ta['generation_4d']['mean_factual_score']:.4f} | {db['generation_4d']['mean_factual_score']:.4f} / {tb['generation_4d']['mean_factual_score']:.4f} | {oa['generation_4d']['mean_factual_score']:.4f} vs {ob['generation_4d']['mean_factual_score']:.4f} |",
        "",
        "*Note: Grounding Overlap & Reference Alignment are automated lexical heuristics and do NOT claim human scholarly correctness.*",
        "",
        "## 3. Targeted Phase 3.5 Regression & Edge-Case Verification",
        "",
    ]

    reg = payload["edge_case_regression"]
    lines.extend([
        f"- **Longest-Match Chandas (`Mahābṛhatī` vs `Bṛhatī`):** passed=`{reg['mahabrhati_vs_brhati']['passed']}`, matches=`{reg['mahabrhati_vs_brhati']['matched_chandas']}`, total=`{reg['mahabrhati_vs_brhati']['total_matched_count']}`",
        f"- **Multi-Entity Single-Keyword Non-Rigveda Abstention:** all_abstained=`{reg['multi_entity_abstention_probes']['all_abstained']}` ({len(reg['multi_entity_abstention_probes']['cases'])} probes)",
        f"- **High-Cardinality Metadata Pagination (`gāyatrī`):** total_matched=`{reg['high_cardinality_pagination']['page1_total_matched']}`, has_more=`{reg['high_cardinality_pagination']['has_more_reported']}`, disjoint_pages=`{reg['high_cardinality_pagination']['disjoint_pages']}` (`p1={reg['high_cardinality_pagination']['page1_ids']}`, `p2={reg['high_cardinality_pagination']['page2_ids']}`)",
        "",
        "## 4. Representative Side-by-Side Comparison & Failure Analysis",
        "",
    ])

    for comp in payload["side_by_side_examples"]:
        lines.append(f"### `{comp['query_id']}` ({comp['kind']}: {comp['split']} / {comp['category']})")
        lines.append(f"- **Query:** {comp['query']}")
        lines.append(f"- **Expected:** `{comp['expected_references']}` (should_abstain=`{comp['should_abstain']}`)")
        for mlabel, mkey in [("Qwen2-1.5B", MODEL_A), ("Qwen3-4B (4-bit)", MODEL_B)]:
            s = comp[mkey]
            lines.append(
                f"- **{mlabel}:** cited=`{s['verified_citations']}`, first_pass_cited=`{s['first_pass_cited']}`, "
                f"rel_ok=`{s['relationship_consistent']}`, gen_ms=`{s['generation_ms']}`\n  > {s['ai_explanation']}"
            )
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
    items = dataset.items
    print(f"Loaded {len(items)} queries ({sum(i.split=='dev' for i in items)} dev, {sum(i.split=='test' for i in items)} test).", flush=True)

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
        llm_provider=None,
        abstention_assessor=assessor,
    )

    # Edge-case regression checks first while embedder/reranker are warm
    edge_suite = _run_edge_case_regression_suite(pipeline)

    # Shared Stage 1 & Stage 2 across exact same 64 benchmark queries
    print("Stage 1/3: Running shared Metadata Routing + Hybrid Retrieval...", flush=True)
    stage1_data: list[tuple[RetrievalEvalItem, Any, list[Any], float, float]] = []
    for item in items:
        t0 = time.perf_counter()
        route = pipeline.metadata_router.route(item.query)
        routing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if route.out_of_corpus_detected or route.zero_match_on_explicit_constraint:
            cands = []
            ret_ms = 0.0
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
            ret_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        stage1_data.append((item, route, cands, routing_ms, ret_ms))
    embedder.unload()

    print("Stage 2/3: Running shared Cross-Encoder Reranking + Abstention...", flush=True)
    bundles: list[tuple[RetrievalEvalItem, RetrievalAndRerankBundle]] = []
    for item, route, cands, routing_ms, ret_ms in stage1_data:
        if cands:
            rr_res = reranker.rerank(item.query, cands, top_k=len(cands))
            final_rr = pipeline._apply_metadata_priority(
                route, rr_res.results, top_k=cfg.reranker.final_top_k
            )
            rr_ms = rr_res.rerank_latency_ms
        else:
            final_rr = []
            rr_ms = 0.0

        t_ab = time.perf_counter()
        ab_dec = pipeline.abstention_assessor.assess(item.query, route, final_rr)
        ab_ms = round((time.perf_counter() - t_ab) * 1000.0, 2)

        pagination = None
        if route.routing_strategy in ("metadata_kg_filter", "canonical_lookup") and route.routed_canonical_ids:
            from vedaquery.rag.schema import MetadataPaginationInfo

            routed_set = set(route.routed_canonical_ids)
            shown_routed = sum(1 for rc in final_rr if rc.retrieved.chunk.primary_canonical_id in routed_set)
            total_m = max(int(route.total_matched_count or 0), len(route.routed_canonical_ids))
            returned_cnt = shown_routed if shown_routed > 0 else min(cfg.reranker.final_top_k, total_m)
            rem = max(0, total_m - returned_cnt)
            pagination = MetadataPaginationInfo(
                total_matched_count=total_m,
                returned_count=returned_cnt,
                offset=0,
                page_size=cfg.reranker.final_top_k,
                has_more=rem > 0,
                remaining_count=rem,
                all_matched_canonical_ids=list(route.routed_canonical_ids),
            )

        bundle = RetrievalAndRerankBundle(
            query=item.query,
            route=route,
            candidates=cands,
            reranked=final_rr,
            abstention=ab_dec,
            routing_ms=routing_ms,
            retrieval_ms=ret_ms,
            rerank_ms=rr_ms,
            abstention_ms=ab_ms,
            memory_telemetry={},
            metadata_pagination=pagination,
        )
        bundles.append((item, bundle))

    rerank_tel = {
        "device": reranker.device_used,
        "load_seconds": reranker.load_seconds,
        "peak_ram_mb": reranker.peak_ram_mb,
        "peak_vram_mb": reranker.peak_vram_mb,
    }
    reranker.unload()

    max_new_tokens = 180
    res_a = _evaluate_model_batch(MODEL_A, cfg, pipeline, bundles, max_new_tokens, paths)
    res_b = _evaluate_model_batch(MODEL_B, cfg, pipeline, bundles, max_new_tokens, paths)

    # Select illustrative side-by-side successes and real failure/weakness cases
    samp_a = res_a["answer_samples"]
    samp_b = res_b["answer_samples"]
    target_ids: list[tuple[str, str]] = [
        ("test_fac_01", "success_or_grounded"),
        ("test_cha_01", "metadata_and_model_delta"),
        ("test_ins_01", "abstention"),
        ("dev_fac_03", "cross_script_hindi_query"),
    ]
    # Pick up to 2 concrete failure/weakness cases with actual conflicts or missed citations/expectations
    failure_picked = 0
    for qid, sa in samp_a.items():
        if qid in {t[0] for t in target_ids} or sa["should_abstain"]:
            continue
        sb = samp_b[qid]
        if (
            not sa["first_pass_cited"]
            or not sb["relationship_consistent"]
            or not sa["relationship_consistent"]
            or bool(sb["rejected_citations"])
            or bool(sa["rejected_citations"])
        ):
            target_ids.append((qid, "failure_or_weakness"))
            failure_picked += 1
            if failure_picked >= 2:
                break

    side_by_side = []
    for qid, kind in target_ids:
        if qid in samp_a and qid in samp_b:
            side_by_side.append(
                {
                    "query_id": qid,
                    "kind": kind,
                    "split": samp_a[qid]["split"],
                    "category": samp_a[qid]["category"],
                    "query": samp_a[qid]["query"],
                    "expected_references": samp_a[qid]["expected_references"],
                    "should_abstain": samp_a[qid]["should_abstain"],
                    MODEL_A: samp_a[qid],
                    MODEL_B: samp_b[qid],
                }
            )

    post_hashes = collect_protected_checksums(paths)
    integrity_verified = pre_hashes == post_hashes
    baseline_path = paths["reports_dir"] / "phase3_rag_report.json"
    baseline_json = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.exists()
        else {}
    )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": asdict(hw_before),
        "reranker_telemetry": rerank_tel,
        "integrity_verified": integrity_verified,
        "protected_sha256_before": pre_hashes,
        "protected_sha256_after": post_hashes,
        "phase3_frozen_baseline": {
            "generation_model": baseline_json.get("generation_model"),
            "splits": baseline_json.get("splits"),
            "overall": baseline_json.get("overall"),
        },
        "models": {
            MODEL_A: res_a,
            MODEL_B: res_b,
        },
        "edge_case_regression": edge_suite,
        "side_by_side_examples": side_by_side,
    }

    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_out = reports_dir / "phase3_5_comparative_report.json"
    md_out = reports_dir / "phase3_5_comparative_report.md"
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_out.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"\nSaved Phase 3.5 reports:\n  {json_out}\n  {md_out}", flush=True)
    assert integrity_verified, "Protected Phase 1/2/2.5 artifact SHA-256 changed!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
