"""Dev-split retrieval, cross-encoder reranking, and abstention calibration script."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
import sys
import time

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, load_config
from vedaquery.evaluation.retrieval_metrics import (
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from vedaquery.evaluation.retrieval_schema import RetrievalEvalDataset
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.rag.pipeline import VedaQueryRAGPipeline
from vedaquery.retrieval.abstention import AbstentionThresholds, EvidenceAbstentionAssessor
from vedaquery.retrieval.hybrid import HybridRetriever
from vedaquery.retrieval.reranker import SequentialCrossEncoderReranker


def main() -> int:
    cfg = load_config()
    paths = cfg.paths.resolve(PROJECT_ROOT)
    eval_path = paths["eval_dir"] / "rigveda_retrieval_eval.json"
    dataset = RetrievalEvalDataset.model_validate(
        json.loads(eval_path.read_text(encoding="utf-8"))
    )
    dev_items = [it for it in dataset.items if it.split == "dev"]
    print(f"Tuning ONLY on dev split: {len(dev_items)} queries.")

    embedder = SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference=cfg.hardware.interactive_embedding_device,
        models_dir=paths["models_dir"],
        allow_download=False,
    )
    reranker = SequentialCrossEncoderReranker(
        model_name=cfg.reranker.default_model,
        device_preference="cuda",  # try CUDA sequentially when running alone for speed, or fallback CPU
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
    pipeline = VedaQueryRAGPipeline(config=cfg, retriever=retriever, reranker=reranker)

    # Compare RRF weights on dev: (0.5, 0.5) vs (0.35, 0.65)
    for sem_w, bm25_w in [(0.5, 0.5), (0.35, 0.65)]:
        retriever.semantic_weight = sem_w
        retriever.bm25_weight = bm25_w

        # Stage A: Retrieve candidates for all dev queries sequentially (embedder loaded once)
        t_ret0 = time.perf_counter()
        raw_bundles = []
        for item in dev_items:
            route = pipeline.metadata_router.route(item.query)
            if route.out_of_corpus_detected or route.zero_match_on_explicit_constraint:
                cands = []
            else:
                ret = retriever.retrieve(
                    item.query, mode="hybrid", top_k=20, candidate_k=40, deduplicate_mantras=True
                )
                routed = pipeline._fetch_chunks_by_canonical_ids(route.routed_canonical_ids, limit=16)
                cands = pipeline._merge_routed_and_hybrid_candidates(route, ret.results, routed, top_n=20)
            raw_bundles.append((item, route, cands))
        embedder.unload()
        ret_total_s = time.perf_counter() - t_ret0

        # Stage B: Rerank with cross-encoder sequentially (reranker loaded after embedder unloaded)
        t_rer0 = time.perf_counter()
        reranked_bundles = []
        for item, route, cands in raw_bundles:
            if not cands:
                reranked_bundles.append((item, route, cands, []))
                continue
            rres = reranker.rerank(item.query, cands, top_k=len(cands))
            final_rr = pipeline._apply_metadata_priority(route, rres.results, top_k=5)
            reranked_bundles.append((item, route, cands, final_rr))
        reranker.unload()
        rer_total_s = time.perf_counter() - t_rer0

        # Report retrieval metrics on dev answerable queries
        ans_r5, ans_r10, ans_mrr5, ans_ndcg5 = [], [], [], []
        for item, route, cands, final_rr in reranked_bundles:
            if item.should_abstain:
                continue
            groups5 = [[rc.retrieved.chunk.primary_canonical_id] for rc in final_rr]
            merged10 = list(
                dict.fromkeys(
                    [rc.retrieved.chunk.primary_canonical_id for rc in final_rr]
                    + [c.chunk.primary_canonical_id for c in cands]
                )
            )[:10]
            groups10 = [[cid] for cid in merged10]
            ans_r5.append(compute_recall_at_k(groups5, item.expected_references, 5) if groups5 else 0.0)
            ans_r10.append(compute_recall_at_k(groups10, item.expected_references, 10) if groups10 else 0.0)
            ans_mrr5.append(compute_reciprocal_rank(groups5, item.expected_references, 5) if groups5 else 0.0)
            ans_ndcg5.append(compute_ndcg_at_k(groups5, item.expected_references, 5) if groups5 else 0.0)

        print(
            f"\n[Weights sem={sem_w}, bm25={bm25_w}] "
            f"Ret={ret_total_s:.2f}s Rerank={rer_total_s:.2f}s | "
            f"R@5={mean(ans_r5):.4f} R@10={mean(ans_r10):.4f} "
            f"MRR@5={mean(ans_mrr5):.4f} nDCG@5={mean(ans_ndcg5):.4f}"
        )

        # Print per-query abstention signals on dev
        assessor = EvidenceAbstentionAssessor(AbstentionThresholds())
        tp = tn = fp = fn = 0
        for item, route, cands, final_rr in reranked_bundles:
            dec = assessor.assess(item.query, route, final_rr)
            if item.should_abstain and dec.should_abstain:
                tp += 1
            elif item.should_abstain and not dec.should_abstain:
                fn += 1
                print(f"  MISSED ABSTAIN {item.query_id}: {dec.signals}")
            elif not item.should_abstain and dec.should_abstain:
                fp += 1
                print(f"  FALSE ABSTAIN  {item.query_id}: {dec.reason} | {dec.signals}")
            else:
                tn += 1
        print(f"  Abstention Dev: TP={tp} TN={tn} FP={fp} FN={fn} (Acc={(tp+tn)/len(dev_items):.4f})")

        if sem_w == 0.35:
            # Show any dev misses in top5 for diagnosis
            for item, route, cands, final_rr in reranked_bundles:
                if item.should_abstain:
                    continue
                got5 = [rc.retrieved.chunk.primary_canonical_id for rc in final_rr]
                r5 = compute_recall_at_k([[g] for g in got5], item.expected_references, 5) if got5 else 0.0
                if r5 < 1.0:
                    print(
                        f"  Dev R@5={r5:.2f} {item.query_id} ({item.category}/{item.language}) "
                        f"route={route.routing_strategy} exp={item.expected_references} got={got5}"
                    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

