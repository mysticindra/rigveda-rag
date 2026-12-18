"""Phase 2 pipeline: multi-strategy chunking, FAISS + BM25 indexing, KG build, and benchmarks."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import psutil

from vedaquery.core.config import PROJECT_ROOT, VedaQueryConfig, load_config
from vedaquery.core.exceptions import VedaQueryError
from vedaquery.core.logging_utils import get_logger
from vedaquery.indexing.bm25_store import BM25Index
from vedaquery.indexing.chunk_store import ChunkSQLiteStore
from vedaquery.indexing.chunker import build_chunks_for_strategy, is_nc_sa_license
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.indexing.faiss_store import FaissVectorIndex
from vedaquery.indexing.schema import ChunkStrategy, CorpusChunk, IndexManifest
from vedaquery.kg.store import KnowledgeGraphStore, build_verified_knowledge_graph
from vedaquery.retrieval.hybrid import HybridRetriever, MetadataFilter, RetrievalMode
from vedaquery.utils.hardware import inspect_hardware

logger = get_logger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _encode_passages_bounded(
    embedder: SequentialEmbedder,
    passages: list[str],
    macro_batch_size: int = 2048,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode passages in bounded macro-batches so RAM/VRAM never spike on 38k+ padas."""
    embedder.load()
    proc = psutil.Process(os.getpid())
    peak_ram_mb = proc.memory_info().rss / 1e6
    peak_vram_mb: float | None = None
    total_encode_s = 0.0
    dim = embedder.embedding_dimension
    out = np.empty((len(passages), dim), dtype=np.float32)

    for start in range(0, len(passages), macro_batch_size):
        end = min(len(passages), start + macro_batch_size)
        sub_vecs, sub_stats = embedder.encode_passages(passages[start:end], show_progress_bar=False)
        out[start:end] = sub_vecs
        total_encode_s += sub_stats.encode_seconds
        peak_ram_mb = max(peak_ram_mb, sub_stats.peak_ram_mb, proc.memory_info().rss / 1e6)
        if sub_stats.peak_vram_mb is not None:
            peak_vram_mb = max(peak_vram_mb or 0.0, sub_stats.peak_vram_mb)
        if end % 8192 == 0 or end == len(passages):
            logger.info("Embedded %d / %d passages on %s.", end, len(passages), sub_stats.device_used)

    return out, {
        "device_used": embedder.device_used,
        "batch_size": embedder.batch_size,
        "dimensions": dim,
        "load_seconds": embedder.load_seconds,
        "encode_seconds": round(total_encode_s, 3),
        "chunks_per_second": round(len(passages) / max(1e-6, total_encode_s), 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
    }


def build_index_for_strategy(
    strategy: ChunkStrategy,
    corpus_db_path: Path,
    indices_dir: Path,
    cfg: VedaQueryConfig,
    embedder: SequentialEmbedder | None = None,
) -> IndexManifest:
    """Build chunks.db, BM25 index, FAISS index, and provenance manifest for one strategy."""
    strategy_dir = Path(indices_dir) / strategy
    strategy_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    peak_ram_mb = proc.memory_info().rss / 1e6

    # 1. Chunking (strictly read-only against corpus_db_path)
    t_ch0 = time.perf_counter()
    sources_map, chunks = build_chunks_for_strategy(
        db_path=corpus_db_path,
        strategy=strategy,
        sukta_window_size=cfg.chunking.sukta_window_size,
        sukta_window_stride=cfg.chunking.sukta_window_stride,
        max_dense_translation_chars=cfg.chunking.max_dense_translation_chars,
        include_full_layers=False,
    )
    chunks_db_path = strategy_dir / "chunks.db"
    chunk_store = ChunkSQLiteStore(chunks_db_path)
    chunk_store.write_chunks(chunks, sources_map)
    total_chunks, nc_sa_chunks, open_chunks = chunk_store.verify_alignment()
    chunking_s = round(time.perf_counter() - t_ch0, 3)
    peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / 1e6)

    # 2. BM25 lexical index
    t_bm0 = time.perf_counter()
    bm25_idx = BM25Index.build(chunks, strategy=strategy)
    bm25_path = strategy_dir / "bm25_index.pkl"
    bm25_idx.save(bm25_path)
    bm25_s = round(time.perf_counter() - t_bm0, 3)
    peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / 1e6)

    # 3. Baseline dense embedding (sequential & conservative batching)
    owns_embedder = embedder is None
    active_embedder = embedder or SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference=cfg.indexing.device_preference,
        batch_size=cfg.indexing.batch_size,
        normalize_embeddings=cfg.indexing.normalize_embeddings,
        models_dir=cfg.paths.resolve(PROJECT_ROOT)["models_dir"],
        allow_download=cfg.indexing.allow_download,
    )
    passages = [ch.search_text for ch in chunks]
    vectors, emb_stats = _encode_passages_bounded(active_embedder, passages)
    peak_ram_mb = max(peak_ram_mb, float(emb_stats["peak_ram_mb"]))
    if owns_embedder and cfg.indexing.sequential_unload:
        active_embedder.unload()

    # 4. FAISS index build + verification
    t_f0 = time.perf_counter()
    faiss_idx = FaissVectorIndex.build(
        vectors=vectors,
        expected_count=len(chunks),
        require_unit_norm=cfg.indexing.normalize_embeddings,
        metadata={
            "strategy": strategy,
            "embedding_model": cfg.embeddings.baseline_model,
            "dimensions": emb_stats["dimensions"],
            "vector_count": len(chunks),
        },
    )
    faiss_idx.verify_integrity(expected_count=len(chunks), expected_dim=int(emb_stats["dimensions"]))
    faiss_path = strategy_dir / "faiss.index"
    faiss_meta_path = strategy_dir / "faiss_meta.json"
    faiss_idx.save(faiss_path, meta_path=faiss_meta_path)
    faiss_s = round(time.perf_counter() - t_f0, 3)

    # Free dense vector matrix immediately after saving FAISS index
    del vectors
    del passages
    gc.collect()

    # 5. Per-layer licensing & redistribution manifest
    license_dist = Counter(lic for ch in chunks for lic in ch.license_names)
    used_source_ids = sorted({sid for ch in chunks for sid in ch.source_ids})
    sources_used = {
        sid: {
            "source_name": sources_map[sid].source_name,
            "edition": sources_map[sid].edition,
            "license_name": sources_map[sid].license_name,
            "attribution_text": sources_map[sid].attribution_text,
            "is_noncommercial_sharealike": str(is_nc_sa_license(sources_map[sid].license_name)).lower(),
        }
        for sid in used_source_ids
    }
    contains_nc_sa = nc_sa_chunks > 0
    notice = (
        "LOCAL RESEARCH ONLY: Contains CC BY-NC-SA 4.0 layers (e.g. VedaWeb Eichler/Padapatha/Griffith); "
        "do NOT redistribute packaged indices or derivatives outside NC-SA compliance."
        if contains_nc_sa
        else "Attributable open layers only (e.g. CC BY 4.0, Apache-2.0); retain full source attribution."
    )

    manifest = IndexManifest(
        strategy=strategy,
        embedding_model=cfg.embeddings.baseline_model,
        embedding_dimensions=int(emb_stats["dimensions"]),
        normalized_vectors=cfg.indexing.normalize_embeddings,
        chunk_count=total_chunks,
        vector_count=faiss_idx.ntotal,
        bm25_doc_count=bm25_idx.doc_count,
        device_used=str(emb_stats["device_used"]),
        batch_size=int(emb_stats["batch_size"]),
        build_seconds_chunking=chunking_s,
        build_seconds_embedding=float(emb_stats["encode_seconds"]),
        build_seconds_faiss=faiss_s,
        build_seconds_bm25=bm25_s,
        peak_ram_mb=round(peak_ram_mb, 2),
        peak_vram_mb=emb_stats["peak_vram_mb"],
        faiss_index_sha256=sha256_file(faiss_path),
        chunks_db_sha256=sha256_file(chunks_db_path),
        bm25_index_sha256=sha256_file(bm25_path),
        contains_nc_sa_content=contains_nc_sa,
        redistribution_notice=notice,
        license_distribution=dict(license_dist),
        sources_used=sources_used,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    manifest_path = strategy_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    provenance_path = strategy_dir / "provenance_manifest.json"
    provenance_path.write_text(
        json.dumps(
            {
                "strategy": strategy,
                "total_chunks": total_chunks,
                "nc_sa_chunks": nc_sa_chunks,
                "open_only_chunks": open_chunks,
                "contains_nc_sa_content": contains_nc_sa,
                "redistribution_notice": notice,
                "sources_used": sources_used,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    del chunks
    del bm25_idx
    del faiss_idx
    gc.collect()
    return manifest


def _benchmark_retrieval(
    indices_dir: Path,
    cfg: VedaQueryConfig,
) -> dict[str, Any]:
    """Measure real retrieval latency & memory across strategies and retrieval modes."""
    benchmark_queries = [
        ("Who is invoked as hotṛ priest of the sacrifice in RV 1.1.1?", "RV 1.1.1"),
        ("agním īḷe puróhitam", "RV 1.1.1"),
        ("अग्निमीळे पुरोहितं यज्ञस्य", "RV 1.1.1"),
        ("In the beginning there was neither non-existent nor existent creation", "RV 10.129.1"),
        ("Thousand-headed Purusha cosmic sacrifice", "RV 10.90.1"),
        ("Gayatri Savitr light enlightenment meditation", "RV 3.62.10"),
        ("Dawn Ushas shining daughter of heaven", "RV 1.48.1"),
        ("Soma purifying Pavamana", "RV 9.1.1"),
    ]

    shared_embedder = SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference=cfg.hardware.interactive_embedding_device,
        batch_size=16,
        normalize_embeddings=cfg.indexing.normalize_embeddings,
        models_dir=cfg.paths.resolve(PROJECT_ROOT)["models_dir"],
        allow_download=False,
    )
    shared_embedder.load()
    # Warm up one query encoding so model weights/caches reflect realistic steady-state query latency
    _ = shared_embedder.encode_queries(["Agni priest of the sacrifice"])

    results_by_strategy: dict[str, Any] = {}
    try:
        for strategy in cfg.chunking.strategies:
            s_dir = indices_dir / strategy
            retriever = HybridRetriever(
                index_dir=s_dir,
                embedder=shared_embedder,
                rrf_k=cfg.retrieval.rrf_k,
                semantic_weight=cfg.retrieval.semantic_weight,
                bm25_weight=cfg.retrieval.bm25_weight,
            )
            mode_metrics: dict[str, Any] = {}
            modes: tuple[RetrievalMode, ...] = ("semantic", "bm25", "hybrid")
            for mode in modes:
                latencies: list[float] = []
                sem_lats: list[float] = []
                bm_lats: list[float] = []
                top10_hits = 0
                for q_text, expected_cid in benchmark_queries:
                    resp = retriever.retrieve(q_text, mode=mode, top_k=10, candidate_k=40)
                    latencies.append(resp.latency_ms)
                    sem_lats.append(resp.semantic_latency_ms)
                    bm_lats.append(resp.bm25_latency_ms)
                    matched_cids = {cid for hit in resp.results for cid in hit.chunk.canonical_ids}
                    if expected_cid in matched_cids:
                        top10_hits += 1

                mode_metrics[mode] = {
                    "queries_run": len(benchmark_queries),
                    "mean_latency_ms": round(float(np.mean(latencies)), 2),
                    "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                    "min_latency_ms": round(float(np.min(latencies)), 2),
                    "max_latency_ms": round(float(np.max(latencies)), 2),
                    "mean_semantic_ms": round(float(np.mean(sem_lats)), 2),
                    "mean_bm25_ms": round(float(np.mean(bm_lats)), 2),
                    "smoke_recall_at_10": round(top10_hits / len(benchmark_queries), 3),
                }

            filtered_resp = retriever.retrieve(
                "sacrificial fire priest",
                mode="hybrid",
                top_k=5,
                metadata_filter=MetadataFilter(mandala=1, devata="agni"),
            )
            results_by_strategy[strategy] = {
                "modes": mode_metrics,
                "filtered_probe_count": len(filtered_resp.results),
                "filtered_probe_top1_ref": (
                    filtered_resp.results[0].chunk.source_reference if filtered_resp.results else None
                ),
            }
            del retriever
            gc.collect()
    finally:
        shared_embedder.unload()

    return results_by_strategy


def run_phase2_pipeline(
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all Phase 2 steps end-to-end and persist detailed reports without altering corpus DB."""
    cfg = load_config(config_path)
    resolved = cfg.paths.resolve(PROJECT_ROOT)
    corpus_db = resolved["sqlite_db_path"]
    kg_db = resolved["kg_db_path"]
    indices_dir = resolved["indices_dir"]
    reports_dir = resolved["reports_dir"]
    models_dir = resolved["models_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    corpus_sha_before = sha256_file(corpus_db)
    hw_before = inspect_hardware(str(PROJECT_ROOT))
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / 1e6, 2)

    # Check baseline model local disk footprint
    local_model_dir = models_dir / cfg.embeddings.baseline_model.replace("/", "--")
    model_files = [p for p in local_model_dir.rglob("*") if p.is_file()] if local_model_dir.exists() else []
    model_disk_mb = round(sum(p.stat().st_size for p in model_files) / 1e6, 2)

    t_all0 = time.perf_counter()
    manifests: dict[str, IndexManifest] = {}

    embedder = SequentialEmbedder(
        model_name=cfg.embeddings.baseline_model,
        device_preference=cfg.indexing.device_preference,
        batch_size=cfg.indexing.batch_size,
        normalize_embeddings=cfg.indexing.normalize_embeddings,
        models_dir=models_dir,
        allow_download=cfg.indexing.allow_download,
    )
    try:
        for strategy in cfg.chunking.strategies:
            logger.info("=== Building Phase 2 index for strategy: %s ===", strategy)
            manifests[strategy] = build_index_for_strategy(
                strategy=strategy,
                corpus_db_path=corpus_db,
                indices_dir=indices_dir,
                cfg=cfg,
                embedder=embedder,
            )
    finally:
        if cfg.indexing.sequential_unload:
            embedder.unload()

    # Build verified metadata-only Knowledge Graph
    t_kg0 = time.perf_counter()
    kg_stats = build_verified_knowledge_graph(
        corpus_db_path=corpus_db,
        kg_db_path=kg_db,
        include_dcs_lemmas=cfg.kg.include_dcs_lemmas,
    )
    kg_build_s = round(time.perf_counter() - t_kg0, 3)

    # Verify read-only KG queries work immediately
    kg_store = KnowledgeGraphStore(kg_db)
    kg_rv_1_1_1 = kg_store.get_mantra_entities("RV 1.1.1")

    # Measure retrieval latency benchmarks (query-time CPU model load + search)
    retrieval_benchmarks = _benchmark_retrieval(indices_dir, cfg)
    total_elapsed_s = round(time.perf_counter() - t_all0, 2)
    hw_after = inspect_hardware(str(PROJECT_ROOT))
    rss_end_mb = round(proc.memory_info().rss / 1e6, 2)
    corpus_sha_after = sha256_file(corpus_db)

    if corpus_sha_before != corpus_sha_after:
        raise VedaQueryError("Original corpus SQLite SHA256 changed during Phase 2!")

    index_sizes_mb: dict[str, dict[str, float]] = {}
    for strategy in cfg.chunking.strategies:
        s_dir = indices_dir / strategy
        index_sizes_mb[strategy] = {
            "chunks_db_mb": round((s_dir / "chunks.db").stat().st_size / 1e6, 2),
            "faiss_index_mb": round((s_dir / "faiss.index").stat().st_size / 1e6, 2),
            "bm25_index_mb": round((s_dir / "bm25_index.pkl").stat().st_size / 1e6, 2),
        }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pipeline_seconds": total_elapsed_s,
        "original_corpus_sha256_verified_unchanged": corpus_sha_before == corpus_sha_after,
        "original_corpus_sha256": corpus_sha_after,
        "hardware_before": asdict(hw_before),
        "hardware_after": asdict(hw_after),
        "process_rss_start_mb": rss_start_mb,
        "process_rss_end_mb": rss_end_mb,
        "baseline_model": {
            "model_id": cfg.embeddings.baseline_model,
            "local_dir": str(local_model_dir),
            "disk_size_mb": model_disk_mb,
            "other_models_downloaded": False,
            "ollama_installed": False,
        },
        "indices": {
            strategy: {
                **manifest.model_dump(),
                "disk_sizes_mb": index_sizes_mb[strategy],
            }
            for strategy, manifest in manifests.items()
        },
        "knowledge_graph": {
            "db_path": str(kg_db),
            "db_size_mb": round(kg_db.stat().st_size / 1e6, 2),
            "build_seconds": kg_build_s,
            "stats": kg_stats.model_dump(),
            "sample_rv_1_1_1_summary": {
                "rishi": [x["label"] for x in kg_rv_1_1_1["rishi"]],
                "devata": [x["label"] for x in kg_rv_1_1_1["devata"]],
                "chandas": kg_rv_1_1_1["chandas"]["label"] if kg_rv_1_1_1["chandas"] else None,
                "lemma_count": len(kg_rv_1_1_1["lemmas"]),
            },
        },
        "retrieval_benchmarks": retrieval_benchmarks,
    }

    json_path = reports_dir / "phase2_indexing_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# VedaQuery Phase 2 Indexing, Retrieval Prep & Knowledge Graph Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Total Pipeline Duration:** {total_elapsed_s:.2f} s",
        f"- **Original SQLite Corpus Unmodified (SHA-256 Verified):** `{corpus_sha_after}`",
        "",
        "## 1. Live Hardware & Model Footprint",
        f"- **CPU:** {hw_before.cpu_physical_cores} physical / {hw_before.cpu_logical_cores} logical cores",
        f"- **GPU:** {hw_before.gpu_name} (CUDA {hw_before.cuda_version}, Total VRAM {hw_before.gpu_total_vram_gb} GB)",
        f"- **RAM Available (Before -> After):** {hw_before.ram_available_gb} GB -> {hw_after.ram_available_gb} GB (of {hw_before.ram_total_gb} GB)",
        f"- **VRAM Free (Before -> After):** {hw_before.gpu_free_vram_gb} GB -> {hw_after.gpu_free_vram_gb} GB",
        f"- **Disk Free (Before -> After):** {hw_before.disk_free_gb} GB -> {hw_after.disk_free_gb} GB",
        f"- **Baseline Embedding Model:** `{cfg.embeddings.baseline_model}` ({model_disk_mb} MB on disk at `{local_model_dir}`)",
        "",
        "## 2. Multi-Strategy Index Statistics",
        "",
        "| Strategy | Chunks | FAISS Vectors | BM25 Docs | Device | Batch | Chunk (s) | Embed (s) | FAISS (s) | BM25 (s) | Peak RAM (MB) | Peak VRAM (MB) | Contains CC BY-NC-SA |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for strategy, manifest in manifests.items():
        md_lines.append(
            f"| `{strategy}` | {manifest.chunk_count:,} | {manifest.vector_count:,} | {manifest.bm25_doc_count:,} | "
            f"{manifest.device_used} | {manifest.batch_size} | {manifest.build_seconds_chunking:.2f} | "
            f"{manifest.build_seconds_embedding:.2f} | {manifest.build_seconds_faiss:.2f} | "
            f"{manifest.build_seconds_bm25:.2f} | {manifest.peak_ram_mb:.1f} | "
            f"{manifest.peak_vram_mb if manifest.peak_vram_mb is not None else 'N/A'} | "
            f"{manifest.contains_nc_sa_content} |"
        )

    md_lines.extend(["", "### Index Disk Artifacts", "", "| Strategy | chunks.db (MB) | faiss.index (MB) | bm25_index.pkl (MB) | Redistribution Policy |", "|---|---:|---:|---:|---|"])
    for strategy, manifest in manifests.items():
        sz = index_sizes_mb[strategy]
        pol = "local_only_nc_sa" if manifest.contains_nc_sa_content else "attributable_open"
        md_lines.append(
            f"| `{strategy}` | {sz['chunks_db_mb']:.2f} | {sz['faiss_index_mb']:.2f} | {sz['bm25_index_mb']:.2f} | `{pol}` |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Verified Metadata-Only Knowledge Graph",
            f"- **KG Database:** `{kg_db}` ({report['knowledge_graph']['db_size_mb']} MB, built in {kg_build_s:.2f} s)",
            f"- **Total Nodes:** {kg_stats.total_nodes:,}",
            f"- **Total Edges:** {kg_stats.total_edges:,}",
            f"- **Inferred Relationships Present:** `{kg_stats.inferred_relationships_present}`",
            "",
            "| Node Type | Count |",
            "|---|---:|",
        ]
    )
    for nt, cnt in sorted(kg_stats.nodes_by_type.items()):
        md_lines.append(f"| `{nt}` | {cnt:,} |")

    md_lines.extend(["", "| Edge Type | Count |", "|---|---:|"])
    for et, cnt in sorted(kg_stats.edges_by_type.items()):
        md_lines.append(f"| `{et}` | {cnt:,} |")

    md_lines.extend(
        [
            "",
            "## 4. Retrieval Latency Benchmark (Query-Time Interactive CPU Embedder, 8 Verified Probes)",
            "",
            "| Strategy | Mode | Mean (ms) | p95 (ms) | Min (ms) | Max (ms) | Mean Sem (ms) | Mean BM25 (ms) | Smoke Recall@10 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for strategy in cfg.chunking.strategies:
        for mode_name, stats_dict in retrieval_benchmarks[strategy]["modes"].items():
            md_lines.append(
                f"| `{strategy}` | `{mode_name}` | {stats_dict['mean_latency_ms']:.2f} | "
                f"{stats_dict['p95_latency_ms']:.2f} | {stats_dict['min_latency_ms']:.2f} | "
                f"{stats_dict['max_latency_ms']:.2f} | {stats_dict['mean_semantic_ms']:.2f} | "
                f"{stats_dict['mean_bm25_ms']:.2f} | {stats_dict['smoke_recall_at_10']:.3f} |"
            )

    md_path = reports_dir / "phase2_indexing_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Phase 2 indexing report saved to %s", md_path)
    return report

