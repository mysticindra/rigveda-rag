"""Hybrid FAISS + BM25 retrieval preparation with Reciprocal Rank Fusion."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, Field

from vedaquery.core.exceptions import VedaQueryError
from vedaquery.indexing.bm25_store import BM25Index
from vedaquery.indexing.chunk_store import ChunkSQLiteStore
from vedaquery.indexing.embedder import SequentialEmbedder
from vedaquery.indexing.faiss_store import FaissVectorIndex
from vedaquery.indexing.schema import ChunkStrategy, CorpusChunk, IndexManifest

RetrievalMode = Literal["semantic", "bm25", "hybrid"]


class MetadataFilter(BaseModel):
    """Optional verified metadata constraints applied prior to scoring/fusion."""

    mandala: int | None = None
    canonical_id: str | None = None
    devata: str | None = None
    rishi: str | None = None
    chandas: str | None = None


class RetrievedChunk(BaseModel):
    """Retrieved chunk enriched with individual scores, ranks, and full provenance."""

    chunk: CorpusChunk
    score: float
    semantic_score: float | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_mode: RetrievalMode


class RetrievalResponse(BaseModel):
    """Structured retrieval preparation output with measured timing telemetry."""

    query: str
    strategy: ChunkStrategy
    mode: RetrievalMode
    latency_ms: float
    semantic_latency_ms: float = 0.0
    bm25_latency_ms: float = 0.0
    fusion_latency_ms: float = 0.0
    results: list[RetrievedChunk] = Field(default_factory=list)


def reciprocal_rank_fusion(
    semantic_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    rrf_k: int = 60,
    semantic_weight: float = 0.5,
    bm25_weight: float = 0.5,
) -> list[dict[str, float | int | None]]:
    """Fuse dense FAISS and lexical BM25 ranked `(faiss_id, score)` lists using weighted RRF."""
    if rrf_k <= 0:
        raise VedaQueryError(f"rrf_k must be > 0, got {rrf_k}.")

    sem_scores: dict[int, float] = {}
    sem_ranks: dict[int, int] = {}
    for rank, (fid, sc) in enumerate(semantic_hits, start=1):
        if fid not in sem_ranks:
            sem_ranks[fid] = rank
            sem_scores[fid] = float(sc)

    bm_scores: dict[int, float] = {}
    bm_ranks: dict[int, int] = {}
    for rank, (fid, sc) in enumerate(bm25_hits, start=1):
        if fid not in bm_ranks:
            bm_ranks[fid] = rank
            bm_scores[fid] = float(sc)

    fused: list[dict[str, float | int | None]] = []
    all_ids = set(sem_ranks.keys()) | set(bm_ranks.keys())
    for fid in all_ids:
        rrf_score = 0.0
        if fid in sem_ranks:
            rrf_score += semantic_weight * (1.0 / (rrf_k + sem_ranks[fid]))
        if fid in bm_ranks:
            rrf_score += bm25_weight * (1.0 / (rrf_k + bm_ranks[fid]))
        fused.append(
            {
                "faiss_id": fid,
                "score": rrf_score,
                "semantic_score": sem_scores.get(fid),
                "bm25_score": bm_scores.get(fid),
                "semantic_rank": sem_ranks.get(fid),
                "bm25_rank": bm_ranks.get(fid),
            }
        )

    fused.sort(key=lambda item: float(item["score"] or 0.0), reverse=True)
    return fused


def deduplicate_by_primary_mantra(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the highest-scoring chunk per distinct primary_canonical_id while preserving order."""
    seen: set[str] = set()
    unique_hits: list[RetrievedChunk] = []
    for hit in hits:
        cid = hit.chunk.primary_canonical_id
        if cid not in seen:
            seen.add(cid)
            unique_hits.append(hit)
    return unique_hits


class HybridRetriever:
    """Prepares candidate passage lists via semantic, BM25, or hybrid RRF retrieval."""

    def __init__(
        self,
        index_dir: Path | str,
        embedder: SequentialEmbedder | None = None,
        rrf_k: int = 60,
        semantic_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ) -> None:
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Index manifest not found: {manifest_path}")
        self.manifest = IndexManifest.model_validate(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        self.chunk_store = ChunkSQLiteStore(self.index_dir / "chunks.db")
        self.faiss_index = FaissVectorIndex.load(self.index_dir / "faiss.index")
        self.bm25_index = BM25Index.load(self.index_dir / "bm25_index.pkl")
        self._embedder = embedder
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight

        if self.faiss_index.ntotal != self.bm25_index.doc_count:
            raise VedaQueryError(
                f"FAISS/BM25 count mismatch in {self.index_dir}: "
                f"{self.faiss_index.ntotal} vs {self.bm25_index.doc_count}"
            )

    @property
    def embedder(self) -> SequentialEmbedder:
        if self._embedder is None:
            self._embedder = SequentialEmbedder(
                model_name=self.manifest.embedding_model,
                device_preference="cpu",
                allow_download=False,
            )
        return self._embedder

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 10,
        candidate_k: int = 40,
        metadata_filter: MetadataFilter | None = None,
        deduplicate_mantras: bool = False,
    ) -> RetrievalResponse:
        if not query or not query.strip():
            raise VedaQueryError("Retrieval query must be non-empty.")

        t_total_0 = time.perf_counter()
        allowed_ids: set[int] | None = None
        if metadata_filter is not None:
            allowed_ids = self.chunk_store.get_matching_faiss_ids(
                mandala=metadata_filter.mandala,
                canonical_id=metadata_filter.canonical_id,
                devata=metadata_filter.devata,
                rishi=metadata_filter.rishi,
                chandas=metadata_filter.chandas,
            )

        fetch_k = max(top_k, candidate_k)
        if deduplicate_mantras:
            fetch_k = max(fetch_k, top_k * 4)

        semantic_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[int, float]] = []
        sem_ms = 0.0
        bm25_ms = 0.0

        if mode in ("semantic", "hybrid"):
            t0 = time.perf_counter()
            q_vec = self.embedder.encode_queries([query])
            semantic_hits = self.faiss_index.search(
                q_vec, top_k=fetch_k, allowed_faiss_ids=allowed_ids
            )
            sem_ms = (time.perf_counter() - t0) * 1000.0

        if mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            bm25_hits = self.bm25_index.search(
                query, top_k=fetch_k, allowed_faiss_ids=allowed_ids
            )
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        t_fuse0 = time.perf_counter()
        if mode == "semantic":
            ranked = [
                {
                    "faiss_id": fid,
                    "score": sc,
                    "semantic_score": sc,
                    "bm25_score": None,
                    "semantic_rank": rank,
                    "bm25_rank": None,
                }
                for rank, (fid, sc) in enumerate(semantic_hits, start=1)
            ]
        elif mode == "bm25":
            ranked = [
                {
                    "faiss_id": fid,
                    "score": sc,
                    "semantic_score": None,
                    "bm25_score": sc,
                    "semantic_rank": None,
                    "bm25_rank": rank,
                }
                for rank, (fid, sc) in enumerate(bm25_hits, start=1)
            ]
        else:
            ranked = reciprocal_rank_fusion(
                semantic_hits=semantic_hits,
                bm25_hits=bm25_hits,
                rrf_k=self.rrf_k,
                semantic_weight=self.semantic_weight,
                bm25_weight=self.bm25_weight,
            )

        selected = ranked[:fetch_k]
        fid_list = [int(item["faiss_id"]) for item in selected if item["faiss_id"] is not None]
        chunk_map = self.chunk_store.get_by_faiss_ids(fid_list, include_full_layers=True)

        results: list[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()
        for item in selected:
            fid = int(item["faiss_id"])  # type: ignore[arg-type]
            chunk = chunk_map.get(fid)
            if chunk is None or chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(item["score"] or 0.0),
                    semantic_score=(
                        float(item["semantic_score"])
                        if item["semantic_score"] is not None
                        else None
                    ),
                    bm25_score=(
                        float(item["bm25_score"]) if item["bm25_score"] is not None else None
                    ),
                    semantic_rank=(
                        int(item["semantic_rank"]) if item["semantic_rank"] is not None else None
                    ),
                    bm25_rank=(
                        int(item["bm25_rank"]) if item["bm25_rank"] is not None else None
                    ),
                    retrieval_mode=mode,
                )
            )

        if deduplicate_mantras:
            results = deduplicate_by_primary_mantra(results)

        results = results[:top_k]
        fusion_ms = (time.perf_counter() - t_fuse0) * 1000.0
        total_ms = (time.perf_counter() - t_total_0) * 1000.0

        return RetrievalResponse(
            query=query,
            strategy=self.manifest.strategy,
            mode=mode,
            latency_ms=round(total_ms, 2),
            semantic_latency_ms=round(sem_ms, 2),
            bm25_latency_ms=round(bm25_ms, 2),
            fusion_latency_ms=round(fusion_ms, 2),
            results=results,
        )

