"""FAISS vector index wrapper with strict dimension, normalization, and ID checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
import faiss

from vedaquery.core.exceptions import VedaQueryError


class FaissVectorIndex:
    """Exact cosine-similarity FAISS IndexFlatIP aligned 1-to-1 with `ChunkSQLiteStore` IDs."""

    def __init__(self, index: faiss.Index, metadata: dict[str, Any] | None = None) -> None:
        self.index = index
        self.metadata = metadata or {}

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    @property
    def dimension(self) -> int:
        return int(self.index.d)

    @classmethod
    def build(
        cls,
        vectors: np.ndarray,
        expected_count: int,
        require_unit_norm: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> "FaissVectorIndex":
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise VedaQueryError(f"Expected 2D embedding array, got shape {arr.shape}.")
        if arr.shape[0] != expected_count:
            raise VedaQueryError(
                f"Vector count mismatch: got {arr.shape[0]}, expected {expected_count}."
            )
        if not np.all(np.isfinite(arr)):
            raise VedaQueryError("Embedding matrix contains NaN or Inf values.")

        if require_unit_norm and arr.shape[0] > 0:
            norms = np.linalg.norm(arr, axis=1)
            min_norm = float(np.min(norms))
            max_norm = float(np.max(norms))
            if min_norm < 0.95 or max_norm > 1.05:
                raise VedaQueryError(
                    f"Vectors are not L2-normalized (min={min_norm:.4f}, max={max_norm:.4f})."
                )

        index = faiss.IndexFlatIP(int(arr.shape[1]))
        index.add(arr)
        if int(index.ntotal) != expected_count:
            raise VedaQueryError(
                f"FAISS ntotal mismatch after add: {index.ntotal} != {expected_count}."
            )
        return cls(index=index, metadata=metadata or {})

    def save(self, index_path: Path | str, meta_path: Path | str | None = None) -> Path:
        out_path = Path(index_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_path))
        if meta_path is not None:
            mp = Path(meta_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        index_path: Path | str,
        meta_path: Path | str | None = None,
    ) -> "FaissVectorIndex":
        in_path = Path(index_path)
        if not in_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {in_path}")
        index = faiss.read_index(str(in_path))
        meta: dict[str, Any] = {}
        if meta_path is not None and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        return cls(index=index, metadata=meta)

    def verify_integrity(self, expected_count: int, expected_dim: int) -> None:
        if self.ntotal != expected_count:
            raise VedaQueryError(
                f"FAISS vector count mismatch: {self.ntotal} != {expected_count}."
            )
        if self.dimension != expected_dim:
            raise VedaQueryError(
                f"FAISS dimension mismatch: {self.dimension} != {expected_dim}."
            )
        if self.ntotal > 0:
            probe_ids = sorted({0, self.ntotal // 2, self.ntotal - 1})
            for pid in probe_ids:
                vec = self.index.reconstruct(int(pid))
                if not np.all(np.isfinite(vec)):
                    raise VedaQueryError(f"Non-finite vector reconstructed at faiss_id={pid}.")

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        allowed_faiss_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or self.ntotal == 0:
            return []
        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise VedaQueryError(
                f"Query dimension mismatch: got {q.shape[1]}, expected {self.dimension}."
            )

        if allowed_faiss_ids is None:
            k = min(top_k, self.ntotal)
            scores, ids = self.index.search(q, k)
            return [
                (int(fid), float(score))
                for fid, score in zip(ids[0], scores[0])
                if int(fid) >= 0
            ]

        valid_allowed = sorted(i for i in allowed_faiss_ids if 0 <= i < self.ntotal)
        if not valid_allowed:
            return []

        # Exact dot-product over reconstructed subset for small filtered slices
        if len(valid_allowed) <= 4096 and hasattr(self.index, "reconstruct"):
            sub = np.vstack([self.index.reconstruct(int(i)) for i in valid_allowed]).astype(
                np.float32, copy=False
            )
            dots = sub @ q[0]
            k = min(top_k, len(valid_allowed))
            if len(dots) > k:
                top_local = np.argpartition(dots, -k)[-k:]
                ordered = top_local[np.argsort(dots[top_local])[::-1]]
            else:
                ordered = np.argsort(dots)[::-1]
            return [(int(valid_allowed[idx]), float(dots[idx])) for idx in ordered]

        # Filtered FAISS search via IDSelectorArray when supported
        try:
            selector = faiss.IDSelectorArray(np.asarray(valid_allowed, dtype=np.int64))
            params = faiss.SearchParameters(sel=selector)
            k = min(top_k, len(valid_allowed))
            scores, ids = self.index.search(q, k, params=params)
            return [
                (int(fid), float(score))
                for fid, score in zip(ids[0], scores[0])
                if int(fid) >= 0
            ]
        except Exception:
            oversample = min(self.ntotal, max(top_k * 20, 2000))
            scores, ids = self.index.search(q, oversample)
            allowed_set = set(valid_allowed)
            hits: list[tuple[int, float]] = []
            for fid, score in zip(ids[0], scores[0]):
                if int(fid) in allowed_set:
                    hits.append((int(fid), float(score)))
                    if len(hits) >= top_k:
                        break
            return hits

