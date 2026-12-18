"""Sequential cross-encoder reranking with hardware guards and offline local weights."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import math
import time
from pathlib import Path
from typing import Iterator, Literal, Sequence

import psutil

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT
from vedaquery.core.exceptions import InsufficientMemoryError, ProviderUnavailableError
from vedaquery.core.logging_utils import get_logger
from vedaquery.indexing.embedder import resolve_local_model_source
from vedaquery.retrieval.hybrid import RetrievedChunk
from vedaquery.utils.hardware import check_model_feasibility, select_compute_device

logger = get_logger(__name__)


def sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid converting cross-encoder logits to (0, 1)."""
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def build_rerank_passage_text(retrieved: RetrievedChunk, max_chars: int = 1200) -> str:
    """Build compact passage text preserving Sanskrit, translations, and metadata for reranking."""
    c = retrieved.chunk
    meta_bits: list[str] = [c.primary_canonical_id]
    if c.devata:
        meta_bits.append(f"Devata: {', '.join(c.devata)}")
    if c.rishi:
        meta_bits.append(f"Rishi: {', '.join(c.rishi)}")
    if c.chandas:
        meta_bits.append(f"Chandas: {c.chandas}")
    header = " | ".join(meta_bits)

    parts = [header]
    if c.display_snippet:
        parts.append(c.display_snippet.strip())
    if c.search_text:
        parts.append(c.search_text.strip())
    elif c.lexical_text:
        parts.append(c.lexical_text.strip())

    joined = "\n".join(p for p in parts if p)
    return joined[:max_chars]


@dataclass(frozen=True)
class RerankedChunk:
    retrieved: RetrievedChunk
    rerank_logit: float
    rerank_score: float
    pre_rerank_rank: int
    post_rerank_rank: int


@dataclass(frozen=True)
class RerankResult:
    results: list[RerankedChunk]
    model_name: str
    device_used: str
    load_seconds: float
    rerank_latency_ms: float
    peak_ram_mb: float
    peak_vram_mb: float | None


class SequentialCrossEncoderReranker:
    """Hardware-guarded sequential cross-encoder reranker (default: mmarco-mMiniLMv2)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device_preference: Literal["auto", "cuda", "cpu"] = "cpu",
        batch_size: int = 16,
        max_length: int = 384,
        approx_ram_gb: float = 0.8,
        approx_vram_gb: float = 0.6,
        models_dir: Path | None = None,
        allow_download: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device_preference = device_preference
        self.batch_size = max(1, batch_size)
        self.max_length = max_length
        self.approx_ram_gb = approx_ram_gb
        self.approx_vram_gb = approx_vram_gb
        self.models_dir = models_dir or (PROJECT_ROOT / "models")
        self.allow_download = allow_download

        self._model = None
        self.device_used: str = "cpu"
        self.resolved_source: str = model_name
        self.load_seconds: float = 0.0
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float | None = None

    def _update_memory_telemetry(self) -> None:
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        self.peak_ram_mb = round(max(self.peak_ram_mb, rss_mb), 2)
        if self.device_used == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    self.peak_vram_mb = round(max(self.peak_vram_mb or 0.0, vram_mb), 2)
            except Exception:
                pass

    def load(self) -> None:
        if self._model is not None:
            return

        feasible, reason, recommended_device = check_model_feasibility(
            approx_ram_gb=self.approx_ram_gb,
            approx_vram_gb=self.approx_vram_gb,
        )
        if not feasible:
            raise InsufficientMemoryError(
                f"Pre-flight check blocked loading reranker '{self.model_name}': {reason}"
            )

        chosen_device = select_compute_device(
            device_preference=self.device_preference,
            required_vram_gb=self.approx_vram_gb + 0.3,
            required_ram_gb=self.approx_ram_gb + 0.4,
        )
        if chosen_device == "cuda" and recommended_device != "cuda":
            chosen_device = "cpu"

        source, local_only = resolve_local_model_source(
            self.model_name,
            models_dir=self.models_dir,
            allow_download=self.allow_download,
        )
        self.resolved_source = source
        self.device_used = chosen_device

        from sentence_transformers import CrossEncoder

        if chosen_device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        start = time.perf_counter()
        try:
            self._model = CrossEncoder(
                source,
                device=chosen_device,
                max_length=self.max_length,
                local_files_only=local_only,
            )
        except TypeError:
            self._model = CrossEncoder(
                source,
                device=chosen_device,
                max_length=self.max_length,
            )
        except Exception as exc:
            if local_only and not self.allow_download:
                raise ProviderUnavailableError(
                    f"Reranker '{self.model_name}' not available locally ({source}): {exc}"
                ) from exc
            if chosen_device == "cuda":
                logger.warning("Reranker CUDA load failed (%s); falling back cleanly to CPU.", exc)
                self.device_used = "cpu"
                self._model = CrossEncoder(
                    source,
                    device="cpu",
                    max_length=self.max_length,
                    local_files_only=local_only,
                )
            else:
                raise ProviderUnavailableError(
                    f"Failed to load reranker '{self.model_name}': {exc}"
                ) from exc

        self.load_seconds = round(time.perf_counter() - start, 3)
        self._update_memory_telemetry()
        logger.info(
            "Loaded reranker '%s' from '%s' on device=%s in %.2fs (RAM=%.1f MB, VRAM=%s MB).",
            self.model_name,
            self.resolved_source,
            self.device_used,
            self.load_seconds,
            self.peak_ram_mb,
            self.peak_vram_mb,
        )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @contextmanager
    def session(self) -> Iterator[SequentialCrossEncoderReranker]:
        self.load()
        try:
            yield self
        finally:
            self.unload()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score (query, passage) pairs and return raw cross-encoder logits."""
        if not pairs:
            return []
        self.load()
        assert self._model is not None
        raw = self._model.predict(
            list(pairs),
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        self._update_memory_telemetry()
        return [float(x) for x in raw]

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> RerankResult:
        """Rerank retrieved candidate chunks without mutating their underlying data."""
        if not candidates:
            return RerankResult(
                results=[],
                model_name=self.model_name,
                device_used=self.device_used,
                load_seconds=self.load_seconds,
                rerank_latency_ms=0.0,
                peak_ram_mb=self.peak_ram_mb,
                peak_vram_mb=self.peak_vram_mb,
            )

        t0 = time.perf_counter()
        passages = [build_rerank_passage_text(c) for c in candidates]
        pairs = [(query, p) for p in passages]
        logits = self.score_pairs(pairs)
        rerank_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        indexed = [
            (pre_rank, cand, float(logit), sigmoid(float(logit)))
            for pre_rank, (cand, logit) in enumerate(zip(candidates, logits), start=1)
        ]
        indexed.sort(key=lambda item: (-item[2], item[0]))

        selected = indexed[: max(1, top_k)]
        reranked = [
            RerankedChunk(
                retrieved=cand,
                rerank_logit=round(logit, 6),
                rerank_score=round(prob, 6),
                pre_rerank_rank=pre_rank,
                post_rerank_rank=post_rank,
            )
            for post_rank, (pre_rank, cand, logit, prob) in enumerate(selected, start=1)
        ]
        return RerankResult(
            results=reranked,
            model_name=self.model_name,
            device_used=self.device_used,
            load_seconds=self.load_seconds,
            rerank_latency_ms=rerank_ms,
            peak_ram_mb=self.peak_ram_mb,
            peak_vram_mb=self.peak_vram_mb,
        )
