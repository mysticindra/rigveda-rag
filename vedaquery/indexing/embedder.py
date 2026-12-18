"""Hardware-guarded, sequential sentence embedding wrapper for Phase 2 baseline indexing."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import time
from typing import Iterator, Literal

import numpy as np
import psutil

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT
from vedaquery.core.exceptions import InsufficientMemoryError, ProviderUnavailableError
from vedaquery.core.logging_utils import get_logger
from vedaquery.utils.hardware import check_model_feasibility, select_compute_device

logger = get_logger(__name__)


@dataclass(frozen=True)
class EmbeddingRunStats:
    model_name: str
    resolved_model_path: str
    device_used: str
    batch_size: int
    dimensions: int
    total_texts: int
    load_seconds: float
    encode_seconds: float
    chunks_per_second: float
    peak_ram_mb: float
    peak_vram_mb: float | None


def resolve_local_model_source(
    model_name: str,
    models_dir: Path | None = None,
    allow_download: bool = False,
) -> tuple[str, bool]:
    """Resolve workspace-local snapshot if present; block unapproved downloads by default."""
    base_dir = models_dir or (PROJECT_ROOT / "models")
    local_dir = base_dir / model_name.replace("/", "--")
    if local_dir.exists() and (local_dir / "config.json").exists():
        return str(local_dir), True

    if not allow_download:
        # Check standard HuggingFace cache offline without hitting network
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return model_name, True

    return model_name, False


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def format_passages_for_model(texts: list[str], model_name: str) -> list[str]:
    if _is_e5_model(model_name):
        return [t if t.startswith("passage: ") else f"passage: {t}" for t in texts]
    return texts


def format_queries_for_model(queries: list[str], model_name: str) -> list[str]:
    if _is_e5_model(model_name):
        return [q if q.startswith("query: ") else f"query: {q}" for q in queries]
    return queries


class SequentialEmbedder:
    """Sequential embedding loader with conservative batches and automatic CPU fallback."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device_preference: Literal["auto", "cuda", "cpu"] = "auto",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        approx_ram_gb: float = 0.6,
        approx_vram_gb: float = 0.5,
        models_dir: Path | None = None,
        allow_download: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device_preference = device_preference
        self.batch_size = max(1, batch_size)
        self.normalize_embeddings = normalize_embeddings
        self.approx_ram_gb = approx_ram_gb
        self.approx_vram_gb = approx_vram_gb
        self.models_dir = models_dir or (PROJECT_ROOT / "models")
        self.allow_download = allow_download

        self._model = None
        self.device_used: str = "cpu"
        self.resolved_source: str = model_name
        self.load_seconds: float = 0.0

    def load(self) -> None:
        if self._model is not None:
            return

        feasible, reason, recommended_device = check_model_feasibility(
            approx_ram_gb=self.approx_ram_gb,
            approx_vram_gb=self.approx_vram_gb,
        )
        if not feasible:
            raise InsufficientMemoryError(f"Pre-flight check blocked loading '{self.model_name}': {reason}")

        chosen_device = select_compute_device(
            device_preference=self.device_preference,
            required_vram_gb=self.approx_vram_gb + 0.4,
            required_ram_gb=self.approx_ram_gb + 0.5,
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

        from sentence_transformers import SentenceTransformer

        start = time.perf_counter()
        try:
            self._model = SentenceTransformer(
                source,
                device=chosen_device,
                local_files_only=local_only,
            )
        except Exception as exc:
            if local_only and not self.allow_download:
                raise ProviderUnavailableError(
                    f"Model '{self.model_name}' not available locally ({source}): {exc}"
                ) from exc
            if chosen_device == "cuda":
                logger.warning("CUDA load failed (%s); falling back cleanly to CPU.", exc)
                self.device_used = "cpu"
                self._model = SentenceTransformer(source, device="cpu", local_files_only=local_only)
            else:
                raise ProviderUnavailableError(f"Failed to load embedder '{self.model_name}': {exc}") from exc

        self.load_seconds = round(time.perf_counter() - start, 3)
        logger.info(
            "Loaded embedder '%s' from '%s' on device=%s in %.2fs.",
            self.model_name,
            self.resolved_source,
            self.device_used,
            self.load_seconds,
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
    def session(self) -> Iterator["SequentialEmbedder"]:
        self.load()
        try:
            yield self
        finally:
            self.unload()

    @property
    def embedding_dimension(self) -> int:
        if self._model is None:
            self.load()
        assert self._model is not None
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise ProviderUnavailableError(f"Model '{self.model_name}' reported None embedding dim.")
        return int(dim)

    def _encode_raw(self, formatted_texts: list[str], show_progress_bar: bool = False) -> tuple[np.ndarray, EmbeddingRunStats]:
        if not formatted_texts:
            raise ValueError("Cannot encode an empty list of texts.")
        if self._model is None:
            self.load()
        assert self._model is not None

        proc = psutil.Process(os.getpid())
        peak_ram_mb = proc.memory_info().rss / 1e6
        peak_vram_mb: float | None = None

        try:
            import torch

            if self.device_used == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        start = time.perf_counter()
        active_batch = self.batch_size
        try:
            vecs = self._model.encode(
                formatted_texts,
                batch_size=active_batch,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=show_progress_bar,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device_used == "cuda":
                logger.warning("CUDA OOM during batch encoding; falling back to CPU with batch_size=16.")
                self.unload()
                self.device_preference = "cpu"
                self.batch_size = min(16, self.batch_size)
                active_batch = self.batch_size
                self.load()
                assert self._model is not None
                vecs = self._model.encode(
                    formatted_texts,
                    batch_size=active_batch,
                    normalize_embeddings=self.normalize_embeddings,
                    convert_to_numpy=True,
                    show_progress_bar=show_progress_bar,
                )
            else:
                raise

        encode_seconds = max(1e-6, time.perf_counter() - start)
        arr = np.asarray(vecs, dtype=np.float32)

        peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / 1e6)
        try:
            import torch

            if self.device_used == "cuda" and torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        except Exception:
            pass

        stats = EmbeddingRunStats(
            model_name=self.model_name,
            resolved_model_path=self.resolved_source,
            device_used=self.device_used,
            batch_size=active_batch,
            dimensions=int(arr.shape[1]),
            total_texts=len(formatted_texts),
            load_seconds=self.load_seconds,
            encode_seconds=round(encode_seconds, 3),
            chunks_per_second=round(len(formatted_texts) / encode_seconds, 2),
            peak_ram_mb=round(peak_ram_mb, 2),
            peak_vram_mb=peak_vram_mb,
        )
        return arr, stats

    def encode_passages(
        self,
        passages: list[str],
        show_progress_bar: bool = False,
    ) -> tuple[np.ndarray, EmbeddingRunStats]:
        formatted = format_passages_for_model(passages, self.model_name)
        return self._encode_raw(formatted, show_progress_bar=show_progress_bar)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        formatted = format_queries_for_model(queries, self.model_name)
        vecs, _ = self._encode_raw(formatted, show_progress_bar=False)
        return vecs

