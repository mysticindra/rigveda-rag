"""Model-independent LLM provider interfaces and local implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator

import httpx
import psutil

import vedaquery  # noqa: F401 - ensures faiss loads before torch on Windows
from vedaquery.core.config import PROJECT_ROOT, VedaQueryConfig
from vedaquery.core.exceptions import ProviderUnavailableError
from vedaquery.core.logging_utils import get_logger
from vedaquery.indexing.embedder import resolve_local_model_source
from vedaquery.utils.hardware import select_compute_device

logger = get_logger(__name__)


@dataclass(frozen=True)
class LLMGenerationRequest:
    system_prompt: str
    user_prompt: str
    temperature: float = 0.1
    max_tokens: int = 768
    stop_sequences: list[str] = field(default_factory=list)
    do_sample: bool | None = None


@dataclass(frozen=True)
class LLMGenerationResult:
    text: str
    provider_name: str
    model_name: str
    latency_ms: float
    raw_usage: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract model-independent interface for all LLM backends."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return whether this provider and target model can currently serve requests."""

    @abstractmethod
    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        """Generate grounded text given a system + user prompt."""

    def unload(self) -> None:
        """Release any locally held model weights/VRAM (no-op for remote/API backends)."""
        return None

    @contextmanager
    def session(self) -> Iterator[LLMProvider]:
        """Context manager ensuring local model weights are released after a batch."""
        try:
            yield self
        finally:
            self.unload()


class OllamaProvider(LLMProvider):
    """Ollama HTTP API provider (primary default: qwen3:4b)."""

    def __init__(
        self,
        model_name: str = "qwen3:4b",
        base_url: str = "http://localhost:11434",
        num_ctx: int = 6144,
        timeout_seconds: int = 120,
        keep_alive: str = "5m",
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive

    def is_available(self) -> tuple[bool, str]:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                if resp.status_code != 200:
                    return False, f"Ollama returned HTTP {resp.status_code}"
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(m == self.model_name or m.startswith(f"{self.model_name}:") for m in models):
                    return True, f"Ollama reachable with model '{self.model_name}'."
                return False, f"Ollama reachable, but model '{self.model_name}' is not pulled yet (available: {models})."
        except Exception as exc:
            return False, f"Ollama service not reachable at {self.base_url}: {exc}"

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        import time

        start = time.perf_counter()
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": request.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": request.max_tokens,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise ProviderUnavailableError(f"Ollama generation failed for '{self.model_name}': {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        message = data.get("message", {})
        return LLMGenerationResult(
            text=message.get("content", "").strip(),
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_ms=latency_ms,
            raw_usage={
                "eval_count": data.get("eval_count"),
                "prompt_eval_count": data.get("prompt_eval_count"),
            },
        )


def _detect_bnb_4bit(config_obj: Any) -> bool:
    """Return True if an AutoConfig carries a bitsandbytes 4-bit quantization specification."""
    qcfg = getattr(config_obj, "quantization_config", None)
    if qcfg is None:
        return False
    if isinstance(qcfg, dict):
        return (
            qcfg.get("quant_method") == "bitsandbytes"
            or bool(qcfg.get("load_in_4bit"))
        )
    return (
        getattr(qcfg, "quant_method", None) == "bitsandbytes"
        or bool(getattr(qcfg, "load_in_4bit", False))
    )


class HuggingFaceLocalProvider(LLMProvider):
    """Lightweight local Transformers provider supporting FP16 and bitsandbytes 4-bit models."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-1.5B-Instruct",
        device_preference: str = "auto",
        local_files_only: bool = True,
        models_dir: Path | None = None,
    ) -> None:
        self.provider_name = "huggingface_local"
        self.model_name = model_name
        self.device_preference = device_preference
        self.local_files_only = local_files_only
        self.models_dir = models_dir or (PROJECT_ROOT / "models")
        self.resolved_model_path: str = model_name
        self.quantization_mode: str = "fp16"
        self._tokenizer: Any = None
        self._model: Any = None
        self.loaded_device: str | None = None
        self.load_seconds: float | None = None
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float | None = None
        self._lock = threading.RLock()

    def _resolve_source(self) -> str:
        resolved, _ = resolve_local_model_source(
            self.model_name,
            models_dir=self.models_dir,
            allow_download=not self.local_files_only,
        )
        self.resolved_model_path = resolved
        return resolved

    def is_available(self) -> tuple[bool, str]:
        try:
            import torch
            from transformers import AutoConfig

            if self.local_files_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            resolved = self._resolve_source()
            cfg = AutoConfig.from_pretrained(resolved, local_files_only=self.local_files_only)
            if _detect_bnb_4bit(cfg):
                if not torch.cuda.is_available():
                    return False, f"4-bit quantized model '{self.model_name}' requires CUDA."
                import bitsandbytes  # noqa: F401
            return True, f"Local HuggingFace weights verified for '{self.model_name}' ({resolved})."
        except Exception as exc:
            return False, f"Model '{self.model_name}' not ready locally: {exc}"

    def _update_memory_telemetry(self, device: str) -> None:
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        self.peak_ram_mb = round(max(self.peak_ram_mb, rss_mb), 2)
        if device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    self.peak_vram_mb = round(max(self.peak_vram_mb or 0.0, vram_mb), 2)
            except Exception:
                pass

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

            if self.local_files_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")

            resolved = self._resolve_source()
            cfg = AutoConfig.from_pretrained(resolved, local_files_only=self.local_files_only)
            is_bnb_4bit = _detect_bnb_4bit(cfg)

            if is_bnb_4bit:
                if not torch.cuda.is_available():
                    raise ProviderUnavailableError(
                        f"4-bit quantized model '{self.model_name}' requires CUDA, which is unavailable."
                    )
                device = select_compute_device(
                    device_preference="cuda",
                    required_vram_gb=3.2,
                    required_ram_gb=2.0,
                )
                if device != "cuda":
                    raise ProviderUnavailableError(
                        f"4-bit quantized model '{self.model_name}' could not acquire CUDA."
                    )
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                tokenizer = AutoTokenizer.from_pretrained(
                    resolved, local_files_only=self.local_files_only
                )
                model = AutoModelForCausalLM.from_pretrained(
                    resolved,
                    local_files_only=self.local_files_only,
                    device_map={"": "cuda:0"},
                )
                self.quantization_mode = "bnb-4bit-nf4"
            else:
                device = select_compute_device(
                    device_preference=self.device_preference,  # type: ignore[arg-type]
                    required_vram_gb=3.2,
                    required_ram_gb=3.5,
                )
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                dtype = torch.float16 if device == "cuda" else torch.float32
                t0 = time.perf_counter()
                tokenizer = AutoTokenizer.from_pretrained(
                    resolved, local_files_only=self.local_files_only
                )
                model = AutoModelForCausalLM.from_pretrained(
                    resolved,
                    local_files_only=self.local_files_only,
                    dtype=dtype,
                ).to(device)
                self.quantization_mode = "float16" if device == "cuda" else "float32"

            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self.loaded_device = device
            self.load_seconds = round(time.perf_counter() - t0, 3)
            self._update_memory_telemetry(device)
            logger.info(
                "Loaded HF local model '%s' on %s (%s) in %.2fs (RAM=%.1f MB, VRAM=%s MB).",
                self.model_name,
                device,
                self.quantization_mode,
                self.load_seconds,
                self.peak_ram_mb,
                self.peak_vram_mb,
            )

    def unload(self) -> None:
        """Unload local model/tokenizer and free CPU RAM and CUDA VRAM."""
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            self.loaded_device = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def generate(self, request: LLMGenerationRequest) -> LLMGenerationResult:
        import torch

        with self._lock:
            self._ensure_loaded()
            model = self._model
            tokenizer = self._tokenizer
            loaded_device = self.loaded_device
            if model is None or tokenizer is None or loaded_device is None:
                raise ProviderUnavailableError(
                    f"Model/tokenizer for '{self.model_name}' became unavailable before generation."
                )

            start = time.perf_counter()
            messages = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            prompt_tokens = int(inputs["input_ids"].shape[1])

            should_sample = (
                request.do_sample
                if request.do_sample is not None
                else (request.temperature > 0.1)
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": request.max_tokens,
                "do_sample": should_sample,
            }
            if should_sample:
                gen_kwargs["temperature"] = max(request.temperature, 1e-5)
                gen_kwargs["top_p"] = 0.9
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)

            new_tokens = outputs[0][prompt_tokens:]
            completion_tokens = int(len(new_tokens))
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            for stop_seq in request.stop_sequences:
                if stop_seq and stop_seq in text:
                    text = text.split(stop_seq, 1)[0].strip()

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            self._update_memory_telemetry(loaded_device)
            return LLMGenerationResult(
                text=text,
                provider_name=self.provider_name,
                model_name=self.model_name,
                latency_ms=latency_ms,
                raw_usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "device": loaded_device,
                    "quantization": self.quantization_mode,
                    "resolved_model_path": self.resolved_model_path,
                    "load_seconds": self.load_seconds,
                    "peak_ram_mb": self.peak_ram_mb,
                    "peak_vram_mb": self.peak_vram_mb,
                    "do_sample": should_sample,
                },
            )


def create_llm_provider(
    config: VedaQueryConfig,
    provider_override: str | None = None,
    model_override: str | None = None,
    allow_fallback: bool = True,
) -> LLMProvider:
    """Instantiate a configured LLM provider with optional automatic fallback."""
    target = provider_override or config.llm.primary_provider
    provider = _build_provider(config, target, model_override)
    ok, reason = provider.is_available()
    if ok:
        return provider

    if allow_fallback and config.llm.fallback_provider and config.llm.fallback_provider != target:
        logger.warning("Primary provider '%s' unavailable (%s); trying fallback '%s'.", target, reason, config.llm.fallback_provider)
        fallback = _build_provider(config, config.llm.fallback_provider, None)
        fb_ok, fb_reason = fallback.is_available()
        if fb_ok:
            return fallback
        raise ProviderUnavailableError(
            f"Primary ({reason}) and fallback ({fb_reason}) LLM providers are unavailable."
        )

    raise ProviderUnavailableError(reason)


def _build_provider(
    config: VedaQueryConfig, provider_name: str, model_override: str | None
) -> LLMProvider:
    if provider_name == "ollama":
        cfg = config.llm.providers.ollama
        return OllamaProvider(
            model_name=model_override or cfg.model_name,
            base_url=cfg.base_url,
            num_ctx=cfg.num_ctx,
            timeout_seconds=cfg.timeout_seconds,
            keep_alive=cfg.keep_alive,
        )
    if provider_name == "huggingface_local":
        cfg = config.llm.providers.huggingface_local
        return HuggingFaceLocalProvider(
            model_name=model_override or cfg.model_name,
            device_preference=cfg.device,
            local_files_only=cfg.local_files_only,
            models_dir=config.paths.resolve()["models_dir"],
        )
    raise ProviderUnavailableError(f"Unknown LLM provider: '{provider_name}'")

