"""Phase 0 environment, CUDA, memory, and dependency verification script."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vedaquery.core.config import load_config
from vedaquery.generation.base import HuggingFaceLocalProvider, OllamaProvider
from vedaquery.utils.hardware import check_model_feasibility, inspect_hardware, select_compute_device


CORE_MODULES = [
    "torch",
    "transformers",
    "accelerate",
    "sentence_transformers",
    "faiss",
    "rank_bm25",
    "streamlit",
    "plotly",
    "pytest",
    "lxml",
    "bs4",
    "indic_transliteration",
    "pymupdf",
    "fastapi",
    "uvicorn",
    "httpx",
    "pydantic",
    "yaml",
    "networkx",
    "pandas",
    "numpy",
    "psutil",
]


def main() -> int:
    config = load_config()
    snap = inspect_hardware()
    device = select_compute_device(config.hardware.device_preference)

    module_versions: dict[str, str] = {}
    missing_modules: list[str] = []
    for mod_name in CORE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            module_versions[mod_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            missing_modules.append(f"{mod_name}: {exc}")

    ollama = OllamaProvider(
        model_name=config.llm.providers.ollama.model_name,
        base_url=config.llm.providers.ollama.base_url,
    )
    hf_fallback = HuggingFaceLocalProvider(
        model_name=config.llm.providers.huggingface_local.model_name,
        local_files_only=config.llm.providers.huggingface_local.local_files_only,
    )

    ollama_ok, ollama_msg = ollama.is_available()
    hf_ok, hf_msg = hf_fallback.is_available()

    embedding_feasibility = {
        cand.name: check_model_feasibility(cand.approx_ram_gb, cand.approx_vram_gb)
        for cand in config.embeddings.sequential_lab_candidates
    }

    report = {
        "python_executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
        "hardware": {
            "python_version": snap.python_version,
            "cpu_physical_cores": snap.cpu_physical_cores,
            "cpu_logical_cores": snap.cpu_logical_cores,
            "ram_total_gb": snap.ram_total_gb,
            "ram_available_gb": snap.ram_available_gb,
            "disk_free_gb": snap.disk_free_gb,
            "torch_version": snap.torch_version,
            "cuda_available": snap.cuda_available,
            "cuda_version": snap.cuda_version,
            "gpu_name": snap.gpu_name,
            "gpu_total_vram_gb": snap.gpu_total_vram_gb,
            "gpu_free_vram_gb": snap.gpu_free_vram_gb,
            "selected_compute_device": device,
        },
        "providers": {
            "ollama": {"available": ollama_ok, "detail": ollama_msg},
            "huggingface_fallback": {"available": hf_ok, "detail": hf_msg},
        },
        "embedding_sequential_feasibility": {
            name: {"feasible": ok, "reason": reason, "device": dev}
            for name, (ok, reason, dev) in embedding_feasibility.items()
        },
        "installed_modules": module_versions,
        "missing_modules": missing_modules,
    }
    print(json.dumps(report, indent=2))
    return 1 if missing_modules else 0


if __name__ == "__main__":
    raise SystemExit(main())

