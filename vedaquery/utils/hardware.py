"""Hardware, CUDA, and memory feasibility utilities."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass
from typing import Literal

import psutil

from vedaquery.core.exceptions import InsufficientMemoryError


@dataclass(frozen=True)
class HardwareSnapshot:
    python_version: str
    platform_name: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    gpu_total_vram_gb: float | None
    gpu_free_vram_gb: float | None


def inspect_hardware(path: str = ".") -> HardwareSnapshot:
    """Inspect live CPU, RAM, disk, PyTorch, and CUDA VRAM availability."""
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(path)

    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_total_vram_gb: float | None = None
    gpu_free_vram_gb: float | None = None

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available and torch.cuda.device_count() > 0:
            gpu_name = torch.cuda.get_device_name(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            gpu_free_vram_gb = round(free_bytes / 1e9, 2)
            gpu_total_vram_gb = round(total_bytes / 1e9, 2)
    except Exception:
        pass

    return HardwareSnapshot(
        python_version=platform.python_version(),
        platform_name=platform.platform(),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=os.cpu_count(),
        ram_total_gb=round(mem.total / 1e9, 2),
        ram_available_gb=round(mem.available / 1e9, 2),
        disk_free_gb=round(disk.free / 1e9, 2),
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        gpu_total_vram_gb=gpu_total_vram_gb,
        gpu_free_vram_gb=gpu_free_vram_gb,
    )


def select_compute_device(
    device_preference: Literal["auto", "cuda", "cpu"] = "auto",
    required_vram_gb: float = 0.5,
    required_ram_gb: float = 0.5,
) -> Literal["cuda", "cpu"]:
    """Choose CUDA or CPU safely while guaranteeing a working CPU fallback."""
    snap = inspect_hardware()

    if device_preference == "cpu":
        if snap.ram_available_gb < required_ram_gb:
            raise InsufficientMemoryError(
                f"Insufficient RAM ({snap.ram_available_gb:.2f} GB free < {required_ram_gb:.2f} GB required)."
            )
        return "cpu"

    if snap.cuda_available and (snap.gpu_free_vram_gb or 0.0) >= required_vram_gb:
        return "cuda"

    if device_preference == "cuda" and not snap.cuda_available:
        # Respect explicit fallback guarantee when CUDA is unavailable
        if snap.ram_available_gb >= required_ram_gb:
            return "cpu"
        raise InsufficientMemoryError(
            "CUDA requested but unavailable, and free RAM is insufficient for CPU fallback."
        )

    if snap.ram_available_gb < required_ram_gb:
        raise InsufficientMemoryError(
            f"Insufficient memory for model execution: RAM free={snap.ram_available_gb:.2f} GB, "
            f"VRAM free={snap.gpu_free_vram_gb or 0.0:.2f} GB."
        )
    return "cpu"


def check_model_feasibility(
    approx_ram_gb: float,
    approx_vram_gb: float,
    min_ram_headroom_gb: float = 1.0,
) -> tuple[bool, str, Literal["cuda", "cpu"]]:
    """Check whether loading/downloading a model is safe given current memory headroom."""
    snap = inspect_hardware()
    if snap.cuda_available and snap.gpu_free_vram_gb is not None:
        if snap.gpu_free_vram_gb >= approx_vram_gb + 0.4 and snap.ram_available_gb >= min_ram_headroom_gb:
            return (
                True,
                f"Feasible on CUDA ({snap.gpu_free_vram_gb:.2f} GB free VRAM, {snap.ram_available_gb:.2f} GB free RAM).",
                "cuda",
            )

    if snap.ram_available_gb >= approx_ram_gb + min_ram_headroom_gb:
        return (
            True,
            f"Feasible on CPU fallback ({snap.ram_available_gb:.2f} GB free RAM).",
            "cpu",
        )

    return (
        False,
        f"Insufficient memory: needs ~{approx_vram_gb:.1f} GB VRAM or ~{approx_ram_gb + min_ram_headroom_gb:.1f} GB RAM; "
        f"currently available VRAM={snap.gpu_free_vram_gb or 0.0:.2f} GB, RAM={snap.ram_available_gb:.2f} GB.",
        "cpu",
    )

