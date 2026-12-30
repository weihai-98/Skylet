"""Configurable GPU Physical VRAM Hard-Cap Guard for Skylet.

Supports any user-configured GPU VRAM budget (`SKYLET_HARD_VRAM_MIB` or `SKYLET_VRAM_LIMIT_GB`,
defaulting to `8,192.0 MiB` when unset, or `"auto"` for full physical card VRAM across
6GB / 8GB / 12GB / 16GB / 24GB / 32GB+ NVIDIA RTX 30 / 40 / 50 & Workstation/Server GPUs).

Enforces BOTH:
1. PyTorch CUDA Caching Allocator hard ceiling via `torch.cuda.set_per_process_memory_fraction`,
   accounting for non-PyTorch CUDA Driver Context + cuBLASLt/FlashInfer/CuTeDSL/Marlin memory.
2. Direct NVML physical `nvmlDeviceGetMemoryInfo` verification across all processes on the GPU.
"""
from __future__ import annotations

import os
import torch


DEFAULT_VRAM_LIMIT_MIB = 8192.0
HARD_VRAM_LIMIT_MIB = DEFAULT_VRAM_LIMIT_MIB  # Backward-compatible symbol


def get_nvml_used_and_total_mib(device_index: int = 0) -> tuple[float, float]:
    """Query physical GPU memory (used_mib, total_mib) via NVML for the active CUDA device."""
    try:
        import pynvml
        pynvml.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis and vis.split(",")[device_index].strip().isdigit():
            phys_idx = int(vis.split(",")[device_index].strip())
            h = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
        elif vis and vis.split(",")[device_index].strip().startswith("GPU-"):
            h = pynvml.nvmlDeviceGetHandleByUUID(vis.split(",")[device_index].strip())
        else:
            h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        return mem.used / (1024.0 * 1024.0), mem.total / (1024.0 * 1024.0)
    except Exception:
        free_b, tot_b = torch.cuda.mem_get_info(device_index)
        return (tot_b - free_b) / (1024.0 * 1024.0), tot_b / (1024.0 * 1024.0)


def resolve_configured_vram_limit_mib(
    explicit_limit_mib: float | None = None,
    device_index: int = 0,
) -> float:
    """Resolve user-configured VRAM limit in MiB (supports float, GB env, or 'auto')."""
    _, total_nvml_mib = get_nvml_used_and_total_mib(device_index)
    if explicit_limit_mib is not None and explicit_limit_mib > 0:
        return min(total_nvml_mib, float(explicit_limit_mib))
    gb_env = os.environ.get("SKYLET_VRAM_LIMIT_GB", "").strip()
    if gb_env and gb_env.lower() != "auto":
        return min(total_nvml_mib, float(gb_env) * 1024.0)
    mib_env = os.environ.get("SKYLET_HARD_VRAM_MIB", "").strip()
    if mib_env:
        if mib_env.lower() == "auto":
            return total_nvml_mib
        return min(total_nvml_mib, float(mib_env))
    return min(total_nvml_mib, DEFAULT_VRAM_LIMIT_MIB)


def apply_vram_quota(
    device_index: int = 0,
    hard_limit_mib: float | None = None,
    safety_margin_mib: float = 342.0,
) -> dict[str, float]:
    """Set PyTorch per-process memory fraction so physical NVML GPU memory stays <= `hard_limit_mib`."""
    torch.cuda.set_device(device_index)
    _ = torch.empty(1, device=f"cuda:{device_index}")
    torch.cuda.synchronize(device_index)

    eff_limit_mib = resolve_configured_vram_limit_mib(hard_limit_mib, device_index=device_index)
    used_now_mib, total_nvml_mib = get_nvml_used_and_total_mib(device_index)
    _, total_cuda_bytes = torch.cuda.mem_get_info(device_index)
    total_cuda_mib = total_cuda_bytes / (1024.0 * 1024.0)

    eff_safety_mib = max(128.0, safety_margin_mib, used_now_mib + 196.0)
    process_cap_mib = max(1024.0, eff_limit_mib - eff_safety_mib)
    fraction = min(1.0, process_cap_mib / total_cuda_mib)

    torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
    return {
        "hard_limit_mib": round(eff_limit_mib, 2),
        "nvml_used_at_init_mib": round(used_now_mib, 2),
        "effective_safety_margin_mib": round(eff_safety_mib, 2),
        "total_nvml_mib": round(total_nvml_mib, 2),
        "total_cuda_mib": round(total_cuda_mib, 2),
        "process_cap_mib": round(process_cap_mib, 2),
        "fraction": round(fraction, 6),
    }


def apply_strict_8gb_vram_quota(
    device_index: int = 0,
    hard_limit_mib: float | None = None,
    safety_margin_mib: float = 342.0,
) -> dict[str, float]:
    """Backward-compatible entry point (respects configurable `hard_limit_mib` / env)."""
    return apply_vram_quota(
        device_index=device_index,
        hard_limit_mib=hard_limit_mib,
        safety_margin_mib=safety_margin_mib,
    )


def assert_nvml_under_limit(
    stage: str = "",
    hard_limit_mib: float | None = None,
    device_index: int = 0,
) -> float:
    """Verify live NVML physical memory <= configured `hard_limit_mib`; raise RuntimeError if violated."""
    eff_limit_mib = resolve_configured_vram_limit_mib(hard_limit_mib, device_index=device_index)
    used_mib, _ = get_nvml_used_and_total_mib(device_index)
    if used_mib > eff_limit_mib:
        raise RuntimeError(
            f"[VRAM HARD-CAP VIOLATION at {stage}] NVML physical GPU memory "
            f"{used_mib:.2f} MiB exceeded configured limit {eff_limit_mib:.2f} MiB!"
        )
    return used_mib


def assert_nvml_under_8gb(stage: str = "", hard_limit_mib: float | None = None) -> float:
    """Backward-compatible assertion using configured VRAM cap (8,192 MiB by default)."""
    return assert_nvml_under_limit(stage=stage, hard_limit_mib=hard_limit_mib, device_index=0)
