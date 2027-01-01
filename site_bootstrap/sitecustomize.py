"""Opt-in Process-Tree Bootstrap for Skylet's Heterogeneous vLLM Engine.

Placed on `PYTHONPATH` ONLY by Skylet server launchers (`SKYLET_ENABLE_PLUGIN=1`).
Ensures spawned `EngineCore` / `Worker` child processes install Skylet's physical VRAM
quota, physical CPU core affinity, and 5-ISA CPU MoE / Dense hooks before `vllm` initializes.
"""
import json
import os
from pathlib import Path
import sys


def _is_dense_target_pre_cuda() -> bool:
    """Pure-stdlib check (zero `torch` / CUDA import) for Dense VLM targets (`Qwen3VL` / `GUI-Owl-1.5`)."""
    explicit = os.environ.get("SKYLET_DENSE_OFFLOAD", "").strip().lower()
    if explicit in ("1", "true", "yes"):
        return True
    if explicit in ("0", "false", "no"):
        return False

    cands: list[str] = []
    for k in ("MODEL_DIR", "SKYLET_MODEL_DIR", "SKYLET_DENSE_MODEL_DIR"):
        v = os.environ.get(k, "").strip()
        if v:
            cands.append(v)
    for arg in sys.argv[1:]:
        if arg and not arg.startswith("-"):
            cands.append(arg)
        elif arg.startswith("--model="):
            cands.append(arg.split("=", 1)[1])

    for c in cands:
        cfg_p = Path(c) / "config.json"
        if not cfg_p.is_file():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        archs = cfg.get("architectures") or []
        mtype = str(cfg.get("model_type") or "").lower()
        if "Qwen4ExpForConditionalGeneration" in archs or mtype.startswith("qwen4"):
            return False
        if "Qwen3VLForConditionalGeneration" in archs or mtype in ("qwen3_vl", "qwen2_5_vl"):
            return True
    return False


if os.environ.get("SKYLET_ENABLE_PLUGIN") == "1":
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    if _is_dense_target_pre_cuda():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
        raw_vmib = os.environ.get("SKYLET_HARD_VRAM_MIB", "").strip()
        try:
            if raw_vmib and float(raw_vmib) <= 9216.0:
                os.environ.setdefault("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(32 * 1024 * 1024))
        except ValueError:
            pass
    from skylet.vllm_plugin.patch_engine import install_skylet_patches

    install_skylet_patches()
