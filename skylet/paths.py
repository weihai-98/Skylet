"""Environment-driven path resolution for Skylet (zero hardcoded host paths)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = REPO_ROOT / "skylet" / "protocol"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
AIM_TRAINER_HTML = BENCHMARKS_DIR / "aim_trainer" / "aim_trainer.html"


def default_model_root() -> Path:
    for key in ("SKYLET_MODEL_ROOT", "MODEL_ROOT"):
        val = os.environ.get(key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    sibling = REPO_ROOT.parent / "models"
    if sibling.is_dir():
        return sibling.resolve()
    return (REPO_ROOT / "models").resolve()


def default_cache_dir() -> Path:
    val = os.environ.get("SKYLET_CACHE_DIR", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return default_model_root() / ".cache"


def default_model_dir() -> Path:
    for key in ("SKYLET_MODEL_DIR", "MODEL_DIR"):
        val = os.environ.get(key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return default_model_root() / "Qwen4-35B-A3B-FP8"


GUI_OWL_1_5_SERIES_MODELS: tuple[str, ...] = (
    "GUI-Owl-1.5-2B-Instruct",
    "GUI-Owl-1.5-4B-Instruct",
    "GUI-Owl-1.5-8B-Instruct",
    "GUI-Owl-1.5-8B-Think",
    "GUI-Owl-1.5-32B-Instruct",
    "GUI-Owl-1.5-32B-Think",
)


def default_dense_model_dir() -> Path:
    for key in ("SKYLET_DENSE_MODEL_DIR", "SKYLET_MODEL_DIR", "MODEL_DIR"):
        val = os.environ.get(key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    root = default_model_root()
    for name in (
        "GUI-Owl-1.5-8B-Instruct",
        "GUI-Owl-1.5-8B-Think",
        "GUI-Owl-1.5-4B-Instruct",
        "GUI-Owl-1.5-2B-Instruct",
        "GUI-Owl-1.5-32B-Instruct",
        "GUI-Owl-1.5-32B-Think",
    ):
        cand = root / name
        if cand.is_dir():
            return cand.resolve()
    return root / "GUI-Owl-1.5-8B-Instruct"


def default_moe_dir(dtype: str = "int4") -> Path:
    val = os.environ.get("SKYLET_MOE_DIR", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    dt = dtype.strip().lower()
    root = default_model_root()
    if dt == "fp8":
        return root / "Qwen4-35B-A3B-Skylet-CPU-FP8"
    return root / "Qwen4-35B-A3B-Skylet-INT4"


def default_mtp_w4a16_cache() -> Path:
    val = os.environ.get("SKYLET_MTP_W4A16_CACHE", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return default_model_root() / "Qwen4-35B-A3B-Skylet-GPU-W4A16" / "mtp_w4a16_marlin.pt"


def resolve_livenet_so() -> Path:
    for key in ("SKYLET_LIVENET_LIB", "LIVENET"):
        val = os.environ.get(key, "").strip()
        if val and Path(val).expanduser().is_file():
            return Path(val).expanduser().resolve()
    candidates = [
        REPO_ROOT / ".target" / "release" / "liblivenet.so",
        default_cache_dir() / "livenet_target" / "release" / "liblivenet.so",
    ]
    if cargo_dir := os.environ.get("CARGO_TARGET_DIR", "").strip():
        candidates.insert(0, Path(cargo_dir).expanduser() / "release" / "liblivenet.so")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return candidates[0]
