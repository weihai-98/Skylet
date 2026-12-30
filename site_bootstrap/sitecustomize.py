"""Opt-in Process-Tree Bootstrap for Skylet's Heterogeneous vLLM Engine.

Placed on `PYTHONPATH` ONLY by Skylet server launchers (`SKYLET_ENABLE_PLUGIN=1`).
Ensures spawned `EngineCore` / `Worker` child processes install Skylet's physical VRAM
quota, physical CPU core affinity, and 5-ISA CPU MoE hooks before `vllm` initializes.
"""
import os

if os.environ.get("SKYLET_ENABLE_PLUGIN") == "1":
    from skylet.vllm_plugin.patch_engine import install_skylet_patches

    install_skylet_patches()
