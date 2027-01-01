#!/usr/bin/env python3
"""Skylet Command-Line Interface (`skylet`).

Subcommands:
  skylet doctor                Inspect CPU ISA, GPU execution track, DRAM & runtime dependencies
  skylet prepare-weights       Download Qwen4-35B-A3B-FP8 + Qwen3.8-27B tokenizer & pack edge MoE shards
  skylet serve                 Launch the full-duplex heterogeneous Skylet QUIC server
  skylet run "<instruction>"   Execute a live desktop instruction against a running Skylet server
  skylet demo check-desktop    Run a 5s zero-GPU Xvfb + QUIC loopback click verification
  skylet demo aim-trainer      Run the built-in 30-target Aim Trainer live demo
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from skylet import __version__
from skylet.paths import (
    AIM_TRAINER_HTML,
    PROTOCOL_DIR,
    REPO_ROOT,
    default_dense_model_dir,
    default_model_dir,
    default_model_root,
    default_moe_dir,
    default_mtp_w4a16_cache,
    resolve_livenet_so,
)


def _apply_resource_cli_overrides_to_env(args: argparse.Namespace, env: dict[str, str]) -> None:
    """Propagate user-specified `(VRAM, CPU cores, Compute threads, Host DRAM, ISA, GPU tier)` flags into `env`.
    When omitted, preserves existing `SKYLET_*` environment variables or defaults to `"auto"` (full machine hardware)."""
    if getattr(args, "hard_vram_mib", None) is not None:
        env["SKYLET_HARD_VRAM_MIB"] = str(args.hard_vram_mib).strip()
        env.pop("SKYLET_VRAM_LIMIT_GB", None)
    elif getattr(args, "vram_limit_gb", None) is not None:
        v_str = str(args.vram_limit_gb).strip()
        env["SKYLET_VRAM_LIMIT_GB"] = v_str
        if v_str.lower() in ("auto", "full", "max", "0", "0.0", "none", "unbounded"):
            env["SKYLET_HARD_VRAM_MIB"] = "auto"
        else:
            env["SKYLET_HARD_VRAM_MIB"] = str(round(float(v_str) * 1024.0, 1))

    if getattr(args, "max_cores", None) is not None:
        env["SKYLET_MAX_CORES"] = str(args.max_cores).strip()
    if getattr(args, "compute_threads", None) is not None:
        ct = str(args.compute_threads).strip()
        if ct and ct.lower() != "auto":
            env["SKYLET_COMPUTE_THREADS"] = ct
            env["SKYLET_MOE_THREADS"] = ct
        else:
            env.pop("SKYLET_COMPUTE_THREADS", None)
            env.pop("SKYLET_MOE_THREADS", None)
    if getattr(args, "host_mem_limit_gb", None) is not None:
        env["SKYLET_HOST_MEM_LIMIT_GB"] = str(args.host_mem_limit_gb).strip()
    if getattr(args, "force_cpu_isa", None) is not None:
        env["SKYLET_FORCE_CPU_ISA"] = str(args.force_cpu_isa).strip()
    if getattr(args, "force_gpu_tier", None) is not None:
        env["SKYLET_FORCE_GPU_TIER"] = str(args.force_gpu_tier).strip()


def _has_visible_nvidia_gpu_no_cuda_init() -> bool:
    """Check GPU presence via NVML without initializing a CUDA driver context in MainProcess."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if vis is not None and vis.strip() in ("", "-1", "none", "NoDevFiles"):
        return False
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        return Path("/dev/nvidiactl").exists()


def cmd_doctor(args: argparse.Namespace) -> int:
    from skylet.hw_capabilities import build_hardware_profile, discover_cpu_profile

    if getattr(args, "model", None):
        os.environ["SKYLET_MODEL_DIR"] = str(Path(args.model).expanduser().resolve())
    _apply_resource_cli_overrides_to_env(args, os.environ)

    report: dict = {
        "skylet_version": __version__,
        "repo_root": str(REPO_ROOT),
        "model_root": str(default_model_root()),
        "binaries": {
            "python": sys.executable,
            "Xvfb": shutil.which("Xvfb"),
            "ffmpeg": shutil.which("ffmpeg"),
            "cargo": shutil.which("cargo"),
            "liblivenet_so": str(resolve_livenet_so()) if resolve_livenet_so().is_file() else None,
        },
    }

    # Check PyTorch & compiled 5-ISA C++20 MoE + Dense kernels
    prof = None
    cpu_prof_only = None
    try:
        import torch

        has_gpu = _has_visible_nvidia_gpu_no_cuda_init() or torch.cuda.is_available()
        report["pytorch"] = {"version": torch.__version__, "cuda_available": has_gpu}
        if has_gpu:
            prof = build_hardware_profile(0)
            report["hardware_profile"] = prof.to_dict()
        else:
            cpu_prof_only = discover_cpu_profile()
            report["cpu_profile"] = cpu_prof_only.__dict__
    except Exception as exc:
        report["hardware_probe_error"] = str(exc)

    eff_force_isa = (
        prof.cpu.effective_isa
        if prof is not None
        else (cpu_prof_only.effective_isa if cpu_prof_only is not None else os.environ.get("SKYLET_FORCE_CPU_ISA", "auto"))
    )
    allowed_core0 = sorted(os.sched_getaffinity(0))[0]
    cpp_isa = None
    cpp_err = None
    try:
        from skylet import skylet_moe_ext

        eng = skylet_moe_ext.SkyletMoEEngine(num_layers=1, num_experts=16, core_ids=[allowed_core0], force_isa=eff_force_isa)
        cpp_isa = eng.active_isa()
    except Exception as exc:
        cpp_err = str(exc)
    report["cpp_5isa_kernel"] = {"loaded": cpp_isa is not None, "active_isa": cpp_isa, "error": cpp_err}

    dense_isa = None
    dense_err = None
    try:
        from skylet import skylet_dense_ext

        d_eng = skylet_dense_ext.SkyletDenseEngine(
            max_mlp_slots=1,
            max_linear_slots=1,
            core_ids=[allowed_core0],
            force_isa=eff_force_isa,
        )
        dense_isa = d_eng.active_isa()
    except Exception as exc:
        dense_err = str(exc)
    report["cpp_dense_kernel"] = {"loaded": dense_isa is not None, "active_isa": dense_isa, "error": dense_err}

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("=" * 78)
    print(f"  Skylet v{__version__} — Multi-Hardware & Resource Quota Diagnostic (`skylet doctor`)")
    print("=" * 78)
    print(f"  Repo Root        : {report['repo_root']}")
    print(f"  Model Root       : {report['model_root']}")
    print(f"  Python           : {sys.executable.split()[0]} ({sys.version.split()[0]})")
    print(f"  C++20 5-ISA MoE  : {'OK (active_isa=' + cpp_isa + ', 0 SIGILL)' if cpp_isa else 'NOT BUILT (' + str(cpp_err) + ')'}")
    print(f"  C++20 5-ISA Dense: {'OK (active_isa=' + dense_isa + ', 0 SIGILL)' if dense_isa else 'NOT BUILT (' + str(dense_err) + ')'}")
    livenet_ok = report["binaries"]["liblivenet_so"]
    print(f"  QUIC Transport   : {'OK (' + livenet_ok + ')' if livenet_ok else 'MISSING (run bash scripts/install.sh)'}")
    print(f"  Xvfb / ffmpeg    : Xvfb={report['binaries']['Xvfb'] or 'MISSING'} | ffmpeg={report['binaries']['ffmpeg'] or 'MISSING'}")

    if prof is not None:
        dp = prof.dense_plan
        print("-" * 78)
        print(f"  Detected GPU     : {prof.gpu.name} (SM{prof.gpu.sm_arch}, {prof.gpu.physical_total_vram_mib / 1024:.2f} GiB physical)")
        print(f"  GPU VRAM Limit   : <= {prof.gpu.configured_vram_limit_mib / 1024:.2f} GiB ({prof.gpu.configured_vram_limit_mib:.0f} MiB) -> `{prof.gpu.effective_tier}`")
        print(f"  Detected CPU     : {prof.cpu.brand} ({prof.cpu.allowed_physical_cores} physical cores, `{prof.cpu.topology_kind}`)")
        print(f"  CPU Core Limit   : <= {prof.cpu.configured_max_cores} cores ({prof.cpu.moe_threads} Compute + {prof.cpu.runtime_threads} Runtime) -> `{prof.cpu.effective_isa}`")
        print(f"  Host DRAM Limit  : <= {prof.cpu.configured_host_mem_limit_gib:.1f} / {prof.cpu.host_total_ram_gib:.1f} GiB ({prof.cpu.effective_mem_bw_gbs:.1f} GB/s `{prof.cpu.mem_bw_tier}`)")
        print(f"  35B MoE Plan     : Dense=`{prof.plan.gpu_dense_mode}` | CPU_MoE=`{prof.plan.moe_dtype}` | KV=`{prof.plan.kv_cache_dtype}` | PLE=`{prof.plan.ple_offload_mode}` | MTP-k={prof.plan.recommended_mtp_k} | HotExp={prof.plan.gpu_hot_experts_per_layer}/L")
        print(
            f"  Dense VLM Plan   : Model=`{dp.model_name}` ({dp.num_layers}L, H={dp.hidden_size}, I={dp.intermediate_size}) | "
            f"Kernel=`{dp.gpu_linear_kernel}` | KV=`{dp.kv_cache_dtype}` ({dp.kv_cache_memory_bytes / (1024**2):.0f} MiB, max_len={dp.recommended_max_model_len}) | "
            f"EstRes={dp.est_resident_attn_layers}/{dp.num_layers} Attn, {dp.est_resident_mlp_layers}/{dp.num_layers} MLP | "
            f"CoopSplit={dp.coop_split_ratio:.4f} | Spec=`{dp.recommended_spec_method}:{dp.recommended_spec_tokens}` | DRAM=`{dp.host_dram_tier}` (StreamFP8={dp.stream_fp8_on_load})"
        )
    elif "cpu_profile" in report:
        cp = report["cpu_profile"]
        print("-" * 78)
        print(f"  Detected CPU     : {cp['brand']} ({cp['allowed_physical_cores']} physical cores, cap <= {cp['configured_max_cores']}C, ISA=`{cp['effective_isa']}`)")
        print(f"  Host DRAM Limit  : <= {cp['configured_host_mem_limit_gib']:.1f} / {cp['host_total_ram_gib']:.1f} GiB")
        print("  Detected GPU     : No active CUDA GPU visible on this node (CPU-only diagnostic mode)")
    print("=" * 78)
    return 0


def cmd_prepare_weights(args: argparse.Namespace) -> int:
    script = REPO_ROOT / "scripts" / "prepare_models.py"
    cmd = [sys.executable, "-B", str(script), *args.extra]
    return subprocess.call(cmd)


def cmd_serve(args: argparse.Namespace) -> int:
    from skylet.hw_capabilities import build_hardware_profile

    model_dir = Path(args.model).expanduser().resolve() if args.model else default_model_dir()
    moe_dtype = args.moe_dtype.lower()
    moe_dir = Path(args.moe_dir).expanduser().resolve() if args.moe_dir else default_moe_dir("fp8" if moe_dtype == "fp8" else "int4")

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SKYLET_ENABLE_PLUGIN"] = "1"
    env["SKYLET_MOE_DIR"] = str(moe_dir)
    env["MODEL_DIR"] = str(model_dir)
    env["LIVENET"] = str(resolve_livenet_so())
    env["LIVE_PORT"] = str(args.port)
    if moe_dtype in ("int4", "fp8"):
        env["SKYLET_MOE_DTYPE"] = moe_dtype
    _apply_resource_cli_overrides_to_env(args, env)
    env.setdefault("SKYLET_VRAM_LIMIT_GB", "auto")
    env.setdefault("SKYLET_MAX_CORES", "auto")
    env.setdefault("SKYLET_HOST_MEM_LIMIT_GB", "auto")

    # Pre-seed environment so build_hardware_profile reflects user flags, and enforce physical core cap before spawn
    os.environ.update({k: v for k, v in env.items() if k.startswith("SKYLET_")})
    prof = build_hardware_profile(0)
    try:
        from skylet.numa_guard import select_core_partition

        part = select_core_partition()
        os.sched_setaffinity(0, set(part.all_cores))
    except Exception:
        pass

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "go").write_text("1", encoding="utf-8")

    py_path_parts = [str(REPO_ROOT / "site_bootstrap"), str(REPO_ROOT), str(PROTOCOL_DIR)]
    if existing_pp := env.get("PYTHONPATH", ""):
        py_path_parts.append(existing_pp)
    env["PYTHONPATH"] = ":".join(py_path_parts)

    engram_json = '{"disk_offload":true}' if prof.plan.ple_offload_mode == "disk_pagecache" else '{"cpu_offload":true}'
    vllm_args = [
        "--model", str(model_dir),
        "--trust-remote-code",
        "--limit-mm-per-prompt", '{"image":256}',
        "--max-model-len", str(args.max_model_len or prof.plan.recommended_max_model_len),
        "--kv-cache-dtype", prof.plan.kv_cache_dtype,
        "--attention-config.indexer_kv_dtype", prof.plan.indexer_kv_dtype,
        "--tokenizer-mode", "hf",
        "--max-num-seqs", "1",
        "--max-num-batched-tokens", "2048",
        "--encoder-cache-size", "8192",
        "--mm-processor-kwargs", '{"max_pixels":1048576}',
        "--prefix-match-unit", "64",
        "--engram-config", engram_json,
        "--mm-encoder-attn-backend", "FLASHINFER",
        "--kv-cache-memory", str(prof.plan.kv_cache_memory_bytes),
        "--compilation-config", '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}',
    ]
    mtp_k = args.mtp_k if args.mtp_k is not None else prof.plan.recommended_mtp_k
    if mtp_k > 0:
        vllm_args += [
            "--speculative-config",
            json.dumps({"method": "mtp", "num_speculative_tokens": mtp_k}),
        ]

    cmd = [sys.executable, "-B", str(REPO_ROOT / "skylet" / "runtime" / "server.py"), str(run_dir), *vllm_args, *args.vllm_extra]
    print(f"[Skylet] Starting server on UDP/QUIC port {args.port} (tier={prof.gpu.effective_tier}, isa={prof.cpu.effective_isa}, moe={prof.plan.moe_dtype}) ...")
    return subprocess.call(cmd, env=env)


def cmd_serve_openai(args: argparse.Namespace) -> int:
    """Launch Skylet's OpenAI-compatible HTTP server (`vllm serve`) for Dense VLMs
    (e.g. GUI-Owl-1.5-8B-Instruct / GUI-Owl-1.5-8B-Think) under ANY user-configured
    `(GPU VRAM, CPU physical cores, Host DRAM)` budget (or `"auto"` for full hardware)."""
    from skylet.hw_capabilities import build_hardware_profile

    model_dir = Path(args.model).expanduser().resolve() if args.model else default_dense_model_dir()
    served_name = args.served_model_name or model_dir.name
    vllm_bin = str(Path(sys.executable).parent / "vllm")

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SKYLET_ENABLE_PLUGIN"] = "1"
    env["SKYLET_DENSE_OFFLOAD"] = "1"
    env["MODEL_DIR"] = str(model_dir)
    env["SKYLET_MODEL_DIR"] = str(model_dir)
    _apply_resource_cli_overrides_to_env(args, env)
    env.setdefault("SKYLET_VRAM_LIMIT_GB", "auto")
    env.setdefault("SKYLET_MAX_CORES", "auto")
    env.setdefault("SKYLET_HOST_MEM_LIMIT_GB", "auto")
    if args.quant != "auto":
        env["SKYLET_DENSE_QUANT"] = args.quant
    if args.exec_mode != "auto":
        env["SKYLET_DENSE_EXEC_MODE"] = args.exec_mode
    if args.kv_cache_dtype != "auto":
        env["SKYLET_DENSE_KV_DTYPE"] = args.kv_cache_dtype
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False,max_split_size_mb:64")

    # Resolve multi-hardware adaptive plan (NVML-based, zero MainProcess CUDA context!) & enforce core cap pre-exec
    os.environ["MODEL_DIR"] = str(model_dir)
    os.environ["SKYLET_MODEL_DIR"] = str(model_dir)
    os.environ.update({k: v for k, v in env.items() if k.startswith("SKYLET_")})
    prof = build_hardware_profile(0)
    if prof.gpu.configured_vram_limit_mib <= 9216.0:
        env.setdefault("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(32 * 1024 * 1024))
    dp = prof.dense_plan
    try:
        from skylet.numa_guard import select_core_partition

        part = select_core_partition()
        os.sched_setaffinity(0, set(part.all_cores))
        env["SKYLET_PINNED_NUMA_NODE"] = str(part.numa_node)
        env["SKYLET_PINNED_ALL_CORES"] = part.all_csv
        env["SKYLET_PINNED_AMX_CORES"] = part.amx_csv
        env["SKYLET_PINNED_RUNTIME_CORES"] = part.runtime_csv
        env["SKYLET_PINNED_TOPO_KIND"] = part.topology_kind
    except Exception:
        pass

    eff_quant = dp.quant_mode if args.quant == "auto" else args.quant
    eff_exec = dp.exec_mode if args.exec_mode == "auto" else args.exec_mode
    eff_kv_dt = dp.kv_cache_dtype if args.kv_cache_dtype == "auto" else args.kv_cache_dtype
    env["SKYLET_DENSE_QUANT"] = eff_quant
    env["SKYLET_DENSE_EXEC_MODE"] = eff_exec
    env["SKYLET_DENSE_KV_DTYPE"] = eff_kv_dt

    py_path_parts = [str(REPO_ROOT / "site_bootstrap"), str(REPO_ROOT)]
    if existing_pp := env.get("PYTHONPATH", ""):
        py_path_parts.append(existing_pp)
    env["PYTHONPATH"] = ":".join(py_path_parts)

    eff_max_len = args.max_model_len if args.max_model_len is not None else dp.recommended_max_model_len
    eff_max_batched = (
        args.max_num_batched_tokens
        if args.max_num_batched_tokens is not None
        else dp.recommended_max_num_batched_tokens
    )
    eff_enc_cache = (
        args.encoder_cache_size
        if args.encoder_cache_size is not None
        else dp.recommended_encoder_cache_size
    )
    if args.kv_cache_memory_bytes is not None:
        eff_kv_bytes = args.kv_cache_memory_bytes
    elif abs(prof.gpu.configured_vram_limit_mib - 4096.0) < 16.0 and eff_kv_dt == "fp8" and dp.num_layers == 36 and dp.hidden_size == 4096:
        # Preserve exact proven 4GB 8B benchmark KV anchor (`985,661,440` B for Skylet, `1,006,632,960` B for naive_4gb)
        eff_kv_bytes = 1006632960 if eff_exec == "naive_4gb" else 985661440
    else:
        eff_kv_bytes = dp.kv_cache_memory_bytes

    eff_spec_method = dp.recommended_spec_method if args.spec_method == "auto" else args.spec_method
    eff_spec_tokens = args.num_spec_tokens if args.num_spec_tokens is not None else dp.recommended_spec_tokens
    corpus_toks = 16384 if prof.gpu.configured_vram_limit_mib <= 1600.0 else 65536

    cmd = [
        sys.executable,
        "-B",
        vllm_bin,
        "serve",
        str(model_dir),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--served-model-name",
        served_name,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--enforce-eager",
        "--kv-cache-dtype",
        eff_kv_dt,
        "--max-model-len",
        str(eff_max_len),
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        str(eff_max_batched),
        "--encoder-cache-size",
        str(eff_enc_cache),
        "--kv-cache-memory",
        str(eff_kv_bytes),
        "--mm-processor-kwargs",
        f'{{"size":{{"longest_edge":{573440 if prof.gpu.configured_vram_limit_mib <= 1600.0 else (1310720 if prof.gpu.configured_vram_limit_mib <= 2688.0 else 3072000)},"shortest_edge":65536}}}}',
        "--limit-mm-per-prompt",
        '{"image":5,"video":0}',
        "--allowed-local-media-path",
        "/",
        "--enable-prefix-caching",
        "--disable-flashinfer-autotune",
    ]
    if eff_spec_method != "none" and eff_spec_tokens > 0:
        if eff_spec_method == "suffix":
            spec_cfg = {
                "method": "suffix",
                "num_speculative_tokens": eff_spec_tokens,
                "suffix_decoding_corpus_tokens": corpus_toks,
            }
        else:
            spec_cfg = {
                "method": "ngram",
                "num_speculative_tokens": eff_spec_tokens,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 5,
            }
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
    if args.vllm_extra:
        cmd.extend(args.vllm_extra)

    print(
        f"[Skylet Dense OpenAI] Launching <= {prof.gpu.configured_vram_limit_mib / 1024.0:.2f} GiB VRAM / "
        f"<= {prof.cpu.configured_max_cores}C ({prof.cpu.effective_isa}) / "
        f"<= {prof.cpu.configured_host_mem_limit_gib:.1f} GiB DRAM server on "
        f"http://{args.host}:{args.port}/v1 (tier={prof.gpu.effective_tier}, kernel={dp.gpu_linear_kernel}, "
        f"kv={eff_kv_dt}, exec={eff_exec}, spec={eff_spec_method}:{eff_spec_tokens}) ...",
        flush=True,
    )
    os.execvpe(cmd[0], cmd, env)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from types import SimpleNamespace
    from skylet.runtime.xvfb_utils import start_private_xvfb

    if str(PROTOCOL_DIR) not in sys.path:
        sys.path.insert(0, str(PROTOCOL_DIR))
    os.environ.setdefault("LIVENET", str(resolve_livenet_so()))

    from desk import Desk, Hands
    from skylet.runtime.client_run import SkyletRun

    xvfb_proc = None
    disp = os.environ.get("DISPLAY", "")
    w, h = (int(x) for x in args.size.lower().split("x"))
    if args.xvfb or not disp:
        disp, xvfb_proc = start_private_xvfb(w, h)
        os.environ["DISPLAY"] = disp
        print(f"[Skylet] Started private virtual X11 display {disp} ({w}x{h})")

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        desk = Desk(disp, (w, h))
        hands = Hands(desk)
        runner = SkyletRun(
            SimpleNamespace(frames="changed"),
            args.instruction,
            out_dir,
            desk,
            hands,
            keep_alive_on_done=False,
        )
        opts = {"sizes": [[w, h]], "units": [w, h], "effort": args.effort}
        res = runner.go(args.relay, opts, args.timeout)
        print(json.dumps({"status": "finished", "result": res, "trace_dir": str(out_dir)}, indent=2))
        return 0
    finally:
        if xvfb_proc is not None:
            xvfb_proc.terminate()


def cmd_demo(args: argparse.Namespace) -> int:
    if args.demo_name == "check-desktop":
        from skylet.runtime.desktop_smoke import run_desktop_smoke

        res = run_desktop_smoke(Path(args.out).expanduser().resolve())
        print(json.dumps(res, indent=2))
        return 0
    if args.demo_name == "aim-trainer":
        import asyncio
        from skylet.runtime.aim_trainer_runner import run_aim_trainer_async

        if not AIM_TRAINER_HTML.is_file():
            raise FileNotFoundError(f"Missing built-in Aim Trainer benchmark at {AIM_TRAINER_HTML}")
        res = asyncio.run(
            run_aim_trainer_async(
                relay=args.relay,
                out_dir=Path(args.out).expanduser().resolve(),
                targets=args.targets,
                timeout_s=args.timeout,
            )
        )
        print(json.dumps(res, indent=2))
        return 0
    raise ValueError(f"Unknown demo: {args.demo_name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="skylet",
        description="Skylet: Your First Efficient On-Device Personal Computer-Use Agents",
    )
    ap.add_argument("--version", action="version", version=f"skylet {__version__}")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    def _add_hw_quota_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--vram-limit-gb",
            default=None,
            help="GPU physical VRAM limit in GiB (e.g. 4, 6, 8, 12, 16, 24, or 'auto' for full GPU; default: auto)",
        )
        p.add_argument(
            "--hard-vram-mib",
            default=None,
            help="Exact GPU physical VRAM limit in MiB (e.g. 4096, 6144, 8192, or 'auto'; overrides --vram-limit-gb)",
        )
        p.add_argument(
            "--max-cores",
            default=None,
            help="Physical CPU core limit (e.g. 4, 6, 8, 12, 16, or 'auto' for all allowed physical cores; default: auto)",
        )
        p.add_argument(
            "--compute-threads",
            default=None,
            help="Explicit CPU MoE/Dense compute worker thread count (default: adaptive split)",
        )
        p.add_argument(
            "--host-mem-limit-gb",
            default=None,
            help="Host DRAM budget in GiB (e.g. 16, 24, 32, 64, 128, or 'auto' for physical RAM; default: auto)",
        )
        p.add_argument(
            "--force-cpu-isa",
            default=None,
            help="Optional ISA override for cross-platform verification (auto, amx, avx512_bf16, avx512_vnni, avx_vnni, avx2)",
        )
        p.add_argument(
            "--force-gpu-tier",
            default=None,
            help="Optional GPU tier override (auto, ampere_w4a16, ada_hopper_fp8, blackwell_fp8)",
        )

    p_doc = sub.add_parser("doctor", help="Inspect CPU 5-ISA kernels, GPU track, DRAM tier & adaptive execution plans")
    p_doc.add_argument("--model", default="", help="Optional Dense VLM directory to preview exact model-scale execution plan")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    _add_hw_quota_args(p_doc)
    p_doc.set_defaults(func=cmd_doctor)

    p_prep = sub.add_parser("prepare-weights", help="Download Qwen4-35B-A3B-FP8 + Qwen3.8-27B tokenizer & pack CPU MoE shards")
    p_prep.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to scripts/prepare_models.py")
    p_prep.set_defaults(func=cmd_prepare_weights)

    p_srv = sub.add_parser("serve", help="Start the full-duplex heterogeneous Skylet server")
    p_srv.add_argument("--model", default="", help="Path to Qwen4-35B-A3B-FP8 directory")
    p_srv.add_argument("--moe-dir", default="", help="Path to packed Skylet CPU MoE shards (.amx4 or .fp8e)")
    p_srv.add_argument("--moe-dtype", choices=["auto", "int4", "fp8"], default="int4")
    _add_hw_quota_args(p_srv)
    p_srv.add_argument("--mtp-k", type=int, default=None, help="Override MTP speculative token count (default: adaptive)")
    p_srv.add_argument("--max-model-len", type=int, default=None)
    p_srv.add_argument("--port", type=int, default=9000, help="QUIC UDP listen port (default: 9000)")
    p_srv.add_argument("--run-dir", default=".build/server_run", help="Server coordination & session log directory")
    p_srv.add_argument("vllm_extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to vLLM AsyncEngineArgs")
    p_srv.set_defaults(func=cmd_serve)

    p_oai = sub.add_parser("serve-openai", help="Start Skylet's OpenAI-compatible multi-hardware Dense VLM server (`vllm serve`)")
    p_oai.add_argument("--model", default="", help="Path to Dense VLM directory (e.g. GUI-Owl-1.5-8B-Instruct or GUI-Owl-1.5-8B-Think)")
    p_oai.add_argument("--served-model-name", default="")
    p_oai.add_argument("--host", default="127.0.0.1")
    p_oai.add_argument("--port", type=int, default=8000)
    _add_hw_quota_args(p_oai)
    p_oai.add_argument("--quant", choices=["auto", "fp8", "int4", "bf16"], default="auto")
    p_oai.add_argument("--exec-mode", choices=["auto", "role_swap_coop", "gpu_stream", "naive_4gb"], default="auto")
    p_oai.add_argument("--kv-cache-dtype", choices=["auto", "fp8", "bfloat16", "nvfp4"], default="auto")
    p_oai.add_argument("--spec-method", choices=["auto", "none", "suffix", "ngram"], default="auto")
    p_oai.add_argument("--num-spec-tokens", type=int, default=None)
    p_oai.add_argument("--max-model-len", type=int, default=None)
    p_oai.add_argument("--max-num-batched-tokens", type=int, default=None)
    p_oai.add_argument("--encoder-cache-size", type=int, default=None)
    p_oai.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    p_oai.add_argument("vllm_extra", nargs=argparse.REMAINDER)
    p_oai.set_defaults(func=cmd_serve_openai)

    p_run = sub.add_parser("run", help="Send a live GUI instruction to a running Skylet server")
    p_run.add_argument("instruction", help="Natural language desktop instruction")
    p_run.add_argument("--relay", default="127.0.0.1:9000", help="Skylet QUIC server host:port")
    p_run.add_argument("--xvfb", action="store_true", help="Run inside an isolated private Xvfb display")
    p_run.add_argument("--size", default="1280x736", help="Desktop capture resolution (default: 1280x736)")
    p_run.add_argument("--effort", default="low", choices=["off", "low", "medium", "high"])
    p_run.add_argument("--timeout", type=int, default=60)
    p_run.add_argument("--out", default=".build/live_run", help="Directory for captured frames & action trace")
    p_run.set_defaults(func=cmd_run)

    p_demo = sub.add_parser("demo", help="Run built-in zero-download verification or Aim Trainer live demo")
    p_demo.add_argument("demo_name", choices=["check-desktop", "aim-trainer"])
    p_demo.add_argument("--relay", default="127.0.0.1:9000", help="Skylet QUIC server host:port (for aim-trainer)")
    p_demo.add_argument("--targets", type=int, default=30, help="Number of bullseye targets (default: 30)")
    p_demo.add_argument("--timeout", type=float, default=120.0)
    p_demo.add_argument("--out", default=".build/demo_out", help="Output directory for trace & HTML report")
    p_demo.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    if getattr(args, "subcmd", "") in ("serve", "serve-openai"):
        if getattr(args, "model", None):
            os.environ["SKYLET_MODEL_DIR"] = str(Path(args.model).expanduser().resolve())
        _apply_resource_cli_overrides_to_env(args, os.environ)
        raw_mc = os.environ.get("SKYLET_MAX_CORES", "").strip().lower()
        if raw_mc and raw_mc not in ("auto", "full", "max", "all", "0", "none", "unbounded"):
            try:
                from skylet.numa_guard import select_core_partition

                part = select_core_partition()
                os.sched_setaffinity(0, set(part.all_cores))
            except Exception:
                pass
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
