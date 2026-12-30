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
    default_model_dir,
    default_model_root,
    default_moe_dir,
    default_mtp_w4a16_cache,
    resolve_livenet_so,
)


def cmd_doctor(args: argparse.Namespace) -> int:
    from skylet.hw_capabilities import build_hardware_profile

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

    # Check PyTorch & compiled 5-ISA C++20 MoE kernel
    prof = None
    try:
        import torch

        report["pytorch"] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            prof = build_hardware_profile(0)
            report["hardware_profile"] = prof.to_dict()
        else:
            from skylet.hw_capabilities import discover_cpu_profile

            report["cpu_profile"] = discover_cpu_profile().__dict__
    except Exception as exc:
        report["hardware_probe_error"] = str(exc)

    cpp_isa = None
    cpp_err = None
    try:
        from skylet import skylet_moe_ext

        eng = skylet_moe_ext.SkyletMoEEngine(num_layers=1, num_experts=16, core_ids=[0])
        cpp_isa = eng.active_isa()
    except Exception as exc:
        cpp_err = str(exc)
    report["cpp_5isa_kernel"] = {"loaded": cpp_isa is not None, "active_isa": cpp_isa, "error": cpp_err}

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("=" * 72)
    print(f"  Skylet v{__version__} — Hardware & Runtime Diagnostic (`skylet doctor`)")
    print("=" * 72)
    print(f"  Repo Root        : {report['repo_root']}")
    print(f"  Model Root       : {report['model_root']}")
    print(f"  Python           : {sys.executable.split()[0]} ({sys.version.split()[0]})")
    print(f"  C++20 5-ISA MoE  : {'OK (active_isa=' + cpp_isa + ', 0 SIGILL)' if cpp_isa else 'NOT BUILT (' + str(cpp_err) + ')'}")
    livenet_ok = report["binaries"]["liblivenet_so"]
    print(f"  QUIC Transport   : {'OK (' + livenet_ok + ')' if livenet_ok else 'MISSING (run bash scripts/install.sh)'}")
    print(f"  Xvfb / ffmpeg    : Xvfb={report['binaries']['Xvfb'] or 'MISSING'} | ffmpeg={report['binaries']['ffmpeg'] or 'MISSING'}")

    if prof is not None:
        print("-" * 72)
        print(f"  Detected GPU     : {prof.gpu.name} (SM{prof.gpu.sm_arch}, {prof.gpu.physical_total_vram_mib / 1024:.2f} GiB physical)")
        print(f"  GPU Budget & Tier: <= {prof.gpu.configured_vram_limit_mib / 1024:.2f} GiB VRAM -> `{prof.gpu.effective_tier}` ({prof.plan.gpu_dense_mode})")
        print(f"  Detected CPU     : {prof.cpu.brand} ({prof.cpu.allowed_physical_cores} physical cores, `{prof.cpu.topology_kind}`)")
        print(f"  CPU Core Budget  : <= {prof.cpu.configured_max_cores} cores ({prof.cpu.moe_threads} MoE + {prof.cpu.runtime_threads} Runtime) -> `{prof.cpu.effective_isa}`")
        print(f"  Host DRAM Guard  : {prof.cpu.host_total_ram_gib:.1f} GiB total (cap <= {prof.cpu.configured_host_mem_limit_gib:.1f} GiB, PLE={prof.plan.ple_offload_mode})")
        print(f"  MoE & Speculative: CPU MoE=`{prof.plan.moe_dtype}` | MTP-k={prof.plan.recommended_mtp_k} | Hot-Experts/Layer={prof.plan.gpu_hot_experts_per_layer}")
    elif "cpu_profile" in report:
        cp = report["cpu_profile"]
        print("-" * 72)
        print(f"  Detected CPU     : {cp['brand']} ({cp['allowed_physical_cores']} physical cores, ISA=`{cp['effective_isa']}`)")
        print("  Detected GPU     : No active CUDA GPU visible on this node (CPU-only diagnostic mode)")
    print("=" * 72)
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
    if args.vram_limit_gb:
        env["SKYLET_VRAM_LIMIT_GB"] = str(args.vram_limit_gb)
    if args.max_cores:
        env["SKYLET_MAX_CORES"] = str(args.max_cores)
    if args.host_mem_limit_gb:
        env["SKYLET_HOST_MEM_LIMIT_GB"] = str(args.host_mem_limit_gb)

    # Pre-seed environment so build_hardware_profile reflects user flags
    os.environ.update({k: v for k, v in env.items() if k.startswith("SKYLET_")})
    prof = build_hardware_profile(0)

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

    p_doc = sub.add_parser("doctor", help="Inspect CPU 5-ISA kernel, GPU track, DRAM guard & dependencies")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_doc.set_defaults(func=cmd_doctor)

    p_prep = sub.add_parser("prepare-weights", help="Download Qwen4-35B-A3B-FP8 + Qwen3.8-27B tokenizer & pack CPU MoE shards")
    p_prep.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to scripts/prepare_models.py")
    p_prep.set_defaults(func=cmd_prepare_weights)

    p_srv = sub.add_parser("serve", help="Start the full-duplex heterogeneous Skylet server")
    p_srv.add_argument("--model", default="", help="Path to Qwen4-35B-A3B-FP8 directory")
    p_srv.add_argument("--moe-dir", default="", help="Path to packed Skylet CPU MoE shards (.amx4 or .fp8e)")
    p_srv.add_argument("--moe-dtype", choices=["auto", "int4", "fp8"], default="int4")
    p_srv.add_argument("--vram-limit-gb", type=float, default=8.0, help="Hard physical GPU VRAM limit in GiB (default: 8.0)")
    p_srv.add_argument("--max-cores", default="12", help="Physical CPU core cap (e.g. 8, 12, 16, or auto)")
    p_srv.add_argument("--host-mem-limit-gb", type=float, default=64.0, help="Host DRAM cap in GiB (default: 64.0)")
    p_srv.add_argument("--mtp-k", type=int, default=None, help="Override MTP speculative token count (default: adaptive)")
    p_srv.add_argument("--max-model-len", type=int, default=None)
    p_srv.add_argument("--port", type=int, default=9000, help="QUIC UDP listen port (default: 9000)")
    p_srv.add_argument("--run-dir", default=".build/server_run", help="Server coordination & session log directory")
    p_srv.add_argument("vllm_extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to vLLM AsyncEngineArgs")
    p_srv.set_defaults(func=cmd_serve)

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
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
