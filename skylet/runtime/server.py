#!/usr/bin/env python3
"""Skylet Live Full-Duplex Server (<= 8,192 MiB GPU VRAM & <= 12 Physical CPU Cores).

Runs the heterogeneous `vLLM-Qwen4Exp + KT-AMX INT4 MoE` engine and `SkyletSession`
in one tightly-coupled process over Rust `liblivenet.so` QUIC/UDP transport.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

from skylet.paths import PROTOCOL_DIR, REPO_ROOT, resolve_livenet_so
for p in (str(REPO_ROOT), str(PROTOCOL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("LIVENET", str(resolve_livenet_so()))

# Ensure Skylet plugin patches are installed in main process as well
os.environ.setdefault("SKYLET_ENABLE_PLUGIN", "1")
from skylet.vllm_plugin.patch_engine import install_skylet_patches  # noqa: E402
install_skylet_patches()

import wire  # noqa: E402
from skylet.runtime import session as edge_session  # noqa: E402
from skylet.vram_guard import (  # noqa: E402
    assert_nvml_under_limit,
    get_nvml_used_and_total_mib,
    resolve_configured_vram_limit_mib,
)

sys.dont_write_bytecode = True


def options(run: Path) -> dict:
    p = run / "options.json"
    return json.loads(p.read_text()) if p.exists() else {}


async def warm(engine, frames, sizes, base_o: dict | None = None) -> None:
    """Warm up GPU Triton/CuTeDSL/CPU-MoE paths, pre-populate & anchor the hybrid GDN+QSA system prefix
    checkpoint, and optionally trigger empirical Hot-Expert Cache refresh + EngineCore GC freeze."""
    class Quiet:
        def send(self, *a): return 0
        def recv(self, ms): time.sleep(ms / 1e3)
        def rtt(self): return 0
        def waiting(self): return 0

    import numpy as np
    opts = dict(base_o or {})
    for w, h in sizes:
        frames.template(w, h)
        s = edge_session.SkyletSession(
            engine,
            Quiet(),
            frames,
            {
                "effort": opts.get("effort", "low"),
                **opts,
                "max_tokens": 16,
                "sizes": [[w, h]],
                "units": opts.get("units", [w, h]),
                "adaptive_noop": False,
                "prime": False,
            },
        )
        # Synthesize clean GUI-like canvas frames so ViT + M-RoPE + RIL MoE routes warm all prefill/decode
        # kernels and populate realistic empirical expert frequencies!
        yy, xx = np.ogrid[:h, :w]
        targets_xy = [(w // 2, h // 2), (w // 4, h // 3), (3 * w // 4, 2 * h // 3)]
        base0 = np.empty((h, w, 3), dtype=np.uint8)
        base0[:, :] = (43, 135, 209)
        cx0, cy0 = targets_xy[0]
        base0[(xx - cx0) ** 2 + (yy - cy0) ** 2 <= 28 ** 2] = (255, 255, 255)
        s._pixels(edge_session.now(), wire.frame(0, 0, wire.NONE, w, h, 0, wire.whole(bytearray(base0.tobytes()))))
        await asyncio.sleep(0.02)
        # Warm M > 2048 Triton/CuTeDSL prefill bucket on Turn 1 so large-M kernels compile during startup!
        s._say(
            edge_session.now(),
            0,
            ("Click the target in the desktop window and observe the updated interface state carefully. " * 90).strip(),
        )
        s.resting = False
        t = asyncio.create_task(s.run())

        async def _wait_turns(target_n: int, timeout_s: float = 45.0) -> None:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                done_turns = [x for x in s.log if "first" in x]
                if len(done_turns) >= target_n:
                    return
                await asyncio.sleep(0.02)

        await _wait_turns(1, timeout_s=60.0)
        for idx in (1, 2):
            cur = np.empty((h, w, 3), dtype=np.uint8)
            cur[:, :] = (43, 135, 209)
            cx, cy = targets_xy[idx]
            cur[(xx - cx) ** 2 + (yy - cy) ** 2 <= 28 ** 2] = (255, 255, 255)
            acted_id = s.n
            s._pixels(
                edge_session.now(),
                wire.frame(idx, idx * 100.0, wire.NONE, w, h, acted_id, wire.whole(bytearray(cur.tobytes()))),
            )
            s.resting = False
            s.wake.set()
            await _wait_turns(idx + 1, timeout_s=30.0)

        # Also warm a small text-only speech-interrupt prefill shape (~32-48 tokens) so Triton/CuTeDSL
        # small-M kernels (`_hc_gate_mix_kernel`, `HcDownSiluMma`) never JIT-compile mid-task!
        s._say(edge_session.now(), 0, "Keep the previous item and continue right away.")
        s.resting = False
        s.wake.set()
        await _wait_turns(4, timeout_s=15.0)

        s.closed = True
        s.wake.set()
        await t
        # Explicitly anchor Mamba/GDN shared prefix checkpoint right at `s.ctx.head` (~1,792-2,176 tokens)
        # so every incoming live session hits `cached >= 1792` on Turn 1 immediately!
        async for _ in s._request(list(s.ctx.head), [], 1):
            pass
        turns = [x for x in s.log if "first" in x]
        vram_cap = resolve_configured_vram_limit_mib()
        used_mib = assert_nvml_under_limit(f"warmup_{w}x{h}")
        print(
            f"[Skylet Warmup {w}x{h}] {len(turns)} turns, TTFT: "
            + ", ".join(f"{x['first'] - (x['got'] or x['p']):.0f} (cached={x.get('cached')})" for x in turns)
            + f" ms | NVML VRAM = {used_mib:.1f} MiB (<= {vram_cap:.0f} MiB)",
            flush=True,
        )


async def touch(p: Path) -> None:
    while True:
        p.touch()
        await asyncio.sleep(5)


async def main(run: Path, argv: list[str]) -> None:
    net = wire.Net(os.environ["LIVENET"])
    listener = net.listen(int(os.environ.get("LIVE_PORT", "19000")))
    links: queue.Queue = queue.Queue()
    serving = False

    def accept() -> None:
        while True:
            l = net.accept(listener, 1000)
            if l is None:
                continue
            if serving:
                links.put(l)
            else:
                l.send(wire.LOG, wire.ctrl(error="the model is still loading"))
                time.sleep(0.3)
                l.close()

    threading.Thread(target=accept, daemon=True).start()
    while not (run / "go").exists():
        await asyncio.sleep(0.1)

    t0 = time.time()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client_from_engine_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(argv)
    async with build_async_engine_client_from_engine_args(AsyncEngineArgs.from_cli_args(args)) as engine:
        frames = edge_session.Frames(engine)
        init_o = options(run)
        sizes = [tuple(x) for x in init_o.get("sizes", [[1280, 736]])]
        await warm(engine, frames, sizes, init_o)

        used_mib, tot_mib = get_nvml_used_and_total_mib(0)
        vram_cap = resolve_configured_vram_limit_mib()
        assert_nvml_under_limit("server_ready")
        serving = True
        load_s = f"{time.time() - t0:.0f}"
        (run / "ready").write_text(load_s)
        print(f"[Skylet READY] Loaded & warmed in {load_s} s | NVML Physical VRAM = {used_mib:.1f} / {vram_cap:.1f} MiB", flush=True)

        k = 0
        while True:
            try:
                link = links.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue
            k += 1
            importlib.reload(edge_session)
            o = options(run)
            print(f"[Skylet Session {k}] RTT {link.rtt():.1f} ms, options {o}", flush=True)
            import gc
            import torch
            gc.collect()
            gc.disable()
            s = edge_session.SkyletSession(engine, link, frames, o)
            beat = asyncio.create_task(touch(run / "active"))
            run_task = asyncio.create_task(s.run())

            async def newest():
                while links.empty() and not s.closed:
                    await asyncio.sleep(0.02)
                s.closed = True
                s.wake.set()
                await asyncio.sleep(0.35)
                if not run_task.done():
                    run_task.cancel()

            over = asyncio.create_task(newest())
            try:
                await run_task
            except asyncio.CancelledError:
                s.closed = True
            except Exception:
                import traceback
                traceback.print_exc()
                s.closed = True
            finally:
                gc.enable()
            beat.cancel()
            over.cancel()
            if s.dumping:
                await asyncio.gather(*s.dumping, return_exceptions=True)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            used_now = assert_nvml_under_limit(f"session_{k}_end")
            log_path = run / f"session{k:05d}.json"
            tmp = log_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(s.log))
            tmp.replace(log_path)
            print(
                f"[Skylet Session {k} Over] {len(s.log)} entries | "
                f"suppressed_noops={s.suppressed_noop_checks} | "
                f"interrupts(prefill={s.prefill_interrupts}, mid_decode={s.mid_decode_interrupts}) | "
                f"temporal_anchors={s.temporal_anchors_injected} | NVML VRAM={used_now:.1f} MiB",
                flush=True,
            )
            await asyncio.sleep(0.35)
            link.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2:]))
