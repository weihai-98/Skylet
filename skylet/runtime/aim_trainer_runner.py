"""Built-in 30-Target Aim Trainer Live Runner for Skylet (`skylet demo aim-trainer`).

Launches `benchmarks/aim_trainer/aim_trainer.html` inside an isolated `1280x736` Xvfb
virtual display with CPU-rendered Chromium (`0 MiB` GPU VRAM) and drives it via live
QUIC streaming (`1024x576` stream resolution) against a running `skylet serve` instance.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from skylet.paths import AIM_TRAINER_HTML, PROTOCOL_DIR, resolve_livenet_so
from skylet.runtime.xvfb_utils import QuietStaticServer, start_private_xvfb

if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))

from desk import Desk, Hands  # noqa: E402
from skylet.runtime.client_run import SkyletRun  # noqa: E402

DEFAULT_AIM_PROMPT = (
    "Complete this Aim Trainer test: click the bullseye target in the center to begin, "
    "then click each of the 30 bullseye targets as quickly and accurately as you can "
    "until all 30 targets are hit and the Average time per target results screen appears."
)


def _pct_stats(vals: list[float]) -> dict[str, Any]:
    clean = sorted(float(x) for x in vals if x is not None and x >= 0.0)
    if not clean:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    n = len(clean)
    return {
        "count": n,
        "mean": round(sum(clean) / n, 2),
        "p50": round(clean[n // 2], 2),
        "p90": round(clean[min(n - 1, int(n * 0.90))], 2),
        "p99": round(clean[min(n - 1, int(n * 0.99))], 2),
        "max": round(clean[-1], 2),
    }


def _extract_server_and_client_stats(
    out_dir: Path,
    server_session_json: Path | None,
) -> dict[str, Any]:
    events_p = out_dir / "events.jsonl"
    events = [
        json.loads(ln)
        for ln in (events_p.read_text(encoding="utf-8").splitlines() if events_p.is_file() else [])
        if ln.strip()
    ]
    srv_entries: list[dict[str, Any]] = []
    if server_session_json and server_session_json.is_file():
        try:
            srv_entries = json.loads(server_session_json.read_text(encoding="utf-8"))
        except Exception:
            srv_entries = []

    turns = [e for e in srv_entries if "n" in e and "prompt" in e]
    if not turns:
        turns = [e for e in events if e.get("kind") == "turn" and "prompt" in e]

    ttfts: list[float] = []
    decodes: list[float] = []
    turn_ms_list: list[float] = []
    prompt_toks = 0
    cached_toks = 0
    out_toks = 0
    suppressed_noops = 0
    active_turns = 0
    noop_turns = 0

    for t in turns:
        p = t.get("p")
        got = t.get("got")
        first = t.get("first")
        end = t.get("end")
        t_ref = got if (got is not None and p is not None and float(got) <= float(p)) else p
        if p is not None and first is not None:
            # Server inference TTFT (`first - p`)
            ttft_v = max(0.1, float(first) - float(p))
            ttfts.append(ttft_v)
            if end is not None:
                dec_v = max(0.0, float(end) - float(first))
                decodes.append(dec_v)
                turn_ms_list.append(ttft_v + dec_v)
        prompt_toks += int(t.get("prompt") or 0)
        cached_toks += int(t.get("cached") or 0)
        out_toks += int(t.get("tokens") or 0)
        suppressed_noops = max(suppressed_noops, int(t.get("suppressed_noop_checks") or 0))
        txt = str(t.get("text") or "")
        if "noop!" in txt:
            noop_turns += 1
        else:
            active_turns += 1

    # Client frame-to-first-token & frame-to-action-done from events.jsonl
    frames_by_n = {int(e["n"]): float(e["taken"]) for e in events if e.get("kind") == "frame" and "n" in e and "taken" in e}
    carried_by_act = {int(e["act"]): float(e["done"]) for e in events if e.get("kind") == "carried" and "act" in e and "done" in e}
    c_f2ft: list[float] = []
    c_f2done: list[float] = []
    for e in events:
        if e.get("kind") == "turn" and "n" in e and "frame" in e:
            fn = int(e["frame"])
            an = int(e["n"])
            if fn in frames_by_n:
                ft = frames_by_n[fn]
                if an in carried_by_act:
                    d_ms = carried_by_act[an] - ft
                    if d_ms >= 0:
                        c_f2done.append(d_ms)
                if e.get("first") is not None and e.get("p") is not None:
                    c_f2ft.append(max(0.1, float(e["first"]) - float(e["p"])))

    recomp_toks = max(0, prompt_toks - cached_toks)
    return {
        "total_turns": len(turns),
        "active_action_turns": active_turns,
        "noop_turns": noop_turns,
        "suppressed_noop_checks": suppressed_noops,
        "total_prompt_tokens": prompt_toks,
        "total_cached_prompt_tokens": cached_toks,
        "total_recomputed_prompt_tokens": recomp_toks,
        "kv_cache_hit_rate": round(cached_toks / max(1, prompt_toks), 4) if prompt_toks else 0.0,
        "total_output_tokens": out_toks,
        "mean_recomputed_tokens_per_turn": round(recomp_toks / max(1, len(turns)), 1),
        "first_turn_ttft_ms": round(ttfts[0], 2) if ttfts else None,
        "steady_turns_ttft_ms": _pct_stats(ttfts[1:]) if len(ttfts) > 1 else _pct_stats(ttfts),
        "server_ttft_ms": _pct_stats(ttfts),
        "server_decode_ms": _pct_stats(decodes),
        "server_turn_ms": _pct_stats(turn_ms_list),
        "client_frame_to_action_done_ms": _pct_stats(c_f2done),
    }


async def run_aim_trainer_async(
    *,
    relay: str = "127.0.0.1:9000",
    out_dir: Path,
    server_run_dir: Path | None = None,
    targets: int = 30,
    seed: int = 2026,
    radius: int = 44,
    effort: str = "low",
    full_keep: int = 38,
    think_budget_init: int = 16,
    think_budget_active: int = 12,
    temperature: float = 0.0,
    extra_options: dict[str, Any] | None = None,
    save_frames: str = "changed",
    timeout_s: float = 120.0,
    desktop_size: str = "1280x736",
    stream_size: str = "1024x576",
) -> dict[str, Any]:
    from playwright.async_api import async_playwright

    os.environ.setdefault("LIVENET", str(resolve_livenet_so()))
    w, h = (int(x) for x in desktop_size.lower().split("x"))
    sw, sh = (int(x) for x in stream_size.lower().split("x"))
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sess_out_dir = out_dir / "skylet_sessions" / f"aim_trainer_{targets}"
    sess_out_dir.mkdir(parents=True, exist_ok=True)

    display_name, xvfb_proc = start_private_xvfb(w, h)
    os.environ["DISPLAY"] = display_name
    static_srv = QuietStaticServer(AIM_TRAINER_HTML.parent)
    http_port = static_srv.start()
    aim_url = f"http://127.0.0.1:{http_port}/aim_trainer.html?seed={seed}&targets={targets}&radius={radius}"

    session_options: dict[str, Any] = {
        "machine": "an Ubuntu Linux computer",
        "sizes": [[sw, sh]],
        "units": [sw, sh],
        "effort": effort,
        "dump": False,
        "full_keep": full_keep,
        "prime": False,
        "adaptive_noop": True,
        "anytime_interrupt": True,
        "temporal_speech_anchor": True,
        "sampling": {"temperature": temperature, "top_p": 0.95, "top_k": 20},
        "think_budget_init": think_budget_init,
        "think_budget_active": think_budget_active,
    }
    if extra_options:
        session_options.update(extra_options)

    profile_dir = out_dir / ".chromium_profile"
    shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    try:
        desk = Desk(display_name, (sw, sh))
        hands = Hands(desk, cmd="ctrl", typing_ms=1.0)

        async with async_playwright() as pw:
            context = await pw.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=False,
                viewport={"width": w, "height": h},
                accept_downloads=True,
                args=[
                    "--kiosk",
                    "--window-position=0,0",
                    f"--window-size={w},{h}",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-infobars",
                    "--disable-features=Translate,DownloadBubble,DownloadBubbleV2",
                    "--disable-gpu",
                    "--enable-unsafe-swiftshader",
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-background-timer-throttling",
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                ],
            )
            try:
                page = context.pages[0] if context.pages else await context.new_page()
                await page.goto(aim_url, wait_until="load")
                await asyncio.sleep(0.35)

                existing_sessions = (
                    set(server_run_dir.glob("session*.json"))
                    if (server_run_dir is not None and server_run_dir.exists())
                    else set()
                )
                runner = SkyletRun(
                    SimpleNamespace(frames=save_frames),
                    DEFAULT_AIM_PROMPT,
                    sess_out_dir,
                    desk,
                    hands,
                    keep_alive_on_done=True,
                )
                if not await asyncio.to_thread(runner.open, relay, session_options):
                    raise RuntimeError(f"SkyletRun failed to open QUIC session to {relay}: {runner.result}")

                t_task_start = time.time()
                t_task_completed: float | None = None
                stop_ev = asyncio.Event()
                exported_metrics: dict[str, Any] = {}
                report_save_path: str | None = None
                status = "timeout"

                async def watcher() -> None:
                    nonlocal exported_metrics, report_save_path, status, t_task_completed
                    deadline = time.monotonic() + timeout_s
                    while not stop_ev.is_set() and not runner.over.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.04)
                        try:
                            btn = page.locator("#download")
                            if await btn.count() > 0 and await btn.first.is_visible():
                                t_task_completed = time.time()
                                await asyncio.sleep(0.04)
                                try:
                                    im_res = desk.grab()
                                    if im_res is not None:
                                        im_res.save(sess_out_dir / "results_screen.png")
                                        im_res.save(out_dir / "results_screen.png")
                                except Exception:
                                    pass
                                bm_dir = out_dir / "benchmark_results"
                                bm_dir.mkdir(parents=True, exist_ok=True)
                                save_p = bm_dir / f"AimTrainer-aim_trainer_{targets}.json"
                                try:
                                    async with page.expect_download(timeout=6000) as dl_info:
                                        await btn.first.click()
                                    dl = await dl_info.value
                                    await dl.save_as(str(save_p))
                                    exported_metrics = json.loads(save_p.read_text(encoding="utf-8"))
                                    report_save_path = str(save_p)
                                except Exception:
                                    raw_rep = await page.evaluate("() => window.__aimTrainerReport || null")
                                    if isinstance(raw_rep, dict):
                                        exported_metrics = raw_rep
                                        save_p.write_text(json.dumps(raw_rep, indent=2), encoding="utf-8")
                                        report_save_path = str(save_p)
                                status = "completed"
                                runner.finish("completed", "aim_trainer_settlement_reached")
                                stop_ev.set()
                                return
                        except Exception:
                            pass
                    if not runner.over.is_set():
                        status = "timeout"
                        runner.finish("timeout", f"exceeded {timeout_s}s")
                    stop_ev.set()

                watch_task = asyncio.create_task(watcher())
                try:
                    run_res = await asyncio.to_thread(runner.play, timeout_s + 5.0)
                finally:
                    stop_ev.set()
                    watch_task.cancel()
                    await asyncio.gather(watch_task, return_exceptions=True)

                t_end = t_task_completed if t_task_completed is not None else time.time()
                wall_s = round(t_end - t_task_start, 2)

                if not exported_metrics:
                    try:
                        raw_rep = await page.evaluate("() => window.__aimTrainerReport || null")
                        if isinstance(raw_rep, dict):
                            exported_metrics = raw_rep
                    except Exception:
                        pass
            finally:
                await context.close()
                shutil.rmtree(profile_dir, ignore_errors=True)

        matched_srv_json: Path | None = None
        if server_run_dir is not None and server_run_dir.exists():
            t_w0 = time.time()
            while (time.time() - t_w0) < 4.0:
                new_files = sorted(set(server_run_dir.glob("session*.json")) - existing_sessions)
                if new_files:
                    matched_srv_json = new_files[-1]
                    shutil.copy2(matched_srv_json, sess_out_dir / "server_session.json")
                    break
                await asyncio.sleep(0.15)

        sess_stats = _extract_server_and_client_stats(sess_out_dir, matched_srv_json)
        aim_summary = {
            "targets_total": exported_metrics.get("targets_total", targets),
            "targets_hit": exported_metrics.get("targets_hit"),
            "total_misses": exported_metrics.get("total_misses"),
            "hit_accuracy_pct": exported_metrics.get("hit_accuracy_pct"),
            "average_ms": exported_metrics.get("average_ms"),
            "average_ms_rounded": exported_metrics.get("average_ms_rounded"),
            "median_ms": exported_metrics.get("median_ms"),
            "p90_ms": exported_metrics.get("p90_ms"),
            "min_ms": exported_metrics.get("min_ms"),
            "max_ms": exported_metrics.get("max_ms"),
            "mean_error_px": exported_metrics.get("mean_error_px"),
            "active_play_ms": exported_metrics.get("active_play_ms"),
        }
        summary = {
            "framework": "Skylet-v3",
            "benchmark": "aim_trainer",
            "status": status,
            "seed": seed,
            "radius": radius,
            "targets": targets,
            "effort": effort,
            "desktop_size": desktop_size,
            "stream_size": stream_size,
            "wall_time_s": wall_s,
            "score": exported_metrics.get("score"),
            "aim_trainer": aim_summary,
            "frames_sent": run_res.get("frames", 0),
            "frames_changed": run_res.get("changed", 0),
            "ril_errors": run_res.get("errors", 0),
            "benchmark_report_path": report_save_path,
            "session_dir": str(sess_out_dir),
            **sess_stats,
        }
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    finally:
        static_srv.stop()
        xvfb_proc.terminate()
        try:
            xvfb_proc.wait(timeout=3)
        except Exception:
            xvfb_proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Skylet Built-in 30-Target Aim Trainer Benchmark Runner")
    ap.add_argument("--relay", default="127.0.0.1:9000")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--server-run-dir", default="")
    ap.add_argument("--targets", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--radius", type=int, default=46)
    ap.add_argument("--effort", default="off", choices=["off", "low", "medium", "high"])
    ap.add_argument("--full-keep", type=int, default=38)
    ap.add_argument("--think-budget-init", type=int, default=16)
    ap.add_argument("--think-budget-active", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--desktop-size", default="1280x736")
    ap.add_argument("--stream-size", default="1024x576")
    ap.add_argument("--save-frames", default="changed")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    args = ap.parse_args()

    srv_dir = Path(args.server_run_dir).resolve() if args.server_run_dir else None
    res = asyncio.run(
        run_aim_trainer_async(
            relay=args.relay,
            out_dir=Path(args.out_dir).resolve(),
            server_run_dir=srv_dir,
            targets=args.targets,
            seed=args.seed,
            radius=args.radius,
            effort=args.effort,
            full_keep=args.full_keep,
            think_budget_init=args.think_budget_init,
            think_budget_active=args.think_budget_active,
            temperature=args.temperature,
            desktop_size=args.desktop_size,
            stream_size=args.stream_size,
            save_frames=args.save_frames,
            timeout_s=args.timeout_s,
        )
    )
    print(
        f"[Skylet AimTrainer] status={res['status']} wall={res['wall_time_s']}s score={res['score']} "
        f"hits={res['aim_trainer']['targets_hit']}/{res['targets']} misses={res['aim_trainer']['total_misses']} "
        f"err={res['aim_trainer']['mean_error_px']}px TTFT_p50={res['server_ttft_ms']['p50']}ms "
        f"TTFT_max={res['server_ttft_ms']['max']}ms Decode_mean={res['server_decode_ms']['mean']}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
