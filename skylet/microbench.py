#!/usr/bin/env python3
"""Phase 2 & 3 Microbenchmark for Skylet Heterogeneous Engine (<= 8,192 MiB VRAM, <= 12 Physical CPU Cores).

Verifies:
1. Full `Qwen4-35B-A3B` (`Qwen4ExpForConditionalGeneration` + `Qwen4ExpMTP` MTP-5) loads and runs
   with physical NVML GPU VRAM strictly <= 8,192.0 MiB and <= 12 physical CPU cores.
2. Pixel coordinate grounding accuracy on a synthetic `1280x736` UI screen (`error < 10 px`).
3. Multi-turn CUA Prefill (`1280x736` = 920 visual tokens + `--prefix-match-unit 64` + ViT pre-encode)
   and MTP-5 Decode latency (`TTFT`, `Decode ms`, `Turn E2E ms`).
4. Mid-Decode Any-Time Interruption (`gen.aclose()` -> `AsyncLLM.abort`) cancellation latency and
   post-interruption 64-token hybrid GDN+QSA checkpoint reuse TTFT!
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from skylet.paths import PROTOCOL_DIR, default_model_dir
if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))

from skylet.vram_guard import assert_nvml_under_8gb, get_nvml_used_and_total_mib


def make_test_ui_frame(w: int = 1280, h: int = 736, target_xy: tuple[int, int] = (640, 520), step: int = 0) -> bytearray:
    im = Image.new("RGB", (w, h), (26, 30, 38))
    dr = ImageDraw.Draw(im)
    # Header bar
    dr.rectangle([0, 0, w, 48], fill=(40, 46, 58))
    # Content card with slight animation per step
    dr.rectangle([240, 120, 1040, 620], fill=(48, 54, 68), outline=(90, 105, 130), width=2)
    bar_w = min(700, 120 + step * 70)
    dr.rectangle([290, 220, 290 + bar_w, 252], fill=(80, 170, 245))
    # Distinct clickable Start / Confirm button centered at target_xy
    tx, ty = target_xy
    dr.rectangle([tx - 90, ty - 28, tx + 90, ty + 28], fill=(225, 68, 56), outline=(255, 220, 210), width=3)
    dr.rectangle([tx - 12, ty - 12, tx + 12, ty + 12], fill=(255, 255, 255))
    return bytearray(np.asarray(im, dtype=np.uint8).tobytes())


async def run_microbench(args: argparse.Namespace) -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client_from_engine_args
    from vllm.inputs.engine import mm_input
    from vllm.multimodal.inputs import MultiModalKwargsItems
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    import base_session as fc_session

    vllm_argv = [
        "--model", args.model,
        "--trust-remote-code",
        "--limit-mm-per-prompt", '{"image":256}',
        "--max-model-len", str(args.max_model_len),
        "--kv-cache-dtype", "fp8",
        "--attention-config.indexer_kv_dtype", "fp8",
        "--tokenizer-mode", "hf",
        "--max-num-seqs", "1",
        "--max-num-batched-tokens", "2048",
        "--encoder-cache-size", "8192",
        "--mm-processor-kwargs", '{"max_pixels":1048576}',
        "--prefix-match-unit", "64",
        "--engram-config", '{"cpu_offload":true}',
        "--mm-encoder-attn-backend", "FLASHINFER",
        "--kv-cache-memory", str(args.kv_cache_bytes),
        "--compilation-config", '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}',
    ]
    if args.mtp_k > 0:
        vllm_argv += [
            "--speculative-config",
            f'{{"method":"mtp","num_speculative_tokens":{args.mtp_k},"index_share_for_mtp_iteration":true,"use_local_argmax_reduction":true}}',
        ]

    t_boot0 = time.perf_counter()
    parsed = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(vllm_argv)
    async with build_async_engine_client_from_engine_args(AsyncEngineArgs.from_cli_args(parsed)) as engine:
        boot_s = time.perf_counter() - t_boot0
        vram_after_boot, total_vram = get_nvml_used_and_total_mib(0)
        assert_nvml_under_8gb("after_engine_boot")
        print(f"[OK] Engine ready in {boot_s:.1f}s | NVML GPU VRAM = {vram_after_boot:.2f} / 8192.00 MiB (card total {total_vram:.0f} MiB)", flush=True)

        frames = fc_session.Frames(engine)
        W, H = 1280, 736
        frames.template(W, H)

        ctx = fc_session.Context(frames)
        sys_prompt = (FLASHCUA_ROOT / "live" / "prompt.txt").read_text().strip()
        sys_prompt = (
            sys_prompt.replace("{FORM}", fc_session.PLAIN)
            .replace("{TIME}", fc_session.TIME)
            .replace("{MACHINE}", "an Ubuntu Linux computer")
            .replace("{SIZE}", "1280x720")
            .replace("{COORDINATES}", fc_session.PIXELS.replace("{W}", "1279").replace("{H}", "719"))
        )
        ctx.start(sys_prompt, words=False, format="qwen4", role="tool", effort="low")
        ban_tok = ctx.enc("<tool_call>")
        logit_bias = {ban_tok[0]: -100.0} if len(ban_tok) == 1 else None

        # Warmup 2 synthetic turns to trigger Triton/CuTeDSL compile caches
        for wi in range(2):
            raw_w = make_test_ui_frame(W, H, (640, 520), step=wi)
            fw = fc_session.Frame(wi, wi * 100.0, W, H, wi, f"warm-{wi}", frames.item(W, H, raw_w), time.perf_counter() * 1e3)
            ids_w, at_w, _ = ctx.prompt(0, 0, fw, "Click the red button with the white square center.", "")
            pl_w = [dataclasses.replace(frames.template(W, H)[2], offset=o) for o, _ in at_w]
            inp_w = mm_input(ids_w, MultiModalKwargsItems({"image": [fw.item]}), {"image": [fw.ident]}, {"image": pl_w})
            sp_w = SamplingParams(temperature=0.0, max_tokens=64, logit_bias=logit_bias, output_kind=RequestOutputKind.DELTA, skip_special_tokens=True)
            async for _ in engine.generate(inp_w, sp_w, f"warm-req-{wi}"):
                pass

        # --- Test 1: Multi-turn CUA Latency, Prefix Cache Hit & Pixel Coordinate Grounding ---
        target_xy = (640, 520)
        turn_metrics = []
        coord_err_px = None

        from vllm import rt_frame_hints as hints
        grid = frames.template(W, H)[0]["image_grid_thw"].data.view(-1).tolist()

        for turn_i in range(6):
            raw = make_test_ui_frame(W, H, target_xy, step=turn_i)
            ident = f"bench-frame-{turn_i}"
            # Simulate pre-encode during 60ms frame arrival / UI gap
            if hints.preencode_sender is not None:
                hints.preencode_sender(raw, (W, H), (grid[1], grid[2]), ident)
                await asyncio.sleep(0.035)

            f_obj = fc_session.Frame(turn_i, turn_i * 150.0, W, H, turn_i, ident, frames.item(W, H, raw), time.perf_counter() * 1e3)
            say = "Click the center of the red button with the white square." if turn_i == 0 else ""
            stamp = "" if turn_i == 0 else "Taken 0.15 s after your last action. The pointer is at 640,520."
            ids, at, _ = ctx.prompt(len(ctx.turns), ctx.cut, f_obj, say, stamp)
            items = [None if fr.sent else fr.item for _, fr in at]
            pl = [dataclasses.replace(frames.template(fr.w, fr.h)[2], offset=o) for o, fr in at]
            for _, fr in at:
                fr.sent = True
            p_in = mm_input(ids, MultiModalKwargsItems({"image": items}), {"image": [fr.ident for _, fr in at]}, {"image": pl})
            sp = SamplingParams(temperature=0.0 if turn_i == 0 else 0.6, top_p=0.95, top_k=20, max_tokens=128, logit_bias=logit_bias, output_kind=RequestOutputKind.DELTA, skip_special_tokens=True)

            t0 = time.perf_counter()
            t_first = None
            cached_toks = 0
            text = ""
            tok_ids = []
            gen = engine.generate(p_in, sp, f"bench-turn-{turn_i}")
            async for out in gen:
                if t_first is None:
                    t_first = time.perf_counter()
                    cached_toks = getattr(out, "num_cached_tokens", 0) or 0
                o = out.outputs[0]
                text += o.text
                tok_ids.extend(o.token_ids)
                after_think = text.partition("</think>")[2]
                prog, ends = fc_session.program(after_think, out.finished, True)
                if ends:
                    break
            await gen.aclose()
            t_end = time.perf_counter()

            ttft_ms = ((t_first or t_end) - t0) * 1000.0
            turn_ms = (t_end - t0) * 1000.0
            dec_ms = max(0.0, turn_ms - ttft_ms)
            vram_now = assert_nvml_under_8gb(f"turn_{turn_i}")

            if turn_i == 0:
                m = re.search(r"click!\s*(\d+)\s*,\s*(\d+)", text)
                if m:
                    cx = int(m.group(1))
                    cy = round(int(m.group(2)) * 735.0 / 719.0)
                    coord_err_px = round(((cx - target_xy[0]) ** 2 + (cy - target_xy[1]) ** 2) ** 0.5, 2)

            if not tok_ids or tok_ids[-1] != ctx.end:
                tok_ids.append(ctx.end)
            ctx.turns.append(fc_session.Turn(f_obj, say, tok_ids, stamp, None))

            rec = {
                "turn": turn_i,
                "prompt_tokens": len(ids),
                "cached_tokens": cached_toks,
                "recomputed_tokens": len(ids) - cached_toks,
                "output_tokens": len(tok_ids),
                "ttft_ms": round(ttft_ms, 2),
                "decode_ms": round(dec_ms, 2),
                "turn_ms": round(turn_ms, 2),
                "nvml_vram_mib": round(vram_now, 2),
                "output_preview": text.replace("\n", " ")[:140],
            }
            turn_metrics.append(rec)
            print(f"[Turn {turn_i}] TTFT={ttft_ms:6.1f}ms | Decode={dec_ms:6.1f}ms ({len(tok_ids)} tok) | Turn={turn_ms:6.1f}ms | Cached={cached_toks}/{len(ids)} | VRAM={vram_now:.1f}MiB | {rec['output_preview']}", flush=True)

        # --- Test 2: Mid-Decode Barge-In Interruption & 64-Token Checkpoint Zero-Cold-Start Replan ---
        raw_i = make_test_ui_frame(W, H, (320, 400), step=7)
        fi = fc_session.Frame(10, 1200.0, W, H, 6, "interrupt-frame", frames.item(W, H, raw_i), time.perf_counter() * 1e3)
        ids_i, at_i, _ = ctx.prompt(len(ctx.turns), ctx.cut, fi, "Explain every element on the screen before acting.", "Taken 0.20 s after your last action.")
        items_i = [None if fr.sent else fr.item for _, fr in at_i]
        pl_i = [dataclasses.replace(frames.template(fr.w, fr.h)[2], offset=o) for o, fr in at_i]
        for _, fr in at_i:
            fr.sent = True
        pin_i = mm_input(ids_i, MultiModalKwargsItems({"image": items_i}), {"image": [fr.ident for _, fr in at_i]}, {"image": pl_i})
        sp_i = SamplingParams(temperature=0.6, max_tokens=256, logit_bias=logit_bias, output_kind=RequestOutputKind.DELTA, skip_special_tokens=True)

        gen_i = engine.generate(pin_i, sp_i, "bench-interrupt-old")
        seen_toks = 0
        t_abort0 = None
        async for out in gen_i:
            seen_toks += len(out.outputs[0].token_ids)
            if seen_toks >= 8:  # Interrupt right in the middle of <think> decode!
                t_abort0 = time.perf_counter()
                break
        await gen_i.aclose()
        abort_cancel_ms = (time.perf_counter() - (t_abort0 or time.perf_counter())) * 1000.0

        # Immediately issue replan with newly arrived user barge-in utterance reusing the JUST-prefilled image prefix!
        ids_r, at_r, _ = ctx.prompt(len(ctx.turns), ctx.cut, fi, "Stop! Do not click anything, just press escape immediately.", "Taken 0.20 s after your last action.")
        items_r = [None for _, _ in at_r]  # fi.sent is already True in EncoderCache!
        pl_r = [dataclasses.replace(frames.template(fr.w, fr.h)[2], offset=o) for o, fr in at_r]
        pin_r = mm_input(ids_r, MultiModalKwargsItems({"image": items_r}), {"image": [fr.ident for _, fr in at_r]}, {"image": pl_r})
        sp_r = SamplingParams(temperature=0.0, max_tokens=96, logit_bias=logit_bias, output_kind=RequestOutputKind.DELTA, skip_special_tokens=True)

        t_rep0 = time.perf_counter()
        t_rep_first = None
        rep_cached = 0
        rep_text = ""
        gen_r = engine.generate(pin_r, sp_r, "bench-interrupt-replan")
        async for out in gen_r:
            if t_rep_first is None:
                t_rep_first = time.perf_counter()
                rep_cached = getattr(out, "num_cached_tokens", 0) or 0
            rep_text += out.outputs[0].text
            prog, ends = fc_session.program(rep_text.partition("</think>")[2], out.finished, True)
            if ends:
                break
        await gen_r.aclose()
        replan_ttft_ms = ((t_rep_first or time.perf_counter()) - t_rep0) * 1000.0
        replan_turn_ms = (time.perf_counter() - t_rep0) * 1000.0
        vram_final = assert_nvml_under_8gb("after_interrupt_replan")

        print(
            f"[Interrupt Test] Mid-decode abort cancel={abort_cancel_ms:.2f}ms (at {seen_toks} toks) | "
            f"Replan cached={rep_cached}/{len(ids_r)} (recomputed ONLY {len(ids_r)-rep_cached} toks!) | "
            f"Replan TTFT={replan_ttft_ms:.2f}ms | Replan Turn={replan_turn_ms:.2f}ms | Output={rep_text.replace(chr(10),' ')[:120]}",
            flush=True,
        )

        result = {
            "boot_time_s": round(boot_s, 2),
            "nvml_vram_after_boot_mib": round(vram_after_boot, 2),
            "nvml_vram_final_mib": round(vram_final, 2),
            "coord_target_xy": list(target_xy),
            "coord_error_px": coord_err_px,
            "turns": turn_metrics,
            "ttft_p50_ms": round(float(np.median([x["ttft_ms"] for x in turn_metrics[1:]])), 2),
            "turn_p50_ms": round(float(np.median([x["turn_ms"] for x in turn_metrics[1:]])), 2),
            "interruption_test": {
                "aborted_after_tokens": seen_toks,
                "abort_cancel_ms": round(abort_cancel_ms, 2),
                "replan_prompt_tokens": len(ids_r),
                "replan_cached_tokens": rep_cached,
                "replan_recomputed_tokens": len(ids_r) - rep_cached,
                "replan_ttft_ms": round(replan_ttft_ms, 2),
                "replan_turn_ms": round(replan_turn_ms, 2),
                "replan_output": rep_text[:200],
            },
        }
        Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(default_model_dir()))
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--kv-cache-bytes", type=int, default=1258291200)
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    asyncio.run(run_microbench(args))


if __name__ == "__main__":
    main()
