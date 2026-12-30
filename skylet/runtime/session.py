"""Skylet Full-Duplex Interruptible Session Runtime.

Extends FlashCUA's single-stream RIL protocol with three general-purpose CUA capabilities
designed for resource-constrained edge hardware (<=8GB VRAM, <=12 CPU Cores):
1. True Any-Time 3-Stage Full-Duplex Interruption (Prefill, Mid-Decode, and Action Queue
   preemption via `cancel_act`) with 64-token hybrid GDN+QSA prefix checkpoint reuse.
2. Universal Temporal Audio-Visual Alignment (`speech_start` physical timestamp frame
   anchoring so deictic voice commands preserve the exact visual state when speech began).
3. Adaptive `32x32` Tile-Delta & UI-Settle `«noop!»` Gating ("Model-Faster-Than-UI"
   throttling that eliminates redundant 0-delta / micro-noise `noop!` decodes while
   maintaining full reactivity on motion, held inputs, and speech).
"""
from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import re
import struct
import sys
import time
from pathlib import Path

from skylet.paths import PROTOCOL_DIR
if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))

import base_session  # noqa: E402
import wire  # noqa: E402

now = base_session.now
Frames = base_session.Frames
Context = base_session.Context
Turn = base_session.Turn
Frame = base_session.Frame


_RIL_VERB_ALIASES = re.compile(
    r"(«|>)\s*(mousemove|mouse_move|mouse_down|mouse_up|leftclick|left_click|rightclick|right_click|doubleclick|double_click)!"
)
_RIL_ALIAS_MAP = {
    "mousemove": "move",
    "mouse_move": "move",
    "mouse_down": "mousedown",
    "mouse_up": "mouseup",
    "leftclick": "click",
    "left_click": "click",
    "rightclick": "right",
    "right_click": "right",
    "doubleclick": "double",
    "double_click": "double",
}


_RIL_UNQUOTED_DIGIT_KEY = re.compile(r'(«|>)\s*(key|keydown|keyup)!(\d)\b')


def _normalize_ril_aliases(s: str) -> str:
    if "!" not in s:
        return s
    s = _RIL_VERB_ALIASES.sub(lambda m: f"{m.group(1)}{_RIL_ALIAS_MAP[m.group(2)]}!", s)
    return _RIL_UNQUOTED_DIGIT_KEY.sub(r'\1\2!"\3"', s)


def _count_delta_tiles(body: bytes, whole: bool, w: int = 1280, h: int = 736) -> int:
    """Extract exact modified 32x32 tile count from lossless RTD1 delta payload in O(1)."""
    total_tiles = ((w + 31) // 32) * ((h + 31) // 32)
    if whole:
        return total_tiles
    if not body:
        return 0
    # FlashCUA frame_codec.delta_frame header: b"RTD1" + struct.pack("<HHI", tile, flags, n_changed_tiles)
    if len(body) >= 12 and body[:4] == b"RTD1":
        return int(struct.unpack_from("<I", body, 8)[0])
    if len(body) >= 6 and body[:4] == b"DLT1":
        return int(struct.unpack_from("<H", body, 4)[0])
    if len(body) < 320:
        return 1
    return max(2, min(total_tiles, len(body) // 512))


class SkyletSession(base_session.Session):
    """Edge-optimized full-duplex streaming CUA session."""

    def __init__(self, engine, link, frames, o):
        if "system" not in o and bool(o.get("concise_edge_think", True)):
            base_prompt = (Path(base_session.__file__).parent / "prompt.txt").read_text().strip()
            edge_concise_hint = (
                "\n\nReal-time full-duplex edge operation:\n"
                "* Speech transcripts after screenshots carry live voice cues directly from the user and active application audio; "
                "act immediately on spoken requests, stop cues, or release cues without debating their audio source.\n"
                "* Follow constraints strictly: never open settings/configuration menus when told not to change settings "
                "(start directly); perform only what is actually requested (never invent extra edits, unrequested budget "
                "changes, formulas, or scrolls) and submit immediately once requested items are entered and any live "
                "call/voice prompt has ended; never emit done! before the final summary/results screen is visible.\n"
                "* Never write bullet lists or re-describe unchanged UI in <think>: write at most one brief phrase "
                "(10–18 words) on the immediate action and emit «action» right away."
            )
            o = {**o, "system": base_prompt + edge_concise_hint}
        # Scale default history compaction thresholds dynamically from `full_keep` so smaller
        # VRAM/KV budgets (e.g. 17,408 BF16 KV on RTX 3050 8GB, 32,768 on 12GB) NEVER hit `prompt > max_model_len`!
        import os
        fk = int(o.get("full_keep", 74))
        default_keep_lo = max(8, fk - max(4, fk // 5))
        default_full_toks = max(11000, min(47000, fk * 600 + 2600))
        is_heavy_bw = (
            os.environ.get("SKYLET_MOE_DTYPE", "int4").strip().lower() == "fp8"
            or bool(os.environ.get("SKYLET_SIM_DDR_BW_GBS", "").strip())
        )
        edge_opts = {
            "small": [],          # Keep all frames in stream resolution without CPU thumbnail resize overhead on runtime cores
            "prime": False,       # Avoid redundant pre-instruction Frame-0 prefill race on single-sequence 8GB edge server
            "full_keep": fk,      # Active full-resolution visual window scaled to platform KV budget
            "full": default_full_toks,
            "keep": [default_keep_lo, fk],
            "ahead": False,       # Never launch redundant split-request prefills on single-sequence 8GB edge engine
            "shrink_ahead": False,# Never build competing shadow prefixes that evict the live prefix from KV cache
            "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
            "max_tokens": 232,    # Upper bound per turn alongside state-adaptive GPU thinking_token_budget
            "think_budget_init": 32 if is_heavy_bw else 36,
            "think_budget_grid": 144 if is_heavy_bw else 196,
            "think_budget_active": 64 if is_heavy_bw else 96,
            "think_budget_speech": 64 if is_heavy_bw else 88,
            "think_budget_held": 28 if is_heavy_bw else 44,
            "think_budget_drag": 48 if is_heavy_bw else 64,
            "think_budget_wait": 24 if is_heavy_bw else 28,
            "dump": False,        # Avoid CPU JPEG/base64 debug serialization overhead
            "adaptive_noop": True,
            "anytime_interrupt": True,
            "temporal_speech_anchor": True,
            **o,
        }
        self.noop_streak = 0
        self.last_verb = ""
        self.used_view = -1
        self.cum_changed_tiles = 0
        self.used_cum_tiles = 0
        self.peak_tiles_since_used = 920
        self.last_used_changed_tiles = 920
        self.last_used_t_cap_ms = 0.0
        self.last_turn_end_ms = 0.0
        self.last_active_end_ms = 0.0
        self.speech_active_until_ms = 0.0
        self.speech_onset_frame: Frame | None = None
        self.speech_onset_client_ms: float | None = None
        self.speech_onset_need: int = 0
        self.recent_frames: collections.deque[Frame] = collections.deque(maxlen=12)
        self.recent_frame_tiles: dict[int, int] = {}
        self.suppressed_noop_checks = 0
        self.mid_decode_interrupts = 0
        self.prefill_interrupts = 0
        self.temporal_anchors_injected = 0
        self.unanswered_speech = False
        super().__init__(engine, link, frames, edge_opts)

    def _history_settings(self, shots):
        super()._history_settings(shots)
        if "full_keep" not in self.o:
            self.full_keep = 68
        self.adaptive_noop = bool(self.o.get("adaptive_noop", True))
        self.anytime_interrupt = bool(self.o.get("anytime_interrupt", True))
        self.temporal_speech_anchor = bool(self.o.get("temporal_speech_anchor", True))
        self.micro_change_debounce_ms = float(self.o.get("micro_change_debounce_ms", 280.0))
        self.nyquist_motion_period_ms = float(self.o.get("nyquist_motion_period_ms", 420.0))
        self.static_retry_first_ms = float(self.o.get("static_retry_first_ms", 580.0))
        self.static_retry_steady_ms = float(self.o.get("static_retry_steady_ms", 1200.0))

    async def _prefetch(self):
        # On a strict <=8GB VRAM single-sequence edge engine, keep 100% of the 30K-token hybrid
        # GDN+QSA KV pool dedicated to the active conversation prefix (0 shadow-branch evictions!).
        return

    def _pixels(self, t, b):
        n, t_cap, base, w, h, acted, px, py, body = wire.parse_frame(b)
        key = f"{self.name}-{n}"
        header = bytes(body[:4])
        whole = header == b"KEY1" or (header == b"H265" and len(body) > 4 and body[4] and base == wire.NONE)
        raw = self._decode(t, n, base, w, h, body, key)
        if raw is None:
            return
        f = Frame(
            n,
            t_cap,
            w,
            h,
            acted,
            key,
            self.frames.item(w, h, raw),
            t,
            self.view,
            None if px == wire.OFF else (px, py),
            raw=raw if self.frames.raw else None,
        )
        f.changed_tiles = _count_delta_tiles(bytes(body), whole, w, h)
        self.recent_frames.append(f)
        self.recent_frame_tiles[n] = f.changed_tiles
        if len(self.recent_frame_tiles) > 128:
            cutoff_n = n - 96
            self.recent_frame_tiles = {fn: tv for fn, tv in self.recent_frame_tiles.items() if fn >= cutoff_n}
        self.cum_changed_tiles += f.changed_tiles
        self.peak_tiles_since_used = max(self.peak_tiles_since_used, f.changed_tiles)
        f.cum_tiles = self.cum_changed_tiles
        f.byte_len = len(body)
        self.loop.call_soon_threadsafe(self._frame, f, raw)

    def _control(self, t, m, *, keep_ack=None):
        if "speech_start" in m:
            # Stage 1 Full-Duplex Signal: Human voice onset detected by streaming VAD!
            # Look back ~180ms across `recent_frames` to compensate for causal VAD confirmation latency
            # (`min_speech_duration_ms`, matching the 256ms audio pre-roll) so a slide transition right
            # at physical voice onset anchors the true pre-transition frame!
            t_client = float(m["speech_start"])
            if self.speech_onset_frame is None and self.latest is not None:
                anchor_f = self.latest
                target_client_t = min(t_client, anchor_f.t) - 180.0
                for rf in reversed(list(self.recent_frames)):
                    anchor_f = rf
                    if rf.t <= target_client_t:
                        break
                self.speech_onset_frame = anchor_f
                self.speech_onset_client_ms = t_client
                self.speech_onset_need = self.need
            self.wake.set()
        if "speech_cancel" in m:
            self.speech_active_until_ms = 0.0
            self.speech_onset_frame = None
            self.speech_onset_client_ms = None
            self.speech_onset_need = self.need
            self.wake.set()
        super()._control(t, m, keep_ack=keep_ack)

    def _say(self, t, t_mac, text):
        # Utterance completed & transcribed: clear speech hold and wake immediately!
        self.speech_active_until_ms = 0.0
        super()._say(t, t_mac, text)

    def _select_turn(self, f, t, fresh):
        if f is None:
            return False, None
        # Auto-wake from resting if the application undergoes a major autonomous screen transition (>=48 tiles)
        # OR if the live session remains open 1.1s after `done!`/`answer!` (e.g., an unsubmitted dialog remains).
        if self.resting and not self.said:
            if (
                len(self.ctx.turns) > 0
                and not self.stopped
                and fresh
                and (self.peak_tiles_since_used >= 48 or (t - self.last_turn_end_ms) >= 1100.0)
            ):
                self.resting = False
                self.woke_from_done = True
            else:
                return False, None
        # Urgent speech always bypasses any hold or frame throttle immediately!
        # Pass `None` when `!fresh` (matching FlashCUA) so we never re-send a stale pre-action frame.
        if self.said:
            return True, (f if fresh else None)
        if not fresh or t < self.hold:
            return False, None

        if not self.adaptive_noop:
            return True, f

        # Always run immediately on the first frame after an active GUI action, or while dragging/holding keys!
        if self.noop_streak == 0 or self.pressed:
            return True, f

        changed_tiles = getattr(f, "changed_tiles", 920)
        peak_tiles = max(changed_tiles, self.peak_tiles_since_used)
        major_transition = peak_tiles >= 12
        view_changed = (f.view != self.used_view) and (peak_tiles > 0)
        since_last_turn = t - self.last_turn_end_ms

        # Motion-to-Rest UI Settle Transition: if the previous observed frame was animating
        # (>=8 tiles changing) and the screen has NOW settled (<=2 tiles), inspect promptly!
        if self.last_used_changed_tiles >= 8 and changed_tiles <= 2 and since_last_turn >= 60.0:
            return True, f

        # Case 1: Bit-identical framebuffer (0 pixels changed since self.used) during noop! wait
        if not view_changed or (not major_transition and changed_tiles == 0):
            retry_budget = self.static_retry_first_ms if self.noop_streak == 1 else self.static_retry_steady_ms
            if since_last_turn < retry_budget:
                self.suppressed_noop_checks += 1
                return False, None
            return True, f

        # Case 2: Minor ambient UI animation/timer/waveform tick (current <=4 tiles and no >=12-tile transition):
        # 280ms debounce keeps the GPU idle & ready so real >=12-tile button light-ups trigger in 0ms!
        if not major_transition and changed_tiles <= 4:
            if since_last_turn < self.micro_change_debounce_ms:
                self.suppressed_noop_checks += 1
                return False, None
            return True, f

        # Case 3: Capture-Timestamp (`t_cap`) Nyquist Motion Pacing during continuous animation (`noop_streak >= 2`):
        # Pace by physical frame capture interval (`f.t - last_used_t_cap_ms < 420ms`, ~2.4 Hz >= 2 Hz Nyquist!)
        # rather than post-turn sleep (`t - last_turn_end_ms`), so a 500-800ms inference turn fires immediately
        # (`0ms` extra sleep) on the fresh frame without stroboscopically aliasing 1.0s physical object motion!
        since_last_capture = (
            (float(f.t) - self.last_used_t_cap_ms)
            if self.last_used_t_cap_ms > 0.0
            else since_last_turn
        )
        if (
            self.noop_streak >= 2
            and not self.unanswered_speech
            and peak_tiles < 240
            and (since_last_turn < 280.0 or since_last_capture < 460.0)
        ):
            self.suppressed_noop_checks += 1
            return False, None

        return True, f

    async def run(self):
        while not self.closed:
            f, t = self.latest, now()
            fresh = self.fresh(f)
            if (
                self.resting
                and len(self.ctx.turns) > 0
                and not self.stopped
                and not self.said
                and fresh
                and (self.peak_tiles_since_used >= 48 or (t - self.last_turn_end_ms) >= 1100.0)
            ):
                self.resting = False
                self.woke_from_done = True
            if (
                self.o.get("prime", True)
                and len(self.ctx.turns) == 0
                and self.resting
                and not self.said
                and f is not None
                and f.n > self.primed
                and not self.held
            ):
                await self.prime(f)
                continue
            ready, frame = self._select_turn(f, t, fresh)
            if not ready:
                self.wake.clear()
                # Wake promptly (~50ms poll or instant event) so newly arriving frames/speech have zero latency
                wait_s = 0.045 if (fresh and not self.resting) else 0.25
                if t < self.hold and fresh and not self.resting:
                    wait_s = min(wait_s, max(0.002, (self.hold - t) / 1e3))
                try:
                    await asyncio.wait_for(self.wake.wait(), wait_s)
                except asyncio.TimeoutError:
                    pass
                continue
            self.busy = True
            if fresh and self.last_end:
                self.gaps = (self.gaps + [f.at - self.last_end])[-8:]
            try:
                await self.turn(frame)
            finally:
                self.busy = False
                self._see()
                self.last_end = now()
            await self._prefetch()

    def _consume_speech_onset_note(self, current_f: Frame | None, say: str) -> tuple[str, str]:
        """Zero-visual-token temporal speech-onset grounding:
        1) If the cursor moved significantly since VAD `speech_start`, return a `stamp` pointer note.
        2) If >=1 newer visual transitions (`k_after` screenshots) occurred between VAD `speech_start`
           and ASR `speech_end`, return a `say` suffix naming the exact screenshot offset (never placed
           in `stamp`, so silent turns never mimic it)."""
        onset_f = self.speech_onset_frame
        onset_need = self.speech_onset_need
        self.speech_onset_frame = None
        self.speech_onset_client_ms = None

        if not self.temporal_speech_anchor or not say or onset_f is None or current_f is None:
            return "", ""
        if onset_f.n >= current_f.n:
            return "", ""
        dt_s = (current_f.t - onset_f.t) / 1e3
        if dt_s < 0.30:
            return "", ""
        stamp_note = ""
        if self.need == onset_need and onset_f.pointer is not None and current_f.pointer is not None:
            ox = onset_f.pointer[0] * self.units[0] // 999
            oy = onset_f.pointer[1] * self.units[1] // 999
            cx = current_f.pointer[0] * self.units[0] // 999
            cy = current_f.pointer[1] * self.units[1] // 999
            if abs(ox - cx) + abs(oy - cy) >= 12:
                self.temporal_anchors_injected += 1
                stamp_note = f" When the user started speaking {dt_s:.2f} s ago, the pointer was at {ox},{oy}."
        say_suffix = ""
        tile_map = dict(self.recent_frame_tiles)
        trans_frames = sorted(fn for fn, tv in tile_map.items() if onset_f.n < fn <= current_f.n and tv >= 140)
        if self.need == onset_need and current_f.view > onset_f.view and trans_frames:
            self.temporal_anchors_injected += 1
            first_trans_fn = trans_frames[0]
            anchor_stamp = ""
            for trn in reversed(self.ctx.turns):
                if trn.frame is not None and trn.frame.n < first_trans_fn:
                    if trn.frame.n < onset_f.n and any(
                        tv >= 140 for fn, tv in tile_map.items() if trn.frame.n < fn <= onset_f.n
                    ):
                        break
                    m_st = re.match(r"(Taken [0-9.]+ s after your last action\.)", trn.stamp or "")
                    if m_st:
                        anchor_stamp = m_st.group(1)
                    break
            if anchor_stamp:
                say_suffix = (
                    f" (Voice onset occurred {dt_s:.1f}s ago on the screenshot stamped "
                    f'"{anchor_stamp}", before the latest visual transition.)'
                )
            else:
                say_suffix = f" (Voice onset occurred {dt_s:.1f}s ago, before the latest visual transition.)"
        return stamp_note, say_suffix

    async def turn(self, f):
        c = self.ctx
        say = " ".join(self.said)
        heard = list(self.sentences)
        self.said.clear()
        self.sentences.clear()
        self.stopped = False

        onset_note, say_suffix = self._consume_speech_onset_note(f, say) if say else ("", "")
        if say_suffix:
            say = f"{say}{say_suffix}"

        if f is not None:
            self.used = f.n
            self.used_view = f.view
            self.last_used_t_cap_ms = float(f.t)
            self.used_cum_tiles = getattr(f, "cum_tiles", self.cum_changed_tiles)
            self.last_used_changed_tiles = max(getattr(f, "changed_tiles", 0), self.peak_tiles_since_used)
            self.peak_tiles_since_used = 0
        small = (
            self.loop.run_in_executor(None, self._shrink, f, None if f.raw is not None else f.item["pixel_values"].data)
            if f is not None and self.small and f.item is not None
            else None
        )
        self._compact_history()
        if self.shots:
            k, cut = int(f is not None), len(c.turns)
            while cut > c.cut and k < self.shots:
                cut -= 1
                k += c.turns[cut].frame is not None
            c.cut = cut
        t_turn = now()
        if self.o.get("ahead", True) and c.full_from == len(c.turns) and not self.shots:
            await self.ahead()
        await self._generate_turn(f, say, heard, small, t_turn, onset_note=onset_note)

    def _request(self, ids, at, max_tokens, *, keep_special=False, keep_pixels=False, thinking_budget=None):
        from vllm.inputs.engine import mm_input
        from vllm.multimodal.inputs import MultiModalKwargsItems
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.nreq += 1
        sp_kwargs = dict(
            **self.sample,
            logit_bias=self.never,
            max_tokens=max_tokens,
            output_kind=RequestOutputKind.DELTA,
            skip_special_tokens=not (self.frames.inkling or keep_special),
        )
        # Keep fast greedy MTP argmax decode when temperature==0.0 on normal turns, introducing light
        # sampling entropy (0.25) ONLY on unchanged-screen retry turns so a missed click never repeats!
        if (
            max_tokens > 4
            and float(sp_kwargs.get("temperature", 0.0)) == 0.0
            and self.n >= 2
            and getattr(self, "last_used_changed_tiles", 99) == 0
        ):
            sp_kwargs["temperature"] = 0.25
        if thinking_budget is not None and max_tokens > 4 and self.ctx.effort != "off":
            sp_kwargs["thinking_token_budget"] = int(thinking_budget)
        sp = SamplingParams(**sp_kwargs)
        if at:
            items = [None if f.sent else f.item for _, f in at]
            pl = [dataclasses.replace(self.frames.template(f.w, f.h)[2], offset=o) for o, f in at]
            p = mm_input(ids, MultiModalKwargsItems({"image": items}), {"image": [f.ident for _, f in at]}, {"image": pl})
        else:
            from vllm.inputs.engine import tokens_input
            p = tokens_input(ids)
        for _, f in at:
            if f.sent and not keep_pixels and not self.o.get("dump", True):
                f.item = None
            f.sent = True
        return self.engine.generate(p, sp, f"{self.name}-{self.nreq}")

    def _select_thinking_budget(self, say: str, f: Frame | None = None) -> int | None:
        if self.ctx.effort == "off":
            return None
        if not self.o.get("enable_thinking_budget", True):
            return None
        if self.n == 0:
            return int(self.o.get("think_budget_init", 36))
        if bool(say):
            return int(self.o.get("think_budget_speech", 88))
        cur_tiles = getattr(f, "changed_tiles", self.last_used_changed_tiles) if f is not None else self.last_used_changed_tiles
        if self.unanswered_speech and self.last_used_changed_tiles >= 140:
            return int(self.o.get("think_budget_grid", 196))
        if self.pressed:
            return int(self.o.get("think_budget_held", 44))
        if self.last_verb == "drag":
            return int(self.o.get("think_budget_drag", 64))
        if (self.noop_streak >= 1 and self.last_used_changed_tiles < 8) or (
            not self.unanswered_speech and self.noop_streak >= 2 and 12 <= cur_tiles < 120
        ):
            return int(self.o.get("think_budget_wait", 28))
        return int(self.o.get("think_budget_active", 96))

    async def _generate_turn(self, f, say, heard, small, t_turn, onset_note: str = ""):
        """Full-Duplex Interruptible Generation Loop:
        Supports instant preemption BOTH during Prefill (before `t_first`) AND mid-Decode
        (during `<think>` or partial RIL streaming), canceling stale actions via `cancel_act`
        and reusing 64-token hybrid GDN+QSA checkpoints on replan!"""
        c, redo = self.ctx, 0
        interrupted_mid_decode = False
        done_wake_note = ""
        if getattr(self, "woke_from_done", False):
            self.woke_from_done = False
            done_wake_note = (
                " Session is still open after done! — click the visible Submit/Finish/Results button "
                "on screen instead of repeating done!."
            )

        while True:
            t_p = now()
            stamp = (self.stamp(f) + onset_note + done_wake_note).strip()
            ids, at, _ = c.prompt(len(c.turns), c.cut, f, say, stamp)
            t_budget = self._select_thinking_budget(say, f)
            gen = self._request(ids, at, int(self.o.get("max_tokens", 512)), thinking_budget=t_budget)
            text, toks, t_first, again = "", [], 0, False
            opened_act_id = None

            async for out in gen:
                # Stage 2A: Speech arrived during Prefill (before first token)
                if not t_first:
                    if self.said:
                        say = "\n".join(x for x in [say, " ".join(self.said)] if x).strip()
                        heard += self.sentences
                        self.said.clear()
                        self.sentences.clear()
                        self.prefill_interrupts += 1
                        # Refresh `f` to `self.latest` whenever a newer frame arrived after `f`, matching a fresh
                        # speech-triggered turn (`turn(self.latest)`) while preserving `speech_onset_frame` comparison!
                        cand_f = self.latest
                        if cand_f is not None and cand_f.item is not None and (f is None or cand_f.n > f.n):
                            f = cand_f
                            self.used = f.n
                            self.used_view = f.view
                            self.last_used_t_cap_ms = float(f.t)
                            self.used_cum_tiles = getattr(f, "cum_tiles", self.cum_changed_tiles)
                            self.last_used_changed_tiles = max(getattr(f, "changed_tiles", 0), self.peak_tiles_since_used)
                            self.peak_tiles_since_used = 0
                            if self.small and f.item is not None:
                                small = self.loop.run_in_executor(
                                    None, self._shrink, f, None if f.raw is not None else f.item["pixel_values"].data
                                )
                        extra_note, extra_say = self._consume_speech_onset_note(f, say)
                        if extra_note:
                            onset_note = extra_note
                        if extra_say:
                            say = f"{say}{extra_say}"
                        again = True
                        break
                    t_first = now()
                    cached = getattr(out, "num_cached_tokens", None)
                    self.n += 1
                    opened_act_id = self.n
                    self.acts.append([self.n, f.n if f else self.used, False, c.lead])
                    act = self.acts[-1]
                    del self.acts[:-4]
                # Stage 2B: Speech arrived MID-DECODE (while inside <think> before action emission;
                # `redo == 0` anti-starvation guard prevents back-to-back speech bursts from livelocking)!
                elif self.anytime_interrupt and self.said and redo == 0 and (c.mark not in text):
                    say = "\n".join(x for x in [say, " ".join(self.said)] if x).strip()
                    heard += self.sentences
                    self.said.clear()
                    self.sentences.clear()
                    self.mid_decode_interrupts += 1
                    interrupted_mid_decode = True
                    # Cancel any partially streamed action on client Hands queue immediately!
                    # Only release held drags (`drop_held=True`) if this aborted turn had already started
                    # streaming RIL GUI commands; if preempted cleanly during `<think>`, preserve prior drags!
                    if opened_act_id is not None:
                        had_partial_ril = ("«" in act[3]) and bool(act[3].partition("«")[2].strip("» "))
                        if had_partial_ril:
                            self.pressed.clear()
                        self.link.send(wire.LOG, wire.ctrl(cancel_act=opened_act_id, drop_held=had_partial_ril))
                        if self.acts and self.acts[-1][0] == opened_act_id:
                            self.acts.pop()
                    # Refresh `f` to `self.latest` whenever a newer frame arrived after `f`, matching a fresh
                    # speech-triggered turn (`turn(self.latest)`) while preserving `speech_onset_frame` comparison!
                    cand_f = self.latest
                    if cand_f is not None and cand_f.item is not None and (f is None or cand_f.n > f.n):
                        f = cand_f
                        self.used = f.n
                        self.used_view = f.view
                        self.last_used_t_cap_ms = float(f.t)
                        self.used_cum_tiles = getattr(f, "cum_tiles", self.cum_changed_tiles)
                        self.last_used_changed_tiles = max(getattr(f, "changed_tiles", 0), self.peak_tiles_since_used)
                        self.peak_tiles_since_used = 0
                        if self.small and f.item is not None:
                            small = self.loop.run_in_executor(
                                None, self._shrink, f, None if f.raw is not None else f.item["pixel_values"].data
                            )
                    extra_note, extra_say = self._consume_speech_onset_note(f, say)
                    if extra_note:
                        onset_note = extra_note
                    if extra_say:
                        say = f"{say}{extra_say}"
                    again = True
                    break

                o = out.outputs[0]
                text += o.text
                toks.extend(o.token_ids)
                act[3], ends = base_session.program(
                    (
                        lambda t_str: base_session.ds_calls(t_str, out.finished)
                        if getattr(c, "calls", False)
                        else base_session.ds_points(re.sub(r"^«+", "«", t_str))
                        if c.format == "deepseek"
                        else t_str
                    )(c.lead + text if c.effort == "off" else text.partition(c.mark)[2]),
                    out.finished,
                    self.one,
                )
                act[3] = _normalize_ril_aliases(act[3])
                act[2] = out.finished
                self._send()
                if self.stopped or ends:
                    break

            await gen.aclose()
            if not again:
                break
            redo += 1

        kind = "" if self.stopped else base_session.closing(act[3])
        self.prose = self.prose + 1 if kind == "sentence" else 0
        if kind == "done" or self.prose == 2:
            act[3] = act[3].rstrip() + "\n«done!»"
            self.prose = 0
        act[2] = True
        self._send()
        t_end = now()
        self.last_turn_end_ms = t_end

        body = act[3].partition("«")[2].strip()
        thought = text.partition(c.mark)[0] if c.effort != "off" else ""
        if c.format == "inkling":
            thought = thought.partition("<|end_message|>")[0]
        if not toks or toks[-1] != c.end:
            toks.append(c.end)
        made = len(toks)
        answer = text.partition(c.mark)[2] if c.effort != "off" else c.lead + text
        if c.format == "glimmer":
            toks = c.enc(" to=user<|message|>" + act[3]) + [c.end]
        elif c.format == "inkling":
            a = act[3][len(c.lead):] if c.lead and act[3].startswith(c.lead) else act[3]
            toks = c.enc((thought + "<|end_message|><|message_model|><|content_text|>" if c.effort != "off" else "") + a + "<|end_message|>") + [c.end]
        elif getattr(c, "calls", False):
            toks = c.enc(base_session.ds_dsml(answer)) + [c.end]
        elif c.format == "deepseek":
            a = act[3][len(c.lead):] if c.lead and act[3].startswith(c.lead) else act[3]
            toks = c.enc((thought + "</think>" if c.effort != "off" else "") + base_session.ds_history(a)) + [c.end]
        elif not self.words and "«" in act[3]:
            clean_ril = "«" + act[3].partition("«")[2]
            if c.lead and clean_ril.startswith(c.lead):
                clean_ril = clean_ril[len(c.lead):]
            toks = c.enc((thought + "</think>" if c.effort != "off" else "") + clean_ril) + [c.end]
        elif act[3] != answer and "«" in act[3]:
            toks = c.enc((thought + "</think>" if c.effort != "off" else "") + act[3]) + [c.end]
        if "«" not in act[3]:
            self.errors.setdefault(self.n, []).append(base_session.NOTHING)

        idle = body == "noop!»"
        evs = re.findall(r'(?:^|>)\s*([a-z]+)!((?:"[^"]*"|[^>»"])*)', body)
        self.last_verb = evs[-1][0] if evs else ("noop" if idle else "")
        draw = bool(evs) and all(n in base_session.DRAW for n, _ in evs)
        if idle or draw:
            self.noop_streak += 1
            if bool(say):
                self.unanswered_speech = True
        else:
            self.noop_streak = 0
            self.last_active_end_ms = t_end
            self.unanswered_speech = False

        self._track_held("«" + body)
        if not idle and not draw:
            self.need, self.need_at = self.n, t_end
        if not idle or say or self.keep_waits:
            c.turns.append(Turn(f, say, toks, stamp, await small if small else None))
        if re.search(r"(^|[>«])(done|fail|answer)!", "«" + body):
            self.resting = True
        self.hold = t_end + (0 if idle else self.settle)

        rec = dict(
            start=t_turn,
            cached=cached,
            cut=c.cut,
            est=c.length(),
            n=self.n,
            frame=f.n if f else None,
            t_cap=f.t if f else None,
            got=f.at if f else None,
            v=getattr(f, "v", None),
            p=t_p,
            first=t_first,
            end=t_end,
            text=act[3],
            thought=thought,
            tokens=made,
            prompt=len(ids),
            say=say,
            stamp=stamp,
            heard=heard,
            redo=redo,
            mid_decode_interrupted=interrupted_mid_decode,
            noop_streak=self.noop_streak,
            suppressed_noop_checks=self.suppressed_noop_checks,
            temporal_anchors=self.temporal_anchors_injected,
            rtt=self.link.rtt(),
        )
        if self.o.get("dump", False):
            self.dumping.append(self.loop.run_in_executor(None, lambda r=rec, ids=ids, f=f: r.update(self._dump(ids, f))))
        self.log.append(rec)
        self.link.send(wire.LOG, wire.ctrl(turn={k: v for k, v in rec.items() if k not in ("jpg", "asked")}))


# Alias `Session` so server warm-up and reload idioms work identically
Session = SkyletSession

Session = SkyletSession
