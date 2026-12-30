"""Skylet Full-Duplex Desktop / Arena Client Runtime (`SkyletRun`).

Enhances FlashCUA's X11 QUIC client (`cli.Run`) with:
1. Instant `notify_speech_start()` signal over `wire.CTRL` the moment local streaming VAD
   detects human voice onset (<32 ms), anchoring the concurrent screen frame and preparing
   barge-in preemption.
2. `cancel_act` handling: when the server aborts a turn mid-Decode due to newly arrived
   user speech, immediately flushes unexecuted steps from `Hands` (`hands.drop()`) and
   advances `self.order` cleanly without stalling subsequent actions!
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

from skylet.paths import PROTOCOL_DIR
if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))

import cli as fc_cli  # noqa: E402
from desk import Desk, Hands  # noqa: E402
from ril import Reader  # noqa: E402
import wire as fc_wire  # noqa: E402


def _is_finite_num(x: str) -> bool:
    try:
        v = float(x)
        return math.isfinite(v) and abs(v) < 1e5
    except ValueError:
        return False


class _PolyDragReader(Reader):
    """Extends RIL Reader with two X11 state-consistent drag behaviors:
    1. Multi-waypoint polyline drags `drag!x1,y1,x2,y2,x3,y3...` (>=6 even coordinates)
       execute smoothly as `mousedown -> move... -> mouseup` instead of failing arity check.
    2. Held-button state consistency: when `mousedown!` is already active (`mouse_held == True`),
       a subsequent `drag!x1,y1,...,xn,yn` glides smoothly across the waypoints via `move!`
       without secretly releasing X11 button 1 behind `Hands.mouse_held` and `Session.pressed`.
    """

    def __init__(self, is_mouse_held=None):
        super().__init__()
        self._is_mouse_held = is_mouse_held

    def feed(self, s: str):
        raw_steps = super().feed(s)
        if not raw_steps:
            return raw_steps
        held = bool(self._is_mouse_held()) if self._is_mouse_held is not None else False
        expanded = []
        for st in raw_steps:
            if st[0] == "event":
                verb = st[1]
                if verb == "mousedown":
                    held = True
                    expanded.append(st)
                    continue
                if verb in ("mouseup", "done", "fail"):
                    held = False
                    expanded.append(st)
                    continue
                if (
                    verb == "drag"
                    and len(st[2]) >= 4
                    and (len(st[2]) % 2) == 0
                    and all(_is_finite_num(v) for v in st[2])
                ):
                    args, keys = st[2], st[3]
                    if held:
                        for i in range(2, len(args), 2):
                            expanded.append(("event", "move", args[i : i + 2], []))
                        continue
                    if len(args) >= 6:
                        expanded.append(("event", "mousedown", args[0:2], keys))
                        for i in range(2, len(args) - 2, 2):
                            expanded.append(("event", "move", args[i : i + 2], []))
                        expanded.append(("event", "mouseup", args[-2:], []))
                        continue
            expanded.append(st)
        return expanded


class SkyletRun(fc_cli.Run):
    """Full-duplex interrupt-aware client session runner."""

    def __init__(self, a: Any, task: str, out: Path, desk: Desk, hands: Hands, *, keep_alive_on_done: bool = True):
        super().__init__(a, task, out, desk, hands)
        self.keep_alive_on_done = keep_alive_on_done
        self.last_agent_ending: tuple[float, str, str] | None = None
        self.agent_endings_count = 0
        self.injected_speech_count = 0
        self.speech_starts_sent = 0
        self.cancelled_acts: set[int] = set()
        self._action_lock = threading.Lock()
        self._last_sent_px: Any = None
        self._ready_post_action_frame: tuple[Any, float] | None = None
        self._post_action_min_s: float = 0.008
        self._post_action_max_s: float = 0.055

    def notify_speech_start(self) -> None:
        """Send instant VAD `speech_start` timestamp to server (<32ms latency)."""
        if self.over.is_set() or not hasattr(self, "link"):
            return
        t_ms = self.ms()
        self.speech_starts_sent += 1
        try:
            self.link.send(fc_wire.CTRL, fc_wire.ctrl(speech_start=round(t_ms, 2)))
            self.log("speech_start", at_ms=round(t_ms, 2), seq=self.speech_starts_sent)
        except Exception:
            pass

    def notify_speech_cancel(self) -> None:
        """Clear `speech_start` hold immediately if VAD segment was a short UI sound or empty noise."""
        if self.over.is_set() or not hasattr(self, "link"):
            return
        try:
            self.link.send(fc_wire.CTRL, fc_wire.ctrl(speech_cancel=1))
        except Exception:
            pass

    def inject_speech(self, text: str) -> None:
        """Stream transcribed user utterance into the live full-duplex session."""
        clean = text.strip()
        if not clean or self.over.is_set() or not hasattr(self, "link"):
            return
        t_ms = self.ms()
        self.last_agent_ending = None
        self.injected_speech_count += 1
        self.link.send(fc_wire.SAY, fc_wire.say(t_ms, clean))
        self.log("game_speech", text=clean, seq=self.injected_speech_count)

    def on_act(self, n: int, frame: int, fin: bool, text: str, t: float) -> None:
        while self.order in self.cancelled_acts:
            self.order += 1
        if n in self.cancelled_acts:
            return
        if n >= self.order and n not in self.acts:
            self.acts[n] = dict(
                reader=_PolyDragReader(lambda: bool(self.hands and self.hands.mouse_held)),
                used=0,
                final=False,
                bad=False,
                frame=frame,
                first=t,
                text="",
                steps=[],
            )
        super().on_act(n, frame, fin, text, t)
        while self.order in self.cancelled_acts:
            self.order += 1

    def receive(self) -> None:
        """Receive loop handling both streamed RIL tokens and `cancel_act` preemption."""
        while not self.over.is_set():
            try:
                m = self.link.recv(100)
            except ConnectionError:
                self.finish("disconnected")
                return
            if m is None:
                continue
            kind, data, t = m[0], m[1], self.ms()
            if kind == fc_wire.TOKENS:
                for n, f, fin, text in fc_wire.parse_tokens(data):
                    self.on_act(n, f, fin, text, t)
                continue
            try:
                d = json.loads(data)
            except ValueError:
                self.log("server", raw=data[:200].hex())
                continue
            if "cancel_act" in d:
                c_act = int(d["cancel_act"])
                act_rec = self.acts.pop(c_act, None)
                had_steps = bool(act_rec and act_rec.get("steps"))
                drop_held = bool(d.get("drop_held", False)) or had_steps
                self.cancelled_acts.add(c_act)
                if self.hands and drop_held:
                    self.hands.drop()
                if self.order == c_act:
                    self.order = c_act + 1
                self.log("cancel_act", act=c_act, drop_held=drop_held, had_steps=had_steps)
            elif "pong" in d:
                rtt = t - d["pong"]
                if self.rtt is None or rtt < self.rtt:
                    self.rtt = rtt
                    self.link.send(
                        fc_wire.CTRL,
                        fc_wire.ctrl(clock=time.time() * 1e3 - self.ms(), offset=d["at"] - (t + d["pong"]) / 2, rtt=rtt),
                    )
                self.log("pong", rtt=round(rtt, 2))
            elif "units" in d:
                self.units = d["units"]
                self.log("units", units=d["units"])
                if self.hands:
                    self.hands.units = tuple(float(x) for x in d["units"])
            elif "turn" in d:
                self.log("turn", **d["turn"])
            elif "resync" in d:
                self.resync = True
                self.log("resync", **d)
            elif "stuck" in d:
                self.log("stuck", **d)
                self.finish("stuck")
            else:
                self.log("server", **d)

    def open(self, relay: str, options: dict[str, Any]) -> bool:
        if options:
            if "post_action_min_s" in options:
                self._post_action_min_s = max(0.0, float(options["post_action_min_s"]))
            if "post_action_max_s" in options:
                self._post_action_max_s = max(self._post_action_min_s, float(options["post_action_max_s"]))
        return super().open(relay, options)

    def play(self, timeout: float) -> dict[str, Any]:
        """Low-latency event-driven frame capture loop with race-free post-action X11 paint handoff."""
        from frame_codec import delta_frame

        if self.units and self.hands:
            self.hands.units = tuple(float(x) for x in self.units)
        self.log(
            "start",
            task=self.task,
            display=self.desk.name,
            screen=[self.desk.W, self.desk.H],
            size=list(self.desk.size),
            wall=time.time(),
        )
        W, H = self.desk.size
        n, prev, base, nxt, said = 0, None, fc_wire.NONE, time.perf_counter(), False
        end = time.perf_counter() + timeout
        try:
            while not self.over.is_set():
                if not self.kick.wait(max(0.0, nxt - time.perf_counter())):
                    nxt += 0.1
                self.kick.clear()
                if time.perf_counter() > end:
                    self.finish("timeout")
                    break
                if self.link.waiting():
                    self.stats["skipped"] += 1
                    self.log("skip")
                    continue
                with self._action_lock:
                    staged = self._ready_post_action_frame
                    self._ready_post_action_frame = None
                    if staged is not None:
                        cur, taken = staged
                    else:
                        try:
                            cur, taken = self.desk.look()
                        except Exception:
                            if self.result is not None:
                                break
                            raise
                    self._last_sent_px = cur
                    acted_snap = self.acted
                tc = self.ms(taken)
                if prev is None or self.resync:
                    payload, b, share, self.resync = fc_wire.whole(cur.tobytes()), fc_wire.NONE, 1.0, False
                else:
                    _, payload, share = delta_frame(cur, prev, "x", "y")
                    b = base
                    if share == 0:
                        payload = b""
                p = self.desk.pointer()
                x, y = (
                    (fc_wire.OFF, fc_wire.OFF)
                    if p is None
                    else (
                        int(p[0] / max(1, self.desk.W - 1) * 999),
                        int(p[1] / max(1, self.desk.H - 1) * 999),
                    )
                )
                self.link.send(fc_wire.FRAME, fc_wire.frame(n, tc, b, W, H, acted_snap, payload, x, y))
                if not said:
                    said = True
                    self.link.send(fc_wire.SAY, fc_wire.say(self.ms(), self.task))
                    self.log("say", text=self.task)
                self.stats["frames"] += 1
                self.stats["bytes"] += len(payload)
                self.log(
                    "frame",
                    n=n,
                    taken=round(tc, 2),
                    bytes=len(payload),
                    changed=round(share, 4),
                    whole=b == fc_wire.NONE,
                    acted=acted_snap,
                    pointer=[x, y],
                )
                if share > 0 and self.a.frames != "none":
                    self.stats["changed"] += 1
                    self.saver.submit(self.save, n, cur)
                elif self.a.frames == "all":
                    self.saver.submit(self.save, n, cur)
                prev, base, n = cur, n, n + 1
                if n % 20 == 0:
                    self.link.send(fc_wire.CTRL, fc_wire.ctrl(ping=self.ms()))
        except KeyboardInterrupt:
            self.finish("interrupted")
        return self.close()

    def carried(self, k: int, done: float) -> None:
        import numpy as np

        a = self.acts.pop(k, None) or {}
        txt = a.get("text", "")
        body = txt.partition("«")[2] if "«" in txt else txt
        is_noop = body.strip().startswith("noop!")
        # Race-free event-driven X11 paint sync: hold `_action_lock` so `play()`'s 10 Hz timer never
        # tags a pre-paint frame with `acted=k`, and immediately dispatch as soon as pixels repaint!
        if bool(a.get("steps")) and not is_noop and not (self.hands and self.hands.mouse_held) and not self.over.is_set():
            with self._action_lock:
                t_wait0 = time.perf_counter()
                if self._post_action_min_s > 0:
                    time.sleep(self._post_action_min_s)
                ref_px = self._last_sent_px
                staged_pair = None
                while not self.over.is_set():
                    try:
                        probe_px, probe_t = self.desk.look()
                        staged_pair = (probe_px, probe_t)
                        if ref_px is None or probe_px.shape != ref_px.shape or not np.array_equal(probe_px, ref_px):
                            break
                    except Exception:
                        break
                    if (time.perf_counter() - t_wait0) >= self._post_action_max_s:
                        break
                    time.sleep(0.004)
                if staged_pair is not None:
                    self._ready_post_action_frame = staged_pair
                done = time.perf_counter()
                self.acted = k
        else:
            with self._action_lock:
                self.acted = k
        self.log("carried", act=k, done=round(self.ms(done), 2))
        self.kick.set()
        e = fc_cli.ending(txt)
        if e:
            self.agent_endings_count += 1
            self.last_agent_ending = (time.monotonic(), e[0], e[1])
            self.log("agent_ending", act=k, ending_kind=e[0], text=e[1])
            if not self.keep_alive_on_done:
                self.finish(*e)
        elif bool(a.get("steps")) and not is_noop:
            self.last_agent_ending = None

    def close(self) -> dict[str, Any]:
        """Fast session teardown when `frames == 'none'`: skips 450ms post-settlement sleep,
        PNG screenshot compression, and HTML gallery generation inside active task wall clock."""
        if getattr(self.a, "frames", "changed") != "none":
            return super().close()
        if self.result and self.result["status"] not in fc_cli.ENDINGS and hasattr(self, "link"):
            try:
                self.link.send(fc_wire.CTRL, fc_wire.ctrl(stop=True))
            except Exception:
                pass
            if self.hands:
                self.hands.drop()
        if hasattr(self, "link"):
            self.over.set()
            time.sleep(0.015)
            self.link.close()
        self.saver.shutdown(wait=True)
        self.ev.close()
        r = dict(
            task=self.task,
            **(self.result or dict(status="?")),
            seconds=round(self.ms() / 1e3, 2),
            started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.wall0)),
            rtt=self.rtt,
            units=self.units,
            screen=[self.desk.W, self.desk.H],
            size=list(self.desk.size),
            **self.stats,
            dir=str(self.out),
        )
        (self.out / "run.json").write_text(json.dumps(r, indent=1))
        return r
