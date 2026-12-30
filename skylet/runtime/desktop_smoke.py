"""Zero-GPU X11 Virtual Desktop + Rust QUIC Loopback + SkyletSession Click Verification.

Verifies the real Xvfb virtual X11 display, XTest mouse input (`Hands`), RGB screen
capture (`Desk`), lossless `32x32` tile delta codec, Rust `liblivenet.so` QUIC UDP link,
`SkyletSession`, and `SkyletRun` end-to-end without requiring GPU weights!
"""
from __future__ import annotations

import asyncio
import ctypes as C
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from skylet.paths import PROTOCOL_DIR, resolve_livenet_so
from skylet.runtime.xvfb_utils import start_private_xvfb

if str(PROTOCOL_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOCOL_DIR))

import wire  # noqa: E402
from desk import Desk, Hands  # noqa: E402
from skylet.runtime.client_run import SkyletRun  # noqa: E402
from skylet.runtime.session import SkyletSession  # noqa: E402


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def convert_tokens_to_ids(self, text: str) -> int:
        return 1010

    def apply_chat_template(self, messages: list[dict], **kwargs) -> str:
        return messages[0]["content"]


class _MockFrames:
    def __init__(self) -> None:
        self.glimmer = False
        self.inkling = False
        self.deepseek = False
        self.raw = False
        self.engine = SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: _MockTokenizer()))
        self.stored: dict[str, bytes] = {}
        self.mi = SimpleNamespace(_frame_buffer=bytearray, _store_raw_frame=self.store)

    def store(self, key: str, w: int, h: int, data: bytes) -> None:
        self.stored[key] = bytes(data)

    def template(self, w: int, h: int):
        length = 4 if w > 448 else 1
        return None, [1000] * length, SimpleNamespace(length=length)

    def item(self, w: int, h: int, raw: bytearray):
        return {"pixel_values": SimpleNamespace(data=torch.frombuffer(raw, dtype=torch.uint8))}


def _open_quic_pair(lib_path: Path):
    net = wire.Net(str(lib_path))
    start = net.l.ln_open
    start.restype = C.c_void_p
    start.argtypes = [C.c_int, C.c_char_p, C.c_int]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as a, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        addrs = [("%s:%d" % sock.getsockname()).encode("ascii") for sock in (a, b)]
        with ThreadPoolExecutor(1) as pool:
            srv_fut = pool.submit(start, b.detach(), addrs[0], 1)
            cli_ptr = start(a.detach(), addrs[1], 0)
            srv_ptr = srv_fut.result()
        if not cli_ptr or not srv_ptr:
            raise ConnectionError("Could not establish local QUIC loopback pair")
        return wire.Link(net.l, cli_ptr), wire.Link(net.l, srv_ptr)


async def _run_loopback_click(out_dir: Path, size: tuple[int, int] = (1280, 736)) -> dict:
    lib_path = resolve_livenet_so()
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"Missing Rust QUIC transport library at {lib_path}. Run `bash scripts/install.sh` first."
        )
    disp, xvfb_proc = start_private_xvfb(size[0], size[1])
    prev_disp = os.environ.get("DISPLAY")
    os.environ["DISPLAY"] = disp
    t0 = time.perf_counter()
    try:
        client_link, server_link = _open_quic_pair(lib_path)
        desk = Desk(disp, size)
        hands = Hands(desk)
        colors = [0xD33A23, 0x059669, 0x0284C7]
        target = (511, 413)
        for i, color in enumerate(colors):
            desk.root.fill_rectangle(desk.root.create_gc(foreground=color), 0, target[1] - 24 + 16 * i, desk.W, 16)
        desk.x.sync()

        frames = _MockFrames()
        opts = dict(
            dump=False,
            sizes=[list(size)],
            prime=False,
            ahead=False,
            shrink_ahead=False,
            small=[],
            adaptive_noop=False,
        )
        sess = SkyletSession(frames.engine, server_link, frames, opts)
        x = round(target[0] * sess.units[0] / (desk.W - 1))
        y = round(target[1] * sess.units[1] / (desk.H - 1))
        replies = iter([f"click!{x},{y}»", 'done!"Target stripe clicked"»'])

        async def scripted(ids, images, budget, **kwargs):
            f = images[-1][1]
            raw = frames.stored[f.ident]
            assert (f.w, f.h) == size
            col = round(target[0] * (f.w - 1) / (desk.W - 1))
            row = round(target[1] * (f.h - 1) / (desk.H - 1))
            idx = (row * f.w + col) * 3
            assert raw[idx : idx + 3] == colors[1].to_bytes(3, "big"), "Target stripe RGB mismatch"
            prefix = "" if sess.ctx.lead else "Brief visual check.</think>«"
            text = prefix + next(replies)
            for offset in range(0, len(text), 4):
                chunk = text[offset : offset + 4]
                output = SimpleNamespace(text=chunk, token_ids=list(chunk.encode("utf-8")))
                yield SimpleNamespace(outputs=[output], finished=offset + 4 >= len(text), num_cached_tokens=0)
                await asyncio.sleep(0)

        sess._request = scripted
        out_dir.mkdir(parents=True, exist_ok=True)
        runner = SkyletRun(
            SimpleNamespace(frames="changes"),
            "Click the emerald stripe and finish.",
            out_dir,
            desk,
            hands,
            keep_alive_on_done=False,
        )
        service = asyncio.create_task(sess.run())
        with patch.object(wire.Net, "connect", return_value=client_link):
            result = await asyncio.to_thread(runner.go, "loopback", {}, 10)
        await asyncio.wait_for(service, 5.0)
        server_link.close()
        client_link.close()
        cursor = desk.pointer()
        assert cursor == target, f"Expected pointer at {target}, got {cursor}"
        return {
            "status": "ok",
            "display": disp,
            "target_xy": list(target),
            "pointer_xy": list(cursor),
            "result": result,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "report_html": str(out_dir / "index.html"),
        }
    finally:
        if prev_disp is None:
            os.environ.pop("DISPLAY", None)
        else:
            os.environ["DISPLAY"] = prev_disp
        xvfb_proc.terminate()
        try:
            xvfb_proc.wait(timeout=3)
        except Exception:
            xvfb_proc.kill()


def run_desktop_smoke(out_dir: Path) -> dict:
    return asyncio.run(_run_loopback_click(out_dir))
