"""Self-contained Xvfb virtual X11 display, static HTTP server, and trace helpers."""
from __future__ import annotations

import functools
import http.server
import json
import os
import re
import shutil
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class QuietStaticServer:
    """Thread-hosted static HTTP server for local HTML benchmarks (Aim Trainer, Skydive-Arena)."""

    def __init__(self, directory: Path, port: int | None = None) -> None:
        self.directory = directory
        self.port = port or find_free_port()
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        handler = functools.partial(self._QuietHandler, directory=str(self.directory))
        socketserver.TCPServer.allow_reuse_address = True
        self._httpd = socketserver.ThreadingTCPServer(("127.0.0.1", self.port), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass


def start_private_xvfb(width: int = 1280, height: int = 736) -> tuple[str, subprocess.Popen[bytes]]:
    """Start an isolated `Xvfb :<N>` virtual X11 display at `width x height x 24`."""
    xvfb_bin = shutil.which("Xvfb")
    if not xvfb_bin:
        raise RuntimeError("Xvfb not found in PATH. Install `xvfb` via apt-get or conda.")
    disp_num = next(
        n
        for n in range(95, 240)
        if not Path(f"/tmp/.X11-unix/X{n}").exists() and not Path(f"/tmp/.X{n}-lock").exists()
    )
    cmd = [xvfb_bin, f":{disp_num}", "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp", "+extension", "XTEST"]
    env_dir = Path(xvfb_bin).resolve().parents[1]
    xkb_dir = env_dir / "share" / "X11" / "xkb"
    if xkb_dir.is_dir():
        cmd.extend(["-xkbdir", str(xkb_dir)])
    env = dict(os.environ)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t0 = time.time()
    while not Path(f"/tmp/.X11-unix/X{disp_num}").exists():
        if proc.poll() is not None or (time.time() - t0) > 10.0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Xvfb :{disp_num} failed to start: {err}")
        time.sleep(0.05)
    return f":{disp_num}", proc


def summarize_session_logs(task_out_dir: Path, server_session_json: Path | None = None) -> dict[str, Any]:
    """Summarize turn count, TTFT, decode latency, and KV cache hit rate from session logs."""
    events_path = task_out_dir / "events.jsonl"
    events = [
        json.loads(ln)
        for ln in (events_path.read_text(encoding="utf-8").splitlines() if events_path.is_file() else [])
        if ln.strip()
    ]
    srv_entries: list[dict[str, Any]] = []
    if server_session_json and server_session_json.is_file():
        try:
            srv_entries = json.loads(server_session_json.read_text(encoding="utf-8"))
        except Exception:
            srv_entries = []
    turns = [e for e in srv_entries if "n" in e and "prompt" in e] or [
        e for e in events if e.get("kind") == "turn" and "prompt" in e
    ]
    prompt_toks = sum(int(t.get("prompt") or 0) for t in turns)
    cached_toks = sum(int(t.get("cached") or 0) for t in turns)
    out_toks = sum(int(t.get("tokens") or 0) for t in turns)
    ttfts = [
        float(t["first"]) - float(t["p"])
        for t in turns
        if t.get("p") is not None and t.get("first")
    ]
    ttfts_sorted = sorted(x for x in ttfts if x >= 0)
    median_ttft = ttfts_sorted[len(ttfts_sorted) // 2] if ttfts_sorted else None
    return {
        "total_turns": len(turns),
        "total_prompt_tokens": prompt_toks,
        "total_cached_tokens": cached_toks,
        "kv_cache_hit_rate": round(cached_toks / max(1, prompt_toks), 4) if prompt_toks else 0.0,
        "total_output_tokens": out_toks,
        "median_ttft_ms": round(median_ttft, 2) if median_ttft is not None else None,
    }
