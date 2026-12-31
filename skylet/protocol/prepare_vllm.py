#!/usr/bin/env python3
"""Recreate and verify the exact low-latency vLLM Python overlay for Skylet.

Adapted from FlashCUA (`tools/prepare.py`, Apache-2.0) to operate standalone
inside `skylet/protocol/` without requiring a full upstream checkout:
  - Normalizes CRLF (`\\r\\n`) -> LF (`\\n`) so Windows / WSL2 `/mnt/*` checkouts
    with `core.autocrlf=true` never misparse `--- /dev/null` new-file blocks or
    corrupt SHA-256 overlay verification.
  - Reuses cryptographically verified base files directly from `--apply-to`
    (`site-packages/vllm` installed by the pinned vLLM wheel) before falling back
    to GitHub `raw.githubusercontent.com`, avoiding unnecessary network fetches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PROFILES = json.loads((HERE / "overlays.json").read_text(encoding="utf-8"))


def _norm_lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for name, data in sorted(files.items()):
        h.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def read_tree(root: Path, *, normalize_lf: bool = False) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in generated files: {path}")
        if path.is_file():
            raw = path.read_bytes()
            result[path.relative_to(root).as_posix()] = _norm_lf(raw) if normalize_lf else raw
    return result


def cache_dir() -> Path:
    return Path(os.getenv("SKYLET_BUILD_DIR", REPO_ROOT / ".build")).expanduser().resolve()


def materialize(folder: Path, files: dict[str, bytes]) -> Path:
    folder.parent.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            tree = Path(tmp) / "files"
            for name, data in files.items():
                path = tree / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(data)
            try:
                tree.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    if folder.is_symlink() or read_tree(folder, normalize_lf=True) != files:
        raise ValueError(f"Changed build cache at {folder}. Remove it and re-run.")
    return folder


def patch_inputs(patches: list[bytes]) -> tuple[list[str], list[str]]:
    seen: set[str] = set()
    required: set[str] = set()
    changed: set[str] = set()
    for raw_patch in patches:
        patch_text = _norm_lf(raw_patch).decode("utf-8")
        for block in re.split(r"(?m)^diff --git ", patch_text)[1:]:
            first = block.splitlines()[0].strip()
            match = re.fullmatch(r"a/(vllm/[\w/]+\.py) b/\1", first)
            if not match:
                raise ValueError(f"Unsupported vLLM patch path: {first}")
            name = match[1]
            is_new_file = (
                "\n--- /dev/null\n" in block
                or bool(re.search(r"(?m)^new file mode \d+$", block))
            )
            if name not in seen and not is_new_file:
                required.add(name)
            changed.add(name)
            seen.add(name)
    return sorted(required), sorted(changed)


def try_local_files(root: Path | None, names: list[str], expected_sha256: str) -> dict[str, bytes] | None:
    """Read `names` from a local directory (e.g. site-packages) if they match `expected_sha256`."""
    if root is None or not root.is_dir():
        return None
    files: dict[str, bytes] = {}
    for n in names:
        p = root / n
        if not p.is_file() or p.is_symlink():
            return None
        files[n] = _norm_lf(p.read_bytes())
    if digest(files) == expected_sha256:
        return files
    return None


def download(revision: str, name: str) -> bytes:
    url = f"https://raw.githubusercontent.com/vllm-project/vllm/{revision}/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "Skylet-Installer/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                return _norm_lf(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not fetch {url}. Set VLLM_SOURCE to a local vLLM tree.") from exc
            time.sleep(attempt + 1)
    raise RuntimeError(f"Unreachable download retry state for {url}")


def originals(revision: str, names: list[str]) -> dict[str, bytes]:
    source_env = os.getenv("VLLM_SOURCE", "")
    if source_env:
        source = Path(source_env).expanduser().resolve()
        if (source / ".git").is_dir():
            git = ["git", "--no-replace-objects", "-C", str(source)]
            if not subprocess.run(git + ["cat-file", "-e", revision + "^{commit}"], stderr=subprocess.DEVNULL).returncode:
                return {n: _norm_lf(subprocess.check_output(git + ["cat-file", "blob", f"{revision}:{n}"])) for n in names}
        return {n: _norm_lf((source / n).read_bytes()) for n in names}
    print(f"[Skylet] Fetching {len(names)} base vLLM files at {revision[:12]} from GitHub ...", file=sys.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(names, pool.map(lambda n: download(revision, n), names)))


def build_overlay(profile: str = "live", site_dir: Path | None = None) -> Path:
    spec = PROFILES[profile]
    revision = (HERE / spec["base"]).read_text(encoding="utf-8").strip()
    patches = [_norm_lf((HERE / p).read_bytes()) for p in spec["patches"]]
    required, changed = patch_inputs(patches)
    build = cache_dir() / "overlays"
    key = digest({**dict(zip(spec["patches"], patches)), "revision": revision.encode(), "manifest": json.dumps(spec, sort_keys=True).encode()})
    destination = build / profile / key
    if destination.is_dir():
        if digest(read_tree(destination, normalize_lf=True)) != spec["sha256"]:
            raise ValueError(f"Corrupted overlay cache at {destination}. Delete and retry.")
        return destination

    # Fast path 1: target site-packages already has the exact verified patched overlay
    already_patched = try_local_files(site_dir, changed, spec["sha256"])
    if already_patched is not None:
        return materialize(destination, already_patched)

    original = build / "base" / revision / spec["base_sha256"]
    if not original.is_dir():
        # Fast path 2: reuse unmodified base files directly from the installed pinned vLLM wheel in site-packages
        files = try_local_files(site_dir, required, spec["base_sha256"])
        if files is not None:
            print(f"[Skylet] Verified {len(required)} base vLLM files locally from installed wheel ({revision[:12]}).", file=sys.stderr)
        else:
            files = originals(revision, required)
            if digest(files) != spec["base_sha256"]:
                raise ValueError("Upstream vLLM files differ from pinned SHA-256")
        materialize(original, files)

    base_files = read_tree(original, normalize_lf=True)
    if digest(base_files) != spec["base_sha256"]:
        raise ValueError(f"Corrupted base cache at {original}. Delete and retry.")

    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "src"
        for name, data in base_files.items():
            dst = tree / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            dst.chmod(0o644)
        env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE")}
        env["GIT_CEILING_DIRECTORIES"] = str(tree.parent.resolve())
        for patch in patches:
            for filename in re.findall(rb"(?m)^index \S+ 100755\n--- a/(vllm/[\w/]+\.py)$", patch):
                (tree / filename.decode()).chmod(0o755)
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=nowarn", "-"],
                cwd=tree,
                env=env,
                input=patch,
                check=True,
            )
        result = {name: _norm_lf((tree / name).read_bytes()) for name in changed}
    if digest(result) != spec["sha256"]:
        raise ValueError("Patched vLLM overlay SHA-256 mismatch")
    return materialize(destination, result)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and apply Skylet's low-latency vLLM overlay")
    ap.add_argument("--apply-to", default="", help="Optional site-packages directory to copy patched vllm/ into")
    args = ap.parse_args()
    site_dir = Path(args.apply_to).resolve() if args.apply_to else None
    out_dir = build_overlay("live", site_dir=site_dir)
    if site_dir is not None:
        shutil.copytree(out_dir / "vllm", site_dir / "vllm", dirs_exist_ok=True)
    print(out_dir)


if __name__ == "__main__":
    main()
