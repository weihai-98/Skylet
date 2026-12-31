#!/usr/bin/env python3
"""Helper script to download external evaluation benchmarks (OSWorld-Verified & OmniInteract)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skylet.paths import default_cache_dir, default_model_root  # noqa: E402


def download_skydive_arena(bench_root: Path) -> None:
    target = bench_root / "MiniSkydive"
    if (target / "skydive-arena").is_dir():
        print(f"[Skydive-Arena] Already present at {target / 'skydive-arena'}")
        return
    bench_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/MiG-NJU/MiniSkydive.git", str(target)], check=True)
    print(f"[Skydive-Arena] Ready at {target / 'skydive-arena'}")


def download_osworld_verified(bench_root: Path) -> None:
    from huggingface_hub import hf_hub_download

    osw_dir = bench_root / "OSWorld-Verified"
    if not (osw_dir / "desktop_env").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/xlang-ai/OSWorld.git", str(osw_dir)], check=True)
    vm_dir = osw_dir / "docker_vm_data"
    vm_dir.mkdir(parents=True, exist_ok=True)
    qcow = vm_dir / "Ubuntu.qcow2"
    if qcow.is_file() and qcow.stat().st_size > 4 * (1024**3):
        print(f"[OSWorld-Verified] Ubuntu.qcow2 already ready at {qcow}")
        return
    zip_path = vm_dir / "Ubuntu.qcow2.zip"
    if not zip_path.is_file():
        print("[OSWorld-Verified] Downloading xlangai/ubuntu_osworld Ubuntu.qcow2.zip ...")
        hf_hub_download(repo_id="xlangai/ubuntu_osworld", filename="Ubuntu.qcow2.zip", repo_type="dataset", local_dir=str(vm_dir))
    print(f"[OSWorld-Verified] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(vm_dir))
    print(f"[OSWorld-Verified] Ready at {qcow}")


def download_omni_interact(bench_root: Path) -> None:
    from huggingface_hub import hf_hub_download

    omni_dir = bench_root / "OmniInteract"
    if not (omni_dir / "eval" / "evaluation" / "run_batch_unified_eval.py").is_file():
        if not omni_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/Lucky-Lance/OmniInteract.git", str(omni_dir)],
                check=True,
            )
    omni_dir.mkdir(parents=True, exist_ok=True)
    if (omni_dir / "data" / "1q1a").is_dir():
        print(f"[OmniInteract] Already extracted at {omni_dir / 'data'}")
        return
    tar_path = omni_dir / "data.tar.gz"
    if not tar_path.is_file():
        print("[OmniInteract] Downloading lucky-lance/OmniInteract data.tar.gz ...")
        hf_hub_download(repo_id="lucky-lance/OmniInteract", filename="data.tar.gz", repo_type="dataset", local_dir=str(omni_dir))
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(omni_dir)], check=True)
    print(f"[OmniInteract] Ready at {omni_dir / 'data'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Skydive-Arena, OSWorld-Verified, and OmniInteract benchmarks")
    ap.add_argument("--target", choices=["all", "skydive-arena", "osworld", "omni"], default="all")
    ap.add_argument("--bench-root", default="", help="Destination directory (default: <SKYLET_MODEL_ROOT>/benchmarks)")
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", str(default_cache_dir() / "huggingface"))
    bench_root = Path(args.bench_root).expanduser().resolve() if args.bench_root else (default_model_root() / "benchmarks")
    if args.target in ("all", "skydive-arena"):
        download_skydive_arena(bench_root)
    if args.target in ("all", "osworld"):
        download_osworld_verified(bench_root)
    if args.target in ("all", "omni"):
        download_omni_interact(bench_root)


if __name__ == "__main__":
    main()
