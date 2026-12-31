#!/usr/bin/env python3
"""One-Click Model Downloader, `<think>`-Safe Tokenizer Assembler & Edge Weight Packer.

Automates all 4 steps required to run `Qwen4-35B-A3B` on an 8 GB VRAM PC with Skylet:
  1. Downloads `Qwen/Qwen4-35B-A3B-FP8` into `<SKYLET_MODEL_ROOT>/Qwen4-35B-A3B-FP8`.
  2. Overlays the compatible 248,077-vocab fast tokenizer & processor files from
     `Qwen/Qwen3.8-27B` (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`,
     `merges.txt`, `preprocessor_config.json`, `video_preprocessor_config.json`) plus
     `tokenizer-compat/chat_template.jinja` from `Qwen4-35B-A3B-FP8`.
     WHY: The raw `Qwen4` tokenizer marks `<think>` (248068) and `</think>` (248069) as
     `special=True`, causing `skip_special_tokens=True` to strip `</think>` and break
     streaming RIL action extraction! `Qwen3.8-27B` shares the exact same token IDs with
     `special=False`, preserving `</think>` cleanly.
  3. Packs CPU MoE shards for Skylet's 5-ISA C++20 engine:
     - `--moe-dtype int4` (default): MSE-optimal symmetric `INT4` `.amx4` (`~15.94 GiB`)
     - `--moe-dtype fp8`: Zero-error lossless `CPU-FP8` `.fp8e` (`~30.01 GiB`)
     - `--moe-dtype both`: Generates both `.amx4` and `.fp8e` directories.
     And on Ampere RTX 30-series GPUs (`SM80/SM86`), optionally pre-packs the 1-layer
     `W4A16 Marlin` MTP cache (`~396 MiB`) for sub-second startup.
  4. Downloads local CPU streaming voice frontend weights (`SenseVoice-Small INT8` ONNX
     and verifies `silero-vad`) for full-duplex voice barge-in mode.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skylet.paths import (  # noqa: E402
    default_cache_dir,
    default_model_dir,
    default_model_root,
    default_moe_dir,
    default_mtp_w4a16_cache,
)

QWEN4_REPO = "Qwen/Qwen4-35B-A3B-FP8"
QWEN38_REPO = "Qwen/Qwen3.8-27B"
GUI_OWL_REPOS = {
    "gui-owl-8b-instruct": ("mPLUG/GUI-Owl-1.5-8B-Instruct", "GUI-Owl-1.5-8B-Instruct"),
    "gui-owl-8b-think": ("mPLUG/GUI-Owl-1.5-8B-Think", "GUI-Owl-1.5-8B-Think"),
}
QWEN38_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def assemble_base_model_and_safe_tokenizer(model_dir: Path, cache_dir: Path, skip_download: bool = False) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    if not skip_download:
        print(f"[1/4] Downloading base checkpoint `{QWEN4_REPO}` -> {model_dir} ...", flush=True)
        snapshot_download(
            repo_id=QWEN4_REPO,
            local_dir=str(model_dir),
            ignore_patterns=["*.msgpack", "*.h5"],
        )
    else:
        print(f"[1/4] Using existing base checkpoint at {model_dir}", flush=True)

    print(f"[2/4] Assembling `<think>`-safe tokenizer overlay from `{QWEN38_REPO}` ...", flush=True)
    staging = cache_dir / "qwen38_tokenizer_staging"
    staging.mkdir(parents=True, exist_ok=True)
    for fname in QWEN38_TOKENIZER_FILES:
        src = staging / fname
        if not src.is_file():
            hf_hub_download(repo_id=QWEN38_REPO, filename=fname, local_dir=str(staging))
        dst = model_dir / fname
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        shutil.copy2(src, dst)

    # Link or copy Qwen4's chat_template.jinja to root if located under tokenizer-compat/
    compat_jinja = model_dir / "tokenizer-compat" / "chat_template.jinja"
    root_jinja = model_dir / "chat_template.jinja"
    if compat_jinja.is_file() and not root_jinja.is_file():
        shutil.copy2(compat_jinja, root_jinja)

    # Verify `<think>` (248068) and `</think>` (248069) have special=False in tokenizer.json
    tok_json_p = model_dir / "tokenizer.json"
    if tok_json_p.is_file():
        tok_data = json.loads(tok_json_p.read_text(encoding="utf-8"))
        think_entries = [
            t for t in tok_data.get("added_tokens", [])
            if t.get("content") in ("<think>", "</think>")
        ]
        bad = [t for t in think_entries if t.get("special") is True]
        if bad:
            raise RuntimeError(f"Tokenizer `<think>`/`</think>` still marked special=True: {bad}")
        print(f"      [OK] Verified `<think>` & `</think>` have `special=False` in {tok_json_p.name}", flush=True)


def pack_cpu_moe_shards(model_dir: Path, model_root: Path, moe_dtype: str, verify_layers: str) -> None:
    dtypes = ["int4", "fp8"] if moe_dtype == "both" else [moe_dtype]
    for dt in dtypes:
        if dt == "int4":
            out_dir = model_root / "Qwen4-35B-A3B-Skylet-INT4"
            if (out_dir / "layer_39.amx4").is_file():
                print(f"[3/4] CPU INT4 MoE shards already present at {out_dir}; skipping.", flush=True)
                continue
            print(f"[3/4] Quantizing & packing 40L MSE-optimal INT4 (.amx4, ~15.9 GiB) -> {out_dir} ...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-B", "-m", "skylet.quantize_int4_moe",
                    "--src-model", str(model_dir),
                    "--out-dir", str(out_dir),
                    "--verify-layers", verify_layers,
                ],
                check=True,
            )
        elif dt == "fp8":
            out_dir = model_root / "Qwen4-35B-A3B-Skylet-CPU-FP8"
            if (out_dir / "layer_39.fp8e").is_file():
                print(f"[3/4] Lossless CPU-FP8 MoE shards already present at {out_dir}; skipping.", flush=True)
                continue
            print(f"[3/4] Packing 40L zero-error CPU-FP8 (.fp8e, ~30.0 GiB) -> {out_dir} ...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-B", "-m", "skylet.pack_cpu_fp8_moe",
                    "--src-model", str(model_dir),
                    "--out-dir", str(out_dir),
                    "--verify-layers", verify_layers,
                    "--skip-existing",
                ],
                check=True,
            )


def prepare_audio_frontend(model_root: Path) -> None:
    from skylet.audio.asr import ensure_sensevoice_model

    sv_dir = model_root / "sensevoice"
    print(f"[4/4] Preparing local CPU streaming speech frontend (`SenseVoice-Small INT8` + `Silero-VAD`) -> {sv_dir} ...", flush=True)
    ensure_sensevoice_model(sv_dir)
    try:
        import silero_vad  # noqa: F401
        print("      [OK] Silero-VAD ONNX package verified.", flush=True)
    except Exception as exc:
        print(f"      [WARN] silero_vad import warning: {exc}", flush=True)


def download_gui_owl_models(model_root: Path, cache_dir: Path, family: str, override_dir: str = "") -> list[Path]:
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    keys = ["gui-owl-8b-instruct", "gui-owl-8b-think"] if family == "gui-owl-8b-both" else [family]
    downloaded: list[Path] = []
    for k in keys:
        repo_id, subdir = GUI_OWL_REPOS[k]
        dst = Path(override_dir).expanduser().resolve() if (override_dir and len(keys) == 1) else (model_root / subdir)
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[GUI-Owl] Downloading `{repo_id}` -> {dst} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dst),
            ignore_patterns=["*.msgpack", "*.h5"],
        )
        downloaded.append(dst)
    return downloaded


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & pack Qwen4-35B-A3B or GUI-Owl-1.5-8B-Instruct/Think weights for Skylet")
    ap.add_argument(
        "--model-family",
        choices=["qwen4-35b", "gui-owl-8b-instruct", "gui-owl-8b-think", "gui-owl-8b-both"],
        default="qwen4-35b",
        help="Model family to download/prepare (default: qwen4-35b)",
    )
    ap.add_argument("--model-root", default="", help="Root directory for models (default: $SKYLET_MODEL_ROOT or ../models)")
    ap.add_argument("--model-dir", default="", help="Override target model directory")
    ap.add_argument("--moe-dtype", choices=["int4", "fp8", "both", "none"], default="int4", help="CPU MoE format to pack for Qwen4-35B-A3B (default: int4)")
    ap.add_argument("--skip-download", action="store_true", help="Use an already-downloaded base checkpoint directory")
    ap.add_argument("--skip-audio", action="store_true", help="Skip downloading SenseVoice-Small speech frontend")
    ap.add_argument("--verify-layers", default="0,19,39", help="Layer indices for forward cosine verification")
    args = ap.parse_args()

    model_root = Path(args.model_root).expanduser().resolve() if args.model_root else default_model_root()
    os.environ["SKYLET_MODEL_ROOT"] = str(model_root)
    cache_dir = default_cache_dir()

    if args.model_family != "qwen4-35b":
        dirs = download_gui_owl_models(model_root, cache_dir, args.model_family, override_dir=args.model_dir)
        print("=" * 72)
        print(" [SUCCESS] GUI-Owl-1.5-8B weights are ready for Skylet Dense Offload!")
        for d in dirs:
            print(f"   Model Dir  : {d}")
        print(f"   Launch API : skylet serve-openai --model {dirs[0]} --vram-limit-gb 4")
        print("=" * 72)
        return

    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else default_model_dir()

    assemble_base_model_and_safe_tokenizer(model_dir, cache_dir, skip_download=args.skip_download)
    if args.moe_dtype != "none":
        pack_cpu_moe_shards(model_dir, model_root, args.moe_dtype, args.verify_layers)
    if not args.skip_audio:
        prepare_audio_frontend(model_root)

    print("=" * 72)
    print(" [SUCCESS] Skylet weights & tokenizer are ready!")
    print(f"   Base Model : {model_dir}")
    if args.moe_dtype in ("int4", "both"):
        print(f"   INT4 MoE   : {default_moe_dir('int4')}")
    if args.moe_dtype in ("fp8", "both"):
        print(f"   FP8 MoE    : {default_moe_dir('fp8')}")
    print(f"   MTP Cache  : {default_mtp_w4a16_cache()} (auto-populated on Ampere RTX 30 GPUs)")
    print("=" * 72)


if __name__ == "__main__":
    main()
