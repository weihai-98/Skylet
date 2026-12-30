# Skylet Benchmarks & Evaluation Guide

Skylet ships with **1 zero-download built-in interactive benchmark** (`Aim Trainer`) so you can validate real-time on-device GUI latency immediately, plus automated download and setup support for **3 comprehensive external CUA benchmarks**:

| Benchmark | Domain & Modality | Download Size | Source & Setup Command |
| :--- | :--- | :---: | :--- |
| **Aim Trainer** *(Built-in)* | Real-time 30-target continuous GUI clicking (`1280×736` X11) | **0 MB** *(Included)* | `benchmarks/aim_trainer/aim_trainer.html`<br>Run: `skylet demo aim-trainer` |
| **Skydive-Arena** | Full-duplex high-FPS interactive games + real-time voice interrupts | ~50 MB | [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)<br>`python scripts/download_benchmarks.py --target skydive-arena` |
| **OSWorld-Verified** | Multi-step real Ubuntu desktop tasks across 10 apps (`QEMU/KVM`) | ~12 GB | [xlang-ai/OSWorld](https://github.com/xlang-ai/OSWorld) + HF [`xlangai/ubuntu_osworld`](https://huggingface.co/datasets/xlangai/ubuntu_osworld)<br>`python scripts/download_benchmarks.py --target osworld` |
| **OmniInteract** | Causal streaming audio-video Q&A, proactive alerts & nested barge-in | ~8 GB | HF [`lucky-lance/OmniInteract`](https://huggingface.co/datasets/lucky-lance/OmniInteract)<br>`python scripts/download_benchmarks.py --target omni` |

## 1. Zero-Download Quick Verification (`check-desktop` & `Aim Trainer`)

```bash
# A. 5-second X11 + QUIC + RIL protocol loopback check (no GPU or model weights needed!)
skylet demo check-desktop --out .build/desktop_check

# B. Full 30-target real-time Aim Trainer with Qwen4-35B-A3B under <= 8 GB VRAM
# Terminal 1: launch Skylet server
skylet serve --vram-limit-gb 8 --max-cores 12 --host-mem-limit-gb 64 --moe-dtype int4

# Terminal 2: run 30-target Aim Trainer inside an isolated Xvfb virtual display
skylet demo aim-trainer --relay 127.0.0.1:9000 --out .build/aim_trainer_run
```

## 2. Downloading External Benchmarks

```bash
# Download all three external benchmark suites into $SKYLET_MODEL_ROOT/benchmarks/
python scripts/download_benchmarks.py --target all
```

> **Note on `OSWorld-Verified` Hardware Virtualization**: `OSWorld-Verified` boots `Ubuntu.qcow2` via `/dev/kvm`. Run it on bare-metal Linux or Windows WSL2 with `nestedVirtualization=true` enabled in `.wslconfig`. `Aim Trainer`, `Skydive-Arena`, and `OmniInteract` run 100% in unprivileged user space (`Xvfb` + CPU-rendered Chromium + streaming audio).
