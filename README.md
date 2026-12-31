<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/skylet_title_header_dark.svg">
    <img src="docs/assets/skylet_title_header.svg" alt="Skylet: Your First Efficient On-Device Personal Computer-Use Agents — Agents make the impossible possible. Skylet brings that magic to everyone." width="780">
  </picture>

  <p>Real-time, full-duplex multimodal desktop agents on resource-constrained consumer hardware (<strong>&le; 8 GB GPU VRAM &middot; Consumer CPU &middot; &le; 64 GB DRAM</strong>).</p>

  <p>
    <a href="https://weihai-98.github.io/skylet-page/"><img src="https://img.shields.io/badge/Website-059669?style=for-the-badge&logoColor=white" alt="Website"></a>
    <a href="https://weihai-98.github.io/skylet-page/technical-report.html"><img src="https://img.shields.io/badge/Technical_Report-0284C7?style=for-the-badge&logoColor=white" alt="Technical Report"></a>
    <a href="https://weihai-98.github.io/skylet-page/#demo-gallery"><img src="https://img.shields.io/badge/Demos-0D9488?style=for-the-badge&logoColor=white" alt="Demos"></a>
    <a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-0F172A?style=for-the-badge&logoColor=white" alt="Quickstart"></a>
    <a href="#supported-hardware"><img src="https://img.shields.io/badge/Hardware-475569?style=for-the-badge&logoColor=white" alt="Hardware"></a>
  </p>
</div>

<div align="center">
  <a href="https://weihai-98.github.io/skylet-page/#demo-aim-l20">
    <img src="docs/assets/hero_aim_trainer_preview.gif" alt="Aim Trainer Real-Time Comparison" width="860">
  </a>
  <p><strong>Aim Trainer</strong> &nbsp;&middot;&nbsp; <a href="https://weihai-98.github.io/skylet-page/#demo-aim-l20">Open interactive video player &rarr;</a></p>
</div>

---

## Demos

Click any preview below to watch the full video in the [interactive web player](https://weihai-98.github.io/skylet-page/#demo-gallery).

### Part I — Constrained 8 GB Platform (`NVIDIA L20 · ≤ 8 GB VRAM · 12-Core CPU · ≤ 64 GB DRAM`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://weihai-98.github.io/skylet-page/#demo-forcequit">
        <img src="docs/assets/demos/force_quit_frozen_app.gif" alt="Force-Quit Frozen App" width="100%">
      </a><br>
      <a href="https://weihai-98.github.io/skylet-page/#demo-forcequit"><strong>Force-Quit Frozen App</strong></a>
    </td>
    <td align="center" width="50%">
      <a href="https://weihai-98.github.io/skylet-page/#demo-vlc">
        <img src="docs/assets/demos/vlc_media_control.gif" alt="VLC Desktop Video Control" width="100%">
      </a><br>
      <a href="https://weihai-98.github.io/skylet-page/#demo-vlc"><strong>VLC Desktop Video Control</strong></a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://weihai-98.github.io/skylet-page/#demo-multiapps">
        <img src="docs/assets/demos/multi_app_workflow.gif" alt="Multi-App File Search & Workflow" width="100%">
      </a><br>
      <a href="https://weihai-98.github.io/skylet-page/#demo-multiapps"><strong>Multi-App File Search &amp; Workflow</strong></a>
    </td>
    <td align="center" width="50%">
      <a href="https://weihai-98.github.io/skylet-page/#demo-thunderbird">
        <img src="docs/assets/demos/thunderbird_setup.gif" alt="Thunderbird Account Setup" width="100%">
      </a><br>
      <a href="https://weihai-98.github.io/skylet-page/#demo-thunderbird"><strong>Thunderbird Account Setup</strong></a>
    </td>
  </tr>
</table>

### Part II — Consumer GPU Platform (`NVIDIA GeForce RTX 3070 8 GB · 16-Core CPU · 64 GB DRAM`)

<div align="center">
  <a href="https://weihai-98.github.io/skylet-page/#demo-aim-rtx3070">
    <img src="docs/assets/demos/aim_trainer_rtx3070.gif" alt="Aim Trainer on GeForce RTX 3070 8 GB" width="760">
  </a><br>
  <a href="https://weihai-98.github.io/skylet-page/#demo-aim-rtx3070"><strong>Aim Trainer</strong></a>
</div>

---

## Benchmark Results

- **Skydive-Arena** — Real-time full-duplex GUI games with live voice instructions and mid-action interrupts.
- **OSWorld-Verified** — Multi-step Ubuntu desktop workflows across 10 native applications.
- **OmniInteract** — Causal streaming audio-video Q&A, proactive alerts, and nested voice barge-in.

<div align="center">
  <img src="docs/assets/benchmark_accuracy_overview.svg" alt="Benchmark Accuracy & Scores" width="960">
</div>

> **Note on `FlashCUA`:** `FlashCUA` runs unconstrained on **1&times; full NVIDIA H20 (`96 GB VRAM`, no offloading)**, whereas **`Skylet`** and **`NaiveOffloadCUA`** run strictly within **`≤ 8 GB VRAM`, `12 CPU Cores`, and `≤ 64 GB DRAM`**.

---

## How Skylet Works

<div align="center">
  <img src="docs/assets/arch_pipeline_v2.svg" alt="Skylet System Pipeline" width="960">
</div>

| Mechanism | Role |
| :--- | :--- |
| **Asymmetric Module Offloading** | Keeps compute-dense vision and attention resident on GPU while placing sparse MoE experts and vocabulary lookup tables in host memory. |
| **Zero-Copy UVA &amp; CUDA Graphs** | Streams cross-device activations directly via pinned Unified Virtual Addressing memory inside Piecewise CUDA Graphs, caching hot experts on GPU. |
| **MTP Expert-Union Batching** | Drafts multiple speculative tokens on GPU and merges their routed experts into one deduplicated DRAM weight sweep. |
| **Adaptive Multi-Hardware Engine** | Automatically pairs architecture-specific GPU Tensor Core kernels with a single-binary multi-ISA CPU backend and host memory protection. |
| **Visual Gating &amp; Voice Barge-In** | Skips static screen frames via tile-delta gating and preempts in-flight actions immediately upon user speech or UI updates. |

Read the full walkthrough in the **[Technical Report &rarr;](https://weihai-98.github.io/skylet-page/technical-report.html)**

---

## Supported Models

| Model | Architecture | Min VRAM | Role &amp; CLI |
| :--- | :--- | :---: | :--- |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** | `35B MoE` *(3B Active)* | **`≥ 8 GB`** | Full-duplex GUI &amp; live voice agent &middot; `skylet serve` |
| **[GUI-Owl-1.5-8B-Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct)** | `8B Dense VLM` | **`≥ 4 GB`** | Fast direct-action GUI agent &middot; `skylet serve-openai` |
| **[GUI-Owl-1.5-8B-Think](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Think)** | `8B Dense VLM` | **`≥ 4 GB`** | Reasoning-enhanced GUI agent &middot; `skylet serve-openai` |

---

## Supported Hardware

<div align="center">
  <img src="docs/assets/supported_hardware_bento.svg" alt="Supported Hardware Series" width="960">
</div>

---

## Quickstart

```bash
# 1. Install environment & compile native kernels (Conda or uv venv)
git clone https://github.com/weihai-98/Skylet.git && cd Skylet
bash scripts/install.sh
source activate_skylet.sh

# 2. Download Qwen4-35B-A3B-FP8 (with safe tokenizer overlay) & pack INT4 CPU MoE
python scripts/prepare_models.py --moe-dtype int4

# 3. Start Skylet server (<= 8 GB VRAM) & launch built-in Aim Trainer demo
skylet serve --vram-limit-gb 8 --max-cores 12 --host-mem-limit-gb 64 --moe-dtype int4
skylet demo aim-trainer --relay 127.0.0.1:9000

# Optional: Dense VLM mode (<= 4 GB VRAM) for GUI-Owl-1.5-8B-Instruct / GUI-Owl-1.5-8B-Think
python scripts/prepare_models.py --model-family gui-owl-8b-instruct
skylet serve-openai --vram-limit-gb 4 --max-cores 12 --host-mem-limit-gb 64
```

| Benchmark | Setup |
| :--- | :--- |
| **Aim Trainer** *(Built-in)* | Ready out of the box (`skylet demo aim-trainer`) |
| **Skydive-Arena** | [MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) &middot; `python scripts/download_benchmarks.py --target skydive-arena` |
| **OSWorld-Verified** | [xlang-ai/OSWorld](https://github.com/xlang-ai/OSWorld) &amp; [`xlangai/ubuntu_osworld`](https://huggingface.co/datasets/xlangai/ubuntu_osworld) &middot; `python scripts/download_benchmarks.py --target osworld` |
| **OmniInteract** | [`lucky-lance/OmniInteract`](https://huggingface.co/datasets/lucky-lance/OmniInteract) &middot; `python scripts/download_benchmarks.py --target omni` |

---

## Roadmap

<div align="center">
  <img src="docs/assets/roadmap_timeline.svg" alt="Skylet Roadmap" width="960">
</div>

---

## Acknowledgments & License

We thank **[FlashCUA](https://github.com/Pranjal2041/FlashCUA)** and **[MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)** for their inspiring open-source contributions to real-time desktop interaction protocols, streaming voice frontends, and evaluation benchmarks.

Released under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.
