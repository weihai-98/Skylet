"""Multi-Hardware Capability Discovery & Adaptive Resource Planner for Skylet.

Supports automatic detection and user/simulation configuration across:
1. Consumer & Server x86-64 CPUs:
   - Intel 10th Gen+ (Comet Lake AVX2, Ice/Rocket/Tiger Lake AVX-512 VNNI,
     12th-15th Gen Alder/Raptor/Meteor/Arrow/Lunar Lake Hybrid P+E AVX-VNNI,
     Xeon 4th-6th Gen Sapphire/Emerald/Granite Rapids AMX-INT8/AMX-BF16).
   - AMD Ryzen 5000+ (Zen 3 5000/5000G Single-CCX/Dual-CCD AVX2+FMA+F16C,
     Zen 4 7000/8000 & Zen 5 9000 AVX-512 VNNI + AVX-512 BF16).
2. Multi-Generation NVIDIA GPUs (with configurable VRAM budget):
   - RTX 30 Series / Ampere (`SM80/SM86`, e.g. RTX 3050 8GB .. 3090 24GB):
     `ampere_w4a16` (W4A16 Marlin Tensor Core Dense & MTP + 16-bit ViT + 16-bit KV
     + VRAM-Slack-Aware GPU Hot-Expert Cache).
   - RTX 40 Series / Ada (`SM89`) & Hopper (`SM90`, L20/H20):
     `ada_hopper_fp8` (Native FP8 Tensor Core Dense & MTP + FP8 KV + Hot-Expert Cache).
   - RTX 50 Series / Blackwell (`SM100/SM120`):
     `blackwell_fp8` (Native Blackwell FP8/NVFP4 Tensor Core + FP8/NVFP4 KV + Hot-Expert Cache).
3. Configurable CPU Core Count, Configurable GPU VRAM Limit, and <=64 GB Host RAM
   Protection (on-demand PLE mmap/page-cache offload).
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


VALID_CPU_ISAS = ("amx", "avx512_bf16", "avx512_vnni", "avx_vnni", "avx2")
VALID_GPU_TIERS = ("ampere_w4a16", "ada_hopper_fp8", "blackwell_fp8")


@dataclass(frozen=True)
class CPUProfile:
    vendor: str
    brand: str
    detected_isa: str
    effective_isa: str
    forced_isa: str | None
    flags: list[str]
    total_physical_cores: int
    allowed_physical_cores: int
    configured_max_cores: int
    moe_threads: int
    runtime_threads: int
    topology_kind: str  # "single_ccx", "multi_ccd", "intel_hybrid_pe", "multi_socket_numa"
    num_numa_nodes: int
    num_l3_domains: int
    has_hybrid_pe_cores: bool
    l2_per_core_kib: int
    l3_shared_mib: float
    host_total_ram_gib: float
    configured_host_mem_limit_gib: float
    measured_mem_bw_gbs: float
    effective_mem_bw_gbs: float
    simulated_ddr_bw_gbs: float | None
    mem_bw_tier: str  # "dual_ch_ddr4", "dual_ch_ddr5", "multi_ch_server"


@dataclass(frozen=True)
class GPUProfile:
    device_index: int
    name: str
    compute_capability: tuple[int, int]
    sm_arch: int
    physical_total_vram_mib: float
    configured_vram_limit_mib: float
    detected_tier: str
    effective_tier: str
    forced_tier: str | None
    supports_native_fp8: bool
    supports_native_nvfp4: bool
    supports_uva: bool
    pcie_gen: int | None
    pcie_width: int | None


@dataclass(frozen=True)
class AdaptiveExecutionPlan:
    moe_dtype: str  # "fp8" or "int4"
    gpu_dense_mode: str  # "fp8" or "w4a16_marlin"
    vit_dtype_mode: str  # "fp8" or "bf16" or "w8a16"
    kv_cache_dtype: str  # "fp8", "bfloat16", or "nvfp4"
    indexer_kv_dtype: str  # "fp8" or "bf16"
    kv_cache_memory_bytes: int
    recommended_max_model_len: int
    recommended_mtp_k: int
    gpu_hot_experts_per_layer: int
    gpu_hot_cache_est_mib: float
    ple_offload_mode: str  # "pinned_ram" or "disk_pagecache"
    safety_margin_mib: float
    prefill_vis_topk: int
    prefill_bg_topk: int
    prefill_max_experts: int
    l3_streaming_nta_prefetch: bool


@dataclass(frozen=True)
class DenseModelSpec:
    """Architecture & memory parameters for any `GUI-Owl-1.5` / `Qwen3-VL` Dense VLM scale (`2B`, `4B`, `8B`, `32B`)."""

    model_name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool
    is_thinking_model: bool
    vis_depth: int
    vis_hidden_size: int
    vis_intermediate_size: int
    vis_merge_size: int
    fp8_attn_layer_mib: float
    fp8_mlp_layer_mib: float
    fp8_kv_kib_per_token: float
    est_bf16_total_gib: float
    recommended_vram_preset_mib: float


@dataclass(frozen=True)
class DenseExecutionPlan:
    """Multi-hardware adaptive execution plan for Dense VLMs (`GUI-Owl-1.5` 2B / 4B / 8B / 32BInstruct & Think)
    scaling across any user-specified `(CPU cores, Host DRAM capacity, GPU VRAM budget)`."""

    quant_mode: str                        # "fp8" (SM89+ FP8 TC or SM80/86 W8A16-FP8 BF16 TC) | "int4" | "bf16"
    gpu_linear_kernel: str                 # "fp8_cutlass_tc" | "ampere_w8a16_bf16_tc" | "w4a16_marlin" | "bf16_cublas"
    exec_mode: str                         # "role_swap_coop" | "gpu_stream" | "full_gpu_resident" | "naive_4gb"
    vit_dtype_mode: str                    # "bf16" (lossless default) | "fp8"
    kv_cache_dtype: str                    # "fp8" (SM89+) | "nvfp4" (SM100+) | "bfloat16" (SM80/86 Ampere)
    kv_cache_memory_bytes: int
    recommended_max_model_len: int
    recommended_max_num_batched_tokens: int
    recommended_encoder_cache_size: int
    recommended_spec_method: str           # "suffix" | "ngram" | "none"
    recommended_spec_tokens: int
    coop_split_ratio: float                # CPU compute fraction during cooperative Decode
    est_resident_attn_layers: int          # out of `num_layers`
    est_resident_mlp_layers: int           # out of `num_layers`
    host_dram_tier: str                    # "low_dram" (<=22 GiB) | "medium_dram" (<=44 GiB) | "high_dram" (>44 GiB)
    embed_offload_mode: str                # "gpu_resident" | "pinned_uva_cpu_gather" | "pageable_cpu_gather"
    deepstack_offload_mode: str            # "pinned_host_stream" | "gpu_resident"
    vit_feature_cache_entries: int
    host_encoder_cache_entries: int
    preseed_suffix_corpus: bool
    compact_mlp_ring: bool
    model_name: str = "GUI-Owl-1.5-8B-Instruct"
    num_layers: int = 36
    hidden_size: int = 4096
    intermediate_size: int = 12288
    tie_word_embeddings: bool = False
    is_thinking_model: bool = False
    fp8_attn_layer_mib: float = 40.0
    fp8_mlp_layer_mib: float = 144.0
    fp8_kv_kib_per_token: float = 72.0
    stream_fp8_on_load: bool = False
    split_vit_merger: bool = False
    shared_attn_ring: bool = False
    recommended_vram_preset_mib: float = 4096.0


@dataclass(frozen=True)
class HardwareProfile:
    cpu: CPUProfile
    gpu: GPUProfile
    plan: AdaptiveExecutionPlan
    dense_plan: DenseExecutionPlan
    simulation_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _parse_size_kib(raw: str) -> int:
    s = raw.strip().upper()
    if s.endswith("K"):
        return int(s[:-1])
    if s.endswith("M"):
        return int(s[:-1]) * 1024
    if s.endswith("G"):
        return int(s[:-1]) * 1024 * 1024
    return int(s) // 1024 if s.isdigit() else 0


def _read_cpuinfo() -> tuple[str, str, set[str]]:
    vendor = "Unknown"
    brand = platform.processor() or "x86_64"
    flags: set[str] = set()
    p = Path("/proc/cpuinfo")
    if p.is_file():
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in ln:
                continue
            k, v = (x.strip() for x in ln.split(":", 1))
            if k == "vendor_id" and vendor == "Unknown":
                vendor = v
            elif k == "model name":
                brand = v
            elif k == "flags" and not flags:
                flags = set(v.lower().split())
    return vendor, brand, flags


def detect_best_cpu_isa(flags: set[str]) -> str:
    has_avx2_base = {"avx2", "fma", "f16c"}.issubset(flags)
    has_avx512_base = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni"}.issubset(flags) or (
        {"avx512f", "avx512bw", "avx512vl", "avx512vnni"}.issubset(flags)
    )
    has_avx512_bf16 = has_avx512_base and ("avx512_bf16" in flags or "avx512bf16" in flags)
    has_amx = has_avx512_bf16 and {"amx_tile", "amx_int8", "amx_bf16"}.issubset(flags)
    has_avx_vnni = has_avx2_base and ("avx_vnni" in flags or "avxvnni" in flags)

    if has_amx:
        return "amx"
    if has_avx512_bf16:
        return "avx512_bf16"
    if has_avx512_base:
        return "avx512_vnni"
    if has_avx_vnni:
        return "avx_vnni"
    return "avx2"


def resolve_effective_cpu_isa(detected_isa: str, force_env: str | None = None) -> tuple[str, str | None]:
    raw = (force_env if force_env is not None else os.environ.get("SKYLET_FORCE_CPU_ISA", "auto")).strip().lower()
    if not raw or raw == "auto":
        return detected_isa, None
    # Convenience alias: `avx512` resolves to `avx512_bf16` if supported by host, else `avx512_vnni`
    if raw == "avx512":
        eff = "avx512_bf16" if detected_isa in ("amx", "avx512_bf16") else "avx512_vnni"
        return eff, raw
    if raw not in VALID_CPU_ISAS:
        raise ValueError(f"Unsupported SKYLET_FORCE_CPU_ISA={raw!r}; expected auto or one of {VALID_CPU_ISAS}")
    # Safety guard: never allow forcing a higher ISA than the physical host CPU actually supports!
    isa_rank = {"avx2": 0, "avx_vnni": 1, "avx512_vnni": 2, "avx512_bf16": 3, "amx": 4}
    _, _, flags = _read_cpuinfo()
    if raw == "amx" and detected_isa != "amx":
        raise RuntimeError(f"Cannot force CPU ISA 'amx' on physical CPU with detected_isa={detected_isa!r}")
    if raw == "avx512_bf16" and detected_isa not in ("amx", "avx512_bf16"):
        raise RuntimeError(f"Cannot force CPU ISA 'avx512_bf16' on host detected_isa={detected_isa!r}")
    if raw == "avx512_vnni" and isa_rank[detected_isa] < isa_rank["avx512_vnni"]:
        raise RuntimeError(f"Cannot force CPU ISA 'avx512_vnni' on host detected_isa={detected_isa!r}")
    if raw == "avx_vnni" and not (
        "avx_vnni" in flags or "avxvnni" in flags or isa_rank[detected_isa] >= isa_rank["avx_vnni"]
    ):
        # Note: Sapphire/Emerald Rapids & Zen 4/5 also have avx_vnni; if absent, fall back safely to avx2
        if "avx_vnni" not in flags and "avxvnni" not in flags:
            return "avx2", f"{raw}->avx2_fallback"
    return raw, raw


def _detect_cache_and_topology() -> tuple[int, float, int, int, bool, str]:
    """Return (l2_kib, l3_total_or_domain_mib, num_numa_nodes, num_l3_domains, has_hybrid_pe, topo_kind)."""
    l2_kib = 512
    l3_domain_kib = 32768
    l3_domains: set[str] = set()
    cpu_root = Path("/sys/devices/system/cpu")
    for p in sorted(cpu_root.glob("cpu[0-9]*")):
        if not p.name[3:].isdigit():
            continue
        c2 = p / "cache" / "index2" / "size"
        c3 = p / "cache" / "index3" / "size"
        s3 = p / "cache" / "index3" / "shared_cpu_list"
        if c2.is_file():
            try:
                l2_kib = max(l2_kib, _parse_size_kib(c2.read_text()))
            except Exception:
                pass
        if c3.is_file():
            try:
                l3_domain_kib = _parse_size_kib(c3.read_text())
            except Exception:
                pass
        if s3.is_file():
            try:
                l3_domains.add(s3.read_text().strip())
            except Exception:
                pass

    numa_nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))) or 1
    num_l3 = max(1, len(l3_domains))
    has_hybrid_pe = Path("/sys/devices/cpu_core/cpus").is_file() and Path("/sys/devices/cpu_atom/cpus").is_file()

    if numa_nodes > 1:
        topo_kind = "multi_socket_numa"
    elif has_hybrid_pe:
        topo_kind = "intel_hybrid_pe"
    elif num_l3 > 1:
        topo_kind = "multi_ccd"
    else:
        topo_kind = "single_ccx"

    return l2_kib, round(l3_domain_kib / 1024.0, 2), numa_nodes, num_l3, has_hybrid_pe, topo_kind


def _detect_host_ram_gib() -> float:
    p = Path("/proc/meminfo")
    if p.is_file():
        for ln in p.read_text().splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    return 64.0


def measure_host_mem_bandwidth_gbs() -> float:
    """Fast (<35 ms) cached host memory read bandwidth probe in GB/s."""
    cached_env = os.environ.get("SKYLET_MEASURED_MEM_BW_GBS", "").strip()
    if cached_env:
        try:
            return float(cached_env)
        except ValueError:
            pass
    try:
        import numpy as np
        # 64 MiB array (larger than consumer 32 MiB L3 cache) read twice
        arr = np.ones(16 * 1024 * 1024, dtype=np.uint32)
        _ = int(arr[::16].sum())
        t0 = time.perf_counter()
        s1 = int(arr.sum())
        s2 = int(arr.sum())
        dt = max(1e-5, time.perf_counter() - t0)
        if s1 < 0 or s2 < 0:
            raise RuntimeError("unreachable")
        # Single-thread NumPy sum reaches ~22-35 GB/s; scale conservatively by min(4, cores) saturation factor
        # or measure parallel chunks across up to 4 threads for realistic DRAM controller read rate.
        import concurrent.futures
        n_workers = min(6, max(1, len(os.sched_getaffinity(0)) - 1))
        chunks = [np.ones(8 * 1024 * 1024, dtype=np.uint64) for _ in range(n_workers)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(np.sum, chunks))
            t1 = time.perf_counter()
            list(ex.map(np.sum, chunks))
            list(ex.map(np.sum, chunks))
            dt_p = max(1e-5, time.perf_counter() - t1)
        total_bytes = 2 * n_workers * 8 * 1024 * 1024 * 8
        bw = round(max((2 * arr.nbytes) / dt, total_bytes / dt_p) / 1e9, 1)
    except Exception:
        bw = 48.0
    os.environ["SKYLET_MEASURED_MEM_BW_GBS"] = str(bw)
    return bw


def compute_optimal_thread_split(total_cores: int, eff_mem_bw_gbs: float, explicit_moe_threads: int | None = None) -> tuple[int, int]:
    """Compute optimal (moe_threads, runtime_threads) for any user-configured core count."""
    total_cores = max(2, total_cores)
    if explicit_moe_threads is not None and explicit_moe_threads > 0:
        moe_t = max(1, min(total_cores - 1, explicit_moe_threads))
        return moe_t, max(1, total_cores - moe_t)

    # Adaptive thread split:
    # - <=4 cores: (total-1) MoE + 1 Runtime
    # - 5..8 cores (e.g., 5600X 6C -> 4+2, 5800X 8C -> 6+2): reserve 2 dedicated Runtime cores for X11/Browser/ASR
    # - 9..14 cores (e.g., 12C -> 9+3): reserve 3 dedicated Runtime cores (proven optimal in 20261227_222959)
    # - >=15 cores (e.g., 16C 5950X/7950X/9950X/14900K -> 12+4; on dual-channel DDR4 <65 GB/s cap MoE threads
    #   to 10 so excess threads don't thrash the 2-channel memory controller!)
    if total_cores <= 4:
        rt = 1
    elif total_cores <= 10:
        rt = 2
    elif total_cores <= 15:
        rt = 3
    else:
        rt = 4
    moe_t = max(1, total_cores - rt)
    if eff_mem_bw_gbs < 65.0 and total_cores >= 12:
        moe_t = min(moe_t, 8)
        rt = total_cores - moe_t
    return moe_t, rt


def detect_gpu_profile(device_index: int = 0) -> GPUProfile:
    name = "NVIDIA GPU"
    cc = (8, 9)
    phys_vram_mib = 8192.0
    supports_uva = True
    pcie_gen: int | None = None
    pcie_width: int | None = None

    try:
        import pynvml
        pynvml.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis and vis.split(",")[device_index].strip().isdigit():
            h = pynvml.nvmlDeviceGetHandleByIndex(int(vis.split(",")[device_index].strip()))
        elif vis and vis.split(",")[device_index].strip().startswith("GPU-"):
            h = pynvml.nvmlDeviceGetHandleByUUID(vis.split(",")[device_index].strip())
        else:
            h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        raw_name = pynvml.nvmlDeviceGetName(h)
        name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        phys_vram_mib = round(mem.total / (1024.0 * 1024.0), 2)
        maj, minr = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        cc = (int(maj), int(minr))
        try:
            pcie_gen = int(pynvml.nvmlDeviceGetCurrPcieLinkGeneration(h))
            pcie_width = int(pynvml.nvmlDeviceGetCurrPcieLinkWidth(h))
        except Exception:
            pass
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(device_index)
                name = props.name
                cc = (int(props.major), int(props.minor))
                phys_vram_mib = round(props.total_memory / (1024.0 * 1024.0), 2)
                supports_uva = bool(getattr(props, "can_map_host_memory", True))
        except Exception:
            pass

    sm_arch = cc[0] * 10 + cc[1]
    if sm_arch >= 100:
        detected_tier = "blackwell_fp8"
    elif sm_arch >= 89:
        detected_tier = "ada_hopper_fp8"
    else:
        detected_tier = "ampere_w4a16"

    raw_tier = os.environ.get("SKYLET_FORCE_GPU_TIER", "auto").strip().lower()
    forced_tier: str | None = None
    if raw_tier and raw_tier != "auto":
        alias_map = {
            "fp8_tensorcore": "ada_hopper_fp8",
            "ada_fp8": "ada_hopper_fp8",
            "hopper_fp8": "ada_hopper_fp8",
            "ada_hopper_fp8": "ada_hopper_fp8",
            "rtx40": "ada_hopper_fp8",
            "blackwell_fp8": "blackwell_fp8",
            "blackwell": "blackwell_fp8",
            "rtx50": "blackwell_fp8",
            "ampere_w4a16": "ampere_w4a16",
            "w4a16": "ampere_w4a16",
            "rtx30": "ampere_w4a16",
            "sm86": "ampere_w4a16",
        }
        if raw_tier not in alias_map:
            raise ValueError(f"Unsupported SKYLET_FORCE_GPU_TIER={raw_tier!r}")
        eff_tier = alias_map[raw_tier]
        if eff_tier in ("ada_hopper_fp8", "blackwell_fp8") and sm_arch < 89:
            raise RuntimeError(
                f"Cannot force FP8 Tensor Core tier {eff_tier!r} on physical SM{sm_arch} ({name}) without FP8 support!"
            )
        forced_tier = raw_tier
    else:
        eff_tier = detected_tier

    # Configurable GPU VRAM budget:
    # - SKYLET_HARD_VRAM_MIB=<float> or "auto" (uses full physical GPU total VRAM)
    # - SKYLET_VRAM_LIMIT_GB=<float> or "auto" (convenience GB knob, e.g. 4, 6, 8, 12, 16, 24, auto)
    # When unset or "auto", defaults to `phys_vram_mib` (no hardcoded artificial ceiling!).
    from skylet.vram_guard import is_auto_limit_token

    vram_gb_env = os.environ.get("SKYLET_VRAM_LIMIT_GB", "").strip()
    vram_mib_env = os.environ.get("SKYLET_HARD_VRAM_MIB", "").strip()
    if vram_mib_env:
        if is_auto_limit_token(vram_mib_env):
            cfg_vram_mib = phys_vram_mib
        else:
            cfg_vram_mib = min(phys_vram_mib, float(vram_mib_env))
    elif vram_gb_env:
        if is_auto_limit_token(vram_gb_env):
            cfg_vram_mib = phys_vram_mib
        else:
            cfg_vram_mib = min(phys_vram_mib, float(vram_gb_env) * 1024.0)
    else:
        cfg_vram_mib = phys_vram_mib

    supports_fp8 = (sm_arch >= 89) and (eff_tier != "ampere_w4a16")
    supports_nvfp4 = (sm_arch >= 100) and (eff_tier == "blackwell_fp8")

    return GPUProfile(
        device_index=device_index,
        name=name,
        compute_capability=cc,
        sm_arch=sm_arch,
        physical_total_vram_mib=phys_vram_mib,
        configured_vram_limit_mib=round(cfg_vram_mib, 2),
        detected_tier=detected_tier,
        effective_tier=eff_tier,
        forced_tier=forced_tier,
        supports_native_fp8=supports_fp8,
        supports_native_nvfp4=supports_nvfp4,
        supports_uva=supports_uva,
        pcie_gen=pcie_gen,
        pcie_width=pcie_width,
    )


def discover_cpu_profile() -> CPUProfile:
    from skylet.numa_guard import get_physical_core_map
    from skylet.vram_guard import is_auto_limit_token

    vendor, brand, flags = _read_cpuinfo()
    det_isa = detect_best_cpu_isa(flags)
    eff_isa, forced_isa = resolve_effective_cpu_isa(det_isa)

    phys_map = get_physical_core_map()
    total_phys_cores = max(1, len(phys_map))
    allowed = set(os.sched_getaffinity(0))
    pinned_all_env = os.environ.get("SKYLET_PINNED_ALL_CORES", "").strip()
    if pinned_all_env:
        from skylet.numa_guard import _parse_cpu_list

        allowed.update(_parse_cpu_list(pinned_all_env))
    cpu_to_phys = {lc: pk for pk, lcs in phys_map.items() for lc in lcs}
    allowed_phys_cores = max(1, len({cpu_to_phys.get(c, (-1, c)) for c in allowed}))

    raw_max_c = os.environ.get("SKYLET_MAX_CORES", "").strip().lower()
    if is_auto_limit_token(raw_max_c) or raw_max_c == "all":
        cfg_max_cores = allowed_phys_cores
    else:
        cfg_max_cores = max(2, min(allowed_phys_cores, int(float(raw_max_c))))

    l2_kib, l3_mib, numa_nodes, l3_domains, has_pe, topo_kind = _detect_cache_and_topology()
    host_ram_gib = _detect_host_ram_gib()
    raw_host_lim = os.environ.get("SKYLET_HOST_MEM_LIMIT_GB", "").strip().lower()
    if is_auto_limit_token(raw_host_lim) or raw_host_lim == "all":
        cfg_host_lim_gib = host_ram_gib
    else:
        cfg_host_lim_gib = max(8.0, float(raw_host_lim))

    meas_bw = measure_host_mem_bandwidth_gbs()
    raw_sim_bw = os.environ.get("SKYLET_SIM_DDR_BW_GBS", "").strip()
    sim_bw = float(raw_sim_bw) if raw_sim_bw else None
    eff_bw = sim_bw if (sim_bw is not None and sim_bw > 0) else meas_bw

    if eff_bw < 65.0:
        bw_tier = "dual_ch_ddr4"
    elif eff_bw < 115.0:
        bw_tier = "dual_ch_ddr5"
    else:
        bw_tier = "multi_ch_server"

    raw_moe_t = os.environ.get(
        "SKYLET_COMPUTE_THREADS",
        os.environ.get("SKYLET_MOE_THREADS", os.environ.get("SKYLET_AMX_THREADS", "")),
    ).strip()
    exp_moe_t = int(raw_moe_t) if (raw_moe_t and raw_moe_t.isdigit() and int(raw_moe_t) > 0) else None
    moe_threads, rt_threads = compute_optimal_thread_split(cfg_max_cores, eff_bw, exp_moe_t)

    return CPUProfile(
        vendor=vendor,
        brand=brand,
        detected_isa=det_isa,
        effective_isa=eff_isa,
        forced_isa=forced_isa,
        flags=sorted(
            f
            for f in flags
            if any(k in f for k in ("avx", "fma", "f16c", "bmi", "amx", "vnni"))
        ),
        total_physical_cores=total_phys_cores,
        allowed_physical_cores=allowed_phys_cores,
        configured_max_cores=cfg_max_cores,
        moe_threads=moe_threads,
        runtime_threads=rt_threads,
        topology_kind=topo_kind,
        num_numa_nodes=numa_nodes,
        num_l3_domains=l3_domains,
        has_hybrid_pe_cores=has_pe,
        l2_per_core_kib=l2_kib,
        l3_shared_mib=l3_mib,
        host_total_ram_gib=host_ram_gib,
        configured_host_mem_limit_gib=cfg_host_lim_gib,
        measured_mem_bw_gbs=meas_bw,
        effective_mem_bw_gbs=eff_bw,
        simulated_ddr_bw_gbs=sim_bw,
        mem_bw_tier=bw_tier,
    )


def inspect_dense_model_spec(model_dir: str | Path | None = None) -> DenseModelSpec:
    """Inspect `<model_dir>/config.json` (or infer from `SKYLET_MODEL_DIR` / `MODEL_DIR` / model name)
    for any `GUI-Owl-1.5` (`2B`, `4B`, `8B-Instruct`, `8B-Think`, `32B-Instruct`, `32B-Think`) or `Qwen3-VL` model."""
    cand_str = str(model_dir).strip() if model_dir is not None else ""
    if not cand_str:
        for env_k in ("SKYLET_DENSE_MODEL_DIR", "SKYLET_MODEL_DIR", "MODEL_DIR"):
            v = os.environ.get(env_k, "").strip()
            if v:
                cand_str = v
                break

    cand_path = Path(cand_str).expanduser() if cand_str else None
    model_name = cand_path.name if cand_path is not None and cand_path.name else "GUI-Owl-1.5-8B-Instruct"
    low_name = model_name.lower()

    # Scale fallback presets matching official `mPLUG/GUI-Owl-1.5-*` `config.json`
    if "2b" in low_name:
        L, H, I, q_h, kv_h, hd, vocab, tie = 28, 2048, 6144, 16, 8, 128, 151936, True
        v_d, v_h, v_i, v_m = 24, 1024, 4096, 2
    elif "4b" in low_name:
        L, H, I, q_h, kv_h, hd, vocab, tie = 36, 2560, 9728, 32, 8, 128, 151936, True
        v_d, v_h, v_i, v_m = 24, 1024, 4096, 2
    elif "32b" in low_name:
        L, H, I, q_h, kv_h, hd, vocab, tie = 64, 5120, 25600, 64, 8, 128, 151936, False
        v_d, v_h, v_i, v_m = 27, 1152, 4304, 2
    else:
        L, H, I, q_h, kv_h, hd, vocab, tie = 36, 4096, 12288, 32, 8, 128, 151936, False
        v_d, v_h, v_i, v_m = 27, 1152, 4304, 2

    if cand_path is not None and (cand_path / "config.json").is_file():
        try:
            raw_cfg = json.loads((cand_path / "config.json").read_text(encoding="utf-8"))
            if raw_cfg.get("model_type") in ("qwen3_vl", "qwen2_5_vl", "qwen2_vl") or "GUI-Owl" in model_name:
                tcfg = raw_cfg.get("text_config") or raw_cfg
                vcfg = raw_cfg.get("vision_config") or {}
                L = int(tcfg.get("num_hidden_layers", L))
                H = int(tcfg.get("hidden_size", H))
                I = int(tcfg.get("intermediate_size", I))
                q_h = int(tcfg.get("num_attention_heads", q_h))
                kv_h = int(tcfg.get("num_key_value_heads", kv_h))
                hd = int(tcfg.get("head_dim", H // max(1, q_h)))
                vocab = int(tcfg.get("vocab_size", vocab))
                tie = bool(tcfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", tie)))
                v_d = int(vcfg.get("depth", v_d))
                v_h = int(vcfg.get("hidden_size", v_h))
                v_i = int(vcfg.get("intermediate_size", v_i))
                v_m = int(vcfg.get("spatial_merge_size", v_m))
        except Exception:
            pass

    is_think = ("think" in low_name)
    q_dim = q_h * hd
    kv_dim = kv_h * hd
    attn_params = (q_dim + 2 * kv_dim) * H + H * q_dim
    mlp_params = 3 * H * I
    fp8_attn_mib = round(attn_params / (1024.0 * 1024.0), 4)
    fp8_mlp_mib = round(mlp_params / (1024.0 * 1024.0), 4)
    fp8_kv_kib = round((L * 2 * kv_dim) / 1024.0, 2)

    emb_params = vocab * H * (1 if tie else 2)
    vit_params = v_d * (4 * v_h * v_h + 2 * v_h * v_i) + 4 * ((v_h * v_m * v_m) ** 2 + (v_h * v_m * v_m) * H)
    total_params = L * (attn_params + mlp_params) + emb_params + vit_params
    est_bf16_gib = round((total_params * 2.0) / (1024.0 ** 3), 2)

    if total_params <= 3.0e9:
        preset_vram_mib = 1024.0
    elif total_params <= 5.5e9:
        preset_vram_mib = 2048.0
    elif total_params <= 14.0e9:
        preset_vram_mib = 4096.0
    else:
        preset_vram_mib = 8192.0

    return DenseModelSpec(
        model_name=model_name,
        num_layers=L,
        hidden_size=H,
        intermediate_size=I,
        num_attention_heads=q_h,
        num_key_value_heads=kv_h,
        head_dim=hd,
        vocab_size=vocab,
        tie_word_embeddings=tie,
        is_thinking_model=is_think,
        vis_depth=v_d,
        vis_hidden_size=v_h,
        vis_intermediate_size=v_i,
        vis_merge_size=v_m,
        fp8_attn_layer_mib=fp8_attn_mib,
        fp8_mlp_layer_mib=fp8_mlp_mib,
        fp8_kv_kib_per_token=fp8_kv_kib,
        est_bf16_total_gib=est_bf16_gib,
        recommended_vram_preset_mib=preset_vram_mib,
    )


def compute_adaptive_coop_split_ratio(
    cpu_prof: CPUProfile,
    gpu_prof: GPUProfile,
    model_spec: DenseModelSpec | None = None,
) -> float:
    """Compute hardware- & scale-balanced CPU/GPU cooperative MLP split ratio for Dense FP8 Decode."""
    raw = os.environ.get("SKYLET_COOP_SPLIT_RATIO", "").strip().lower()
    if raw and raw != "auto":
        return max(0.125, min(0.875, float(raw)))

    mspec = model_spec or inspect_dense_model_spec()
    isa_factor = {
        "amx": 1.00,
        "avx512_bf16": 0.82,
        "avx512_vnni": 0.68,
        "avx_vnni": 0.58,
        "avx2": 0.52,
    }.get(cpu_prof.effective_isa, 0.52)

    # Effective CPU DDR read bandwidth scaled by thread count & ISA unpack efficiency
    thread_scale = min(1.0, max(0.25, cpu_prof.moe_threads / 8.0))
    eff_cpu_gbs = cpu_prof.effective_mem_bw_gbs * isa_factor * (0.55 + 0.45 * thread_scale)

    # Effective GPU PCIe H2D streaming bandwidth (Gen3 x16 ~12.5 GB/s, Gen4 x16 ~24.5 GB/s, Gen5 x16 ~49 GB/s).
    # Smaller per-layer MLP slices (`2B` = 36 MiB, `4B` = 71.25 MiB) see higher relative PCIe DMA + CUDA event
    # launch amortization overhead than `8B` (144 MiB) / `32B` (375 MiB), whereas 1:1 pinned Futex CPU threads
    # have < 2 us wakeup latency!
    p_gen = gpu_prof.pcie_gen or (5 if gpu_prof.sm_arch >= 90 else 4)
    p_wid = gpu_prof.pcie_width or 16
    base_pcie_gbs = {1: 3.2, 2: 6.4, 3: 12.5, 4: 24.5, 5: 49.0, 6: 96.0}.get(p_gen, 24.5) * (p_wid / 16.0)
    if mspec.fp8_mlp_layer_mib <= 45.0:
        base_pcie_gbs *= 0.72
    elif mspec.fp8_mlp_layer_mib <= 85.0:
        base_pcie_gbs *= 0.85
    if not gpu_prof.supports_native_fp8:
        base_pcie_gbs *= 0.92

    raw_ratio = eff_cpu_gbs / max(10.0, eff_cpu_gbs + base_pcie_gbs)
    if cpu_prof.effective_isa == "amx" and p_gen >= 5:
        if cpu_prof.moe_threads >= 8:
            if mspec.fp8_mlp_layer_mib <= 45.0:
                raw_ratio = 0.625000  # 2B (I=6144): 3840 ch CPU AMX (22.5 MiB) + 2304 ch GPU (13.5 MiB)
            elif mspec.fp8_mlp_layer_mib <= 85.0:
                raw_ratio = 0.578947  # 4B (I=9728): 5632 ch CPU AMX (41.25 MiB) + 4096 ch GPU (30.0 MiB)
            elif mspec.fp8_mlp_layer_mib <= 180.0:
                raw_ratio = 0.541667  # 8B (I=12288): 6656 ch CPU AMX (78.0 MiB) + 5632 ch GPU (66.0 MiB)
            else:
                raw_ratio = 0.437500  # 32B (I=25600): 11200 ch CPU AMX (164.1 MiB) + 14400 ch GPU PCIe Gen5 (210.9 MiB)
        elif cpu_prof.moe_threads >= 3 and mspec.fp8_mlp_layer_mib > 180.0:
            raw_ratio = 0.343750      # 32B on 3-7 single-socket AMX cores + PCIe Gen5 H20: 8832 ch CPU + 16768 ch GPU

    # Snap precisely to a 128-channel boundary of `mspec.intermediate_size`
    I = max(256, mspec.intermediate_size)
    clamped = max(0.1875, min(0.6875, raw_ratio))
    i_large = max(128, min(I - 128, int(round((I * clamped) / 128.0)) * 128))
    return round(i_large / float(I), 6)


def build_dense_execution_plan(
    cpu_prof: CPUProfile,
    gpu_prof: GPUProfile,
    num_layers: int | None = None,
    model_spec: DenseModelSpec | None = None,
) -> DenseExecutionPlan:
    """Build hardware-, model-scale-, and quota-adaptive execution plan for `GUI-Owl-1.5` (`2B` / `4B` / `8B` / `32B`)."""
    mspec = model_spec or inspect_dense_model_spec()
    eff_layers = num_layers if num_layers is not None else mspec.num_layers
    vram_mib = gpu_prof.configured_vram_limit_mib
    dram_gib = cpu_prof.configured_host_mem_limit_gib

    raw_q = os.environ.get("SKYLET_DENSE_QUANT", "auto").strip().lower()
    if raw_q in ("", "auto", "w8a16"):
        quant_mode = "fp8"
    elif raw_q in ("fp8", "int4", "bf16"):
        quant_mode = raw_q
    else:
        quant_mode = "fp8"

    if quant_mode == "int4":
        gpu_lin_kernel = "w4a16_marlin"
        attn_layer_mib = mspec.fp8_attn_layer_mib
        mlp_layer_mib = round(mspec.fp8_mlp_layer_mib * 0.516, 2)
    elif quant_mode == "bf16":
        gpu_lin_kernel = "bf16_cublas"
        attn_layer_mib = mspec.fp8_attn_layer_mib * 2.0
        mlp_layer_mib = mspec.fp8_mlp_layer_mib * 2.0
    else:
        gpu_lin_kernel = "fp8_cutlass_tc" if gpu_prof.supports_native_fp8 else "ampere_w8a16_bf16_tc"
        attn_layer_mib = mspec.fp8_attn_layer_mib
        mlp_layer_mib = mspec.fp8_mlp_layer_mib

    # KV cache dtype: SM89+ supports native FP8 KV; SM100+ optionally NVFP4; SM80/86 Ampere uses lossless BF16 KV!
    if gpu_prof.supports_native_nvfp4 and os.environ.get("SKYLET_BLACKWELL_NVFP4_KV", "0") == "1":
        default_kv_dt = "nvfp4"
    elif gpu_prof.supports_native_fp8:
        default_kv_dt = "fp8"
    else:
        default_kv_dt = "bfloat16"
    kv_cache_dtype = os.environ.get("SKYLET_DENSE_KV_DTYPE", default_kv_dt).strip()

    # Host DRAM capacity tier (`16 GB` low_dram / `24-32 GB` medium_dram / `48-64+ GB` high_dram)
    if dram_gib <= 22.0:
        dram_tier = "low_dram"
        vit_cache_cap = 4
        host_enc_cap = 6
    elif dram_gib <= 44.0 or mspec.est_bf16_total_gib >= 40.0:
        dram_tier = "medium_dram" if dram_gib <= 44.0 else "high_dram"
        vit_cache_cap = 8
        host_enc_cap = 12
    else:
        dram_tier = "high_dram"
        vit_cache_cap = 16
        host_enc_cap = 24

    # Activate streaming on-load FP8 quantization whenever raw BF16 weights would exceed 45% of Host DRAM cap
    # (e.g., `8B` under `16 GB` DRAM, or `32B` `62.14 GiB` BF16 under `64 GB` DRAM -> caps PSS to ~38-44 GiB << 64 GiB!)
    stream_fp8_on_load = (quant_mode == "fp8") and (
        (dram_gib <= 26.0) or (mspec.est_bf16_total_gib > dram_gib * 0.45)
    )

    vit_dtype_mode = (
        "fp8"
        if (quant_mode == "fp8" and gpu_prof.supports_native_fp8 and os.environ.get("SKYLET_FP8_VIT", "0") == "1")
        else "bf16"
    )

    # Adaptive KV Cache memory, max_model_len, max_num_batched_tokens, and encoder_cache_size across `1 GB .. 96+ GB`
    is_bf16_kv = kv_cache_dtype in ("bfloat16", "bf16", "float16", "fp16", "auto")
    kv_kib_tok = mspec.fp8_kv_kib_per_token * (2.0 if is_bf16_kv else 1.0)
    split_vit_merger = (vram_mib <= 2688.0)
    shared_attn_ring = (vram_mib <= 1600.0)

    if vram_mib <= 1600.0:
        # 1 GB GPU tier (e.g. GUI-Owl-1.5-2B-Instruct @ <= 1,024.0 MiB NVML):
        # 2-half `split_vit_merger` (`16 MiB`) + `shared_attn_ring` (`48 MiB` total Ring!) + `312/248 MiB` FP8 KV
        max_kv_1g = 312.0 if gpu_prof.sm_arch >= 90 else 248.0
        sub_1g = 712.0 if gpu_prof.sm_arch >= 90 else 776.0
        kv_mib = max(200.0, min(max_kv_1g, (vram_mib - sub_1g)))
        est_toks = int((kv_mib * 1024.0) // max(1.0, kv_kib_tok))
        rec_max_len = max(2048, ((est_toks - 128) // 64) * 64)
        rec_batched = 1024
        rec_enc_cache = 1408 if gpu_prof.sm_arch < 90 else 1664
    elif vram_mib <= 2688.0:
        # 2 GB GPU tier (e.g. GUI-Owl-1.5-4B-Instruct @ <= 2,048.0 MiB NVML):
        # 512 MiB FP8 KV = 7,281 tokens (`max_model_len=6912`) + ~15/36 Resident Self-Attn layers + >250 MiB headroom
        kv_mib = 576.0 if is_bf16_kv else 512.0
        est_toks = int((kv_mib * 1024.0) // max(1.0, kv_kib_tok))
        rec_max_len = max(4096, min(10240, ((est_toks - 256) // 256) * 256))
        rec_batched = 1280
        rec_enc_cache = 2400
    elif vram_mib <= 4608.0:
        if is_bf16_kv:
            kv_mib = 1180.0
            rec_max_len = 8192
        else:
            kv_mib = 940.0
            rec_max_len = 12800
        rec_batched = 1536
        rec_enc_cache = 3000
    elif vram_mib <= 6656.0:
        kv_mib = 1820.0 if is_bf16_kv else 1180.0
        rec_max_len = 12800 if is_bf16_kv else 16384
        rec_batched = 2048
        rec_enc_cache = 6144
    elif vram_mib <= 9216.0:
        if eff_layers >= 48 or mspec.fp8_attn_layer_mib >= 70.0:
            # 32B model @ <= 8,192.0 MiB (8 GB): 1,344 MiB FP8 KV = 10,752 tokens (`max_model_len=10240`),
            # `rec_batched=1536` preserves ~4.8 GiB VRAM for ~50/64 Resident Self-Attention layers!
            kv_mib = 2048.0 if is_bf16_kv else 1344.0
            est_toks = int((kv_mib * 1024.0) // max(1.0, kv_kib_tok))
            rec_max_len = max(4096, min(12288, ((est_toks - 512) // 256) * 256))
            rec_batched = 1536
            rec_enc_cache = 3000
        else:
            kv_mib = 1920.0 if is_bf16_kv else 1536.0
            rec_max_len = 13312 if is_bf16_kv else 20480
            rec_batched = 4096
            rec_enc_cache = 10500
    elif vram_mib <= 13312.0:
        kv_mib = 2400.0 if is_bf16_kv else 2048.0
        est_toks = int((kv_mib * 1024.0) // max(1.0, kv_kib_tok))
        rec_max_len = min(28672, max(8192, ((est_toks - 512) // 512) * 512))
        rec_batched = 2048 if eff_layers >= 48 else 4096
        rec_enc_cache = 6144 if eff_layers >= 48 else 10500
    elif vram_mib <= 18432.0:
        kv_mib = 3072.0 if is_bf16_kv else 2816.0
        est_toks = int((kv_mib * 1024.0) // max(1.0, kv_kib_tok))
        rec_max_len = min(32768, max(12288, ((est_toks - 512) // 512) * 512))
        rec_batched = 4096 if eff_layers >= 48 else 6144
        rec_enc_cache = 10500
    else:
        kv_mib = min(8192.0, max(3584.0, (vram_mib - 12288.0) * 0.35))
        rec_max_len = 32768
        rec_batched = 8192
        rec_enc_cache = 12288

    kv_bytes = int(os.environ.get("SKYLET_DENSE_KV_BYTES", str(int(kv_mib * 1024 * 1024))))
    kv_mib_eff = kv_bytes / (1024.0 * 1024.0)

    # Estimate resident Self-Attention & MLP layers under lazy CUDA context + calibrated runtime reserve
    if vram_mib <= 1600.0:
        est_non_weight_mib = 540.0 + kv_mib_eff + 64.0
    elif vram_mib <= 2688.0:
        est_non_weight_mib = 740.0 + kv_mib_eff + 150.0
    elif vram_mib <= 4800.0:
        est_non_weight_mib = 1140.0 + kv_mib_eff + 220.0
    else:
        est_non_weight_mib = 1260.0 + kv_mib_eff + (400.0 if eff_layers >= 48 else 230.0)
    avail_weights_mib = max(0.0, vram_mib - est_non_weight_mib)
    est_res_attn = min(eff_layers, max(0, int(avail_weights_mib // max(1.0, attn_layer_mib))))
    rem_for_mlp = max(0.0, avail_weights_mib - est_res_attn * attn_layer_mib - (0.0 if est_res_attn == eff_layers else 2.0 * attn_layer_mib))
    est_res_mlp = min(eff_layers, max(0, int(rem_for_mlp // max(1.0, mlp_layer_mib))))

    raw_exec = os.environ.get("SKYLET_DENSE_EXEC_MODE", "auto").strip().lower()
    if raw_exec in ("naive_4gb", "gpu_stream", "role_swap_coop"):
        exec_mode = raw_exec
    elif quant_mode != "fp8":
        exec_mode = "gpu_stream"
    else:
        exec_mode = "role_swap_coop"

    all_llm_gpu_resident = (est_res_attn >= eff_layers) and (est_res_mlp >= eff_layers) and (vram_mib >= 12288.0)
    if vram_mib >= 20480.0 and all_llm_gpu_resident:
        embed_mode = "gpu_resident"
        ds_mode = "gpu_resident"
    elif dram_tier == "low_dram":
        embed_mode = "pageable_cpu_gather"
        ds_mode = "pinned_host_stream"
    else:
        embed_mode = "pinned_uva_cpu_gather"
        ds_mode = "pinned_host_stream"

    coop_ratio = compute_adaptive_coop_split_ratio(cpu_prof, gpu_prof, mspec)
    rec_spec_method = "none" if exec_mode == "naive_4gb" else "suffix"
    if exec_mode == "naive_4gb":
        rec_spec_k = 0
    elif est_res_mlp >= max(12, eff_layers // 2) or (cpu_prof.moe_threads <= 4 and cpu_prof.effective_isa != "amx"):
        rec_spec_k = 6
    elif (cpu_prof.effective_isa == "amx" and cpu_prof.moe_threads >= 3) or (
        cpu_prof.effective_isa == "avx512_bf16" and cpu_prof.moe_threads >= 8
    ):
        # T = 1 + 12 = 13 <= 16 fits inside ONE 16-row AMX tile AND ONE 16-row GPU Tensor Core MMA tile!
        rec_spec_k = 12
    else:
        rec_spec_k = 8

    return DenseExecutionPlan(
        quant_mode=quant_mode,
        gpu_linear_kernel=gpu_lin_kernel,
        exec_mode=exec_mode,
        vit_dtype_mode=vit_dtype_mode,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_memory_bytes=kv_bytes,
        recommended_max_model_len=rec_max_len,
        recommended_max_num_batched_tokens=rec_batched,
        recommended_encoder_cache_size=rec_enc_cache,
        recommended_spec_method=rec_spec_method,
        recommended_spec_tokens=rec_spec_k,
        coop_split_ratio=coop_ratio,
        est_resident_attn_layers=est_res_attn,
        est_resident_mlp_layers=est_res_mlp,
        host_dram_tier=dram_tier,
        embed_offload_mode=embed_mode,
        deepstack_offload_mode=ds_mode,
        vit_feature_cache_entries=vit_cache_cap,
        host_encoder_cache_entries=host_enc_cap,
        preseed_suffix_corpus=(exec_mode != "naive_4gb"),
        compact_mlp_ring=(exec_mode == "role_swap_coop" and quant_mode == "fp8"),
        model_name=mspec.model_name,
        num_layers=eff_layers,
        hidden_size=mspec.hidden_size,
        intermediate_size=mspec.intermediate_size,
        tie_word_embeddings=mspec.tie_word_embeddings,
        is_thinking_model=mspec.is_thinking_model,
        fp8_attn_layer_mib=mspec.fp8_attn_layer_mib,
        fp8_mlp_layer_mib=mspec.fp8_mlp_layer_mib,
        fp8_kv_kib_per_token=mspec.fp8_kv_kib_per_token,
        stream_fp8_on_load=stream_fp8_on_load,
        split_vit_merger=split_vit_merger,
        shared_attn_ring=shared_attn_ring,
        recommended_vram_preset_mib=mspec.recommended_vram_preset_mib,
    )


def build_hardware_profile(device_index: int = 0) -> HardwareProfile:
    cpu_prof = discover_cpu_profile()
    meas_bw = cpu_prof.measured_mem_bw_gbs
    sim_bw = cpu_prof.simulated_ddr_bw_gbs
    eff_bw = cpu_prof.effective_mem_bw_gbs
    bw_tier = cpu_prof.mem_bw_tier
    cfg_max_cores = cpu_prof.configured_max_cores
    total_phys_cores = cpu_prof.total_physical_cores
    moe_threads = cpu_prof.moe_threads
    rt_threads = cpu_prof.runtime_threads
    host_ram_gib = cpu_prof.host_total_ram_gib
    cfg_host_lim_gib = cpu_prof.configured_host_mem_limit_gib
    eff_isa = cpu_prof.effective_isa
    forced_isa = cpu_prof.forced_isa
    l3_mib = cpu_prof.l3_shared_mib

    gpu_prof = detect_gpu_profile(device_index=device_index)

    # Plan adaptive execution parameters
    moe_dtype = os.environ.get("SKYLET_MOE_DTYPE", "fp8").strip().lower()
    if moe_dtype not in ("fp8", "int4"):
        moe_dtype = "fp8"

    vram_mib = gpu_prof.configured_vram_limit_mib
    if gpu_prof.effective_tier == "ampere_w4a16":
        gpu_dense_mode = "w4a16_marlin"
        vit_dtype_mode = "bf16" if vram_mib >= 7500.0 else "w8a16"
        kv_cache_dtype = os.environ.get("SKYLET_KV_DTYPE_OVERRIDE", "bfloat16").strip()
        indexer_kv_dtype = "bf16"
        base_weights_mib = 2690.0 if vit_dtype_mode == "bf16" else 2300.0
        runtime_overhead_mib = 1830.0
        safety_margin_mib = float(os.environ.get("SKYLET_SAFETY_MARGIN_MIB", "420.0"))
        default_kv_mib = min(max(920.0, (vram_mib - base_weights_mib - runtime_overhead_mib - safety_margin_mib) * 0.42), 3200.0)
        kv_bytes = int(os.environ.get("KV_CACHE_MEMORY", str(int(default_kv_mib * 1024 * 1024))))
        # ~73.3 MiB per 2,176-token hybrid BF16 QSA+GDN block -> ~16 blocks (34,816 tok) at 1,180 MiB
        est_blocks = max(8, int((kv_bytes / (1024 * 1024)) // 74.0))
        rec_max_len = min(65536, max(26112, (est_blocks - 1) * 2176))
    else:
        gpu_dense_mode = "fp8"
        vit_dtype_mode = "bf16" if (vram_mib >= 9216.0 or os.environ.get("SKYLET_FP8_VIT", "1") == "0") else "fp8"
        default_kv_dt = "nvfp4" if (gpu_prof.effective_tier == "blackwell_fp8" and os.environ.get("SKYLET_BLACKWELL_NVFP4_KV", "0") == "1") else "fp8"
        kv_cache_dtype = os.environ.get("SKYLET_KV_DTYPE_OVERRIDE", default_kv_dt).strip()
        indexer_kv_dtype = "fp8"
        base_weights_mib = 4516.0 if vit_dtype_mode == "fp8" else 4922.0
        runtime_overhead_mib = 1928.0
        safety_margin_mib = float(os.environ.get("SKYLET_SAFETY_MARGIN_MIB", "342.0"))
        default_kv_mib = min(max(1080.0, (vram_mib - base_weights_mib - runtime_overhead_mib - 200.0) * 0.65), 4096.0)
        if abs(vram_mib - 8192.0) < 10.0 and "KV_CACHE_MEMORY" not in os.environ:
            kv_bytes = 1321205760  # Exact proven 1.23 GiB (57,891 tok) anchor for 8GB FP8
        else:
            kv_bytes = int(os.environ.get("KV_CACHE_MEMORY", str(int(default_kv_mib * 1024 * 1024))))
        est_blocks = max(12, int((kv_bytes / (1024 * 1024)) // 47.5))
        rec_max_len = min(65536, max(32640, min(47872, (est_blocks - 3) * 2176)))

    kv_mib = kv_bytes / (1024.0 * 1024.0)
    free_slack_for_hot_mib = max(
        0.0,
        vram_mib - safety_margin_mib - base_weights_mib - runtime_overhead_mib - kv_mib - 160.0,
    )
    # Each hot expert cached on GPU in W4A16/FP8 takes ~1.62 MiB (W4A16) or ~3.02 MiB (FP8) across 1 layer,
    # so 1 expert/layer across all 40 layers takes 64.8 MiB (W4A16) or 120.8 MiB (FP8).
    per_layer_expert_set_mib = 120.8 if moe_dtype == "fp8" else 64.8
    env_hot = os.environ.get(
        "SKYLET_HOT_EXPERTS_PER_LAYER",
        os.environ.get("SKYLET_GPU_HOT_EXPERTS", "auto"),
    ).strip().lower()
    if env_hot == "auto":
        if gpu_prof.effective_tier == "ampere_w4a16" or bw_tier != "multi_ch_server" or vram_mib > 8500.0:
            hot_k = min(256, max(0, int(free_slack_for_hot_mib // per_layer_expert_set_mib)))
            # Round down to multiple of 4 for clean alignment
            hot_k = (hot_k // 4) * 4
        else:
            hot_k = 0
    else:
        hot_k = max(0, min(256, int(env_hot)))

    hot_est_mib = round(hot_k * per_layer_expert_set_mib, 1)

    # PLE offload mode: use disk_pagecache when host memory budget <= 52 GiB (e.g. 32/48 GB PC);
    # on 64 GB DDR4/DDR5 desktops, pinned_ram fits both 30.01 GiB FP8 MoE + 19.07 GiB PLE in <= 61 GiB!
    env_ple = os.environ.get("SKYLET_PLE_MODE", "auto").strip().lower()
    if env_ple in ("disk", "mmap", "disk_pagecache"):
        ple_mode = "disk_pagecache"
    elif env_ple in ("ram", "pinned", "pinned_ram"):
        ple_mode = "pinned_ram"
    else:
        ple_mode = "disk_pagecache" if cfg_host_lim_gib <= 52.0 else "pinned_ram"

    # Bandwidth-adaptive MTP depth & visual prefill routing
    if "MTP_K" in os.environ:
        rec_mtp_k = int(os.environ["MTP_K"])
    else:
        rec_mtp_k = 3 if (bw_tier == "dual_ch_ddr4" and moe_dtype == "fp8") else 2

    if bw_tier == "multi_ch_server":
        pf_vis_k = 8
        pf_bg_k = 6 if moe_dtype == "fp8" else 4
        pf_max_e = 144 if moe_dtype == "fp8" else 96
    elif bw_tier == "dual_ch_ddr5":
        pf_vis_k = 8
        pf_bg_k = 5
        pf_max_e = 112
    else:
        # Dual-channel DDR4 (e.g. 5800X): foreground delta tiles STILL get lossless Top-8,
        # while unchanged static background tiles use Top-4 + GPU Hot-Expert Cache!
        pf_vis_k = 8
        pf_bg_k = 4
        pf_max_e = 96

    l3_nta = (l3_mib <= 64.0) or (bw_tier != "multi_ch_server")

    plan = AdaptiveExecutionPlan(
        moe_dtype=moe_dtype,
        gpu_dense_mode=gpu_dense_mode,
        vit_dtype_mode=vit_dtype_mode,
        kv_cache_dtype=kv_cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype,
        kv_cache_memory_bytes=kv_bytes,
        recommended_max_model_len=rec_max_len,
        recommended_mtp_k=rec_mtp_k,
        gpu_hot_experts_per_layer=hot_k,
        gpu_hot_cache_est_mib=hot_est_mib,
        ple_offload_mode=ple_mode,
        safety_margin_mib=safety_margin_mib,
        prefill_vis_topk=pf_vis_k,
        prefill_bg_topk=pf_bg_k,
        prefill_max_experts=pf_max_e,
        l3_streaming_nta_prefetch=l3_nta,
    )

    dense_plan = build_dense_execution_plan(cpu_prof, gpu_prof)

    sim_notes: list[str] = []
    if forced_isa:
        sim_notes.append(f"CPU ISA forced via SKYLET_FORCE_CPU_ISA={forced_isa} -> executing '{eff_isa}' kernel unit only.")
    if gpu_prof.forced_tier:
        sim_notes.append(
            f"GPU tier forced via SKYLET_FORCE_GPU_TIER={gpu_prof.forced_tier} -> "
            f"'{gpu_prof.effective_tier}' (moe_dense={gpu_dense_mode}, dense_vlm={dense_plan.gpu_linear_kernel}, kv={dense_plan.kv_cache_dtype})."
        )
    if cfg_max_cores < total_phys_cores:
        sim_notes.append(f"CPU physical cores capped to {cfg_max_cores}/{total_phys_cores} ({moe_threads} Compute + {rt_threads} Runtime).")
    if vram_mib < gpu_prof.physical_total_vram_mib:
        sim_notes.append(f"GPU physical VRAM capped via PyTorch quota + 10Hz NVML auditor to {vram_mib:.1f}/{gpu_prof.physical_total_vram_mib:.1f} MiB.")
    if cfg_host_lim_gib < host_ram_gib:
        sim_notes.append(f"Host DRAM budget capped to {cfg_host_lim_gib:.1f} GiB (PLE={ple_mode}, DenseDRAM={dense_plan.host_dram_tier}).")
    if sim_bw is not None:
        sim_notes.append(f"DRAM cold-expert read bandwidth paced to {sim_bw:.1f} GB/s via SKYLET_SIM_DDR_BW_GBS.")

    return HardwareProfile(cpu=cpu_prof, gpu=gpu_prof, plan=plan, dense_plan=dense_plan, simulation_notes=sim_notes)


if __name__ == "__main__":
    prof = build_hardware_profile(0)
    print(prof.to_json(indent=2))
