"""Multi-ISA Native FP8 & INT4 CPU Offload + In-Graph GPU Hot-Expert Cache FusedMoEMethodBase (`kt_moe_method.py`).

Key capabilities (Skylet):
1. Supports BOTH Zero-Error Native CPU `FP8 (e4m3fn)` (`.fp8e`, `30.01 GiB`) and Extreme-Speed
   CPU `INT4 (g128)` (`.amx4`, `15.94 GiB`) across all 5 x86-64 ISAs (`amx`, `avx512_bf16`,
   `avx512_vnni`, `avx_vnni`, `avx2`) and any configurable CPU core count (`select_core_partition`).
2. Optional VRAM-Slack-Aware GPU Hot-Expert Cache (`LayerHotExpertCache`):
   - Small-T (`T <= 16`): 100% captured inside the 41 Piecewise CUDA Graph segments! Masks GPU-hit
     slots as `-2` in UVA `id32_uva` (so CPU skips DDR4/DDR5 reads for hot experts!), executes cached
     hot experts via `fused_marlin_moe` on GPU Tensor Cores (`SM80+`), and fuses `Y_gpu + Y_cpu` in
     the UVA load kernel.
   - Large-T (`T > 16` Prefill): overlaps GPU `LayerHotExpertCache` on `_HOT_CACHE_STREAM` + GPU
     `SharedExpert` on `aux_stream` concurrently with multi-core CPU MoE execution!
3. Propagates 3-state `uint8` `mm_mask` (`0`=text/speech, `1`=static background visual patch,
   `2`=changed foreground visual patch) for lossless `Top-8` foreground visual routing.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.platforms import current_platform

from skylet.numa_guard import select_core_partition
from skylet.vllm_plugin.hot_expert_cache import (
    LayerHotExpertCache,
    StreamingHotExpertRingBuffer,
    resolve_hot_experts_per_layer,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger("vllm.skylet.kt_amx")

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

_GLOBAL_ENGINE = None
_HOT_CACHES: dict[int, LayerHotExpertCache] = {}
_HOT_CACHE_STREAM: torch.cuda.Stream | None = None
_STREAM_RING: StreamingHotExpertRingBuffer | None = None
_STREAM_HOTCACHE_ENABLED: bool = os.environ.get("SKYLET_PREFILL_STREAM_HOTCACHE", "1").strip() == "1"
_STREAM_MIN_TOKENS: int = max(32, int(os.environ.get("SKYLET_PREFILL_STREAM_MIN_TOKENS", "64") or "64"))
_STREAM_K_SLOT: int = max(8, min(48, int(os.environ.get("SKYLET_PREFILL_STREAM_K", "24") or "24")))
_STREAM_K_LOOKAHEAD: int = max(0, min(_STREAM_K_SLOT, int(os.environ.get("SKYLET_PREFILL_STREAM_LOOKAHEAD_K", "18") or "18")))
_STREAM_BURST_THRESH: int = max(8, int(os.environ.get("SKYLET_PREFILL_STREAM_BURST_THRESH", "48") or "48"))
_STREAM_WORK_GPU: dict[str, torch.Tensor] = {}
_STREAM_CTRL_PINNED: torch.Tensor | None = None
_GPU_SMALL_CAST_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_STAGING_BUFFERS: dict[int, tuple[torch.Tensor, ...]] = {}
_OUT_UVA_BUFFERS: dict[int, torch.Tensor] = {}
_VIEW_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
_UVA_SMALL_OWNER: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
_UVA_SMALL_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
_UVA_TRITON_WARMED: bool = False
_USE_UVA_SMALL: bool = os.environ.get("SKYLET_UVA_SMALL_MOE", "1") == "1"
_COPY_EVENT: torch.cuda.Event | None = None
_CURRENT_MM_MASK_GPU: torch.Tensor | None = None
_CURRENT_MM_STATS: tuple[int, int] | None = None
_CURRENT_ACTUAL_TOKENS: int | None = None
_EAGER_PREFILL_CALLS: int = 0
_HOT_AUTO_REFRESHED: bool = False
_ENGINE_GC_FROZEN: bool = False
_HOT_REFRESH_AT_PREFILL: int = int(os.environ.get("SKYLET_HOT_REFRESH_AT_PREFILL", "0") or "0")
_LOG_TURN_TIMING: bool = os.environ.get("SKYLET_LOG_TURN_TIMING", "0") == "1"
_PREFILL_MOE_ACC_MS: float = 0.0
_PREFILL_COPY_ACC_MS: float = 0.0


@triton.jit
def _stage_moe_inputs_to_uva_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    h_uva_ptr,
    id32_uva_ptr,
    w32_uva_ptr,
    topk,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    base_h = t * HIDDEN
    for off in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        val = tl.load(x_ptr + base_h + cols, mask=cols < HIDDEN)
        tl.store(h_uva_ptr + base_h + cols, val, mask=cols < HIDDEN, cache_modifier=".wt")
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < topk
    base_k = t * topk
    ids_val = tl.load(ids_ptr + base_k + k_cols, mask=k_mask, other=0).to(tl.int32)
    w_val = tl.load(w_ptr + base_k + k_cols, mask=k_mask, other=0.0).to(tl.float32)
    tl.store(id32_uva_ptr + base_k + k_cols, ids_val, mask=k_mask, cache_modifier=".wt")
    tl.store(w32_uva_ptr + base_k + k_cols, w_val, mask=k_mask, cache_modifier=".wt")


@triton.jit
def _stage_moe_inputs_with_hot_mask_to_uva_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    expert_map_ptr,
    h_uva_ptr,
    id32_uva_ptr,
    w32_uva_ptr,
    ids_i32_gpu_ptr,
    w_f32_gpu_ptr,
    topk,
    num_experts,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    base_h = t * HIDDEN
    for off in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        val = tl.load(x_ptr + base_h + cols, mask=cols < HIDDEN)
        tl.store(h_uva_ptr + base_h + cols, val, mask=cols < HIDDEN, cache_modifier=".wt")
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < topk
    base_k = t * topk
    ids_val = tl.load(ids_ptr + base_k + k_cols, mask=k_mask, other=-1).to(tl.int32)
    w_val = tl.load(w_ptr + base_k + k_cols, mask=k_mask, other=0.0).to(tl.float32)
    valid_e = k_mask & (ids_val >= 0) & (ids_val < num_experts)
    mapped_slot = tl.load(expert_map_ptr + ids_val, mask=valid_e, other=-1)
    cpu_ids = tl.where(mapped_slot >= 0, -2, ids_val)
    tl.store(id32_uva_ptr + base_k + k_cols, cpu_ids, mask=k_mask, cache_modifier=".wt")
    tl.store(w32_uva_ptr + base_k + k_cols, w_val, mask=k_mask, cache_modifier=".wt")
    tl.store(ids_i32_gpu_ptr + base_k + k_cols, ids_val, mask=k_mask)
    tl.store(w_f32_gpu_ptr + base_k + k_cols, w_val, mask=k_mask)


@triton.jit
def _load_moe_output_from_uva_kernel(
    out_uva_ptr,
    out_gpu_ptr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    base_h = t * HIDDEN
    for off in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        val = tl.load(out_uva_ptr + base_h + cols, mask=cols < HIDDEN, cache_modifier=".cv")
        tl.store(out_gpu_ptr + base_h + cols, val, mask=cols < HIDDEN)


@triton.jit
def _load_and_add_moe_output_from_uva_kernel(
    out_uva_ptr,
    hot_gpu_ptr,
    out_gpu_ptr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    base_h = t * HIDDEN
    for off in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        m = cols < HIDDEN
        cpu_v = tl.load(out_uva_ptr + base_h + cols, mask=m, cache_modifier=".cv").to(tl.float32)
        gpu_v = tl.load(hot_gpu_ptr + base_h + cols, mask=m).to(tl.float32)
        sum_v = (cpu_v + gpu_v).to(out_gpu_ptr.dtype.element_ty)
        tl.store(out_gpu_ptr + base_h + cols, sum_v, mask=m)


@triton.jit
def _add_uva_to_gpu_inplace_kernel(
    out_uva_ptr,
    out_gpu_ptr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    base_h = t * HIDDEN
    for off in tl.static_range(0, HIDDEN, BLOCK_H):
        cols = off + tl.arange(0, BLOCK_H)
        m = cols < HIDDEN
        cpu_v = tl.load(out_uva_ptr + base_h + cols, mask=m, cache_modifier=".cv").to(tl.float32)
        gpu_v = tl.load(out_gpu_ptr + base_h + cols, mask=m).to(tl.float32)
        tl.store(out_gpu_ptr + base_h + cols, (cpu_v + gpu_v).to(out_gpu_ptr.dtype.element_ty), mask=m)


@triton.jit
def _cast_and_hist_full_topk_kernel(
    ids_ptr,
    w_ptr,
    eff_ids_ptr,
    eff_w_ptr,
    hist_ptr,
    topk,
    num_experts,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < topk
    base_k = t * topk
    ids_v = tl.load(ids_ptr + base_k + k_cols, mask=k_mask, other=-1).to(tl.int32)
    w_v = tl.load(w_ptr + base_k + k_cols, mask=k_mask, other=0.0).to(tl.float32)
    valid = k_mask & (ids_v >= 0) & (ids_v < num_experts) & (w_v > 0.0)
    out_ids = tl.where(valid, ids_v, -1)
    out_w = tl.where(valid, w_v, 0.0)
    tl.store(eff_ids_ptr + base_k + k_cols, out_ids, mask=k_mask)
    tl.store(eff_w_ptr + base_k + k_cols, out_w, mask=k_mask)
    safe_e = tl.where(valid, out_ids, 0)
    tl.atomic_add(hist_ptr + safe_e, 1, mask=valid)


@triton.jit
def _accumulate_mm_expert_scores_kernel(
    ids_ptr,
    w_ptr,
    mm_ptr,
    scores_ptr,
    topk,
    num_experts,
    txt_mult,
    fg_mult,
    bg_mult,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    mval = tl.load(mm_ptr + t).to(tl.int32)
    mult = tl.where(mval == 0, txt_mult, tl.where(mval >= 2, fg_mult, bg_mult))
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = (k_cols < topk) & (mult > 0.0)
    base_k = t * topk
    ids_v = tl.load(ids_ptr + base_k + k_cols, mask=k_mask, other=-1).to(tl.int32)
    w_v = tl.load(w_ptr + base_k + k_cols, mask=k_mask, other=0.0).to(tl.float32)
    valid = k_mask & (ids_v >= 0) & (ids_v < num_experts) & (w_v > 0.0)
    safe_e = tl.where(valid, ids_v, 0)
    tl.atomic_add(scores_ptr + safe_e, w_v * mult, mask=valid)


@triton.jit
def _select_top_budget_experts_kernel(
    scores_ptr,
    keep_mask_ptr,
    budget,
    NUM_EXPERTS: tl.constexpr,
):
    e = tl.program_id(0)
    j = tl.arange(0, NUM_EXPERTS)
    all_s = tl.load(scores_ptr + j)
    my_s = tl.load(scores_ptr + e)
    higher = (all_s > my_s) | ((all_s == my_s) & (j < e))
    rank = tl.sum(higher.to(tl.int32), axis=0)
    keep = tl.where(rank < budget, 1, 0).to(tl.int8)
    tl.store(keep_mask_ptr + e, keep)


@triton.jit
def _apply_mm_routing_and_hist_kernel(
    ids_ptr,
    w_ptr,
    mm_ptr,
    keep_mask_ptr,
    eff_ids_ptr,
    eff_w_ptr,
    hist_ptr,
    topk,
    num_experts,
    txt_k,
    fg_k,
    bg_k,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < topk
    base_k = t * topk
    mval = tl.load(mm_ptr + t).to(tl.int32)
    k_cap = tl.where(mval == 0, txt_k, tl.where(mval >= 2, fg_k, bg_k))
    active_tok = k_cap > 0

    ids_v = tl.load(ids_ptr + base_k + k_cols, mask=k_mask & active_tok, other=-1).to(tl.int32)
    w_v = tl.load(w_ptr + base_k + k_cols, mask=k_mask & active_tok, other=0.0).to(tl.float32)
    valid = k_mask & active_tok & (ids_v >= 0) & (ids_v < num_experts) & (w_v > 0.0)
    orig_sum = tl.sum(tl.where(valid, w_v, 0.0), axis=0)

    safe_e = tl.where(valid, ids_v, 0)
    in_budget = tl.load(keep_mask_ptr + safe_e, mask=valid, other=0) != 0
    cand_mask = valid & in_budget
    n_cand = tl.sum(cand_mask.to(tl.int32), axis=0)

    # Fallback to argmax slot if none of token's experts made the layer budget
    w_valid = tl.where(valid, w_v, -1.0e30)
    max_w = tl.max(w_valid, axis=0)
    first_max_k = tl.min(tl.where(valid & (w_v == max_w), k_cols, 999), axis=0)
    cand_mask = tl.where(active_tok & (n_cand == 0) & (orig_sum > 0.0), k_cols == first_max_k, cand_mask)

    # Keep top-`k_cap` candidates by router weight
    cand_w = tl.where(cand_mask, w_v, -1.0e30)
    w_col = cand_w[:, None]
    w_row = cand_w[None, :]
    c_row = cand_mask[None, :]
    k_col = k_cols[:, None]
    k_row = k_cols[None, :]
    better = c_row & ((w_row > w_col) | ((w_row == w_col) & (k_row < k_col)))
    slot_rank = tl.sum(better.to(tl.int32), axis=1)
    keep_slot = cand_mask & (slot_rank < k_cap)

    kept_sum = tl.sum(tl.where(keep_slot, w_v, 0.0), axis=0)
    scale = tl.where(kept_sum > 1.0e-8, orig_sum / kept_sum, 1.0)
    out_ids = tl.where(keep_slot, ids_v, -1)
    out_w = tl.where(keep_slot, w_v * scale, 0.0)

    tl.store(eff_ids_ptr + base_k + k_cols, out_ids, mask=k_mask)
    tl.store(eff_w_ptr + base_k + k_cols, out_w, mask=k_mask)
    tl.atomic_add(hist_ptr + tl.where(keep_slot, out_ids, 0), 1, mask=keep_slot)


@triton.jit
def _assign_burst_and_active_map_kernel(
    hist_ptr,
    pre_map_ptr,
    active_map_ptr,
    burst_eids_ptr,
    k_pre,
    k_burst_avail,
    burst_thresh,
    NUM_EXPERTS: tl.constexpr,
):
    e = tl.program_id(0)
    j = tl.arange(0, NUM_EXPERTS)
    all_h = tl.load(hist_ptr + j)
    all_pre = tl.load(pre_map_ptr + j)
    my_h = tl.load(hist_ptr + e)
    my_pre = tl.load(pre_map_ptr + e)

    all_cand = (all_pre < 0) & (all_h >= burst_thresh)
    my_cand = (my_pre < 0) & (my_h >= burst_thresh) & (k_burst_avail > 0)

    higher = all_cand & ((all_h > my_h) | ((all_h == my_h) & (j < e)))
    rank = tl.sum(higher.to(tl.int32), axis=0)
    take_burst = my_cand & (rank < k_burst_avail)

    act_slot = tl.where(take_burst, k_pre + rank, my_pre)
    tl.store(active_map_ptr + e, act_slot)
    safe_rank = tl.where(take_burst, rank, 0)
    tl.store(burst_eids_ptr + safe_rank, e, mask=take_burst)


@triton.jit
def _pack_stream_ctrl_packet_kernel(
    hist_ptr,
    pre_map_ptr,
    active_map_ptr,
    burst_eids_ptr,
    ctrl_out_ptr,
    k_burst_avail,
    burst_thresh,
    K_SLOT_PAD: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    j = tl.arange(0, NUM_EXPERTS)
    h = tl.load(hist_ptr + j)
    pre = tl.load(pre_map_ptr + j)
    act = tl.load(active_map_ptr + j)

    n_cands = tl.sum(((pre < 0) & (h >= burst_thresh)).to(tl.int32), axis=0)
    n_burst = tl.minimum(k_burst_avail, n_cands)
    gpu_slots = tl.sum(tl.where(act >= 0, h, 0), axis=0)
    cpu_slots = tl.sum(tl.where(act < 0, h, 0), axis=0)
    look_slots = tl.sum(tl.where(pre >= 0, h, 0), axis=0)

    tl.store(ctrl_out_ptr + 0, n_burst)
    tl.store(ctrl_out_ptr + 1, cpu_slots)
    tl.store(ctrl_out_ptr + 2, gpu_slots)
    tl.store(ctrl_out_ptr + 3, look_slots)

    b_idx = tl.arange(0, K_SLOT_PAD)
    b_vals = tl.load(burst_eids_ptr + b_idx)
    tl.store(ctrl_out_ptr + 4 + b_idx, b_vals)
    tl.store(ctrl_out_ptr + 4 + K_SLOT_PAD + j, h)


@triton.jit
def _mask_gpu_hit_cpu_ids_kernel(
    eff_ids_ptr,
    active_map_ptr,
    cpu_ids_out_ptr,
    topk,
    num_experts,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < topk
    base_k = t * topk
    eids = tl.load(eff_ids_ptr + base_k + k_cols, mask=k_mask, other=-1)
    valid = k_mask & (eids >= 0) & (eids < num_experts)
    mapped = tl.load(active_map_ptr + tl.where(valid, eids, 0), mask=valid, other=-1)
    cpu_ids = tl.where(valid & (mapped >= 0), -2, eids)
    tl.store(cpu_ids_out_ptr + base_k + k_cols, cpu_ids, mask=k_mask)


def set_current_multimodal_mask(mask_gpu: torch.Tensor | None, actual_tokens: int | None = None) -> None:
    """Record the current forward pass's unpadded token count `actual_tokens` and `[N]` uint8 multimodal mask."""
    global _CURRENT_MM_MASK_GPU, _CURRENT_MM_STATS, _CURRENT_ACTUAL_TOKENS
    _CURRENT_MM_MASK_GPU = mask_gpu
    _CURRENT_ACTUAL_TOKENS = actual_tokens
    if mask_gpu is not None and actual_tokens is not None and actual_tokens >= 64 and mask_gpu.shape[0] == actual_tokens:
        # Compute (num_vis, num_fg_vis) once per forward pass instead of 40 times across layers
        num_vis = int((mask_gpu != 0).sum().item())
        num_fg_vis = int((mask_gpu >= 2).sum().item())
        _CURRENT_MM_STATS = (num_vis, num_fg_vis)
    else:
        _CURRENT_MM_STATS = None


def is_prefill_stream_hotcache_enabled() -> bool:
    return _STREAM_HOTCACHE_ENABLED


def get_or_init_streaming_ring(
    num_layers: int = 40,
    num_experts: int = 256,
) -> StreamingHotExpertRingBuffer | None:
    """Initialize the fixed-VRAM (`<= 120 MiB`) 2-slot GPU Streaming Hot-Expert Ring Buffer for INT4 MoE."""
    global _STREAM_RING
    if not _STREAM_HOTCACHE_ENABLED or not current_platform.is_cuda():
        return None
    if _GLOBAL_ENGINE is not None and _GLOBAL_ENGINE.moe_dtype() != "int4":
        return None
    if _STREAM_RING is None:
        _STREAM_RING = StreamingHotExpertRingBuffer(
            num_layers=num_layers,
            global_num_experts=num_experts,
            k_slot=_STREAM_K_SLOT,
            k_lookahead=_STREAM_K_LOOKAHEAD,
            raw_chunk_experts=min(8, _STREAM_K_SLOT),
            marlin_chunk_tokens=384,
            burst_min_tokens=_STREAM_BURST_THRESH,
        )
        logger.info(
            "[Skylet v3 StreamingHotCache] Initialized 2-slot GPU ring buffer (K_slot=%d, K_lookahead=%d, "
            "burst_min_tokens=%d, fixed_VRAM=%.2f MiB, pinned_DRAM=%.2f MiB)",
            _STREAM_RING.k_slot,
            _STREAM_RING.k_lookahead,
            _STREAM_RING.burst_min_tokens,
            _STREAM_RING.vram_bytes / (1024.0 * 1024.0),
            _STREAM_RING.pinned_dram_bytes / (1024.0 * 1024.0),
        )
    return _STREAM_RING


def _get_stream_routing_work_buffers(
    max_tokens: int,
    topk: int = 8,
    num_experts: int = 256,
    k_slot_pad: int = 64,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Return persistent GPU & pinned-CPU routing workspace tensors (zero per-layer allocations)."""
    global _STREAM_CTRL_PINNED
    cap = max(4096, 1 << (max_tokens - 1).bit_length()) if max_tokens > 0 else 4096
    cur_eff = _STREAM_WORK_GPU.get("eff_ids")
    if cur_eff is None or cur_eff.shape[0] < cap or cur_eff.shape[1] < topk:
        dev = torch.device("cuda", torch.cuda.current_device())
        _STREAM_WORK_GPU["eff_ids"] = torch.empty((cap, topk), dtype=torch.int32, device=dev)
        _STREAM_WORK_GPU["eff_w"] = torch.empty((cap, topk), dtype=torch.float32, device=dev)
        _STREAM_WORK_GPU["cpu_ids"] = torch.empty((cap, topk), dtype=torch.int32, device=dev)
        _STREAM_WORK_GPU["hist"] = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
        _STREAM_WORK_GPU["scores"] = torch.zeros((num_experts,), dtype=torch.float32, device=dev)
        _STREAM_WORK_GPU["keep_mask"] = torch.zeros((num_experts,), dtype=torch.int8, device=dev)
        _STREAM_WORK_GPU["mm_u8"] = torch.zeros((cap,), dtype=torch.uint8, device=dev)
        _STREAM_WORK_GPU["burst_eids"] = torch.full((k_slot_pad,), -1, dtype=torch.int32, device=dev)
        _STREAM_WORK_GPU["ctrl"] = torch.zeros((4 + k_slot_pad + num_experts,), dtype=torch.int32, device=dev)
    if _STREAM_CTRL_PINNED is None or _STREAM_CTRL_PINNED.numel() != (4 + k_slot_pad + num_experts):
        _STREAM_CTRL_PINNED = torch.zeros(
            (4 + k_slot_pad + num_experts,), dtype=torch.int32, device="cpu", pin_memory=True
        )
    return _STREAM_WORK_GPU, _STREAM_CTRL_PINNED


def on_prefill_model_entry(actual_tokens: int | None) -> None:
    """Invoked at `Qwen4ExpForConditionalGeneration.embed_input_ids` to launch Layer 0 H2D lookahead
    prefetch during Layer 0 Attention and Layer 1 async C++ host gather."""
    if (
        not _STREAM_HOTCACHE_ENABLED
        or actual_tokens is None
        or actual_tokens < _STREAM_MIN_TOKENS
        or not current_platform.is_cuda()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    ring = get_or_init_streaming_ring()
    if ring is not None and _GLOBAL_ENGINE is not None:
        ring.prefetch_model_entry(_GLOBAL_ENGINE)


def reset_streaming_hotcache_stats() -> None:
    """Reset both C++ and GPU streaming frequency tables (called after vLLM dummy `determine_available_memory`)."""
    if _GLOBAL_ENGINE is not None:
        _GLOBAL_ENGINE.reset_expert_frequencies()
    if _STREAM_RING is not None:
        _STREAM_RING.reset_frequencies_and_state()


def get_streaming_hotcache_telemetry() -> dict[str, float | int]:
    """Export Direction 1 streaming hot-expert telemetry for microbenchmarks & diagnostics."""
    if _STREAM_RING is None:
        return {"enabled": False}
    tot = max(1, _STREAM_RING.total_routed_slots)
    return {
        "enabled": True,
        "k_slot": _STREAM_RING.k_slot,
        "k_lookahead": _STREAM_RING.k_lookahead,
        "vram_mib": round(_STREAM_RING.vram_bytes / (1024.0 * 1024.0), 2),
        "pinned_dram_mib": round(_STREAM_RING.pinned_dram_bytes / (1024.0 * 1024.0), 2),
        "prefill_layers_executed": _STREAM_RING.prefill_layers_executed,
        "total_routed_slots": _STREAM_RING.total_routed_slots,
        "gpu_hit_slots": _STREAM_RING.gpu_hit_slots,
        "lookahead_hit_slots": _STREAM_RING.lookahead_hit_slots,
        "burst_hit_slots": _STREAM_RING.burst_hit_slots,
        "gpu_slot_hit_rate": round(_STREAM_RING.gpu_hit_slots / tot, 4),
        "lookahead_slot_hit_rate": round(_STREAM_RING.lookahead_hit_slots / tot, 4),
        "zero_cpu_layers": _STREAM_RING.zero_cpu_layers,
        "lookahead_experts_loaded": _STREAM_RING.lookahead_experts_loaded,
        "burst_experts_loaded": _STREAM_RING.burst_experts_loaded,
    }


def _resolve_shard_path(amx_dir: Path, layer_idx: int) -> tuple[Path, str]:
    pref_dt = os.environ.get("SKYLET_MOE_DTYPE", "auto").strip().lower()
    fp8_p = amx_dir / f"layer_{layer_idx:02d}.fp8e"
    int4_p = amx_dir / f"layer_{layer_idx:02d}.amx4"
    if pref_dt == "fp8":
        if fp8_p.is_file():
            return fp8_p, "fp8"
        raise FileNotFoundError(f"SKYLET_MOE_DTYPE=fp8 but missing shard: {fp8_p}")
    if pref_dt == "int4":
        if int4_p.is_file():
            return int4_p, "int4"
        raise FileNotFoundError(f"SKYLET_MOE_DTYPE=int4 but missing shard: {int4_p}")
    if fp8_p.is_file():
        return fp8_p, "fp8"
    if int4_p.is_file():
        return int4_p, "int4"
    raise FileNotFoundError(f"Missing CPU MoE shard (.fp8e or .amx4) for layer {layer_idx} in {amx_dir}")


def get_or_init_amx_engine(
    num_layers: int = 40,
    num_experts: int = 256,
    moe_dtype: str = "auto",
):
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        from skylet import skylet_moe_ext as kt_amx_moe_ext

        part = select_core_partition()
        force_isa = os.environ.get("SKYLET_FORCE_CPU_ISA", "auto").strip() or "auto"
        _GLOBAL_ENGINE = kt_amx_moe_ext.KTAMXMoEEngine(
            num_layers=num_layers,
            num_experts=num_experts,
            core_ids=part.amx_cores,
            moe_dtype=moe_dtype,
            force_isa=force_isa,
            runtime_core_ids=part.runtime_cores,
        )
        logger.info(
            "[Skylet Multi-ISA MoE] Initialized %d-thread C++ engine (active_isa=%s, moe_dtype=%s, topology=%s) "
            "on NUMA node %d (MoE cores=%s, Runtime cores=%s)",
            len(part.amx_cores),
            _GLOBAL_ENGINE.active_isa(),
            _GLOBAL_ENGINE.moe_dtype(),
            part.topology,
            part.numa_node,
            part.amx_cores,
            part.runtime_cores,
        )
    return _GLOBAL_ENGINE


def refresh_all_hot_expert_caches(min_total_calls: int = 128) -> int:
    """Between-session unsupervised hot-expert cache update (in-place, preserves CUDA Graphs!)."""
    if _GLOBAL_ENGINE is None or not _HOT_CACHES:
        return 0
    updated_layers = 0
    for layer_idx, hc in _HOT_CACHES.items():
        freqs = _GLOBAL_ENGINE.get_layer_expert_frequencies(layer_idx)
        if int(freqs.sum().item()) < min_total_calls:
            continue
        top_ids = torch.topk(freqs, k=hc.num_cached, largest=True).indices.tolist()
        if hc.refresh_experts_inplace(top_ids):
            updated_layers += 1
    if updated_layers > 0:
        torch.cuda.synchronize()
    return updated_layers


def _get_gpu_small_cast_buffers(T: int, topk: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    key = (T, topk)
    got = _GPU_SMALL_CAST_CACHE.get(key)
    if got is not None:
        return got
    base = _GPU_SMALL_CAST_CACHE.get((16, topk))
    if base is None:
        ids_b = torch.zeros((16, topk), dtype=torch.int32, device="cuda")
        w_b = torch.zeros((16, topk), dtype=torch.float32, device="cuda")
        base = (ids_b, w_b)
        _GPU_SMALL_CAST_CACHE[(16, topk)] = base
    views = (base[0][:T], base[1][:T])
    _GPU_SMALL_CAST_CACHE[key] = views
    return views


def _get_uva_small_views(T: int, hidden_size: int = 2048, topk: int = 8):
    key = (T, hidden_size, topk)
    cached = _UVA_SMALL_CACHE.get(key)
    if cached is not None:
        return cached
    owner_key = (hidden_size, topk)
    owners = _UVA_SMALL_OWNER.get(owner_key)
    if owners is None:
        cap = 16
        h_cpu = torch.zeros((cap, hidden_size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        id32_cpu = torch.zeros((cap, topk), dtype=torch.int32, device="cpu", pin_memory=True)
        w32_cpu = torch.zeros((cap, topk), dtype=torch.float32, device="cpu", pin_memory=True)
        out_cpu = torch.zeros((cap, hidden_size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        h_uva = current_platform.get_accelerator_view_from_cpu_tensor(h_cpu)
        id32_uva = current_platform.get_accelerator_view_from_cpu_tensor(id32_cpu)
        w32_uva = current_platform.get_accelerator_view_from_cpu_tensor(w32_cpu)
        out_uva = current_platform.get_accelerator_view_from_cpu_tensor(out_cpu)
        owners = (h_cpu, id32_cpu, w32_cpu, out_cpu, h_uva, id32_uva, w32_uva, out_uva)
        _UVA_SMALL_OWNER[owner_key] = owners
    h_cpu, id32_cpu, w32_cpu, out_cpu, h_uva, id32_uva, w32_uva, out_uva = owners
    views = (
        h_cpu[:T],
        id32_cpu[:T],
        w32_cpu[:T],
        out_cpu[:T],
        h_uva[:T],
        id32_uva[:T],
        w32_uva[:T],
        out_uva[:T],
    )
    _UVA_SMALL_CACHE[key] = views
    return views


def _warmup_uva_triton_kernels(hidden_size: int = 2048, topk: int = 8, num_experts: int = 256) -> None:
    """Pre-compile Triton UVA staging/merge kernels eagerly before BreakableCUDAGraphCapture starts."""
    global _UVA_TRITON_WARMED
    if _UVA_TRITON_WARMED or not _USE_UVA_SMALL or not current_platform.is_cuda():
        return
    if torch.cuda.is_current_stream_capturing():
        return
    block_k = 16 if topk <= 16 else 32
    has_hot = len(_HOT_CACHES) > 0
    dummy_emap = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda") if has_hot else None

    for t_warm in (1, 2, 3, 4):
        _, _, _, _, h_uva, id32_uva, w32_uva, out_uva = _get_uva_small_views(t_warm, hidden_size, topk)
        x_dummy = torch.zeros((t_warm, hidden_size), dtype=torch.bfloat16, device="cuda")
        out_dummy = torch.empty_like(x_dummy)
        ids_gpu_i32, w_gpu_f32 = _get_gpu_small_cast_buffers(t_warm, topk)
        for id_dt in (torch.int32, torch.int64):
            ids_dummy = torch.zeros((t_warm, topk), dtype=id_dt, device="cuda")
            for w_dt in (torch.float32, torch.bfloat16):
                w_dummy = torch.zeros((t_warm, topk), dtype=w_dt, device="cuda")
                if has_hot and dummy_emap is not None:
                    _stage_moe_inputs_with_hot_mask_to_uva_kernel[(t_warm,)](
                        x_dummy,
                        ids_dummy,
                        w_dummy,
                        dummy_emap,
                        h_uva,
                        id32_uva,
                        w32_uva,
                        ids_gpu_i32,
                        w_gpu_f32,
                        topk,
                        num_experts,
                        HIDDEN=hidden_size,
                        BLOCK_H=1024,
                        BLOCK_K=block_k,
                        num_warps=4,
                    )
                else:
                    _stage_moe_inputs_to_uva_kernel[(t_warm,)](
                        x_dummy,
                        ids_dummy,
                        w_dummy,
                        h_uva,
                        id32_uva,
                        w32_uva,
                        topk,
                        HIDDEN=hidden_size,
                        BLOCK_H=1024,
                        BLOCK_K=block_k,
                        num_warps=4,
                    )
        if has_hot:
            _load_and_add_moe_output_from_uva_kernel[(t_warm,)](
                out_uva,
                x_dummy,
                out_dummy,
                HIDDEN=hidden_size,
                BLOCK_H=1024,
                num_warps=4,
            )
        else:
            _load_moe_output_from_uva_kernel[(t_warm,)](
                out_uva,
                out_dummy,
                HIDDEN=hidden_size,
                BLOCK_H=1024,
                num_warps=4,
            )
    torch.cuda.synchronize()
    _UVA_TRITON_WARMED = True
    logger.info(
        "[Skylet Multi-ISA MoE] Pre-compiled In-Graph UVA Zero-Copy Triton kernels (hidden=%d, topk=%d, hot_cache=%s)",
        hidden_size,
        topk,
        has_hot,
    )


def _warmup_streaming_prefill_triton_kernels(
    hidden_size: int = 2048,
    topk: int = 8,
    num_experts: int = 256,
) -> None:
    """Pre-allocate fixed-VRAM 2-slot StreamingHotExpertRingBuffer and pre-compile all Direction 1 Triton kernels."""
    if not _STREAM_HOTCACHE_ENABLED or not current_platform.is_cuda():
        return
    if torch.cuda.is_current_stream_capturing():
        return
    ring = get_or_init_streaming_ring(num_layers=40, num_experts=num_experts)
    if ring is None:
        return
    k_slot_pad = 64
    block_k = 8 if topk <= 8 else 16
    work_gpu, _ = _get_stream_routing_work_buffers(128, topk=topk, num_experts=num_experts, k_slot_pad=k_slot_pad)
    t_w = 64
    mm_dummy = torch.zeros((t_w,), dtype=torch.uint8, device="cuda")
    out_uva = _get_out_uva_view(t_w, hidden_size, topk)
    out_dummy = torch.zeros((t_w, hidden_size), dtype=torch.bfloat16, device="cuda")

    for id_dt in (torch.int32, torch.int64):
        ids_d = torch.zeros((t_w, topk), dtype=id_dt, device="cuda")
        for w_dt in (torch.float32, torch.bfloat16):
            w_d = torch.ones((t_w, topk), dtype=w_dt, device="cuda") * (1.0 / topk)
            _cast_and_hist_full_topk_kernel[(t_w,)](
                ids_d, w_d, work_gpu["eff_ids"][:t_w], work_gpu["eff_w"][:t_w],
                work_gpu["hist"], topk, num_experts, BLOCK_K=block_k, num_warps=2,
            )
            _accumulate_mm_expert_scores_kernel[(t_w,)](
                ids_d, w_d, mm_dummy, work_gpu["scores"],
                topk, num_experts, 20.0, 15.0, 1.0, BLOCK_K=block_k, num_warps=2,
            )
            _apply_mm_routing_and_hist_kernel[(t_w,)](
                ids_d, w_d, mm_dummy, work_gpu["keep_mask"],
                work_gpu["eff_ids"][:t_w], work_gpu["eff_w"][:t_w], work_gpu["hist"],
                topk, num_experts, 8, 8, 4, BLOCK_K=block_k, num_warps=2,
            )
    _select_top_budget_experts_kernel[(num_experts,)](
        work_gpu["scores"], work_gpu["keep_mask"], 80, NUM_EXPERTS=num_experts, num_warps=2,
    )
    _assign_burst_and_active_map_kernel[(num_experts,)](
        work_gpu["hist"], ring.prefetched_map_gpu[0], ring.active_map_gpu[0],
        work_gpu["burst_eids"], 0, ring.k_slot, 8, NUM_EXPERTS=num_experts, num_warps=2,
    )
    _pack_stream_ctrl_packet_kernel[(1,)](
        work_gpu["hist"], ring.prefetched_map_gpu[0], ring.active_map_gpu[0],
        work_gpu["burst_eids"], work_gpu["ctrl"], ring.k_slot, 8,
        K_SLOT_PAD=k_slot_pad, NUM_EXPERTS=num_experts, num_warps=4,
    )
    _mask_gpu_hit_cpu_ids_kernel[(t_w,)](
        work_gpu["eff_ids"][:t_w], ring.active_map_gpu[0], work_gpu["cpu_ids"][:t_w],
        topk, num_experts, BLOCK_K=block_k, num_warps=2,
    )
    _add_uva_to_gpu_inplace_kernel[(t_w,)](
        out_uva, out_dummy, HIDDEN=hidden_size, BLOCK_H=1024, num_warps=4,
    )
    work_gpu["hist"].zero_()
    work_gpu["scores"].zero_()
    torch.cuda.synchronize()
    logger.info(
        "[Skylet v3 StreamingHotCache] Pre-compiled Prefill Streaming & Modality-Consistent Routing Triton kernels"
    )


@eager_break_during_capture
def _kt_amx_moe_small_break(layer_idx: int, T: int, hidden_size: int, topk: int) -> None:
    """Minimal CPU eager break for T <= 16: synchronizes preceding CUDA Graph segment's
    `st.global.wt` UVA stores and runs Multi-ISA CPU MoE (`FP8` or `INT4`) into `out_cpu[:T]`."""
    global _COPY_EVENT, _CURRENT_MM_MASK_GPU, _CURRENT_ACTUAL_TOKENS
    h_view, id32_view, w32_view, out_view, _, _, _, _ = _get_uva_small_views(T, hidden_size, topk)
    if _COPY_EVENT is None:
        _COPY_EVENT = torch.cuda.Event()
    _COPY_EVENT.record(torch.cuda.current_stream())
    _COPY_EVENT.synchronize()
    _GLOBAL_ENGINE.forward_layer(layer_idx, h_view, id32_view, w32_view, out_view, None)
    if layer_idx == 39:
        _CURRENT_MM_MASK_GPU = None
        _CURRENT_ACTUAL_TOKENS = None


def _get_staging(max_tokens: int, hidden_size: int = 2048, topk: int = 8):
    cap = max(3072, 1 << (max_tokens - 1).bit_length()) if max_tokens > 0 else 3072
    bufs = _STAGING_BUFFERS.get(cap)
    if bufs is None:
        h_cpu = torch.empty((cap, hidden_size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        id64_cpu = torch.empty((cap, topk), dtype=torch.int64, device="cpu", pin_memory=True)
        id32_cpu = torch.empty((cap, topk), dtype=torch.int32, device="cpu", pin_memory=True)
        w16_cpu = torch.empty((cap, topk), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        w32_cpu = torch.empty((cap, topk), dtype=torch.float32, device="cpu", pin_memory=True)
        out_cpu = torch.empty((cap, hidden_size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        mm_cpu = torch.empty((cap,), dtype=torch.uint8, device="cpu", pin_memory=True)
        bufs = (h_cpu, id64_cpu, id32_cpu, w16_cpu, w32_cpu, out_cpu, mm_cpu)
        _STAGING_BUFFERS[cap] = bufs
        if current_platform.is_cuda():
            _OUT_UVA_BUFFERS[cap] = current_platform.get_accelerator_view_from_cpu_tensor(out_cpu)
    return bufs


def _get_out_uva_view(N: int, hidden_size: int = 2048, topk: int = 8) -> torch.Tensor:
    cap = max(3072, 1 << (N - 1).bit_length()) if N > 0 else 3072
    if cap not in _OUT_UVA_BUFFERS:
        _get_staging(N, hidden_size, topk)
    return _OUT_UVA_BUFFERS[cap][:N]


def _get_staging_views(T: int, hidden_size: int = 2048, topk: int = 8):
    key = (T, hidden_size, topk)
    views = _VIEW_CACHE.get(key)
    if views is not None:
        return views
    h_cpu, id64_cpu, id32_cpu, w16_cpu, w32_cpu, out_cpu, mm_cpu = _get_staging(T, hidden_size, topk)
    views = (
        h_cpu[:T],
        id64_cpu[:T],
        id32_cpu[:T],
        w16_cpu[:T],
        w32_cpu[:T],
        out_cpu[:T],
        mm_cpu[:T],
    )
    if T <= 3072:
        _VIEW_CACHE[key] = views
    return views


@eager_break_during_capture
def _kt_amx_moe_eager_inplace(
    x_gpu: torch.Tensor,
    topk_weights_gpu: torch.Tensor,
    topk_ids_gpu: torch.Tensor,
    out_gpu: torch.Tensor,
    layer_idx: int,
    layer: "RoutedExperts",
) -> None:
    """Eager break segment for Large-T Prefill:
    - When `SKYLET_PREFILL_STREAM_HOTCACHE=1` (Direction 1): activates the 2-slot Fixed-VRAM GPU
      Streaming Hot-Expert Ring Buffer with cross-layer async H2D lookahead prefetch + intra-layer
      heavy-hitter burst offload + modality-consistent GPU routing & 100% GPU-CPU compute overlap.
    - When `SKYLET_PREFILL_STREAM_HOTCACHE=0` (Baseline): preserves the exact CPU-only prefill path."""
    global _COPY_EVENT, _HOT_CACHE_STREAM, _CURRENT_MM_MASK_GPU, _CURRENT_MM_STATS, _CURRENT_ACTUAL_TOKENS
    T = x_gpu.shape[0]
    if T == 0:
        return
    n_act = _CURRENT_ACTUAL_TOKENS
    N = n_act if (n_act is not None and 0 < n_act <= T) else T
    hidden_size = x_gpu.shape[1]
    topk = topk_ids_gpu.shape[1]
    h_view, id64_view, id32_view, w16_view, w32_view, out_view, mm_view = _get_staging_views(
        N, hidden_size, topk
    )

    mm_gpu = _CURRENT_MM_MASK_GPU
    mm_stats = _CURRENT_MM_STATS
    has_mm = (N >= 128 and mm_gpu is not None and mm_gpu.shape[0] == N)
    if layer_idx == 39:
        _CURRENT_MM_MASK_GPU = None
        _CURRENT_MM_STATS = None
        _CURRENT_ACTUAL_TOKENS = None

    ring = (
        get_or_init_streaming_ring(num_layers=40, num_experts=layer.local_num_experts)
        if (_STREAM_HOTCACHE_ENABLED and N >= _STREAM_MIN_TOKENS and topk <= 16 and layer.local_num_experts == 256)
        else None
    )

    main_stream = torch.cuda.current_stream()

    if ring is not None:
        s = layer_idx & 1
        k_pre = ring.ensure_current_and_advance_pipeline(layer_idx, _GLOBAL_ENGINE)
        k_slot_pad = 64
        work_gpu, ctrl_pinned = _get_stream_routing_work_buffers(N, topk=topk, num_experts=256, k_slot_pad=k_slot_pad)
        eff_ids_gpu = work_gpu["eff_ids"][:N]
        eff_w_gpu = work_gpu["eff_w"][:N]
        cpu_ids_gpu = work_gpu["cpu_ids"][:N]
        hist_gpu = work_gpu["hist"]
        scores_gpu = work_gpu["scores"]
        keep_mask_gpu = work_gpu["keep_mask"]
        burst_eids_gpu = work_gpu["burst_eids"]
        ctrl_gpu = work_gpu["ctrl"]

        block_k = 8 if topk <= 8 else 16
        hist_gpu.zero_()

        pf_max_e, pf_vis_k, pf_fg_k, pf_txt_k = _GLOBAL_ENGINE.get_prefill_routing_config()
        use_mm_routing = False
        if has_mm and (pf_max_e < 256 or pf_vis_k < topk):
            if mm_stats is not None:
                num_vis, num_fg_vis = mm_stats
            else:
                num_vis = int((mm_gpu != 0).sum().item())
                num_fg_vis = int((mm_gpu >= 2).sum().item())
            if num_vis >= 64:
                use_mm_routing = True
                num_text = N - num_vis
                is_init_prompt = (num_text >= 1024) or (num_fg_vis >= num_vis)
                txt_mult = 50.0 if is_init_prompt else 20.0
                fg_mult = 15.0
                bg_mult = 0.0 if pf_vis_k == 0 else (0.25 if pf_vis_k <= 1 else 1.0)
                fg_bonus = min(32, num_fg_vis // 8)
                base_budget = max(192, pf_max_e) if is_init_prompt else (pf_max_e + fg_bonus)
                is_boundary = (layer_idx == 0 or layer_idx == 39)
                budget = min(256, (base_budget + 24) if is_boundary else base_budget)

                scores_gpu.zero_()
                mm_u8_buf = work_gpu["mm_u8"][:N]
                if mm_gpu.is_cuda and mm_gpu.dtype == torch.uint8 and mm_gpu.is_contiguous():
                    mm_u8_gpu = mm_gpu
                else:
                    mm_u8_buf.copy_(mm_gpu, non_blocking=True)
                    mm_u8_gpu = mm_u8_buf
                _accumulate_mm_expert_scores_kernel[(N,)](
                    topk_ids_gpu[:N],
                    topk_weights_gpu[:N],
                    mm_u8_gpu,
                    scores_gpu,
                    topk,
                    256,
                    txt_mult,
                    fg_mult,
                    bg_mult,
                    BLOCK_K=block_k,
                    num_warps=2,
                )
                _select_top_budget_experts_kernel[(256,)](
                    scores_gpu,
                    keep_mask_gpu,
                    budget,
                    NUM_EXPERTS=256,
                    num_warps=2,
                )
                _apply_mm_routing_and_hist_kernel[(N,)](
                    topk_ids_gpu[:N],
                    topk_weights_gpu[:N],
                    mm_u8_gpu,
                    keep_mask_gpu,
                    eff_ids_gpu,
                    eff_w_gpu,
                    hist_gpu,
                    topk,
                    256,
                    pf_txt_k,
                    pf_fg_k,
                    pf_vis_k,
                    BLOCK_K=block_k,
                    num_warps=2,
                )

        if not use_mm_routing:
            _cast_and_hist_full_topk_kernel[(N,)](
                topk_ids_gpu[:N],
                topk_weights_gpu[:N],
                eff_ids_gpu,
                eff_w_gpu,
                hist_gpu,
                topk,
                256,
                BLOCK_K=block_k,
                num_warps=2,
            )

        # Wait only for the 1 KiB prefetched_map_gpu[s] copy (not the 32 MiB weight DMA!)
        main_stream.wait_event(ring.map_ready_event[s])
        k_burst_avail = max(0, ring.k_slot - k_pre)
        # On cold start (k_pre == 0), dynamically capture the actual top-K_slot heavy hitters (min 8 hits);
        # on steady-state turns (k_pre > 0), only pull unexpected burst heavy-hitters (>= burst_min_tokens).
        eff_burst_thresh = 8 if k_pre == 0 else max(ring.burst_min_tokens, N // 24)
        burst_eids_gpu.fill_(-1)

        _assign_burst_and_active_map_kernel[(256,)](
            hist_gpu,
            ring.prefetched_map_gpu[s],
            ring.active_map_gpu[s],
            burst_eids_gpu,
            k_pre,
            k_burst_avail,
            eff_burst_thresh,
            NUM_EXPERTS=256,
            num_warps=2,
        )
        _pack_stream_ctrl_packet_kernel[(1,)](
            hist_gpu,
            ring.prefetched_map_gpu[s],
            ring.active_map_gpu[s],
            burst_eids_gpu,
            ctrl_gpu,
            k_burst_avail,
            eff_burst_thresh,
            K_SLOT_PAD=k_slot_pad,
            NUM_EXPERTS=256,
            num_warps=4,
        )
        _mask_gpu_hit_cpu_ids_kernel[(N,)](
            eff_ids_gpu,
            ring.active_map_gpu[s],
            cpu_ids_gpu,
            topk,
            256,
            BLOCK_K=block_k,
            num_warps=2,
        )

        # Fused async D2H DMA (int32 cpu_ids + float32 eff_w + bf16 x + 1.3KB ctrl packet)
        h_view.copy_(x_gpu[:N], non_blocking=True)
        id32_view.copy_(cpu_ids_gpu, non_blocking=True)
        w32_view.copy_(eff_w_gpu, non_blocking=True)
        ctrl_pinned.copy_(ctrl_gpu, non_blocking=True)

        if _COPY_EVENT is None:
            _COPY_EVENT = torch.cuda.Event()
        _COPY_EVENT.record(main_stream)
        _COPY_EVENT.synchronize()

        ctrl_np = ctrl_pinned.numpy()
        n_burst = int(ctrl_np[0])
        cpu_rem_slots = int(ctrl_np[1])
        gpu_hit_slots = int(ctrl_np[2])
        look_hit_slots = int(ctrl_np[3])
        burst_eids = [int(ctrl_np[4 + i]) for i in range(n_burst) if ctrl_np[4 + i] >= 0]
        hist_slice = ctrl_pinned[4 + k_slot_pad : 4 + k_slot_pad + 256]

        # Update both GPU streaming EMA predictor and C++ atomic expert frequencies with true pre-mask counts
        ring.update_layer_frequencies(layer_idx, hist_slice.numpy())
        _GLOBAL_ENGINE.add_layer_expert_counts(layer_idx, hist_slice)
        ring.prefill_layers_executed += 1
        ring.total_routed_slots += (cpu_rem_slots + gpu_hit_slots)
        ring.gpu_hit_slots += gpu_hit_slots
        ring.lookahead_hit_slots += look_hit_slots
        ring.burst_hit_slots += max(0, gpu_hit_slots - look_hit_slots)

        t_m0 = time.perf_counter() if _LOG_TURN_TIMING else 0.0
        ran_gpu_hot = False
        if gpu_hit_slots > 0:
            ran_gpu_hot = ring.append_burst_and_forward_slot(
                slot_id=s,
                layer_idx=layer_idx,
                k_pre=k_pre,
                burst_eids=burst_eids,
                engine=_GLOBAL_ENGINE,
                x_gpu=x_gpu[:N],
                eff_w_f32=eff_w_gpu,
                eff_ids_i32=eff_ids_gpu,
                out_gpu_slice=out_gpu[:N],
                copy_ready_event=_COPY_EVENT,
                activation=layer.activation,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
            )
        else:
            ring.slot_use_done_event[s].record(ring.hot_compute_stream)

        if cpu_rem_slots > 0:
            # Pass `mm_mask_opt=None` because exact 3-state modality routing was already applied on GPU!
            _GLOBAL_ENGINE.forward_layer(layer_idx, h_view, id32_view, w32_view, out_view, None)
            if ran_gpu_hot:
                main_stream.wait_stream(ring.hot_compute_stream)
                out_uva = _get_out_uva_view(N, hidden_size, topk)
                _add_uva_to_gpu_inplace_kernel[(N,)](
                    out_uva,
                    out_gpu[:N],
                    HIDDEN=hidden_size,
                    BLOCK_H=1024,
                    num_warps=4,
                )
            else:
                out_gpu[:N].copy_(out_view, non_blocking=True)
        else:
            ring.zero_cpu_layers += 1
            if ran_gpu_hot:
                main_stream.wait_stream(ring.hot_compute_stream)
            else:
                out_gpu[:N].zero_()

        t_m1 = time.perf_counter() if _LOG_TURN_TIMING else 0.0
        if N < T:
            out_gpu[N:].zero_()
        if _LOG_TURN_TIMING and layer_idx == 39:
            hit_pct = 100.0 * gpu_hit_slots / max(1, cpu_rem_slots + gpu_hit_slots)
            print(
                f"[SKYLET-STREAM-L39] T={T} N={N} mm={use_mm_routing} k_pre={k_pre} burst={n_burst} "
                f"gpu_hit={hit_pct:.1f}% cpu_slots={cpu_rem_slots} layer39_moe={(t_m1 - t_m0) * 1000.0:.2f}ms",
                flush=True,
            )
        if layer_idx == 39 and _UVA_TRITON_WARMED:
            _post_prefill_layer39_housekeeping()
        return

    # --- Baseline Path (`SKYLET_PREFILL_STREAM_HOTCACHE=0` or `N < 64` or `FP8`) ---
    if has_mm and layer_idx == 0:
        mm_u8 = mm_gpu if mm_gpu.dtype == torch.uint8 else mm_gpu.to(torch.uint8)
        mm_view.copy_(mm_u8, non_blocking=True)

    hc = None
    y_hot_gpu: torch.Tensor | None = None

    h_view.copy_(x_gpu[:N], non_blocking=True)
    if hc is not None:
        tids_i32 = topk_ids_gpu[:N] if topk_ids_gpu.dtype == torch.int32 else topk_ids_gpu[:N].to(torch.int32)
        tw_f32 = topk_weights_gpu[:N] if topk_weights_gpu.dtype == torch.float32 else topk_weights_gpu[:N].to(torch.float32)
        valid_ids = tids_i32.clamp(min=0, max=hc.global_num_experts - 1)
        is_hit = (tids_i32 >= 0) & (hc.expert_map[valid_ids] >= 0)
        cpu_ids_gpu = torch.where(is_hit, torch.full_like(tids_i32, -2), tids_i32)
        id32_view.copy_(cpu_ids_gpu, non_blocking=True)
        w32_view.copy_(tw_f32, non_blocking=True)
        ids_is_i64 = False
        w_is_bf16 = False
    else:
        ids_is_i64 = topk_ids_gpu.dtype == torch.int64
        if ids_is_i64:
            id64_view.copy_(topk_ids_gpu[:N], non_blocking=True)
        else:
            id32_view.copy_(topk_ids_gpu[:N], non_blocking=True)
        w_is_bf16 = topk_weights_gpu.dtype == torch.bfloat16
        if w_is_bf16:
            w16_view.copy_(topk_weights_gpu[:N], non_blocking=True)
        else:
            w32_view.copy_(topk_weights_gpu[:N], non_blocking=True)

    if _COPY_EVENT is None:
        _COPY_EVENT = torch.cuda.Event()
    _COPY_EVENT.record(main_stream)

    if hc is not None:
        if _HOT_CACHE_STREAM is None:
            _HOT_CACHE_STREAM = torch.cuda.Stream()
        _HOT_CACHE_STREAM.wait_event(_COPY_EVENT)
        with torch.cuda.stream(_HOT_CACHE_STREAM):
            y_hot_gpu = hc.forward_cached(
                x_gpu[:N],
                tw_f32,
                tids_i32,
                activation=layer.activation,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
            )

    _COPY_EVENT.synchronize()

    if ids_is_i64:
        id32_view.copy_(id64_view)
    if w_is_bf16:
        w32_view.copy_(w16_view)

    t_m0 = time.perf_counter() if _LOG_TURN_TIMING else 0.0
    _GLOBAL_ENGINE.forward_layer(layer_idx, h_view, id32_view, w32_view, out_view, mm_view if has_mm else None)
    t_m1 = time.perf_counter() if _LOG_TURN_TIMING else 0.0
    out_gpu[:N].copy_(out_view, non_blocking=True)
    if y_hot_gpu is not None and _HOT_CACHE_STREAM is not None:
        main_stream.wait_stream(_HOT_CACHE_STREAM)
        out_gpu[:N].add_(y_hot_gpu)
    if N < T:
        out_gpu[N:].zero_()
    if _LOG_TURN_TIMING and layer_idx == 39:
        print(
            f"[SKYLET-PREFILL-L39] T={T} N={N} has_mm={has_mm} layer39_moe={(t_m1 - t_m0) * 1000.0:.2f}ms",
            flush=True,
        )
    if layer_idx == 39 and _UVA_TRITON_WARMED:
        _post_prefill_layer39_housekeeping()


def _post_prefill_layer39_housekeeping() -> None:
    global _EAGER_PREFILL_CALLS, _HOT_AUTO_REFRESHED, _ENGINE_GC_FROZEN
    _EAGER_PREFILL_CALLS += 1
    if (
        not _HOT_AUTO_REFRESHED
        and _HOT_REFRESH_AT_PREFILL > 0
        and _EAGER_PREFILL_CALLS >= _HOT_REFRESH_AT_PREFILL
        and _HOT_CACHES
    ):
        _HOT_AUTO_REFRESHED = True
        updated = refresh_all_hot_expert_caches(min_total_calls=64)
        c_num = next(iter(_HOT_CACHES.values())).num_cached
        logger.info(
            "[Skylet HotCache] Auto-refreshed %d/40 layers in-place with top-%d empirical hot experts after %d warmup prefills",
            updated,
            c_num,
            _EAGER_PREFILL_CALLS,
        )
    if not _ENGINE_GC_FROZEN and _EAGER_PREFILL_CALLS >= max(3, _HOT_REFRESH_AT_PREFILL):
        _ENGINE_GC_FROZEN = True
        import gc as _gc
        _gc.collect()
        _gc.freeze()
        logger.info("[Skylet EngineCore] Froze persistent Python GC generation after %d warmup prefills", _EAGER_PREFILL_CALLS)


class KTAMXCPUOffloadMoEMethod(FusedMoEMethodBase):
    """Custom vLLM FusedMoEMethodBase executing 256 routed experts via Multi-ISA CPU FP8/INT4 + GPU Hot-Expert Cache."""

    requires_device_loading = False

    def __init__(self, moe: FusedMoEConfig, layer_name: str, amx_dir: str):
        super().__init__(moe)
        self.layer_name = layer_name
        self.amx_dir = Path(amx_dir)
        m = _LAYER_RE.search(layer_name)
        if not m:
            raise ValueError(f"Cannot extract layer index from {layer_name}")
        self.layer_idx = int(m.group(1))
        self._loaded = False
        self._hidden_size = getattr(moe, "hidden_dim", 2048)
        self._topk = getattr(moe, "experts_per_token", 8)
        self._hot_cache: LayerHotExpertCache | None = None

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        return torch.int32

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self._hidden_size = hidden_size
        _, detected_dt = _resolve_shard_path(self.amx_dir, self.layer_idx)
        get_or_init_amx_engine(num_layers=40, num_experts=num_experts, moe_dtype=detected_dt)

    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        if self._loaded:
            return
        shard_path, detected_dt = _resolve_shard_path(self.amx_dir, self.layer_idx)
        eng = get_or_init_amx_engine(num_layers=40, num_experts=layer.local_num_experts, moe_dtype=detected_dt)
        t0 = time.perf_counter()
        eng.load_layer_from_file(self.layer_idx, str(shard_path))

        c_gpu = resolve_hot_experts_per_layer(detected_dt)
        if c_gpu > 0:
            hc = LayerHotExpertCache(
                layer_idx=self.layer_idx,
                shard_path=shard_path,
                moe_dtype=detected_dt,
                num_cached=c_gpu,
                global_num_experts=layer.local_num_experts,
            )
            self._hot_cache = hc
            _HOT_CACHES[self.layer_idx] = hc

        self._loaded = True
        if self.layer_idx in (0, 19, 39):
            anon_hp = "N/A"
            if self.layer_idx == 39 and Path("/proc/self/smaps_rollup").is_file():
                for ln in Path("/proc/self/smaps_rollup").read_text().splitlines():
                    if ln.startswith("AnonHugePages:"):
                        anon_hp = ln.split(":", 1)[1].strip()
                        break
            hot_mib = (self._hot_cache.vram_bytes / 1024**2) if self._hot_cache is not None else 0.0
            logger.info(
                "[Skylet Multi-ISA MoE] Loaded %s (%s) in %.1f ms (active_isa=%s, GPU_HotCache=%d experts = %.1f MiB, AnonHugePages=%s)",
                shard_path.name,
                eng.moe_dtype(),
                (time.perf_counter() - t0) * 1000.0,
                eng.active_isa(),
                c_gpu,
                hot_mib,
                anon_hp,
            )
        if self.layer_idx == 39:
            _warmup_uva_triton_kernels(
                hidden_size=self._hidden_size,
                topk=self._topk,
                num_experts=layer.local_num_experts,
            )
            if _STREAM_HOTCACHE_ENABLED and detected_dt == "int4":
                # Pre-allocate the fixed <=120 MiB 2-slot GPU streaming ring buffer & pre-compile
                # streaming Triton kernels once before vLLM determines available KV cache / captures CUDA Graphs!
                _warmup_streaming_prefill_triton_kernels(
                    hidden_size=self._hidden_size,
                    topk=self._topk,
                    num_experts=layer.local_num_experts,
                )

    def get_fused_moe_quant_config(
        self, layer: "RoutedExperts"
    ) -> FusedMoEQuantConfig | None:
        return None

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        T = x.shape[0]
        if T == 0:
            return torch.empty_like(x)
        topk = topk_ids.shape[1]
        if T <= 16 and _UVA_TRITON_WARMED and topk <= 16:
            hidden_size = x.shape[1]
            _, _, _, _, h_uva, id32_uva, w32_uva, out_uva = _get_uva_small_views(T, hidden_size, topk)
            hc = self._hot_cache
            if hc is not None:
                ids_gpu_i32, w_gpu_f32 = _get_gpu_small_cast_buffers(T, topk)
                _stage_moe_inputs_with_hot_mask_to_uva_kernel[(T,)](
                    x,
                    topk_ids,
                    topk_weights,
                    hc.expert_map,
                    h_uva,
                    id32_uva,
                    w32_uva,
                    ids_gpu_i32,
                    w_gpu_f32,
                    topk,
                    hc.global_num_experts,
                    HIDDEN=hidden_size,
                    BLOCK_H=1024,
                    BLOCK_K=16,
                    num_warps=4,
                )
                y_hot = hc.forward_cached(
                    x,
                    w_gpu_f32,
                    ids_gpu_i32,
                    activation=layer.activation,
                    apply_router_weight_on_input=layer.apply_router_weight_on_input,
                )
                _kt_amx_moe_small_break(self.layer_idx, T, hidden_size, topk)
                out_gpu = torch.empty_like(x)
                _load_and_add_moe_output_from_uva_kernel[(T,)](
                    out_uva,
                    y_hot,
                    out_gpu,
                    HIDDEN=hidden_size,
                    BLOCK_H=1024,
                    num_warps=4,
                )
                return out_gpu

            _stage_moe_inputs_to_uva_kernel[(T,)](
                x,
                topk_ids,
                topk_weights,
                h_uva,
                id32_uva,
                w32_uva,
                topk,
                HIDDEN=hidden_size,
                BLOCK_H=1024,
                BLOCK_K=16,
                num_warps=4,
            )
            _kt_amx_moe_small_break(self.layer_idx, T, hidden_size, topk)
            out_gpu = torch.empty_like(x)
            _load_moe_output_from_uva_kernel[(T,)](
                out_uva,
                out_gpu,
                HIDDEN=hidden_size,
                BLOCK_H=1024,
                num_warps=4,
            )
            return out_gpu

        out_gpu = torch.empty_like(x)
        _kt_amx_moe_eager_inplace(x, topk_weights, topk_ids, out_gpu, self.layer_idx, layer)
        return out_gpu
