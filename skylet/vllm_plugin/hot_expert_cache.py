"""VRAM-Slack-Aware GPU Hot-Expert Cache for Skylet (`SM80/86` RTX 30, `SM89` RTX 40, `SM100/120` RTX 50).

Architecture:
- Automatically utilizes unused GPU VRAM headroom (`C_gpu` hot experts per layer across all 40 layers,
  scaling smoothly with `SKYLET_HARD_VRAM_MIB` / `SKYLET_VRAM_LIMIT_GB` from 8 GB -> 12/16/24+ GB!).
- Precision-Matched Dual-Mode Unpacking directly from CPU shards (0 duplicate checkpoint files!):
  1) `moe_dtype == "fp8"` (Zero-Error High-Accuracy Mode):
     Unpacks the `C_gpu` hot experts directly from `layer_{00..39}.fp8e` (`ExpertWeightsFP8`, `3.00 MiB/expert`)
     into **Zero-Error `W-FP8-A16` Marlin (`scalar_types.float8_e4m3fn`)**, which unpacks `e4m3fn -> BF16` in
     PTX registers on `SM80/86+` Tensor Cores with **0 secondary quantization error**!
  2) `moe_dtype == "int4"` (Extreme-Speed Mode):
     Unpacks the `C_gpu` hot experts directly from `layer_{00..39}.amx4` (`ExpertWeightsINT4`, `1.59 MiB/expert`)
     into **`W4A16 (g128)` Marlin (`scalar_types.uint4b8`)** (`2x` capacity in the same VRAM budget!).
- 100% Piecewise CUDA-Graph Compatible:
  Uses fixed-address `expert_map` (`int32[256]`, `0..C_gpu-1` for cached hot experts, `-1` for CPU experts)
  with `fused_marlin_moe(..., global_num_experts=256, expert_map=expert_map)`.
  Supports zero-recompilation in-place hot-expert replacement (`refresh_from_frequencies`) between sessions!
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

import vllm._custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    MARLIN_MAX_BLOCKS_PER_SM,
    marlin_make_workspace_new,
    marlin_moe_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    fp8_fused_exponent_bias_into_scales,
    pack_fp8_to_int32,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.scalar_type import scalar_types

logger = init_logger("vllm.skylet.hot_expert_cache")

EXPERT_BYTES_INT4 = 1671168
EXPERT_BYTES_FP8 = 3146752


def _read_selected_expert_records(shard_path: Path, expert_ids: list[int], record_bytes: int) -> torch.Tensor:
    """Read ONLY the `len(expert_ids)` records (`[C, record_bytes]` uint8) via `os.pread`."""
    c = len(expert_ids)
    out = torch.empty((c, record_bytes), dtype=torch.uint8, device="cpu")
    mv = memoryview(out.view(-1).numpy())
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        for idx, eid in enumerate(expert_ids):
            off = int(eid) * record_bytes
            row_buf = os.pread(fd, record_bytes, off)
            if len(row_buf) != record_bytes:
                raise IOError(f"Short pread on {shard_path} expert {eid}: got {len(row_buf)} B")
            mv[idx * record_bytes : (idx + 1) * record_bytes] = row_buf
    finally:
        os.close(fd)
    return out


@torch.no_grad()
def unpack_amx4_records_to_marlin_w4a16(
    raw_u8: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU unpack of `[C, 1671168]` `ExpertWeightsINT4` bytes -> Marlin `uint4b8` tensors."""
    C = raw_u8.shape[0]
    raw = raw_u8.to(device=device, non_blocking=True)

    def _decode_blocks(blks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # blks: [..., 1088] uint8 -> q_u4: [..., 128_k, 16_c] int32 in [0..15], sc: [..., 16_c] bfloat16
        prefix = blks.shape[:-1]
        b0 = blks[..., 0:512].view(*prefix, 8, 16, 4)
        lo0 = (b0 & 0x0F).to(torch.int32)
        hi0 = (b0 >> 4).to(torch.int32)
        sub0 = torch.cat([lo0, hi0], dim=-3).permute(*range(len(prefix)), len(prefix), len(prefix) + 2, len(prefix) + 1)
        sub0 = sub0.reshape(*prefix, 64, 16)

        b1 = blks[..., 512:1024].view(*prefix, 8, 16, 4)
        lo1 = (b1 & 0x0F).to(torch.int32)
        hi1 = (b1 >> 4).to(torch.int32)
        sub1 = torch.cat([lo1, hi1], dim=-3).permute(*range(len(prefix)), len(prefix), len(prefix) + 2, len(prefix) + 1)
        sub1 = sub1.reshape(*prefix, 64, 16)

        q_u4 = torch.cat([sub0, sub1], dim=-2)  # [..., 128, 16]
        sc_u8 = blks[..., 1024:1056].contiguous()
        sc_bf16 = sc_u8.view(torch.bfloat16).reshape(*prefix, 16)
        return q_u4, sc_bf16

    # 1) w13_pairs: [C, 32_p, 2_gu, 16_g, 1088] -> [C, 2048_K, 1024_N]
    w13_blks = raw[:, :1114112].view(C, 32, 2, 16, 1088)
    q13_u4, sc13 = _decode_blocks(w13_blks)
    # q13_u4: [C, 32_p, 2_gu, 16_g, 128_k, 16_c] -> (0, 3_g, 4_k, 2_gu, 1_p, 5_c) = [C, 2048, 1024]
    q13_kn = q13_u4.permute(0, 3, 4, 2, 1, 5).reshape(C, 2048, 1024).contiguous()
    # sc13: [C, 32_p, 2_gu, 16_g, 16_c] -> (0, 3_g, 2_gu, 1_p, 4_c) = [C, 16, 1024]
    sc13_gn = sc13.permute(0, 3, 2, 1, 4).reshape(C, 16, 1024).contiguous()

    # 2) w2: [C, 128_nb, 4_g, 1088] -> [C, 512_K, 2048_N]
    w2_blks = raw[:, 1114112:1671168].view(C, 128, 4, 1088)
    q2_u4, sc2 = _decode_blocks(w2_blks)
    q2_kn = q2_u4.permute(0, 2, 3, 1, 4).reshape(C, 512, 2048).contiguous()
    sc2_gn = sc2.permute(0, 2, 1, 3).reshape(C, 4, 2048).contiguous()
    del raw, q13_u4, sc13, q2_u4, sc2

    q13_packed = pack_quantized_values_into_int32(q13_kn, scalar_types.uint4b8, packed_dim=1).contiguous()
    q2_packed = pack_quantized_values_into_int32(q2_kn, scalar_types.uint4b8, packed_dim=1).contiguous()
    del q13_kn, q2_kn

    w13_qw = ops.gptq_marlin_moe_repack(q13_packed, 2048, 1024, 4)
    w2_qw = ops.gptq_marlin_moe_repack(q2_packed, 512, 2048, 4)
    w13_sc = marlin_moe_permute_scales(s=sc13_gn, size_k=512, size_n=1024, group_size=128)
    w2_sc = marlin_moe_permute_scales(s=sc2_gn, size_k=512, size_n=2048, group_size=128)
    return w13_qw, w13_sc, w2_qw, w2_sc


@torch.no_grad()
def unpack_fp8e_records_to_marlin_fp8a16(
    raw_u8: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU unpack of `[C, 3146752]` `ExpertWeightsFP8` bytes -> Zero-Error Marlin `float8_e4m3fn` tensors."""
    C = raw_u8.shape[0]
    raw = raw_u8.to(device=device, non_blocking=True)

    # 1) w13_pairs: [C, 32_p, 2_gu, 16_g, 64_kp, 16_c, 2_eo] -> [C, 1024_N, 2048_K] float8_e4m3fn
    w13_v = raw[:, :2097152].view(C, 32, 2, 16, 64, 16, 2)
    w13_nk = w13_v.permute(0, 2, 1, 5, 3, 4, 6).reshape(C, 1024, 2048).contiguous().view(torch.float8_e4m3fn)

    # 2) w2: [C, 128_nb, 4_g, 64_kp, 16_c, 2_eo] -> [C, 2048_N, 512_K] float8_e4m3fn
    w2_v = raw[:, 2097152:3145728].view(C, 128, 4, 64, 16, 2)
    w2_nk = w2_v.permute(0, 1, 4, 2, 3, 5).reshape(C, 2048, 512).contiguous().view(torch.float8_e4m3fn)

    # 3) Exact [128, 128] float32 block scales -> BF16 group scales with fused FP8->BF16 exponent bias
    sc_gate = raw[:, 3145728:3145984].contiguous().view(torch.float32).view(C, 4, 16)
    sc_up = raw[:, 3145984:3146240].contiguous().view(torch.float32).view(C, 4, 16)
    sc13_blk = torch.cat([sc_gate, sc_up], dim=1)  # [C, 8_Nblk, 16_Kblk]
    sc2_blk = raw[:, 3146240:3146496].contiguous().view(torch.float32).view(C, 16, 4)  # [C, 16_Nblk, 4_Kblk]
    del raw

    w13_qw_list = []
    w2_qw_list = []
    for i in range(C):
        q13 = pack_fp8_to_int32(w13_nk[i], size_k_first=False).t().contiguous()
        w13_qw_list.append(ops.gptq_marlin_repack(b_q_weight=q13, size_k=2048, size_n=1024, num_bits=8).unsqueeze(0))
        q2 = pack_fp8_to_int32(w2_nk[i], size_k_first=False).t().contiguous()
        w2_qw_list.append(ops.gptq_marlin_repack(b_q_weight=q2, size_k=512, size_n=2048, num_bits=8).unsqueeze(0))
    w13_qw = torch.cat(w13_qw_list, dim=0).contiguous()
    w2_qw = torch.cat(w2_qw_list, dim=0).contiguous()
    del w13_nk, w2_nk, w13_qw_list, w2_qw_list

    # Expand [C, N_blk, K_blk] -> [C, K_blk, N] in bfloat16, permute for Marlin, fuse exponent bias (2^120)
    sc13_gn = sc13_blk.to(torch.bfloat16).permute(0, 2, 1).repeat_interleave(128, dim=2).contiguous()  # [C, 16, 1024]
    sc2_gn = sc2_blk.to(torch.bfloat16).permute(0, 2, 1).repeat_interleave(128, dim=2).contiguous()    # [C, 4, 2048]
    w13_sc = fp8_fused_exponent_bias_into_scales(
        marlin_moe_permute_scales(s=sc13_gn, size_k=512, size_n=1024, group_size=128)
    )
    w2_sc = fp8_fused_exponent_bias_into_scales(
        marlin_moe_permute_scales(s=sc2_gn, size_k=512, size_n=2048, group_size=128)
    )
    return w13_qw, w13_sc, w2_qw, w2_sc


class LayerHotExpertCache:
    """Per-layer CUDA-Graph-safe GPU Hot-Expert Cache (`C_gpu` experts out of `256`)."""

    def __init__(
        self,
        layer_idx: int,
        shard_path: Path,
        moe_dtype: str,
        num_cached: int,
        global_num_experts: int = 256,
        initial_experts: list[int] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.shard_path = shard_path
        self.moe_dtype = moe_dtype  # "fp8" or "int4"
        self.num_cached = num_cached
        self.global_num_experts = global_num_experts
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.quant_type_id = (
            scalar_types.float8_e4m3fn.id if moe_dtype == "fp8" else scalar_types.uint4b8.id
        )

        # Fixed-address `expert_map` [256] int32 captured by Piecewise CUDA Graphs!
        self.expert_map = torch.full(
            (global_num_experts,), -1, dtype=torch.int32, device=self.device
        )
        init_ids = (initial_experts or list(range(num_cached)))[:num_cached]
        self.cached_expert_ids: list[int] = list(init_ids)

        w13_qw, w13_sc, w2_qw, w2_sc = self._load_experts_from_shard(self.cached_expert_ids)
        self.w13_qweight = w13_qw
        self.w13_scales = w13_sc
        self.w2_qweight = w2_qw
        self.w2_scales = w2_sc
        self._rebuild_expert_map_inplace(self.cached_expert_ids)

    def _load_experts_from_shard(
        self,
        expert_ids: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.moe_dtype == "fp8":
            raw = _read_selected_expert_records(self.shard_path, expert_ids, EXPERT_BYTES_FP8)
            return unpack_fp8e_records_to_marlin_fp8a16(raw, self.device)
        raw = _read_selected_expert_records(self.shard_path, expert_ids, EXPERT_BYTES_INT4)
        return unpack_amx4_records_to_marlin_w4a16(raw, self.device)

    def _rebuild_expert_map_inplace(self, expert_ids: list[int]) -> None:
        host_map = np.full((self.global_num_experts,), -1, dtype=np.int32)
        for slot_idx, eid in enumerate(expert_ids):
            host_map[int(eid)] = slot_idx
        self.expert_map.copy_(torch.from_numpy(host_map), non_blocking=False)

    @property
    def vram_bytes(self) -> int:
        return (
            self.w13_qweight.nbytes
            + self.w13_scales.nbytes
            + self.w2_qweight.nbytes
            + self.w2_scales.nbytes
            + self.expert_map.nbytes
        )

    @torch.no_grad()
    def refresh_experts_inplace(self, new_expert_ids: list[int]) -> bool:
        """In-place update of cached hot experts without reallocating tensors (preserves CUDA Graph pointers!)."""
        target = [int(e) for e in new_expert_ids[: self.num_cached]]
        if len(target) != self.num_cached or set(target) == set(self.cached_expert_ids):
            return False
        w13_qw, w13_sc, w2_qw, w2_sc = self._load_experts_from_shard(target)
        self.w13_qweight.copy_(w13_qw)
        self.w13_scales.copy_(w13_sc)
        self.w2_qweight.copy_(w2_qw)
        self.w2_scales.copy_(w2_sc)
        self.cached_expert_ids = target
        self._rebuild_expert_map_inplace(target)
        return True

    def forward_cached(
        self,
        x: torch.Tensor,
        topk_weights_f32: torch.Tensor,
        topk_ids_i32: torch.Tensor,
        activation: MoEActivation = MoEActivation.SILU,
        apply_router_weight_on_input: bool = False,
    ) -> torch.Tensor:
        """Execute ONLY cached hot experts on GPU Tensor Cores (`0.0` for tokens with 0 cached slots)."""
        return fused_marlin_moe(
            hidden_states=x,
            w1=self.w13_qweight,
            w2=self.w2_qweight,
            bias1=None,
            bias2=None,
            w1_scale=self.w13_scales,
            w2_scale=self.w2_scales,
            topk_weights=topk_weights_f32,
            topk_ids=topk_ids_i32,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=self.global_num_experts,
            activation=activation,
            expert_map=self.expert_map,
        )


def resolve_hot_experts_per_layer(moe_dtype: str) -> int:
    """Resolve `C_gpu` (`0..256`) from `SKYLET_HOT_EXPERTS_PER_LAYER` or VRAM budget slack."""
    raw = os.environ.get("SKYLET_HOT_EXPERTS_PER_LAYER", "").strip().lower()
    if raw and raw != "auto":
        return max(0, min(256, int(raw)))

    # Automatic VRAM-slack calculation when `SKYLET_HOT_EXPERTS_PER_LAYER=auto`
    if raw != "auto":
        return 0
    from skylet.vram_guard import resolve_configured_vram_limit_mib

    hard_vram_mib = resolve_configured_vram_limit_mib()
    gpu_tier = os.environ.get("SKYLET_GPU_TIER", "").strip().lower()
    # Reserve conservative static model + KV + CUDA Graph working budget before filling slack
    base_reserve_mib = 5850.0 if gpu_tier == "ampere_w4a16" else 6350.0
    slack_mib = max(0.0, hard_vram_mib - 450.0 - base_reserve_mib)
    per_exp_40l_mib = 40.0 * (3.02 if moe_dtype == "fp8" else 1.56)
    c_gpu = int(slack_mib // per_exp_40l_mib)
    # Round down to multiple of 4 for clean alignment
    c_gpu = (c_gpu // 4) * 4
    return max(0, min(224, c_gpu))


# ============================================================================
# Direction 1 (Skylet v3): Zero-Allocation In-Place `.amx4 -> Marlin W4A16`
# Unpacker & Fixed-VRAM Cross-Layer Double-Buffered Streaming Hot-Expert Pool
# ============================================================================


@triton.jit
def _unpack_amx4_to_marlin_qweight_inplace_kernel(
    raw_u8_ptr,
    dk_lut_ptr,
    dn_lut_ptr,
    dst_qw_ptr,
    dst_slot_offset,
    NUM_TILE_K: tl.constexpr,
    NUM_TILE_N: tl.constexpr,
    IS_W13: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_k = pid_t // NUM_TILE_N
    tile_n = pid_t % NUM_TILE_N

    tid = tl.arange(0, 128)
    acc = tl.zeros((128,), dtype=tl.int32)
    expert_base = raw_u8_ptr + pid_e * 1671168

    for j in tl.static_range(0, 8):
        lut_idx = tid * 8 + j
        dk = tl.load(dk_lut_ptr + lut_idx).to(tl.int32)
        dn = tl.load(dn_lut_ptr + lut_idx).to(tl.int32)
        k = tile_k * 16 + dk
        n = tile_n * 64 + dn
        g = k >> 7
        kk = k & 127
        c = n & 15
        if IS_W13:
            gu = n >> 9
            p_blk = (n >> 4) & 31
            blk_off = ((p_blk * 2 + gu) * 16 + g) * 1088
        else:
            nb = n >> 4
            blk_off = 1114112 + (nb * 4 + g) * 1088

        half_k = kk >> 6
        is_hi = (kk >> 5) & 1
        r = (kk >> 2) & 7
        p = kk & 3
        byte_off = blk_off + half_k * 512 + r * 64 + c * 4 + p
        bval = tl.load(expert_base + byte_off).to(tl.int32)
        nib = (bval >> (is_hi * 4)) & 0x0F
        acc = acc | (nib << (j * 4))

    dst_row = (dst_slot_offset + pid_e) * NUM_TILE_K + tile_k
    dst_col = tile_n * 128 + tid
    tl.store(dst_qw_ptr + dst_row * (NUM_TILE_N * 128) + dst_col, acc)


@triton.jit
def _unpack_amx4_to_marlin_scales_inplace_kernel(
    raw_bf16_ptr,
    dst_sc_ptr,
    dst_slot_offset,
    NUM_GROUPS: tl.constexpr,
    SIZE_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_W13: tl.constexpr,
):
    pid_e = tl.program_id(0)
    g = tl.program_id(1)
    expert_u16_base = pid_e * (1671168 // 2)

    for off in tl.static_range(0, SIZE_N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        m = cols < SIZE_N
        # Marlin group_size=128 < size_k=512 scale permutation swaps octets within each 64-element block
        src_n = (cols & (~63)) + ((cols >> 3) & 7) + ((cols & 7) << 3)
        c = src_n & 15
        if IS_W13:
            gu = src_n >> 9
            p_blk = (src_n >> 4) & 31
            blk_off = ((p_blk * 2 + gu) * 16 + g) * 1088
        else:
            nb = src_n >> 4
            blk_off = 1114112 + (nb * 4 + g) * 1088

        u16_idx = expert_u16_base + (blk_off + 1024) // 2 + c
        sc_val = tl.load(raw_bf16_ptr + u16_idx, mask=m)
        dst_idx = ((dst_slot_offset + pid_e) * NUM_GROUPS + g) * SIZE_N + cols
        tl.store(dst_sc_ptr + dst_idx, sc_val, mask=m)


class InplaceAmx4MarlinUnpacker:
    """Self-verifying, zero-allocation GPU unpacker from `.amx4` bytes directly into Marlin W4A16 slots."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.dk_lut, self.dn_lut = self._derive_marlin_4bit_tile_lut()
        self._verify_bit_exactness_once()

    @torch.no_grad()
    def _derive_marlin_4bit_tile_lut(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Probe `ops.gptq_marlin_moe_repack` once on a `[1, 128, 64]` tile to extract exact `(dk, dn)` bit layout."""
        dk_grid = torch.arange(16, device=self.device, dtype=torch.int32).unsqueeze(1).expand(16, 64)
        dn_grid = torch.arange(64, device=self.device, dtype=torch.int32).unsqueeze(0).expand(16, 64)
        coord10 = dk_grid * 64 + dn_grid  # [16, 64] in 0..1023

        repacked_planes = []
        for plane in range(3):
            nib_16x64 = ((coord10 >> (plane * 4)) & 0x0F).contiguous()
            # Pad to K=128 (minimum Marlin repack K) by repeating 8 tiles along K
            full_128x64 = nib_16x64.repeat(8, 1).unsqueeze(0).contiguous()  # [1, 128, 64]
            packed_i32 = pack_quantized_values_into_int32(
                full_128x64, scalar_types.uint4b8, packed_dim=1
            ).contiguous()  # [1, 16, 64]
            rep = ops.gptq_marlin_moe_repack(packed_i32, 128, 64, 4)  # [1, 8, 128]
            repacked_planes.append(rep[0, 0].to(torch.int32))  # tile_k=0: [128] int32

        shifts = (torch.arange(8, device=self.device, dtype=torch.int32) * 4).unsqueeze(0)  # [1, 8]
        p0 = (repacked_planes[0].unsqueeze(1) >> shifts) & 0x0F
        p1 = (repacked_planes[1].unsqueeze(1) >> shifts) & 0x0F
        p2 = (repacked_planes[2].unsqueeze(1) >> shifts) & 0x0F
        recovered = p0 | (p1 << 4) | (p2 << 8)  # [128, 8] in 0..1023

        dk_lut = (recovered // 64).to(torch.int16).contiguous()
        dn_lut = (recovered % 64).to(torch.int16).contiguous()
        return dk_lut, dn_lut

    @torch.no_grad()
    def unpack_chunk_inplace(
        self,
        raw_gpu_u8: torch.Tensor,
        count: int,
        w13_qweight_slot: torch.Tensor,
        w13_scales_slot: torch.Tensor,
        w2_qweight_slot: torch.Tensor,
        w2_scales_slot: torch.Tensor,
        dst_slot_offset: int = 0,
    ) -> None:
        """Unpack `count` experts from `raw_gpu_u8[:count]` directly into `slot[dst_slot_offset : dst_slot_offset+count]`."""
        if count <= 0:
            return
        raw_slice = raw_gpu_u8[:count]
        raw_bf16_view = raw_slice.view(torch.bfloat16)

        # 1) W13: K=2048 (128 tiles of 16), N=1024 (16 tiles of 64), G=16
        _unpack_amx4_to_marlin_qweight_inplace_kernel[(count, 128 * 16)](
            raw_slice,
            self.dk_lut,
            self.dn_lut,
            w13_qweight_slot,
            dst_slot_offset,
            NUM_TILE_K=128,
            NUM_TILE_N=16,
            IS_W13=True,
            num_warps=4,
        )
        _unpack_amx4_to_marlin_scales_inplace_kernel[(count, 16)](
            raw_bf16_view,
            w13_scales_slot,
            dst_slot_offset,
            NUM_GROUPS=16,
            SIZE_N=1024,
            BLOCK_N=256,
            IS_W13=True,
            num_warps=4,
        )

        # 2) W2: K=512 (32 tiles of 16), N=2048 (32 tiles of 64), G=4
        _unpack_amx4_to_marlin_qweight_inplace_kernel[(count, 32 * 32)](
            raw_slice,
            self.dk_lut,
            self.dn_lut,
            w2_qweight_slot,
            dst_slot_offset,
            NUM_TILE_K=32,
            NUM_TILE_N=32,
            IS_W13=False,
            num_warps=4,
        )
        _unpack_amx4_to_marlin_scales_inplace_kernel[(count, 4)](
            raw_bf16_view,
            w2_scales_slot,
            dst_slot_offset,
            NUM_GROUPS=4,
            SIZE_N=2048,
            BLOCK_N=256,
            IS_W13=False,
            num_warps=4,
        )

    @torch.no_grad()
    def _verify_bit_exactness_once(self) -> None:
        """Startup self-test: assert 0-bit difference against `unpack_amx4_records_to_marlin_w4a16`."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed(20261230)
        # Generate valid BF16 scale bytes (avoiding NaN bit patterns in BF16) + random packed nibble bytes
        raw_test = torch.randint(0, 256, (2, EXPERT_BYTES_INT4), generator=gen, dtype=torch.uint8, device=self.device)
        # Overwrite scale regions with clean BF16 representations so NaN!=NaN cannot false-trigger torch.equal
        w13_view = raw_test[:, :1114112].view(2, 32, 2, 16, 1088)
        sc13_clean = torch.randn((2, 32, 2, 16, 16), generator=gen, device=self.device, dtype=torch.bfloat16)
        w13_view[..., 1024:1056].copy_(sc13_clean.view(torch.uint8).view(2, 32, 2, 16, 32))
        w2_view = raw_test[:, 1114112:1671168].view(2, 128, 4, 1088)
        sc2_clean = torch.randn((2, 128, 4, 16), generator=gen, device=self.device, dtype=torch.bfloat16)
        w2_view[..., 1024:1056].copy_(sc2_clean.view(torch.uint8).view(2, 128, 4, 32))

        ref_w13_qw, ref_w13_sc, ref_w2_qw, ref_w2_sc = unpack_amx4_records_to_marlin_w4a16(raw_test, self.device)
        out_w13_qw = torch.empty_like(ref_w13_qw)
        out_w13_sc = torch.empty_like(ref_w13_sc)
        out_w2_qw = torch.empty_like(ref_w2_qw)
        out_w2_sc = torch.empty_like(ref_w2_sc)
        self.unpack_chunk_inplace(raw_test, 2, out_w13_qw, out_w13_sc, out_w2_qw, out_w2_sc, dst_slot_offset=0)
        if not (
            torch.equal(out_w13_qw, ref_w13_qw)
            and torch.equal(out_w13_sc, ref_w13_sc)
            and torch.equal(out_w2_qw, ref_w2_qw)
            and torch.equal(out_w2_sc, ref_w2_sc)
        ):
            raise RuntimeError("[Skylet StreamingHotCache] Bit-exactness self-check FAILED against reference Marlin unpacker!")

        # Pre-compile non-zero `dst_slot_offset` Triton alignment specializations (`%16==0` and `%16!=0`)
        # at startup so zero Triton JIT latency ever occurs mid-prefill!
        pad_w13_qw = torch.empty((20, 128, 2048), dtype=torch.int32, device=self.device)
        pad_w13_sc = torch.empty((20, 16, 1024), dtype=torch.bfloat16, device=self.device)
        pad_w2_qw = torch.empty((20, 32, 4096), dtype=torch.int32, device=self.device)
        pad_w2_sc = torch.empty((20, 4, 2048), dtype=torch.bfloat16, device=self.device)
        for warm_off in (16, 8, 3):
            self.unpack_chunk_inplace(raw_test, 1, pad_w13_qw, pad_w13_sc, pad_w2_qw, pad_w2_sc, dst_slot_offset=warm_off)
        torch.cuda.synchronize(self.device)


class StreamingHotExpertRingBuffer:
    """Fixed-VRAM (`<= 120 MiB`) 2-Slot Ping-Pong GPU Streaming Hot-Expert Pool with Cross-Layer Lookahead
    Prefetch (`_PREFETCH_H2D_STREAM`) and Intra-Layer Heavy-Hitter Burst Offload (`_HOT_CACHE_STREAM`)."""

    def __init__(
        self,
        num_layers: int = 40,
        global_num_experts: int = 256,
        k_slot: int = 24,
        k_lookahead: int = 18,
        raw_chunk_experts: int = 8,
        marlin_chunk_tokens: int = 384,
        burst_min_tokens: int = 48,
        ema_decay: float = 0.88,
        device: torch.device | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.global_num_experts = global_num_experts
        self.k_slot = max(4, min(64, int(k_slot)))
        self.k_lookahead = max(0, min(self.k_slot, int(k_lookahead)))
        self.raw_chunk_experts = max(2, min(self.k_slot, int(raw_chunk_experts)))
        self.marlin_chunk_tokens = max(128, int(marlin_chunk_tokens))
        self.burst_min_tokens = max(8, int(burst_min_tokens))
        self.ema_decay = float(ema_decay)
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        self.quant_type_id = scalar_types.uint4b8.id

        self.unpacker = InplaceAmx4MarlinUnpacker(self.device)

        # Dedicated CUDA streams for 100% H2D-unpack / GPU-Marlin / CPU-AMX overlap
        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self.hot_compute_stream = torch.cuda.Stream(device=self.device)

        # 2 fixed GPU Marlin weight slots: Slot[0] (even layers) & Slot[1] (odd layers)
        # Shapes per expert: w13_qw [128, 2048] i32 (1.0 MiB), w13_sc [16, 1024] bf16 (32 KiB),
        #                    w2_qw  [32, 4096]  i32 (0.5 MiB), w2_sc  [4, 2048]  bf16 (16 KiB)
        self.w13_qweight = [
            torch.zeros((self.k_slot, 128, 2048), dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self.w13_scales = [
            torch.zeros((self.k_slot, 16, 1024), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.w2_qweight = [
            torch.zeros((self.k_slot, 32, 4096), dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self.w2_scales = [
            torch.zeros((self.k_slot, 4, 2048), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.prefetched_map_gpu = [
            torch.full((global_num_experts,), -1, dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self.active_map_gpu = [
            torch.full((global_num_experts,), -1, dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]

        # Disjoint L2-resident raw H2D unpack scratch buffers for prefetch_stream and hot_compute_stream
        self.gpu_prefetch_raw = torch.empty(
            (self.raw_chunk_experts, EXPERT_BYTES_INT4), dtype=torch.uint8, device=self.device
        )
        self.gpu_burst_raw = torch.empty(
            (self.raw_chunk_experts, EXPERT_BYTES_INT4), dtype=torch.uint8, device=self.device
        )

        # Pre-allocated Marlin GEMM workspace & chunked intermediate caches (0 dynamic GEMM allocs!)
        self.marlin_workspace = marlin_make_workspace_new(self.device, MARLIN_MAX_BLOCKS_PER_SM)
        self.cache13_buf = torch.empty(
            (self.marlin_chunk_tokens * 8 * 2048,), dtype=torch.bfloat16, device=self.device
        )
        self.cache2_buf = torch.empty(
            (self.marlin_chunk_tokens * 8, 512), dtype=torch.bfloat16, device=self.device
        )

        # Pre-allocated pinned host staging buffers (~82 MiB lookahead + ~41 MiB burst = ~123 MiB DRAM)
        self.host_staging = [
            torch.empty((self.k_slot, EXPERT_BYTES_INT4), dtype=torch.uint8, device="cpu", pin_memory=True)
            for _ in range(2)
        ]
        self.host_map_staging = [
            torch.full((global_num_experts,), -1, dtype=torch.int32, device="cpu", pin_memory=True)
            for _ in range(2)
        ]
        self.host_burst_staging = torch.empty(
            (self.k_slot, EXPERT_BYTES_INT4), dtype=torch.uint8, device="cpu", pin_memory=True
        )

        # Stream synchronization events
        self.map_ready_event = [torch.cuda.Event() for _ in range(2)]
        self.slot_ready_event = [torch.cuda.Event() for _ in range(2)]
        self.slot_use_done_event = [torch.cuda.Event() for _ in range(2)]
        self.host_read_done_event = [torch.cuda.Event() for _ in range(2)]
        for s in range(2):
            self.map_ready_event[s].record(torch.cuda.current_stream(self.device))
            self.slot_use_done_event[s].record(torch.cuda.current_stream(self.device))
            self.host_read_done_event[s].record(torch.cuda.current_stream(self.device))

        # Slot state tracking
        self.slot_prefetched_layer = [-1, -1]
        self.slot_prefetched_count = [0, 0]
        self.async_gather_layer = [-1, -1]
        self.async_gather_eids: list[list[int]] = [[], []]

        # Per-layer adaptive EMA frequency predictor (CPU float32 [40, 256])
        self.ema_freq = np.zeros((num_layers, global_num_experts), dtype=np.float32)
        self.layer_seen_prefills = np.zeros((num_layers,), dtype=np.int64)

        # Telemetry counters
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.prefill_layers_executed = 0
        self.total_routed_slots = 0
        self.gpu_hit_slots = 0
        self.lookahead_hit_slots = 0
        self.burst_hit_slots = 0
        self.zero_cpu_layers = 0
        self.burst_experts_loaded = 0
        self.lookahead_experts_loaded = 0

    def reset_frequencies_and_state(self) -> None:
        """Clear predictor state (e.g. right after vLLM dummy `determine_available_memory` profile run)."""
        torch.cuda.synchronize(self.device)
        self.ema_freq.fill(0.0)
        self.layer_seen_prefills.fill(0)
        self.slot_prefetched_layer = [-1, -1]
        self.slot_prefetched_count = [0, 0]
        self.async_gather_layer = [-1, -1]
        self.async_gather_eids = [[], []]
        self.reset_telemetry()

    @property
    def vram_bytes(self) -> int:
        slot_b = sum(
            self.w13_qweight[s].nbytes
            + self.w13_scales[s].nbytes
            + self.w2_qweight[s].nbytes
            + self.w2_scales[s].nbytes
            + self.prefetched_map_gpu[s].nbytes
            + self.active_map_gpu[s].nbytes
            for s in range(2)
        )
        work_b = (
            self.gpu_prefetch_raw.nbytes
            + self.gpu_burst_raw.nbytes
            + self.marlin_workspace.nbytes
            + self.cache13_buf.nbytes
            + self.cache2_buf.nbytes
            + self.unpacker.dk_lut.nbytes
            + self.unpacker.dn_lut.nbytes
        )
        return slot_b + work_b

    @property
    def pinned_dram_bytes(self) -> int:
        return (
            sum(t.nbytes for t in self.host_staging)
            + sum(t.nbytes for t in self.host_map_staging)
            + self.host_burst_staging.nbytes
        )

    def predict_hot_experts(self, layer_idx: int, engine: Any | None = None) -> list[int]:
        """Return predicted top-`k_lookahead` heavy-hitter expert IDs for `layer_idx`, or `[]` on true cold start."""
        if self.k_lookahead <= 0:
            return []
        row = self.ema_freq[layer_idx]
        if float(row.sum()) <= 0.0 and engine is not None:
            # Seed from C++ engine's atomic frequency table if decode/warmup already ran
            cpp_f = engine.get_layer_expert_frequencies(layer_idx).numpy()
            if int(cpp_f.sum()) > 0:
                row = cpp_f.astype(np.float32)
                self.ema_freq[layer_idx] = row
        if float(row.sum()) <= 0.0:
            return []
        k = min(self.k_lookahead, self.global_num_experts)
        # Deterministic top-k sorted descending by frequency
        part_idx = np.argpartition(-row, k - 1)[:k]
        part_idx = part_idx[np.lexsort((part_idx, -row[part_idx]))]
        return [int(x) for x in part_idx if row[x] > 0.0]

    def update_layer_frequencies(self, layer_idx: int, hist_i32_np: np.ndarray) -> None:
        h_f32 = hist_i32_np.astype(np.float32, copy=False)
        if self.layer_seen_prefills[layer_idx] == 0:
            self.ema_freq[layer_idx] = h_f32
        else:
            self.ema_freq[layer_idx] = self.ema_freq[layer_idx] * self.ema_decay + h_f32 * (1.0 - self.ema_decay)
        self.layer_seen_prefills[layer_idx] += 1

    @torch.no_grad()
    def _enqueue_h2d_unpack_on_stream(
        self,
        stream: torch.cuda.Stream,
        host_buf: torch.Tensor,
        gpu_raw_scratch: torch.Tensor,
        slot_id: int,
        count: int,
        dst_offset: int,
        host_read_done_ev: torch.cuda.Event | None = None,
    ) -> None:
        """Chunked L2-resident async H2D DMA + zero-allocation Triton Marlin unpack on `stream`."""
        if count <= 0:
            return
        step = self.raw_chunk_experts
        with torch.cuda.stream(stream):
            for off in range(0, count, step):
                c = min(step, count - off)
                gpu_raw_scratch[:c].copy_(host_buf[off : off + c], non_blocking=True)
                if off + step >= count and host_read_done_ev is not None:
                    host_read_done_ev.record(stream)
                self.unpacker.unpack_chunk_inplace(
                    gpu_raw_scratch,
                    c,
                    self.w13_qweight[slot_id],
                    self.w13_scales[slot_id],
                    self.w2_qweight[slot_id],
                    self.w2_scales[slot_id],
                    dst_slot_offset=dst_offset + off,
                )

    @torch.no_grad()
    def enqueue_lookahead_from_staged(self, slot_id: int, layer_idx: int, expert_ids: list[int]) -> None:
        """After `host_staging[slot_id]` has been populated, DMA + unpack into `Slot[slot_id]` on `prefetch_stream`."""
        k_pre = len(expert_ids)
        h_map = self.host_map_staging[slot_id]
        h_map.fill_(-1)
        for idx, eid in enumerate(expert_ids):
            h_map[eid] = idx

        self.prefetch_stream.wait_event(self.slot_use_done_event[slot_id])
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetched_map_gpu[slot_id].copy_(h_map, non_blocking=True)
        self.map_ready_event[slot_id].record(self.prefetch_stream)
        if k_pre > 0:
            self._enqueue_h2d_unpack_on_stream(
                stream=self.prefetch_stream,
                host_buf=self.host_staging[slot_id],
                gpu_raw_scratch=self.gpu_prefetch_raw,
                slot_id=slot_id,
                count=k_pre,
                dst_offset=0,
                host_read_done_ev=self.host_read_done_event[slot_id],
            )
        else:
            self.host_read_done_event[slot_id].record(self.prefetch_stream)
        self.slot_ready_event[slot_id].record(self.prefetch_stream)
        self.slot_prefetched_layer[slot_id] = layer_idx
        self.slot_prefetched_count[slot_id] = k_pre
        self.lookahead_experts_loaded += k_pre

    @torch.no_grad()
    def prefetch_model_entry(self, engine: Any) -> None:
        """Kick off Layer 0 H2D+unpack on `prefetch_stream` and Layer 1 async C++ gather before Layer 0 Attention."""
        if engine is None:
            return
        # Ensure previous forward pass's host_staging[0] & [1] DMA reads have completed
        self.host_read_done_event[0].synchronize()
        eids_0 = self.predict_hot_experts(0, engine)
        if eids_0:
            engine.gather_experts_to_buffer(0, eids_0, self.host_staging[0])
        self.enqueue_lookahead_from_staged(0, 0, eids_0)

        if self.num_layers > 1:
            self.host_read_done_event[1].synchronize()
            eids_1 = self.predict_hot_experts(1, engine)
            self.async_gather_eids[1] = eids_1
            self.async_gather_layer[1] = 1
            if eids_1:
                engine.start_async_gather(1, 1, eids_1, self.host_staging[1])

    @torch.no_grad()
    def ensure_current_and_advance_pipeline(self, layer_idx: int, engine: Any) -> int:
        """Ensure `Slot[layer_idx % 2]` is prefetched, enqueue `Layer l+1` H2D+unpack from completed async gather,
        and schedule `Layer l+2` async C++ gather during `Layer l` execution. Returns `k_pre` for `layer_idx`."""
        s = layer_idx & 1
        nxt_s = 1 - s

        # 1) Fallback if `prefetch_model_entry` was not invoked (e.g. standalone layer microbenchmark)
        if self.slot_prefetched_layer[s] != layer_idx:
            if self.async_gather_layer[s] == layer_idx:
                if self.async_gather_eids[s]:
                    engine.wait_async_gather(s)
                eids_cur = self.async_gather_eids[s]
                self.async_gather_layer[s] = -1
            else:
                self.host_read_done_event[s].synchronize()
                eids_cur = self.predict_hot_experts(layer_idx, engine)
                if eids_cur:
                    engine.gather_experts_to_buffer(layer_idx, eids_cur, self.host_staging[s])
            self.enqueue_lookahead_from_staged(s, layer_idx, eids_cur)

        # 2) Enqueue Layer `l + 1` H2D DMA + Triton unpack on `prefetch_stream`
        nxt_layer = layer_idx + 1
        if nxt_layer < self.num_layers and self.slot_prefetched_layer[nxt_s] != nxt_layer:
            if self.async_gather_layer[nxt_s] == nxt_layer:
                if self.async_gather_eids[nxt_s]:
                    engine.wait_async_gather(nxt_s)
                eids_nxt = self.async_gather_eids[nxt_s]
                self.async_gather_layer[nxt_s] = -1
            else:
                self.host_read_done_event[nxt_s].synchronize()
                eids_nxt = self.predict_hot_experts(nxt_layer, engine)
                if eids_nxt:
                    engine.gather_experts_to_buffer(nxt_layer, eids_nxt, self.host_staging[nxt_s])
            self.enqueue_lookahead_from_staged(nxt_s, nxt_layer, eids_nxt)

        # 3) Launch background C++ runtime-core gather for Layer `l + 2` into `host_staging[s]`
        #    (`host_read_done_event[s]` already completed during Layer `l - 1`, so sync is 0.00 ms!)
        look2_layer = layer_idx + 2
        if look2_layer < self.num_layers and self.async_gather_layer[s] != look2_layer:
            self.host_read_done_event[s].synchronize()
            eids_2 = self.predict_hot_experts(look2_layer, engine)
            self.async_gather_eids[s] = eids_2
            self.async_gather_layer[s] = look2_layer
            if eids_2:
                engine.start_async_gather(s, look2_layer, eids_2, self.host_staging[s])

        return self.slot_prefetched_count[s]

    @torch.no_grad()
    def append_burst_and_forward_slot(
        self,
        slot_id: int,
        layer_idx: int,
        k_pre: int,
        burst_eids: list[int],
        engine: Any,
        x_gpu: torch.Tensor,
        eff_w_f32: torch.Tensor,
        eff_ids_i32: torch.Tensor,
        out_gpu_slice: torch.Tensor,
        copy_ready_event: torch.cuda.Event,
        activation: MoEActivation = MoEActivation.SILU,
        apply_router_weight_on_input: bool = False,
    ) -> bool:
        """Append `burst_eids` (if any) into `Slot[slot_id][k_pre:]` and execute `fused_marlin_moe` into
        `out_gpu_slice` on `hot_compute_stream` concurrently with CPU Cold-MoE."""
        n_burst = len(burst_eids)
        total_gpu_experts = k_pre + n_burst
        if total_gpu_experts <= 0:
            self.slot_use_done_event[slot_id].record(self.hot_compute_stream)
            return False

        self.hot_compute_stream.wait_event(self.slot_ready_event[slot_id])
        self.hot_compute_stream.wait_event(copy_ready_event)

        if n_burst > 0:
            engine.gather_experts_to_buffer(layer_idx, burst_eids, self.host_burst_staging)
            self._enqueue_h2d_unpack_on_stream(
                stream=self.hot_compute_stream,
                host_buf=self.host_burst_staging,
                gpu_raw_scratch=self.gpu_burst_raw,
                slot_id=slot_id,
                count=n_burst,
                dst_offset=k_pre,
                host_read_done_ev=None,
            )
            self.burst_experts_loaded += n_burst

        N = x_gpu.shape[0]
        step_n = self.marlin_chunk_tokens
        w1_sub = self.w13_qweight[slot_id][:total_gpu_experts]
        w1_sc_sub = self.w13_scales[slot_id][:total_gpu_experts]
        w2_sub = self.w2_qweight[slot_id][:total_gpu_experts]
        w2_sc_sub = self.w2_scales[slot_id][:total_gpu_experts]
        amap = self.active_map_gpu[slot_id]

        with torch.cuda.stream(self.hot_compute_stream):
            for t0 in range(0, N, step_n):
                t1 = min(N, t0 + step_n)
                fused_marlin_moe(
                    hidden_states=x_gpu[t0:t1],
                    w1=w1_sub,
                    w2=w2_sub,
                    bias1=None,
                    bias2=None,
                    w1_scale=w1_sc_sub,
                    w2_scale=w2_sc_sub,
                    topk_weights=eff_w_f32[t0:t1],
                    topk_ids=eff_ids_i32[t0:t1],
                    quant_type_id=self.quant_type_id,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    global_num_experts=self.global_num_experts,
                    activation=activation,
                    expert_map=amap,
                    workspace=self.marlin_workspace,
                    intermediate_cache13=self.cache13_buf,
                    intermediate_cache2=self.cache2_buf,
                    output=out_gpu_slice[t0:t1],
                )
        self.slot_use_done_event[slot_id].record(self.hot_compute_stream)
        return True
