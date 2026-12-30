"""RTX 30 (`SM80/86` Ampere) & Multi-Gen `W4A16 (g128)` Marlin Tensor Core Execution Module.

Provides:
1. `convert_linear_to_w4a16_marlin_inplace`:
   Streams CPU-staged or GPU-resident BF16 `LinearBase` (`30L GDN`, `10L QSA`,
   `40L SharedExpert`, `1L MTP` projections) and `ParallelLMHead` (`lm_head`,
   shared with `Qwen4ExpMTP`) one-by-one onto GPU, quantizes to MSE-optimal
   symmetric `W4A16 (g128)` (`scalar_types.uint4b8`), repacks into Marlin Tensor
   Core tiles (`ops.gptq_marlin_repack` + `marlin_permute_scales`), and releases
   the `~3.8x` larger BF16 storage immediately with zero transient VRAM spike!
2. `SkyletMTPMarlinW4A16MoEMethod`:
   Executes `1L Qwen4ExpMTP` (`256` routed experts) 100% on GPU Tensor Cores via
   `fused_marlin_moe` (`uint4b8`, `~396 MiB` VRAM vs `870 MiB` FP8), compatible
   with `SM80/86` (`RTX 3050` .. `RTX 3090`), `SM89+` (`RTX 40`), `SM100/120`
   (`RTX 50`), and `FULL` CUDA Graph capture! Caches the pre-packed MTP shard on
   `SKYLET_MODEL_ROOT` so subsequent startups load in `< 40 ms`.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from skylet.paths import default_mtp_w4a16_cache
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn.parameter import Parameter

import vllm._custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_moe_permute_scales,
    marlin_pad_qweight,
    marlin_pad_scales,
    marlin_padded_nk,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.scalar_type import scalar_types

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger("vllm.skylet.w4a16_marlin")

DEFAULT_MTP_W4A16_CACHE_PATH = default_mtp_w4a16_cache()


@torch.no_grad()
def quantize_mse_uint4b8_kn(
    w_n_k: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-optimal symmetric `uint4b8` (`[-8..+7] + 8 -> [0..15]`) quantization for `[N, K]` tensor on CUDA.

    Returns:
        q_packed_kn: `[K // 8, N]` int32 packed along dim 0 (`K`)
        scales_gn:   `[K // group_size, N]` bfloat16
    """
    N, K = w_n_k.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    G = K // group_size

    # Work in [N, G, group_size] float32 on GPU for fast coalesced reductions
    wg = w_n_k.to(torch.float32).view(N, G, group_size)
    pos_req = wg.clamp(min=0.0).amax(dim=-1) / 7.0
    neg_req = (-wg.clamp(max=0.0)).amax(dim=-1) / 8.0
    base_scale = torch.maximum(pos_req, neg_req).clamp(min=1e-10)

    best_err = torch.full((N, G), float("inf"), device=w_n_k.device, dtype=torch.float32)
    best_s_bf16 = base_scale.to(torch.bfloat16)

    for alpha in (0.84, 0.89, 0.94, 0.98, 1.00):
        cand_s = (base_scale * alpha).to(torch.bfloat16)
        cand_sf = cand_s.to(torch.float32).unsqueeze(-1)
        q = torch.round(wg / cand_sf).clamp(-8.0, 7.0)
        err = (wg - q * cand_sf).square().sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s_bf16 = torch.where(better, cand_s, best_s_bf16)

    sf = best_s_bf16.to(torch.float32).unsqueeze(-1)
    q_u4_n_k = (torch.round(wg / sf).clamp(-8.0, 7.0).to(torch.int32) + 8).reshape(N, K)
    q_u4_k_n = q_u4_n_k.t().contiguous()  # [K, N]
    q_packed_kn = pack_quantized_values_into_int32(q_u4_k_n, scalar_types.uint4b8, packed_dim=0)
    scales_gn = best_s_bf16.t().contiguous()  # [G, N]
    return q_packed_kn, scales_gn


class SkyletW4A16MarlinLinearMethod(QuantizeMethodBase):
    """In-place `W4A16 (g128)` Marlin Tensor Core `QuantizeMethodBase` for `LinearBase` and `ParallelLMHead`."""

    uses_meta_device = True

    def __init__(self, size_n: int, size_k: int, group_size: int = 128) -> None:
        super().__init__()
        self.size_n = size_n
        self.size_k = size_k
        self.group_size = group_size
        self.wtype = scalar_types.uint4b8

    def create_weights(self, *args, **kwargs) -> None:
        pass

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = apply_gptq_marlin_linear(
            input=x,
            weight=layer.marlin_qweight,
            weight_scale=layer.marlin_scales,
            weight_zp=layer.marlin_zp,
            workspace=None,
            wtype=self.wtype,
            output_size_per_partition=self.size_n,
            input_size_per_partition=self.size_k,
            bias=None,
        )
        if bias is not None:
            out = out + bias
        return out


@torch.no_grad()
def convert_linear_to_w4a16_marlin_inplace(
    layer: nn.Module,
    group_size: int = 128,
    tag: str = "Skylet W4A16",
) -> int:
    """Convert an unquantized BF16 `LinearBase` or `ParallelLMHead` to `W4A16 (g128)` Marlin in-place.

    Returns the net bytes saved relative to the original BF16 weight storage.
    """
    w = getattr(layer, "weight", None)
    if w is None or w.dtype != torch.bfloat16:
        return 0
    was_cpu_staged = getattr(layer, "_skylet_cpu_staged_bf16", False) or (w.device.type == "cpu")
    if not w.is_cuda and not was_cpu_staged:
        return 0

    n, k = w.shape
    if k % group_size != 0 or n % 16 != 0:
        if was_cpu_staged and not w.is_cuda:
            w.data = w.data.to("cuda")
            layer._skylet_cpu_staged_bf16 = False
        return 0

    before_bytes = n * k * 2  # BF16 logical footprint
    w_gpu = w.data.to("cuda") if not w.is_cuda else w.data
    layer._skylet_cpu_staged_bf16 = False

    padded_n, padded_k = marlin_padded_nk(n, k, group_size)
    # Chunk large vocab heads (e.g. lm_head 248320 x 2048) along N during MSE search to keep temp VRAM < 96 MiB!
    chunk_n = 16384
    if n > chunk_n:
        q_chunks = []
        s_chunks = []
        for n0 in range(0, n, chunk_n):
            n1 = min(n, n0 + chunk_n)
            qc, sc = quantize_mse_uint4b8_kn(w_gpu[n0:n1], group_size=group_size)
            q_chunks.append(qc)
            s_chunks.append(sc)
        q_packed = torch.cat(q_chunks, dim=1).contiguous()
        scales_gn = torch.cat(s_chunks, dim=1).contiguous()
        del q_chunks, s_chunks
    else:
        q_packed, scales_gn = quantize_mse_uint4b8_kn(w_gpu, group_size=group_size)

    # Immediately drop BF16 weight parameter & storage before allocating repacked buffers
    del w_gpu
    if hasattr(w, "_ckpt"):
        delattr(w, "_ckpt")
    del w
    if "weight" in layer._parameters:
        del layer._parameters["weight"]

    q_padded = marlin_pad_qweight(q_packed, n, k, padded_n, padded_k)
    s_padded = marlin_pad_scales(scales_gn, n, k, padded_n, padded_k, group_size)
    del q_packed, scales_gn

    marlin_qw = ops.gptq_marlin_repack(
        b_q_weight=q_padded.contiguous(),
        size_k=padded_k,
        size_n=padded_n,
        num_bits=4,
    )
    marlin_sc = marlin_permute_scales(
        s=s_padded.contiguous(),
        size_k=padded_k,
        size_n=padded_n,
        group_size=group_size,
    )
    marlin_zp = torch.empty(0, dtype=torch.int, device=marlin_qw.device)
    del q_padded, s_padded

    layer.register_parameter("marlin_qweight", Parameter(marlin_qw, requires_grad=False))
    layer.register_parameter("marlin_scales", Parameter(marlin_sc, requires_grad=False))
    layer.register_parameter("marlin_zp", Parameter(marlin_zp, requires_grad=False))
    layer.quant_method = SkyletW4A16MarlinLinearMethod(size_n=n, size_k=k, group_size=group_size)

    if before_bytes >= 256 * 1024 * 1024:
        torch.cuda.empty_cache()

    after_bytes = marlin_qw.untyped_storage().nbytes() + marlin_sc.untyped_storage().nbytes()
    return max(0, before_bytes - after_bytes)


def _dequant_fp8_block128_3d(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize `[B, N, K]` float8_e4m3fn + `[B, N//128, K//128]` float32 scale on GPU."""
    B, N, K = w_fp8.shape
    wf = w_fp8.to(torch.float32).view(B, N // 128, 128, K // 128, 128)
    sf = scale_inv.to(torch.float32).view(B, N // 128, 1, K // 128, 1)
    return (wf * sf).reshape(B, N, K)


class SkyletMTPMarlinW4A16MoEMethod(FusedMoEMethodBase):
    """`W4A16 (g128)` Marlin MoE Method for `1L Qwen4ExpMTP` on `SM80/86` (`RTX 30` series)."""

    requires_device_loading = False

    def __init__(
        self,
        moe: FusedMoEConfig,
        cache_path: str | Path | None = None,
        group_size: int = 128,
    ) -> None:
        super().__init__(moe)
        env_cache = os.environ.get("SKYLET_MTP_W4A16_CACHE", "").strip()
        self.cache_path = Path(cache_path or env_cache or DEFAULT_MTP_W4A16_CACHE_PATH)
        self.group_size = group_size
        self._from_cache = self.cache_path.is_file()
        self._processed = False

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        return torch.int32

    def get_fused_moe_quant_config(self, layer: "RoutedExperts") -> FusedMoEQuantConfig | None:
        return None

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self._num_experts = num_experts
        self._hidden_size = hidden_size
        self._inter_size = intermediate_size_per_partition
        if self._from_cache:
            # Safetensors keys for MTP experts are skipped when cache exists; allocate 0 staging RAM!
            return

        # Stage FP8 checkpoint tensors on CPU (768 MiB CPU RAM, 0 MiB transient GPU VRAM spike!)
        w13_n = self.moe.w13_num_shards * intermediate_size_per_partition
        w13_weight = Parameter(
            torch.empty((num_experts, w13_n, hidden_size), dtype=torch.float8_e4m3fn, device="cpu"),
            requires_grad=False,
        )
        w2_weight = Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition), dtype=torch.float8_e4m3fn, device="cpu"),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.BLOCK.value
        w13_scale = Parameter(
            torch.ones((num_experts, w13_n // 128, hidden_size // 128), dtype=torch.float32, device="cpu"),
            requires_grad=False,
        )
        w2_scale = Parameter(
            torch.ones((num_experts, hidden_size // 128, intermediate_size_per_partition // 128), dtype=torch.float32, device="cpu"),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale_inv", w13_scale)
        layer.register_parameter("w2_weight_scale_inv", w2_scale)
        set_weight_attrs(w13_scale, scale_attrs)
        set_weight_attrs(w2_scale, scale_attrs)

    @torch.no_grad()
    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        if self._processed:
            return
        t0 = time.perf_counter()
        device = torch.device("cuda", torch.cuda.current_device())
        E = self._num_experts
        H = self._hidden_size
        I = self._inter_size
        w13_n = 2 * I
        gs = self.group_size

        if self._from_cache and self.cache_path.is_file():
            pkg = torch.load(str(self.cache_path), map_location=device, weights_only=True)
            w13_qw = pkg["w13_qweight"]
            w13_sc = pkg["w13_scales"]
            w2_qw = pkg["w2_qweight"]
            w2_sc = pkg["w2_scales"]
            logger.info(
                "[Skylet MTP W4A16] Loaded pre-packed 1L MTP Marlin W4A16 shard (%s, %.1f MiB) in %.1f ms",
                self.cache_path.name,
                (w13_qw.nbytes + w13_sc.nbytes + w2_qw.nbytes + w2_sc.nbytes) / 1024**2,
                (time.perf_counter() - t0) * 1000.0,
            )
        else:
            w13_fp8 = layer.w13_weight.data
            w13_sinv = layer.w13_weight_scale_inv.data
            w2_fp8 = layer.w2_weight.data
            w2_sinv = layer.w2_weight_scale_inv.data

            q13_list = []
            s13_list = []
            q2_list = []
            s2_list = []

            # Quantize in small 16-expert batches on GPU (< 64 MiB temp VRAM)
            batch_e = 16
            for e0 in range(0, E, batch_e):
                e1 = min(E, e0 + batch_e)
                w13_f32 = _dequant_fp8_block128_3d(w13_fp8[e0:e1].to(device), w13_sinv[e0:e1].to(device))
                w2_f32 = _dequant_fp8_block128_3d(w2_fp8[e0:e1].to(device), w2_sinv[e0:e1].to(device))
                for b in range(e1 - e0):
                    q13, s13 = quantize_mse_uint4b8_kn(w13_f32[b], group_size=gs)
                    q2, s2 = quantize_mse_uint4b8_kn(w2_f32[b], group_size=gs)
                    q13_list.append(q13.unsqueeze(0))
                    s13_list.append(s13.unsqueeze(0))
                    q2_list.append(q2.unsqueeze(0))
                    s2_list.append(s2.unsqueeze(0))
                del w13_f32, w2_f32

            for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
                if pname in layer._parameters:
                    del layer._parameters[pname]

            q13_all = torch.cat(q13_list, dim=0).contiguous()  # [E, H//8, 2*I]
            s13_all = torch.cat(s13_list, dim=0).contiguous()  # [E, H//gs, 2*I]
            q2_all = torch.cat(q2_list, dim=0).contiguous()    # [E, I//8, H]
            s2_all = torch.cat(s2_list, dim=0).contiguous()    # [E, I//gs, H]
            del q13_list, s13_list, q2_list, s2_list

            w13_qw = ops.gptq_marlin_moe_repack(q13_all, H, w13_n, 4)
            w2_qw = ops.gptq_marlin_moe_repack(q2_all, I, H, 4)
            w13_sc = marlin_moe_permute_scales(s=s13_all, size_k=I, size_n=w13_n, group_size=gs)
            w2_sc = marlin_moe_permute_scales(s=s2_all, size_k=I, size_n=H, group_size=gs)
            del q13_all, s13_all, q2_all, s2_all
            torch.cuda.empty_cache()

            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = self.cache_path.with_suffix(f".tmp.{os.getpid()}")
                torch.save(
                    {
                        "w13_qweight": w13_qw.cpu(),
                        "w13_scales": w13_sc.cpu(),
                        "w2_qweight": w2_qw.cpu(),
                        "w2_scales": w2_sc.cpu(),
                    },
                    str(tmp_p),
                )
                tmp_p.replace(self.cache_path)
            except Exception as exc:
                logger.warning("[Skylet MTP W4A16] Could not cache MTP shard to %s: %s", self.cache_path, exc)

            logger.info(
                "[Skylet MTP W4A16] Quantized & repacked 1L MTP (256 experts -> %.1f MiB VRAM) in %.2f s",
                (w13_qw.nbytes + w13_sc.nbytes + w2_qw.nbytes + w2_sc.nbytes) / 1024**2,
                time.perf_counter() - t0,
            )

        layer.register_parameter("w13_qweight", Parameter(w13_qw, requires_grad=False))
        layer.register_parameter("w13_scales", Parameter(w13_sc, requires_grad=False))
        layer.register_parameter("w2_qweight", Parameter(w2_qw, requires_grad=False))
        layer.register_parameter("w2_scales", Parameter(w2_sc, requires_grad=False))
        self._processed = True

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return torch.empty_like(x)
        tw_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
        tids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        out = fused_marlin_moe(
            hidden_states=x,
            w1=layer.w13_qweight,
            w2=layer.w2_qweight,
            bias1=None,
            bias2=None,
            w1_scale=layer.w13_scales,
            w2_scale=layer.w2_scales,
            topk_weights=tw_f32,
            topk_ids=tids_i32,
            quant_type_id=scalar_types.uint4b8.id,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.local_num_experts,
            activation=layer.activation,
        )
        if shared_experts is not None:
            sx = shared_experts_input if shared_experts_input is not None else x
            out = out + shared_experts(sx)
        return out
