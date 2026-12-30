#!/usr/bin/env python3
"""Offline GPU-Accelerated MSE-Optimal AMX INT4 (g128) Converter for Qwen4-35B-A3B-FP8.

Converts the 40 target layers' `mlp.experts.{0..255}.{gate_proj,up_proj,down_proj}`
from `[128, 128]` block-FP8 (`30.01 GiB`) into pre-swizzled Intel AMX + AVX-512 VNNI
`BlockG128` binary shards (`15.94 GiB`, `408.00 MiB` per layer) under:
  `<SKYLET_MODEL_ROOT>/Qwen4-35B-A3B-Skylet-INT4/`

Uses vectorized GPU MSE clipping grid-search per `(expert, 128-K group, output row)`
to maximize quantization SNR (>23 dB) and verifies MoE layer output cosine similarity
against the original FP8 weights.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from skylet.paths import default_model_dir, default_moe_dir
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open


def dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize `[N, K]` float8_e4m3fn with `[N//128, K//128]` float32 scale_inv on GPU."""
    N, K = w_fp8.shape
    wf = w_fp8.to(torch.float32).view(N // 128, 128, K // 128, 128)
    sf = scale_inv.to(torch.float32).view(N // 128, 1, K // 128, 1)
    return (wf * sf).reshape(N, K)


def quantize_mse_int4_g128(w_e_n_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """MSE-optimal symmetric INT4 [-8..+7] quantization with group_size=128 along K.

    Args:
        w_e_n_k: `[E, N, K]` float32 on CUDA.
    Returns:
        q_i8: `[E, N, K]` int8 in `[-8, +7]` on CPU (contiguous)
        sw_bf16: `[E, K//128, N]` bfloat16 on CPU (contiguous)
        snr_db: mean signal-to-quantization-noise ratio in dB
    """
    E, N, K = w_e_n_k.shape
    G = K // 128
    wg = w_e_n_k.view(E, N, G, 128)  # [E, N, G, 128]

    # Asymmetric coverage of [-8..+7]: max positive is 7*s, max negative is -8*s
    pos_req = wg.clamp(min=0.0).amax(dim=-1) / 7.0
    neg_req = (-wg.clamp(max=0.0)).amax(dim=-1) / 8.0
    base_scale = torch.maximum(pos_req, neg_req).clamp(min=1e-10)  # [E, N, G]

    best_err = torch.full((E, N, G), float("inf"), device=w_e_n_k.device, dtype=torch.float32)
    best_scale = base_scale.clone()

    # Grid search clipping factor alpha in [0.80 .. 1.02] to minimize L2 reconstruction error
    for alpha in (0.80, 0.84, 0.88, 0.91, 0.94, 0.97, 1.00, 1.02):
        cand_s = (base_scale * alpha).to(torch.bfloat16)  # match exact runtime BF16 scale precision!
        cand_sf = cand_s.to(torch.float32).unsqueeze(-1)
        q = torch.round(wg / cand_sf).clamp(-8.0, 7.0)
        recon = q * cand_sf
        err = (wg - recon).square().sum(dim=-1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_scale = torch.where(mask, cand_s.to(torch.float32), best_scale)

    sw_bf16_gpu = best_scale.to(torch.bfloat16)  # [E, N, G]
    swf = sw_bf16_gpu.to(torch.float32).unsqueeze(-1)
    q_final = torch.round(wg / swf).clamp(-8.0, 7.0).to(torch.int8)  # [E, N, G, 128]

    sig_pow = wg.square().sum().item()
    err_pow = (wg - q_final.to(torch.float32) * swf).square().sum().item()
    snr_db = 10.0 * torch.log10(torch.tensor(max(sig_pow, 1e-12) / max(err_pow, 1e-12))).item()

    q_cpu = q_final.reshape(E, N, K).cpu().contiguous()
    sw_cpu = sw_bf16_gpu.permute(0, 2, 1).cpu().contiguous()  # [E, G, N]
    return q_cpu, sw_cpu, snr_db


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B-FP8 40L Routed Experts to AMX INT4 (g128)")
    ap.add_argument("--src-model", default=str(default_model_dir()))
    ap.add_argument("--out-dir", default=str(default_moe_dir('int4')))
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--num-experts", type=int, default=256)
    ap.add_argument("--verify-layers", default="0,19,39", help="Comma-separated layer indices to run MoE forward cosine check")
    args = ap.parse_args()

    from skylet import skylet_moe_ext as kt_amx_moe_ext
    from skylet.numa_guard import select_core_partition

    src_dir = Path(args.src_model).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    index_data = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    verify_set = {int(x) for x in args.verify_layers.split(",") if x.strip()}
    part = select_core_partition(max_cores=12)
    verify_eng = kt_amx_moe_ext.KTAMXMoEEngine(num_layers=1, num_experts=args.num_experts, core_ids=part.amx_cores)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    open_files: dict[str, Any] = {}

    def get_tensor(key: str) -> torch.Tensor:
        shard_name = weight_map[key]
        if shard_name not in open_files:
            # Keep at most 6 shards open at once
            if len(open_files) >= 6:
                open_files.pop(next(iter(open_files)))
            open_files[shard_name] = safe_open(str(src_dir / shard_name), framework="pt", device=str(device))
        return open_files[shard_name].get_tensor(key)

    manifest: dict[str, Any] = {
        "source_model": str(src_dir),
        "format": "skylet_int4_g128_v1",
        "num_layers": args.num_layers,
        "num_experts": args.num_experts,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "group_size": 128,
        "layers": [],
    }

    t_all = time.perf_counter()
    for l_idx in range(args.num_layers):
        out_file = out_dir / f"layer_{l_idx:02d}.amx4"
        t0 = time.perf_counter()

        E = args.num_experts
        gate_w = torch.empty((E, 512, 2048), dtype=torch.float32, device=device)
        up_w = torch.empty((E, 512, 2048), dtype=torch.float32, device=device)
        down_w = torch.empty((E, 2048, 512), dtype=torch.float32, device=device)

        base = f"model.language_model.layers.{l_idx}.mlp.experts"
        for e in range(E):
            eb = f"{base}.{e}"
            gate_w[e] = dequant_fp8_block128(get_tensor(f"{eb}.gate_proj.weight"), get_tensor(f"{eb}.gate_proj.weight_scale_inv"))
            up_w[e] = dequant_fp8_block128(get_tensor(f"{eb}.up_proj.weight"), get_tensor(f"{eb}.up_proj.weight_scale_inv"))
            down_w[e] = dequant_fp8_block128(get_tensor(f"{eb}.down_proj.weight"), get_tensor(f"{eb}.down_proj.weight_scale_inv"))

        gq, gsw, snr_g = quantize_mse_int4_g128(gate_w)
        uq, usw, snr_u = quantize_mse_int4_g128(up_w)
        dq, dsw, snr_d = quantize_mse_int4_g128(down_w)

        packed = kt_amx_moe_ext.pack_layer_int4_g128(gq, gsw, uq, usw, dq, dsw)
        tmp_file = out_file.with_suffix(".tmp")
        with open(tmp_file, "wb") as fh:
            fh.write(memoryview(packed.numpy()))
        tmp_file.replace(out_file)

        cos_sim = None
        if l_idx in verify_set:
            verify_eng.load_layer_from_file(0, str(out_file))
            torch.manual_seed(100 + l_idx)
            T = 16
            x_bf16 = (torch.randn((T, 2048), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            vals, ids = torch.topk(torch.randn((T, E), device=device), k=8, dim=-1)
            tw = torch.softmax(vals, dim=-1).to(torch.float32)

            # FP8 dequantized exact reference on GPU
            ref_out = torch.zeros((T, 2048), device=device, dtype=torch.float32)
            xf = x_bf16.float()
            for t in range(T):
                for k in range(8):
                    eid = int(ids[t, k].item())
                    w = float(tw[t, k].item())
                    act = F.silu(xf[t] @ gate_w[eid].t()) * (xf[t] @ up_w[eid].t())
                    ref_out[t] += w * (act @ down_w[eid].t())

            x_cpu = x_bf16.cpu().contiguous()
            ids_cpu = ids.to(torch.int32).cpu().contiguous()
            tw_cpu = tw.cpu().contiguous()
            amx_out = torch.empty_like(x_cpu)
            verify_eng.forward_layer(0, x_cpu, ids_cpu, tw_cpu, amx_out)
            cos_sim = round(F.cosine_similarity(amx_out.float().flatten(), ref_out.cpu().flatten(), dim=0).item(), 6)

        del gate_w, up_w, down_w
        dt = time.perf_counter() - t0
        rec = {
            "layer": l_idx,
            "file": out_file.name,
            "bytes": packed.numel(),
            "snr_gate_db": round(snr_g, 2),
            "snr_up_db": round(snr_u, 2),
            "snr_down_db": round(snr_d, 2),
            "cos_sim_vs_fp8": cos_sim,
            "convert_s": round(dt, 2),
        }
        manifest["layers"].append(rec)
        print(
            f"[Layer {l_idx:02d}/39] {packed.numel()/1024**2:.1f} MiB | "
            f"SNR(g/u/d)={snr_g:.2f}/{snr_u:.2f}/{snr_d:.2f} dB | "
            f"cos_sim={cos_sim} | {dt:.2f}s",
            flush=True,
        )

    manifest["total_convert_s"] = round(time.perf_counter() - t_all, 2)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== Completed 40-layer AMX INT4 conversion in {manifest['total_convert_s']}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
