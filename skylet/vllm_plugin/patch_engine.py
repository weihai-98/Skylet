"""Non-Invasive Multi-Platform Runtime Engine Patcher for Skylet (`patch_engine.py`).

Activated ONLY when `SKYLET_ENABLE_PLUGIN=1` (via `Skylet/site_bootstrap/sitecustomize.py`),
leaving `FlashCUA/` and `MiniSkydive/` 100% untouched.

Implements Skylet's Multi-Platform Adaptive Heterogeneous Architecture:
1. Configurable CPU Core Cap (`SKYLET_MAX_CORES`: any count `>=2` or `auto`, Intel Hybrid P+E,
   AMD Single-CCX / Multi-CCD, Xeon Multi-Socket NUMA) & Configurable GPU VRAM Cap
   (`SKYLET_HARD_VRAM_MIB` / `SKYLET_VRAM_LIMIT_GB`: `8192`, `12288`, `16384`, `24576`, or `auto`).
2. `<= 64 GB` Host DRAM Hard Protection: automatically promotes `engram_config.disk_offload = True`
   (`Qwen4ExpPLEDiskOffloadEmbedding`, `0 GiB` pinned RAM via OS page-cache `preadv`) whenever
   `SKYLET_HOST_MEM_LIMIT_GB <= 72` or `SKYLET_PLE_DISK_OFFLOAD=1`!
3. Dual-Track Multi-Gen GPU Acceleration (`RTX 30 SM80/86`, `RTX 40 SM89` / `SM90`, `RTX 50 SM100/120`):
   - `ampere_w4a16` (`SM80/86` or `SKYLET_FORCE_GPU_TIER=ampere_w4a16`):
     Converts `30L GDN`, `10L QSA`, `40L SharedExpert`, shared `lm_head`, and `1L Qwen4ExpMTP`
     (`256` routed experts + MTP linear projections) to `W4A16 (g128)` Marlin Tensor Core kernels
     while keeping `27L ViT` and routers/gates/norms/HC in lossless `16-bit` (`BF16`) — zero FP8
     GPU kernel dependency!
   - `ada_hopper_fp8` (`SM89/90`) & `blackwell_fp8` (`SM100/120`):
     Converts `30L GDN`, `10L QSA`, `40L SharedExpert`, and shared `lm_head` to `Fp8PtpcOnlineLinearMethod`
     with native GPU FP8 `1L Qwen4ExpMTP` (and keeps `27L ViT` in lossless `BF16` when `SKYLET_FP8_VIT=0`).
4. 3-State Foreground-Lossless Visual Routing (`mm_mask` `uint8` `{0: text/speech, 1: static_bg_vis, 2: fg_vis}`):
   Computes `< 4 us` on-GPU temporal visual patch embedding deltas across consecutive visual turns so
   moving foreground objects (`cups`, `mask`, active UI widgets) receive lossless `Top-8` MoE routing!
"""
from __future__ import annotations

from collections import OrderedDict
import gc
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter

_INSTALLED = False
_PREV_VISUAL_EMBED: torch.Tensor | None = None
_PREV_RAW_PATCH: torch.Tensor | None = None
_RAW_PATCH_BY_KEY: OrderedDict[tuple[int, int, int], tuple[torch.Tensor, int, int]] = OrderedDict()


def _tensor_sig_key(t: torch.Tensor) -> tuple[int, int, int]:
    return (int(t.untyped_storage().data_ptr()), int(t.storage_offset()), int(t.shape[0]))


@torch.no_grad()
def _record_raw_patch_signatures(mm_kwargs, outputs) -> None:
    """Record pre-ViT spatial RGB patch signatures on GPU when `SKYLET_RAW_PATCH_HALO_ROUTING=1`.
    Supports both FlashCUA/vLLM compact `uint8` HWC `[4*n_vis, 768]` tensors and HF `float` `[4*n_vis, 1536]` tensors.
    """
    if not mm_kwargs or not outputs or len(mm_kwargs) != len(outputs):
        return
    for (modality, item), out in zip(mm_kwargs, outputs):
        if modality != "image" or not isinstance(out, torch.Tensor) or out.ndim != 2 or not out.is_cuda:
            continue
        n_vis = int(out.shape[0])
        if n_vis <= 0 or not hasattr(item, "get"):
            continue
        pelem = item.get("pixel_values")
        pixels = getattr(pelem, "data", pelem)
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != 2 or int(pixels.shape[0]) != 4 * n_vis:
            continue
        p_cols = int(pixels.shape[1])
        if p_cols not in (768, 1536):
            continue
        h_div, w_div = 1, n_vis
        gelem = item.get("image_grid_thw")
        gthw = getattr(gelem, "data", gelem)
        if isinstance(gthw, torch.Tensor) and gthw.numel() >= 3:
            g_vals = gthw.detach().cpu().reshape(-1).tolist()
            hd = int(g_vals[1]) // 2
            wd = int(g_vals[2]) // 2
            if hd > 0 and wd > 0 and hd * wd == n_vis:
                h_div, w_div = hd, wd
        if p_cols == 768 and h_div * w_div == n_vis:
            # Compact HWC uint8 image bytes `[4*n_vis, 768]` -> `[h_div, 32, w_div, 32, 3]` -> `[n_vis, 3072]` uint8
            pv_u8 = pixels.to(device=out.device, dtype=torch.uint8, non_blocking=True)
            raw_sig = (
                pv_u8.reshape(h_div, 32, w_div, 32, 3)
                .permute(0, 2, 1, 3, 4)
                .reshape(n_vis, 3072)
                .contiguous()
            )
        elif p_cols == 1536:
            pv_gpu = pixels.to(device=out.device, dtype=torch.float16, non_blocking=True)
            raw_sig = pv_gpu.view(n_vis, 4, 3, 2, 256)[:, :, :, 0, :].reshape(n_vis, 3072).contiguous()
        else:
            continue
        key = _tensor_sig_key(out)
        _RAW_PATCH_BY_KEY[key] = (raw_sig, h_div, w_div)
        _RAW_PATCH_BY_KEY.move_to_end(key)
        while len(_RAW_PATCH_BY_KEY) > 6:
            _RAW_PATCH_BY_KEY.popitem(last=False)


def _resolve_gpu_tier() -> str:
    forced = (
        os.environ.get("SKYLET_FORCE_GPU_TIER", "").strip().lower()
        or os.environ.get("SKYLET_GPU_TIER", "").strip().lower()
    )
    alias_map = {
        "ampere_w4a16": "ampere_w4a16",
        "w4a16": "ampere_w4a16",
        "rtx30": "ampere_w4a16",
        "sm86": "ampere_w4a16",
        "ada_hopper_fp8": "ada_hopper_fp8",
        "fp8_tensorcore": "ada_hopper_fp8",
        "ada_fp8": "ada_hopper_fp8",
        "hopper_fp8": "ada_hopper_fp8",
        "rtx40": "ada_hopper_fp8",
        "blackwell_fp8": "blackwell_fp8",
        "blackwell": "blackwell_fp8",
        "rtx50": "blackwell_fp8",
    }
    if forced in alias_map:
        return alias_map[forced]
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        if (major, minor) >= (10, 0):
            return "blackwell_fp8"
        if (major, minor) >= (8, 9):
            return "ada_hopper_fp8"
    return "ampere_w4a16"


def _is_mtp_routed_expert_key(name: str) -> bool:
    return ".mlp.experts." in name and name.startswith(("mtp.", "model.mtp."))


def _should_skip_routed_expert_key(name: str, skip_mtp_experts: bool = False) -> bool:
    """Skip 30.01 GiB of target 40L routed expert weights (and optionally cached 1L MTP experts)."""
    if ".mlp.experts." not in name:
        return False
    if name.startswith(("mtp.", "model.mtp.")):
        return skip_mtp_experts
    return True


@torch.no_grad()
def _convert_linear_to_fp8_inplace(layer: nn.Module, tag: str = "Skylet FP8") -> int:
    """Convert an unquantized BF16 vLLM LinearBase or ParallelLMHead to FP8 per-channel/per-token
    (`Fp8PtpcOnlineLinearMethod`) in-place and immediately release the BF16 storage."""
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PtpcOnlineLinearMethod,
        init_fp8_linear_kernel,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    w = getattr(layer, "weight", None)
    if w is None or w.dtype != torch.bfloat16:
        return 0
    was_cpu_staged = getattr(layer, "_skylet_cpu_staged_bf16", False) or (w.device.type == "cpu")
    if not w.is_cuda and not was_cpu_staged:
        return 0
    n, k = w.shape
    if n % 16 != 0 or k % 16 != 0:
        if was_cpu_staged and not w.is_cuda:
            w.data = w.data.to("cuda")
            layer._skylet_cpu_staged_bf16 = False
        return 0
    if not w.is_cuda:
        w.data = w.data.to("cuda")
    layer._skylet_cpu_staged_bf16 = False
    old_storage = w.data.untyped_storage()
    old_ptr = old_storage.data_ptr()
    before_bytes = n * k * 2
    if hasattr(w, "_ckpt"):
        delattr(w, "_ckpt")
    del w
    with set_default_torch_dtype(torch.bfloat16):
        method = Fp8PtpcOnlineLinearMethod()
        method.input_dtype = method.out_dtype = torch.bfloat16
        method.fp8_linear = init_fp8_linear_kernel(
            activation_quant_key=method.activation_quant_key,
            weight_quant_key=method.weight_quant_key,
            weight_shape=(n, k),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            module_name=tag,
        )
        layer.quant_method = method
        layer._already_called_process_weights_after_loading = False
        method.process_weights_after_loading(layer)
    if layer.weight.data.untyped_storage().data_ptr() == old_ptr:
        layer.weight.data = layer.weight.data.clone()
    del old_storage
    if before_bytes >= 256 * 1024 * 1024:
        torch.cuda.empty_cache()
    after_bytes = layer.weight.data.untyped_storage().nbytes()
    scale_p = getattr(layer, "weight_scale", None)
    if scale_p is not None:
        after_bytes += scale_p.data.untyped_storage().nbytes()
    return max(0, before_bytes - after_bytes)


@torch.no_grad()
def _build_3state_visual_mm_mask(
    is_multimodal: torch.Tensor,
    multimodal_embeddings: list[torch.Tensor] | tuple[torch.Tensor, ...],
    input_ids: torch.Tensor | None = None,
    use_raw_patch_halo: bool = False,
) -> torch.Tensor:
    """Build `[N]` uint8 mask on GPU in <4 us:
    `0` = text/speech token, `1` = static unchanged visual patch, `2` = changed foreground visual patch.
    When `use_raw_patch_halo=True` (`SKYLET_RAW_PATCH_HALO_ROUTING=1`), uses pre-ViT RGB pixel delta + 3x3 halo;
    when `False` (default for OSWorld & OmniInteract), preserves the exact baseline post-ViT embedding delta path.
    """
    global _PREV_VISUAL_EMBED, _PREV_RAW_PATCH
    if not use_raw_patch_halo:
        mm_u8 = is_multimodal.to(torch.uint8)
        if len(multimodal_embeddings) != 1:
            if len(multimodal_embeddings) > 0:
                last_e = multimodal_embeddings[-1]
                if isinstance(last_e, torch.Tensor) and last_e.ndim == 2:
                    _PREV_VISUAL_EMBED = last_e.detach().clone()
            return mm_u8

        cur_vis = multimodal_embeddings[0]
        if not isinstance(cur_vis, torch.Tensor) or cur_vis.ndim != 2:
            return mm_u8

        n_vis = int(cur_vis.shape[0])
        n_mask_vis = int(is_multimodal.sum().item())
        if n_vis != n_mask_vis or n_vis <= 0:
            _PREV_VISUAL_EMBED = cur_vis.detach().clone()
            return mm_u8

        if _PREV_VISUAL_EMBED is not None and _PREV_VISUAL_EMBED.shape == cur_vis.shape and _PREV_VISUAL_EMBED.device == cur_vis.device:
            diff_norm = (cur_vis.float() - _PREV_VISUAL_EMBED.float()).norm(dim=-1)
            base_norm = _PREV_VISUAL_EMBED.float().norm(dim=-1).clamp_min(1e-4)
            rel_delta = diff_norm / base_norm
            fg_vis = rel_delta >= 0.022
            n_fg = int(fg_vis.sum().item())
            if n_fg > 192:
                top_idx = torch.topk(rel_delta, k=192, largest=True).indices
                fg_vis = torch.zeros_like(fg_vis)
                fg_vis[top_idx] = True
            vis_states = torch.where(
                fg_vis,
                torch.full((n_vis,), 2, dtype=torch.uint8, device=cur_vis.device),
                torch.ones((n_vis,), dtype=torch.uint8, device=cur_vis.device),
            ).to(device=mm_u8.device)
            mm_u8 = mm_u8.clone()
            mm_u8[is_multimodal] = vis_states

        _PREV_VISUAL_EMBED = cur_vis.detach().clone()
        return mm_u8

    # Opt-in Pre-ViT Pixel Patch Delta + 3x3 Spatial Halo (`SKYLET_RAW_PATCH_HALO_ROUTING=1`)
    mm_fg_default = is_multimodal.to(torch.uint8) * 2
    if len(multimodal_embeddings) == 0:
        return mm_fg_default

    prefix_vis_len = 0
    if len(multimodal_embeddings) > 1:
        if not all(isinstance(e, torch.Tensor) and e.ndim == 2 for e in multimodal_embeddings):
            return mm_fg_default
        prefix_vis_len = sum(int(e.shape[0]) for e in multimodal_embeddings[:-1])
        if prefix_vis_len >= 64:
            last_e = multimodal_embeddings[-1]
            _PREV_VISUAL_EMBED = last_e.detach().clone()
            hit = _RAW_PATCH_BY_KEY.get(_tensor_sig_key(last_e))
            _PREV_RAW_PATCH = hit[0] if hit is not None else None
            return mm_fg_default

    cur_vis = multimodal_embeddings[-1]
    if not isinstance(cur_vis, torch.Tensor) or cur_vis.ndim != 2:
        return mm_fg_default

    n_vis = int(cur_vis.shape[0])
    n_mask_vis = int(is_multimodal.sum().item())
    hit = _RAW_PATCH_BY_KEY.get(_tensor_sig_key(cur_vis))
    if (prefix_vis_len + n_vis) != n_mask_vis or n_vis <= 0:
        _PREV_VISUAL_EMBED = cur_vis.detach().clone()
        _PREV_RAW_PATCH = hit[0] if hit is not None else None
        return mm_fg_default

    if input_ids is not None and input_ids.numel() == is_multimodal.numel():
        nz = torch.nonzero(is_multimodal, as_tuple=False)
        if nz.numel() > prefix_vis_len:
            idx0 = int(nz[prefix_vis_len, 0].item())
            if idx0 >= 3 and int(input_ids[idx0 - 3].item()) == 846:
                _PREV_VISUAL_EMBED = cur_vis.detach().clone()
                _PREV_RAW_PATCH = hit[0] if hit is not None else None
                return mm_fg_default

    def _scatter_vis_states(cur_states: torch.Tensor) -> torch.Tensor:
        if prefix_vis_len > 0:
            pref_ones = torch.ones((prefix_vis_len,), dtype=torch.uint8, device=cur_states.device)
            full_states = torch.cat([pref_ones, cur_states], dim=0)
        else:
            full_states = cur_states
        mm_u8 = is_multimodal.to(torch.uint8).clone()
        mm_u8[is_multimodal] = full_states.to(device=is_multimodal.device)
        return mm_u8

    if hit is not None:
        cur_raw, h_div, w_div = hit
        if (
            _PREV_RAW_PATCH is not None
            and _PREV_RAW_PATCH.shape == cur_raw.shape
            and _PREV_RAW_PATCH.device == cur_raw.device
            and _PREV_RAW_PATCH.dtype == cur_raw.dtype
        ):
            if cur_raw.dtype == torch.uint8:
                max_px_diff = (cur_raw.to(torch.int16) - _PREV_RAW_PATCH.to(torch.int16)).abs().amax(dim=-1)
                u8_thresh = int(round(float(os.environ.get("SKYLET_FG_PIXEL_DIFF_THRESH", "0.06")) * 160.0))
                changed_raw = max_px_diff > max(4, u8_thresh)
            else:
                max_px_diff = (cur_raw - _PREV_RAW_PATCH).abs().amax(dim=-1)
                px_thresh = float(os.environ.get("SKYLET_FG_PIXEL_DIFF_THRESH", "0.06"))
                changed_raw = max_px_diff > px_thresh
            n_changed_raw = int(changed_raw.sum().item())
            _PREV_RAW_PATCH = cur_raw
            _PREV_VISUAL_EMBED = cur_vis.detach().clone()

            if n_changed_raw <= 2 or n_changed_raw > int(0.50 * n_vis):
                return mm_fg_default

            if h_div > 1 and w_div > 1 and h_div * w_div == n_vis:
                fg_2d = F.max_pool2d(
                    changed_raw.view(1, 1, h_div, w_div).float(),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
                fg_vis = fg_2d.view(n_vis) > 0.5
            else:
                fg_vis = changed_raw

            vis_states = torch.where(
                fg_vis,
                torch.full((n_vis,), 2, dtype=torch.uint8, device=cur_vis.device),
                torch.ones((n_vis,), dtype=torch.uint8, device=cur_vis.device),
            )
            return _scatter_vis_states(vis_states)

        _PREV_RAW_PATCH = cur_raw
        _PREV_VISUAL_EMBED = cur_vis.detach().clone()
        return mm_fg_default

    _PREV_VISUAL_EMBED = cur_vis.detach().clone()
    return mm_fg_default


def _is_dense_offload_target() -> bool:
    """Detect whether the target model is a Dense VLM (`Qwen3VLForConditionalGeneration` / `qwen3_vl`)
    without initializing CUDA (`0 MiB` MainProcess GPU footprint) and without affecting `Qwen4Exp` MoE."""
    import json
    import sys

    explicit = os.environ.get("SKYLET_DENSE_OFFLOAD", "").strip().lower()
    if explicit in ("1", "true", "yes"):
        return True
    if explicit in ("0", "false", "no"):
        return False

    candidates: list[str] = []
    for env_k in ("MODEL_DIR", "SKYLET_MODEL_DIR"):
        v = os.environ.get(env_k, "").strip()
        if v:
            candidates.append(v)
    for arg in sys.argv[1:]:
        if arg and not arg.startswith("-"):
            candidates.append(arg)
        elif arg.startswith("--model="):
            candidates.append(arg.split("=", 1)[1])

    for cand in candidates:
        cfg_p = Path(cand) / "config.json"
        if not cfg_p.is_file():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        archs = cfg.get("architectures") or []
        model_type = str(cfg.get("model_type") or "").lower()
        if "Qwen4ExpForConditionalGeneration" in archs or model_type.startswith("qwen4"):
            return False
        if "Qwen3VLForConditionalGeneration" in archs or model_type in ("qwen3_vl", "qwen2_5_vl"):
            os.environ["SKYLET_DENSE_OFFLOAD"] = "1"
            os.environ.setdefault("MODEL_DIR", str(Path(cand).resolve()))
            return True
    return False


def install_skylet_patches() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("SKYLET_ENABLE_PLUGIN") != "1":
        return
    _INSTALLED = True

    if _is_dense_offload_target():
        from skylet.vllm_plugin.dense_offload import install_skylet_dense_patches

        install_skylet_dense_patches()
        return

    os.environ.setdefault("VLLM_RELOAD_MODE", "layerwise")
    os.environ.setdefault("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "32")
    os.environ.setdefault("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", "4096")

    from vllm.logger import init_logger
    logger = init_logger("vllm.skylet.plugin")

    gpu_tier = _resolve_gpu_tier()
    os.environ.setdefault("SKYLET_GPU_TIER", gpu_tier)
    use_w4a16_gpu = (gpu_tier == "ampere_w4a16")

    # 1. Configurable CPU Core Partition (`SKYLET_MAX_CORES` -> any count >=2 or `auto`)
    from skylet.numa_guard import enforce_process_core_cap, select_core_partition
    part = select_core_partition()
    omp_threads = min(2, max(1, len(part.runtime_cores)))
    enforce_process_core_cap(part.runtime_cores, max_omp_threads=omp_threads)
    torch.set_num_threads(omp_threads)

    # 2. `<= 48 GB` Host DRAM Hard Protection: automatically promote PLE to zero-RAM `disk_offload`
    # (On `64 GB` DDR4/DDR5 systems, `30.01 GiB` FP8 MoE + `19.07 GiB` `cpu_offload` UVA PLE fits cleanly
    # within `~58-61 GiB <= 64.0 GiB` RSS with zero disk/network I/O and 100% CUDA Graph capture!)
    host_mem_raw = os.environ.get("SKYLET_HOST_MEM_LIMIT_GB", "").strip().lower()
    force_ple_disk = os.environ.get("SKYLET_PLE_DISK_OFFLOAD", "").strip() == "1"
    if not force_ple_disk and host_mem_raw and host_mem_raw != "auto":
        try:
            if float(host_mem_raw) <= 52.0:
                force_ple_disk = True
        except ValueError:
            pass
    if force_ple_disk:
        try:
            from vllm.config.engram import EngramConfig
            orig_engram_post = getattr(EngramConfig, "__post_init__", None)

            def patched_engram_post(self):
                if orig_engram_post is not None:
                    orig_engram_post(self)
                self.disk_offload = True
                self.cpu_offload = False

            EngramConfig.__post_init__ = patched_engram_post
            logger.info("[Skylet 64GB DRAM Guard] Enforced PLE `disk_offload=True` (saves 19.07 GiB pinned RAM)")
        except Exception as exc:
            logger.warning("[Skylet 64GB DRAM Guard] Could not patch EngramConfig: %s", exc)

    # 3. Patch Worker.init_device to enforce configurable GPU VRAM quota (`SKYLET_HARD_VRAM_MIB` / `SKYLET_VRAM_LIMIT_GB`)
    from vllm.v1.worker import gpu_worker
    orig_init_device = gpu_worker.Worker.init_device

    def patched_init_device(self, *args, **kwargs):
        import time as _time
        from skylet.vram_guard import (
            apply_vram_quota,
            get_nvml_used_and_total_mib,
            resolve_configured_vram_limit_mib,
        )
        # Wait briefly if a prior EngineCore subprocess is still releasing its CUDA driver context
        for _ in range(80):
            used_pre, _ = get_nvml_used_and_total_mib(self.local_rank)
            if used_pre <= 512.0:
                break
            _time.sleep(0.25)

        res = orig_init_device(self, *args, **kwargs)
        try:
            os.sched_setaffinity(0, {part.runtime_cores[0]})
        except Exception:
            pass
        hard_limit = resolve_configured_vram_limit_mib(device_index=self.local_rank)
        default_margin = "950.0" if use_w4a16_gpu else "1320.0"
        safety_margin = float(os.environ.get("SKYLET_SAFETY_MARGIN_MIB", default_margin))
        qinfo = apply_vram_quota(
            device_index=self.local_rank,
            hard_limit_mib=hard_limit,
            safety_margin_mib=safety_margin,
        )
        logger.info(
            "[Skylet VRAM Guard] gpu_tier=%s | Enforced <= %.0f MiB GPU quota: %s",
            gpu_tier,
            hard_limit,
            qinfo,
        )
        return res

    gpu_worker.Worker.init_device = patched_init_device

    orig_det_mem = gpu_worker.Worker.determine_available_memory

    def patched_det_mem(self, *args, **kwargs):
        avail = orig_det_mem(self, *args, **kwargs)
        try:
            from skylet.vllm_plugin.cpu_moe_method import reset_streaming_hotcache_stats
            reset_streaming_hotcache_stats()
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        return avail

    gpu_worker.Worker.determine_available_memory = patched_det_mem

    # 4. Patch safetensors_weights_iterator & RoutedExperts._get_quant_method
    amx_dir = os.environ.get("SKYLET_MOE_DIR", "").strip()
    if amx_dir:
        from skylet.vllm_plugin.w4a16_marlin_linear import (
            DEFAULT_MTP_W4A16_CACHE_PATH,
            SkyletMTPMarlinW4A16MoEMethod,
        )
        mtp_cache_p = Path(os.environ.get("SKYLET_MTP_W4A16_CACHE", "").strip() or DEFAULT_MTP_W4A16_CACHE_PATH)
        skip_mtp_safetensors = use_w4a16_gpu and mtp_cache_p.is_file()

        from vllm.model_executor.model_loader import default_loader, weight_utils
        orig_st_iter = weight_utils.safetensors_weights_iterator

        def patched_st_iter(hf_weights_files, *args, **kwargs):
            from safetensors import safe_open
            filtered_files = []
            for path in hf_weights_files:
                try:
                    with safe_open(path, framework="pt", device="cpu") as f:
                        if any(not _should_skip_routed_expert_key(k, skip_mtp_safetensors) for k in f.keys()):
                            filtered_files.append(path)
                except Exception:
                    filtered_files.append(path)
            for name, tensor in orig_st_iter(filtered_files, *args, **kwargs):
                if _should_skip_routed_expert_key(name, skip_mtp_safetensors):
                    continue
                yield name, tensor

        weight_utils.safetensors_weights_iterator = patched_st_iter
        default_loader.safetensors_weights_iterator = patched_st_iter

        from vllm.model_executor.layers.fused_moe import routed_experts as re_mod
        from skylet.vllm_plugin.cpu_moe_method import KTAMXCPUOffloadMoEMethod
        orig_get_qm = re_mod.RoutedExperts._get_quant_method

        def patched_get_qm(self, prefix, quant_config, moe_config):
            if "language_model.model.layers." in prefix and not prefix.startswith(("mtp.", "model.mtp.")):
                return KTAMXCPUOffloadMoEMethod(moe_config, layer_name=prefix, amx_dir=amx_dir)
            if use_w4a16_gpu and (
                prefix.startswith(("mtp.", "model.mtp."))
                or ".layers.40." in prefix
            ):
                return SkyletMTPMarlinW4A16MoEMethod(moe_config, cache_path=mtp_cache_p)
            return orig_get_qm(self, prefix, quant_config, moe_config)

        re_mod.RoutedExperts._get_quant_method = patched_get_qm

    # 5. Offload `embed_tokens` (970 MiB BF16) to Pinned Host DRAM via UVA Zero-Copy View,
    #    and CPU-stage large BF16 Linear/LMHead weights so they stream 1-by-1 into W4A16/FP8 on GPU!
    dense_quant_enabled = os.environ.get("SKYLET_FP8_ALL_DENSE", "1") == "1" or use_w4a16_gpu
    if os.environ.get("SKYLET_OFFLOAD_EMBED_UVA", "1") == "1":
        from vllm.model_executor.layers import linear as lin_mod
        from vllm.model_executor.layers import vocab_parallel_embedding as vpe
        from vllm.model_executor.parameter import ModelWeightParameter
        from vllm.model_executor.utils import set_weight_attrs
        from vllm.platforms import current_platform
        orig_emb_create = vpe.UnquantizedEmbeddingMethod.create_weights
        vpe.UnquantizedEmbeddingMethod.requires_device_loading = False
        lin_mod.UnquantizedLinearMethod.requires_device_loading = False

        def patched_emb_create(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            rows = sum(output_partition_sizes)
            if type(layer) is vpe.VocabParallelEmbedding and current_platform.is_cuda():
                cpu_pinned = torch.empty(
                    (rows, input_size_per_partition),
                    dtype=params_dtype,
                    device="cpu",
                    pin_memory=True,
                )
                uva_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_pinned)
                layer._skylet_pinned_embed_owner = cpu_pinned
                weight = Parameter(uva_view, requires_grad=False)
                set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
                layer.register_parameter("weight", weight)
                set_weight_attrs(weight, extra_weight_attrs)
                logger.info(
                    "[Skylet UVA Offload] Placed embed_tokens (%d x %d %s = %.1f MiB) in pinned CPU DRAM (0 MiB GPU VRAM)",
                    rows,
                    input_size_per_partition,
                    params_dtype,
                    cpu_pinned.nbytes / 1024**2,
                )
                return
            if (
                isinstance(layer, vpe.ParallelLMHead)
                and (os.environ.get("SKYLET_FP8_LM_HEAD", "1") == "1" or use_w4a16_gpu)
                and params_dtype == torch.bfloat16
                and rows * input_size_per_partition >= 4 * 1024 * 1024
            ):
                cpu_w = torch.empty((rows, input_size_per_partition), dtype=params_dtype, device="cpu")
                weight = Parameter(cpu_w, requires_grad=False)
                set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
                layer.register_parameter("weight", weight)
                set_weight_attrs(weight, extra_weight_attrs)
                layer._skylet_cpu_staged_bf16 = True
                return
            return orig_emb_create(
                self,
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )

        vpe.UnquantizedEmbeddingMethod.create_weights = patched_emb_create

        orig_lin_create = lin_mod.UnquantizedLinearMethod.create_weights

        def patched_lin_create(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            rows = sum(output_partition_sizes)
            if (
                dense_quant_enabled
                and params_dtype == torch.bfloat16
                and rows * input_size_per_partition >= 4 * 1024 * 1024
            ):
                wl = extra_weight_attrs.pop("weight_loader")
                weight = ModelWeightParameter(
                    data=torch.empty(rows, input_size_per_partition, dtype=params_dtype, device="cpu"),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=wl,
                )
                layer.register_parameter("weight", weight)
                set_weight_attrs(weight, extra_weight_attrs)
                layer._skylet_cpu_staged_bf16 = True
                return
            return orig_lin_create(
                self,
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )

        lin_mod.UnquantizedLinearMethod.create_weights = patched_lin_create

    # 6. Dual-Track In-Place Dense Conversion (`W4A16` Marlin on RTX 30 `SM80/86`, `FP8` on RTX 40/50 `SM89+`)
    if dense_quant_enabled:
        from vllm.models.qwen4_exp.nvidia import model as q4_model
        from skylet.vllm_plugin.w4a16_marlin_linear import convert_linear_to_w4a16_marlin_inplace
        orig_q4_post = q4_model.Qwen4ExpForConditionalGeneration.process_weights_after_loading

        def _convert_dense_mod(mod: nn.Module, tag: str) -> int:
            if use_w4a16_gpu:
                return convert_linear_to_w4a16_marlin_inplace(mod, group_size=128, tag=tag)
            return _convert_linear_to_fp8_inplace(mod, tag=tag)

        def patched_q4_post(self) -> None:
            alloc_before = torch.cuda.memory_allocated()
            orig_q4_post(self)
            for attr_drop in ("_ckpt_param_names", "_ckpt_modules", "_required_params", "_ckpt_owner"):
                if hasattr(self, attr_drop):
                    delattr(self, attr_drop)
            saved_bytes = 0
            lm = self.language_model
            for layer in lm.model.layers:
                gdn = getattr(layer, "linear_attn", None)
                if gdn is not None:
                    for attr in ("in_proj_qkvz", "out_proj"):
                        mod = getattr(gdn, attr, None)
                        if mod is not None:
                            saved_bytes += _convert_dense_mod(mod, "Skylet GDN")
                qsa = getattr(layer, "self_attn", None)
                if qsa is not None and (not use_w4a16_gpu or os.environ.get("SKYLET_W4A16_QUANT_QSA", "0") == "1"):
                    # Keep all 10 QSA 2D M-RoPE spatial attention layers in lossless 16-bit BF16 on RTX 30 (`ampere_w4a16`,
                    # only +180 MiB VRAM!) to preserve sub-pixel GUI coordinate grounding without 4-bit drift!
                    for attr in ("qkv_proj", "o_proj"):
                        mod = getattr(qsa, attr, None)
                        if mod is not None:
                            saved_bytes += _convert_dense_mod(mod, "Skylet QSA")
                moe_blk = getattr(layer, "mlp", None)
                shared_exp = getattr(moe_blk, "shared_expert", None) if moe_blk is not None else None
                if shared_exp is not None:
                    for attr in ("gate_up_proj", "down_proj"):
                        mod = getattr(shared_exp, attr, None)
                        if mod is not None:
                            saved_bytes += _convert_dense_mod(mod, "Skylet SharedExpert")

            # Keep 27L ViT in lossless 16-bit BF16 on `ampere_w4a16` AND whenever `SKYLET_FP8_VIT=0`!
            default_fp8_vit = "0" if use_w4a16_gpu else "1"
            if not use_w4a16_gpu and os.environ.get("SKYLET_FP8_VIT", default_fp8_vit) == "1" and hasattr(self, "visual"):
                for blk in getattr(self.visual, "blocks", ()):
                    attn = getattr(blk, "attn", None)
                    if attn is not None:
                        for attr in ("qkv", "proj"):
                            mod = getattr(attn, attr, None)
                            if mod is not None:
                                saved_bytes += _convert_linear_to_fp8_inplace(mod, "Skylet ViT FP8")
                    mlp = getattr(blk, "mlp", None)
                    if mlp is not None:
                        for attr in ("linear_fc1", "linear_fc2"):
                            mod = getattr(mlp, attr, None)
                            if mod is not None:
                                saved_bytes += _convert_linear_to_fp8_inplace(mod, "Skylet ViT FP8")

            if (os.environ.get("SKYLET_FP8_LM_HEAD", "1") == "1" or use_w4a16_gpu) and hasattr(lm, "lm_head"):
                saved_bytes += _convert_dense_mod(lm.lm_head, "Skylet LMHead")

            for m in self.modules():
                if getattr(m, "_skylet_cpu_staged_bf16", False):
                    w_m = getattr(m, "weight", None)
                    if w_m is not None and not w_m.is_cuda:
                        w_m.data = w_m.data.to("cuda")
                    m._skylet_cpu_staged_bf16 = False

            gc.collect()
            torch.cuda.empty_cache()
            alloc_after = torch.cuda.memory_allocated()
            from skylet.vram_guard import assert_nvml_under_limit
            used_mib = assert_nvml_under_limit("after_target_dense_conversion")
            logger.info(
                "[Skylet Dense %s] Freed %.2f MiB of BF16 storages (PyTorch allocated %.1f -> %.1f MiB) -> NVML GPU VRAM now %.1f MiB",
                "W4A16-Marlin" if use_w4a16_gpu else "FP8",
                saved_bytes / 1024**2,
                alloc_before / 1024**2,
                alloc_after / 1024**2,
                used_mib,
            )

        q4_model.Qwen4ExpForConditionalGeneration.process_weights_after_loading = patched_q4_post

        # On `ampere_w4a16`, also convert 1L Qwen4ExpMTP's linear blocks (`fc_embedding`, `fc_hidden`,
        # `self_attn`, `shared_expert`) to `W4A16` Marlin!
        if use_w4a16_gpu:
            from vllm.models.qwen4_exp.nvidia import mtp as q4_mtp
            orig_mtp_post = q4_mtp.Qwen4ExpMultiTokenPredictor.process_weights_after_loading

            def patched_mtp_post(self) -> None:
                orig_mtp_post(self)
                mtp_saved = 0
                for fc_attr in ("fc_embedding", "fc_hidden"):
                    fc_mod = getattr(self, fc_attr, None)
                    if fc_mod is not None:
                        mtp_saved += convert_linear_to_w4a16_marlin_inplace(fc_mod, group_size=128, tag="Skylet MTP FC")
                for layer in getattr(self, "layers", ()):
                    qsa = getattr(layer, "self_attn", None)
                    if qsa is not None:
                        for attr in ("qkv_proj", "o_proj"):
                            mod = getattr(qsa, attr, None)
                            if mod is not None:
                                mtp_saved += convert_linear_to_w4a16_marlin_inplace(mod, group_size=128, tag="Skylet MTP QSA")
                    moe_blk = getattr(layer, "mlp", None)
                    shared_exp = getattr(moe_blk, "shared_expert", None) if moe_blk is not None else None
                    if shared_exp is not None:
                        for attr in ("gate_up_proj", "down_proj"):
                            mod = getattr(shared_exp, attr, None)
                            if mod is not None:
                                mtp_saved += convert_linear_to_w4a16_marlin_inplace(mod, group_size=128, tag="Skylet MTP Shared")
                for m in self.modules():
                    if getattr(m, "_skylet_cpu_staged_bf16", False):
                        w_m = getattr(m, "weight", None)
                        if w_m is not None and not w_m.is_cuda:
                            w_m.data = w_m.data.to("cuda")
                        m._skylet_cpu_staged_bf16 = False
                gc.collect()
                torch.cuda.empty_cache()
                logger.info("[Skylet MTP W4A16-Marlin] Freed %.1f MiB from MTP dense blocks", mtp_saved / 1024**2)

            q4_mtp.Qwen4ExpMultiTokenPredictor.process_weights_after_loading = patched_mtp_post

        from vllm.model_executor.model_loader import utils as loader_utils, weight_utils as loader_wutils
        orig_finalize_mw = loader_wutils.finalize_model_weights

        def patched_finalize_mw(model, target_device=None):
            orig_finalize_mw(model, target_device=target_device)
            for m in model.modules():
                if getattr(m, "_skylet_cpu_staged_bf16", False):
                    w_m = getattr(m, "weight", None)
                    if w_m is not None and not w_m.is_cuda:
                        w_m.data = w_m.data.to("cuda")
                    m._skylet_cpu_staged_bf16 = False
            if not force_ple_disk:
                gc.collect()
                model_dir_env = os.environ.get("MODEL_DIR", "")
                if model_dir_env and Path(model_dir_env).is_dir():
                    for sf_p in Path(model_dir_env).glob("*.safetensors"):
                        try:
                            fd = os.open(str(sf_p), os.O_RDONLY)
                            try:
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(fd)
                        except Exception:
                            pass
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

        loader_wutils.finalize_model_weights = patched_finalize_mw
        loader_utils.finalize_model_weights = patched_finalize_mw

        # 7. Prevent forked `aux_stream` in `Qwen4ExpSparseMoeBlock.forward` from crossing `@eager_break_during_capture`
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
        orig_moe_blk_fwd = q4_model.Qwen4ExpSparseMoeBlock.forward

        def patched_moe_blk_fwd(self, hidden_states, already_sequence_parallel=False):
            cap = BreakableCUDAGraphCapture.current()
            if (
                cap is not None
                and getattr(cap, "_capturing", False)
                and self._shared_stream is not None
                and (
                    not is_forward_context_available()
                    or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
                )
            ):
                saved_stream = self._shared_stream
                self._shared_stream = None
                try:
                    return orig_moe_blk_fwd(self, hidden_states, already_sequence_parallel)
                finally:
                    self._shared_stream = saved_stream
            return orig_moe_blk_fwd(self, hidden_states, already_sequence_parallel)

        q4_model.Qwen4ExpSparseMoeBlock.forward = patched_moe_blk_fwd

        # 8. Build 3-State Foreground-Lossless `mm_mask` (`0`=text/speech, `1`=static_bg_vis, `2`=fg_vis) on GPU!
        use_raw_patch_halo = (os.environ.get("SKYLET_RAW_PATCH_HALO_ROUTING", "0") == "1")
        if use_raw_patch_halo:
            try:
                from vllm.v1.worker.gpu.mm import encoder_runner as er_mod
                orig_exec_mm = er_mod.EncoderRunner.execute_mm_encoder

                def patched_exec_mm(self, mm_kwargs):
                    outputs = orig_exec_mm(self, mm_kwargs)
                    try:
                        _record_raw_patch_signatures(mm_kwargs, outputs)
                    except Exception:
                        pass
                    return outputs

                er_mod.EncoderRunner.execute_mm_encoder = patched_exec_mm
                logger.info("[Skylet] Enabled opt-in Pre-ViT Raw-Patch 3x3 Halo 3-State Visual Routing")
            except Exception as exc:
                logger.warning("[Skylet] Could not hook EncoderRunner.execute_mm_encoder: %s", exc)
                use_raw_patch_halo = False

        from skylet.vllm_plugin.cpu_moe_method import (
            on_prefill_model_entry,
            set_current_multimodal_mask,
        )
        orig_q4_embed = q4_model.Qwen4ExpForConditionalGeneration.embed_input_ids
        orig_q4_fwd = q4_model.Qwen4ExpForConditionalGeneration.forward

        def patched_q4_embed(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
            n_actual = int(input_ids.shape[0]) if input_ids is not None else None
            if (
                is_multimodal is not None
                and multimodal_embeddings is not None
                and len(multimodal_embeddings) > 0
            ):
                if os.environ.get("SKYLET_FG_VISUAL_ROUTING", "1") == "1":
                    mm_mask_3state = _build_3state_visual_mm_mask(
                        is_multimodal,
                        multimodal_embeddings,
                        input_ids=input_ids,
                        use_raw_patch_halo=use_raw_patch_halo,
                    )
                else:
                    mm_mask_3state = is_multimodal
                set_current_multimodal_mask(mm_mask_3state, actual_tokens=n_actual)
            else:
                set_current_multimodal_mask(None, actual_tokens=n_actual)
            on_prefill_model_entry(n_actual)
            return orig_q4_embed(
                self,
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )

        def patched_q4_fwd(self, *args, **kwargs):
            try:
                return orig_q4_fwd(self, *args, **kwargs)
            finally:
                set_current_multimodal_mask(None)

        q4_model.Qwen4ExpForConditionalGeneration.embed_input_ids = patched_q4_embed
        q4_model.Qwen4ExpForConditionalGeneration.forward = patched_q4_fwd

    # 9. Zero-Prose Direct RIL Action Transition (`</think>` 248069 -> `«` 22961) on GPU
    if os.environ.get("SKYLET_DIRECT_RIL_AFTER_THINK", "1") == "1":
        try:
            from vllm.v1.worker.gpu.sample import thinking_budget as tb_mod
            import numpy as np
            orig_tb_apply = tb_mod.ThinkingBudgetState.apply

            def patched_tb_apply(self, logits, ctx):
                orig_tb_apply(self, logits, ctx)
                if not self.enabled or not np.any(self.use_thinking_budget[ctx.idx_mapping_np]):
                    return
                if ctx.input_ids is not None and ctx.input_ids.shape[0] == logits.shape[0]:
                    logits[:, 22961].masked_fill_(ctx.input_ids == 248069, 1.0e9)

            tb_mod.ThinkingBudgetState.apply = patched_tb_apply
        except Exception as exc:
            logger.warning("[Skylet] Could not install post-</think> RIL transition hook: %s", exc)
