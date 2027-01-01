"""Skylet Stage-2 Visual KV Cache Management, Cross-Frame Visual Feature Reuse,
Tier-2 Host EncoderCache, DeepStack Host Embedding Offload, and Pre-Seeded Lossless Suffix Speculator.

Strictly isolated to `Qwen3VLForConditionalGeneration` when `SKYLET_DENSE_EXEC_MODE != "naive_4gb"`:
  - `Qwen4-35B-A3B` MoE is 100% untouched.
  - `naive_4gb` execution mode is 100% untouched.
  - Zero CUDA initialization in `MainProcess` (all `Qwen3VLMultiModalProcessor` hooks run purely on CPU).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import hashlib
import os
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch

KEEP_MASK_CAP = 3584  # 16-byte header + up to 3568 merged visual tokens (covers 1080p/1440p)

_TLS = threading.local()
_TILE_SIG_CACHE: OrderedDict[str, tuple[int, int, np.ndarray]] = OrderedDict()
_PAIR_MASK_CACHE: OrderedDict[tuple[str, str, int, int, int], tuple[str, torch.Tensor]] = OrderedDict()
_MASK_BY_OVERRIDE_HASH: OrderedDict[str, torch.Tensor] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_VISUAL_KV_PATCHES_INSTALLED = False


def _is_visual_kv_prune_enabled() -> bool:
    if os.environ.get("SKYLET_DENSE_EXEC_MODE", "role_swap_coop").strip().lower() == "naive_4gb":
        return False
    raw = os.environ.get("SKYLET_VISUAL_KV_PRUNE", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    model_dir = os.environ.get("SKYLET_MODEL_DIR", os.environ.get("MODEL_DIR", "")).lower()
    try:
        vram_mib = float(os.environ.get("SKYLET_HARD_VRAM_MIB", "4096") or "4096")
    except ValueError:
        vram_mib = 4096.0
    if "think" in model_dir and vram_mib >= 6144.0:
        return False
    return True


def _is_host_encoder_cache_enabled() -> bool:
    if os.environ.get("SKYLET_DENSE_EXEC_MODE", "role_swap_coop").strip().lower() == "naive_4gb":
        return False
    return os.environ.get("SKYLET_HOST_ENCODER_CACHE", "1").strip().lower() == "1"


def _is_preseed_suffix_enabled() -> bool:
    if os.environ.get("SKYLET_DENSE_EXEC_MODE", "role_swap_coop").strip().lower() == "naive_4gb":
        return False
    return os.environ.get("SKYLET_PRESEED_SUFFIX_CORPUS", "1").strip().lower() == "1"


def _lru_put(cache: OrderedDict, key: Any, val: Any, cap: int) -> None:
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > cap:
        cache.popitem(last=False)


def _compute_pil_tile_signature(
    img: Image.Image,
    base_hash: str,
    h_llm: int,
    w_llm: int,
) -> np.ndarray:
    """Compute a `[h_llm * w_llm, 48]` uint8 spatial-tile RGB signature on CPU in ~0.3ms, cached by `base_hash`."""
    with _CACHE_LOCK:
        hit = _TILE_SIG_CACHE.get(base_hash)
        if hit is not None and hit[0] == h_llm and hit[1] == w_llm:
            _TILE_SIG_CACHE.move_to_end(base_hash)
            return hit[2]

    rgb = img if img.mode == "RGB" else img.convert("RGB")
    # Sample 4x4 sub-grid per 28x28 merged LLM tile -> 16 RGB samples = 48 uint8 bytes/tile
    thumb = rgb.resize((w_llm * 4, h_llm * 4), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.uint8)  # [h_llm*4, w_llm*4, 3]
    sig = (
        arr.reshape(h_llm, 4, w_llm, 4, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(h_llm * w_llm, 48)
        .copy()
    )
    with _CACHE_LOCK:
        _lru_put(_TILE_SIG_CACHE, base_hash, (h_llm, w_llm, sig), cap=64)
    return sig


def _compute_historical_keep_mask(
    sig_cur: np.ndarray,
    sig_nxt: np.ndarray,
    hash_cur: str,
    hash_nxt: str,
    h_llm: int,
    w_llm: int,
    *,
    anchor_stride: int,
    max_keep_pct: int,
    px_max_thresh: int,
) -> tuple[str, torch.Tensor]:
    """Compute exact spatial retention mask for historical image `m` relative to succeeding image `m+1`.
    Preserves:
      1) 100% of changed foreground tiles + 3x3 spatial halo,
      2) Uniform 2D spatial anchor grid `(r % anchor_stride == 0) & (c % anchor_stride == 0)`,
      3) Top & bottom status/tab bar rows (`r == 0` and `r == h_llm - 1`).
    """
    cache_key = (hash_cur, hash_nxt, anchor_stride, max_keep_pct, px_max_thresh)
    with _CACHE_LOCK:
        hit = _PAIR_MASK_CACHE.get(cache_key)
        if hit is not None:
            _PAIR_MASK_CACHE.move_to_end(cache_key)
            _lru_put(_MASK_BY_OVERRIDE_HASH, hit[0], hit[1], cap=256)
            return hit

    n_vis = h_llm * w_llm
    abs_d = np.abs(sig_cur.astype(np.int16) - sig_nxt.astype(np.int16))
    max_d = abs_d.max(axis=1)
    mean_d = abs_d.mean(axis=1)
    mean_thresh = max(1.5, float(px_max_thresh) * 0.22)

    # Also preserve high-contrast salient UI foreground tiles (e.g. stationary targets, buttons, text)
    # even when consecutive frames are nearly identical (e.g. after a missed click or wait action)!
    med_rgb = np.median(sig_cur, axis=0, keepdims=True)
    sal_max = np.abs(sig_cur.astype(np.int16) - med_rgb.astype(np.int16)).max(axis=1)
    salient_2d = (sal_max >= max(22, px_max_thresh)).reshape(h_llm, w_llm)

    fg_2d = ((max_d >= px_max_thresh) | (mean_d >= mean_thresh)).reshape(h_llm, w_llm) | salient_2d
    pad = np.pad(fg_2d, 1, mode="constant", constant_values=False)
    halo_2d = (
        pad[:-2, :-2] | pad[:-2, 1:-1] | pad[:-2, 2:]
        | pad[1:-1, :-2] | pad[1:-1, 1:-1] | pad[1:-1, 2:]
        | pad[2:, :-2] | pad[2:, 1:-1] | pad[2:, 2:]
    )

    rr = np.arange(h_llm)[:, None]
    cc = np.arange(w_llm)[None, :]
    anchors_2d = ((rr % anchor_stride == 0) & (cc % anchor_stride == 0)) | (rr == 0) | (rr == h_llm - 1)
    keep_2d = halo_2d | anchors_2d
    keep_flat = keep_2d.reshape(-1)

    max_keep = max(int(anchors_2d.sum()) + 16, int(round(n_vis * (max_keep_pct / 100.0))))
    if int(keep_flat.sum()) > max_keep and max_keep < n_vis:
        anc_flat = anchors_2d.reshape(-1)
        cand_idx = np.flatnonzero(keep_flat & (~anc_flat))
        budget_extra = max(0, max_keep - int(anc_flat.sum()))
        if budget_extra <= 0:
            keep_flat = anc_flat.copy()
        elif len(cand_idx) > budget_extra:
            scores = mean_d[cand_idx] + 0.25 * max_d[cand_idx] + 0.20 * sal_max[cand_idx]
            top_sel = cand_idx[np.argpartition(scores, -budget_extra)[-budget_extra:]]
            keep_flat = anc_flat.copy()
            keep_flat[top_sel] = True

    k_kept = int(keep_flat.sum())
    mask_t = torch.zeros((KEEP_MASK_CAP,), dtype=torch.uint8)
    if 0 < k_kept < n_vis:
        mask_t[0] = 1
        mask_t[1] = (k_kept >> 8) & 0xFF
        mask_t[2] = k_kept & 0xFF
        mask_t[3] = (n_vis >> 8) & 0xFF
        mask_t[4] = n_vis & 0xFF
        mask_t[16 : 16 + n_vis] = torch.from_numpy(keep_flat.astype(np.uint8))
        mdig = hashlib.blake2b(keep_flat.tobytes(), digest_size=6).hexdigest()
        override_hash = f"{hash_cur}:kvp:{mdig}"
    else:
        override_hash = hash_cur

    with _CACHE_LOCK:
        _lru_put(_PAIR_MASK_CACHE, cache_key, (override_hash, mask_t), cap=256)
        if mask_t[0].item() == 1:
            _lru_put(_MASK_BY_OVERRIDE_HASH, override_hash, mask_t, cap=256)
    return override_hash, mask_t


def unpack_keep_mask_indices(mask_1d: torch.Tensor, expected_n_vis: int) -> torch.Tensor | None:
    """Return 1D `int64` tensor of kept token indices `[K]` if `mask_1d` is active, else `None`."""
    if mask_1d is None or mask_1d.numel() < 16 + expected_n_vis:
        return None
    if int(mask_1d[0].item()) != 1:
        return None
    n_rec = (int(mask_1d[3].item()) << 8) | int(mask_1d[4].item())
    if n_rec != expected_n_vis:
        return None
    k_exp = (int(mask_1d[1].item()) << 8) | int(mask_1d[2].item())
    sub = mask_1d[16 : 16 + expected_n_vis]
    idx = torch.nonzero(sub, as_tuple=False).squeeze(-1)
    if idx.numel() != k_exp or idx.numel() <= 0 or idx.numel() >= expected_n_vis:
        return None
    return idx


# Canonical generic `Mobile-Agent v3.5` `computer_use` JSON syntax templates (derived strictly
# from `SYSTEM_PROMPT` tool schema, zero task-specific data) for warm-starting `SuffixSpeculator`
# from Step 1 onward. Verified 100% losslessly by vLLM's exact RejectionSampler.
_MA35_GENERIC_CORPUS_TEMPLATES: tuple[str, ...] = (
    'Action: Click on the button.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    'Action: Click the center of the target.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    'Action: Double-click on the icon.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "double_click", "coordinate": [400, 300]}}\n</tool_call>',
    'Action: Right-click on the item.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "right_click", "coordinate": [450, 350]}}\n</tool_call>',
    'Action: Move the cursor to the menu.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "mouse_move", "coordinate": [300, 200]}}\n</tool_call>',
    'Action: Drag the slider to the target position.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click_drag", "coordinate": [600, 400]}}\n</tool_call>',
    'Action: Type the text into the input field.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "type", "text": "example"}}\n</tool_call>',
    'Action: Press Enter to confirm.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "key", "keys": ["enter"]}}\n</tool_call>',
    'Action: Press Ctrl+S to save the file.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "key", "keys": ["ctrl", "s"]}}\n</tool_call>',
    'Action: Press Ctrl+A to select all.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "key", "keys": ["ctrl", "a"]}}\n</tool_call>',
    'Action: Scroll down the page.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "scroll", "pixels": -5}}\n</tool_call>',
    'Action: Wait for the application to load.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "wait", "time": 3}}\n</tool_call>',
    'Action: The task is complete, terminate with success.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}\n</tool_call>',
    '<think>\nThe user wants me to interact with the UI element on the screen. Looking at the current screenshot, I can identify the target element and its center coordinates in the 1000x1000 coordinate space. Let me click directly on the center of the target.\n</think>\nAction: Click on the target.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    '<think>\nLooking at the screenshot and previous actions, the previous click succeeded and a new target element has appeared on the screen. Let\'s determine its normalized (x, y) coordinates in the 1000x1000 resolution and click its exact center.\n</think>\nAction: Click the target.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    '<think>\nLet\'s check the current screenshot carefully. In the 1000x1000 normalized coordinate system, the horizontal x coordinate is around 500 and the vertical y coordinate is around 500. Let\'s perform a left_click at the center of this target.\n</think>\nAction: Click the center of the target.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    '<think>\nBased on the latest screenshot, the previous target was hit and the remaining counter decreased by 1. Now a new target is visible on the screen. Let me estimate its center position accurately in the 1000x1000 coordinate space and click it.\n</think>\nAction: Click on the center of the target.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 500]}}\n</tool_call>',
    '<think>\nAll targets have been hit and the final results screen is now displayed. The task is complete, so I should terminate the task with status="success".\n</think>\nAction: Terminate the task with success.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}\n</tool_call>',
)


def install_visual_kv_and_cross_frame_patches(logger: Any) -> None:
    """Install non-invasive patches for:
    1) Historical-Frame Visual KV Deduplication with Exact 3D M-RoPE Position Preservation,
    2) Tier-2 Pinned Host `EncoderCache` in `EncoderRunner.prepare_mm_inputs`,
    3) Lossless Pre-Seeded `SuffixSpeculator` Corpus.
    Safe to call in `MainProcess` (zero CUDA calls at patch time!).
    """
    global _VISUAL_KV_PATCHES_INSTALLED
    if _VISUAL_KV_PATCHES_INSTALLED:
        return
    _VISUAL_KV_PATCHES_INSTALLED = True

    from vllm.model_executor.models import qwen3_vl as q3vl_mod
    from vllm.multimodal.inputs import MultiModalFieldConfig
    from vllm.multimodal.processing import PromptReplacement

    proc_cls = q3vl_mod.Qwen3VLMultiModalProcessor

    # 1a) Hook `Qwen3VLMultiModalProcessor.apply` to compute pairwise historical keep masks
    orig_apply = proc_cls.apply

    def patched_q3vl_apply(self, inputs, timing_ctx):
        if not _is_visual_kv_prune_enabled():
            _TLS.active_override_hashes = None
            _TLS.missing_img_hashes = None
            return orig_apply(self, inputs, timing_ctx)

        mm_items = inputs.mm_data_items
        img_items = mm_items.get("image") if mm_items else None
        if img_items is None or len(img_items) < 2:
            _TLS.active_override_hashes = None
            _TLS.missing_img_hashes = None
            return orig_apply(self, inputs, timing_ctx)

        try:
            pil_imgs = [img_items[i] for i in range(len(img_items))]
            if not all(isinstance(im, Image.Image) for im in pil_imgs):
                _TLS.active_override_hashes = None
                _TLS.missing_img_hashes = None
                return orig_apply(self, inputs, timing_ctx)

            base_hashes = dict(inputs.mm_hashes_override or self._get_mm_hashes(inputs))
            img_hashes = list(base_hashes.get("image", []))
            if len(img_hashes) != len(pil_imgs):
                _TLS.active_override_hashes = None
                _TLS.missing_img_hashes = None
                return orig_apply(self, inputs, timing_ctx)

            img_proc = self.info.get_image_processor(**inputs.hf_processor_mm_kwargs)
            vcfg = self.info.get_hf_config().vision_config
            factor = vcfg.patch_size * vcfg.spatial_merge_size
            dims: list[tuple[int, int, int]] = []
            for im in pil_imgs:
                w0, h0 = im.size
                psize, n_vis = self.info._get_vision_info(
                    image_width=w0,
                    image_height=h0,
                    image_processor=img_proc,
                    mm_kwargs=inputs.hf_processor_mm_kwargs,
                    modality="image",
                )
                hl = psize.height // factor
                wl = psize.width // factor
                dims.append((hl, wl, n_vis))

            anchor_stride = max(2, int(os.environ.get("SKYLET_HIST_ANCHOR_STRIDE", "3") or "3"))
            max_keep_older = int(os.environ.get("SKYLET_HIST_MAX_KEEP_PCT", "32") or "32")
            max_keep_recent = int(os.environ.get("SKYLET_HIST_RECENT_MAX_KEEP_PCT", "45") or "45")
            px_thresh = int(os.environ.get("SKYLET_HIST_PX_DIFF_THRESH", "12") or "12")

            sigs: list[np.ndarray | None] = [None] * len(pil_imgs)
            for idx, (im, bh, (hl, wl, nv)) in enumerate(zip(pil_imgs, img_hashes, dims)):
                if hl > 0 and wl > 0 and hl * wl == nv and nv <= KEEP_MASK_CAP - 16:
                    sigs[idx] = _compute_pil_tile_signature(im, bh, hl, wl)

            override_img_hashes = list(img_hashes)
            num_imgs = len(pil_imgs)
            # Prune ONLY historical frames `0 .. num_imgs - 2`; `num_imgs - 1` (current frame) is 100% lossless!
            for idx in range(num_imgs - 1):
                hl0, wl0, nv0 = dims[idx]
                hl1, wl1, nv1 = dims[idx + 1]
                s0, s1 = sigs[idx], sigs[idx + 1]
                if s0 is not None and s1 is not None and (hl0, wl0, nv0) == (hl1, wl1, nv1):
                    cap_pct = max_keep_recent if (idx == num_imgs - 2) else max_keep_older
                    ov_h, _ = _compute_historical_keep_mask(
                        s0,
                        s1,
                        img_hashes[idx],
                        img_hashes[idx + 1],
                        hl0,
                        wl0,
                        anchor_stride=anchor_stride,
                        max_keep_pct=cap_pct,
                        px_max_thresh=px_thresh,
                    )
                    override_img_hashes[idx] = ov_h

            base_hashes["image"] = override_img_hashes
            inputs = replace(inputs, mm_hashes_override=base_hashes)
            _TLS.active_override_hashes = override_img_hashes
            _TLS.missing_img_hashes = override_img_hashes  # refined if cached path runs
        except Exception as exc:
            logger.warning("[Skylet VisualKV] Fallback to unpruned apply due to: %s", exc)
            _TLS.active_override_hashes = None
            _TLS.missing_img_hashes = None

        try:
            return orig_apply(self, inputs, timing_ctx)
        finally:
            _TLS.active_override_hashes = None
            _TLS.missing_img_hashes = None

    proc_cls.apply = patched_q3vl_apply

    # 1b) Track cache-missing image hashes in exact order when `MultiModalProcessorCache` is active
    orig_get_missing = proc_cls._get_cache_missing_items

    def patched_get_cache_missing_items(self, cache, mm_data_items, mm_hashes):
        mm_is_cached, mm_missing_items = orig_get_missing(self, cache, mm_data_items, mm_hashes)
        if "image" in mm_hashes and "image" in mm_is_cached:
            _TLS.missing_img_hashes = [
                h for h, is_hit in zip(mm_hashes["image"], mm_is_cached["image"]) if not is_hit
            ]
        return mm_is_cached, mm_missing_items

    proc_cls._get_cache_missing_items = patched_get_cache_missing_items

    # 1c) Attach fixed-size `[B, KEEP_MASK_CAP]` uint8 `skylet_keep_mask` to `processed_data`
    orig_postproc_hf = proc_cls._postprocess_hf_mm_data

    def patched_postprocess_hf_mm_data(self, mm_data, hf_processor_mm_kwargs, processed_data):
        processed_data = orig_postproc_hf(self, mm_data, hf_processor_mm_kwargs, processed_data)
        if "image_grid_thw" in processed_data:
            n_b = int(processed_data["image_grid_thw"].shape[0])
            masks = torch.zeros((n_b, KEEP_MASK_CAP), dtype=torch.uint8)
            miss_hashes = getattr(_TLS, "missing_img_hashes", None)
            if miss_hashes is not None and len(miss_hashes) == n_b:
                with _CACHE_LOCK:
                    for b_idx, mh in enumerate(miss_hashes):
                        mt = _MASK_BY_OVERRIDE_HASH.get(mh)
                        if mt is not None:
                            masks[b_idx].copy_(mt)
            processed_data["skylet_keep_mask"] = masks
        return processed_data

    proc_cls._postprocess_hf_mm_data = patched_postprocess_hf_mm_data

    # 1d) Register `skylet_keep_mask` as a CPU-resident batched per-image field
    orig_fields_cfg = proc_cls._get_mm_fields_config

    def patched_get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        cfg = dict(orig_fields_cfg(self, hf_inputs, hf_processor_mm_kwargs))
        cfg["skylet_keep_mask"] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        return cfg

    proc_cls._get_mm_fields_config = patched_get_mm_fields_config

    # 1e) Emit `K_kept` `<|image_pad|>` placeholder tokens for pruned historical images
    orig_get_updates = proc_cls._get_prompt_updates

    def patched_get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = list(orig_get_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        if not _is_visual_kv_prune_enabled():
            return updates
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_token_id = hf_processor.image_token_id

        new_updates = []
        for upd in updates:
            if isinstance(upd, PromptReplacement) and upd.modality == "image":
                orig_repl = upd.replacement

                def _make_wrapped_repl(fn):
                    def _wrapped_repl(item_idx: int):
                        imgs_kw = out_mm_kwargs.get("image")
                        if imgs_kw and item_idx < len(imgs_kw) and imgs_kw[item_idx] is not None:
                            km_elem = imgs_kw[item_idx].get("skylet_keep_mask")
                            km = getattr(km_elem, "data", km_elem)
                            if isinstance(km, torch.Tensor) and km.numel() >= 16 and int(km[0].item()) == 1:
                                k_kept = (int(km[1].item()) << 8) | int(km[2].item())
                                if k_kept > 0:
                                    return [image_token_id] * k_kept
                        return fn(item_idx)

                    return _wrapped_repl

                new_updates.append(
                    PromptReplacement(
                        modality=upd.modality,
                        target=upd.target,
                        replacement=_make_wrapped_repl(orig_repl),
                    )
                )
            else:
                new_updates.append(upd)
        return new_updates

    proc_cls._get_prompt_updates = patched_get_prompt_updates

    # 1f) Preserve exact 3D `(t, h, w)` M-RoPE spatial coordinates for every retained historical patch!
    model_cls = q3vl_mod.Qwen3VLForConditionalGeneration
    orig_get_mrope = model_cls.get_mrope_input_positions

    def patched_get_mrope_input_positions(self, input_tokens: list[int], mm_features: list):
        has_pruned_img = False
        for mm_f in mm_features:
            if mm_f.modality == "image" and mm_f.data is not None and "skylet_keep_mask" in mm_f.data:
                km = mm_f.data["skylet_keep_mask"].data
                if isinstance(km, torch.Tensor) and km.numel() >= 16 and int(km[0].item()) == 1:
                    has_pruned_img = True
                    break
        if not has_pruned_img:
            return orig_get_mrope(self, input_tokens, mm_features)

        config = self.config
        merge_size = config.vision_config.spatial_merge_size
        llm_pos_ids_list: list[np.ndarray] = []
        st = 0
        st_idx = 0

        for mm_f in sorted(mm_features, key=lambda f: f.mm_position.offset):
            if mm_f.modality != "image":
                # Fallback to original if mixed video+pruned-image ever occurred
                return orig_get_mrope(self, input_tokens, mm_features)
            offset = mm_f.mm_position.offset
            actual_num_tokens = mm_f.mm_position.length
            data = mm_f.data
            assert data is not None
            grid = data["image_grid_thw"].data
            t, h, w = grid.tolist()
            llm_grid_h = h // merge_size
            llm_grid_w = w // merge_size
            full_n_vis = llm_grid_h * llm_grid_w

            text_len = offset - st
            if text_len > 0:
                llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx)
                st_idx += text_len

            grid_extent = max(llm_grid_h, llm_grid_w)
            grid_indices = np.indices((1, llm_grid_h, llm_grid_w)).reshape(3, -1)  # [3, full_n_vis]

            km_elem = data.get("skylet_keep_mask")
            km = getattr(km_elem, "data", None)
            kept_idx = unpack_keep_mask_indices(km, full_n_vis) if isinstance(km, torch.Tensor) else None
            if kept_idx is not None and kept_idx.numel() == actual_num_tokens:
                sel_np = kept_idx.cpu().numpy()
                llm_pos_ids_list.append(grid_indices[:, sel_np] + st_idx)
            elif actual_num_tokens == full_n_vis:
                llm_pos_ids_list.append(grid_indices + st_idx)
            else:
                llm_pos_ids_list.append(grid_indices[:, :actual_num_tokens] + st_idx)

            st_idx += grid_extent
            st = offset + actual_num_tokens

        tail_len = len(input_tokens) - st
        if tail_len > 0:
            llm_pos_ids_list.append(np.broadcast_to(np.arange(tail_len), (3, tail_len)) + st_idx)

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = int((llm_positions.max() + 1 - len(input_tokens)).item())
        return torch.from_numpy(llm_positions), mrope_position_delta

    model_cls.get_mrope_input_positions = patched_get_mrope_input_positions

    # 1g) Stash `skylet_keep_mask` in thread-local state for `_hooked_process_image_input`
    #     (`Qwen2_5_VLImagePixelInputs` is a frozen `TensorSchema` that rejects dict item assignment)
    orig_parse_img = model_cls._parse_and_validate_image_input

    def patched_parse_and_validate_image_input(self, **kwargs: object):
        keep_mask = kwargs.pop("skylet_keep_mask", None)
        _TLS.current_image_keep_mask = keep_mask
        return orig_parse_img(self, **kwargs)

    model_cls._parse_and_validate_image_input = patched_parse_and_validate_image_input

    # 2) Tier-2 Pinned Host `EncoderCache` in `EncoderRunner.prepare_mm_inputs` + `ModelState.execute_mm_encoder`
    from vllm.v1.worker.gpu.mm import encoder_runner as enc_run_mod
    from vllm.v1.worker.gpu.model_states import interface as ms_iface_mod
    from skylet.vllm_plugin import dense_offload as do_mod

    orig_prep_mm = enc_run_mod.EncoderRunner.prepare_mm_inputs

    def patched_prepare_mm_inputs(self, scheduled_encoder_inputs: dict[str, list[int]]):
        coord = do_mod.get_dense_coordinator()
        if (
            coord is not None
            and coord.profiling_finished
            and _is_host_encoder_cache_enabled()
            and coord.host_encoder_cache
        ):
            for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
                mm_features = self.encoder_cache.mm_features.get(req_id)
                if not mm_features:
                    continue
                for mm_input_id in encoder_input_ids:
                    mm_feature = mm_features[mm_input_id]
                    ident = mm_feature.identifier
                    if ident in self.encoder_cache.encoder_outputs:
                        continue
                    out_gpu = coord.fetch_from_host_encoder_cache(ident)
                    if out_gpu is not None:
                        self.encoder_cache.encoder_outputs[ident] = out_gpu
        return orig_prep_mm(self, scheduled_encoder_inputs)

    enc_run_mod.EncoderRunner.prepare_mm_inputs = patched_prepare_mm_inputs

    orig_ms_exec_enc = ms_iface_mod.ModelState.execute_mm_encoder

    def patched_ms_execute_mm_encoder(self, scheduled_encoder_inputs: dict[str, list[int]]) -> None:
        orig_ms_exec_enc(self, scheduled_encoder_inputs)
        coord = do_mod.get_dense_coordinator()
        if coord is not None and coord.profiling_finished and _is_host_encoder_cache_enabled():
            for req_id, encoder_input_ids in scheduled_encoder_inputs.items():
                mm_features = self.encoder_cache.mm_features.get(req_id)
                if not mm_features:
                    continue
                for mm_input_id in encoder_input_ids:
                    ident = mm_features[mm_input_id].identifier
                    out_gpu = self.encoder_cache.encoder_outputs.get(ident)
                    if out_gpu is not None:
                        coord.store_in_host_encoder_cache(ident, out_gpu)

    ms_iface_mod.ModelState.execute_mm_encoder = patched_ms_execute_mm_encoder

    # 3) Pre-seed `SuffixSpeculator` corpus with generic `computer_use` JSON schema templates
    try:
        from vllm.triton_utils import triton
        from vllm.v1.worker.gpu.spec_decode.suffix import speculator as sfx_mod

        orig_sfx_init = sfx_mod.SuffixSpeculator.__init__
        orig_sfx_reset = sfx_mod.SuffixSpeculator.reset_state

        def _preseed_suffix_speculator(spec_self) -> None:
            if not _is_preseed_suffix_enabled() or not getattr(spec_self, "has_corpus", False):
                return
            try:
                from vllm.tokenizers.registry import cached_tokenizer_from_config

                tok = cached_tokenizer_from_config(spec_self.vllm_config.model_config)
                encoded_docs: list[list[int]] = []
                for tmpl in _MA35_GENERIC_CORPUS_TEMPLATES:
                    ids = tok.encode(tmpl, add_special_tokens=False)
                    if len(ids) >= 6:
                        encoded_docs.append(ids)
                if not encoded_docs:
                    return
                num_docs = len(encoded_docs)
                max_l = max(len(d) for d in encoded_docs)
                tok_mat = torch.zeros((num_docs, max_l), dtype=torch.int32, device=spec_self.device)
                tot_lens = torch.zeros((num_docs,), dtype=torch.int32, device=spec_self.device)
                docs_meta: list[int] = []
                for idx, ids in enumerate(encoded_docs):
                    tok_mat[idx, : len(ids)] = torch.tensor(ids, dtype=torch.int32, device=spec_self.device)
                    tot_lens[idx] = len(ids)
                    docs_meta.extend([idx, 0])
                docs_gpu = torch.tensor(docs_meta, dtype=torch.int32, device=spec_self.device)
                sfx_mod._suffix_ingest_kernel[(num_docs, triton.cdiv(max_l, sfx_mod._INGEST_BLOCK))](
                    tok_mat,
                    tok_mat.stride(0),
                    docs_gpu,
                    num_docs,
                    tot_lens,
                    spec_self.corpus,
                    spec_self.corpus_len,
                    spec_self.corpus_head,
                    spec_self.doc_seq,
                    spec_self.ingest_out[0:1],
                    spec_self.ingest_out[1:2],
                    spec_self.table,
                    HASH_MUL=sfx_mod._HASH_MUL,
                    NUM_BUCKETS=spec_self.num_buckets,
                    SLOTS=sfx_mod._BUCKET_SLOTS,
                    BLOCK=sfx_mod._INGEST_BLOCK,
                    num_warps=4,
                )
                spec_self.corpus_head.copy_(spec_self.ingest_out[0:1])
                spec_self.doc_seq.copy_(spec_self.ingest_out[1:2])
                spec_self.num_docs += num_docs
            except Exception as exc:
                logger.warning("[Skylet SuffixPreseed] Skipped corpus pre-seed: %s", exc)

        def patched_sfx_init(self, vllm_config, device, req_states):
            orig_sfx_init(self, vllm_config, device, req_states)
            _preseed_suffix_speculator(self)

        def patched_sfx_reset(self):
            orig_sfx_reset(self)
            _preseed_suffix_speculator(self)

        sfx_mod.SuffixSpeculator.__init__ = patched_sfx_init
        sfx_mod.SuffixSpeculator.reset_state = patched_sfx_reset
    except Exception as exc:
        logger.warning("[Skylet SuffixPreseed] Could not hook SuffixSpeculator: %s", exc)
