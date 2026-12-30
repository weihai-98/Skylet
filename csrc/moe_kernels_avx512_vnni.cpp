// Skylet AVX-512 VNNI (without AVX512-BF16) Kernel Unit (`moe_kernels_avx512_vnni.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mf16c -mbmi2`
// Targets: Intel 10th Gen Ice Lake & Intel 11th Gen Rocket Lake / Tiger Lake (which support
// 512-bit AVX-512 VNNI `_mm512_dpbusd_epi32` and `_mm512_cvtph_ps`, WITHOUT `AVX-512 BF16`!).
// Zero `vdpbf16ps` / `vcvtne2ps2bf16` / `AMX` instructions!

#include "moe_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet {
namespace {

static void avx512_vnni_init_thread() {}
static void avx512_vnni_gather_amx_x(const MoEWorkspacePtrs&, int, bool) {}

static inline __m512 fast_exp_neg_512(__m512 x) {
    const __m512 min_x = _mm512_set1_ps(-88.0f);
    const __m512 max_x = _mm512_set1_ps(88.0f);
    __m512 nx = _mm512_max_ps(min_x, _mm512_min_ps(max_x, _mm512_sub_ps(_mm512_setzero_ps(), x)));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, nx));
    __m512 p = _mm512_set1_ps(1.3888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000000e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, fx);
}

static inline __m512 silu_mul_512(__m512 gate, __m512 up) {
    return _mm512_mul_ps(_mm512_div_ps(gate, _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_neg_512(gate))), up);
}

static inline __m256i fp32x16_to_bf16_rne_512(__m512 v) {
    __m512i bits = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)), 16);
    return _mm512_cvtepi32_epi16(rounded);
}

static inline void quantize_row_bf16_g128_512(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_u8,
    float* __restrict__ dst_scale,
    int K
) {
    const int G = K / 128;
    const __m512 eps = _mm512_set1_ps(1e-10f);
    const __m512 min_q = _mm512_set1_ps(-127.0f);
    const __m512 max_q = _mm512_set1_ps(127.0f);
    const __m512i zp128 = _mm512_set1_epi32(128);

    for (int g = 0; g < G; ++g) {
        const uint16_t* p = src_bf16 + g * 128;
        __m512 vals[8];
        __m512 vmax = eps;
        for (int v = 0; v < 8; ++v) {
            __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + v * 16));
            __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
            vals[v] = f;
            vmax = _mm512_max_ps(vmax, _mm512_abs_ps(f));
        }
        float max_abs = _mm512_reduce_max_ps(vmax);
        dst_scale[g] = max_abs * (1.0f / 127.0f);
        __m512 v_inv = _mm512_set1_ps((max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f);
        uint8_t* out = dst_u8 + g * 128;
        for (int v = 0; v < 8; ++v) {
            __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(vals[v], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qf = _mm512_max_ps(min_q, _mm512_min_ps(max_q, qf));
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), zp128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + v * 16), _mm512_cvtusepi32_epi8(qi));
        }
    }
}

static inline void quantize_row_fp32_g128_512(
    const float* __restrict__ src_f32,
    uint8_t* __restrict__ dst_u8,
    float* __restrict__ dst_scale,
    int K
) {
    const int G = K / 128;
    const __m512 eps = _mm512_set1_ps(1e-10f);
    const __m512 min_q = _mm512_set1_ps(-127.0f);
    const __m512 max_q = _mm512_set1_ps(127.0f);
    const __m512i zp128 = _mm512_set1_epi32(128);

    for (int g = 0; g < G; ++g) {
        const float* p = src_f32 + g * 128;
        __m512 vals[8];
        __m512 vmax = eps;
        for (int v = 0; v < 8; ++v) {
            __m512 f = _mm512_loadu_ps(p + v * 16);
            vals[v] = f;
            vmax = _mm512_max_ps(vmax, _mm512_abs_ps(f));
        }
        float max_abs = _mm512_reduce_max_ps(vmax);
        dst_scale[g] = max_abs * (1.0f / 127.0f);
        __m512 v_inv = _mm512_set1_ps((max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f);
        uint8_t* out = dst_u8 + g * 128;
        for (int v = 0; v < 8; ++v) {
            __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(vals[v], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qf = _mm512_max_ps(min_q, _mm512_min_ps(max_q, qf));
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), zp128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + v * 16), _mm512_cvtusepi32_epi8(qi));
        }
    }
}

static void avx512_vnni_prepare_input_int4(const MoEWorkspacePtrs& ws, int t) {
    quantize_row_bf16_g128_512(
        ws.hidden_bf16 + static_cast<size_t>(t) * kHiddenSize,
        ws.x_u8 + static_cast<size_t>(t) * kHiddenSize,
        ws.x_scale + static_cast<size_t>(t) * kW13G,
        kHiddenSize
    );
}

static void avx512_vnni_prepare_input_fp8(const MoEWorkspacePtrs& ws, int t) {
    const uint16_t* src = ws.hidden_bf16 + static_cast<size_t>(t) * kHiddenSize;
    float* dst = ws.x_f32 + static_cast<size_t>(t) * kHiddenSize;
    for (int c = 0; c < kHiddenSize; c += 16) {
        __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c));
        __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
        _mm512_storeu_ps(dst + c, f);
    }
}

template <int ME>
static inline void compute_pair_vnni512(
    const BlockG128* __restrict__ blk_a,
    const BlockG128* __restrict__ blk_b,
    int G,
    const uint8_t* const* __restrict__ x_rows,
    const float* const* __restrict__ sx_rows,
    __m512 acc_fa[ME],
    __m512 acc_fb[ME],
    bool nta_pf
) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i bias8 = _mm512_set1_epi8(8);

    for (int m = 0; m < ME; ++m) {
        acc_fa[m] = _mm512_setzero_ps();
        acc_fb[m] = _mm512_setzero_ps();
    }

    for (int g = 0; g < G; ++g) {
        const BlockG128& ba = blk_a[g];
        const BlockG128& bb = blk_b[g];
        if (g + 1 < G) {
            const char* pfa = reinterpret_cast<const char*>(&blk_a[g + 1]);
            const char* pfb = reinterpret_cast<const char*>(&blk_b[g + 1]);
            for (int cl = 0; cl < 1088; cl += 64) {
                if (nta_pf) {
                    _mm_prefetch(pfa + cl, _MM_HINT_NTA);
                    _mm_prefetch(pfb + cl, _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pfa + cl, _MM_HINT_T0);
                    _mm_prefetch(pfb + cl, _MM_HINT_T0);
                }
            }
        }
        __m512i acc_a0[ME], acc_a1[ME], acc_b0[ME], acc_b1[ME];
        for (int m = 0; m < ME; ++m) {
            acc_a0[m] = _mm512_setzero_si512();
            acc_a1[m] = _mm512_setzero_si512();
            acc_b0[m] = _mm512_setzero_si512();
            acc_b1[m] = _mm512_setzero_si512();
        }
        const int off0 = g * 128;
        const int off1 = off0 + 64;
        for (int r = 0; r < 8; ++r) {
            __m512i pa0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(ba.packed_b0[r]));
            __m512i pb0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(bb.packed_b0[r]));
            __m512i loa0 = _mm512_sub_epi8(_mm512_and_si512(pa0, mask0f), bias8);
            __m512i lob0 = _mm512_sub_epi8(_mm512_and_si512(pb0, mask0f), bias8);
            __m512i hia0 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(pa0, 4), mask0f), bias8);
            __m512i hib0 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(pb0, 4), mask0f), bias8);

            __m512i pa1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(ba.packed_b1[r]));
            __m512i pb1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(bb.packed_b1[r]));
            __m512i loa1 = _mm512_sub_epi8(_mm512_and_si512(pa1, mask0f), bias8);
            __m512i lob1 = _mm512_sub_epi8(_mm512_and_si512(pb1, mask0f), bias8);
            __m512i hia1 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(pa1, 4), mask0f), bias8);
            __m512i hib1 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(pb1, 4), mask0f), bias8);

            for (int m = 0; m < ME; ++m) {
                const int32_t* xp0 = reinterpret_cast<const int32_t*>(x_rows[m] + off0);
                const int32_t* xp1 = reinterpret_cast<const int32_t*>(x_rows[m] + off1);
                __m512i x0_lo = _mm512_set1_epi32(xp0[r]);
                __m512i x1_lo = _mm512_set1_epi32(xp1[r]);
                acc_a0[m] = _mm512_dpbusd_epi32(acc_a0[m], x0_lo, loa0);
                acc_b0[m] = _mm512_dpbusd_epi32(acc_b0[m], x0_lo, lob0);
                acc_a1[m] = _mm512_dpbusd_epi32(acc_a1[m], x1_lo, loa1);
                acc_b1[m] = _mm512_dpbusd_epi32(acc_b1[m], x1_lo, lob1);

                __m512i x0_hi = _mm512_set1_epi32(xp0[r + 8]);
                __m512i x1_hi = _mm512_set1_epi32(xp1[r + 8]);
                acc_a0[m] = _mm512_dpbusd_epi32(acc_a0[m], x0_hi, hia0);
                acc_b0[m] = _mm512_dpbusd_epi32(acc_b0[m], x0_hi, hib0);
                acc_a1[m] = _mm512_dpbusd_epi32(acc_a1[m], x1_hi, hia1);
                acc_b1[m] = _mm512_dpbusd_epi32(acc_b1[m], x1_hi, hib1);
            }
        }
        __m512 sw_a = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.scale_bf16))), 16));
        __m512i zp_a = _mm512_slli_epi32(
            _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.sum_wq))), 7);
        __m512 sw_b = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.scale_bf16))), 16));
        __m512i zp_b = _mm512_slli_epi32(
            _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.sum_wq))), 7);

        for (int m = 0; m < ME; ++m) {
            __m512 sx = _mm512_set1_ps(sx_rows[m][g]);
            __m512i ca = _mm512_sub_epi32(_mm512_add_epi32(acc_a0[m], acc_a1[m]), zp_a);
            __m512i cb = _mm512_sub_epi32(_mm512_add_epi32(acc_b0[m], acc_b1[m]), zp_b);
            acc_fa[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ca), _mm512_mul_ps(sx, sw_a), acc_fa[m]);
            acc_fb[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(cb), _mm512_mul_ps(sx, sw_b), acc_fb[m]);
        }
    }
}

static void avx512_vnni_w13_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const int col_base = g128_idx * 128;

    for (int p = pair_start; p < pair_end; ++p) {
        int pos = 0;
        while (pos < count) {
            int rem = count - pos;
            if (rem >= 4) {
                const uint8_t* xp[4];
                const float* sxp[4];
                for (int m = 0; m < 4; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize;
                    sxp[m] = ws.x_scale + static_cast<size_t>(tok) * kW13G;
                }
                __m512 g[4], u[4];
                compute_pair_vnni512<4>(ew.w13_pairs[p][0], ew.w13_pairs[p][1], kW13G, xp, sxp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16, silu_mul_512(g[m], u[m]));
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint8_t* xp[2];
                const float* sxp[2];
                for (int m = 0; m < 2; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize;
                    sxp[m] = ws.x_scale + static_cast<size_t>(tok) * kW13G;
                }
                __m512 g[2], u[2];
                compute_pair_vnni512<2>(ew.w13_pairs[p][0], ew.w13_pairs[p][1], kW13G, xp, sxp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16, silu_mul_512(g[m], u[m]));
                }
                pos += 2;
            } else {
                int tok = ws.sorted_tokens[s0 + pos];
                const uint8_t* xp[1] = {ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize};
                const float* sxp[1] = {ws.x_scale + static_cast<size_t>(tok) * kW13G};
                __m512 g[1], u[1];
                compute_pair_vnni512<1>(ew.w13_pairs[p][0], ew.w13_pairs[p][1], kW13G, xp, sxp, g, u, ws.use_nta_prefetch);
                _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos) * kInterSize + p * 16, silu_mul_512(g[0], u[0]));
                pos += 1;
            }
        }
    }
    for (int m = 0; m < count; ++m) {
        size_t sl = static_cast<size_t>(s0 + m);
        quantize_row_fp32_g128_512(
            ws.mid_f32 + sl * kInterSize + col_base,
            ws.mid_u8 + sl * kInterStride + col_base,
            ws.mid_scale + sl * kW2G + g128_idx,
            128
        );
    }
}

static void avx512_vnni_w2_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];

    for (int nb = nb_start; nb < nb_end; nb += 2) {
        int pos = 0;
        while (pos < count) {
            int rem = count - pos;
            if (rem >= 4) {
                const uint8_t* xp[4];
                const float* sxp[4];
                for (int m = 0; m < 4; ++m) {
                    size_t sl = static_cast<size_t>(s0 + pos + m);
                    xp[m] = ws.mid_u8 + sl * kInterStride;
                    sxp[m] = ws.mid_scale + sl * kW2G;
                }
                __m512 a0[4], a1[4];
                compute_pair_vnni512<4>(ew.w2[nb], ew.w2[nb + 1], kW2G, xp, sxp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint8_t* xp[2];
                const float* sxp[2];
                for (int m = 0; m < 2; ++m) {
                    size_t sl = static_cast<size_t>(s0 + pos + m);
                    xp[m] = ws.mid_u8 + sl * kInterStride;
                    sxp[m] = ws.mid_scale + sl * kW2G;
                }
                __m512 a0[2], a1[2];
                compute_pair_vnni512<2>(ew.w2[nb], ew.w2[nb + 1], kW2G, xp, sxp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 2;
            } else {
                size_t sl = static_cast<size_t>(s0 + pos);
                const uint8_t* xp[1] = {ws.mid_u8 + sl * kInterStride};
                const float* sxp[1] = {ws.mid_scale + sl * kW2G};
                __m512 a0[1], a1[1];
                compute_pair_vnni512<1>(ew.w2[nb], ew.w2[nb + 1], kW2G, xp, sxp, a0, a1, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm512_storeu_ps(dst, a0[0]);
                _mm512_storeu_ps(dst + 16, a1[0]);
                pos += 1;
            }
        }
    }
}

// 512-bit Native FP8 (e4m3fn -> FP16 x256 isomorphism -> _mm512_cvtph_ps -> _mm512_fmadd_ps)
template <int ME>
static inline void compute_pair_fp8_512f(
    const BlockFP8G128* __restrict__ blk_a,
    const float* __restrict__ sc_a,
    const BlockFP8G128* __restrict__ blk_b,
    const float* __restrict__ sc_b,
    int G,
    const float* const* __restrict__ x_rows,
    __m512 acc_a[ME],
    __m512 acc_b[ME],
    bool nta_pf
) {
    const __m256i m8000 = _mm256_set1_epi16(static_cast<short>(0x8000));
    const __m256i m3f80 = _mm256_set1_epi16(0x3F80);

    for (int m = 0; m < ME; ++m) {
        acc_a[m] = _mm512_setzero_ps();
        acc_b[m] = _mm512_setzero_ps();
    }

    for (int g = 0; g < G; ++g) {
        const BlockFP8G128& ba = blk_a[g];
        const BlockFP8G128& bb = blk_b[g];
        if (g + 1 < G) {
            const char* pfa = reinterpret_cast<const char*>(&blk_a[g + 1]);
            const char* pfb = reinterpret_cast<const char*>(&blk_b[g + 1]);
            for (int cl = 0; cl < 2048; cl += 64) {
                if (nta_pf) {
                    _mm_prefetch(pfa + cl, _MM_HINT_NTA);
                    _mm_prefetch(pfb + cl, _MM_HINT_NTA);
                } else {
                    _mm_prefetch(pfa + cl, _MM_HINT_T0);
                    _mm_prefetch(pfb + cl, _MM_HINT_T0);
                }
            }
        }
        __m512 ga[ME], gb[ME];
        for (int m = 0; m < ME; ++m) {
            ga[m] = _mm512_setzero_ps();
            gb[m] = _mm512_setzero_ps();
        }
        const int k_base = g * 128;
        for (int kp = 0; kp < 64; ++kp) {
            __m256i ua = _mm256_load_si256(reinterpret_cast<const __m256i*>(ba.vnni2[kp]));
            __m256i ub = _mm256_load_si256(reinterpret_cast<const __m256i*>(bb.vnni2[kp]));

            __m256i fa_e = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(ua, 8), m8000),
                                           _mm256_and_si256(_mm256_slli_epi16(ua, 7), m3f80));
            __m256i fa_o = _mm256_or_si256(_mm256_and_si256(ua, m8000),
                                           _mm256_and_si256(_mm256_srli_epi16(ua, 1), m3f80));
            __m256i fb_e = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(ub, 8), m8000),
                                           _mm256_and_si256(_mm256_slli_epi16(ub, 7), m3f80));
            __m256i fb_o = _mm256_or_si256(_mm256_and_si256(ub, m8000),
                                           _mm256_and_si256(_mm256_srli_epi16(ub, 1), m3f80));

            __m512 wa_e = _mm512_cvtph_ps(fa_e);
            __m512 wa_o = _mm512_cvtph_ps(fa_o);
            __m512 wb_e = _mm512_cvtph_ps(fb_e);
            __m512 wb_o = _mm512_cvtph_ps(fb_o);

            const int k0 = k_base + 2 * kp;
            for (int m = 0; m < ME; ++m) {
                __m512 xe = _mm512_set1_ps(x_rows[m][k0]);
                __m512 xo = _mm512_set1_ps(x_rows[m][k0 + 1]);
                ga[m] = _mm512_fmadd_ps(wa_o, xo, _mm512_fmadd_ps(wa_e, xe, ga[m]));
                gb[m] = _mm512_fmadd_ps(wb_o, xo, _mm512_fmadd_ps(wb_e, xe, gb[m]));
            }
        }
        __m512 swa = _mm512_set1_ps(sc_a[g] * 256.0f);
        __m512 swb = _mm512_set1_ps(sc_b[g] * 256.0f);
        for (int m = 0; m < ME; ++m) {
            acc_a[m] = _mm512_fmadd_ps(ga[m], swa, acc_a[m]);
            acc_b[m] = _mm512_fmadd_ps(gb[m], swb, acc_b[m]);
        }
    }
}

static void avx512_vnni_w13_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const float* sc_g = ew.scale_gate[g128_idx];
    const float* sc_u = ew.scale_up[g128_idx];

    for (int p = pair_start; p < pair_end; ++p) {
        int pos = 0;
        while (pos < count) {
            int rem = count - pos;
            if (rem >= 4) {
                const float* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = ws.x_f32 + static_cast<size_t>(ws.sorted_tokens[s0 + pos + m]) * kHiddenSize;
                __m512 g[4], u[4];
                compute_pair_fp8_512f<4>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16, silu_mul_512(g[m], u[m]));
                }
                pos += 4;
            } else if (rem >= 2) {
                const float* xp[2];
                for (int m = 0; m < 2; ++m) xp[m] = ws.x_f32 + static_cast<size_t>(ws.sorted_tokens[s0 + pos + m]) * kHiddenSize;
                __m512 g[2], u[2];
                compute_pair_fp8_512f<2>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16, silu_mul_512(g[m], u[m]));
                }
                pos += 2;
            } else {
                const float* xp[1] = {ws.x_f32 + static_cast<size_t>(ws.sorted_tokens[s0 + pos]) * kHiddenSize};
                __m512 g[1], u[1];
                compute_pair_fp8_512f<1>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + pos) * kInterSize + p * 16, silu_mul_512(g[0], u[0]));
                pos += 1;
            }
        }
    }
}

static void avx512_vnni_w2_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];

    for (int nb = nb_start; nb < nb_end; nb += 2) {
        const float* sc_d0 = ew.scale_down[nb >> 3];
        const float* sc_d1 = ew.scale_down[(nb + 1) >> 3];
        int pos = 0;
        while (pos < count) {
            int rem = count - pos;
            if (rem >= 4) {
                const float* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize;
                __m512 a0[4], a1[4];
                compute_pair_fp8_512f<4>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 4;
            } else if (rem >= 2) {
                const float* xp[2];
                for (int m = 0; m < 2; ++m) xp[m] = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize;
                __m512 a0[2], a1[2];
                compute_pair_fp8_512f<2>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 2;
            } else {
                size_t sl = static_cast<size_t>(s0 + pos);
                const float* xp[1] = {ws.mid_f32 + sl * kInterSize};
                __m512 a0[1], a1[1];
                compute_pair_fp8_512f<1>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm512_storeu_ps(dst, a0[0]);
                _mm512_storeu_ps(dst + 16, a1[0]);
                pos += 1;
            }
        }
    }
}

static void avx512_vnni_reduce_chunk(const MoEWorkspacePtrs& ws, int t, int col0, int col1) {
    const int base_s = t * ws.topk;
    uint16_t* dst_bf16 = ws.out_bf16 + static_cast<size_t>(t) * kHiddenSize;

    for (int c = col0; c < col1; c += 32) {
        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        for (int k = 0; k < ws.topk; ++k) {
            int sorted_idx = ws.slot_to_sorted[base_s + k];
            if (sorted_idx < 0) continue;
            __m512 w = _mm512_set1_ps(ws.topk_w[base_s + k]);
            const float* src = ws.slot_out_f32 + static_cast<size_t>(sorted_idx) * kHiddenSize + c;
            sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(src), w, sum0);
            sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(src + 16), w, sum1);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + c), fp32x16_to_bf16_rne_512(sum0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + c + 16), fp32x16_to_bf16_rne_512(sum1));
    }
}

static const KernelVTable kAvx512VnniTable = {
    "avx512_vnni",
    &avx512_vnni_init_thread,
    &avx512_vnni_prepare_input_int4,
    &avx512_vnni_prepare_input_fp8,
    &avx512_vnni_gather_amx_x,
    &avx512_vnni_w13_chunk_int4,
    &avx512_vnni_w2_chunk_int4,
    &avx512_vnni_w13_chunk_fp8,
    &avx512_vnni_w2_chunk_fp8,
    &avx512_vnni_reduce_chunk,
};

}  // namespace

const KernelVTable& get_avx512_vnni_kernels() {
    return kAvx512VnniTable;
}

}  // namespace skylet
