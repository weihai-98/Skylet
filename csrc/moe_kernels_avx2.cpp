// Skylet AVX2 + FMA + F16C Kernel Unit (`moe_kernels_avx2.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx2 -mfma -mf16c -mbmi2`
// First-class target: AMD Ryzen 5000 Series (Zen 3, e.g. Ryzen 7 5800X) & Intel 10th Gen Comet Lake.
// Zero AVX-512 / AVX-VNNI / AMX instructions!
//
// Features:
// 1) Native FP8 (e4m3fn): Algebraic (E4 bias 7 -> E5 bias 15) x256 isomorphism in YMM registers
//    (zero branches, zero LUT memory loads, 100% bit-exact for +/-0, all 7 subnormals, and all normals!)
//    paired with hardware F16C `_mm256_cvtph_ps` + 4-accumulator `_mm256_fmadd_ps` (and 4-token register
//    tiling for M_e >= 4 prefill!).
// 2) INT4 (g128): Overflow-free `vpmaddubsw` + `vpmaddwd` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`)
//    reading the exact unified VNNI-4 `BlockG128` layout.

#include "moe_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet {
namespace {

static void avx2_init_thread() {}

static inline __m256 bf16x8_to_fp32_avx2(__m128i bf) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
}

static inline float hmax_abs_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline __m128i fp32x8_to_bf16_rne_avx2(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x00007FFF), lsb);
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1
    );
    __m256i p = _mm256_shuffle_epi8(rounded, shuf);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
}

static inline __m256 fast_exp_neg_avx2(__m256 x) {
    const __m256 min_x = _mm256_set1_ps(-87.3f);
    const __m256 max_x = _mm256_set1_ps(88.3f);
    __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), x);
    nx = _mm256_max_ps(min_x, _mm256_min_ps(max_x, nx));

    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, nx);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i exp_i = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exp_i));
}

static inline __m256 silu_mul_avx2(__m256 gate, __m256 up) {
    __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_neg_avx2(gate));
    return _mm256_mul_ps(_mm256_div_ps(gate, denom), up);
}

static inline void quantize_row_fp32_g128_avx2(
    const float* __restrict__ src_f32,
    uint8_t* __restrict__ dst_u8,
    float* __restrict__ dst_scale,
    int K
) {
    const int G = K / 128;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 min_q = _mm256_set1_ps(-127.0f);
    const __m256 max_q = _mm256_set1_ps(127.0f);
    const __m256i zp128 = _mm256_set1_epi32(128);

    for (int g = 0; g < G; ++g) {
        const float* p = src_f32 + g * 128;
        __m256 vals[16];
        __m256 vmax = _mm256_set1_ps(1e-10f);
        for (int v = 0; v < 16; ++v) {
            __m256 f = _mm256_loadu_ps(p + v * 8);
            vals[v] = f;
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(f, sign_mask));
        }
        float max_abs = hmax_abs_avx2(vmax);
        dst_scale[g] = max_abs * (1.0f / 127.0f);
        __m256 v_inv = _mm256_set1_ps((max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f);
        uint8_t* out = dst_u8 + g * 128;

        for (int v = 0; v < 16; v += 2) {
            __m256 q0 = _mm256_round_ps(_mm256_mul_ps(vals[v], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 q1 = _mm256_round_ps(_mm256_mul_ps(vals[v + 1], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_max_ps(min_q, _mm256_min_ps(max_q, q0))), zp128);
            __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_max_ps(min_q, _mm256_min_ps(max_q, q1))), zp128);
            __m256i p16 = _mm256_packus_epi32(i0, i1);
            p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            __m256i p8 = _mm256_packus_epi16(p16, p16);
            __m128i res = _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + v * 8), res);
        }
    }
}

static void avx2_prepare_input_int4(const MoEWorkspacePtrs& ws, int t) {
    const uint16_t* src = ws.hidden_bf16 + static_cast<size_t>(t) * kHiddenSize;
    uint8_t* dst_u8 = ws.x_u8 + static_cast<size_t>(t) * kHiddenSize;
    float* dst_sc = ws.x_scale + static_cast<size_t>(t) * kW13G;

    alignas(32) float row_f32[kHiddenSize];
    for (int c = 0; c < kHiddenSize; c += 8) {
        __m128i bf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + c));
        _mm256_store_ps(row_f32 + c, bf16x8_to_fp32_avx2(bf));
    }
    quantize_row_fp32_g128_avx2(row_f32, dst_u8, dst_sc, kHiddenSize);
}

static void avx2_prepare_input_fp8(const MoEWorkspacePtrs& ws, int t) {
    const uint16_t* src = ws.hidden_bf16 + static_cast<size_t>(t) * kHiddenSize;
    float* dst = ws.x_f32 + static_cast<size_t>(t) * kHiddenSize;
    for (int c = 0; c < kHiddenSize; c += 16) {
        __m128i bf0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + c));
        __m128i bf1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + c + 8));
        _mm256_storeu_ps(dst + c, bf16x8_to_fp32_avx2(bf0));
        _mm256_storeu_ps(dst + c + 8, bf16x8_to_fp32_avx2(bf1));
    }
}

static void avx2_gather_amx_x(const MoEWorkspacePtrs&, int, bool) {}

// Helper: overflow-free AVX2 uint8 x int8 VNNI-4 dot product (`vpmaddubsw` + `vpmaddwd`)
static inline __m256i dpbusd_avx2(__m256i acc, __m256i x_u8, __m256i w_i8, __m256i ones16) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(x_u8, w_i8), ones16));
}

template <int ME>
static inline void compute_block_int4_avx2(
    const BlockG128* __restrict__ blk,
    int G,
    const uint8_t* const* __restrict__ x_rows,
    const float* const* __restrict__ sx_rows,
    __m256 acc_lo[ME],
    __m256 acc_hi[ME],
    bool nta_pf
) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i bias8 = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int m = 0; m < ME; ++m) {
        acc_lo[m] = _mm256_setzero_ps();
        acc_hi[m] = _mm256_setzero_ps();
    }

    for (int g = 0; g < G; ++g) {
        const BlockG128& b = blk[g];
        if (g + 1 < G) {
            const char* pf = reinterpret_cast<const char*>(&blk[g + 1]);
            for (int cl = 0; cl < 1088; cl += 64) {
                if (nta_pf) _mm_prefetch(pf + cl, _MM_HINT_NTA);
                else _mm_prefetch(pf + cl, _MM_HINT_T0);
            }
        }

        __m256i i_lo0[ME], i_hi0[ME], i_lo1[ME], i_hi1[ME];
        for (int m = 0; m < ME; ++m) {
            i_lo0[m] = _mm256_setzero_si256();
            i_hi0[m] = _mm256_setzero_si256();
            i_lo1[m] = _mm256_setzero_si256();
            i_hi1[m] = _mm256_setzero_si256();
        }

        const int off0 = g * 128;
        const int off1 = off0 + 64;
        for (int r = 0; r < 8; ++r) {
            // Columns 0..7 (32 bytes) and columns 8..15 (32 bytes)
            __m256i p0_c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.packed_b0[r]));
            __m256i p0_c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.packed_b0[r] + 32));
            __m256i w0_lo_c0 = _mm256_sub_epi8(_mm256_and_si256(p0_c0, mask0f), bias8);
            __m256i w0_lo_c1 = _mm256_sub_epi8(_mm256_and_si256(p0_c1, mask0f), bias8);
            __m256i w0_hi_c0 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p0_c0, 4), mask0f), bias8);
            __m256i w0_hi_c1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p0_c1, 4), mask0f), bias8);

            __m256i p1_c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.packed_b1[r]));
            __m256i p1_c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.packed_b1[r] + 32));
            __m256i w1_lo_c0 = _mm256_sub_epi8(_mm256_and_si256(p1_c0, mask0f), bias8);
            __m256i w1_lo_c1 = _mm256_sub_epi8(_mm256_and_si256(p1_c1, mask0f), bias8);
            __m256i w1_hi_c0 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p1_c0, 4), mask0f), bias8);
            __m256i w1_hi_c1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p1_c1, 4), mask0f), bias8);

            for (int m = 0; m < ME; ++m) {
                const int32_t* xp0 = reinterpret_cast<const int32_t*>(x_rows[m] + off0);
                const int32_t* xp1 = reinterpret_cast<const int32_t*>(x_rows[m] + off1);
                __m256i x0_l = _mm256_set1_epi32(xp0[r]);
                __m256i x0_h = _mm256_set1_epi32(xp0[r + 8]);
                __m256i x1_l = _mm256_set1_epi32(xp1[r]);
                __m256i x1_h = _mm256_set1_epi32(xp1[r + 8]);

                i_lo0[m] = dpbusd_avx2(dpbusd_avx2(i_lo0[m], x0_l, w0_lo_c0, ones16), x0_h, w0_hi_c0, ones16);
                i_hi0[m] = dpbusd_avx2(dpbusd_avx2(i_hi0[m], x0_l, w0_lo_c1, ones16), x0_h, w0_hi_c1, ones16);
                i_lo1[m] = dpbusd_avx2(dpbusd_avx2(i_lo1[m], x1_l, w1_lo_c0, ones16), x1_h, w1_hi_c0, ones16);
                i_hi1[m] = dpbusd_avx2(dpbusd_avx2(i_hi1[m], x1_l, w1_lo_c1, ones16), x1_h, w1_hi_c1, ones16);
            }
        }

        __m256 sw_lo = bf16x8_to_fp32_avx2(_mm_load_si128(reinterpret_cast<const __m128i*>(b.scale_bf16)));
        __m256 sw_hi = bf16x8_to_fp32_avx2(_mm_load_si128(reinterpret_cast<const __m128i*>(b.scale_bf16 + 8)));
        __m256i zp_lo = _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(b.sum_wq))), 7);
        __m256i zp_hi = _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(b.sum_wq + 8))), 7);

        for (int m = 0; m < ME; ++m) {
            __m256 sx = _mm256_set1_ps(sx_rows[m][g]);
            __m256i c_lo = _mm256_sub_epi32(_mm256_add_epi32(i_lo0[m], i_lo1[m]), zp_lo);
            __m256i c_hi = _mm256_sub_epi32(_mm256_add_epi32(i_hi0[m], i_hi1[m]), zp_hi);
            acc_lo[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c_lo), _mm256_mul_ps(sx, sw_lo), acc_lo[m]);
            acc_hi[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c_hi), _mm256_mul_ps(sx, sw_hi), acc_hi[m]);
        }
    }
}

static void avx2_w13_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const int col_base = g128_idx * 128;

    for (int p = pair_start; p < pair_end; ++p) {
        int pos = 0;
        while (pos < count) {
            const int rem = count - pos;
            if (rem >= 4) {
                const uint8_t* xp[4];
                const float* sxp[4];
                for (int m = 0; m < 4; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize;
                    sxp[m] = ws.x_scale + static_cast<size_t>(tok) * kW13G;
                }
                __m256 gl[4], gh[4], ul[4], uh[4];
                compute_block_int4_avx2<4>(ew.w13_pairs[p][0], kW13G, xp, sxp, gl, gh, ws.use_nta_prefetch);
                compute_block_int4_avx2<4>(ew.w13_pairs[p][1], kW13G, xp, sxp, ul, uh, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16;
                    _mm256_storeu_ps(dst, silu_mul_avx2(gl[m], ul[m]));
                    _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[m], uh[m]));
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
                __m256 gl[2], gh[2], ul[2], uh[2];
                compute_block_int4_avx2<2>(ew.w13_pairs[p][0], kW13G, xp, sxp, gl, gh, ws.use_nta_prefetch);
                compute_block_int4_avx2<2>(ew.w13_pairs[p][1], kW13G, xp, sxp, ul, uh, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16;
                    _mm256_storeu_ps(dst, silu_mul_avx2(gl[m], ul[m]));
                    _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[m], uh[m]));
                }
                pos += 2;
            } else {
                int tok = ws.sorted_tokens[s0 + pos];
                const uint8_t* xp[1] = {ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize};
                const float* sxp[1] = {ws.x_scale + static_cast<size_t>(tok) * kW13G};
                __m256 gl[1], gh[1], ul[1], uh[1];
                compute_block_int4_avx2<1>(ew.w13_pairs[p][0], kW13G, xp, sxp, gl, gh, ws.use_nta_prefetch);
                compute_block_int4_avx2<1>(ew.w13_pairs[p][1], kW13G, xp, sxp, ul, uh, ws.use_nta_prefetch);
                float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos) * kInterSize + p * 16;
                _mm256_storeu_ps(dst, silu_mul_avx2(gl[0], ul[0]));
                _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[0], uh[0]));
                pos += 1;
            }
        }
    }
    for (int m = 0; m < count; ++m) {
        size_t sl = static_cast<size_t>(s0 + m);
        quantize_row_fp32_g128_avx2(
            ws.mid_f32 + sl * kInterSize + col_base,
            ws.mid_u8 + sl * kInterStride + col_base,
            ws.mid_scale + sl * kW2G + g128_idx,
            128
        );
    }
}

static void avx2_w2_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];

    for (int nb = nb_start; nb < nb_end; ++nb) {
        int pos = 0;
        while (pos < count) {
            const int rem = count - pos;
            if (rem >= 4) {
                const uint8_t* xp[4];
                const float* sxp[4];
                for (int m = 0; m < 4; ++m) {
                    size_t sl = static_cast<size_t>(s0 + pos + m);
                    xp[m] = ws.mid_u8 + sl * kInterStride;
                    sxp[m] = ws.mid_scale + sl * kW2G;
                }
                __m256 al[4], ah[4];
                compute_block_int4_avx2<4>(ew.w2[nb], kW2G, xp, sxp, al, ah, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm256_storeu_ps(dst, al[m]);
                    _mm256_storeu_ps(dst + 8, ah[m]);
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
                __m256 al[2], ah[2];
                compute_block_int4_avx2<2>(ew.w2[nb], kW2G, xp, sxp, al, ah, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm256_storeu_ps(dst, al[m]);
                    _mm256_storeu_ps(dst + 8, ah[m]);
                }
                pos += 2;
            } else {
                size_t sl = static_cast<size_t>(s0 + pos);
                const uint8_t* xp[1] = {ws.mid_u8 + sl * kInterStride};
                const float* sxp[1] = {ws.mid_scale + sl * kW2G};
                __m256 al[1], ah[1];
                compute_block_int4_avx2<1>(ew.w2[nb], kW2G, xp, sxp, al, ah, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm256_storeu_ps(dst, al[0]);
                _mm256_storeu_ps(dst + 8, ah[0]);
                pos += 1;
            }
        }
    }
}

// ============================================================================
// Native FP8 (e4m3fn) Zero-Branch Algebraic F16C + AVX2 FMA Kernels
// ============================================================================
template <int ME>
static inline void compute_block_fp8_avx2(
    const BlockFP8G128* __restrict__ blk,
    const float* __restrict__ scales_g, // [G] exact float32 block scales
    int G,
    const float* const* __restrict__ x_rows, // [ME] -> [G * 128] FP32
    __m256 acc_lo[ME],
    __m256 acc_hi[ME],
    bool nta_pf
) {
    const __m256i m8000 = _mm256_set1_epi16(static_cast<short>(0x8000));
    const __m256i m3f80 = _mm256_set1_epi16(0x3F80);

    for (int m = 0; m < ME; ++m) {
        acc_lo[m] = _mm256_setzero_ps();
        acc_hi[m] = _mm256_setzero_ps();
    }

    for (int g = 0; g < G; ++g) {
        const BlockFP8G128& b = blk[g];
        if (g + 1 < G) {
            const char* pf = reinterpret_cast<const char*>(&blk[g + 1]);
            for (int cl = 0; cl < 2048; cl += 64) {
                if (nta_pf) _mm_prefetch(pf + cl, _MM_HINT_NTA);
                else _mm_prefetch(pf + cl, _MM_HINT_T0);
            }
        }

        __m256 glo[ME], ghi[ME];
        for (int m = 0; m < ME; ++m) {
            glo[m] = _mm256_setzero_ps();
            ghi[m] = _mm256_setzero_ps();
        }

        const int k_base = g * 128;
        for (int kp = 0; kp < 64; ++kp) {
            // 32 bytes: 16 uint16 lanes where lane c holds [w_even_k (low byte), w_odd_k (high byte)]
            __m256i u16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.vnni2[kp]));
            __m256i fp16_e = _mm256_or_si256(
                _mm256_and_si256(_mm256_slli_epi16(u16, 8), m8000),
                _mm256_and_si256(_mm256_slli_epi16(u16, 7), m3f80)
            );
            __m256i fp16_o = _mm256_or_si256(
                _mm256_and_si256(u16, m8000),
                _mm256_and_si256(_mm256_srli_epi16(u16, 1), m3f80)
            );

            __m256 we_lo = _mm256_cvtph_ps(_mm256_castsi256_si128(fp16_e));
            __m256 we_hi = _mm256_cvtph_ps(_mm256_extracti128_si256(fp16_e, 1));
            __m256 wo_lo = _mm256_cvtph_ps(_mm256_castsi256_si128(fp16_o));
            __m256 wo_hi = _mm256_cvtph_ps(_mm256_extracti128_si256(fp16_o, 1));

            const int k0 = k_base + 2 * kp;
            for (int m = 0; m < ME; ++m) {
                __m256 xe = _mm256_broadcast_ss(x_rows[m] + k0);
                __m256 xo = _mm256_broadcast_ss(x_rows[m] + k0 + 1);
                glo[m] = _mm256_fmadd_ps(wo_lo, xo, _mm256_fmadd_ps(we_lo, xe, glo[m]));
                ghi[m] = _mm256_fmadd_ps(wo_hi, xo, _mm256_fmadd_ps(we_hi, xe, ghi[m]));
            }
        }

        // Fold the 2^8 = 256.0f exponent bias factor directly into the single per-128-K scalar scale!
        __m256 v_sw = _mm256_set1_ps(scales_g[g] * 256.0f);
        for (int m = 0; m < ME; ++m) {
            acc_lo[m] = _mm256_fmadd_ps(glo[m], v_sw, acc_lo[m]);
            acc_hi[m] = _mm256_fmadd_ps(ghi[m], v_sw, acc_hi[m]);
        }
    }
}

static void avx2_w13_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const float* sc_gate = ew.scale_gate[g128_idx];
    const float* sc_up = ew.scale_up[g128_idx];

    for (int p = pair_start; p < pair_end; ++p) {
        int pos = 0;
        while (pos < count) {
            const int rem = count - pos;
            if (rem >= 4) {
                const float* xp[4];
                for (int m = 0; m < 4; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_f32 + static_cast<size_t>(tok) * kHiddenSize;
                }
                __m256 gl[4], gh[4], ul[4], uh[4];
                compute_block_fp8_avx2<4>(ew.w13_pairs[p][0], sc_gate, kW13G, xp, gl, gh, ws.use_nta_prefetch);
                compute_block_fp8_avx2<4>(ew.w13_pairs[p][1], sc_up, kW13G, xp, ul, uh, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16;
                    _mm256_storeu_ps(dst, silu_mul_avx2(gl[m], ul[m]));
                    _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[m], uh[m]));
                }
                pos += 4;
            } else if (rem >= 2) {
                const float* xp[2];
                for (int m = 0; m < 2; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_f32 + static_cast<size_t>(tok) * kHiddenSize;
                }
                __m256 gl[2], gh[2], ul[2], uh[2];
                compute_block_fp8_avx2<2>(ew.w13_pairs[p][0], sc_gate, kW13G, xp, gl, gh, ws.use_nta_prefetch);
                compute_block_fp8_avx2<2>(ew.w13_pairs[p][1], sc_up, kW13G, xp, ul, uh, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16;
                    _mm256_storeu_ps(dst, silu_mul_avx2(gl[m], ul[m]));
                    _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[m], uh[m]));
                }
                pos += 2;
            } else {
                int tok = ws.sorted_tokens[s0 + pos];
                const float* xp[1] = {ws.x_f32 + static_cast<size_t>(tok) * kHiddenSize};
                __m256 gl[1], gh[1], ul[1], uh[1];
                compute_block_fp8_avx2<1>(ew.w13_pairs[p][0], sc_gate, kW13G, xp, gl, gh, ws.use_nta_prefetch);
                compute_block_fp8_avx2<1>(ew.w13_pairs[p][1], sc_up, kW13G, xp, ul, uh, ws.use_nta_prefetch);
                float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos) * kInterSize + p * 16;
                _mm256_storeu_ps(dst, silu_mul_avx2(gl[0], ul[0]));
                _mm256_storeu_ps(dst + 8, silu_mul_avx2(gh[0], uh[0]));
                pos += 1;
            }
        }
    }
}

static void avx2_w2_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];

    for (int nb = nb_start; nb < nb_end; ++nb) {
        const float* sc_d = ew.scale_down[nb >> 3];
        int pos = 0;
        while (pos < count) {
            const int rem = count - pos;
            if (rem >= 4) {
                const float* xp[4];
                for (int m = 0; m < 4; ++m) {
                    xp[m] = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize;
                }
                __m256 al[4], ah[4];
                compute_block_fp8_avx2<4>(ew.w2[nb], sc_d, kW2G, xp, al, ah, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm256_storeu_ps(dst, al[m]);
                    _mm256_storeu_ps(dst + 8, ah[m]);
                }
                pos += 4;
            } else if (rem >= 2) {
                const float* xp[2];
                for (int m = 0; m < 2; ++m) {
                    xp[m] = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize;
                }
                __m256 al[2], ah[2];
                compute_block_fp8_avx2<2>(ew.w2[nb], sc_d, kW2G, xp, al, ah, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm256_storeu_ps(dst, al[m]);
                    _mm256_storeu_ps(dst + 8, ah[m]);
                }
                pos += 2;
            } else {
                size_t sl = static_cast<size_t>(s0 + pos);
                const float* xp[1] = {ws.mid_f32 + sl * kInterSize};
                __m256 al[1], ah[1];
                compute_block_fp8_avx2<1>(ew.w2[nb], sc_d, kW2G, xp, al, ah, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm256_storeu_ps(dst, al[0]);
                _mm256_storeu_ps(dst + 8, ah[0]);
                pos += 1;
            }
        }
    }
}

static void avx2_reduce_chunk(const MoEWorkspacePtrs& ws, int t, int col0, int col1) {
    const int base_s = t * ws.topk;
    uint16_t* dst_bf16 = ws.out_bf16 + static_cast<size_t>(t) * kHiddenSize;

    for (int c = col0; c < col1; c += 16) {
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        for (int k = 0; k < ws.topk; ++k) {
            int sorted_idx = ws.slot_to_sorted[base_s + k];
            if (sorted_idx < 0) continue;
            __m256 w = _mm256_set1_ps(ws.topk_w[base_s + k]);
            const float* src = ws.slot_out_f32 + static_cast<size_t>(sorted_idx) * kHiddenSize + c;
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(src), w, sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 8), w, sum1);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bf16 + c), fp32x8_to_bf16_rne_avx2(sum0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bf16 + c + 8), fp32x8_to_bf16_rne_avx2(sum1));
    }
}

static const KernelVTable kAvx2Table = {
    "avx2",
    &avx2_init_thread,
    &avx2_prepare_input_int4,
    &avx2_prepare_input_fp8,
    &avx2_gather_amx_x,
    &avx2_w13_chunk_int4,
    &avx2_w2_chunk_int4,
    &avx2_w13_chunk_fp8,
    &avx2_w2_chunk_fp8,
    &avx2_reduce_chunk,
};

}  // namespace

const KernelVTable& get_avx2_kernels() {
    return kAvx2Table;
}

}  // namespace skylet
