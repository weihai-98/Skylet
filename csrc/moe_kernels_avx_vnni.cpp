// Skylet AVX-VNNI + AVX2 + FMA + F16C Kernel Unit (`moe_kernels_avx_vnni.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx2 -mfma -mf16c -mbmi2 -mavxvnni`
// Targets: Intel 12th/13th/14th Gen (Alder/Raptor Lake) & Core Ultra Series 1/2 (Meteor/Arrow/Lunar Lake).
// Uses native VEX-encoded 256-bit `_mm256_dpbusd_avx_epi32` (`{vex} vpdpbusd ymm`) for INT4
// and zero-branch algebraic F16C + AVX2 FMA for Native FP8 (0 AVX-512 / ZMM / AMX instructions!).

#include "moe_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet {
namespace {

static inline __m256 bf16x8_to_fp32_vnni(__m128i bf) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
}

static inline float hmax_abs_vnni(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline __m256 fast_exp_neg_vnni(__m256 x) {
    const __m256 min_x = _mm256_set1_ps(-87.3f);
    const __m256 max_x = _mm256_set1_ps(88.3f);
    __m256 nx = _mm256_max_ps(min_x, _mm256_min_ps(max_x, _mm256_sub_ps(_mm256_setzero_ps(), x)));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(nx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, nx));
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

static inline __m256 silu_mul_vnni(__m256 gate, __m256 up) {
    return _mm256_mul_ps(_mm256_div_ps(gate, _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_neg_vnni(gate))), up);
}

static inline void quantize_row_fp32_g128_vnni(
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
        float max_abs = hmax_abs_vnni(vmax);
        dst_scale[g] = max_abs * (1.0f / 127.0f);
        __m256 v_inv = _mm256_set1_ps((max_abs > 1e-10f) ? (127.0f / max_abs) : 0.0f);
        uint8_t* out = dst_u8 + g * 128;
        for (int v = 0; v < 16; v += 2) {
            __m256 q0 = _mm256_round_ps(_mm256_mul_ps(vals[v], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 q1 = _mm256_round_ps(_mm256_mul_ps(vals[v + 1], v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_max_ps(min_q, _mm256_min_ps(max_q, q0))), zp128);
            __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_max_ps(min_q, _mm256_min_ps(max_q, q1))), zp128);
            __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
            __m256i p8 = _mm256_packus_epi16(p16, p16);
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(out + v * 8),
                _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1))
            );
        }
    }
}

template <int ME>
static inline void compute_block_int4_avx_vnni(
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

                i_lo0[m] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(i_lo0[m], x0_l, w0_lo_c0), x0_h, w0_hi_c0);
                i_hi0[m] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(i_hi0[m], x0_l, w0_lo_c1), x0_h, w0_hi_c1);
                i_lo1[m] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(i_lo1[m], x1_l, w1_lo_c0), x1_h, w1_hi_c0);
                i_hi1[m] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(i_hi1[m], x1_l, w1_lo_c1), x1_h, w1_hi_c1);
            }
        }
        __m256 sw_lo = bf16x8_to_fp32_vnni(_mm_load_si128(reinterpret_cast<const __m128i*>(b.scale_bf16)));
        __m256 sw_hi = bf16x8_to_fp32_vnni(_mm_load_si128(reinterpret_cast<const __m128i*>(b.scale_bf16 + 8)));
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

static void avx_vnni_w13_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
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
            if (rem >= 2) {
                const uint8_t* xp[2];
                const float* sxp[2];
                for (int m = 0; m < 2; ++m) {
                    int tok = ws.sorted_tokens[s0 + pos + m];
                    xp[m] = ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize;
                    sxp[m] = ws.x_scale + static_cast<size_t>(tok) * kW13G;
                }
                __m256 gl[2], gh[2], ul[2], uh[2];
                compute_block_int4_avx_vnni<2>(ew.w13_pairs[p][0], kW13G, xp, sxp, gl, gh, ws.use_nta_prefetch);
                compute_block_int4_avx_vnni<2>(ew.w13_pairs[p][1], kW13G, xp, sxp, ul, uh, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos + m) * kInterSize + p * 16;
                    _mm256_storeu_ps(dst, silu_mul_vnni(gl[m], ul[m]));
                    _mm256_storeu_ps(dst + 8, silu_mul_vnni(gh[m], uh[m]));
                }
                pos += 2;
            } else {
                int tok = ws.sorted_tokens[s0 + pos];
                const uint8_t* xp[1] = {ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize};
                const float* sxp[1] = {ws.x_scale + static_cast<size_t>(tok) * kW13G};
                __m256 gl[1], gh[1], ul[1], uh[1];
                compute_block_int4_avx_vnni<1>(ew.w13_pairs[p][0], kW13G, xp, sxp, gl, gh, ws.use_nta_prefetch);
                compute_block_int4_avx_vnni<1>(ew.w13_pairs[p][1], kW13G, xp, sxp, ul, uh, ws.use_nta_prefetch);
                float* dst = ws.mid_f32 + static_cast<size_t>(s0 + pos) * kInterSize + p * 16;
                _mm256_storeu_ps(dst, silu_mul_vnni(gl[0], ul[0]));
                _mm256_storeu_ps(dst + 8, silu_mul_vnni(gh[0], uh[0]));
                pos += 1;
            }
        }
    }
    for (int m = 0; m < count; ++m) {
        size_t sl = static_cast<size_t>(s0 + m);
        quantize_row_fp32_g128_vnni(
            ws.mid_f32 + sl * kInterSize + col_base,
            ws.mid_u8 + sl * kInterStride + col_base,
            ws.mid_scale + sl * kW2G + g128_idx,
            128
        );
    }
}

static void avx_vnni_w2_chunk_int4(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
    const int s0 = ws.expert_offsets[eid];
    const int count = ws.expert_counts[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];

    for (int nb = nb_start; nb < nb_end; ++nb) {
        int pos = 0;
        while (pos < count) {
            const int rem = count - pos;
            if (rem >= 2) {
                const uint8_t* xp[2];
                const float* sxp[2];
                for (int m = 0; m < 2; ++m) {
                    size_t sl = static_cast<size_t>(s0 + pos + m);
                    xp[m] = ws.mid_u8 + sl * kInterStride;
                    sxp[m] = ws.mid_scale + sl * kW2G;
                }
                __m256 al[2], ah[2];
                compute_block_int4_avx_vnni<2>(ew.w2[nb], kW2G, xp, sxp, al, ah, ws.use_nta_prefetch);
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
                compute_block_int4_avx_vnni<1>(ew.w2[nb], kW2G, xp, sxp, al, ah, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm256_storeu_ps(dst, al[0]);
                _mm256_storeu_ps(dst + 8, ah[0]);
                pos += 1;
            }
        }
    }
}

}  // namespace

const KernelVTable& get_avx_vnni_kernels() {
    static KernelVTable tbl = []() {
        KernelVTable base = get_avx2_kernels();
        base.isa_name = "avx_vnni";
        base.w13_chunk_int4 = &avx_vnni_w13_chunk_int4;
        base.w2_chunk_int4 = &avx_vnni_w2_chunk_int4;
        return base;
    }();
    return tbl;
}

}  // namespace skylet
