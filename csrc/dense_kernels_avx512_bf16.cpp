// Skylet AVX-512 BF16 Dense FP8 Kernel Unit (`dense_kernels_avx512_bf16.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512bf16 -mfma -mf16c -mbmi2`
//
// Zero-Error Native FP8 (`e4m3fn`):
//   6-instruction branchless ZMM unpack `32 x e4m3fn -> 32 x exact IEEE BF16`
//   driving 4-accumulator hardware `_mm512_dpbf16_ps` (`vdpbf16ps`) with per-channel FP32 scale!

#include "dense_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet_dense {
namespace {

static void avx512_bf16_init_thread() {}

static void avx512_bf16_tile_nop(const uint16_t*, uint16_t*, int, int, int, int) {}

static inline __m512 fast_exp_neg_zmm(__m512 x) {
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

static inline __m512 silu_mul_zmm(__m512 gate, __m512 up) {
    return _mm512_mul_ps(_mm512_div_ps(gate, _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_neg_zmm(gate))), up);
}

static inline __m512bh cvt_e4m3x32_to_bf16_zmm(__m256i raw32, __m512i sub_lut) {
    __m512i u16 = _mm512_cvtepu8_epi16(raw32);
    __m512i sign = _mm512_slli_epi16(_mm512_and_si512(u16, _mm512_set1_epi16(0x0080)), 8);
    __m512i mag7 = _mm512_and_si512(u16, _mm512_set1_epi16(0x007F));
    __m512i norm = _mm512_add_epi16(_mm512_slli_epi16(mag7, 4), _mm512_set1_epi16(0x3C00));
    __mmask32 is_sub = _mm512_testn_epi16_mask(mag7, _mm512_set1_epi16(0x0078));
    __m512i sub = _mm512_permutexvar_epi16(mag7, sub_lut);
    __m512i bf = _mm512_or_si512(sign, _mm512_mask_mov_epi16(norm, is_sub, sub));
    return (__m512bh)(bf);
}

static inline __m512i make_e4m3_subnorm_lut() {
    alignas(64) static constexpr uint16_t kLut[32] = {
        0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    return _mm512_load_si512(reinterpret_cast<const __m512i*>(kLut));
}

template <int ME>
static inline void compute_pair_fp8_dpbf16_perchannel(
    const DenseBlockFP8G128* __restrict__ blk_a,
    __m512 sw_a,
    const DenseBlockFP8G128* __restrict__ blk_b,
    __m512 sw_b,
    int G,
    const uint16_t* const* __restrict__ x_rows,
    __m512 out_a[ME],
    __m512 out_b[ME],
    bool nta_pf
) {
    const __m512i sub_lut = make_e4m3_subnorm_lut();
    __m512 ga0[ME], ga1[ME], gb0[ME], gb1[ME];
    for (int m = 0; m < ME; ++m) {
        ga0[m] = _mm512_setzero_ps();
        ga1[m] = _mm512_setzero_ps();
        gb0[m] = _mm512_setzero_ps();
        gb1[m] = _mm512_setzero_ps();
    }

    for (int g = 0; g < G; ++g) {
        const DenseBlockFP8G128& ba = blk_a[g];
        const DenseBlockFP8G128& bb = blk_b[g];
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
        const int pair_off = g * 64;
        for (int kp = 0; kp < 64; kp += 2) {
            __m512bh wa0 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.vnni2[kp])), sub_lut);
            __m512bh wb0 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.vnni2[kp])), sub_lut);
            __m512bh wa1 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.vnni2[kp + 1])), sub_lut);
            __m512bh wb1 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.vnni2[kp + 1])), sub_lut);
            for (int m = 0; m < ME; ++m) {
                const int32_t* xp = reinterpret_cast<const int32_t*>(x_rows[m]) + pair_off;
                __m512bh x0 = (__m512bh)(_mm512_set1_epi32(xp[kp]));
                __m512bh x1 = (__m512bh)(_mm512_set1_epi32(xp[kp + 1]));
                ga0[m] = _mm512_dpbf16_ps(ga0[m], x0, wa0);
                gb0[m] = _mm512_dpbf16_ps(gb0[m], x0, wb0);
                ga1[m] = _mm512_dpbf16_ps(ga1[m], x1, wa1);
                gb1[m] = _mm512_dpbf16_ps(gb1[m], x1, wb1);
            }
        }
    }

    for (int m = 0; m < ME; ++m) {
        out_a[m] = _mm512_mul_ps(_mm512_add_ps(ga0[m], ga1[m]), sw_a);
        out_b[m] = _mm512_mul_ps(_mm512_add_ps(gb0[m], gb1[m]), sw_b);
    }
}

static inline void store_bf16x32(uint16_t* dst, __m512 lo16, __m512 hi16, bool add_to_out) {
    if (add_to_out) {
        __m512i cur = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst));
        __m512 cur_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(cur)), 16));
        __m512 cur_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(cur, 1)), 16));
        lo16 = _mm512_add_ps(cur_lo, lo16);
        hi16 = _mm512_add_ps(cur_hi, hi16);
    }
    __m512bh bf = _mm512_cvtne2ps_pbh(hi16, lo16);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), (__m512i)bf);
}

static inline void store_bf16x16(uint16_t* dst, __m512 v16, bool add_to_out) {
    if (add_to_out) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
        __m512 cur_f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(cur), 16));
        v16 = _mm512_add_ps(cur_f, v16);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(v16));
}

static void avx512_bf16_linear_blocks_fp8(
    const DenseLinearTask& task,
    float* /*thread_scratch*/,
    int nb_start,
    int nb_end
) {
    const int G = task.K / kGroupSize;
    int nb = nb_start;
    for (; nb + 1 < nb_end; nb += 2) {
        const DenseBlockFP8G128* w0 = task.weights + static_cast<size_t>(nb) * G;
        const DenseBlockFP8G128* w1 = task.weights + static_cast<size_t>(nb + 1) * G;
        const int n0 = nb * 16;
        __m512 sw0 = _mm512_loadu_ps(task.scales + n0);
        __m512 sw1 = _mm512_loadu_ps(task.scales + n0 + 16);
        __m512 b0 = task.bias ? _mm512_loadu_ps(task.bias + n0) : _mm512_setzero_ps();
        __m512 b1 = task.bias ? _mm512_loadu_ps(task.bias + n0 + 16) : _mm512_setzero_ps();

        int pos = 0;
        while (pos < task.T) {
            int rem = task.T - pos;
            if (rem >= 4) {
                const uint16_t* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = task.x_bf16 + static_cast<size_t>(pos + m) * task.K;
                __m512 a0[4], a1[4];
                compute_pair_fp8_dpbf16_perchannel<4>(w0, sw0, w1, sw1, G, xp, a0, a1, task.nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    if (task.bias) {
                        a0[m] = _mm512_add_ps(a0[m], b0);
                        a1[m] = _mm512_add_ps(a1[m], b1);
                    }
                    store_bf16x32(task.out_bf16 + static_cast<size_t>(pos + m) * task.out_stride + n0, a0[m], a1[m], task.add_to_output);
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint16_t* xp[2] = {
                    task.x_bf16 + static_cast<size_t>(pos) * task.K,
                    task.x_bf16 + static_cast<size_t>(pos + 1) * task.K,
                };
                __m512 a0[2], a1[2];
                compute_pair_fp8_dpbf16_perchannel<2>(w0, sw0, w1, sw1, G, xp, a0, a1, task.nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    if (task.bias) {
                        a0[m] = _mm512_add_ps(a0[m], b0);
                        a1[m] = _mm512_add_ps(a1[m], b1);
                    }
                    store_bf16x32(task.out_bf16 + static_cast<size_t>(pos + m) * task.out_stride + n0, a0[m], a1[m], task.add_to_output);
                }
                pos += 2;
            } else {
                const uint16_t* xp[1] = {task.x_bf16 + static_cast<size_t>(pos) * task.K};
                __m512 a0[1], a1[1];
                compute_pair_fp8_dpbf16_perchannel<1>(w0, sw0, w1, sw1, G, xp, a0, a1, task.nta_prefetch);
                if (task.bias) {
                    a0[0] = _mm512_add_ps(a0[0], b0);
                    a1[0] = _mm512_add_ps(a1[0], b1);
                }
                store_bf16x32(task.out_bf16 + static_cast<size_t>(pos) * task.out_stride + n0, a0[0], a1[0], task.add_to_output);
                pos += 1;
            }
        }
    }
    if (nb < nb_end) {
        const DenseBlockFP8G128* w0 = task.weights + static_cast<size_t>(nb) * G;
        const int n0 = nb * 16;
        __m512 sw0 = _mm512_loadu_ps(task.scales + n0);
        __m512 b0 = task.bias ? _mm512_loadu_ps(task.bias + n0) : _mm512_setzero_ps();
        for (int pos = 0; pos < task.T; ++pos) {
            const uint16_t* xp[1] = {task.x_bf16 + static_cast<size_t>(pos) * task.K};
            __m512 a0[1], a1[1];
            compute_pair_fp8_dpbf16_perchannel<1>(w0, sw0, w0, sw0, G, xp, a0, a1, task.nta_prefetch);
            if (task.bias) a0[0] = _mm512_add_ps(a0[0], b0);
            store_bf16x16(task.out_bf16 + static_cast<size_t>(pos) * task.out_stride + n0, a0[0], task.add_to_output);
        }
    }
}

static void avx512_bf16_swiglu_up_groups_fp8(
    const DenseSwiGLUTask& task,
    int gi_start,
    int gi_end
) {
    const int GH = task.H / kGroupSize;
    for (int gi = gi_start; gi < gi_end; ++gi) {
        for (int p = gi * 8; p < (gi + 1) * 8; ++p) {
            const DenseBlockFP8G128* gw = task.gate_up_w + static_cast<size_t>(p * 2 + 0) * GH;
            const DenseBlockFP8G128* uw = task.gate_up_w + static_cast<size_t>(p * 2 + 1) * GH;
            const int c0 = p * 16;
            __m512 sg = _mm512_loadu_ps(task.gate_scale + c0);
            __m512 su = _mm512_loadu_ps(task.up_scale + c0);

            int pos = 0;
            while (pos < task.T) {
                int rem = task.T - pos;
                if (rem >= 4) {
                    const uint16_t* xp[4];
                    for (int m = 0; m < 4; ++m) xp[m] = task.x_bf16 + static_cast<size_t>(pos + m) * task.H;
                    __m512 g[4], u[4];
                    compute_pair_fp8_dpbf16_perchannel<4>(gw, sg, uw, su, GH, xp, g, u, task.nta_prefetch);
                    for (int m = 0; m < 4; ++m) {
                        __m512 act = silu_mul_zmm(g[m], u[m]);
                        uint16_t* dst = task.mid_bf16 + static_cast<size_t>(pos + m) * task.I + c0;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                    }
                    pos += 4;
                } else if (rem >= 2) {
                    const uint16_t* xp[2] = {
                        task.x_bf16 + static_cast<size_t>(pos) * task.H,
                        task.x_bf16 + static_cast<size_t>(pos + 1) * task.H,
                    };
                    __m512 g[2], u[2];
                    compute_pair_fp8_dpbf16_perchannel<2>(gw, sg, uw, su, GH, xp, g, u, task.nta_prefetch);
                    for (int m = 0; m < 2; ++m) {
                        __m512 act = silu_mul_zmm(g[m], u[m]);
                        uint16_t* dst = task.mid_bf16 + static_cast<size_t>(pos + m) * task.I + c0;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                    }
                    pos += 2;
                } else {
                    const uint16_t* xp[1] = {task.x_bf16 + static_cast<size_t>(pos) * task.H};
                    __m512 g[1], u[1];
                    compute_pair_fp8_dpbf16_perchannel<1>(gw, sg, uw, su, GH, xp, g, u, task.nta_prefetch);
                    __m512 act = silu_mul_zmm(g[0], u[0]);
                    uint16_t* dst = task.mid_bf16 + static_cast<size_t>(pos) * task.I + c0;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                    pos += 1;
                }
            }
        }
    }
}

static void avx512_bf16_swiglu_down_blocks_fp8(
    const DenseSwiGLUTask& task,
    int nb_start,
    int nb_end
) {
    DenseLinearTask lt{};
    lt.x_bf16 = task.mid_bf16;
    lt.x_tiled_bf16 = nullptr;
    lt.weights = task.down_w;
    lt.scales = task.down_scale;
    lt.bias = nullptr;
    lt.out_bf16 = task.out_bf16;
    lt.T = task.T;
    lt.K = task.I;
    lt.N = task.H;
    lt.out_stride = task.H;
    lt.nta_prefetch = task.nta_prefetch;
    lt.add_to_output = task.add_to_output;
    avx512_bf16_linear_blocks_fp8(lt, task.thread_scratch, nb_start, nb_end);
}

}  // namespace

const DenseKernelVTable& get_dense_avx512_bf16_kernels() {
    static const DenseKernelVTable tbl = {
        "avx512_bf16",
        false,
        &avx512_bf16_init_thread,
        &avx512_bf16_tile_nop,
        &avx512_bf16_linear_blocks_fp8,
        &avx512_bf16_swiglu_up_groups_fp8,
        &avx512_bf16_swiglu_down_blocks_fp8,
    };
    return tbl;
}

}  // namespace skylet_dense
