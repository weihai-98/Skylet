// Skylet AVX-VNNI (Intel 12th-15th Gen Core & Core Ultra Hybrid P+E) Dense FP8 Kernel Unit (`dense_kernels_avx_vnni.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx2 -mfma -mf16c -mbmi2 -mavxvnni`
//
// Zero AVX-512 instructions (safe on Intel Alder Lake / Raptor Lake / Meteor Lake / Arrow Lake / Lunar Lake!).
// Uses 2-token register-blocked 256-bit F16C + FMA (`ME=2`) to amortize weight unpack across multi-token
// Suffix speculative decoding batches on wide Golden/Raptor/Lion Cove P-cores.

#include "dense_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet_dense {
namespace {

static void avx_vnni_init_thread() {}
static void avx_vnni_tile_nop(const uint16_t*, uint16_t*, int, int, int, int) {}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline __m256 cvt_bf16x8_to_f32_ymm(__m128i bf8) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
}

static inline __m128i cvt_f32x8_to_bf16_rne_xmm(__m256 f8) {
    __m256i bits = _mm256_castps_si256(f8);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
    __m256i shifted = _mm256_srli_epi32(rounded, 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(shifted), _mm256_extracti128_si256(shifted, 1));
}

static inline __m256 cvt_e4m3_low8_u16_to_unscaled_f32(__m128i u16) {
    const __m128i sign_mask = _mm_set1_epi16(static_cast<short>(0x8000));
    const __m128i mag_mask = _mm_set1_epi16(0x3F80);
    __m128i fp16 = _mm_or_si128(
        _mm_and_si128(_mm_slli_epi16(u16, 8), sign_mask),
        _mm_and_si128(_mm_slli_epi16(u16, 7), mag_mask)
    );
    return _mm256_cvtph_ps(fp16);
}

static inline __m256 fast_exp_neg_ymm(__m256 x) {
    const __m256 min_x = _mm256_set1_ps(-88.0f);
    const __m256 max_x = _mm256_set1_ps(88.0f);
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
    __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
}

static inline __m256 silu_mul_ymm(__m256 gate, __m256 up) {
    return _mm256_mul_ps(_mm256_div_ps(gate, _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_neg_ymm(gate))), up);
}

static void avx_vnni_linear_blocks_fp8(
    const DenseLinearTask& task,
    float* /*thread_scratch*/,
    int nb_start,
    int nb_end
) {
    const int G = task.K / kGroupSize;
    const __m256 kScale256 = _mm256_set1_ps(256.0f);
    const __m128i kLowByte = _mm_set1_epi16(0x00FF);

    for (int nb = nb_start; nb < nb_end; ++nb) {
        const DenseBlockFP8G128* w_row = task.weights + static_cast<size_t>(nb) * G;
        const int n0 = nb * 16;
        __m256 sc0 = _mm256_mul_ps(_mm256_loadu_ps(task.scales + n0), kScale256);
        __m256 sc1 = _mm256_mul_ps(_mm256_loadu_ps(task.scales + n0 + 8), kScale256);
        __m256 b0 = task.bias ? _mm256_loadu_ps(task.bias + n0) : _mm256_setzero_ps();
        __m256 b1 = task.bias ? _mm256_loadu_ps(task.bias + n0 + 8) : _mm256_setzero_ps();

        int t = 0;
        for (; t + 1 < task.T; t += 2) {
            const uint16_t* xr0 = task.x_bf16 + static_cast<size_t>(t) * task.K;
            const uint16_t* xr1 = task.x_bf16 + static_cast<size_t>(t + 1) * task.K;
            __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
            __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
            for (int g = 0; g < G; ++g) {
                const DenseBlockFP8G128& blk = w_row[g];
                if (g + 1 < G) {
                    const char* pf = reinterpret_cast<const char*>(&w_row[g + 1]);
                    for (int cl = 0; cl < 2048; cl += 256) {
                        if (task.nta_prefetch) _mm_prefetch(pf + cl, _MM_HINT_NTA);
                        else _mm_prefetch(pf + cl, _MM_HINT_T0);
                    }
                }
                const uint16_t* xg0 = xr0 + g * 128;
                const uint16_t* xg1 = xr1 + g * 128;
                for (int kp = 0; kp < 64; ++kp) {
                    const __m128i raw_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(blk.vnni2[kp]));
                    const __m128i raw_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(blk.vnni2[kp] + 16));
                    __m256 wlo0 = cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(raw_lo, kLowByte));
                    __m256 wlo1 = cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(raw_lo, 8));
                    __m256 whi0 = cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(raw_hi, kLowByte));
                    __m256 whi1 = cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(raw_hi, 8));

                    __m256 x00 = _mm256_set1_ps(bf16_to_f32(xg0[2 * kp + 0]));
                    __m256 x01 = _mm256_set1_ps(bf16_to_f32(xg0[2 * kp + 1]));
                    a0_lo = _mm256_fmadd_ps(x00, wlo0, a0_lo);
                    a0_lo = _mm256_fmadd_ps(x01, wlo1, a0_lo);
                    a0_hi = _mm256_fmadd_ps(x00, whi0, a0_hi);
                    a0_hi = _mm256_fmadd_ps(x01, whi1, a0_hi);

                    __m256 x10 = _mm256_set1_ps(bf16_to_f32(xg1[2 * kp + 0]));
                    __m256 x11 = _mm256_set1_ps(bf16_to_f32(xg1[2 * kp + 1]));
                    a1_lo = _mm256_fmadd_ps(x10, wlo0, a1_lo);
                    a1_lo = _mm256_fmadd_ps(x11, wlo1, a1_lo);
                    a1_hi = _mm256_fmadd_ps(x10, whi0, a1_hi);
                    a1_hi = _mm256_fmadd_ps(x11, whi1, a1_hi);
                }
            }
            a0_lo = _mm256_fmadd_ps(a0_lo, sc0, b0);
            a0_hi = _mm256_fmadd_ps(a0_hi, sc1, b1);
            a1_lo = _mm256_fmadd_ps(a1_lo, sc0, b0);
            a1_hi = _mm256_fmadd_ps(a1_hi, sc1, b1);
            uint16_t* dst0 = task.out_bf16 + static_cast<size_t>(t) * task.out_stride + n0;
            uint16_t* dst1 = task.out_bf16 + static_cast<size_t>(t + 1) * task.out_stride + n0;
            if (task.add_to_output) {
                a0_lo = _mm256_add_ps(a0_lo, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0))));
                a0_hi = _mm256_add_ps(a0_hi, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst0 + 8))));
                a1_lo = _mm256_add_ps(a1_lo, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1))));
                a1_hi = _mm256_add_ps(a1_hi, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst1 + 8))));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0), cvt_f32x8_to_bf16_rne_xmm(a0_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + 8), cvt_f32x8_to_bf16_rne_xmm(a0_hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1), cvt_f32x8_to_bf16_rne_xmm(a1_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + 8), cvt_f32x8_to_bf16_rne_xmm(a1_hi));
        }
        for (; t < task.T; ++t) {
            const uint16_t* x_row = task.x_bf16 + static_cast<size_t>(t) * task.K;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int g = 0; g < G; ++g) {
                const DenseBlockFP8G128& blk = w_row[g];
                const uint16_t* xg = x_row + g * 128;
                for (int kp = 0; kp < 64; ++kp) {
                    __m256 xv0 = _mm256_set1_ps(bf16_to_f32(xg[2 * kp + 0]));
                    __m256 xv1 = _mm256_set1_ps(bf16_to_f32(xg[2 * kp + 1]));
                    const __m128i raw_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(blk.vnni2[kp]));
                    const __m128i raw_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(blk.vnni2[kp] + 16));
                    acc0 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(raw_lo, kLowByte)), acc0);
                    acc0 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(raw_lo, 8)), acc0);
                    acc1 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(raw_hi, kLowByte)), acc1);
                    acc1 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(raw_hi, 8)), acc1);
                }
            }
            acc0 = _mm256_fmadd_ps(acc0, sc0, b0);
            acc1 = _mm256_fmadd_ps(acc1, sc1, b1);
            uint16_t* dst = task.out_bf16 + static_cast<size_t>(t) * task.out_stride + n0;
            if (task.add_to_output) {
                acc0 = _mm256_add_ps(acc0, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst))));
                acc1 = _mm256_add_ps(acc1, cvt_bf16x8_to_f32_ymm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 8))));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), cvt_f32x8_to_bf16_rne_xmm(acc0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), cvt_f32x8_to_bf16_rne_xmm(acc1));
        }
    }
}

static void avx_vnni_swiglu_up_groups_fp8(
    const DenseSwiGLUTask& task,
    int gi_start,
    int gi_end
) {
    const int GH = task.H / kGroupSize;
    const __m256 kScale256 = _mm256_set1_ps(256.0f);
    const __m128i kLowByte = _mm_set1_epi16(0x00FF);

    for (int gi = gi_start; gi < gi_end; ++gi) {
        for (int p = gi * 8; p < (gi + 1) * 8; ++p) {
            const DenseBlockFP8G128* gw = task.gate_up_w + static_cast<size_t>(p * 2 + 0) * GH;
            const DenseBlockFP8G128* uw = task.gate_up_w + static_cast<size_t>(p * 2 + 1) * GH;
            const int c0 = p * 16;
            __m256 sg0 = _mm256_mul_ps(_mm256_loadu_ps(task.gate_scale + c0), kScale256);
            __m256 sg1 = _mm256_mul_ps(_mm256_loadu_ps(task.gate_scale + c0 + 8), kScale256);
            __m256 su0 = _mm256_mul_ps(_mm256_loadu_ps(task.up_scale + c0), kScale256);
            __m256 su1 = _mm256_mul_ps(_mm256_loadu_ps(task.up_scale + c0 + 8), kScale256);

            for (int t = 0; t < task.T; ++t) {
                const uint16_t* x_row = task.x_bf16 + static_cast<size_t>(t) * task.H;
                __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
                __m256 u0 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
                for (int g = 0; g < GH; ++g) {
                    const uint16_t* xg = x_row + g * 128;
                    for (int kp = 0; kp < 64; ++kp) {
                        __m256 xv0 = _mm256_set1_ps(bf16_to_f32(xg[2 * kp + 0]));
                        __m256 xv1 = _mm256_set1_ps(bf16_to_f32(xg[2 * kp + 1]));
                        const __m128i glo = _mm_load_si128(reinterpret_cast<const __m128i*>(gw[g].vnni2[kp]));
                        const __m128i ghi = _mm_load_si128(reinterpret_cast<const __m128i*>(gw[g].vnni2[kp] + 16));
                        const __m128i ulo = _mm_load_si128(reinterpret_cast<const __m128i*>(uw[g].vnni2[kp]));
                        const __m128i uhi = _mm_load_si128(reinterpret_cast<const __m128i*>(uw[g].vnni2[kp] + 16));

                        g0 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(glo, kLowByte)), g0);
                        g0 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(glo, 8)), g0);
                        g1 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(ghi, kLowByte)), g1);
                        g1 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(ghi, 8)), g1);

                        u0 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(ulo, kLowByte)), u0);
                        u0 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(ulo, 8)), u0);
                        u1 = _mm256_fmadd_ps(xv0, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_and_si128(uhi, kLowByte)), u1);
                        u1 = _mm256_fmadd_ps(xv1, cvt_e4m3_low8_u16_to_unscaled_f32(_mm_srli_epi16(uhi, 8)), u1);
                    }
                }
                __m256 act0 = silu_mul_ymm(_mm256_mul_ps(g0, sg0), _mm256_mul_ps(u0, su0));
                __m256 act1 = silu_mul_ymm(_mm256_mul_ps(g1, sg1), _mm256_mul_ps(u1, su1));
                uint16_t* dst = task.mid_bf16 + static_cast<size_t>(t) * task.I + c0;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), cvt_f32x8_to_bf16_rne_xmm(act0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), cvt_f32x8_to_bf16_rne_xmm(act1));
            }
        }
    }
}

static void avx_vnni_swiglu_down_blocks_fp8(
    const DenseSwiGLUTask& task,
    int nb_start,
    int nb_end
) {
    DenseLinearTask lt{};
    lt.x_bf16 = task.mid_bf16;
    lt.x_tiled_bf16 = task.mid_tiled_bf16;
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
    avx_vnni_linear_blocks_fp8(lt, task.thread_scratch, nb_start, nb_end);
}

}  // namespace

const DenseKernelVTable& get_dense_avx_vnni_kernels() {
    static const DenseKernelVTable tbl = {
        "avx_vnni",
        false,
        &avx_vnni_init_thread,
        &avx_vnni_tile_nop,
        &avx_vnni_linear_blocks_fp8,
        &avx_vnni_swiglu_up_groups_fp8,
        &avx_vnni_swiglu_down_blocks_fp8,
    };
    return tbl;
}

}  // namespace skylet_dense
