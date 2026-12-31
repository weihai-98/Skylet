// Skylet AVX-512F/BW/VL/VNNI Dense FP8 Kernel Unit (`dense_kernels_avx512_vnni.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mfma -mf16c -mbmi2`
// (Zero `-mavx512bf16` instructions -> safe on Intel 10th/11th Gen Ice/Rocket/Tiger Lake & Xeon 2nd/3rd Gen Cascade/Ice Lake-SP!).
//
// Uses full 512-bit ZMM registers (`16` output channels per ZMM):
//   16 x e4m3fn -> 16 x IEEE FP16 (`_mm512_cvtph_ps`) -> 512-bit `_mm512_fmadd_ps` with `ME=1,2,4` multi-token blocking!

#include "dense_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet_dense {
namespace {

static void avx512_vnni_init_thread() {}
static void avx512_vnni_tile_nop(const uint16_t*, uint16_t*, int, int, int, int) {}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline __m512 cvt_e4m3_low8_u16x16_to_unscaled_f32_zmm(__m256i u16) {
    const __m256i sign_mask = _mm256_set1_epi16(static_cast<short>(0x8000));
    const __m256i mag_mask = _mm256_set1_epi16(0x3F80);
    __m256i fp16 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(u16, 8), sign_mask),
        _mm256_and_si256(_mm256_slli_epi16(u16, 7), mag_mask)
    );
    return _mm512_cvtph_ps(fp16);
}

static inline __m256i cvt_f32x16_to_bf16_rne_ymm(__m512 v) {
    __m512i bits = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
}

static inline void store_bf16x16_zmm(uint16_t* dst, __m512 v16, bool add_to_out) {
    if (add_to_out) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
        __m512 cur_f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(cur), 16));
        v16 = _mm512_add_ps(cur_f, v16);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), cvt_f32x16_to_bf16_rne_ymm(v16));
}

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

template <int ME>
static inline void compute_block16_fp8_zmm(
    const DenseBlockFP8G128* __restrict__ w_row,
    __m512 sw_256,
    int G,
    const uint16_t* const* __restrict__ x_rows,
    __m512 out_v[ME],
    bool nta_pf
) {
    const __m256i kLowByte = _mm256_set1_epi16(0x00FF);
    __m512 acc0[ME], acc1[ME];
    for (int m = 0; m < ME; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }
    for (int g = 0; g < G; ++g) {
        const DenseBlockFP8G128& blk = w_row[g];
        if (g + 1 < G) {
            const char* pf = reinterpret_cast<const char*>(&w_row[g + 1]);
            for (int cl = 0; cl < 2048; cl += 256) {
                if (nta_pf) _mm_prefetch(pf + cl, _MM_HINT_NTA);
                else _mm_prefetch(pf + cl, _MM_HINT_T0);
            }
        }
        for (int kp = 0; kp < 64; ++kp) {
            __m256i raw32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk.vnni2[kp]));
            __m512 w0 = cvt_e4m3_low8_u16x16_to_unscaled_f32_zmm(_mm256_and_si256(raw32, kLowByte));
            __m512 w1 = cvt_e4m3_low8_u16x16_to_unscaled_f32_zmm(_mm256_srli_epi16(raw32, 8));
            for (int m = 0; m < ME; ++m) {
                const uint16_t* xg = x_rows[m] + g * 128;
                __m512 x0 = _mm512_set1_ps(bf16_to_f32(xg[2 * kp + 0]));
                __m512 x1 = _mm512_set1_ps(bf16_to_f32(xg[2 * kp + 1]));
                acc0[m] = _mm512_fmadd_ps(x0, w0, acc0[m]);
                acc1[m] = _mm512_fmadd_ps(x1, w1, acc1[m]);
            }
        }
    }
    for (int m = 0; m < ME; ++m) {
        out_v[m] = _mm512_mul_ps(_mm512_add_ps(acc0[m], acc1[m]), sw_256);
    }
}

static void avx512_vnni_linear_blocks_fp8(
    const DenseLinearTask& task,
    float* /*thread_scratch*/,
    int nb_start,
    int nb_end
) {
    const int G = task.K / kGroupSize;
    const __m512 kScale256 = _mm512_set1_ps(256.0f);

    for (int nb = nb_start; nb < nb_end; ++nb) {
        const DenseBlockFP8G128* w0 = task.weights + static_cast<size_t>(nb) * G;
        const int n0 = nb * 16;
        __m512 sw0 = _mm512_mul_ps(_mm512_loadu_ps(task.scales + n0), kScale256);
        __m512 b0 = task.bias ? _mm512_loadu_ps(task.bias + n0) : _mm512_setzero_ps();

        int pos = 0;
        while (pos < task.T) {
            int rem = task.T - pos;
            if (rem >= 4) {
                const uint16_t* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = task.x_bf16 + static_cast<size_t>(pos + m) * task.K;
                __m512 a[4];
                compute_block16_fp8_zmm<4>(w0, sw0, G, xp, a, task.nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    if (task.bias) a[m] = _mm512_add_ps(a[m], b0);
                    store_bf16x16_zmm(task.out_bf16 + static_cast<size_t>(pos + m) * task.out_stride + n0, a[m], task.add_to_output);
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint16_t* xp[2] = {
                    task.x_bf16 + static_cast<size_t>(pos) * task.K,
                    task.x_bf16 + static_cast<size_t>(pos + 1) * task.K,
                };
                __m512 a[2];
                compute_block16_fp8_zmm<2>(w0, sw0, G, xp, a, task.nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    if (task.bias) a[m] = _mm512_add_ps(a[m], b0);
                    store_bf16x16_zmm(task.out_bf16 + static_cast<size_t>(pos + m) * task.out_stride + n0, a[m], task.add_to_output);
                }
                pos += 2;
            } else {
                const uint16_t* xp[1] = {task.x_bf16 + static_cast<size_t>(pos) * task.K};
                __m512 a[1];
                compute_block16_fp8_zmm<1>(w0, sw0, G, xp, a, task.nta_prefetch);
                if (task.bias) a[0] = _mm512_add_ps(a[0], b0);
                store_bf16x16_zmm(task.out_bf16 + static_cast<size_t>(pos) * task.out_stride + n0, a[0], task.add_to_output);
                pos += 1;
            }
        }
    }
}

static void avx512_vnni_swiglu_up_groups_fp8(
    const DenseSwiGLUTask& task,
    int gi_start,
    int gi_end
) {
    const int GH = task.H / kGroupSize;
    const __m512 kScale256 = _mm512_set1_ps(256.0f);

    for (int gi = gi_start; gi < gi_end; ++gi) {
        for (int p = gi * 8; p < (gi + 1) * 8; ++p) {
            const DenseBlockFP8G128* gw = task.gate_up_w + static_cast<size_t>(p * 2 + 0) * GH;
            const DenseBlockFP8G128* uw = task.gate_up_w + static_cast<size_t>(p * 2 + 1) * GH;
            const int c0 = p * 16;
            __m512 sg = _mm512_mul_ps(_mm512_loadu_ps(task.gate_scale + c0), kScale256);
            __m512 su = _mm512_mul_ps(_mm512_loadu_ps(task.up_scale + c0), kScale256);

            int pos = 0;
            while (pos < task.T) {
                int rem = task.T - pos;
                if (rem >= 4) {
                    const uint16_t* xp[4];
                    for (int m = 0; m < 4; ++m) xp[m] = task.x_bf16 + static_cast<size_t>(pos + m) * task.H;
                    __m512 g[4], u[4];
                    compute_block16_fp8_zmm<4>(gw, sg, GH, xp, g, task.nta_prefetch);
                    compute_block16_fp8_zmm<4>(uw, su, GH, xp, u, task.nta_prefetch);
                    for (int m = 0; m < 4; ++m) {
                        __m512 act = silu_mul_zmm(g[m], u[m]);
                        uint16_t* dst = task.mid_bf16 + static_cast<size_t>(pos + m) * task.I + c0;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), cvt_f32x16_to_bf16_rne_ymm(act));
                    }
                    pos += 4;
                } else {
                    const uint16_t* xp[1] = {task.x_bf16 + static_cast<size_t>(pos) * task.H};
                    __m512 g[1], u[1];
                    compute_block16_fp8_zmm<1>(gw, sg, GH, xp, g, task.nta_prefetch);
                    compute_block16_fp8_zmm<1>(uw, su, GH, xp, u, task.nta_prefetch);
                    __m512 act = silu_mul_zmm(g[0], u[0]);
                    uint16_t* dst = task.mid_bf16 + static_cast<size_t>(pos) * task.I + c0;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), cvt_f32x16_to_bf16_rne_ymm(act));
                    pos += 1;
                }
            }
        }
    }
}

static void avx512_vnni_swiglu_down_blocks_fp8(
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
    avx512_vnni_linear_blocks_fp8(lt, task.thread_scratch, nb_start, nb_end);
}

}  // namespace

const DenseKernelVTable& get_dense_avx512_vnni_kernels() {
    static const DenseKernelVTable tbl = {
        "avx512_vnni",
        false,
        &avx512_vnni_init_thread,
        &avx512_vnni_tile_nop,
        &avx512_vnni_linear_blocks_fp8,
        &avx512_vnni_swiglu_up_groups_fp8,
        &avx512_vnni_swiglu_down_blocks_fp8,
    };
    return tbl;
}

}  // namespace skylet_dense
