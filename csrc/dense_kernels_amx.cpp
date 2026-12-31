// Skylet Intel AMX-BF16 (`_tile_dpbf16ps`) + AVX-512 BF16 Dense FP8 Kernel Unit (`dense_kernels_amx.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mamx-tile -mamx-int8 -mamx-bf16 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512bf16 -mfma -mf16c -mbmi2`
//
// Key Optimization for Per-Channel FP8 (`Fp8Ptpc`):
//   Because weight scales depend only on output channel `N` (NOT K-group `g`), for each 32-token
//   tile batch (`pos..pos+31`) we zero AMX accumulators `TMM0..TMM3` ONCE, accumulate `_tile_dpbf16ps`
//   across ALL `G * 4` sub-tiles (`K = 4096 -> 128 sub-tiles!`) directly in hardware tile registers
//   with double-buffered L1D FP8->BF16 unpacking, and execute `_tile_stored` ONLY ONCE per 32 tokens!

#include "dense_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet_dense {
namespace {

struct alignas(64) TileConfig {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};

static void amx_dense_init_thread() {
    TileConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    cfg.start_row = 0;
    for (int t = 0; t < 8; ++t) {
        cfg.rows[t] = 16;
        cfg.colsb[t] = 64;
    }
    _tile_loadconfig(&cfg);
}

static inline __m512 fast_exp_neg_amx(__m512 x) {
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

static inline __m512 silu_mul_amx(__m512 gate, __m512 up) {
    return _mm512_mul_ps(_mm512_div_ps(gate, _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_neg_amx(gate))), up);
}

static void amx_tile_bf16_input(
    const uint16_t* src_bf16,
    uint16_t* dst_tiled_bf16,
    int T,
    int K,
    int g_start,
    int g_end
) {
    const int G = K / kGroupSize;
    const int num_tiles = (T + 15) >> 4;
    for (int tm = 0; tm < num_tiles; ++tm) {
        const int m_base = tm << 4;
        const int m_valid = std::min(16, T - m_base);
        for (int g = g_start; g < g_end; ++g) {
            uint16_t* dst_g = dst_tiled_bf16 + static_cast<size_t>(tm * G + g) * 2048;
            for (int m = 0; m < m_valid; ++m) {
                const uint16_t* src_row = src_bf16 + static_cast<size_t>(m_base + m) * K + g * 128;
                for (int sub = 0; sub < 4; ++sub) {
                    _mm512_store_si512(
                        reinterpret_cast<__m512i*>(dst_g + sub * 512 + m * 32),
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_row + sub * 32))
                    );
                }
            }
            for (int m = m_valid; m < 16; ++m) {
                for (int sub = 0; sub < 4; ++sub) {
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + sub * 512 + m * 32), _mm512_setzero_si512());
                }
            }
        }
    }
}

static inline void unpack_fp8_block_to_amx_bf16(
    const DenseBlockFP8G128& blk,
    uint16_t dst[4][16][32],
    __m512i sub_lut
) {
    const __m512i m0080 = _mm512_set1_epi16(0x0080);
    const __m512i m007f = _mm512_set1_epi16(0x007F);
    const __m512i m0078 = _mm512_set1_epi16(0x0078);
    const __m512i bias120 = _mm512_set1_epi16(0x3C00);

    for (int sub = 0; sub < 4; ++sub) {
        for (int r = 0; r < 16; ++r) {
            __m256i raw32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(blk.vnni2[sub * 16 + r]));
            __m512i u16 = _mm512_cvtepu8_epi16(raw32);
            __m512i sign = _mm512_slli_epi16(_mm512_and_si512(u16, m0080), 8);
            __m512i mag7 = _mm512_and_si512(u16, m007f);
            __m512i norm = _mm512_add_epi16(_mm512_slli_epi16(mag7, 4), bias120);
            __mmask32 is_sub = _mm512_testn_epi16_mask(mag7, m0078);
            __m512i sub_v = _mm512_permutexvar_epi16(mag7, sub_lut);
            __m512i bf = _mm512_or_si512(sign, _mm512_mask_mov_epi16(norm, is_sub, sub_v));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst[sub][r]), bf);
        }
    }
}

// Compute two 16-channel output blocks across T tokens (T >= 4) using in-TMM accumulation across all G groups!
// Writes unscaled FP32 dot products into `out_a[T * 16]` and `out_b[T * 16]`.
static inline void compute_pair_amx_fp8_perchannel(
    const DenseBlockFP8G128* __restrict__ blk_a,
    const DenseBlockFP8G128* __restrict__ blk_b,
    int G,
    int T,
    const uint16_t* __restrict__ x_tiled_bf16,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    bool nta_pf
) {
    alignas(64) uint16_t b_a[2][4][16][32];
    alignas(64) uint16_t b_b[2][4][16][32];
    alignas(64) float c_a0[16][16];
    alignas(64) float c_b0[16][16];
    alignas(64) float c_a1[16][16];
    alignas(64) float c_b1[16][16];

    alignas(64) static constexpr uint16_t kSubLut[32] = {
        0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const __m512i sub_lut = _mm512_load_si512(reinterpret_cast<const __m512i*>(kSubLut));

    if (T <= 32) {
        // Fast single-pass weight scan for T in 4..32 (Speculative Verification & small chunks!):
        // Each weight block is unpacked ONCE and accumulated directly in TMM0..TMM3!
        const bool two_m = (T > 16);
        _tile_zero(0);
        _tile_zero(1);
        if (two_m) {
            _tile_zero(2);
            _tile_zero(3);
        }

        unpack_fp8_block_to_amx_bf16(blk_a[0], b_a[0], sub_lut);
        unpack_fp8_block_to_amx_bf16(blk_b[0], b_b[0], sub_lut);

        for (int g = 0; g < G; ++g) {
            const int cur = g & 1;
            const int nxt = cur ^ 1;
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

            const uint16_t* tile_m0 = x_tiled_bf16 + static_cast<size_t>(g) * 2048;
            if (two_m) {
                const uint16_t* tile_m1 = x_tiled_bf16 + static_cast<size_t>(G + g) * 2048;
                for (int sub = 0; sub < 4; ++sub) {
                    _tile_loadd(6, b_a[cur][sub], 64);
                    _tile_loadd(7, b_b[cur][sub], 64);
                    _tile_loadd(4, tile_m0 + sub * 512, 64);
                    _tile_loadd(5, tile_m1 + sub * 512, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            } else {
                for (int sub = 0; sub < 4; ++sub) {
                    _tile_loadd(4, tile_m0 + sub * 512, 64);
                    _tile_loadd(6, b_a[cur][sub], 64);
                    _tile_loadd(7, b_b[cur][sub], 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                }
            }

            if (g + 1 < G) {
                unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
                unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
            }
        }

        _tile_stored(0, c_a0, 64);
        _tile_stored(1, c_b0, 64);
        const int m0_valid = std::min(16, T);
        for (int m = 0; m < m0_valid; ++m) {
            _mm512_storeu_ps(out_a + m * 16, _mm512_load_ps(c_a0[m]));
            _mm512_storeu_ps(out_b + m * 16, _mm512_load_ps(c_b0[m]));
        }
        if (two_m) {
            _tile_stored(2, c_a1, 64);
            _tile_stored(3, c_b1, 64);
            const int m1_valid = T - 16;
            for (int m = 0; m < m1_valid; ++m) {
                _mm512_storeu_ps(out_a + (16 + m) * 16, _mm512_load_ps(c_a1[m]));
                _mm512_storeu_ps(out_b + (16 + m) * 16, _mm512_load_ps(c_b1[m]));
            }
        }
        return;
    }

    // Large-T Prefill (`T > 32`, e.g., T = 256 micro-batch):
    // Unpack each weight group `g` ONCE and reuse it across all `T / 32` token-tile pairs!
    for (int m = 0; m < T; ++m) {
        _mm512_storeu_ps(out_a + m * 16, _mm512_setzero_ps());
        _mm512_storeu_ps(out_b + m * 16, _mm512_setzero_ps());
    }

    unpack_fp8_block_to_amx_bf16(blk_a[0], b_a[0], sub_lut);
    unpack_fp8_block_to_amx_bf16(blk_b[0], b_b[0], sub_lut);

    for (int g = 0; g < G; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 1 < G) {
            const char* pfa = reinterpret_cast<const char*>(&blk_a[g + 1]);
            const char* pfb = reinterpret_cast<const char*>(&blk_b[g + 1]);
            for (int cl = 0; cl < 2048; cl += 64) {
                _mm_prefetch(pfa + cl, _MM_HINT_T0);
                _mm_prefetch(pfb + cl, _MM_HINT_T0);
            }
        }

        bool unpacked_next = false;
        for (int pos = 0; pos < T; pos += 32) {
            const int rem = T - pos;
            const int t_m0 = pos >> 4;
            const uint16_t* tile_m0 = x_tiled_bf16 + static_cast<size_t>(t_m0 * G + g) * 2048;

            if (rem > 16) {
                const uint16_t* tile_m1 = x_tiled_bf16 + static_cast<size_t>((t_m0 + 1) * G + g) * 2048;
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (int sub = 0; sub < 4; ++sub) {
                    _tile_loadd(6, b_a[cur][sub], 64);
                    _tile_loadd(7, b_b[cur][sub], 64);
                    _tile_loadd(4, tile_m0 + sub * 512, 64);
                    _tile_loadd(5, tile_m1 + sub * 512, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
                _tile_stored(0, c_a0, 64); _tile_stored(1, c_b0, 64);
                _tile_stored(2, c_a1, 64); _tile_stored(3, c_b1, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
                    unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
                    unpacked_next = true;
                }

                for (int m = 0; m < 16; ++m) {
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_add_ps(_mm512_loadu_ps(da), _mm512_load_ps(c_a0[m])));
                    _mm512_storeu_ps(db, _mm512_add_ps(_mm512_loadu_ps(db), _mm512_load_ps(c_b0[m])));
                }
                const int m1_valid = std::min(16, rem - 16);
                for (int m = 0; m < m1_valid; ++m) {
                    float* da = out_a + (pos + 16 + m) * 16;
                    float* db = out_b + (pos + 16 + m) * 16;
                    _mm512_storeu_ps(da, _mm512_add_ps(_mm512_loadu_ps(da), _mm512_load_ps(c_a1[m])));
                    _mm512_storeu_ps(db, _mm512_add_ps(_mm512_loadu_ps(db), _mm512_load_ps(c_b1[m])));
                }
            } else {
                _tile_zero(0); _tile_zero(1);
                for (int sub = 0; sub < 4; ++sub) {
                    _tile_loadd(4, tile_m0 + sub * 512, 64);
                    _tile_loadd(6, b_a[cur][sub], 64);
                    _tile_loadd(7, b_b[cur][sub], 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                }
                _tile_stored(0, c_a0, 64); _tile_stored(1, c_b0, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
                    unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
                    unpacked_next = true;
                }
                for (int m = 0; m < rem; ++m) {
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_add_ps(_mm512_loadu_ps(da), _mm512_load_ps(c_a0[m])));
                    _mm512_storeu_ps(db, _mm512_add_ps(_mm512_loadu_ps(db), _mm512_load_ps(c_b0[m])));
                }
            }
        }
        if (!unpacked_next && (g + 1 < G)) {
            unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
            unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
        }
    }
}

static inline void store_bf16x32_amx(uint16_t* dst, __m512 lo16, __m512 hi16, bool add_to_out) {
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

static void amx_linear_blocks_fp8(
    const DenseLinearTask& task,
    float* thread_scratch,
    int nb_start,
    int nb_end
) {
    if (task.T < 4 || task.x_tiled_bf16 == nullptr) {
        get_dense_avx512_bf16_kernels().linear_blocks_fp8(task, thread_scratch, nb_start, nb_end);
        return;
    }
    const int G = task.K / kGroupSize;
    float* buf_a = thread_scratch;
    float* buf_b = thread_scratch + static_cast<size_t>(task.T) * 16;

    int nb = nb_start;
    for (; nb + 1 < nb_end; nb += 2) {
        const DenseBlockFP8G128* w0 = task.weights + static_cast<size_t>(nb) * G;
        const DenseBlockFP8G128* w1 = task.weights + static_cast<size_t>(nb + 1) * G;
        const int n0 = nb * 16;
        __m512 sw0 = _mm512_loadu_ps(task.scales + n0);
        __m512 sw1 = _mm512_loadu_ps(task.scales + n0 + 16);
        __m512 b0 = task.bias ? _mm512_loadu_ps(task.bias + n0) : _mm512_setzero_ps();
        __m512 b1 = task.bias ? _mm512_loadu_ps(task.bias + n0 + 16) : _mm512_setzero_ps();

        compute_pair_amx_fp8_perchannel(w0, w1, G, task.T, task.x_tiled_bf16, buf_a, buf_b, task.nta_prefetch);
        for (int m = 0; m < task.T; ++m) {
            __m512 v0 = _mm512_fmadd_ps(_mm512_loadu_ps(buf_a + m * 16), sw0, b0);
            __m512 v1 = _mm512_fmadd_ps(_mm512_loadu_ps(buf_b + m * 16), sw1, b1);
            store_bf16x32_amx(task.out_bf16 + static_cast<size_t>(m) * task.out_stride + n0, v0, v1, task.add_to_output);
        }
    }
    if (nb < nb_end) {
        get_dense_avx512_bf16_kernels().linear_blocks_fp8(task, thread_scratch, nb, nb_end);
    }
}

static void amx_swiglu_up_groups_fp8(
    const DenseSwiGLUTask& task,
    int gi_start,
    int gi_end
) {
    if (task.T < 4 || task.x_tiled_bf16 == nullptr) {
        get_dense_avx512_bf16_kernels().swiglu_up_groups_fp8(task, gi_start, gi_end);
        return;
    }
    const int GH = task.H / kGroupSize;
    const int GI = task.I / kGroupSize;
    const int num_tiles = (task.T + 15) >> 4;
    float* gate_buf = task.thread_scratch;
    float* up_buf = task.thread_scratch + static_cast<size_t>(task.T) * 16;

    for (int gi = gi_start; gi < gi_end; ++gi) {
        for (int p = gi * 8; p < (gi + 1) * 8; ++p) {
            const DenseBlockFP8G128* gw = task.gate_up_w + static_cast<size_t>(p * 2 + 0) * GH;
            const DenseBlockFP8G128* uw = task.gate_up_w + static_cast<size_t>(p * 2 + 1) * GH;
            const int c0 = p * 16;
            __m512 sg = _mm512_loadu_ps(task.gate_scale + c0);
            __m512 su = _mm512_loadu_ps(task.up_scale + c0);

            compute_pair_amx_fp8_perchannel(gw, uw, GH, task.T, task.x_tiled_bf16, gate_buf, up_buf, task.nta_prefetch);
            for (int m = 0; m < task.T; ++m) {
                __m512 gv = _mm512_mul_ps(_mm512_loadu_ps(gate_buf + m * 16), sg);
                __m512 uv = _mm512_mul_ps(_mm512_loadu_ps(up_buf + m * 16), su);
                __m512 act = silu_mul_amx(gv, uv);
                uint16_t* dst = task.mid_bf16 + static_cast<size_t>(m) * task.I + c0;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
            }
        }
        // Immediately pack this 128-column group `gi` into `mid_tiled_bf16` while hot in L1D!
        const int col_base = gi * 128;
        for (int tm = 0; tm < num_tiles; ++tm) {
            const int m_base = tm << 4;
            const int m_valid = std::min(16, task.T - m_base);
            uint16_t* dst_g = task.mid_tiled_bf16 + static_cast<size_t>(tm * GI + gi) * 2048;
            for (int m = 0; m < m_valid; ++m) {
                const uint16_t* src_row = task.mid_bf16 + static_cast<size_t>(m_base + m) * task.I + col_base;
                for (int sub = 0; sub < 4; ++sub) {
                    _mm512_store_si512(
                        reinterpret_cast<__m512i*>(dst_g + sub * 512 + m * 32),
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_row + sub * 32))
                    );
                }
            }
            for (int m = m_valid; m < 16; ++m) {
                for (int sub = 0; sub < 4; ++sub) {
                    _mm512_store_si512(reinterpret_cast<__m512i*>(dst_g + sub * 512 + m * 32), _mm512_setzero_si512());
                }
            }
        }
    }
}

static void amx_swiglu_down_blocks_fp8(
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
    amx_linear_blocks_fp8(lt, task.thread_scratch, nb_start, nb_end);
}

}  // namespace

const DenseKernelVTable& get_dense_amx_kernels() {
    static const DenseKernelVTable tbl = {
        "amx",
        true,
        &amx_dense_init_thread,
        &amx_tile_bf16_input,
        &amx_linear_blocks_fp8,
        &amx_swiglu_up_groups_fp8,
        &amx_swiglu_down_blocks_fp8,
    };
    return tbl;
}

}  // namespace skylet_dense
