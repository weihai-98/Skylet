// Skylet Intel AMX (`AMX-INT8` + `AMX-BF16`) + AVX-512 Dual-Path Kernel Unit (`moe_kernels_amx.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mamx-tile -mamx-int8 -mamx-bf16 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512bf16 -mf16c -mbmi2`
// Targets: Intel Xeon 4th/5th/6th Gen (Sapphire / Emerald / Granite Rapids).
//
// Preserves 100% of v1's 2x2 double-buffered L1D `_tile_dpbusd` + 4-Acc VNNI INT4 fast path
// AND adds 2x2 double-buffered L1D `_tile_dpbf16ps` (`AMX-BF16`) + 4-Acc `_mm512_dpbf16_ps`
// zero-error Native FP8 (`e4m3fn`) execution!

#include "moe_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet {
namespace {

struct alignas(64) TileConfig {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};

static void amx_init_thread() {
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

static inline void quantize_row_fp32_g128_amx(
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

static void amx_gather_x(const MoEWorkspacePtrs& ws, int eid, bool is_fp8) {
    const int count = ws.expert_counts[eid];
    if (count < 4) return;
    const int s0 = ws.expert_offsets[eid];
    const int t0 = ws.expert_tile_offsets[eid];

    if (!is_fp8) {
        for (int m = 0; m < count; ++m) {
            const int tok = ws.sorted_tokens[s0 + m];
            std::memcpy(
                ws.sorted_x_scale + static_cast<size_t>(s0 + m) * kW13G,
                ws.x_scale + static_cast<size_t>(tok) * kW13G,
                kW13G * sizeof(float)
            );
            const uint8_t* src_row = ws.x_u8 + static_cast<size_t>(tok) * kHiddenSize;
            const int tile_m = t0 + (m >> 4);
            const int row_in_tile = m & 15;
            for (int g = 0; g < kW13G; ++g) {
                uint8_t* dst_tile0 = ws.tiled_x_ptr + static_cast<size_t>(tile_m * kW13G + g) * 2048 + row_in_tile * 64;
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_tile0),
                                   _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_row + g * 128)));
                _mm512_store_si512(reinterpret_cast<__m512i*>(dst_tile0 + 1024),
                                   _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_row + g * 128 + 64)));
            }
        }
    } else {
        // AMX-BF16: each g128 group has 128 BF16 = 4 sub-tiles of (16 rows x 32 BF16 = 1,024 B) = 4,096 B (2,048 uint16_t)
        for (int m = 0; m < count; ++m) {
            const int tok = ws.sorted_tokens[s0 + m];
            const uint16_t* src_row = ws.hidden_bf16 + static_cast<size_t>(tok) * kHiddenSize;
            const int tile_m = t0 + (m >> 4);
            const int row_in_tile = m & 15;
            for (int g = 0; g < kW13G; ++g) {
                uint16_t* dst_g = ws.tiled_x_bf16_ptr + static_cast<size_t>(tile_m * kW13G + g) * 2048 + row_in_tile * 32;
                for (int sub = 0; sub < 4; ++sub) {
                    _mm512_store_si512(
                        reinterpret_cast<__m512i*>(dst_g + sub * 512),
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src_row + g * 128 + sub * 32))
                    );
                }
            }
        }
    }
}

// ============================================================================
// 1) AMX-INT8 (`_tile_dpbusd`) + 4-Acc VNNI INT4 Path (100% v1 Parity)
// ============================================================================
static inline void unpack_block_to_vnni(
    const BlockG128& blk,
    int8_t dst0[16][64],
    int8_t dst1[16][64]
) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i bias8 = _mm512_set1_epi8(8);
    for (int r = 0; r < 8; ++r) {
        __m512i p0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(blk.packed_b0[r]));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst0[r]), _mm512_sub_epi8(_mm512_and_si512(p0, mask0f), bias8));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst0[r + 8]), _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f), bias8));

        __m512i p1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(blk.packed_b1[r]));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst1[r]), _mm512_sub_epi8(_mm512_and_si512(p1, mask0f), bias8));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst1[r + 8]), _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f), bias8));
    }
}

static inline void compute_pair_amx_int4_tiled(
    const BlockG128* __restrict__ blk_a,
    const BlockG128* __restrict__ blk_b,
    int G,
    int count,
    const uint8_t* __restrict__ x_tiled,
    const float* __restrict__ sx_contig,
    float* __restrict__ out_a,
    float* __restrict__ out_b
) {
    alignas(64) int8_t b_a0[2][16][64];
    alignas(64) int8_t b_a1[2][16][64];
    alignas(64) int8_t b_b0[2][16][64];
    alignas(64) int8_t b_b1[2][16][64];
    alignas(64) int32_t c_a0[16][16];
    alignas(64) int32_t c_b0[16][16];
    alignas(64) int32_t c_a1[16][16];
    alignas(64) int32_t c_b1[16][16];

    for (int m = 0; m < count; ++m) {
        _mm512_storeu_ps(out_a + m * 16, _mm512_setzero_ps());
        _mm512_storeu_ps(out_b + m * 16, _mm512_setzero_ps());
    }

    unpack_block_to_vnni(blk_a[0], b_a0[0], b_a1[0]);
    unpack_block_to_vnni(blk_b[0], b_b0[0], b_b1[0]);

    for (int g = 0; g < G; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 2 < G) {
            const char* pfa = reinterpret_cast<const char*>(&blk_a[g + 2]);
            const char* pfb = reinterpret_cast<const char*>(&blk_b[g + 2]);
            for (int cl = 0; cl < 1088; cl += 64) {
                _mm_prefetch(pfa + cl, _MM_HINT_T1);
                _mm_prefetch(pfb + cl, _MM_HINT_T1);
            }
        }
        if (g + 1 < G) {
            const char* pfa = reinterpret_cast<const char*>(&blk_a[g + 1]);
            const char* pfb = reinterpret_cast<const char*>(&blk_b[g + 1]);
            for (int cl = 0; cl < 1088; cl += 64) {
                _mm_prefetch(pfa + cl, _MM_HINT_T0);
                _mm_prefetch(pfb + cl, _MM_HINT_T0);
            }
        }

        __m512 sw_a = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(blk_a[g].scale_bf16))), 16));
        __m512i zp_a = _mm512_slli_epi32(
            _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(blk_a[g].sum_wq))), 7);
        __m512 sw_b = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(blk_b[g].scale_bf16))), 16));
        __m512i zp_b = _mm512_slli_epi32(
            _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(blk_b[g].sum_wq))), 7);

        bool unpacked_next = false;
        for (int pos = 0; pos < count; pos += 32) {
            const int rem = count - pos;
            const int t_m0 = pos >> 4;
            const uint8_t* tile_m0_0 = x_tiled + static_cast<size_t>(t_m0 * G + g) * 2048;
            const uint8_t* tile_m0_1 = tile_m0_0 + 1024;

            if (rem > 16) {
                const uint8_t* tile_m1_0 = x_tiled + static_cast<size_t>((t_m0 + 1) * G + g) * 2048;
                const uint8_t* tile_m1_1 = tile_m1_0 + 1024;

                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                _tile_loadd(6, b_a0[cur], 64);
                _tile_loadd(7, b_b0[cur], 64);
                _tile_loadd(4, tile_m0_0, 64);
                _tile_loadd(5, tile_m1_0, 64);
                _tile_dpbusd(0, 4, 6); _tile_dpbusd(1, 4, 7); _tile_dpbusd(2, 5, 6); _tile_dpbusd(3, 5, 7);

                _tile_loadd(6, b_a1[cur], 64);
                _tile_loadd(7, b_b1[cur], 64);
                _tile_loadd(4, tile_m0_1, 64);
                _tile_loadd(5, tile_m1_1, 64);
                _tile_dpbusd(0, 4, 6); _tile_dpbusd(1, 4, 7); _tile_dpbusd(2, 5, 6); _tile_dpbusd(3, 5, 7);

                _tile_stored(0, c_a0, 64); _tile_stored(1, c_b0, 64);
                _tile_stored(2, c_a1, 64); _tile_stored(3, c_b1, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_block_to_vnni(blk_a[g + 1], b_a0[nxt], b_a1[nxt]);
                    unpack_block_to_vnni(blk_b[g + 1], b_b0[nxt], b_b1[nxt]);
                    unpacked_next = true;
                }

                for (int m = 0; m < 16; ++m) {
                    __m512 sx = _mm512_set1_ps(sx_contig[static_cast<size_t>(pos + m) * G + g]);
                    __m512i ca = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_a0[m])), zp_a);
                    __m512i cb = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_b0[m])), zp_b);
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_cvtepi32_ps(ca), _mm512_mul_ps(sx, sw_a), _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_cvtepi32_ps(cb), _mm512_mul_ps(sx, sw_b), _mm512_loadu_ps(db)));
                }
                const int m1_valid = std::min(16, rem - 16);
                for (int m = 0; m < m1_valid; ++m) {
                    __m512 sx = _mm512_set1_ps(sx_contig[static_cast<size_t>(pos + 16 + m) * G + g]);
                    __m512i ca = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_a1[m])), zp_a);
                    __m512i cb = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_b1[m])), zp_b);
                    float* da = out_a + (pos + 16 + m) * 16;
                    float* db = out_b + (pos + 16 + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_cvtepi32_ps(ca), _mm512_mul_ps(sx, sw_a), _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_cvtepi32_ps(cb), _mm512_mul_ps(sx, sw_b), _mm512_loadu_ps(db)));
                }
            } else {
                _tile_zero(0); _tile_zero(1);
                _tile_loadd(4, tile_m0_0, 64); _tile_loadd(5, tile_m0_1, 64);
                _tile_loadd(6, b_a0[cur], 64); _tile_loadd(7, b_b0[cur], 64);
                _tile_dpbusd(0, 4, 6); _tile_dpbusd(1, 4, 7);
                _tile_loadd(6, b_a1[cur], 64); _tile_loadd(7, b_b1[cur], 64);
                _tile_dpbusd(0, 5, 6); _tile_dpbusd(1, 5, 7);
                _tile_stored(0, c_a0, 64); _tile_stored(1, c_b0, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_block_to_vnni(blk_a[g + 1], b_a0[nxt], b_a1[nxt]);
                    unpack_block_to_vnni(blk_b[g + 1], b_b0[nxt], b_b1[nxt]);
                    unpacked_next = true;
                }
                for (int m = 0; m < rem; ++m) {
                    __m512 sx = _mm512_set1_ps(sx_contig[static_cast<size_t>(pos + m) * G + g]);
                    __m512i ca = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_a0[m])), zp_a);
                    __m512i cb = _mm512_sub_epi32(_mm512_load_si512(reinterpret_cast<const __m512i*>(c_b0[m])), zp_b);
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_cvtepi32_ps(ca), _mm512_mul_ps(sx, sw_a), _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_cvtepi32_ps(cb), _mm512_mul_ps(sx, sw_b), _mm512_loadu_ps(db)));
                }
            }
        }
        if (!unpacked_next && (g + 1 < G)) {
            unpack_block_to_vnni(blk_a[g + 1], b_a0[nxt], b_a1[nxt]);
            unpack_block_to_vnni(blk_b[g + 1], b_b0[nxt], b_b1[nxt]);
        }
    }
}

static void amx_w13_chunk_int4(const MoEWorkspacePtrs& ws, int tid, int eid, int g128_idx) {
    const int count = ws.expert_counts[eid];
    if (!ws.use_amx_tiles || count < 4) {
        get_avx512_bf16_kernels().w13_chunk_int4(ws, tid, eid, g128_idx);
        return;
    }
    const int s0 = ws.expert_offsets[eid];
    const int t0 = ws.expert_tile_offsets[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const int col_base = g128_idx * 128;

    const uint8_t* x_tiled = ws.tiled_x_ptr + static_cast<size_t>(t0 * kW13G) * 2048;
    const float* sx_contig = ws.sorted_x_scale + static_cast<size_t>(s0) * kW13G;
    float* gate_buf = ws.thread_buf_a[tid];
    float* up_buf = ws.thread_buf_b[tid];

    for (int p = pair_start; p < pair_end; ++p) {
        compute_pair_amx_int4_tiled(ew.w13_pairs[p][0], ew.w13_pairs[p][1], kW13G, count, x_tiled, sx_contig, gate_buf, up_buf);
        for (int m = 0; m < count; ++m) {
            __m512 g = _mm512_loadu_ps(gate_buf + m * 16);
            __m512 u = _mm512_loadu_ps(up_buf + m * 16);
            _mm512_storeu_ps(ws.mid_f32 + static_cast<size_t>(s0 + m) * kInterSize + p * 16, silu_mul_amx(g, u));
        }
    }
    for (int m = 0; m < count; ++m) {
        const size_t sl = static_cast<size_t>(s0 + m);
        uint8_t* mu8 = ws.mid_u8 + sl * kInterStride + col_base;
        quantize_row_fp32_g128_amx(ws.mid_f32 + sl * kInterSize + col_base, mu8, ws.mid_scale + sl * kW2G + g128_idx, 128);
        const int tile_m = t0 + (m >> 4);
        const int row_in_tile = m & 15;
        uint8_t* dst_t = ws.tiled_mid_ptr + static_cast<size_t>(tile_m * kW2G + g128_idx) * 2048 + row_in_tile * 64;
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst_t), _mm512_loadu_si512(reinterpret_cast<const __m512i*>(mu8)));
        _mm512_store_si512(reinterpret_cast<__m512i*>(dst_t + 1024), _mm512_loadu_si512(reinterpret_cast<const __m512i*>(mu8 + 64)));
    }
}

static void amx_w2_chunk_int4(const MoEWorkspacePtrs& ws, int tid, int eid, int nb_start, int nb_end) {
    const int count = ws.expert_counts[eid];
    if (!ws.use_amx_tiles || count < 4) {
        get_avx512_bf16_kernels().w2_chunk_int4(ws, tid, eid, nb_start, nb_end);
        return;
    }
    const int s0 = ws.expert_offsets[eid];
    const int t0 = ws.expert_tile_offsets[eid];
    const ExpertWeightsINT4& ew = ws.layer_w_int4[eid];
    const uint8_t* x_tiled = ws.tiled_mid_ptr + static_cast<size_t>(t0 * kW2G) * 2048;
    const float* sx_contig = ws.mid_scale + static_cast<size_t>(s0) * kW2G;
    float* out_a = ws.thread_buf_a[tid];
    float* out_b = ws.thread_buf_b[tid];

    for (int nb = nb_start; nb < nb_end; nb += 2) {
        compute_pair_amx_int4_tiled(ew.w2[nb], ew.w2[nb + 1], kW2G, count, x_tiled, sx_contig, out_a, out_b);
        for (int m = 0; m < count; ++m) {
            float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + m) * kHiddenSize + nb * 16;
            _mm512_storeu_ps(dst, _mm512_loadu_ps(out_a + m * 16));
            _mm512_storeu_ps(dst + 16, _mm512_loadu_ps(out_b + m * 16));
        }
    }
}

// ============================================================================
// 2) Hardware AMX-BF16 (`_tile_dpbf16ps`) Native FP8 Zero-Error Path
// ============================================================================
static inline void unpack_fp8_block_to_amx_bf16(
    const BlockFP8G128& blk,
    uint16_t dst[4][16][32], // 4 sub-tiles x (16 rows x 64 bytes) = 4,096 B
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

static inline void compute_pair_amx_fp8_tiled(
    const BlockFP8G128* __restrict__ blk_a,
    const float* __restrict__ sc_a,
    const BlockFP8G128* __restrict__ blk_b,
    const float* __restrict__ sc_b,
    int G,
    int count,
    const uint16_t* __restrict__ x_tiled_bf16, // [num_tiles_e, G, 4, 16, 32]
    float* __restrict__ out_a,
    float* __restrict__ out_b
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

    for (int m = 0; m < count; ++m) {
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

        __m512 sw_a = _mm512_set1_ps(sc_a[g]);
        __m512 sw_b = _mm512_set1_ps(sc_b[g]);
        bool unpacked_next = false;

        for (int pos = 0; pos < count; pos += 32) {
            const int rem = count - pos;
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

                _tile_stored(0, c_a0, 64);
                _tile_stored(1, c_b0, 64);
                _tile_stored(2, c_a1, 64);
                _tile_stored(3, c_b1, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
                    unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
                    unpacked_next = true;
                }

                for (int m = 0; m < 16; ++m) {
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_load_ps(c_a0[m]), sw_a, _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_load_ps(c_b0[m]), sw_b, _mm512_loadu_ps(db)));
                }
                const int m1_valid = std::min(16, rem - 16);
                for (int m = 0; m < m1_valid; ++m) {
                    float* da = out_a + (pos + 16 + m) * 16;
                    float* db = out_b + (pos + 16 + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_load_ps(c_a1[m]), sw_a, _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_load_ps(c_b1[m]), sw_b, _mm512_loadu_ps(db)));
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
                _tile_stored(0, c_a0, 64);
                _tile_stored(1, c_b0, 64);

                if (!unpacked_next && (g + 1 < G)) {
                    unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
                    unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
                    unpacked_next = true;
                }
                for (int m = 0; m < rem; ++m) {
                    float* da = out_a + (pos + m) * 16;
                    float* db = out_b + (pos + m) * 16;
                    _mm512_storeu_ps(da, _mm512_fmadd_ps(_mm512_load_ps(c_a0[m]), sw_a, _mm512_loadu_ps(da)));
                    _mm512_storeu_ps(db, _mm512_fmadd_ps(_mm512_load_ps(c_b0[m]), sw_b, _mm512_loadu_ps(db)));
                }
            }
        }
        if (!unpacked_next && (g + 1 < G)) {
            unpack_fp8_block_to_amx_bf16(blk_a[g + 1], b_a[nxt], sub_lut);
            unpack_fp8_block_to_amx_bf16(blk_b[g + 1], b_b[nxt], sub_lut);
        }
    }
}

static void amx_w13_chunk_fp8(const MoEWorkspacePtrs& ws, int tid, int eid, int g128_idx) {
    const int count = ws.expert_counts[eid];
    if (!ws.use_amx_tiles || count < 4) {
        get_avx512_bf16_kernels().w13_chunk_fp8(ws, tid, eid, g128_idx);
        return;
    }
    const int s0 = ws.expert_offsets[eid];
    const int t0 = ws.expert_tile_offsets[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];
    const int pair_start = g128_idx * 8;
    const int pair_end = pair_start + 8;
    const int col_base = g128_idx * 128;

    const uint16_t* x_tiled = ws.tiled_x_bf16_ptr + static_cast<size_t>(t0 * kW13G) * 2048;
    float* gate_buf = ws.thread_buf_a[tid];
    float* up_buf = ws.thread_buf_b[tid];

    for (int p = pair_start; p < pair_end; ++p) {
        compute_pair_amx_fp8_tiled(
            ew.w13_pairs[p][0], ew.scale_gate[g128_idx],
            ew.w13_pairs[p][1], ew.scale_up[g128_idx],
            kW13G, count, x_tiled, gate_buf, up_buf
        );
        for (int m = 0; m < count; ++m) {
            __m512 g = _mm512_loadu_ps(gate_buf + m * 16);
            __m512 u = _mm512_loadu_ps(up_buf + m * 16);
            __m512 act = silu_mul_amx(g, u);
            uint16_t* dst = ws.mid_bf16 + static_cast<size_t>(s0 + m) * kInterStride + p * 16;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
        }
    }
    // Tile 128 BF16 columns (4 sub-tiles of 32 BF16) into `tiled_mid_bf16_ptr` for AMX-BF16 W2!
    for (int m = 0; m < count; ++m) {
        const size_t sl = static_cast<size_t>(s0 + m);
        const uint16_t* mbf = ws.mid_bf16 + sl * kInterStride + col_base;
        const int tile_m = t0 + (m >> 4);
        const int row_in_tile = m & 15;
        uint16_t* dst_g = ws.tiled_mid_bf16_ptr + static_cast<size_t>(tile_m * kW2G + g128_idx) * 2048 + row_in_tile * 32;
        for (int sub = 0; sub < 4; ++sub) {
            _mm512_store_si512(
                reinterpret_cast<__m512i*>(dst_g + sub * 512),
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(mbf + sub * 32))
            );
        }
    }
}

static void amx_w2_chunk_fp8(const MoEWorkspacePtrs& ws, int tid, int eid, int nb_start, int nb_end) {
    const int count = ws.expert_counts[eid];
    if (!ws.use_amx_tiles || count < 4) {
        get_avx512_bf16_kernels().w2_chunk_fp8(ws, tid, eid, nb_start, nb_end);
        return;
    }
    const int s0 = ws.expert_offsets[eid];
    const int t0 = ws.expert_tile_offsets[eid];
    const ExpertWeightsFP8& ew = ws.layer_w_fp8[eid];
    const uint16_t* x_tiled = ws.tiled_mid_bf16_ptr + static_cast<size_t>(t0 * kW2G) * 2048;
    float* out_a = ws.thread_buf_a[tid];
    float* out_b = ws.thread_buf_b[tid];

    for (int nb = nb_start; nb < nb_end; nb += 2) {
        compute_pair_amx_fp8_tiled(
            ew.w2[nb], ew.scale_down[nb >> 3],
            ew.w2[nb + 1], ew.scale_down[(nb + 1) >> 3],
            kW2G, count, x_tiled, out_a, out_b
        );
        for (int m = 0; m < count; ++m) {
            float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + m) * kHiddenSize + nb * 16;
            _mm512_storeu_ps(dst, _mm512_loadu_ps(out_a + m * 16));
            _mm512_storeu_ps(dst + 16, _mm512_loadu_ps(out_b + m * 16));
        }
    }
}

}  // namespace

const KernelVTable& get_amx_kernels() {
    static KernelVTable tbl = []() {
        KernelVTable base = get_avx512_bf16_kernels();
        base.isa_name = "amx";
        base.init_thread = &amx_init_thread;
        base.gather_amx_x = &amx_gather_x;
        base.w13_chunk_int4 = &amx_w13_chunk_int4;
        base.w2_chunk_int4 = &amx_w2_chunk_int4;
        base.w13_chunk_fp8 = &amx_w13_chunk_fp8;
        base.w2_chunk_fp8 = &amx_w2_chunk_fp8;
        return base;
    }();
    return tbl;
}

}  // namespace skylet
