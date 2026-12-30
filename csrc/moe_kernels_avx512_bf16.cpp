// Skylet AVX-512 BF16 + AVX-512 VNNI Kernel Unit (`moe_kernels_avx512_bf16.cpp`)
// Compiled strictly with: `-O3 -std=c++20 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512bf16 -mf16c -mbmi2`
// First-class target: AMD Ryzen 7000 / 8000 / 9000 Series (Zen 4 & Zen 5) without Intel AMX!
//
// Features:
// - Native FP8 (e4m3fn): 6-instruction branchless ZMM unpack `32 x e4m3fn -> 32 x BF16`
//   (100% exact for +/-0, all 7 FP8 subnormals via in-register `vpermw`, and all 119 normals!)
//   directly driving 4-accumulator hardware `_mm512_dpbf16_ps` (`vdpbf16ps`) with zero memory
//   round-trip and zero dynamic activation quantization error!
// - INT4 (g128): Inherits 512-bit VNNI `_mm512_dpbusd_epi32` + hardware `_mm512_cvtne2ps_pbh` reduction.

#include "moe_common.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace skylet {
namespace {

static inline __m512 fast_exp_neg_bf16u(__m512 x) {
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

static inline __m512 silu_mul_bf16u(__m512 gate, __m512 up) {
    return _mm512_mul_ps(_mm512_div_ps(gate, _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_neg_bf16u(gate))), up);
}

// Convert 32 x e4m3fn bytes -> 32 x exact IEEE BF16 (__m512bh) in 6 branchless ZMM instructions!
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

static inline __m512i make_e4m3_subnorm_bf16_lut() {
    // Exact BF16 representations of m * 2^-9 for m in 0..7
    alignas(64) static constexpr uint16_t kLut[32] = {
        0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0
    };
    return _mm512_load_si512(reinterpret_cast<const __m512i*>(kLut));
}

// AVX512-BF16 reads hidden_bf16 directly without BF16->FP32 input conversion!
static void avx512_bf16_prepare_input_fp8(const MoEWorkspacePtrs&, int) {}

template <int ME>
static inline void compute_pair_fp8_dpbf16(
    const BlockFP8G128* __restrict__ blk_a,
    const float* __restrict__ sc_a,
    const BlockFP8G128* __restrict__ blk_b,
    const float* __restrict__ sc_b,
    int G,
    const uint16_t* const* __restrict__ x_bf16_rows, // [ME] -> [G * 128] BF16
    __m512 acc_a[ME],
    __m512 acc_b[ME],
    bool nta_pf
) {
    const __m512i sub_lut = make_e4m3_subnorm_bf16_lut();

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

        // Two independent FP32 accumulators per block/token hide vdpbf16ps 6-cycle latency!
        __m512 ga0[ME], ga1[ME], gb0[ME], gb1[ME];
        for (int m = 0; m < ME; ++m) {
            ga0[m] = _mm512_setzero_ps();
            ga1[m] = _mm512_setzero_ps();
            gb0[m] = _mm512_setzero_ps();
            gb1[m] = _mm512_setzero_ps();
        }

        const int pair_off = g * 64; // 64 uint32 BF16-pairs = 128 BF16 elements
        for (int kp = 0; kp < 64; kp += 2) {
            __m512bh wa0 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.vnni2[kp])), sub_lut);
            __m512bh wb0 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.vnni2[kp])), sub_lut);
            __m512bh wa1 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(ba.vnni2[kp + 1])), sub_lut);
            __m512bh wb1 = cvt_e4m3x32_to_bf16_zmm(_mm256_load_si256(reinterpret_cast<const __m256i*>(bb.vnni2[kp + 1])), sub_lut);

            for (int m = 0; m < ME; ++m) {
                const int32_t* xp = reinterpret_cast<const int32_t*>(x_bf16_rows[m]) + pair_off;
                __m512bh x0 = (__m512bh)(_mm512_set1_epi32(xp[kp]));
                __m512bh x1 = (__m512bh)(_mm512_set1_epi32(xp[kp + 1]));
                ga0[m] = _mm512_dpbf16_ps(ga0[m], x0, wa0);
                gb0[m] = _mm512_dpbf16_ps(gb0[m], x0, wb0);
                ga1[m] = _mm512_dpbf16_ps(ga1[m], x1, wa1);
                gb1[m] = _mm512_dpbf16_ps(gb1[m], x1, wb1);
            }
        }

        __m512 swa = _mm512_set1_ps(sc_a[g]);
        __m512 swb = _mm512_set1_ps(sc_b[g]);
        for (int m = 0; m < ME; ++m) {
            acc_a[m] = _mm512_fmadd_ps(_mm512_add_ps(ga0[m], ga1[m]), swa, acc_a[m]);
            acc_b[m] = _mm512_fmadd_ps(_mm512_add_ps(gb0[m], gb1[m]), swb, acc_b[m]);
        }
    }
}

static void avx512_bf16_w13_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int g128_idx) {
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
                const uint16_t* xp[4];
                for (int m = 0; m < 4; ++m) {
                    xp[m] = ws.hidden_bf16 + static_cast<size_t>(ws.sorted_tokens[s0 + pos + m]) * kHiddenSize;
                }
                __m512 g[4], u[4];
                compute_pair_fp8_dpbf16<4>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    __m512 act = silu_mul_bf16u(g[m], u[m]);
                    uint16_t* dst = ws.mid_bf16 + static_cast<size_t>(s0 + pos + m) * kInterStride + p * 16;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint16_t* xp[2];
                for (int m = 0; m < 2; ++m) {
                    xp[m] = ws.hidden_bf16 + static_cast<size_t>(ws.sorted_tokens[s0 + pos + m]) * kHiddenSize;
                }
                __m512 g[2], u[2];
                compute_pair_fp8_dpbf16<2>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    __m512 act = silu_mul_bf16u(g[m], u[m]);
                    uint16_t* dst = ws.mid_bf16 + static_cast<size_t>(s0 + pos + m) * kInterStride + p * 16;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                }
                pos += 2;
            } else {
                const uint16_t* xp[1] = {ws.hidden_bf16 + static_cast<size_t>(ws.sorted_tokens[s0 + pos]) * kHiddenSize};
                __m512 g[1], u[1];
                compute_pair_fp8_dpbf16<1>(ew.w13_pairs[p][0], sc_g, ew.w13_pairs[p][1], sc_u, kW13G, xp, g, u, ws.use_nta_prefetch);
                __m512 act = silu_mul_bf16u(g[0], u[0]);
                uint16_t* dst = ws.mid_bf16 + static_cast<size_t>(s0 + pos) * kInterStride + p * 16;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), (__m256i)_mm512_cvtneps_pbh(act));
                pos += 1;
            }
        }
    }
}

static void avx512_bf16_w2_chunk_fp8(const MoEWorkspacePtrs& ws, int, int eid, int nb_start, int nb_end) {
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
                const uint16_t* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = ws.mid_bf16 + static_cast<size_t>(s0 + pos + m) * kInterStride;
                __m512 a0[4], a1[4];
                compute_pair_fp8_dpbf16<4>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 4; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 4;
            } else if (rem >= 2) {
                const uint16_t* xp[2];
                for (int m = 0; m < 2; ++m) xp[m] = ws.mid_bf16 + static_cast<size_t>(s0 + pos + m) * kInterStride;
                __m512 a0[2], a1[2];
                compute_pair_fp8_dpbf16<2>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                for (int m = 0; m < 2; ++m) {
                    float* dst = ws.slot_out_f32 + static_cast<size_t>(s0 + pos + m) * kHiddenSize + nb * 16;
                    _mm512_storeu_ps(dst, a0[m]);
                    _mm512_storeu_ps(dst + 16, a1[m]);
                }
                pos += 2;
            } else {
                size_t sl = static_cast<size_t>(s0 + pos);
                const uint16_t* xp[1] = {ws.mid_bf16 + sl * kInterStride};
                __m512 a0[1], a1[1];
                compute_pair_fp8_dpbf16<1>(ew.w2[nb], sc_d0, ew.w2[nb + 1], sc_d1, kW2G, xp, a0, a1, ws.use_nta_prefetch);
                float* dst = ws.slot_out_f32 + sl * kHiddenSize + nb * 16;
                _mm512_storeu_ps(dst, a0[0]);
                _mm512_storeu_ps(dst + 16, a1[0]);
                pos += 1;
            }
        }
    }
}

static void avx512_bf16_reduce_chunk(const MoEWorkspacePtrs& ws, int t, int col0, int col1) {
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
        __m512bh bf = _mm512_cvtne2ps_pbh(sum1, sum0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_bf16 + c), (__m512i)bf);
    }
}

}  // namespace

const KernelVTable& get_avx512_bf16_kernels() {
    static KernelVTable tbl = []() {
        KernelVTable base = get_avx512_vnni_kernels();
        base.isa_name = "avx512_bf16";
        base.prepare_input_fp8 = &avx512_bf16_prepare_input_fp8;
        base.w13_chunk_fp8 = &avx512_bf16_w13_chunk_fp8;
        base.w2_chunk_fp8 = &avx512_bf16_w2_chunk_fp8;
        base.reduce_chunk = &avx512_bf16_reduce_chunk;
        return base;
    }();
    return tbl;
}

}  // namespace skylet
