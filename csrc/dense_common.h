// Skylet Multi-ISA Pure-POD Common Definitions for Dense Offload Engine (`dense_common.h`)
// CRITICAL: Zero STL templates (`std::vector`, `std::string`, etc.) are instantiated here
// so translation units compiled with `-mavx512*` / `-mamx-*` never export higher-ISA inline
// template symbols into baseline `-msse4.2` / `-mavx2` units (100% ODR & SIGILL safe!).

#pragma once

#include <cstddef>
#include <cstdint>

namespace skylet_dense {

constexpr int kGroupSize = 128;

// Native FP8 (e4m3fn) Block Layout (2,048 B = 16 output channels x 128 input channels)
// VNNI-2 byte order:
//   vnni2[kp][2*c + 0] = w[n0 + c, g*128 + 2*kp + 0]
//   vnni2[kp][2*c + 1] = w[n0 + c, g*128 + 2*kp + 1]   (kp in 0..63, c in 0..15)
// Directly compatible with Intel AMX-BF16 (`_tile_dpbf16ps`), AVX-512 BF16 (`_mm512_dpbf16_ps`), and AVX2!
struct alignas(64) DenseBlockFP8G128 {
    uint8_t vnni2[64][32]; // 2,048 B (32 cache lines)
};
static_assert(sizeof(DenseBlockFP8G128) == 2048, "DenseBlockFP8G128 must be 2048 bytes");

struct DenseLinearTask {
    const uint16_t* x_bf16;            // [T, K] row-major BF16
    const uint16_t* x_tiled_bf16;      // [ceil(T/16), G, 2048] AMX-tiled BF16 (when T >= 4 & AMX active)
    const DenseBlockFP8G128* weights;  // [NB, G] where NB = N / 16, G = K / 128
    const float* scales;               // [N] per-output-channel FP32 scale
    const float* bias;                 // optional [N] FP32 bias (nullptr if no bias)
    uint16_t* out_bf16;                // [T, out_stride] BF16 output
    int T;
    int K;
    int N;
    int out_stride;
    bool nta_prefetch;
    bool add_to_output;                // if true, out_bf16 += result; else out_bf16 = result
};

struct DenseSwiGLUTask {
    const uint16_t* x_bf16;                // [T, H] row-major BF16
    const uint16_t* x_tiled_bf16;          // [ceil(T/16), GH, 2048] AMX-tiled BF16
    const DenseBlockFP8G128* gate_up_w;    // [NB_I * 2 * GH] laid out as [p = 0..NB_I-1][gu = 0..1][g = 0..GH-1]
    const float* gate_scale;               // [I] per-channel FP32 scale
    const float* up_scale;                 // [I] per-channel FP32 scale
    uint16_t* mid_bf16;                    // [T, I] row-major BF16 intermediate
    uint16_t* mid_tiled_bf16;              // [ceil(T/16), GI, 2048] AMX-tiled BF16 intermediate
    const DenseBlockFP8G128* down_w;       // [NB_H * GI] laid out as [nb = 0..NB_H-1][g = 0..GI-1]
    const float* down_scale;               // [H] per-channel FP32 scale
    uint16_t* out_bf16;                    // [T, H] row-major BF16 output
    float* thread_scratch;                 // per-thread [max_batch_t * 32] FP32 scratch
    int T;
    int H;                                 // e.g. 4096 (divisible by 128)
    int I;                                 // e.g. 12288, 9216, 3072 (divisible by 128)
    bool nta_prefetch;
    bool add_to_output;
};

struct DenseKernelVTable {
    const char* isa_name;
    bool uses_amx_tiles;
    void (*init_thread)();
    void (*tile_bf16_input)(
        const uint16_t* src_bf16,
        uint16_t* dst_tiled_bf16,
        int T,
        int K,
        int g_start,
        int g_end
    );
    void (*linear_blocks_fp8)(
        const DenseLinearTask& task,
        float* thread_scratch,
        int nb_start,
        int nb_end
    );
    void (*swiglu_up_groups_fp8)(
        const DenseSwiGLUTask& task,
        int gi_start,
        int gi_end
    );
    void (*swiglu_down_blocks_fp8)(
        const DenseSwiGLUTask& task,
        int nb_start,
        int nb_end
    );
};

const DenseKernelVTable& get_dense_avx2_kernels();
const DenseKernelVTable& get_dense_avx_vnni_kernels();
const DenseKernelVTable& get_dense_avx512_vnni_kernels();
const DenseKernelVTable& get_dense_avx512_bf16_kernels();
const DenseKernelVTable& get_dense_amx_kernels();

}  // namespace skylet_dense
