// Skylet Multi-ISA Pure-POD Common Definitions (`moe_common.h`)
// CRITICAL: Zero STL templates (`std::vector`, `std::string`, etc.) are instantiated here
// so translation units compiled with `-mavx512*` / `-mamx-*` never export higher-ISA inline
// template symbols into baseline `-msse4.2` / `-mavx2` units (100% ODR & SIGILL safe!).

#pragma once

#include <cstddef>
#include <cstdint>

namespace skylet {

constexpr int kHiddenSize = 2048;
constexpr int kInterSize = 512;
constexpr int kHiddenStride = kHiddenSize + 64; // 2112 elements/bytes (odd cache lines: 33)
constexpr int kInterStride = kInterSize + 64;   // 576 elements/bytes (odd cache lines: 9)
constexpr int kW13N = 1024;                     // 512 gate + 512 up
constexpr int kW13K = 2048;
constexpr int kW2N = 2048;
constexpr int kW2K = 512;
constexpr int kGroupSize = 128;
constexpr int kW13NB = kW13N / 16;              // 64 blocks (32 gate+up pairs)
constexpr int kW13G = kW13K / kGroupSize;       // 16 groups
constexpr int kW2NB = kW2N / 16;                // 128 blocks
constexpr int kW2G = kW2K / kGroupSize;         // 4 groups

// 1) INT4 (g128) Weight Layout (1,088 B per block, 1,671,168 B per expert; 100% compatible with v1 .amx4 shards)
struct alignas(64) BlockG128 {
    uint8_t packed_b0[8][64];
    uint8_t packed_b1[8][64];
    uint16_t scale_bf16[16];
    int16_t sum_wq[16];
};
static_assert(sizeof(BlockG128) == 1088, "BlockG128 must be 1088 bytes");

struct alignas(64) ExpertWeightsINT4 {
    BlockG128 w13_pairs[32][2][kW13G]; // 1,114,112 B
    BlockG128 w2[kW2NB][kW2G];         //   557,056 B
};
static_assert(sizeof(ExpertWeightsINT4) == 1671168, "ExpertWeightsINT4 size mismatch");

// 2) Native FP8 (e4m3fn) Zero-Error Block Layout (2,048 B per block, 3,146,752 B per expert)
// Preserves original Qwen4-35B-A3B-FP8 float8_e4m3fn bytes & exact [128, 128] float32 weight_scale_inv!
// VNNI-2 byte order: vnni2[kp][2*c + 0] = w[n0+c, g*128 + 2*kp], vnni2[kp][2*c + 1] = w[n0+c, g*128 + 2*kp + 1]
struct alignas(64) BlockFP8G128 {
    uint8_t vnni2[64][32]; // 2,048 B (32 cache lines)
};
static_assert(sizeof(BlockFP8G128) == 2048, "BlockFP8G128 must be 2048 bytes");

struct alignas(64) ExpertWeightsFP8 {
    BlockFP8G128 w13_pairs[32][2][kW13G]; // 2,097,152 B (2.00 MiB)
    BlockFP8G128 w2[kW2NB][kW2G];         // 1,048,576 B (1.00 MiB)
    float scale_gate[4][kW13G];           // 256 B: exact [512/128, 2048/128] float32 block scales
    float scale_up[4][kW13G];             // 256 B: exact [512/128, 2048/128] float32 block scales
    float scale_down[16][kW2G];           // 256 B: exact [2048/128, 512/128] float32 block scales
    uint8_t reserved_pad[256];            // pad 768 B -> 1024 B (64B aligned)
};
static_assert(sizeof(ExpertWeightsFP8) == 3146752, "ExpertWeightsFP8 size mismatch");

// Plain-C workspace pointer bundle passed across ISA boundaries
struct MoEWorkspacePtrs {
    const uint16_t* hidden_bf16;
    uint16_t* out_bf16;
    const int32_t* slot_to_sorted;
    const float* topk_w;
    const int32_t* sorted_tokens;
    const int32_t* expert_offsets;
    const int32_t* expert_counts;
    const int32_t* expert_tile_offsets;

    // INT4 activations & AMX INT8 tile buffers
    uint8_t* x_u8;
    float* x_scale;
    uint8_t* tiled_x_ptr;
    float* sorted_x_scale;
    uint8_t* mid_u8;
    uint8_t* tiled_mid_ptr;
    float* mid_scale;

    // FP8 / FP32 / BF16 activations & AMX-BF16 tile buffers
    float* x_f32;
    uint16_t* tiled_x_bf16_ptr;
    float* mid_f32;
    uint16_t* mid_bf16;
    uint16_t* tiled_mid_bf16_ptr;

    // Output & thread-local buffers
    float* slot_out_f32;
    float* const* thread_buf_a;
    float* const* thread_buf_b;

    const ExpertWeightsINT4* layer_w_int4;
    const ExpertWeightsFP8* layer_w_fp8;

    int T;
    int topk;
    bool use_amx_tiles;
    bool use_nta_prefetch;
};

struct KernelVTable {
    const char* isa_name;
    void (*init_thread)();
    void (*prepare_input_int4)(const MoEWorkspacePtrs& ws, int t);
    void (*prepare_input_fp8)(const MoEWorkspacePtrs& ws, int t);
    void (*gather_amx_x)(const MoEWorkspacePtrs& ws, int eid, bool is_fp8);
    void (*w13_chunk_int4)(const MoEWorkspacePtrs& ws, int tid, int eid, int g128_idx);
    void (*w2_chunk_int4)(const MoEWorkspacePtrs& ws, int tid, int eid, int nb_start, int nb_end);
    void (*w13_chunk_fp8)(const MoEWorkspacePtrs& ws, int tid, int eid, int g128_idx);
    void (*w2_chunk_fp8)(const MoEWorkspacePtrs& ws, int tid, int eid, int nb_start, int nb_end);
    void (*reduce_chunk)(const MoEWorkspacePtrs& ws, int t, int col0, int col1);
};

// Per-ISA VTable getters (each implemented in its own isolated compilation unit)
const KernelVTable& get_avx2_kernels();
const KernelVTable& get_avx_vnni_kernels();
const KernelVTable& get_avx512_vnni_kernels();
const KernelVTable& get_avx512_bf16_kernels();
const KernelVTable& get_amx_kernels();

}  // namespace skylet
