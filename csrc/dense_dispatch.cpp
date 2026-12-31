// Skylet Baseline-ISA Dense Offload Dispatcher, Pinned Thread Pool & First-Touch NUMA Packer (`dense_dispatch.cpp`)
// CRITICAL: Compiled strictly with baseline `-O3 -std=c++20 -msse4.2 -fopenmp` (ZERO `-mavx*` / `-mamx*`!)

#include "dense_common.h"

#include <torch/extension.h>
#include <cpuid.h>
#include <emmintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef ARCH_GET_XCOMP_PERM
#define ARCH_GET_XCOMP_PERM 0x1022
#endif
#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif

namespace skylet_dense {
namespace {

static inline uint64_t read_xcr0() {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
}

static bool request_amx_permission() {
    long rc = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
    if (rc != 0) {
        unsigned long bitmask = 0;
        long rc2 = syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask);
        if (rc2 == 0 && (bitmask & (1UL << XFEATURE_XTILEDATA))) {
            return true;
        }
        return false;
    }
    return true;
}

struct CpuIsaSupport {
    bool avx2 = false;
    bool avx_vnni = false;
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
    bool amx = false;
};

static CpuIsaSupport detect_cpu_isa(bool req_amx) {
    CpuIsaSupport s;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return s;

    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if (!(ecx & (1U << 27))) return s;
    const bool avx = (ecx & (1U << 28)) != 0;
    const bool fma = (ecx & (1U << 12)) != 0;
    const bool f16c = (ecx & (1U << 29)) != 0;

    const uint64_t xcr0 = read_xcr0();
    const bool os_avx = ((xcr0 & 0x6ULL) == 0x6ULL);
    const bool os_avx512 = os_avx && ((xcr0 & 0xE0ULL) == 0xE0ULL);
    const bool os_amx = os_avx512 && ((xcr0 & (3ULL << 17)) == (3ULL << 17));

    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
    const bool avx2 = (ebx7 & (1U << 5)) != 0;
    const bool bmi2 = (ebx7 & (1U << 8)) != 0;
    const bool avx512f = (ebx7 & (1U << 16)) != 0;
    const bool avx512bw = (ebx7 & (1U << 30)) != 0;
    const bool avx512vl = (ebx7 & (1U << 31)) != 0;
    const bool avx512_vnni = (ecx7 & (1U << 11)) != 0;
    const bool amx_bf16 = (edx7 & (1U << 22)) != 0;
    const bool amx_tile = (edx7 & (1U << 24)) != 0;
    const bool amx_int8 = (edx7 & (1U << 25)) != 0;

    bool avx_vnni = false;
    bool avx512_bf16 = false;
    if (eax7 >= 1) {
        unsigned int eax7_1 = 0, ebx7_1 = 0, ecx7_1 = 0, edx7_1 = 0;
        __cpuid_count(7, 1, eax7_1, ebx7_1, ecx7_1, edx7_1);
        avx_vnni = (eax7_1 & (1U << 4)) != 0;
        avx512_bf16 = (eax7_1 & (1U << 5)) != 0;
    }

    s.avx2 = os_avx && avx && fma && f16c && avx2 && bmi2;
    s.avx_vnni = s.avx2 && avx_vnni;
    s.avx512_vnni = s.avx2 && os_avx512 && avx512f && avx512bw && avx512vl && avx512_vnni;
    s.avx512_bf16 = s.avx512_vnni && avx512_bf16;
    if (s.avx512_bf16 && os_amx && amx_tile && amx_int8 && amx_bf16) {
        s.amx = req_amx ? request_amx_permission() : true;
    }
    return s;
}

static const DenseKernelVTable* resolve_dense_vtable(std::string req) {
    if (req.empty() || req == "auto") {
        const char* env_isa = std::getenv("SKYLET_FORCE_CPU_ISA");
        req = (env_isa && env_isa[0] != '\0') ? env_isa : "auto";
    }
    for (char& ch : req) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    const bool want_amx = (req == "auto" || req == "amx");
    const CpuIsaSupport sup = detect_cpu_isa(want_amx);
    if (!sup.avx2) {
        throw std::runtime_error("SkyletDenseEngine requires at least AVX2 + FMA + F16C + BMI2.");
    }
    if (req == "amx" && sup.amx) return &get_dense_amx_kernels();
    if ((req == "avx512_bf16" || req == "avx512") && sup.avx512_bf16) return &get_dense_avx512_bf16_kernels();
    if ((req == "avx512_vnni" || req == "avx512") && sup.avx512_vnni) return &get_dense_avx512_vnni_kernels();
    if (req == "avx_vnni") {
        // Also allow forcing avx_vnni simulation on AVX-512/AMX Xeon/Zen CPUs whose base instructions match AVX2+FMA+F16C+BMI2
        if (sup.avx_vnni || sup.avx512_vnni) return &get_dense_avx_vnni_kernels();
        return &get_dense_avx2_kernels();
    }
    if (req == "avx2") return &get_dense_avx2_kernels();
    if (sup.amx) return &get_dense_amx_kernels();
    if (sup.avx512_bf16) return &get_dense_avx512_bf16_kernels();
    if (sup.avx512_vnni) return &get_dense_avx512_vnni_kernels();
    if (sup.avx_vnni) return &get_dense_avx_vnni_kernels();
    return &get_dense_avx2_kernels();
}

static void pin_current_thread(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

static void* alloc_aligned_mmap(size_t nbytes) {
    size_t page_sz = 2 * 1024 * 1024;
    size_t alloc_sz = ((nbytes + page_sz - 1) / page_sz) * page_sz;
    void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        throw std::bad_alloc();
    }
#ifdef MADV_HUGEPAGE
    ::madvise(p, alloc_sz, MADV_HUGEPAGE);
#endif
    return p;
}

static void free_aligned_mmap(void* p, size_t nbytes) {
    if (!p || nbytes == 0) return;
    size_t page_sz = 2 * 1024 * 1024;
    size_t alloc_sz = ((nbytes + page_sz - 1) / page_sz) * page_sz;
    ::munmap(p, alloc_sz);
}

static inline void pack_row_block16_vnni2(
    const uint8_t* src_rows_nk, // [N_total, K], starting at row n0 (16 rows)
    int K,
    DenseBlockFP8G128* dst_blocks // [K / 128]
) {
    const int G = K / kGroupSize;
    for (int g = 0; g < G; ++g) {
        DenseBlockFP8G128& blk = dst_blocks[g];
        const int k_base = g * 128;
        for (int kp = 0; kp < 64; ++kp) {
            for (int c = 0; c < 16; ++c) {
                const uint8_t* rptr = src_rows_nk + static_cast<size_t>(c) * K + k_base + 2 * kp;
                blk.vnni2[kp][2 * c + 0] = rptr[0];
                blk.vnni2[kp][2 * c + 1] = rptr[1];
            }
        }
    }
}

struct PackedLinearSlot {
    DenseBlockFP8G128* weights = nullptr;
    size_t weights_bytes = 0;
    std::vector<float> scales;
    std::vector<float> bias;
    int N = 0;
    int K = 0;
};

struct PackedSwiGLUSlot {
    DenseBlockFP8G128* gate_up_w = nullptr;
    size_t gate_up_bytes = 0;
    DenseBlockFP8G128* down_w = nullptr;
    size_t down_bytes = 0;
    std::vector<float> gate_scale;
    std::vector<float> up_scale;
    std::vector<float> down_scale;
    int H = 0;
    int I = 0;
};

enum WorkPhase : int {
    kPhaseIdle = 0,
    kPhasePackLinear = 1,
    kPhasePackMLP = 2,
    kPhaseTileInput = 3,
    kPhaseLinearFwd = 4,
    kPhaseSwiGLUUp = 5,
    kPhaseSwiGLUDown = 6,
    kPhaseFullSwiGLUMlpAsync = 7,
};

}  // namespace

class SkyletDenseEngine {
public:
    static constexpr int kMicroBatchT = 256;

    SkyletDenseEngine(
        int max_mlp_slots,
        int max_linear_slots,
        const std::vector<int>& core_ids,
        const std::string& force_isa = "auto"
    )
        : num_threads_(static_cast<int>(core_ids.size())),
          core_ids_(core_ids),
          mlp_slots_(max_mlp_slots),
          linear_slots_(max_linear_slots) {
        if (num_threads_ <= 0) {
            throw std::invalid_argument("SkyletDenseEngine requires >= 1 core_ids");
        }
        vtable_ = resolve_dense_vtable(force_isa);
        const char* spin_env = std::getenv("SKYLET_DENSE_SPIN_ITERS");
        spin_iters_ = (spin_env && spin_env[0] != '\0') ? std::atoi(spin_env) : 250000;

        thread_scratch_.resize(num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            thread_scratch_[t].resize(static_cast<size_t>(kMicroBatchT) * 32 + 64, 0.0f);
        }
        ensure_workspace(4096, 12288);

        const char* async_env = std::getenv("SKYLET_DENSE_ASYNC_WORKERS");
        dedicated_workers_ = (async_env && async_env[0] == '1');

        stop_.store(false, std::memory_order_relaxed);
        phase_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        barrier_1_.store(0, std::memory_order_relaxed);
        barrier_2_.store(0, std::memory_order_relaxed);
        ready_workers_.store(0, std::memory_order_relaxed);

        const int first_worker_tid = dedicated_workers_ ? 0 : 1;
        const int expected_workers = num_threads_ - first_worker_tid;
        for (int tid = first_worker_tid; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
        if (!dedicated_workers_) {
            vtable_->init_thread();
        }
        while (ready_workers_.load(std::memory_order_acquire) < expected_workers) {
            _mm_pause();
        }
    }

    ~SkyletDenseEngine() {
        wait_async();
        stop_.store(true, std::memory_order_release);
        phase_.fetch_add(1, std::memory_order_acq_rel);
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        for (auto& s : mlp_slots_) {
            free_aligned_mmap(s.gate_up_w, s.gate_up_bytes);
            free_aligned_mmap(s.down_w, s.down_bytes);
        }
        for (auto& s : linear_slots_) {
            free_aligned_mmap(s.weights, s.weights_bytes);
        }
        free_aligned_mmap(x_tiled_buf_, x_tiled_bytes_);
        free_aligned_mmap(mid_bf16_buf_, mid_bf16_bytes_);
        free_aligned_mmap(mid_tiled_buf_, mid_tiled_bytes_);
    }

    std::string active_isa() const { return std::string(vtable_->isa_name); }
    int num_threads() const { return num_threads_; }

    void pack_linear_fp8(
        int slot_id,
        torch::Tensor w_fp8_nk,      // [N, K] contiguous uint8 or float8_e4m3fn on CPU
        torch::Tensor scale_f32_n,   // [N] contiguous float32 on CPU
        c10::optional<torch::Tensor> bias_opt = c10::nullopt
    ) {
        TORCH_CHECK(slot_id >= 0 && slot_id < static_cast<int>(linear_slots_.size()), "linear slot_id out of range");
        TORCH_CHECK(w_fp8_nk.device().is_cpu() && w_fp8_nk.is_contiguous() && w_fp8_nk.dim() == 2,
                    "w_fp8_nk must be 2D contiguous CPU tensor");
        const int N = static_cast<int>(w_fp8_nk.size(0));
        const int K = static_cast<int>(w_fp8_nk.size(1));
        TORCH_CHECK(N % 16 == 0 && K % 128 == 0, "Linear N must be % 16 == 0 and K % 128 == 0");

        torch::Tensor sc = scale_f32_n.reshape({N}).to(torch::kFloat32).contiguous();
        auto& slot = linear_slots_[slot_id];
        free_aligned_mmap(slot.weights, slot.weights_bytes);

        const int NB = N / 16;
        const int G = K / 128;
        slot.N = N;
        slot.K = K;
        slot.weights_bytes = static_cast<size_t>(NB) * G * sizeof(DenseBlockFP8G128);
        slot.weights = static_cast<DenseBlockFP8G128*>(alloc_aligned_mmap(slot.weights_bytes));
        slot.scales.assign(sc.data_ptr<float>(), sc.data_ptr<float>() + N);
        if (bias_opt.has_value() && bias_opt.value().defined()) {
            torch::Tensor b = bias_opt.value().reshape({N}).to(torch::kFloat32).contiguous();
            slot.bias.assign(b.data_ptr<float>(), b.data_ptr<float>() + N);
        } else {
            slot.bias.clear();
        }

        ensure_caller_pinned();
        ensure_workspace(std::max(max_k_, K), max_i_);

        pack_src_a_ = static_cast<const uint8_t*>(w_fp8_nk.data_ptr());
        pack_lin_slot_ = &slot;
        run_parallel_phase(kPhasePackLinear);
    }

    void pack_mlp_fp8(
        int mlp_id,
        torch::Tensor gate_fp8_ih,   // [I, H] contiguous CPU float8_e4m3fn / uint8
        torch::Tensor gate_scale_i,  // [I] float32
        torch::Tensor up_fp8_ih,     // [I, H] contiguous CPU float8_e4m3fn / uint8
        torch::Tensor up_scale_i,    // [I] float32
        torch::Tensor down_fp8_hi,   // [H, I] contiguous CPU float8_e4m3fn / uint8
        torch::Tensor down_scale_h   // [H] float32
    ) {
        TORCH_CHECK(mlp_id >= 0 && mlp_id < static_cast<int>(mlp_slots_.size()), "mlp_id out of range");
        TORCH_CHECK(gate_fp8_ih.is_contiguous() && up_fp8_ih.is_contiguous() && down_fp8_hi.is_contiguous(),
                    "MLP FP8 tensors must be contiguous on CPU");
        const int I = static_cast<int>(gate_fp8_ih.size(0));
        const int H = static_cast<int>(gate_fp8_ih.size(1));
        TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "MLP H and I must be divisible by 128");
        TORCH_CHECK(up_fp8_ih.size(0) == I && up_fp8_ih.size(1) == H, "up_fp8 shape mismatch");
        TORCH_CHECK(down_fp8_hi.size(0) == H && down_fp8_hi.size(1) == I, "down_fp8 shape mismatch");

        torch::Tensor gs = gate_scale_i.reshape({I}).to(torch::kFloat32).contiguous();
        torch::Tensor us = up_scale_i.reshape({I}).to(torch::kFloat32).contiguous();
        torch::Tensor ds = down_scale_h.reshape({H}).to(torch::kFloat32).contiguous();

        auto& slot = mlp_slots_[mlp_id];
        free_aligned_mmap(slot.gate_up_w, slot.gate_up_bytes);
        free_aligned_mmap(slot.down_w, slot.down_bytes);

        const int NB_I = I / 16;
        const int GH = H / 128;
        const int NB_H = H / 16;
        const int GI = I / 128;

        slot.H = H;
        slot.I = I;
        slot.gate_up_bytes = static_cast<size_t>(NB_I) * 2 * GH * sizeof(DenseBlockFP8G128);
        slot.down_bytes = static_cast<size_t>(NB_H) * GI * sizeof(DenseBlockFP8G128);
        slot.gate_up_w = static_cast<DenseBlockFP8G128*>(alloc_aligned_mmap(slot.gate_up_bytes));
        slot.down_w = static_cast<DenseBlockFP8G128*>(alloc_aligned_mmap(slot.down_bytes));
        slot.gate_scale.assign(gs.data_ptr<float>(), gs.data_ptr<float>() + I);
        slot.up_scale.assign(us.data_ptr<float>(), us.data_ptr<float>() + I);
        slot.down_scale.assign(ds.data_ptr<float>(), ds.data_ptr<float>() + H);

        ensure_caller_pinned();
        ensure_workspace(std::max(max_k_, H), std::max(max_i_, I));

        pack_src_a_ = static_cast<const uint8_t*>(gate_fp8_ih.data_ptr());
        pack_src_b_ = static_cast<const uint8_t*>(up_fp8_ih.data_ptr());
        pack_src_c_ = static_cast<const uint8_t*>(down_fp8_hi.data_ptr());
        pack_mlp_slot_ = &slot;
        run_parallel_phase(kPhasePackMLP);
    }

    void forward_linear(
        int slot_id,
        torch::Tensor x_bf16,      // [T, K] CPU BF16
        torch::Tensor out_bf16,    // [T, N_or_stride] CPU BF16
        bool add_to_output = false
    ) {
        const int T_total = static_cast<int>(x_bf16.size(0));
        if (T_total == 0) return;
        TORCH_CHECK(slot_id >= 0 && slot_id < static_cast<int>(linear_slots_.size()), "linear slot_id out of range");
        const auto& slot = linear_slots_[slot_id];
        TORCH_CHECK(slot.weights != nullptr, "Linear slot ", slot_id, " not packed");
        TORCH_CHECK(x_bf16.is_contiguous() && static_cast<int>(x_bf16.size(1)) == slot.K, "x_bf16 shape mismatch");
        TORCH_CHECK(static_cast<int>(out_bf16.size(0)) >= T_total && static_cast<int>(out_bf16.size(1)) >= slot.N,
                    "out_bf16 shape too small");

        ensure_caller_pinned();
        const int out_stride = static_cast<int>(out_bf16.stride(0));
        const uint16_t* x_all = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
        uint16_t* y_all = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());

        for (int t0 = 0; t0 < T_total; t0 += kMicroBatchT) {
            const int tb = std::min(kMicroBatchT, T_total - t0);
            const uint16_t* xb = x_all + static_cast<size_t>(t0) * slot.K;
            uint16_t* yb = y_all + static_cast<size_t>(t0) * out_stride;

            const bool use_amx = vtable_->uses_amx_tiles && (tb >= 4);
            if (use_amx) {
                tile_src_ = xb;
                tile_T_ = tb;
                tile_K_ = slot.K;
                run_parallel_phase(kPhaseTileInput);
            }

            cur_lin_task_.x_bf16 = xb;
            cur_lin_task_.x_tiled_bf16 = use_amx ? x_tiled_buf_ : nullptr;
            cur_lin_task_.weights = slot.weights;
            cur_lin_task_.scales = slot.scales.data();
            cur_lin_task_.bias = slot.bias.empty() ? nullptr : slot.bias.data();
            cur_lin_task_.out_bf16 = yb;
            cur_lin_task_.T = tb;
            cur_lin_task_.K = slot.K;
            cur_lin_task_.N = slot.N;
            cur_lin_task_.out_stride = out_stride;
            cur_lin_task_.nta_prefetch = (tb <= 16);
            cur_lin_task_.add_to_output = add_to_output;
            run_parallel_phase(kPhaseLinearFwd);
        }
    }

    void submit_mlp_async(
        int mlp_id,
        torch::Tensor x_bf16,      // [T, H] CPU BF16 (T <= kMicroBatchT)
        torch::Tensor out_bf16,    // [T, H] CPU BF16
        bool add_to_output = false
    ) {
        wait_async();
        const int T_total = static_cast<int>(x_bf16.size(0));
        if (T_total == 0) return;
        if (!dedicated_workers_ || T_total > kMicroBatchT) {
            forward_mlp(mlp_id, x_bf16, out_bf16, add_to_output);
            return;
        }
        TORCH_CHECK(mlp_id >= 0 && mlp_id < static_cast<int>(mlp_slots_.size()), "mlp_id out of range");
        const auto& slot = mlp_slots_[mlp_id];
        TORCH_CHECK(slot.gate_up_w != nullptr, "MLP slot ", mlp_id, " not packed");
        TORCH_CHECK(x_bf16.is_contiguous() && out_bf16.is_contiguous(), "x_bf16 and out_bf16 must be contiguous");
        TORCH_CHECK(static_cast<int>(x_bf16.size(1)) == slot.H && static_cast<int>(out_bf16.size(1)) == slot.H,
                    "MLP H mismatch");

        const uint16_t* xb = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
        uint16_t* yb = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());
        const bool use_amx = vtable_->uses_amx_tiles && (T_total >= 4);

        tile_src_ = xb;
        tile_T_ = T_total;
        tile_K_ = slot.H;

        cur_mlp_task_.x_bf16 = xb;
        cur_mlp_task_.x_tiled_bf16 = use_amx ? x_tiled_buf_ : nullptr;
        cur_mlp_task_.gate_up_w = slot.gate_up_w;
        cur_mlp_task_.gate_scale = slot.gate_scale.data();
        cur_mlp_task_.up_scale = slot.up_scale.data();
        cur_mlp_task_.mid_bf16 = mid_bf16_buf_;
        cur_mlp_task_.mid_tiled_bf16 = use_amx ? mid_tiled_buf_ : nullptr;
        cur_mlp_task_.down_w = slot.down_w;
        cur_mlp_task_.down_scale = slot.down_scale.data();
        cur_mlp_task_.out_bf16 = yb;
        cur_mlp_task_.T = T_total;
        cur_mlp_task_.H = slot.H;
        cur_mlp_task_.I = slot.I;
        cur_mlp_task_.nta_prefetch = (T_total <= 16);
        cur_mlp_task_.add_to_output = add_to_output;

        work_phase_ = kPhaseFullSwiGLUMlpAsync;
        barrier_1_.store(0, std::memory_order_relaxed);
        barrier_2_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        async_inflight_ = true;
        phase_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
        }
    }

    void wait_async() {
        if (!async_inflight_) return;
        while (done_count_.load(std::memory_order_acquire) < num_threads_) {
            _mm_pause();
        }
        async_inflight_ = false;
    }

    void forward_mlp(
        int mlp_id,
        torch::Tensor x_bf16,      // [T, H] CPU BF16
        torch::Tensor out_bf16,    // [T, H] CPU BF16
        bool add_to_output = false
    ) {
        wait_async();
        const int T_total = static_cast<int>(x_bf16.size(0));
        if (T_total == 0) return;
        if (dedicated_workers_ && T_total <= kMicroBatchT) {
            submit_mlp_async(mlp_id, x_bf16, out_bf16, add_to_output);
            wait_async();
            return;
        }
        TORCH_CHECK(mlp_id >= 0 && mlp_id < static_cast<int>(mlp_slots_.size()), "mlp_id out of range");
        const auto& slot = mlp_slots_[mlp_id];
        TORCH_CHECK(slot.gate_up_w != nullptr, "MLP slot ", mlp_id, " not packed");
        TORCH_CHECK(x_bf16.is_contiguous() && out_bf16.is_contiguous(), "x_bf16 and out_bf16 must be contiguous");
        TORCH_CHECK(static_cast<int>(x_bf16.size(1)) == slot.H && static_cast<int>(out_bf16.size(1)) == slot.H,
                    "MLP H mismatch");

        ensure_caller_pinned();
        const uint16_t* x_all = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
        uint16_t* y_all = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());

        for (int t0 = 0; t0 < T_total; t0 += kMicroBatchT) {
            const int tb = std::min(kMicroBatchT, T_total - t0);
            const uint16_t* xb = x_all + static_cast<size_t>(t0) * slot.H;
            uint16_t* yb = y_all + static_cast<size_t>(t0) * slot.H;

            const bool use_amx = vtable_->uses_amx_tiles && (tb >= 4);
            if (use_amx) {
                tile_src_ = xb;
                tile_T_ = tb;
                tile_K_ = slot.H;
                run_parallel_phase(kPhaseTileInput);
            }

            cur_mlp_task_.x_bf16 = xb;
            cur_mlp_task_.x_tiled_bf16 = use_amx ? x_tiled_buf_ : nullptr;
            cur_mlp_task_.gate_up_w = slot.gate_up_w;
            cur_mlp_task_.gate_scale = slot.gate_scale.data();
            cur_mlp_task_.up_scale = slot.up_scale.data();
            cur_mlp_task_.mid_bf16 = mid_bf16_buf_;
            cur_mlp_task_.mid_tiled_bf16 = use_amx ? mid_tiled_buf_ : nullptr;
            cur_mlp_task_.down_w = slot.down_w;
            cur_mlp_task_.down_scale = slot.down_scale.data();
            cur_mlp_task_.out_bf16 = yb;
            cur_mlp_task_.T = tb;
            cur_mlp_task_.H = slot.H;
            cur_mlp_task_.I = slot.I;
            cur_mlp_task_.nta_prefetch = (tb <= 16);
            cur_mlp_task_.add_to_output = add_to_output;

            run_parallel_phase(kPhaseSwiGLUUp);
            run_parallel_phase(kPhaseSwiGLUDown);
        }
    }

private:
    static inline void split_range(int total_units, int num_threads, int tid, int& u0, int& u1) {
        int base = total_units / num_threads;
        int rem = total_units % num_threads;
        u0 = tid * base + std::min(tid, rem);
        u1 = u0 + base + (tid < rem ? 1 : 0);
    }

    void ensure_caller_pinned() {
        if (dedicated_workers_) return;
        if (!caller_pinned_) {
            pin_current_thread(core_ids_[0]);
            vtable_->init_thread();
            caller_pinned_ = true;
        }
    }

    void ensure_workspace(int req_k, int req_i) {
        if (req_k <= max_k_ && req_i <= max_i_ && x_tiled_buf_ != nullptr) return;
        max_k_ = std::max(max_k_, req_k);
        max_i_ = std::max(max_i_, req_i);

        free_aligned_mmap(x_tiled_buf_, x_tiled_bytes_);
        free_aligned_mmap(mid_bf16_buf_, mid_bf16_bytes_);
        free_aligned_mmap(mid_tiled_buf_, mid_tiled_bytes_);

        const int max_tiles = (kMicroBatchT + 15) >> 4;
        const int gk = (max_k_ + 127) / 128;
        const int gi = (max_i_ + 127) / 128;

        x_tiled_bytes_ = static_cast<size_t>(max_tiles) * gk * 2048 * sizeof(uint16_t);
        mid_bf16_bytes_ = static_cast<size_t>(kMicroBatchT) * max_i_ * sizeof(uint16_t);
        mid_tiled_bytes_ = static_cast<size_t>(max_tiles) * gi * 2048 * sizeof(uint16_t);

        x_tiled_buf_ = static_cast<uint16_t*>(alloc_aligned_mmap(x_tiled_bytes_));
        mid_bf16_buf_ = static_cast<uint16_t*>(alloc_aligned_mmap(mid_bf16_bytes_));
        mid_tiled_buf_ = static_cast<uint16_t*>(alloc_aligned_mmap(mid_tiled_bytes_));
    }

    void execute_tid_work(int tid, WorkPhase wp) {
        if (wp == kPhasePackLinear) {
            // Partition in pairs of 16-row blocks (32 cols = 64B cache-line aligned!) so first-touch matches forward!
            const int N = pack_lin_slot_->N;
            const int K = pack_lin_slot_->K;
            const int G = K / 128;
            const int NB = N / 16;
            const int pairs = (NB + 1) / 2;
            int p0 = 0, p1 = 0;
            split_range(pairs, num_threads_, tid, p0, p1);
            const int nb0 = p0 * 2;
            const int nb1 = std::min(NB, p1 * 2);
            for (int nb = nb0; nb < nb1; ++nb) {
                pack_row_block16_vnni2(
                    pack_src_a_ + static_cast<size_t>(nb * 16) * K,
                    K,
                    pack_lin_slot_->weights + static_cast<size_t>(nb) * G
                );
            }
            return;
        }
        if (wp == kPhasePackMLP) {
            const int H = pack_mlp_slot_->H;
            const int I = pack_mlp_slot_->I;
            const int GH = H / 128;
            const int GI = I / 128;
            const int NB_H = H / 16;

            // 1) First-touch & pack assigned GI groups of (gate, up) on this thread's local NUMA core
            int gi0 = 0, gi1 = 0;
            split_range(GI, num_threads_, tid, gi0, gi1);
            for (int gi = gi0; gi < gi1; ++gi) {
                for (int p = gi * 8; p < (gi + 1) * 8; ++p) {
                    pack_row_block16_vnni2(
                        pack_src_a_ + static_cast<size_t>(p * 16) * H,
                        H,
                        pack_mlp_slot_->gate_up_w + static_cast<size_t>(p * 2 + 0) * GH
                    );
                    pack_row_block16_vnni2(
                        pack_src_b_ + static_cast<size_t>(p * 16) * H,
                        H,
                        pack_mlp_slot_->gate_up_w + static_cast<size_t>(p * 2 + 1) * GH
                    );
                }
            }

            // 2) First-touch & pack assigned 32-column pairs of down_w on this thread's local NUMA core
            const int pairs_h = NB_H / 2;
            int ph0 = 0, ph1 = 0;
            split_range(pairs_h, num_threads_, tid, ph0, ph1);
            for (int nb = ph0 * 2; nb < ph1 * 2; ++nb) {
                pack_row_block16_vnni2(
                    pack_src_c_ + static_cast<size_t>(nb * 16) * I,
                    I,
                    pack_mlp_slot_->down_w + static_cast<size_t>(nb) * GI
                );
            }
            return;
        }
        if (wp == kPhaseTileInput) {
            const int G = tile_K_ / 128;
            int g0 = 0, g1 = 0;
            split_range(G, num_threads_, tid, g0, g1);
            if (g0 < g1) {
                vtable_->tile_bf16_input(tile_src_, x_tiled_buf_, tile_T_, tile_K_, g0, g1);
            }
            return;
        }
        if (wp == kPhaseLinearFwd) {
            const int NB = cur_lin_task_.N / 16;
            const int pairs = (NB + 1) / 2;
            int p0 = 0, p1 = 0;
            split_range(pairs, num_threads_, tid, p0, p1);
            const int nb0 = p0 * 2;
            const int nb1 = std::min(NB, p1 * 2);
            if (nb0 < nb1) {
                vtable_->linear_blocks_fp8(cur_lin_task_, thread_scratch_[tid].data(), nb0, nb1);
            }
            return;
        }
        if (wp == kPhaseSwiGLUUp) {
            const int GI = cur_mlp_task_.I / 128;
            int gi0 = 0, gi1 = 0;
            split_range(GI, num_threads_, tid, gi0, gi1);
            if (gi0 < gi1) {
                DenseSwiGLUTask local_task = cur_mlp_task_;
                local_task.thread_scratch = thread_scratch_[tid].data();
                vtable_->swiglu_up_groups_fp8(local_task, gi0, gi1);
            }
            return;
        }
        if (wp == kPhaseSwiGLUDown) {
            const int NB_H = cur_mlp_task_.H / 16;
            const int pairs_h = NB_H / 2;
            int ph0 = 0, ph1 = 0;
            split_range(pairs_h, num_threads_, tid, ph0, ph1);
            const int nb0 = ph0 * 2;
            const int nb1 = ph1 * 2;
            if (nb0 < nb1) {
                DenseSwiGLUTask local_task = cur_mlp_task_;
                local_task.thread_scratch = thread_scratch_[tid].data();
                vtable_->swiglu_down_blocks_fp8(local_task, nb0, nb1);
            }
            return;
        }
        if (wp == kPhaseFullSwiGLUMlpAsync) {
            if (cur_mlp_task_.x_tiled_bf16 != nullptr) {
                const int G = tile_K_ / 128;
                int g0 = 0, g1 = 0;
                split_range(G, num_threads_, tid, g0, g1);
                if (g0 < g1) {
                    vtable_->tile_bf16_input(tile_src_, x_tiled_buf_, tile_T_, tile_K_, g0, g1);
                }
                barrier_1_.fetch_add(1, std::memory_order_acq_rel);
                while (barrier_1_.load(std::memory_order_acquire) < num_threads_) {
                    _mm_pause();
                }
            }
            {
                const int GI = cur_mlp_task_.I / 128;
                int gi0 = 0, gi1 = 0;
                split_range(GI, num_threads_, tid, gi0, gi1);
                if (gi0 < gi1) {
                    DenseSwiGLUTask local_task = cur_mlp_task_;
                    local_task.thread_scratch = thread_scratch_[tid].data();
                    vtable_->swiglu_up_groups_fp8(local_task, gi0, gi1);
                }
            }
            barrier_2_.fetch_add(1, std::memory_order_acq_rel);
            while (barrier_2_.load(std::memory_order_acquire) < num_threads_) {
                _mm_pause();
            }
            {
                const int NB_H = cur_mlp_task_.H / 16;
                const int pairs_h = NB_H / 2;
                int ph0 = 0, ph1 = 0;
                split_range(pairs_h, num_threads_, tid, ph0, ph1);
                const int nb0 = ph0 * 2;
                const int nb1 = ph1 * 2;
                if (nb0 < nb1) {
                    DenseSwiGLUTask local_task = cur_mlp_task_;
                    local_task.thread_scratch = thread_scratch_[tid].data();
                    vtable_->swiglu_down_blocks_fp8(local_task, nb0, nb1);
                }
            }
            return;
        }
    }

    void run_parallel_phase(WorkPhase wp) {
        wait_async();
        work_phase_ = wp;
        if (!dedicated_workers_ && num_threads_ == 1) {
            execute_tid_work(0, wp);
            return;
        }
        done_count_.store(0, std::memory_order_relaxed);
        const uint32_t next_p = phase_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
        }
        if (dedicated_workers_) {
            while (done_count_.load(std::memory_order_acquire) < num_threads_) {
                _mm_pause();
            }
        } else {
            execute_tid_work(0, wp);
            while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
                _mm_pause();
            }
        }
        (void)next_p;
    }

    void worker_loop(int tid) {
        pin_current_thread(core_ids_[tid]);
        vtable_->init_thread();
        uint32_t seen_phase = phase_.load(std::memory_order_acquire);
        ready_workers_.fetch_add(1, std::memory_order_release);

        while (true) {
            int spins = 0;
            while (phase_.load(std::memory_order_acquire) == seen_phase) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins > spin_iters_) {
                    sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                    if (phase_.load(std::memory_order_acquire) == seen_phase && !stop_.load(std::memory_order_acquire)) {
                        syscall(
                            SYS_futex,
                            reinterpret_cast<uint32_t*>(&phase_),
                            FUTEX_WAIT_PRIVATE,
                            seen_phase,
                            nullptr,
                            nullptr,
                            0
                        );
                    }
                    sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                    spins = 0;
                } else {
                    _mm_pause();
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_phase = phase_.load(std::memory_order_acquire);
            execute_tid_work(tid, work_phase_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int num_threads_ = 1;
    std::vector<int> core_ids_;
    const DenseKernelVTable* vtable_ = nullptr;
    bool dedicated_workers_ = true;
    bool async_inflight_ = false;
    bool caller_pinned_ = false;
    int spin_iters_ = 250000;

    std::vector<PackedSwiGLUSlot> mlp_slots_;
    std::vector<PackedLinearSlot> linear_slots_;
    std::vector<std::vector<float>> thread_scratch_;

    int max_k_ = 0;
    int max_i_ = 0;
    uint16_t* x_tiled_buf_ = nullptr;
    size_t x_tiled_bytes_ = 0;
    uint16_t* mid_bf16_buf_ = nullptr;
    size_t mid_bf16_bytes_ = 0;
    uint16_t* mid_tiled_buf_ = nullptr;
    size_t mid_tiled_bytes_ = 0;

    const uint8_t* pack_src_a_ = nullptr;
    const uint8_t* pack_src_b_ = nullptr;
    const uint8_t* pack_src_c_ = nullptr;
    PackedLinearSlot* pack_lin_slot_ = nullptr;
    PackedSwiGLUSlot* pack_mlp_slot_ = nullptr;

    const uint16_t* tile_src_ = nullptr;
    int tile_T_ = 0;
    int tile_K_ = 0;
    DenseLinearTask cur_lin_task_{};
    DenseSwiGLUTask cur_mlp_task_{};
    WorkPhase work_phase_ = kPhaseIdle;

    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint32_t> phase_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<int> barrier_1_{0};
    alignas(64) std::atomic<int> barrier_2_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    std::atomic<int> ready_workers_{0};
    std::atomic<bool> stop_{false};
};

}  // namespace skylet_dense

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<skylet_dense::SkyletDenseEngine>(m, "SkyletDenseEngine")
        .def(
            py::init<int, int, const std::vector<int>&, const std::string&>(),
            py::arg("max_mlp_slots"),
            py::arg("max_linear_slots"),
            py::arg("core_ids"),
            py::arg("force_isa") = "auto"
        )
        .def("active_isa", &skylet_dense::SkyletDenseEngine::active_isa)
        .def("num_threads", &skylet_dense::SkyletDenseEngine::num_threads)
        .def(
            "pack_linear_fp8",
            &skylet_dense::SkyletDenseEngine::pack_linear_fp8,
            py::arg("slot_id"),
            py::arg("w_fp8_nk"),
            py::arg("scale_f32_n"),
            py::arg("bias") = py::none()
        )
        .def(
            "pack_mlp_fp8",
            &skylet_dense::SkyletDenseEngine::pack_mlp_fp8,
            py::arg("mlp_id"),
            py::arg("gate_fp8_ih"),
            py::arg("gate_scale_i"),
            py::arg("up_fp8_ih"),
            py::arg("up_scale_i"),
            py::arg("down_fp8_hi"),
            py::arg("down_scale_h")
        )
        .def(
            "forward_linear",
            &skylet_dense::SkyletDenseEngine::forward_linear,
            py::arg("slot_id"),
            py::arg("x_bf16"),
            py::arg("out_bf16"),
            py::arg("add_to_output") = false,
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "forward_mlp",
            &skylet_dense::SkyletDenseEngine::forward_mlp,
            py::arg("mlp_id"),
            py::arg("x_bf16"),
            py::arg("out_bf16"),
            py::arg("add_to_output") = false,
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "submit_mlp_async",
            &skylet_dense::SkyletDenseEngine::submit_mlp_async,
            py::arg("mlp_id"),
            py::arg("x_bf16"),
            py::arg("out_bf16"),
            py::arg("add_to_output") = false,
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "wait_async",
            &skylet_dense::SkyletDenseEngine::wait_async,
            py::call_guard<py::gil_scoped_release>()
        );
}
