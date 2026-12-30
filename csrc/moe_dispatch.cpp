// Skylet Baseline-ISA Dispatcher, Thread Pool, Router & Packers (`moe_dispatch.cpp`)
// CRITICAL: Compiled strictly with baseline `-O3 -std=c++20 -msse4.2 -fopenmp` (ZERO `-mavx*` / `-mamx*`!)
// Guarantees 0 `SIGILL` during module import, CPUID probing, weight packing, and dynamic dispatch
// across ALL Intel (10th Gen+) and AMD (Ryzen 5000+) CPUs.

#include "moe_common.h"

#include <torch/extension.h>
#include <cpuid.h>
#include <emmintrin.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

namespace skylet {

namespace {

static inline uint64_t read_xcr0() {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
}

static bool detect_cgroup_cfs_quota_limited() {
    char buf[64];
    int fd = ::open("/sys/fs/cgroup/cpu.max", O_RDONLY);
    if (fd >= 0) {
        ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
        ::close(fd);
        if (n > 0) {
            buf[n] = '\0';
            if (std::strncmp(buf, "max", 3) != 0 && std::atol(buf) > 0) {
                return true;
            }
        }
    }
    fd = ::open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", O_RDONLY);
    if (fd >= 0) {
        ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
        ::close(fd);
        if (n > 0) {
            buf[n] = '\0';
            if (std::atol(buf) > 0) {
                return true;
            }
        }
    }
    return false;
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

static CpuIsaSupport detect_cpu_isa_support(bool request_os_amx) {
    CpuIsaSupport s;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 7) return s;

    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1U << 27)) != 0;
    const bool avx = (ecx & (1U << 28)) != 0;
    const bool fma = (ecx & (1U << 12)) != 0;
    const bool f16c = (ecx & (1U << 29)) != 0;
    if (!osxsave) return s;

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
        s.amx = request_os_amx ? request_amx_permission() : true;
    }
    return s;
}

static const KernelVTable* resolve_kernel_vtable(const std::string& force_isa_arg) {
    std::string req = force_isa_arg;
    if (req.empty() || req == "auto") {
        const char* env_isa = std::getenv("SKYLET_FORCE_CPU_ISA");
        if (env_isa != nullptr && env_isa[0] != '\0') {
            req = env_isa;
        } else {
            req = "auto";
        }
    }
    for (char& ch : req) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }

    // Only request OS AMX tile permission when AMX may actually be selected!
    const bool may_want_amx = (req == "auto" || req == "amx");
    const CpuIsaSupport sup = detect_cpu_isa_support(may_want_amx);
    if (!sup.avx2) {
        throw std::runtime_error(
            "Skylet requires at least AVX2 + FMA + F16C + BMI2 (Intel 10th Gen+ / AMD Ryzen 5000+)."
        );
    }

    if (req != "auto") {
        if (req == "amx" && sup.amx) return &get_amx_kernels();
        if (req == "avx512_bf16" && sup.avx512_bf16) return &get_avx512_bf16_kernels();
        if (req == "avx512_vnni" && sup.avx512_vnni) return &get_avx512_vnni_kernels();
        if (req == "avx_vnni" && sup.avx_vnni) return &get_avx_vnni_kernels();
        if (req == "avx2" && sup.avx2) return &get_avx2_kernels();
        std::cerr << "[KTAMXMoEEngine WARN] Requested ISA '" << req
                  << "' is unsupported by host CPU/OS; falling back to highest safe host ISA.\n";
    }

    if (sup.amx) return &get_amx_kernels();
    if (sup.avx512_bf16) return &get_avx512_bf16_kernels();
    if (sup.avx512_vnni) return &get_avx512_vnni_kernels();
    if (sup.avx_vnni) return &get_avx_vnni_kernels();
    return &get_avx2_kernels();
}

static int detect_core_numa_node(int cid) {
    for (int nd = 0; nd < 8; ++nd) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cid) + "/node" + std::to_string(nd);
        if (access(p.c_str(), F_OK) == 0) {
            return nd;
        }
    }
    return 0;
}

static int detect_l3_cache_mib(int cid) {
    std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cid) + "/cache/index3/size";
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) return 64;
    char buf[64] = {0};
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 64;
    long val = std::atol(buf);
    if (val <= 0) return 64;
    for (ssize_t i = 0; i < n; ++i) {
        if (buf[i] == 'K' || buf[i] == 'k') return std::max(1, static_cast<int>(val / 1024));
        if (buf[i] == 'M' || buf[i] == 'm') return static_cast<int>(val);
    }
    return static_cast<int>(val / (1024 * 1024));
}

static inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

}  // namespace

class KTAMXMoEEngine {
public:
    KTAMXMoEEngine(
        int num_layers,
        int num_experts,
        const std::vector<int>& core_ids,
        const std::string& moe_dtype = "auto",
        const std::string& force_isa = "auto",
        const std::vector<int>& runtime_core_ids = {}
    )
        : num_layers_(num_layers),
          num_experts_(num_experts),
          num_threads_(static_cast<int>(core_ids.size())),
          core_ids_(core_ids),
          runtime_core_ids_(runtime_core_ids.empty() ? std::vector<int>{core_ids.back()} : runtime_core_ids),
          layers_raw_(num_layers, nullptr),
          raw_allocs_(num_layers, {nullptr, 0}),
          expert_freq_(static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts)) {
        if (num_threads_ <= 0) {
            throw std::invalid_argument("KTAMXMoEEngine requires >= 1 core_ids");
        }
        for (auto& v : expert_freq_) {
            v.store(0, std::memory_order_relaxed);
        }

        vtable_ = resolve_kernel_vtable(force_isa);
        use_amx_hw_ = (std::strcmp(vtable_->isa_name, "amx") == 0);
        need_fp8_input_prep_ = (
            std::strcmp(vtable_->isa_name, "avx512_bf16") != 0 &&
            std::strcmp(vtable_->isa_name, "amx") != 0
        );

        std::string dt = moe_dtype;
        if (dt.empty() || dt == "auto") {
            const char* env_dt = std::getenv("SKYLET_MOE_DTYPE");
            if (env_dt != nullptr && env_dt[0] != '\0') {
                dt = env_dt;
            } else {
                dt = "auto";
            }
        }
        for (char& ch : dt) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        dtype_auto_pending_ = (dt == "auto");
        configure_dtype((dt == "fp8") ? true : false);

        // Map physical NUMA nodes of selected cores to logical socket groups {0, 1}
        core_nodes_.resize(num_threads_);
        const int primary_phys_node = detect_core_numa_node(core_ids_[0]);
        int n0 = 0, n1 = 0;
        for (int t = 0; t < num_threads_; ++t) {
            int phys_nd = detect_core_numa_node(core_ids_[t]);
            int logical_nd = (phys_nd == primary_phys_node) ? 0 : 1;
            core_nodes_[t] = logical_nd;
            if (logical_nd == 0) ++n0;
            else ++n1;
        }
        single_socket_ = (n0 == 0 || n1 == 0);
        if (n1 == 0) {
            e_split_ = num_experts_;
        } else if (n0 == 0) {
            e_split_ = 0;
        } else {
            int raw_split = (num_experts_ * n0 + (num_threads_ / 2)) / num_threads_;
            int q8 = ((raw_split + 4) / 8) * 8;
            e_split_ = std::max(16, std::min(num_experts_ - 16, q8));
        }

        l3_mib_ = detect_l3_cache_mib(core_ids_[0]);
        const char* nta_env = std::getenv("SKYLET_MOE_NTA_PREFETCH");
        if (nta_env != nullptr && nta_env[0] != '\0') {
            force_nta_mode_ = (nta_env[0] == '1') ? 1 : 0;
        } else {
            force_nta_mode_ = -1; // auto based on working-set vs L3 size
        }

        const char* sim_bw_env = std::getenv("SKYLET_SIM_DDR_BW_GBS");
        if (sim_bw_env != nullptr && sim_bw_env[0] != '\0') {
            double bw = std::atof(sim_bw_env);
            sim_ddr_bw_gbs_ = (bw > 1.0) ? bw : 0.0;
        }

        const int env_dec_k = std::getenv("SKYLET_DECODE_TOPK") ? std::atoi(std::getenv("SKYLET_DECODE_TOPK")) : 8;
        const int env_dec_bk = std::getenv("SKYLET_DECODE_BOUNDARY_TOPK") ? std::atoi(std::getenv("SKYLET_DECODE_BOUNDARY_TOPK")) : 8;
        const float env_dec_p = std::getenv("SKYLET_DECODE_PROB_KEEP") ? static_cast<float>(std::atof(std::getenv("SKYLET_DECODE_PROB_KEEP"))) : 1.0f;
        const int env_pf_max_e = std::getenv("SKYLET_PREFILL_MAX_EXPERTS") ? std::atoi(std::getenv("SKYLET_PREFILL_MAX_EXPERTS")) : 80;
        const int env_pf_vis_k = std::getenv("SKYLET_PREFILL_VIS_TOPK") ? std::atoi(std::getenv("SKYLET_PREFILL_VIS_TOPK")) : 4;
        const int env_pf_fg_k = std::getenv("SKYLET_PREFILL_FG_VIS_TOPK") ? std::atoi(std::getenv("SKYLET_PREFILL_FG_VIS_TOPK")) : 8;
        const int env_pf_txt_k = std::getenv("SKYLET_PREFILL_TEXT_TOPK") ? std::atoi(std::getenv("SKYLET_PREFILL_TEXT_TOPK")) : 8;
        const int default_spin = detect_cgroup_cfs_quota_limited() ? 18000 : 4000000;
        const int env_spin = (std::getenv("SKYLET_MOE_SPIN_ITERS") && std::getenv("SKYLET_MOE_SPIN_ITERS")[0] != '\0')
            ? std::atoi(std::getenv("SKYLET_MOE_SPIN_ITERS"))
            : default_spin;

        decode_topk_ = std::max(1, std::min(16, env_dec_k));
        decode_boundary_topk_ = std::max(decode_topk_, std::min(16, env_dec_bk));
        decode_prob_keep_ = std::max(0.1f, std::min(1.0f, env_dec_p));
        prefill_max_experts_ = std::max(16, std::min(num_experts_, env_pf_max_e));
        prefill_vis_topk_ = std::max(0, std::min(16, env_pf_vis_k));
        prefill_fg_vis_topk_ = std::max(std::max(1, prefill_vis_topk_), std::min(16, env_pf_fg_k));
        prefill_text_topk_ = std::max(1, std::min(16, env_pf_txt_k));
        spin_iters_ = std::max(0, std::min(4000000, env_spin));

        const char* il_env_init = std::getenv("SKYLET_AMX_INTERLEAVE");
        const bool use_interleave = single_socket_ && (il_env_init != nullptr && il_env_init[0] == '1');
        std::cerr << "[SkyletMoEEngine] active_isa=" << vtable_->isa_name
                  << ", moe_dtype=" << (dtype_auto_pending_ ? "auto" : moe_dtype_str())
                  << ", threads=" << num_threads_ << " (n0=" << n0 << ", n1=" << n1
                  << ", split=" << e_split_ << "/" << num_experts_
                  << ", l3_mib=" << l3_mib_ << ", interleave=" << (use_interleave ? 1 : 0)
                  << ", spin=" << spin_iters_
                  << ", sim_ddr_bw_gbs=" << sim_ddr_bw_gbs_
                  << ") | Routing: dec_k=" << decode_topk_
                  << ", pf_max_e=" << prefill_max_experts_
                  << " (bg_vis_k=" << prefill_vis_topk_
                  << ", fg_vis_k=" << prefill_fg_vis_topk_
                  << ", txt_k=" << prefill_text_topk_ << ")\n";

        resize_workspace(4096, 8);

        stop_.store(false, std::memory_order_relaxed);
        phase_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        ready_workers_.store(0, std::memory_order_relaxed);

        for (int tid = 1; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
        vtable_->init_thread();
        while (ready_workers_.load(std::memory_order_acquire) < num_threads_ - 1) {
            _mm_pause();
        }
    }

    ~KTAMXMoEEngine() {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        if (pf_worker_.joinable()) {
            pf_worker_.join();
        }
        stop_.store(true, std::memory_order_release);
        phase_.fetch_add(1, std::memory_order_acq_rel);
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        for (auto& pr : raw_allocs_) {
            if (pr.first != nullptr && pr.second > 0) {
                munmap(pr.first, pr.second);
            }
        }
    }

    bool amx_enabled() const { return use_amx_hw_; }
    std::string active_isa() const { return std::string(vtable_->isa_name); }
    std::string moe_dtype_str() const { return is_fp8_ ? "fp8" : "int4"; }

    void load_layer_from_file(int layer_idx, const std::string& path) {
        if (!caller_pinned_) {
            pin_thread_to_core(core_ids_[0]);
            vtable_->init_thread();
            caller_pinned_ = true;
        }
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open MoE layer file: " + path);
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            throw std::runtime_error("fstat failed on MoE layer file: " + path);
        }
        const size_t file_bytes = static_cast<size_t>(st.st_size);
        const size_t expected_int4 = static_cast<size_t>(num_experts_) * sizeof(ExpertWeightsINT4);
        const size_t expected_fp8 = static_cast<size_t>(num_experts_) * sizeof(ExpertWeightsFP8);

        if (dtype_auto_pending_ && !any_layer_allocated()) {
            if (file_bytes == expected_fp8) {
                configure_dtype(true);
            } else if (file_bytes == expected_int4) {
                configure_dtype(false);
            }
            dtype_auto_pending_ = false;
            std::cerr << "[SkyletMoEEngine] Auto-detected shard format: moe_dtype="
                      << moe_dtype_str() << " (" << (layer_bytes_ / (1024 * 1024)) << " MiB/layer)\n";
        }
        if (file_bytes != layer_bytes_) {
            close(fd);
            throw std::runtime_error(
                "Shard byte size mismatch for " + path + ": got " + std::to_string(file_bytes) +
                " B, expected " + std::to_string(layer_bytes_) + " B for moe_dtype=" + moe_dtype_str()
            );
        }

        uint8_t* dst = ensure_layer_allocated(layer_idx);
#ifdef POSIX_FADV_SEQUENTIAL
        posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        load_fd_ = fd;
        load_dst_ = dst;
        run_parallel_phase(kPhaseLoadFile);
        close(fd);
    }

    void load_layer_from_tensor(int layer_idx, torch::Tensor packed_u8) {
        TORCH_CHECK(packed_u8.is_contiguous() && packed_u8.dtype() == torch::kUInt8,
                    "packed_u8 must be contiguous uint8");
        const size_t nbytes = static_cast<size_t>(packed_u8.numel());
        const size_t expected_int4 = static_cast<size_t>(num_experts_) * sizeof(ExpertWeightsINT4);
        const size_t expected_fp8 = static_cast<size_t>(num_experts_) * sizeof(ExpertWeightsFP8);
        if (dtype_auto_pending_ && !any_layer_allocated()) {
            if (nbytes == expected_fp8) configure_dtype(true);
            else if (nbytes == expected_int4) configure_dtype(false);
            dtype_auto_pending_ = false;
        }
        TORCH_CHECK(nbytes == layer_bytes_, "packed_u8 byte size mismatch for moe_dtype=", moe_dtype_str());
        uint8_t* dst = ensure_layer_allocated(layer_idx);
        load_src_ptr_ = packed_u8.data_ptr<uint8_t>();
        load_dst_ = dst;
        run_parallel_phase(kPhaseCopyTensor);
    }

    void forward_layer(
        int layer_idx,
        torch::Tensor hidden_bf16,   // [T, 2048] CPU pinned BF16
        torch::Tensor topk_ids_i32,  // [T, K] CPU pinned int32 (-1 = empty, -2 = GPU Hot-Expert Cache hit)
        torch::Tensor topk_w_f32,    // [T, K] CPU pinned float32
        torch::Tensor out_bf16,      // [T, 2048] CPU pinned BF16
        c10::optional<torch::Tensor> mm_mask_opt = c10::nullopt // optional [T] bool/uint8: 0=text, 1=bg_vis, 2=fg_vis
    ) {
        const int T = static_cast<int>(hidden_bf16.size(0));
        if (T == 0) return;
        const uint64_t t_start_ns = (sim_ddr_bw_gbs_ > 0.0) ? monotonic_ns() : 0ULL;

        const int topk = static_cast<int>(topk_ids_i32.size(1));
        TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers_, "layer_idx out of range");
        uint8_t* layer_raw = layers_raw_[layer_idx];
        TORCH_CHECK(layer_raw != nullptr, "Layer ", layer_idx, " weights not loaded");

        if (T > max_tokens_ || topk > max_topk_) {
            resize_workspace(std::max(T * 2, 4096), std::max(topk, 8));
        }

        if (!caller_pinned_) {
            pin_thread_to_core(core_ids_[0]);
            vtable_->init_thread();
            caller_pinned_ = true;
        }

        const int32_t* raw_ids = topk_ids_i32.data_ptr<int32_t>();
        const float* raw_w = topk_w_f32.data_ptr<float>();
        const bool is_boundary_layer = (layer_idx == 0 || layer_idx == num_layers_ - 1);

        const int32_t* eff_ids = raw_ids;
        const float* eff_w = raw_w;

        // 1) Small-T Decode & MTP Speculative Coalescing (T <= 16)
        if (T <= 16 && topk <= 16) {
            const int k_min_cfg = is_boundary_layer ? decode_boundary_topk_ : decode_topk_;
            if (k_min_cfg < topk || decode_prob_keep_ < 0.999f) {
                int cand[16];
                for (int t = 0; t < T; ++t) {
                    const int base = t * topk;
                    float orig_sum = 0.0f;
                    int n_cand = 0;
                    int gpu_hits = 0;
                    for (int k = 0; k < topk; ++k) {
                        int eid = raw_ids[base + k];
                        float w = raw_w[base + k];
                        if (eid == -2) {
                            ++gpu_hits;
                        } else if (eid >= 0 && eid < num_experts_ && w > 0.0f) {
                            orig_sum += w;
                            cand[n_cand++] = k;
                        }
                        eff_topk_ids_[base + k] = -1;
                        eff_topk_w_[base + k] = 0.0f;
                    }
                    for (int i = 1; i < n_cand; ++i) {
                        int key_k = cand[i];
                        float key_w = raw_w[base + key_k];
                        int j = i - 1;
                        while (j >= 0 && raw_w[base + cand[j]] < key_w) {
                            cand[j + 1] = cand[j];
                            --j;
                        }
                        cand[j + 1] = key_k;
                    }
                    const int k_min = std::max(1, k_min_cfg - gpu_hits);
                    const float target_mass = orig_sum * decode_prob_keep_;
                    float kept_sum = 0.0f;
                    int n_keep = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        kept_sum += raw_w[base + cand[i]];
                        ++n_keep;
                        if (n_keep >= k_min && kept_sum >= target_mass) {
                            break;
                        }
                    }
                    const float scale = (kept_sum > 1e-8f) ? (orig_sum / kept_sum) : 1.0f;
                    for (int i = 0; i < n_keep; ++i) {
                        int k = cand[i];
                        eff_topk_ids_[base + k] = raw_ids[base + k];
                        eff_topk_w_[base + k] = raw_w[base + k] * scale;
                    }
                }
                eff_ids = eff_topk_ids_.data();
                eff_w = eff_topk_w_.data();
            }

            // MTP-2 (T=3: 8+5+5) & MTP-3 (T=4: 8+5+4+4) Anchor-Lossless Speculative Verification Coalescing
            if (T >= 3 && topk == 8 && !is_boundary_layer && eff_ids == raw_ids) {
                std::memset(expert_keep_mask_.data(), 0, num_experts_ * sizeof(uint8_t));
                int sorted_k[16][8];
                int n_valid[16];
                int gpu_hits[16];
                float row_sum[16];

                for (int t = 0; t < T; ++t) {
                    const int base = t * 8;
                    float s = 0.0f;
                    int nv = 0;
                    int gh = 0;
                    for (int k = 0; k < 8; ++k) {
                        int eid = raw_ids[base + k];
                        float w = raw_w[base + k];
                        if (eid == -2) {
                            ++gh;
                        } else if (eid >= 0 && eid < num_experts_ && w > 0.0f) {
                            sorted_k[t][nv++] = k;
                            s += w;
                        }
                    }
                    n_valid[t] = nv;
                    gpu_hits[t] = gh;
                    row_sum[t] = s;
                    for (int i = 1; i < nv; ++i) {
                        int key_k = sorted_k[t][i];
                        float key_w = raw_w[base + key_k];
                        int j = i - 1;
                        while (j >= 0 && raw_w[base + sorted_k[t][j]] < key_w) {
                            sorted_k[t][j + 1] = sorted_k[t][j];
                            --j;
                        }
                        sorted_k[t][j + 1] = key_k;
                    }
                    const int base_km = (t == 0) ? 8 : ((T >= 4 && t >= 2) ? 4 : 5);
                    const int km = (t == 0) ? nv : std::min(nv, std::max(1, base_km - gh));
                    for (int i = 0; i < km; ++i) {
                        int eid = raw_ids[base + sorted_k[t][i]];
                        if (eid >= 0 && eid < num_experts_) expert_keep_mask_[eid] = 1;
                    }
                }
                for (int t = 0; t < T; ++t) {
                    const int base = t * 8;
                    const float orig_s = row_sum[t];
                    const int nv = n_valid[t];
                    const int base_km = (t == 0) ? 8 : ((T >= 4 && t >= 2) ? 4 : 5);
                    const int km = (t == 0) ? nv : std::min(nv, std::max(1, base_km - gpu_hits[t]));
                    const float min_tail_w = orig_s * ((t == 0) ? 0.0f : 0.050f);
                    float kept_s = 0.0f;
                    bool keep_slot[8] = {false, false, false, false, false, false, false, false};
                    for (int i = 0; i < nv; ++i) {
                        int k = sorted_k[t][i];
                        int eid = raw_ids[base + k];
                        float w = raw_w[base + k];
                        if (i < km || expert_keep_mask_[eid] || w >= min_tail_w) {
                            keep_slot[k] = true;
                            kept_s += w;
                            expert_keep_mask_[eid] = 1;
                        }
                    }
                    const float scale = (kept_s > 1e-8f) ? (orig_s / kept_s) : 1.0f;
                    for (int k = 0; k < 8; ++k) {
                        if (keep_slot[k]) {
                            eff_topk_ids_[base + k] = raw_ids[base + k];
                            eff_topk_w_[base + k] = raw_w[base + k] * scale;
                        } else {
                            eff_topk_ids_[base + k] = -1;
                            eff_topk_w_[base + k] = 0.0f;
                        }
                    }
                }
                eff_ids = eff_topk_ids_.data();
                eff_w = eff_topk_w_.data();
            }
        } else if (T >= 64 && topk <= 16 && (prefill_max_experts_ < num_experts_ || prefill_vis_topk_ < topk) && mm_mask_opt.has_value()) {
            // 2) 3-State Foreground-Lossless Visual Turn Prefill Routing:
            //    mm_ptr[t] == 0: Text / Speech / System token -> 20x priority, Top-8 (`prefill_text_topk_`)
            //    mm_ptr[t] == 2: Changed 32x32 RTD1 Visual Foreground Tile -> 15x priority, Top-8 (`prefill_fg_vis_topk_`)
            //    mm_ptr[t] == 1: Unchanged Static Visual Background Tile -> `prefill_vis_topk_` (supports 0 = skip CPU MoE!)
            const torch::Tensor& mm_t = mm_mask_opt.value();
            if (mm_t.defined() && mm_t.is_contiguous() && static_cast<int>(mm_t.numel()) == T) {
                const uint8_t* mm_ptr = reinterpret_cast<const uint8_t*>(mm_t.data_ptr());
                int num_vis = 0;
                int num_fg_vis = 0;
                for (int t = 0; t < T; ++t) {
                    if (mm_ptr[t] != 0) {
                        ++num_vis;
                        if (mm_ptr[t] >= 2) ++num_fg_vis;
                    }
                }
                const int num_text = T - num_vis;
                if (num_vis >= 64) {
                    const bool is_init_prompt = (num_text >= 1024) || (num_fg_vis >= num_vis);
                    std::memset(expert_scores_.data(), 0, num_experts_ * sizeof(float));
                    std::memset(expert_keep_mask_.data(), 0, num_experts_ * sizeof(uint8_t));
                    for (int t = 0; t < T; ++t) {
                        const uint8_t mval = mm_ptr[t];
                        if (mval == 1 && prefill_vis_topk_ == 0) {
                            continue;
                        }
                        float mult = (prefill_vis_topk_ <= 1) ? 0.25f : 1.0f;
                        if (mval == 0) {
                            mult = is_init_prompt ? 50.0f : 20.0f;
                        } else if (mval >= 2) {
                            mult = 15.0f; // Active foreground motion / UI delta tile!
                        }
                        const int base = t * topk;
                        for (int k = 0; k < topk; ++k) {
                            int eid = raw_ids[base + k];
                            if (eid >= 0 && eid < num_experts_) {
                                expert_scores_[eid] += raw_w[base + k] * mult;
                            }
                        }
                    }
                    // Grant slight extra expert budget when many foreground tiles changed (e.g. whole-window transition)
                    const int fg_bonus = std::min(32, num_fg_vis / 8);
                    const int base_budget = is_init_prompt
                        ? std::max(192, prefill_max_experts_)
                        : (prefill_max_experts_ + fg_bonus);
                    const int budget = std::min(num_experts_, is_boundary_layer ? (base_budget + 24) : base_budget);
                    for (int e = 0; e < num_experts_; ++e) {
                        expert_rank_idx_[e] = e;
                    }
                    if (budget < num_experts_) {
                        std::nth_element(
                            expert_rank_idx_.begin(),
                            expert_rank_idx_.begin() + budget,
                            expert_rank_idx_.begin() + num_experts_,
                            [this](int a, int b) { return expert_scores_[a] > expert_scores_[b]; }
                        );
                    }
                    for (int i = 0; i < budget; ++i) {
                        expert_keep_mask_[expert_rank_idx_[i]] = 1;
                    }

                    int cand[16];
                    for (int t = 0; t < T; ++t) {
                        const uint8_t mval = mm_ptr[t];
                        const int k_cap = (mval == 0)
                            ? prefill_text_topk_
                            : ((mval >= 2) ? prefill_fg_vis_topk_ : prefill_vis_topk_);
                        const int base = t * topk;
                        if (k_cap <= 0) {
                            for (int k = 0; k < topk; ++k) {
                                eff_topk_ids_[base + k] = -1;
                                eff_topk_w_[base + k] = 0.0f;
                            }
                            continue;
                        }
                        float orig_sum = 0.0f;
                        int best_k = -1;
                        float best_w = -1.0f;
                        int n_cand = 0;
                        for (int k = 0; k < topk; ++k) {
                            int eid = raw_ids[base + k];
                            float w = raw_w[base + k];
                            if (eid >= 0 && eid < num_experts_ && w > 0.0f) {
                                orig_sum += w;
                                if (w > best_w) {
                                    best_w = w;
                                    best_k = k;
                                }
                                if (expert_keep_mask_[eid]) {
                                    cand[n_cand++] = k;
                                }
                            }
                            eff_topk_ids_[base + k] = -1;
                            eff_topk_w_[base + k] = 0.0f;
                        }
                        if (n_cand == 0 && best_k >= 0) {
                            cand[n_cand++] = best_k;
                        }
                        while (n_cand > k_cap) {
                            int min_i = 0;
                            float min_v = raw_w[base + cand[0]];
                            for (int i = 1; i < n_cand; ++i) {
                                float v = raw_w[base + cand[i]];
                                if (v < min_v) {
                                    min_v = v;
                                    min_i = i;
                                }
                            }
                            cand[min_i] = cand[--n_cand];
                        }
                        float kept_sum = 0.0f;
                        for (int i = 0; i < n_cand; ++i) {
                            kept_sum += raw_w[base + cand[i]];
                        }
                        const float scale = (kept_sum > 1e-8f) ? (orig_sum / kept_sum) : 1.0f;
                        for (int i = 0; i < n_cand; ++i) {
                            int k = cand[i];
                            eff_topk_ids_[base + k] = raw_ids[base + k];
                            eff_topk_w_[base + k] = raw_w[base + k] * scale;
                        }
                    }
                    eff_ids = eff_topk_ids_.data();
                    eff_w = eff_topk_w_.data();
                }
            }
        }

        // Fast bucket sort of (T * topk) routes into 256 experts
        const int total_slots = T * topk;
        std::memset(expert_counts_.data(), 0, num_experts_ * sizeof(int));
        for (int s = 0; s < total_slots; ++s) {
            int eid = eff_ids[s];
            if (eid >= 0 && eid < num_experts_) {
                expert_counts_[eid]++;
            }
        }

        int num_active = 0;
        int num_active_n0 = 0;
        int num_active_n1 = 0;
        int offset = 0;
        int tile_offset = 0;
        int max_exp_count = 0;
        const size_t freq_base = static_cast<size_t>(layer_idx) * static_cast<size_t>(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
            int c = expert_counts_[e];
            expert_offsets_[e] = offset;
            expert_cursors_[e] = offset;
            expert_tile_offsets_[e] = tile_offset;
            if (c > 0) {
                expert_freq_[freq_base + static_cast<size_t>(e)].fetch_add(
                    static_cast<uint32_t>(c), std::memory_order_relaxed
                );
                active_experts_[num_active++] = e;
                if (e < e_split_) {
                    active_n0_[num_active_n0++] = e;
                } else {
                    active_n1_[num_active_n1++] = e;
                }
                if (c > max_exp_count) max_exp_count = c;
                if (c >= 4) tile_offset += ((c + 15) >> 4);
            }
            offset += c;
        }

        // Fast exit if 100% of tokens' experts were served by the GPU Hot-Expert Cache!
        if (offset == 0) {
            std::memset(out_bf16.data_ptr(), 0, static_cast<size_t>(T) * kHiddenSize * sizeof(uint16_t));
            return;
        }

        std::memset(token_has_slot_.data(), 0, static_cast<size_t>(T) * sizeof(uint8_t));
        for (int s = 0; s < total_slots; ++s) {
            int eid = eff_ids[s];
            if (eid >= 0 && eid < num_experts_) {
                int pos = expert_cursors_[eid]++;
                int tok = s / topk;
                sorted_slots_[pos] = s;
                sorted_tokens_[pos] = tok;
                slot_to_sorted_[s] = pos;
                token_has_slot_[tok] = 1;
            } else {
                slot_to_sorted_[s] = -1;
            }
        }

        cur_T_ = T;
        cur_topk_ = topk;
        cur_num_active_ = num_active;
        cur_num_active_n0_ = num_active_n0;
        cur_num_active_n1_ = num_active_n1;
        cur_valid_slots_ = offset;

        const bool use_amx_tiles = (use_amx_hw_ && max_exp_count >= 4 && total_slots >= 32);
        const size_t active_bytes = static_cast<size_t>(num_active) * expert_bytes_;
        total_bytes_streamed_.fetch_add(active_bytes, std::memory_order_relaxed);
        const bool use_nta = (max_exp_count <= 4) && ((force_nta_mode_ >= 0)
            ? (force_nta_mode_ == 1)
            : (single_socket_ && l3_mib_ <= 64 && active_bytes > (static_cast<size_t>(l3_mib_) * 512ULL * 1024ULL)));

        // Populate Plain-C Workspace Bundle for active ISA vtable
        ws_.hidden_bf16 = reinterpret_cast<const uint16_t*>(hidden_bf16.data_ptr());
        ws_.out_bf16 = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());
        ws_.slot_to_sorted = slot_to_sorted_.data();
        ws_.topk_w = eff_w;
        ws_.sorted_tokens = sorted_tokens_.data();
        ws_.expert_offsets = expert_offsets_.data();
        ws_.expert_counts = expert_counts_.data();
        ws_.expert_tile_offsets = expert_tile_offsets_.data();
        ws_.x_u8 = x_u8_.data();
        ws_.x_scale = x_scale_.data();
        ws_.tiled_x_ptr = tiled_x_ptr_;
        ws_.sorted_x_scale = sorted_x_scale_.data();
        ws_.mid_u8 = mid_u8_.data();
        ws_.tiled_mid_ptr = tiled_mid_ptr_;
        ws_.mid_scale = mid_scale_.data();
        ws_.x_f32 = x_f32_.data();
        ws_.tiled_x_bf16_ptr = tiled_x_bf16_ptr_;
        ws_.mid_f32 = mid_f32_.data();
        ws_.mid_bf16 = mid_bf16_.data();
        ws_.tiled_mid_bf16_ptr = tiled_mid_bf16_ptr_;
        ws_.slot_out_f32 = slot_out_f32_.data();
        ws_.thread_buf_a = thread_buf_ptrs_a_.data();
        ws_.thread_buf_b = thread_buf_ptrs_b_.data();
        ws_.layer_w_int4 = is_fp8_ ? nullptr : reinterpret_cast<const ExpertWeightsINT4*>(layer_raw);
        ws_.layer_w_fp8 = is_fp8_ ? reinterpret_cast<const ExpertWeightsFP8*>(layer_raw) : nullptr;
        ws_.T = T;
        ws_.topk = topk;
        ws_.use_amx_tiles = use_amx_tiles;
        ws_.use_nta_prefetch = use_nta;

        // Phase 1: Input Preparation (skipped completely on AVX512-BF16 / AMX FP8, and skipped for 0-slot tokens!)
        if (!is_fp8_ || need_fp8_input_prep_) {
            if (T <= 16) {
                if (is_fp8_) {
                    for (int t = 0; t < T; ++t) {
                        if (token_has_slot_[t]) vtable_->prepare_input_fp8(ws_, t);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        if (token_has_slot_[t]) vtable_->prepare_input_int4(ws_, t);
                    }
                }
            } else {
                run_parallel_phase(kPhaseInputPrep);
            }
        }
        if (use_amx_tiles) {
            run_parallel_phase(kPhaseGatherSortedX);
        }

        // Phase 2: Fused W13 + SiLU*up (+ mid quant for INT4 / mid BF16 for DPBF16)
        w13_tasks_ = num_active * 4;
        w13_tasks_n0_ = num_active_n0 * 4;
        w13_tasks_n1_ = num_active_n1 * 4;
        run_parallel_phase(kPhaseW13);

        // Phase 3: W2 Projection [valid_slots, 2048]
        const int w2_splits = use_amx_tiles ? 8 : 4;
        cur_w2_splits_ = w2_splits;
        w2_tasks_ = num_active * w2_splits;
        w2_tasks_n0_ = num_active_n0 * w2_splits;
        w2_tasks_n1_ = num_active_n1 * w2_splits;
        run_parallel_phase(kPhaseW2);

        // Phase 4: Top-K Weighted Reduction -> BF16 [T, 2048]
        if (T <= 8 && single_socket_) {
            for (int t = 0; t < T; ++t) {
                if (!token_has_slot_[t]) {
                    std::memset(ws_.out_bf16 + static_cast<size_t>(t) * kHiddenSize, 0, kHiddenSize * sizeof(uint16_t));
                } else {
                    vtable_->reduce_chunk(ws_, t, 0, kHiddenSize);
                }
            }
        } else {
            run_parallel_phase(kPhaseReduce);
        }

        // Optional physically faithful Roofline memory-bandwidth governor (e.g. Dual-Channel DDR4 ~46 GB/s)
        if (sim_ddr_bw_gbs_ > 0.0) {
            const uint64_t min_mem_ns = static_cast<uint64_t>(static_cast<double>(active_bytes) / sim_ddr_bw_gbs_);
            const uint64_t target_end_ns = t_start_ns + min_mem_ns;
            uint64_t now_ns = monotonic_ns();
            if (now_ns < target_end_ns) {
                total_governor_wait_ns_.fetch_add(target_end_ns - now_ns, std::memory_order_relaxed);
                while (monotonic_ns() < target_end_ns) {
                    _mm_pause();
                }
            }
        }
    }

    torch::Tensor get_layer_expert_frequencies(int layer_idx) const {
        TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers_, "layer_idx out of range");
        auto out = torch::empty({num_experts_}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        int64_t* ptr = out.data_ptr<int64_t>();
        const size_t base = static_cast<size_t>(layer_idx) * static_cast<size_t>(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
            ptr[e] = static_cast<int64_t>(expert_freq_[base + static_cast<size_t>(e)].load(std::memory_order_relaxed));
        }
        return out;
    }

    void reset_expert_frequencies() {
        for (auto& v : expert_freq_) {
            v.store(0, std::memory_order_relaxed);
        }
    }

    std::pair<uint64_t, uint64_t> get_telemetry_stats() const {
        return {
            total_bytes_streamed_.load(std::memory_order_relaxed),
            total_governor_wait_ns_.load(std::memory_order_relaxed)
        };
    }

    void reset_telemetry_stats() {
        total_bytes_streamed_.store(0, std::memory_order_relaxed);
        total_governor_wait_ns_.store(0, std::memory_order_relaxed);
    }

    std::tuple<int, int, int, int> get_prefill_routing_config() const {
        return {prefill_max_experts_, prefill_vis_topk_, prefill_fg_vis_topk_, prefill_text_topk_};
    }

    void add_layer_expert_counts(int layer_idx, torch::Tensor counts_i32) {
        TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers_, "layer_idx out of range");
        TORCH_CHECK(counts_i32.is_contiguous() && counts_i32.dtype() == torch::kInt32 &&
                    counts_i32.device().is_cpu() && static_cast<int>(counts_i32.numel()) >= num_experts_,
                    "counts_i32 must be contiguous CPU int32[>=num_experts]");
        const int32_t* cptr = counts_i32.data_ptr<int32_t>();
        const size_t base = static_cast<size_t>(layer_idx) * static_cast<size_t>(num_experts_);
        for (int e = 0; e < num_experts_; ++e) {
            int32_t v = cptr[e];
            if (v > 0) {
                expert_freq_[base + static_cast<size_t>(e)].fetch_add(
                    static_cast<uint32_t>(v), std::memory_order_relaxed
                );
            }
        }
    }

    int gather_experts_to_buffer(
        int layer_idx,
        const std::vector<int>& expert_ids,
        torch::Tensor dst_u8
    ) {
        TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers_, "layer_idx out of range");
        const uint8_t* layer_raw = layers_raw_[layer_idx];
        TORCH_CHECK(layer_raw != nullptr, "Layer ", layer_idx, " weights not loaded");
        TORCH_CHECK(dst_u8.is_contiguous() && dst_u8.dtype() == torch::kUInt8 && dst_u8.device().is_cpu(),
                    "dst_u8 must be contiguous CPU uint8 tensor");
        const int K = static_cast<int>(expert_ids.size());
        if (K == 0) return 0;
        const size_t needed = static_cast<size_t>(K) * expert_bytes_;
        TORCH_CHECK(static_cast<size_t>(dst_u8.numel()) >= needed,
                    "dst_u8 too small: got ", dst_u8.numel(), " B, need ", needed, " B");
        uint8_t* dst_ptr = dst_u8.data_ptr<uint8_t>();

        if (K >= 4 && num_threads_ > 1) {
            if (!caller_pinned_) {
                pin_thread_to_core(core_ids_[0]);
                vtable_->init_thread();
                caller_pinned_ = true;
            }
            gather_src_layer_ = layer_raw;
            gather_eids_ptr_ = expert_ids.data();
            gather_count_ = K;
            gather_dst_ptr_ = dst_ptr;
            run_parallel_phase(kPhaseGatherExperts);
            return K;
        }

        for (int i = 0; i < K; ++i) {
            int eid = expert_ids[i];
            if (eid >= 0 && eid < num_experts_) {
                std::memcpy(
                    dst_ptr + static_cast<size_t>(i) * expert_bytes_,
                    layer_raw + static_cast<size_t>(eid) * expert_bytes_,
                    expert_bytes_
                );
            }
        }
        return K;
    }

    void start_async_gather(
        int slot_id,
        int layer_idx,
        const std::vector<int>& expert_ids,
        torch::Tensor dst_u8
    ) {
        TORCH_CHECK(slot_id == 0 || slot_id == 1, "slot_id must be 0 or 1");
        TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers_, "layer_idx out of range");
        TORCH_CHECK(layers_raw_[layer_idx] != nullptr, "Layer ", layer_idx, " weights not loaded");
        TORCH_CHECK(dst_u8.is_contiguous() && dst_u8.dtype() == torch::kUInt8 && dst_u8.device().is_cpu(),
                    "dst_u8 must be contiguous CPU uint8 tensor");
        const size_t needed = expert_ids.size() * expert_bytes_;
        TORCH_CHECK(static_cast<size_t>(dst_u8.numel()) >= needed, "dst_u8 too small for async gather");

        ensure_prefetch_worker_started();
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_done_cv_.wait(lk, [this, slot_id]() { return !pf_slots_[slot_id].busy; });
            pf_slots_[slot_id].layer_idx = layer_idx;
            pf_slots_[slot_id].eids = expert_ids;
            pf_slots_[slot_id].dst_ptr = dst_u8.data_ptr<uint8_t>();
            pf_slots_[slot_id].count_done = 0;
            pf_slots_[slot_id].busy = true;
            pf_slots_[slot_id].pending = true;
        }
        pf_cv_.notify_one();
    }

    int wait_async_gather(int slot_id) {
        TORCH_CHECK(slot_id == 0 || slot_id == 1, "slot_id must be 0 or 1");
        std::unique_lock<std::mutex> lk(pf_mu_);
        pf_done_cv_.wait(lk, [this, slot_id]() { return !pf_slots_[slot_id].busy; });
        return pf_slots_[slot_id].count_done;
    }

private:
    enum PhaseKind : int {
        kPhaseInputPrep = 1,
        kPhaseW13 = 2,
        kPhaseW2 = 4,
        kPhaseReduce = 5,
        kPhaseLoadFile = 6,
        kPhaseCopyTensor = 7,
        kPhaseGatherSortedX = 8,
        kPhaseGatherExperts = 9,
    };

    void configure_dtype(bool use_fp8) {
        is_fp8_ = use_fp8;
        expert_bytes_ = is_fp8_ ? sizeof(ExpertWeightsFP8) : sizeof(ExpertWeightsINT4);
        layer_bytes_ = static_cast<size_t>(num_experts_) * expert_bytes_;
    }

    bool any_layer_allocated() const {
        for (const uint8_t* p : layers_raw_) {
            if (p != nullptr) return true;
        }
        return false;
    }

    uint8_t* ensure_layer_allocated(int layer_idx) {
        if (layer_idx < 0 || layer_idx >= num_layers_) {
            throw std::out_of_range("layer_idx out of range");
        }
        if (layers_raw_[layer_idx] == nullptr) {
            constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
            const size_t padded_len = ((layer_bytes_ + kHugeAlign - 1) / kHugeAlign) * kHugeAlign;
            const size_t raw_len = padded_len + kHugeAlign;
            void* raw_p = mmap(nullptr, raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw_p == MAP_FAILED) {
                throw std::runtime_error("mmap failed for CPU MoE layer");
            }
            raw_allocs_[layer_idx] = {raw_p, raw_len};
            uintptr_t addr = reinterpret_cast<uintptr_t>(raw_p);
            uintptr_t aligned_addr = (addr + kHugeAlign - 1) & ~(kHugeAlign - 1);
            void* p = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
            const char* hp_env = std::getenv("SKYLET_AMX_MADV_HUGEPAGE");
            if (hp_env == nullptr || hp_env[0] != '0') {
                madvise(p, padded_len, MADV_HUGEPAGE);
            }
#endif
            const char* il_env = std::getenv("SKYLET_AMX_INTERLEAVE");
            if (single_socket_ && (il_env != nullptr && il_env[0] == '1')) {
                unsigned long nodemask = 0x3UL;
                syscall(SYS_mbind, p, padded_len, 3UL /* MPOL_INTERLEAVE */, &nodemask, 3UL, 0U);
            }
            layers_raw_[layer_idx] = reinterpret_cast<uint8_t*>(p);
        }
        return layers_raw_[layer_idx];
    }

    static void pin_thread_to_core(int core_id) {
        if (core_id < 0) return;
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(core_id, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    static void pin_thread_to_cores(const std::vector<int>& core_ids) {
        if (core_ids.empty()) return;
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        for (int cid : core_ids) {
            if (cid >= 0) CPU_SET(cid, &cpuset);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    void ensure_prefetch_worker_started() {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_started_) return;
        pf_started_ = true;
        pf_worker_ = std::thread([this]() { prefetch_worker_loop(); });
    }

    void prefetch_worker_loop() {
        pin_thread_to_cores(runtime_core_ids_);
        while (true) {
            int active_slot = -1;
            int layer_idx = -1;
            uint8_t* dst_ptr = nullptr;
            std::vector<int> local_eids;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [this]() {
                    return pf_stop_ || pf_slots_[2].pending || pf_slots_[0].pending || pf_slots_[1].pending;
                });
                if (pf_stop_) break;
                // Prioritize slot 2 (synchronous 50/50 split helper), then async lookahead slots 0 & 1
                for (int s : {2, 0, 1}) {
                    if (pf_slots_[s].pending) {
                        active_slot = s;
                        pf_slots_[s].pending = false;
                        layer_idx = pf_slots_[s].layer_idx;
                        dst_ptr = pf_slots_[s].dst_ptr;
                        local_eids = pf_slots_[s].eids;
                        break;
                    }
                }
            }
            if (active_slot >= 0 && layer_idx >= 0 && layer_idx < num_layers_) {
                const uint8_t* src_layer = layers_raw_[layer_idx];
                const int K = static_cast<int>(local_eids.size());
                if (src_layer != nullptr && dst_ptr != nullptr) {
                    for (int i = 0; i < K; ++i) {
                        int eid = local_eids[i];
                        if (eid >= 0 && eid < num_experts_) {
                            std::memcpy(
                                dst_ptr + static_cast<size_t>(i) * expert_bytes_,
                                src_layer + static_cast<size_t>(eid) * expert_bytes_,
                                expert_bytes_
                            );
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pf_mu_);
                    pf_slots_[active_slot].count_done = K;
                    pf_slots_[active_slot].busy = false;
                }
                pf_done_cv_.notify_all();
            }
        }
    }

    void resize_workspace(int max_tokens, int max_topk = 8) {
        max_tokens_ = max_tokens;
        max_topk_ = max_topk;
        const size_t max_slots = static_cast<size_t>(max_tokens) * max_topk;
        const size_t max_tiles = (max_slots / 16) + static_cast<size_t>(num_experts_) + 4;

        x_u8_.resize(static_cast<size_t>(max_tokens) * kHiddenSize);
        x_scale_.resize(static_cast<size_t>(max_tokens) * kW13G);
        tiled_x_u8_.resize(max_tiles * kW13G * 2048 + 64, 128);
        tiled_x_ptr_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tiled_x_u8_.data()) + 63ULL) & ~63ULL);
        sorted_x_scale_.resize((max_slots + 32) * kW13G, 0.0f);

        x_f32_.resize(static_cast<size_t>(max_tokens) * kHiddenSize);
        tiled_x_bf16_.resize(max_tiles * kW13G * 2048 + 64, 0);
        tiled_x_bf16_ptr_ = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(tiled_x_bf16_.data()) + 63ULL) & ~63ULL);

        mid_f32_.resize(max_slots * kInterSize);
        mid_bf16_.resize((max_slots + 32) * kInterStride, 0);
        tiled_mid_bf16_.resize(max_tiles * kW2G * 2048 + 64, 0);
        tiled_mid_bf16_ptr_ = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(tiled_mid_bf16_.data()) + 63ULL) & ~63ULL);

        mid_u8_.resize((max_slots + 32) * kInterStride, 128);
        tiled_mid_u8_.resize(max_tiles * kW2G * 2048 + 64, 128);
        tiled_mid_ptr_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(tiled_mid_u8_.data()) + 63ULL) & ~63ULL);
        mid_scale_.resize((max_slots + 32) * kW2G, 0.0f);

        slot_out_f32_.resize(max_slots * kHiddenSize);
        thread_buf_a_.resize(num_threads_);
        thread_buf_b_.resize(num_threads_);
        thread_buf_ptrs_a_.resize(num_threads_);
        thread_buf_ptrs_b_.resize(num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            thread_buf_a_[t].resize(max_slots * 16);
            thread_buf_b_[t].resize(max_slots * 16);
            thread_buf_ptrs_a_[t] = thread_buf_a_[t].data();
            thread_buf_ptrs_b_[t] = thread_buf_b_[t].data();
        }

        expert_counts_.resize(num_experts_);
        expert_offsets_.resize(num_experts_);
        expert_tile_offsets_.resize(num_experts_);
        expert_cursors_.resize(num_experts_);
        active_experts_.resize(num_experts_);
        active_n0_.resize(num_experts_);
        active_n1_.resize(num_experts_);
        sorted_slots_.resize(max_slots);
        sorted_tokens_.resize(max_slots);
        slot_to_sorted_.resize(max_slots);
        eff_topk_ids_.resize(max_slots, -1);
        eff_topk_w_.resize(max_slots, 0.0f);
        token_has_slot_.resize(static_cast<size_t>(max_tokens), 1);
        expert_scores_.resize(num_experts_, 0.0f);
        expert_keep_mask_.resize(num_experts_, 0);
        expert_rank_idx_.resize(num_experts_, 0);
    }

    void run_parallel_phase(PhaseKind kind) {
        cur_kind_ = kind;
        task_counter_.store(0, std::memory_order_relaxed);
        task_counter_n0_.store(0, std::memory_order_relaxed);
        task_counter_n1_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        phase_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
        }

        execute_phase_work(0, kind);

        if (num_threads_ > 1) {
            while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
                _mm_pause();
            }
        }
    }

    void worker_loop(int tid) {
        pin_thread_to_core(core_ids_[tid]);
        vtable_->init_thread();
        uint32_t seen_phase = 0;
        ready_workers_.fetch_add(1, std::memory_order_release);

        while (true) {
            int spin = 0;
            uint32_t p = phase_.load(std::memory_order_acquire);
            while (p == seen_phase && !stop_.load(std::memory_order_relaxed)) {
                if (spin < spin_iters_) {
                    _mm_pause();
                    ++spin;
                } else {
                    sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                    p = phase_.load(std::memory_order_acquire);
                    if (p == seen_phase && !stop_.load(std::memory_order_relaxed)) {
                        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&phase_), FUTEX_WAIT_PRIVATE, seen_phase, nullptr, nullptr, 0);
                    }
                    sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                }
                p = phase_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen_phase = p;

            execute_phase_work(tid, cur_kind_);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    void execute_phase_work(int tid, PhaseKind kind) {
        if (kind == kPhaseInputPrep) {
            while (true) {
                int t = task_counter_.fetch_add(1, std::memory_order_relaxed);
                if (t >= cur_T_) break;
                if (!token_has_slot_[t]) continue;
                if (is_fp8_) vtable_->prepare_input_fp8(ws_, t);
                else vtable_->prepare_input_int4(ws_, t);
            }
        } else if (kind == kPhaseGatherSortedX) {
            while (true) {
                int a_idx = task_counter_.fetch_add(1, std::memory_order_relaxed);
                if (a_idx >= cur_num_active_) break;
                vtable_->gather_amx_x(ws_, active_experts_[a_idx], is_fp8_);
            }
        } else if (kind == kPhaseW13) {
            const int my_nd = core_nodes_[tid];
            const int n_passes = single_socket_ ? 1 : 2;
            for (int pass = 0; pass < n_passes; ++pass) {
                const int nd = (pass == 0) ? my_nd : (1 - my_nd);
                std::atomic<int>& ctr = (nd == 0) ? task_counter_n0_ : task_counter_n1_;
                const int limit = (nd == 0) ? w13_tasks_n0_ : w13_tasks_n1_;
                if (pass == 1 && !single_socket_ && (limit - ctr.load(std::memory_order_relaxed)) < 12) {
                    break;
                }
                const int* act_arr = (nd == 0) ? active_n0_.data() : active_n1_.data();
                while (true) {
                    if (pass == 1 && !single_socket_ && (limit - ctr.load(std::memory_order_relaxed)) < 8) break;
                    int task = ctr.fetch_add(1, std::memory_order_relaxed);
                    if (task >= limit) break;
                    if (is_fp8_) vtable_->w13_chunk_fp8(ws_, tid, act_arr[task >> 2], task & 3);
                    else vtable_->w13_chunk_int4(ws_, tid, act_arr[task >> 2], task & 3);
                }
            }
        } else if (kind == kPhaseW2) {
            const int my_nd = core_nodes_[tid];
            const int n_passes = single_socket_ ? 1 : 2;
            for (int pass = 0; pass < n_passes; ++pass) {
                const int nd = (pass == 0) ? my_nd : (1 - my_nd);
                std::atomic<int>& ctr = (nd == 0) ? task_counter_n0_ : task_counter_n1_;
                const int limit = (nd == 0) ? w2_tasks_n0_ : w2_tasks_n1_;
                if (pass == 1 && !single_socket_ && (limit - ctr.load(std::memory_order_relaxed)) < 12) {
                    break;
                }
                const int* act_arr = (nd == 0) ? active_n0_.data() : active_n1_.data();
                while (true) {
                    if (pass == 1 && !single_socket_ && (limit - ctr.load(std::memory_order_relaxed)) < 8) break;
                    int task = ctr.fetch_add(1, std::memory_order_relaxed);
                    if (task >= limit) break;
                    int eid, nb0, nb1;
                    if (cur_w2_splits_ == 8) {
                        int chunk = task & 7;
                        eid = act_arr[task >> 3];
                        nb0 = chunk * 16;
                        nb1 = nb0 + 16;
                    } else {
                        int chunk = task & 3;
                        eid = act_arr[task >> 2];
                        nb0 = chunk * 32;
                        nb1 = nb0 + 32;
                    }
                    if (is_fp8_) vtable_->w2_chunk_fp8(ws_, tid, eid, nb0, nb1);
                    else vtable_->w2_chunk_int4(ws_, tid, eid, nb0, nb1);
                }
            }
        } else if (kind == kPhaseReduce) {
            const int total_red = cur_T_ * 8;
            while (true) {
                int task = task_counter_.fetch_add(1, std::memory_order_relaxed);
                if (task >= total_red) break;
                int t = task >> 3;
                int chunk = task & 7;
                if (!token_has_slot_[t]) {
                    if (chunk == 0) {
                        std::memset(ws_.out_bf16 + static_cast<size_t>(t) * kHiddenSize, 0, kHiddenSize * sizeof(uint16_t));
                    }
                    continue;
                }
                int col0 = chunk * 256;
                vtable_->reduce_chunk(ws_, t, col0, col0 + 256);
            }
        } else if (kind == kPhaseLoadFile) {
            constexpr size_t kReadBlock = 2ULL * 1024ULL * 1024ULL;
            const int num_blocks = static_cast<int>((layer_bytes_ + kReadBlock - 1) / kReadBlock);
            const size_t split_byte = static_cast<size_t>(e_split_) * expert_bytes_;
            const int split_blk = (e_split_ >= num_experts_)
                ? num_blocks
                : ((e_split_ <= 0)
                    ? 0
                    : std::max(0, std::min(num_blocks, static_cast<int>((split_byte + kReadBlock / 2) / kReadBlock))));
            const size_t split_aligned = std::min(layer_bytes_, static_cast<size_t>(split_blk) * kReadBlock);
            const int my_nd = core_nodes_[tid];
            if (my_nd == 0 && split_blk > 0) {
                while (true) {
                    int blk = task_counter_n0_.fetch_add(1, std::memory_order_relaxed);
                    if (blk >= split_blk) break;
                    const size_t off = static_cast<size_t>(blk) * kReadBlock;
                    const size_t to_read = std::min(kReadBlock, split_aligned - off);
                    size_t done = 0;
                    while (done < to_read) {
                        ssize_t r = pread(load_fd_, load_dst_ + off + done, to_read - done, static_cast<off_t>(off + done));
                        if (r <= 0) break;
                        done += static_cast<size_t>(r);
                    }
                }
            } else if (my_nd != 0 && split_blk < num_blocks) {
                const int n1_blocks = num_blocks - split_blk;
                while (true) {
                    int rel = task_counter_n1_.fetch_add(1, std::memory_order_relaxed);
                    if (rel >= n1_blocks) break;
                    const int blk = split_blk + rel;
                    const size_t off = static_cast<size_t>(blk) * kReadBlock;
                    const size_t to_read = std::min(kReadBlock, layer_bytes_ - off);
                    size_t done = 0;
                    while (done < to_read) {
                        ssize_t r = pread(load_fd_, load_dst_ + off + done, to_read - done, static_cast<off_t>(off + done));
                        if (r <= 0) break;
                        done += static_cast<size_t>(r);
                    }
                }
            }
        } else if (kind == kPhaseCopyTensor) {
            const size_t chunk_sz = (layer_bytes_ + num_threads_ - 1) / num_threads_;
            const size_t off = static_cast<size_t>(tid) * chunk_sz;
            if (off < layer_bytes_) {
                size_t to_copy = std::min(chunk_sz, layer_bytes_ - off);
                std::memcpy(load_dst_ + off, load_src_ptr_ + off, to_copy);
            }
        } else if (kind == kPhaseGatherExperts) {
            while (true) {
                int idx = task_counter_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= gather_count_) break;
                int eid = gather_eids_ptr_[idx];
                if (eid >= 0 && eid < num_experts_) {
                    std::memcpy(
                        gather_dst_ptr_ + static_cast<size_t>(idx) * expert_bytes_,
                        gather_src_layer_ + static_cast<size_t>(eid) * expert_bytes_,
                        expert_bytes_
                    );
                }
            }
        }
    }

    int num_layers_;
    int num_experts_;
    int num_threads_;
    std::vector<int> core_ids_;
    std::vector<int> runtime_core_ids_;
    std::vector<int> core_nodes_;
    const KernelVTable* vtable_ = nullptr;
    bool use_amx_hw_ = false;
    bool need_fp8_input_prep_ = true;
    bool is_fp8_ = false;
    bool dtype_auto_pending_ = true;
    int e_split_ = 256;
    bool single_socket_ = false;
    bool caller_pinned_ = false;
    int l3_mib_ = 64;
    int force_nta_mode_ = -1;
    double sim_ddr_bw_gbs_ = 0.0;

    int decode_topk_ = 8;
    int decode_boundary_topk_ = 8;
    float decode_prob_keep_ = 1.0f;
    int prefill_max_experts_ = 80;
    int prefill_vis_topk_ = 4;
    int prefill_fg_vis_topk_ = 8;
    int prefill_text_topk_ = 8;
    int spin_iters_ = 4000000;

    std::vector<uint8_t*> layers_raw_;
    std::vector<std::pair<void*, size_t>> raw_allocs_;
    size_t expert_bytes_ = sizeof(ExpertWeightsINT4);
    size_t layer_bytes_ = 0;

    std::vector<std::atomic<uint32_t>> expert_freq_;
    std::atomic<uint64_t> total_bytes_streamed_{0};
    std::atomic<uint64_t> total_governor_wait_ns_{0};

    int max_tokens_ = 0;
    int max_topk_ = 8;
    std::vector<uint8_t> x_u8_;
    std::vector<float> x_scale_;
    std::vector<uint8_t> tiled_x_u8_;
    uint8_t* tiled_x_ptr_ = nullptr;
    std::vector<float> sorted_x_scale_;

    std::vector<float> x_f32_;
    std::vector<uint16_t> tiled_x_bf16_;
    uint16_t* tiled_x_bf16_ptr_ = nullptr;

    std::vector<float> mid_f32_;
    std::vector<uint16_t> mid_bf16_;
    std::vector<uint16_t> tiled_mid_bf16_;
    uint16_t* tiled_mid_bf16_ptr_ = nullptr;

    std::vector<uint8_t> mid_u8_;
    std::vector<uint8_t> tiled_mid_u8_;
    uint8_t* tiled_mid_ptr_ = nullptr;
    std::vector<float> mid_scale_;
    std::vector<float> slot_out_f32_;
    std::vector<std::vector<float>> thread_buf_a_;
    std::vector<std::vector<float>> thread_buf_b_;
    std::vector<float*> thread_buf_ptrs_a_;
    std::vector<float*> thread_buf_ptrs_b_;

    std::vector<int> expert_counts_;
    std::vector<int> expert_offsets_;
    std::vector<int> expert_tile_offsets_;
    std::vector<int> expert_cursors_;
    std::vector<int> active_experts_;
    std::vector<int> active_n0_;
    std::vector<int> active_n1_;
    std::vector<int> sorted_slots_;
    std::vector<int> sorted_tokens_;
    std::vector<int> slot_to_sorted_;
    std::vector<int32_t> eff_topk_ids_;
    std::vector<float> eff_topk_w_;
    std::vector<uint8_t> token_has_slot_;
    std::vector<float> expert_scores_;
    std::vector<uint8_t> expert_keep_mask_;
    std::vector<int> expert_rank_idx_;

    MoEWorkspacePtrs ws_{};

    alignas(64) std::atomic<uint32_t> phase_{0};
    alignas(64) std::atomic<int> task_counter_{0};
    alignas(64) std::atomic<int> task_counter_n0_{0};
    alignas(64) std::atomic<int> task_counter_n1_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<int> ready_workers_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;

    PhaseKind cur_kind_ = kPhaseInputPrep;
    int cur_T_ = 0;
    int cur_topk_ = 8;
    int cur_num_active_ = 0;
    int cur_num_active_n0_ = 0;
    int cur_num_active_n1_ = 0;
    int cur_valid_slots_ = 0;
    int w13_tasks_ = 0;
    int w13_tasks_n0_ = 0;
    int w13_tasks_n1_ = 0;
    int w2_tasks_ = 0;
    int w2_tasks_n0_ = 0;
    int w2_tasks_n1_ = 0;
    int cur_w2_splits_ = 8;

    int load_fd_ = -1;
    const uint8_t* load_src_ptr_ = nullptr;
    uint8_t* load_dst_ = nullptr;
    const uint8_t* gather_src_layer_ = nullptr;
    const int* gather_eids_ptr_ = nullptr;
    int gather_count_ = 0;
    uint8_t* gather_dst_ptr_ = nullptr;

    struct AsyncGatherSlot {
        int layer_idx = -1;
        std::vector<int> eids;
        uint8_t* dst_ptr = nullptr;
        int count_done = 0;
        bool pending = false;
        bool busy = false;
    };
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_done_cv_;
    bool pf_started_ = false;
    bool pf_stop_ = false;
    AsyncGatherSlot pf_slots_[3];
    std::thread pf_worker_;
};

// 1) Offline INT4 (g128) Packer (100% compatible with v1 .amx4 shards)
torch::Tensor pack_layer_int4_g128(
    torch::Tensor gate_q_i8,      // [E, 512, 2048] int8 in [-8, +7]
    torch::Tensor gate_sw_bf16,   // [E, 16, 512] bfloat16
    torch::Tensor up_q_i8,        // [E, 512, 2048] int8 in [-8, +7]
    torch::Tensor up_sw_bf16,     // [E, 16, 512] bfloat16
    torch::Tensor down_q_i8,      // [E, 2048, 512] int8 in [-8, +7]
    torch::Tensor down_sw_bf16    // [E, 4, 2048] bfloat16
) {
    TORCH_CHECK(gate_q_i8.is_contiguous() && up_q_i8.is_contiguous() && down_q_i8.is_contiguous());
    TORCH_CHECK(gate_sw_bf16.is_contiguous() && up_sw_bf16.is_contiguous() && down_sw_bf16.is_contiguous());
    const int E = static_cast<int>(gate_q_i8.size(0));

    auto out = torch::empty({static_cast<int64_t>(E) * static_cast<int64_t>(sizeof(ExpertWeightsINT4))},
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    ExpertWeightsINT4* dst_ew = reinterpret_cast<ExpertWeightsINT4*>(out.data_ptr<uint8_t>());

    const int8_t* gq = gate_q_i8.data_ptr<int8_t>();
    const uint16_t* gsw = reinterpret_cast<const uint16_t*>(gate_sw_bf16.data_ptr());
    const int8_t* uq = up_q_i8.data_ptr<int8_t>();
    const uint16_t* usw = reinterpret_cast<const uint16_t*>(up_sw_bf16.data_ptr());
    const int8_t* dq = down_q_i8.data_ptr<int8_t>();
    const uint16_t* dsw = reinterpret_cast<const uint16_t*>(down_sw_bf16.data_ptr());

    auto pack_one_block = [](const int8_t* w_nk, int K, int n0, int g, const uint16_t* sw_gn, int N, BlockG128& blk) {
        std::memset(&blk, 0, sizeof(BlockG128));
        const int k_base = g * 128;
        int32_t sums[16] = {0};
        for (int c = 0; c < 16; ++c) {
            const int n = n0 + c;
            const int8_t* row_w = w_nk + static_cast<size_t>(n) * K + k_base;
            blk.scale_bf16[c] = sw_gn[static_cast<size_t>(g) * N + n];
            for (int k = 0; k < 128; ++k) {
                sums[c] += static_cast<int32_t>(row_w[k]);
            }
            blk.sum_wq[c] = static_cast<int16_t>(sums[c]);

            for (int r = 0; r < 8; ++r) {
                for (int p = 0; p < 4; ++p) {
                    uint8_t q_lo = static_cast<uint8_t>((row_w[4 * r + p] + 8) & 0x0F);
                    uint8_t q_hi = static_cast<uint8_t>((row_w[4 * (r + 8) + p] + 8) & 0x0F);
                    blk.packed_b0[r][4 * c + p] = static_cast<uint8_t>(q_lo | (q_hi << 4));
                }
            }
            for (int r = 0; r < 8; ++r) {
                for (int p = 0; p < 4; ++p) {
                    uint8_t q_lo = static_cast<uint8_t>((row_w[64 + 4 * r + p] + 8) & 0x0F);
                    uint8_t q_hi = static_cast<uint8_t>((row_w[64 + 4 * (r + 8) + p] + 8) & 0x0F);
                    blk.packed_b1[r][4 * c + p] = static_cast<uint8_t>(q_lo | (q_hi << 4));
                }
            }
        }
    };

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < E; ++e) {
        ExpertWeightsINT4& ew = dst_ew[e];
        const int8_t* gq_e = gq + static_cast<size_t>(e) * 512 * 2048;
        const uint16_t* gsw_e = gsw + static_cast<size_t>(e) * 16 * 512;
        const int8_t* uq_e = uq + static_cast<size_t>(e) * 512 * 2048;
        const uint16_t* usw_e = usw + static_cast<size_t>(e) * 16 * 512;
        const int8_t* dq_e = dq + static_cast<size_t>(e) * 2048 * 512;
        const uint16_t* dsw_e = dsw + static_cast<size_t>(e) * 4 * 2048;

        for (int p = 0; p < 32; ++p) {
            for (int g = 0; g < kW13G; ++g) {
                pack_one_block(gq_e, 2048, p * 16, g, gsw_e, 512, ew.w13_pairs[p][0][g]);
                pack_one_block(uq_e, 2048, p * 16, g, usw_e, 512, ew.w13_pairs[p][1][g]);
            }
        }
        for (int nb = 0; nb < kW2NB; ++nb) {
            for (int g = 0; g < kW2G; ++g) {
                pack_one_block(dq_e, 512, nb * 16, g, dsw_e, 2048, ew.w2[nb][g]);
            }
        }
    }
    return out;
}

// 2) Offline Zero-Error Native FP8 (e4m3fn) Packer: preserves exact float8_e4m3fn bytes + [128,128] float32 scales!
torch::Tensor pack_layer_fp8_g128(
    torch::Tensor gate_fp8_u8,    // [E, 512, 2048] uint8 view of float8_e4m3fn
    torch::Tensor gate_scale_f32, // [E, 4, 16] float32
    torch::Tensor up_fp8_u8,      // [E, 512, 2048] uint8 view of float8_e4m3fn
    torch::Tensor up_scale_f32,   // [E, 4, 16] float32
    torch::Tensor down_fp8_u8,    // [E, 2048, 512] uint8 view of float8_e4m3fn
    torch::Tensor down_scale_f32  // [E, 16, 4] float32
) {
    TORCH_CHECK(gate_fp8_u8.is_contiguous() && up_fp8_u8.is_contiguous() && down_fp8_u8.is_contiguous(),
                "FP8 uint8 tensors must be contiguous");
    TORCH_CHECK(gate_scale_f32.is_contiguous() && up_scale_f32.is_contiguous() && down_scale_f32.is_contiguous(),
                "FP8 scale tensors must be contiguous");
    TORCH_CHECK(gate_fp8_u8.dtype() == torch::kUInt8 && up_fp8_u8.dtype() == torch::kUInt8 && down_fp8_u8.dtype() == torch::kUInt8,
                "Pass .view(torch.uint8) of float8_e4m3fn tensors");
    TORCH_CHECK(gate_scale_f32.dtype() == torch::kFloat32 && up_scale_f32.dtype() == torch::kFloat32 && down_scale_f32.dtype() == torch::kFloat32,
                "Scale tensors must be float32");

    const int E = static_cast<int>(gate_fp8_u8.size(0));
    auto out = torch::empty({static_cast<int64_t>(E) * static_cast<int64_t>(sizeof(ExpertWeightsFP8))},
                            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    ExpertWeightsFP8* dst_ew = reinterpret_cast<ExpertWeightsFP8*>(out.data_ptr<uint8_t>());

    const uint8_t* gw = gate_fp8_u8.data_ptr<uint8_t>();
    const float* gsc = gate_scale_f32.data_ptr<float>();
    const uint8_t* uw = up_fp8_u8.data_ptr<uint8_t>();
    const float* usc = up_scale_f32.data_ptr<float>();
    const uint8_t* dw = down_fp8_u8.data_ptr<uint8_t>();
    const float* dsc = down_scale_f32.data_ptr<float>();

    auto pack_fp8_block = [](const uint8_t* w_nk, int K, int n0, int g, BlockFP8G128& blk) {
        const int k_base = g * 128;
        for (int kp = 0; kp < 64; ++kp) {
            const int k0 = k_base + 2 * kp;
            for (int c = 0; c < 16; ++c) {
                const uint8_t* row = w_nk + static_cast<size_t>(n0 + c) * K;
                blk.vnni2[kp][2 * c + 0] = row[k0];
                blk.vnni2[kp][2 * c + 1] = row[k0 + 1];
            }
        }
    };

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < E; ++e) {
        ExpertWeightsFP8& ew = dst_ew[e];
        std::memset(&ew, 0, sizeof(ExpertWeightsFP8));

        const uint8_t* gw_e = gw + static_cast<size_t>(e) * 512 * 2048;
        const float* gsc_e = gsc + static_cast<size_t>(e) * 4 * 16;
        const uint8_t* uw_e = uw + static_cast<size_t>(e) * 512 * 2048;
        const float* usc_e = usc + static_cast<size_t>(e) * 4 * 16;
        const uint8_t* dw_e = dw + static_cast<size_t>(e) * 2048 * 512;
        const float* dsc_e = dsc + static_cast<size_t>(e) * 16 * 4;

        std::memcpy(ew.scale_gate, gsc_e, 4 * 16 * sizeof(float));
        std::memcpy(ew.scale_up, usc_e, 4 * 16 * sizeof(float));
        std::memcpy(ew.scale_down, dsc_e, 16 * 4 * sizeof(float));

        for (int p = 0; p < 32; ++p) {
            for (int g = 0; g < kW13G; ++g) {
                pack_fp8_block(gw_e, 2048, p * 16, g, ew.w13_pairs[p][0][g]);
                pack_fp8_block(uw_e, 2048, p * 16, g, ew.w13_pairs[p][1][g]);
            }
        }
        for (int nb = 0; nb < kW2NB; ++nb) {
            for (int g = 0; g < kW2G; ++g) {
                pack_fp8_block(dw_e, 512, nb * 16, g, ew.w2[nb][g]);
            }
        }
    }
    return out;
}

}  // namespace skylet

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    auto cls = py::class_<skylet::KTAMXMoEEngine>(m, "SkyletMoEEngine")
        .def(py::init<int, int, const std::vector<int>&, const std::string&, const std::string&, const std::vector<int>&>(),
             py::arg("num_layers"),
             py::arg("num_experts"),
             py::arg("core_ids"),
             py::arg("moe_dtype") = "auto",
             py::arg("force_isa") = "auto",
             py::arg("runtime_core_ids") = std::vector<int>{})
        .def("amx_enabled", &skylet::KTAMXMoEEngine::amx_enabled)
        .def("active_isa", &skylet::KTAMXMoEEngine::active_isa)
        .def("moe_dtype", &skylet::KTAMXMoEEngine::moe_dtype_str)
        .def("load_layer_from_file", &skylet::KTAMXMoEEngine::load_layer_from_file)
        .def("load_layer_from_tensor", &skylet::KTAMXMoEEngine::load_layer_from_tensor)
        .def("forward_layer", &skylet::KTAMXMoEEngine::forward_layer,
             py::arg("layer_idx"), py::arg("hidden_bf16"), py::arg("topk_ids_i32"),
             py::arg("topk_w_f32"), py::arg("out_bf16"), py::arg("mm_mask_opt") = py::none(),
             py::call_guard<py::gil_scoped_release>())
        .def("get_layer_expert_frequencies", &skylet::KTAMXMoEEngine::get_layer_expert_frequencies,
             py::arg("layer_idx"))
        .def("reset_expert_frequencies", &skylet::KTAMXMoEEngine::reset_expert_frequencies)
        .def("get_telemetry_stats", &skylet::KTAMXMoEEngine::get_telemetry_stats)
        .def("reset_telemetry_stats", &skylet::KTAMXMoEEngine::reset_telemetry_stats)
        .def("get_prefill_routing_config", &skylet::KTAMXMoEEngine::get_prefill_routing_config)
        .def("add_layer_expert_counts", &skylet::KTAMXMoEEngine::add_layer_expert_counts,
             py::arg("layer_idx"), py::arg("counts_i32"))
        .def("gather_experts_to_buffer", &skylet::KTAMXMoEEngine::gather_experts_to_buffer,
             py::arg("layer_idx"), py::arg("expert_ids"), py::arg("dst_u8"))
        .def("start_async_gather", &skylet::KTAMXMoEEngine::start_async_gather,
             py::arg("slot_id"), py::arg("layer_idx"), py::arg("expert_ids"), py::arg("dst_u8"))
        .def("wait_async_gather", &skylet::KTAMXMoEEngine::wait_async_gather,
             py::arg("slot_id"));

    m.attr("KTAMXMoEEngine") = cls;
    m.def("pack_layer_int4_g128", &skylet::pack_layer_int4_g128,
          "Pack quantized INT4 [-8..7] MoE layer weights into Multi-ISA BlockG128 layout");
    m.def("pack_layer_fp8_g128", &skylet::pack_layer_fp8_g128,
          "Pack native FP8 (e4m3fn) + [128,128] float32 block scales into zero-error Multi-ISA BlockFP8G128 layout");
}
