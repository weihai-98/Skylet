"""Multi-Topology Physical-Core Affinity Guard for Skylet.

Supports configurable core counts (`SKYLET_MAX_CORES`, from 2 cores up to full machine
physical cores, no longer hardcoded to <=12) and topology-aware thread partitioning across:
1. Single-Socket Single-CCX (e.g. AMD Ryzen 5800X 8C, Intel 10th/11th Gen Desktop).
2. Single-Socket Multi-CCD (e.g. AMD Ryzen 5900X/5950X/7900X/7950X/9900X/9950X): aligns MoE
   worker cores within the same L3 CCD domain first to minimize Infinity Fabric latency.
3. Intel 12th-15th Gen Hybrid P-core + E-core (Alder/Raptor/Arrow Lake): prioritizes high-clock
   P-cores for synchronous MoE barrier threads and places background Runtime/ASR/Xvfb on remaining cores.
4. Dual-Socket Server NUMA (e.g. Intel Xeon Sapphire/Emerald/Granite Rapids): aggregates MoE
   cores onto a single socket when fitting within one socket (0 cross-socket Intel UPI barriers),
   or splits cleanly across sockets for large core counts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorePartition:
    numa_node: int
    all_cores: list[int]
    amx_cores: list[int]      # Kept named `amx_cores` for 100% v1 API compatibility (represents MoE worker cores)
    runtime_cores: list[int]
    topology_kind: str = "unknown"

    @property
    def moe_cores(self) -> list[int]:
        return self.amx_cores

    @property
    def topology(self) -> str:
        return self.topology_kind

    @property
    def all_csv(self) -> str:
        return ",".join(str(c) for c in self.all_cores)

    @property
    def amx_csv(self) -> str:
        return ",".join(str(c) for c in self.amx_cores)

    @property
    def runtime_csv(self) -> str:
        return ",".join(str(c) for c in self.runtime_cores)


def _parse_cpu_list(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def detect_gpu_numa_node(gpu_index: int = 0) -> int:
    """Detect PCIe NUMA node of visible CUDA device `gpu_index` via NVML + sysfs."""
    try:
        import pynvml
        pynvml.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis and vis.split(",")[gpu_index].strip().isdigit():
            phys_idx = int(vis.split(",")[gpu_index].strip())
            h = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
        elif vis and vis.split(",")[gpu_index].strip().startswith("GPU-"):
            h = pynvml.nvmlDeviceGetHandleByUUID(vis.split(",")[gpu_index].strip())
        else:
            h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        pci = pynvml.nvmlDeviceGetPciInfo(h)
        bus_id = pci.busId.decode() if isinstance(pci.busId, bytes) else str(pci.busId)
        parts = bus_id.lower().split(":")
        if len(parts) == 3 and len(parts[0]) > 4:
            bus_id_norm = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
        else:
            bus_id_norm = bus_id.lower()
        numa_file = Path(f"/sys/bus/pci/devices/{bus_id_norm}/numa_node")
        if numa_file.is_file():
            node = int(numa_file.read_text().strip())
            if node >= 0:
                return node
    except Exception:
        pass
    return 0


def get_physical_core_map() -> dict[tuple[int, int], list[int]]:
    """Map (socket_id, physical_core_id) -> sorted logical CPU IDs."""
    mapping: dict[tuple[int, int], list[int]] = {}
    cpu_root = Path("/sys/devices/system/cpu")
    for p in sorted(cpu_root.glob("cpu[0-9]*")):
        name = p.name[3:]
        if not name.isdigit():
            continue
        cid = int(name)
        topo = p / "topology"
        if not (topo / "core_id").is_file():
            continue
        try:
            pkg = int((topo / "physical_package_id").read_text().strip())
            core = int((topo / "core_id").read_text().strip())
            mapping.setdefault((pkg, core), []).append(cid)
        except Exception:
            continue
    for k in mapping:
        mapping[k].sort()
    return mapping


def _get_intel_p_cores() -> set[int]:
    """Return logical CPUs belonging to Intel Hybrid P-cores (`/sys/devices/cpu_core/cpus`), or empty set."""
    p_file = Path("/sys/devices/cpu_core/cpus")
    if p_file.is_file():
        try:
            return set(_parse_cpu_list(p_file.read_text()))
        except Exception:
            pass
    return set()


def _get_cpu_l3_domain(cid: int) -> str:
    p = Path(f"/sys/devices/system/cpu/cpu{cid}/cache/index3/shared_cpu_list")
    if p.is_file():
        try:
            return p.read_text().strip()
        except Exception:
            pass
    return "0"


def _get_cpu_max_freq_khz(cid: int) -> int:
    p = Path(f"/sys/devices/system/cpu/cpu{cid}/cpufreq/cpuinfo_max_freq")
    if p.is_file():
        try:
            return int(p.read_text().strip())
        except Exception:
            pass
    return 0


_CACHED_PARTITION: CorePartition | None = None


def select_core_partition(
    max_cores: int | None = None,
    moe_threads: int | None = None,
    prefer_numa_node: int | None = None,
) -> CorePartition:
    """Select `max_cores` physical cores (configurable to any count >= 2, or None/'auto' for all allowed
    physical cores) and partition into isolated `moe_cores` (`amx_cores`) + `runtime_cores`."""
    global _CACHED_PARTITION
    use_global_cache = (prefer_numa_node is None and max_cores is None and moe_threads is None)
    if _CACHED_PARTITION is not None and use_global_cache:
        return _CACHED_PARTITION

    env_all = os.environ.get("SKYLET_PINNED_ALL_CORES", "").strip()
    env_amx = os.environ.get("SKYLET_PINNED_AMX_CORES", "").strip()
    env_rt = os.environ.get("SKYLET_PINNED_RUNTIME_CORES", "").strip()
    if env_all and env_amx and env_rt and use_global_cache:
        all_c = _parse_cpu_list(env_all)
        amx_c = [c for c in _parse_cpu_list(env_amx) if c in all_c]
        rt_c = [c for c in _parse_cpu_list(env_rt) if c in all_c]
        if all_c and amx_c and rt_c:
            numa_n = int(os.environ.get("SKYLET_PINNED_NUMA_NODE", str(detect_gpu_numa_node(0))))
            topo_k = os.environ.get("SKYLET_PINNED_TOPO_KIND", "pinned_env")
            _CACHED_PARTITION = CorePartition(
                numa_node=numa_n,
                all_cores=all_c,
                amx_cores=amx_c,
                runtime_cores=rt_c,
                topology_kind=topo_k,
            )
            return _CACHED_PARTITION

    allowed = sorted(os.sched_getaffinity(0))
    phys_map = get_physical_core_map()
    cpu_to_phys: dict[int, tuple[int, int]] = {}
    for pk, lcpus in phys_map.items():
        for lc in lcpus:
            cpu_to_phys[lc] = pk

    # Collect 1 primary logical CPU per distinct allowed physical core (disabling SMT sibling contention)
    distinct_allowed_phys: list[int] = []
    used_phys: set[tuple[int, int]] = set()
    for c in allowed:
        pk = cpu_to_phys.get(c, (-1, c))
        if pk in used_phys:
            continue
        used_phys.add(pk)
        distinct_allowed_phys.append(c)

    if max_cores is None:
        raw_mc = os.environ.get("SKYLET_MAX_CORES", "").strip().lower()
        if raw_mc in ("", "auto", "full", "max", "all", "none", "unbounded", "0"):
            max_cores = max(2, len(distinct_allowed_phys))
        else:
            parsed_mc = int(float(raw_mc))
            max_cores = max(2, len(distinct_allowed_phys)) if parsed_mc <= 0 else parsed_mc
    max_cores = max(2, max_cores)

    if moe_threads is None:
        raw_mt = os.environ.get(
            "SKYLET_COMPUTE_THREADS",
            os.environ.get("SKYLET_MOE_THREADS", os.environ.get("SKYLET_AMX_THREADS", "")),
        ).strip().lower()
        if raw_mt and raw_mt not in ("auto", "0") and raw_mt.isdigit():
            moe_threads = int(raw_mt)

    numa_node = detect_gpu_numa_node(0) if prefer_numa_node is None else prefer_numa_node
    numa_cpus: set[int] = set()
    numa_cpulist = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
    if numa_cpulist.is_file():
        numa_cpus = set(_parse_cpu_list(numa_cpulist.read_text()))

    p_cores = _get_intel_p_cores()
    local_phys = [c for c in distinct_allowed_phys if (not numa_cpus or c in numa_cpus)]
    remote_phys = [c for c in distinct_allowed_phys if (numa_cpus and c not in numa_cpus)]

    eff_max = (
        min(max_cores, len(distinct_allowed_phys))
        if len(distinct_allowed_phys) >= 2
        else min(max_cores, len(allowed))
    )
    if moe_threads is None:
        if eff_max <= 4:
            target_moe = max(1, eff_max - 1)
        elif eff_max <= 10:
            target_moe = eff_max - 2
        elif eff_max <= 15:
            target_moe = eff_max - 3
        else:
            target_moe = eff_max - 4
    else:
        target_moe = max(1, min(eff_max - 1, moe_threads))

    topo_kind = "single_ccx"
    if len(distinct_allowed_phys) >= 6 and local_phys and remote_phys:
        # Multi-Socket NUMA (e.g. Dual-Socket Xeon):
        topo_kind = "multi_socket_numa"
        if len(remote_phys) >= target_moe or len(local_phys) >= target_moe:
            # Keep 100% of MoE threads on ONE single socket when possible -> 0 cross-socket UPI barriers!
            if len(remote_phys) > len(local_phys):
                n_moe = min(target_moe, len(remote_phys))
                moe_cores = remote_phys[:n_moe]
                rt_need = eff_max - n_moe
                loc_take = min(len(local_phys), rt_need)
                rem_take = rt_need - loc_take
                runtime_cores = local_phys[:loc_take] + remote_phys[n_moe : n_moe + rem_take]
            elif len(local_phys) > len(remote_phys):
                keep_local_rt = 1 if (len(remote_phys) == 0 or len(local_phys) > target_moe) else 0
                n_moe = min(target_moe, len(local_phys) - keep_local_rt)
                moe_cores = local_phys[:n_moe]
                rt_need = eff_max - n_moe
                runtime_cores = (local_phys[n_moe:] + remote_phys)[:rt_need]
            else:
                if len(local_phys) >= target_moe:
                    moe_cores = local_phys[:target_moe]
                    runtime_cores = (local_phys[target_moe:] + remote_phys)[: (eff_max - target_moe)]
                else:
                    half = eff_max // 2
                    moe_cores = remote_phys[:half]
                    runtime_cores = local_phys[: (eff_max - half)]
        elif max(len(local_phys), len(remote_phys)) >= 3 and eff_max <= 12:
            # Never split <= 12-core spin-barrier AMX workers across two NUMA sockets (UPI kills barrier & DDR5 BW)!
            if len(local_phys) >= len(remote_phys):
                n_moe = min(target_moe, len(local_phys))
                moe_cores = local_phys[:n_moe]
                runtime_cores = (remote_phys + local_phys[n_moe:])[: max(1, eff_max - n_moe)]
            else:
                n_moe = min(target_moe, len(remote_phys))
                moe_cores = remote_phys[:n_moe]
                runtime_cores = (local_phys + remote_phys[n_moe:])[: max(1, eff_max - n_moe)]
        else:
            # Large core budget spanning both sockets
            chosen_all = (local_phys + remote_phys)[:eff_max]
            rt_cnt = eff_max - target_moe
            runtime_cores = chosen_all[:rt_cnt]
            moe_cores = chosen_all[rt_cnt:]
        chosen = moe_cores + runtime_cores
    else:
        # Single-socket consumer / workstation CPU:
        pool = list(local_phys + remote_phys)
        if p_cores:
            # Intel 12th-15th Gen Hybrid P-core + E-core: sort P-cores first (and by max clock)
            topo_kind = "intel_hybrid_pe"
            pool.sort(key=lambda c: (0 if c in p_cores else 1, -_get_cpu_max_freq_khz(c), c))
        else:
            # Group by L3 CCX/CCD domain (largest L3 group first) for AMD Multi-CCD (5900X/7900X/9950X)
            l3_groups: dict[str, list[int]] = {}
            for c in pool:
                l3_groups.setdefault(_get_cpu_l3_domain(c), []).append(c)
            if len(l3_groups) > 1:
                topo_kind = "multi_ccd"
                ordered_groups = sorted(l3_groups.values(), key=lambda g: (-len(g), g[0]))
                pool = [c for g in ordered_groups for c in g]

        chosen = pool[:eff_max]
        # Fallback only if fewer than 2 physical cores were detected
        if len(chosen) < eff_max:
            for c in allowed:
                if len(chosen) >= eff_max:
                    break
                if c not in chosen:
                    chosen.append(c)
        chosen = chosen[:eff_max]
        actual_moe = min(target_moe, max(1, len(chosen) - 1))
        moe_cores = chosen[:actual_moe]
        runtime_cores = chosen[actual_moe:] or chosen[-1:]

    moe_node = numa_node
    if moe_cores:
        c0 = moe_cores[0]
        for nd_dir in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
            cpulist_p = nd_dir / "cpulist"
            if cpulist_p.is_file() and c0 in _parse_cpu_list(cpulist_p.read_text()):
                moe_node = int(nd_dir.name[4:])
                break

    part = CorePartition(
        numa_node=moe_node,
        all_cores=chosen,
        amx_cores=moe_cores,
        runtime_cores=runtime_cores,
        topology_kind=topo_kind,
    )
    if use_global_cache:
        _CACHED_PARTITION = part
        os.environ["SKYLET_PINNED_NUMA_NODE"] = str(part.numa_node)
        os.environ["SKYLET_PINNED_ALL_CORES"] = part.all_csv
        os.environ["SKYLET_PINNED_AMX_CORES"] = part.amx_csv
        os.environ["SKYLET_PINNED_RUNTIME_CORES"] = part.runtime_csv
        os.environ["SKYLET_PINNED_TOPO_KIND"] = part.topology_kind
    return part


def select_12_core_partition(
    max_cores: int = 12,
    amx_threads: int | None = None,
    prefer_numa_node: int | None = None,
) -> CorePartition:
    """Backward-compatible wrapper supporting any configured `max_cores`."""
    return select_core_partition(
        max_cores=max_cores,
        moe_threads=amx_threads,
        prefer_numa_node=prefer_numa_node,
    )


def enforce_process_core_cap(cores: list[int], max_omp_threads: int = 2) -> None:
    """Bind current process strictly to `cores` and cap BLAS/OMP thread env vars."""
    if not cores:
        raise RuntimeError("enforce_process_core_cap requires a non-empty core list!")
    os.sched_setaffinity(0, set(cores))
    t_str = str(max(1, min(len(cores), max_omp_threads)))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = t_str


if __name__ == "__main__":
    import json
    part = select_core_partition()
    print(json.dumps({
        "numa_node": part.numa_node,
        "topology_kind": part.topology_kind,
        "all_cores": part.all_cores,
        "amx_cores": part.amx_cores,
        "runtime_cores": part.runtime_cores,
        "all_csv": part.all_csv,
        "amx_csv": part.amx_csv,
        "runtime_csv": part.runtime_csv,
    }))
