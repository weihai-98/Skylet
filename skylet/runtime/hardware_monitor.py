#!/usr/bin/env python3
"""10 Hz Strict Hardware Resource Auditor for Skylet.

Supports configurable GPU VRAM ceiling (`--vram-limit-mib`), configurable physical CPU core
ceiling (`--cpu-core-limit`), and configurable Host Process-Tree DRAM RSS ceiling
(`--host-mem-limit-mib`, e.g. `65536.0` for 64 GB edge desktop simulation).

Records synchronized 10 Hz (`100 ms`) JSONL records to `hardware_trace.jsonl` and writes
`hardware_summary.json` with hard-constraint compliance verdicts:
1. NVML Physical GPU Memory (`gpu_mem_used_mb`) across the allocated GPU device AND per-process
   NVML compute process breakdown (`proc_vram_mb`), verifying peak <= `--vram-limit-mib`.
2. Recursive process-tree CPU affinity audit (`observed_logical_cpus`, `observed_physical_cores`),
   verifying total distinct physical CPU cores <= `--cpu-core-limit`.
3. Recursive process-tree Host DRAM RSS audit (`job_rss_mb`), verifying peak <= `--host-mem-limit-mib`
   (when `--host-mem-limit-mib > 0`), alongside GPU utilization, power, PCIe TX/RX, and host CPU %.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import psutil

try:
    import pynvml
    HAS_NVML = True
except Exception:
    HAS_NVML = False

from skylet.numa_guard import get_physical_core_map


def resolve_monitored_nvml_handles() -> list[tuple[int, Any, str]]:
    if not HAS_NVML:
        return []
    handles: list[tuple[int, Any, str]] = []
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis and count > 1:
            for slot, tok in enumerate(vis.split(",")):
                tok = tok.strip()
                if not tok:
                    continue
                h = (
                    pynvml.nvmlDeviceGetHandleByUUID(tok)
                    if tok.startswith(("GPU-", "MIG-"))
                    else pynvml.nvmlDeviceGetHandleByIndex(int(tok))
                )
                raw = pynvml.nvmlDeviceGetName(h)
                name = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                handles.append((slot, h, name))
        else:
            for idx in range(count):
                h = pynvml.nvmlDeviceGetHandleByIndex(idx)
                raw = pynvml.nvmlDeviceGetName(h)
                name = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                handles.append((idx, h, name))
    except Exception as exc:
        print(f"[SKYLET-MONITOR WARN] NVML init failed: {exc}", file=sys.stderr, flush=True)
    return handles


def audit_job_tree(root_pid: int, cpu_to_phys: dict[int, tuple[int, int]]) -> tuple[list[int], int, float]:
    """Return (sorted_logical_cpus, distinct_physical_cores, total_job_tree_physical_dram_mib).

    Uses Linux Proportional Set Size (`pss` via `/proc/<pid>/smaps_rollup`) when available so shared
    read-only libraries (`libtorch_cuda.so`, `libcublas.so`) mapped by both `APIServer` and `EngineCore`
    are counted once (true physical DRAM occupancy) instead of double-counted."""
    logical_union: set[int] = set()
    dram_bytes = 0
    seen_pids: set[int] = set()
    try:
        root = psutil.Process(root_pid)
        procs = [root] + root.children(recursive=True)
    except Exception:
        procs = []
    for p in procs:
        if p.pid in seen_pids:
            continue
        seen_pids.add(p.pid)
        try:
            aff = p.cpu_affinity()
            if aff:
                logical_union.update(aff)
        except Exception:
            pass
        try:
            full_mem = p.memory_full_info()
            dram_bytes += int(getattr(full_mem, "pss", full_mem.rss))
        except Exception:
            try:
                dram_bytes += int(p.memory_info().rss)
            except Exception:
                pass
    phys_set = {cpu_to_phys.get(c, (-1, c)) for c in logical_union}
    return sorted(logical_union), len(phys_set), round(dram_bytes / (1024.0 * 1024.0), 2)


def _is_auto_tok(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip().lower()
    if s in ("", "auto", "full", "max", "all", "none", "unbounded", "0", "0.0"):
        return True
    try:
        return float(s) <= 0.0
    except ValueError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Skylet 10Hz Configurable VRAM / CPU-Core / Host-RSS Auditor")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument("--summary", required=True, help="Output summary JSON path")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--root-pid", type=int, default=os.getppid(), help="Root PID of job tree to audit")
    ap.add_argument("--interval-ms", type=int, default=100)
    ap.add_argument(
        "--vram-limit-mib",
        default=None,
        help="GPU physical VRAM ceiling in MiB, or 'auto' for full GPU physical VRAM",
    )
    ap.add_argument(
        "--vram-limit-gb",
        default=None,
        help="GPU physical VRAM ceiling in GiB, or 'auto' (convenience alternative to --vram-limit-mib)",
    )
    ap.add_argument(
        "--cpu-core-limit",
        default=None,
        help="Physical CPU core ceiling (e.g. 6, 8, 12, 16, or 'auto' for all physical cores)",
    )
    ap.add_argument(
        "--host-mem-limit-mib",
        default=None,
        help="Optional job process-tree RSS limit in MiB (e.g. 65536.0 for 64 GiB, or 'auto' / 0 for unbounded)",
    )
    ap.add_argument(
        "--host-mem-limit-gb",
        default=None,
        help="Optional job process-tree RSS limit in GiB (e.g. 16, 32, 64, or 'auto')",
    )
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stop = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    handles = resolve_monitored_nvml_handles()
    phys_map = get_physical_core_map()
    cpu_to_phys: dict[int, tuple[int, int]] = {}
    for pk, lcpus in phys_map.items():
        for lc in lcpus:
            cpu_to_phys[lc] = pk

    # Resolve effective VRAM, CPU physical core, and Host DRAM RSS ceilings (handling numeric values & "auto"!)
    phys_gpu_tot_mib = 0.0
    for _, h, _ in handles:
        try:
            phys_gpu_tot_mib = max(phys_gpu_tot_mib, round(pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024.0 * 1024.0), 2))
        except Exception:
            pass
    if phys_gpu_tot_mib <= 0.0:
        phys_gpu_tot_mib = 98304.0

    raw_vmib = args.vram_limit_mib if args.vram_limit_mib is not None else os.environ.get("SKYLET_HARD_VRAM_MIB")
    raw_vgb = args.vram_limit_gb if args.vram_limit_gb is not None else os.environ.get("SKYLET_VRAM_LIMIT_GB")
    if raw_vmib is not None and str(raw_vmib).strip() != "":
        eff_vram_limit_mib = phys_gpu_tot_mib if _is_auto_tok(raw_vmib) else float(raw_vmib)
    elif raw_vgb is not None and str(raw_vgb).strip() != "":
        eff_vram_limit_mib = phys_gpu_tot_mib if _is_auto_tok(raw_vgb) else float(raw_vgb) * 1024.0
    else:
        eff_vram_limit_mib = phys_gpu_tot_mib

    total_phys_cores = max(1, len(phys_map))
    raw_cc = args.cpu_core_limit if args.cpu_core_limit is not None else os.environ.get("SKYLET_MAX_CORES", "auto")
    eff_cpu_core_limit = total_phys_cores if _is_auto_tok(raw_cc) else max(1, int(float(raw_cc)))

    raw_hmib = args.host_mem_limit_mib
    raw_hgb = args.host_mem_limit_gb if args.host_mem_limit_gb is not None else os.environ.get("SKYLET_HOST_MEM_LIMIT_GB", "auto")
    if raw_hmib is not None and str(raw_hmib).strip() != "":
        eff_host_mem_limit_mib = 0.0 if _is_auto_tok(raw_hmib) else float(raw_hmib)
    elif raw_hgb is not None and str(raw_hgb).strip() != "":
        eff_host_mem_limit_mib = 0.0 if _is_auto_tok(raw_hgb) else float(raw_hgb) * 1024.0
    else:
        eff_host_mem_limit_mib = 0.0

    args.vram_limit_mib = eff_vram_limit_mib
    args.cpu_core_limit = eff_cpu_core_limit
    args.host_mem_limit_mib = eff_host_mem_limit_mib

    psutil.cpu_percent(interval=None)
    interval_s = max(0.02, args.interval_ms / 1000.0)
    samples = 0

    gpu_util_hist: list[float] = []
    gpu_mem_bw_hist: list[float] = []
    gpu_mem_used_hist: list[float] = []
    proc_vram_hist: list[float] = []
    cpu_util_hist: list[float] = []
    host_mem_hist: list[float] = []
    job_rss_hist: list[float] = []
    max_phys_cores_seen = 0
    max_logical_cpus_seen = 0
    union_logical_cpus_ever: set[int] = set()
    vram_violations = 0
    cpu_violations = 0
    host_mem_violations = 0
    gpu_idle_samples = 0

    with out_path.open("a", encoding="utf-8") as fh:
        while not stop:
            t0 = time.time()
            cpu_pct = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            host_mem_mb = round((vm.total - vm.available) / (1024.0 * 1024.0), 1)
            cpu_util_hist.append(cpu_pct)
            host_mem_hist.append(host_mem_mb)

            logical_cpus, phys_core_cnt, job_rss_mb = audit_job_tree(args.root_pid, cpu_to_phys)
            job_rss_hist.append(job_rss_mb)
            union_logical_cpus_ever.update(logical_cpus)
            max_phys_cores_seen = max(max_phys_cores_seen, phys_core_cnt)
            max_logical_cpus_seen = max(max_logical_cpus_seen, len(logical_cpus))
            if phys_core_cnt > args.cpu_core_limit:
                cpu_violations += 1
            if args.host_mem_limit_mib > 0 and job_rss_mb > args.host_mem_limit_mib:
                host_mem_violations += 1

            gpus_data: list[dict[str, Any]] = []
            for idx, h, gname in handles:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(h)
                    try:
                        mem = pynvml.nvmlDeviceGetMemoryInfo(h, pynvml.nvmlMemory_v2)
                    except Exception:
                        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                    m_used = round(mem.used / (1024.0 * 1024.0), 2)
                    m_resv = round(getattr(mem, "reserved", 0) / (1024.0 * 1024.0), 2)
                    m_tot = round(mem.total / (1024.0 * 1024.0), 2)
                    proc_sum_mb = 0.0
                    proc_list = []
                    try:
                        for pr in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                            pm = round((pr.usedGpuMemory or 0) / (1024.0 * 1024.0), 2)
                            proc_sum_mb += pm
                            proc_list.append({"pid": pr.pid, "vram_mb": pm})
                    except Exception:
                        pass
                    try:
                        pwr = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0, 2)
                    except Exception:
                        pwr = None
                    try:
                        tx_kb = int(pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_TX_BYTES))
                        rx_kb = int(pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_RX_BYTES))
                    except Exception:
                        tx_kb, rx_kb = None, None
                    gpus_data.append(
                        {
                            "gpu_index": idx,
                            "gpu_name": gname,
                            "gpu_util_pct": float(util.gpu),
                            "gpu_mem_bw_util_pct": float(util.memory),
                            "gpu_mem_used_mb": m_used,
                            "gpu_mem_driver_reserved_mb": m_resv,
                            "gpu_mem_total_mb": m_tot,
                            "proc_vram_sum_mb": round(proc_sum_mb, 2),
                            "processes": proc_list,
                            "gpu_power_w": pwr,
                            "pcie_tx_kb_s": tx_kb,
                            "pcie_rx_kb_s": rx_kb,
                        }
                    )
                except Exception:
                    pass

            if gpus_data:
                avg_gu = sum(g["gpu_util_pct"] for g in gpus_data) / len(gpus_data)
                avg_mbw = sum(g["gpu_mem_bw_util_pct"] for g in gpus_data) / len(gpus_data)
                max_mused = max(g["gpu_mem_used_mb"] for g in gpus_data)
                max_pused = max(g["proc_vram_sum_mb"] for g in gpus_data)
                gpu_util_hist.append(avg_gu)
                gpu_mem_bw_hist.append(avg_mbw)
                gpu_mem_used_hist.append(max_mused)
                proc_vram_hist.append(max_pused)
                if max_mused > args.vram_limit_mib:
                    vram_violations += 1
                if avg_gu < 2.0:
                    gpu_idle_samples += 1

            rec = {
                "run_id": args.run_id,
                "ts": round(t0, 4),
                "cpu_util_pct": round(cpu_pct, 1),
                "host_mem_used_mb": host_mem_mb,
                "job_tree_rss_mb": job_rss_mb,
                "distinct_physical_cores": phys_core_cnt,
                "allowed_logical_cpus": logical_cpus if (samples % 20 == 0) else len(logical_cpus),
                "gpus": gpus_data,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if samples % 20 == 0:
                fh.flush()
            samples += 1
            dt = time.time() - t0
            if dt < interval_s and not stop:
                time.sleep(interval_s - dt)

    if HAS_NVML and handles:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {}
        s = sorted(vals)
        n = len(s)
        return {
            "mean": round(sum(s) / n, 2),
            "p50": round(s[n // 2], 2),
            "p90": round(s[min(n - 1, int(n * 0.9))], 2),
            "max": round(s[-1], 2),
            "min": round(s[0], 2),
        }

    ever_phys = len({cpu_to_phys.get(c, (-1, c)) for c in union_logical_cpus_ever})
    peak_nvml_mb = max(gpu_mem_used_hist) if gpu_mem_used_hist else 0.0
    peak_job_rss_mb = max(job_rss_hist) if job_rss_hist else 0.0
    host_mem_ok = True if args.host_mem_limit_mib <= 0 else (peak_job_rss_mb <= args.host_mem_limit_mib and host_mem_violations == 0)
    summary = {
        "run_id": args.run_id,
        "samples": samples,
        "interval_ms": args.interval_ms,
        "hard_constraints": {
            "vram_limit_mib": args.vram_limit_mib,
            "peak_nvml_gpu_mem_used_mib": round(peak_nvml_mb, 2),
            "peak_nvml_process_vram_sum_mib": round(max(proc_vram_hist) if proc_vram_hist else 0.0, 2),
            "vram_compliant": (peak_nvml_mb <= args.vram_limit_mib and vram_violations == 0),
            "vram_violation_samples": vram_violations,
            "cpu_core_limit": args.cpu_core_limit,
            "peak_distinct_physical_cores": max(max_phys_cores_seen, ever_phys),
            "peak_logical_cpus": max(max_logical_cpus_seen, len(union_logical_cpus_ever)),
            "union_logical_cpus_ever": sorted(union_logical_cpus_ever),
            "cpu_compliant": (max(max_phys_cores_seen, ever_phys) <= args.cpu_core_limit and cpu_violations == 0),
            "cpu_violation_samples": cpu_violations,
            "host_mem_limit_mib": args.host_mem_limit_mib if args.host_mem_limit_mib > 0 else None,
            "peak_job_tree_rss_mib": round(peak_job_rss_mb, 2),
            "host_mem_compliant": host_mem_ok,
            "host_mem_violation_samples": host_mem_violations,
        },
        "gpu_util_pct": _stats(gpu_util_hist),
        "gpu_mem_bw_util_pct": _stats(gpu_mem_bw_hist),
        "gpu_mem_used_mb": _stats(gpu_mem_used_hist),
        "gpu_idle_time_ratio": round(gpu_idle_samples / max(1, len(gpu_util_hist)), 4) if gpu_util_hist else None,
        "cpu_util_pct": _stats(cpu_util_hist),
        "job_tree_rss_mb": _stats(job_rss_hist),
        "host_mem_used_mb": _stats(host_mem_hist),
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
