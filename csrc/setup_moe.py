#!/usr/bin/env python3
"""Per-Translation-Unit Multi-ISA Build Script for Skylet (`skylet_moe_ext`).

Compiles 6 strictly ISA-isolated translation units into a single `.so` binary:
  - `moe_dispatch.cpp`:           `-msse4.2` (0 AVX/AVX512/AMX instructions -> 0 SIGILL on import/probe!)
  - `moe_kernels_avx2.cpp`:       `-mavx2 -mfma -mf16c -mbmi2` (AMD Ryzen 5000 Zen 3, Intel 10th Gen Comet Lake)
  - `moe_kernels_avx_vnni.cpp`:   `+ -mavxvnni` (Intel 12th-15th Gen Alder/Raptor/Arrow Lake Hybrid P+E)
  - `moe_kernels_avx512_vnni.cpp`:`-mavx512f -mavx512bw -mavx512vl -mavx512vnni -mf16c -mbmi2` (Intel 10th/11th Gen Ice/Rocket/Tiger Lake)
  - `moe_kernels_avx512_bf16.cpp`:`+ -mavx512bf16` (AMD Ryzen 7000/8000/9000 Zen 4 & Zen 5)
  - `moe_kernels_amx.cpp`:        `+ -mamx-tile -mamx-int8 -mamx-bf16` (Intel Xeon 4th-6th Gen)
"""
from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup

# Auto-detect modern RHEL / Rocky / AlmaLinux GCC Toolset (>= 12, binutils >= 2.38 for AVX-VNNI & AMX)
for _ts in ("15", "14", "13", "12"):
    _ts_bin = Path(f"/opt/rh/gcc-toolset-{_ts}/root/usr/bin")
    if (_ts_bin / "g++").is_file() and (_ts_bin / "as").is_file():
        os.environ["PATH"] = f"{_ts_bin}:{os.environ.get('PATH', '')}"
        os.environ.setdefault("CC", str(_ts_bin / "gcc"))
        os.environ.setdefault("CXX", str(_ts_bin / "g++"))
        break

import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension

TORCH_LIB_DIR = str(Path(torch.__file__).resolve().parent / "lib")

HERE = Path(__file__).resolve().parent

COMMON_BASE_FLAGS = [
    "-O3",
    "-std=c++20",
    "-fno-math-errno",
    "-fno-trapping-math",
]

PER_FILE_ISA_FLAGS: dict[str, list[str]] = {
    "moe_dispatch.cpp": [
        "-msse4.2",
        "-fopenmp",
    ],
    "moe_kernels_avx2.cpp": [
        "-mavx2",
        "-mfma",
        "-mf16c",
        "-mbmi2",
    ],
    "moe_kernels_avx_vnni.cpp": [
        "-mavx2",
        "-mfma",
        "-mf16c",
        "-mbmi2",
        "-mavxvnni",
    ],
    "moe_kernels_avx512_vnni.cpp": [
        "-mavx512f",
        "-mavx512bw",
        "-mavx512vl",
        "-mavx512vnni",
        "-mfma",
        "-mf16c",
        "-mbmi2",
    ],
    "moe_kernels_avx512_bf16.cpp": [
        "-mavx512f",
        "-mavx512bw",
        "-mavx512vl",
        "-mavx512vnni",
        "-mavx512bf16",
        "-mfma",
        "-mf16c",
        "-mbmi2",
    ],
    "moe_kernels_amx.cpp": [
        "-mavx512f",
        "-mavx512bw",
        "-mavx512vl",
        "-mavx512vnni",
        "-mavx512bf16",
        "-mamx-tile",
        "-mamx-int8",
        "-mamx-bf16",
        "-mfma",
        "-mf16c",
        "-mbmi2",
    ],
}

ISA_STRIP_PREFIXES = ("-march=", "-mtune=", "-mavx", "-mamx", "-msse")


class PerFileISABuildExtension(BuildExtension):
    """Enforces exact per-translation-unit ISA flags without global `-march=native` leakage."""

    def initialize_options(self) -> None:
        super().initialize_options()
        # Disable Ninja so distutils calls `self.compiler._compile` per source file!
        self.no_python_abi_suffix = False

    def build_extensions(self) -> None:
        self.parallel = min(6, os.cpu_count() or 1)
        orig_compile = self.compiler._compile

        def custom_compile(obj, src, ext, cc_args, extra_postargs, pp_opts):
            basename = os.path.basename(src)
            isa_flags = PER_FILE_ISA_FLAGS.get(basename)
            if isa_flags is None:
                raise RuntimeError(f"Missing explicit ISA flag rule for source file: {basename}")
            cleaned_post = [
                arg for arg in (extra_postargs or [])
                if not any(arg.startswith(pref) for pref in ISA_STRIP_PREFIXES)
            ]
            final_post = cleaned_post + COMMON_BASE_FLAGS + isa_flags
            return orig_compile(obj, src, ext, cc_args, final_post, pp_opts)

        self.compiler._compile = custom_compile
        try:
            super().build_extensions()
        finally:
            self.compiler._compile = orig_compile


SOURCES = [
    str(HERE / "moe_dispatch.cpp"),
    str(HERE / "moe_kernels_avx2.cpp"),
    str(HERE / "moe_kernels_avx_vnni.cpp"),
    str(HERE / "moe_kernels_avx512_vnni.cpp"),
    str(HERE / "moe_kernels_avx512_bf16.cpp"),
    str(HERE / "moe_kernels_amx.cpp"),
]

ext_modules = [
    CppExtension(
        name="skylet_moe_ext",
        sources=SOURCES,
        include_dirs=[str(HERE)],
        extra_compile_args=[],
        extra_link_args=["-fopenmp", "-lpthread", f"-Wl,-rpath,{TORCH_LIB_DIR}"],
    )
]

setup(
    name="skylet_moe_ext",
    version="0.2.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": PerFileISABuildExtension.with_options(use_ninja=False)},
)
