#!/usr/bin/env bash
# ==============================================================================
# Skylet — One-Click Linux / WSL2 Environment & Native 5-ISA Kernel Installer
#
# Automatically performs:
#   1. System package check (`g++ >= 11`, `cmake`, `xvfb`, `xauth`, `ffmpeg`).
#   2. Conda (`conda env: skylet`) or standalone `uv venv` (`Skylet/.venv`) setup.
#   3. Python 3.12 dependencies + pinned `vLLM` installation from `requirements.txt`.
#   4. Low-latency `skylet/protocol/vllm.patch` overlay onto `site-packages/vllm/`.
#   5. Rust `liblivenet.so` QUIC transport build (`skylet/protocol/net/Cargo.toml`).
#   6. C++20 Single-Binary 5-ISA CPU MoE kernel build (`csrc/setup_moe.py` ->
#      `AVX2` / `AVX-VNNI` / `AVX-512 VNNI` / `AVX-512 BF16` / `AMX`, `0 SIGILL`).
#   7. Editable `skylet` CLI installation + `skylet doctor` hardware diagnostic!
#
# Usage:
#   bash scripts/install.sh [options]
#
# Options:
#   --env-name <name>   Conda environment name (default: skylet)
#   --use-venv          Force standalone uv virtualenv at ./.venv
#   --locked            Install exact frozen versions from requirements.lock.txt
#   --skip-apt          Skip sudo apt-get system package check
#   --skip-playwright   Skip Playwright Chromium browser download
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKYLET_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_MODEL_ROOT="${SKYLET_MODEL_ROOT:-$(cd "${SKYLET_ROOT}/.." && pwd)/models}"
SKYLET_MODEL_ROOT="${DEFAULT_MODEL_ROOT}"
SKYLET_CACHE_DIR="${SKYLET_CACHE_DIR:-${SKYLET_MODEL_ROOT}/.cache}"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

ENV_NAME="${ENV_NAME:-skylet}"
USE_VENV=0
USE_LOCKED=0
SKIP_APT=0
SKIP_PLAYWRIGHT=0

while [ $# -gt 0 ]; do
  case "$1" in
    --env-name) ENV_NAME="$2"; shift 2 ;;
    --use-venv) USE_VENV=1; shift ;;
    --locked) USE_LOCKED=1; shift ;;
    --skip-apt) SKIP_APT=1; shift ;;
    --skip-playwright) SKIP_PLAYWRIGHT=1; shift ;;
    -h|--help)
      sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      exit 1
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1

# Self-heal CRLF line endings if the repository was cloned on Windows (`/mnt/*` in WSL2)
# with `git config core.autocrlf=true` prior to `.gitattributes` enforcement.
for _lf_target in \
  "${SKYLET_ROOT}/skylet/protocol/net/build.sh" \
  "${SKYLET_ROOT}/skylet/protocol/vllm.patch" \
  "${SKYLET_ROOT}/skylet/protocol/VLLM_BASE" \
  "${SKYLET_ROOT}/skylet/protocol/overlays.json"; do
  if [ -f "${_lf_target}" ] && LC_ALL=C grep -q $'\r' "${_lf_target}" 2>/dev/null; then
    sed -i 's/\r$//' "${_lf_target}" 2>/dev/null || true
  fi
done

mkdir -p "${SKYLET_CACHE_DIR}/uv" "${SKYLET_CACHE_DIR}/pip" "${SKYLET_CACHE_DIR}/huggingface/hub" \
         "${SKYLET_CACHE_DIR}/livenet_target/release"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${SKYLET_CACHE_DIR}/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SKYLET_CACHE_DIR}/pip}"
export HF_HOME="${HF_HOME:-${SKYLET_CACHE_DIR}/huggingface}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${SKYLET_ROOT}/.target}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-${SKYLET_CACHE_DIR}/ms-playwright}"

echo "======================================================================"
echo " [Skylet Installer]"
echo "   SKYLET_ROOT       : ${SKYLET_ROOT}"
echo "   SKYLET_MODEL_ROOT : ${SKYLET_MODEL_ROOT}"
echo "======================================================================"

# 1. System Packages
if [ "${SKIP_APT}" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
  APT_PKGS=(
    build-essential g++ gcc cmake ninja-build pkg-config
    xvfb xauth x11-xkb-utils xkb-data xfonts-base
    ffmpeg libgl1 libglib2.0-0 libsndfile1
    curl ca-certificates git unzip tar
  )
  MISSING_APT=()
  for pkg in "${APT_PKGS[@]}"; do
    if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
      MISSING_APT+=("${pkg}")
    fi
  done
  if [ "${#MISSING_APT[@]}" -gt 0 ]; then
    echo ">>> [1/7] Installing missing Ubuntu/Debian system packages: ${MISSING_APT[*]} ..."
    ${SUDO} apt-get update
    ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y "${MISSING_APT[@]}"
  else
    echo ">>> [1/7] Required system packages are already installed."
  fi
else
  echo ">>> [1/7] Skipping apt-get check."
fi

# Auto-enable RHEL / Rocky / AlmaLinux GCC Toolset (12..15) if present for AVX-VNNI & AMX binutils
for ts_ver in 15 14 13 12; do
  if [ -x "/opt/rh/gcc-toolset-${ts_ver}/root/usr/bin/g++" ]; then
    export PATH="/opt/rh/gcc-toolset-${ts_ver}/root/usr/bin:${PATH}"
    export CC="/opt/rh/gcc-toolset-${ts_ver}/root/usr/bin/gcc"
    export CXX="/opt/rh/gcc-toolset-${ts_ver}/root/usr/bin/g++"
    break
  fi
done

if ! command -v g++ >/dev/null 2>&1; then
  echo "[ERROR] g++ (>= 11) is required to compile Skylet's C++20 5-ISA kernels."
  exit 1
fi
GPP_MAJOR="$(g++ -dumpfullversion -dumpversion | cut -d. -f1)"
if [ "${GPP_MAJOR:-0}" -lt 11 ]; then
  echo "[ERROR] g++ >= 11 is required (found g++ ${GPP_MAJOR})."
  exit 1
fi

# 2. Python 3.12 Virtual Environment (Conda or uv venv)
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  echo ">>> Installing fast Python package manager 'uv' ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
UV_BIN="$(command -v uv)"

find_conda_bin() {
  if command -v conda >/dev/null 2>&1; then command -v conda; return 0; fi
  for cand in "${HOME}/miniconda3/bin/conda" "${HOME}/miniforge3/bin/conda" \
              "${HOME}/anaconda3/bin/conda" "/opt/conda/bin/conda"; do
    if [ -x "${cand}" ]; then echo "${cand}"; return 0; fi
  done
  return 1
}

CONDA_BIN=""
if [ "${USE_VENV}" -eq 0 ]; then
  CONDA_BIN="$(find_conda_bin || true)"
fi

if [ -n "${CONDA_BIN}" ]; then
  CONDA_BASE="$("${CONDA_BIN}" info --base)"
  ENV_DIR="${CONDA_BASE}/envs/${ENV_NAME}"
  echo ">>> [2/7] Using Conda environment '${ENV_NAME}' (${ENV_DIR}) ..."
  if [ ! -x "${ENV_DIR}/bin/python" ]; then
    "${CONDA_BIN}" env create -y -n "${ENV_NAME}" -f "${SKYLET_ROOT}/environment.yml"
  fi
  ACTIVATE_SNIPPET="source \"${CONDA_BASE}/etc/profile.d/conda.sh\" && conda activate \"${ENV_NAME}\""
else
  ENV_DIR="${SKYLET_ROOT}/.venv"
  echo ">>> [2/7] Creating Python 3.12 virtual environment via uv -> ${ENV_DIR} ..."
  if [ ! -x "${ENV_DIR}/bin/python" ]; then
    "${UV_BIN}" venv --python 3.12 "${ENV_DIR}"
  fi
  ACTIVATE_SNIPPET="source \"${ENV_DIR}/bin/activate\""
fi

SKYLET_PY="${ENV_DIR}/bin/python"

# 3. Install Python dependencies + editable skylet CLI
REQ_FILE="${SKYLET_ROOT}/requirements.txt"
if [ "${USE_LOCKED}" -eq 1 ] && [ -f "${SKYLET_ROOT}/requirements.lock.txt" ]; then
  REQ_FILE="${SKYLET_ROOT}/requirements.lock.txt"
fi
echo ">>> [3/7] Installing Python dependencies from $(basename "${REQ_FILE}") ..."
UV_HTTP_TIMEOUT=900 "${UV_BIN}" pip install --python "${SKYLET_PY}" \
  --index-strategy unsafe-best-match \
  -r "${REQ_FILE}"

SITE_PKG="$("${SKYLET_PY}" -c 'import site; print(site.getsitepackages()[0])')"
if [ -d "${SITE_PKG}/nvidia/cu13/lib" ] && [ -f "${SITE_PKG}/nvidia/cu13/lib/libcudart.so.13" ]; then
  ln -sfn libcudart.so.13 "${SITE_PKG}/nvidia/cu13/lib/libcudart.so" 2>/dev/null \
    || cp -f "${SITE_PKG}/nvidia/cu13/lib/libcudart.so.13" "${SITE_PKG}/nvidia/cu13/lib/libcudart.so"
fi

# 4. Apply low-latency vLLM runtime patch
echo ">>> [4/7] Applying Skylet vLLM runtime overlay onto site-packages/vllm ..."
"${SKYLET_PY}" -B "${SKYLET_ROOT}/skylet/protocol/prepare_vllm.py" --apply-to "${SITE_PKG}" >/dev/null

# 5. Compile Rust QUIC transport (`liblivenet.so`)
echo ">>> [5/7] Building Rust QUIC transport (liblivenet.so) ..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "    Installing Rust toolchain via rustup ..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi
CARGO_TARGET_DIR="${CARGO_TARGET_DIR}" bash "${SKYLET_ROOT}/skylet/protocol/net/build.sh"

# 6. Compile C++20 Single-Binary 5-ISA CPU Extensions (`skylet_moe_ext` & `skylet_dense_ext`)
echo ">>> [6/7] Compiling C++20 5-ISA CPU MoE & Dense extensions (AVX2 / AVX-VNNI / AVX-512 VNNI / AVX-512 BF16 / AMX) ..."
export CUDA_HOME="${SITE_PKG}/nvidia/cu13"
WSL_LIB_PREFIX=""
if [ -d "/usr/lib/wsl/lib" ]; then WSL_LIB_PREFIX="/usr/lib/wsl/lib:"; fi
export LD_LIBRARY_PATH="${WSL_LIB_PREFIX}${ENV_DIR}/lib:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"

(
  cd "${SKYLET_ROOT}/csrc"
  rm -rf build skylet_moe_ext*.so skylet_dense_ext*.so
  MAX_JOBS=6 "${SKYLET_PY}" -B setup_moe.py build_ext --inplace
  cp -f skylet_moe_ext*.so "${SKYLET_ROOT}/skylet/"
  rm -rf build skylet_moe_ext*.so
  if [ -f setup_dense.py ]; then
    MAX_JOBS=6 "${SKYLET_PY}" -B setup_dense.py build_ext --inplace
    cp -f skylet_dense_ext*.so "${SKYLET_ROOT}/skylet/"
    rm -rf build skylet_dense_ext*.so
  fi
)

"${UV_BIN}" pip install --python "${SKYLET_PY}" --no-build-isolation --no-deps -e "${SKYLET_ROOT}"

if [ "${SKIP_PLAYWRIGHT}" -eq 0 ]; then
  PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH}" "${SKYLET_PY}" -m playwright install chromium
fi

# Write local convenience activation helper (gitignored)
cat > "${SKYLET_ROOT}/activate_skylet.sh" <<EOF
#!/usr/bin/env bash
${ACTIVATE_SNIPPET}
export PYTHONDONTWRITEBYTECODE=1
export SKYLET_MODEL_ROOT="${SKYLET_MODEL_ROOT}"
export SKYLET_CACHE_DIR="${SKYLET_CACHE_DIR}"
export SKYLET_LIVENET_LIB="${CARGO_TARGET_DIR}/release/liblivenet.so"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH}"
export CUDA_HOME="${SITE_PKG}/nvidia/cu13"
export PATH="${ENV_DIR}/bin:\${CUDA_HOME}/bin:\${PATH}"
if [ -d "/usr/lib/wsl/lib" ]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${ENV_DIR}/lib:\${CUDA_HOME}/lib:\${LD_LIBRARY_PATH:-}"
else
  export LD_LIBRARY_PATH="${ENV_DIR}/lib:\${CUDA_HOME}/lib:\${LD_LIBRARY_PATH:-}"
fi
EOF
chmod +x "${SKYLET_ROOT}/activate_skylet.sh"

# 7. Run `skylet doctor`
echo ">>> [7/7] Running Skylet hardware diagnostic (skylet doctor) ..."
SKYLET_MODEL_ROOT="${SKYLET_MODEL_ROOT}" \
SKYLET_LIVENET_LIB="${CARGO_TARGET_DIR}/release/liblivenet.so" \
"${ENV_DIR}/bin/skylet" doctor

echo ""
echo "======================================================================"
echo " [SUCCESS] Skylet is installed! Activate anytime with:"
echo "   source ${SKYLET_ROOT}/activate_skylet.sh"
echo "======================================================================"
