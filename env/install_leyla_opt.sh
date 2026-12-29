#!/usr/bin/env bash
# ==============================================================================
# LEYLA_OPT: Reproducible Optimized Environment Installer (float64 + cuEq Fused)
# Compatible with CINECA Leonardo (A100, CUDA 12.6) and Generic HPC Lmod Clusters
#
# Usage:
#   ./install_leyla_opt.sh [ENV_NAME] [PATCH_FILE]
#
# Defaults:
#   ENV_NAME   = LEYLA_OPT
#   PATCH_FILE = <script_dir>/mace_float64_opt.patch
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${1:-LEYLA_OPT}"
PATCH_INPUT="${2:-${SCRIPT_DIR}/mace_float64_opt.patch}"

if [ ! -f "$PATCH_INPUT" ]; then
    echo "[ERROR] Patch file not found: $PATCH_INPUT" >&2
    exit 1
fi
PATCH_FILE="$(cd "$(dirname "$PATCH_INPUT")" && pwd)/$(basename "$PATCH_INPUT")"

MACE_BASE_COMMIT="4fdfccd1"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"

echo "=================================================================="
echo "     LEYLA_OPT: REPRODUCIBLE OPTIMIZED ENVIRONMENT SETUP          "
echo "=================================================================="
echo "[INFO] Target venv : ${ENV_NAME}"
echo "[INFO] MACE patch  : ${PATCH_FILE}"
echo "[INFO] MACE base   : ${MACE_BASE_COMMIT}"
echo "------------------------------------------------------------------"

# ------------------------------------------------------------------------------
# 1. DYNAMIC MODULE LOADER (CINECA Leonardo priority + generic HPC fallbacks)
# ------------------------------------------------------------------------------
load_module_pattern() {
    local category_name="$1"
    shift
    local patterns=("$@")

    if command -v module >/dev/null 2>&1 || [ -n "${MODULESHOME:-}" ]; then
        echo "[INFO] Searching HPC module for ${category_name}..."
        for pat in "${patterns[@]}"; do
            if module load "$pat" 2>/dev/null; then
                echo "[SUCCESS] ${category_name}: loaded $pat"
                return 0
            fi
        done
        echo "[WARNING] No module matched for ${category_name}. Using system default binaries."
    else
        echo "[INFO] 'module' command not available. Relying on system PATH for ${category_name}."
    fi
    return 0
}

load_module_pattern "Profile" "profile/base"
load_module_pattern "Python"  "python/3.11" "python/3" "Python/3.11" "python"
load_module_pattern "GCC"     "gcc/12.2.0" "gcc/12" "gcc/13" "gcc" "GCC"
load_module_pattern "CUDA"    "cuda/12.6" "cuda/12" "cuda" "CUDA"
load_module_pattern "CMake"   "cmake/3.27" "cmake" "CMake"
load_module_pattern "MPI"     "openmpi/4.1.6--gcc--12.2.0-cuda-12.2" "openmpi" "mpich" "intel-oneapi-mpi"
load_module_pattern "MKL"     "intel-oneapi-mkl/2024.0.0" "intel-oneapi-mkl" "mkl"

# Prevent cluster PYTHONPATH from leaking into the isolated virtualenv
unset PYTHONPATH

# ------------------------------------------------------------------------------
# 2. PREREQUISITE VERIFICATION
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
echo "[INFO] Verifying core system binaries..."
for cmd in python3 gcc g++ cmake git; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Missing required binary: $cmd. Load the corresponding module or install it." >&2
        exit 1
    fi
done

PY_MAJOR_MINOR=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "[INFO] Detected Python version: ${PY_MAJOR_MINOR} ($(command -v python3))"

# ------------------------------------------------------------------------------
# 3. VIRTUAL ENVIRONMENT & PYTORCH 2.14.1+cu126 PIN
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
if [ ! -d "$ENV_NAME" ]; then
    echo "[INFO] Creating virtualenv in '${ENV_NAME}'..."
    python3 -m venv --prompt LEYLA_OPT "$ENV_NAME"
else
    echo "[INFO] Re-using existing virtualenv directory '${ENV_NAME}'..."
fi

# Resolve absolute ENV_DIR after creation
ENV_DIR="$(cd "$ENV_NAME" && pwd)"
CONSTRAINTS_FILE="${ENV_DIR}/constraints.txt"
MACE_DIR="${ENV_DIR}/MACE/mace"
SYMMETRIX_REPO="${ENV_DIR}/SYMMETRIX/symmetrix"

# shellcheck disable=SC1091
source "${ENV_DIR}/bin/activate"
unset PYTHONPATH

echo "[INFO] Upgrading pip, setuptools, wheel..."
python -m pip install --upgrade pip setuptools wheel

echo "[INFO] Installing PyTorch 2.14.1 (cu126)..."
python -m pip uninstall -y torch triton >/dev/null 2>&1 || true
python -m pip install torch==2.14.1 --index-url "${TORCH_INDEX_URL}"

TORCH_PIN=$(python -c "import torch; print(torch.__version__)")
echo "torch==${TORCH_PIN}" > "${CONSTRAINTS_FILE}"
echo "[SUCCESS] PyTorch pinned in ${CONSTRAINTS_FILE}: torch==${TORCH_PIN}"

# ------------------------------------------------------------------------------
# 4. INSTALL LEYLA (EDITABLE IF pyproject.toml EXISTS IN CWD)
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
if [ -f "pyproject.toml" ]; then
    echo "[INFO] Found pyproject.toml in $(pwd) — installing LEYLA in editable mode..."
    python -m pip install -e . \
        -c "${CONSTRAINTS_FILE}" \
        --extra-index-url "${TORCH_INDEX_URL}"
else
    echo "[INFO] No pyproject.toml in current directory ($(pwd)) — skipping LEYLA install (standalone mode)."
fi

# ------------------------------------------------------------------------------
# 5. MACE (PINNED TO 4fdfccd1 + IDEMPOTENT FLOAT64 OPT PATCH + EDITABLE)
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
echo "[INFO] Setting up MACE in ${MACE_DIR}..."
mkdir -p "${ENV_DIR}/MACE"

if [ ! -d "${MACE_DIR}/.git" ]; then
    git clone https://github.com/ACEsuit/mace.git "${MACE_DIR}"
fi

git -C "${MACE_DIR}" fetch --all --tags --quiet

if git -C "${MACE_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "[INFO] Patch $(basename "${PATCH_FILE}") is already applied in ${MACE_DIR} (skipping re-apply)."
else
    echo "[INFO] Checking out pinned base commit ${MACE_BASE_COMMIT} (no git pull)..."
    git -C "${MACE_DIR}" checkout "${MACE_BASE_COMMIT}"
    echo "[INFO] Validating patch cleanly with git apply --check..."
    git -C "${MACE_DIR}" apply --check "${PATCH_FILE}"
    echo "[INFO] Applying ${PATCH_FILE}..."
    git -C "${MACE_DIR}" apply "${PATCH_FILE}"
    echo "[SUCCESS] Applied $(basename "${PATCH_FILE}") cleanly on MACE @ ${MACE_BASE_COMMIT}."
fi

echo "[INFO] Installing MACE in editable mode..."
python -m pip install -e "${MACE_DIR}" \
    -c "${CONSTRAINTS_FILE}" \
    --extra-index-url "${TORCH_INDEX_URL}"

# ------------------------------------------------------------------------------
# 6. CUEQUIVARIANCE (CUDA 12 ACCELERATED BACKEND)
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
echo "[INFO] Installing cuequivariance (cu12) with PyTorch constraints..."
python -m pip install \
    cuequivariance \
    cuequivariance-torch \
    cuequivariance-ops-torch-cu12 \
    -c "${CONSTRAINTS_FILE}" \
    --extra-index-url "${TORCH_INDEX_URL}"

# ------------------------------------------------------------------------------
# 7. SYMMETRIX (CLONE RECURSIVE + CMAKE FIX + KOKKOS AMPERE80 + EDITABLE)
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------"
echo "[INFO] Setting up SYMMETRIX in ${SYMMETRIX_REPO}..."
mkdir -p "${ENV_DIR}/SYMMETRIX"

if [ ! -d "${SYMMETRIX_REPO}/.git" ]; then
    git clone --recursive https://github.com/wcwitt/symmetrix "${SYMMETRIX_REPO}"
else
    echo "[INFO] Symmetrix repository already cloned."
fi

PYPROJ="${SYMMETRIX_REPO}/symmetrix/pyproject.toml"
if [ -f "${PYPROJ}" ]; then
    echo "[INFO] Patching ${PYPROJ} for cmake.version compatibility..."
    sed -i 's/cmake.minimum-version = ">=3.27"/cmake.version = ">=3.27"/g' "${PYPROJ}"
fi

if command -v mpicc >/dev/null 2>&1; then
    export CC="$(command -v mpicc)"
    export CXX="$(command -v mpicxx)"
else
    export CC="$(command -v gcc)"
    export CXX="$(command -v g++)"
fi

if command -v nvcc >/dev/null 2>&1; then
    echo "[INFO] nvcc detected ($(command -v nvcc)) — configuring Kokkos CUDA + AMPERE80."
    export CMAKE_ARGS="-DCMAKE_C_COMPILER=gcc \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_CXX_STANDARD=20 \
      -DKokkos_ENABLE_CUDA=ON \
      -DKokkos_ARCH_AMPERE80=ON \
      -DCMAKE_CUDA_ARCHITECTURES=80"
else
    echo "[WARNING] nvcc not detected — configuring Symmetrix Kokkos CPU-only build."
    export CMAKE_ARGS="-DCMAKE_C_COMPILER=gcc \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_CXX_STANDARD=20"
fi

echo "[INFO] Compiling and installing SYMMETRIX in editable mode..."
python -m pip install -v -e "${SYMMETRIX_REPO}/symmetrix" \
    -c "${CONSTRAINTS_FILE}" \
    --extra-index-url "${TORCH_INDEX_URL}"

# Clear residual CMake/Kokkos flags from Symmetrix build before subsequent pip installs
unset CMAKE_ARGS CC CXX

# ------------------------------------------------------------------------------
# 8. TURBOMACE (CUDA 12 EXPORT RUNTIME)
# ------------------------------------------------------------------------------
# On CINECA Leonardo (CUDA 12.6) install with the `cuda12` extra.
# Note: at runtime, SLURM scripts for model_export set LD_PRELOAD to the
# libstdc++.so.6 shipped with gcc/12.2.0 to satisfy GLIBCXX_3.4.29.
echo "------------------------------------------------------------------"
echo "[INFO] Installing TurboMACE [export,cuda12] with PyTorch constraints..."
python -m pip install "turbomace[export,cuda12]" \
    -c "${CONSTRAINTS_FILE}" \
    --extra-index-url "${TORCH_INDEX_URL}"

# ------------------------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------------------------
MACE_COMMIT="$(git -C "${MACE_DIR}" rev-parse --short HEAD)"
SYMM_COMMIT="$(git -C "${SYMMETRIX_REPO}" rev-parse --short HEAD)"
MACE_PY_INFO="$(python -c 'import mace; print(f"{mace.__version__} ({mace.__file__})")' 2>/dev/null || echo 'FAILED')"
CUEQ_INFO="$(python -c '
import cuequivariance
ver = cuequivariance.__version__
try:
    import cuequivariance_ops_torch
    print(f"cuequivariance {ver} | ops CUDA loaded")
except Exception as e:
    print(f"cuequivariance {ver} | ops deferred (login node without libcuda.so.1: {type(e).__name__})")
' 2>/dev/null || echo 'FAILED')"
LEYLA_CMD="$(command -v leyla 2>/dev/null || echo 'NOT INSTALLED (standalone mode)')"
SYMM_EXTRACT_CMD="$(command -v symmetrix_extract_mace 2>/dev/null || echo 'NOT FOUND')"
TURBOMACE_EXPORT_CMD="$(command -v turbomace-export 2>/dev/null || echo 'NOT FOUND')"
TURBOMACE_PY_INFO="$(python -c 'import turbomace; print(getattr(turbomace, "__version__", "installed"))' 2>/dev/null || echo 'FAILED')"

echo ""
echo "=================================================================="
echo "        LEYLA_OPT ENVIRONMENT SETUP COMPLETED SUCCESSFULLY!       "
echo "=================================================================="
echo "Activated Python        : $(command -v python)"
echo "PyTorch Version         : ${TORCH_PIN} (pinned in ${CONSTRAINTS_FILE})"
echo "MACE Git Base + Patch   : ${MACE_COMMIT} + $(basename "${PATCH_FILE}")"
echo "MACE Python Package     : ${MACE_PY_INFO}"
echo "cuEquivariance Status   : ${CUEQ_INFO}"
echo "Symmetrix Git Commit    : ${SYMM_COMMIT} (${SYMMETRIX_REPO})"
echo "TurboMACE Python Pkg    : ${TURBOMACE_PY_INFO}"
echo "LEYLA CLI               : ${LEYLA_CMD}"
echo "symmetrix_extract_mace  : ${SYMM_EXTRACT_CMD}"
echo "turbomace-export        : ${TURBOMACE_EXPORT_CMD}"
echo "------------------------------------------------------------------"
echo "Next step (verify on A100 GPU):"
echo "  ENV_PATH=\"${ENV_DIR}\" sbatch ${SCRIPT_DIR}/verify_leyla_opt_env.slurm"
echo "=================================================================="
