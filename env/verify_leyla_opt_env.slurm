#!/usr/bin/env bash
#SBATCH --job-name=verify_leyla_opt
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --account=IscrB_MET2SAF
#SBATCH --time=00:15:00
#SBATCH --output=slurm-verify-leyla-opt-%j.out
#SBATCH --error=slurm-verify-leyla-opt-%j.err

# ==============================================================================
# Verification job for a freshly installed LEYLA_OPT environment on A100 GPU.
#
# Usage:
#   sbatch verify_leyla_opt_env.slurm [ENV_PATH] [TEST_MODEL]
#   # or via environment variables:
#   ENV_PATH=/path/to/LEYLA_OPT TEST_MODEL=/path/to/model.model sbatch verify_leyla_opt_env.slurm
# ==============================================================================

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

DEFAULT_TEST_MODEL="/leonardo_scratch/large/userexternal/amorittu/SIMULAZIONI_CHE_VANNO_TRASFERITE_SU_ARIES/TEST_MACE/audit_bench/real_ab_test/run_C_opt_cueq_fused/FT_CH3OCH3_LEYLA_AL_0_SEED_4.model"

ENV_PATH="${1:-${ENV_PATH:-./LEYLA_OPT}}"
TEST_MODEL="${2:-${TEST_MODEL:-${DEFAULT_TEST_MODEL}}}"

if [ ! -f "${ENV_PATH}/bin/activate" ]; then
    echo "[ERROR] Virtualenv activate script not found: ${ENV_PATH}/bin/activate" >&2
    exit 1
fi
ENV_ABS="$(cd "${ENV_PATH}" && pwd)"

echo "======================================================================"
echo "[INFO] LEYLA_OPT GPU Verification Job"
echo "[INFO] Job ID     : ${SLURM_JOB_ID:-local} | Node: $(hostname) | Date: $(date)"
echo "[INFO] ENV_PATH   : ${ENV_ABS}"
echo "[INFO] TEST_MODEL : ${TEST_MODEL}"
echo "======================================================================"

# Load Leonardo modules
module load profile/base
module load gcc/12.2.0
module load cuda/12.6
module load openmpi/4.1.6--gcc--12.2.0-cuda-12.2
module load intel-oneapi-mkl/2024.0.0

unset PYTHONPATH
# shellcheck disable=SC1091
source "${ENV_ABS}/bin/activate"
unset PYTHONPATH

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR="${CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR:-${ENV_ABS}/.nvrtc_cache}"
export CUEQUIVARIANCE_OPS_PARALLEL_COMPILE=1
mkdir -p "${CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR}"

echo "[INFO] Python : $(command -v python)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "----------------------------------------------------------------------"

# ----------------------------------------------------------------------
# CHECK 1: Imports, versions, CUDA availability, and patched MACE symbols
# ----------------------------------------------------------------------
echo "[CHECK 1/3] Verifying imports, versions, CUDA, and patched MACE..."
python - "${ENV_ABS}" <<'PY'
import importlib.util
import shutil
import sys
from pathlib import Path

env_abs = Path(sys.argv[1]).resolve()

import torch
assert torch.cuda.is_available(), "CUDA is NOT available in PyTorch!"
gpu_name = torch.cuda.get_device_name(0)
print(f"  [PASS] torch                : {torch.__version__} | CUDA OK ({gpu_name})")

import mace
from mace.modules.wrapper_ops import CueqConvFusionWrapper
mace_path = Path(mace.__file__).resolve()
has_bucket = hasattr(CueqConvFusionWrapper, "_compute_bucket_dims") and hasattr(
    CueqConvFusionWrapper, "pad_for_conv_fusion"
)
assert has_bucket, (
    "CueqConvFusionWrapper._compute_bucket_dims / pad_for_conv_fusion missing — "
    "mace_float64_opt.patch is NOT active!"
)
in_env = str(mace_path).startswith(str(env_abs))
print(f"  [PASS] mace (patched)       : {mace.__version__} | {mace_path} | editable_in_env={in_env}")

import cuequivariance
import cuequivariance_torch
import cuequivariance_ops_torch
print(
    f"  [PASS] cuequivariance       : {cuequivariance.__version__} | "
    f"torch={cuequivariance_torch.__version__} | ops CUDA OK"
)

import symmetrix
symm_path = Path(symmetrix.__file__).resolve()
print(f"  [PASS] symmetrix            : {symm_path}")

leyla_bin = shutil.which("leyla")
leyla_spec = importlib.util.find_spec("leyla")
if leyla_bin or leyla_spec is not None:
    print(f"  [PASS] leyla                : cli={leyla_bin} | spec={leyla_spec.origin if leyla_spec else None}")
else:
    print("  [INFO] leyla                : not installed (standalone ENV without LEYLA pyproject.toml)")
PY

# ----------------------------------------------------------------------
# CHECK 2: End-to-end symmetrix_extract_mace on real trained MPA-0 model
# ----------------------------------------------------------------------
echo "----------------------------------------------------------------------"
echo "[CHECK 2/3] Running symmetrix_extract_mace end-to-end check..."

if [ ! -f "${TEST_MODEL}" ]; then
    echo "[ERROR] TEST_MODEL not found: ${TEST_MODEL}" >&2
    exit 1
fi

if ! command -v symmetrix_extract_mace >/dev/null 2>&1; then
    echo "[ERROR] symmetrix_extract_mace command not found in PATH!" >&2
    exit 1
fi

TMP_EXTRACT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/symm_extract_check.XXXXXX")"
trap 'rm -rf "${TMP_EXTRACT_DIR}"' EXIT

(
    cd "${TMP_EXTRACT_DIR}"
    symmetrix_extract_mace --model "${TEST_MODEL}" --atomic-numbers 1 6 8 13 14
)

python - "${TMP_EXTRACT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

tmp_dir = Path(sys.argv[1])
jsons = sorted(tmp_dir.glob("*.json"))
assert jsons, f"No .json file generated by symmetrix_extract_mace in {tmp_dir}!"
out_json = jsons[0]
size_bytes = out_json.stat().st_size
assert size_bytes > 0, f"Generated JSON file is empty: {out_json}"
data = json.loads(out_json.read_text(encoding="utf-8"))
assert isinstance(data, dict) and len(data) > 0, "Extracted JSON is not a non-empty object!"
keys_preview = ", ".join(list(data.keys())[:8])
print(
    f"  [PASS] symmetrix_extract_mace: {out_json.name} "
    f"({size_bytes / 1e6:.2f} MB, {len(data)} top-level keys: {keys_preview}...)"
)
PY

# ----------------------------------------------------------------------
# CHECK 3: 1-step float64 training smoke test with cueq conv_fusion=True
# ----------------------------------------------------------------------
echo "----------------------------------------------------------------------"
echo "[CHECK 3/3] Running 1-step float64 training smoke test (conv_fusion=True on A100)..."
python - <<'PY'
import os
import time
import numpy as np
import torch

torch.serialization.add_safe_globals([slice])
torch.set_default_dtype(torch.float64)
torch.manual_seed(42)

from ase import Atoms
from e3nn import o3
from mace import data as mace_data
from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq
from mace.data.utils import KeySpecification
from mace.modules import ScaleShiftMACE, RealAgnosticResidualInteractionBlock
from mace.modules.loss import WeightedEnergyForcesStressLoss
from mace.tools import AtomicNumberTable, torch_geometric

device = torch.device("cuda")
zs = [1, 6, 8, 13, 14]
z_table = AtomicNumberTable(zs)
r_max = 6.0
key_spec = KeySpecification(
    info_keys={"energy": "energy", "stress": "stress"},
    arrays_keys={"forces": "forces"},
)

# Build 2 small periodic 3D test structures
rng = np.random.default_rng(42)
configs = []
for i in range(2):
    n_at = 16 + 4 * i
    cell = np.diag([9.0, 9.0, 9.0])
    pos = rng.uniform(0.0, 9.0, size=(n_at, 3))
    numbers = rng.choice(zs, size=n_at).tolist()
    atoms = Atoms(numbers=numbers, positions=pos, cell=cell, pbc=[True, True, True])
    atoms.info["energy"] = float(-5.0 * n_at)
    atoms.arrays["forces"] = rng.normal(0.0, 0.05, size=(n_at, 3))
    atoms.info["stress"] = np.zeros((3, 3), dtype=np.float64)
    configs.append(mace_data.config_from_atoms(atoms, key_specification=key_spec))

dataset = [
    mace_data.AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max)
    for cfg in configs
]
loader = torch_geometric.dataloader.DataLoader(
    dataset=dataset, batch_size=2, shuffle=False, pin_memory=True
)
batch = next(iter(loader)).to(device)

model_e3nn = ScaleShiftMACE(
    r_max=r_max,
    num_bessel=8,
    num_polynomial_cutoff=5,
    max_ell=3,
    interaction_cls=RealAgnosticResidualInteractionBlock,
    interaction_cls_first=RealAgnosticResidualInteractionBlock,
    num_interactions=2,
    num_elements=len(zs),
    hidden_irreps=o3.Irreps("32x0e + 32x1o"),
    MLP_irreps=o3.Irreps("16x0e"),
    atomic_energies=np.zeros(len(zs), dtype=np.float64),
    avg_num_neighbors=25.0,
    atomic_numbers=zs,
    correlation=3,
    gate=torch.nn.functional.silu,
    pair_repulsion=False,
    apply_cutoff=True,
    use_reduced_cg=True,
    radial_MLP=[64, 64, 64],
    radial_type="bessel",
    atomic_inter_scale=1.0,
    atomic_inter_shift=0.0,
).to(device=device, dtype=torch.float64)

model = run_e3nn_to_cueq(model_e3nn, device=device, conv_fusion=True).to(
    device=device, dtype=torch.float64
)
model.train()

loss_fn = WeightedEnergyForcesStressLoss(energy_weight=1.0, forces_weight=10.0, stress_weight=1.0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, amsgrad=True)

torch.cuda.synchronize()
t0 = time.perf_counter()
optimizer.zero_grad(set_to_none=True)
out = model(
    batch.to_dict(),
    training=True,
    compute_force=True,
    compute_virials=True,
    compute_stress=True,
)
loss = loss_fn(pred=out, ref=batch)
loss.backward()
optimizer.step()
torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - t0) * 1e3

assert out["energy"].dtype == torch.float64 and out["forces"].dtype == torch.float64
assert out["stress"].dtype == torch.float64
assert torch.isfinite(loss).item(), "Non-finite loss!"
assert torch.isfinite(out["forces"]).all().item(), "Non-finite forces!"
assert torch.isfinite(out["stress"]).all().item(), "Non-finite stress!"
n_grads = 0
for name, p in model.named_parameters():
    if p.requires_grad:
        assert p.dtype == torch.float64, f"Param {name} is not float64: {p.dtype}"
        assert p.grad is not None and torch.isfinite(p.grad).all().item(), f"Bad grad on {name}"
        assert p.grad.dtype == torch.float64, f"Grad {name} is not float64: {p.grad.dtype}"
        n_grads += 1

print(
    f"  [PASS] cueq_fused fp64 step : loss={loss.item():.6f} | {n_grads} fp64 param grads finite | "
    f"step_time={elapsed_ms:.1f} ms | U1D_ALGOS={os.environ.get('CUEQUIVARIANCE_OPS_U1D_ALGOS')}"
)
PY

echo "======================================================================"
echo "[DONE] ALL 3 LEYLA_OPT VERIFICATION CHECKS PASSED!"
echo "======================================================================"
