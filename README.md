DOI: https://doi.org/10.5281/zenodo.23473441

# LEYLA V2: data-Labelling Engine, energy-Yielding, and active-Learning Automation

**Author:** Alessandro Morittu  
**LinkedIn:** [Alessandro Morittu](https://www.linkedin.com/in/alessandro-morittu-57758b3a6)  
**GitHub Repository:** [Armonia-5/LEYLA](https://github.com/Armonia-5/LEYLA.git)

---

## 1. What is LEYLA V2

**LEYLA** is a modular Python package (`leyla`) that automates end-to-end active learning workflows for machine-learning interatomic potentials (MLIPs) on HPC clusters (validated on **CINECA Leonardo**).

Starting from a LAMMPS trajectory, LEYLA V2 executes a validated sequence of reusable blocks with centralized SLURM profiles, non-destructive restarts, strict I/O contract validation, provenance tracking (`leyla_state.json`), pre-flight checking (`leyla check`), live monitoring (`leyla monitor`), safe `$SCRATCH` cleanup (`leyla clean`), and production model export in **three official formats**: **LAMMPS TorchScript (`.pt`)**, **Symmetrix (`.json`)**, and **TurboMACE (`.tmace`)**.

### Pipeline Blocks

| Category | Step | Canonical Name | Default Dir | Purpose |
|---|---:|---|---|---|
| `main` | 1 | `lammps_to_xyz` | `01_LAMMPS_TO_XYZ` | Convert `.lammpstrj` to `.xyz` (atom ID sorting, triclinic boxes) |
| `main` | 2 | `mace_uncertainty` | `02_MACE_CALCULATOR` | Committee uncertainty (QBC) screening, streaming RAM, CDF & cuEq |
| `main` | 3 | `soap_filter` | `03_SOAP` | Parallel DScribe SOAP filtering (`threshold` / `fps`) & cold-start |
| `main` | 3B | `colvar_fill` | `03B_COLVAR_FILL` | Optional CV-space gap filling prior to DFT labeling |
| `main` | 4 | `cp2k_reftraj` | `04_REFTRAJ` | Resilient parallel-chunked CP2K REFTRAJ DFT labeling |
| `main` | 5 | `cp2k_to_ase` | `05_XYZ_TO_ASE` | Selective staging, `dpdata` -> ASE `extxyz`, NPT stress & outlier filter |
| `main` | 6 | `mace_training` | `06_MACE_TRAINING` | Multi-seed MACE fine-tuning (2-phase loop, isolated NVRTC cache) |
| `main` | 7 | `model_selection` | `MODEL` | Ranking on `valid_Default` RMSEs, log fallback & crashed-seed tolerance |
| `main` | 8 | `model_export` | `08_MODEL_EXPORT` | Export winning model to `lammps_pt`, `symmetrix`, and/or `turbomace` |
| `transversal` | — | `mae_eval` | `MAE_EVAL` | Disjoint test-set evaluation, multi-model parity & QBC calibration |
| `transversal` | — | `colvar_viz` | `COLVAR_VIZ` | Publication-grade CV diagnostics, `(N = ...)` legends & `replot_colvar.py` |
| `transversal` | — | `colvar_refine` | `REFINEMENTS` | Targeted MAE/QBC hotspot refinement in isolated `round_XX/` workspaces |

---

## 2. Installation on CINECA Leonardo (From Scratch)

### Step 1 — Clone the repository

```bash
git clone https://github.com/Armonia-5/LEYLA.git LEYLA_V2
cd LEYLA_V2
git checkout v2-dev
```

### Step 2 — Build the `LEYLA_OPT` environment

Run the installer **from the repository root** (where `pyproject.toml` lives) so `leyla` is installed in editable mode (`pip install -e .`):

```bash
bash env/install_leyla_opt.sh LEYLA_OPT env/mace_float64_opt.patch
```

What `env/install_leyla_opt.sh` installs automatically:
1. Loads Leonardo HPC modules (`profile/base`, `python/3.11`, `gcc/12.2.0`, `cuda/12.6`, `cmake/3.27`, `openmpi/4.1.6--gcc--12.2.0-cuda-12.2`, `intel-oneapi-mkl/2024.0.0`).
2. Creates/reuses the `LEYLA_OPT` virtualenv and installs **PyTorch `2.14.1` (CUDA 12.6)** pinned in `constraints.txt`.
3. Installs **`leyla`** in editable mode (`pip install -e .`).
4. Clones **`ACEsuit/mace`** (pinned commit `4fdfccd1`), applies `env/mace_float64_opt.patch` idempotently, and installs MACE in editable mode.
5. Installs **`cuequivariance`**, **`cuequivariance-torch`**, and **`cuequivariance-ops-torch-cu12`**.
6. Clones and compiles **`wcwitt/symmetrix`** with **Kokkos CUDA + Ampere80** (A100).
7. Runs `unset CMAKE_ARGS CC CXX` to clear residual CMake/Kokkos flags from the Symmetrix build.
8. Installs **TurboMACE** with CUDA 12 export support: `pip install "turbomace[export,cuda12]"`.
9. Prints a final summary checking `mace`, `cuequivariance`, `symmetrix_extract_mace`, `turbomace-export`, and `import turbomace`.

> **Note on `GLIBCXX_3.4.29` / `LD_PRELOAD` (Leonardo):**  
> TurboMACE requires a newer `libstdc++.so.6` than the default system library on Leonardo. You do **not** need to configure this manually: when `"turbomace"` is included in `blocks.model_export.formats`, LEYLA automatically injects the `LD_PRELOAD` lookup (via `g++ -print-file-name=libstdc++.so.6` from `gcc/12.2.0`) into the generated `model_export_myjob.sh` SLURM script.

### Step 3 — Verify the environment and config

```bash
source LEYLA_OPT/bin/activate
leyla --version
leyla list

# Verify GPU stack (A100, torch+CUDA, patched MACE, cuEq, symmetrix_extract_mace)
sbatch env/verify_leyla_opt_env.slurm "$PWD/LEYLA_OPT" /path/to/test_model.model

# Read-only pre-flight check before submitting jobs
leyla check --strict --config leyla_config.yaml
```

> **Local lightweight environment (Windows / laptop, tests & dry-run only):**
> ```bash
> conda create -n LEYLA_V2 python=3.11 pyyaml pytest numpy
> conda activate LEYLA_V2
> pip install --no-deps -e .
> pytest -v
> ```

---

## 3. Quick Start & CLI Commands

```bash
# List all registered blocks and I/O contracts
leyla list

# Read-only pre-flight validation (YAML, chemistry, CP2K .inp, external files, TurboMACE check)
leyla check --config leyla_config.yaml [--strict] [--json]

# Preview SLURM scripts and injected CP2K inputs without calling sbatch
leyla run --from lammps_to_xyz --to model_export --config leyla_config.yaml --dry-run

# Launch full pipeline (Steps 1 -> 8) or any valid contiguous range / explicit block list
leyla run --from lammps_to_xyz --to model_export --config leyla_config.yaml
leyla run --blocks model_selection model_export --config leyla_config.yaml

# Live/offline progress monitor (RMSE_E, RMSE_F, NPT RMSE_S, silent crash detection, auto-root discovery)
leyla monitor [--only all|training|reftraj] [--head Default] [--watch 30] [--no-squeue]

# Provenance state (leyla_state.json), config drift SHA-256, and Frame Funnel
leyla status [--sync] [--json]

# Safe $SCRATCH cleanup (dry-run by default; requires --apply to delete)
leyla clean --profile safe|deep [--dry-run | --apply]
```

### Exporting Models (Step 8: `model_export`)

Set any subset of `["lammps_pt", "symmetrix", "turbomace"]` under `blocks.model_export.formats` in `leyla_config.yaml`:
- **`lammps_pt`**: exports `<label>-lammps.pt` TorchScript archive (auto cuEq → e3nn conversion, `float64`/`float32`, reload check).
- **`symmetrix`**: runs `symmetrix_extract_mace` in a per-label subdirectory with `atomic_numbers: "auto"`.
- **`turbomace`**: exports `<label>.tmace` via the TurboMACE Python API with an automatic multi-head workaround (`prog.meta["heads"] = [head]`) so element filtering (`filter_elements: true`) works cleanly on both single-head foundation models and multi-head fine-tuned models, plus optional `merge_symcon` (`"exact"` | `"fp64"`), `factor_symcon`, and automatic `LD_PRELOAD` injection in SLURM.

### Important Operational Notes

- **Cold-Start vs Active Learning:** when `blocks.soap_filter.training_data_file == new_data_file`, LEYLA enters cold-start mode automatically (no historical dataset required; `soap_filter` seeds deterministically from frame `0` in both `threshold` and `fps` modes, and `mace_training` uses the labeled batch directly).
- **Safe `mace_training` defaults:** `cueq_conv_fusion: "False"` with `enable_cueq: "True"` avoids CUDA segfaults in multi-head `float64` fine-tuning with `pt_train_file` while preserving cuEquivariance acceleration.
- **Unbuffered SLURM logs:** all rendered Python SLURM scripts export `PYTHONUNBUFFERED=1` so `.out` logs flush in real time.

---

## 4. Licence

This project is licensed under the MIT License — see [LICENCE.txt](LICENCE.txt) for details.

---

## 5. Citation

If you use LEYLA in your research, please cite it as:

```bibtex
@software{Morittu_LEYLA_2026,
  author       = {Morittu, Alessandro},
  title        = {{LEYLA: data-Labelling Engine, energy-Yielding, and active-Learning Automation}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.3},
  doi          = {10.5281/zenodo.23473441},
  url          = {https://doi.org/10.5281/zenodo.23473441}
}
```

Or in text:  
Morittu, A. *LEYLA: data-Labelling Engine, energy-Yielding, and active-Learning Automation*. Zenodo, 2026. https://doi.org/10.5281/zenodo.23473441.
