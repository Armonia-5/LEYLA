#!/bin/bash
#SBATCH -N 1                            # Numero di nodi (non può essere più grande di ntasks)
#SBATCH --ntasks=1                      # Numero totale di processi
#SBATCH --cpus-per-task=2               # Numero di CPU per task
#SBATCH --gres=tmpfs:100g               # Memoria temporanea
#SBATCH --time=96:00:00                 # Limite di tempo (max 96h su dcgp_qos_lprod)
#SBATCH --error=leyla_master.err        # File di errore standard
#SBATCH --output=leyla_master.out       # File di output standard
#SBATCH --account=IscrB_MET2SAF_0       # Account DCGP
#SBATCH --partition=dcgp_usr_prod       # Partizione CPU DCGP
#SBATCH --qos=dcgp_qos_lprod            # QOS
#SBATCH --job-name=LEYLA                # Nome del job
#SBATCH --mail-user=alemori09102000@gmail.com
#SBATCH --mail-type=END,FAIL

# ==============================================================================
# Activate your LEYLA_OPT virtual environment (adjust path if needed)
# Note: when leyla_config.yaml uses `env_activate: "auto"`, every block SLURM
# script automatically inherits the active virtualenv used to launch `leyla`.
# ==============================================================================
source "${LEYLA_VENV:-/leonardo/home/userexternal/amorittu/LEYLA_V3/LEYLA_OPT}/bin/activate"

# ==============================================================================
# Canonical LEYLA V2 Main Pipeline Blocks (in order 1..7):
#   1. lammps_to_xyz     (01_LAMMPS_TO_XYZ)  : raw_lammps     -> traj_xyz
#   2. mace_uncertainty  (02_MACE_CALCULATOR): traj_xyz       -> traj_xyz
#   3. soap_filter       (03_SOAP)           : traj_xyz       -> traj_xyz
#   4. cp2k_reftraj      (04_REFTRAJ)        : traj_xyz       -> cp2k_outputs
#   5. cp2k_to_ase       (05_XYZ_TO_ASE)     : cp2k_outputs   -> labeled_extxyz
#   6. mace_training     (06_MACE_TRAINING)  : labeled_extxyz -> trained_models
#   7. model_selection   (MODEL)             : trained_models -> selected_model
#
# CLI Examples:
#   leyla list
#   leyla run --from lammps_to_xyz --to model_selection --config leyla_config.yaml --dry-run
#   leyla run --from soap_filter --to model_selection --config leyla_config.yaml
#   leyla run --blocks lammps_to_xyz soap_filter cp2k_reftraj --config leyla_config.yaml
#   leyla run --start 1 --end 7 --config leyla_config.yaml
# ==============================================================================

leyla run --from lammps_to_xyz --to model_selection --config leyla_config.yaml
