"""Shared pytest fixtures for LEYLA V2 offline tests."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml


@pytest.fixture
def make_v2_config(tmp_path: Path):
    """Factory creating a minimal valid V2 config dict and YAML file in tmp_path."""

    def _factory(
        runs: list[dict] | None = None,
        mace_extra: dict | None = None,
        soap_extra: dict | None = None,
        reftraj_extra: dict | None = None,
        convert_extra: dict | None = None,
        model_sel_extra: dict | None = None,
    ) -> tuple[Path, dict]:
        if runs is None:
            runs = [
                {"id": 1, "name": "model_seed_11", "seed": 11},
                {"id": 2, "name": "model_seed_22", "seed": 22},
                {"id": 3, "name": "model_seed_33", "seed": 33},
            ]

        cfg = {
            "cluster": {
                "env_activate": "auto",
                "python_bin": "auto",
                "mace_script": "auto",
                "nvrtc_cache_dir": "${HOME}/.cache/cueq_nvrtc",
                "mail_user": "user@example.org",
                "mail_type": "END,FAIL",
                "profiles": {
                    "cpu_dcgp": {
                        "nodes": 1,
                        "ntasks": 1,
                        "cpus_per_task": 64,
                        "gres": "tmpfs:100g",
                        "time": "00:30:00",
                        "account": "IscrB_MET2SAF_0",
                        "partition": "dcgp_usr_prod",
                        "qos": "dcgp_qos_dbg",
                        "modules": [],
                    },
                    "gpu_boost": {
                        "nodes": 1,
                        "ntasks": 1,
                        "cpus_per_task": 8,
                        "gres": "gpu:1",
                        "time": "72:00:00",
                        "account": "IscrB_MET2SAF",
                        "partition": "boost_usr_prod",
                        "qos": "boost_qos_lprod",
                        "modules": ["profile/base", "cuda/12.6"],
                    },
                },
            },
            "system": {
                "lammps_types": [1, 2],
                "xyz_elements": ["Si", "O"],
                "expected_n_atoms": 2,
            },
            "blocks": {
                "lammps_to_xyz": {
                    "dirname": "01_LAMMPS_TO_XYZ",
                    "input_file": "traj.lammpstrj",
                    "output_file": "traj.xyz",
                    "slurm": {"profile": "cpu_dcgp", "job_name": "lammpstoxyz"},
                },
                "mace_uncertainty": {
                    "dirname": "02_MACE_CALCULATOR",
                    "models": ["m1.model", "m2.model"],
                    "model_type": "MACE",
                    "input_file": "traj.xyz",
                    "output_file": "traj-std.xyz",
                    "out_thresh": "traj-above-thresh.xyz",
                    "threshold": 0.03,
                    "threshold_max": 0.25,
                    "stride": 1,
                    "slurm": {
                        "profile": "gpu_boost",
                        "nodes": 2,
                        "ntasks": 2,
                        "ntasks_per_node": 1,
                        "cpus_per_task": 4,
                        "job_name": "mace_calc",
                    },
                },
                "soap_filter": {
                    "dirname": "03_SOAP",
                    "training_data_file": "traj-above-thresh.xyz",
                    "new_data_file": "traj-above-thresh.xyz",
                    "output_file": "selected_with_soap_final.extxyz",
                    "progress_file": "soap_progress.txt",
                    "zeta": 1,
                    "threshold": 0.999,
                    "species": ["Si", "O"],
                    "r_cut": 5.0,
                    "n_max": 4,
                    "l_max": 4,
                    "average": "inner",
                    "sparse": False,
                    "box_size": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "centers": [0, 1],
                    "slurm": {"profile": "cpu_dcgp", "job_name": "soap"},
                },
                "cp2k_reftraj": {
                    "dirname": "04_REFTRAJ",
                    "inp_file": "custom_reftraj.inp",
                    "traj_file": "selected_with_soap_final.xyz",
                    "coord_dat": "coord.dat",
                    "coord_xyz": "coord.xyz",
                    "cp2k_bin": "cp2k.popt",
                    "modules": ["profile/chem-phys", "cp2k/2024.1"],
                    "slurm": {
                        "profile": "cpu_dcgp",
                        "ntasks": 112,
                        "cpus_per_task": 1,
                        "mail": True,
                        "job_name": "reftraj",
                    },
                },
                "cp2k_to_ase": {
                    "dirname": "05_XYZ_TO_ASE",
                    "final_output_name": "all_data_active_learning.extxyz",
                    "cp2k_output_name": "output",
                    "files_to_keep": ["leyla_config.yaml", "output"],
                    "slurm": {"profile": "cpu_dcgp", "job_name": "conversion"},
                },
                "mace_training": {
                    "dirname": "06_MACE_TRAINING",
                    "slurm": {
                        "profile": "gpu_boost",
                        "job_name": "ft_seed_{{SEED}}",
                        "output": "lammps.out",
                        "error": "lammps.err",
                    },
                    "common_args": {
                        "train_file": "train.extxyz",
                        "foundation_model": "mpa.model",
                        "pt_train_file": "pt.xyz",
                        "enable_cueq": "True",
                        "cueq_conv_fusion": "True",
                        "max_num_epochs": 100,
                    },
                    "runs": runs,
                },
                "model_selection": {
                    "dirname": "MODEL",
                    "log_file": "auto",
                    "summary_file": "model_selection_summary.txt",
                },
            },
        }

        if soap_extra:
            cfg["blocks"]["soap_filter"].update(soap_extra)
        if reftraj_extra:
            cfg["blocks"]["cp2k_reftraj"].update(reftraj_extra)
        if convert_extra:
            cfg["blocks"]["cp2k_to_ase"].update(convert_extra)
        if mace_extra:
            cfg["blocks"]["mace_training"].update(mace_extra)
        if model_sel_extra:
            cfg["blocks"]["model_selection"].update(model_sel_extra)

        cfg_path = tmp_path / "leyla_config.yaml"
        with open(cfg_path, "w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)

        return cfg_path, cfg

    return _factory
