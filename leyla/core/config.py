"""YAML configuration loading, V1 compatibility normalization, validation, and SLURM/env resolution."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import yaml

from leyla.core.utils import to_posix_path


class ConfigError(ValueError):
    """Raised when configuration loading or schema validation fails."""


V1_TO_V2_BLOCK_MAP: dict[str, str] = {
    "step_01_conversion": "lammps_to_xyz",
    "step_02_mace": "mace_uncertainty",
    "step_03_soap": "soap_filter",
    "step_04_reftraj": "cp2k_reftraj",
    "step_05_convert": "cp2k_to_ase",
    "step_06_finetune": "mace_training",
}

DEFAULT_CLUSTER_PROFILES: dict[str, dict[str, Any]] = {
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
        "modules": [
            "profile/base",
            "gcc/12.2.0",
            "cuda/12.6",
            "openmpi/4.1.6--gcc--12.2.0-cuda-12.2",
            "intel-oneapi-mkl/2024.0.0",
        ],
    },
}

DEFAULT_V1_BLOCK_SLURM: dict[str, dict[str, Any]] = {
    "lammps_to_xyz": {
        "profile": "cpu_dcgp",
        "cpus_per_task": 112,
        "time": "00:30:00",
        "qos": "dcgp_qos_dbg",
        "job_name": "lammpstoxyz",
        "output": "screening.out",
        "error": "screening.err",
    },
    "mace_uncertainty": {
        "profile": "gpu_boost",
        "nodes": 4,
        "ntasks": 4,
        "ntasks_per_node": 1,
        "cpus_per_task": 4,
        "time": "24:00:00",
        "qos": "normal",
        "job_name": "mace_calculator",
        "output": "lammps.out",
        "error": "lammps.err",
    },
    "soap_filter": {
        "profile": "cpu_dcgp",
        "cpus_per_task": 64,
        "time": "00:30:00",
        "qos": "dcgp_qos_dbg",
        "job_name": "soap",
        "output": "screening.out",
        "error": "screening.err",
    },
    "cp2k_reftraj": {
        "profile": "cpu_dcgp",
        "ntasks": 112,
        "cpus_per_task": 1,
        "time": "48:00:00",
        "qos": "dcgp_qos_lprod",
        "job_name": "reftraj",
        "output": "cp2k.out",
        "error": "cp2k.err",
        "mail": True,
    },
    "cp2k_to_ase": {
        "profile": "cpu_dcgp",
        "cpus_per_task": 64,
        "time": "00:30:00",
        "qos": "dcgp_qos_dbg",
        "job_name": "conversion",
        "output": "cp2k.out",
        "error": "cp2k.err",
    },
    "mace_training": {
        "profile": "gpu_boost",
        "cpus_per_task": 8,
        "time": "72:00:00",
        "qos": "boost_qos_lprod",
        "job_name": "ft_seed_{{SEED}}",
        "output": "lammps.out",
        "error": "lammps.err",
    },
}


DEFAULT_OUTLIER_FILTER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "method": "mad",
    "k": 3.0,
    "mad_reference_mode": "batch_only",
    "reference_dataset_file": None,
    "append_reference_after_filter": False,
    "energy_mode": "energy_per_atom",
    "e0s_source": "auto",
    "max_force_threshold": None,
    "rejected_file": "rejected_outliers.extxyz",
    "summary_file": "outlier_filter_summary.txt",
    "energy_plot": "outlier_energy_dist.png",
    "energy_data": "outlier_energy_data.dat",
    "force_plot": "outlier_force_dist.png",
    "force_data": "outlier_force_data.dat",
}


DEFAULT_MACE_UNCERTAINTY_DEFAULTS: dict[str, Any] = {
    "enable_cueq": False,
    "default_dtype": "float64",
    "cdf_plotfile": "uncertainty_cdf.png",
    "out_cdf": "uncertainty_cdf.dat",
    "summary_file": "mace_uncertainty_summary.txt",
}

DEFAULT_SOAP_FILTER_DEFAULTS: dict[str, Any] = {
    "summary_file": "soap_summary.txt",
    "selection_mode": "threshold",
    "target_n_structures": None,
    "respect_threshold": True,
    "n_jobs": "auto",
    "verbose_kernels": False,
}

DEFAULT_CP2K_REFTRAJ_DEFAULTS: dict[str, Any] = {
    "n_chunks": 1,
    "max_frames_per_chunk": None,
    "reorder_by_orig_frame_index": False,
    "auto_resubmit_on_timeout": False,
    "walltime_signal_sec": 300,
    "max_walltime_resubmits": 3,
}

DEFAULT_CP2K_TO_ASE_DEFAULTS: dict[str, Any] = {
    "allow_partial_chunks": False,
}

DEFAULT_PROJECT_CONFIG: dict[str, str] = {
    "name": "",
    "generation": "",
    "notes": "",
}

DEFAULT_COLVAR_FILL_CONFIG: dict[str, Any] = {
    "enabled": False,
    "dirname": "03B_COLVAR_FILL",
    "colvar_file": "COLVAR",
    "colvar_stride": 1,
    "cv_columns": ["deep.node-0", "deep.node-1"],
    "cv_space_id": None,
    "use_previous_cv_headers": True,
    "prev_colvar_file": None,
    "cv_bounds": None,
    "grid_spacing": None,
    "n_bins": 40,
    "frames_per_cell": 1,
    "max_added_frames": None,
    "strategy": "highest_safe_uncertainty",
    "max_uncertainty": None,
    "fallback_lowest_if_all_above_max": True,
    "seed": 42,
    "out_combined_xyz": "combined_for_cp2k.xyz",
    "out_added_xyz": "colvar_added.xyz",
    "write_pdb": False,
    "slurm": {
        "profile": "cpu_dcgp",
        "partition": "dcgp_usr_prod",
        "time": "00:30:00",
        "ntasks": 1,
        "cpus_per_task": 4,
        "job_name": "colvar_fill",
        "output": "colvar_fill.out",
        "error": "colvar_fill.err",
    },
}

DEFAULT_COLVAR_VIZ_CONFIG: dict[str, Any] = {
    "dirname": "COLVAR_VIZ",
    "colvar_file": "COLVAR",
    "colvar_stride": 1,
    "cv_columns": ["deep.node-0", "deep.node-1"],
    "cv_space_id": None,
    "use_previous_cv_headers": True,
    "plot_pairs": None,
    "cv_bounds": None,
    "grid_spacing": None,
    "n_bins": 40,
    "viz_bins": None,
    "traj_xyz": None,
    "qbc_xyz": None,
    "soap_xyz": None,
    "cp2k_extxyz": None,
    "prev_colvar_file": None,
    "mae_errors_file": None,
    "stratified_test": {
        "enabled": False,
        "n_frames": 50,
        "seed": 42,
        "out_filename": "cv_stratified_test.xyz",
        "write_pdb": False,
    },
}

DEFAULT_COLVAR_REFINE_CONFIG: dict[str, Any] = {
    "dirname": "REFINEMENTS",
    "colvar_file": "COLVAR",
    "colvar_stride": 1,
    "cv_columns": ["deep.node-0", "deep.node-1"],
    "cv_space_id": None,
    "cv_bounds": None,
    "grid_spacing": None,
    "n_bins": 40,
    "source_traj": None,
    "mae_errors_file": None,
    "post_qbc_xyz": None,
    "combine_mode": "or",
    "mae_threshold_mode": "relative_mae",
    "mae_relative_factor": 2.0,
    "mae_mad_k": 3.0,
    "min_mae_f": None,
    "min_mae_e": None,
    "mae_f_floor": 0.05,
    "mae_e_floor": None,
    "qbc_min": None,
    "qbc_max": None,
    "neighbor_radius": 0,
    "frames_per_hotspot_cell": 2,
    "max_added_frames": 100,
    "strategy": "highest_safe_uncertainty",
    "fallback_lowest_if_all_above_max": True,
    "seed": 42,
    "write_pdb": False,
    "auto_submit": False,
}

DEFAULT_MAE_EVAL_CONFIG: dict[str, Any] = {
    "dirname": "MAE_EVAL",
    "test_set": {
        "mode": "existing",
        "existing_path": "05_XYZ_TO_ASE/all_data_active_learning.extxyz",
        "source_traj": "01_LAMMPS_TO_XYZ/traj.xyz",
        "n_structures": 50,
        "exclude_files": [
            "03_SOAP/selected_with_soap_final.extxyz",
            "05_XYZ_TO_ASE/all_data_active_learning.extxyz",
        ],
        "seed": 42,
        "cp2k_inp": "intermediate_reftraj.inp",
        "outlier_filter": {"enabled": False},
    },
    "models": [
        {
            "label": "selected_model",
            "path": "auto",
            "head": None,
        }
    ],
    "eval_args": {
        "default_dtype": "float64",
        "device": "cuda",
        "batch_size": 10,
        "enable_cueq": False,
        "eval_energy": True,
        "compute_stress": False,
    },
    "analysis": {
        "energy_alignment": "mean_shift",
        "n_worst": 10,
        "summary_file": "errors_summary.txt",
        "worst_file": "worst_structures.extxyz",
        "per_frame_file": "per_frame_errors.dat",
        "qbc_file": "qbc_calibration.dat",
        "qbc_plot": "qbc_calibration.png",
        "plot": True,
    },
    "slurm": {
        "profile": "gpu_boost",
        "time": "02:00:00",
        "job_name": "leyla_mae_eval",
        "output": "mae_eval.out",
        "error": "mae_eval.err",
    },
}

DEFAULT_MODEL_EXPORT_CONFIG: dict[str, Any] = {
    "dirname": "08_MODEL_EXPORT",
    "formats": ["lammps_pt", "symmetrix"],
    "models": [
        {
            "path": "auto",
            "label": "best_model",
            "head": "Default",
        }
    ],
    "lammps_pt": {
        "convert_cueq_to_e3nn": True,
        "dtype": "float64",
        "verify_reload": True,
    },
    "symmetrix": {
        "executable": "symmetrix_extract_mace",
        "atomic_numbers": "auto",
        "extra_args": [],
    },
    "turbomace": {
        "output_suffix": ".tmace",
        "head": None,
        "filter_elements": True,
        "merge_symcon": None,
        "factor_symcon": False,
        "extra_args": [],
        "export_bin": "turbomace-export",
    },
    "slurm": {
        "profile": "gpu_boost",
        "gres": "gpu:1",
        "cpus_per_task": 8,
        "time": "00:30:00",
        "qos": "boost_qos_dbg",
        "job_name": "model_export",
        "output": "model_export.out",
        "error": "model_export.err",
    },
}


def _default_cluster_config() -> dict[str, Any]:
    return {
        "env_activate": "auto",
        "python_bin": "auto",
        "mace_script": "auto",
        "mace_eval_script": "auto",
        "nvrtc_cache_dir": "${HOME}/.cache/cueq_nvrtc",
        "mail_user": "alemori09102000@gmail.com",
        "mail_type": "END,FAIL",
        "profiles": copy.deepcopy(DEFAULT_CLUSTER_PROFILES),
    }


def normalize_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize either V2 or legacy V1 configuration dictionaries into V2 schema."""
    if not isinstance(raw_cfg, dict):
        raise ConfigError("YAML root must be a mapping/dictionary.")

    cfg = copy.deepcopy(raw_cfg)

    raw_project = cfg.get("project")
    if raw_project is None:
        cfg["project"] = copy.deepcopy(DEFAULT_PROJECT_CONFIG)
    elif isinstance(raw_project, dict):
        norm_project = copy.deepcopy(DEFAULT_PROJECT_CONFIG)
        for pk in ("name", "generation", "notes"):
            pv = raw_project.get(pk)
            norm_project[pk] = "" if pv is None else str(pv)
        cfg["project"] = norm_project
    else:
        raise ConfigError("'project' section must be a mapping.")

    cluster = _default_cluster_config()
    if "cluster" in cfg and isinstance(cfg["cluster"], dict):
        user_cluster = cfg["cluster"]
        for key, val in user_cluster.items():
            if key == "profiles" and isinstance(val, dict):
                merged_profiles = copy.deepcopy(DEFAULT_CLUSTER_PROFILES)
                for p_name, p_cfg in val.items():
                    if p_name in merged_profiles and isinstance(p_cfg, dict):
                        merged_profiles[p_name].update(p_cfg)
                    else:
                        merged_profiles[p_name] = copy.deepcopy(p_cfg)
                cluster["profiles"] = merged_profiles
            else:
                cluster[key] = val
    cfg["cluster"] = cluster

    blocks = copy.deepcopy(cfg.get("blocks", {}))
    if not isinstance(blocks, dict):
        raise ConfigError("'blocks' section must be a mapping.")

    # Translate V1 step_01_* .. step_06_* keys if present
    for v1_key, v2_name in V1_TO_V2_BLOCK_MAP.items():
        if v1_key in cfg and isinstance(cfg[v1_key], dict):
            v1_section = copy.deepcopy(cfg[v1_key])
            if v2_name == "mace_training":
                env_path = v1_section.pop("env_path", None)
                slurm_sec = v1_section.setdefault("slurm", {})
                if env_path and "env_activate" not in slurm_sec:
                    slurm_sec["env_activate"] = to_posix_path(env_path.rstrip("/")) + "/activate"
            existing = blocks.get(v2_name, {})
            merged = {**v1_section, **existing}
            blocks[v2_name] = merged

    # Ensure default SLURM metadata is populated when omitted (e.g., V1 configs)
    for b_name, default_slurm in DEFAULT_V1_BLOCK_SLURM.items():
        if b_name in blocks and isinstance(blocks[b_name], dict):
            block_slurm = blocks[b_name].setdefault("slurm", {})
            if "profile" not in block_slurm:
                for sk, sv in default_slurm.items():
                    block_slurm.setdefault(sk, copy.deepcopy(sv))

    # Ensure mace_uncertainty Spec 3 defaults are populated (enable_cueq=False for V1 YAML fallback)
    if "mace_uncertainty" in blocks and isinstance(blocks["mace_uncertainty"], dict):
        for mk, mv in DEFAULT_MACE_UNCERTAINTY_DEFAULTS.items():
            blocks["mace_uncertainty"].setdefault(mk, copy.deepcopy(mv))

    # Ensure soap_filter Spec 2 defaults are populated while preserving V1 parity
    if "soap_filter" in blocks and isinstance(blocks["soap_filter"], dict):
        for sk, sv in DEFAULT_SOAP_FILTER_DEFAULTS.items():
            blocks["soap_filter"].setdefault(sk, copy.deepcopy(sv))

    # Ensure cp2k_reftraj Spec 7 chunking defaults are populated while preserving V1 parity
    if "cp2k_reftraj" in blocks and isinstance(blocks["cp2k_reftraj"], dict):
        for rk, rv in DEFAULT_CP2K_REFTRAJ_DEFAULTS.items():
            blocks["cp2k_reftraj"].setdefault(rk, copy.deepcopy(rv))

    # Ensure cp2k_to_ase outlier_filter & Spec 7 defaults are populated (disabled by default for V1 parity)
    if "cp2k_to_ase" in blocks and isinstance(blocks["cp2k_to_ase"], dict):
        for ck, cv in DEFAULT_CP2K_TO_ASE_DEFAULTS.items():
            blocks["cp2k_to_ase"].setdefault(ck, copy.deepcopy(cv))
        of_cfg = blocks["cp2k_to_ase"].get("outlier_filter")
        merged_of = copy.deepcopy(DEFAULT_OUTLIER_FILTER_CONFIG)
        if isinstance(of_cfg, dict):
            merged_of.update(of_cfg)
        elif of_cfg is not None:
            raise ConfigError("blocks.cp2k_to_ase.outlier_filter must be a mapping.")
        blocks["cp2k_to_ase"]["outlier_filter"] = merged_of

    # Ensure model_selection block exists with sensible defaults
    ms_cfg = blocks.setdefault("model_selection", {})
    ms_cfg.setdefault("log_file", "auto")
    ms_cfg.setdefault("summary_file", "model_selection_summary.txt")

    # Merge Spec 6 model_export defaults (always available as Step 8 of main pipeline)
    raw_me = blocks.get("model_export")
    if raw_me is None:
        blocks["model_export"] = copy.deepcopy(DEFAULT_MODEL_EXPORT_CONFIG)
    else:
        if not isinstance(raw_me, dict):
            raise ConfigError("blocks.model_export must be a mapping.")
        merged_me = copy.deepcopy(DEFAULT_MODEL_EXPORT_CONFIG)
        for key, val in raw_me.items():
            if key in ("lammps_pt", "symmetrix", "turbomace", "slurm"):
                if not isinstance(val, dict):
                    raise ConfigError(f"blocks.model_export.{key} must be a mapping.")
                merged_sub = copy.deepcopy(merged_me[key])
                merged_sub.update(copy.deepcopy(val))
                merged_me[key] = merged_sub
            else:
                merged_me[key] = copy.deepcopy(val)
        blocks["model_export"] = merged_me

    # Merge Spec 5 mae_eval nested defaults when mae_eval is configured
    if "mae_eval" in blocks and isinstance(blocks["mae_eval"], dict):
        user_mae = blocks["mae_eval"]
        merged_mae = copy.deepcopy(DEFAULT_MAE_EVAL_CONFIG)
        for key, val in user_mae.items():
            if key in ("test_set", "eval_args", "analysis", "slurm"):
                if not isinstance(val, dict):
                    raise ConfigError(f"blocks.mae_eval.{key} must be a mapping.")
                merged_sub = copy.deepcopy(merged_mae[key])
                for sk, sv in val.items():
                    if key == "test_set" and sk == "outlier_filter" and isinstance(sv, dict):
                        of_base = copy.deepcopy(merged_sub.get("outlier_filter", {}))
                        of_base.update(sv)
                        merged_sub["outlier_filter"] = of_base
                    else:
                        merged_sub[sk] = copy.deepcopy(sv)
                merged_mae[key] = merged_sub
            else:
                merged_mae[key] = copy.deepcopy(val)
        blocks["mae_eval"] = merged_mae

    # Merge Spec 10b blocks.colvar_fill defaults (disabled by default for 100% V1/Spec 10 parity)
    raw_cf = blocks.get("colvar_fill")
    if raw_cf is None:
        blocks["colvar_fill"] = copy.deepcopy(DEFAULT_COLVAR_FILL_CONFIG)
    else:
        if not isinstance(raw_cf, dict):
            raise ConfigError("blocks.colvar_fill must be a mapping.")
        merged_cf = copy.deepcopy(DEFAULT_COLVAR_FILL_CONFIG)
        for key, val in raw_cf.items():
            if key == "slurm":
                if not isinstance(val, dict):
                    raise ConfigError("blocks.colvar_fill.slurm must be a mapping.")
                merged_slurm = copy.deepcopy(merged_cf["slurm"])
                merged_slurm.update(copy.deepcopy(val))
                merged_cf["slurm"] = merged_slurm
            else:
                merged_cf[key] = copy.deepcopy(val)
        blocks["colvar_fill"] = merged_cf

    # Merge Spec 10 transversal.colvar_viz defaults (also mirrored into blocks.colvar_viz)
    raw_transversal = cfg.get("transversal")
    if raw_transversal is None:
        transversal: dict[str, Any] = {}
    elif isinstance(raw_transversal, dict):
        transversal = copy.deepcopy(raw_transversal)
    else:
        raise ConfigError("'transversal' section must be a mapping.")

    raw_cv_viz = transversal.get("colvar_viz")
    if raw_cv_viz is None and isinstance(blocks.get("colvar_viz"), dict):
        raw_cv_viz = blocks.get("colvar_viz")
    if raw_cv_viz is None:
        merged_cv_viz = copy.deepcopy(DEFAULT_COLVAR_VIZ_CONFIG)
    else:
        if not isinstance(raw_cv_viz, dict):
            raise ConfigError("transversal.colvar_viz must be a mapping.")
        merged_cv_viz = copy.deepcopy(DEFAULT_COLVAR_VIZ_CONFIG)
        for key, val in raw_cv_viz.items():
            if key == "stratified_test":
                if val is None:
                    continue
                if not isinstance(val, dict):
                    raise ConfigError("transversal.colvar_viz.stratified_test must be a mapping.")
                merged_st = copy.deepcopy(merged_cv_viz["stratified_test"])
                merged_st.update(copy.deepcopy(val))
                merged_cv_viz["stratified_test"] = merged_st
            else:
                merged_cv_viz[key] = copy.deepcopy(val)

    transversal["colvar_viz"] = merged_cv_viz
    blocks["colvar_viz"] = copy.deepcopy(merged_cv_viz)

    # Merge Spec 10c transversal.colvar_refine defaults (also mirrored into blocks.colvar_refine)
    raw_cv_ref = transversal.get("colvar_refine")
    if raw_cv_ref is None and isinstance(blocks.get("colvar_refine"), dict):
        raw_cv_ref = blocks.get("colvar_refine")
    if raw_cv_ref is None:
        merged_cv_ref = copy.deepcopy(DEFAULT_COLVAR_REFINE_CONFIG)
    else:
        if not isinstance(raw_cv_ref, dict):
            raise ConfigError("transversal.colvar_refine must be a mapping.")
        merged_cv_ref = copy.deepcopy(DEFAULT_COLVAR_REFINE_CONFIG)
        merged_cv_ref.update(copy.deepcopy(raw_cv_ref))
    transversal["colvar_refine"] = merged_cv_ref
    cfg["transversal"] = transversal
    blocks["colvar_refine"] = copy.deepcopy(merged_cv_ref)

    cfg["blocks"] = blocks
    return cfg


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, normalize, and validate a LEYLA YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle)

    if raw_cfg is None:
        raise ConfigError(f"Configuration file '{cfg_path}' is empty.")

    cfg = normalize_config(raw_cfg)
    validate_config(cfg)
    return cfg


def _validate_cv_common_fields(section_name: str, cv_cfg: dict[str, Any]) -> int:
    """Validate shared COLVAR parsing, column selection, and N-D binning fields."""
    cf = cv_cfg.get("colvar_file", "COLVAR")
    if not isinstance(cf, str) or not cf.strip():
        raise ConfigError(f"{section_name}.colvar_file must be a non-empty string.")
    c_stride = cv_cfg.get("colvar_stride", 1)
    if isinstance(c_stride, bool) or not isinstance(c_stride, int) or c_stride < 1:
        raise ConfigError(
            f"{section_name}.colvar_stride={c_stride!r} must be an integer >= 1."
        )
    cv_cols = cv_cfg.get("cv_columns")
    if not isinstance(cv_cols, list) or not cv_cols:
        raise ConfigError(
            f"{section_name}.cv_columns must be a non-empty list of column names or 1-based indices."
        )
    for idx, col in enumerate(cv_cols):
        if isinstance(col, str):
            if not col.strip():
                raise ConfigError(f"{section_name}.cv_columns[{idx}] cannot be empty.")
        elif isinstance(col, int) and not isinstance(col, bool):
            if col < 1:
                raise ConfigError(
                    f"{section_name}.cv_columns[{idx}]={col!r} 1-based index must be >= 1."
                )
        else:
            raise ConfigError(
                f"{section_name}.cv_columns[{idx}]={col!r} must be a string name or 1-based integer."
            )

    n_cv = len(cv_cols)
    n_bins = cv_cfg.get("n_bins", 40)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ConfigError(f"{section_name}.n_bins={n_bins!r} must be an integer >= 1.")

    g_spacing = cv_cfg.get("grid_spacing")
    if g_spacing is not None:
        if not isinstance(g_spacing, list) or len(g_spacing) != n_cv or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0.0
            for v in g_spacing
        ):
            raise ConfigError(
                f"{section_name}.grid_spacing={g_spacing!r} must be null or a list of {n_cv} positive numbers."
            )

    cv_bounds = cv_cfg.get("cv_bounds")
    if cv_bounds is not None:
        if not isinstance(cv_bounds, list) or len(cv_bounds) != n_cv:
            raise ConfigError(
                f"{section_name}.cv_bounds must be null or a list of {n_cv} [min, max] pairs."
            )
        for idx, pair in enumerate(cv_bounds):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pair)
                or float(pair[0]) >= float(pair[1])
            ):
                raise ConfigError(
                    f"{section_name}.cv_bounds[{idx}]={pair!r} must be [min, max] with min < max."
                )

    for bkey in ("use_previous_cv_headers",):
        if bkey in cv_cfg and not isinstance(cv_cfg[bkey], bool):
            raise ConfigError(f"{section_name}.{bkey} must be a boolean.")
    return n_cv


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate structural invariants of the normalized V2 configuration."""
    system_cfg = cfg.get("system", {})
    if system_cfg:
        lammps_types = system_cfg.get("lammps_types")
        xyz_elements = system_cfg.get("xyz_elements")
        if lammps_types is not None and xyz_elements is not None:
            if len(lammps_types) != len(xyz_elements):
                raise ConfigError(
                    "system.lammps_types and system.xyz_elements must have the same length "
                    f"(got {len(lammps_types)} vs {len(xyz_elements)})."
                )

    profiles = cfg.get("cluster", {}).get("profiles", {})
    blocks = cfg.get("blocks", {})

    for block_name, block_cfg in blocks.items():
        if not isinstance(block_cfg, dict):
            raise ConfigError(f"blocks.{block_name} must be a mapping.")
        slurm_cfg = block_cfg.get("slurm", {})
        if not isinstance(slurm_cfg, dict):
            raise ConfigError(f"blocks.{block_name}.slurm must be a mapping.")
        profile_name = slurm_cfg.get("profile")
        if profile_name and profile_name not in profiles:
            raise ConfigError(
                f"blocks.{block_name}.slurm.profile='{profile_name}' does not exist in cluster.profiles "
                f"(available: {', '.join(sorted(profiles))})."
            )

    mace_unc_cfg = blocks.get("mace_uncertainty")
    if mace_unc_cfg:
        dtype_val = str(mace_unc_cfg.get("default_dtype", "float64")).strip()
        if dtype_val not in ("float64", "float32"):
            raise ConfigError(
                f"blocks.mace_uncertainty.default_dtype='{dtype_val}' is invalid "
                "(expected 'float64' or 'float32')."
            )
        enable_cueq_val = mace_unc_cfg.get("enable_cueq", False)
        if not isinstance(enable_cueq_val, bool):
            raise ConfigError(
                f"blocks.mace_uncertainty.enable_cueq={enable_cueq_val!r} must be a boolean."
            )
        if "stride" in mace_unc_cfg:
            stride_val = mace_unc_cfg["stride"]
            if (
                isinstance(stride_val, bool)
                or not isinstance(stride_val, int)
                or stride_val < 1
            ):
                raise ConfigError(
                    f"blocks.mace_uncertainty.stride={stride_val!r} must be an integer >= 1."
                )
        t_min = mace_unc_cfg.get("threshold")
        t_max = mace_unc_cfg.get("threshold_max")
        if (
            t_min is not None
            and t_max is not None
            and not isinstance(t_min, bool)
            and not isinstance(t_max, bool)
            and float(t_min) > float(t_max)
        ):
            raise ConfigError(
                f"blocks.mace_uncertainty.threshold ({t_min}) cannot exceed threshold_max ({t_max})."
            )

    soap_cfg = blocks.get("soap_filter")
    if soap_cfg:
        sel_mode = str(soap_cfg.get("selection_mode", "threshold")).strip().lower()
        if sel_mode not in ("threshold", "fps"):
            raise ConfigError(
                f"blocks.soap_filter.selection_mode='{sel_mode}' is invalid "
                "(expected 'threshold' or 'fps')."
            )
        target_n = soap_cfg.get("target_n_structures")
        if sel_mode == "fps":
            if (
                isinstance(target_n, bool)
                or not isinstance(target_n, int)
                or target_n < 1
            ):
                raise ConfigError(
                    f"blocks.soap_filter.target_n_structures={target_n!r} must be an integer >= 1 "
                    "when selection_mode='fps'."
                )
        n_jobs_val = soap_cfg.get("n_jobs", "auto")
        if n_jobs_val is not None and str(n_jobs_val).strip().lower() != "auto":
            if (
                isinstance(n_jobs_val, bool)
                or not isinstance(n_jobs_val, int)
                or (n_jobs_val < 1 and n_jobs_val != -1)
            ):
                raise ConfigError(
                    f"blocks.soap_filter.n_jobs={n_jobs_val!r} must be 'auto', -1, or an integer >= 1."
                )
        if "box_size" in soap_cfg:
            bs = soap_cfg["box_size"]
            if bs is not None and str(bs).strip().lower() != "from_file":
                valid_3x3 = (
                    isinstance(bs, (list, tuple))
                    and len(bs) == 3
                    and all(
                        isinstance(row, (list, tuple))
                        and len(row) == 3
                        and all(
                            not isinstance(v, bool) and isinstance(v, (int, float))
                            for v in row
                        )
                        for row in bs
                    )
                )
                if not valid_3x3:
                    raise ConfigError(
                        f"blocks.soap_filter.box_size={bs!r} must be 'from_file', null, or a 3x3 numeric matrix."
                    )

    cp2k_reftraj_cfg = blocks.get("cp2k_reftraj")
    if cp2k_reftraj_cfg:
        n_chunks = cp2k_reftraj_cfg.get("n_chunks", 1)
        if isinstance(n_chunks, bool) or not isinstance(n_chunks, int) or n_chunks < 1:
            raise ConfigError(
                f"blocks.cp2k_reftraj.n_chunks={n_chunks!r} must be an integer >= 1."
            )
        max_fpc = cp2k_reftraj_cfg.get("max_frames_per_chunk")
        if max_fpc is not None and (
            isinstance(max_fpc, bool) or not isinstance(max_fpc, int) or max_fpc < 1
        ):
            raise ConfigError(
                f"blocks.cp2k_reftraj.max_frames_per_chunk={max_fpc!r} must be null or an integer >= 1."
            )
        for bool_k in ("reorder_by_orig_frame_index", "auto_resubmit_on_timeout"):
            if bool_k in cp2k_reftraj_cfg and not isinstance(cp2k_reftraj_cfg[bool_k], bool):
                raise ConfigError(f"blocks.cp2k_reftraj.{bool_k} must be a boolean.")
        wsig = cp2k_reftraj_cfg.get("walltime_signal_sec", 300)
        if isinstance(wsig, bool) or not isinstance(wsig, int) or wsig < 30:
            raise ConfigError(
                f"blocks.cp2k_reftraj.walltime_signal_sec={wsig!r} must be an integer >= 30."
            )
        mres = cp2k_reftraj_cfg.get("max_walltime_resubmits", 3)
        if isinstance(mres, bool) or not isinstance(mres, int) or mres < 0:
            raise ConfigError(
                f"blocks.cp2k_reftraj.max_walltime_resubmits={mres!r} must be an integer >= 0."
            )

    cp2k_to_ase_cfg = blocks.get("cp2k_to_ase")
    if cp2k_to_ase_cfg and "allow_partial_chunks" in cp2k_to_ase_cfg:
        if not isinstance(cp2k_to_ase_cfg["allow_partial_chunks"], bool):
            raise ConfigError("blocks.cp2k_to_ase.allow_partial_chunks must be a boolean.")
    if cp2k_to_ase_cfg and "outlier_filter" in cp2k_to_ase_cfg:
        of_cfg = cp2k_to_ase_cfg["outlier_filter"]
        if not isinstance(of_cfg, dict):
            raise ConfigError("blocks.cp2k_to_ase.outlier_filter must be a mapping.")
        method = str(of_cfg.get("method", "mad")).lower()
        if method not in ("mad", "std"):
            raise ConfigError(
                f"blocks.cp2k_to_ase.outlier_filter.method='{method}' is invalid "
                "(expected 'mad' or 'std')."
            )
        k_val = of_cfg.get("k", 3.0)
        if isinstance(k_val, bool) or not isinstance(k_val, (int, float)) or float(k_val) <= 0:
            raise ConfigError(
                f"blocks.cp2k_to_ase.outlier_filter.k={k_val!r} must be a positive number."
            )
        energy_mode = str(of_cfg.get("energy_mode", "energy_per_atom"))
        if energy_mode not in ("energy_per_atom", "formation_energy_per_atom"):
            raise ConfigError(
                f"blocks.cp2k_to_ase.outlier_filter.energy_mode='{energy_mode}' is invalid "
                "(expected 'energy_per_atom' or 'formation_energy_per_atom')."
            )
        max_force = of_cfg.get("max_force_threshold")
        if max_force is not None and (
            isinstance(max_force, bool)
            or not isinstance(max_force, (int, float))
            or float(max_force) <= 0
        ):
            raise ConfigError(
                f"blocks.cp2k_to_ase.outlier_filter.max_force_threshold={max_force!r} "
                "must be null or a positive number."
            )
        mad_ref_mode = str(of_cfg.get("mad_reference_mode", "batch_only")).strip().lower()
        if mad_ref_mode not in ("batch_only", "reference_pool"):
            raise ConfigError(
                f"blocks.cp2k_to_ase.outlier_filter.mad_reference_mode='{mad_ref_mode}' is invalid "
                "(expected 'batch_only' or 'reference_pool')."
            )
        ref_ds = of_cfg.get("reference_dataset_file")
        if ref_ds is not None and (not isinstance(ref_ds, str) or not ref_ds.strip()):
            raise ConfigError(
                "blocks.cp2k_to_ase.outlier_filter.reference_dataset_file must be null or a non-empty string."
            )
        if "append_reference_after_filter" in of_cfg and not isinstance(
            of_cfg["append_reference_after_filter"], bool
        ):
            raise ConfigError(
                "blocks.cp2k_to_ase.outlier_filter.append_reference_after_filter must be a boolean."
            )

    mace_cfg = blocks.get("mace_training")
    if mace_cfg and "runs" in mace_cfg:
        runs = mace_cfg["runs"]
        if not isinstance(runs, list) or not runs:
            raise ConfigError("blocks.mace_training.runs must be a non-empty list.")
        for idx, run in enumerate(runs):
            if not isinstance(run, dict):
                raise ConfigError(f"blocks.mace_training.runs[{idx}] must be a mapping.")
            for required_key in ("id", "name", "seed"):
                if required_key not in run:
                    raise ConfigError(
                        f"blocks.mace_training.runs[{idx}] is missing required key '{required_key}'."
                    )

    mae_cfg = blocks.get("mae_eval")
    if mae_cfg:
        ts_cfg = mae_cfg.get("test_set", {})
        if not isinstance(ts_cfg, dict):
            raise ConfigError("blocks.mae_eval.test_set must be a mapping.")
        ts_mode = str(ts_cfg.get("mode", "existing")).strip()
        if ts_mode not in ("existing", "generate_test_set"):
            raise ConfigError(
                f"blocks.mae_eval.test_set.mode='{ts_mode}' is invalid "
                "(expected 'existing' or 'generate_test_set')."
            )
        if ts_mode == "generate_test_set":
            n_struct = ts_cfg.get("n_structures")
            if isinstance(n_struct, bool) or not isinstance(n_struct, int) or n_struct <= 0:
                raise ConfigError(
                    f"blocks.mae_eval.test_set.n_structures={n_struct!r} must be a positive integer."
                )
        models = mae_cfg.get("models")
        if not isinstance(models, list) or not models:
            raise ConfigError("blocks.mae_eval.models must be a non-empty list.")
        for idx, entry in enumerate(models):
            if not isinstance(entry, dict):
                raise ConfigError(f"blocks.mae_eval.models[{idx}] must be a mapping.")
            for req in ("label", "path"):
                val = entry.get(req)
                if not isinstance(val, str) or not val.strip():
                    raise ConfigError(
                        f"blocks.mae_eval.models[{idx}].{req} must be a non-empty string."
                    )

        eval_args = mae_cfg.get("eval_args", {})
        if not isinstance(eval_args, dict):
            raise ConfigError("blocks.mae_eval.eval_args must be a mapping.")
        ev_dtype = str(eval_args.get("default_dtype", "float64")).strip()
        if ev_dtype not in ("float64", "float32"):
            raise ConfigError(
                f"blocks.mae_eval.eval_args.default_dtype='{ev_dtype}' is invalid "
                "(expected 'float64' or 'float32')."
            )
        ev_bs = eval_args.get("batch_size", 10)
        if isinstance(ev_bs, bool) or not isinstance(ev_bs, int) or ev_bs <= 0:
            raise ConfigError(
                f"blocks.mae_eval.eval_args.batch_size={ev_bs!r} must be a positive integer."
            )

        analysis_cfg = mae_cfg.get("analysis", {})
        if not isinstance(analysis_cfg, dict):
            raise ConfigError("blocks.mae_eval.analysis must be a mapping.")
        align = str(analysis_cfg.get("energy_alignment", "mean_shift")).strip()
        if align not in ("mean_shift", "none"):
            raise ConfigError(
                f"blocks.mae_eval.analysis.energy_alignment='{align}' is invalid "
                "(expected 'mean_shift' or 'none')."
            )
        n_worst = analysis_cfg.get("n_worst", 10)
        if isinstance(n_worst, bool) or not isinstance(n_worst, int) or n_worst < 0:
            raise ConfigError(
                f"blocks.mae_eval.analysis.n_worst={n_worst!r} must be a non-negative integer."
            )

    me_cfg = blocks.get("model_export")
    if me_cfg:
        formats = me_cfg.get("formats")
        if not isinstance(formats, list) or not formats:
            raise ConfigError("blocks.model_export.formats must be a non-empty list.")
        for fmt in formats:
            if str(fmt).strip() not in ("lammps_pt", "symmetrix", "turbomace"):
                raise ConfigError(
                    f"blocks.model_export.formats contains invalid format '{fmt}' "
                    "(expected 'lammps_pt', 'symmetrix', or 'turbomace')."
                )

        me_models = me_cfg.get("models")
        if not isinstance(me_models, list) or not me_models:
            raise ConfigError("blocks.model_export.models must be a non-empty list.")
        for idx, entry in enumerate(me_models):
            if not isinstance(entry, dict):
                raise ConfigError(f"blocks.model_export.models[{idx}] must be a mapping.")
            for req in ("path", "label"):
                val = entry.get(req)
                if not isinstance(val, str) or not val.strip():
                    raise ConfigError(
                        f"blocks.model_export.models[{idx}].{req} must be a non-empty string."
                    )

        lmp_pt = me_cfg.get("lammps_pt", {})
        if not isinstance(lmp_pt, dict):
            raise ConfigError("blocks.model_export.lammps_pt must be a mapping.")
        pt_dtype = str(lmp_pt.get("dtype", "float64")).strip()
        if pt_dtype not in ("float64", "float32"):
            raise ConfigError(
                f"blocks.model_export.lammps_pt.dtype='{pt_dtype}' is invalid "
                "(expected 'float64' or 'float32')."
            )
        for bool_k in ("convert_cueq_to_e3nn", "verify_reload"):
            if bool_k in lmp_pt and not isinstance(lmp_pt[bool_k], bool):
                raise ConfigError(
                    f"blocks.model_export.lammps_pt.{bool_k} must be a boolean."
                )

        sym_cfg = me_cfg.get("symmetrix", {})
        if not isinstance(sym_cfg, dict):
            raise ConfigError("blocks.model_export.symmetrix must be a mapping.")
        exe = sym_cfg.get("executable", "symmetrix_extract_mace")
        if not isinstance(exe, str) or not exe.strip():
            raise ConfigError("blocks.model_export.symmetrix.executable must be a non-empty string.")
        an = sym_cfg.get("atomic_numbers", "auto")
        if an is not None and not (isinstance(an, str) and an.strip().lower() == "auto"):
            if not isinstance(an, list) or not an or any(
                isinstance(z, bool) or not isinstance(z, int) or not (1 <= z <= 118)
                for z in an
            ):
                raise ConfigError(
                    f"blocks.model_export.symmetrix.atomic_numbers={an!r} must be 'auto' "
                    "or a non-empty list of atomic numbers in 1..118."
                )
        extra_args = sym_cfg.get("extra_args", [])
        if not isinstance(extra_args, list) or any(not isinstance(a, str) for a in extra_args):
            raise ConfigError("blocks.model_export.symmetrix.extra_args must be a list of strings.")

        tm_cfg = me_cfg.get("turbomace", {})
        if not isinstance(tm_cfg, dict):
            raise ConfigError("blocks.model_export.turbomace must be a mapping.")
        tm_suffix = tm_cfg.get("output_suffix", ".tmace")
        if not isinstance(tm_suffix, str) or not tm_suffix.strip():
            raise ConfigError(
                "blocks.model_export.turbomace.output_suffix must be a non-empty string."
            )
        tm_head = tm_cfg.get("head")
        if tm_head is not None and tm_head is not False and not isinstance(tm_head, str):
            raise ConfigError(
                f"blocks.model_export.turbomace.head={tm_head!r} must be null, false, or a string."
            )
        for bool_k in ("filter_elements", "factor_symcon"):
            if bool_k in tm_cfg and not isinstance(tm_cfg[bool_k], bool):
                raise ConfigError(
                    f"blocks.model_export.turbomace.{bool_k} must be a boolean."
                )
        tm_merge = tm_cfg.get("merge_symcon")
        if tm_merge is not None and str(tm_merge).strip() not in ("exact", "fp64"):
            raise ConfigError(
                f"blocks.model_export.turbomace.merge_symcon={tm_merge!r} is invalid "
                "(expected null, 'exact', or 'fp64')."
            )
        tm_extra = tm_cfg.get("extra_args", [])
        if not isinstance(tm_extra, list) or any(not isinstance(a, str) for a in tm_extra):
            raise ConfigError("blocks.model_export.turbomace.extra_args must be a list of strings.")
        tm_bin = tm_cfg.get("export_bin", "turbomace-export")
        if not isinstance(tm_bin, str) or not tm_bin.strip():
            raise ConfigError(
                "blocks.model_export.turbomace.export_bin must be a non-empty string."
            )

    cv_fill_cfg = blocks.get("colvar_fill")
    if cv_fill_cfg:
        _validate_cv_common_fields("blocks.colvar_fill", cv_fill_cfg)
        for bkey in ("enabled", "fallback_lowest_if_all_above_max", "write_pdb"):
            if bkey in cv_fill_cfg and not isinstance(cv_fill_cfg[bkey], bool):
                raise ConfigError(f"blocks.colvar_fill.{bkey} must be a boolean.")
        fpc = cv_fill_cfg.get("frames_per_cell", 1)
        if isinstance(fpc, bool) or not isinstance(fpc, int) or fpc < 1:
            raise ConfigError(
                f"blocks.colvar_fill.frames_per_cell={fpc!r} must be an integer >= 1."
            )
        max_add = cv_fill_cfg.get("max_added_frames")
        if max_add is not None and (
            isinstance(max_add, bool) or not isinstance(max_add, int) or max_add < 1
        ):
            raise ConfigError(
                f"blocks.colvar_fill.max_added_frames={max_add!r} must be null or an integer >= 1."
            )
        strat = str(cv_fill_cfg.get("strategy", "highest_safe_uncertainty")).strip()
        if strat not in ("highest_safe_uncertainty", "random"):
            raise ConfigError(
                f"blocks.colvar_fill.strategy='{strat}' is invalid "
                "(expected 'highest_safe_uncertainty' or 'random')."
            )
        max_u = cv_fill_cfg.get("max_uncertainty")
        if max_u is not None and (
            isinstance(max_u, bool) or not isinstance(max_u, (int, float)) or float(max_u) < 0.0
        ):
            raise ConfigError(
                f"blocks.colvar_fill.max_uncertainty={max_u!r} must be null or a non-negative number."
            )
        cf_seed = cv_fill_cfg.get("seed", 42)
        if isinstance(cf_seed, bool) or not isinstance(cf_seed, int):
            raise ConfigError(f"blocks.colvar_fill.seed={cf_seed!r} must be an integer.")
        for fname_key in ("out_combined_xyz", "out_added_xyz"):
            fval = cv_fill_cfg.get(fname_key)
            if not isinstance(fval, str) or not fval.strip():
                raise ConfigError(f"blocks.colvar_fill.{fname_key} must be a non-empty string.")

    cv_viz_cfg = blocks.get("colvar_viz")
    if cv_viz_cfg:
        n_cv = _validate_cv_common_fields("transversal.colvar_viz", cv_viz_cfg)

        viz_bins = cv_viz_cfg.get("viz_bins")
        if viz_bins is not None and (
            isinstance(viz_bins, bool) or not isinstance(viz_bins, int) or viz_bins < 1
        ):
            raise ConfigError(
                f"transversal.colvar_viz.viz_bins={viz_bins!r} must be null or an integer >= 1."
            )

        p_pairs = cv_viz_cfg.get("plot_pairs")
        if p_pairs is not None:
            if not isinstance(p_pairs, list) or not p_pairs:
                raise ConfigError("transversal.colvar_viz.plot_pairs must be null or a non-empty list.")
            for idx, pair in enumerate(p_pairs):
                if not isinstance(pair, list):
                    raise ConfigError(
                        f"transversal.colvar_viz.plot_pairs[{idx}]={pair!r} must be a list of indices."
                    )
                if n_cv == 1:
                    if pair != [0]:
                        raise ConfigError(
                            f"transversal.colvar_viz.plot_pairs[{idx}]={pair!r} invalid for 1D CV (expected [0])."
                        )
                else:
                    if (
                        len(pair) != 2
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
                        or not (0 <= pair[0] < n_cv and 0 <= pair[1] < n_cv)
                        or pair[0] == pair[1]
                    ):
                        raise ConfigError(
                            f"transversal.colvar_viz.plot_pairs[{idx}]={pair!r} must be [i, j] with distinct indices in 0..{n_cv - 1}."
                        )

        st_cfg = cv_viz_cfg.get("stratified_test", {})
        if not isinstance(st_cfg, dict):
            raise ConfigError("transversal.colvar_viz.stratified_test must be a mapping.")
        for bkey in ("enabled", "write_pdb"):
            if bkey in st_cfg and not isinstance(st_cfg[bkey], bool):
                raise ConfigError(f"transversal.colvar_viz.stratified_test.{bkey} must be a boolean.")
        st_n = st_cfg.get("n_frames", 50)
        if isinstance(st_n, bool) or not isinstance(st_n, int) or st_n < 1:
            raise ConfigError(
                f"transversal.colvar_viz.stratified_test.n_frames={st_n!r} must be an integer >= 1."
            )
        st_seed = st_cfg.get("seed", 42)
        if isinstance(st_seed, bool) or not isinstance(st_seed, int):
            raise ConfigError(
                f"transversal.colvar_viz.stratified_test.seed={st_seed!r} must be an integer."
            )
        st_out = st_cfg.get("out_filename", "cv_stratified_test.xyz")
        if not isinstance(st_out, str) or not st_out.strip():
            raise ConfigError(
                "transversal.colvar_viz.stratified_test.out_filename must be a non-empty string."
            )

    cv_ref_cfg = blocks.get("colvar_refine")
    if cv_ref_cfg:
        _validate_cv_common_fields("transversal.colvar_refine", cv_ref_cfg)
        for bkey in ("fallback_lowest_if_all_above_max", "write_pdb", "auto_submit"):
            if bkey in cv_ref_cfg and not isinstance(cv_ref_cfg[bkey], bool):
                raise ConfigError(f"transversal.colvar_refine.{bkey} must be a boolean.")
        comb_mode = str(cv_ref_cfg.get("combine_mode", "or")).strip().lower()
        if comb_mode not in ("or", "and"):
            raise ConfigError(
                f"transversal.colvar_refine.combine_mode='{comb_mode}' is invalid "
                "(expected 'or' or 'and')."
            )
        mae_mode = str(cv_ref_cfg.get("mae_threshold_mode", "relative_mae")).strip().lower()
        if mae_mode not in ("relative_mae", "mad", "absolute"):
            raise ConfigError(
                f"transversal.colvar_refine.mae_threshold_mode='{mae_mode}' is invalid "
                "(expected 'relative_mae', 'mad', or 'absolute')."
            )
        for pkey in ("mae_relative_factor", "mae_mad_k"):
            pval = cv_ref_cfg.get(pkey)
            if isinstance(pval, bool) or not isinstance(pval, (int, float)) or float(pval) <= 0.0:
                raise ConfigError(
                    f"transversal.colvar_refine.{pkey}={pval!r} must be a positive number."
                )
        for nnkey in ("mae_f_floor", "mae_e_floor", "min_mae_f", "min_mae_e", "qbc_min", "qbc_max"):
            v = cv_ref_cfg.get(nnkey)
            if v is not None and (
                isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) < 0.0
            ):
                raise ConfigError(
                    f"transversal.colvar_refine.{nnkey}={v!r} must be null or a non-negative number."
                )
        if (
            cv_ref_cfg.get("qbc_min") is not None
            and cv_ref_cfg.get("qbc_max") is not None
            and float(cv_ref_cfg["qbc_min"]) > float(cv_ref_cfg["qbc_max"])
        ):
            raise ConfigError("transversal.colvar_refine.qbc_min cannot exceed qbc_max.")
        nr = cv_ref_cfg.get("neighbor_radius", 0)
        if isinstance(nr, bool) or not isinstance(nr, int) or nr < 0:
            raise ConfigError(
                f"transversal.colvar_refine.neighbor_radius={nr!r} must be an integer >= 0."
            )
        fph = cv_ref_cfg.get("frames_per_hotspot_cell", 2)
        if isinstance(fph, bool) or not isinstance(fph, int) or fph < 1:
            raise ConfigError(
                f"transversal.colvar_refine.frames_per_hotspot_cell={fph!r} must be an integer >= 1."
            )
        ma_f = cv_ref_cfg.get("max_added_frames")
        if ma_f is not None and (isinstance(ma_f, bool) or not isinstance(ma_f, int) or ma_f < 1):
            raise ConfigError(
                f"transversal.colvar_refine.max_added_frames={ma_f!r} must be null or an integer >= 1."
            )
        r_strat = str(cv_ref_cfg.get("strategy", "highest_safe_uncertainty")).strip()
        if r_strat not in ("highest_safe_uncertainty", "random"):
            raise ConfigError(
                f"transversal.colvar_refine.strategy='{r_strat}' is invalid "
                "(expected 'highest_safe_uncertainty' or 'random')."
            )
        r_seed = cv_ref_cfg.get("seed", 42)
        if isinstance(r_seed, bool) or not isinstance(r_seed, int):
            raise ConfigError(f"transversal.colvar_refine.seed={r_seed!r} must be an integer.")


def resolve_env_activate(
    cluster_cfg: dict[str, Any],
    block_slurm_cfg: dict[str, Any] | None = None,
) -> str:
    """Resolve virtual environment activate script path ('auto' -> <sys.prefix>/bin/activate)."""
    override = (block_slurm_cfg or {}).get("env_activate")
    value = override if override is not None else cluster_cfg.get("env_activate", "auto")
    if str(value).strip().lower() == "auto":
        return to_posix_path(f"{sys.prefix}/bin/activate")
    return to_posix_path(str(value))


def resolve_python_bin(
    cluster_cfg: dict[str, Any],
    block_cfg: dict[str, Any] | None = None,
) -> str:
    """Resolve Python executable path ('auto' -> sys.executable)."""
    block_slurm = (block_cfg or {}).get("slurm", {})
    override = block_slurm.get("python_bin") or (block_cfg or {}).get("python_bin")
    value = override if override is not None else cluster_cfg.get("python_bin", "auto")
    if str(value).strip().lower() == "auto":
        return to_posix_path(sys.executable)
    return to_posix_path(str(value))


def resolve_mace_script(
    cluster_cfg: dict[str, Any],
    block_cfg: dict[str, Any] | None = None,
) -> str:
    """Resolve MACE run_train.py path ('auto' -> importlib spec or <sys.prefix>/MACE/...)."""
    block_slurm = (block_cfg or {}).get("slurm", {})
    override = block_slurm.get("mace_script") or (block_cfg or {}).get("mace_script")
    value = override if override is not None else cluster_cfg.get("mace_script", "auto")
    if str(value).strip().lower() == "auto":
        try:
            spec = importlib.util.find_spec("mace.cli.run_train")
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None and spec.origin:
            return to_posix_path(spec.origin)
        return to_posix_path(f"{sys.prefix}/MACE/mace/mace/cli/run_train.py")
    return to_posix_path(str(value))


def resolve_mace_eval_script(
    cluster_cfg: dict[str, Any],
    block_cfg: dict[str, Any] | None = None,
) -> str:
    """Resolve MACE eval_configs.py path ('auto' -> importlib spec or <sys.prefix>/MACE/...)."""
    block_slurm = (block_cfg or {}).get("slurm", {})
    override = block_slurm.get("mace_eval_script") or (block_cfg or {}).get("mace_eval_script")
    value = override if override is not None else cluster_cfg.get("mace_eval_script", "auto")
    if str(value).strip().lower() == "auto":
        try:
            spec = importlib.util.find_spec("mace.cli.eval_configs")
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None and spec.origin:
            return to_posix_path(spec.origin)
        return to_posix_path(f"{sys.prefix}/MACE/mace/mace/cli/eval_configs.py")
    return to_posix_path(str(value))


def resolve_nvrtc_cache_dir(
    cluster_cfg: dict[str, Any],
    block_cfg: dict[str, Any] | None = None,
) -> str:
    """Resolve persistent NVRTC cache directory for cuEquivariance."""
    block_slurm = (block_cfg or {}).get("slurm", {})
    override = block_slurm.get("nvrtc_cache_dir") or (block_cfg or {}).get("nvrtc_cache_dir")
    value = (
        override
        if override is not None
        else cluster_cfg.get("nvrtc_cache_dir", "${HOME}/.cache/cueq_nvrtc")
    )
    return to_posix_path(str(value))


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def resolve_slurm_config(cfg: dict[str, Any], block_name: str) -> dict[str, Any]:
    """Merge cluster profile defaults, block SLURM overrides, modules, and resolved env paths."""
    cluster_cfg = cfg.get("cluster", {})
    profiles = cluster_cfg.get("profiles", {})
    block_cfg = cfg.get("blocks", {}).get(block_name, {})
    block_slurm = copy.deepcopy(block_cfg.get("slurm", {}))

    profile_name = block_slurm.pop("profile", None)
    base_profile: dict[str, Any] = {}
    if profile_name:
        if profile_name not in profiles:
            raise ConfigError(
                f"Unknown SLURM profile '{profile_name}' referenced by block '{block_name}'."
            )
        base_profile = copy.deepcopy(profiles[profile_name])

    extra_modules = list(block_slurm.pop("extra_modules", []))
    base_modules = list(base_profile.get("modules", []))
    if "modules" in block_slurm:
        merged_modules = _dedupe_preserve_order(list(block_slurm.pop("modules")) + extra_modules)
    else:
        merged_modules = _dedupe_preserve_order(base_modules + extra_modules)

    resolved: dict[str, Any] = {**base_profile, **block_slurm}
    resolved["profile"] = profile_name
    resolved["modules"] = merged_modules

    # Mail notification resolution
    mail_enabled = resolved.pop("mail", None)
    if mail_enabled:
        resolved.setdefault("mail_user", cluster_cfg.get("mail_user"))
        resolved.setdefault("mail_type", cluster_cfg.get("mail_type"))
    elif mail_enabled is False:
        resolved.pop("mail_user", None)
        resolved.pop("mail_type", None)

    resolved["env_activate"] = resolve_env_activate(cluster_cfg, block_cfg.get("slurm"))
    resolved["python_bin"] = resolve_python_bin(cluster_cfg, block_cfg)
    resolved["mace_script"] = resolve_mace_script(cluster_cfg, block_cfg)
    resolved["mace_eval_script"] = resolve_mace_eval_script(cluster_cfg, block_cfg)
    resolved["nvrtc_cache_dir"] = resolve_nvrtc_cache_dir(cluster_cfg, block_cfg)
    return resolved


def get_block_config(cfg: dict[str, Any], block_name: str) -> dict[str, Any]:
    """Return the block configuration dictionary for block_name (empty dict if absent)."""
    return copy.deepcopy(cfg.get("blocks", {}).get(block_name, {}))
