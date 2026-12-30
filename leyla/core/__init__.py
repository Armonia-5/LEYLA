"""Core infrastructure for configuration, SLURM rendering, registry, and orchestration."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ConfigError": ("leyla.core.config", "ConfigError"),
    "DEFAULT_CLUSTER_PROFILES": ("leyla.core.config", "DEFAULT_CLUSTER_PROFILES"),
    "V1_TO_V2_BLOCK_MAP": ("leyla.core.config", "V1_TO_V2_BLOCK_MAP"),
    "load_config": ("leyla.core.config", "load_config"),
    "resolve_env_activate": ("leyla.core.config", "resolve_env_activate"),
    "resolve_mace_eval_script": ("leyla.core.config", "resolve_mace_eval_script"),
    "resolve_mace_script": ("leyla.core.config", "resolve_mace_script"),
    "resolve_nvrtc_cache_dir": ("leyla.core.config", "resolve_nvrtc_cache_dir"),
    "resolve_python_bin": ("leyla.core.config", "resolve_python_bin"),
    "resolve_slurm_config": ("leyla.core.config", "resolve_slurm_config"),
    "validate_config": ("leyla.core.config", "validate_config"),
    "PipelineOrchestrator": ("leyla.core.orchestrator", "PipelineOrchestrator"),
    "BlockRegistry": ("leyla.core.registry", "BlockRegistry"),
    "ContractValidationError": ("leyla.core.registry", "ContractValidationError"),
    "MAIN_PIPELINE_ORDER": ("leyla.core.registry", "MAIN_PIPELINE_ORDER"),
    "get_default_registry": ("leyla.core.registry", "get_default_registry"),
    "SlurmRunner": ("leyla.core.slurm", "SlurmRunner"),
    "render_module_loads": ("leyla.core.slurm", "render_module_loads"),
    "render_sbatch_headers": ("leyla.core.slurm", "render_sbatch_headers"),
    "render_slurm_script": ("leyla.core.slurm", "render_slurm_script"),
    "write_slurm_script": ("leyla.core.slurm", "write_slurm_script"),
    "run_preflight_checks": ("leyla.core.checker", "run_preflight_checks"),
    "format_check_report": ("leyla.core.checker", "format_check_report"),
    "collect_monitor_snapshot": ("leyla.core.monitor", "collect_monitor_snapshot"),
    "format_monitor_report": ("leyla.core.monitor", "format_monitor_report"),
    "build_frame_funnel": ("leyla.core.state", "build_frame_funnel"),
    "collect_status_report": ("leyla.core.state", "collect_status_report"),
    "compute_file_sha256": ("leyla.core.state", "compute_file_sha256"),
    "format_status_report": ("leyla.core.state", "format_status_report"),
    "load_state": ("leyla.core.state", "load_state"),
    "record_block_execution": ("leyla.core.state", "record_block_execution"),
    "record_clean_event": ("leyla.core.state", "record_clean_event"),
    "save_state_atomic": ("leyla.core.state", "save_state_atomic"),
    "CLEAN_GROUP_ORDER": ("leyla.core.cleaner", "CLEAN_GROUP_ORDER"),
    "build_clean_plan": ("leyla.core.cleaner", "build_clean_plan"),
    "execute_clean_plan": ("leyla.core.cleaner", "execute_clean_plan"),
    "format_clean_report": ("leyla.core.cleaner", "format_clean_report"),
    "is_hard_protected": ("leyla.core.cleaner", "is_hard_protected"),
    "validate_clean_options": ("leyla.core.cleaner", "validate_clean_options"),
    "annotate_cv_headers": ("leyla.core.colvar", "annotate_cv_headers"),
    "build_frame_to_row_lookup": ("leyla.core.colvar", "build_frame_to_row_lookup"),
    "build_nd_grid": ("leyla.core.colvar", "build_nd_grid"),
    "check_header_cv_compatibility": ("leyla.core.colvar", "check_header_cv_compatibility"),
    "compute_cv_space_id": ("leyla.core.colvar", "compute_cv_space_id"),
    "compute_mae_threshold": ("leyla.core.colvar", "compute_mae_threshold"),
    "expand_neighbor_cells": ("leyla.core.colvar", "expand_neighbor_cells"),
    "extract_cv_matrix": ("leyla.core.colvar", "extract_cv_matrix"),
    "extract_header_cv_vector": ("leyla.core.colvar", "extract_header_cv_vector"),
    "map_frames_to_colvar": ("leyla.core.colvar", "map_frames_to_colvar"),
    "parse_colvar_file": ("leyla.core.colvar", "parse_colvar_file"),
    "read_xyz_frame_headers": ("leyla.core.colvar", "read_xyz_frame_headers"),
    "resolve_cv_columns": ("leyla.core.colvar", "resolve_cv_columns"),
    "sample_stratified_frames": ("leyla.core.colvar", "sample_stratified_frames"),
    "select_colvar_fill_frames": ("leyla.core.colvar", "select_colvar_fill_frames"),
    "select_colvar_refine_frames": ("leyla.core.colvar", "select_colvar_refine_frames"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module 'leyla.core' has no attribute {name!r}")
