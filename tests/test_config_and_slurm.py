"""Unit tests for YAML configuration loading, SLURM profile inheritance, and rendering."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest
import yaml

from leyla.core.config import (
    ConfigError,
    load_config,
    resolve_env_activate,
    resolve_mace_script,
    resolve_python_bin,
    resolve_slurm_config,
)
from leyla.core.slurm import render_slurm_script, write_slurm_script


def test_v2_config_and_profile_overrides(make_v2_config):
    cfg_path, _ = make_v2_config()
    cfg = load_config(cfg_path)

    slurm_reftraj = resolve_slurm_config(cfg, "cp2k_reftraj")
    assert slurm_reftraj["partition"] == "dcgp_usr_prod"
    assert slurm_reftraj["ntasks"] == 112
    assert slurm_reftraj["cpus_per_task"] == 1
    assert slurm_reftraj["mail_user"] == "user@example.org"
    assert slurm_reftraj["mail_type"] == "END,FAIL"

    slurm_mace = resolve_slurm_config(cfg, "mace_uncertainty")
    assert slurm_mace["partition"] == "boost_usr_prod"
    assert slurm_mace["nodes"] == 2
    assert slurm_mace["ntasks"] == 2
    assert "cuda/12.6" in slurm_mace["modules"]


def test_v1_legacy_config_compatibility():
    v1_path = (
        Path(__file__).resolve().parents[1]
        / "archive"
        / "v1_legacy"
        / "leyla_config_v1.yaml"
    )
    cfg = load_config(v1_path)
    assert "cluster" in cfg and "blocks" in cfg
    for expected in (
        "lammps_to_xyz",
        "mace_uncertainty",
        "soap_filter",
        "cp2k_reftraj",
        "cp2k_to_ase",
        "mace_training",
        "model_selection",
    ):
        assert expected in cfg["blocks"]

    mace_slurm = resolve_slurm_config(cfg, "mace_training")
    assert mace_slurm["env_activate"].endswith("/LEYLA_OPT/bin/activate")
    assert mace_slurm["python_bin"].endswith("/LEYLA_OPT/bin/python")


def test_unknown_profile_raises_config_error(tmp_path: Path):
    bad_cfg = {
        "cluster": {"profiles": {"cpu_dcgp": {"partition": "dcgp_usr_prod"}}},
        "blocks": {"lammps_to_xyz": {"slurm": {"profile": "missing_profile"}}},
    }
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")

    with pytest.raises(ConfigError, match="missing_profile"):
        load_config(cfg_path)


def test_auto_environment_resolution_and_overrides():
    cluster_auto = {
        "env_activate": "auto",
        "python_bin": "auto",
        "mace_script": "auto",
    }
    env_act = resolve_env_activate(cluster_auto)
    py_bin = resolve_python_bin(cluster_auto)
    mace_scr = resolve_mace_script(cluster_auto)

    assert env_act == f"{sys.prefix.replace(chr(92), '/')}/bin/activate"
    assert py_bin == sys.executable.replace("\\", "/")
    assert mace_scr.endswith("run_train.py")
    assert "\\" not in env_act and "\\" not in py_bin and "\\" not in mace_scr

    # Explicit overrides take precedence
    assert resolve_env_activate(cluster_auto, {"env_activate": "/custom/venv/bin/activate"}) == "/custom/venv/bin/activate"
    assert resolve_python_bin(cluster_auto, {"slurm": {"python_bin": "/custom/python"}}) == "/custom/python"
    assert resolve_mace_script(cluster_auto, {"mace_script": "/custom/run_train.py"}) == "/custom/run_train.py"


def test_rendered_slurm_script_uses_lf_and_posix(tmp_path: Path, make_v2_config):
    cfg_path, _ = make_v2_config()
    cfg = load_config(cfg_path)
    slurm_cfg = resolve_slurm_config(cfg, "soap_filter")

    content = render_slurm_script(
        slurm_cfg,
        "python -m leyla.blocks.soap_filter.worker --config leyla_config.yaml",
        extra_env={"OMP_NUM_THREADS": "$SLURM_CPUS_PER_TASK"},
    )
    out_file = write_slurm_script(tmp_path / "soap_myjob.sh", content)
    raw_bytes = out_file.read_bytes()

    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert text.startswith("#!/bin/bash\n")
    assert "#SBATCH --partition=dcgp_usr_prod" in text
    assert "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK" in text
    assert "\\" not in text
