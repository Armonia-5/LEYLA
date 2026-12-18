"""Tests for block registry, CLI listing, valid/invalid jumps, and upstream checks."""

from __future__ import annotations

from pathlib import Path
import pytest

from leyla.cli import main as cli_main
from leyla.core.config import load_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import ContractValidationError, get_default_registry


def test_leyla_list_outputs_all_eight_blocks(capsys):
    exit_code = cli_main(["list"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    for name in (
        "lammps_to_xyz",
        "mace_uncertainty",
        "soap_filter",
        "cp2k_reftraj",
        "cp2k_to_ase",
        "mace_training",
        "model_selection",
        "model_export",
    ):
        assert name in captured
    assert "MAIN PIPELINE BLOCKS:" in captured
    assert "TRANSVERSAL BLOCKS:" in captured


@pytest.mark.parametrize(
    "sequence",
    [
        ["lammps_to_xyz", "soap_filter"],
        ["lammps_to_xyz", "cp2k_reftraj"],
        ["mace_uncertainty", "cp2k_reftraj"],
        ["model_selection", "model_export"],
        ["lammps_to_xyz", "mace_uncertainty", "soap_filter", "cp2k_reftraj", "cp2k_to_ase", "mace_training", "model_selection", "model_export"],
    ],
)
def test_valid_block_skips_pass_contract_validation(sequence):
    registry = get_default_registry()
    registry.validate_sequence(sequence)


@pytest.mark.parametrize(
    "sequence,expected_missing",
    [
        (["soap_filter", "mace_training"], "labeled_extxyz"),
        (["cp2k_reftraj", "mace_training"], "labeled_extxyz"),
        (["lammps_to_xyz", "cp2k_to_ase"], "cp2k_outputs"),
    ],
)
def test_invalid_block_jumps_raise_clear_contract_error(sequence, expected_missing):
    registry = get_default_registry()
    with pytest.raises(ContractValidationError) as exc_info:
        registry.validate_sequence(sequence)
    assert expected_missing in str(exc_info.value)


def test_mid_pipeline_start_checks_missing_upstream_files(tmp_path: Path, make_v2_config):
    cfg_path, _ = make_v2_config()
    cfg = load_config(cfg_path)
    registry = get_default_registry()
    orch = PipelineOrchestrator(
        registry=registry,
        config=cfg,
        root_dir=tmp_path,
        config_path=cfg_path,
        dry_run=False,
    )

    with pytest.raises(FileNotFoundError, match="02_MACE_CALCULATOR"):
        orch.run(["soap_filter"])
