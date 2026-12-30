"""End-to-end --dry-run tests verifying directory creation, SLURM rendering, and zero sbatch calls."""

from __future__ import annotations

from pathlib import Path
import subprocess

from leyla.cli import main as cli_main
from leyla.core.config import load_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import get_default_registry


def _write_dummy_xyz(path: Path, n_frames: int) -> None:
    lines = []
    for i in range(n_frames):
        lines.append("2")
        lines.append(f'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3')
        lines.append(f"Si 0.0 0.0 {float(i):.3f}")
        lines.append(f"O  1.0 1.0 {float(i):.3f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_end_to_end_dry_run_renders_all_artifacts_without_sbatch(
    tmp_path: Path,
    monkeypatch,
    make_v2_config,
):
    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError(f"subprocess.run must NOT be called in --dry-run: {args}")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    cfg_path, _ = make_v2_config(
        runs=[
            {"id": 1, "name": "seed_a", "seed": 101},
            {"id": 2, "name": "seed_b", "seed": 202},
        ]
    )

    # Seed dummy root input files so every step can inspect realistic inputs
    (tmp_path / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")
    (tmp_path / "m1.model").write_text("dummy", encoding="utf-8")
    (tmp_path / "m2.model").write_text("dummy", encoding="utf-8")
    (tmp_path / "mpa.model").write_text("dummy", encoding="utf-8")
    (tmp_path / "pt.xyz").write_text("dummy", encoding="utf-8")
    (tmp_path / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8")
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n&REFTRAJ\n  FIRST_SNAPSHOT 1\n  LAST_SNAPSHOT {{LAST_SNAPSHOT}}\n&END REFTRAJ\n",
        encoding="utf-8",
    )

    # Pre-populate 03_SOAP output and non-destructive markers in 04_REFTRAJ & 06_MACE_TRAINING
    soap_dir = tmp_path / "03_SOAP"
    soap_dir.mkdir(parents=True)
    _write_dummy_xyz(soap_dir / "selected_with_soap_final.extxyz", n_frames=5)

    existing_run2 = tmp_path / "04_REFTRAJ" / "run_2"
    existing_run2.mkdir(parents=True)
    (existing_run2 / "keep.txt").write_text("preserve me", encoding="utf-8")

    existing_ckpt_dir = tmp_path / "06_MACE_TRAINING" / "run_seed_101" / "checkpoints"
    existing_ckpt_dir.mkdir(parents=True)
    (existing_ckpt_dir / "dummy.ckpt").write_text("ckpt", encoding="utf-8")

    exit_code = cli_main(
        [
            "run",
            "--from",
            "lammps_to_xyz",
            "--to",
            "model_selection",
            "--config",
            str(cfg_path),
            "--root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert exit_code == 0

    for expected_dir in (
        "01_LAMMPS_TO_XYZ",
        "02_MACE_CALCULATOR",
        "03_SOAP",
        "04_REFTRAJ",
        "05_XYZ_TO_ASE",
        "06_MACE_TRAINING",
        "MODEL",
    ):
        assert (tmp_path / expected_dir).is_dir()

    # Verify MACE Uncertainty multi-task script preserves srun + --merge_only
    mace_calc_sh = (tmp_path / "02_MACE_CALCULATOR" / "mace_calculator_myjob.sh").read_text(encoding="utf-8")
    assert "srun " in mace_calc_sh
    assert "--merge_only" in mace_calc_sh

    # Verify LAST_SNAPSHOT injected from 5-frame SOAP trajectory
    rendered_inp = (tmp_path / "04_REFTRAJ" / "custom_reftraj.inp").read_text(encoding="utf-8")
    assert "LAST_SNAPSHOT 5" in rendered_inp
    assert "{{LAST_SNAPSHOT}}" not in rendered_inp

    # Verify reftraj resilience script content and clean module load (no venv activate)
    reftraj_sh = (tmp_path / "04_REFTRAJ" / "reftraj_myjob.sh").read_bytes()
    assert b"\r\n" not in reftraj_sh
    reftraj_text = reftraj_sh.decode("utf-8")
    assert "module load profile/chem-phys" in reftraj_text
    assert "module load cp2k/2024.1" in reftraj_text
    assert "activate" not in reftraj_text
    assert "source " not in reftraj_text
    assert "AUTO-RESUME CHECK" in reftraj_text
    assert "SCF run NOT converged" in reftraj_text
    assert "SYSTEM_CRASHES -ge 2" in reftraj_text

    # Verify non-destructive rerun preserved existing run_2 and checkpoint
    assert (existing_run2 / "keep.txt").read_text(encoding="utf-8") == "preserve me"
    assert (existing_ckpt_dir / "dummy.ckpt").read_text(encoding="utf-8") == "ckpt"

    # Verify arbitrary 2-seed MACE training scripts + auto-resume checkpoint check
    for idx, seed in ((1, 101), (2, 202)):
        sh_path = tmp_path / "06_MACE_TRAINING" / f"run_seed_{seed}" / f"training_{idx}_myjob.sh"
        assert sh_path.is_file()
        sh_bytes = sh_path.read_bytes()
        assert b"\r\n" not in sh_bytes
        sh_text = sh_bytes.decode("utf-8")
        assert "PHASE1_EXTRA_ARGS=()" in sh_text
        assert 'if [ -d "checkpoints" ]' in sh_text
        assert "CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR" in sh_text
        assert "Stopping optimization" in sh_text
        assert "--max_num_epochs=0" in sh_text


def test_mace_training_restart_latest_flags_and_no_duplication(tmp_path: Path, make_v2_config):
    (tmp_path / "mpa.model").write_text("dummy", encoding="utf-8")
    (tmp_path / "pt.xyz").write_text("dummy", encoding="utf-8")
    conv_dir = tmp_path / "05_XYZ_TO_ASE"
    conv_dir.mkdir(parents=True)
    (conv_dir / "all_data_active_learning.extxyz").write_text("2\n\nSi 0 0 0\nO 1 1 1\n", encoding="utf-8")

    # Case A: blocks.mace_training.restart_latest = false -> NO checkpoint auto-detect in Phase 1
    cfg_path_a, _ = make_v2_config(
        runs=[{"id": 1, "name": "s1", "seed": 1}],
        mace_extra={"restart_latest": False},
    )
    cfg_a = load_config(cfg_path_a)
    PipelineOrchestrator(get_default_registry(), cfg_a, tmp_path, cfg_path_a, dry_run=True).run(["mace_training"])
    sh_a = (tmp_path / "06_MACE_TRAINING" / "run_seed_1" / "training_1_myjob.sh").read_text(encoding="utf-8")
    assert "PHASE1_EXTRA_ARGS=()" in sh_a
    assert 'if [ -d "checkpoints" ]' not in sh_a
    phase1_section_a, phase2_section_a = sh_a.split('echo "Starting final phase', maxsplit=1)
    assert "--restart_latest" not in phase1_section_a
    assert "--max_num_epochs=0 \\\n    --restart_latest" in phase2_section_a
    cli_lines_a = "\n".join(ln for ln in sh_a.splitlines() if not ln.lstrip().startswith("echo "))
    assert cli_lines_a.count("--restart_latest") == 1  # only in Phase 2

    # Case B: common_args.restart_latest = True -> NOT duplicated in Phase 1 or Phase 2
    cfg_path_b, cfg_b = make_v2_config(runs=[{"id": 1, "name": "s1", "seed": 2}])
    cfg_b["blocks"]["mace_training"]["common_args"]["restart_latest"] = True
    cfg_path_b.write_text(__import__("yaml").safe_dump(cfg_b, sort_keys=False), encoding="utf-8")
    loaded_b = load_config(cfg_path_b)
    PipelineOrchestrator(get_default_registry(), loaded_b, tmp_path, cfg_path_b, dry_run=True).run(["mace_training"])
    sh_b = (tmp_path / "06_MACE_TRAINING" / "run_seed_2" / "training_1_myjob.sh").read_text(encoding="utf-8")
    assert "PHASE1_EXTRA_ARGS=()" in sh_b
    assert 'if [ -d "checkpoints" ]' not in sh_b
    cli_lines_b = "\n".join(ln for ln in sh_b.splitlines() if not ln.lstrip().startswith("echo "))
    assert cli_lines_b.count("--restart_latest") == 1  # present once inside MACE_ARGS only


def test_custom_job_script_escape_hatch(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config()
    custom = tmp_path / "my_custom_soap.sh"
    custom.write_text("#!/bin/bash\necho custom soap\n", encoding="utf-8")
    cfg["blocks"]["soap_filter"]["slurm"]["custom_job_script"] = "my_custom_soap.sh"
    cfg_path.write_text(__import__("yaml").safe_dump(cfg, sort_keys=False), encoding="utf-8")

    (tmp_path / "02_MACE_CALCULATOR").mkdir()
    _write_dummy_xyz(tmp_path / "02_MACE_CALCULATOR" / "traj-above-thresh.xyz", 1)

    loaded = load_config(cfg_path)
    PipelineOrchestrator(get_default_registry(), loaded, tmp_path, cfg_path, dry_run=True).run(["soap_filter"])
    rendered = (tmp_path / "03_SOAP" / "soap_myjob.sh").read_text(encoding="utf-8")
    assert "echo custom soap" in rendered
