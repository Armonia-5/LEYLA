"""Offline tests for Spec 4: `leyla check` (pre-flight) and `leyla monitor` (MACE + REFTRAJ)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import yaml

from leyla.cli import main as cli_main
from leyla.core.checker import run_preflight_checks
from leyla.core.config import load_config
from leyla.core.monitor import collect_monitor_snapshot, parse_mace_training_log


def _populate_valid_workspace(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config(
        soap_extra={
            "species": ["O", "Si"],  # intentionally reversed order vs system.xyz_elements=["Si", "O"]
            "centers": [0, 1],
        },
        mace_extra={
            "common_args": {
                "train_file": "train.extxyz",
                "foundation_model": "mpa.model",
                "pt_train_file": "pt.xyz",
                "atomic_numbers": "[8,14]",  # reversed order vs ["Si", "O"]
                "E0s": "{8:-400.0,14:-100.0}",
                "max_num_epochs": 100,
            }
        },
    )
    (tmp_path / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")
    (tmp_path / "m1.model").write_text("m1", encoding="utf-8")
    (tmp_path / "m2.model").write_text("m2", encoding="utf-8")
    (tmp_path / "mpa.model").write_text("mpa", encoding="utf-8")
    (tmp_path / "pt.xyz").write_text("pt", encoding="utf-8")
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n"
        "&SUBSYS\n  &KIND O\n  &END KIND\n  &KIND Si\n  &END KIND\n&END SUBSYS\n"
        "&REFTRAJ\n  TRAJ_FILE_NAME selected_with_soap_final.xyz\n"
        "  FIRST_SNAPSHOT 1\n  LAST_SNAPSHOT {{LAST_SNAPSHOT}}\n&END REFTRAJ\n",
        encoding="utf-8",
    )
    return cfg_path, cfg


def test_leyla_check_set_based_chemistry_and_strict_warnings(tmp_path: Path, make_v2_config):
    cfg_path, cfg = _populate_valid_workspace(tmp_path, make_v2_config)

    # 1. Valid set-based chemistry (different ordering passes with 0 errors; 1 nvrtc $HOME warning)
    report = run_preflight_checks(cfg_path, tmp_path)
    assert len(report.errors) == 0
    assert len(report.warnings) == 1  # cluster.nvrtc_cache_dir in ${HOME}
    assert report.exit_code(strict=False) == 0
    assert report.exit_code(strict=True) == 1

    # Moving nvrtc_cache_dir to scratch eliminates all warnings too; test absolute external file path
    abs_model = tmp_path / "external_shared" / "mpa_abs.model"
    abs_model.parent.mkdir(parents=True)
    abs_model.write_text("abs_mpa", encoding="utf-8")
    cfg["blocks"]["mace_training"]["common_args"]["foundation_model"] = str(abs_model)
    cfg["cluster"]["nvrtc_cache_dir"] = "/leonardo_scratch/large/userexternal/u/.cache/cueq_nvrtc"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    clean_report = run_preflight_checks(cfg_path, tmp_path)
    assert len(clean_report.errors) == 0 and len(clean_report.warnings) == 0
    assert clean_report.exit_code(strict=True) == 0

    # 2. Missing element in E0s -> ERROR; extra element in soap_filter.species -> WARNING
    cfg["blocks"]["mace_training"]["common_args"]["E0s"] = "{8:-400.0}"  # missing Si (14)
    cfg["blocks"]["soap_filter"]["species"] = ["Si", "O", "C"]  # extra C
    bad_path = tmp_path / "bad_chem.yaml"
    bad_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    chem_report = run_preflight_checks(bad_path, tmp_path)
    assert any(e.category == "chemistry" and "Si" in e.message for e in chem_report.errors)
    assert any(w.category == "chemistry" and "C" in w.message for w in chem_report.warnings)
    assert chem_report.exit_code(strict=False) == 1


def test_leyla_check_inp_integrity_duplicates_centers_and_missing_files(
    tmp_path: Path, make_v2_config
):
    cfg_path, cfg = _populate_valid_workspace(tmp_path, make_v2_config)

    # Break TRAJ_FILE_NAME, remove &KIND Si, duplicate seed/id, out-of-range center, delete mpa.model
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n"
        "&SUBSYS\n  &KIND O\n  &END KIND\n&END SUBSYS\n"
        "&REFTRAJ\n  TRAJ_FILE_NAME wrong_name.xyz\n"
        "  FIRST_SNAPSHOT 1\n  LAST_SNAPSHOT 10\n&END REFTRAJ\n",
        encoding="utf-8",
    )
    (tmp_path / "mpa.model").unlink()
    cfg["blocks"]["soap_filter"]["centers"] = [0, 99]  # expected_n_atoms = 2
    cfg["blocks"]["mace_training"]["runs"].append(
        {"id": 1, "name": "model_seed_11", "seed": 11}
    )
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    report = run_preflight_checks(cfg_path, tmp_path)
    msgs = "\n".join(e.message for e in report.errors)
    assert "TRAJ_FILE_NAME" in msgs
    assert "missing in &KIND" in msgs
    assert "Duplicate run id" in msgs
    assert "Duplicate seed" in msgs
    assert "out-of-range" in msgs
    assert "mpa.model" in msgs
    assert report.exit_code() == 1


def test_leyla_monitor_mace_training_log_parsing_states_and_eta(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config(
        runs=[
            {"id": 1, "name": "m1", "seed": 11},  # DONE
            {"id": 2, "name": "m2", "seed": 22},  # PHASE2
            {"id": 3, "name": "m3", "seed": 33},  # RUNNING_P1 (Epoch 0=120s, Epoch 1..5=10s each)
            {"id": 4, "name": "m4", "seed": 44},  # NOT_STARTED
        ]
    )
    loaded = load_config(cfg_path)
    train_dir = tmp_path / "06_MACE_TRAINING"

    # Seed 11: DONE
    d1 = train_dir / "run_seed_11"
    d1.mkdir(parents=True)
    (d1 / "mace_training.log").write_text(
        "2026-12-17 10:00:00.000 INFO: Initial: head: Default, loss=1.0000\n"
        "2026-12-17 10:02:00.000 INFO: Epoch 0: head: Default, loss=0.5000\n"
        "2026-12-17 10:02:10.000 INFO: Epoch 1: head: Default, loss=0.2000\n"
        "Stopping optimization\n",
        encoding="utf-8",
    )
    (d1 / "lammps.out").write_text("| valid_Default | 5.0 | 10.0 |\n", encoding="utf-8")

    # Seed 22: PHASE2 detected via SLURM output ("Starting final phase") even without "Stopping optimization"
    d2 = train_dir / "run_seed_22"
    d2.mkdir(parents=True)
    (d2 / "mace_training.log").write_text(
        "2026-12-17 10:00:00.000 INFO: Initial: head: Default, loss=1.0\n"
        "2026-12-17 10:01:00.000 INFO: Epoch 0: head: Default, loss=0.4\n",
        encoding="utf-8",
    )
    (d2 / "lammps.out").write_text(
        "Training phase completed. Creating backup...\n"
        "Starting final phase (--max_num_epochs=0 --restart_latest)...\n",
        encoding="utf-8",
    )

    # Seed 33: RUNNING_P1 with slow Epoch 0 (120s) + fast Epoch 1..5 (10s each) + unrelated pt_head lines
    d3 = train_dir / "run_seed_33"
    d3.mkdir(parents=True)
    (d3 / "mace_training.log").write_text(
        "\n".join(
            [
                "2026-12-17 10:00:00.000 INFO: Initial: head: Default, loss=2.0000",
                "2026-12-17 10:00:05.000 INFO: Initial: head: pt_head, loss=9.9999",
                "2026-12-17 10:02:00.000 INFO: Epoch 0: head: Default, loss=1.2000",
                "2026-12-17 10:02:05.000 INFO: Epoch 0: head: pt_head, loss=8.8888",
                "2026-12-17 10:02:10.000 INFO: Epoch 1: head: Default, loss=0.9000",
                "2026-12-17 10:02:20.000 INFO: Epoch 2: head: Default, loss=0.7000",
                "2026-12-17 10:02:30.000 INFO: Epoch 3: head: Default, loss=0.5000",
                "2026-12-17 10:02:40.000 INFO: Epoch 4: head: Default, loss=0.3000",
                "2026-12-17 10:02:50.000 INFO: Epoch 5: head: Default, loss=0.2500, RMSE_E=12.3 meV, RMSE_F=34.5 meV/A",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    parsed_33 = parse_mace_training_log(d3 / "mace_training.log", head="Default")
    assert parsed_33["current_epoch"] == 5
    # Warm-up Epoch 0 (120s) MUST be excluded; steady-state epochs 1..5 are 10.0s each
    assert abs(parsed_33["avg_dt_steady"] - 10.0) < 1e-6
    assert abs(parsed_33["elapsed_sec"] - 170.0) < 1e-6
    assert "loss=0.2500" in parsed_33["last_metrics"]

    snapshot = collect_monitor_snapshot(loaded, tmp_path, only="training", head="Default", use_squeue=False)
    runs_by_seed = {r["seed"]: r for r in snapshot["mace_training"]["runs"]}
    assert runs_by_seed[11]["status"] == "DONE" and runs_by_seed[11]["eta_max_sec"] == 0.0
    assert runs_by_seed[22]["status"] == "PHASE2"
    assert runs_by_seed[33]["status"] == "RUNNING_P1"
    assert abs(runs_by_seed[33]["eta_max_sec"] - 950.0) < 1e-6  # (100 - 5) * 10s
    assert runs_by_seed[44]["status"] == "NOT_STARTED"


def test_leyla_monitor_cp2k_reftraj_with_restarts(tmp_path: Path, make_v2_config):
    cfg_path, _ = make_v2_config()
    loaded = load_config(cfg_path)

    ref_dir = tmp_path / "04_REFTRAJ"
    run2 = ref_dir / "run_2"
    run3 = ref_dir / "run_3"
    run2.mkdir(parents=True)
    run3.mkdir(parents=True)

    def _write_inp(d: Path, first_snap: int, last_snap: int = 20):
        (d / "custom_reftraj.inp").write_text(
            f"&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n"
            f"&REFTRAJ\n  FIRST_SNAPSHOT {first_snap}\n  LAST_SNAPSHOT {last_snap}\n&END REFTRAJ\n",
            encoding="utf-8",
        )

    def _write_ener(d: Path, n_steps: int, mtime: float):
        rows = ["# Step Time ..."] + [f"{i} 0.0 0.0 0.0 0.0 -100.0" for i in range(n_steps)]
        p = d / "cha_MD-1.ener"
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        os.utime(p, (mtime, mtime))

    _write_inp(ref_dir, 1, 20)
    _write_ener(ref_dir, 5, 1000.0)      # snaps 1..5
    _write_inp(run2, 6, 20)
    _write_ener(run2, 5, 1050.0)         # snaps 6..10
    _write_inp(run3, 11, 20)
    _write_ener(run3, 4, 1140.0)         # snaps 11..14

    snap = collect_monitor_snapshot(loaded, tmp_path, only="reftraj", use_squeue=False)
    ref = snap["cp2k_reftraj"]
    assert ref["status"] == "RUNNING"
    assert ref["max_done_snap"] == 14
    assert ref["total_snaps"] == 20
    assert ref["percent_done"] == 70.0
    assert ref["restart_count"] == 2

    # Completing remaining 6 steps in run_3 marks status DONE
    _write_ener(run3, 10, 1200.0)
    snap_done = collect_monitor_snapshot(loaded, tmp_path, only="reftraj", use_squeue=False)
    assert snap_done["cp2k_reftraj"]["status"] == "DONE"
    assert snap_done["cp2k_reftraj"]["max_done_snap"] == 20
    assert snap_done["cp2k_reftraj"]["percent_done"] == 100.0


def test_cli_check_and_monitor_end_to_end(tmp_path: Path, capsys, make_v2_config):
    cfg_path, cfg = _populate_valid_workspace(tmp_path, make_v2_config)
    cfg["cluster"]["nvrtc_cache_dir"] = "/leonardo_scratch/large/userexternal/u/.cache/cueq_nvrtc"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 1. `leyla check --json`
    rc_check = cli_main(["check", "--config", str(cfg_path), "--root", str(tmp_path), "--json"])
    assert rc_check == 0
    check_payload = json.loads(capsys.readouterr().out)
    assert check_payload["error_count"] == 0
    assert len(check_payload["blocks"]) == 7

    # 2. `leyla monitor --no-squeue --json`
    rc_mon = cli_main(["monitor", "--config", str(cfg_path), "--root", str(tmp_path), "--no-squeue", "--json"])
    assert rc_mon == 0
    mon_payload = json.loads(capsys.readouterr().out)
    assert mon_payload["mace_training"]["configured"] is True
    assert mon_payload["cp2k_reftraj"]["status"] == "NOT_STARTED"

    # 3. Human-readable `leyla monitor --only training --no-squeue`
    rc_mon_txt = cli_main(
        ["monitor", "--config", str(cfg_path), "--root", str(tmp_path), "--only", "training", "--no-squeue"]
    )
    assert rc_mon_txt == 0
    txt_out = capsys.readouterr().out
    assert "[MACE TRAINING]" in txt_out
    assert "[CP2K REFTRAJ]" not in txt_out
