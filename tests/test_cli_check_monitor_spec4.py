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
    assert len(check_payload["blocks"]) == 9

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


def test_monitor_head_metrics_with_conditional_stress(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["mace_training"]["runs"] = [
        {"id": 1, "name": "s1", "seed": 101},
        {"id": 2, "name": "s2", "seed": 202},
    ]
    cfg["blocks"]["mace_training"]["common_args"]["max_num_epochs"] = 50
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    loaded = load_config(cfg_path)
    train_dir = tmp_path / "06_MACE_TRAINING"

    # Seed 101: has RMSE_E_per_atom + RMSE_F on Default (no stress), plus noisy pt_head with stress
    d1 = train_dir / "run_seed_101"
    d1.mkdir(parents=True)
    (d1 / "mace_training.log").write_text(
        "\n".join(
            [
                "2026-12-17 10:00:00.000 INFO: Epoch 1: head: Default, loss=0.3100, RMSE_E_per_atom=4.2 meV, RMSE_F=21.5 meV / A",
                "2026-12-17 10:00:05.000 INFO: Epoch 1: head: pt_head, loss=9.9999, RMSE_E_per_atom=99.9 meV, RMSE_F=888.8 meV / A, RMSE_S=77.7 meV / A^3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Seed 202: NPT training with RMSE_S on Default
    d2 = train_dir / "run_seed_202"
    d2.mkdir(parents=True)
    (d2 / "mace_training.log").write_text(
        "2026-12-17 10:00:00.000 INFO: Epoch 2: head: Default, loss=0.1900, RMSE_E_per_atom=3.1 meV, RMSE_F=18.2 meV/A, RMSE_stress=1.45 meV / A^3\n",
        encoding="utf-8",
    )

    p1 = parse_mace_training_log(d1 / "mace_training.log", head="Default")
    assert "loss=0.3100" in p1["last_metrics"]
    assert "RMSE_E=4.2 meV/atom" in p1["last_metrics"]
    assert "RMSE_F=21.5 meV/A" in p1["last_metrics"]
    assert "RMSE_S" not in p1["last_metrics"]
    assert "99.9" not in p1["last_metrics"]
    assert "888.8" not in p1["last_metrics"]

    p2 = parse_mace_training_log(d2 / "mace_training.log", head="Default")
    assert "RMSE_E=3.1 meV/atom" in p2["last_metrics"]
    assert "RMSE_F=18.2 meV/A" in p2["last_metrics"]
    assert "RMSE_S=1.45 meV/A^3" in p2["last_metrics"]

    snap = collect_monitor_snapshot(loaded, tmp_path, only="training", head="Default", use_squeue=False)
    by_seed = {r["seed"]: r for r in snap["mace_training"]["runs"]}
    assert "RMSE_S" not in by_seed[101]["last_metrics"]
    assert "RMSE_S=1.45 meV/A^3" in by_seed[202]["last_metrics"]


def test_monitor_silent_crash_detection_and_slurm_failure(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["mace_training"]["runs"] = [
        {"id": 1, "name": "s1", "seed": 111},
        {"id": 2, "name": "s2", "seed": 222},
    ]
    cfg["blocks"]["mace_training"]["slurm"]["job_name"] = "ft_seed_{{SEED}}"
    cfg["blocks"]["mace_training"]["slurm"]["output"] = "lammps.out"
    cfg["blocks"]["mace_training"]["slurm"]["error"] = "lammps.err"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    loaded = load_config(cfg_path)
    train_dir = tmp_path / "06_MACE_TRAINING"

    # Seed 111: stale "Job completed successfully!" in .out, NO epochs/metrics, Segmentation fault in .err
    d1 = train_dir / "run_seed_111"
    d1.mkdir(parents=True)
    (d1 / "lammps.out").write_text("Job completed successfully!\n", encoding="utf-8")
    (d1 / "lammps.err").write_text("srun: error: Segmentation fault (core dumped)\n", encoding="utf-8")

    # Seed 222: valid epochs, but SLURM state is TIMEOUT
    d2 = train_dir / "run_seed_222"
    d2.mkdir(parents=True)
    (d2 / "mace_training.log").write_text(
        "2026-12-17 10:00:00.000 INFO: Epoch 10: head: Default, loss=0.5\n",
        encoding="utf-8",
    )

    from leyla.core.monitor import inspect_mace_training

    res = inspect_mace_training(
        loaded,
        tmp_path,
        head="Default",
        squeue_jobs={"ft_seed_222": {"job_id": "99", "job_name": "ft_seed_222", "state": "TIMEOUT", "elapsed": "24:00:00"}},
    )
    by_seed = {r["seed"]: r for r in res["runs"]}
    assert by_seed[111]["status"] == "FAILED"
    assert by_seed[222]["status"] == "FAILED"


def test_monitor_table_spacing_no_collision():
    from leyla.core.monitor import format_monitor_report

    snap = {
        "timestamp": "2026-12-29 12:00:00",
        "root_dir": "/tmp/run",
        "mace_training": {
            "configured": True,
            "head": "Default",
            "max_num_epochs": 1000,
            "runs": [
                {
                    "id": 8,
                    "seed": 833,
                    "status": "RUNNING_P1",
                    "squeue_state": "RUNNING",
                    "current_epoch": 86,
                    "avg_dt_steady_sec": 12.34,
                    "elapsed_sec": 1000.0,
                    "eta_max_sec": 5000.0,
                    "last_metrics": "loss=0.1234, RMSE_E=3.2 meV/atom, RMSE_F=15.0 meV/A",
                }
            ],
        },
    }
    report = format_monitor_report(snap)
    assert "RUNNING)86" not in report
    assert "RUNNING_P1 (RUNNING)  86" in report


def test_monitor_subdirectory_root_discovery(tmp_path: Path, capsys, make_v2_config):
    cfg_path, cfg = _populate_valid_workspace(tmp_path, make_v2_config)
    (tmp_path / "leyla_state.json").write_text("{}", encoding="utf-8")

    # 2 levels deep with snapshot leyla_config.yaml but NO leyla_state.json
    sub_run = tmp_path / "06_MACE_TRAINING" / "run_seed_833"
    sub_run.mkdir(parents=True)
    (sub_run / "leyla_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Omitting --config auto-discovers project root
    rc = cli_main(["monitor", "--root", str(sub_run), "--no-squeue", "--only", "training"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[INFO] Detected LEYLA project root at" in out
    assert str(tmp_path).replace("\\", "/") in out

    # JSON mode sends [INFO] to stderr so stdout stays valid JSON
    rc_json = cli_main(["monitor", "--root", str(sub_run), "--no-squeue", "--only", "training", "--json"])
    assert rc_json == 0
    captured = capsys.readouterr()
    assert "[INFO] Detected LEYLA project root at" in captured.err
    payload = json.loads(captured.out)
    assert payload["root_dir"] == str(tmp_path).replace("\\", "/")

    # Explicit --config does NOT override root
    explicit_cfg = sub_run / "leyla_config.yaml"
    rc_exp = cli_main(
        ["monitor", "--config", str(explicit_cfg), "--root", str(sub_run), "--no-squeue", "--only", "training", "--json"]
    )
    assert rc_exp == 0
    captured_exp = capsys.readouterr()
    assert "Detected LEYLA project root" not in captured_exp.err
    assert json.loads(captured_exp.out)["root_dir"] == str(sub_run).replace("\\", "/")

    # 4 levels deep (> max_levels=3) is NOT auto-discovered
    deep_dir = tmp_path / "a" / "b" / "c" / "d"
    deep_dir.mkdir(parents=True)
    from leyla.cli import discover_project_root

    assert discover_project_root(deep_dir, max_levels=3) is None


def test_monitor_real_mace_0318_leonardo_lines(tmp_path: Path):
    # Real NVT log lines from MACE 0.3.18 on Leonardo (multi-space padding, "meV / A", RMSE_stress=None)
    nvt_log = tmp_path / "mace_nvt.log"
    nvt_log.write_text(
        "\n".join(
            [
                "2026-12-29 23:12:11.904 INFO: Epoch 1496: head: pt_head, loss=0.00231651, RMSE_E_per_atom=   37.10 meV, RMSE_F=   60.67 meV / A, RMSE_stress=None meV / A^3",
                "2026-12-29 23:12:12.000 INFO: Epoch 1496: head: Default, loss=0.00324092, RMSE_E_per_atom=    1.14 meV, RMSE_F=   61.34 meV / A, RMSE_stress=None meV / A^3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_nvt = parse_mace_training_log(nvt_log, head="Default")
    assert parsed_nvt["current_epoch"] == 1496
    lm_nvt = parsed_nvt["last_metrics"]
    assert "loss=0.00324092" in lm_nvt
    assert "RMSE_E=1.14 meV/atom" in lm_nvt
    assert "RMSE_F=61.34 meV/A" in lm_nvt
    assert "37.10" not in lm_nvt
    assert "60.67" not in lm_nvt
    assert "None" not in lm_nvt
    assert "RMSE_S" not in lm_nvt

    # NPT variant with numeric RMSE_stress and multi-space padding
    npt_log = tmp_path / "mace_npt.log"
    npt_log.write_text(
        "\n".join(
            [
                "2026-12-29 23:12:11.904 INFO: Epoch 1496: head: pt_head, loss=0.00231651, RMSE_E_per_atom=   37.10 meV, RMSE_F=   60.67 meV / A, RMSE_stress=   99.99 meV / A^3",
                "2026-12-29 23:12:12.000 INFO: Epoch 1496: head: Default, loss=0.00324092, RMSE_E_per_atom=    1.14 meV, RMSE_F=   61.34 meV / A, RMSE_stress=   12.34 meV / A^3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_npt = parse_mace_training_log(npt_log, head="Default")
    assert parsed_npt["current_epoch"] == 1496
    lm_npt = parsed_npt["last_metrics"]
    assert "loss=0.00324092" in lm_npt
    assert "RMSE_E=1.14 meV/atom" in lm_npt
    assert "RMSE_F=61.34 meV/A" in lm_npt
    assert "RMSE_S=12.34 meV/A^3" in lm_npt
    assert "37.10" not in lm_npt
    assert "60.67" not in lm_npt
    assert "99.99" not in lm_npt
