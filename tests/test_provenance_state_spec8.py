"""Offline tests for Spec 8: HPC-safe leyla_state.json provenance, config drift, Frame Funnel, and leyla status."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from leyla.cli import main as cli_main
from leyla.core.config import load_config, normalize_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import get_default_registry
from leyla.core.slurm import SlurmRunner
from leyla.core.state import (
    STATE_FILENAME,
    collect_status_report,
    compute_file_sha256,
    load_state,
)


def _write_xyz(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(count):
        lines.append("1")
        lines.append('Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3')
        lines.append(f"Si {i}.0 0.0 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _populate_full_pipeline_artifacts(
    root: Path,
    cfg: dict,
    *,
    include_uncertainty: bool = True,
) -> None:
    # Step 1: lammps_to_xyz
    _write_xyz(root / "01_LAMMPS_TO_XYZ" / "traj.xyz", 12)

    # Step 2: mace_uncertainty (omitted in cold-start test)
    if include_uncertainty:
        _write_xyz(root / "02_MACE_CALCULATOR" / "traj-std.xyz", 12)
        _write_xyz(root / "02_MACE_CALCULATOR" / "traj-above-thresh.xyz", 8)

    # Step 3: soap_filter
    _write_xyz(root / "03_SOAP" / "selected_with_soap_final.extxyz", 6)

    # Step 4: cp2k_reftraj (2 chunks with skipped frames)
    ref_dir = root / "04_REFTRAJ"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "chunks_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "n_chunks": 2,
                "chunks": [
                    {"chunk_id": "chunk_000", "rel_dir": "chunk_000", "n_frames": 3},
                    {"chunk_id": "chunk_001", "rel_dir": "chunk_001", "n_frames": 3},
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    for cid, done, sk in (("chunk_000", 2, 1), ("chunk_001", 3, 0)):
        cdir = ref_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "custom_reftraj.inp").write_text(
            "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT 3\n",
            encoding="utf-8",
            newline="\n",
        )
        ener = ["# Step Time PotE"] + [f"{i} {i}.0 -10.0" for i in range(done)]
        (cdir / "cha_MD-1.ener").write_text("\n".join(ener) + "\n", encoding="utf-8", newline="\n")
        if sk:
            (cdir / "skipped_frames.txt").write_text("2\tSCF_NOT_CONVERGED\n", encoding="utf-8", newline="\n")
        (cdir / "chunk_status.json").write_text(
            json.dumps({"chunk_id": cid, "status": "COMPLETED", "max_done_snap": done, "skipped_count": sk}),
            encoding="utf-8",
            newline="\n",
        )

    # Step 5: cp2k_to_ase (4 surviving frames, 1 outlier rejected)
    ase_dir = root / "05_XYZ_TO_ASE"
    _write_xyz(ase_dir / "all_data_active_learning.extxyz", 4)
    (ase_dir / "outlier_filter_summary.txt").write_text(
        "Total frames           : 5\nKept frames            : 4\nRejected frames        : 1\n",
        encoding="utf-8",
        newline="\n",
    )

    # Step 6: mace_training (1 run DONE)
    for run in cfg["blocks"]["mace_training"]["runs"]:
        rdir = root / "06_MACE_TRAINING" / f"run_seed_{run['seed']}"
        rdir.mkdir(parents=True, exist_ok=True)
        out_name = cfg["blocks"]["mace_training"]["slurm"].get("output", "lammps.out")
        (rdir / out_name).write_text(
            "| valid_Default | 0.50 | 20.00 |\nJob completed successfully!\n",
            encoding="utf-8",
            newline="\n",
        )

    # Step 7: model_selection
    model_dir = root / "MODEL"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "winner.model").write_text("model", encoding="utf-8")
    (model_dir / "model_selection_summary.txt").write_text(
        "1       101     1.20            18.40           0.00        0.00        0.00         <-- BEST\n",
        encoding="utf-8",
        newline="\n",
    )

    # Step 8: model_export
    exp_dir = root / "08_MODEL_EXPORT"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "model_export_results.json").write_text(
        json.dumps(
            {
                "exports": [
                    {"format": "lammps_pt", "status": "OK", "output_file": "08_MODEL_EXPORT/best-lammps.pt"},
                    {"format": "symmetrix", "status": "OK", "output_file": "08_MODEL_EXPORT/symmetrix/best/best.json"},
                ],
                "errors": [],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    # Transversal: mae_eval
    mae_dir = root / "MAE_EVAL"
    mae_dir.mkdir(parents=True, exist_ok=True)
    (mae_dir / "mae_eval_results.json").write_text(
        json.dumps(
            {
                "summary_file": "MAE_EVAL/errors_summary.txt",
                "models": [{"label": "selected_model"}],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )


def test_atomic_state_persistence_and_dry_run_never_writes(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = make_v2_config()
    cfg["project"] = {
        "name": "CHA_MeOH_450K",
        "generation": "Gen2 - AL cycle 1",
        "notes": "Methanol-to-olefins active learning",
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    (tmp_path / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")

    monkeypatch.setattr("leyla.core.slurm.subprocess.run", lambda *a, **kw: None)

    # 1) --dry-run MUST NEVER create or touch leyla_state.json
    rc_dry = cli_main(
        [
            "run",
            "--blocks",
            "lammps_to_xyz",
            "--config",
            str(cfg_path),
            "--root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert not (tmp_path / STATE_FILENAME).exists()

    # 2) Live PipelineOrchestrator writes leyla_state.json atomically (LF, zero .tmp files)
    class _MockRunner(SlurmRunner):
        def __init__(self) -> None:
            self.seq = 500

        def submit_job(self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None) -> str:
            self.seq += 1
            return f"900{self.seq}"

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            return None

    loaded = load_config(cfg_path)
    orch = PipelineOrchestrator(
        get_default_registry(),
        loaded,
        tmp_path,
        cfg_path,
        dry_run=False,
        slurm_runner=_MockRunner(),
    )
    orch.run(["lammps_to_xyz"])

    state_file = tmp_path / STATE_FILENAME
    assert state_file.is_file()
    assert b"\r\n" not in state_file.read_bytes()
    assert list(tmp_path.glob(f"{STATE_FILENAME}.tmp.*")) == []

    state = load_state(tmp_path)
    assert state is not None
    assert state["schema_version"] == 1
    assert state["project"]["name"] == "CHA_MeOH_450K"
    assert state["project"]["generation"] == "Gen2 - AL cycle 1"
    assert state["config_sha256"] == compute_file_sha256(cfg_path)
    # Async SLURM job submission records "SUBMITTED" until disk outputs confirm "DONE"
    assert state["blocks"]["lammps_to_xyz"]["status"] == "SUBMITTED"
    assert state["blocks"]["lammps_to_xyz"]["job_ids"] == ["900501"]
    assert len(state["history"]) == 1
    assert state["history"][0]["blocks"] == ["lammps_to_xyz"]

    # Once disk artifacts appear, leyla status automatically upgrades status to "DONE"
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", 4)
    rep_after = collect_status_report(loaded, tmp_path, cfg_path, sync=False)
    assert rep_after["blocks"]["lammps_to_xyz"]["status"] == "DONE"

    # Synchronous / in-process block (job_ids == []) records "DONE" immediately
    for run in loaded["blocks"]["mace_training"]["runs"]:
        train_seed_dir = tmp_path / "06_MACE_TRAINING" / f"run_seed_{run['seed']}"
        train_seed_dir.mkdir(parents=True, exist_ok=True)
        (train_seed_dir / "winner.model").write_text("dummy", encoding="utf-8")
        (train_seed_dir / "lammps.out").write_text(
            f"| valid_Default | 0.50 | {10.0 + run['id']:.2f} |\n", encoding="utf-8", newline="\n"
        )
    orch.run(["model_selection"])
    state2 = load_state(tmp_path)
    assert state2 is not None
    assert state2["blocks"]["model_selection"]["status"] == "DONE"
    assert state2["blocks"]["model_selection"]["job_ids"] == []


def test_frame_funnel_full_pipeline_and_cold_start(tmp_path: Path, make_v2_config) -> None:
    cfg_path, cfg = make_v2_config(runs=[{"id": 1, "name": "seed_101", "seed": 101}])
    loaded = load_config(cfg_path)

    # A) Full pipeline 1..8 + mae_eval
    ws_full = tmp_path / "full"
    ws_full.mkdir()
    _populate_full_pipeline_artifacts(ws_full, loaded, include_uncertainty=True)
    rep_full = collect_status_report(loaded, ws_full, cfg_path, sync=False)

    funnel_txt = rep_full["frame_funnel"]["text"]
    assert "LAMMPS: 12" in funnel_txt
    assert "Uncertainty: 8" in funnel_txt
    assert "SOAP: 6" in funnel_txt
    assert "CP2K: 5 (1 skipped)" in funnel_txt
    assert "ASE: 4 (1 outliers)" in funnel_txt
    assert "Train: 1/1 seeds" in funnel_txt
    assert "Best: seed_101" in funnel_txt
    assert "Export: 2 file(s)" in funnel_txt
    assert rep_full["blocks"]["mae_eval"]["status"] == "DONE"
    assert rep_full["blocks"]["mae_eval"]["metrics"]["n_models"] == 1

    # B) Cold-start omitting Step 2 (02_MACE_CALCULATOR absent) -> Step 2 omitted cleanly
    ws_cold = tmp_path / "cold"
    ws_cold.mkdir()
    _populate_full_pipeline_artifacts(ws_cold, loaded, include_uncertainty=False)
    rep_cold = collect_status_report(loaded, ws_cold, cfg_path, sync=False)
    assert rep_cold["blocks"]["mace_uncertainty"]["status"] == "NOT_RUN"
    assert "Uncertainty:" not in rep_cold["frame_funnel"]["text"]
    assert "LAMMPS: 12 -> SOAP: 6" in rep_cold["frame_funnel"]["text"]


def test_status_cli_readonly_default_vs_sync_and_json(
    tmp_path: Path, make_v2_config, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, cfg = make_v2_config(runs=[{"id": 1, "name": "seed_101", "seed": 101}])
    cfg["project"] = {"name": "ZEO_TEST", "generation": "Gen1", "notes": "Parity check"}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = load_config(cfg_path)
    _populate_full_pipeline_artifacts(tmp_path, loaded, include_uncertainty=True)

    # 1) Default `leyla status` is strictly read-only -> does NOT create leyla_state.json
    rc_ro = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc_ro == 0
    out_ro = capsys.readouterr().out
    assert "ZEO_TEST" in out_ro
    assert "Frame Funnel:" in out_ro
    assert not (tmp_path / STATE_FILENAME).exists()

    # 2) `leyla status --sync --json` atomically creates leyla_state.json & outputs valid JSON
    rc_sync = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path), "--sync", "--json"])
    assert rc_sync == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synced"] is True
    assert payload["state_exists"] is True
    assert (tmp_path / STATE_FILENAME).is_file()

    persisted = load_state(tmp_path)
    assert persisted is not None
    assert persisted["blocks"]["soap_filter"]["metrics"]["frames"] == 6
    assert persisted["blocks"]["cp2k_reftraj"]["metrics"]["skipped"] == 1
    assert persisted["blocks"]["model_export"]["metrics"]["exported_count"] == 2


def test_config_drift_detection(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, cfg = make_v2_config()
    (tmp_path / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")

    class _MockRunner(SlurmRunner):
        def submit_job(self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None) -> str:
            return "777"

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            return None

    PipelineOrchestrator(
        get_default_registry(),
        load_config(cfg_path),
        tmp_path,
        cfg_path,
        dry_run=False,
        slurm_runner=_MockRunner(),
    ).run(["lammps_to_xyz"])

    # Modify YAML after recorded run -> triggers Config Drift
    cfg["blocks"]["soap_filter"]["threshold"] = 0.85
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CONFIG DRIFT DETECTED" in out

    rc_json = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path), "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["config_drift"]["detected"] is True
    assert "lammps_to_xyz" in data["config_drift"]["blocks"]


def test_backward_compatibility_without_state_or_project(
    tmp_path: Path, make_v2_config, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, cfg = make_v2_config()
    cfg.pop("project", None)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    # normalize_config populates empty defaults cleanly
    norm = normalize_config(cfg)
    assert norm["project"] == {"name": "", "generation": "", "notes": ""}

    # Workspace without leyla_state.json works smoothly
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", 3)
    rc = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "state: absent" in out
    assert "LAMMPS: 3" in out
    assert not (tmp_path / STATE_FILENAME).exists()

    # Empty or corrupted leyla_state.json falls back gracefully with WARNING (no crash)
    state_file = tmp_path / STATE_FILENAME
    for bad_content in ("", "{corrupted_json"):
        state_file.write_text(bad_content, encoding="utf-8", newline="\n")
        assert load_state(tmp_path) is None
        rc_bad = cli_main(["status", "--config", str(cfg_path), "--root", str(tmp_path)])
        assert rc_bad == 0
        out_bad = capsys.readouterr().out
        assert "LAMMPS: 3" in out_bad
        assert "WARNING" in out_bad
