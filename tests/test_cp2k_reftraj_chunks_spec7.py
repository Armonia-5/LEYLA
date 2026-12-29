"""Offline tests for Spec 7: parallel contiguous cp2k_reftraj chunking, dependencies, monitor, and zero-shift metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from leyla.blocks.cp2k_reftraj.chunking import (
    read_xyz_frames_with_metadata,
    write_chunks_and_manifest,
)
from leyla.blocks.cp2k_to_ase.block import stage_cp2k_directory_selective
from leyla.blocks.cp2k_to_ase.worker import process_cp2k_directories
from leyla.cli import main as cli_main
from leyla.core.config import ConfigError, normalize_config, validate_config
from leyla.core.monitor import collect_monitor_snapshot, format_monitor_report
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import get_default_registry
from leyla.core.slurm import SlurmRunner


def _make_traj(path: Path, entries: list[tuple[int | None, float | None]]) -> Path:
    lines: list[str] = []
    for idx, (orig_idx, unc) in enumerate(entries):
        meta = []
        if orig_idx is not None:
            meta.append(f"orig_frame_index={orig_idx}")
        if unc is not None:
            meta.append(f"uncertainty={unc:.6f}")
        comment = 'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 ' + " ".join(meta)
        lines.append("1")
        lines.append(comment.strip())
        lines.append(f"Si {idx:.1f} 0.0 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _write_cp2k_dir(
    dpath: Path,
    *,
    inp_name: str = "intermediate_reftraj.inp",
    project: str = "cha_MD",
    first_snap: int = 1,
    last_snap: int = 4,
    n_ener_steps: int = 1,
    write_outputs: bool = True,
) -> None:
    dpath.mkdir(parents=True, exist_ok=True)
    (dpath / inp_name).write_text(
        f"&GLOBAL\n  PROJECT {project}\n&END GLOBAL\n"
        f"&REFTRAJ\n  FIRST_SNAPSHOT {first_snap}\n  LAST_SNAPSHOT {last_snap}\n&END REFTRAJ\n",
        encoding="utf-8",
        newline="\n",
    )
    ener_lines = ["# Step Time PotE"]
    for i in range(n_ener_steps):
        ener_lines.append(f"{i} {float(i):.1f} {-10.0 - i:.4f}")
    (dpath / f"{project}-1.ener").write_text("\n".join(ener_lines) + "\n", encoding="utf-8", newline="\n")
    if write_outputs:
        (dpath / f"{project}-pos-1.xyz").write_text("dummy pos\n", encoding="utf-8", newline="\n")
        (dpath / f"{project}-forces-frc-1.xyz").write_text("dummy frc\n", encoding="utf-8", newline="\n")
        (dpath / "output").write_text("ok\n", encoding="utf-8", newline="\n")


def test_chunking_split_reorder_and_manifest(tmp_path: Path) -> None:
    # Unordered (e.g. FPS) input frames
    traj = _make_traj(
        tmp_path / "fps_shuffled.xyz",
        [(50, 0.50), (10, 0.10), (30, 0.30), (20, 0.20), (40, 0.40)],
    )
    frames = read_xyz_frames_with_metadata(traj)
    inp_tpl = "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\n"

    # 1) Contiguous split with reorder_by_orig_frame_index=True + max_frames_per_chunk=2 -> [2, 2, 1]
    out_multi = tmp_path / "reftraj_multi"
    manifest = write_chunks_and_manifest(
        frames,
        out_multi,
        "selected.xyz",
        "intermediate_reftraj.inp",
        inp_tpl,
        n_chunks=1,
        max_frames_per_chunk=2,
        reorder_by_orig_frame_index=True,
    )
    assert manifest["n_chunks"] == 3
    assert manifest["reordered"] is True
    assert [c["n_frames"] for c in manifest["chunks"]] == [2, 2, 1]
    assert [f["orig_frame_index"] for f in manifest["chunks"][0]["frames"]] == [10, 20]
    assert [f["orig_frame_index"] for f in manifest["chunks"][1]["frames"]] == [30, 40]
    assert [f["orig_frame_index"] for f in manifest["chunks"][2]["frames"]] == [50]
    assert manifest["chunks"][0]["frames"][0]["uncertainty"] == pytest.approx(0.10)

    c0_inp = (out_multi / "chunk_000" / "intermediate_reftraj.inp").read_text(encoding="utf-8")
    assert "FIRST_SNAPSHOT 1" in c0_inp
    assert "LAST_SNAPSHOT 2" in c0_inp

    # 2) n_chunks=1 preserves root placement while emitting chunks_manifest.json
    out_single = tmp_path / "reftraj_single"
    manifest_s = write_chunks_and_manifest(
        frames,
        out_single,
        "selected.xyz",
        "intermediate_reftraj.inp",
        inp_tpl,
        n_chunks=1,
        reorder_by_orig_frame_index=False,
    )
    assert manifest_s["n_chunks"] == 1
    assert manifest_s["chunks"][0]["chunk_id"] == "root"
    assert (out_single / "selected.xyz").exists()
    assert (out_single / "chunks_manifest.json").exists()
    assert not (out_single / "chunk_000").exists()


def test_cp2k_to_ase_metadata_reattachment_without_shift_on_skips_and_empty_runs(
    tmp_path: Path,
) -> None:
    src_ref = tmp_path / "04_REFTRAJ"
    manifest = {
        "version": 1,
        "n_chunks": 2,
        "total_frames": 7,
        "reordered": False,
        "traj_file": "sel.xyz",
        "inp_file": "intermediate_reftraj.inp",
        "chunks": [
            {
                "chunk_id": "chunk_000",
                "rel_dir": "chunk_000",
                "n_frames": 4,
                "first_snapshot": 1,
                "last_snapshot": 4,
                "frames": [
                    {"local_snap": 1, "orig_frame_index": 10, "uncertainty": 0.1},
                    {"local_snap": 2, "orig_frame_index": 11, "uncertainty": 0.2},  # WILL BE SKIPPED
                    {"local_snap": 3, "orig_frame_index": 12, "uncertainty": 0.3},
                    {"local_snap": 4, "orig_frame_index": 13, "uncertainty": 0.4},
                ],
            },
            {
                "chunk_id": "chunk_001",
                "rel_dir": "chunk_001",
                "n_frames": 3,
                "first_snapshot": 1,
                "last_snapshot": 3,
                "frames": [
                    {"local_snap": 1, "orig_frame_index": 20, "uncertainty": 0.5},
                    {"local_snap": 2, "orig_frame_index": 21, "uncertainty": 0.6},
                    {"local_snap": 3, "orig_frame_index": 22, "uncertainty": 0.7},
                ],
            },
        ],
    }
    src_ref.mkdir(parents=True)
    (src_ref / "chunks_manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")

    # chunk_000: root completes snap 1; snap 2 skipped; run_2 does snap 3; run_3 is EMPTY (0 steps); run_4 does snap 4
    c0 = src_ref / "chunk_000"
    _write_cp2k_dir(c0, first_snap=1, last_snap=4, n_ener_steps=1)
    _write_cp2k_dir(c0 / "run_2", first_snap=3, last_snap=4, n_ener_steps=1)
    _write_cp2k_dir(c0 / "run_3", first_snap=4, last_snap=4, n_ener_steps=0)  # Empty failed run!
    _write_cp2k_dir(c0 / "run_4", first_snap=4, last_snap=4, n_ener_steps=1)
    (c0 / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_000", "status": "COMPLETED"}), encoding="utf-8", newline="\n"
    )

    # chunk_001 completes all 3 snapshots cleanly
    c1 = src_ref / "chunk_001"
    _write_cp2k_dir(c1, first_snap=1, last_snap=3, n_ener_steps=3)
    (c1 / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_001", "status": "COMPLETED"}), encoding="utf-8", newline="\n"
    )

    # Stage selectively into 05_XYZ_TO_ASE and convert with mocked converter (emitting dpdata-like extxyz without orig_frame_index)
    conv_dir = tmp_path / "05_XYZ_TO_ASE"
    stage_cp2k_directory_selective(src_ref, conv_dir)

    def _fake_converter(dpath: Path, _out_name: str) -> Path:
        lines_ener = (dpath / "cha_MD-1.ener").read_text(encoding="utf-8").splitlines()
        n_steps = max(0, len(lines_ener) - 1)
        out = dpath / "all_data.extxyz"
        content = ""
        for j in range(n_steps):
            content += (
                '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3 energy=-10.0\n'
                f"Si {j}.0 0.0 0.0 0.01 0.02 0.03\n"
            )
        out.write_text(content, encoding="utf-8", newline="\n")
        return out

    final_path = process_cp2k_directories(
        conv_dir,
        final_output_name="all_data_active_learning.extxyz",
        files_to_keep=[],
        converter=_fake_converter,
    )
    parsed = read_xyz_frames_with_metadata(final_path)
    # Must match surviving snapshots: [10, 12, 13, 20, 21, 22] with zero index drift!
    assert [f["orig_frame_index"] for f in parsed] == [10, 12, 13, 20, 21, 22]
    assert [f["uncertainty"] for f in parsed] == pytest.approx([0.1, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert "REF_energy" in final_path.read_text(encoding="utf-8")
    assert "REF_forces" in final_path.read_text(encoding="utf-8")


def test_allow_partial_chunks_guardrail(tmp_path: Path) -> None:
    conv_dir = tmp_path / "05_PARTIAL"
    manifest = {
        "version": 1,
        "n_chunks": 2,
        "chunks": [
            {"chunk_id": "chunk_000", "rel_dir": "chunk_000", "frames": [{"local_snap": 1, "orig_frame_index": 5, "uncertainty": None}]},
            {"chunk_id": "chunk_001", "rel_dir": "chunk_001", "frames": [{"local_snap": 1, "orig_frame_index": 6, "uncertainty": None}]},
        ],
    }
    conv_dir.mkdir(parents=True)
    (conv_dir / "chunks_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    _write_cp2k_dir(conv_dir / "chunk_000", n_ener_steps=1)
    (conv_dir / "chunk_000" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_000", "status": "COMPLETED"}), encoding="utf-8"
    )
    _write_cp2k_dir(conv_dir / "chunk_001", n_ener_steps=0, write_outputs=False)
    (conv_dir / "chunk_001" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_001", "status": "TIMED_OUT_PARTIAL"}), encoding="utf-8"
    )

    def _fake_conv(dpath: Path, _out: str) -> Path:
        p = dpath / "all_data.extxyz"
        p.write_text(
            '1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-1.0\nSi 0 0 0 0 0 0\n',
            encoding="utf-8",
            newline="\n",
        )
        return p

    with pytest.raises(RuntimeError, match="chunk_001"):
        process_cp2k_directories(
            conv_dir,
            final_output_name="all.extxyz",
            files_to_keep=[],
            converter=_fake_conv,
            allow_partial_chunks=False,
        )

    out_ok = process_cp2k_directories(
        conv_dir,
        final_output_name="all.extxyz",
        files_to_keep=[],
        converter=_fake_conv,
        allow_partial_chunks=True,
    )
    frames = read_xyz_frames_with_metadata(out_ok)
    assert [f["orig_frame_index"] for f in frames] == [5]


def test_parallel_submission_idempotency_and_afterok_dependency(
    tmp_path: Path, make_v2_config
) -> None:
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["cp2k_reftraj"]["n_chunks"] = 3
    cfg["blocks"]["cp2k_reftraj"]["auto_resubmit_on_timeout"] = True
    cfg["blocks"]["cp2k_reftraj"]["walltime_signal_sec"] = 180
    cfg["blocks"]["cp2k_reftraj"]["max_walltime_resubmits"] = 2
    cfg["blocks"]["cp2k_to_ase"]["allow_partial_chunks"] = True
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = normalize_config(cfg)
    validate_config(loaded)

    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n&REFTRAJ\n  FIRST_SNAPSHOT 1\n  LAST_SNAPSHOT {{LAST_SNAPSHOT}}\n&END REFTRAJ\n",
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8", newline="\n")
    soap_dir = tmp_path / "03_SOAP"
    soap_dir.mkdir()
    traj_path = _make_traj(
        soap_dir / "selected_with_soap_final.extxyz",
        [(i, 0.01 * i) for i in range(6)],
    )

    # Pre-seed chunks_manifest & chunk_000 as COMPLETED to test rerun idempotency
    ref_dir = tmp_path / "04_REFTRAJ"
    tpl_txt = (tmp_path / "custom_reftraj.inp").read_text(encoding="utf-8")
    write_chunks_and_manifest(
        read_xyz_frames_with_metadata(traj_path),
        ref_dir,
        loaded["blocks"]["cp2k_reftraj"]["traj_file"],
        "custom_reftraj.inp",
        tpl_txt,
        n_chunks=3,
    )
    (ref_dir / "chunk_000" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_000", "status": "COMPLETED"}), encoding="utf-8"
    )
    (ref_dir / "chunk_000" / "sentinel.keep").write_text("untouched", encoding="utf-8")

    submitted_log: list[dict[str, str | None]] = []

    class _RecordingRunner(SlurmRunner):
        def __init__(self) -> None:
            self._counter = 100

        def submit_job(
            self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None
        ) -> str:
            self._counter += 1
            jid = str(self._counter)
            submitted_log.append(
                {
                    "job_id": jid,
                    "script": Path(job_file).name,
                    "work_dir": Path(work_dir).name,
                    "dependency": dependency,
                }
            )
            return jid

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            return None

    orch = PipelineOrchestrator(
        get_default_registry(),
        loaded,
        tmp_path,
        cfg_path,
        dry_run=False,
        slurm_runner=_RecordingRunner(),
    )
    results = orch.run(["cp2k_reftraj", "cp2k_to_ase"])

    # chunk_000 was COMPLETED -> only chunk_001 (101) & chunk_002 (102) submitted
    assert results[0].job_ids == ["101", "102"]
    assert results[0].metadata["skipped_completed_chunks"] == ["chunk_000"]
    assert (ref_dir / "chunk_000" / "sentinel.keep").read_text(encoding="utf-8") == "untouched"

    # In LIVE mode, cp2k_reftraj already awaited chunk completion via wait_for_jobs()
    # (jobs_completed=True), so orchestrator MUST NOT pass stale --dependency=afterok:...
    conv_sub = submitted_log[-1]
    assert conv_sub["work_dir"] == "05_XYZ_TO_ASE"
    assert results[0].jobs_completed is True
    assert conv_sub["dependency"] is None

    # In --dry-run mode, synthetic DRYRUN dependencies remain visible for DAG preview
    dry_log: list[dict[str, str | None]] = []

    class _DryRecordingRunner(SlurmRunner):
        def submit_job(
            self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None
        ) -> str:
            jid = f"DRYRUN:{Path(work_dir).name}/{Path(job_file).name}"
            dry_log.append(
                {
                    "job_id": jid,
                    "script": Path(job_file).name,
                    "work_dir": Path(work_dir).name,
                    "dependency": dependency,
                }
            )
            return jid

    orch_dry = PipelineOrchestrator(
        get_default_registry(),
        loaded,
        tmp_path,
        cfg_path,
        dry_run=True,
        slurm_runner=_DryRecordingRunner(),
    )
    dry_results = orch_dry.run(["cp2k_reftraj", "cp2k_to_ase"])
    assert dry_results[0].jobs_completed is False
    assert dry_log[-1]["work_dir"] == "05_XYZ_TO_ASE"
    assert dry_log[-1]["dependency"] == (
        "afterok:DRYRUN:chunk_001/reftraj_myjob.sh:DRYRUN:chunk_002/reftraj_myjob.sh"
    )

    # Verify rendered chunk script preserves V1 invariants + Spec 7 resilience
    sh_txt = (ref_dir / "chunk_001" / "reftraj_myjob.sh").read_text(encoding="utf-8")
    assert b"\r\n" not in (ref_dir / "chunk_001" / "reftraj_myjob.sh").read_bytes()
    assert "activate" not in sh_txt
    assert "source " not in sh_txt
    assert "python" not in sh_txt.lower()
    assert "mpirun -np $SLURM_NTASKS $CP2K_BIN -i $INP_FILE -o output &" in sh_txt
    assert 'wait "$CP2K_PID"' in sh_txt
    assert "#SBATCH --signal=B:TERM@180" in sh_txt
    assert "AUTO_RESUBMIT=1" in sh_txt
    assert "trap handle_sigterm TERM" in sh_txt
    assert "chunk_status.json" in sh_txt
    assert "skipped_frames.txt" in sh_txt

    # When ALL chunks are COMPLETED (job_ids == []), next block receives dependency=None (no malformed afterok:)
    for cid in ("chunk_001", "chunk_002"):
        (ref_dir / cid / "chunk_status.json").write_text(
            json.dumps({"chunk_id": cid, "status": "COMPLETED"}), encoding="utf-8"
        )
    submitted_log.clear()
    res_all_done = orch.run(["cp2k_reftraj", "cp2k_to_ase"])
    assert res_all_done[0].job_ids == []
    assert submitted_log[-1]["work_dir"] == "05_XYZ_TO_ASE"
    assert submitted_log[-1]["dependency"] is None

    # Verify Spec 7 config validation checks
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"cp2k_reftraj": {"n_chunks": 0}}}))
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"cp2k_reftraj": {"max_frames_per_chunk": 0}}}))
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"cp2k_reftraj": {"walltime_signal_sec": 10}}}))
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"cp2k_to_ase": {"allow_partial_chunks": "yes"}}}))


def test_monitor_multi_chunk_table_totals_and_json(
    tmp_path: Path, make_v2_config, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, cfg = make_v2_config()
    loaded = normalize_config(cfg)

    ref_dir = tmp_path / "04_REFTRAJ"
    ref_dir.mkdir(parents=True)
    manifest = {
        "version": 1,
        "n_chunks": 3,
        "chunks": [
            {"chunk_id": "chunk_000", "rel_dir": "chunk_000", "n_frames": 10},
            {"chunk_id": "chunk_001", "rel_dir": "chunk_001", "n_frames": 10},
            {"chunk_id": "chunk_002", "rel_dir": "chunk_002", "n_frames": 10},
        ],
    }
    (ref_dir / "chunks_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # chunk_000: COMPLETED (10/10)
    _write_cp2k_dir(ref_dir / "chunk_000", inp_name="custom_reftraj.inp", first_snap=1, last_snap=10, n_ener_steps=10)
    (ref_dir / "chunk_000" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_000", "status": "COMPLETED", "max_done_snap": 10}),
        encoding="utf-8",
    )

    # chunk_001: RUNNING, run_3, 2 skipped, 6/10
    _write_cp2k_dir(ref_dir / "chunk_001", inp_name="custom_reftraj.inp", first_snap=1, last_snap=10, n_ener_steps=2)
    _write_cp2k_dir(ref_dir / "chunk_001" / "run_2", inp_name="custom_reftraj.inp", first_snap=4, last_snap=10, n_ener_steps=1)
    _write_cp2k_dir(ref_dir / "chunk_001" / "run_3", inp_name="custom_reftraj.inp", first_snap=6, last_snap=10, n_ener_steps=1)
    (ref_dir / "chunk_001" / "skipped_frames.txt").write_text("3\tSCF_NOT_CONVERGED\n5\tSCF_NOT_CONVERGED\n", encoding="utf-8")
    (ref_dir / "chunk_001" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_001", "status": "RUNNING"}), encoding="utf-8"
    )

    # chunk_002: TIMED_OUT_PARTIAL, run_6, 4/10
    _write_cp2k_dir(ref_dir / "chunk_002", inp_name="custom_reftraj.inp", first_snap=1, last_snap=10, n_ener_steps=4)
    for r in range(2, 7):
        _write_cp2k_dir(ref_dir / "chunk_002" / f"run_{r}", inp_name="custom_reftraj.inp", first_snap=5, last_snap=10, n_ener_steps=0)
    (ref_dir / "chunk_002" / "chunk_status.json").write_text(
        json.dumps({"chunk_id": "chunk_002", "status": "TIMED_OUT_PARTIAL", "max_done_snap": 4}),
        encoding="utf-8",
    )

    snap = collect_monitor_snapshot(loaded, tmp_path, only="reftraj", use_squeue=False)
    ref = snap["cp2k_reftraj"]
    assert ref["chunk_mode"] == "multi"
    assert ref["n_chunks"] == 3
    assert ref["max_done_snap"] == 20
    assert ref["total_snaps"] == 30
    assert ref["restart_count"] == 7  # 0 + 2 (run_2,run_3) + 5 (run_2..run_6)
    assert ref["skipped_count"] == 2
    assert ref["chunks"][0]["status"] == "COMPLETED"
    assert ref["chunks"][1]["status"] == "RUNNING"
    assert ref["chunks"][2]["status"] == "TIMED_OUT_PARTIAL"

    report = format_monitor_report(snap)
    assert "chunk_000" in report
    assert "chunk_001" in report
    assert "chunk_002" in report
    assert "TOTAL" in report
    assert "20/30" in report

    # CLI JSON check
    rc = cli_main(["monitor", "--config", str(cfg_path), "--root", str(tmp_path), "--only", "reftraj", "--no-squeue", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cp2k_reftraj"]["max_done_snap"] == 20


def test_single_chunk_with_manifest_and_legacy_v1_without_manifest(tmp_path: Path) -> None:
    def _fake_conv(dpath: Path, _out: str) -> Path:
        ener_lines = (dpath / "cha_MD-1.ener").read_text(encoding="utf-8").splitlines()
        n_steps = max(0, len(ener_lines) - 1)
        out = dpath / "all_data.extxyz"
        content = ""
        for j in range(n_steps):
            content += (
                '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3 energy=-5.0\n'
                f"Si {j}.0 0.0 0.0 0.01 0.02 0.03\n"
            )
        out.write_text(content, encoding="utf-8", newline="\n")
        return out

    # A) n_chunks: 1 (root) WITH chunks_manifest.json -> reattaches orig_frame_index & uncertainty cleanly
    single_dir = tmp_path / "single_with_manifest"
    single_manifest = {
        "version": 1,
        "n_chunks": 1,
        "chunks": [
            {
                "chunk_id": "root",
                "rel_dir": ".",
                "frames": [
                    {"local_snap": 1, "orig_frame_index": 7, "uncertainty": 0.11},
                    {"local_snap": 2, "orig_frame_index": 9, "uncertainty": 0.22},
                    {"local_snap": 3, "orig_frame_index": 15, "uncertainty": 0.33},
                ],
            }
        ],
    }
    _write_cp2k_dir(single_dir, first_snap=1, last_snap=3, n_ener_steps=1)
    _write_cp2k_dir(single_dir / "run_2", first_snap=3, last_snap=3, n_ener_steps=1)  # local_snap=2 skipped
    (single_dir / "chunks_manifest.json").write_text(json.dumps(single_manifest), encoding="utf-8")

    out_single = process_cp2k_directories(
        single_dir,
        final_output_name="all_single.extxyz",
        files_to_keep=[],
        converter=_fake_conv,
    )
    parsed_single = read_xyz_frames_with_metadata(out_single)
    assert [f["orig_frame_index"] for f in parsed_single] == [7, 15]
    assert [f["uncertainty"] for f in parsed_single] == pytest.approx([0.11, 0.33])

    # B) Legacy V1 directory WITHOUT chunks_manifest.json -> works identically to V1
    legacy_dir = tmp_path / "legacy_v1_no_manifest"
    _write_cp2k_dir(legacy_dir, first_snap=1, last_snap=2, n_ener_steps=2)
    out_legacy = process_cp2k_directories(
        legacy_dir,
        final_output_name="all_legacy.extxyz",
        files_to_keep=[],
        converter=_fake_conv,
    )
    assert len(read_xyz_frames_with_metadata(out_legacy)) == 2
    assert "REF_energy" in out_legacy.read_text(encoding="utf-8")
