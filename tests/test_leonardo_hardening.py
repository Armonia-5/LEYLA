"""Targeted regression tests for post-Leonardo hardening fixes (v2-dev)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from leyla.blocks.soap_filter import worker as soap_worker
from leyla.blocks.soap_filter.worker import (
    compute_soap_kernel_for_new_structures,
    parse_soap_progress,
    write_soap_progress,
)
from leyla.core.config import load_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import get_default_registry
from leyla.core.slurm import SlurmRunner, render_slurm_script


class _DummyAtoms:
    def __init__(self, frame_id: int, vec: list[float]):
        self.frame_id = frame_id
        self.vec = np.array(vec, dtype=np.float64)
        self._cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        self.pbc = False

    def get_volume(self) -> float:
        return 1000.0

    def set_cell(self, box) -> None:
        self._cell = np.asarray(box, dtype=np.float64)

    def set_pbc(self, value: bool) -> None:
        self.pbc = value


def test_orchestrator_clears_dependency_after_completed_wait_in_live_mode_but_preserves_in_dry_run(
    tmp_path: Path, make_v2_config
) -> None:
    """Fix 1: LIVE wait_for_jobs() sets jobs_completed=True -> next block gets dependency=None."""
    (tmp_path / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8", newline="\n")
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\n",
        encoding="utf-8",
        newline="\n",
    )
    soap_dir = tmp_path / "03_SOAP"
    soap_dir.mkdir(parents=True, exist_ok=True)
    (soap_dir / "selected_with_soap_final.extxyz").write_text(
        "1\norig_frame_index=0\nSi 0 0 0\n1\norig_frame_index=1\nSi 1 0 0\n",
        encoding="utf-8",
        newline="\n",
    )
    cfg_path, _ = make_v2_config()
    cfg = load_config(cfg_path)

    class _Recorder(SlurmRunner):
        def __init__(self) -> None:
            self.seq = 0
            self.calls: list[tuple[str, str, str | None]] = []

        def submit_job(self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None) -> str:
            self.seq += 1
            jid = f"DRYRUN:{Path(work_dir).name}/{Path(job_file).name}" if dry_run else str(500 + self.seq)
            self.calls.append((Path(work_dir).name, jid, dependency))
            return jid

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            return None

    # LIVE mode: cp2k_reftraj awaits completion -> cp2k_to_ase MUST receive dependency=None
    live_runner = _Recorder()
    live_results = PipelineOrchestrator(
        get_default_registry(), cfg, tmp_path, cfg_path, dry_run=False, slurm_runner=live_runner
    ).run(["cp2k_reftraj", "cp2k_to_ase"])
    assert live_results[0].jobs_completed is True
    assert live_results[1].jobs_completed is True
    assert live_runner.calls == [
        ("04_REFTRAJ", "501", None),
        ("05_XYZ_TO_ASE", "502", None),
    ]

    # DRY-RUN mode: preserve synthetic DRYRUN dependency preview
    dry_runner = _Recorder()
    dry_results = PipelineOrchestrator(
        get_default_registry(), cfg, tmp_path, cfg_path, dry_run=True, slurm_runner=dry_runner
    ).run(["cp2k_reftraj", "cp2k_to_ase"])
    assert dry_results[0].jobs_completed is False
    assert dry_runner.calls == [
        ("04_REFTRAJ", "DRYRUN:04_REFTRAJ/reftraj_myjob.sh", None),
        ("05_XYZ_TO_ASE", "DRYRUN:05_XYZ_TO_ASE/conversion_myjob.sh", "afterok:DRYRUN:04_REFTRAJ/reftraj_myjob.sh"),
    ]


def test_mace_training_script_checks_phase1_phase2_exit_codes_and_isolates_nvrtc_cache(
    tmp_path: Path, make_v2_config
) -> None:
    """Fix 2: training_1_myjob.sh checks P1/P2 exit codes and isolates NVRTC cache per seed/job."""
    (tmp_path / "mpa.model").write_text("dummy", encoding="utf-8")
    (tmp_path / "pt.xyz").write_text("dummy", encoding="utf-8")
    conv_dir = tmp_path / "05_XYZ_TO_ASE"
    conv_dir.mkdir(parents=True, exist_ok=True)
    (conv_dir / "all_data_active_learning.extxyz").write_text(
        "1\n\nSi 0 0 0\n", encoding="utf-8", newline="\n"
    )
    cfg_path, _ = make_v2_config(runs=[{"id": 1, "name": "seed1", "seed": 777}])
    cfg = load_config(cfg_path)
    cfg["cluster"]["nvrtc_cache_dir"] = "/scratch/user/.cache/cueq_nvrtc"

    PipelineOrchestrator(get_default_registry(), cfg, tmp_path, cfg_path, dry_run=True).run(
        ["mace_training"]
    )
    sh_path = tmp_path / "06_MACE_TRAINING" / "run_seed_777" / "training_1_myjob.sh"
    sh_text = sh_path.read_text(encoding="utf-8")
    assert b"\r\n" not in sh_path.read_bytes()

    # Per-seed / per-job NVRTC cache isolation preserving configured base path
    assert 'CUEQ_CACHE_BASE="/scratch/user/.cache/cueq_nvrtc"' in sh_text
    assert 'export CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR="${CUEQ_CACHE_BASE}/seed_777_job_${SLURM_JOB_ID:-local}"' in sh_text

    # Phase 1 exit code handling distinguishes intentional Stopping optimization vs crash
    assert "STOPPED_BY_SIGNAL=0" in sh_text
    assert "STOPPED_BY_SIGNAL=1" in sh_text
    assert "wait $MACE_PID\nP1_RC=$?" in sh_text
    assert 'if [ "$STOPPED_BY_SIGNAL" -eq 0 ] && [ "$P1_RC" -ne 0 ]; then' in sh_text
    assert 'exit "$P1_RC"' in sh_text
    assert sh_text.index('exit "$P1_RC"') < sh_text.index('echo "Starting final phase')

    # Phase 2 exit code handling guards final success banner
    assert "P2_RC=$?" in sh_text
    assert 'if [ "$P2_RC" -ne 0 ]; then' in sh_text
    assert 'exit "$P2_RC"' in sh_text
    assert sh_text.index('exit "$P2_RC"') < sh_text.index('echo "Job completed successfully!"')


def _install_fake_ase_and_dscribe(monkeypatch, frames, read_calls, create_calls, written_outputs):
    fake_ase = types.ModuleType("ase")
    fake_ase_io = types.ModuleType("ase.io")

    def _fake_read(filename, format=None, index=":"):
        read_calls.append((str(filename), str(index)))
        if str(filename).endswith("selected_thr.extxyz"):
            return [f for _, flist in written_outputs for f in flist]
        return list(frames)

    def _fake_write(filename, structures, append=False):
        slist = structures if isinstance(structures, list) else [structures]
        if append and written_outputs and written_outputs[-1][0] == str(filename):
            written_outputs[-1][1].extend(slist)
        else:
            written_outputs.append((str(filename), list(slist)))

    fake_ase_io.read = _fake_read
    fake_ase_io.write = _fake_write
    fake_ase.io = fake_ase_io

    class _FakeSOAP:
        def __init__(self, **kwargs):
            pass

        def create(self, cfg_slice, ctr_slice, n_jobs=1):
            create_calls.append(len(cfg_slice))
            return np.vstack([s.vec for s in cfg_slice])

    fake_dscribe = types.ModuleType("dscribe")
    fake_dscribe_desc = types.ModuleType("dscribe.descriptors")
    fake_dscribe_desc.SOAP = _FakeSOAP
    fake_dscribe.descriptors = fake_dscribe_desc

    monkeypatch.setitem(sys.modules, "ase", fake_ase)
    monkeypatch.setitem(sys.modules, "ase.io", fake_ase_io)
    monkeypatch.setitem(sys.modules, "dscribe", fake_dscribe)
    monkeypatch.setitem(sys.modules, "dscribe.descriptors", fake_dscribe_desc)


def test_soap_filter_cold_start_threshold_and_batched_progress_resume(
    tmp_path: Path, monkeypatch
) -> None:
    """Fix 3: Cold-start threshold uses frame 0 only (no double-read / self-masking) + batched progress."""
    # Create 250 frames: 0 is seed, 50 & 200 are orthogonal novel structures, rest are near-duplicates of 0
    frames = [_DummyAtoms(0, [1.0, 0.0, 0.0])]
    for i in range(1, 250):
        if i == 50:
            frames.append(_DummyAtoms(i, [0.0, 1.0, 0.0]))
        elif i == 200:
            frames.append(_DummyAtoms(i, [0.0, 0.0, 1.0]))
        else:
            frames.append(_DummyAtoms(i, [1.0, 0.0, 0.0]))

    read_calls: list[tuple[str, str]] = []
    create_calls: list[int] = []
    written_outputs: list[tuple[str, list[_DummyAtoms]]] = []
    _install_fake_ase_and_dscribe(monkeypatch, frames, read_calls, create_calls, written_outputs)

    progress_writes: list[tuple[int, int]] = []
    real_writer = soap_worker.write_soap_progress

    def _spy_write(pf, idx: int, sel: int) -> None:
        progress_writes.append((idx, sel))
        real_writer(pf, idx, sel)

    monkeypatch.setattr(soap_worker, "write_soap_progress", _spy_write)

    out_path = tmp_path / "selected_thr.extxyz"
    prog_path = tmp_path / "soap_progress.txt"
    summary_path = tmp_path / "soap_summary.txt"

    cfg_step = {
        "training_data_file": "same_cold_start.xyz",
        "new_data_file": "same_cold_start.xyz",
        "output_file": str(out_path),
        "progress_file": str(prog_path),
        "summary_file": str(summary_path),
        "training_index": ":",
        "new_data_index": "::1",
        "selection_mode": "threshold",
        "n_jobs": 1,
        "zeta": 1,
        "threshold": 0.99,
        "species": ["Si", "O"],
        "r_cut": 5.0,
        "n_max": 4,
        "l_max": 4,
        "average": "inner",
        "sparse": False,
        "box_size": "from_file",
        "centers": [0],
    }

    compute_soap_kernel_for_new_structures(cfg_step)

    # Read input file ONLY ONCE (no second read for training_structures)
    assert len(read_calls) == 1
    assert create_calls == [1, 249]  # frame 0 seed + 249 remaining candidates
    selected_ids = [f.frame_id for _, flist in written_outputs for f in flist]
    assert selected_ids == [0, 50, 200]

    # Progress written in batches (seed 0 + selected 50,200 + 100-step markers 99,199 + final 249)
    assert len(progress_writes) < 10
    assert progress_writes[0] == (0, 1)
    assert progress_writes[-1] == (249, 3)
    assert prog_path.read_text(encoding="utf-8") == "idx=249 selected=3\n"
    assert parse_soap_progress(prog_path) == (249, 3)

    summary_txt = summary_path.read_text(encoding="utf-8")
    assert "Cold-start             : True" in summary_txt
    assert "Initial train count    : 1" in summary_txt
    assert "Structures selected    : 3" in summary_txt

    # Test legacy plain-int progress parsing & resume from idx=100 (should evaluate 101..249 and pick 200 only)
    legacy_prog = tmp_path / "legacy_progress.txt"
    legacy_prog.write_text("100", encoding="utf-8")
    assert parse_soap_progress(legacy_prog) == (100, 0)

    out_resume = tmp_path / "selected_thr.extxyz"
    out_resume.write_text("dummy_nonempty", encoding="utf-8")
    written_outputs[:] = [(str(out_resume), [frames[0], frames[50]])]
    read_calls.clear()
    create_calls.clear()

    cfg_resume = dict(cfg_step)
    cfg_resume["progress_file"] = str(legacy_prog)
    compute_soap_kernel_for_new_structures(cfg_resume)
    selected_after_resume = [f.frame_id for _, flist in written_outputs for f in flist]
    assert selected_after_resume == [0, 50, 200]
    assert parse_soap_progress(legacy_prog) == (249, 3)

    # Also confirm write_soap_progress / parse_soap_progress round-trip with explicit LF
    write_soap_progress(legacy_prog, 123, 7)
    assert b"\r\n" not in legacy_prog.read_bytes()
    assert parse_soap_progress(legacy_prog) == (123, 7)


def test_render_slurm_script_exports_pythonunbuffered_without_duplicates() -> None:
    """Fix 4: render_slurm_script always exports PYTHONUNBUFFERED=1 without duplicating keys."""
    slurm_cfg = {"partition": "dcgp_usr_prod", "time": "00:10:00"}

    # Default: PYTHONUNBUFFERED=1 exported automatically
    sh_default = render_slurm_script(slurm_cfg, "python3 -m test")
    assert sh_default.count("export PYTHONUNBUFFERED=") == 1
    assert "export PYTHONUNBUFFERED=1" in sh_default

    # Explicit in extra_env: no duplicate export line, override preserved
    sh_override = render_slurm_script(
        slurm_cfg,
        "python3 -m test",
        extra_env={"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4"},
    )
    assert sh_override.count("export PYTHONUNBUFFERED=") == 1
    assert "export OMP_NUM_THREADS=4" in sh_override
