"""Offline tests for Spec 10b: colvar_fill, cv_space_id protection, and cp2k_prep chaining."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import yaml

from leyla.blocks.colvar_fill.worker import run_colvar_fill
from leyla.blocks.cp2k_reftraj.chunking import read_xyz_frames_with_metadata, write_chunks_and_manifest
from leyla.blocks.cp2k_reftraj.prep_worker import run_cp2k_prep
from leyla.blocks.cp2k_to_ase.worker import process_cp2k_directories
from leyla.cli import main as cli_main
from leyla.core.checker import run_preflight_checks
from leyla.core.colvar import parse_colvar_file, read_xyz_frame_headers, select_colvar_fill_frames
from leyla.core.config import ConfigError, load_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import MAIN_PIPELINE_ORDER, get_default_registry
from leyla.core.slurm import SlurmRunner
from leyla.core.state import collect_status_report


def _write_colvar(path: Path, rows: list[tuple[float, float, float]]) -> Path:
    lines = ["#! FIELDS time deep.node-0 deep.node-1"]
    for t, c0, c1 in rows:
        lines.append(f"{t:.3f} {c0:.6f} {c1:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _write_xyz(path: Path, entries: list[tuple[int | None, dict[str, str]]], pos_shift: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, (orig_idx, kv) in enumerate(entries):
        parts = ['Lattice="10 0 0 0 10 0 0 0 10"', "Properties=species:S:1:pos:R:3"]
        if orig_idx is not None:
            parts.append(f"orig_frame_index={orig_idx}")
        for k, v in kv.items():
            parts.append(f"{k}={v}")
        lines.append("1")
        lines.append(" ".join(parts))
        lines.append(f"Si {pos_shift + 0.1 * idx:.3f} 0.0 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def test_strategy_highest_safe_uncertainty_fallback_random_and_max_added_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 2x2 grid covering [0, 1] x [0, 1] with n_bins=2 -> 4 cells:
    # Cell (0,0): covered by SOAP (frame 0)
    # Cell (1,0): frames 1 (sigma=0.05), 2 (sigma=0.18 <= 0.20), 3 (sigma=0.45 > 0.20) -> best safe = 2
    # Cell (0,1): frames 4 (sigma=0.30 > 0.20), 5 (sigma=0.50 > 0.20) -> all unsafe: fallback = 4
    # Cell (1,1): frames 6 (sigma=0.12 <= 0.20), 7 (sigma=0.19 <= 0.20) -> best safe = 7
    colvar_path = _write_colvar(
        tmp_path / "COLVAR",
        [
            (0.0, 0.00, 0.00),  # 0 -> (0, 0)
            (0.1, 1.00, 0.00),  # 1 -> (1, 0)
            (0.2, 0.90, 0.10),  # 2 -> (1, 0)
            (0.3, 0.85, 0.15),  # 3 -> (1, 0)
            (0.4, 0.10, 0.90),  # 4 -> (0, 1)
            (0.5, 0.15, 0.95),  # 5 -> (0, 1)
            (0.6, 0.90, 0.90),  # 6 -> (1, 1)
            (0.7, 1.00, 1.00),  # 7 -> (1, 1)
        ],
    )
    cv_data = parse_colvar_file(colvar_path, stride=1)
    uncs = {0: 0.08, 1: 0.05, 2: 0.18, 3: 0.45, 4: 0.30, 5: 0.50, 6: 0.12, 7: 0.19}

    # 1) highest_safe_uncertainty + fallback=True -> picks [2, 4, 7] and warns on cell (0,1)
    res_fb = select_colvar_fill_frames(
        cv_data,
        ["deep.node-0", "deep.node-1"],
        covered_orig_indices={0},
        uncertainties_by_frame=uncs,
        frames_per_cell=1,
        strategy="highest_safe_uncertainty",
        max_uncertainty=0.20,
        fallback_lowest_if_all_above_max=True,
        n_bins=2,
        cv_bounds=[[0.0, 1.0], [0.0, 1.0]],
    )
    assert res_fb["selected_orig_indices"] == [2, 4, 7]
    assert res_fb["fallback_cells_used"] == 1
    assert res_fb["skipped_unsafe_cells"] == 0
    assert "above max_uncertainty=0.2" in capsys.readouterr().out

    # 2) fallback=False -> skips unsafe cell (0,1), picking [2, 7]
    res_skip = select_colvar_fill_frames(
        cv_data,
        ["deep.node-0", "deep.node-1"],
        covered_orig_indices={0},
        uncertainties_by_frame=uncs,
        frames_per_cell=1,
        strategy="highest_safe_uncertainty",
        max_uncertainty=0.20,
        fallback_lowest_if_all_above_max=False,
        n_bins=2,
        cv_bounds=[[0.0, 1.0], [0.0, 1.0]],
    )
    assert res_skip["selected_orig_indices"] == [2, 7]
    assert res_skip["skipped_unsafe_cells"] == 1

    # 3) max_added_frames=1 prioritizes highest safe sigma (frame 7 with sigma=0.19 > frame 2 with 0.18)
    res_cap = select_colvar_fill_frames(
        cv_data,
        ["deep.node-0", "deep.node-1"],
        covered_orig_indices={0},
        uncertainties_by_frame=uncs,
        frames_per_cell=1,
        max_added_frames=1,
        strategy="highest_safe_uncertainty",
        max_uncertainty=0.20,
        fallback_lowest_if_all_above_max=True,
        n_bins=2,
        cv_bounds=[[0.0, 1.0], [0.0, 1.0]],
    )
    assert res_cap["selected_orig_indices"] == [7]
    assert res_cap["n_candidates_before_cap"] == 3
    assert res_cap["truncated_by_cap"] is True

    # 4) cold-start random (no uncertainties) + seed determinism + max_added_frames=2
    r1 = select_colvar_fill_frames(
        cv_data,
        ["deep.node-0", "deep.node-1"],
        covered_orig_indices={0},
        uncertainties_by_frame=None,
        frames_per_cell=1,
        max_added_frames=2,
        strategy="random",
        seed=42,
        n_bins=2,
        cv_bounds=[[0.0, 1.0], [0.0, 1.0]],
    )
    r2 = select_colvar_fill_frames(
        cv_data,
        ["deep.node-0", "deep.node-1"],
        covered_orig_indices={0},
        uncertainties_by_frame=None,
        frames_per_cell=1,
        max_added_frames=2,
        strategy="random",
        seed=42,
        n_bins=2,
        cv_bounds=[[0.0, 1.0], [0.0, 1.0]],
    )
    assert len(r1["selected_orig_indices"]) == 2
    assert r1["selected_orig_indices"] == r2["selected_orig_indices"]


def test_cv_space_id_mismatch_and_use_previous_cv_headers_false(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Stub fake matplotlib for colvar_viz
    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_colors = types.ModuleType("matplotlib.colors")
    fake_colors.LogNorm = lambda vmin=1.0, vmax=10.0: (vmin, vmax)  # type: ignore[attr-defined]
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_fig = types.SimpleNamespace(
        colorbar=lambda *a, **kw: types.SimpleNamespace(set_label=lambda *x: None),
        tight_layout=lambda: None,
        savefig=lambda p, *a, **kw: Path(p).write_bytes(b"PNG"),
    )
    fake_ax = types.SimpleNamespace(
        hist=lambda *a, **kw: None,
        plot=lambda *a, **kw: None,
        imshow=lambda *a, **kw: None,
        contour=lambda *a, **kw: None,
        scatter=lambda *a, **kw: None,
        set_xlim=lambda *a, **kw: None,
        set_ylim=lambda *a, **kw: None,
        set_xlabel=lambda *a, **kw: None,
        set_ylabel=lambda *a, **kw: None,
        set_title=lambda *a, **kw: None,
        legend=lambda *a, **kw: None,
        grid=lambda *a, **kw: None,
    )
    fake_cmap = types.SimpleNamespace(copy=lambda: types.SimpleNamespace(set_bad=lambda *a: None))
    fake_plt.subplots = lambda *a, **kw: (fake_fig, fake_ax)  # type: ignore[attr-defined]
    fake_plt.get_cmap = lambda *a, **kw: fake_cmap  # type: ignore[attr-defined]
    fake_plt.close = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_mpl.colors = fake_colors  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.colors", fake_colors)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    cfg_path, cfg = make_v2_config()
    _write_colvar(tmp_path / "COLVAR", [(0.0, 0.0, 0.0), (0.1, 1.0, 1.0)])
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(0, {}), (1, {})])
    _write_xyz(tmp_path / "03_SOAP" / "selected_with_soap_final.extxyz", [(0, {"uncertainty": "0.08"})])

    # Historical dataset carrying legacy cv_space_id="old_space" covering (1.0, 1.0)
    hist_xyz = tmp_path / "03_SOAP" / "hist_train.extxyz"
    _write_xyz(hist_xyz, [(None, {"cv_0": "1.0", "cv_1": "1.0", "cv_space_id": "old_space"})])
    cfg["blocks"]["soap_filter"]["training_data_file"] = "hist_train.extxyz"
    cfg["blocks"]["colvar_fill"] = {
        "enabled": True,
        "colvar_file": "COLVAR",
        "cv_columns": ["deep.node-0", "deep.node-1"],
        "cv_space_id": "new_space_v2",
        "use_previous_cv_headers": True,
        "n_bins": 2,
    }
    cfg["transversal"] = {
        "colvar_viz": {
            "colvar_file": "COLVAR",
            "cv_columns": ["deep.node-0", "deep.node-1"],
            "cv_space_id": "new_space_v2",
            "use_previous_cv_headers": True,
            "n_bins": 2,
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = load_config(cfg_path)

    # A) cv_space_id mismatch ignores legacy coordinates with WARNING in BOTH colvar_fill and colvar_viz
    res_fill_mis = run_colvar_fill(loaded, tmp_path, tmp_path / "03B_COLVAR_FILL")
    out_txt = capsys.readouterr().out
    assert "WARNING" in out_txt and "cv_space_id mismatch" in out_txt
    assert res_fill_mis["ignored_prev_cv_headers"] == 1
    assert res_fill_mis["added_frames"] == 1  # Cell (1,1) wasn't treated as covered

    assert cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)]) == 0
    viz_res = json.loads((tmp_path / "COLVAR_VIZ" / "colvar_viz_results.json").read_text(encoding="utf-8"))
    assert viz_res["ignored_prev_cv_headers"] == 1
    assert viz_res["counts"]["dataset_old"] == 0

    # B) Matching cv_space_id="old_space" with use_previous_cv_headers=True marks cell (1,1) covered -> added=0
    cfg["blocks"]["colvar_fill"]["cv_space_id"] = "old_space"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    res_match = run_colvar_fill(load_config(cfg_path), tmp_path, tmp_path / "03B_MATCH")
    assert res_match["ignored_prev_cv_headers"] == 0
    assert res_match["added_frames"] == 0

    # C) Matching cv_space_id + use_previous_cv_headers=False ignores them cleanly with WARNING
    cfg["blocks"]["colvar_fill"]["use_previous_cv_headers"] = False
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    res_disabled = run_colvar_fill(load_config(cfg_path), tmp_path, tmp_path / "03B_DISABLED")
    assert "use_previous_cv_headers=false" in capsys.readouterr().out
    assert res_disabled["ignored_prev_cv_headers"] == 1
    assert res_disabled["added_frames"] == 1


def test_end_to_end_metadata_propagation_through_reftraj_and_cp2k_to_ase(
    tmp_path: Path, make_v2_config
) -> None:
    cfg_path, cfg = make_v2_config()
    _write_colvar(
        tmp_path / "COLVAR",
        [
            (0.0, 0.0, 0.0),  # 0 (SOAP)
            (0.1, 0.1, 0.1),  # 1 (SOAP - will be skipped by CP2K SCF)
            (0.2, 1.0, 0.0),  # 2 (colvar_fill)
            (0.3, 0.0, 1.0),  # 3 (colvar_fill - will be rejected by MAD outlier filter)
            (0.4, 1.0, 1.0),  # 4 (colvar_fill - survives)
        ],
    )
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(i, {}) for i in range(5)])
    _write_xyz(
        tmp_path / "02_MACE_CALCULATOR" / "traj-std.xyz",
        [(i, {"uncertainty": f"{0.05 + 0.02 * i:.4f}"}) for i in range(5)],
    )
    _write_xyz(
        tmp_path / "03_SOAP" / "selected_with_soap_final.extxyz",
        [(0, {"uncertainty": "0.05"}), (1, {"uncertainty": "0.07"})],
    )
    cfg["blocks"]["colvar_fill"] = {
        "enabled": True,
        "colvar_file": "COLVAR",
        "cv_columns": ["deep.node-0", "deep.node-1"],
        "cv_space_id": "test_cv_v1",
        "n_bins": 2,
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = load_config(cfg_path)

    fill_res = run_colvar_fill(loaded, tmp_path, tmp_path / "03B_COLVAR_FILL")
    assert fill_res["soap_frames"] == 2
    assert fill_res["added_frames"] == 3
    combined_path = Path(fill_res["combined_xyz"])

    # Split combined_for_cp2k.xyz across 2 chunks (chunk_000: frames [0, 1, 2]; chunk_001: frames [3, 4])
    ref_dir = tmp_path / "04_REFTRAJ"
    frames_meta = read_xyz_frames_with_metadata(combined_path)
    inp_tpl = "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\n"
    write_chunks_and_manifest(
        frames_meta,
        ref_dir,
        "combined.xyz",
        "custom_reftraj.inp",
        inp_tpl,
        n_chunks=2,
    )

    # Chunk 0: local_snap=1 converged, local_snap=2 skipped (SCF), run_1 converged local_snap=3 (orig=2)
    c0 = ref_dir / "chunk_000"
    (c0 / "cha_MD-1.ener").write_text("# Step\n0\n", encoding="utf-8", newline="\n")
    (c0 / "cha_MD-pos-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c0 / "cha_MD-forces-frc-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c0 / "output").write_text("ok\n", encoding="utf-8", newline="\n")
    c0_r1 = c0 / "run_1"
    c0_r1.mkdir()
    (c0_r1 / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 3\nLAST_SNAPSHOT 3\n",
        encoding="utf-8",
        newline="\n",
    )
    (c0_r1 / "cha_MD-1.ener").write_text("# Step\n0\n", encoding="utf-8", newline="\n")
    (c0_r1 / "cha_MD-pos-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c0_r1 / "cha_MD-forces-frc-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c0_r1 / "output").write_text("ok\n", encoding="utf-8", newline="\n")
    (c0 / "chunk_status.json").write_text(json.dumps({"chunk_id": "chunk_000", "status": "COMPLETED"}), encoding="utf-8")

    # Chunk 1: local_snap=1 (orig=3 -> high energy outlier), local_snap=2 (orig=4 -> normal)
    c1 = ref_dir / "chunk_001"
    (c1 / "cha_MD-1.ener").write_text("# Step\n0\n1\n", encoding="utf-8", newline="\n")
    (c1 / "cha_MD-pos-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c1 / "cha_MD-forces-frc-1.xyz").write_text("dummy\n", encoding="utf-8", newline="\n")
    (c1 / "output").write_text("ok\n", encoding="utf-8", newline="\n")
    (c1 / "chunk_status.json").write_text(json.dumps({"chunk_id": "chunk_001", "status": "COMPLETED"}), encoding="utf-8")

    # Empty run_2 directory (should be skipped cleanly)
    (c1 / "run_2").mkdir()

    def _mock_convert(dpath: Path, _out: str) -> Path:
        out = dpath / "all_data.extxyz"
        if dpath.name == "chunk_000":
            energies = [-10.0]  # orig=0
        elif dpath.name == "run_1":
            energies = [-10.2]  # orig=2
        elif dpath.name == "chunk_001":
            energies = [-999.0, -10.4]  # orig=3 (outlier), orig=4 (normal)
        else:
            raise AssertionError(f"Unexpected directory for mock conversion: {dpath}")
        lines = []
        for e in energies:
            lines.append("1")
            lines.append(f'energy={e} Properties=species:S:1:pos:R:3:forces:R:3')
            lines.append("Si 0.0 0.0 0.0 0.01 0.01 0.01")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return out

    ase_dir = tmp_path / "05_XYZ_TO_ASE"
    ase_dir.mkdir(exist_ok=True)
    # Stage chunks_manifest + chunk directories directly into ase_dir via symlink/copy for worker test
    from leyla.blocks.cp2k_to_ase.block import stage_cp2k_directory_selective

    stage_cp2k_directory_selective(ref_dir, ase_dir)

    final_ext = process_cp2k_directories(
        work_dir=ase_dir,
        final_output_name="all_data_active_learning.extxyz",
        files_to_keep=loaded["blocks"]["cp2k_to_ase"]["files_to_keep"],
        inp_file="custom_reftraj.inp",
        converter=_mock_convert,
        outlier_filter_cfg={
            "enabled": True,
            "method": "mad",
            "k": 3.0,
            "energy_mode": "energy_per_atom",
            "rejected_file": "rejected_outliers.extxyz",
            "summary_file": "outlier_filter_summary.txt",
        },
    )

    surviving_hdrs = read_xyz_frame_headers(final_ext)
    # Orig=0 (soap), orig=2 (colvar), orig=4 (colvar) survived; orig=1 skipped by CP2K; orig=3 rejected by MAD
    assert [h["orig_frame_index"] for h in surviving_hdrs] == [0, 2, 4]
    assert [h["kv"]["selection_source"] for h in surviving_hdrs] == ["soap", "colvar", "colvar"]
    assert all(h["kv"]["cv_space_id"] == "test_cv_v1" for h in surviving_hdrs)
    assert surviving_hdrs[1]["kv"]["cv_0"] == pytest.approx(1.0)
    assert surviving_hdrs[1]["kv"]["cv_1"] == pytest.approx(0.0)
    assert surviving_hdrs[2]["kv"]["cv_0"] == pytest.approx(1.0)
    assert surviving_hdrs[2]["kv"]["cv_1"] == pytest.approx(1.0)

    soap_sep = read_xyz_frame_headers(ase_dir / "new_frames_soap.extxyz")
    colvar_sep = read_xyz_frame_headers(ase_dir / "new_frames_colvar.extxyz")
    assert [h["orig_frame_index"] for h in soap_sep] == [0]
    assert [h["orig_frame_index"] for h in colvar_sep] == [2, 4]

    summary_txt = (ase_dir / "outlier_filter_summary.txt").read_text(encoding="utf-8")
    assert "soap   -> surviving=1, rejected_outliers=0" in summary_txt
    assert "colvar -> surviving=2, rejected_outliers=1" in summary_txt


def test_chaining_1_to_8_with_cp2k_prep_empty_chunks_and_max_frames_error(
    tmp_path: Path, make_v2_config
) -> None:
    cfg_path, cfg = make_v2_config()
    _write_colvar(tmp_path / "COLVAR", [(0.0, 0.0, 0.0), (0.1, 1.0, 1.0)])
    (tmp_path / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")
    (tmp_path / "m1.model").write_text("m1", encoding="utf-8")
    (tmp_path / "m2.model").write_text("m2", encoding="utf-8")
    (tmp_path / "mpa.model").write_text("mpa", encoding="utf-8")
    (tmp_path / "pt.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (tmp_path / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8")
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\nTRAJ_FILE_NAME selected.xyz\n",
        encoding="utf-8",
    )

    cfg["blocks"]["colvar_fill"] = {
        "enabled": True,
        "colvar_file": "COLVAR",
        "cv_columns": ["deep.node-0", "deep.node-1"],
        "n_bins": 2,
    }
    cfg["blocks"]["cp2k_reftraj"]["n_chunks"] = 3
    cfg["blocks"]["cp2k_reftraj"]["max_frames_per_chunk"] = None
    cfg["blocks"]["cp2k_reftraj"]["traj_file"] = "selected.xyz"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = load_config(cfg_path)

    class _RecordingRunner(SlurmRunner):
        def __init__(self) -> None:
            self.seq = 0
            self.calls: list[tuple[str, str, str | None]] = []

        def submit_job(self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None) -> str:
            self.seq += 1
            jid = f"JOB_{self.seq}"
            self.calls.append((f"{Path(work_dir).name}/{job_file}", jid, dependency))
            return jid

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            for desc in job_dict.values():
                if "Step 1" in desc:
                    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(0, {}), (1, {})])
                elif "Step 2" in desc:
                    _write_xyz(tmp_path / "02_MACE_CALCULATOR" / "traj-above-thresh.xyz", [(0, {})])

    # 1) Full chaining 1 -> 6 in DRY-RUN verifies exact afterok DAG through colvar_fill & cp2k_prep
    runner = _RecordingRunner()
    orch = PipelineOrchestrator(
        get_default_registry(),
        loaded,
        tmp_path,
        cfg_path,
        dry_run=True,
        slurm_runner=runner,
    )
    results = orch.run(["lammps_to_xyz", "mace_uncertainty", "soap_filter", "colvar_fill", "cp2k_reftraj", "cp2k_to_ase"])
    by_blk = {r.block_name: r for r in results}
    assert len(runner.calls) == 9  # lammps, mace_unc, soap, colvar_fill, cp2k_prep, chunk0, chunk1, chunk2, cp2k_to_ase
    assert runner.calls[3] == ("03B_COLVAR_FILL/colvar_fill_myjob.sh", "JOB_4", "afterok:JOB_3")
    assert runner.calls[4] == ("04_REFTRAJ/cp2k_prep_myjob.sh", "JOB_5", "afterok:JOB_4")
    assert runner.calls[5][2] == "afterok:JOB_5"
    assert runner.calls[6][2] == "afterok:JOB_5"
    assert runner.calls[7][2] == "afterok:JOB_5"
    assert runner.calls[8] == ("05_XYZ_TO_ASE/conversion_myjob.sh", "JOB_9", "afterok:JOB_6:JOB_7:JOB_8")
    assert by_blk["cp2k_reftraj"].metadata["deferred_prep"] is True
    assert by_blk["cp2k_reftraj"].metadata["prep_job_id"] == "JOB_5"

    # Also verify --dry-run 1 -> 8 builds cp2k_prep + 3 chunk scripts on a clean workspace
    ws_dry = tmp_path / "dry_1_to_8"
    ws_dry.mkdir()
    _write_colvar(ws_dry / "COLVAR", [(0.0, 0.0, 0.0), (0.1, 1.0, 1.0)])
    (ws_dry / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")
    (ws_dry / "m1.model").write_text("m1", encoding="utf-8")
    (ws_dry / "m2.model").write_text("m2", encoding="utf-8")
    (ws_dry / "mpa.model").write_text("mpa", encoding="utf-8")
    (ws_dry / "pt.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (ws_dry / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8")
    (ws_dry / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\nTRAJ_FILE_NAME selected.xyz\n",
        encoding="utf-8",
    )
    orch_dry = PipelineOrchestrator(get_default_registry(), loaded, ws_dry, cfg_path, dry_run=True)
    res_dry = orch_dry.run(list(MAIN_PIPELINE_ORDER))
    assert len(res_dry) == 9
    assert (ws_dry / "03B_COLVAR_FILL" / "colvar_fill_myjob.sh").is_file()
    assert (ws_dry / "04_REFTRAJ" / "cp2k_prep_myjob.sh").is_file()
    assert (ws_dry / "04_REFTRAJ" / "chunk_002" / "reftraj_myjob.sh").is_file()

    # Verify reftraj.sh.tpl contains fast-exit guard
    chunk0_sh = (tmp_path / "04_REFTRAJ" / "chunk_000" / "reftraj_myjob.sh").read_text(encoding="utf-8")
    assert '"COMPLETED"' in chunk0_sh and "exit 0" in chunk0_sh

    # 2) Execute prep_worker with 2 frames across n_chunks=4 -> chunk_002 & chunk_003 marked COMPLETED (empty_chunk)
    prep_ws = tmp_path / "prep_empty_ws"
    (prep_ws / "03B_COLVAR_FILL").mkdir(parents=True)
    comb_xyz = prep_ws / "03B_COLVAR_FILL" / "combined_for_cp2k.xyz"
    _write_xyz(comb_xyz, [(0, {"selection_source": "soap"}), (1, {"selection_source": "colvar"})])
    (prep_ws / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\nTRAJ_FILE_NAME selected.xyz\n",
        encoding="utf-8",
    )
    cfg["blocks"]["cp2k_reftraj"]["n_chunks"] = 4
    cfg_empty = tmp_path / "cfg_empty.yaml"
    cfg_empty.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    manifest = run_cp2k_prep(
        load_config(cfg_empty),
        prep_ws,
        prep_ws / "04_REFTRAJ",
        traj_path=comb_xyz,
    )
    assert manifest["n_chunks"] == 4
    assert [c["n_frames"] for c in manifest["chunks"]] == [1, 1, 0, 0]
    st2 = json.loads((prep_ws / "04_REFTRAJ" / "chunk_002" / "chunk_status.json").read_text(encoding="utf-8"))
    assert st2["status"] == "COMPLETED" and st2["empty_chunk"] is True

    # 3) max_frames_per_chunk in chained run raises clear ValueError + checker ERROR
    cfg["blocks"]["cp2k_reftraj"]["n_chunks"] = 1
    cfg["blocks"]["cp2k_reftraj"]["max_frames_per_chunk"] = 10
    bad_chain_path = tmp_path / "bad_chain.yaml"
    bad_chain_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    bad_loaded = load_config(bad_chain_path)
    orch_bad = PipelineOrchestrator(get_default_registry(), bad_loaded, tmp_path, bad_chain_path, dry_run=False)
    with pytest.raises(ValueError, match="max_frames_per_chunk"):
        orch_bad.run(["lammps_to_xyz", "soap_filter", "colvar_fill", "cp2k_reftraj"])

    chk = run_preflight_checks(
        bad_chain_path,
        tmp_path,
        block_names=["soap_filter", "colvar_fill", "cp2k_reftraj"],
    )
    assert any("max_frames_per_chunk" in iss.message and iss.severity == "ERROR" for iss in chk.issues)


def test_fail_fast_skip_when_disabled_status_funnel_and_cleaner_protection(
    tmp_path: Path, make_v2_config
) -> None:
    cfg_path, cfg = make_v2_config()

    # 1) Disabled colvar_fill is skipped cleanly without creating 03B_COLVAR_FILL
    ws_skip = tmp_path / "ws_skip"
    ws_skip.mkdir()
    (ws_skip / "traj.lammpstrj").write_text("ITEM: TIMESTEP\n0\n", encoding="utf-8")
    orch_skip = PipelineOrchestrator(
        get_default_registry(),
        load_config(cfg_path),
        ws_skip,
        cfg_path,
        dry_run=True,
    )
    res_skip = orch_skip.run(["lammps_to_xyz", "mace_uncertainty", "soap_filter", "colvar_fill"])
    assert [r.block_name for r in res_skip] == ["lammps_to_xyz", "mace_uncertainty", "soap_filter"]
    assert not (ws_skip / "03B_COLVAR_FILL").exists()

    # 2) Fail-fast when colvar_fill.enabled=true and COLVAR is missing
    cfg["blocks"]["colvar_fill"] = {
        "enabled": True,
        "colvar_file": "MISSING_COLVAR",
        "cv_columns": ["deep.node-0", "deep.node-1"],
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    orch_fail = PipelineOrchestrator(
        get_default_registry(),
        load_config(cfg_path),
        ws_skip,
        cfg_path,
        dry_run=False,
    )
    with pytest.raises(FileNotFoundError, match="MISSING_COLVAR"):
        orch_fail.run(["lammps_to_xyz", "soap_filter", "colvar_fill"])

    chk = run_preflight_checks(cfg_path, ws_skip, block_names=["soap_filter", "colvar_fill"])
    assert any("MISSING_COLVAR" in iss.message and iss.severity == "ERROR" for iss in chk.issues)

    # 3) Status Frame Funnel + leyla clean protection on 03B_COLVAR_FILL & 05_XYZ_TO_ASE split files
    ws_live = tmp_path / "ws_live"
    ws_live.mkdir()
    _write_colvar(ws_live / "COLVAR", [(0.0, 0.0, 0.0), (0.1, 1.0, 1.0), (0.2, 0.0, 1.0)])
    _write_xyz(ws_live / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(i, {}) for i in range(3)])
    _write_xyz(ws_live / "03_SOAP" / "selected_with_soap_final.extxyz", [(0, {})])
    cfg["blocks"]["colvar_fill"]["colvar_file"] = "COLVAR"
    cfg["blocks"]["colvar_fill"]["n_bins"] = 2
    cfg_live_path = ws_live / "leyla_config.yaml"
    cfg_live_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded_live = load_config(cfg_live_path)

    run_colvar_fill(loaded_live, ws_live, ws_live / "03B_COLVAR_FILL")
    st_rep = collect_status_report(loaded_live, ws_live, cfg_live_path, sync=False)
    assert "SOAP: 1 -> ColvarFill: +2 (3)" in st_rep["frame_funnel"]["text"]

    # Seed new_frames_soap.extxyz & new_frames_colvar.extxyz + tmp garbage and run clean --profile deep --apply
    (ws_live / "05_XYZ_TO_ASE").mkdir(exist_ok=True)
    (ws_live / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (ws_live / "05_XYZ_TO_ASE" / "new_frames_soap.extxyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (ws_live / "05_XYZ_TO_ASE" / "new_frames_colvar.extxyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    tmp_file = ws_live / "03B_COLVAR_FILL" / "scratch.tmp.123"
    tmp_file.write_text("tmp", encoding="utf-8")

    rc_clean = cli_main(
        [
            "clean",
            "--config",
            str(cfg_live_path),
            "--root",
            str(ws_live),
            "--profile",
            "deep",
            "--ignore-gates",
            "--apply",
        ]
    )
    assert rc_clean == 0
    assert not tmp_file.exists()
    assert (ws_live / "03B_COLVAR_FILL" / "combined_for_cp2k.xyz").is_file()
    assert (ws_live / "03B_COLVAR_FILL" / "colvar_added.xyz").is_file()
    assert (ws_live / "03B_COLVAR_FILL" / "colvar_fill.mapping.txt").is_file()
    assert (ws_live / "03B_COLVAR_FILL" / "colvar_fill_results.json").is_file()
    assert (ws_live / "03B_COLVAR_FILL" / "colvar_fill_summary.txt").is_file()
    assert (ws_live / "05_XYZ_TO_ASE" / "new_frames_soap.extxyz").is_file()
    assert (ws_live / "05_XYZ_TO_ASE" / "new_frames_colvar.extxyz").is_file()

    # Config validation checks on invalid colvar_fill options
    for mut in (
        {"max_added_frames": 0},
        {"frames_per_cell": 0},
        {"strategy": "bad_strat"},
    ):
        bad = yaml.safe_load(cfg_live_path.read_text(encoding="utf-8"))
        bad["blocks"]["colvar_fill"].update(mut)
        bp = tmp_path / "bad_fill.yaml"
        bp.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bp)


def test_disabled_colvar_fill_preserves_soap_dependency_and_single_chunk_prep_guard(
    tmp_path: Path, make_v2_config
) -> None:
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["colvar_fill"] = {"enabled": False}
    cfg["blocks"]["cp2k_reftraj"]["n_chunks"] = 1
    cfg["blocks"]["cp2k_reftraj"]["max_frames_per_chunk"] = None
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    loaded = load_config(cfg_path)

    _write_xyz(tmp_path / "02_MACE_CALCULATOR" / "traj-above-thresh.xyz", [(0, {}), (1, {})])
    (tmp_path / "pt.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (tmp_path / "coord.dat").write_text("Si 0 0 0\n", encoding="utf-8")
    (tmp_path / "custom_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\n",
        encoding="utf-8",
    )

    class _Recorder(SlurmRunner):
        def __init__(self) -> None:
            self.seq = 0
            self.calls: list[tuple[str, str, str | None]] = []

        def submit_job(self, job_file, work_dir, dry_run: bool = False, dependency: str | None = None) -> str:
            self.seq += 1
            jid = f"JOB_{self.seq}"
            self.calls.append((f"{Path(work_dir).name}/{job_file}", jid, dependency))
            return jid

        def wait_for_jobs(self, job_dict, poll_interval: int = 30, dry_run: bool = False) -> None:
            return None

    runner = _Recorder()
    orch = PipelineOrchestrator(
        get_default_registry(),
        loaded,
        tmp_path,
        cfg_path,
        dry_run=True,
        slurm_runner=runner,
    )
    results = orch.run(["soap_filter", "colvar_fill", "cp2k_reftraj", "cp2k_to_ase"])

    # colvar_fill was skipped without creating directory AND without clearing soap dependency
    assert not (tmp_path / "03B_COLVAR_FILL").exists()
    assert [r.block_name for r in results] == ["soap_filter", "cp2k_reftraj", "cp2k_to_ase"]
    assert runner.calls == [
        ("03_SOAP/soap_myjob.sh", "JOB_1", None),
        ("04_REFTRAJ/cp2k_prep_myjob.sh", "JOB_2", "afterok:JOB_1"),
        ("04_REFTRAJ/reftraj_myjob.sh", "JOB_3", "afterok:JOB_2"),
        ("05_XYZ_TO_ASE/conversion_myjob.sh", "JOB_4", "afterok:JOB_3"),
    ]
    assert results[1].job_ids == ["JOB_3"]

    # Render check for n_chunks=1 reftraj_myjob.sh: pure-Bash COMPLETED fast-exit guard, zero python/source/activate
    ref_sh = (tmp_path / "04_REFTRAJ" / "reftraj_myjob.sh").read_text(encoding="utf-8")
    assert '"COMPLETED"' in ref_sh and "exit 0" in ref_sh
    assert "python" not in ref_sh.lower()
    assert "source " not in ref_sh
    assert "activate" not in ref_sh

