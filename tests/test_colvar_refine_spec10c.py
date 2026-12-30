"""Offline unit and integration tests for Spec 10c (`colvar_refine` & `reference_mad`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from leyla.blocks.colvar_refine.block import ColvarRefineBlock, _parse_mae_errors_for_refine
from leyla.blocks.cp2k_to_ase.outlier_filter import run_outlier_filter
from leyla.blocks.cp2k_to_ase.worker import (
    _append_reference_dataset_atomically,
    _write_source_split_outputs,
    process_cp2k_directories,
)
from leyla.blocks.base import BlockContext
from leyla.core.checker import run_preflight_checks
from leyla.core.cleaner import build_clean_plan, execute_clean_plan
from leyla.core.colvar import (
    compute_mae_threshold,
    expand_neighbor_cells,
    parse_colvar_file,
    read_xyz_frame_headers,
    select_colvar_refine_frames,
)
from leyla.core.config import load_config, normalize_config, validate_config
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import get_default_registry
from leyla.core.slurm import SlurmRunner
from leyla.core.state import collect_status_report, format_status_report
from leyla.core.utils import write_text_lf


def _write_extxyz(path: Path, entries: list[tuple[int, float, float, str]]) -> Path:
    """Write synthetic 2-atom extxyz frames: `(orig_idx, energy_total_eV, fmax_eV_A, extra_kv)`."""
    lines: list[str] = []
    for orig_idx, energy, fmax, extra in entries:
        hdr = (
            f'Lattice="10 0 0 0 10 0 0 0 10" '
            f'Properties=species:S:1:pos:R:3:REF_forces:R:3 '
            f'REF_energy={energy:.6f} orig_frame_index={orig_idx}'
        )
        if extra:
            hdr += f" {extra}"
        lines.append("2")
        lines.append(hdr)
        lines.append(f"O 0.0 0.0 0.0 {fmax:.6f} 0.0 0.0")
        lines.append("H 0.0 0.0 1.0 0.0 0.0 0.0")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf(path, "\n".join(lines) + "\n")
    return path


def _write_colvar_grid(path: Path, n_frames: int = 100) -> Path:
    """Write a 10x10 2D COLVAR covering cv0, cv1 in [0.0, 9.0] deterministically."""
    lines = ["#! FIELDS time cv0 cv1"]
    for idx in range(n_frames):
        gx = idx % 10
        gy = idx // 10
        lines.append(f"{idx * 0.1:.3f} {float(gx):.4f} {float(gy):.4f}")
    write_text_lf(path, "\n".join(lines) + "\n")
    return path


def _write_traj_xyz(path: Path, n_frames: int = 100) -> Path:
    lines: list[str] = []
    for idx in range(n_frames):
        lines.append("2")
        lines.append(
            f'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 '
            f"orig_frame_index={idx}"
        )
        lines.append(f"O {idx * 0.01:.4f} 0.0 0.0")
        lines.append(f"H {idx * 0.01:.4f} 0.0 1.0")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf(path, "\n".join(lines) + "\n")
    return path


def _write_mae_dat(path: Path, rows: list[tuple[int, float, float]]) -> Path:
    """Write `per_frame_errors.dat`: rows = `(orig_frame_index, force_mae_meV_A, energy_abs_meV_atom)`."""
    lines = [
        "# frame_idx orig_frame_index n_atoms force_mae_meV_A force_rmse_meV_A force_max_meV_A energy_abs_err_meV_atom"
    ]
    for pos, (orig_idx, fmae_mev, e_mev) in enumerate(rows):
        lines.append(f"{pos} {orig_idx} 2 {fmae_mev:.4f} {fmae_mev:.4f} {fmae_mev:.4f} {e_mev:.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf(path, "\n".join(lines) + "\n")
    return path


def _write_base_config(root: Path, overrides: dict[str, Any] | None = None) -> Path:
    cfg: dict[str, Any] = {
        "project": {"name": "Spec10cTest", "generation": "AL1"},
        "cluster": {
            "env_activate": "auto",
            "python_bin": "auto",
            "mace_script": "auto",
            "mace_eval_script": "auto",
        },
        "blocks": {
            "lammps_to_xyz": {
                "dirname": "01_LAMMPS_TO_XYZ",
                "input_file": "dump.lammpstrj",
                "output_file": "traj.xyz",
                "lammps_types": [1, 2],
                "xyz_elements": ["O", "H"],
            },
            "mace_uncertainty": {
                "dirname": "02_MACE_CALCULATOR",
                "input_file": "traj.xyz",
                "output_file": "traj-std.xyz",
                "out_thresh": "traj-above-thresh.xyz",
                "threshold": 0.05,
                "threshold_max": 0.50,
            },
            "soap_filter": {
                "dirname": "03_SOAP",
                "training_data_file": "all_data_active_learning.extxyz",
                "new_data_file": "traj-above-thresh.xyz",
                "output_file": "selected_with_soap_final.extxyz",
            },
            "cp2k_reftraj": {
                "dirname": "04_REFTRAJ",
                "inp_file": "intermediate_reftraj.inp",
                "traj_file": "selected_with_soap_final.extxyz",
                "n_chunks": 1,
            },
            "cp2k_to_ase": {
                "dirname": "05_XYZ_TO_ASE",
                "final_output_name": "all_data_active_learning.extxyz",
                "inp_file": "intermediate_reftraj.inp",
            },
            "mace_training": {
                "dirname": "06_MACE_TRAINING",
                "restart_latest": True,
                "common_args": {
                    "train_file": "all_data_active_learning.extxyz",
                    "foundation_model": "foundation.model",
                    "pt_train_file": "pt.xyz",
                    "E0s": "{1:-12.6,8:-431.6}",
                },
                "runs": [{"id": 1, "name": "seed1", "seed": 42}],
            },
            "model_selection": {
                "dirname": "MODEL",
                "log_file": "auto",
            },
            "model_export": {
                "dirname": "08_MODEL_EXPORT",
                "formats": ["lammps_pt"],
                "models": [{"path": "auto", "label": "best_model", "head": "Default"}],
            },
        },
        "transversal": {
            "colvar_refine": {
                "dirname": "REFINEMENTS",
                "colvar_file": "COLVAR",
                "colvar_stride": 1,
                "cv_columns": ["cv0", "cv1"],
                "n_bins": 10,
                "cv_bounds": [[-0.5, 9.5], [-0.5, 9.5]],
                "frames_per_hotspot_cell": 1,
                "max_added_frames": 50,
                "mae_f_floor": 0.05,
            }
        },
    }
    if overrides:
        for sec, val in overrides.items():
            if sec == "transversal" and "colvar_refine" in val:
                cfg["transversal"]["colvar_refine"].update(val["colvar_refine"])
            else:
                cfg[sec] = val
    cfg_path = root / "leyla_config.yaml"
    write_text_lf(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


class _MockSlurmRunner(SlurmRunner):
    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []
        self._counter = 1000

    def submit_job(
        self,
        script_name: str,
        work_dir: Path,
        dry_run: bool = False,
        dependency: str | None = None,
    ) -> str:
        self._counter += 1
        jid = str(self._counter)
        self.submitted.append(
            {"job_id": jid, "script": script_name, "work_dir": str(work_dir), "dependency": dependency}
        )
        return jid

    def wait_for_jobs(self, job_map: dict[str, str], dry_run: bool = False) -> None:
        # Simulate async SLURM job completion materializing Step 5 dataset & Step 6 log/model
        for entry in self.submitted:
            if entry["job_id"] not in job_map:
                continue
            label = job_map[entry["job_id"]]
            if "Step 5" in label:
                ase_dir = Path(entry["work_dir"])
                ds = ase_dir / "all_data_active_learning.extxyz"
                if not ds.exists():
                    _write_extxyz(ds, [(33, -20.0, 0.5, 'selection_source="colvar_refine"')])
            elif "Step 6" in label or "training" in entry["script"].lower():
                run_dir = Path(entry["work_dir"])
                log_f = run_dir / "lammps.out"
                if not log_f.exists():
                    write_text_lf(
                        log_f,
                        "+---------------+------------+------------+\n"
                        "|  config_type  | RMSE E / meV | RMSE F / meV |\n"
                        "+---------------+------------+------------+\n"
                        "| valid_Default |    10.0    |    20.0    |\n"
                        "+---------------+------------+------------+\n",
                    )
                model_f = run_dir / "seed1.model"
                if not model_f.exists():
                    write_text_lf(model_f, "dummy_trained_model")
        return None


def test_1_reference_mad_read_only_and_append(tmp_path: Path) -> None:
    """reference_pool stabilizes median/MAD on (ref + new), rejects only new outliers, never mutates ref."""
    rng = np.random.default_rng(123)
    ref_energies = -20.0 + rng.normal(0.0, 0.04, size=100)  # E/N ~ -10.0 +/- 0.02
    ref_entries = [(i, float(e), 1.0, 'selection_source="soap"') for i, e in enumerate(ref_energies)]
    ref_path = _write_extxyz(tmp_path / "ref_pool.extxyz", ref_entries)
    ref_hash_before = hashlib.sha256(ref_path.read_bytes()).hexdigest()

    # 12 valid new frames + 3 extreme outliers
    new_entries = [
        (100 + i, float(-20.0 + rng.normal(0.0, 0.02)), 1.0, 'selection_source="colvar_refine"')
        for i in range(12)
    ]
    new_entries.extend(
        [
            (200, -10.0, 1.0, 'selection_source="colvar_refine"'),  # +5 eV/atom outlier
            (201, -30.0, 1.0, 'selection_source="colvar_refine"'),  # -5 eV/atom outlier
            (202, -40.0, 1.0, 'selection_source="colvar_refine"'),  # -10 eV/atom outlier
        ]
    )
    ase_dir = tmp_path / "05_XYZ_TO_ASE"
    new_path = _write_extxyz(ase_dir / "all_data_active_learning.extxyz", new_entries)

    res = run_outlier_filter(
        extxyz_path=new_path,
        work_dir=ase_dir,
        filter_cfg={
            "enabled": True,
            "method": "mad",
            "k": 3.5,
            "mad_reference_mode": "reference_pool",
            "reference_dataset_file": str(ref_path),
            "energy_mode": "energy_per_atom",
        },
        root_dir=tmp_path,
    )

    assert res["mad_reference_mode"] == "reference_pool"
    assert res["n_reference_frames"] == 100
    assert res["total"] == 15
    assert res["kept"] == 12
    assert res["rejected"] == 3

    # Reference file MUST be byte-for-byte untouched
    assert hashlib.sha256(ref_path.read_bytes()).hexdigest() == ref_hash_before
    # Summary mentions reference_pool & count
    summary = (ase_dir / "outlier_filter_summary.txt").read_text(encoding="utf-8")
    assert "MAD reference mode     : reference_pool" in summary
    assert "Reference pool size    : 100" in summary

    # Source split writes new_frames_refine.extxyz
    _write_source_split_outputs(
        final_output_path=new_path,
        work_dir=ase_dir,
        outlier_filter_cfg={"enabled": True, "rejected_file": "rejected_outliers.extxyz"},
    )
    refine_headers = read_xyz_frame_headers(ase_dir / "new_frames_refine.extxyz")
    assert len(refine_headers) == 12

    # Atomic append creates unified 112-frame dataset without mutating ref_pool
    _append_reference_dataset_atomically(new_path, ref_path)
    assert len(read_xyz_frame_headers(new_path)) == 112
    assert hashlib.sha256(ref_path.read_bytes()).hexdigest() == ref_hash_before

    # Missing reference dataset fails clearly
    with pytest.raises(FileNotFoundError, match="reference_dataset_file"):
        run_outlier_filter(
            extxyz_path=new_path,
            work_dir=ase_dir,
            filter_cfg={
                "enabled": True,
                "mad_reference_mode": "reference_pool",
                "reference_dataset_file": "does_not_exist.extxyz",
            },
            root_dir=tmp_path,
        )


def test_2_adaptive_mae_thresholds_and_zero_hotspot_guard(tmp_path: Path) -> None:
    """Verify relative_mae, mad (1.4826*MAD), absolute, and mae_f_floor zero-hotspot guard."""
    vals = np.array([0.02, 0.02, 0.03, 0.03, 0.04, 0.20])
    assert compute_mae_threshold(vals, mode="relative_mae", relative_factor=2.0, floor=0.05) == pytest.approx(
        max(0.05, 2.0 * float(np.mean(vals)))
    )
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    assert compute_mae_threshold(vals, mode="mad", mad_k=3.0, floor=0.0) == pytest.approx(
        med + 3.0 * 1.4826 * mad
    )
    assert compute_mae_threshold(vals, mode="absolute", absolute_min=0.08, floor=0.05) == pytest.approx(0.08)
    assert compute_mae_threshold(vals, mode="relative_mae", relative_factor=2.0, floor=0.50) == pytest.approx(0.50)

    # Full block run with ALL force MAEs below floor (20 meV/A = 0.02 eV/A < 0.05 eV/A)
    _write_colvar_grid(tmp_path / "COLVAR", 100)
    _write_traj_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", 100)
    mae_path = _write_mae_dat(
        tmp_path / "MAE_EVAL" / "m1" / "per_frame_errors.dat",
        [(i, 20.0, 5.0) for i in range(10)],
    )
    cfg_path = _write_base_config(
        tmp_path,
        {
            "transversal": {
                "colvar_refine": {
                    "mae_errors_file": str(mae_path),
                    "mae_threshold_mode": "relative_mae",
                    "mae_relative_factor": 1.0,
                    "mae_f_floor": 0.05,
                }
            }
        },
    )
    cfg = load_config(cfg_path)
    ctx = BlockContext(
        config=cfg,
        root_dir=tmp_path,
        work_dir=tmp_path / "REFINEMENTS",
        config_path=cfg_path,
        src_dir=tmp_path,
        dry_run=False,
    )
    res = ColvarRefineBlock().run(ctx)
    assert res.metadata["n_selected"] == 0
    assert res.metadata["round_created"] is False
    assert not (tmp_path / "REFINEMENTS" / "round_01").exists()


def test_3_combine_mode_neighbor_radius_qbc_band_and_warning(tmp_path: Path) -> None:
    """Verify or vs and, Chebyshev neighbor expansion, QBC band, cap, and Step 2 warning."""
    nbrs = expand_neighbor_cells({(0, 0)}, neighbor_radius=1, n_bins_per_dim=[10, 10])
    assert nbrs == {(0, 0), (0, 1), (1, 0), (1, 1)}

    colvar_path = _write_colvar_grid(tmp_path / "COLVAR", 100)
    colvar_data = parse_colvar_file(colvar_path)
    # MAE hot at cell (2, 2) -> idx 22; (8, 8) -> idx 88
    mae_errors = {
        "orig_indices": np.array([0, 1, 22, 88]),
        "force_mae_ev_a": np.array([0.01, 0.01, 0.25, 0.22]),
    }
    # QBC hot inside [0.05, 0.50] at cell (2, 2) -> idx 22 and cell (5, 5) -> idx 55; idx 77 above max
    qbc_unc = {22: 0.20, 55: 0.30, 77: 0.90}

    sel_or = select_colvar_refine_frames(
        colvar_data,
        ["cv0", "cv1"],
        mae_errors=mae_errors,
        qbc_uncertainties=qbc_unc,
        combine_mode="or",
        mae_threshold_mode="absolute",
        min_mae_f=0.10,
        mae_f_floor=0.05,
        qbc_min=0.05,
        qbc_max=0.50,
        neighbor_radius=0,
        frames_per_hotspot_cell=1,
        n_bins=10,
        cv_bounds=[[-0.5, 9.5], [-0.5, 9.5]],
    )
    assert set(sel_or["selected_orig_indices"]) == {22, 55, 88}

    sel_and = select_colvar_refine_frames(
        colvar_data,
        ["cv0", "cv1"],
        mae_errors=mae_errors,
        qbc_uncertainties=qbc_unc,
        combine_mode="and",
        mae_threshold_mode="absolute",
        min_mae_f=0.10,
        mae_f_floor=0.05,
        qbc_min=0.05,
        qbc_max=0.50,
        neighbor_radius=1,
        frames_per_hotspot_cell=1,
        max_added_frames=5,
        n_bins=10,
        cv_bounds=[[-0.5, 9.5], [-0.5, 9.5]],
    )
    assert sel_and["n_seed_hot_cells"] == 1
    assert sel_and["n_target_cells"] == 9
    assert sel_and["n_selected"] == 5
    assert sel_and["truncated_by_cap"] is True

    # Warning when post_qbc_xyz points inside 02_MACE_CALCULATOR/
    _write_traj_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", 100)
    pre_qbc = _write_extxyz(
        tmp_path / "02_MACE_CALCULATOR" / "traj-std.xyz",
        [(22, -20.0, 0.5, "uncertainty=0.25")],
    )
    cfg_path = _write_base_config(
        tmp_path,
        {"transversal": {"colvar_refine": {"post_qbc_xyz": str(pre_qbc)}}},
    )
    cfg = load_config(cfg_path)
    res = ColvarRefineBlock().run(
        BlockContext(
            config=cfg,
            root_dir=tmp_path,
            work_dir=tmp_path / "REFINEMENTS",
            config_path=cfg_path,
            src_dir=tmp_path,
        )
    )
    assert res.metadata["round_created"] is True
    assert res.metadata["warning"] is not None
    assert "pre-training" in res.metadata["warning"].lower()
    summary_txt = (tmp_path / "REFINEMENTS" / "round_01" / "colvar_refine_summary.txt").read_text(
        encoding="utf-8"
    )
    assert "[WARNING]" in summary_txt


def test_4_isolation_anti_leakage_round_config_and_auto_submit(tmp_path: Path) -> None:
    """Two sequential rounds remain isolated, disjoint, reference chained base datasets, and support dry-run/auto_submit."""
    _write_colvar_grid(tmp_path / "COLVAR", 100)
    _write_traj_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", 100)
    write_text_lf(
        tmp_path / "intermediate_reftraj.inp",
        "&GLOBAL\n  PROJECT TEST\n&END GLOBAL\n"
        "FIRST_SNAPSHOT 1\nLAST_SNAPSHOT 1\n"
        "TRAJ_FILE_NAME selected_with_soap_final.extxyz\n",
    )
    write_text_lf(tmp_path / "foundation.model", "dummy_model")
    write_text_lf(tmp_path / "pt.xyz", "dummy_pt\n")
    write_text_lf(tmp_path / "valid_rel.xyz", "dummy_valid\n")
    write_text_lf(tmp_path / "test_rel.xyz", "dummy_test\n")

    # Root dataset already contains frames 0..4
    root_ds = _write_extxyz(
        tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz",
        [(i, -20.0, 0.5, "") for i in range(5)],
    )
    root_ds_hash = hashlib.sha256(root_ds.read_bytes()).hexdigest()

    # Post-training QBC covers cell (1,1) -> 11, (2,2) -> 22, and neighbor cells
    post_qbc = _write_extxyz(
        tmp_path / "POST_QBC" / "post_qbc.xyz",
        [
            (2, -20.0, 0.5, "uncertainty=0.30"),   # already in root!
            (11, -20.0, 0.5, "uncertainty=0.30"),
            (22, -20.0, 0.5, "uncertainty=0.25"),
        ],
    )
    cfg_path = _write_base_config(
        tmp_path,
        {
            "transversal": {
                "colvar_refine": {
                    "post_qbc_xyz": str(post_qbc),
                    "neighbor_radius": 0,
                    "frames_per_hotspot_cell": 1,
                    "auto_submit": False,
                }
            }
        },
    )
    cfg = load_config(cfg_path)
    cfg["blocks"]["mace_training"]["common_args"]["valid_file"] = "valid_rel.xyz"
    cfg["blocks"]["mace_training"]["common_args"]["test_file"] = "test_rel.xyz"
    write_text_lf(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    # Round 1
    r1 = ColvarRefineBlock().run(
        BlockContext(
            config=cfg,
            root_dir=tmp_path,
            work_dir=tmp_path / "REFINEMENTS",
            config_path=cfg_path,
            src_dir=tmp_path,
        )
    )
    r1_dir = tmp_path / "REFINEMENTS" / "round_01"
    assert r1_dir.is_dir()
    r1_cands = [rec["orig_frame_index"] for rec in read_xyz_frame_headers(r1_dir / "candidates_for_cp2k.xyz")]
    assert set(r1_cands) == {11, 22}  # frame 2 excluded!

    # Validate generated round_01/leyla_config.yaml
    r1_cfg_path = r1_dir / "leyla_config.yaml"
    r1_cfg = load_config(r1_cfg_path)
    assert r1_cfg["blocks"]["colvar_fill"]["enabled"] is False
    assert r1_cfg["blocks"]["cp2k_to_ase"]["outlier_filter"]["mad_reference_mode"] == "reference_pool"
    assert r1_cfg["blocks"]["cp2k_to_ase"]["outlier_filter"]["append_reference_after_filter"] is True
    assert Path(r1_cfg["blocks"]["cp2k_to_ase"]["outlier_filter"]["reference_dataset_file"]).resolve() == root_ds.resolve()
    assert r1_cfg["blocks"]["mace_training"]["restart_latest"] is False
    assert r1_cfg["blocks"]["mace_training"]["common_args"]["train_file"] == "all_data_active_learning.extxyz"
    assert Path(r1_cfg["blocks"]["mace_training"]["common_args"]["foundation_model"]).is_absolute()
    assert Path(r1_cfg["blocks"]["mace_training"]["common_args"]["valid_file"]).resolve() == (tmp_path / "valid_rel.xyz").resolve()
    assert Path(r1_cfg["blocks"]["mace_training"]["common_args"]["test_file"]).resolve() == (tmp_path / "test_rel.xyz").resolve()
    assert r1_cfg["blocks"]["cp2k_reftraj"]["traj_file"] == "candidates_for_cp2k.xyz"
    assert "TRAJ_FILE_NAME candidates_for_cp2k.xyz" in (r1_dir / "intermediate_reftraj.inp").read_text(encoding="utf-8")
    assert r1_cfg["blocks"]["soap_filter"]["training_data_file"] == r1_cfg["blocks"]["soap_filter"]["new_data_file"]

    # Preflight `leyla check` inside isolated round_01 MUST report 0 errors
    chk = run_preflight_checks(
        config_path=r1_cfg_path,
        root_dir=r1_dir,
        block_names=["cp2k_reftraj", "cp2k_to_ase", "mace_training", "model_selection", "model_export"],
    )
    assert chk.errors == [], f"Unexpected preflight errors: {[e.message for e in chk.errors]}"

    # Dry-run orchestrator on round_01 Steps 4 -> 8 WITHOUT passing initial_inputs (standalone CLI parity)
    orch = PipelineOrchestrator(
        registry=get_default_registry(),
        config=r1_cfg,
        root_dir=r1_dir,
        config_path=r1_cfg_path,
        src_dir=tmp_path,
        dry_run=True,
    )
    dry_res = orch.run(
        ["cp2k_reftraj", "cp2k_to_ase", "mace_training", "model_selection", "model_export"],
    )
    assert len(dry_res) == 5

    # Simulate round_01 completed dataset -> round_02 must chain reference_dataset_file to round_01
    r1_ds = _write_extxyz(
        r1_dir / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz",
        [(i, -20.0, 0.5, "") for i in [0, 1, 2, 3, 4, 11, 22]],
    )
    # Add new QBC hotspot at 33 -> round_02 must skip 2, 11, 22 and pick only 33
    post_qbc2 = _write_extxyz(
        tmp_path / "POST_QBC" / "post_qbc2.xyz",
        [
            (11, -20.0, 0.5, "uncertainty=0.35"),
            (22, -20.0, 0.5, "uncertainty=0.35"),
            (33, -20.0, 0.5, "uncertainty=0.28"),
        ],
    )
    cfg2 = normalize_config(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    cfg2["transversal"]["colvar_refine"]["post_qbc_xyz"] = str(post_qbc2)
    cfg2["transversal"]["colvar_refine"]["auto_submit"] = True
    cfg2["blocks"]["colvar_refine"] = dict(cfg2["transversal"]["colvar_refine"])
    validate_config(cfg2)

    mock_runner = _MockSlurmRunner()
    r2 = ColvarRefineBlock().run(
        BlockContext(
            config=cfg2,
            root_dir=tmp_path,
            work_dir=tmp_path / "REFINEMENTS",
            config_path=cfg_path,
            src_dir=tmp_path,
            slurm_runner=mock_runner,
        )
    )
    r2_dir = tmp_path / "REFINEMENTS" / "round_02"
    r2_cands = [rec["orig_frame_index"] for rec in read_xyz_frame_headers(r2_dir / "candidates_for_cp2k.xyz")]
    assert r2_cands == [33]
    r2_cfg = load_config(r2_dir / "leyla_config.yaml")
    assert Path(r2_cfg["blocks"]["cp2k_to_ase"]["outlier_filter"]["reference_dataset_file"]).resolve() == r1_ds.resolve()
    assert len(r2.submitted_jobs) >= 4
    assert len(mock_runner.submitted) == len(r2.submitted_jobs)

    # Root dataset untouched
    assert hashlib.sha256(root_ds.read_bytes()).hexdigest() == root_ds_hash
    assert r1.metadata["round_name"] == "round_01"
    assert r2.metadata["round_name"] == "round_02"


def test_5_status_and_cleaner_integration(tmp_path: Path) -> None:
    """leyla status highlights latest exported model across rounds; leyla clean protects round artifacts."""
    cfg_path = _write_base_config(tmp_path)
    cfg = load_config(cfg_path)

    # Root exported model
    write_text_lf(tmp_path / "08_MODEL_EXPORT" / "root_model.pt", "pt0")

    # round_01 prepared with temp file
    r1 = tmp_path / "REFINEMENTS" / "round_01"
    write_text_lf(r1 / "leyla_config.yaml", "project: {}\n")
    write_text_lf(r1 / "candidates_for_cp2k.xyz", "2\norig_frame_index=10\nO 0 0 0\nH 0 0 1\n")
    write_text_lf(r1 / "colvar_refine_results.json", json.dumps({"n_selected": 1}))
    write_text_lf(r1 / "MODEL" / "winner_r1.model", "m1")
    write_text_lf(r1 / "08_MODEL_EXPORT" / "r1_best.pt", "pt1")
    write_text_lf(r1 / "scratch.tmp.123", "tmp")

    # round_02 exported newer model
    r2 = tmp_path / "REFINEMENTS" / "round_02"
    write_text_lf(r2 / "leyla_config.yaml", "project: {}\n")
    write_text_lf(r2 / "candidates_for_cp2k.xyz", "2\norig_frame_index=20\nO 0 0 0\nH 0 0 1\n")
    write_text_lf(r2 / "colvar_refine_results.json", json.dumps({"n_selected": 1}))
    write_text_lf(r2 / "MODEL" / "winner_r2.model", "m2")
    write_text_lf(r2 / "08_MODEL_EXPORT" / "r2_best.pt", "pt2")

    report = collect_status_report(cfg, tmp_path, cfg_path)
    assert len(report["refinements"]) == 2
    assert report["latest_exported_model"]["source"] == "round_02"
    assert report["latest_exported_model"]["files"] == ["r2_best.pt"]

    text = format_status_report(report)
    assert "Refinement Rounds:" in text
    assert "round_01" in text and "round_02" in text
    assert "Latest Exported Model: [round_02] r2_best.pt" in text

    # Cleaner deep apply must remove *.tmp.* but NEVER touch protected round files
    plan = build_clean_plan(cfg, tmp_path, profile="deep")
    execute_clean_plan(plan, tmp_path, apply=True)

    assert not (r1 / "scratch.tmp.123").exists()
    assert (r1 / "leyla_config.yaml").is_file()
    assert (r1 / "candidates_for_cp2k.xyz").is_file()
    assert (r1 / "colvar_refine_results.json").is_file()
    assert (r1 / "MODEL" / "winner_r1.model").is_file()
    assert (r1 / "08_MODEL_EXPORT" / "r1_best.pt").is_file()
    assert (r2 / "08_MODEL_EXPORT" / "r2_best.pt").is_file()


def test_6_mae_units_header_detection_and_append_reference_filter_disabled(tmp_path: Path) -> None:
    """Verify meV vs eV header detection (no 1000x error) and append_reference when outlier_filter disabled."""
    # Exact mae_eval header (meV/A and meV/atom) -> scaled by 1e-3
    mev_dat = tmp_path / "per_frame_mev.dat"
    write_text_lf(
        mev_dat,
        "# frame_index orig_frame_index n_atoms force_mae_meV_A force_rmse_meV_A force_maxae_meV_A energy_abs_err_meV_atom\n"
        "0 5 2 150.0 160.0 200.0 25.0\n",
    )
    parsed_mev = _parse_mae_errors_for_refine(mev_dat)
    assert parsed_mev["force_mae_ev_a"][0] == pytest.approx(0.15)
    assert parsed_mev["energy_err_ev_atom"][0] == pytest.approx(0.025)

    # Explicit eV/A and eV/atom header -> scaled by 1.0
    ev_dat = tmp_path / "per_frame_ev.dat"
    write_text_lf(
        ev_dat,
        "# frame_index orig_frame_index n_atoms force_mae_eV_A force_rmse_eV_A force_maxae_eV_A energy_abs_err_eV_atom\n"
        "0 5 2 0.15 0.16 0.20 0.025\n",
    )
    parsed_ev = _parse_mae_errors_for_refine(ev_dat)
    assert parsed_ev["force_mae_ev_a"][0] == pytest.approx(0.15)
    assert parsed_ev["energy_err_ev_atom"][0] == pytest.approx(0.025)

    # append_reference_after_filter=True works even when outlier_filter.enabled=False
    ref_path = _write_extxyz(
        tmp_path / "ref_base.extxyz",
        [(0, -20.0, 0.5, ""), (1, -20.1, 0.4, "")],
    )
    ref_hash_before = hashlib.sha256(ref_path.read_bytes()).hexdigest()

    ase_dir = tmp_path / "05_XYZ_TO_ASE"
    ase_dir.mkdir(parents=True)
    write_text_lf(ase_dir / "TEST-1.ener", "# Step\n0\n")
    write_text_lf(ase_dir / "TEST-pos-1.xyz", "dummy\n")
    write_text_lf(ase_dir / "TEST-forces-1.xyz", "dummy\n")
    write_text_lf(ase_dir / "intermediate_reftraj.inp", "&GLOBAL\n  PROJECT TEST\n&END GLOBAL\n")

    def _mock_conv(dpath: Path, _out: str) -> Path:
        return _write_extxyz(
            dpath / "all_data.extxyz",
            [(10, -20.2, 0.6, 'selection_source="colvar_refine"')],
        )

    out_path = process_cp2k_directories(
        work_dir=ase_dir,
        final_output_name="all_data_active_learning.extxyz",
        files_to_keep=[],
        inp_file="intermediate_reftraj.inp",
        converter=_mock_conv,
        outlier_filter_cfg={
            "enabled": False,
            "append_reference_after_filter": True,
            "reference_dataset_file": "ref_base.extxyz",
        },
        root_dir=tmp_path,
    )
    assert len(read_xyz_frame_headers(out_path)) == 3
    assert [h["orig_frame_index"] for h in read_xyz_frame_headers(out_path)] == [0, 1, 10]
    assert hashlib.sha256(ref_path.read_bytes()).hexdigest() == ref_hash_before
