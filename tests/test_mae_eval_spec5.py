"""Offline tests for Spec 5: transversal mae_eval block, analysis, sampling, and dry-run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from leyla.blocks.base import BlockContext
from leyla.blocks.mae_eval.analysis import (
    evaluate_model_predictions,
    pearson_corr,
    read_eval_extxyz,
    run_mae_analysis,
    sample_disjoint_xyz,
    spearman_corr,
)
from leyla.blocks.mae_eval.block import MaeEvalBlock
from leyla.blocks.mae_eval.worker import build_eval_command, run_worker_from_manifest
from leyla.cli import main as cli_main
from leyla.core.config import ConfigError, normalize_config, resolve_mace_eval_script, validate_config
from leyla.core.registry import MAIN_PIPELINE_ORDER, get_default_registry
from leyla.core.slurm import SlurmRunner


def _make_extxyz_frame(
    n_atoms: int,
    *,
    ref_energy: float,
    pred_energy: float,
    ref_forces: list[tuple[float, float, float]],
    pred_forces: list[tuple[float, float, float]],
    orig_frame_index: int | None = None,
    uncertainty: float | None = None,
    reverse_cols: bool = False,
) -> str:
    meta = [
        f"REF_energy={ref_energy:.8e}",
        f"MACE_energy={pred_energy:.8e}",
    ]
    if orig_frame_index is not None:
        meta.append(f"orig_frame_index={orig_frame_index}")
    if uncertainty is not None:
        meta.append(f"uncertainty={uncertainty:.6e}")
    if reverse_cols:
        props = "pos:R:3:MACE_forces:R:3:species:S:1:REF_forces:R:3"
    else:
        props = "species:S:1:pos:R:3:REF_forces:R:3:MACE_forces:R:3"
    comment = f'Lattice="10 0 0 0 10 0 0 0 10" Properties={props} ' + " ".join(meta)
    lines = [str(n_atoms), comment]
    for i in range(n_atoms):
        rf = ref_forces[i]
        pf = pred_forces[i]
        if reverse_cols:
            lines.append(
                f"{0.1 * i:.3f} 0.000 0.000 "
                f"{pf[0]:.8e} {pf[1]:.8e} {pf[2]:.8e} "
                f"Si "
                f"{rf[0]:.8e} {rf[1]:.8e} {rf[2]:.8e}"
            )
        else:
            lines.append(
                f"Si {0.1 * i:.3f} 0.000 0.000 "
                f"{rf[0]:.8e} {rf[1]:.8e} {rf[2]:.8e} "
                f"{pf[0]:.8e} {pf[1]:.8e} {pf[2]:.8e}"
            )
    return "\n".join(lines) + "\n"


def test_read_eval_extxyz_scientific_notation_and_column_order(tmp_path: Path) -> None:
    xyz = tmp_path / "eval.extxyz"
    content = _make_extxyz_frame(
        2,
        ref_energy=-1.25e2,
        pred_energy=-1.245e2,
        ref_forces=[(-1.5e-2, 2.5e-3, 0.0), (0.0, -3.0e-1, 4.0e-2)],
        pred_forces=[(-1.4e-2, 2.0e-3, 1.0e-4), (5.0e-4, -3.0e-1, 3.8e-2)],
        orig_frame_index=17,
        uncertainty=2.5e-3,
        reverse_cols=True,
    )
    xyz.write_text(content, encoding="utf-8", newline="\n")

    frames = read_eval_extxyz(xyz)
    assert len(frames) == 1
    fr = frames[0]
    assert fr["n_atoms"] == 2
    assert fr["orig_frame_index"] == 17
    assert fr["ref_energy"] == pytest.approx(-125.0)
    assert fr["pred_energy"] == pytest.approx(-124.5)
    assert fr["uncertainty"] == pytest.approx(0.0025)
    assert fr["ref_forces"].shape == (2, 3)
    assert fr["ref_forces"][0, 0] == pytest.approx(-0.015)
    assert fr["pred_forces"][1, 2] == pytest.approx(0.038)


def test_metrics_units_mean_shift_and_eval_energy_false(tmp_path: Path) -> None:
    # 2 atoms per frame: constant shift +2.5 eV/atom => +5.0 eV total energy offset
    f0 = _make_extxyz_frame(
        2,
        ref_energy=-10.0,
        pred_energy=-5.0,  # (-5/2) - (-10/2) = +2.5 eV/atom
        ref_forces=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        pred_forces=[(0.01, -0.01, 0.0), (0.0, 0.01, -0.01)],  # abs err = [0.01, 0.01, 0, 0, 0.01, 0.01]
    )
    f1 = _make_extxyz_frame(
        2,
        ref_energy=-12.0,
        pred_energy=-7.0,  # +2.5 eV/atom
        ref_forces=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        pred_forces=[(1.01, 0.01, 0.0), (0.0, 0.99, 0.01)],
    )
    eval_xyz = tmp_path / "eval.extxyz"
    eval_xyz.write_text(f0 + f1, encoding="utf-8", newline="\n")

    # 1) With mean_shift
    res_shift = evaluate_model_predictions(
        "m_shift",
        eval_xyz,
        tmp_path / "out_shift",
        eval_energy=True,
        energy_alignment="mean_shift",
        plot=False,
    )
    assert res_shift["energy_shift_eV_atom"] == pytest.approx(2.5)
    assert res_shift["energy_metrics_meV_atom"]["mae"] == pytest.approx(0.0, abs=1e-9)
    # 8 components have |err|=0.01 eV/A, 4 components have 0.0 => mean = 0.0066667 eV/A = 6.6667 meV/A
    assert res_shift["force_metrics_meV_A"]["mae"] == pytest.approx(1000.0 * (8 * 0.01 / 12.0), rel=1e-6)
    assert (tmp_path / "out_shift" / "energy_parity.txt").exists()

    # 2) Without alignment
    res_raw = evaluate_model_predictions(
        "m_raw",
        eval_xyz,
        tmp_path / "out_raw",
        eval_energy=True,
        energy_alignment="none",
        plot=False,
    )
    assert res_raw["energy_metrics_meV_atom"]["mae"] == pytest.approx(2500.0)

    # 3) Multi-model run_mae_analysis with zero-shot eval_energy=False
    summary = run_mae_analysis(
        model_eval_entries=[
            {"label": "fine_tuned", "eval_xyz": eval_xyz, "eval_energy": True},
            {"label": "zero_shot", "eval_xyz": eval_xyz, "eval_energy": False},
        ],
        work_dir=tmp_path / "combined",
        analysis_cfg={"energy_alignment": "mean_shift", "plot": False},
    )
    assert (tmp_path / "combined" / "errors_summary.txt").exists()
    assert not (tmp_path / "combined" / "zero_shot" / "energy_parity.txt").exists()
    zero_res = summary["models"][1]
    assert zero_res["eval_energy"] is False
    assert zero_res["energy_metrics_meV_atom"] is None
    assert "N/A" in summary["summary_text"]


def test_multi_model_individual_and_combined_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_texts: list[str] = []
    recorded_labels: list[str] = []

    class _FakeAx:
        def text(self, _x, _y, txt, *a, **kw):
            recorded_texts.append(txt)

        def scatter(self, *a, **kw):
            if "label" in kw:
                recorded_labels.append(kw["label"])

        def plot(self, *a, **kw):
            if "label" in kw:
                recorded_labels.append(kw["label"])

        def hist(self, *a, **kw):
            if "label" in kw:
                recorded_labels.append(kw["label"])

        def axvline(self, *a, **kw):
            if "label" in kw:
                recorded_labels.append(kw["label"])

        def __getattr__(self, _name: str):
            return lambda *a, **kw: None

    class _FakeFig:
        def tight_layout(self) -> None:
            pass

        def savefig(self, path: str | Path, *a, **kw) -> None:
            Path(path).write_bytes(b"PNG")

    class _FakePlt:
        def subplots(self, *a, **kw):
            return _FakeFig(), _FakeAx()

        def close(self, _fig) -> None:
            pass

    monkeypatch.setattr("leyla.blocks.mae_eval.analysis._maybe_import_pyplot", lambda: _FakePlt())

    f0 = _make_extxyz_frame(
        2,
        ref_energy=-10.0,
        pred_energy=-9.9,
        ref_forces=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        pred_forces=[(0.01, 0.0, 0.0), (0.0, 0.02, 0.0)],
        orig_frame_index=0,
    )
    f1 = _make_extxyz_frame(
        2,
        ref_energy=-12.0,
        pred_energy=-11.8,
        ref_forces=[(0.1, 0.0, 0.0), (0.0, 0.2, 0.0)],
        pred_forces=[(0.12, 0.0, 0.0), (0.0, 0.19, 0.0)],
        orig_frame_index=1,
    )
    eval_xyz = tmp_path / "eval_multi.extxyz"
    eval_xyz.write_text(f0 + f1, encoding="utf-8", newline="\n")

    out_dir = tmp_path / "multi_eval"
    res = run_mae_analysis(
        model_eval_entries=[
            {"label": "fine_tuned", "eval_xyz": eval_xyz, "eval_energy": True},
            {"label": "zero_shot", "eval_xyz": eval_xyz, "eval_energy": False},
        ],
        work_dir=out_dir,
        analysis_cfg={"energy_alignment": "mean_shift", "plot": True},
    )

    assert (out_dir / "errors_summary.txt").exists()
    summary_txt = Path(res["summary_file"]).read_text(encoding="utf-8")
    assert "fine_tuned" in summary_txt
    assert "zero_shot" in summary_txt

    for label in ("fine_tuned", "zero_shot"):
        mdir = out_dir / label
        assert (mdir / "forces_parity.txt").exists()
        assert (mdir / "per_frame_errors.dat").exists()
        assert (mdir / "worst_structures.extxyz").exists()
        assert (mdir / "forces_parity.png").exists()
        assert (mdir / "forces_error_hist.png").exists()

    assert (out_dir / "fine_tuned" / "energy_parity.txt").exists()
    assert (out_dir / "fine_tuned" / "energy_parity.png").exists()
    assert not (out_dir / "zero_shot" / "energy_parity.txt").exists()
    assert not (out_dir / "zero_shot" / "energy_parity.png").exists()

    assert (out_dir / "combined_forces_parity.png").exists()
    assert (out_dir / "combined_forces_error_hist.png").exists()
    assert (out_dir / "combined_energy_parity.png").exists()
    assert any("MAE" in t and "RMSE" in t and "R²" in t for t in recorded_texts)
    assert any("Predictions (N =" in lbl for lbl in recorded_labels)
    assert any("Errors (N =" in lbl for lbl in recorded_labels)


def test_worst_structures_and_per_frame_errors(tmp_path: Path) -> None:
    frames_txt = ""
    # Frame 0: mae = 0.01 eV/A, Frame 1: mae = 0.05 eV/A, Frame 2: mae = 0.03 eV/A
    for idx, err in enumerate([0.01, 0.05, 0.03]):
        frames_txt += _make_extxyz_frame(
            1,
            ref_energy=-5.0,
            pred_energy=-5.0,
            ref_forces=[(0.0, 0.0, 0.0)],
            pred_forces=[(err, err, err)],
            orig_frame_index=100 + idx,
        )
    eval_xyz = tmp_path / "eval_worst.extxyz"
    eval_xyz.write_text(frames_txt, encoding="utf-8", newline="\n")

    res = evaluate_model_predictions(
        "worst_check",
        eval_xyz,
        tmp_path / "worst_dir",
        n_worst=2,
        plot=False,
    )
    worst_frames = read_eval_extxyz(res["worst_file"])
    assert len(worst_frames) == 2
    assert [f["orig_frame_index"] for f in worst_frames] == [101, 102]
    assert worst_frames[0]["comment_kv"]["mae_force_meV_A"] == pytest.approx(50.0)

    pf_lines = [
        ln
        for ln in Path(res["per_frame_file"]).read_text(encoding="utf-8").splitlines()
        if ln and not ln.startswith("#")
    ]
    assert len(pf_lines) == 3
    assert pf_lines[1].split()[1] == "101"


def test_conditional_qbc_calibration_with_and_without_uncertainty(tmp_path: Path) -> None:
    # A) Without uncertainty -> NO qbc files
    no_unc_xyz = tmp_path / "no_unc.extxyz"
    no_unc_xyz.write_text(
        _make_extxyz_frame(
            1,
            ref_energy=-1.0,
            pred_energy=-1.0,
            ref_forces=[(0.0, 0.0, 0.0)],
            pred_forces=[(0.01, 0.01, 0.01)],
        )
        + _make_extxyz_frame(
            1,
            ref_energy=-1.0,
            pred_energy=-1.0,
            ref_forces=[(0.0, 0.0, 0.0)],
            pred_forces=[(0.02, 0.02, 0.02)],
        ),
        encoding="utf-8",
        newline="\n",
    )
    res_no = evaluate_model_predictions(
        "no_unc", no_unc_xyz, tmp_path / "res_no_unc", plot=False
    )
    assert res_no["qbc_calibration"] is None
    assert res_no["qbc_file"] is None
    assert not (tmp_path / "res_no_unc" / "qbc_calibration.dat").exists()

    # B) With uncertainty -> QBC calibration generated & correlations accurate
    unc_xyz = tmp_path / "with_unc.extxyz"
    errs = [0.01, 0.02, 0.04, 0.08]
    uncs = [0.005, 0.010, 0.020, 0.040]
    unc_xyz.write_text(
        "".join(
            _make_extxyz_frame(
                1,
                ref_energy=-1.0,
                pred_energy=-1.0,
                ref_forces=[(0.0, 0.0, 0.0)],
                pred_forces=[(e, e, e)],
                orig_frame_index=i,
                uncertainty=u,
            )
            for i, (e, u) in enumerate(zip(errs, uncs))
        ),
        encoding="utf-8",
        newline="\n",
    )
    res_yes = evaluate_model_predictions(
        "with_unc", unc_xyz, tmp_path / "res_with_unc", plot=False
    )
    assert res_yes["qbc_calibration"] is not None
    assert res_yes["qbc_calibration"]["pearson_mae"] == pytest.approx(1.0)
    assert res_yes["qbc_calibration"]["spearman_mae"] == pytest.approx(1.0)
    assert Path(res_yes["qbc_file"]).exists()

    # Verify tie handling in pure-NumPy spearman_corr
    x = np.array([1.0, 2.0, 2.0, 4.0])
    y = np.array([10.0, 20.0, 20.0, 40.0])
    assert pearson_corr(x, y) == pytest.approx(1.0)
    assert spearman_corr(x, y) == pytest.approx(1.0)


def test_disjoint_sampling_registry_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) Registry & leyla list invariants
    reg = get_default_registry()
    assert "mae_eval" not in MAIN_PIPELINE_ORDER
    assert len(MAIN_PIPELINE_ORDER) == 9
    assert reg.get("mae_eval").category == "transversal"
    reg.validate_sequence(["mae_eval"])
    reg.validate_sequence(["mace_training", "model_selection", "mae_eval"])

    monkeypatch.setattr(sys, "argv", ["leyla", "list"])
    rc = cli_main()
    assert rc == 0
    out = capsys.readouterr().out
    assert "mae_eval" in out
    assert "TRANSVERSAL BLOCKS:" in out

    # 2) maces eval script resolution + build_eval_command (--head omitted when None)
    eval_script = resolve_mace_eval_script({"mace_eval_script": "auto"})
    assert eval_script.endswith("eval_configs.py")
    cmd_no_head = build_eval_command("python", eval_script, "test.extxyz", "m.model", "out.extxyz")
    assert "--head" not in cmd_no_head
    assert "--enable_cueq" not in cmd_no_head
    cmd_with_head = build_eval_command(
        "python",
        eval_script,
        "test.extxyz",
        "m.model",
        "out.extxyz",
        enable_cueq=True,
        compute_stress=True,
        head="mpa_0",
    )
    assert "--head" in cmd_with_head and "mpa_0" in cmd_with_head
    assert "--enable_cueq" in cmd_with_head and "--compute_stress" in cmd_with_head

    # 3) Disjoint sampling excluding frames from SOAP + labeled files
    src_traj = tmp_path / "traj.xyz"
    src_frames = []
    for i in range(10):
        src_frames.append(f"1\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3\nSi {i}.0 0.0 0.0\n")
    src_traj.write_text("".join(src_frames), encoding="utf-8", newline="\n")

    excl1 = tmp_path / "soap.extxyz"
    excl1.write_text(
        "1\norig_frame_index=1\nSi 1.0 0.0 0.0\n"
        "1\norig_frame_index=3\nSi 3.0 0.0 0.0\n",
        encoding="utf-8",
        newline="\n",
    )
    excl2 = tmp_path / "labeled.extxyz"
    excl2.write_text("1\norig_frame_index=5\nSi 5.0 0.0 0.0\n", encoding="utf-8", newline="\n")

    sampled_out = tmp_path / "sampled_test.xyz"
    meta = sample_disjoint_xyz(
        src_traj,
        sampled_out,
        n_structures=4,
        exclude_files=[excl1, excl2, tmp_path / "missing.extxyz"],
        seed=42,
    )
    assert meta["sampled_count"] == 4
    assert set(meta["sampled_indices"]).isdisjoint({1, 3, 5})

    # 4) Dry-run existing mode (auto model resolution + zero sbatch)
    root = tmp_path / "ws"
    (root / "MODEL").mkdir(parents=True)
    (root / "MODEL" / "winner.model").write_text("dummy_model", encoding="utf-8")
    (root / "05_XYZ_TO_ASE").mkdir(parents=True)
    (root / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").write_text(
        src_frames[0], encoding="utf-8", newline="\n"
    )
    (root / "intermediate_reftraj.inp").write_text(
        "&GLOBAL\n  PROJECT REFTRAJ\n&END GLOBAL\n"
        "TRAJ_FILE_NAME selected_with_soap_final.xyz\n"
        "LAST_SNAPSHOT {{LAST_SNAPSHOT}}\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "01_LAMMPS_TO_XYZ").mkdir(parents=True)
    (root / "01_LAMMPS_TO_XYZ" / "traj.xyz").write_text("".join(src_frames), encoding="utf-8", newline="\n")

    cfg = normalize_config({"blocks": {"mae_eval": {}}})
    validate_config(cfg)
    sbatch_calls: list[str] = []
    monkeypatch.setattr(
        "leyla.core.slurm.subprocess.run",
        lambda *a, **kw: sbatch_calls.append(str(a)),
    )

    ctx_existing = BlockContext(
        config=cfg,
        root_dir=root,
        work_dir=root / "MAE_EVAL_EX",
        config_path=root / "leyla_config.yaml",
        src_dir=root,
        dry_run=True,
        slurm_runner=SlurmRunner(),
    )
    res_ex = MaeEvalBlock().run(ctx_existing)
    assert res_ex.dry_run is True
    assert sbatch_calls == []
    assert (root / "MAE_EVAL_EX" / "mae_eval_myjob.sh").exists()
    manifest_ex = json.loads((root / "MAE_EVAL_EX" / "mae_eval_manifest.json").read_text(encoding="utf-8"))
    assert manifest_ex["models"][0]["path"].endswith("MODEL/winner.model")

    # 5) Dry-run generate_test_set mode (programmatic Cp2kReftrajBlock + Cp2kToAseBlock)
    cfg_gen = normalize_config(
        {
            "blocks": {
                "mae_eval": {
                    "test_set": {
                        "mode": "generate_test_set",
                        "source_traj": "01_LAMMPS_TO_XYZ/traj.xyz",
                        "n_structures": 3,
                        "exclude_files": [],
                        "seed": 7,
                        "cp2k_inp": "intermediate_reftraj.inp",
                    }
                }
            }
        }
    )
    validate_config(cfg_gen)
    ctx_gen = BlockContext(
        config=cfg_gen,
        root_dir=root,
        work_dir=root / "MAE_EVAL_GEN",
        config_path=root / "leyla_config.yaml",
        src_dir=root,
        dry_run=True,
        slurm_runner=SlurmRunner(),
    )
    res_gen = MaeEvalBlock().run(ctx_gen)
    assert sbatch_calls == []
    assert len(res_gen.submitted_jobs) == 3
    assert (root / "MAE_EVAL_GEN" / "sampled_test_set.xyz").exists()
    reftraj_sub = yaml.safe_load(
        (root / "MAE_EVAL_GEN" / "_reftraj_subconfig.yaml").read_text(encoding="utf-8")
    )
    assert reftraj_sub["blocks"]["cp2k_reftraj"]["traj_file"] == "selected_with_soap_final.xyz"
    assert (root / "MAE_EVAL_GEN" / "01_test_reftraj" / "selected_with_soap_final.xyz").exists()
    assert (root / "MAE_EVAL_GEN" / "01_test_reftraj" / "reftraj_myjob.sh").exists()
    rendered_inp = (root / "MAE_EVAL_GEN" / "01_test_reftraj" / "intermediate_reftraj.inp").read_text(
        encoding="utf-8"
    )
    assert "TRAJ_FILE_NAME selected_with_soap_final.xyz" in rendered_inp
    assert "LAST_SNAPSHOT 3" in rendered_inp
    assert (root / "MAE_EVAL_GEN" / "02_test_cp2k_to_ase" / "conversion_myjob.sh").exists()
    assert (root / "MAE_EVAL_GEN" / "mae_eval_myjob.sh").exists()

    # 6) Invalid mae_eval config rejected
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"mae_eval": {"test_set": {"mode": "bad"}}}}))

    # 7) Worker execution with mocked subprocess.run
    eval_file = root / "MAE_EVAL_EX" / "selected_model" / "eval.extxyz"
    eval_file.write_text(
        _make_extxyz_frame(
            1,
            ref_energy=-5.0,
            pred_energy=-5.0,
            ref_forces=[(0.0, 0.0, 0.0)],
            pred_forces=[(0.02, 0.0, 0.0)],
            orig_frame_index=0,
        ),
        encoding="utf-8",
        newline="\n",
    )
    called_cmds: list[list[str]] = []

    def _fake_run(cmd, cwd=None, check=True):
        called_cmds.append(list(cmd))

    monkeypatch.setattr("leyla.blocks.mae_eval.worker.subprocess.run", _fake_run)
    worker_res = run_worker_from_manifest(root / "MAE_EVAL_EX" / "mae_eval_manifest.json")
    assert len(called_cmds) == 1
    assert "--head" not in called_cmds[0]
    assert Path(worker_res["summary_file"]).exists()
