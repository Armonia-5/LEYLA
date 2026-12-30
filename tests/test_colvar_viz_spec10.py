"""Offline tests for Spec 10: shared COLVAR engine and transversal colvar_viz block."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from leyla.cli import main as cli_main
from leyla.core import (
    annotate_cv_headers,
    build_nd_grid,
    extract_cv_matrix,
    map_frames_to_colvar,
    parse_colvar_file,
    read_xyz_frame_headers,
    resolve_cv_columns,
    sample_stratified_frames,
)
from leyla.core.config import ConfigError, load_config
from leyla.core.state import collect_status_report


def _install_fake_matplotlib(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    backends_used: list[str] = []

    class _FakeColorbar:
        def set_label(self, _lbl: str) -> None:
            pass

    class _FakeAx:
        def hist(self, *a, **kw):
            return None

        def plot(self, *a, **kw):
            return None

        def imshow(self, *a, **kw):
            return object()

        def scatter(self, *a, **kw):
            return object()

        def set_xlim(self, *a, **kw) -> None:
            pass

        def set_ylim(self, *a, **kw) -> None:
            pass

        def set_xlabel(self, *a, **kw) -> None:
            pass

        def set_ylabel(self, *a, **kw) -> None:
            pass

        def set_title(self, *a, **kw) -> None:
            pass

        def legend(self, *a, **kw) -> None:
            pass

        def grid(self, *a, **kw) -> None:
            pass

    class _FakeFig:
        def colorbar(self, *a, **kw):
            return _FakeColorbar()

        def tight_layout(self) -> None:
            pass

        def savefig(self, path: str | Path, *a, **kw) -> None:
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\nFAKE")

    fake_mpl = types.ModuleType("matplotlib")

    def _use(backend: str, *a, **kw) -> None:
        backends_used.append(backend)

    class _FakeCmap:
        def __init__(self, name: str) -> None:
            self.name = name
            self.bad: str | None = None

        def copy(self) -> "_FakeCmap":
            return _FakeCmap(self.name)

        def set_bad(self, color: str) -> None:
            self.bad = color

    class _FakeLogNorm:
        def __init__(self, vmin: float = 1.0, vmax: float = 10.0) -> None:
            self.vmin = vmin
            self.vmax = vmax

    fake_colors = types.ModuleType("matplotlib.colors")
    fake_colors.LogNorm = _FakeLogNorm  # type: ignore[attr-defined]

    fake_mpl.use = _use  # type: ignore[attr-defined]
    fake_mpl.colors = fake_colors  # type: ignore[attr-defined]
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *a, **kw: (_FakeFig(), _FakeAx())  # type: ignore[attr-defined]
    fake_plt.get_cmap = lambda name: _FakeCmap(name)  # type: ignore[attr-defined]
    fake_plt.close = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.colors", fake_colors)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)
    return backends_used


def _write_multiwalker_colvar(path: Path, n_per_walker: int = 10, dim3: bool = False) -> None:
    lines: list[str] = []
    header = "#! FIELDS time deep.node-0 deep.node-1" + (" deep.node-2" if dim3 else "")
    # Walker 0 (starts at time=0.000)
    lines.append(header)
    lines.append("")
    lines.append("#! SET normalisation 1.0")
    for i in range(n_per_walker):
        t = 0.1 * i
        c0 = -1.0 + 0.2 * i
        c1 = 0.5 * np.sin(0.4 * i)
        row = f"{t:.3f} {c0:.6f} {c1:.6f}"
        if dim3:
            row += f" {0.1 * i:.6f}"
        lines.append(row)
    # Walker 1 concatenated via `cat` (time resets to 0.000, repeated FIELDS header + blank line)
    lines.append("")
    lines.append(header)
    for i in range(n_per_walker):
        t = 0.1 * i
        c0 = 1.0 - 0.15 * i
        c1 = 1.2 + 0.25 * np.cos(0.4 * i)
        row = f"{t:.3f} {c0:.6f} {c1:.6f}"
        if dim3:
            row += f" {-0.1 * i:.6f}"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_xyz(
    path: Path,
    entries: list[tuple[int | None, dict[str, str]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for pos, (orig_idx, extra_kv) in enumerate(entries):
        parts = ['Lattice="10 0 0 0 10 0 0 0 10"', "Properties=species:S:1:pos:R:3"]
        if orig_idx is not None:
            parts.append(f"orig_frame_index={orig_idx}")
        for k, v in extra_kv.items():
            parts.append(f"{k}={v}")
        lines.append("1")
        lines.append(" ".join(parts))
        lines.append(f"Si {0.1 * pos:.2f} 0.0 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def test_multiwalker_colvar_parser_column_resolution_and_annotate(tmp_path: Path) -> None:
    colvar_path = tmp_path / "COLVAR"
    _write_multiwalker_colvar(colvar_path, n_per_walker=6, dim3=False)

    # Full stride=1 keeps all 12 rows (including repeated time=0.000 from walker 1)
    cv_all = parse_colvar_file(colvar_path, stride=1)
    assert cv_all["fields"] == ["time", "deep.node-0", "deep.node-1"]
    assert cv_all["n_total_rows"] == 12
    assert cv_all["orig_row_indices"].tolist() == list(range(12))
    # Verify walker 1 time reset at row 6 was NOT deduplicated
    assert cv_all["data"][0, 0] == pytest.approx(0.0)
    assert cv_all["data"][6, 0] == pytest.approx(0.0)

    # Stride=2 indexes 0-based over non-comment rows
    cv_strided = parse_colvar_file(colvar_path, stride=2)
    assert cv_strided["n_total_rows"] == 12
    assert cv_strided["orig_row_indices"].tolist() == [0, 2, 4, 6, 8, 10]

    # Resolve by field name vs 1-based column indices (deep.node-0=col 2, deep.node-1=col 3)
    mat_name, labels_name, idx_name = extract_cv_matrix(cv_all, ["deep.node-0", "deep.node-1"])
    mat_1b, labels_1b, idx_1b = extract_cv_matrix(cv_all, [2, 3])
    assert idx_name == [1, 2] == idx_1b
    assert labels_name == ["deep.node-0", "deep.node-1"] == labels_1b
    assert np.allclose(mat_name, mat_1b)

    # Invalid column selections raise clear ValueError
    with pytest.raises(ValueError, match="not found"):
        resolve_cv_columns(cv_all, ["nonexistent_cv"])
    with pytest.raises(ValueError, match="out of range"):
        resolve_cv_columns(cv_all, [99])

    # Annotate extxyz headers with cv_0 / cv_1 + graceful unmapped count on out-of-range
    in_xyz = tmp_path / "traj_in.xyz"
    out_xyz = tmp_path / "traj_annotated.extxyz"
    _write_xyz(in_xyz, [(0, {}), (7, {}), (999, {})])
    ann_res = annotate_cv_headers(in_xyz, out_xyz, cv_all, ["deep.node-0", "deep.node-1"])
    assert ann_res["annotated_count"] == 2
    assert ann_res["unmapped_count"] == 1
    assert b"\r\n" not in out_xyz.read_bytes()

    headers = read_xyz_frame_headers(out_xyz)
    assert headers[0]["kv"]["cv_0"] == pytest.approx(float(cv_all["data"][0, 1]), abs=1e-6)
    assert headers[1]["kv"]["cv_1"] == pytest.approx(float(cv_all["data"][7, 2]), abs=1e-6)
    assert "cv_0" not in headers[2]["kv"]

    mapped = map_frames_to_colvar(in_xyz, cv_all, [2, 3])
    assert mapped["mapped_count"] == 2
    assert mapped["unmapped_count"] == 1


def test_colvar_viz_full_overlays_2d_and_3d_with_replot_script(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    backends = _install_fake_matplotlib(monkeypatch)
    cfg_path, cfg = make_v2_config()

    colvar_path = tmp_path / "COLVAR"
    _write_multiwalker_colvar(colvar_path, n_per_walker=15, dim3=True)

    # Step 1, 2, 3, 4, 5, MAE_EVAL artifacts
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(i, {}) for i in range(30)])
    _write_xyz(
        tmp_path / "02_MACE_CALCULATOR" / "traj-std.xyz",
        [(i, {"uncertainty": f"{0.02 * (i + 1):.5f}"}) for i in range(0, 30, 2)],
    )
    _write_xyz(
        tmp_path / "03_SOAP" / "selected_with_soap_final.extxyz",
        [(i, {"uncertainty": "0.08"}) for i in (2, 4, 8, 12, 18, 22)],
    )

    ref_dir = tmp_path / "04_REFTRAJ"
    (ref_dir / "chunk_000" / "run_1").mkdir(parents=True)
    (ref_dir / "chunks_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "n_chunks": 1,
                "chunks": [
                    {
                        "chunk_id": "chunk_000",
                        "rel_dir": "chunk_000",
                        "frames": [
                            {"local_snap": 1, "orig_frame_index": 2},
                            {"local_snap": 2, "orig_frame_index": 4},
                            {"local_snap": 3, "orig_frame_index": 8},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    (ref_dir / "chunk_000" / "run_1" / "skipped_frames.txt").write_text(
        "2\tSCF_NOT_CONVERGED\n", encoding="utf-8", newline="\n"
    )

    # Step 5: mix of old points carrying cv_* headers AND new AL points carrying orig_frame_index
    _write_xyz(
        tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz",
        [
            (None, {"cv_0": "-1.500", "cv_1": "0.200", "cv_2": "0.050"}),
            (None, {"cv_0": "0.800", "cv_1": "1.100", "cv_2": "-0.100"}),
            (2, {"REF_energy": "-100.0"}),
            (8, {"REF_energy": "-101.0"}),
            (18, {"REF_energy": "-102.0"}),
            (999, {"REF_energy": "-99.0"}),  # unmapped index tested gracefully
        ],
    )
    _write_xyz(
        tmp_path / "05_XYZ_TO_ASE" / "rejected_outliers.extxyz",
        [(12, {"REF_energy": "-50.0"})],
    )

    mae_dir = tmp_path / "MAE_EVAL" / "selected_model"
    mae_dir.mkdir(parents=True)
    (mae_dir / "per_frame_errors.dat").write_text(
        "# frame_index orig_frame_index n_atoms force_mae_meV_A force_rmse_meV_A force_maxae_meV_A energy_abs_err_meV_atom\n"
        "0 2 1 12.5 15.0 20.0 1.2\n"
        "1 8 1 25.0 30.0 40.0 NA\n"
        "2 -1 1 5.0 6.0 8.0 0.5\n",
        encoding="utf-8",
        newline="\n",
    )

    # 1) 2D run via CLI
    cfg["transversal"] = {
        "colvar_viz": {
            "colvar_file": "COLVAR",
            "cv_columns": ["deep.node-0", "deep.node-1"],
            "n_bins": 12,
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc = cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc == 0
    assert "Agg" in backends

    viz_dir = tmp_path / "COLVAR_VIZ"
    for png in (
        "01_cv_background.png",
        "02_cv_qbc_uncertainty.png",
        "03_cv_selection_pipeline.png",
        "04_cv_mae_errors.png",
        "05_cv_dataset_overall.png",
    ):
        assert (viz_dir / png).is_file()

    for dat in (
        "01_cv_background.dat",
        "02_cv_qbc_uncertainty.dat",
        "03_soap.dat",
        "03_cp2k_converged.dat",
        "03_skipped_outliers.dat",
        "04_cv_mae_errors.dat",
        "05_dataset_old.dat",
        "05_dataset_new.dat",
    ):
        dat_path = viz_dir / "data" / dat
        assert dat_path.is_file()
        assert b"\r\n" not in dat_path.read_bytes()

    replot_path = viz_dir / "replot_colvar.py"
    assert replot_path.is_file()
    replot_txt = replot_path.read_text(encoding="utf-8")
    assert "matplotlib.use(\"Agg\")" in replot_txt
    tree = ast.parse(replot_txt, filename=str(replot_path))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "leyla" not in imported_roots
    compile(replot_txt, str(replot_path), "exec")

    res = json.loads((viz_dir / "colvar_viz_results.json").read_text(encoding="utf-8"))
    assert res["counts"]["colvar_sampled_rows"] == 30
    assert res["counts"]["qbc"] == 15
    assert res["counts"]["soap"] == 6
    assert res["counts"]["cp2k_converged"] == 3
    assert res["counts"]["skipped_outliers"] == 2  # snap 2->4 from CP2K skip + 12 from rejected_outliers
    assert res["counts"]["mae_errors"] == 2
    assert res["counts"]["dataset_old"] == 2
    assert res["counts"]["dataset_new"] == 3
    assert res["unmapped_counts"]["cp2k_extxyz"] == 1
    assert (viz_dir / "colvar_viz_summary.txt").is_file()

    # 2) 3D run with explicit plot_pairs generates pair-suffixed plots cleanly
    cfg["transversal"]["colvar_viz"]["dirname"] = "COLVAR_VIZ_3D"
    cfg["transversal"]["colvar_viz"]["cv_columns"] = ["deep.node-0", "deep.node-1", "deep.node-2"]
    cfg["transversal"]["colvar_viz"]["plot_pairs"] = [[0, 1], [0, 2]]
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc3 = cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc3 == 0
    viz3 = tmp_path / "COLVAR_VIZ_3D"
    assert (viz3 / "01_cv_background_cv0_cv1.png").is_file()
    assert (viz3 / "01_cv_background_cv0_cv2.png").is_file()
    assert (viz3 / "02_cv_qbc_uncertainty_cv0_cv2.png").is_file()


def test_colvar_viz_stratified_test_disjoint_and_deterministic(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_matplotlib(monkeypatch)
    cfg_path, cfg = make_v2_config()

    colvar_path = tmp_path / "COLVAR"
    _write_multiwalker_colvar(colvar_path, n_per_walker=12, dim3=False)  # 24 rows total

    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(i, {}) for i in range(24)])
    soap_excluded = {0, 1, 2, 10, 11}
    cp2k_excluded = {5, 18, 19}
    _write_xyz(tmp_path / "03_SOAP" / "selected_with_soap_final.extxyz", [(i, {}) for i in sorted(soap_excluded)])
    _write_xyz(
        tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz",
        [(i, {"REF_energy": "-10.0"}) for i in sorted(cp2k_excluded)],
    )

    cfg["transversal"] = {
        "colvar_viz": {
            "colvar_file": "COLVAR",
            "cv_columns": [2, 3],
            "n_bins": 6,
            "stratified_test": {
                "enabled": True,
                "n_frames": 8,
                "seed": 42,
                "out_filename": "cv_stratified_test.xyz",
                "write_pdb": False,
            },
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc1 = cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc1 == 0

    test_xyz = tmp_path / "COLVAR_VIZ" / "cv_stratified_test.xyz"
    mapping_txt = tmp_path / "COLVAR_VIZ" / "cv_stratified_test.mapping.txt"
    assert test_xyz.is_file() and mapping_txt.is_file()
    assert b"\r\n" not in test_xyz.read_bytes()
    assert b"\r\n" not in mapping_txt.read_bytes()

    headers1 = read_xyz_frame_headers(test_xyz)
    assert 1 <= len(headers1) <= 8
    picked1 = [int(h["orig_frame_index"]) for h in headers1]
    assert set(picked1).isdisjoint(soap_excluded | cp2k_excluded)
    assert all("cv_0" in h["kv"] and "cv_1" in h["kv"] for h in headers1)

    # Re-running with the exact same seed produces identical frame indices
    cfg["transversal"]["colvar_viz"]["dirname"] = "COLVAR_VIZ_DUP"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")
    rc2 = cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc2 == 0
    picked2 = [
        int(h["orig_frame_index"])
        for h in read_xyz_frame_headers(tmp_path / "COLVAR_VIZ_DUP" / "cv_stratified_test.xyz")
    ]
    assert picked1 == picked2


def test_colvar_viz_graceful_skip_on_missing_layers(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_matplotlib(monkeypatch)
    cfg_path, cfg = make_v2_config()

    colvar_path = tmp_path / "COLVAR"
    _write_multiwalker_colvar(colvar_path, n_per_walker=8, dim3=False)

    cfg["transversal"] = {
        "colvar_viz": {
            "colvar_file": "COLVAR",
            "cv_columns": ["deep.node-0"],  # Also exercise 1D CV plotting
            "n_bins": 10,
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc = cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc == 0

    viz_dir = tmp_path / "COLVAR_VIZ"
    assert (viz_dir / "01_cv_background.png").is_file()
    assert not (viz_dir / "02_cv_qbc_uncertainty.png").exists()
    assert not (viz_dir / "03_cv_selection_pipeline.png").exists()
    assert not (viz_dir / "04_cv_mae_errors.png").exists()
    assert not (viz_dir / "05_cv_dataset_overall.png").exists()
    assert (viz_dir / "data" / "01_cv_background.dat").is_file()
    assert (viz_dir / "replot_colvar.py").is_file()
    assert (viz_dir / "colvar_viz_summary.txt").is_file()


def test_colvar_viz_registry_dry_run_status_clean_and_config_validation(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_fake_matplotlib(monkeypatch)
    cfg_path, cfg = make_v2_config()
    colvar_path = tmp_path / "COLVAR"
    _write_multiwalker_colvar(colvar_path, n_per_walker=10, dim3=False)
    _write_xyz(tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz", [(i, {}) for i in range(20)])

    cfg["transversal"] = {
        "colvar_viz": {
            "colvar_file": "COLVAR",
            "cv_columns": ["deep.node-0", "deep.node-1"],
            "stratified_test": {"enabled": True, "n_frames": 5, "seed": 7},
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    # 1) leyla list includes colvar_viz under TRANSVERSAL BLOCKS
    assert cli_main(["list"]) == 0
    list_out = capsys.readouterr().out
    assert "TRANSVERSAL BLOCKS:" in list_out
    assert "colvar_viz" in list_out

    # 2) --dry-run does not create plots or results JSON
    assert (
        cli_main(
            ["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path), "--dry-run"]
        )
        == 0
    )
    assert not (tmp_path / "COLVAR_VIZ" / "colvar_viz_results.json").exists()

    # 3) Real run -> leyla status detects colvar_viz metrics
    assert cli_main(["run", "--blocks", "colvar_viz", "--config", str(cfg_path), "--root", str(tmp_path)]) == 0
    loaded = load_config(cfg_path)
    st_rep = collect_status_report(loaded, tmp_path, cfg_path, sync=False)
    assert st_rep["blocks"]["colvar_viz"]["status"] == "DONE"
    assert st_rep["blocks"]["colvar_viz"]["metrics"]["n_plots"] == 1
    assert st_rep["blocks"]["colvar_viz"]["metrics"]["stratified_test_count"] == 5

    # 4) leyla clean --profile deep --ignore-gates --apply protects COLVAR_VIZ deliverables
    tmp_garbage = tmp_path / "COLVAR_VIZ" / "scratch.tmp.999"
    tmp_garbage.write_text("tmp\n", encoding="utf-8")
    assert (
        cli_main(
            [
                "clean",
                "--config",
                str(cfg_path),
                "--root",
                str(tmp_path),
                "--profile",
                "deep",
                "--ignore-gates",
                "--apply",
            ]
        )
        == 0
    )
    assert not tmp_garbage.exists()
    viz_dir = tmp_path / "COLVAR_VIZ"
    assert (viz_dir / "01_cv_background.png").is_file()
    assert (viz_dir / "data" / "01_cv_background.dat").is_file()
    assert (viz_dir / "replot_colvar.py").is_file()
    assert (viz_dir / "colvar_viz_results.json").is_file()
    assert (viz_dir / "colvar_viz_summary.txt").is_file()
    assert (viz_dir / "cv_stratified_test.xyz").is_file()
    assert (viz_dir / "cv_stratified_test.mapping.txt").is_file()

    # 5) Config validation errors
    for mut in (
        {"colvar_stride": 0},
        {"cv_columns": []},
        {"cv_bounds": [[1.0, 0.0], [-1.0, 1.0]]},
        {"grid_spacing": [0.1]},
        {"stratified_test": {"enabled": True, "n_frames": 0}},
    ):
        bad_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        bad_cfg["transversal"]["colvar_viz"].update(mut)
        bad_path = tmp_path / "bad_colvar.yaml"
        bad_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bad_path)


def test_colvar_stride_alignment_upper_boundary_and_header_overwrite(tmp_path: Path) -> None:
    # 1) COLVAR with 25 rows + colvar_stride=5 -> 5 trajectory frames k=0..4 matching raw rows 0, 5, 10, 15, 20
    colvar_path = tmp_path / "COLVAR"
    lines = ["#! FIELDS time cv1 cv2"]
    for i in range(25):
        lines.append(f"{0.1 * i:.3f} {10.0 + i:.6f} {100.0 + i:.6f}")
    colvar_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    cv_strided = parse_colvar_file(colvar_path, stride=5)
    assert cv_strided["n_total_rows"] == 25
    assert cv_strided["orig_row_indices"].tolist() == [0, 5, 10, 15, 20]
    assert cv_strided["frame_indices"].tolist() == [0, 1, 2, 3, 4]

    # Trajectory frames use orig_frame_index k=0..4 (plus out-of-range k=5)
    in_xyz = tmp_path / "traj.xyz"
    _write_xyz(
        in_xyz,
        [
            (0, {}),
            (1, {"cv_0": "-999.00000000"}),  # Pre-existing cv_0 must be replaced without duplicating
            (2, {}),
            (3, {}),
            (4, {}),
            (5, {}),  # Beyond sampled frames -> unmapped
        ],
    )
    mapped = map_frames_to_colvar(in_xyz, cv_strided, ["cv1", "cv2"])
    assert mapped["mapped_count"] == 5
    assert mapped["unmapped_count"] == 1
    assert mapped["orig_frame_indices"].tolist() == [0, 1, 2, 3, 4]
    assert mapped["cv_values"][1].tolist() == pytest.approx([15.0, 105.0])  # raw row 5
    assert mapped["cv_values"][3].tolist() == pytest.approx([25.0, 115.0])  # raw row 15

    # annotate_cv_headers preserves quoted Lattice/Properties and overwrites cv_0 cleanly
    out_xyz = tmp_path / "traj_ann.extxyz"
    ann = annotate_cv_headers(in_xyz, out_xyz, cv_strided, ["cv1", "cv2"])
    assert ann["annotated_count"] == 5
    assert ann["unmapped_count"] == 1
    headers = read_xyz_frame_headers(out_xyz)
    c1 = headers[1]["comment"]
    assert 'Lattice="10 0 0 0 10 0 0 0 10"' in c1
    assert "Properties=species:S:1:pos:R:3" in c1
    assert c1.count("cv_0=") == 1
    assert headers[1]["kv"]["cv_0"] == pytest.approx(15.0)
    assert headers[1]["kv"]["cv_1"] == pytest.approx(105.0)

    # sample_stratified_frames excludes trajectory frame indices {1, 3} -> picks only from {0, 2, 4}
    strat = sample_stratified_frames(
        cv_strided, ["cv1", "cv2"], n_frames=10, excluded_indices={1, 3}, seed=42, n_bins=4
    )
    assert set(strat["selected_orig_indices"]) == {0, 2, 4}
    assert set(strat["selected_raw_colvar_rows"]) == {0, 10, 20}

    # 2) build_nd_grid places exact upper bound (x == vmax) in the last bin (n_bins - 1)
    pts_auto = np.array([[0.0], [0.25], [0.5], [1.0]], dtype=np.float64)
    grid_auto = build_nd_grid(pts_auto, n_bins=4)
    assert grid_auto["n_in_bounds"] == 4
    assert (3,) in grid_auto["cell_to_positions"]
    assert 3 in grid_auto["cell_to_positions"][(3,)]

    pts_bounds = np.array([[0.0], [0.5], [1.0], [1.01]], dtype=np.float64)
    grid_exp = build_nd_grid(pts_bounds, n_bins=4, cv_bounds=[[0.0, 1.0]])
    assert grid_exp["n_in_bounds"] == 3
    assert 2 in grid_exp["cell_to_positions"][(3,)]  # x=1.0 in last bin (bin 3)
    assert grid_exp["in_bounds_mask"].tolist() == [True, True, True, False]

    grid_sp = build_nd_grid(pts_bounds, grid_spacing=[0.25], cv_bounds=[[0.0, 1.0]])
    assert grid_sp["n_in_bounds"] == 3
    assert 2 in grid_sp["cell_to_positions"][(3,)]


def test_colvar_viz_publication_style_viz_bins_padding_and_replot(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from leyla.blocks.colvar_viz.plotter import (
        compute_padded_bounds,
        generate_colvar_outputs,
        resolve_viz_bins,
    )

    # 1) viz_bins resolution & config validation
    assert resolve_viz_bins(n_bins=40, viz_bins=None, grid_spacing=None) == 80
    assert resolve_viz_bins(n_bins=20, viz_bins=None, grid_spacing=None) == 80
    assert resolve_viz_bins(n_bins=60, viz_bins=None, grid_spacing=None) == 120
    assert resolve_viz_bins(n_bins=40, viz_bins=150, grid_spacing=None) == 150
    assert resolve_viz_bins(n_bins=40, viz_bins=None, grid_spacing=[0.1, 0.1]) == 40

    cfg_path, cfg = make_v2_config()
    cfg["transversal"] = {"colvar_viz": {"viz_bins": 0}}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="viz_bins"):
        load_config(cfg_path)

    # 2) 4% axis padding when explicit_bounds is None vs exact bounds when provided
    pts = np.array([[0.0, 10.0], [10.0, 30.0]], dtype=np.float64)
    padded = compute_padded_bounds(pts, explicit_bounds=None, pad_frac=0.04)
    assert padded[0] == pytest.approx((-0.4, 10.4))
    assert padded[1] == pytest.approx((9.2, 30.8))
    exact = compute_padded_bounds(pts, explicit_bounds=[[1.0, 9.0], [12.0, 28.0]], pad_frac=0.04)
    assert exact == [(1.0, 9.0), (12.0, 28.0)]

    # 3) Record matplotlib calls for 01_cv_background.png (viridis, white bad, LogNorm, colorbar, contours, N=...)
    events: dict[str, list] = {
        "cmaps": [],
        "imshow": [],
        "contours": [],
        "cbar_labels": [],
        "titles": [],
        "xlims": [],
        "ylims": [],
        "scatter_labels": [],
    }

    class _RecCmap:
        def __init__(self, name: str) -> None:
            self.name = name
            self.bad: str | None = None

        def copy(self):
            c = _RecCmap(self.name)
            events["cmaps"].append(c)
            return c

        def set_bad(self, color: str) -> None:
            self.bad = color

    class _RecLogNorm:
        def __init__(self, vmin: float = 1.0, vmax: float = 10.0) -> None:
            self.vmin = vmin
            self.vmax = vmax

    class _RecCbar:
        def set_label(self, label: str) -> None:
            events["cbar_labels"].append(label)

    class _RecAx:
        def imshow(self, data, *a, **kw):
            events["imshow"].append((data, kw))
            return object()

        def contour(self, *a, **kw):
            events["contours"].append(kw)
            return object()

        def scatter(self, *a, **kw):
            if "label" in kw:
                events["scatter_labels"].append(kw["label"])
            return object()

        def set_xlim(self, lo, hi) -> None:
            events["xlims"].append((lo, hi))

        def set_ylim(self, lo, hi) -> None:
            events["ylims"].append((lo, hi))

        def set_xlabel(self, *a, **kw) -> None:
            pass

        def set_ylabel(self, *a, **kw) -> None:
            pass

        def set_title(self, title: str) -> None:
            events["titles"].append(title)

        def legend(self, *a, **kw) -> None:
            pass

        def grid(self, *a, **kw) -> None:
            pass

    class _RecFig:
        def colorbar(self, *a, **kw):
            return _RecCbar()

        def tight_layout(self) -> None:
            pass

        def savefig(self, path, *a, **kw) -> None:
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\nFAKE")

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_colors = types.ModuleType("matplotlib.colors")
    fake_colors.LogNorm = _RecLogNorm  # type: ignore[attr-defined]
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *a, **kw: (_RecFig(), _RecAx())  # type: ignore[attr-defined]
    fake_plt.get_cmap = lambda name: _RecCmap(name)  # type: ignore[attr-defined]
    fake_plt.close = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_mpl.colors = fake_colors  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.colors", fake_colors)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    rng = np.random.default_rng(7)
    bg_cv = np.vstack(
        [
            rng.normal([0.0, 0.0], 0.5, size=(100, 2)),
            rng.normal([2.0, 2.0], 0.4, size=(100, 2)),
        ]
    )
    out = generate_colvar_outputs(
        tmp_path / "viz_pub",
        cv_labels=["cv0", "cv1"],
        bg_indices=np.arange(len(bg_cv)),
        bg_cv=bg_cv,
        grid_info={"in_bounds_mask": np.ones(len(bg_cv), dtype=bool), "bounds": [(0, 1), (0, 1)]},
        plot_pairs=[(0, 1)],
        n_bins=40,
        viz_bins=None,
        explicit_cv_bounds=None,
        grid_spacing=None,
        qbc_layer={
            "orig_indices": np.arange(5),
            "cv_values": bg_cv[:5],
            "values": np.linspace(0.1, 0.5, 5),
        },
        cp2k_layer={"orig_indices": np.arange(3), "cv_values": bg_cv[:3]},
        mae_layer={
            "orig_indices": np.arange(4),
            "cv_values": bg_cv[:4],
            "values": np.linspace(10.0, 40.0, 4),
            "energy_errors": np.linspace(1.0, 2.0, 4),
        },
        new_layer={"orig_indices": np.arange(3), "cv_values": bg_cv[:3]},
    )

    assert (tmp_path / "viz_pub" / "01_cv_background.png").is_file()
    assert events["cmaps"][0].name == "viridis"
    assert events["cmaps"][0].bad == "white"
    im_data, im_kw = events["imshow"][0]
    assert im_data.shape == (80, 80)  # decoupled viz_bins = max(2*40, 80)
    assert isinstance(im_kw["norm"], _RecLogNorm)
    assert "Frame count (log scale)" in events["cbar_labels"]
    assert len(events["contours"]) >= 1
    assert "N = 200" in events["titles"][0]
    assert "QBC frames (N = 5)" in events["scatter_labels"]
    assert "CP2K converged (N = 3)" in events["scatter_labels"]
    assert "MAE frames (N = 4)" in events["scatter_labels"]
    assert "New dataset (N = 3)" in events["scatter_labels"]

    # Axis limits include 4% padding beyond raw min/max
    raw_x0, raw_x1 = float(np.min(bg_cv[:, 0])), float(np.max(bg_cv[:, 0]))
    assert events["xlims"][0][0] < raw_x0
    assert events["xlims"][0][1] > raw_x1

    # 4) Standalone replot_colvar.py syntax, zero leyla imports, new style markers + (N = ...) legends
    replot_src = Path(out["replot_script"]).read_text(encoding="utf-8")
    tree = ast.parse(replot_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("leyla") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("leyla")
    assert "VIZ_BINS = 80" in replot_src
    assert "LogNorm" in replot_src
    assert "contour(" in replot_src
    assert "Frame count (log scale)" in replot_src
    assert "(N = {len(" in replot_src

