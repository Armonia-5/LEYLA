"""Offline tests for Spec 3: mace_uncertainty streaming/stride fix, CDF, and cuEquivariance options."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import types
import numpy as np
import pytest
import yaml

from leyla.blocks.base import BlockContext
from leyla.blocks.mace_uncertainty.analysis import (
    compute_stride_chunks,
    compute_uncertainty_stats,
    write_uncertainty_outputs,
)
from leyla.blocks.mace_uncertainty.block import MaceUncertaintyBlock
from leyla.blocks.mace_uncertainty.worker import create_mace_calculator, process_chunk
from leyla.core.config import ConfigError, load_config


@pytest.mark.parametrize(
    "total_raw,stride,num_workers",
    [
        (10, 1, 4),
        (10, 2, 2),
        (10, 3, 3),
        (17, 3, 4),
        (5, 2, 8),  # more workers than evaluated frames
    ],
)
def test_compute_stride_chunks_exact_coverage_without_drops_or_duplicates(
    total_raw: int, stride: int, num_workers: int
):
    chunks = compute_stride_chunks(total_raw, stride, num_workers)
    covered: list[int] = []
    for _rank, raw_start, raw_stop in chunks:
        covered.extend(range(raw_start, raw_stop, stride))

    expected = list(range(0, total_raw, stride))
    assert covered == expected


def test_process_chunk_sets_orig_frame_index_and_filters_window(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Mock tqdm to avoid optional dependency requirement in minimal test env
    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda it, **kw: it
    monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)

    class _DummyAtoms:
        def __init__(self, idx: int):
            self.idx = idx
            self.info: dict = {}
            self.arrays: dict = {}
            self.calc = None

        def set_array(self, name: str, arr) -> None:
            self.arrays[name] = arr

    all_frames = [_DummyAtoms(i) for i in range(10)]

    class _MockCalc:
        num_models = 2

        def __init__(self, model_paths, device, model_type="MACE", default_dtype="float64", enable_cueq=False):
            self.results = {}

        def calculate(self, atoms):
            # Force uncertainty proportional to orig frame index: 0.02 * idx
            # With stride=2, evaluated indices [4, 6, 8] -> uncertainties [0.08, 0.12, 0.16]
            val = 0.02 * atoms.idx
            # std across axis=0 of [0, 2*val] is val
            self.results = {
                "forces_comm": np.array(
                    [
                        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                        [[2.0 * val, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    ]
                )
            }

    def _mock_read(filename, index=":"):
        start, stop, step = [int(x) for x in index.split(":")]
        return all_frames[start:stop:step]

    written: dict[str, list] = {}

    def _mock_write(filename, frames):
        written[filename] = list(frames)

    args = argparse.Namespace(
        file="dummy.xyz",
        model=["m1.model", "m2.model"],
        type="MACE",
        stride=2,
        threshold=0.10,
        threshold_max=0.15,
        default_dtype="float64",
        enable_cueq=True,
    )

    uncs = process_chunk(
        "cpu",
        raw_start=4,
        raw_stop=10,
        args=args,
        tag=1,
        read_fn=_mock_read,
        write_fn=_mock_write,
        calc_cls=_MockCalc,
    )

    assert np.allclose(uncs, [0.08, 0.12, 0.16])
    assert [a.info["orig_frame_index"] for a in written["tmp_out_rank1.xyz"]] == [4, 6, 8]
    # Only frame 6 (0.12) lies inside [0.10, 0.15]
    assert [a.info["orig_frame_index"] for a in written["tmp_thresh_rank1.xyz"]] == [6]


def test_analysis_cdf_percentiles_summary_and_v1_dat_formats(tmp_path: Path):
    # 10 values: 3 below 0.05, 5 in [0.05, 0.20], 2 above 0.20
    uncertainties = [0.01, 0.02, 0.04, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]

    stats = compute_uncertainty_stats(
        uncertainties=uncertainties,
        threshold=0.05,
        threshold_max=0.20,
        stride=2,
    )
    assert stats["n_total"] == 10
    assert stats["n_below"] == 3 and stats["pct_below"] == pytest.approx(30.0)
    assert stats["n_selected"] == 5 and stats["pct_selected"] == pytest.approx(50.0)
    assert stats["n_above"] == 2 and stats["pct_above"] == pytest.approx(20.0)
    assert stats["p50"] == pytest.approx(float(np.percentile(uncertainties, 50)))
    assert stats["p90"] == pytest.approx(float(np.percentile(uncertainties, 90)))
    assert stats["p95"] == pytest.approx(float(np.percentile(uncertainties, 95)))
    assert stats["p99"] == pytest.approx(float(np.percentile(uncertainties, 99)))
    assert np.all(np.diff(stats["sorted_unc"]) >= 0.0)
    assert stats["cdf_fraction"][0] == pytest.approx(0.1)
    assert stats["cdf_fraction"][-1] == pytest.approx(1.0)
    assert stats["cdf_percent"][-1] == pytest.approx(100.0)

    out_data = tmp_path / "file_for_plot.dat"
    out_raw = tmp_path / "file_for_plot_raw.dat"
    out_cdf = tmp_path / "uncertainty_cdf.dat"
    summary_file = tmp_path / "mace_uncertainty_summary.txt"

    write_uncertainty_outputs(
        uncertainties=uncertainties,
        threshold=0.05,
        threshold_max=0.20,
        stride=2,
        out_data=out_data,
        out_raw=out_raw,
        out_cdf=out_cdf,
        summary_file=summary_file,
        plotfile=tmp_path / "hist.png",
        cdf_plotfile=tmp_path / "cdf.png",
    )

    for p in (out_data, out_raw, out_cdf, summary_file):
        assert p.exists()
        assert b"\r\n" not in p.read_bytes()

    hist_arr = np.loadtxt(out_data)
    raw_arr = np.loadtxt(out_raw)
    cdf_arr = np.loadtxt(out_cdf)

    assert hist_arr.shape[1] == 5  # V1 5-column histogram table
    assert raw_arr.shape == (10, 2)  # V1 exact 2-column raw format
    assert cdf_arr.shape == (10, 3)  # 3-column gnuplot-ready CDF
    assert np.all(np.diff(cdf_arr[:, 0]) >= 0.0)
    assert cdf_arr[0, 1] == pytest.approx(0.1) and cdf_arr[-1, 2] == pytest.approx(100.0)

    summary_txt = summary_file.read_text(encoding="utf-8")
    assert "Below threshold        : 3 (30.00%)" in summary_txt
    assert "In window (selected)   : 5 (50.00%)" in summary_txt
    assert "Above threshold_max    : 2 (20.00%)" in summary_txt
    assert "Percentiles (P50/P90)" in summary_txt


def test_mace_uncertainty_plots_with_counts_and_300dpi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    events: dict[str, list] = {"labels": [], "save_kw": [], "texts": []}

    class _RecAx:
        transAxes = object()

        def bar(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def plot(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def axvline(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def axvspan(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def text(self, _x, _y, txt, *a, **kw):
            events["texts"].append(txt)

        def ticklabel_format(self, *a, **kw):
            pass

        def set_xlabel(self, *a, **kw):
            pass

        def set_ylabel(self, *a, **kw):
            pass

        def set_ylim(self, *a, **kw):
            pass

        def set_title(self, *a, **kw):
            pass

        def legend(self, *a, **kw):
            pass

        def grid(self, *a, **kw):
            pass

    class _RecFig:
        def tight_layout(self):
            pass

        def savefig(self, path, *a, **kw):
            events["save_kw"].append(kw)
            Path(path).write_bytes(b"\x89PNGFAKE")

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = lambda *a, **kw: (_RecFig(), _RecAx())  # type: ignore[attr-defined]
    fake_plt.close = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    hist_png = tmp_path / "hist.png"
    cdf_png = tmp_path / "cdf.png"
    write_uncertainty_outputs(
        uncertainties=np.array([0.01, 0.03, 0.06, 0.12, 0.18, 0.30]),
        threshold=0.05,
        threshold_max=0.20,
        plotfile=hist_png,
        cdf_plotfile=cdf_png,
    )
    assert hist_png.is_file() and cdf_png.is_file()
    assert any("All frames (N = 6)" in lbl for lbl in events["labels"])
    assert any("Selected window (N = 3" in lbl for lbl in events["labels"])
    assert any("Empirical CDF (N = 6)" in lbl for lbl in events["labels"])
    assert all(kw.get("dpi") == 300 and kw.get("bbox_inches") == "tight" for kw in events["save_kw"])


def test_cueq_and_default_dtype_config_and_calculator_fallback(tmp_path: Path, make_v2_config):
    # 1. V1 legacy YAML gets conservative enable_cueq=False fallback
    v1_path = (
        Path(__file__).resolve().parents[1]
        / "archive"
        / "v1_legacy"
        / "leyla_config_v1.yaml"
    )
    v1_cfg = load_config(v1_path)
    assert v1_cfg["blocks"]["mace_uncertainty"]["enable_cueq"] is False
    assert v1_cfg["blocks"]["mace_uncertainty"]["default_dtype"] == "float64"

    # 2. Root V2 config enables cueq by default
    v2_root = Path(__file__).resolve().parents[1] / "leyla_config.yaml"
    v2_cfg = load_config(v2_root)
    assert v2_cfg["blocks"]["mace_uncertainty"]["enable_cueq"] is True
    assert v2_cfg["blocks"]["mace_uncertainty"]["out_cdf"] == "uncertainty_cdf.dat"
    assert v2_cfg["blocks"]["mace_uncertainty"]["cdf_plotfile"] == "uncertainty_cdf.png"

    # 3. Validation errors for invalid mace_uncertainty options
    for bad_opts in (
        {"default_dtype": "bfloat16"},
        {"enable_cueq": "yes"},
        {"stride": 0},
        {"threshold": 0.5, "threshold_max": 0.1},
    ):
        _, bad_cfg = make_v2_config()
        bad_cfg["blocks"]["mace_uncertainty"].update(bad_opts)
        bad_path = tmp_path / "bad_mace.yaml"
        bad_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bad_path)

    # 4. create_mace_calculator: supports enable_cueq + fallback when missing or TypeError
    class _CalcWithCueq:
        def __init__(self, model_paths, device, model_type="MACE", default_dtype="float64", enable_cueq=False):
            self.kwargs = dict(default_dtype=default_dtype, enable_cueq=enable_cueq)

    c1 = create_mace_calculator(_CalcWithCueq, ["m.model"], "cuda:0", default_dtype="float32", enable_cueq=True)
    assert c1.kwargs == {"default_dtype": "float32", "enable_cueq": True}

    class _CalcWithoutCueq:
        def __init__(self, model_paths, device, model_type="MACE", default_dtype="float64"):
            self.kwargs = dict(default_dtype=default_dtype)

    c2 = create_mace_calculator(_CalcWithoutCueq, ["m.model"], "cpu", default_dtype="float64", enable_cueq=True)
    assert c2.kwargs == {"default_dtype": "float64"}

    class _CalcRejectsCueqRuntime:
        def __init__(self, model_paths, device, model_type="MACE", default_dtype="float64", **kwargs):
            if kwargs.get("enable_cueq"):
                raise TypeError("cuEquivariance unsupported in this build")
            self.fallback_ok = True

    c3 = create_mace_calculator(_CalcRejectsCueqRuntime, ["m.model"], "cpu", enable_cueq=True)
    assert c3.fallback_ok is True


def test_mace_uncertainty_dry_run_slurm_script_with_cueq(tmp_path: Path, make_v2_config):
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["mace_uncertainty"]["enable_cueq"] = True
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    (tmp_path / "01_LAMMPS_TO_XYZ").mkdir()
    (tmp_path / "01_LAMMPS_TO_XYZ" / "traj.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (tmp_path / "m1.model").write_text("m1", encoding="utf-8")
    (tmp_path / "m2.model").write_text("m2", encoding="utf-8")

    loaded = load_config(cfg_path)
    MaceUncertaintyBlock().run(
        BlockContext(
            config=loaded,
            root_dir=tmp_path,
            work_dir=tmp_path / "02_MACE_CALCULATOR",
            config_path=cfg_path,
            src_dir=tmp_path,
            dry_run=True,
        )
    )

    sh_path = tmp_path / "02_MACE_CALCULATOR" / "mace_calculator_myjob.sh"
    raw_bytes = sh_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert "srun " in text
    assert "--merge_only" in text
    assert "CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR" in text
    assert "\\" not in text
