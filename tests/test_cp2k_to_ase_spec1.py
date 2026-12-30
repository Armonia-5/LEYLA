"""Offline tests for Spec 1: cp2k_to_ase lightweight staging, NPT stress/virial, and outlier filter."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import yaml

from leyla.blocks.base import BlockContext
from leyla.blocks.cp2k_to_ase.block import Cp2kToAseBlock, is_needed_cp2k_file
from leyla.blocks.cp2k_to_ase.outlier_filter import run_outlier_filter
from leyla.blocks.cp2k_to_ase.worker import process_cp2k_directories, rename_extxyz_properties
from leyla.core.config import ConfigError, load_config


def _write_extxyz(path: Path, frames: list[tuple[list[tuple[str, tuple[float, float, float], tuple[float, float, float]]], float, str]]) -> None:
    lines: list[str] = []
    for atoms, energy, extra_header in frames:
        lines.append(str(len(atoms)))
        hdr = f'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy={energy:.6f}'
        if extra_header:
            hdr = f"{hdr} {extra_header}"
        lines.append(hdr)
        for sym, pos, frc in atoms:
            lines.append(
                f"{sym:<3} {pos[0]:10.6f} {pos[1]:10.6f} {pos[2]:10.6f} "
                f"{frc[0]:10.6f} {frc[1]:10.6f} {frc[2]:10.6f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def test_outlier_filter_mad_vs_std_masking(tmp_path: Path):
    # 8 tight frames around E=-20.0 eV (N=2 -> -10.0 eV/atom) + 2 extreme +50 eV outliers (+25.0 eV/atom)
    base_atoms = [
        ("Si", (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (1.5, 0.0, 0.0), (-0.1, 0.0, 0.0)),
    ]
    energies = [-20.02, -20.01, -20.00, -19.99, -19.98, -20.01, -19.99, -20.00, 50.0, 50.0]
    frames = [(base_atoms, e, "") for e in energies]

    # MAD catches both extreme outliers cleanly without masking
    mad_file = tmp_path / "mad.extxyz"
    _write_extxyz(mad_file, frames)
    mad_dir = tmp_path / "mad_out"
    mad_dir.mkdir()
    res_mad = run_outlier_filter(
        mad_file,
        mad_dir,
        {"enabled": True, "method": "mad", "k": 3.0, "energy_mode": "energy_per_atom"},
    )
    assert res_mad["total"] == 10
    assert res_mad["kept"] == 8
    assert res_mad["rejected"] == 2

    # STD is masked by the two +50 eV outliers (mean + 3*std > 25 eV/atom -> 0 rejected)
    std_file = tmp_path / "std.extxyz"
    _write_extxyz(std_file, frames)
    std_dir = tmp_path / "std_out"
    std_dir.mkdir()
    res_std = run_outlier_filter(
        std_file,
        std_dir,
        {"enabled": True, "method": "std", "k": 3.0, "energy_mode": "energy_per_atom"},
    )
    e_per_at = np.array(energies) / 2.0
    expected_upper = float(np.mean(e_per_at) + 3.0 * np.std(e_per_at))
    assert expected_upper > 25.0
    assert res_std["rejected"] == 0
    assert res_std["bounds"]["upper"] == pytest.approx(expected_upper)


def test_outlier_filter_energy_per_atom_vs_formation_energy_per_atom(tmp_path: Path):
    # 1. Constant N: energy_per_atom and formation_energy_per_atom give identical selection
    const_atoms = [
        ("Si", (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (1.5, 0.0, 0.0), (0.1, 0.0, 0.0)),
    ]
    const_frames = [(const_atoms, e, "") for e in (-20.02, -20.00, -19.98, -20.01, -19.99, 10.0)]
    f1 = tmp_path / "c1.extxyz"
    f2 = tmp_path / "c2.extxyz"
    _write_extxyz(f1, const_frames)
    _write_extxyz(f2, const_frames)
    (tmp_path / "d1").mkdir()
    (tmp_path / "d2").mkdir()

    r1 = run_outlier_filter(
        f1, tmp_path / "d1", {"enabled": True, "method": "mad", "k": 3.0, "energy_mode": "energy_per_atom"}
    )
    r2 = run_outlier_filter(
        f2,
        tmp_path / "d2",
        {
            "enabled": True,
            "method": "mad",
            "k": 3.0,
            "energy_mode": "formation_energy_per_atom",
            "e0s_source": "auto",
        },
        fallback_e0s="{8:-400.0,14:-100.0}",
    )
    assert r1["kept"] == r2["kept"] == 5
    assert r1["rejected"] == r2["rejected"] == 1

    # 2. Varying stoichiometries (Si3O1 vs Si1O3, both N=4, cohesive -5.0 eV/atom) + 1 bad frame
    si3_o1 = [
        ("Si", (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("Si", (1.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("Si", (2.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (3.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
    ]  # sum E0 = 3*(-100) + (-400) = -700 -> cohesive -20 -> total E = -720
    si1_o3 = [
        ("Si", (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (1.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (2.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        ("O", (3.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
    ]  # sum E0 = -100 + 3*(-400) = -1300 -> cohesive -20 -> total E = -1320

    mix_frames = [
        (si3_o1, -720.04, ""),
        (si3_o1, -720.00, ""),
        (si3_o1, -719.96, ""),
        (si1_o3, -1320.04, ""),
        (si1_o3, -1320.00, ""),
        (si1_o3, -1319.96, ""),
        (si1_o3, -1250.00, ""),  # real +70 eV formation outlier!
    ]
    mix_file = tmp_path / "mix.extxyz"
    _write_extxyz(mix_file, mix_frames)
    (tmp_path / "dmix").mkdir()
    r_mix = run_outlier_filter(
        mix_file,
        tmp_path / "dmix",
        {
            "enabled": True,
            "method": "mad",
            "k": 3.0,
            "energy_mode": "formation_energy_per_atom",
            "e0s_source": "auto",
        },
        fallback_e0s="{8:-400.0,14:-100.0}",
    )
    assert r_mix["kept"] == 6
    assert r_mix["rejected"] == 1

    # 3. Missing element in E0s raises clear ValueError
    with pytest.raises(ValueError, match="Missing E0s entries for element\\(s\\): Si"):
        run_outlier_filter(
            mix_file,
            tmp_path / "dmix",
            {
                "enabled": True,
                "method": "mad",
                "k": 3.0,
                "energy_mode": "formation_energy_per_atom",
                "e0s_source": "auto",
            },
            fallback_e0s="{8:-400.0}",
        )


def test_outlier_filter_forces_summary_dat_and_edge_cases(tmp_path: Path):
    good_atom = [("Si", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), ("O", (1.5, 0.0, 0.0), (0.0, 1.0, 0.0))]
    high_f_atom = [("Si", (0.0, 0.0, 0.0), (30.0, 0.0, 0.0)), ("O", (1.5, 0.0, 0.0), (0.0, 1.0, 0.0))]

    frames = [
        (good_atom, -20.02, ""),
        (good_atom, -20.01, ""),
        (good_atom, -20.00, ""),
        (good_atom, -19.99, ""),
        (good_atom, -19.98, ""),
        (good_atom, 5.00, ""),       # energy-only outlier
        (high_f_atom, -20.00, ""),   # force-only outlier (30 > 25)
        (high_f_atom, 10.00, ""),    # energy+force outlier
    ]
    ex_file = tmp_path / "all_data.extxyz"
    _write_extxyz(ex_file, frames)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    res = run_outlier_filter(
        ex_file,
        out_dir,
        {
            "enabled": True,
            "method": "mad",
            "k": 3.0,
            "energy_mode": "energy_per_atom",
            "max_force_threshold": 25.0,
            "rejected_file": "rejected_outliers.extxyz",
            "summary_file": "outlier_filter_summary.txt",
            "energy_data": "outlier_energy_data.dat",
            "force_data": "outlier_force_data.dat",
        },
    )
    assert res["kept"] == 5
    assert res["rejected"] == 3

    rej_text = (out_dir / "rejected_outliers.extxyz").read_text(encoding="utf-8")
    assert 'outlier_reason="energy"' in rej_text
    assert 'outlier_reason="force"' in rej_text
    assert 'outlier_reason="energy+force"' in rej_text

    summary_text = (out_dir / "outlier_filter_summary.txt").read_text(encoding="utf-8")
    assert "Kept frames            : 5" in summary_text
    assert "Rejected frames        : 3" in summary_text
    assert "energy+force" in summary_text

    e_dat = np.loadtxt(out_dir / "outlier_energy_data.dat")
    f_dat = np.loadtxt(out_dir / "outlier_force_data.dat")
    assert e_dat.shape == (8, 3)
    assert f_dat.shape == (8, 3)
    assert int(np.sum(e_dat[:, 2])) == 3

    # Edge case: MAD == 0 falls back to std; if std == 0 too, 0 frames rejected and clean summary
    identical_file = tmp_path / "ident.extxyz"
    _write_extxyz(identical_file, [(good_atom, -20.0, "") for _ in range(4)])
    ident_dir = tmp_path / "ident_out"
    ident_dir.mkdir()
    stale_rej = ident_dir / "rejected_outliers.extxyz"
    stale_rej.write_text("stale", encoding="utf-8")
    res_ident = run_outlier_filter(
        identical_file,
        ident_dir,
        {"enabled": True, "method": "mad", "k": 3.0, "energy_mode": "energy_per_atom"},
    )
    assert res_ident["rejected"] == 0
    assert res_ident["bounds"]["fallback_used"] is True
    assert not stale_rej.exists()
    assert "No outlier frames were rejected." in (ident_dir / "outlier_filter_summary.txt").read_text(encoding="utf-8")

    # Edge case: all frames rejected raises RuntimeError without wiping file
    all_bad_file = tmp_path / "all_bad.extxyz"
    _write_extxyz(all_bad_file, [(high_f_atom, -20.0, ""), (high_f_atom, -20.0, "")])
    before_bytes = all_bad_file.read_bytes()
    with pytest.raises(RuntimeError, match="rejected ALL frames"):
        run_outlier_filter(
            all_bad_file,
            ident_dir,
            {"enabled": True, "method": "mad", "k": 3.0, "max_force_threshold": 5.0},
        )
    assert all_bad_file.read_bytes() == before_bytes


def test_outlier_filter_plots_relative_mev_and_zero_outliers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    events: dict[str, list] = {"ylabels": [], "xlabels": [], "labels": [], "suptitles": [], "save_kw": []}

    class _RecAx:
        def axhspan(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def axhline(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def axvline(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def scatter(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def hist(self, *a, **kw):
            if "label" in kw:
                events["labels"].append(kw["label"])

        def set_xlabel(self, lbl, *a, **kw):
            events["xlabels"].append(lbl)

        def set_ylabel(self, lbl, *a, **kw):
            events["ylabels"].append(lbl)

        def set_title(self, *a, **kw):
            pass

        def ticklabel_format(self, *a, **kw):
            pass

        def legend(self, *a, **kw):
            pass

        def grid(self, *a, **kw):
            pass

    class _RecFig:
        def suptitle(self, txt, *a, **kw):
            events["suptitles"].append(txt)

        def tight_layout(self):
            pass

        def savefig(self, path, *a, **kw):
            events["save_kw"].append(kw)
            Path(path).write_bytes(b"\x89PNGFAKE")

    def _fake_subplots(*a, **kw):
        if len(a) >= 2 and a[0] == 1 and a[1] == 2:
            return _RecFig(), (_RecAx(), _RecAx())
        return _RecFig(), _RecAx()

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_plt = types.ModuleType("matplotlib.pyplot")
    fake_plt.subplots = _fake_subplots  # type: ignore[attr-defined]
    fake_plt.close = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_mpl.pyplot = fake_plt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", fake_mpl)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    # Case A: WITH both energy and force outliers around -303.23 eV/atom
    with_out_file = tmp_path / "with_outliers.extxyz"
    base_e = -303.2334
    frames_a = [
        ([("Si", (0, 0, 0), (0.2, 0.0, 0.0))], base_e + 0.001 * i, "")
        for i in range(-2, 3)
    ]
    frames_a.append(([("Si", (0, 0, 0), (0.2, 0.0, 0.0))], base_e + 0.500, ""))   # energy outlier
    frames_a.append(([("Si", (0, 0, 0), (20.0, 0.0, 0.0))], base_e, ""))          # force outlier
    _write_extxyz(with_out_file, frames_a)

    out_dir_a = tmp_path / "out_a"
    run_outlier_filter(
        with_out_file,
        out_dir_a,
        {"enabled": True, "method": "mad", "k": 3.0, "max_force_threshold": 5.0, "plot": True},
    )
    assert (out_dir_a / "outlier_energy_dist.png").is_file()
    assert (out_dir_a / "outlier_force_dist.png").is_file()
    assert any("meV/atom" in yl for yl in events["ylabels"])
    assert any("eV/Å" in xl for xl in events["xlabels"])
    assert any("-303.23" in st and "meV/atom" in st for st in events["suptitles"])
    assert any("Kept (N =" in lbl for lbl in events["labels"])
    assert any("Energy outlier (N =" in lbl for lbl in events["labels"])
    assert any("Force outlier (N =" in lbl for lbl in events["labels"])
    assert any("Median (" in lbl for lbl in events["labels"])
    assert any("P95 (" in lbl for lbl in events["labels"])
    assert all(kw.get("dpi") == 300 and kw.get("bbox_inches") == "tight" for kw in events["save_kw"])
    # Raw .dat still stores absolute eV/atom
    dat_txt = (out_dir_a / "outlier_energy_data.dat").read_text(encoding="utf-8")
    assert "-303.23" in dat_txt

    # Case B: ZERO outliers
    events["labels"].clear()
    no_out_file = tmp_path / "no_outliers.extxyz"
    _write_extxyz(
        no_out_file,
        [([("Si", (0, 0, 0), (0.2, 0.0, 0.0))], base_e + 0.001 * i, "") for i in range(5)],
    )
    out_dir_b = tmp_path / "out_b"
    out_dir_b.mkdir()
    run_outlier_filter(
        no_out_file,
        out_dir_b,
        {"enabled": True, "method": "mad", "k": 3.0, "max_force_threshold": 5.0, "plot": True},
    )
    assert (out_dir_b / "outlier_energy_dist.png").is_file()
    assert (out_dir_b / "outlier_force_dist.png").is_file()
    assert any("Kept (N = 5)" in lbl for lbl in events["labels"])


def test_npt_stress_virial_renaming_and_nvt_parity(tmp_path: Path):
    # NPT extxyz with stress & virial + free-text comment word containing 'energy' / 'stress'
    npt_file = tmp_path / "npt.extxyz"
    npt_file.write_text(
        '2\n'
        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-12.34 stress="1 0 0 0 1 0 0 0 1" virial="2 0 0 0 2 0 0 0 2" note="energy and stress check"\n'
        'Si 0 0 0 0.1 0.2 0.3\n'
        'O  1 1 1 -0.1 -0.2 -0.3\n',
        encoding="utf-8",
    )
    rename_extxyz_properties(npt_file)
    out = npt_file.read_text(encoding="utf-8")
    assert "Properties=species:S:1:pos:R:3:REF_forces:R:3" in out
    assert "REF_energy=-12.34" in out
    assert 'REF_stress="1 0 0 0 1 0 0 0 1"' in out
    assert 'REF_virial="2 0 0 0 2 0 0 0 2"' in out
    # Free text without '=' or ':' is untouched
    assert 'note="energy and stress check"' in out

    # Idempotence: second pass does not produce REF_REF_*
    rename_extxyz_properties(npt_file)
    assert "REF_REF_" not in npt_file.read_text(encoding="utf-8")

    # NVT file without stress/virial matches V1 behavior cleanly
    nvt_file = tmp_path / "nvt.extxyz"
    nvt_file.write_text(
        '1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-5.0\nSi 0 0 0 0 0 0\n',
        encoding="utf-8",
    )
    rename_extxyz_properties(nvt_file)
    assert nvt_file.read_text(encoding="utf-8") == (
        '1\nProperties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=-5.0\nSi 0 0 0 0 0 0\n'
    )


def test_selective_lightweight_staging_keeps_reftraj_intact(tmp_path: Path, make_v2_config):
    cfg_path, _ = make_v2_config()
    cfg = load_config(cfg_path)

    reftraj_dir = tmp_path / "04_REFTRAJ"
    run2_dir = reftraj_dir / "run_2"
    run2_dir.mkdir(parents=True)

    # Essential files vs heavy non-essential files in 04_REFTRAJ
    essential_root = [
        "cha_MD-1.ener",
        "cha_MD-pos-1.xyz",
        "cha_MD-forces-frc-1.xyz",
        "cha_MD-1.stress",
        "output",
        "custom_reftraj.inp",
    ]
    junk_root = [
        "cha_MD-RESTART.wfn",
        "cha_MD-1.restart",
        "cha_MD-1.restart.bak-1",
        "cha_MD-vel-1.xyz",
        "leyla_config.yaml",
    ]
    for fn in essential_root + junk_root:
        (reftraj_dir / fn).write_text(f"content:{fn}", encoding="utf-8")

    for fn in ("cha_MD-1.ener", "cha_MD-pos-1.xyz", "cha_MD-forces-frc-1.xyz", "output", "custom_reftraj.inp"):
        (run2_dir / fn).write_text(f"run2:{fn}", encoding="utf-8")
    (run2_dir / "heavy.wfn").write_text("junk_wfn", encoding="utf-8")

    assert is_needed_cp2k_file("cha_MD-1.stress") is True
    assert is_needed_cp2k_file("cha_MD-RESTART.wfn") is False

    conv_dir = tmp_path / "05_XYZ_TO_ASE"
    ctx = BlockContext(
        config=cfg,
        root_dir=tmp_path,
        work_dir=conv_dir,
        config_path=cfg_path,
        src_dir=tmp_path,
        dry_run=True,
    )
    Cp2kToAseBlock().run(ctx)

    # Only essential CP2K files staged into 05_XYZ_TO_ASE (plus leyla_config.yaml & conversion_myjob.sh)
    for fn in essential_root:
        assert (conv_dir / fn).exists()
        assert (conv_dir / "run_2" / fn).exists() or fn == "cha_MD-1.stress"
    for junk in ("cha_MD-RESTART.wfn", "cha_MD-1.restart", "cha_MD-1.restart.bak-1", "cha_MD-vel-1.xyz"):
        assert not (conv_dir / junk).exists()
    assert not (conv_dir / "run_2" / "heavy.wfn").exists()

    # 04_REFTRAJ/leyla_config.yaml was NOT symlinked or overwritten
    assert (reftraj_dir / "leyla_config.yaml").read_text(encoding="utf-8") == "content:leyla_config.yaml"
    assert not (conv_dir / "leyla_config.yaml").is_symlink()

    # Also verify worker cleanup keeps *.stress and leaves 04_REFTRAJ untouched
    inp_text = "&GLOBAL\n  PROJECT cha_MD\n&END GLOBAL\n"
    (conv_dir / "custom_reftraj.inp").write_text(inp_text, encoding="utf-8")
    (conv_dir / "run_2" / "custom_reftraj.inp").write_text(inp_text, encoding="utf-8")

    def _mock_conv(dpath: Path, out_name: str) -> Path:
        p = dpath / "all_data.extxyz"
        p.write_text(
            '2\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-20.0 stress="1 0 0 0 1 0 0 0 1"\n'
            'Si 0 0 0 0.1 0 0\nO 1 0 0 -0.1 0 0\n',
            encoding="utf-8",
        )
        return p

    process_cp2k_directories(
        work_dir=conv_dir,
        final_output_name="all_data_active_learning.extxyz",
        files_to_keep=["output", "leyla_config.yaml"],
        inp_file="custom_reftraj.inp",
        converter=_mock_conv,
        outlier_filter_cfg={"enabled": False},
    )
    assert (conv_dir / "cha_MD-1.stress").exists()
    assert (reftraj_dir / "cha_MD-RESTART.wfn").exists()


@pytest.mark.parametrize(
    "bad_of",
    [
        {"method": "iqr"},
        {"k": -1.5},
        {"k": True},
        {"energy_mode": "total_energy"},
        {"max_force_threshold": 0.0},
    ],
)
def test_outlier_filter_config_validation(tmp_path: Path, make_v2_config, bad_of):
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["cp2k_to_ase"]["outlier_filter"] = bad_of
    bad_path = tmp_path / "bad_of.yaml"
    bad_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(bad_path)
