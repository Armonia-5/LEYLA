"""Tests verifying strict preservation of V1 scientific and operational invariants."""

from __future__ import annotations

from pathlib import Path
import pytest

from leyla.blocks.base import BlockContext
from leyla.blocks.cp2k_to_ase.worker import process_cp2k_directories
from leyla.blocks.lammps_to_xyz.worker import convert_lammpstrj_to_xyz
from leyla.blocks.mace_training.block import prepare_training_dataset
from leyla.blocks.model_selection.block import (
    ModelSelectionBlock,
    evaluate_and_select_model,
    parse_valid_default_metrics,
)
from leyla.core.config import load_config


def test_lammps_to_xyz_id_reordering_and_triclinic_box(tmp_path: Path, capsys):
    trj = tmp_path / "triclinic.lammpstrj"
    out_xyz = tmp_path / "traj.xyz"

    # Triclinic box with xy=1.0, xz=0.5, yz=-0.5 and out-of-order atom IDs (3, 1, 2)
    # Using wrapped coords (x y z) and expected_n_atoms=2 to also verify warning
    trj.write_text(
        "\n".join(
            [
                "ITEM: TIMESTEP",
                "100",
                "ITEM: NUMBER OF ATOMS",
                "3",
                "ITEM: BOX BOUNDS xy xz yz pp pp pp",
                "0.0 11.5 1.0",
                "-0.5 10.0 0.5",
                "0.0 12.0 -0.5",
                "ITEM: ATOMS id type xu yu zu",
                "3 2 2.0 3.0 4.0",
                "1 1 0.0 0.0 0.0",
                "2 3 1.0 1.0 1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    frames = convert_lammpstrj_to_xyz(
        input_file=trj,
        output_file=out_xyz,
        lammps_types=[1, 2, 3],
        xyz_elements=["Si", "O", "Al"],
        expected_n_atoms=2,
    )
    assert frames == 1
    captured = capsys.readouterr().out
    assert "Warning: Frame 100 has 3 atoms (expected 2)." in captured

    lines = out_xyz.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "3"
    # xlo = 0 - min(0, 1, 0.5, 1.5) = 0; xhi = 11.5 - max(0, 1, 0.5, 1.5) = 10.0 -> lx = 10.000
    # ylo = -0.5 - min(0, -0.5) = 0; yhi = 10.0 - max(0, -0.5) = 10.0 -> ly = 10.000
    # lz = 12.000
    assert 'Lattice="10.000 0.000 0.000 1.000 10.000 0.000 0.500 -0.500 12.000"' in lines[1]
    assert lines[2].startswith("Si ")
    assert lines[3].startswith("Al ")
    assert lines[4].startswith("O  ")


def test_cp2k_to_ase_natural_sort_dynamic_project_and_rename(tmp_path: Path):
    # Create root, run_2, run_10 (complete with custom PROJECT 'my_proj') and run_3 (incomplete -> skipped)
    inp_content = "&GLOBAL\n  PROJECT my_proj\n&END GLOBAL\n"

    def _populate_complete(d: Path, marker: str):
        d.mkdir(parents=True, exist_ok=True)
        (d / "custom.inp").write_text(inp_content, encoding="utf-8")
        (d / "my_proj-1.ener").write_text("header\n0 0 0 0 0 -100.0\n", encoding="utf-8")
        (d / "my_proj-pos-1.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
        (d / "my_proj-forces-frc-1.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
        (d / "marker.txt").write_text(marker, encoding="utf-8")

    _populate_complete(tmp_path, "dir_0")
    _populate_complete(tmp_path / "run_10", "dir_10")
    _populate_complete(tmp_path / "run_2", "dir_2")

    # Incomplete run_3 (missing forces file)
    run3 = tmp_path / "run_3"
    run3.mkdir()
    (run3 / "custom.inp").write_text(inp_content, encoding="utf-8")
    (run3 / "my_proj-1.ener").write_text("header\n0 0\n", encoding="utf-8")
    (run3 / "my_proj-pos-1.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")

    processed_order: list[str] = []

    def _mock_converter(dpath: Path, cp2k_output_name: str) -> Path:
        marker = (dpath / "marker.txt").read_text(encoding="utf-8")
        processed_order.append(marker)
        (dpath / "CP").mkdir(exist_ok=True)
        (dpath / "CP" / "data.npy").write_text("npy", encoding="utf-8")
        extxyz = dpath / "all_data.extxyz"
        extxyz.write_text(
            f'1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-10.0 tag={marker}\nSi 0 0 0 0.1 0.2 0.3\n',
            encoding="utf-8",
        )
        return extxyz

    merged = process_cp2k_directories(
        work_dir=tmp_path,
        final_output_name="merged.extxyz",
        files_to_keep=["marker.txt"],
        inp_file="custom.inp",
        converter=_mock_converter,
    )

    # Natural sort: '.', then 'run_2', then 'run_10' (skipping incomplete run_3)
    assert processed_order == ["dir_0", "dir_2", "dir_10"]

    merged_text = merged.read_text(encoding="utf-8")
    assert "REF_forces" in merged_text
    assert "REF_energy" in merged_text
    assert "Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy=-10.0" in merged_text
    assert "forces=" not in merged_text
    assert merged_text.index("tag=dir_0") < merged_text.index("tag=dir_2") < merged_text.index("tag=dir_10")

    # Verify CP directories were cleaned up
    assert not (tmp_path / "CP").exists()
    assert not (tmp_path / "run_2" / "CP").exists()
    assert not (tmp_path / "run_10" / "CP").exists()


def test_mace_training_cold_start_vs_active_learning_merge(tmp_path: Path):
    new_labeled = tmp_path / "new_labeled.extxyz"
    new_labeled.write_text("NEW_DATA\n", encoding="utf-8")

    # Cold-start: training_data_file == new_data_file -> direct copy
    cold_out = tmp_path / "cold_train.extxyz"
    prepare_training_dataset(
        new_labeled_file=new_labeled,
        final_train_file=cold_out,
        training_data_file="same.xyz",
        new_data_file="same.xyz",
        root_dir=tmp_path,
        src_dir=tmp_path,
    )
    assert cold_out.read_text(encoding="utf-8") == "NEW_DATA\n"

    # Active Learning: training_data_file != new_data_file -> historical + new merge
    hist = tmp_path / "historical.extxyz"
    hist.write_text("OLD_DATA", encoding="utf-8")  # intentionally no trailing newline
    al_out = tmp_path / "al_train.extxyz"
    prepare_training_dataset(
        new_labeled_file=new_labeled,
        final_train_file=al_out,
        training_data_file="historical.extxyz",
        new_data_file="traj-above-thresh.xyz",
        root_dir=tmp_path,
        src_dir=tmp_path,
    )
    assert al_out.read_text(encoding="utf-8") == "OLD_DATA\nNEW_DATA\n"


def test_model_selection_parses_last_table_and_selects_winner(tmp_path: Path):
    train_dir = tmp_path / "06_MACE_TRAINING"
    model_dir = tmp_path / "MODEL"

    runs = [
        {"id": 1, "name": "m_s1", "seed": 111},
        {"id": 2, "name": "m_s2", "seed": 222},
        {"id": 3, "name": "m_s3", "seed": 333},
    ]

    # Seed 111: earlier table bad, last table moderate (E=10.0, F=20.0)
    d1 = train_dir / "run_seed_111"
    d1.mkdir(parents=True)
    (d1 / "training.out").write_text(
        "| valid_Default | 50.0 | 80.0 |\n| valid_Default | 10.0 | 20.0 |\n",
        encoding="utf-8",
    )
    (d1 / "m_s1.model").write_text("model1", encoding="utf-8")

    # Seed 222: best overall relative score (E=5.0, F=10.0 -> 50% + 50% -> 50%)
    d2 = train_dir / "run_seed_222"
    d2.mkdir(parents=True)
    (d2 / "training.out").write_text("| valid_Default | 5.0 | 10.0 |\n", encoding="utf-8")
    (d2 / "m_s2.model").write_text("winner_bytes", encoding="utf-8")

    # Seed 333: worst (E=10.0, F=20.0)
    d3 = train_dir / "run_seed_333"
    d3.mkdir(parents=True)
    (d3 / "training.out").write_text("| valid_Default | 10.0 | 20.0 |\n", encoding="utf-8")
    (d3 / "m_s3.model").write_text("model3", encoding="utf-8")

    assert parse_valid_default_metrics((d1 / "training.out").read_text(encoding="utf-8")) == (10.0, 20.0)

    outcome = evaluate_and_select_model(
        runs=runs,
        training_dir=train_dir,
        model_dir=model_dir,
        log_filename="training.out",
    )
    assert outcome is not None
    assert outcome["winner"]["seed"] == 222
    assert outcome["winner"]["mean_perc"] == pytest.approx(50.0)

    assert (model_dir / "m_s2.model").read_text(encoding="utf-8") == "winner_bytes"
    assert not (model_dir / "m_s1.model").exists()
    summary = (model_dir / "model_selection_summary.txt").read_text(encoding="utf-8")
    assert "222" in summary and "<-- BEST" in summary


def test_model_selection_log_file_auto_inherits_mace_training_output(
    tmp_path: Path, make_v2_config
):
    cfg_path, cfg = make_v2_config(
        runs=[
            {"id": 1, "name": "m_a", "seed": 11},
            {"id": 2, "name": "m_b", "seed": 22},
        ],
        mace_extra={
            "slurm": {
                "profile": "gpu_boost",
                "output": "training.out",
                "error": "training.err",
            }
        },
        model_sel_extra={"log_file": "auto"},
    )
    loaded = load_config(cfg_path)

    train_dir = tmp_path / "06_MACE_TRAINING"
    (train_dir / "run_seed_11").mkdir(parents=True)
    (train_dir / "run_seed_22").mkdir(parents=True)
    (train_dir / "run_seed_11" / "training.out").write_text(
        "| valid_Default | 20.0 | 40.0 |\n", encoding="utf-8"
    )
    (train_dir / "run_seed_11" / "m_a.model").write_text("a", encoding="utf-8")
    (train_dir / "run_seed_22" / "training.out").write_text(
        "| valid_Default | 8.0 | 16.0 |\n", encoding="utf-8"
    )
    (train_dir / "run_seed_22" / "m_b.model").write_text("b_win", encoding="utf-8")

    ctx = BlockContext(
        config=loaded,
        root_dir=tmp_path,
        work_dir=tmp_path / "MODEL",
        config_path=cfg_path,
        src_dir=tmp_path,
    )
    block = ModelSelectionBlock()
    assert block.check_upstream_inputs(ctx) == []
    res = block.run(ctx)

    assert res.metadata["winner"]["seed"] == 22
    assert (tmp_path / "MODEL" / "m_b.model").read_text(encoding="utf-8") == "b_win"

    # Explicit override still takes precedence over mace_training.slurm.output
    loaded["blocks"]["model_selection"]["log_file"] = "custom_explicit.out"
    assert block._resolve_log_filename(ctx) == "custom_explicit.out"
