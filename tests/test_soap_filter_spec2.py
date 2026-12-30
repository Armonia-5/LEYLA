"""Offline tests for Spec 2: soap_filter batch/pre-alloc parity, resume fix, box_size, and FPS."""

from __future__ import annotations

from pathlib import Path
import sys
import types
import numpy as np
import pytest
import yaml

from leyla.blocks.base import BlockContext
from leyla.blocks.soap_filter.block import SoapFilterBlock
from leyla.blocks.soap_filter.selection import (
    normalize_soap_vectors,
    resolve_n_jobs,
    select_fps,
    select_threshold,
    write_soap_summary,
)
from leyla.blocks.soap_filter.worker import compute_soap_kernel_for_new_structures, set_box_size
from leyla.core.config import ConfigError, load_config


def _v1_reference_threshold(
    train_raw: np.ndarray,
    cand_raw: np.ndarray,
    zeta: int | float,
    threshold: float,
) -> tuple[list[int], list[float]]:
    """Exact V1 sequential algorithm (np.vstack + np.dot) for mathematical parity checks."""
    train_norms = np.linalg.norm(train_raw, axis=1).reshape(-1, 1)
    train_soap_norm = train_raw / train_norms
    selected_indices: list[int] = []
    selected_max_kernels: list[float] = []

    for idx in range(len(cand_raw)):
        v_new = cand_raw[idx]
        v_new_norm = v_new / np.linalg.norm(v_new)
        kernel_vector = np.power(np.dot(train_soap_norm, v_new_norm), zeta)
        max_k = float(np.max(kernel_vector))
        if max_k < threshold:
            selected_indices.append(idx)
            selected_max_kernels.append(max_k)
            train_soap_norm = np.vstack([train_soap_norm, v_new_norm])
    return selected_indices, selected_max_kernels


@pytest.mark.parametrize("zeta,threshold", [(1, 0.72), (2, 0.55)])
def test_v1_vs_v2_threshold_mathematical_parity(zeta: int, threshold: float):
    rng = np.random.default_rng(2026)
    # Positive SOAP-like descriptor vectors
    train_raw = rng.uniform(0.0, 1.0, size=(12, 24))
    cand_raw = rng.uniform(0.0, 1.0, size=(50, 24))
    # Inject near-duplicates of both train and earlier candidates
    cand_raw[5] = train_raw[3] * 1.7
    cand_raw[20] = cand_raw[2] * 0.5

    ref_idx, ref_k = _v1_reference_threshold(train_raw, cand_raw, zeta=zeta, threshold=threshold)

    v2_res = select_threshold(
        train_norm=normalize_soap_vectors(train_raw),
        candidate_norm=normalize_soap_vectors(cand_raw),
        zeta=zeta,
        threshold=threshold,
        verbose_kernels=False,
    )
    assert v2_res["selected_indices"] == ref_idx
    assert np.allclose(v2_res["selected_max_kernels"], ref_k, atol=1e-12, rtol=1e-12)


def test_fps_mode_respect_threshold_true_vs_false():
    # 4 orthogonal basis axes in R^4
    train_norm = np.array([[1.0, 0.0, 0.0, 0.0]])
    cands = normalize_soap_vectors(
        np.array(
            [
                [0.99, 0.10, 0.00, 0.00],  # 0: very close to train (~0.995)
                [0.00, 1.00, 0.00, 0.00],  # 1: novel orthogonal axis 2 (sim=0.0)
                [0.00, 0.99, 0.10, 0.00],  # 2: near-duplicate of 1
                [0.00, 0.00, 1.00, 0.00],  # 3: novel orthogonal axis 3 (sim=0.0)
                [0.00, 0.00, 0.00, 1.00],  # 4: novel orthogonal axis 4 (sim=0.0)
                [0.00, 0.00, 0.00, 0.995], # 5: duplicate of 4
            ]
        )
    )

    # With respect_threshold=True and target_n_structures=5, stops after picking the 3 orthogonal frames (1, 3, 4)
    res_stop = select_fps(
        train_norm=train_norm,
        candidate_norm=cands,
        zeta=1,
        target_n_structures=5,
        threshold=0.95,
        respect_threshold=True,
        cold_start=False,
    )
    assert res_stop["stopped_early"] is True
    assert set(res_stop["selected_indices"]) == {1, 3, 4}
    assert len(res_stop["selected_indices"]) == 3

    # With respect_threshold=False, forces exactly K=5 structures
    res_force = select_fps(
        train_norm=train_norm,
        candidate_norm=cands,
        zeta=1,
        target_n_structures=5,
        threshold=0.95,
        respect_threshold=False,
        cold_start=False,
    )
    assert res_force["stopped_early"] is False
    assert len(res_force["selected_indices"]) == 5
    assert set(res_force["selected_indices"][:3]) == {1, 3, 4}


def test_fps_cold_start_option_b_deterministic():
    cands = normalize_soap_vectors(
        np.array(
            [
                [1.0, 0.0, 0.0],  # 0: deterministic seed
                [0.99, 0.1, 0.0], # 1: close to 0
                [0.0, 1.0, 0.0],  # 2: orthogonal to 0
                [0.0, 0.0, 1.0],  # 3: orthogonal to 0 and 2
            ]
        )
    )
    res_k1 = select_fps(
        train_norm=np.empty((0, 3)),
        candidate_norm=cands,
        zeta=1,
        target_n_structures=1,
        cold_start=True,
    )
    assert res_k1["selected_indices"] == [0]

    res_k3 = select_fps(
        train_norm=np.empty((0, 3)),
        candidate_norm=cands,
        zeta=1,
        target_n_structures=3,
        threshold=0.95,
        respect_threshold=True,
        cold_start=True,
    )
    assert res_k3["selected_indices"][0] == 0
    assert set(res_k3["selected_indices"]) == {0, 2, 3}


def test_threshold_resume_bug_fix_prevents_duplicates(tmp_path: Path):
    train_norm = np.array([[1.0, 0.0, 0.0, 0.0]])
    cands = normalize_soap_vectors(
        np.array(
            [
                [0.0, 1.0, 0.0, 0.0],  # 0: selected
                [0.0, 0.0, 1.0, 0.0],  # 1: selected (before interruption)
                [0.0, 0.0, 1.0, 0.0],  # 2: exact duplicate of frame 1 (after interruption!)
                [0.0, 0.0, 0.0, 1.0],  # 3: selected
            ]
        )
    )

    continuous = select_threshold(train_norm, cands, zeta=1, threshold=0.95)
    assert continuous["selected_indices"] == [0, 1, 3]

    # Simulate timeout after frame index 1 -> resume from start_idx=2
    part1 = select_threshold(train_norm, cands[:2], zeta=1, threshold=0.95, total_candidates=4)
    assert part1["selected_indices"] == [0, 1]

    # Without restoring initial_selected_norm, frame 2 would be falsely selected!
    broken = select_threshold(
        train_norm, cands[2:], zeta=1, threshold=0.95, start_idx=2, total_candidates=4
    )
    assert 2 in broken["selected_indices"]

    # With restored initial_selected_norm, resumed result matches continuous run identically
    part2 = select_threshold(
        train_norm,
        cands[2:],
        zeta=1,
        threshold=0.95,
        start_idx=2,
        total_candidates=4,
        initial_selected_norm=cands[part1["selected_indices"]],
    )
    assert part1["selected_indices"] + part2["selected_indices"] == continuous["selected_indices"]

    summary_path = write_soap_summary(
        tmp_path / "soap_summary.txt",
        {
            "selection_mode": "fps",
            "cold_start": True,
            "n_jobs": 64,
            "box_size_mode": "from_file",
            "threshold": 0.999,
            "zeta": 1,
            "initial_train_count": 0,
            "resumed_pool_count": 0,
            "evaluated": 4,
            "selected_count": 3,
            "selected_max_kernels": [None, 0.0, 0.0],
            "target_n_structures": 5,
            "respect_threshold": True,
            "stopped_early": True,
            "elapsed_seconds": 0.123,
        },
    )
    raw = summary_path.read_bytes()
    assert b"\r\n" not in raw
    txt = raw.decode("utf-8")
    assert "FPS stopped_early      : True" in txt
    assert "Box size mode          : from_file" in txt


class _DummyAtoms:
    def __init__(self, cell, volume: float):
        self.cell = cell
        self._volume = volume
        self.pbc = False

    def get_volume(self) -> float:
        return self._volume

    def set_cell(self, cell) -> None:
        self.cell = cell

    def set_pbc(self, pbc: bool) -> None:
        self.pbc = pbc


def test_box_size_from_file_n_jobs_auto_and_config_validation(tmp_path: Path, monkeypatch, make_v2_config):
    # 1. box_size="from_file" preserves distinct per-frame cells and enforces volume > 0
    s1 = _DummyAtoms(cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]], volume=1000.0)
    s2 = _DummyAtoms(cell=[[12, 0, 0], [0, 12, 0], [0, 0, 12]], volume=1728.0)
    mode = set_box_size([s1, s2], "from_file")
    assert mode == "from_file"
    assert s1.cell[0][0] == 10 and s2.cell[0][0] == 12
    assert s1.pbc is True and s2.pbc is True

    s_empty = _DummyAtoms(cell=[[0, 0, 0], [0, 0, 0], [0, 0, 0]], volume=0.0)
    with pytest.raises(ValueError, match="zero-volume cell"):
        set_box_size([s1, s_empty], "from_file")

    # Fixed 3x3 sets cell on all frames as in V1
    fixed = [[13.72, 0.0, 0.0], [-6.86, 11.882, 0.0], [0.0, 0.0, 14.806]]
    assert set_box_size([s1, s2], fixed) == "fixed_3x3"
    assert s1.cell == fixed and s2.cell == fixed

    # 2. resolve_n_jobs("auto") reads SLURM_CPUS_PER_TASK and falls back to 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "64")
    assert resolve_n_jobs("auto") == 64
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert resolve_n_jobs("auto") == 1
    assert resolve_n_jobs(8) == 8

    # 3. Block SLURM rendering avoids OpenMP oversubscription when n_jobs="auto" & cpus_per_task=64
    cfg_path, cfg = make_v2_config()
    (tmp_path / "02_MACE_CALCULATOR").mkdir()
    (tmp_path / "02_MACE_CALCULATOR" / "traj-above-thresh.xyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    loaded = load_config(cfg_path)
    SoapFilterBlock().run(
        BlockContext(
            config=loaded,
            root_dir=tmp_path,
            work_dir=tmp_path / "03_SOAP",
            config_path=cfg_path,
            src_dir=tmp_path,
            dry_run=True,
        )
    )
    soap_sh = (tmp_path / "03_SOAP" / "soap_myjob.sh").read_text(encoding="utf-8")
    assert "export OMP_NUM_THREADS=1" in soap_sh

    # 4. Config validation errors for invalid Spec 2 fields
    for bad_soap in (
        {"selection_mode": "fps", "target_n_structures": None},
        {"selection_mode": "fps", "target_n_structures": 0},
        {"selection_mode": "invalid_mode"},
        {"n_jobs": 0},
        {"n_jobs": True},
        {"box_size": [[1, 2], [3, 4]]},
    ):
        _, bad_cfg = make_v2_config(soap_extra=bad_soap)
        bad_path = tmp_path / "bad_soap.yaml"
        bad_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bad_path)


def test_worker_fps_cold_start_end_to_end_skips_training_set_and_seeds_frame_zero(
    tmp_path: Path, monkeypatch
):
    """Verify worker.py in fps + cold-start passes train_norm=None (no self-similarity=1.0 masking)."""

    class _MockFrame(_DummyAtoms):
        def __init__(self, frame_id: int, vec: list[float]):
            super().__init__(cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]], volume=1000.0)
            self.frame_id = frame_id
            self.vec = np.array(vec, dtype=np.float64)

    frames = [
        _MockFrame(0, [1.0, 0.0, 0.0]),   # seed 0
        _MockFrame(1, [0.99, 0.1, 0.0]),  # near duplicate of 0
        _MockFrame(2, [0.0, 1.0, 0.0]),   # orthogonal 1
        _MockFrame(3, [0.0, 0.0, 1.0]),   # orthogonal 2
    ]
    read_calls: list[tuple[str, str]] = []
    create_calls: list[int] = []
    written_outputs: list[tuple[str, list[int]]] = []

    fake_ase = types.ModuleType("ase")
    fake_ase_io = types.ModuleType("ase.io")

    def _fake_read(filename, format=None, index=":"):
        read_calls.append((str(filename), str(index)))
        return list(frames)

    def _fake_write(filename, structures, append=False):
        written_outputs.append((str(filename), [s.frame_id for s in structures]))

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

    out_path = tmp_path / "selected_fps.extxyz"
    summary_path = tmp_path / "soap_summary.txt"

    cfg_step = {
        "training_data_file": "same_cold_start.xyz",
        "new_data_file": "same_cold_start.xyz",
        "output_file": str(out_path),
        "progress_file": str(tmp_path / "soap_progress.txt"),
        "summary_file": str(summary_path),
        "training_index": ":",
        "new_data_index": "::1",
        "selection_mode": "fps",
        "target_n_structures": 3,
        "respect_threshold": True,
        "n_jobs": 1,
        "zeta": 1,
        "threshold": 0.9990,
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

    # Read and SOAP.create must run ONLY once (for candidates, NOT for training_structures)
    assert len(read_calls) == 1
    assert create_calls == [4]
    assert len(written_outputs) == 1
    assert written_outputs[0][0] == str(out_path)
    assert written_outputs[0][1][0] == 0
    assert set(written_outputs[0][1]) == {0, 2, 3}

    summary_txt = summary_path.read_text(encoding="utf-8")
    assert "Cold-start             : True" in summary_txt
    assert "Initial train count    : 0" in summary_txt
    assert "Structures selected    : 3" in summary_txt


def test_orig_frame_index_preserved_lammps_to_soap_to_cp2k_to_ase(
    tmp_path: Path, monkeypatch
) -> None:
    """Ensure orig_frame_index survives Step 1 -> Step 3 (threshold & fps) -> Step 4 -> Step 5."""
    from leyla.blocks.cp2k_reftraj.chunking import (
        read_xyz_frames_with_metadata,
        write_chunks_and_manifest,
    )
    from leyla.blocks.cp2k_to_ase.worker import (
        _write_source_split_outputs,
        attach_frame_metadata_to_extxyz,
    )
    from leyla.blocks.lammps_to_xyz.worker import convert_lammpstrj_to_xyz
    from leyla.blocks.soap_filter.worker import (
        ensure_orig_frame_indices,
        resolve_ase_slice_indices,
    )

    # 1. Helper unit checks for ASE slice resolution
    assert resolve_ase_slice_indices(6, ":") == [0, 1, 2, 3, 4, 5]
    assert resolve_ase_slice_indices(6, "::2") == [0, 2, 4]
    assert resolve_ase_slice_indices(6, "1:5:2") == [1, 3]
    assert resolve_ase_slice_indices(6, "-2:") == [4, 5]
    assert resolve_ase_slice_indices(6, "-1") == [5]
    assert resolve_ase_slice_indices(6, "2") == [2]
    assert resolve_ase_slice_indices(6, "bad") is None
    assert resolve_ase_slice_indices(6, "::0") is None

    # 2. Step 1 (lammps_to_xyz) emits orig_frame_index=0, 1, ... on every header
    lammpstrj = tmp_path / "dump.lammpstrj"
    frame_tpl = (
        "ITEM: TIMESTEP\n{t}\n"
        "ITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n0.0 10.0\n0.0 10.0\n0.0 10.0\n"
        "ITEM: ATOMS id type x y z\n1 1 {x:.3f} 0.0 0.0\n"
    )
    lammpstrj.write_text(
        "".join(frame_tpl.format(t=i * 100, x=float(i)) for i in range(6)),
        encoding="utf-8",
        newline="\n",
    )
    traj_xyz = tmp_path / "traj.xyz"
    convert_lammpstrj_to_xyz(
        str(lammpstrj), str(traj_xyz), ["1"], ["Si"], expected_n_atoms=1
    )
    step1_frames = read_xyz_frames_with_metadata(traj_xyz)
    assert [f["orig_frame_index"] for f in step1_frames] == [0, 1, 2, 3, 4, 5]

    # 3. ensure_orig_frame_indices backfills missing indices according to slice and preserves existing ones
    class _InfoAtoms(_DummyAtoms):
        def __init__(self, vec: list[float], info: dict | None = None):
            super().__init__(cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]], volume=1000.0)
            self.vec = np.array(vec, dtype=np.float64)
            self.info = {} if info is None else dict(info)

    sliced_no_info = [_InfoAtoms([1, 0, 0]), _InfoAtoms([0, 1, 0]), _InfoAtoms([0, 0, 1])]
    ensure_orig_frame_indices(sliced_no_info, traj_xyz, "::2")
    assert [a.info["orig_frame_index"] for a in sliced_no_info] == [0, 2, 4]

    preserved = [
        _InfoAtoms([1, 0, 0], {"orig_frame_index": 10}),
        _InfoAtoms([0, 1, 0], {"orig_frame_index": 42}),
        _InfoAtoms([0, 0, 1], {"orig_frame_index": 99}),
    ]
    ensure_orig_frame_indices(preserved, traj_xyz, "::2")
    assert [a.info["orig_frame_index"] for a in preserved] == [10, 42, 99]

    # 4. Step 3 (soap_filter) preserves/backfills orig_frame_index in BOTH threshold and fps cold-start
    legacy_xyz = tmp_path / "legacy_no_orig.xyz"
    legacy_xyz.write_text(
        "".join('1\nProperties=species:S:1:pos:R:3 pbc="T T T"\nSi 0 0 0\n' for _ in range(6)),
        encoding="utf-8",
        newline="\n",
    )

    for mode, use_existing in (("threshold", False), ("fps", False), ("threshold", True), ("fps", True)):
        if use_existing:
            mock_frames = [
                _InfoAtoms([1.0, 0.0, 0.0], {"orig_frame_index": 10}),
                _InfoAtoms([0.0, 1.0, 0.0], {"orig_frame_index": 42}),
                _InfoAtoms([0.0, 0.0, 1.0], {"orig_frame_index": 99}),
            ]
            expected_indices = [10, 42, 99]
            src_file = str(traj_xyz)
        else:
            mock_frames = [
                _InfoAtoms([1.0, 0.0, 0.0]),
                _InfoAtoms([0.0, 1.0, 0.0]),
                _InfoAtoms([0.0, 0.0, 1.0]),
            ]
            expected_indices = [0, 2, 4]
            src_file = str(legacy_xyz)

        written_frames: list[_InfoAtoms] = []
        fake_ase = types.ModuleType("ase")
        fake_ase_io = types.ModuleType("ase.io")
        fake_ase_io.read = lambda filename, format=None, index=":": (
            list(written_frames) if "selected_" in str(filename) else list(mock_frames)
        )
        def _fake_write_orig(filename, structures, append=False):
            slist = structures if isinstance(structures, list) else [structures]
            if append and Path(filename).exists():
                written_frames.extend(slist)
            else:
                written_frames[:] = list(slist)
            Path(filename).write_text("mock", encoding="utf-8", newline="\n")

        fake_ase_io.write = _fake_write_orig
        fake_ase.io = fake_ase_io

        class _FakeSOAP2:
            def __init__(self, **kwargs):
                pass

            def create(self, cfg_slice, ctr_slice, n_jobs=1):
                return np.vstack([s.vec for s in cfg_slice])

        fake_dscribe = types.ModuleType("dscribe")
        fake_dscribe_desc = types.ModuleType("dscribe.descriptors")
        fake_dscribe_desc.SOAP = _FakeSOAP2
        fake_dscribe.descriptors = fake_dscribe_desc

        monkeypatch.setitem(sys.modules, "ase", fake_ase)
        monkeypatch.setitem(sys.modules, "ase.io", fake_ase_io)
        monkeypatch.setitem(sys.modules, "dscribe", fake_dscribe)
        monkeypatch.setitem(sys.modules, "dscribe.descriptors", fake_dscribe_desc)

        out_p = tmp_path / f"selected_{mode}_{int(use_existing)}.extxyz"
        prog_p = tmp_path / f"prog_{mode}_{int(use_existing)}.txt"
        sum_p = tmp_path / f"sum_{mode}_{int(use_existing)}.txt"
        compute_soap_kernel_for_new_structures(
            {
                "training_data_file": src_file,
                "new_data_file": src_file,
                "output_file": str(out_p),
                "progress_file": str(prog_p),
                "summary_file": str(sum_p),
                "training_index": ":",
                "new_data_index": "::2",
                "selection_mode": mode,
                "target_n_structures": 3 if mode == "fps" else None,
                "respect_threshold": True,
                "n_jobs": 1,
                "zeta": 1,
                "threshold": 0.9,
                "species": ["Si"],
                "r_cut": 5.0,
                "n_max": 4,
                "l_max": 4,
                "average": "inner",
                "sparse": False,
                "box_size": "from_file",
                "centers": [0],
            }
        )
        got_indices = [f.info.get("orig_frame_index") for f in written_frames]
        assert got_indices == expected_indices, f"Mismatch for {mode}, existing={use_existing}: {got_indices}"

    # 5. End-to-end Step 4 manifest -> Step 5 metadata reattachment & source split
    combined_in = tmp_path / "combined_for_cp2k.xyz"
    combined_in.write_text(
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 orig_frame_index=0 selection_source=soap\nSi 0 0 0\n'
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 orig_frame_index=2 selection_source=soap\nSi 1 0 0\n'
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 orig_frame_index=5 selection_source=colvar\nSi 2 0 0\n',
        encoding="utf-8",
        newline="\n",
    )
    frames_in = read_xyz_frames_with_metadata(combined_in)
    assert [f["orig_frame_index"] for f in frames_in] == [0, 2, 5]

    manifest = write_chunks_and_manifest(
        frames_in,
        tmp_path / "04_REFTRAJ",
        "combined_for_cp2k.xyz",
        "reftraj.inp",
        "&GLOBAL\n  PROJECT test\n&END GLOBAL\nFIRST_SNAPSHOT 1\nLAST_SNAPSHOT {{LAST_SNAPSHOT}}\n",
        n_chunks=1,
    )
    frames_by_snap = {int(f["local_snap"]): f for f in manifest["chunks"][0]["frames"]}

    step5_dir = tmp_path / "05_XYZ_TO_ASE"
    step5_dir.mkdir()
    all_extxyz = step5_dir / "all_data_active_learning.extxyz"
    all_extxyz.write_text(
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 REF_energy=-1.0\nSi 0 0 0\n'
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 REF_energy=-2.0\nSi 1 0 0\n'
        '1\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 REF_energy=-3.0\nSi 2 0 0\n',
        encoding="utf-8",
        newline="\n",
    )
    attach_frame_metadata_to_extxyz(all_extxyz, first_snapshot=1, chunk_frames_by_snap=frames_by_snap)
    _write_source_split_outputs(final_output_path=all_extxyz, work_dir=step5_dir, outlier_filter_cfg=None)

    all_out = read_xyz_frames_with_metadata(all_extxyz)
    soap_out = read_xyz_frames_with_metadata(step5_dir / "new_frames_soap.extxyz")
    colvar_out = read_xyz_frames_with_metadata(step5_dir / "new_frames_colvar.extxyz")
    assert [f["orig_frame_index"] for f in all_out] == [0, 2, 5]
    assert [f["orig_frame_index"] for f in soap_out] == [0, 2]
    assert [f["orig_frame_index"] for f in colvar_out] == [5]
