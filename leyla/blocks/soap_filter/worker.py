"""Worker script for optimized DScribe SOAP kernel novelty filtering and FPS."""

from __future__ import annotations

import argparse
import os
import re
import time
from typing import Any

import numpy as np

from leyla.blocks.soap_filter.selection import (
    normalize_soap_vectors,
    resolve_n_jobs,
    select_fps,
    select_threshold,
    write_soap_summary,
)
from leyla.core.config import load_config
from leyla.core.utils import count_xyz_frames


def set_box_size(structures, box_size: Any) -> str:
    """Set periodic cell on structures or validate per-frame cell when box_size='from_file'."""
    use_from_file = box_size is None or (
        isinstance(box_size, str) and box_size.strip().lower() == "from_file"
    )
    if use_from_file:
        for idx, structure in enumerate(structures):
            volume = abs(float(structure.get_volume()))
            if volume <= 1e-12:
                raise ValueError(
                    f"Structure at index {idx} has missing or zero-volume cell "
                    "while box_size='from_file'."
                )
            structure.set_pbc(True)
        return "from_file"

    for structure in structures:
        structure.set_cell(box_size)
        structure.set_pbc(True)
    return "fixed_3x3"


def soap_matrix(
    soap_obj,
    configurations,
    centers_list,
    n_jobs: int = 1,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute SOAP descriptor matrix in parallel chunks, ensuring 2D float64 output."""
    if not isinstance(configurations, list):
        configurations = [configurations]
    if len(configurations) == 0:
        return np.empty((0, 0), dtype=np.float64)

    chunks: list[np.ndarray] = []
    for start in range(0, len(configurations), chunk_size):
        cfg_slice = configurations[start : start + chunk_size]
        ctr_slice = centers_list[start : start + chunk_size]
        soap_vec = soap_obj.create(cfg_slice, ctr_slice, n_jobs=n_jobs)
        arr = np.asarray(soap_vec, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        chunks.append(arr)

    return np.vstack(chunks) if len(chunks) > 1 else chunks[0]


def save_selected_structures(filename: str, structures) -> None:
    """Save selected structures incrementally (append if output already exists)."""
    from ase.io import write

    if os.path.exists(filename):
        write(filename, structures, append=True)
    else:
        write(filename, structures)


def _ensure_list(atoms_or_list) -> list:
    return atoms_or_list if isinstance(atoms_or_list, list) else [atoms_or_list]


def resolve_ase_slice_indices(total_frames: int, index_spec: Any) -> list[int] | None:
    """Resolve an ASE index/slice specification to 0-based frame indices in [0, total_frames)."""
    if total_frames < 0:
        return None
    if isinstance(index_spec, bool):
        return None
    if isinstance(index_spec, int):
        idx = index_spec + total_frames if index_spec < 0 else index_spec
        return [idx] if 0 <= idx < total_frames else None
    if isinstance(index_spec, slice):
        if index_spec.step == 0:
            return None
        return list(range(*index_spec.indices(total_frames)))
    if isinstance(index_spec, str):
        raw = index_spec.strip()
        if not raw:
            return None
        if ":" not in raw:
            try:
                idx = int(raw)
            except ValueError:
                return None
            if idx < 0:
                idx += total_frames
            return [idx] if 0 <= idx < total_frames else None
        parts = raw.split(":")
        if len(parts) not in (2, 3):
            return None
        parsed: list[int | None] = []
        for part in parts:
            stripped = part.strip()
            if not stripped:
                parsed.append(None)
            else:
                try:
                    parsed.append(int(stripped))
                except ValueError:
                    return None
        if len(parsed) == 3 and parsed[2] == 0:
            return None
        sl = slice(*parsed)
        return list(range(*sl.indices(total_frames)))
    return None


def ensure_orig_frame_indices(
    structures: list,
    source_file: str | os.PathLike[str],
    index_spec: Any,
) -> None:
    """Backfill `atoms.info['orig_frame_index']` on frames that lack it, preserving existing values."""
    needs_backfill = [
        isinstance(getattr(s, "info", None), dict)
        and ("orig_frame_index" not in s.info or s.info["orig_frame_index"] is None)
        for s in structures
    ]
    if not any(needs_backfill):
        return

    indices: list[int] | None = None
    if source_file and os.path.isfile(source_file):
        total = count_xyz_frames(source_file)
        mapped = resolve_ase_slice_indices(total, index_spec)
        if mapped is not None and len(mapped) == len(structures):
            indices = mapped
    if indices is None:
        indices = list(range(len(structures)))

    for pos, (atoms, missing) in enumerate(zip(structures, needs_backfill)):
        if missing:
            atoms.info["orig_frame_index"] = int(indices[pos])


_PROGRESS_IDX_RE = re.compile(r"\bidx=(\d+)\b")
_PROGRESS_SEL_RE = re.compile(r"\bselected=(\d+)\b")


def parse_soap_progress(progress_file: str | os.PathLike[str]) -> tuple[int, int]:
    """Parse `soap_progress.txt`, supporting both legacy plain int and `idx=N selected=M`."""
    with open(progress_file, "r", encoding="utf-8") as handle:
        raw = handle.read().strip()
    if not raw:
        return -1, 0
    m_idx = _PROGRESS_IDX_RE.search(raw)
    if m_idx:
        last_idx = int(m_idx.group(1))
        m_sel = _PROGRESS_SEL_RE.search(raw)
        sel_count = int(m_sel.group(1)) if m_sel else 0
        return last_idx, sel_count
    return int(raw), 0


def write_soap_progress(progress_file: str | os.PathLike[str], idx: int, selected_count: int) -> None:
    """Write resume progress marker using strict LF endings."""
    with open(progress_file, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"idx={idx} selected={selected_count}\n")


def compute_soap_kernel_for_new_structures(cfg_step: dict[str, Any]) -> None:
    """Filter novel structures via batch DScribe SOAP descriptors ('threshold' or 'fps')."""
    from ase.io import read, write
    from dscribe.descriptors import SOAP

    t_start = time.perf_counter()

    training_data_file = cfg_step["training_data_file"]
    new_data_file = cfg_step["new_data_file"]
    output_file = cfg_step["output_file"]
    progress_file = cfg_step["progress_file"]
    summary_file = cfg_step.get("summary_file", "soap_summary.txt")

    training_index = cfg_step.get("training_index", "0:1")
    new_data_index = cfg_step.get("new_data_index", "::2")

    selection_mode = str(cfg_step.get("selection_mode", "threshold")).strip().lower()
    target_n_structures = cfg_step.get("target_n_structures")
    respect_threshold = bool(cfg_step.get("respect_threshold", True))
    n_jobs = resolve_n_jobs(cfg_step.get("n_jobs", "auto"))
    verbose_kernels = bool(cfg_step.get("verbose_kernels", False))

    zeta = cfg_step["zeta"]
    threshold = float(cfg_step["threshold"])
    box_size = cfg_step.get("box_size")
    centers = cfg_step["centers"]
    cold_start = training_data_file == new_data_file

    soap = SOAP(
        species=cfg_step["species"],
        periodic=True,
        r_cut=cfg_step["r_cut"],
        n_max=cfg_step["n_max"],
        l_max=cfg_step["l_max"],
        average=cfg_step["average"],
        sparse=cfg_step["sparse"],
    )

    new_structures = _ensure_list(read(new_data_file, format="extxyz", index=new_data_index))
    ensure_orig_frame_indices(new_structures, new_data_file, new_data_index)
    box_mode = set_box_size(new_structures, box_size)

    if cold_start and selection_mode == "fps":
        training_structures: list = []
    elif cold_start and selection_mode == "threshold":
        # Avoid re-reading the same file and comparing every frame against itself (kernel == 1.0)
        training_structures = new_structures[:1]
        print(
            "Cold-start threshold mode (training_data_file == new_data_file): "
            "using frame 0 as initial pool without re-reading file and starting evaluation from frame 1."
        )
    else:
        training_structures = _ensure_list(
            read(training_data_file, format="extxyz", index=training_index)
        )
        set_box_size(training_structures, box_size)

    if selection_mode == "threshold":
        seeded_frame_zero = False
        if os.path.exists(progress_file):
            last_processed, prev_prog_selected = parse_soap_progress(progress_file)
            start_idx = max(1, last_processed + 1) if cold_start else (last_processed + 1)
            print(f"Resuming from structure {start_idx}")
        elif cold_start and new_structures:
            last_processed = 0
            start_idx = 1
            prev_prog_selected = 1
            save_selected_structures(output_file, [new_structures[0]])
            write_soap_progress(progress_file, 0, 1)
            seeded_frame_zero = True
            print("Cold-start threshold mode: seeded frame 0 into output file.")
        else:
            last_processed = -1
            start_idx = 0
            prev_prog_selected = 0

        initial_selected_norm = None
        selected_total = prev_prog_selected
        if start_idx > 0 and os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            prev_selected = _ensure_list(read(output_file, format="extxyz", index=":"))
            set_box_size(prev_selected, box_size)
            prev_soap = soap_matrix(
                soap, prev_selected, [centers] * len(prev_selected), n_jobs=n_jobs
            )
            initial_selected_norm = normalize_soap_vectors(prev_soap)
            selected_total = len(prev_selected)
            print(
                f"Restored {len(prev_selected)} previously selected structure(s) "
                "into reference pool for resume."
            )

        remaining_structures = new_structures[start_idx:]
        if not remaining_structures:
            print("All structures were already processed in previous run.")
            write_soap_summary(
                summary_file,
                {
                    "selection_mode": "threshold",
                    "cold_start": cold_start,
                    "n_jobs": n_jobs,
                    "box_size_mode": box_mode,
                    "threshold": threshold,
                    "zeta": zeta,
                    "initial_train_count": len(training_structures),
                    "resumed_pool_count": len(initial_selected_norm) if initial_selected_norm is not None else 0,
                    "evaluated": 0,
                    "selected_count": 1 if seeded_frame_zero else 0,
                    "selected_max_kernels": [],
                    "elapsed_seconds": time.perf_counter() - t_start,
                },
            )
            return

        train_soap = soap_matrix(
            soap, training_structures, [centers] * len(training_structures), n_jobs=n_jobs
        )
        train_soap_norm = normalize_soap_vectors(train_soap)

        cand_soap = soap_matrix(
            soap, remaining_structures, [centers] * len(remaining_structures), n_jobs=n_jobs
        )
        cand_soap_norm = normalize_soap_vectors(cand_soap)

        progress_interval = 100
        last_candidate_idx = len(new_structures) - 1
        progress_state = {"selected": selected_total}

        def _on_step(idx: int, is_selected: bool, _max_k: float) -> None:
            if is_selected:
                save_selected_structures(output_file, [new_structures[idx]])
                progress_state["selected"] += 1
            if is_selected or ((idx + 1) % progress_interval == 0) or (idx == last_candidate_idx):
                write_soap_progress(progress_file, idx, progress_state["selected"])

        result = select_threshold(
            train_norm=train_soap_norm,
            candidate_norm=cand_soap_norm,
            zeta=zeta,
            threshold=threshold,
            start_idx=start_idx,
            total_candidates=len(new_structures),
            initial_selected_norm=initial_selected_norm,
            verbose_kernels=verbose_kernels,
            on_step=_on_step,
        )

        write_soap_summary(
            summary_file,
            {
                "selection_mode": "threshold",
                "cold_start": cold_start,
                "n_jobs": n_jobs,
                "box_size_mode": box_mode,
                "threshold": threshold,
                "zeta": zeta,
                "initial_train_count": len(training_structures),
                "resumed_pool_count": result["resumed_pool_count"],
                "evaluated": result["evaluated"],
                "selected_count": len(result["selected_indices"]) + (1 if seeded_frame_zero else 0),
                "selected_max_kernels": result["selected_max_kernels"],
                "elapsed_seconds": time.perf_counter() - t_start,
            },
        )
        print("All structures processed.")
        return

    if selection_mode == "fps":
        cand_soap = soap_matrix(
            soap, new_structures, [centers] * len(new_structures), n_jobs=n_jobs
        )
        cand_soap_norm = normalize_soap_vectors(cand_soap)

        if cold_start:
            train_soap_norm: np.ndarray | None = None
        else:
            train_soap = soap_matrix(
                soap, training_structures, [centers] * len(training_structures), n_jobs=n_jobs
            )
            train_soap_norm = normalize_soap_vectors(train_soap)

        fps_res = select_fps(
            train_norm=train_soap_norm,
            candidate_norm=cand_soap_norm,
            zeta=zeta,
            target_n_structures=int(target_n_structures),
            threshold=threshold,
            respect_threshold=respect_threshold,
            cold_start=cold_start,
        )

        selected_structs = [new_structures[i] for i in fps_res["selected_indices"]]
        if selected_structs:
            write(output_file, selected_structs)

        write_soap_summary(
            summary_file,
            {
                "selection_mode": "fps",
                "cold_start": cold_start,
                "n_jobs": n_jobs,
                "box_size_mode": box_mode,
                "threshold": threshold,
                "zeta": zeta,
                "initial_train_count": 0 if cold_start else len(training_structures),
                "resumed_pool_count": 0,
                "evaluated": fps_res["evaluated"],
                "selected_count": len(fps_res["selected_indices"]),
                "selected_max_kernels": fps_res["selected_max_kernels"],
                "target_n_structures": target_n_structures,
                "respect_threshold": respect_threshold,
                "stopped_early": fps_res["stopped_early"],
                "elapsed_seconds": time.perf_counter() - t_start,
            },
        )
        print("All structures processed.")
        return

    raise ValueError(f"Unsupported selection_mode: {selection_mode!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SOAP Filter for LEYLA")
    parser.add_argument(
        "--config", type=str, default="leyla_config.yaml", help="Path to config YAML file"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    compute_soap_kernel_for_new_structures(cfg["blocks"]["soap_filter"])


if __name__ == "__main__":
    main()
