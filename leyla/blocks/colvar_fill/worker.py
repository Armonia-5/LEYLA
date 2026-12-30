"""Worker executing CV-space hole filling (`colvar_fill`) and producing combined CP2K inputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from leyla.core.colvar import (
    build_frame_to_row_lookup,
    check_header_cv_compatibility,
    compute_cv_space_id,
    extract_cv_matrix,
    parse_colvar_file,
    parse_xyz_comment_kv,
    read_xyz_frame_headers,
    select_colvar_fill_frames,
    upsert_comment_kv,
)
from leyla.core.config import load_config
from leyla.core.utils import ensure_dir, find_file, log, to_posix_path, write_text_lf


def _stream_annotate_soap_frames(
    soap_xyz: Path,
    *,
    cv_matrix: np.ndarray,
    row_lookup: dict[int, int],
    eff_space_id: str,
) -> tuple[list[str], int]:
    """Read `soap_xyz` frames and return annotated XYZ lines with `selection_source=soap`."""
    lines_out: list[str] = []
    n_frames = 0
    with open(soap_xyz, "r", encoding="utf-8", errors="replace") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            stripped = header.strip()
            if not stripped:
                continue
            n_atoms = int(stripped)
            comment = handle.readline().rstrip("\r\n")
            atom_lines = [handle.readline().rstrip("\r\n") for _ in range(n_atoms)]

            kv = parse_xyz_comment_kv(comment)
            orig_raw = kv.get("orig_frame_index")
            target_idx = (
                int(orig_raw)
                if isinstance(orig_raw, int) and not isinstance(orig_raw, bool)
                else None
            )

            comment = upsert_comment_kv(comment, "selection_source", "soap")
            if target_idx is not None and target_idx in row_lookup:
                vals = cv_matrix[row_lookup[target_idx]]
                comment = upsert_comment_kv(comment, "cv_space_id", eff_space_id)
                for d_idx, val in enumerate(vals):
                    comment = upsert_comment_kv(comment, f"cv_{d_idx}", f"{float(val):.8f}")

            lines_out.append(str(n_atoms))
            lines_out.append(comment)
            lines_out.extend(atom_lines)
            n_frames += 1
    return lines_out, n_frames


def _extract_added_frames_lines(
    traj_xyz: Path,
    *,
    added_indices: list[int],
    cv_matrix: np.ndarray,
    row_lookup: dict[int, int],
    eff_space_id: str,
    uncertainties_by_frame: dict[int, float],
) -> tuple[list[str], list[int]]:
    """Stream `traj_xyz` extracting `added_indices` annotated with `selection_source=colvar`."""
    if not added_indices:
        return [], []

    target_set = set(int(i) for i in added_indices)
    lines_out: list[str] = []
    extracted_indices: list[int] = []

    with open(traj_xyz, "r", encoding="utf-8", errors="replace") as handle:
        raw_pos = 0
        while True:
            header = handle.readline()
            if not header:
                break
            stripped = header.strip()
            if not stripped:
                continue
            n_atoms = int(stripped)
            comment = handle.readline().rstrip("\r\n")
            atom_lines = [handle.readline().rstrip("\r\n") for _ in range(n_atoms)]

            kv = parse_xyz_comment_kv(comment)
            orig_raw = kv.get("orig_frame_index")
            eff_idx = (
                int(orig_raw)
                if isinstance(orig_raw, int) and not isinstance(orig_raw, bool)
                else raw_pos
            )
            raw_pos += 1

            if eff_idx not in target_set:
                continue

            comment = upsert_comment_kv(comment, "orig_frame_index", str(eff_idx))
            comment = upsert_comment_kv(comment, "selection_source", "colvar")
            comment = upsert_comment_kv(comment, "cv_space_id", eff_space_id)
            sig = uncertainties_by_frame.get(eff_idx)
            if sig is not None and math.isfinite(float(sig)):
                comment = upsert_comment_kv(comment, "uncertainty", f"{float(sig):.8g}")

            vals = cv_matrix[row_lookup[eff_idx]]
            for d_idx, val in enumerate(vals):
                comment = upsert_comment_kv(comment, f"cv_{d_idx}", f"{float(val):.8f}")

            lines_out.append(str(n_atoms))
            lines_out.append(comment)
            lines_out.extend(atom_lines)
            extracted_indices.append(eff_idx)

    return lines_out, extracted_indices


def run_colvar_fill(
    cfg: dict[str, Any],
    root_dir: str | Path,
    work_dir: str | Path,
    *,
    colvar_file: str | Path | None = None,
    soap_xyz: str | Path | None = None,
    traj_xyz: str | Path | None = None,
    qbc_xyz: str | Path | None = None,
) -> dict[str, Any]:
    """Run CV-hole enrichment after `soap_filter` and write combined XYZ + reports."""
    r_dir = Path(root_dir).resolve()
    w_dir = ensure_dir(work_dir)
    blocks_cfg = cfg.get("blocks", {})
    fill_cfg = blocks_cfg.get("colvar_fill", {})

    raw_colvar = colvar_file or fill_cfg.get("colvar_file", "COLVAR")
    colvar_path = find_file(str(raw_colvar), r_dir, w_dir)
    if not colvar_path.is_file():
        raise FileNotFoundError(
            f"colvar_fill is enabled, but COLVAR file was not found: {colvar_path}"
        )

    stride = int(fill_cfg.get("colvar_stride", 1))
    colvar_data = parse_colvar_file(colvar_path, stride=stride)
    cv_columns = list(fill_cfg.get("cv_columns", []))
    cv_matrix, cv_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    explicit_space_id = fill_cfg.get("cv_space_id")
    eff_space_id = compute_cv_space_id(explicit_space_id, cv_labels)
    use_prev_cv = bool(fill_cfg.get("use_previous_cv_headers", True))
    row_lookup = build_frame_to_row_lookup(colvar_data)

    soap_cfg = blocks_cfg.get("soap_filter", {})
    soap_dir = r_dir / str(soap_cfg.get("dirname") or "03_SOAP")
    soap_path = (
        Path(soap_xyz)
        if soap_xyz is not None
        else soap_dir / str(soap_cfg.get("output_file") or "selected_with_soap_final.extxyz")
    )
    if not soap_path.is_file():
        raise FileNotFoundError(f"SOAP output XYZ not found for colvar_fill: {soap_path}")

    step1_cfg = blocks_cfg.get("lammps_to_xyz", {})
    step1_dir = r_dir / str(step1_cfg.get("dirname") or "01_LAMMPS_TO_XYZ")
    traj_path = (
        Path(traj_xyz)
        if traj_xyz is not None
        else step1_dir / str(step1_cfg.get("output_file") or "traj.xyz")
    )

    step2_cfg = blocks_cfg.get("mace_uncertainty", {})
    step2_dir = r_dir / str(step2_cfg.get("dirname") or "02_MACE_CALCULATOR")
    if qbc_xyz is not None:
        qbc_path: Path | None = Path(qbc_xyz) if Path(qbc_xyz).is_file() else None
    else:
        cand_std = step2_dir / str(step2_cfg.get("output_file") or "traj-std.xyz")
        cand_thr = step2_dir / str(step2_cfg.get("out_thresh") or "traj-above-thresh.xyz")
        qbc_path = cand_std if cand_std.is_file() else (cand_thr if cand_thr.is_file() else None)

    # Read SOAP coverage + uncertainties
    soap_headers = read_xyz_frame_headers(soap_path)
    covered_orig: set[int] = set()
    uncertainties_by_frame: dict[int, float] = {}
    for rec in soap_headers:
        if rec["orig_frame_index"] is not None:
            o_idx = int(rec["orig_frame_index"])
            covered_orig.add(o_idx)
            if rec["uncertainty"] is not None:
                uncertainties_by_frame[o_idx] = float(rec["uncertainty"])

    if qbc_path is not None:
        for rec in read_xyz_frame_headers(qbc_path):
            if rec["orig_frame_index"] is not None and rec["uncertainty"] is not None:
                uncertainties_by_frame[int(rec["orig_frame_index"])] = float(rec["uncertainty"])

    # Collect extra covered CV coordinates from prev_colvar_file or compatible training_data_file
    extra_covered_cv: list[list[float]] = []
    ignored_prev_cv_headers = 0
    warned_cv_space = False

    prev_colvar_cfg = fill_cfg.get("prev_colvar_file")
    if prev_colvar_cfg is not None:
        prev_path = find_file(str(prev_colvar_cfg), r_dir, w_dir)
        if prev_path.is_file():
            prev_data = parse_colvar_file(prev_path, stride=1)
            prev_mat, _, _ = extract_cv_matrix(prev_data, cv_columns)
            extra_covered_cv.extend([float(v) for v in row] for row in prev_mat.tolist())

    tr_name = soap_cfg.get("training_data_file")
    new_name = soap_cfg.get("new_data_file")
    if tr_name and tr_name != new_name:
        tr_path = find_file(str(tr_name), soap_dir, r_dir)
        if tr_path.is_file():
            for rec in read_xyz_frame_headers(tr_path):
                hcv, reject_reason = check_header_cv_compatibility(
                    rec["kv"],
                    cv_labels,
                    current_cv_space_id=eff_space_id,
                    explicit_cv_space_id=explicit_space_id,
                    use_previous_cv_headers=use_prev_cv,
                )
                if reject_reason is not None:
                    ignored_prev_cv_headers += 1
                    if not warned_cv_space:
                        log(
                            f"Ignoring legacy header cv_* coordinates in '{tr_path.name}': {reject_reason}.",
                            "WARNING",
                        )
                        warned_cv_space = True
                if hcv is not None:
                    extra_covered_cv.append(hcv)

    max_unc_raw = fill_cfg.get("max_uncertainty")
    if max_unc_raw is None:
        max_unc_raw = step2_cfg.get("threshold_max")
    max_unc = float(max_unc_raw) if max_unc_raw is not None else None

    sel = select_colvar_fill_frames(
        colvar_data,
        cv_columns,
        covered_orig_indices=covered_orig,
        extra_covered_cv_points=extra_covered_cv if extra_covered_cv else None,
        uncertainties_by_frame=uncertainties_by_frame if uncertainties_by_frame else None,
        frames_per_cell=int(fill_cfg.get("frames_per_cell", 1)),
        max_added_frames=fill_cfg.get("max_added_frames"),
        strategy=str(fill_cfg.get("strategy", "highest_safe_uncertainty")),
        max_uncertainty=max_unc,
        fallback_lowest_if_all_above_max=bool(fill_cfg.get("fallback_lowest_if_all_above_max", True)),
        seed=int(fill_cfg.get("seed", 42)),
        grid_spacing=fill_cfg.get("grid_spacing"),
        n_bins=int(fill_cfg.get("n_bins", 40)),
        cv_bounds=fill_cfg.get("cv_bounds"),
    )

    added_indices: list[int] = list(sel["selected_orig_indices"])
    if added_indices and not traj_path.is_file():
        raise FileNotFoundError(
            f"colvar_fill selected {len(added_indices)} frame(s) to add, but trajectory '{traj_path}' was not found."
        )

    soap_lines, soap_count = _stream_annotate_soap_frames(
        soap_path,
        cv_matrix=cv_matrix,
        row_lookup=row_lookup,
        eff_space_id=eff_space_id,
    )
    added_lines, extracted_indices = (
        _extract_added_frames_lines(
            traj_path,
            added_indices=added_indices,
            cv_matrix=cv_matrix,
            row_lookup=row_lookup,
            eff_space_id=eff_space_id,
            uncertainties_by_frame=uncertainties_by_frame,
        )
        if added_indices
        else ([], [])
    )

    if added_indices and len(extracted_indices) != len(added_indices):
        missing = sorted(set(added_indices) - set(extracted_indices))
        raise ValueError(
            f"Could not extract all selected colvar_fill frames from '{traj_path}'; missing indices={missing[:10]}."
        )

    out_combined = w_dir / str(fill_cfg.get("out_combined_xyz", "combined_for_cp2k.xyz"))
    out_added = w_dir / str(fill_cfg.get("out_added_xyz", "colvar_added.xyz"))
    combined_lines = soap_lines + added_lines
    write_text_lf(out_combined, "\n".join(combined_lines) + ("\n" if combined_lines else ""))
    write_text_lf(out_added, "\n".join(added_lines) + ("\n" if added_lines else ""))

    # Mapping file
    mapping_lines = [
        f"# cv_space_id={eff_space_id} soap_frames={soap_count} added_frames={len(extracted_indices)}",
        "# added_pos orig_frame_index raw_colvar_row uncertainty " + " ".join(cv_labels),
    ]
    for pos, (fidx, raw_r, sig, cv_row) in enumerate(
        zip(
            sel["selected_orig_indices"],
            sel["selected_raw_colvar_rows"],
            sel["selected_uncertainties"],
            sel["selected_cv_values"].tolist(),
        )
    ):
        sig_str = f"{float(sig):.8f}" if sig is not None else "NA"
        cv_str = " ".join(f"{float(v):.8f}" for v in cv_row)
        mapping_lines.append(f"{pos} {fidx} {raw_r} {sig_str} {cv_str}")
    mapping_path = w_dir / "colvar_fill.mapping.txt"
    write_text_lf(mapping_path, "\n".join(mapping_lines) + "\n")

    pdb_path: Path | None = None
    if bool(fill_cfg.get("write_pdb", False)) and extracted_indices:
        try:
            from ase.io import read as ase_read, write as ase_write

            atoms_list = ase_read(str(out_added), index=":")
            pdb_cand = out_added.with_suffix(".pdb")
            ase_write(str(pdb_cand), atoms_list)
            pdb_path = pdb_cand
        except Exception as exc:
            log(f"Skipping optional colvar_added PDB export ({out_added.with_suffix('.pdb').name}): {exc}", "WARNING")

    total_combined = soap_count + len(extracted_indices)
    results = {
        "block": "colvar_fill",
        "enabled": True,
        "colvar_file": to_posix_path(colvar_path),
        "cv_labels": cv_labels,
        "cv_space_id": eff_space_id,
        "strategy": str(fill_cfg.get("strategy", "highest_safe_uncertainty")),
        "max_uncertainty": max_unc,
        "soap_frames": soap_count,
        "added_frames": len(extracted_indices),
        "total_combined_frames": total_combined,
        "n_total_occupied_cells": int(sel["n_total_occupied_cells"]),
        "n_covered_cells_before": int(sel["n_covered_cells_before"]),
        "n_empty_cells": int(sel["n_empty_cells"]),
        "n_cells_filled": int(sel["n_cells_filled"]),
        "n_candidates_before_cap": int(sel["n_candidates_before_cap"]),
        "max_added_frames": fill_cfg.get("max_added_frames"),
        "truncated_by_cap": bool(sel["truncated_by_cap"]),
        "fallback_cells_used": int(sel["fallback_cells_used"]),
        "skipped_unsafe_cells": int(sel["skipped_unsafe_cells"]),
        "ignored_prev_cv_headers": ignored_prev_cv_headers,
        "combined_xyz": to_posix_path(out_combined),
        "added_xyz": to_posix_path(out_added),
        "mapping_file": to_posix_path(mapping_path),
        "pdb_file": to_posix_path(pdb_path) if pdb_path is not None else None,
    }
    results_path = w_dir / "colvar_fill_results.json"
    write_text_lf(results_path, json.dumps(results, indent=2) + "\n")

    summary_lines = [
        "==========================================================================",
        "LEYLA V2 - COLVAR_FILL SUMMARY",
        "==========================================================================",
        f"COLVAR file             : {to_posix_path(colvar_path)} (stride={stride})",
        f"CV columns / space ID   : {cv_labels} | cv_space_id='{eff_space_id}'",
        f"Strategy / max_sigma    : {results['strategy']} | max_uncertainty={max_unc}",
        f"Grid occupied / covered : {results['n_total_occupied_cells']} / {results['n_covered_cells_before']}",
        f"Empty cells / filled    : {results['n_empty_cells']} / {results['n_cells_filled']}",
        f"Fallback / skipped cells: {results['fallback_cells_used']} / {results['skipped_unsafe_cells']}",
        f"SOAP frames input       : {soap_count}",
        f"Added COLVAR frames     : {len(extracted_indices)} (before cap={results['n_candidates_before_cap']}, truncated={results['truncated_by_cap']})",
        f"Total combined for CP2K : {total_combined} -> {to_posix_path(out_combined)}",
        f"Ignored prev cv_* hdrs  : {ignored_prev_cv_headers}",
        "==========================================================================",
    ]
    summary_path = w_dir / "colvar_fill_summary.txt"
    write_text_lf(summary_path, "\n".join(summary_lines) + "\n")

    log(
        f"colvar_fill completed: SOAP={soap_count}, added={len(extracted_indices)}, "
        f"combined={total_combined} -> '{to_posix_path(out_combined)}'."
    )
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LEYLA Step 3B - COLVAR Fill Worker")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--root", default=".", help="Simulation root directory")
    parser.add_argument("--work-dir", default=".", help="Block working directory")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_colvar_fill(cfg=cfg, root_dir=args.root, work_dir=args.work_dir)


if __name__ == "__main__":
    main()
