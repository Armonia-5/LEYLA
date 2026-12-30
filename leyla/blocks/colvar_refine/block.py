"""Transversal block `colvar_refine`: targeted CV hotspot refinement rounds."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import yaml

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.colvar import (
    build_frame_to_row_lookup,
    compute_cv_space_id,
    extract_cv_matrix,
    parse_colvar_file,
    parse_xyz_comment_kv,
    read_xyz_frame_headers,
    select_colvar_refine_frames,
    upsert_comment_kv,
)
from leyla.core.utils import ensure_dir, find_file, log, safe_symlink, to_posix_path, write_text_lf

_ROUND_DIR_RE = re.compile(r"^round_(\d+)$")
_TRAJ_FILE_NAME_RE = re.compile(r"^(\s*TRAJ_FILE_NAME\s+)(\S+)(.*)$", re.IGNORECASE | re.MULTILINE)
_REFINEMENT_PIPELINE: tuple[str, ...] = (
    "cp2k_reftraj",
    "cp2k_to_ase",
    "mace_training",
    "model_selection",
    "model_export",
)


def list_existing_rounds(refinements_dir: Path) -> list[tuple[int, Path]]:
    """Return numerically sorted `(round_number, round_path)` pairs inside `REFINEMENTS/`."""
    if not refinements_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in refinements_dir.iterdir():
        if not entry.is_dir():
            continue
        match = _ROUND_DIR_RE.match(entry.name)
        if match:
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda pair: pair[0])
    return found


def next_round_dirname(refinements_dir: Path) -> str:
    """Return the next sequential refinement folder name (`round_01`, `round_02`, ...)."""
    existing = list_existing_rounds(refinements_dir)
    next_num = (existing[-1][0] + 1) if existing else 1
    return f"round_{next_num:02d}"


def _extract_orig_indices_from_xyz(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    indices: set[int] = set()
    for rec in read_xyz_frame_headers(path):
        if rec["orig_frame_index"] is not None:
            indices.add(int(rec["orig_frame_index"]))
    return indices


def find_latest_base_dataset(
    cfg: dict[str, Any],
    root_dir: Path,
    refinements_dir: Path,
) -> Path:
    """Find the latest labeled extxyz dataset: newest completed round or root Step 5 output."""
    blocks = cfg.get("blocks", {})
    ase_cfg = blocks.get("cp2k_to_ase", {})
    ase_dirname = str(ase_cfg.get("dirname") or "05_XYZ_TO_ASE")
    final_name = str(ase_cfg.get("final_output_name") or "all_data_active_learning.extxyz")

    for _, r_dir in reversed(list_existing_rounds(refinements_dir)):
        cand = r_dir / ase_dirname / final_name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand.resolve()

    return (root_dir / ase_dirname / final_name).resolve()


def collect_cumulative_excluded_indices(
    cfg: dict[str, Any],
    root_dir: Path,
    refinements_dir: Path,
) -> set[int]:
    """Collect all `orig_frame_index` already used across root and every previous refinement round."""
    blocks = cfg.get("blocks", {})
    soap_cfg = blocks.get("soap_filter", {})
    soap_dirname = str(soap_cfg.get("dirname") or "03_SOAP")
    soap_out = str(soap_cfg.get("output_file") or "selected_with_soap_final.extxyz")
    fill_cfg = blocks.get("colvar_fill", {})
    fill_dirname = str(fill_cfg.get("dirname") or "03B_COLVAR_FILL")
    fill_comb = str(fill_cfg.get("out_combined_xyz") or "combined_for_cp2k.xyz")
    ase_cfg = blocks.get("cp2k_to_ase", {})
    ase_dirname = str(ase_cfg.get("dirname") or "05_XYZ_TO_ASE")
    final_name = str(ase_cfg.get("final_output_name") or "all_data_active_learning.extxyz")
    rej_name = str(ase_cfg.get("outlier_filter", {}).get("rejected_file") or "rejected_outliers.extxyz")

    candidate_files = [
        root_dir / soap_dirname / soap_out,
        root_dir / fill_dirname / fill_comb,
        root_dir / ase_dirname / final_name,
        root_dir / ase_dirname / rej_name,
    ]
    for _, r_dir in list_existing_rounds(refinements_dir):
        candidate_files.extend(
            [
                r_dir / "candidates_for_cp2k.xyz",
                r_dir / ase_dirname / final_name,
                r_dir / ase_dirname / rej_name,
            ]
        )

    excluded: set[int] = set()
    for fpath in candidate_files:
        excluded.update(_extract_orig_indices_from_xyz(fpath))
    return excluded


def _parse_mae_errors_for_refine(mae_path: Path) -> dict[str, np.ndarray]:
    """Parse MAE_EVAL `per_frame_errors.dat`, detecting meV vs eV units from header.

    Defaults match `leyla.blocks.mae_eval.analysis` (`force_mae_meV_A` and `energy_abs_err_meV_atom`).
    """
    orig_list: list[int] = []
    fmae_ev_a: list[float] = []
    eerr_ev_atom: list[float] = []

    force_scale = 1e-3
    energy_scale = 1e-3

    for line in mae_path.read_text(encoding="utf-8", errors="replace").splitlines():
        st = line.strip()
        if not st:
            continue
        if st.startswith("#"):
            hdr_tokens = [tok.lower() for tok in st.lstrip("#").split()]
            # Columns: [0] frame_index [1] orig_frame_index [2] n_atoms [3] force_mae [4] ... [6] energy_abs_err
            if len(hdr_tokens) >= 4:
                ftok = hdr_tokens[3]
                if "ev_a" in ftok and "mev_a" not in ftok:
                    force_scale = 1.0
                elif "mev_a" in ftok:
                    force_scale = 1e-3
            if len(hdr_tokens) >= 7:
                etok = hdr_tokens[6]
                if "ev_atom" in etok and "mev_atom" not in etok:
                    energy_scale = 1.0
                elif "mev_atom" in etok:
                    energy_scale = 1e-3
            continue
        parts = st.split()
        if len(parts) < 6:
            continue
        try:
            orig_idx = int(parts[1])
            force_mae_raw = float(parts[3])
            energy_abs_raw = (
                float(parts[6]) if len(parts) >= 7 and parts[6].upper() != "NA" else float("nan")
            )
        except ValueError:
            continue
        if orig_idx < 0:
            continue
        orig_list.append(orig_idx)
        fmae_ev_a.append(force_mae_raw * force_scale)
        eerr_ev_atom.append(
            energy_abs_raw * energy_scale if math.isfinite(energy_abs_raw) else float("nan")
        )

    return {
        "orig_indices": np.asarray(orig_list, dtype=np.int64),
        "force_mae_ev_a": np.asarray(fmae_ev_a, dtype=np.float64),
        "energy_err_ev_atom": np.asarray(eerr_ev_atom, dtype=np.float64),
    }


def _load_post_qbc_uncertainties(qbc_path: Path) -> dict[int, float]:
    """Load `{orig_frame_index: sigma}` from a post-training QBC XYZ file."""
    unc_map: dict[int, float] = {}
    for rec in read_xyz_frame_headers(qbc_path):
        o_idx = rec.get("orig_frame_index")
        sig = rec.get("uncertainty")
        if o_idx is not None and sig is not None and math.isfinite(float(sig)):
            unc_map[int(o_idx)] = float(sig)
    return unc_map


def _check_post_qbc_warning(
    qbc_path: Path,
    cfg: dict[str, Any],
    root_dir: Path,
) -> str | None:
    """Warn if `post_qbc_xyz` points inside the pre-training Step 2 uncertainty folder."""
    step2_dirname = str(
        cfg.get("blocks", {}).get("mace_uncertainty", {}).get("dirname") or "02_MACE_CALCULATOR"
    )
    posix_p = to_posix_path(qbc_path).lower()
    suspicious_markers = {
        "02_mace_uncertainty",
        "02_mace_calculator",
        step2_dirname.strip("/\\").lower(),
    }
    parts_lower = {part.lower() for part in qbc_path.parts}
    step2_dir = (root_dir / step2_dirname).resolve()
    try:
        inside_step2 = qbc_path.resolve().is_relative_to(step2_dir)
    except (OSError, ValueError):
        inside_step2 = False

    if inside_step2 or any(marker in parts_lower or f"/{marker}/" in posix_p for marker in suspicious_markers):
        msg = (
            f"post_qbc_xyz ('{to_posix_path(qbc_path)}') points inside the pre-training "
            f"Step 2 uncertainty directory ({step2_dirname}/ / 02_MACE_UNCERTAINTY/). "
            "For refinement rounds, prefer a post-training QBC uncertainty file computed "
            "with your trained ensemble."
        )
        log(f"[WARNING] {msg}", "WARNING")
        return msg
    return None


def _resolve_existing_path(raw: str | Path, root_dir: Path, src_dir: Path | None = None) -> Path:
    cand = Path(str(raw).strip())
    if cand.is_absolute():
        return cand
    found = find_file(str(raw), root_dir, src_dir)
    return found


def _write_candidates_files(
    *,
    source_traj: Path,
    out_xyz: Path,
    mapping_path: Path,
    selection: dict[str, Any],
    colvar_data: dict[str, Any],
    cv_columns: list[str | int],
    eff_space_id: str,
    write_pdb: bool,
) -> tuple[list[int], Path | None]:
    """Stream `source_traj` extracting selected hotspot frames with provenance headers."""
    records_by_idx = {
        int(rec["orig_frame_index"]): rec for rec in selection["selected_records"]
    }
    cv_matrix, cv_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    row_lookup = build_frame_to_row_lookup(colvar_data)

    out_lines: list[str] = []
    mapping_lines = [
        "# colvar_refine hotspot candidate mapping",
        "# pos orig_frame_index reason uncertainty " + " ".join(cv_labels),
    ]
    extracted: list[int] = []
    written_pos = 0

    with open(source_traj, "r", encoding="utf-8", errors="replace") as handle:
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

            rec = records_by_idx.get(eff_idx)
            if rec is None:
                continue

            comment = upsert_comment_kv(comment, "orig_frame_index", str(eff_idx))
            comment = upsert_comment_kv(comment, "selection_source", "colvar_refine")
            comment = upsert_comment_kv(comment, "cv_space_id", eff_space_id)
            sig = rec.get("uncertainty")
            if sig is not None and math.isfinite(float(sig)):
                comment = upsert_comment_kv(comment, "uncertainty", f"{float(sig):.8g}")

            vals = cv_matrix[row_lookup[eff_idx]]
            for d_idx, val in enumerate(vals):
                comment = upsert_comment_kv(comment, f"cv_{d_idx}", f"{float(val):.8f}")

            out_lines.append(str(n_atoms))
            out_lines.append(comment)
            out_lines.extend(atom_lines)

            sig_txt = f"{float(sig):.8g}" if (sig is not None and math.isfinite(float(sig))) else "NA"
            vals_txt = " ".join(f"{float(v):.8f}" for v in vals)
            mapping_lines.append(f"{written_pos} {eff_idx} {rec['reason']} {sig_txt} {vals_txt}")
            extracted.append(eff_idx)
            written_pos += 1

    if written_pos == 0:
        raise ValueError(
            f"No hotspot frames matching selected COLVAR indices were found in '{source_traj}'."
        )

    ensure_dir(out_xyz.parent)
    write_text_lf(out_xyz, "\n".join(out_lines) + "\n")
    write_text_lf(mapping_path, "\n".join(mapping_lines) + "\n")

    pdb_path: Path | None = None
    if write_pdb:
        try:
            from ase.io import read as ase_read, write as ase_write  # type: ignore[import-not-found]

            pdb_cand = out_xyz.with_suffix(".pdb")
            atoms_list = ase_read(str(out_xyz), index=":")
            ase_write(str(pdb_cand), atoms_list)
            pdb_path = pdb_cand
        except ImportError:
            log(
                "[WARNING] colvar_refine.write_pdb=true, but 'ase' is not installed; skipping PDB export.",
                "WARNING",
            )
        except Exception as exc:
            log(f"[WARNING] Failed to write optional PDB '{out_xyz.with_suffix('.pdb')}': {exc}", "WARNING")

    return extracted, pdb_path


def _resolve_root_asset(raw_val: Any, root_dir: Path, src_dir: Path | None = None) -> Any:
    if not isinstance(raw_val, str) or not raw_val.strip():
        return raw_val
    p = Path(raw_val.strip())
    if p.is_absolute():
        return to_posix_path(p)
    cand = find_file(raw_val.strip(), root_dir, src_dir)
    if cand.exists():
        return to_posix_path(cand.resolve())
    return raw_val


def _strip_restart_latest_flag(args: dict[str, Any]) -> None:
    """Remove any restart_latest key or CLI flag from `mace_training.common_args`."""
    for key in list(args.keys()):
        if key.strip().lstrip("-").lower() == "restart_latest":
            args.pop(key, None)


def _stage_round_cp2k_assets(
    root_cfg: dict[str, Any],
    *,
    root_dir: Path,
    src_dir: Path | None,
    round_dir: Path,
    traj_basename: str = "candidates_for_cp2k.xyz",
) -> dict[str, str]:
    """Stage CP2K `.inp` (with updated TRAJ_FILE_NAME) and optional coord files into `round_dir`."""
    ref_cfg = root_cfg.get("blocks", {}).get("cp2k_reftraj", {})
    staged_names: dict[str, str] = {}

    raw_inp = ref_cfg.get("inp_file")
    if isinstance(raw_inp, str) and raw_inp.strip():
        inp_src = find_file(raw_inp.strip(), root_dir, src_dir)
        inp_name = Path(raw_inp.strip()).name
        if inp_src.is_file():
            inp_text = inp_src.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            if _TRAJ_FILE_NAME_RE.search(inp_text):
                inp_text = _TRAJ_FILE_NAME_RE.sub(
                    lambda m: f"{m.group(1)}{traj_basename}{m.group(3)}",
                    inp_text,
                )
            write_text_lf(round_dir / inp_name, inp_text)
            staged_names["inp_file"] = inp_name

    for key in ("coord_dat", "coord_xyz"):
        raw_val = ref_cfg.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            asset_src = find_file(raw_val.strip(), root_dir, src_dir)
            if asset_src.is_file():
                asset_name = Path(raw_val.strip()).name
                safe_symlink(asset_src.resolve(), round_dir / asset_name)
                staged_names[key] = asset_name

    return staged_names


def _build_round_leyla_config(
    root_cfg: dict[str, Any],
    *,
    root_dir: Path,
    src_dir: Path | None,
    round_name: str,
    candidates_xyz: Path,
    latest_base_dataset: Path,
    staged_cp2k_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a self-contained isolated `leyla_config.yaml` dict for one refinement round."""
    rcfg = copy.deepcopy(root_cfg)
    staged = staged_cp2k_names or {}

    proj = rcfg.setdefault("project", {})
    base_gen = str(proj.get("generation") or "").strip()
    proj["generation"] = f"{base_gen} ({round_name})" if base_gen else round_name

    blocks = rcfg.setdefault("blocks", {})

    # Disable Step 3B so Step 4 reads candidates_for_cp2k.xyz directly
    fill_cfg = blocks.setdefault("colvar_fill", {})
    fill_cfg["enabled"] = False

    # Point Step 4 to round candidates (basename matches TRAJ_FILE_NAME; input_traj enables standalone CLI)
    ref_cfg = blocks.setdefault("cp2k_reftraj", {})
    cand_basename = candidates_xyz.name
    ref_cfg["traj_file"] = cand_basename
    ref_cfg["input_traj"] = to_posix_path(candidates_xyz.resolve())
    if "inp_file" in staged:
        ref_cfg["inp_file"] = staged["inp_file"]
    elif ref_cfg.get("inp_file"):
        ref_cfg["inp_file"] = _resolve_root_asset(ref_cfg["inp_file"], root_dir, src_dir)
    for key in ("coord_dat", "coord_xyz"):
        if key in staged:
            ref_cfg[key] = staged[key]
        elif key in ref_cfg and ref_cfg[key]:
            ref_cfg[key] = _resolve_root_asset(ref_cfg[key], root_dir, src_dir)

    # Configure Step 5 with reference_mad (read-only pool) + unified dataset output
    ase_cfg = blocks.setdefault("cp2k_to_ase", {})
    final_name = str(ase_cfg.get("final_output_name") or "all_data_active_learning.extxyz")
    if "inp_file" in staged:
        ase_cfg["inp_file"] = staged["inp_file"]
    elif ase_cfg.get("inp_file"):
        ase_cfg["inp_file"] = _resolve_root_asset(ase_cfg["inp_file"], root_dir, src_dir)
    of_cfg = ase_cfg.setdefault("outlier_filter", {})
    of_cfg["enabled"] = True
    of_cfg["mad_reference_mode"] = "reference_pool"
    of_cfg["reference_dataset_file"] = to_posix_path(latest_base_dataset.resolve())
    of_cfg["append_reference_after_filter"] = True

    # Ensure Step 6 uses the unified round dataset directly (no double-merging)
    soap_cfg = blocks.setdefault("soap_filter", {})
    soap_cfg["training_data_file"] = final_name
    soap_cfg["new_data_file"] = final_name

    # Clean fine-tuning from foundation model (never inherit a stale restart_latest)
    train_cfg = blocks.setdefault("mace_training", {})
    train_cfg["restart_latest"] = False
    mace_asset_keys = (
        "foundation_model",
        "pt_train_file",
        "valid_file",
        "test_file",
        "statistics_file",
    )
    common_args = train_cfg.get("common_args")
    if isinstance(common_args, dict):
        _strip_restart_latest_flag(common_args)
        common_args["train_file"] = final_name
        for asset_key in mace_asset_keys:
            if asset_key in common_args and common_args[asset_key]:
                common_args[asset_key] = _resolve_root_asset(
                    common_args[asset_key], root_dir, src_dir
                )
    for asset_key in mace_asset_keys:
        if asset_key in train_cfg and train_cfg[asset_key]:
            train_cfg[asset_key] = _resolve_root_asset(train_cfg[asset_key], root_dir, src_dir)

    # Preserve Step 7 auto log resolution and resolve any explicit Step 8 model paths
    ms_cfg = blocks.setdefault("model_selection", {})
    ms_cfg.setdefault("log_file", "auto")

    me_cfg = blocks.get("model_export")
    if isinstance(me_cfg, dict) and isinstance(me_cfg.get("models"), list):
        for entry in me_cfg["models"]:
            if isinstance(entry, dict):
                raw_p = str(entry.get("path", "")).strip()
                if raw_p and raw_p.lower() != "auto":
                    entry["path"] = _resolve_root_asset(raw_p, root_dir, src_dir)

    return rcfg


def _format_summary_text(
    *,
    round_name: str,
    round_dir: Path,
    latest_base_dataset: Path,
    selection: dict[str, Any],
    eff_space_id: str,
    warning_msg: str | None,
    round_cfg_path: Path,
    auto_submit: bool,
) -> str:
    mae_f_txt = (
        f"{selection['eff_mae_f_threshold']:.6f} eV/A"
        if selection["eff_mae_f_threshold"] is not None
        else "disabled"
    )
    mae_e_txt = (
        f"{selection['eff_mae_e_threshold']:.6f} eV/atom"
        if selection["eff_mae_e_threshold"] is not None
        else "disabled"
    )
    q_min_txt = f"{selection['qbc_min']:.6g}" if selection["qbc_min"] is not None else "none"
    q_max_txt = f"{selection['qbc_max']:.6g}" if selection["qbc_max"] is not None else "none"

    lines = [
        "=============================================================",
        f"        LEYLA colvar_refine - ROUND SUMMARY ({round_name})",
        "=============================================================",
        f"Round directory        : {to_posix_path(round_dir)}",
        f"Reference base dataset : {to_posix_path(latest_base_dataset)}",
        f"cv_space_id            : {eff_space_id}",
        f"Combine mode           : {selection['combine_mode']}",
        f"Neighbor radius        : {selection['neighbor_radius']}",
        f"Effective MAE_F thresh : {mae_f_txt}",
        f"Effective MAE_E thresh : {mae_e_txt}",
        f"QBC band [min, max]    : [{q_min_txt}, {q_max_txt}]",
        f"MAE hot cells          : {selection['n_mae_hot_cells']} (mapped={selection['n_mae_mapped']}, unmapped={selection['n_mae_unmapped']})",
        f"QBC hot cells          : {selection['n_qbc_hot_cells']} (mapped={selection['n_qbc_mapped']}, unmapped={selection['n_qbc_unmapped']})",
        f"Seed / target cells    : {selection['n_seed_hot_cells']} / {selection['n_target_cells']}",
        f"Excluded overlap       : {selection['n_excluded_overlap']}",
        f"Selected frames        : {selection['n_selected']} (before_cap={selection['n_candidates_before_cap']}, truncated={selection['truncated_by_cap']})",
        f"Cells covered          : {selection['n_cells_selected']}",
        f"Auto submit            : {auto_submit}",
    ]
    if warning_msg:
        lines.append("")
        lines.append(f"[WARNING] {warning_msg}")
    lines.append("")
    lines.append("Next command (Steps 4 -> 8 inside isolated round):")
    lines.append(
        f"  leyla run --root {to_posix_path(round_dir)} --config {to_posix_path(round_cfg_path)} "
        "--from cp2k_reftraj --to model_export"
    )
    return "\n".join(lines) + "\n"


class ColvarRefineBlock(BaseBlock):
    """Selects CV hotspot frames (MAE/QBC) and prepares an isolated `REFINEMENTS/round_XX/` workspace."""

    name = "colvar_refine"
    category = "transversal"
    description = "Select MAE/QBC CV hotspot frames and prepare an isolated refinement round workspace"
    requires = ()
    produces = ("refinement_round",)
    default_dirname = "REFINEMENTS"

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING TRANSVERSAL BLOCK: COLVAR_REFINE ===")
        blk_cfg = self.get_block_config(ctx)
        refinements_dir = ctx.work_dir

        # 1. Resolve and parse COLVAR
        raw_colvar = str(blk_cfg.get("colvar_file", "COLVAR"))
        colvar_path = _resolve_existing_path(raw_colvar, ctx.root_dir, ctx.src_dir)
        if not colvar_path.is_file():
            raise FileNotFoundError(f"colvar_refine requires an existing COLVAR file: {colvar_path}")
        stride = int(blk_cfg.get("colvar_stride", 1))
        colvar_data = parse_colvar_file(colvar_path, stride=stride)
        cv_columns = list(blk_cfg.get("cv_columns", []))
        _, cv_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
        eff_space_id = compute_cv_space_id(blk_cfg.get("cv_space_id"), cv_labels)

        # 2. Resolve MAE and/or post-QBC sources (at least one MUST exist)
        raw_mae = blk_cfg.get("mae_errors_file")
        raw_qbc = blk_cfg.get("post_qbc_xyz")
        mae_errors: dict[str, np.ndarray] | None = None
        qbc_unc: dict[int, float] | None = None
        mae_path: Path | None = None
        qbc_path: Path | None = None
        warning_msg: str | None = None

        if raw_mae is not None and str(raw_mae).strip():
            mae_path = _resolve_existing_path(str(raw_mae), ctx.root_dir, ctx.src_dir)
            if mae_path.is_file():
                mae_errors = _parse_mae_errors_for_refine(mae_path)
            else:
                raise FileNotFoundError(f"colvar_refine.mae_errors_file not found: {mae_path}")

        if raw_qbc is not None and str(raw_qbc).strip():
            qbc_path = _resolve_existing_path(str(raw_qbc), ctx.root_dir, ctx.src_dir)
            if qbc_path.is_file():
                warning_msg = _check_post_qbc_warning(qbc_path, ctx.config, ctx.root_dir)
                qbc_unc = _load_post_qbc_uncertainties(qbc_path)
            else:
                raise FileNotFoundError(f"colvar_refine.post_qbc_xyz not found: {qbc_path}")

        if mae_errors is None and qbc_unc is None:
            raise ValueError(
                "colvar_refine requires at least one signal source: configure an existing "
                "'mae_errors_file' (per_frame_errors.dat) and/or 'post_qbc_xyz'."
            )

        # 3. Resolve source trajectory
        raw_source = blk_cfg.get("source_traj")
        if raw_source is not None and str(raw_source).strip():
            source_traj = _resolve_existing_path(str(raw_source), ctx.root_dir, ctx.src_dir)
        else:
            step1_cfg = ctx.config.get("blocks", {}).get("lammps_to_xyz", {})
            step1_dir = str(step1_cfg.get("dirname") or "01_LAMMPS_TO_XYZ")
            step1_out = str(step1_cfg.get("output_file") or "traj.xyz")
            source_traj = ctx.root_dir / step1_dir / step1_out

        if not source_traj.is_file():
            if ctx.dry_run:
                log(f"[DRY-RUN] [WARNING] Source trajectory not found: {source_traj}", "WARNING")
            else:
                raise FileNotFoundError(f"colvar_refine source trajectory not found: {source_traj}")

        # 4. Inherit QBC band from Step 2 when omitted
        step2_cfg = ctx.config.get("blocks", {}).get("mace_uncertainty", {})
        qbc_min = blk_cfg.get("qbc_min")
        if qbc_min is None:
            raw_min = step2_cfg.get("threshold_min")
            if raw_min is None:
                raw_min = step2_cfg.get("threshold")
            if raw_min is not None:
                qbc_min = float(raw_min)
        else:
            qbc_min = float(qbc_min)

        qbc_max = blk_cfg.get("qbc_max")
        if qbc_max is None:
            raw_max = step2_cfg.get("threshold_max")
            if raw_max is not None:
                qbc_max = float(raw_max)
        else:
            qbc_max = float(qbc_max)

        # 5. Collect cumulative exclusions across root and all prior rounds
        excluded_indices = collect_cumulative_excluded_indices(
            ctx.config, ctx.root_dir, refinements_dir
        )

        # 6. Run hotspot selection
        selection = select_colvar_refine_frames(
            colvar_data,
            cv_columns,
            mae_errors=mae_errors,
            qbc_uncertainties=qbc_unc,
            excluded_orig_indices=excluded_indices,
            combine_mode=str(blk_cfg.get("combine_mode", "or")),
            mae_threshold_mode=str(blk_cfg.get("mae_threshold_mode", "relative_mae")),
            mae_relative_factor=float(blk_cfg.get("mae_relative_factor", 2.0)),
            mae_mad_k=float(blk_cfg.get("mae_mad_k", 3.0)),
            min_mae_f=blk_cfg.get("min_mae_f"),
            min_mae_e=blk_cfg.get("min_mae_e"),
            mae_f_floor=blk_cfg.get("mae_f_floor", 0.05),
            mae_e_floor=blk_cfg.get("mae_e_floor"),
            qbc_min=qbc_min,
            qbc_max=qbc_max,
            neighbor_radius=int(blk_cfg.get("neighbor_radius", 0)),
            frames_per_hotspot_cell=int(blk_cfg.get("frames_per_hotspot_cell", 2)),
            max_added_frames=blk_cfg.get("max_added_frames"),
            strategy=str(blk_cfg.get("strategy", "highest_safe_uncertainty")),
            fallback_lowest_if_all_above_max=bool(
                blk_cfg.get("fallback_lowest_if_all_above_max", True)
            ),
            seed=int(blk_cfg.get("seed", 42)),
            grid_spacing=blk_cfg.get("grid_spacing"),
            n_bins=int(blk_cfg.get("n_bins", 40)),
            cv_bounds=blk_cfg.get("cv_bounds"),
        )

        # Zero-hotspot guard: DO NOT create REFINEMENTS/round_XX/
        if selection["n_selected"] == 0:
            log(
                "colvar_refine: 0 hotspot candidate frames selected "
                f"(mae_hot={selection['n_mae_hot_cells']}, qbc_hot={selection['n_qbc_hot_cells']}, "
                f"excluded_overlap={selection['n_excluded_overlap']}). "
                "No refinement round directory was created."
            )
            return BlockResult(
                block_name=self.name,
                work_dir=refinements_dir,
                artifacts={},
                submitted_jobs=[],
                dry_run=ctx.dry_run,
                metadata={
                    "round_created": False,
                    "n_selected": 0,
                    "warning": warning_msg,
                    "selection": {
                        k: v
                        for k, v in selection.items()
                        if k not in ("selected_cv_values", "selected_records")
                    },
                },
            )

        round_name = next_round_dirname(refinements_dir)
        round_dir = refinements_dir / round_name
        candidates_xyz = round_dir / "candidates_for_cp2k.xyz"
        mapping_path = round_dir / "colvar_refine.mapping.txt"
        summary_path = round_dir / "colvar_refine_summary.txt"
        results_json_path = round_dir / "colvar_refine_results.json"
        round_cfg_path = round_dir / "leyla_config.yaml"
        latest_base = find_latest_base_dataset(ctx.config, ctx.root_dir, refinements_dir)
        auto_submit = bool(blk_cfg.get("auto_submit", False))

        if ctx.dry_run:
            log(
                f"[DRY-RUN] colvar_refine would create '{to_posix_path(round_dir)}' with "
                f"{selection['n_selected']} candidate frame(s) across {selection['n_cells_selected']} "
                f"cell(s) (base='{to_posix_path(latest_base)}', auto_submit={auto_submit})."
            )
            return BlockResult(
                block_name=self.name,
                work_dir=round_dir,
                artifacts={"refinement_round": round_dir},
                submitted_jobs=[],
                dry_run=True,
                metadata={
                    "round_created": False,
                    "round_name": round_name,
                    "n_selected": selection["n_selected"],
                    "warning": warning_msg,
                },
            )

        # 7. Materialize isolated round workspace
        ensure_dir(round_dir)
        extracted_orig, pdb_path = _write_candidates_files(
            source_traj=source_traj,
            out_xyz=candidates_xyz,
            mapping_path=mapping_path,
            selection=selection,
            colvar_data=colvar_data,
            cv_columns=cv_columns,
            eff_space_id=eff_space_id,
            write_pdb=bool(blk_cfg.get("write_pdb", False)),
        )

        staged_cp2k_names = _stage_round_cp2k_assets(
            ctx.config,
            root_dir=ctx.root_dir,
            src_dir=ctx.src_dir,
            round_dir=round_dir,
            traj_basename=candidates_xyz.name,
        )
        round_cfg = _build_round_leyla_config(
            ctx.config,
            root_dir=ctx.root_dir,
            src_dir=ctx.src_dir,
            round_name=round_name,
            candidates_xyz=candidates_xyz,
            latest_base_dataset=latest_base,
            staged_cp2k_names=staged_cp2k_names,
        )
        cfg_yaml = yaml.safe_dump(round_cfg, sort_keys=False, allow_unicode=True)
        write_text_lf(round_cfg_path, cfg_yaml)

        summary_txt = _format_summary_text(
            round_name=round_name,
            round_dir=round_dir,
            latest_base_dataset=latest_base,
            selection=selection,
            eff_space_id=eff_space_id,
            warning_msg=warning_msg,
            round_cfg_path=round_cfg_path,
            auto_submit=auto_submit,
        )
        write_text_lf(summary_path, summary_txt)

        results_payload = {
            "round_name": round_name,
            "round_dir": to_posix_path(round_dir),
            "reference_base_dataset": to_posix_path(latest_base),
            "colvar_file": to_posix_path(colvar_path),
            "mae_errors_file": to_posix_path(mae_path) if mae_path is not None else None,
            "post_qbc_xyz": to_posix_path(qbc_path) if qbc_path is not None else None,
            "source_traj": to_posix_path(source_traj),
            "cv_space_id": eff_space_id,
            "cv_labels": selection["cv_labels"],
            "combine_mode": selection["combine_mode"],
            "neighbor_radius": selection["neighbor_radius"],
            "eff_mae_f_threshold": selection["eff_mae_f_threshold"],
            "eff_mae_e_threshold": selection["eff_mae_e_threshold"],
            "qbc_min": selection["qbc_min"],
            "qbc_max": selection["qbc_max"],
            "n_mae_hot_cells": selection["n_mae_hot_cells"],
            "n_qbc_hot_cells": selection["n_qbc_hot_cells"],
            "n_seed_hot_cells": selection["n_seed_hot_cells"],
            "n_target_cells": selection["n_target_cells"],
            "n_cells_selected": selection["n_cells_selected"],
            "n_excluded_overlap": selection["n_excluded_overlap"],
            "n_selected": len(extracted_orig),
            "selected_orig_indices": extracted_orig,
            "truncated_by_cap": selection["truncated_by_cap"],
            "fallback_cells_used": selection["fallback_cells_used"],
            "skipped_unsafe_cells": selection["skipped_unsafe_cells"],
            "warning": warning_msg,
            "candidates_xyz": to_posix_path(candidates_xyz),
            "pdb_file": to_posix_path(pdb_path) if pdb_path is not None else None,
            "round_config": to_posix_path(round_cfg_path),
            "auto_submit": auto_submit,
        }
        write_text_lf(results_json_path, json.dumps(results_payload, indent=2) + "\n")

        submitted_jobs: list[dict[str, Any]] = []
        if not auto_submit:
            log(
                f"Prepared isolated refinement round '{round_name}' with {len(extracted_orig)} frame(s). "
                "To launch Steps 4 -> 8:\n"
                f"  leyla run --root {to_posix_path(round_dir)} --config {to_posix_path(round_cfg_path)} "
                "--from cp2k_reftraj --to model_export"
            )
        else:
            from leyla.core.orchestrator import PipelineOrchestrator
            from leyla.core.registry import get_default_registry

            log(f"auto_submit=true: launching Steps 4 -> 8 inside '{to_posix_path(round_dir)}'...")
            sub_orch = PipelineOrchestrator(
                registry=get_default_registry(),
                config=round_cfg,
                root_dir=round_dir,
                config_path=round_cfg_path,
                src_dir=ctx.src_dir,
                dry_run=ctx.dry_run,
                slurm_runner=ctx.slurm_runner,
            )
            sub_results = sub_orch.run(
                list(_REFINEMENT_PIPELINE),
                initial_inputs={"traj_xyz": candidates_xyz},
            )
            for sres in sub_results:
                submitted_jobs.extend(sres.submitted_jobs)

        return BlockResult(
            block_name=self.name,
            work_dir=round_dir,
            artifacts={
                "refinement_round": round_dir,
                "candidates_xyz": candidates_xyz,
                "round_config": round_cfg_path,
                "colvar_refine_report": results_json_path,
            },
            submitted_jobs=submitted_jobs,
            dry_run=ctx.dry_run,
            metadata={
                "round_created": True,
                "round_name": round_name,
                "n_selected": len(extracted_orig),
                "warning": warning_msg,
                "auto_submit": auto_submit,
            },
        )
