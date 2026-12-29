"""Transversal block for COLVAR distribution plots and stratified CV test extraction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.colvar_viz.plotter import generate_colvar_outputs, resolve_plot_pairs
from leyla.core.colvar import (
    build_frame_to_row_lookup,
    build_nd_grid,
    check_header_cv_compatibility,
    compute_cv_space_id,
    extract_cv_matrix,
    map_frames_to_colvar,
    parse_colvar_file,
    parse_xyz_comment_kv,
    read_xyz_frame_headers,
    sample_stratified_frames,
    upsert_comment_kv,
)
from leyla.core.utils import ensure_dir, find_file, log, to_posix_path, write_text_lf


def _resolve_block_dir(cfg: dict[str, Any], root_dir: Path, block_name: str, default_dir: str) -> Path:
    blk = cfg.get("blocks", {}).get(block_name, {})
    return root_dir / str(blk.get("dirname") or default_dir)


def _extract_orig_indices_from_xyz(path: Path) -> set[int]:
    if not path.is_file():
        return set()
    indices: set[int] = set()
    for rec in read_xyz_frame_headers(path):
        if rec["orig_frame_index"] is not None:
            indices.add(int(rec["orig_frame_index"]))
    return indices


def _load_skipped_orig_indices(
    cfg: dict[str, Any],
    root_dir: Path,
    soap_xyz: Path | None,
) -> list[int]:
    """Collect skipped CP2K snapshots and rejected ASE outlier orig_frame_index entries."""
    collected: list[int] = []
    seen: set[int] = set()

    def _add(idx: int | None) -> None:
        if idx is not None and idx not in seen:
            seen.add(idx)
            collected.append(idx)

    ref_dir = _resolve_block_dir(cfg, root_dir, "cp2k_reftraj", "04_REFTRAJ")
    if ref_dir.is_dir():
        manifest_path = ref_dir / "chunks_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            for chunk in manifest.get("chunks", []):
                rel_dir = str(chunk.get("rel_dir", "."))
                chunk_dir = ref_dir if rel_dir in (".", "") else (ref_dir / rel_dir)
                snap_map = {
                    int(fr["local_snap"]): int(fr["orig_frame_index"])
                    for fr in chunk.get("frames", [])
                    if fr.get("local_snap") is not None and fr.get("orig_frame_index") is not None
                }
                skip_candidates = [chunk_dir / "skipped_frames.txt"]
                skip_candidates.extend(sorted(chunk_dir.glob("run_*/skipped_frames.txt")))
                for sp in skip_candidates:
                    if not sp.is_file():
                        continue
                    for line in sp.read_text(encoding="utf-8", errors="replace").splitlines():
                        st = line.strip()
                        if not st or st.startswith("#"):
                            continue
                        first_tok = st.split()[0]
                        if first_tok.lstrip("-+").isdigit():
                            _add(snap_map.get(int(first_tok)))
        else:
            # Single-run fallback without chunks_manifest.json: resolve 1-based snapshot via soap_xyz
            soap_map: dict[int, int] = {}
            if soap_xyz is not None and soap_xyz.is_file():
                for pos, rec in enumerate(read_xyz_frame_headers(soap_xyz), start=1):
                    if rec["orig_frame_index"] is not None:
                        soap_map[pos] = int(rec["orig_frame_index"])
            for sp in [ref_dir / "skipped_frames.txt", *sorted(ref_dir.glob("run_*/skipped_frames.txt"))]:
                if not sp.is_file():
                    continue
                for line in sp.read_text(encoding="utf-8", errors="replace").splitlines():
                    st = line.strip()
                    if not st or st.startswith("#"):
                        continue
                    first_tok = st.split()[0]
                    if first_tok.lstrip("-+").isdigit():
                        _add(soap_map.get(int(first_tok)))

    ase_dir = _resolve_block_dir(cfg, root_dir, "cp2k_to_ase", "05_XYZ_TO_ASE")
    rej_name = str(
        cfg.get("blocks", {})
        .get("cp2k_to_ase", {})
        .get("outlier_filter", {})
        .get("rejected_file", "rejected_outliers.extxyz")
    )
    rej_path = ase_dir / rej_name
    if rej_path.is_file():
        for rec in read_xyz_frame_headers(rej_path):
            _add(rec["orig_frame_index"])

    return collected


def _load_mae_errors_layer(
    mae_path: Path,
    cv_matrix: np.ndarray,
    row_lookup: dict[int, int],
) -> tuple[dict[str, Any] | None, int]:
    """Parse MAE_EVAL `per_frame_errors.dat` and align with COLVAR via `orig_frame_index`."""
    if not mae_path.is_file():
        return None, 0

    orig_list: list[int] = []
    cv_list: list[np.ndarray] = []
    fmae_list: list[float] = []
    eerr_list: list[float] = []
    unmapped = 0

    for line in mae_path.read_text(encoding="utf-8", errors="replace").splitlines():
        st = line.strip()
        if not st or st.startswith("#"):
            continue
        parts = st.split()
        if len(parts) < 6:
            continue
        try:
            orig_idx = int(parts[1])
            force_mae = float(parts[3])
            e_err = float(parts[6]) if len(parts) >= 7 and parts[6].upper() != "NA" else float("nan")
        except ValueError:
            unmapped += 1
            continue

        if orig_idx < 0 or orig_idx not in row_lookup:
            unmapped += 1
            continue

        orig_list.append(orig_idx)
        cv_list.append(cv_matrix[row_lookup[orig_idx]])
        fmae_list.append(force_mae)
        eerr_list.append(e_err)

    if not orig_list:
        return None, unmapped

    return (
        {
            "orig_indices": np.asarray(orig_list, dtype=np.int64),
            "cv_values": np.vstack(cv_list).astype(np.float64),
            "values": np.asarray(fmae_list, dtype=np.float64),
            "energy_errors": np.asarray(eerr_list, dtype=np.float64),
        },
        unmapped,
    )


def _write_stratified_test_files(
    traj_xyz: Path,
    out_xyz: Path,
    sampling_res: dict[str, Any],
    colvar_data: dict[str, Any],
    cv_columns: list[str | int],
    *,
    cv_space_id: str | None = None,
    write_pdb: bool = False,
) -> dict[str, Any]:
    """Stream `traj_xyz` and write stratified test XYZ, mapping table, and optional PDB."""
    target_indices = set(int(i) for i in sampling_res["selected_orig_indices"])
    cv_matrix, cv_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    eff_space_id = compute_cv_space_id(cv_space_id, cv_labels)
    row_lookup = build_frame_to_row_lookup(colvar_data)

    out_lines: list[str] = []
    mapping_lines = [
        "# Stratified CV test set mapping",
        "# test_frame_pos orig_frame_index " + " ".join(cv_labels),
    ]
    extracted_orig: list[int] = []
    written_pos = 0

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

            if eff_idx not in target_indices:
                continue

            updated_comment = upsert_comment_kv(comment, "orig_frame_index", str(eff_idx))
            updated_comment = upsert_comment_kv(updated_comment, "cv_space_id", eff_space_id)
            vals = cv_matrix[row_lookup[eff_idx]]
            for d_idx, val in enumerate(vals):
                updated_comment = upsert_comment_kv(
                    updated_comment, f"cv_{d_idx}", f"{float(val):.8f}"
                )

            out_lines.append(str(n_atoms))
            out_lines.append(updated_comment)
            out_lines.extend(atom_lines)

            vals_txt = " ".join(f"{float(v):.8f}" for v in vals)
            mapping_lines.append(f"{written_pos} {eff_idx} {vals_txt}")
            extracted_orig.append(eff_idx)
            written_pos += 1

    if written_pos == 0:
        raise ValueError(
            f"Could not extract any stratified test frames matching selected COLVAR indices from '{traj_xyz}'."
        )

    ensure_dir(out_xyz.parent)
    write_text_lf(out_xyz, "\n".join(out_lines) + "\n")
    mapping_path = out_xyz.with_suffix(".mapping.txt")
    write_text_lf(mapping_path, "\n".join(mapping_lines) + "\n")

    pdb_path: Path | None = None
    if write_pdb:
        try:
            from ase.io import read as ase_read, write as ase_write

            atoms_list = ase_read(str(out_xyz), index=":")
            pdb_candidate = out_xyz.with_suffix(".pdb")
            ase_write(str(pdb_candidate), atoms_list)
            pdb_path = pdb_candidate
        except Exception as exc:
            log(
                f"Skipping optional stratified PDB export ({out_xyz.with_suffix('.pdb').name}): {exc}",
                "WARNING",
            )

    return {
        "xyz_path": to_posix_path(out_xyz),
        "mapping_path": to_posix_path(mapping_path),
        "pdb_path": to_posix_path(pdb_path) if pdb_path is not None else None,
        "written_frames": written_pos,
        "extracted_orig_indices": extracted_orig,
    }


class ColvarVizBlock(BaseBlock):
    """Transversal synchronous block plotting CV distributions, AL overlays, and stratified tests."""

    name = "colvar_viz"
    category = "transversal"
    description = "Plot COLVAR distributions, active-learning overlays, replot script, and stratified CV test sets"
    requires = ()
    produces = ("colvar_report",)
    default_dirname = "COLVAR_VIZ"

    def _get_colvar_cfg(self, ctx: BlockContext) -> dict[str, Any]:
        trans = ctx.config.get("transversal", {})
        if isinstance(trans, dict) and isinstance(trans.get(self.name), dict):
            return dict(trans[self.name])
        return self.get_block_config(ctx)

    def _resolve_colvar_path(self, ctx: BlockContext, cv_cfg: dict[str, Any]) -> Path:
        if "colvar_file" in ctx.inputs:
            return Path(ctx.inputs["colvar_file"])
        raw_cf = cv_cfg.get("colvar_file", "COLVAR")
        return find_file(str(raw_cf), ctx.root_dir, ctx.src_dir)

    def _resolve_optional_path(
        self,
        ctx: BlockContext,
        cv_cfg: dict[str, Any],
        key: str,
        default_candidates: list[Path],
    ) -> Path | None:
        if key in ctx.inputs:
            p = Path(ctx.inputs[key])
            return p if p.is_file() else None
        explicit = cv_cfg.get(key)
        if explicit is not None:
            p = find_file(str(explicit), ctx.root_dir, ctx.src_dir)
            return p if p.is_file() else None
        for cand in default_candidates:
            if cand.is_file():
                return cand
        return None

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        cv_cfg = self._get_colvar_cfg(ctx)
        colvar_path = self._resolve_colvar_path(ctx, cv_cfg)
        return [] if colvar_path.is_file() else [colvar_path]

    def run(self, ctx: BlockContext) -> BlockResult:
        cv_cfg = self._get_colvar_cfg(ctx)
        work_dir = ensure_dir(ctx.work_dir)
        colvar_path = self._resolve_colvar_path(ctx, cv_cfg)
        cv_columns = list(cv_cfg.get("cv_columns", []))
        stride = int(cv_cfg.get("colvar_stride", 1))
        n_bins = int(cv_cfg.get("n_bins", 40))
        grid_spacing = cv_cfg.get("grid_spacing")
        cv_bounds = cv_cfg.get("cv_bounds")
        plot_pairs_cfg = cv_cfg.get("plot_pairs")

        results_json_path = work_dir / "colvar_viz_results.json"
        summary_path = work_dir / "colvar_viz_summary.txt"

        if ctx.dry_run:
            log(
                f"[DRY-RUN] {self.name} runs synchronously (no SLURM job): colvar='{to_posix_path(colvar_path)}', "
                f"cv_columns={cv_columns}, work_dir='{to_posix_path(work_dir)}'."
            )
            artifacts: dict[str, Path] = {
                "colvar_report": results_json_path,
                "colvar_summary": summary_path,
                "replot_script": work_dir / "replot_colvar.py",
            }
            return BlockResult(
                block_name=self.name,
                work_dir=work_dir,
                artifacts=artifacts,
                submitted_jobs=[],
                dry_run=True,
                metadata={"synchronous": True, "colvar_file": to_posix_path(colvar_path)},
            )

        colvar_data = parse_colvar_file(colvar_path, stride=stride)
        bg_cv, cv_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
        explicit_space_id = cv_cfg.get("cv_space_id")
        eff_space_id = compute_cv_space_id(explicit_space_id, cv_labels)
        use_prev_cv = bool(cv_cfg.get("use_previous_cv_headers", True))
        bg_indices = colvar_data["orig_row_indices"]
        row_lookup = build_frame_to_row_lookup(colvar_data)
        plot_pairs = resolve_plot_pairs(len(cv_labels), plot_pairs_cfg)
        grid_info = build_nd_grid(
            bg_cv,
            grid_spacing=grid_spacing,
            n_bins=n_bins,
            cv_bounds=cv_bounds,
        )

        # Auto-resolve optional overlay paths
        step1_dir = _resolve_block_dir(ctx.config, ctx.root_dir, "lammps_to_xyz", "01_LAMMPS_TO_XYZ")
        step1_out = str(ctx.config.get("blocks", {}).get("lammps_to_xyz", {}).get("output_file", "traj.xyz"))
        traj_xyz = self._resolve_optional_path(ctx, cv_cfg, "traj_xyz", [step1_dir / step1_out])

        step2_dir = _resolve_block_dir(ctx.config, ctx.root_dir, "mace_uncertainty", "02_MACE_CALCULATOR")
        step2_out = str(ctx.config.get("blocks", {}).get("mace_uncertainty", {}).get("output_file", "traj-std.xyz"))
        step2_thr = str(ctx.config.get("blocks", {}).get("mace_uncertainty", {}).get("out_thresh", "traj-above-thresh.xyz"))
        qbc_xyz = self._resolve_optional_path(
            ctx, cv_cfg, "qbc_xyz", [step2_dir / step2_out, step2_dir / step2_thr]
        )

        step3_dir = _resolve_block_dir(ctx.config, ctx.root_dir, "soap_filter", "03_SOAP")
        step3_out = str(ctx.config.get("blocks", {}).get("soap_filter", {}).get("output_file", "selected_with_soap_final.extxyz"))
        soap_xyz = self._resolve_optional_path(ctx, cv_cfg, "soap_xyz", [step3_dir / step3_out])

        step5_dir = _resolve_block_dir(ctx.config, ctx.root_dir, "cp2k_to_ase", "05_XYZ_TO_ASE")
        step5_out = str(ctx.config.get("blocks", {}).get("cp2k_to_ase", {}).get("final_output_name", "all_data_active_learning.extxyz"))
        cp2k_extxyz = self._resolve_optional_path(
            ctx, cv_cfg, "cp2k_extxyz", [step5_dir / step5_out, step5_dir / "all_data.extxyz"]
        )

        mae_dir = _resolve_block_dir(ctx.config, ctx.root_dir, "mae_eval", "MAE_EVAL")
        mae_pf_name = str(
            ctx.config.get("blocks", {})
            .get("mae_eval", {})
            .get("analysis", {})
            .get("per_frame_file", "per_frame_errors.dat")
        )
        mae_candidates = [mae_dir / mae_pf_name]
        if mae_dir.is_dir():
            mae_candidates.extend(sorted(mae_dir.glob(f"*/{mae_pf_name}")))
        mae_errors_file = self._resolve_optional_path(ctx, cv_cfg, "mae_errors_file", mae_candidates)

        unmapped_counts: dict[str, int] = {}

        # QBC layer
        qbc_layer: dict[str, Any] | None = None
        if qbc_xyz is not None:
            q_map = map_frames_to_colvar(qbc_xyz, colvar_data, cv_columns)
            unmapped_counts["qbc"] = int(q_map["unmapped_count"])
            if q_map["mapped_count"] > 0:
                unc_vals = q_map["uncertainties"]
                if not np.all(np.isfinite(unc_vals)):
                    unc_vals = np.where(np.isfinite(unc_vals), unc_vals, 0.0)
                qbc_layer = {
                    "orig_indices": q_map["orig_frame_indices"],
                    "cv_values": q_map["cv_values"],
                    "values": unc_vals,
                }

        # SOAP layer
        soap_layer: dict[str, Any] | None = None
        soap_indices: set[int] = set()
        if soap_xyz is not None:
            s_map = map_frames_to_colvar(soap_xyz, colvar_data, cv_columns)
            unmapped_counts["soap"] = int(s_map["unmapped_count"])
            soap_indices = {int(i) for i in s_map["orig_frame_indices"]}
            if s_map["mapped_count"] > 0:
                soap_layer = {
                    "orig_indices": s_map["orig_frame_indices"],
                    "cv_values": s_map["cv_values"],
                }

        # CP2K converged (new) + Old dataset layer
        cp2k_layer: dict[str, Any] | None = None
        new_layer: dict[str, Any] | None = None
        old_orig: list[int] = []
        old_cv: list[list[float]] = []
        new_orig: list[int] = []
        new_cv: list[np.ndarray] = []
        cp2k_all_orig: set[int] = set()

        ignored_prev_cv_headers = 0
        warned_cv_space = False

        if cp2k_extxyz is not None:
            cp_unmapped = 0
            for rec in read_xyz_frame_headers(cp2k_extxyz):
                o_idx = rec["orig_frame_index"]
                if o_idx is not None:
                    cp2k_all_orig.add(int(o_idx))
                header_cv, reject_reason = check_header_cv_compatibility(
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
                            f"Ignoring legacy header cv_* coordinates in '{cp2k_extxyz.name}': {reject_reason}.",
                            "WARNING",
                        )
                        warned_cv_space = True

                if o_idx is not None and o_idx in row_lookup and header_cv is None:
                    new_orig.append(int(o_idx))
                    new_cv.append(bg_cv[row_lookup[o_idx]])
                elif header_cv is not None and (o_idx is None or o_idx not in row_lookup):
                    old_orig.append(int(o_idx) if o_idx is not None else -1)
                    old_cv.append(header_cv)
                elif o_idx is not None and o_idx in row_lookup:
                    new_orig.append(int(o_idx))
                    new_cv.append(bg_cv[row_lookup[o_idx]])
                else:
                    cp_unmapped += 1
            unmapped_counts["cp2k_extxyz"] = cp_unmapped

            if new_orig:
                new_arr = np.vstack(new_cv).astype(np.float64)
                new_idx_arr = np.asarray(new_orig, dtype=np.int64)
                cp2k_layer = {"orig_indices": new_idx_arr, "cv_values": new_arr}
                new_layer = {"orig_indices": new_idx_arr, "cv_values": new_arr}

        # Optional prev_colvar_file for old dataset points without cv_* headers
        prev_colvar_cfg = cv_cfg.get("prev_colvar_file")
        if prev_colvar_cfg is not None:
            prev_path = find_file(str(prev_colvar_cfg), ctx.root_dir, ctx.src_dir)
            if prev_path.is_file():
                prev_data = parse_colvar_file(prev_path, stride=1)
                prev_mat, _, _ = extract_cv_matrix(prev_data, cv_columns)
                for p_idx, p_row in zip(prev_data["orig_row_indices"].tolist(), prev_mat.tolist()):
                    old_orig.append(int(p_idx))
                    old_cv.append([float(x) for x in p_row])
        elif not old_cv:
            # Check soap_filter.training_data_file for legacy cv_* headers if present and distinct
            soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
            tr_name = soap_cfg.get("training_data_file")
            new_name = soap_cfg.get("new_data_file")
            if tr_name and tr_name != new_name:
                tr_path = find_file(str(tr_name), step3_dir, ctx.root_dir)
                if tr_path.is_file() and (cp2k_extxyz is None or tr_path.resolve() != cp2k_extxyz.resolve()):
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
                            old_orig.append(int(rec["orig_frame_index"]) if rec["orig_frame_index"] is not None else -1)
                            old_cv.append(hcv)

        old_layer: dict[str, Any] | None = None
        if old_cv:
            old_layer = {
                "orig_indices": np.asarray(old_orig, dtype=np.int64),
                "cv_values": np.asarray(old_cv, dtype=np.float64),
            }

        # Skipped CP2K / outlier layer
        skipped_layer: dict[str, Any] | None = None
        skipped_raw_indices = _load_skipped_orig_indices(ctx.config, ctx.root_dir, soap_xyz)
        if skipped_raw_indices:
            sk_orig: list[int] = []
            sk_cv: list[np.ndarray] = []
            sk_unmapped = 0
            for idx in skipped_raw_indices:
                if idx in row_lookup:
                    sk_orig.append(idx)
                    sk_cv.append(bg_cv[row_lookup[idx]])
                else:
                    sk_unmapped += 1
            unmapped_counts["skipped_outliers"] = sk_unmapped
            if sk_orig:
                skipped_layer = {
                    "orig_indices": np.asarray(sk_orig, dtype=np.int64),
                    "cv_values": np.vstack(sk_cv).astype(np.float64),
                }

        # MAE error layer
        mae_layer: dict[str, Any] | None = None
        if mae_errors_file is not None:
            mae_layer, mae_unmapped = _load_mae_errors_layer(mae_errors_file, bg_cv, row_lookup)
            unmapped_counts["mae_eval"] = mae_unmapped

        # Generate PNGs, .dat files, and replot_colvar.py
        viz_out = generate_colvar_outputs(
            work_dir,
            cv_labels=cv_labels,
            bg_indices=bg_indices,
            bg_cv=bg_cv,
            grid_info=grid_info,
            plot_pairs=plot_pairs,
            n_bins=n_bins,
            viz_bins=cv_cfg.get("viz_bins"),
            explicit_cv_bounds=cv_bounds,
            grid_spacing=grid_spacing,
            qbc_layer=qbc_layer,
            soap_layer=soap_layer,
            cp2k_layer=cp2k_layer,
            skipped_layer=skipped_layer,
            mae_layer=mae_layer,
            old_layer=old_layer,
            new_layer=new_layer,
        )

        # Optional disjoint stratified test extraction
        strat_cfg = cv_cfg.get("stratified_test", {})
        strat_info: dict[str, Any] = {"enabled": bool(strat_cfg.get("enabled", False))}
        artifacts: dict[str, Path] = {
            "colvar_report": results_json_path,
            "colvar_summary": summary_path,
            "replot_script": Path(viz_out["replot_script"]),
        }

        if strat_info["enabled"]:
            if traj_xyz is None or not traj_xyz.is_file():
                raise FileNotFoundError(
                    "stratified_test.enabled=true requires an existing `traj_xyz` file "
                    f"(checked step 1 output under '{to_posix_path(step1_dir)}')."
                )
            excluded: set[int] = set(soap_indices) | set(cp2k_all_orig)
            soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
            tr_name = soap_cfg.get("training_data_file")
            if tr_name and tr_name != soap_cfg.get("new_data_file"):
                tr_path = find_file(str(tr_name), step3_dir, ctx.root_dir)
                excluded |= _extract_orig_indices_from_xyz(tr_path)

            sampling_res = sample_stratified_frames(
                colvar_data,
                cv_columns,
                n_frames=int(strat_cfg.get("n_frames", 50)),
                excluded_indices=excluded,
                seed=int(strat_cfg.get("seed", 42)),
                grid_spacing=grid_spacing,
                n_bins=n_bins,
                cv_bounds=cv_bounds,
            )
            out_test_xyz = work_dir / str(strat_cfg.get("out_filename", "cv_stratified_test.xyz"))
            written_test = _write_stratified_test_files(
                traj_xyz,
                out_test_xyz,
                sampling_res,
                colvar_data,
                cv_columns,
                cv_space_id=explicit_space_id,
                write_pdb=bool(strat_cfg.get("write_pdb", False)),
            )
            strat_info.update(
                {
                    "n_requested": int(sampling_res["n_requested"]),
                    "n_selected": int(written_test["written_frames"]),
                    "n_excluded": len(excluded),
                    "n_cells_covered": int(sampling_res["n_cells_covered"]),
                    "n_eligible_cells": int(sampling_res["n_eligible_cells"]),
                    "xyz_path": written_test["xyz_path"],
                    "mapping_path": written_test["mapping_path"],
                    "pdb_path": written_test["pdb_path"],
                }
            )
            artifacts["stratified_test_xyz"] = out_test_xyz

        counts = {
            "colvar_total_rows": int(colvar_data["n_total_rows"]),
            "colvar_sampled_rows": int(len(bg_indices)),
            "in_bounds_rows": int(grid_info["n_in_bounds"]),
            "qbc": int(len(qbc_layer["cv_values"])) if qbc_layer else 0,
            "soap": int(len(soap_layer["cv_values"])) if soap_layer else 0,
            "cp2k_converged": int(len(cp2k_layer["cv_values"])) if cp2k_layer else 0,
            "skipped_outliers": int(len(skipped_layer["cv_values"])) if skipped_layer else 0,
            "mae_errors": int(len(mae_layer["cv_values"])) if mae_layer else 0,
            "dataset_old": int(len(old_layer["cv_values"])) if old_layer else 0,
            "dataset_new": int(len(new_layer["cv_values"])) if new_layer else 0,
        }

        results_payload = {
            "block": self.name,
            "colvar_file": to_posix_path(colvar_path),
            "colvar_stride": stride,
            "cv_labels": cv_labels,
            "cv_space_id": eff_space_id,
            "use_previous_cv_headers": use_prev_cv,
            "ignored_prev_cv_headers": ignored_prev_cv_headers,
            "plot_pairs": [list(p) for p in plot_pairs],
            "grid": {
                "n_cells_occupied": int(grid_info["n_cells_occupied"]),
                "n_total_cells": int(grid_info["n_total_cells"]),
                "bounds": [[float(lo), float(hi)] for lo, hi in grid_info["bounds"]],
            },
            "counts": counts,
            "unmapped_counts": unmapped_counts,
            "n_plots": len(viz_out["plot_files"]),
            "plot_files": viz_out["plot_files"],
            "dat_files": viz_out["dat_files"],
            "replot_script": viz_out["replot_script"],
            "stratified_test": strat_info,
        }
        write_text_lf(results_json_path, json.dumps(results_payload, indent=2) + "\n")

        summary_lines = [
            "==========================================================================",
            "LEYLA V2 - COLVAR_VIZ SUMMARY",
            "==========================================================================",
            f"COLVAR file          : {to_posix_path(colvar_path)} (stride={stride})",
            f"CV columns ({len(cv_labels)}D)     : {', '.join(cv_labels)}",
            f"COLVAR rows          : {counts['colvar_sampled_rows']} / {counts['colvar_total_rows']} "
            f"(in_bounds={counts['in_bounds_rows']})",
            f"Grid cell coverage   : {grid_info['n_cells_occupied']} / {grid_info['n_total_cells']} occupied cells",
            f"Plots generated      : {len(viz_out['plot_files'])}",
            f"Standalone replot    : {viz_out['replot_script']}",
            "--------------------------------------------------------------------------",
            f"QBC mapped           : {counts['qbc']}",
            f"SOAP mapped          : {counts['soap']}",
            f"CP2K converged       : {counts['cp2k_converged']}",
            f"Skipped / outliers   : {counts['skipped_outliers']}",
            f"MAE frames mapped    : {counts['mae_errors']}",
            f"Dataset old / new    : {counts['dataset_old']} / {counts['dataset_new']}",
        ]
        if unmapped_counts:
            summary_lines.append(
                "Unmapped counts      : "
                + ", ".join(f"{k}={v}" for k, v in sorted(unmapped_counts.items()))
            )
        if strat_info.get("enabled"):
            summary_lines.append(
                f"Stratified test set  : {strat_info.get('n_selected', 0)} frames "
                f"(excluded={strat_info.get('n_excluded', 0)}, "
                f"cells_covered={strat_info.get('n_cells_covered', 0)}) -> {strat_info.get('xyz_path')}"
            )
        summary_lines.append("==========================================================================")
        write_text_lf(summary_path, "\n".join(summary_lines) + "\n")

        log(
            f"colvar_viz completed: {len(viz_out['plot_files'])} plot(s), "
            f"{len(viz_out['dat_files'])} .dat table(s) saved in '{to_posix_path(work_dir)}'."
        )

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts=artifacts,
            submitted_jobs=[],
            dry_run=False,
            metadata=results_payload,
        )
