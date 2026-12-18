"""Shared pure-NumPy COLVAR parser, XYZ frame aligner, N-D binning, and stratified sampler."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np

from leyla.core.utils import ensure_dir, log, to_posix_path

_COMMENT_KV_RE = re.compile(r'([A-Za-z0-9_.-]+)=("([^"]*)"|\'([^\']*)\'|(\S+))')
_INT_RE = re.compile(r"^[-+]?\d+$")
_FLOAT_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?$")


def parse_xyz_comment_kv(comment: str) -> dict[str, Any]:
    """Parse key=value pairs from an XYZ/extxyz comment line into typed scalars."""
    kv: dict[str, Any] = {}
    for match in _COMMENT_KV_RE.finditer(comment):
        key = match.group(1)
        if match.group(3) is not None:
            kv[key] = match.group(3)
        elif match.group(4) is not None:
            kv[key] = match.group(4)
        else:
            raw = match.group(5)
            if _INT_RE.match(raw):
                kv[key] = int(raw)
            elif _FLOAT_RE.match(raw):
                kv[key] = float(raw.replace("D", "E").replace("d", "e"))
            else:
                kv[key] = raw
    return kv


def upsert_comment_kv(comment: str, key: str, value: str) -> str:
    """Insert or update a single key=value token in an XYZ/extxyz comment line."""
    pattern = re.compile(rf'(?<!\S){re.escape(key)}=(?:"[^"]*"|\'[^\']*\'|\S+)')
    replacement = f"{key}={value}"
    if pattern.search(comment):
        return pattern.sub(lambda _m: replacement, comment, count=1)
    stripped = comment.strip()
    return f"{stripped} {replacement}".strip() if stripped else replacement


def sanitize_cv_key(label: str) -> str:
    """Convert a PLUMED field name into a safe extxyz metadata key suffix."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label).strip())
    return cleaned or "cv"


def parse_colvar_file(path: str | Path, stride: int = 1) -> dict[str, Any]:
    """Parse a PLUMED COLVAR file (single or concatenated multi-walker) with 0-based row indexing.

    - Extracts column names from the first `#! FIELDS ...` header encountered.
    - Ignores ALL blank lines and ALL lines beginning with `#` anywhere in the file.
    - Never deduplicates by `time` (multi-walker files reset `time` per walker).
    - Indexes non-comment data rows sequentially from `0` before applying `stride`.
    """
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"colvar_stride must be an integer >= 1, got {stride!r}.")

    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"COLVAR file not found: {fpath}")

    fields: list[str] = []
    n_cols: int | None = None
    orig_row_idx = 0
    kept_indices: list[int] = []
    kept_rows: list[list[float]] = []

    with open(fpath, "r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if not fields and stripped.startswith("#!"):
                    after_bang = stripped[2:].strip()
                    parts = after_bang.split()
                    if parts and parts[0].upper() == "FIELDS":
                        fields = parts[1:]
                continue

            tokens = stripped.split()
            if n_cols is None:
                n_cols = len(tokens)
            elif len(tokens) != n_cols:
                raise ValueError(
                    f"Inconsistent column count at {fpath}:{line_no} "
                    f"(expected {n_cols}, got {len(tokens)})."
                )

            if orig_row_idx % stride == 0:
                try:
                    row_vals = [float(tok) for tok in tokens]
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric COLVAR value at {fpath}:{line_no}: {stripped!r}"
                    ) from exc
                kept_indices.append(orig_row_idx)
                kept_rows.append(row_vals)

            orig_row_idx += 1

    if orig_row_idx == 0 or not kept_rows or n_cols is None:
        raise ValueError(f"COLVAR file '{fpath}' contains no numeric data rows.")

    if fields and len(fields) != n_cols:
        # Preserve available fields trimmed/padded safely only if malformed; raise clear error if mismatched
        raise ValueError(
            f"COLVAR '#! FIELDS' header in '{fpath}' lists {len(fields)} column(s), "
            f"but data rows have {n_cols} column(s)."
        )

    return {
        "path": to_posix_path(fpath),
        "fields": fields,
        "n_cols": n_cols,
        "n_total_rows": orig_row_idx,
        "stride": int(stride),
        "orig_row_indices": np.asarray(kept_indices, dtype=np.int64),
        "frame_indices": np.arange(len(kept_indices), dtype=np.int64),
        "data": np.asarray(kept_rows, dtype=np.float64),
    }


def build_frame_to_row_lookup(colvar_data: dict[str, Any]) -> dict[int, int]:
    """Map trajectory frame index `k` (0..N_sampled-1) -> sampled row position `k` (raw row `k * stride`)."""
    frame_indices = colvar_data.get("frame_indices")
    if frame_indices is not None:
        return {int(fidx): pos for pos, fidx in enumerate(frame_indices)}
    n_rows = int(len(colvar_data["data"]))
    return {pos: pos for pos in range(n_rows)}


def resolve_cv_columns(
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
) -> tuple[list[int], list[str]]:
    """Resolve CV column selectors (field names or 1-based integers) to 0-based indices and labels."""
    if not isinstance(cv_columns, (list, tuple)) or not cv_columns:
        raise ValueError("cv_columns must be a non-empty list of column names or 1-based indices.")

    fields: list[str] = list(colvar_data.get("fields", []))
    n_cols = int(colvar_data["n_cols"])
    field_to_idx = {name: i for i, name in enumerate(fields)}

    col_indices: list[int] = []
    col_labels: list[str] = []

    for sel in cv_columns:
        if isinstance(sel, int) and not isinstance(sel, bool):
            if sel < 1 or sel > n_cols:
                raise ValueError(
                    f"1-based CV column index {sel} is out of range [1, {n_cols}]."
                )
            idx0 = sel - 1
            label = fields[idx0] if idx0 < len(fields) else f"col_{sel}"
        elif isinstance(sel, str):
            name = sel.strip()
            if not name:
                raise ValueError("CV column name cannot be empty.")
            if not fields:
                raise ValueError(
                    f"Cannot resolve CV column name '{name}' because COLVAR has no '#! FIELDS' header; "
                    f"specify 1-based column indices in [1, {n_cols}] instead."
                )
            if name not in field_to_idx:
                raise ValueError(
                    f"CV column '{name}' not found in '#! FIELDS' ({', '.join(fields)})."
                )
            idx0 = field_to_idx[name]
            label = name
        else:
            raise ValueError(
                f"Invalid CV column selector {sel!r} (expected '#! FIELDS' name string or 1-based int)."
            )

        col_indices.append(idx0)
        col_labels.append(label)

    return col_indices, col_labels


def extract_cv_matrix(
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
) -> tuple[np.ndarray, list[str], list[int]]:
    """Extract the (N, D) float64 CV matrix along with resolved column labels and 0-based indices."""
    col_indices, col_labels = resolve_cv_columns(colvar_data, cv_columns)
    matrix = np.asarray(colvar_data["data"][:, col_indices], dtype=np.float64)
    return matrix, col_labels, col_indices


def compute_cv_space_id(
    cv_space_id: str | None,
    col_labels: Sequence[str],
) -> str:
    """Return explicit CV space signature or deterministic fallback from resolved column labels."""
    if cv_space_id is not None and str(cv_space_id).strip():
        return str(cv_space_id).strip()
    return "|".join(str(lbl) for lbl in col_labels)


def extract_header_cv_vector(kv: dict[str, Any], cv_labels: Sequence[str]) -> list[float] | None:
    """Extract embedded CV values (cv_0, cv_1, ... or cv_<label>) from an extxyz comment dict."""
    vec: list[float] = []
    for dim_idx, label in enumerate(cv_labels):
        candidates = (
            f"cv_{dim_idx}",
            f"cv_{sanitize_cv_key(label)}",
        )
        found_val: float | None = None
        for key in candidates:
            raw = kv.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                fval = float(raw)
                if math.isfinite(fval):
                    found_val = fval
                    break
        if found_val is None:
            return None
        vec.append(found_val)
    return vec


def check_header_cv_compatibility(
    kv: dict[str, Any],
    cv_labels: Sequence[str],
    *,
    current_cv_space_id: str,
    explicit_cv_space_id: str | None = None,
    use_previous_cv_headers: bool = True,
) -> tuple[list[float] | None, str | None]:
    """Validate and extract header `cv_*` vector respecting `cv_space_id` and `use_previous_cv_headers`."""
    vec = extract_header_cv_vector(kv, cv_labels)
    if vec is None:
        return None, None
    if not use_previous_cv_headers:
        return None, "use_previous_cv_headers=false"
    hdr_sid = kv.get("cv_space_id")
    if hdr_sid is not None and str(hdr_sid) != str(current_cv_space_id):
        return None, f"cv_space_id mismatch (header='{hdr_sid}', expected='{current_cv_space_id}')"
    if explicit_cv_space_id is not None and hdr_sid is None:
        return None, f"missing cv_space_id in header (expected '{current_cv_space_id}')"
    return vec, None


def read_xyz_frame_headers(path: str | Path) -> list[dict[str, Any]]:
    """Stream an XYZ/extxyz file and extract per-frame header metadata without parsing coordinates."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"XYZ file not found: {fpath}")

    records: list[dict[str, Any]] = []
    frame_pos = 0
    with open(fpath, "r", encoding="utf-8", errors="replace") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            stripped = header.strip()
            if not stripped:
                continue
            try:
                n_atoms = int(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Expected integer atom count in '{fpath}', got {stripped!r}"
                ) from exc

            comment_raw = handle.readline()
            if not comment_raw:
                raise ValueError(f"Truncated XYZ comment line in '{fpath}' at frame {frame_pos}")
            comment_clean = comment_raw.rstrip("\r\n")

            for _ in range(n_atoms):
                atom_line = handle.readline()
                if not atom_line:
                    raise ValueError(
                        f"Truncated atom block in '{fpath}' at frame {frame_pos}"
                    )

            kv = parse_xyz_comment_kv(comment_clean)
            orig_raw = kv.get("orig_frame_index")
            orig_idx = (
                int(orig_raw)
                if isinstance(orig_raw, int) and not isinstance(orig_raw, bool)
                else None
            )

            uncertainty: float | None = None
            for ukey in ("uncertainty", "max_std", "std", "mace_std", "sigma"):
                uval = kv.get(ukey)
                if isinstance(uval, (int, float)) and not isinstance(uval, bool):
                    uncertainty = float(uval)
                    break

            records.append(
                {
                    "frame_pos": frame_pos,
                    "n_atoms": n_atoms,
                    "comment": comment_clean,
                    "kv": kv,
                    "orig_frame_index": orig_idx,
                    "uncertainty": uncertainty,
                }
            )
            frame_pos += 1
    return records


def map_frames_to_colvar(
    xyz_path: str | Path,
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
    *,
    fallback_positional: bool = False,
) -> dict[str, Any]:
    """Align XYZ/extxyz frames 1-to-1 against COLVAR rows via `orig_frame_index` (`k` -> raw row `k * stride`)."""
    cv_matrix, col_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    row_lookup = build_frame_to_row_lookup(colvar_data)

    headers = read_xyz_frame_headers(xyz_path)
    mapped_orig: list[int] = []
    mapped_pos: list[int] = []
    mapped_cv: list[np.ndarray] = []
    mapped_unc: list[float] = []
    unmapped_count = 0

    for rec in headers:
        target_idx = rec["orig_frame_index"]
        if target_idx is None and fallback_positional:
            target_idx = int(rec["frame_pos"])

        if target_idx is None or target_idx not in row_lookup:
            unmapped_count += 1
            continue

        row_pos = row_lookup[target_idx]
        mapped_orig.append(int(target_idx))
        mapped_pos.append(int(rec["frame_pos"]))
        mapped_cv.append(cv_matrix[row_pos])
        mapped_unc.append(
            float(rec["uncertainty"]) if rec["uncertainty"] is not None else float("nan")
        )

    n_dims = len(col_labels)
    cv_arr = (
        np.vstack(mapped_cv).astype(np.float64)
        if mapped_cv
        else np.empty((0, n_dims), dtype=np.float64)
    )
    unc_arr = np.asarray(mapped_unc, dtype=np.float64)
    has_unc = bool(unc_arr.size > 0 and np.all(np.isfinite(unc_arr)))

    return {
        "path": to_posix_path(xyz_path),
        "total_frames": len(headers),
        "mapped_count": len(mapped_orig),
        "unmapped_count": unmapped_count,
        "orig_frame_indices": np.asarray(mapped_orig, dtype=np.int64),
        "frame_positions": np.asarray(mapped_pos, dtype=np.int64),
        "cv_values": cv_arr,
        "uncertainties": unc_arr,
        "has_uncertainty": has_unc,
        "cv_labels": col_labels,
    }


def annotate_cv_headers(
    in_xyz: str | Path,
    out_xyz: str | Path,
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
    *,
    fallback_positional: bool = False,
    cv_space_id: str | None = None,
    selection_source: str | None = None,
) -> dict[str, Any]:
    """Stream an XYZ/extxyz file and annotate mapped frames with `cv_0=... cv_space_id=...` in headers."""
    in_path = Path(in_xyz)
    out_path = Path(out_xyz)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input XYZ file not found: {in_path}")

    cv_matrix, col_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    eff_space_id = compute_cv_space_id(cv_space_id, col_labels)
    row_lookup = build_frame_to_row_lookup(colvar_data)

    ensure_dir(out_path.parent)
    total_frames = 0
    annotated_count = 0
    unmapped_count = 0

    with open(in_path, "r", encoding="utf-8", errors="replace") as infile, open(
        out_path, "w", encoding="utf-8", newline="\n"
    ) as outfile:
        frame_pos = 0
        while True:
            header = infile.readline()
            if not header:
                break
            stripped = header.strip()
            if not stripped:
                continue
            n_atoms = int(stripped)
            comment = infile.readline().rstrip("\r\n")
            atom_lines = [infile.readline().rstrip("\r\n") for _ in range(n_atoms)]

            kv = parse_xyz_comment_kv(comment)
            orig_raw = kv.get("orig_frame_index")
            target_idx = (
                int(orig_raw)
                if isinstance(orig_raw, int) and not isinstance(orig_raw, bool)
                else (frame_pos if fallback_positional else None)
            )

            if selection_source is not None:
                comment = upsert_comment_kv(comment, "selection_source", str(selection_source))

            if target_idx is not None and target_idx in row_lookup:
                vals = cv_matrix[row_lookup[target_idx]]
                comment = upsert_comment_kv(comment, "cv_space_id", eff_space_id)
                for d_idx, val in enumerate(vals):
                    comment = upsert_comment_kv(comment, f"cv_{d_idx}", f"{float(val):.8f}")
                annotated_count += 1
            else:
                unmapped_count += 1

            outfile.write(f"{n_atoms}\n")
            outfile.write(f"{comment}\n")
            for aline in atom_lines:
                outfile.write(f"{aline}\n")

            total_frames += 1
            frame_pos += 1

    return {
        "total_frames": total_frames,
        "annotated_count": annotated_count,
        "unmapped_count": unmapped_count,
        "cv_labels": col_labels,
        "cv_space_id": eff_space_id,
        "output_xyz": to_posix_path(out_path),
    }


def _compute_bounds_mask(
    cv_arr: np.ndarray,
    cv_bounds: Sequence[Sequence[float]] | None,
) -> tuple[np.ndarray, list[tuple[float, float]] | None]:
    n_pts, n_dims = cv_arr.shape
    if cv_bounds is None:
        return np.ones(n_pts, dtype=bool), None

    if len(cv_bounds) != n_dims:
        raise ValueError(
            f"cv_bounds must have {n_dims} pair(s) (got {len(cv_bounds)})."
        )

    mask = np.ones(n_pts, dtype=bool)
    parsed_bounds: list[tuple[float, float]] = []
    for dim_idx, pair in enumerate(cv_bounds):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"cv_bounds[{dim_idx}] must be [min, max], got {pair!r}.")
        lo, hi = float(pair[0]), float(pair[1])
        if lo >= hi:
            raise ValueError(
                f"cv_bounds[{dim_idx}] requires min < max, got [{lo}, {hi}]."
            )
        parsed_bounds.append((lo, hi))
        mask &= (cv_arr[:, dim_idx] >= lo) & (cv_arr[:, dim_idx] <= hi)

    return mask, parsed_bounds


def build_nd_grid(
    cv_values: np.ndarray,
    *,
    grid_spacing: Sequence[float] | None = None,
    n_bins: int = 40,
    cv_bounds: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Bin N-D CV points into grid cells, supporting `grid_spacing` or `n_bins` and `cv_bounds`."""
    arr = np.asarray(cv_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"cv_values must be 1D or 2D, got shape {arr.shape}.")

    n_pts, n_dims = arr.shape
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}.")

    if grid_spacing is not None:
        if not isinstance(grid_spacing, (list, tuple)) or len(grid_spacing) != n_dims:
            raise ValueError(
                f"grid_spacing must have {n_dims} positive value(s), got {grid_spacing!r}."
            )
        spacings = [float(dx) for dx in grid_spacing]
        if any(dx <= 0.0 or not math.isfinite(dx) for dx in spacings):
            raise ValueError(f"All grid_spacing entries must be > 0, got {spacings!r}.")
    else:
        spacings = None

    in_bounds_mask, explicit_bounds = _compute_bounds_mask(arr, cv_bounds)
    in_indices = np.flatnonzero(in_bounds_mask)

    edges: list[np.ndarray] = []
    bounds_used: list[tuple[float, float]] = []
    for d in range(n_dims):
        if explicit_bounds is not None:
            lo, hi = explicit_bounds[d]
        elif in_indices.size > 0:
            lo = float(np.min(arr[in_indices, d]))
            hi = float(np.max(arr[in_indices, d]))
        else:
            lo, hi = 0.0, 1.0

        if lo == hi:
            pad = 0.5 * spacings[d] if spacings is not None else 0.5
            lo -= pad
            hi += pad

        bounds_used.append((lo, hi))
        if spacings is not None:
            dx = spacings[d]
            n_steps = max(1, int(math.ceil((hi - lo) / dx)))
            dim_edges = lo + np.arange(n_steps + 1, dtype=np.float64) * dx
            if dim_edges[-1] < hi:
                dim_edges = np.append(dim_edges, dim_edges[-1] + dx)
        else:
            dim_edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
        edges.append(dim_edges)

    cell_to_positions: dict[tuple[int, ...], list[int]] = {}
    if in_indices.size > 0:
        bin_coords = []
        for d in range(n_dims):
            dim_edges = edges[d]
            n_dim_bins = len(dim_edges) - 1
            coords = np.searchsorted(dim_edges[1:-1], arr[in_indices, d], side="right")
            coords = np.clip(coords, 0, max(0, n_dim_bins - 1))
            bin_coords.append(coords)

        for local_i, orig_pos in enumerate(in_indices):
            cell_key = tuple(int(bin_coords[d][local_i]) for d in range(n_dims))
            cell_to_positions.setdefault(cell_key, []).append(int(orig_pos))

    total_cells = 1
    for dim_edges in edges:
        total_cells *= max(1, len(dim_edges) - 1)

    return {
        "edges": edges,
        "bounds": bounds_used,
        "in_bounds_mask": in_bounds_mask,
        "n_in_bounds": int(in_indices.size),
        "n_cells_occupied": len(cell_to_positions),
        "n_total_cells": total_cells,
        "cell_to_positions": cell_to_positions,
    }


def sample_stratified_frames(
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
    *,
    n_frames: int,
    excluded_indices: Iterable[int] = (),
    seed: int = 42,
    grid_spacing: Sequence[float] | None = None,
    n_bins: int = 40,
    cv_bounds: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Deterministically sample up to `n_frames` stratified across occupied CV grid cells,
    strictly excluding all `excluded_indices` (`orig_frame_index` already in SOAP/training).
    """
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) or n_frames < 1:
        raise ValueError(f"n_frames must be an integer >= 1, got {n_frames!r}.")

    cv_matrix, col_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    orig_row_indices = np.asarray(colvar_data["orig_row_indices"], dtype=np.int64)
    frame_indices = np.asarray(
        colvar_data.get("frame_indices", np.arange(len(orig_row_indices), dtype=np.int64)),
        dtype=np.int64,
    )

    # Establish global grid on full COLVAR first so bin boundaries reflect the MD landscape
    global_grid = build_nd_grid(
        cv_matrix,
        grid_spacing=grid_spacing,
        n_bins=n_bins,
        cv_bounds=cv_bounds,
    )
    excluded_set = {int(idx) for idx in excluded_indices}
    in_bounds_mask = global_grid["in_bounds_mask"]

    eligible_positions: list[int] = []
    excluded_overlap = 0
    for pos, frame_idx in enumerate(frame_indices):
        if int(frame_idx) in excluded_set:
            excluded_overlap += 1
            continue
        if in_bounds_mask[pos]:
            eligible_positions.append(pos)

    if not eligible_positions:
        raise ValueError(
            "No eligible frames remain in COLVAR after excluding already-selected indices "
            "and applying cv_bounds."
        )

    edges = global_grid["edges"]
    n_dims = len(col_labels)
    elig_arr = cv_matrix[eligible_positions]
    bin_coords = []
    for d in range(n_dims):
        dim_edges = edges[d]
        coords = np.searchsorted(dim_edges[1:-1], elig_arr[:, d], side="right")
        coords = np.clip(coords, 0, max(0, len(dim_edges) - 2))
        bin_coords.append(coords)

    eligible_cells: dict[tuple[int, ...], list[int]] = {}
    for local_i, row_pos in enumerate(eligible_positions):
        cell_key = tuple(int(bin_coords[d][local_i]) for d in range(n_dims))
        eligible_cells.setdefault(cell_key, []).append(row_pos)

    rng = np.random.default_rng(int(seed))
    sorted_keys = sorted(eligible_cells.keys())
    cell_queues: list[tuple[tuple[int, ...], list[int]]] = []
    for key in sorted_keys:
        pts = list(eligible_cells[key])
        perm = rng.permutation(len(pts))
        cell_queues.append((key, [pts[int(p)] for p in perm]))

    # Shuffle cell visit order once deterministically so round-robin favors all occupied regions fairly
    key_order = rng.permutation(len(cell_queues))
    ordered_queues = [cell_queues[int(i)] for i in key_order]

    target_k = min(int(n_frames), len(eligible_positions))
    picked_positions: list[int] = []
    covered_cells: set[tuple[int, ...]] = set()
    cursors = [0] * len(ordered_queues)

    while len(picked_positions) < target_k:
        progressed = False
        for q_idx, (cell_key, pts) in enumerate(ordered_queues):
            if len(picked_positions) >= target_k:
                break
            cur = cursors[q_idx]
            if cur < len(pts):
                picked_positions.append(pts[cur])
                covered_cells.add(cell_key)
                cursors[q_idx] = cur + 1
                progressed = True
        if not progressed:
            break

    # Sort ascending by trajectory frame index for clean streaming & deterministic output
    picked_positions.sort(key=lambda p: int(frame_indices[p]))
    selected_orig = frame_indices[picked_positions]
    selected_raw_rows = orig_row_indices[picked_positions]
    selected_cv = cv_matrix[picked_positions]

    return {
        "selected_orig_indices": [int(x) for x in selected_orig],
        "selected_raw_colvar_rows": [int(x) for x in selected_raw_rows],
        "selected_positions": picked_positions,
        "selected_cv_values": selected_cv,
        "cv_labels": col_labels,
        "n_requested": int(n_frames),
        "n_selected": len(picked_positions),
        "n_eligible": len(eligible_positions),
        "n_excluded_overlap": excluded_overlap,
        "n_cells_covered": len(covered_cells),
        "n_eligible_cells": len(eligible_cells),
        "n_total_occupied_cells": int(global_grid["n_cells_occupied"]),
    }


def _digitize_points(pts: np.ndarray, edges: list[np.ndarray]) -> list[tuple[int, ...]]:
    if pts.size == 0:
        return []
    n_dims = len(edges)
    bin_coords = []
    for d in range(n_dims):
        dim_edges = edges[d]
        coords = np.searchsorted(dim_edges[1:-1], pts[:, d], side="right")
        coords = np.clip(coords, 0, max(0, len(dim_edges) - 2))
        bin_coords.append(coords)
    return [tuple(int(bin_coords[d][i]) for d in range(n_dims)) for i in range(len(pts))]


def select_colvar_fill_frames(
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
    *,
    covered_orig_indices: Iterable[int] = (),
    extra_covered_cv_points: np.ndarray | Sequence[Sequence[float]] | None = None,
    uncertainties_by_frame: dict[int, float] | None = None,
    frames_per_cell: int = 1,
    max_added_frames: int | None = None,
    strategy: str = "highest_safe_uncertainty",
    max_uncertainty: float | None = None,
    fallback_lowest_if_all_above_max: bool = True,
    seed: int = 42,
    grid_spacing: Sequence[float] | None = None,
    n_bins: int = 40,
    cv_bounds: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Identify empty CV grid cells and select safe frames to fill coverage holes."""
    if isinstance(frames_per_cell, bool) or not isinstance(frames_per_cell, int) or frames_per_cell < 1:
        raise ValueError(f"frames_per_cell must be an integer >= 1, got {frames_per_cell!r}.")
    if max_added_frames is not None and (
        isinstance(max_added_frames, bool)
        or not isinstance(max_added_frames, int)
        or max_added_frames < 1
    ):
        raise ValueError(f"max_added_frames must be null or an integer >= 1, got {max_added_frames!r}.")
    strat_norm = str(strategy).strip()
    if strat_norm not in ("highest_safe_uncertainty", "random"):
        raise ValueError(
            f"strategy={strategy!r} must be 'highest_safe_uncertainty' or 'random'."
        )

    cv_matrix, col_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    orig_row_indices = np.asarray(colvar_data["orig_row_indices"], dtype=np.int64)
    frame_indices = np.asarray(
        colvar_data.get("frame_indices", np.arange(len(orig_row_indices), dtype=np.int64)),
        dtype=np.int64,
    )

    global_grid = build_nd_grid(
        cv_matrix,
        grid_spacing=grid_spacing,
        n_bins=n_bins,
        cv_bounds=cv_bounds,
    )
    edges = global_grid["edges"]
    bounds_used = global_grid["bounds"]
    cell_to_positions: dict[tuple[int, ...], list[int]] = global_grid["cell_to_positions"]
    covered_set = {int(idx) for idx in covered_orig_indices}
    unc_map = uncertainties_by_frame or {}

    # Compute which cells are already covered by SOAP/compatible previous dataset
    covered_cells: set[tuple[int, ...]] = set()
    for cell_key, pos_list in cell_to_positions.items():
        if any(int(frame_indices[p]) in covered_set for p in pos_list):
            covered_cells.add(cell_key)

    if extra_covered_cv_points is not None:
        extra_arr = np.asarray(extra_covered_cv_points, dtype=np.float64)
        if extra_arr.ndim == 1 and extra_arr.size > 0:
            extra_arr = extra_arr[np.newaxis, :]
        if extra_arr.ndim == 2 and extra_arr.shape[0] > 0:
            if extra_arr.shape[1] != len(col_labels):
                raise ValueError(
                    f"extra_covered_cv_points dim mismatch: expected {len(col_labels)}, got {extra_arr.shape[1]}."
                )
            in_b = np.ones(len(extra_arr), dtype=bool)
            for d_idx, (lo, hi) in enumerate(bounds_used):
                in_b &= (extra_arr[:, d_idx] >= lo) & (extra_arr[:, d_idx] <= hi)
            for ck in _digitize_points(extra_arr[in_b], edges):
                covered_cells.add(ck)

    empty_cells = [k for k in sorted(cell_to_positions.keys()) if k not in covered_cells]
    rng = np.random.default_rng(int(seed))
    cell_order_perm = rng.permutation(len(empty_cells)) if empty_cells else np.array([], dtype=np.int64)
    cell_rank_by_key = {empty_cells[int(idx)]: rank for rank, idx in enumerate(cell_order_perm)}

    candidates_selected: list[dict[str, Any]] = []
    fallback_cells_used = 0
    skipped_unsafe_cells = 0

    for cell_key in empty_cells:
        cands = [
            (pos, int(frame_indices[pos]), unc_map.get(int(frame_indices[pos])))
            for pos in cell_to_positions[cell_key]
            if int(frame_indices[pos]) not in covered_set
        ]
        if not cands:
            continue

        has_cell_unc = any(
            sig is not None and math.isfinite(float(sig)) for _, _, sig in cands
        )

        if strat_norm == "random" or not has_cell_unc:
            perm = rng.permutation(len(cands))
            pick_n = min(frames_per_cell, len(cands))
            for round_idx in range(pick_n):
                pos, fidx, sig = cands[int(perm[round_idx])]
                candidates_selected.append(
                    {
                        "pos": pos,
                        "frame_idx": fidx,
                        "raw_row": int(orig_row_indices[pos]),
                        "sigma": float(sig) if sig is not None and math.isfinite(float(sig)) else None,
                        "cell": cell_key,
                        "tier": 2,
                        "tier_score": 0.0,
                        "round_idx": round_idx,
                        "cell_rank": cell_rank_by_key[cell_key],
                    }
                )
            continue

        finite_cands = [
            (pos, fidx, float(sig))
            for pos, fidx, sig in cands
            if sig is not None and math.isfinite(float(sig))
        ]
        if max_uncertainty is not None:
            safe_cands = [c for c in finite_cands if c[2] <= float(max_uncertainty)]
            unsafe_cands = [c for c in finite_cands if c[2] > float(max_uncertainty)]
        else:
            safe_cands = finite_cands
            unsafe_cands = []

        if safe_cands:
            safe_sorted = sorted(safe_cands, key=lambda x: (-x[2], x[1]))
            for round_idx, (pos, fidx, sig) in enumerate(safe_sorted[:frames_per_cell]):
                candidates_selected.append(
                    {
                        "pos": pos,
                        "frame_idx": fidx,
                        "raw_row": int(orig_row_indices[pos]),
                        "sigma": sig,
                        "cell": cell_key,
                        "tier": 0,
                        "tier_score": -sig,  # highest safe sigma sorts first
                        "round_idx": round_idx,
                        "cell_rank": cell_rank_by_key[cell_key],
                    }
                )
        elif unsafe_cands:
            unsafe_sorted = sorted(unsafe_cands, key=lambda x: (x[2], x[1]))
            if fallback_lowest_if_all_above_max:
                fallback_cells_used += 1
                min_sig = unsafe_sorted[0][2]
                log(
                    f"Empty CV cell {cell_key} has all {len(unsafe_cands)} frame(s) above max_uncertainty="
                    f"{max_uncertainty}; fallback picking lowest sigma={min_sig:.6f}.",
                    "WARNING",
                )
                for round_idx, (pos, fidx, sig) in enumerate(unsafe_sorted[:frames_per_cell]):
                    candidates_selected.append(
                        {
                            "pos": pos,
                            "frame_idx": fidx,
                            "raw_row": int(orig_row_indices[pos]),
                            "sigma": sig,
                            "cell": cell_key,
                            "tier": 1,
                            "tier_score": sig,  # lowest fallback sigma sorts first within tier 1
                            "round_idx": round_idx,
                            "cell_rank": cell_rank_by_key[cell_key],
                        }
                    )
            else:
                skipped_unsafe_cells += 1

    n_before_cap = len(candidates_selected)
    truncated_by_cap = False
    if max_added_frames is not None and n_before_cap > int(max_added_frames):
        truncated_by_cap = True
        candidates_selected.sort(
            key=lambda c: (c["tier"], c["round_idx"], c["tier_score"], c["cell_rank"], c["frame_idx"])
        )
        candidates_selected = candidates_selected[: int(max_added_frames)]

    # Final ordering by ascending trajectory frame index for deterministic streaming
    candidates_selected.sort(key=lambda c: c["frame_idx"])
    picked_positions = [c["pos"] for c in candidates_selected]
    selected_orig = [c["frame_idx"] for c in candidates_selected]
    selected_raw = [c["raw_row"] for c in candidates_selected]
    selected_unc = [c["sigma"] for c in candidates_selected]
    selected_cv = (
        cv_matrix[picked_positions]
        if picked_positions
        else np.empty((0, len(col_labels)), dtype=np.float64)
    )
    cells_filled = len({c["cell"] for c in candidates_selected})

    return {
        "selected_orig_indices": selected_orig,
        "selected_raw_colvar_rows": selected_raw,
        "selected_positions": picked_positions,
        "selected_cv_values": selected_cv,
        "selected_uncertainties": selected_unc,
        "cv_labels": col_labels,
        "n_total_occupied_cells": int(global_grid["n_cells_occupied"]),
        "n_covered_cells_before": len(covered_cells),
        "n_empty_cells": len(empty_cells),
        "n_cells_filled": cells_filled,
        "n_candidates_before_cap": n_before_cap,
        "n_selected": len(candidates_selected),
        "truncated_by_cap": truncated_by_cap,
        "fallback_cells_used": fallback_cells_used,
        "skipped_unsafe_cells": skipped_unsafe_cells,
    }


def compute_mae_threshold(
    values: Sequence[float] | np.ndarray,
    *,
    mode: str = "relative_mae",
    relative_factor: float = 2.0,
    mad_k: float = 3.0,
    absolute_min: float | None = None,
    floor: float | None = 0.0,
) -> float:
    """Compute an adaptive MAE hotspot threshold with a protective floor.

    Supported modes:
    - ``"relative_mae"``: ``max(floor, relative_factor * mean(values))``
    - ``"mad"``: ``max(floor, median(values) + mad_k * 1.4826 * MAD(values))``
    - ``"absolute"``: ``max(floor, absolute_min)``
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("compute_mae_threshold requires at least one finite value.")

    floor_val = 0.0 if floor is None else float(floor)
    mode_norm = str(mode).strip().lower()

    if mode_norm == "relative_mae":
        raw = float(relative_factor) * float(np.mean(arr))
        return max(floor_val, raw)

    if mode_norm == "mad":
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        raw = med + float(mad_k) * 1.4826 * mad
        return max(floor_val, raw)

    if mode_norm == "absolute":
        if absolute_min is None and floor is None:
            raise ValueError(
                "mae_threshold_mode='absolute' requires min_mae_f/absolute_min or floor."
            )
        raw = float(absolute_min) if absolute_min is not None else floor_val
        return max(floor_val, raw)

    raise ValueError(
        f"Unsupported mae_threshold_mode={mode!r}. Expected 'relative_mae', 'mad', or 'absolute'."
    )


def expand_neighbor_cells(
    hot_cells: Iterable[tuple[int, ...]],
    neighbor_radius: int,
    n_bins_per_dim: Sequence[int],
) -> set[tuple[int, ...]]:
    """Expand a set of N-D cell coordinates by Chebyshev (L-infinity) radius `neighbor_radius`."""
    radius = int(neighbor_radius)
    base = {tuple(int(c) for c in cell) for cell in hot_cells}
    if radius <= 0 or not base:
        return base

    expanded: set[tuple[int, ...]] = set()
    for cell in base:
        ranges = [
            range(max(0, c - radius), min(int(n_bins) - 1, c + radius) + 1)
            for c, n_bins in zip(cell, n_bins_per_dim)
        ]
        for nbr in itertools.product(*ranges):
            expanded.add(nbr)
    return expanded


def select_colvar_refine_frames(
    colvar_data: dict[str, Any],
    cv_columns: Sequence[str | int],
    *,
    mae_errors: dict[str, Any] | None = None,
    qbc_uncertainties: dict[int, float] | None = None,
    excluded_orig_indices: Iterable[int] = (),
    combine_mode: str = "or",
    mae_threshold_mode: str = "relative_mae",
    mae_relative_factor: float = 2.0,
    mae_mad_k: float = 3.0,
    min_mae_f: float | None = None,
    min_mae_e: float | None = None,
    mae_f_floor: float | None = 0.05,
    mae_e_floor: float | None = None,
    qbc_min: float | None = None,
    qbc_max: float | None = None,
    neighbor_radius: int = 0,
    frames_per_hotspot_cell: int = 2,
    max_added_frames: int | None = None,
    strategy: str = "highest_safe_uncertainty",
    fallback_lowest_if_all_above_max: bool = True,
    seed: int = 42,
    grid_spacing: Sequence[float] | None = None,
    n_bins: int = 40,
    cv_bounds: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Identify CV hotspot cells from MAE and/or QBC signals and select unseen refinement frames.

    `mae_errors` (optional) expects a dict with:
      - ``"orig_indices"``: 1-D int sequence/array of ``orig_frame_index``
      - ``"force_mae_ev_a"``: 1-D float sequence/array in **eV/A**
      - ``"energy_err_ev_atom"`` (optional): 1-D float sequence/array in **eV/atom**
    """
    comb_norm = str(combine_mode).strip().lower()
    if comb_norm not in ("or", "and"):
        raise ValueError(f"combine_mode={combine_mode!r} must be 'or' or 'and'.")
    strat_norm = str(strategy).strip()
    if strat_norm not in ("highest_safe_uncertainty", "random"):
        raise ValueError(
            f"strategy={strategy!r} must be 'highest_safe_uncertainty' or 'random'."
        )
    if isinstance(neighbor_radius, bool) or not isinstance(neighbor_radius, int) or neighbor_radius < 0:
        raise ValueError(f"neighbor_radius must be an integer >= 0, got {neighbor_radius!r}.")
    if (
        isinstance(frames_per_hotspot_cell, bool)
        or not isinstance(frames_per_hotspot_cell, int)
        or frames_per_hotspot_cell < 1
    ):
        raise ValueError(
            f"frames_per_hotspot_cell must be an integer >= 1, got {frames_per_hotspot_cell!r}."
        )
    if max_added_frames is not None and (
        isinstance(max_added_frames, bool)
        or not isinstance(max_added_frames, int)
        or max_added_frames < 1
    ):
        raise ValueError(f"max_added_frames must be null or an integer >= 1, got {max_added_frames!r}.")
    if qbc_min is not None and qbc_max is not None and float(qbc_min) > float(qbc_max):
        raise ValueError(f"qbc_min ({qbc_min}) cannot exceed qbc_max ({qbc_max}).")

    has_mae_source = mae_errors is not None and len(mae_errors.get("orig_indices", ())) > 0
    has_qbc_source = qbc_uncertainties is not None and len(qbc_uncertainties) > 0
    if not has_mae_source and not has_qbc_source:
        raise ValueError("select_colvar_refine_frames requires at least one non-empty MAE or QBC source.")

    cv_matrix, col_labels, _ = extract_cv_matrix(colvar_data, cv_columns)
    orig_row_indices = np.asarray(colvar_data["orig_row_indices"], dtype=np.int64)
    frame_indices = np.asarray(
        colvar_data.get("frame_indices", np.arange(len(orig_row_indices), dtype=np.int64)),
        dtype=np.int64,
    )
    row_lookup = build_frame_to_row_lookup(colvar_data)

    global_grid = build_nd_grid(
        cv_matrix,
        grid_spacing=grid_spacing,
        n_bins=n_bins,
        cv_bounds=cv_bounds,
    )
    edges = global_grid["edges"]
    bounds_used = global_grid["bounds"]
    in_bounds_mask = global_grid["in_bounds_mask"]
    n_bins_per_dim = [max(1, len(e) - 1) for e in edges]
    cell_to_positions: dict[tuple[int, ...], list[int]] = global_grid["cell_to_positions"]

    def _row_pos_to_cell(row_pos: int) -> tuple[int, ...] | None:
        if not in_bounds_mask[row_pos]:
            return None
        pt = cv_matrix[row_pos : row_pos + 1]
        return _digitize_points(pt, edges)[0]

    # 1. MAE hotspot detection
    mae_hot_cells: set[tuple[int, ...]] = set()
    cell_mae_f_score: dict[tuple[int, ...], float] = {}
    eff_mae_f_thresh: float | None = None
    eff_mae_e_thresh: float | None = None
    n_mae_mapped = 0
    n_mae_unmapped = 0

    if has_mae_source:
        m_orig = [int(x) for x in mae_errors["orig_indices"]]  # type: ignore[index]
        m_fmae = np.asarray(mae_errors["force_mae_ev_a"], dtype=np.float64)  # type: ignore[index]
        m_eerr_raw = mae_errors.get("energy_err_ev_atom")  # type: ignore[union-attr]
        m_eerr = (
            np.asarray(m_eerr_raw, dtype=np.float64)
            if m_eerr_raw is not None
            else np.full(len(m_orig), np.nan, dtype=np.float64)
        )

        eff_mae_f_thresh = compute_mae_threshold(
            m_fmae,
            mode=mae_threshold_mode,
            relative_factor=mae_relative_factor,
            mad_k=mae_mad_k,
            absolute_min=min_mae_f,
            floor=mae_f_floor,
        )
        energy_active = (min_mae_e is not None) or (mae_e_floor is not None)
        if energy_active:
            finite_e = m_eerr[np.isfinite(m_eerr)]
            if finite_e.size > 0:
                eff_mae_e_thresh = compute_mae_threshold(
                    finite_e,
                    mode=mae_threshold_mode,
                    relative_factor=mae_relative_factor,
                    mad_k=mae_mad_k,
                    absolute_min=min_mae_e,
                    floor=mae_e_floor,
                )

        cell_f_vals: dict[tuple[int, ...], list[float]] = {}
        cell_e_vals: dict[tuple[int, ...], list[float]] = {}
        for idx_i, fidx in enumerate(m_orig):
            row_pos = row_lookup.get(fidx)
            if row_pos is None:
                n_mae_unmapped += 1
                continue
            ck = _row_pos_to_cell(row_pos)
            if ck is None:
                n_mae_unmapped += 1
                continue
            fv = float(m_fmae[idx_i])
            if math.isfinite(fv):
                cell_f_vals.setdefault(ck, []).append(fv)
            ev = float(m_eerr[idx_i])
            if math.isfinite(ev):
                cell_e_vals.setdefault(ck, []).append(ev)
            n_mae_mapped += 1

        for ck, fvals in cell_f_vals.items():
            mean_f = float(np.mean(fvals))
            cell_mae_f_score[ck] = mean_f
            is_hot = mean_f > eff_mae_f_thresh
            if not is_hot and eff_mae_e_thresh is not None and ck in cell_e_vals:
                if float(np.mean(cell_e_vals[ck])) > eff_mae_e_thresh:
                    is_hot = True
            if is_hot:
                mae_hot_cells.add(ck)

    # 2. QBC hotspot detection
    qbc_hot_cells: set[tuple[int, ...]] = set()
    cell_qbc_score: dict[tuple[int, ...], float] = {}
    qbc_map: dict[int, float] = {int(k): float(v) for k, v in (qbc_uncertainties or {}).items()}
    n_qbc_mapped = 0
    n_qbc_unmapped = 0

    if has_qbc_source:
        qmin_val = float(qbc_min) if qbc_min is not None else None
        qmax_val = float(qbc_max) if qbc_max is not None else None
        cell_q_vals: dict[tuple[int, ...], list[float]] = {}
        for fidx, sigma in qbc_map.items():
            if not math.isfinite(sigma):
                continue
            row_pos = row_lookup.get(fidx)
            if row_pos is None:
                n_qbc_unmapped += 1
                continue
            ck = _row_pos_to_cell(row_pos)
            if ck is None:
                n_qbc_unmapped += 1
                continue
            n_qbc_mapped += 1
            in_band = (qmin_val is None or sigma >= qmin_val) and (
                qmax_val is None or sigma <= qmax_val
            )
            if in_band:
                qbc_hot_cells.add(ck)
                cell_q_vals.setdefault(ck, []).append(sigma)
        for ck, svals in cell_q_vals.items():
            cell_qbc_score[ck] = float(np.max(svals))

    # 3. Combine hotspot seed cells
    if has_mae_source and has_qbc_source:
        if comb_norm == "or":
            seed_hot_cells = mae_hot_cells | qbc_hot_cells
        else:
            seed_hot_cells = mae_hot_cells & qbc_hot_cells
    elif has_mae_source:
        seed_hot_cells = set(mae_hot_cells)
    else:
        seed_hot_cells = set(qbc_hot_cells)

    # 4. Expand neighbors and intersect with occupied MD cells
    expanded_cells = expand_neighbor_cells(seed_hot_cells, neighbor_radius, n_bins_per_dim)
    target_cells = sorted(expanded_cells & set(cell_to_positions.keys()))

    # 5. Pick unseen candidate frames from each target cell
    excluded_set = {int(idx) for idx in excluded_orig_indices}
    rng = np.random.default_rng(int(seed))
    cell_perm = rng.permutation(len(target_cells)) if target_cells else np.array([], dtype=np.int64)
    cell_rank_by_key = {target_cells[int(idx)]: rank for rank, idx in enumerate(cell_perm)}

    def _cell_reason(ck: tuple[int, ...]) -> str:
        in_m = ck in mae_hot_cells
        in_q = ck in qbc_hot_cells
        if in_m and in_q:
            return "mae+qbc"
        if in_m:
            return "mae"
        if in_q:
            return "qbc"
        return "neighbor"

    def _cell_severity(ck: tuple[int, ...]) -> tuple[int, float]:
        # Seed cells rank ahead of pure neighbor cells; higher MAE or QBC ranks first
        is_seed = 0 if ck in seed_hot_cells else 1
        norm_mae = (
            cell_mae_f_score[ck] / max(eff_mae_f_thresh, 1e-12)
            if (ck in cell_mae_f_score and eff_mae_f_thresh is not None)
            else 0.0
        )
        norm_qbc = (
            cell_qbc_score[ck] / max(float(qbc_max), 1e-12)
            if (ck in cell_qbc_score and qbc_max is not None and float(qbc_max) > 0)
            else cell_qbc_score.get(ck, 0.0)
        )
        return is_seed, max(norm_mae, norm_qbc)

    candidates_selected: list[dict[str, Any]] = []
    fallback_cells_used = 0
    skipped_unsafe_cells = 0
    excluded_overlap = 0

    for ck in target_cells:
        cands: list[tuple[int, int, float | None]] = []
        for pos in cell_to_positions[ck]:
            fidx = int(frame_indices[pos])
            if fidx in excluded_set:
                excluded_overlap += 1
                continue
            sig = qbc_map.get(fidx)
            cands.append((pos, fidx, sig))
        if not cands:
            continue

        reason = _cell_reason(ck)
        is_seed_tier, sev_score = _cell_severity(ck)
        cell_rank = cell_rank_by_key[ck]
        has_cell_unc = any(sig is not None and math.isfinite(float(sig)) for _, _, sig in cands)

        if strat_norm == "random" or not has_cell_unc:
            perm = rng.permutation(len(cands))
            pick_n = min(frames_per_hotspot_cell, len(cands))
            for r_idx in range(pick_n):
                pos, fidx, sig = cands[int(perm[r_idx])]
                candidates_selected.append(
                    {
                        "pos": pos,
                        "frame_idx": fidx,
                        "raw_row": int(orig_row_indices[pos]),
                        "sigma": float(sig) if (sig is not None and math.isfinite(float(sig))) else None,
                        "cell": ck,
                        "reason": reason,
                        "seed_tier": is_seed_tier,
                        "round_idx": r_idx,
                        "severity": sev_score,
                        "cell_rank": cell_rank,
                    }
                )
            continue

        with_unc = [(p, f, float(s)) for p, f, s in cands if s is not None and math.isfinite(float(s))]
        without_unc = [(p, f, None) for p, f, s in cands if s is None or not math.isfinite(float(s))]

        if qbc_max is not None:
            qmax_val = float(qbc_max)
            safe = sorted([c for c in with_unc if c[2] <= qmax_val], key=lambda x: (-x[2], x[1]))
            unsafe = sorted([c for c in with_unc if c[2] > qmax_val], key=lambda x: (x[2], x[1]))
        else:
            safe = sorted(with_unc, key=lambda x: (-x[2], x[1]))
            unsafe = []

        if safe:
            ordered = safe + (without_unc if len(safe) < frames_per_hotspot_cell else [])
        elif unsafe:
            if fallback_lowest_if_all_above_max:
                ordered = unsafe
                fallback_cells_used += 1
            else:
                skipped_unsafe_cells += 1
                continue
        else:
            ordered = without_unc

        pick_n = min(frames_per_hotspot_cell, len(ordered))
        for r_idx in range(pick_n):
            pos, fidx, sig = ordered[r_idx]
            candidates_selected.append(
                {
                    "pos": pos,
                    "frame_idx": fidx,
                    "raw_row": int(orig_row_indices[pos]),
                    "sigma": float(sig) if sig is not None else None,
                    "cell": ck,
                    "reason": reason,
                    "seed_tier": is_seed_tier,
                    "round_idx": r_idx,
                    "severity": sev_score,
                    "cell_rank": cell_rank,
                }
            )

    n_before_cap = len(candidates_selected)
    truncated_by_cap = False
    if max_added_frames is not None and n_before_cap > int(max_added_frames):
        truncated_by_cap = True
        candidates_selected.sort(
            key=lambda c: (c["seed_tier"], c["round_idx"], -c["severity"], c["cell_rank"], c["frame_idx"])
        )
        candidates_selected = candidates_selected[: int(max_added_frames)]

    candidates_selected.sort(key=lambda c: c["frame_idx"])
    picked_positions = [c["pos"] for c in candidates_selected]
    selected_orig = [c["frame_idx"] for c in candidates_selected]
    selected_raw = [c["raw_row"] for c in candidates_selected]
    selected_unc = [c["sigma"] for c in candidates_selected]
    selected_cv = (
        cv_matrix[picked_positions]
        if picked_positions
        else np.empty((0, len(col_labels)), dtype=np.float64)
    )

    return {
        "selected_orig_indices": selected_orig,
        "selected_raw_colvar_rows": selected_raw,
        "selected_positions": picked_positions,
        "selected_cv_values": selected_cv,
        "selected_uncertainties": selected_unc,
        "selected_records": [
            {
                "orig_frame_index": c["frame_idx"],
                "raw_colvar_row": c["raw_row"],
                "cell": list(c["cell"]),
                "reason": c["reason"],
                "uncertainty": c["sigma"],
            }
            for c in candidates_selected
        ],
        "cv_labels": col_labels,
        "bounds_used": [list(b) for b in bounds_used],
        "n_bins_per_dim": n_bins_per_dim,
        "n_total_occupied_cells": int(global_grid["n_cells_occupied"]),
        "n_mae_mapped": n_mae_mapped,
        "n_mae_unmapped": n_mae_unmapped,
        "n_qbc_mapped": n_qbc_mapped,
        "n_qbc_unmapped": n_qbc_unmapped,
        "n_mae_hot_cells": len(mae_hot_cells),
        "n_qbc_hot_cells": len(qbc_hot_cells),
        "n_seed_hot_cells": len(seed_hot_cells),
        "n_target_cells": len(target_cells),
        "n_cells_selected": len({c["cell"] for c in candidates_selected}),
        "eff_mae_f_threshold": eff_mae_f_thresh,
        "eff_mae_e_threshold": eff_mae_e_thresh,
        "qbc_min": float(qbc_min) if qbc_min is not None else None,
        "qbc_max": float(qbc_max) if qbc_max is not None else None,
        "n_excluded_overlap": excluded_overlap,
        "n_candidates_before_cap": n_before_cap,
        "n_selected": len(candidates_selected),
        "truncated_by_cap": truncated_by_cap,
        "fallback_cells_used": fallback_cells_used,
        "skipped_unsafe_cells": skipped_unsafe_cells,
        "combine_mode": comb_norm,
        "neighbor_radius": neighbor_radius,
    }
