"""Pure Python/NumPy analysis, sampling, and plotting helpers for mae_eval."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from leyla.core.utils import ensure_dir, log, write_text_lf

_COMMENT_KV_RE = re.compile(r'([A-Za-z0-9_.-]+)=("([^"]*)"|\'([^\']*)\'|(\S+))')
_FLOAT_RE = re.compile(r'^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?$')
_INT_RE = re.compile(r'^[-+]?\d+$')


def sanitize_label(label: str) -> str:
    """Return a filesystem-safe model label."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label).strip()).strip("_")
    return cleaned or "model"


def _parse_scalar(raw: str) -> Any:
    if _INT_RE.match(raw):
        try:
            return int(raw)
        except ValueError:
            return raw
    if _FLOAT_RE.match(raw):
        try:
            return float(raw.replace("D", "E").replace("d", "e"))
        except ValueError:
            return raw
    return raw


def _parse_comment_line(comment: str) -> dict[str, Any]:
    """Extract key=value pairs from an extxyz comment line without breaking scientific notation."""
    parsed: dict[str, Any] = {}
    for match in _COMMENT_KV_RE.finditer(comment):
        key = match.group(1)
        if match.group(3) is not None:
            val: Any = match.group(3)
        elif match.group(4) is not None:
            val = match.group(4)
        else:
            val = _parse_scalar(match.group(5))
        parsed[key] = val
    return parsed


def _parse_properties_spec(prop_str: str) -> list[tuple[str, str, int, int]]:
    """Parse ASE Properties=name:type:count:... into (name, type, start_col, count)."""
    tokens = prop_str.split(":")
    if len(tokens) % 3 != 0:
        raise ValueError(f"Invalid extxyz Properties descriptor: {prop_str!r}")
    specs: list[tuple[str, str, int, int]] = []
    col = 0
    for idx in range(0, len(tokens), 3):
        name = tokens[idx]
        ptype = tokens[idx + 1]
        count = int(tokens[idx + 2])
        specs.append((name, ptype, col, count))
        col += count
    return specs


def _upsert_comment_kv(comment: str, key: str, value: str) -> str:
    """Insert or replace a key=value attribute in an extxyz comment line."""
    pattern = re.compile(rf'(?<!\S){re.escape(key)}=(?:"[^"]*"|\'[^\']*\'|\S+)')
    replacement = f"{key}={value}"
    if pattern.search(comment):
        return pattern.sub(replacement, comment, count=1)
    stripped = comment.rstrip()
    return f"{stripped} {replacement}".strip()


def _iter_xyz_frame_lines(path: Path) -> Iterable[list[str]]:
    """Stream raw XYZ/extxyz frames as lists of line strings without trailing newlines."""
    with open(path, "r", encoding="utf-8") as handle:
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
                raise ValueError(f"Expected integer atom count in {path}, got {stripped!r}") from exc
            comment = handle.readline()
            if not comment:
                raise ValueError(f"Truncated extxyz comment line in {path}")
            frame_lines = [str(n_atoms), comment.rstrip("\r\n")]
            for _ in range(n_atoms):
                atom_line = handle.readline()
                if not atom_line:
                    raise ValueError(f"Truncated atom block in {path} (expected {n_atoms} atoms)")
                frame_lines.append(atom_line.rstrip("\r\n"))
            yield frame_lines


def _extract_energy(kv: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in kv:
            val = kv[key]
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, str):
                parsed = _parse_scalar(val)
                if isinstance(parsed, (int, float)):
                    return float(parsed)
    return None


def read_eval_extxyz(path: str | Path) -> list[dict[str, Any]]:
    """Parse an evaluated extxyz file dynamically using comment metadata and Properties."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluated extxyz file not found: {file_path}")

    frames: list[dict[str, Any]] = []
    for frame_idx, raw_lines in enumerate(_iter_xyz_frame_lines(file_path)):
        n_atoms = int(raw_lines[0])
        comment = raw_lines[1]
        kv = _parse_comment_line(comment)
        prop_raw = kv.get("Properties")
        prop_specs = _parse_properties_spec(str(prop_raw)) if prop_raw else []
        prop_map = {name: (ptype, start, count) for name, ptype, start, count in prop_specs}

        ref_force_spec = prop_map.get("REF_forces")
        pred_force_spec = prop_map.get("MACE_forces")
        atom_unc_spec = None
        for ukey in ("uncertainty", "force_std", "MACE_force_std", "std"):
            if ukey in prop_map:
                atom_unc_spec = prop_map[ukey]
                break

        ref_forces = np.zeros((n_atoms, 3), dtype=np.float64) if ref_force_spec else None
        pred_forces = np.zeros((n_atoms, 3), dtype=np.float64) if pred_force_spec else None
        atom_uncs = np.zeros(n_atoms, dtype=np.float64) if atom_unc_spec else None

        if ref_force_spec is not None or pred_force_spec is not None or atom_unc_spec is not None:
            for i in range(n_atoms):
                tokens = raw_lines[2 + i].split()
                if ref_forces is not None and ref_force_spec is not None:
                    _, start, count = ref_force_spec
                    if count != 3:
                        raise ValueError(f"Expected 3 components for REF_forces, got {count}")
                    ref_forces[i, :] = [
                        float(tokens[start + j].replace("D", "E").replace("d", "e"))
                        for j in range(3)
                    ]
                if pred_forces is not None and pred_force_spec is not None:
                    _, start, count = pred_force_spec
                    if count != 3:
                        raise ValueError(f"Expected 3 components for MACE_forces, got {count}")
                    pred_forces[i, :] = [
                        float(tokens[start + j].replace("D", "E").replace("d", "e"))
                        for j in range(3)
                    ]
                if atom_uncs is not None and atom_unc_spec is not None:
                    _, start, count = atom_unc_spec
                    vals = [
                        float(tokens[start + j].replace("D", "E").replace("d", "e"))
                        for j in range(count)
                    ]
                    atom_uncs[i] = float(np.linalg.norm(vals) if count > 1 else vals[0])

        ref_energy = _extract_energy(kv, ("REF_energy", "energy"))
        pred_energy = _extract_energy(kv, ("MACE_energy",))
        uncertainty = _extract_energy(kv, ("uncertainty", "max_std", "std", "mace_std"))
        if uncertainty is None and atom_uncs is not None and len(atom_uncs) > 0:
            uncertainty = float(np.max(atom_uncs))

        orig_idx_val = kv.get("orig_frame_index")
        orig_frame_index: int | None = None
        if isinstance(orig_idx_val, int):
            orig_frame_index = orig_idx_val
        elif isinstance(orig_idx_val, str) and _INT_RE.match(orig_idx_val):
            orig_frame_index = int(orig_idx_val)

        frames.append(
            {
                "frame_index": frame_idx,
                "orig_frame_index": orig_frame_index,
                "n_atoms": n_atoms,
                "comment": comment,
                "comment_kv": kv,
                "ref_energy": ref_energy,
                "pred_energy": pred_energy,
                "ref_forces": ref_forces,
                "pred_forces": pred_forces,
                "uncertainty": uncertainty,
                "raw_lines": raw_lines,
            }
        )

    if not frames:
        raise ValueError(f"No frames found in evaluated extxyz file: {file_path}")
    return frames


def sample_disjoint_xyz(
    source_traj: str | Path,
    output_xyz: str | Path,
    n_structures: int,
    exclude_files: Iterable[str | Path] = (),
    seed: int = 42,
) -> dict[str, Any]:
    """Sample disjoint structures from source_traj excluding orig_frame_index present in exclude_files."""
    src_path = Path(source_traj)
    out_path = Path(output_xyz)
    if not src_path.exists():
        raise FileNotFoundError(f"Source trajectory not found: {src_path}")
    if n_structures <= 0:
        raise ValueError(f"n_structures must be positive, got {n_structures}")

    excluded_indices: set[int] = set()
    for ex_item in exclude_files:
        ex_path = Path(ex_item)
        if not ex_path.exists():
            continue
        for raw_lines in _iter_xyz_frame_lines(ex_path):
            kv = _parse_comment_line(raw_lines[1])
            orig_val = kv.get("orig_frame_index")
            if isinstance(orig_val, int):
                excluded_indices.add(orig_val)
            elif isinstance(orig_val, str) and _INT_RE.match(orig_val):
                excluded_indices.add(int(orig_val))

    candidates: list[tuple[int, list[str]]] = []
    total_source = 0
    for idx, raw_lines in enumerate(_iter_xyz_frame_lines(src_path)):
        total_source += 1
        kv = _parse_comment_line(raw_lines[1])
        orig_val = kv.get("orig_frame_index")
        if isinstance(orig_val, int):
            eff_idx = orig_val
        elif isinstance(orig_val, str) and _INT_RE.match(orig_val):
            eff_idx = int(orig_val)
        else:
            eff_idx = idx
        if eff_idx not in excluded_indices:
            candidates.append((eff_idx, raw_lines))

    if not candidates:
        raise ValueError(
            f"No eligible frames left in {src_path} after excluding {len(excluded_indices)} orig_frame_index entries."
        )

    pick_count = min(int(n_structures), len(candidates))
    rng = np.random.default_rng(int(seed))
    picked_positions = sorted(
        int(i) for i in rng.choice(len(candidates), size=pick_count, replace=False)
    )

    out_lines: list[str] = []
    sampled_indices: list[int] = []
    for pos in picked_positions:
        eff_idx, raw_lines = candidates[pos]
        sampled_indices.append(eff_idx)
        updated_comment = _upsert_comment_kv(raw_lines[1], "orig_frame_index", str(eff_idx))
        out_lines.append(raw_lines[0])
        out_lines.append(updated_comment)
        out_lines.extend(raw_lines[2:])

    ensure_dir(out_path.parent)
    write_text_lf(out_path, "\n".join(out_lines) + "\n")
    return {
        "total_source": total_source,
        "excluded_count": len(excluded_indices),
        "available_count": len(candidates),
        "sampled_count": pick_count,
        "sampled_indices": sampled_indices,
        "output_xyz": str(out_path),
    }


def compute_regression_metrics(y_ref: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, STD, MaxAE, Bias, and R^2 between reference and predictions."""
    ref = np.asarray(y_ref, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if ref.size == 0 or ref.size != pred.size:
        raise ValueError(f"Mismatched or empty arrays: ref={ref.size}, pred={pred.size}")

    diff = pred - ref
    abs_diff = np.abs(diff)
    ss_res = float(np.sum(diff ** 2))
    ref_mean = float(np.mean(ref))
    ss_tot = float(np.sum((ref - ref_mean) ** 2))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    return {
        "mae": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "std": float(np.std(diff)),
        "max_ae": float(np.max(abs_diff)),
        "bias": float(np.mean(diff)),
        "r2": float(r2),
        "count": int(ref.size),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling in pure NumPy."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient in pure NumPy (0.0 if degenerate)."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size < 2 or xa.size != ya.size:
        return 0.0
    xc = xa - np.mean(xa)
    yc = ya - np.mean(ya)
    denom = float(np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(xc * yc) / denom)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation coefficient in pure NumPy."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size < 2 or xa.size != ya.size:
        return 0.0
    return pearson_corr(_average_ranks(xa), _average_ranks(ya))


def _maybe_import_pyplot() -> Any | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _disable_offset(ax: Any, axis: str = "both") -> None:
    tf = getattr(ax, "ticklabel_format", None)
    if callable(tf):
        try:
            tf(axis=axis, style="plain", useOffset=False)
        except Exception:
            pass


def _save_parity_plot(
    plt: Any,
    x_ref: np.ndarray,
    y_pred: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
    *,
    metrics: dict[str, float] | None = None,
    unit: str = "",
    disable_offset: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 6.0), dpi=300)
    n_pts = int(np.asarray(x_ref).size)
    ax.scatter(
        x_ref,
        y_pred,
        s=12,
        alpha=0.55,
        color="#1f77b4",
        edgecolors="none",
        label=f"Predictions (N = {n_pts:,})",
    )
    lo = float(min(np.min(x_ref), np.min(y_pred)))
    hi = float(max(np.max(x_ref), np.max(y_pred)))
    pad = 0.03 * (hi - lo) if hi > lo else 0.5
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", linewidth=1.2, label="Parity (y = x)")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    if metrics is not None:
        unit_sfx = f" {unit}" if unit else ""
        stats_txt = (
            f"MAE  = {metrics['mae']:.2f}{unit_sfx}\n"
            f"RMSE = {metrics['rmse']:.2f}{unit_sfx}\n"
            f"R²   = {metrics['r2']:.4f}\n"
            f"N    = {n_pts:,}"
        )
        ax.text(
            0.04,
            0.96,
            stats_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cbd5e0", alpha=0.90),
        )
    if disable_offset:
        _disable_offset(ax, "both")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=True, fontsize=8, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_hist_plot(
    plt: Any,
    abs_err_mev: np.ndarray,
    xlabel: str,
    title: str,
    out_path: Path,
    *,
    unit: str = "meV/Å",
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=300)
    n_pts = int(abs_err_mev.size)
    bins = min(60, max(10, int(np.sqrt(n_pts))))
    med = float(np.median(abs_err_mev))
    p95 = float(np.percentile(abs_err_mev, 95.0))
    ax.hist(
        abs_err_mev,
        bins=bins,
        color="#1f77b4",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.3,
        label=f"Errors (N = {n_pts:,})",
    )
    ax.axvline(med, color="#2b6cb0", linestyle="--", linewidth=1.2, label=f"Median ({med:.2f} {unit})")
    ax.axvline(p95, color="#ff7f0e", linestyle=":", linewidth=1.4, label=f"P95 ({p95:.2f} {unit})")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=True, fontsize=8, loc="best")
    ax.grid(True, linestyle=":", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_model_predictions(
    label: str,
    eval_xyz: str | Path,
    model_dir: str | Path,
    *,
    eval_energy: bool = True,
    energy_alignment: str = "mean_shift",
    n_worst: int = 10,
    worst_file: str = "worst_structures.extxyz",
    per_frame_file: str = "per_frame_errors.dat",
    qbc_file: str = "qbc_calibration.dat",
    qbc_plot: str = "qbc_calibration.png",
    plot: bool = True,
) -> dict[str, Any]:
    """Compute force/energy metrics, worst structures, and conditional QBC stats for one model."""
    frames = read_eval_extxyz(eval_xyz)
    out_dir = ensure_dir(model_dir)

    all_f_ref: list[np.ndarray] = []
    all_f_pred: list[np.ndarray] = []
    e_ref_pa_list: list[float] = []
    e_pred_pa_list: list[float] = []
    e_frame_indices: list[int] = []
    e_n_atoms: list[int] = []

    frame_records: list[dict[str, Any]] = []
    for frame in frames:
        rf = frame["ref_forces"]
        pf = frame["pred_forces"]
        if rf is None or pf is None:
            raise ValueError(
                f"Frame {frame['frame_index']} in {eval_xyz} lacks REF_forces and/or MACE_forces."
            )
        f_diff = pf - rf
        f_abs = np.abs(f_diff)
        f_mae = float(np.mean(f_abs))
        f_rmse = float(np.sqrt(np.mean(f_diff ** 2)))
        f_maxae = float(np.max(f_abs))
        all_f_ref.append(rf.ravel())
        all_f_pred.append(pf.ravel())

        e_abs_err_pa: float | None = None
        if eval_energy and frame["ref_energy"] is not None and frame["pred_energy"] is not None:
            n_at = max(1, int(frame["n_atoms"]))
            e_ref_pa_list.append(float(frame["ref_energy"]) / n_at)
            e_pred_pa_list.append(float(frame["pred_energy"]) / n_at)
            e_frame_indices.append(int(frame["frame_index"]))
            e_n_atoms.append(n_at)

        frame_records.append(
            {
                "frame": frame,
                "frame_index": int(frame["frame_index"]),
                "orig_frame_index": frame["orig_frame_index"],
                "n_atoms": int(frame["n_atoms"]),
                "force_mae": f_mae,
                "force_rmse": f_rmse,
                "force_maxae": f_maxae,
                "energy_abs_err": e_abs_err_pa,
                "uncertainty": frame["uncertainty"],
            }
        )

    f_ref_arr = np.concatenate(all_f_ref)
    f_pred_arr = np.concatenate(all_f_pred)
    force_metrics_ev = compute_regression_metrics(f_ref_arr, f_pred_arr)
    force_metrics_mev = {
        k: (v * 1000.0 if k in ("mae", "rmse", "std", "max_ae", "bias") else v)
        for k, v in force_metrics_ev.items()
    }

    # Write forces_parity.txt
    f_parity_lines = ["# F_ref_eV_A F_pred_eV_A abs_err_eV_A"]
    f_abs_all = np.abs(f_pred_arr - f_ref_arr)
    for fr, fp, fa in zip(f_ref_arr, f_pred_arr, f_abs_all):
        f_parity_lines.append(f"{fr:.8f} {fp:.8f} {fa:.8f}")
    forces_parity_path = out_dir / "forces_parity.txt"
    write_text_lf(forces_parity_path, "\n".join(f_parity_lines) + "\n")

    # Energy metrics & parity (only when eval_energy=True and both ref & pred energies exist)
    energy_metrics_ev: dict[str, float] | None = None
    energy_metrics_mev: dict[str, float] | None = None
    energy_shift_ev = 0.0
    e_ref_arr = np.array([], dtype=np.float64)
    e_pred_aligned_arr = np.array([], dtype=np.float64)
    energy_parity_path: Path | None = None

    if eval_energy and len(e_ref_pa_list) == len(frames) and len(e_ref_pa_list) > 0:
        e_ref_arr = np.asarray(e_ref_pa_list, dtype=np.float64)
        e_pred_raw_arr = np.asarray(e_pred_pa_list, dtype=np.float64)
        if energy_alignment == "mean_shift":
            energy_shift_ev = float(np.mean(e_pred_raw_arr - e_ref_arr))
            e_pred_aligned_arr = e_pred_raw_arr - energy_shift_ev
        else:
            e_pred_aligned_arr = e_pred_raw_arr

        energy_metrics_ev = compute_regression_metrics(e_ref_arr, e_pred_aligned_arr)
        energy_metrics_mev = {
            k: (v * 1000.0 if k in ("mae", "rmse", "std", "max_ae", "bias") else v)
            for k, v in energy_metrics_ev.items()
        }
        e_abs_pa = np.abs(e_pred_aligned_arr - e_ref_arr)
        for rec, e_err in zip(frame_records, e_abs_pa):
            rec["energy_abs_err"] = float(e_err)

        e_lines = [
            f"# energy_alignment={energy_alignment} energy_shift_eV_atom={energy_shift_ev:.10f}",
            "# frame_index n_atoms E_ref_eV_atom E_pred_eV_atom E_pred_aligned_eV_atom abs_err_eV_atom",
        ]
        for fi, na, er, ep, epa, ea in zip(
            e_frame_indices, e_n_atoms, e_ref_arr, e_pred_raw_arr, e_pred_aligned_arr, e_abs_pa
        ):
            e_lines.append(f"{fi} {na} {er:.8f} {ep:.8f} {epa:.8f} {ea:.8f}")
        energy_parity_path = out_dir / "energy_parity.txt"
        write_text_lf(energy_parity_path, "\n".join(e_lines) + "\n")

    # Write per_frame_errors.dat
    has_unc = all(rec["uncertainty"] is not None for rec in frame_records)
    pf_header = (
        "# frame_index orig_frame_index n_atoms force_mae_meV_A "
        "force_rmse_meV_A force_maxae_meV_A energy_abs_err_meV_atom"
    )
    if has_unc:
        pf_header += " uncertainty"
    pf_lines = [pf_header]
    for rec in frame_records:
        orig_str = str(rec["orig_frame_index"]) if rec["orig_frame_index"] is not None else "-1"
        e_str = (
            f"{rec['energy_abs_err'] * 1000.0:.6f}"
            if rec["energy_abs_err"] is not None
            else "NA"
        )
        line = (
            f"{rec['frame_index']} {orig_str} {rec['n_atoms']} "
            f"{rec['force_mae'] * 1000.0:.6f} "
            f"{rec['force_rmse'] * 1000.0:.6f} "
            f"{rec['force_maxae'] * 1000.0:.6f} "
            f"{e_str}"
        )
        if has_unc:
            line += f" {rec['uncertainty']:.8f}"
        pf_lines.append(line)
    per_frame_path = out_dir / per_frame_file
    write_text_lf(per_frame_path, "\n".join(pf_lines) + "\n")

    # Write worst_structures.extxyz
    sorted_records = sorted(frame_records, key=lambda r: r["force_mae"], reverse=True)
    worst_records = sorted_records[: max(0, int(n_worst))]
    worst_lines: list[str] = []
    for rec in worst_records:
        raw_lines = list(rec["frame"]["raw_lines"])
        c_line = _upsert_comment_kv(
            raw_lines[1], "mae_force_meV_A", f"{rec['force_mae'] * 1000.0:.4f}"
        )
        c_line = _upsert_comment_kv(
            c_line, "rmse_force_meV_A", f"{rec['force_rmse'] * 1000.0:.4f}"
        )
        worst_lines.append(raw_lines[0])
        worst_lines.append(c_line)
        worst_lines.extend(raw_lines[2:])
    worst_path = out_dir / worst_file
    write_text_lf(worst_path, "\n".join(worst_lines) + ("\n" if worst_lines else ""))

    # Conditional QBC calibration
    qbc_stats: dict[str, Any] | None = None
    qbc_dat_path: Path | None = None
    qbc_plot_path: Path | None = None
    if has_unc and len(frame_records) >= 2:
        unc_arr = np.asarray([rec["uncertainty"] for rec in frame_records], dtype=np.float64)
        fmae_arr = np.asarray([rec["force_mae"] for rec in frame_records], dtype=np.float64)
        fmax_arr = np.asarray([rec["force_maxae"] for rec in frame_records], dtype=np.float64)
        pearson_mae = pearson_corr(unc_arr, fmae_arr)
        spearman_mae = spearman_corr(unc_arr, fmae_arr)
        pearson_max = pearson_corr(unc_arr, fmax_arr)
        spearman_max = spearman_corr(unc_arr, fmax_arr)
        qbc_stats = {
            "pearson_mae": pearson_mae,
            "spearman_mae": spearman_mae,
            "pearson_maxae": pearson_max,
            "spearman_maxae": spearman_max,
        }
        qbc_lines = [
            f"# pearson_mae={pearson_mae:.6f} spearman_mae={spearman_mae:.6f} "
            f"pearson_maxae={pearson_max:.6f} spearman_maxae={spearman_max:.6f}",
            "# frame_index orig_frame_index uncertainty force_mae_eV_A force_rmse_eV_A force_maxae_eV_A",
        ]
        for rec in frame_records:
            orig_str = str(rec["orig_frame_index"]) if rec["orig_frame_index"] is not None else "-1"
            qbc_lines.append(
                f"{rec['frame_index']} {orig_str} {rec['uncertainty']:.8f} "
                f"{rec['force_mae']:.8f} {rec['force_rmse']:.8f} {rec['force_maxae']:.8f}"
            )
        qbc_dat_path = out_dir / qbc_file
        write_text_lf(qbc_dat_path, "\n".join(qbc_lines) + "\n")

    plt = _maybe_import_pyplot() if plot else None
    if plt is not None:
        _save_parity_plot(
            plt,
            f_ref_arr,
            f_pred_arr,
            "Reference Force [eV/Å]",
            "Predicted Force [eV/Å]",
            f"{label} — Forces Parity",
            out_dir / "forces_parity.png",
            metrics=force_metrics_mev,
            unit="meV/Å",
        )
        _save_hist_plot(
            plt,
            f_abs_all * 1000.0,
            r"$|F_{\mathrm{pred}} - F_{\mathrm{ref}}|$ [meV/Å]",
            f"{label} — Force Error Distribution",
            out_dir / "forces_error_hist.png",
            unit="meV/Å",
        )
        if energy_metrics_mev is not None and e_ref_arr.size > 0:
            _save_parity_plot(
                plt,
                e_ref_arr,
                e_pred_aligned_arr,
                "Reference Energy [eV/atom]",
                "Predicted Energy [eV/atom]",
                f"{label} — Energy Parity",
                out_dir / "energy_parity.png",
                metrics=energy_metrics_mev,
                unit="meV/atom",
                disable_offset=True,
            )
        if qbc_stats is not None:
            fig, ax = plt.subplots(figsize=(6.6, 5.4), dpi=300)
            unc_arr = np.asarray([rec["uncertainty"] for rec in frame_records], dtype=np.float64)
            fmae_mev = np.asarray(
                [rec["force_mae"] * 1000.0 for rec in frame_records], dtype=np.float64
            )
            ax.scatter(
                unc_arr,
                fmae_mev,
                s=22,
                alpha=0.78,
                color="#1f77b4",
                edgecolors="white",
                linewidths=0.3,
                label=f"Frames (N = {len(frame_records):,})",
            )
            ax.text(
                0.04,
                0.96,
                f"Pearson r  = {qbc_stats['pearson_mae']:.3f}\n"
                f"Spearman ρ = {qbc_stats['spearman_mae']:.3f}\n"
                f"N          = {len(frame_records):,}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cbd5e0", alpha=0.90),
            )
            ax.set_xlabel(r"QBC Uncertainty $\sigma$ [eV/Å]", fontsize=10)
            ax.set_ylabel("Per-Frame Force MAE [meV/Å]", fontsize=10)
            ax.set_title(f"{label} — QBC Calibration", fontsize=11)
            ax.legend(frameon=True, fontsize=8, loc="lower right")
            ax.grid(True, linestyle=":", alpha=0.25)
            fig.tight_layout()
            qbc_plot_path = out_dir / qbc_plot
            fig.savefig(qbc_plot_path, dpi=300, bbox_inches="tight")
            plt.close(fig)

    return {
        "label": label,
        "eval_xyz": str(eval_xyz),
        "model_dir": str(out_dir),
        "n_frames": len(frames),
        "eval_energy": bool(eval_energy and energy_metrics_mev is not None),
        "energy_alignment": energy_alignment,
        "energy_shift_eV_atom": energy_shift_ev,
        "force_metrics_eV_A": force_metrics_ev,
        "force_metrics_meV_A": force_metrics_mev,
        "energy_metrics_eV_atom": energy_metrics_ev,
        "energy_metrics_meV_atom": energy_metrics_mev,
        "qbc_calibration": qbc_stats,
        "forces_parity_file": str(forces_parity_path),
        "energy_parity_file": str(energy_parity_path) if energy_parity_path else None,
        "per_frame_file": str(per_frame_path),
        "worst_file": str(worst_path),
        "qbc_file": str(qbc_dat_path) if qbc_dat_path else None,
        "qbc_plot": str(qbc_plot_path) if qbc_plot_path else None,
        "_f_ref": f_ref_arr,
        "_f_pred": f_pred_arr,
        "_e_ref": e_ref_arr,
        "_e_pred": e_pred_aligned_arr,
    }


def _format_summary_report(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Label':<22} {'Frames':>6} "
        f"{'F_MAE[meV/A]':>13} {'F_RMSE[meV/A]':>14} {'F_MaxAE':>11} {'F_R2':>8} "
        f"{'E_MAE[meV/at]':>14} {'E_RMSE[meV/at]':>15} {'E_Shift[eV/at]':>15} "
        f"{'QBC_r':>8} {'QBC_rho':>8}"
    )
    sep = "-" * len(header)
    lines = [
        "# LEYLA mae_eval Error Summary",
        sep,
        header,
        sep,
    ]
    for res in results:
        fm = res["force_metrics_meV_A"]
        em = res["energy_metrics_meV_atom"]
        qbc = res["qbc_calibration"]
        e_mae = f"{em['mae']:.4f}" if em else "N/A"
        e_rmse = f"{em['rmse']:.4f}" if em else "N/A"
        e_shift = f"{res['energy_shift_eV_atom']:.6f}" if em else "N/A"
        q_r = f"{qbc['pearson_mae']:.4f}" if qbc else "N/A"
        q_rho = f"{qbc['spearman_mae']:.4f}" if qbc else "N/A"
        lines.append(
            f"{res['label']:<22} {res['n_frames']:>6d} "
            f"{fm['mae']:>13.4f} {fm['rmse']:>14.4f} {fm['max_ae']:>11.4f} {fm['r2']:>8.5f} "
            f"{e_mae:>14} {e_rmse:>15} {e_shift:>15} "
            f"{q_r:>8} {q_rho:>8}"
        )
    lines.append(sep)
    return "\n".join(lines) + "\n"


def run_mae_analysis(
    model_eval_entries: list[dict[str, Any]],
    work_dir: str | Path,
    analysis_cfg: dict[str, Any] | None = None,
    global_eval_energy: bool = True,
) -> dict[str, Any]:
    """Run full statistical evaluation and optional combined plotting across one or more models."""
    out_dir = ensure_dir(work_dir)
    acfg = analysis_cfg or {}
    energy_alignment = str(acfg.get("energy_alignment", "mean_shift"))
    n_worst = int(acfg.get("n_worst", 10))
    summary_file = str(acfg.get("summary_file", "errors_summary.txt"))
    worst_file = str(acfg.get("worst_file", "worst_structures.extxyz"))
    per_frame_file = str(acfg.get("per_frame_file", "per_frame_errors.dat"))
    qbc_file = str(acfg.get("qbc_file", "qbc_calibration.dat"))
    qbc_plot = str(acfg.get("qbc_plot", "qbc_calibration.png"))
    plot = bool(acfg.get("plot", True))

    results: list[dict[str, Any]] = []
    for entry in model_eval_entries:
        label = str(entry["label"])
        eval_xyz = Path(entry["eval_xyz"])
        eval_energy = bool(entry.get("eval_energy", global_eval_energy))
        model_dir = Path(entry.get("model_dir") or (out_dir / sanitize_label(label)))
        res = evaluate_model_predictions(
            label=label,
            eval_xyz=eval_xyz,
            model_dir=model_dir,
            eval_energy=eval_energy,
            energy_alignment=energy_alignment,
            n_worst=n_worst,
            worst_file=worst_file,
            per_frame_file=per_frame_file,
            qbc_file=qbc_file,
            qbc_plot=qbc_plot,
            plot=plot,
        )
        results.append(res)

    summary_text = _format_summary_report(results)
    summary_path = out_dir / summary_file
    write_text_lf(summary_path, summary_text)
    log(f"Saved MAE/RMSE summary report to {summary_path}")

    plt = _maybe_import_pyplot() if plot else None
    combined_plots: list[str] = []
    if plt is not None and results:
        fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=300)
        lo_all, hi_all = float("inf"), float("-inf")
        for res in results:
            fr, fp = res["_f_ref"], res["_f_pred"]
            fm = res["force_metrics_meV_A"]
            ax.scatter(
                fr,
                fp,
                s=10,
                alpha=0.48,
                label=f"{res['label']} (N = {fr.size:,}, MAE = {fm['mae']:.2f} meV/Å, R² = {fm['r2']:.4f})",
            )
            lo_all = min(lo_all, float(np.min(fr)), float(np.min(fp)))
            hi_all = max(hi_all, float(np.max(fr)), float(np.max(fp)))
        pad_f = 0.03 * (hi_all - lo_all) if hi_all > lo_all else 0.5
        ax.plot([lo_all - pad_f, hi_all + pad_f], [lo_all - pad_f, hi_all + pad_f], "k--", linewidth=1.2, label="Parity (y = x)")
        ax.set_xlabel("Reference Force [eV/Å]", fontsize=10)
        ax.set_ylabel("Predicted Force [eV/Å]", fontsize=10)
        ax.set_title("Combined Forces Parity", fontsize=11)
        ax.legend(frameon=True, fontsize=8, loc="best")
        ax.grid(True, linestyle=":", alpha=0.25)
        fig.tight_layout()
        p_fp = out_dir / "combined_forces_parity.png"
        fig.savefig(p_fp, dpi=300, bbox_inches="tight")
        plt.close(fig)
        combined_plots.append(str(p_fp))

        fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=300)
        for res in results:
            err_mev = np.abs(res["_f_pred"] - res["_f_ref"]) * 1000.0
            bins = min(60, max(10, int(np.sqrt(err_mev.size))))
            ax.hist(
                err_mev,
                bins=bins,
                alpha=0.50,
                density=True,
                edgecolor="white",
                linewidth=0.25,
                label=f"{res['label']} (N = {err_mev.size:,})",
            )
        ax.set_xlabel(r"$|F_{\mathrm{pred}} - F_{\mathrm{ref}}|$ [meV/Å]", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.set_title("Combined Force Error Distribution", fontsize=11)
        ax.legend(frameon=True, fontsize=8, loc="best")
        ax.grid(True, linestyle=":", alpha=0.25)
        fig.tight_layout()
        p_hist = out_dir / "combined_forces_error_hist.png"
        fig.savefig(p_hist, dpi=300, bbox_inches="tight")
        plt.close(fig)
        combined_plots.append(str(p_hist))

        e_results = [r for r in results if r["eval_energy"] and r["_e_ref"].size > 0]
        if e_results:
            fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=300)
            elo, ehi = float("inf"), float("-inf")
            for res in e_results:
                er, ep = res["_e_ref"], res["_e_pred"]
                em = res["energy_metrics_meV_atom"]
                ax.scatter(
                    er,
                    ep,
                    s=16,
                    alpha=0.58,
                    label=f"{res['label']} (N = {er.size:,}, MAE = {em['mae']:.2f} meV/atom, R² = {em['r2']:.4f})",
                )
                elo = min(elo, float(np.min(er)), float(np.min(ep)))
                ehi = max(ehi, float(np.max(er)), float(np.max(ep)))
            pad_e = 0.03 * (ehi - elo) if ehi > elo else 0.5
            ax.plot([elo - pad_e, ehi + pad_e], [elo - pad_e, ehi + pad_e], "k--", linewidth=1.2, label="Parity (y = x)")
            _disable_offset(ax, "both")
            ax.set_xlabel("Reference Energy [eV/atom]", fontsize=10)
            ax.set_ylabel("Predicted Energy [eV/atom]", fontsize=10)
            ax.set_title("Combined Energy Parity", fontsize=11)
            ax.legend(frameon=True, fontsize=8, loc="best")
            ax.grid(True, linestyle=":", alpha=0.25)
            fig.tight_layout()
            p_ep = out_dir / "combined_energy_parity.png"
            fig.savefig(p_ep, dpi=300, bbox_inches="tight")
            plt.close(fig)
            combined_plots.append(str(p_ep))

    serializable_results = []
    for res in results:
        clean = {k: v for k, v in res.items() if not k.startswith("_")}
        serializable_results.append(clean)

    return {
        "summary_file": str(summary_path),
        "summary_text": summary_text,
        "models": serializable_results,
        "combined_plots": combined_plots,
    }
