"""Headless Matplotlib (Agg) plotting, .dat export, and standalone replot script generator for colvar_viz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from leyla.core.colvar import sanitize_cv_key
from leyla.core.utils import ensure_dir, log, to_posix_path, write_text_lf


def _maybe_import_pyplot() -> Any | None:
    """Import matplotlib in strict headless Agg mode; warn and return None if unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def resolve_plot_pairs(
    n_dims: int,
    plot_pairs: Sequence[Sequence[int]] | None = None,
) -> list[tuple[int, ...]]:
    """Resolve 1D axis or ordered 2D axis pairs for plotting."""
    if n_dims < 1:
        raise ValueError(f"n_dims must be >= 1, got {n_dims}.")
    if n_dims == 1:
        if plot_pairs:
            for pair in plot_pairs:
                if list(pair) != [0]:
                    raise ValueError(
                        f"For 1D CV data only [0] is valid in plot_pairs, got {pair!r}."
                    )
        return [(0,)]

    if plot_pairs is None:
        return [(i, j) for i in range(n_dims) for j in range(i + 1, n_dims)]

    resolved: list[tuple[int, ...]] = []
    for pair in plot_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Each entry in plot_pairs must be a 2-element list, got {pair!r}.")
        i, j = pair[0], pair[1]
        if (
            isinstance(i, bool)
            or isinstance(j, bool)
            or not isinstance(i, int)
            or not isinstance(j, int)
        ):
            raise ValueError(f"plot_pairs entries must be integers, got {pair!r}.")
        if not (0 <= i < n_dims and 0 <= j < n_dims) or i == j:
            raise ValueError(
                f"plot_pairs entry [{i}, {j}] is invalid for {n_dims} CV dimension(s)."
            )
        resolved.append((i, j))
    if not resolved:
        raise ValueError("plot_pairs cannot be empty.")
    return resolved


def _write_dat_table(
    path: Path,
    header_comments: Sequence[str],
    columns: Sequence[str],
    rows: list[list[Any]],
) -> Path:
    """Write a clean whitespace-delimited .dat file with LF line endings."""
    lines = [f"# {line}" for line in header_comments]
    lines.append("# " + " ".join(columns))
    for row in rows:
        formatted = []
        for val in row:
            if isinstance(val, (int, np.integer)):
                formatted.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                formatted.append("NaN" if not np.isfinite(val) else f"{float(val):.8f}")
            else:
                formatted.append(str(val))
        lines.append(" ".join(formatted))
    return write_text_lf(path, "\n".join(lines) + "\n")


def _export_all_dat_files(
    data_dir: Path,
    *,
    cv_labels: list[str],
    bg_indices: np.ndarray,
    bg_cv: np.ndarray,
    qbc_layer: dict[str, Any] | None,
    soap_layer: dict[str, Any] | None,
    cp2k_layer: dict[str, Any] | None,
    skipped_layer: dict[str, Any] | None,
    mae_layer: dict[str, Any] | None,
    old_layer: dict[str, Any] | None,
    new_layer: dict[str, Any] | None,
) -> dict[str, str]:
    """Export all available layer tables to `<work_dir>/data/*.dat`."""
    ensure_dir(data_dir)
    safe_labels = [sanitize_cv_key(lbl) for lbl in cv_labels]
    dat_paths: dict[str, str] = {}

    bg_rows = [
        [int(idx), *[float(v) for v in row]]
        for idx, row in zip(bg_indices.tolist(), bg_cv.tolist())
    ]
    p_bg = _write_dat_table(
        data_dir / "01_cv_background.dat",
        ["COLVAR MD background trajectory points"],
        ["orig_row_idx", *safe_labels],
        bg_rows,
    )
    dat_paths["background"] = to_posix_path(p_bg)

    if qbc_layer is not None and len(qbc_layer["cv_values"]) > 0:
        q_rows = [
            [int(idx), *[float(v) for v in row], float(unc)]
            for idx, row, unc in zip(
                qbc_layer["orig_indices"].tolist(),
                qbc_layer["cv_values"].tolist(),
                qbc_layer["values"].tolist(),
            )
        ]
        p_qbc = _write_dat_table(
            data_dir / "02_cv_qbc_uncertainty.dat",
            ["QBC frame predictions mapped to COLVAR"],
            ["orig_frame_index", *safe_labels, "uncertainty"],
            q_rows,
        )
        dat_paths["qbc_uncertainty"] = to_posix_path(p_qbc)

    for key, fname, desc, layer in (
        ("soap", "03_soap.dat", "SOAP-selected frames", soap_layer),
        ("cp2k_converged", "03_cp2k_converged.dat", "CP2K converged frames", cp2k_layer),
        ("skipped_outliers", "03_skipped_outliers.dat", "Skipped CP2K / outlier frames", skipped_layer),
    ):
        if layer is not None and len(layer["cv_values"]) > 0:
            rows = [
                [int(idx), *[float(v) for v in row]]
                for idx, row in zip(layer["orig_indices"].tolist(), layer["cv_values"].tolist())
            ]
            p_out = _write_dat_table(
                data_dir / fname,
                [desc],
                ["orig_frame_index", *safe_labels],
                rows,
            )
            dat_paths[key] = to_posix_path(p_out)

    if mae_layer is not None and len(mae_layer["cv_values"]) > 0:
        m_rows = [
            [int(idx), *[float(v) for v in row], float(fmae), float(eerr)]
            for idx, row, fmae, eerr in zip(
                mae_layer["orig_indices"].tolist(),
                mae_layer["cv_values"].tolist(),
                mae_layer["values"].tolist(),
                mae_layer["energy_errors"].tolist(),
            )
        ]
        p_mae = _write_dat_table(
            data_dir / "04_cv_mae_errors.dat",
            ["MAE evaluation frames mapped to COLVAR"],
            ["orig_frame_index", *safe_labels, "force_mae_meV_A", "energy_abs_err_meV_atom"],
            m_rows,
        )
        dat_paths["mae_errors"] = to_posix_path(p_mae)

    for key, fname, desc, layer in (
        ("dataset_old", "05_dataset_old.dat", "Previous training dataset CV coordinates", old_layer),
        ("dataset_new", "05_dataset_new.dat", "New active-learning dataset CV coordinates", new_layer),
    ):
        if layer is not None and len(layer["cv_values"]) > 0:
            rows = [
                [int(idx), *[float(v) for v in row]]
                for idx, row in zip(layer["orig_indices"].tolist(), layer["cv_values"].tolist())
            ]
            p_ds = _write_dat_table(
                data_dir / fname,
                [desc],
                ["orig_frame_index", *safe_labels],
                rows,
            )
            dat_paths[key] = to_posix_path(p_ds)

    return dat_paths


def _gaussian_kde_1d(values: np.ndarray, grid_x: np.ndarray) -> np.ndarray:
    """Evaluate a smooth 1D Gaussian KDE in pure NumPy using Silverman bandwidth."""
    vals = np.asarray(values, dtype=np.float64)
    n = vals.size
    if n == 0:
        return np.zeros_like(grid_x)
    std = float(np.std(vals))
    span = float(np.max(grid_x) - np.min(grid_x))
    bw = 1.06 * std * (n ** (-1.0 / 5.0)) if std > 1e-12 else max(span * 0.05, 1e-3)
    bw = max(bw, 1e-6)
    diff = (grid_x[:, np.newaxis] - vals[np.newaxis, :]) / bw
    dens = np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (bw * np.sqrt(2.0 * np.pi))
    return dens


def resolve_viz_bins(
    n_bins: int,
    viz_bins: int | None = None,
    grid_spacing: Sequence[float] | None = None,
) -> int:
    """Resolve visual background histogram resolution decoupled from coverage `n_bins`."""
    if viz_bins is not None:
        return int(viz_bins)
    if grid_spacing is None:
        return max(int(n_bins) * 2, 80)
    return max(int(n_bins), 40)


def compute_padded_bounds(
    values: np.ndarray,
    explicit_bounds: Sequence[Sequence[float]] | None = None,
    pad_frac: float = 0.04,
) -> list[tuple[float, float]]:
    """Compute axis bounds, applying padding when `explicit_bounds` is None."""
    arr = np.atleast_2d(np.asarray(values, dtype=np.float64))
    n_dims = arr.shape[1]
    if explicit_bounds is not None:
        return [(float(lo), float(hi)) for lo, hi in explicit_bounds]

    padded: list[tuple[float, float]] = []
    for d in range(n_dims):
        lo = float(np.min(arr[:, d]))
        hi = float(np.max(arr[:, d]))
        span = hi - lo
        if span <= 0.0:
            padded.append((lo - 0.5, hi + 0.5))
        else:
            pad = pad_frac * span
            padded.append((lo - pad, hi + pad))
    return padded


def _smooth_2d_gaussian(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """Lightweight pure-NumPy 2D separable Gaussian smoothing ([0.25, 0.5, 0.25])."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[0] < 3 or out.shape[1] < 3:
        return out
    for _ in range(max(0, passes)):
        px = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = 0.25 * px[:, :-2] + 0.5 * px[:, 1:-1] + 0.25 * px[:, 2:]
        py = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = 0.25 * py[:-2, :] + 0.5 * py[1:-1, :] + 0.25 * py[2:, :]
    return out


def _plot_filename(base: str, pair: tuple[int, ...], multi_pair: bool) -> str:
    if not multi_pair:
        return f"{base}.png"
    suffix = "_".join(f"cv{idx}" for idx in pair)
    return f"{base}_{suffix}.png"


def _render_background_layer(
    plt: Any,
    fig: Any,
    ax: Any,
    bg_cv: np.ndarray,
    pair: tuple[int, ...],
    viz_bins: int,
    bounds: list[tuple[float, float]] | None,
    *,
    colorful: bool = False,
    cmap_name: str = "Greys",
) -> None:
    if len(pair) == 1:
        i = pair[0]
        x = bg_cv[:, i]
        rng = bounds[i] if bounds else (float(np.min(x)), float(np.max(x)))
        if rng[0] == rng[1]:
            rng = (rng[0] - 0.5, rng[1] + 0.5)
        bar_color = "#2b8cbe" if colorful else "#cfd8dc"
        ax.hist(
            x,
            bins=viz_bins,
            range=rng,
            density=True,
            color=bar_color,
            alpha=0.72,
            label="MD background",
        )
        gx = np.linspace(rng[0], rng[1], 240)
        kde = _gaussian_kde_1d(x, gx)
        ax.plot(gx, kde, color="#084081" if colorful else "#37474f", linewidth=1.6, label="KDE")
        ax.set_xlim(rng[0], rng[1])
        return

    from matplotlib.colors import LogNorm

    i, j = pair
    x = bg_cv[:, i]
    y = bg_cv[:, j]
    rx = bounds[i] if bounds else (float(np.min(x)), float(np.max(x)))
    ry = bounds[j] if bounds else (float(np.min(y)), float(np.max(y)))
    if rx[0] == rx[1]:
        rx = (rx[0] - 0.5, rx[1] + 0.5)
    if ry[0] == ry[1]:
        ry = (ry[0] - 0.5, ry[1] + 0.5)

    counts, xedges, yedges = np.histogram2d(
        x, y, bins=viz_bins, range=[list(rx), list(ry)]
    )
    h_t = counts.T
    masked = np.ma.masked_where(h_t <= 0.0, h_t)
    extent = [float(xedges[0]), float(xedges[-1]), float(yedges[0]), float(yedges[-1])]
    cmap_obj = plt.get_cmap(cmap_name).copy()
    cmap_obj.set_bad("white")

    if colorful:
        vmax = float(np.max(h_t)) if h_t.size else 1.0
        norm_vmax = vmax if vmax > 1.0 else 10.0
        im = ax.imshow(
            masked,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap_obj,
            norm=LogNorm(vmin=1.0, vmax=norm_vmax),
            interpolation="nearest",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Frame count (log scale)")
        if vmax >= 2.0:
            smooth_log = _smooth_2d_gaussian(np.log10(h_t + 1.0), passes=2)
            s_max = float(np.max(smooth_log))
            if s_max > 0.0:
                x_centers = 0.5 * (xedges[:-1] + xedges[1:])
                y_centers = 0.5 * (yedges[:-1] + yedges[1:])
                levels = np.linspace(0.15 * s_max, 0.90 * s_max, 6)
                ax.contour(
                    x_centers,
                    y_centers,
                    smooth_log,
                    levels=levels,
                    colors="white",
                    linewidths=0.6,
                    alpha=0.55,
                )
    else:
        ax.imshow(
            np.ma.masked_where(h_t <= 0.0, np.log1p(h_t)),
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap_obj,
            alpha=0.55,
            interpolation="nearest",
        )
    ax.set_xlim(rx[0], rx[1])
    ax.set_ylim(ry[0], ry[1])


def _render_figure_pair(
    plt: Any,
    *,
    bg_cv: np.ndarray,
    cv_labels: list[str],
    pair: tuple[int, ...],
    viz_bins: int,
    bounds: list[tuple[float, float]] | None,
    title: str,
    out_path: Path,
    colorful_bg: bool = False,
    scalar_overlay: tuple[Any, ...] | None = None,
    categorical_overlays: Sequence[tuple[np.ndarray, str, str, str, float]] = (),
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=180)
    _render_background_layer(
        plt,
        fig,
        ax,
        bg_cv,
        pair,
        viz_bins,
        bounds,
        colorful=colorful_bg,
        cmap_name="viridis" if colorful_bg else "Greys",
    )

    has_scalar_legend = False
    if len(pair) == 1:
        dim = pair[0]
        ax.set_xlabel(cv_labels[dim])
        ax.set_ylabel("Density")
        if scalar_overlay is not None:
            pts, vals, cbar_lbl, cmap = scalar_overlay[:4]
            sc_lbl = scalar_overlay[4] if len(scalar_overlay) >= 5 else None
            if len(pts) > 0:
                y_zeros = np.full(len(pts), 0.02, dtype=np.float64)
                sc_kwargs: dict[str, Any] = {
                    "c": vals,
                    "cmap": cmap,
                    "s": 28,
                    "edgecolors": "black",
                    "linewidths": 0.3,
                    "zorder": 4,
                }
                if sc_lbl:
                    sc_kwargs["label"] = f"{sc_lbl} (N = {len(pts):,})"
                    has_scalar_legend = True
                sc = ax.scatter(pts[:, dim], y_zeros, **sc_kwargs)
                cbar = fig.colorbar(sc, ax=ax)
                cbar.set_label(cbar_lbl)
        for idx_cat, (pts, label, color, marker, size) in enumerate(categorical_overlays):
            if len(pts) > 0:
                y_lvl = np.full(len(pts), 0.04 * (idx_cat + 1), dtype=np.float64)
                ax.scatter(
                    pts[:, dim],
                    y_lvl,
                    c=color,
                    marker=marker,
                    s=size,
                    label=f"{label} (N = {len(pts):,})",
                    alpha=0.88,
                    zorder=4 + idx_cat,
                )
    else:
        i, j = pair
        ax.set_xlabel(cv_labels[i])
        ax.set_ylabel(cv_labels[j])
        if scalar_overlay is not None:
            pts, vals, cbar_lbl, cmap = scalar_overlay[:4]
            sc_lbl = scalar_overlay[4] if len(scalar_overlay) >= 5 else None
            if len(pts) > 0:
                sc_kwargs = {
                    "c": vals,
                    "cmap": cmap,
                    "s": 26,
                    "edgecolors": "black",
                    "linewidths": 0.25,
                    "zorder": 4,
                }
                if sc_lbl:
                    sc_kwargs["label"] = f"{sc_lbl} (N = {len(pts):,})"
                    has_scalar_legend = True
                sc = ax.scatter(pts[:, i], pts[:, j], **sc_kwargs)
                cbar = fig.colorbar(sc, ax=ax)
                cbar.set_label(cbar_lbl)
        for idx_cat, (pts, label, color, marker, size) in enumerate(categorical_overlays):
            if len(pts) > 0:
                ax.scatter(
                    pts[:, i],
                    pts[:, j],
                    c=color,
                    marker=marker,
                    s=size,
                    edgecolors="black",
                    linewidths=0.25,
                    label=f"{label} (N = {len(pts):,})",
                    alpha=0.9,
                    zorder=4 + idx_cat,
                )

    ax.set_title(title)
    if len(pair) == 1 or categorical_overlays or has_scalar_legend:
        ax.legend(frameon=True, loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_replot_script(work_dir: Path, metadata: dict[str, Any]) -> Path:
    """Write standalone `replot_colvar.py` in COLVAR_VIZ with zero LEYLA imports."""
    meta_json = json.dumps(metadata, indent=2)
    eff_viz_bins = int(metadata.get("viz_bins", resolve_viz_bins(int(metadata.get("n_bins", 40)))))
    plot_bounds_json = json.dumps(metadata.get("plot_bounds"))
    script = f'''#!/usr/bin/env python3
"""Standalone COLVAR re-plotting script generated by LEYLA V2 (no LEYLA dependency)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np

# User-editable plot styling defaults
DPI = 180
FIGSIZE = (7.2, 5.6)
BG_CMAP = "viridis"
OVERLAY_BG_CMAP = "Greys"
SCATTER_CMAP = "viridis"
FONT_SIZE = 11
PAD_FRAC = 0.04
N_BINS = {int(metadata.get("n_bins", 40))}
VIZ_BINS = {eff_viz_bins}
PLOT_BOUNDS = {plot_bounds_json}
CV_LABELS = {json.dumps(metadata.get("cv_labels", []))}
PLOT_PAIRS = {json.dumps(metadata.get("plot_pairs", [[0, 1]]))}
METADATA = {meta_json}


def _load_dat(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    arr = np.loadtxt(path, comments="#")
    if arr.size == 0:
        return None
    return np.atleast_2d(arr)


def _pair_suffix(pair: list[int], multi: bool) -> str:
    if not multi:
        return ""
    return "_" + "_".join(f"cv{{i}}" for i in pair)


def _smooth_2d_gaussian(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[0] < 3 or out.shape[1] < 3:
        return out
    for _ in range(max(0, passes)):
        px = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = 0.25 * px[:, :-2] + 0.5 * px[:, 1:-1] + 0.25 * px[:, 2:]
        py = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = 0.25 * py[:-2, :] + 0.5 * py[1:-1, :] + 0.25 * py[2:, :]
    return out


def _compute_bounds(bg_cv: np.ndarray, explicit_bounds=None, pad_frac: float = PAD_FRAC):
    if explicit_bounds is not None:
        return [(float(lo), float(hi)) for lo, hi in explicit_bounds]
    bounds = []
    for d in range(bg_cv.shape[1]):
        lo = float(np.min(bg_cv[:, d]))
        hi = float(np.max(bg_cv[:, d]))
        span = hi - lo
        if span <= 0.0:
            bounds.append((lo - 0.5, hi + 0.5))
        else:
            pad = pad_frac * span
            bounds.append((lo - pad, hi + pad))
    return bounds


def _plot_bg(
    fig,
    ax,
    bg_cv: np.ndarray,
    pair: list[int],
    viz_bins: int,
    bounds,
    cmap_name: str,
    colorful: bool = False,
) -> None:
    if len(pair) == 1:
        i = pair[0]
        rng = bounds[i]
        ax.hist(
            bg_cv[:, i],
            bins=viz_bins,
            range=rng,
            density=True,
            color="#2b8cbe" if colorful else "#cfd8dc",
            alpha=0.75,
            label="MD background",
        )
        ax.set_xlim(rng[0], rng[1])
        ax.set_xlabel(CV_LABELS[i])
        ax.set_ylabel("Density")
        return
    i, j = pair
    rx, ry = bounds[i], bounds[j]
    counts, xedges, yedges = np.histogram2d(
        bg_cv[:, i], bg_cv[:, j], bins=viz_bins, range=[list(rx), list(ry)]
    )
    h_t = counts.T
    extent = [float(xedges[0]), float(xedges[-1]), float(yedges[0]), float(yedges[-1])]
    cmap_obj = plt.get_cmap(cmap_name).copy()
    cmap_obj.set_bad("white")
    if colorful:
        vmax = float(np.max(h_t)) if h_t.size else 1.0
        norm_vmax = vmax if vmax > 1.0 else 10.0
        im = ax.imshow(
            np.ma.masked_where(h_t <= 0.0, h_t),
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap_obj,
            norm=LogNorm(vmin=1.0, vmax=norm_vmax),
            interpolation="nearest",
        )
        fig.colorbar(im, ax=ax).set_label("Frame count (log scale)")
        if vmax >= 2.0:
            smooth_log = _smooth_2d_gaussian(np.log10(h_t + 1.0), passes=2)
            s_max = float(np.max(smooth_log))
            if s_max > 0.0:
                x_centers = 0.5 * (xedges[:-1] + xedges[1:])
                y_centers = 0.5 * (yedges[:-1] + yedges[1:])
                levels = np.linspace(0.15 * s_max, 0.90 * s_max, 6)
                ax.contour(
                    x_centers,
                    y_centers,
                    smooth_log,
                    levels=levels,
                    colors="white",
                    linewidths=0.6,
                    alpha=0.55,
                )
    else:
        ax.imshow(
            np.ma.masked_where(h_t <= 0.0, np.log1p(h_t)),
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap_obj,
            alpha=0.55,
            interpolation="nearest",
        )
    ax.set_xlim(rx[0], rx[1])
    ax.set_ylim(ry[0], ry[1])
    ax.set_xlabel(CV_LABELS[i])
    ax.set_ylabel(CV_LABELS[j])


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate COLVAR plots from data/*.dat.")
    parser.add_argument("--data-dir", default="data", help="Directory containing .dat files")
    parser.add_argument("--out-dir", default=".", help="Output directory for PNG plots")
    parser.add_argument("--dpi", type=int, default=DPI, help="Output DPI")
    parser.add_argument("--cmap", default=SCATTER_CMAP, help="Colormap for continuous overlays")
    parser.add_argument("--bg-cmap", default=BG_CMAP, help="Colormap for 01_cv_background density")
    parser.add_argument("--overlay-bg-cmap", default=OVERLAY_BG_CMAP, help="Colormap for 02..05 background layer")
    parser.add_argument("--fontsize", type=int, default=FONT_SIZE, help="Base Matplotlib font size")
    parser.add_argument("--bins", type=int, default=N_BINS, help="Legacy coverage histogram bins per axis")
    parser.add_argument("--viz-bins", type=int, default=None, help="Visual histogram resolution (default: VIZ_BINS)")
    args = parser.parse_args()

    plt.rcParams.update({{"font.size": args.fontsize}})
    viz_bins = args.viz_bins if args.viz_bins is not None else VIZ_BINS
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bg_arr = _load_dat(data_dir / "01_cv_background.dat")
    if bg_arr is None:
        raise FileNotFoundError(f"Missing background table: {{data_dir / '01_cv_background.dat'}}")
    n_dims = len(CV_LABELS)
    bg_cv = bg_arr[:, 1 : 1 + n_dims]
    bounds = _compute_bounds(bg_cv, explicit_bounds=PLOT_BOUNDS, pad_frac=PAD_FRAC)
    multi = len(PLOT_PAIRS) > 1

    qbc_arr = _load_dat(data_dir / "02_cv_qbc_uncertainty.dat")
    soap_arr = _load_dat(data_dir / "03_soap.dat")
    cp2k_arr = _load_dat(data_dir / "03_cp2k_converged.dat")
    skip_arr = _load_dat(data_dir / "03_skipped_outliers.dat")
    mae_arr = _load_dat(data_dir / "04_cv_mae_errors.dat")
    old_arr = _load_dat(data_dir / "05_dataset_old.dat")
    new_arr = _load_dat(data_dir / "05_dataset_new.dat")

    for pair in PLOT_PAIRS:
        sfx = _pair_suffix(pair, multi)
        fig, ax = plt.subplots(figsize=FIGSIZE, dpi=args.dpi)
        _plot_bg(fig, ax, bg_cv, pair, viz_bins, bounds, args.bg_cmap, colorful=True)
        ax.set_title(f"MD Trajectory CV Distribution (N = {{len(bg_cv):,}})")
        ax.grid(True, linestyle=":", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / f"01_cv_background{{sfx}}.png")
        plt.close(fig)

        if qbc_arr is not None:
            fig, ax = plt.subplots(figsize=FIGSIZE, dpi=args.dpi)
            _plot_bg(fig, ax, bg_cv, pair, viz_bins, bounds, args.overlay_bg_cmap, colorful=False)
            vals = qbc_arr[:, 1 + n_dims]
            qbc_lbl = f"QBC frames (N = {{len(vals):,}})"
            if len(pair) == 2:
                sc = ax.scatter(qbc_arr[:, 1 + pair[0]], qbc_arr[:, 1 + pair[1]], c=vals, cmap=args.cmap, s=26, label=qbc_lbl)
                fig.colorbar(sc, ax=ax).set_label("Uncertainty sigma")
            else:
                sc = ax.scatter(qbc_arr[:, 1 + pair[0]], np.full(len(vals), 0.02), c=vals, cmap=args.cmap, s=26, label=qbc_lbl)
                fig.colorbar(sc, ax=ax).set_label("Uncertainty sigma")
            ax.legend(frameon=True, loc="best")
            ax.set_title("QBC Uncertainty over CV Space")
            ax.grid(True, linestyle=":", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / f"02_cv_qbc_uncertainty{{sfx}}.png")
            plt.close(fig)

        if any(x is not None for x in (soap_arr, cp2k_arr, skip_arr)):
            fig, ax = plt.subplots(figsize=FIGSIZE, dpi=args.dpi)
            _plot_bg(fig, ax, bg_cv, pair, viz_bins, bounds, args.overlay_bg_cmap, colorful=False)
            for arr, lbl, col, mrk in (
                (soap_arr, "SOAP selected", "#1f77b4", "o"),
                (cp2k_arr, "CP2K converged", "#2ca02c", "^"),
                (skip_arr, "Skipped / Outlier", "#d62728", "x"),
            ):
                if arr is not None and len(pair) == 2:
                    ax.scatter(
                        arr[:, 1 + pair[0]],
                        arr[:, 1 + pair[1]],
                        c=col,
                        marker=mrk,
                        s=28,
                        label=f"{{lbl}} (N = {{len(arr):,}})",
                    )
            ax.legend(frameon=True, loc="best")
            ax.set_title("Active-Learning Selection Pipeline")
            ax.grid(True, linestyle=":", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / f"03_cv_selection_pipeline{{sfx}}.png")
            plt.close(fig)

        if mae_arr is not None:
            fig, ax = plt.subplots(figsize=FIGSIZE, dpi=args.dpi)
            _plot_bg(fig, ax, bg_cv, pair, viz_bins, bounds, args.overlay_bg_cmap, colorful=False)
            vals = mae_arr[:, 1 + n_dims]
            if len(pair) == 2:
                sc = ax.scatter(
                    mae_arr[:, 1 + pair[0]],
                    mae_arr[:, 1 + pair[1]],
                    c=vals,
                    cmap=args.cmap,
                    s=30,
                    label=f"MAE frames (N = {{len(vals):,}})",
                )
                fig.colorbar(sc, ax=ax).set_label("Force MAE [meV/A]")
                ax.legend(frameon=True, loc="best")
            ax.set_title("DFT Force MAE over CV Space")
            ax.grid(True, linestyle=":", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / f"04_cv_mae_errors{{sfx}}.png")
            plt.close(fig)

        if any(x is not None for x in (old_arr, new_arr)):
            fig, ax = plt.subplots(figsize=FIGSIZE, dpi=args.dpi)
            _plot_bg(fig, ax, bg_cv, pair, viz_bins, bounds, args.overlay_bg_cmap, colorful=False)
            for arr, lbl, col, mrk in (
                (old_arr, "Previous dataset", "#7f7f7f", "s"),
                (new_arr, "New dataset", "#ff7f0e", "o"),
            ):
                if arr is not None and len(pair) == 2:
                    ax.scatter(
                        arr[:, 1 + pair[0]],
                        arr[:, 1 + pair[1]],
                        c=col,
                        marker=mrk,
                        s=28,
                        label=f"{{lbl}} (N = {{len(arr):,}})",
                    )
            ax.legend(frameon=True, loc="best")
            ax.set_title("Dataset Coverage: Old vs New")
            ax.grid(True, linestyle=":", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / f"05_cv_dataset_overall{{sfx}}.png")
            plt.close(fig)


if __name__ == "__main__":
    main()
'''
    out_path = ensure_dir(work_dir) / "replot_colvar.py"
    return write_text_lf(out_path, script)


def generate_colvar_outputs(
    work_dir: Path,
    *,
    cv_labels: list[str],
    bg_indices: np.ndarray,
    bg_cv: np.ndarray,
    grid_info: dict[str, Any],
    plot_pairs: list[tuple[int, ...]],
    n_bins: int,
    viz_bins: int | None = None,
    explicit_cv_bounds: Sequence[Sequence[float]] | None = None,
    grid_spacing: Sequence[float] | None = None,
    qbc_layer: dict[str, Any] | None = None,
    soap_layer: dict[str, Any] | None = None,
    cp2k_layer: dict[str, Any] | None = None,
    skipped_layer: dict[str, Any] | None = None,
    mae_layer: dict[str, Any] | None = None,
    old_layer: dict[str, Any] | None = None,
    new_layer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export `.dat` tables, generate headless `Agg` PNGs, and write `replot_colvar.py`."""
    data_dir = Path(work_dir) / "data"
    dat_files = _export_all_dat_files(
        data_dir,
        cv_labels=cv_labels,
        bg_indices=bg_indices,
        bg_cv=bg_cv,
        qbc_layer=qbc_layer,
        soap_layer=soap_layer,
        cp2k_layer=cp2k_layer,
        skipped_layer=skipped_layer,
        mae_layer=mae_layer,
        old_layer=old_layer,
        new_layer=new_layer,
    )

    in_mask = grid_info["in_bounds_mask"]
    bg_plot = bg_cv[in_mask] if np.any(in_mask) else bg_cv
    eff_viz_bins = resolve_viz_bins(n_bins=n_bins, viz_bins=viz_bins, grid_spacing=grid_spacing)
    if explicit_cv_bounds is not None:
        bounds = compute_padded_bounds(bg_plot, explicit_bounds=explicit_cv_bounds)
    else:
        bounds = compute_padded_bounds(bg_plot, explicit_bounds=None, pad_frac=0.04)

    plot_files: list[str] = []
    plt = _maybe_import_pyplot()
    if plt is None:
        log(
            "matplotlib is not installed in this environment; skipping COLVAR PNG plots (.dat and replot_colvar.py were written).",
            "WARNING",
        )
    else:
        multi = len(plot_pairs) > 1
        for pair in plot_pairs:
            # 1) Background MD density (publication colormap + LogNorm + colorbar + contours)
            p1 = Path(work_dir) / _plot_filename("01_cv_background", pair, multi)
            _render_figure_pair(
                plt,
                bg_cv=bg_plot,
                cv_labels=cv_labels,
                pair=pair,
                viz_bins=eff_viz_bins,
                bounds=bounds,
                title=f"MD Trajectory CV Distribution (N = {len(bg_plot):,})",
                out_path=p1,
                colorful_bg=True,
            )
            plot_files.append(to_posix_path(p1))

            # 2) QBC uncertainty
            if qbc_layer is not None and len(qbc_layer["cv_values"]) > 0:
                p2 = Path(work_dir) / _plot_filename("02_cv_qbc_uncertainty", pair, multi)
                _render_figure_pair(
                    plt,
                    bg_cv=bg_plot,
                    cv_labels=cv_labels,
                    pair=pair,
                    viz_bins=eff_viz_bins,
                    bounds=bounds,
                    title="QBC Committee Uncertainty over CV Space",
                    out_path=p2,
                    scalar_overlay=(
                        qbc_layer["cv_values"],
                        qbc_layer["values"],
                        "Uncertainty sigma [eV/A]",
                        "plasma",
                        "QBC frames",
                    ),
                )
                plot_files.append(to_posix_path(p2))

            # 3) Selection pipeline (SOAP vs CP2K vs Skipped/Outliers)
            pipe_overlays: list[tuple[np.ndarray, str, str, str, float]] = []
            if soap_layer is not None and len(soap_layer["cv_values"]) > 0:
                pipe_overlays.append((soap_layer["cv_values"], "SOAP selected", "#1f77b4", "o", 26.0))
            if cp2k_layer is not None and len(cp2k_layer["cv_values"]) > 0:
                pipe_overlays.append((cp2k_layer["cv_values"], "CP2K converged", "#2ca02c", "^", 30.0))
            if skipped_layer is not None and len(skipped_layer["cv_values"]) > 0:
                pipe_overlays.append((skipped_layer["cv_values"], "Skipped / Outlier", "#d62728", "x", 36.0))
            if pipe_overlays:
                p3 = Path(work_dir) / _plot_filename("03_cv_selection_pipeline", pair, multi)
                _render_figure_pair(
                    plt,
                    bg_cv=bg_plot,
                    cv_labels=cv_labels,
                    pair=pair,
                    viz_bins=eff_viz_bins,
                    bounds=bounds,
                    title="Active-Learning Selection Pipeline",
                    out_path=p3,
                    categorical_overlays=pipe_overlays,
                )
                plot_files.append(to_posix_path(p3))

            # 4) MAE errors
            if mae_layer is not None and len(mae_layer["cv_values"]) > 0:
                p4 = Path(work_dir) / _plot_filename("04_cv_mae_errors", pair, multi)
                _render_figure_pair(
                    plt,
                    bg_cv=bg_plot,
                    cv_labels=cv_labels,
                    pair=pair,
                    viz_bins=eff_viz_bins,
                    bounds=bounds,
                    title="DFT Force MAE over CV Space",
                    out_path=p4,
                    scalar_overlay=(
                        mae_layer["cv_values"],
                        mae_layer["values"],
                        "Force MAE [meV/A]",
                        "inferno",
                        "MAE frames",
                    ),
                )
                plot_files.append(to_posix_path(p4))

            # 5) Dataset overall (old vs new)
            ds_overlays: list[tuple[np.ndarray, str, str, str, float]] = []
            if old_layer is not None and len(old_layer["cv_values"]) > 0:
                ds_overlays.append((old_layer["cv_values"], "Previous dataset", "#7f7f7f", "s", 22.0))
            if new_layer is not None and len(new_layer["cv_values"]) > 0:
                ds_overlays.append((new_layer["cv_values"], "New dataset", "#ff7f0e", "o", 28.0))
            if ds_overlays:
                p5 = Path(work_dir) / _plot_filename("05_cv_dataset_overall", pair, multi)
                _render_figure_pair(
                    plt,
                    bg_cv=bg_plot,
                    cv_labels=cv_labels,
                    pair=pair,
                    viz_bins=eff_viz_bins,
                    bounds=bounds,
                    title="Dataset Coverage: Previous vs New",
                    out_path=p5,
                    categorical_overlays=ds_overlays,
                )
                plot_files.append(to_posix_path(p5))

    replot_path = write_replot_script(
        Path(work_dir),
        {
            "cv_labels": cv_labels,
            "plot_pairs": [list(p) for p in plot_pairs],
            "n_bins": int(n_bins),
            "viz_bins": int(eff_viz_bins),
            "plot_bounds": [[float(lo), float(hi)] for lo, hi in bounds] if explicit_cv_bounds is not None else None,
            "dat_files": dat_files,
        },
    )

    return {
        "dat_files": dat_files,
        "plot_files": plot_files,
        "replot_script": to_posix_path(replot_path),
    }
