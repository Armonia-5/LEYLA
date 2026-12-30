"""Pure NumPy chunking, statistics, CDF export, and plotting for mace_uncertainty."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from leyla.core.utils import log, write_text_lf


def compute_stride_chunks(
    total_raw_frames: int,
    stride: int,
    num_workers: int,
) -> list[tuple[int, int, int]]:
    """Split strided evaluation indices evenly across workers into (rank, raw_start, raw_stop)."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}.")
    if total_raw_frames <= 0:
        return []

    n_eval = len(range(0, total_raw_frames, stride))
    chunk_size = int(math.ceil(n_eval / num_workers))
    chunks: list[tuple[int, int, int]] = []

    for rank in range(num_workers):
        start_k = rank * chunk_size
        if start_k >= n_eval:
            break
        end_k = min((rank + 1) * chunk_size, n_eval)
        raw_start = start_k * stride
        raw_stop = min(end_k * stride, total_raw_frames)
        chunks.append((rank, raw_start, raw_stop))

    return chunks


def compute_uncertainty_stats(
    uncertainties: Sequence[float] | np.ndarray,
    threshold: float,
    threshold_max: float = float("inf"),
    stride: int = 1,
) -> dict[str, Any]:
    """Compute disjoint region counts, percentiles, and sorted CDF arrays."""
    unc = np.asarray(uncertainties, dtype=np.float64)
    n_total = int(len(unc))
    if n_total == 0:
        raise ValueError("Cannot compute uncertainty statistics on an empty array.")

    below_mask = unc < threshold
    in_window_mask = (unc >= threshold) & (unc <= threshold_max)
    above_mask = unc > threshold_max

    n_below = int(np.sum(below_mask))
    n_selected = int(np.sum(in_window_mask))
    n_above = int(np.sum(above_mask))

    pct_below = (n_below / n_total) * 100.0
    pct_selected = (n_selected / n_total) * 100.0
    pct_above = (n_above / n_total) * 100.0

    p50, p90, p95, p99 = [float(x) for x in np.percentile(unc, [50.0, 90.0, 95.0, 99.0])]

    sorted_unc = np.sort(unc)
    cdf_fraction = np.arange(1, n_total + 1, dtype=np.float64) / float(n_total)
    cdf_percent = cdf_fraction * 100.0

    return {
        "n_total": n_total,
        "stride": int(stride),
        "threshold": float(threshold),
        "threshold_max": float(threshold_max),
        "n_below": n_below,
        "n_selected": n_selected,
        "n_above": n_above,
        "pct_below": pct_below,
        "pct_selected": pct_selected,
        "pct_above": pct_above,
        "mean": float(np.mean(unc)),
        "std": float(np.std(unc)),
        "min": float(np.min(unc)),
        "max": float(np.max(unc)),
        "p50": p50,
        "p90": p90,
        "p95": p95,
        "p99": p99,
        "unc": unc,
        "in_window_mask": in_window_mask,
        "sorted_unc": sorted_unc,
        "cdf_fraction": cdf_fraction,
        "cdf_percent": cdf_percent,
    }


def _save_histogram_dat(path: str | Path, stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    unc = stats["unc"]
    in_window = stats["in_window_mask"]
    threshold = stats["threshold"]
    threshold_max = stats["threshold_max"]

    max_bin_val = max(
        stats["max"] * 1.05,
        threshold_max * 1.2 if threshold_max != float("inf") else threshold * 2.0,
    )
    if max_bin_val <= 0.0:
        max_bin_val = 1.0
    bins = np.linspace(0.0, max_bin_val, 60)
    bin_width = float(bins[1] - bins[0])

    h1, x_edges = np.histogram(unc, bins=bins)
    h2, _ = np.histogram(unc[in_window], bins=bins)
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2.0

    hist_data = np.column_stack((x_centers, h1, h2, x_edges[:-1], x_edges[1:]))
    header = (
        f"MACE Uncertainty Histogram Data\n"
        f"Window: [{threshold:.4f}, {threshold_max:.4f}] eV/A | "
        f"Total Frames: {stats['n_total']} | Selected: {stats['n_selected']}\n"
        f"Columns:\n"
        f"1: bin_center [eV/A]\n"
        f"2: count_all\n"
        f"3: count_selected_in_window\n"
        f"4: bin_left [eV/A]\n"
        f"5: bin_right [eV/A]"
    )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        np.savetxt(handle, hist_data, fmt="%.6f %d %d %.6f %.6f", header=header)
    return x_centers, h1, h2, bin_width


def _save_raw_dat(path: str | Path, stats: dict[str, Any]) -> None:
    """Save 2-column raw uncertainty file preserving exact V1 format."""
    unc = stats["unc"]
    raw_data = np.column_stack((np.arange(len(unc)), unc))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        np.savetxt(handle, raw_data, fmt="%d %.6f", header="Frame_Index Uncertainty[eV/A]")


def _save_cdf_dat(path: str | Path, stats: dict[str, Any]) -> None:
    """Save gnuplot-ready 3-column CDF table."""
    cdf_data = np.column_stack(
        (stats["sorted_unc"], stats["cdf_fraction"], stats["cdf_percent"])
    )
    header = (
        f"MACE Uncertainty Cumulative Distribution Function (CDF)\n"
        f"Total Frames: {stats['n_total']} | Stride: {stats['stride']} | "
        f"Window: [{stats['threshold']:.4f}, {stats['threshold_max']:.4f}] eV/A\n"
        f"Columns:\n"
        f"1: uncertainty [eV/A]\n"
        f"2: cdf_fraction [0..1]\n"
        f"3: cdf_percent [0..100]"
    )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        np.savetxt(handle, cdf_data, fmt="%.6f %.8f %.4f", header=header)


def _save_summary_txt(path: str | Path, stats: dict[str, Any]) -> None:
    tmax_str = (
        f"{stats['threshold_max']:.4f}" if stats["threshold_max"] != float("inf") else "inf"
    )
    lines = [
        "=============================================================",
        "         LEYLA mace_uncertainty - STATISTICAL SUMMARY        ",
        "=============================================================",
        f"Evaluated frames       : {stats['n_total']}",
        f"Stride                 : {stats['stride']}",
        f"Window [min, max]      : [{stats['threshold']:.4f}, {tmax_str}] eV/A",
        f"Below threshold        : {stats['n_below']} ({stats['pct_below']:.2f}%)",
        f"In window (selected)   : {stats['n_selected']} ({stats['pct_selected']:.2f}%)",
        f"Above threshold_max    : {stats['n_above']} ({stats['pct_above']:.2f}%)",
        f"Mean +/- std           : {stats['mean']:.6f} +/- {stats['std']:.6f} eV/A",
        f"Min / Max              : {stats['min']:.6f} / {stats['max']:.6f} eV/A",
        f"Percentiles (P50/P90)  : {stats['p50']:.6f} / {stats['p90']:.6f} eV/A",
        f"Percentiles (P95/P99)  : {stats['p95']:.6f} / {stats['p99']:.6f} eV/A",
    ]
    write_text_lf(path, "\n".join(lines) + "\n")


def write_uncertainty_outputs(
    uncertainties: Sequence[float] | np.ndarray,
    threshold: float,
    threshold_max: float = float("inf"),
    stride: int = 1,
    out_data: str | Path | None = None,
    out_raw: str | Path | None = None,
    out_cdf: str | Path | None = None,
    summary_file: str | Path | None = None,
    plotfile: str | Path | None = None,
    cdf_plotfile: str | Path | None = None,
) -> dict[str, Any]:
    """Compute uncertainty statistics and write console summary, .dat files, summary, and PNGs."""
    stats = compute_uncertainty_stats(
        uncertainties=uncertainties,
        threshold=threshold,
        threshold_max=threshold_max,
        stride=stride,
    )

    print("\n" + "=" * 50)
    print("      MACE UNCERTAINTY STATISTICS        ")
    print("=" * 50)
    print(f"Total configurations:       {stats['n_total']}")
    print(f"Interval (Window):          [{stats['threshold']:.4f}, {stats['threshold_max']:.4f}] eV/Å")
    print(f"Selected frames (window): {stats['n_selected']} ({stats['pct_selected']:.2f}%)")
    print(f"Max uncertainty found:     {stats['max']:.4f} eV/Å")
    print(f"Mean uncertainty:          {stats['mean']:.4f} eV/Å")
    print(
        f"Percentiles P50/P90/P95/P99: "
        f"{stats['p50']:.4f} / {stats['p90']:.4f} / {stats['p95']:.4f} / {stats['p99']:.4f} eV/Å"
    )
    print("=" * 50 + "\n")

    # Compute histogram arrays even if out_data is None (needed if plotfile is requested)
    if out_data:
        x_centers, h1, h2, bin_width = _save_histogram_dat(out_data, stats)
        print(f"INFO      | Histogram data saved in: {out_data}")
    else:
        unc = stats["unc"]
        max_bin_val = max(
            stats["max"] * 1.05,
            stats["threshold_max"] * 1.2
            if stats["threshold_max"] != float("inf")
            else stats["threshold"] * 2.0,
        )
        if max_bin_val <= 0.0:
            max_bin_val = 1.0
        bins = np.linspace(0.0, max_bin_val, 60)
        bin_width = float(bins[1] - bins[0])
        h1, x_edges = np.histogram(unc, bins=bins)
        h2, _ = np.histogram(unc[stats["in_window_mask"]], bins=bins)
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2.0

    if out_raw:
        _save_raw_dat(out_raw, stats)
        print(f"INFO      | Raw uncertainties saved in: {out_raw}")

    if out_cdf:
        _save_cdf_dat(out_cdf, stats)
        print(f"INFO      | CDF data saved in: {out_cdf}")

    if summary_file:
        _save_summary_txt(summary_file, stats)
        print(f"INFO      | Summary report saved in: {summary_file}")

    if plotfile or cdf_plotfile:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            log(
                "matplotlib is not installed in this environment; skipping PNG plots (.dat and summary files were written).",
                "WARNING",
            )
            return stats

        max_lbl = (
            f"{stats['threshold_max']:.4f}" if stats["threshold_max"] != float("inf") else "inf"
        )

        def _disable_offset(ax: Any, axis: str) -> None:
            tf = getattr(ax, "ticklabel_format", None)
            if callable(tf):
                try:
                    tf(axis=axis, style="plain", useOffset=False)
                except Exception:
                    pass

        if plotfile:
            fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
            ax.bar(
                x_centers,
                h1,
                width=bin_width,
                color="#1f77b4",
                alpha=0.40,
                edgecolor="white",
                linewidth=0.25,
                label=f"All frames (N = {stats['n_total']:,})",
            )
            ax.bar(
                x_centers,
                h2,
                width=bin_width,
                color="#2ca02c",
                alpha=0.72,
                edgecolor="white",
                linewidth=0.25,
                label=f"Selected window (N = {stats['n_selected']:,}, {stats['pct_selected']:.1f}%)",
            )
            ax.axvline(
                stats["threshold"],
                color="#d62728",
                linestyle="--",
                linewidth=1.3,
                alpha=0.88,
                label=f"Lower threshold ({stats['threshold']:.4f} eV/Å)",
            )
            if stats["threshold_max"] != float("inf"):
                ax.axvline(
                    stats["threshold_max"],
                    color="#ff7f0e",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.88,
                    label=f"Upper threshold ({max_lbl} eV/Å)",
                )
            h_annot = (
                f"Mean: {stats['mean']:.4f} eV/Å\n"
                f"P50 / P95: {stats['p50']:.4f} / {stats['p95']:.4f} eV/Å\n"
                f"Max: {stats['max']:.4f} eV/Å"
            )
            ax.text(
                0.97,
                0.55,
                h_annot,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e0", alpha=0.90),
            )
            ax.set_xlabel(r"Force uncertainty $\sigma_{\max}^{(\mathrm{MACE})}$ [eV/Å]", fontsize=10)
            ax.set_ylabel("Number of configurations", fontsize=10)
            ax.set_title("Uncertainty Distribution (Committee MACE)", fontsize=11)
            _disable_offset(ax, "x")
            ax.legend(frameon=True, fontsize=8, loc="upper right")
            ax.grid(True, linestyle=":", alpha=0.25)
            fig.tight_layout()
            fig.savefig(plotfile, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"INFO      | Plot saved successfully in: {plotfile}")

        if cdf_plotfile:
            fig_cdf, ax_cdf = plt.subplots(figsize=(6.8, 4.8), dpi=300)
            if stats["threshold_max"] != float("inf"):
                ax_cdf.axvspan(
                    stats["threshold"],
                    stats["threshold_max"],
                    color="#2ca02c",
                    alpha=0.10,
                    label=f"Selected window (N = {stats['n_selected']:,})",
                )
            ax_cdf.plot(
                stats["sorted_unc"],
                stats["cdf_percent"],
                color="#1f77b4",
                linewidth=1.9,
                label=f"Empirical CDF (N = {stats['n_total']:,})",
            )
            ax_cdf.axvline(
                stats["threshold"],
                color="#d62728",
                linestyle="--",
                linewidth=1.3,
                alpha=0.88,
                label=f"Lower threshold ({stats['threshold']:.4f} eV/Å)",
            )
            if stats["threshold_max"] != float("inf"):
                ax_cdf.axvline(
                    stats["threshold_max"],
                    color="#ff7f0e",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.88,
                    label=f"Upper threshold ({max_lbl} eV/Å)",
                )
            annot = (
                f"< thresh: {stats['n_below']:,} ({stats['pct_below']:.1f}%)\n"
                f"in window: {stats['n_selected']:,} ({stats['pct_selected']:.1f}%)\n"
                f"> thresh_max: {stats['n_above']:,} ({stats['pct_above']:.1f}%)\n"
                f"P50 / P95: {stats['p50']:.4f} / {stats['p95']:.4f} eV/Å"
            )
            ax_cdf.text(
                0.97,
                0.08,
                annot,
                transform=ax_cdf.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e0", alpha=0.90),
            )
            ax_cdf.set_xlabel(r"Force uncertainty $\sigma_{\max}^{(\mathrm{MACE})}$ [eV/Å]", fontsize=10)
            ax_cdf.set_ylabel(r"Configurations $\leq \sigma$ [%]", fontsize=10)
            ax_cdf.set_ylim(0.0, 102.0)
            ax_cdf.set_title("Cumulative Uncertainty Distribution (CDF)", fontsize=11)
            _disable_offset(ax_cdf, "x")
            ax_cdf.legend(frameon=True, fontsize=8, loc="upper left")
            ax_cdf.grid(True, linestyle=":", alpha=0.25)
            fig_cdf.tight_layout()
            fig_cdf.savefig(cdf_plotfile, dpi=300, bbox_inches="tight")
            plt.close(fig_cdf)
            print(f"INFO      | CDF plot saved successfully in: {cdf_plotfile}")

    return stats
