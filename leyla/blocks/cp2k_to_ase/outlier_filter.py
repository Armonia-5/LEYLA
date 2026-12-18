"""Optional post-merge outlier filter (energies & forces) for cp2k_to_ase."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from leyla.core.utils import log, to_posix_path, write_text_lf

# Complete periodic table symbol -> atomic number mapping (Z=1..118)
_ELEMENTS_ORDERED = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]
SYMBOL_TO_Z: dict[str, int] = {sym: idx for idx, sym in enumerate(_ELEMENTS_ORDERED, start=1)}
Z_TO_SYMBOL: dict[int, str] = {idx: sym for sym, idx in SYMBOL_TO_Z.items()}

_ENERGY_RE = re.compile(r"(?<![A-Za-z0-9_])(?:REF_energy|energy)=([^\s]+)")
_PROPERTIES_RE = re.compile(r'Properties=("([^"]+)"|(\S+))')


@dataclass
class ExtxyzFrame:
    """Lossless parsed representation of one extxyz frame."""

    index: int
    n_atoms: int
    header: str
    atom_lines: list[str]
    energy: float
    species: list[str]
    max_force: float | None


def parse_e0s(raw_e0s: Any) -> dict[int, float]:
    """Parse E0s from a MACE string (e.g. '{1:-12.6,6:-146.3}') or dict into {Z: float}."""
    if raw_e0s is None:
        return {}
    data = raw_e0s
    if isinstance(raw_e0s, str):
        stripped = raw_e0s.strip()
        if not stripped:
            return {}
        try:
            data = ast.literal_eval(stripped)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Unable to parse E0s string '{raw_e0s}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"E0s must be a mapping or dict string, got {type(data).__name__}.")

    parsed: dict[int, float] = {}
    for key, val in data.items():
        if isinstance(key, int) and not isinstance(key, bool):
            z = key
        elif isinstance(key, str):
            key_s = key.strip()
            if key_s.isdigit():
                z = int(key_s)
            elif key_s in SYMBOL_TO_Z:
                z = SYMBOL_TO_Z[key_s]
            else:
                raise ValueError(f"Unrecognized element/atomic number key in E0s: {key!r}")
        else:
            raise ValueError(f"Unsupported E0s key type: {type(key).__name__}")
        parsed[z] = float(val)
    return parsed


def _parse_properties_columns(header: str) -> tuple[int, int | None]:
    """Return (species_col_idx, forces_col_start_idx) from an extxyz Properties= header."""
    match = _PROPERTIES_RE.search(header)
    if not match:
        return 0, None

    prop_spec = match.group(2) or match.group(3) or ""
    tokens = prop_spec.split(":")
    col_offset = 0
    species_col = 0
    forces_col: int | None = None

    i = 0
    while i + 2 < len(tokens):
        name = tokens[i]
        # tokens[i + 1] is dtype (S/R/I/L)
        count = int(tokens[i + 2])
        if name == "species":
            species_col = col_offset
        elif name in ("REF_forces", "forces") and forces_col is None:
            forces_col = col_offset
        col_offset += count
        i += 3

    return species_col, forces_col


def read_extxyz_frames(filepath: str | Path) -> list[ExtxyzFrame]:
    """Read an extxyz file frame-by-frame preserving exact lines while extracting E, species, max|F|."""
    frames: list[ExtxyzFrame] = []
    with open(filepath, "r", encoding="utf-8") as handle:
        frame_idx = 0
        while True:
            n_line = handle.readline()
            if not n_line:
                break
            n_str = n_line.strip()
            if not n_str:
                continue
            n_atoms = int(n_str)
            header = handle.readline().rstrip("\r\n")
            atom_lines = [handle.readline().rstrip("\r\n") for _ in range(n_atoms)]

            e_match = _ENERGY_RE.search(header)
            if not e_match:
                raise ValueError(
                    f"Frame {frame_idx} in '{filepath}' has no 'REF_energy=' or 'energy=' field."
                )
            energy = float(e_match.group(1).strip('"\''))

            species_col, forces_col = _parse_properties_columns(header)
            species: list[str] = []
            max_force: float | None = 0.0 if forces_col is not None else None

            for aline in atom_lines:
                parts = aline.split()
                species.append(parts[species_col])
                if forces_col is not None:
                    fx = float(parts[forces_col])
                    fy = float(parts[forces_col + 1])
                    fz = float(parts[forces_col + 2])
                    f_norm = math.sqrt(fx * fx + fy * fy + fz * fz)
                    if max_force is None or f_norm > max_force:
                        max_force = f_norm

            frames.append(
                ExtxyzFrame(
                    index=frame_idx,
                    n_atoms=n_atoms,
                    header=header,
                    atom_lines=atom_lines,
                    energy=energy,
                    species=species,
                    max_force=max_force,
                )
            )
            frame_idx += 1

    return frames


def compute_energy_metrics(
    frames: list[ExtxyzFrame],
    energy_mode: str,
    e0s: dict[int, float] | None = None,
) -> np.ndarray:
    """Compute per-frame energy metric in eV/atom according to `energy_mode`."""
    if energy_mode == "energy_per_atom":
        return np.array([f.energy / f.n_atoms for f in frames], dtype=np.float64)

    if energy_mode == "formation_energy_per_atom":
        if not e0s:
            raise ValueError(
                "energy_mode='formation_energy_per_atom' requires E0s values, "
                "but none were provided or inherited from mace_training.common_args.E0s."
            )
        missing_elements: set[str] = set()
        values: list[float] = []
        for frame in frames:
            e0_sum = 0.0
            for sym in frame.species:
                z = SYMBOL_TO_Z.get(sym)
                if z is None or z not in e0s:
                    missing_elements.add(sym)
                else:
                    e0_sum += e0s[z]
            values.append((frame.energy - e0_sum) / frame.n_atoms)

        if missing_elements:
            missing_list = ", ".join(sorted(missing_elements))
            raise ValueError(
                f"Missing E0s entries for element(s): {missing_list}. "
                "Provide them in outlier_filter.e0s_source or mace_training.common_args.E0s."
            )
        return np.array(values, dtype=np.float64)

    raise ValueError(f"Unsupported energy_mode: {energy_mode!r}")


def compute_energy_bounds(values: np.ndarray, method: str, k: float) -> dict[str, Any]:
    """Compute acceptance interval [lower, upper] using 'mad' (with MAD==0 fallback) or 'std'."""
    method_norm = method.lower()
    if method_norm == "mad":
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        sigma_eff = 1.4826 * mad
        if mad > 0.0:
            return {
                "requested_method": "mad",
                "effective_method": "mad",
                "fallback_used": False,
                "center": median,
                "spread": sigma_eff,
                "lower": median - k * sigma_eff,
                "upper": median + k * sigma_eff,
            }

        # Fallback to std when MAD == 0
        mean = float(np.mean(values))
        std = float(np.std(values))
        log(
            "Outlier filter MAD == 0; falling back automatically to 'std' method.",
            "WARNING",
        )
        if std == 0.0:
            log(
                "Outlier filter std == 0 after MAD == 0 fallback; skipping energy rejection.",
                "WARNING",
            )
            return {
                "requested_method": "mad",
                "effective_method": "none (zero variance)",
                "fallback_used": True,
                "center": mean,
                "spread": 0.0,
                "lower": None,
                "upper": None,
            }
        return {
            "requested_method": "mad",
            "effective_method": "std (MAD==0 fallback)",
            "fallback_used": True,
            "center": mean,
            "spread": std,
            "lower": mean - k * std,
            "upper": mean + k * std,
        }

    if method_norm == "std":
        mean = float(np.mean(values))
        std = float(np.std(values))
        if std == 0.0:
            log("Outlier filter std == 0; skipping energy rejection.", "WARNING")
            return {
                "requested_method": "std",
                "effective_method": "none (zero variance)",
                "fallback_used": False,
                "center": mean,
                "spread": 0.0,
                "lower": None,
                "upper": None,
            }
        return {
            "requested_method": "std",
            "effective_method": "std",
            "fallback_used": False,
            "center": mean,
            "spread": std,
            "lower": mean - k * std,
            "upper": mean + k * std,
        }

    raise ValueError(f"Unsupported outlier filter method: {method!r}")


def _serialize_frames(frames: list[ExtxyzFrame], extra_tags: list[str | None] | None = None) -> str:
    lines: list[str] = []
    for idx, frame in enumerate(frames):
        lines.append(str(frame.n_atoms))
        header = frame.header
        if extra_tags and extra_tags[idx]:
            tag = extra_tags[idx]
            header = f"{header} {tag}".strip()
        lines.append(header)
        lines.extend(frame.atom_lines)
    return "\n".join(lines) + ("\n" if lines else "")


def _write_energy_dat(
    path: Path,
    values: np.ndarray,
    is_outlier: np.ndarray,
    bounds: dict[str, Any],
    energy_mode: str,
) -> None:
    lower = bounds["lower"] if bounds["lower"] is not None else float("-inf")
    upper = bounds["upper"] if bounds["upper"] is not None else float("inf")
    header = (
        f"Outlier Filter Energy Distribution ({energy_mode})\n"
        f"Method: {bounds['effective_method']} | Bounds: [{lower:.8f}, {upper:.8f}] eV/atom\n"
        f"Columns: frame_index energy_metric_eV_per_atom is_outlier(0=kept,1=rejected)"
    )
    arr = np.column_stack((np.arange(len(values)), values, is_outlier.astype(int)))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        np.savetxt(handle, arr, fmt="%d %.8f %d", header=header)


def _write_force_dat(
    path: Path,
    max_forces: np.ndarray,
    is_outlier: np.ndarray,
    max_force_threshold: float | None,
) -> None:
    thresh_str = f"{max_force_threshold:.6f} eV/A" if max_force_threshold is not None else "disabled"
    header = (
        f"Outlier Filter Force Distribution\n"
        f"Threshold: {thresh_str}\n"
        f"Columns: frame_index max_force_eV_per_A is_outlier(0=kept,1=rejected)"
    )
    arr = np.column_stack((np.arange(len(max_forces)), max_forces, is_outlier.astype(int)))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        np.savetxt(handle, arr, fmt="%d %.8f %d", header=header)


def _write_plots(
    work_dir: Path,
    filter_cfg: dict[str, Any],
    values: np.ndarray,
    max_forces: np.ndarray | None,
    energy_outliers: np.ndarray,
    force_outliers: np.ndarray,
    all_outliers: np.ndarray,
    bounds: dict[str, Any],
    energy_mode: str,
    max_force_threshold: float | None,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log(
            "matplotlib is not installed in this environment; skipping outlier PNG plots (.dat files were written).",
            "WARNING",
        )
        return

    indices = np.arange(len(values))
    kept_mask = ~all_outliers

    # 1. Energy distribution & per-frame series plot
    fig, (ax_ts, ax_hist) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    if bounds["lower"] is not None and bounds["upper"] is not None:
        ax_ts.axhspan(
            bounds["lower"],
            bounds["upper"],
            color="#2ca02c",
            alpha=0.14,
            label="Accepted band",
        )
        ax_ts.axhline(bounds["lower"], color="#2ca02c", linestyle="--", linewidth=1.0)
        ax_ts.axhline(bounds["upper"], color="#2ca02c", linestyle="--", linewidth=1.0)
    ax_ts.scatter(indices[kept_mask], values[kept_mask], s=18, color="#1f77b4", label="Kept")
    if np.any(energy_outliers):
        ax_ts.scatter(
            indices[energy_outliers],
            values[energy_outliers],
            s=32,
            color="#d62728",
            marker="x",
            label="Energy outlier",
        )
    ax_ts.set_xlabel("Frame index")
    ax_ts.set_ylabel(f"{energy_mode} [eV/atom]")
    ax_ts.set_title("Energy Metric by Frame")
    ax_ts.legend(frameon=True)
    ax_ts.grid(True, linestyle=":", alpha=0.5)

    ax_hist.hist(values[kept_mask], bins=30, color="#1f77b4", alpha=0.65, label="Kept")
    if np.any(energy_outliers):
        ax_hist.hist(values[energy_outliers], bins=15, color="#d62728", alpha=0.75, label="Outlier")
    if bounds["lower"] is not None and bounds["upper"] is not None:
        ax_hist.axvline(bounds["lower"], color="#2ca02c", linestyle="--", linewidth=1.1)
        ax_hist.axvline(bounds["upper"], color="#2ca02c", linestyle="--", linewidth=1.1)
    ax_hist.set_xlabel(f"{energy_mode} [eV/atom]")
    ax_hist.set_ylabel("Count")
    ax_hist.set_title(f"Distribution ({bounds['effective_method']})")
    ax_hist.legend(frameon=True)
    ax_hist.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(work_dir / filter_cfg.get("energy_plot", "outlier_energy_dist.png"))
    plt.close(fig)

    # 2. Force distribution plot (when forces are available)
    if max_forces is not None:
        fig_f, ax_f = plt.subplots(figsize=(6.2, 4.2), dpi=150)
        ax_f.hist(max_forces[kept_mask], bins=30, color="#1f77b4", alpha=0.65, label="Kept")
        if np.any(force_outliers):
            ax_f.hist(
                max_forces[force_outliers],
                bins=15,
                color="#d62728",
                alpha=0.75,
                label="Force outlier",
            )
        if max_force_threshold is not None:
            ax_f.axvline(
                max_force_threshold,
                color="#d62728",
                linestyle="--",
                linewidth=1.3,
                label=f"Threshold ({max_force_threshold:.2f} eV/A)",
            )
        ax_f.set_xlabel(r"$\max_a ||F_a||_2$ [eV/A]")
        ax_f.set_ylabel("Count")
        ax_f.set_title("Max Atomic Force Distribution")
        ax_f.legend(frameon=True)
        ax_f.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(work_dir / filter_cfg.get("force_plot", "outlier_force_dist.png"))
        plt.close(fig_f)


def _resolve_reference_dataset_path(
    raw_ref: Any,
    fallback_ref: str | Path | None,
    *,
    root_dir: Path | None,
    work_dir: Path,
) -> Path:
    """Resolve `reference_dataset_file` (or fallback) against `root_dir` / `work_dir`."""
    chosen = raw_ref if (raw_ref is not None and str(raw_ref).strip()) else fallback_ref
    if chosen is None or not str(chosen).strip():
        raise FileNotFoundError(
            "outlier_filter.mad_reference_mode='reference_pool' requires an existing "
            "reference_dataset_file (or fallback train_file/training_data_file), "
            "but none was configured."
        )
    cand = Path(str(chosen).strip())
    if cand.is_absolute():
        if cand.is_file():
            return cand
        raise FileNotFoundError(
            f"outlier_filter.mad_reference_mode='reference_pool' reference_dataset_file "
            f"not found: {cand}"
        )

    search_roots: list[Path] = []
    if root_dir is not None:
        search_roots.append(root_dir)
    if work_dir not in search_roots:
        search_roots.append(work_dir)
    if work_dir.parent not in search_roots:
        search_roots.append(work_dir.parent)

    for base in search_roots:
        p = base / cand
        if p.is_file():
            return p.resolve()

    searched = ", ".join(to_posix_path(b / cand) for b in search_roots)
    raise FileNotFoundError(
        f"outlier_filter.mad_reference_mode='reference_pool' reference_dataset_file "
        f"'{cand}' was not found. Searched: {searched}"
    )


def run_outlier_filter(
    extxyz_path: str | Path,
    work_dir: str | Path,
    filter_cfg: dict[str, Any],
    fallback_e0s: Any = None,
    *,
    root_dir: str | Path | None = None,
    fallback_reference_file: str | Path | None = None,
) -> dict[str, Any]:
    """Filter energetic and force outliers from merged extxyz and write reports/.dat/.png."""
    ex_path = Path(extxyz_path)
    wdir = Path(work_dir)
    rdir = Path(root_dir) if root_dir is not None else None
    frames = read_extxyz_frames(ex_path)
    if not frames:
        raise RuntimeError(f"Outlier filter received empty dataset: {ex_path}")

    method = str(filter_cfg.get("method", "mad")).lower()
    k = float(filter_cfg.get("k", 3.0))
    energy_mode = str(filter_cfg.get("energy_mode", "energy_per_atom"))
    e0s_source = filter_cfg.get("e0s_source", "auto")
    max_force_threshold = filter_cfg.get("max_force_threshold")
    if max_force_threshold is not None:
        max_force_threshold = float(max_force_threshold)

    mad_ref_mode = str(filter_cfg.get("mad_reference_mode", "batch_only")).strip().lower()
    if mad_ref_mode not in ("batch_only", "reference_pool"):
        raise ValueError(
            f"Unsupported outlier_filter.mad_reference_mode={mad_ref_mode!r}. "
            "Must be 'batch_only' or 'reference_pool'."
        )

    e0s: dict[int, float] | None = None
    if energy_mode == "formation_energy_per_atom":
        raw_e0s = fallback_e0s if str(e0s_source).strip().lower() == "auto" else e0s_source
        e0s = parse_e0s(raw_e0s)

    energy_values = compute_energy_metrics(frames, energy_mode=energy_mode, e0s=e0s)
    ref_path: Path | None = None
    n_reference_frames = 0

    if mad_ref_mode == "reference_pool":
        ref_path = _resolve_reference_dataset_path(
            filter_cfg.get("reference_dataset_file"),
            fallback_reference_file,
            root_dir=rdir,
            work_dir=wdir,
        )
        # Read-only: never modify or discard frames from reference_dataset_file
        ref_frames = read_extxyz_frames(ref_path)
        if not ref_frames:
            raise ValueError(
                f"Reference pool dataset '{ref_path}' for mad_reference_mode='reference_pool' is empty."
            )
        n_reference_frames = len(ref_frames)
        ref_energy_values = compute_energy_metrics(ref_frames, energy_mode=energy_mode, e0s=e0s)
        combined_energy = np.concatenate([ref_energy_values, energy_values])
        bounds = compute_energy_bounds(combined_energy, method=method, k=k)
    else:
        bounds = compute_energy_bounds(energy_values, method=method, k=k)

    if bounds["lower"] is not None and bounds["upper"] is not None:
        energy_outliers = (energy_values < bounds["lower"]) | (energy_values > bounds["upper"])
    else:
        energy_outliers = np.zeros(len(frames), dtype=bool)

    has_forces = all(f.max_force is not None for f in frames)
    max_forces = (
        np.array([f.max_force for f in frames], dtype=np.float64) if has_forces else None
    )

    if max_force_threshold is not None:
        if max_forces is None:
            raise ValueError(
                "max_force_threshold is enabled, but forces/REF_forces columns were not found in extxyz."
            )
        force_outliers = max_forces > max_force_threshold
    else:
        force_outliers = np.zeros(len(frames), dtype=bool)

    all_outliers = energy_outliers | force_outliers

    if int(np.sum(~all_outliers)) == 0:
        raise RuntimeError(
            "CRITICAL ERROR: Outlier filter rejected ALL frames! "
            f"Check k={k}, method='{method}', max_force_threshold={max_force_threshold}."
        )

    kept_frames: list[ExtxyzFrame] = []
    rejected_frames: list[ExtxyzFrame] = []
    rejected_tags: list[str | None] = []
    rejected_rows: list[tuple[int, float, float | None, str]] = []

    for idx, frame in enumerate(frames):
        e_bad = bool(energy_outliers[idx])
        f_bad = bool(force_outliers[idx])
        if e_bad or f_bad:
            if e_bad and f_bad:
                reason = "energy+force"
            elif e_bad:
                reason = "energy"
            else:
                reason = "force"
            rejected_frames.append(frame)
            rejected_tags.append(f'outlier_reason="{reason}"')
            rejected_rows.append((frame.index, float(energy_values[idx]), frame.max_force, reason))
        else:
            kept_frames.append(frame)

    # Atomic overwrite of accepted frames into final_output_name
    tmp_kept = ex_path.with_name(ex_path.name + ".filtered.tmp")
    write_text_lf(tmp_kept, _serialize_frames(kept_frames))
    tmp_kept.replace(ex_path)

    rejected_path = wdir / str(filter_cfg.get("rejected_file", "rejected_outliers.extxyz"))
    if rejected_frames:
        write_text_lf(rejected_path, _serialize_frames(rejected_frames, extra_tags=rejected_tags))
    elif rejected_path.exists():
        rejected_path.unlink()

    # Always write .dat outputs
    energy_dat_path = wdir / str(filter_cfg.get("energy_data", "outlier_energy_data.dat"))
    _write_energy_dat(energy_dat_path, energy_values, all_outliers, bounds, energy_mode)

    force_dat_path = wdir / str(filter_cfg.get("force_data", "outlier_force_data.dat"))
    if max_forces is not None:
        _write_force_dat(force_dat_path, max_forces, all_outliers, max_force_threshold)

    # Write human-readable summary report
    summary_path = wdir / str(filter_cfg.get("summary_file", "outlier_filter_summary.txt"))
    lmin_str = f"{bounds['lower']:.8f}" if bounds["lower"] is not None else "N/A"
    lmax_str = f"{bounds['upper']:.8f}" if bounds["upper"] is not None else "N/A"
    f_thresh_str = (
        f"{max_force_threshold:.4f} eV/A" if max_force_threshold is not None else "disabled"
    )
    ref_file_str = to_posix_path(ref_path) if ref_path is not None else "none"

    summary_lines = [
        "=============================================================",
        "          LEYLA cp2k_to_ase - OUTLIER FILTER SUMMARY         ",
        "=============================================================",
        f"Requested method       : {bounds['requested_method']}",
        f"Effective method       : {bounds['effective_method']}",
        f"Fallback triggered     : {bounds['fallback_used']}",
        f"MAD reference mode     : {mad_ref_mode}",
        f"Reference dataset file : {ref_file_str}",
        f"Reference pool size    : {n_reference_frames}",
        f"Energy mode            : {energy_mode}",
        f"Multiplier (k)         : {k}",
        f"Center (median/mean)   : {bounds['center']:.8f} eV/atom",
        f"Spread (sigma_MAD/std) : {bounds['spread']:.8f} eV/atom",
        f"Accepted energy bounds : [{lmin_str}, {lmax_str}] eV/atom",
        f"Max force threshold    : {f_thresh_str}",
        f"Total frames           : {len(frames)}",
        f"Kept frames            : {len(kept_frames)}",
        f"Rejected frames        : {len(rejected_frames)}",
        "",
    ]

    if rejected_rows:
        summary_lines.append("Rejected frames detail:")
        summary_lines.append(
            f"{'INDEX':<10}{'ENERGY_METRIC (eV/at)':<24}{'MAX_FORCE (eV/A)':<20}{'REASON':<16}"
        )
        summary_lines.append("-" * 70)
        for idx_val, e_val, f_val, reason in rejected_rows:
            f_str = f"{f_val:.6f}" if f_val is not None else "N/A"
            summary_lines.append(f"{idx_val:<10}{e_val:<24.8f}{f_str:<20}{reason:<16}")
    else:
        summary_lines.append("No outlier frames were rejected.")

    write_text_lf(summary_path, "\n".join(summary_lines) + "\n")

    # Generate plots (gracefully skipped with warning if matplotlib is absent)
    _write_plots(
        work_dir=wdir,
        filter_cfg=filter_cfg,
        values=energy_values,
        max_forces=max_forces,
        energy_outliers=energy_outliers,
        force_outliers=force_outliers,
        all_outliers=all_outliers,
        bounds=bounds,
        energy_mode=energy_mode,
        max_force_threshold=max_force_threshold,
    )

    log(
        f"Outlier filter completed ({bounds['effective_method']}, mode={mad_ref_mode}): "
        f"kept {len(kept_frames)}/{len(frames)}, rejected {len(rejected_frames)}"
        + (f" (reference_pool={n_reference_frames})." if n_reference_frames else ".")
    )

    return {
        "total": len(frames),
        "kept": len(kept_frames),
        "rejected": len(rejected_frames),
        "mad_reference_mode": mad_ref_mode,
        "reference_dataset_file": ref_path,
        "n_reference_frames": n_reference_frames,
        "bounds": bounds,
        "summary_path": summary_path,
        "rejected_path": rejected_path if rejected_frames else None,
        "energy_data_path": energy_dat_path,
        "force_data_path": force_dat_path if max_forces is not None else None,
    }
