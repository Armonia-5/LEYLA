"""Pure NumPy selection kernels (threshold + FPS) and reporting for soap_filter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from leyla.core.utils import write_text_lf


def resolve_n_jobs(n_jobs_cfg: Any = "auto") -> int:
    """Resolve worker count ('auto' -> SLURM_CPUS_PER_TASK or 1)."""
    if n_jobs_cfg is None or str(n_jobs_cfg).strip().lower() == "auto":
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
        if slurm_cpus.isdigit() and int(slurm_cpus) >= 1:
            return int(slurm_cpus)
        return 1
    return int(n_jobs_cfg)


def normalize_soap_vectors(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize SOAP descriptor matrix rows safely in float64."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float64)
    np.divide(arr, norms, out=out, where=norms > 0.0)
    return out


def select_threshold(
    train_norm: np.ndarray,
    candidate_norm: np.ndarray,
    zeta: int | float,
    threshold: float,
    start_idx: int = 0,
    total_candidates: int | None = None,
    initial_selected_norm: np.ndarray | None = None,
    verbose_kernels: bool = False,
    on_step: Callable[[int, bool, float], None] | None = None,
) -> dict[str, Any]:
    """Sequential threshold selection using a pre-allocated pool buffer (100% V1 parity)."""
    train_arr = normalize_soap_vectors(train_norm) if len(train_norm) > 0 else np.empty((0, candidate_norm.shape[1]), dtype=np.float64)
    cand_arr = np.asarray(candidate_norm, dtype=np.float64)
    if cand_arr.ndim == 1 and cand_arr.size > 0:
        cand_arr = cand_arr.reshape(1, -1)

    n_rem = int(cand_arr.shape[0])
    total_n = int(total_candidates) if total_candidates is not None else (start_idx + n_rem)
    if n_rem == 0:
        return {
            "selected_indices": [],
            "selected_max_kernels": [],
            "evaluated": 0,
            "resumed_pool_count": int(len(initial_selected_norm)) if initial_selected_norm is not None else 0,
        }

    dim = int(cand_arr.shape[1])
    prev_arr = (
        normalize_soap_vectors(initial_selected_norm)
        if initial_selected_norm is not None and len(initial_selected_norm) > 0
        else np.empty((0, dim), dtype=np.float64)
    )

    n_train = int(train_arr.shape[0])
    n_prev = int(prev_arr.shape[0])
    pool = np.empty((n_train + n_prev + n_rem, dim), dtype=np.float64)
    pool_size = 0

    if n_train > 0:
        pool[:n_train] = train_arr
        pool_size += n_train
    if n_prev > 0:
        pool[pool_size : pool_size + n_prev] = prev_arr
        pool_size += n_prev

    selected_indices: list[int] = []
    selected_max_kernels: list[float] = []

    for offset in range(n_rem):
        idx = start_idx + offset
        v_new_norm = cand_arr[offset]

        if pool_size > 0:
            kernel_vector = np.power(pool[:pool_size] @ v_new_norm, zeta)
            max_kernel_value = float(np.max(kernel_vector))
        else:
            kernel_vector = np.empty(0, dtype=np.float64)
            max_kernel_value = float("-inf")

        if verbose_kernels:
            print(f"Kernel values for new structure {idx + 1}:")
            for j, value in enumerate(kernel_vector):
                print(f"  Kernel with training structure {j + 1}: {value:.4f}")

        is_selected = max_kernel_value < threshold
        if is_selected:
            pool[pool_size] = v_new_norm
            pool_size += 1
            selected_indices.append(idx)
            selected_max_kernels.append(max_kernel_value)
            if verbose_kernels:
                print(f"Structure {idx + 1} selected (max kernel value: {max_kernel_value:.4f})\n")
            else:
                print(f"Structure {idx + 1}/{total_n}: max_kernel={max_kernel_value:.4f} -> SELECTED")
        else:
            if verbose_kernels:
                print(f"Structure {idx + 1} not selected (max kernel value: {max_kernel_value:.4f})\n")
            else:
                print(f"Structure {idx + 1}/{total_n}: max_kernel={max_kernel_value:.4f} -> SKIPPED")

        if on_step is not None:
            on_step(idx, is_selected, max_kernel_value)

    return {
        "selected_indices": selected_indices,
        "selected_max_kernels": selected_max_kernels,
        "evaluated": n_rem,
        "resumed_pool_count": n_prev,
    }


def select_fps(
    train_norm: np.ndarray | None,
    candidate_norm: np.ndarray,
    zeta: int | float,
    target_n_structures: int,
    threshold: float = 0.9990,
    respect_threshold: bool = True,
    cold_start: bool = False,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Greedy Farthest Point Sampling in normalized SOAP kernel space."""
    cand_arr = np.asarray(candidate_norm, dtype=np.float64)
    if cand_arr.ndim == 1 and cand_arr.size > 0:
        cand_arr = cand_arr.reshape(1, -1)

    n_cand = int(cand_arr.shape[0])
    if n_cand == 0:
        return {
            "selected_indices": [],
            "selected_max_kernels": [],
            "stopped_early": False,
            "evaluated": 0,
        }

    target_k = min(int(target_n_structures), n_cand)
    selected_mask = np.zeros(n_cand, dtype=bool)
    selected_indices: list[int] = []
    selected_max_kernels: list[float | None] = []
    stopped_early = False

    if cold_start:
        # Option B deterministic cold-start: seed with frame 0
        selected_mask[0] = True
        selected_indices.append(0)
        selected_max_kernels.append(None)
        max_sim = np.power(cand_arr @ cand_arr[0], zeta).astype(np.float64)
        print(f"FPS cold-start seed: structure 1/{n_cand} (index 0) -> SELECTED")
    else:
        max_sim = np.full(n_cand, -np.inf, dtype=np.float64)
        if train_norm is not None and len(train_norm) > 0:
            train_arr = np.asarray(train_norm, dtype=np.float64)
            if train_arr.ndim == 1 and train_arr.size > 0:
                train_arr = train_arr.reshape(1, -1)
            for start in range(0, train_arr.shape[0], chunk_size):
                t_chunk = train_arr[start : start + chunk_size]
                dots = t_chunk @ cand_arr.T
                chunk_max = np.max(np.power(dots, zeta), axis=0)
                np.maximum(max_sim, chunk_max, out=max_sim)

    while len(selected_indices) < target_k:
        masked_sim = np.where(selected_mask, np.inf, max_sim)
        best_idx = int(np.argmin(masked_sim))
        best_sim = float(max_sim[best_idx])

        if respect_threshold and best_sim >= threshold:
            stopped_early = True
            print(
                f"FPS stopped early at {len(selected_indices)}/{target_k}: "
                f"minimum remaining max_kernel={best_sim:.4f} >= threshold={threshold:.4f}"
            )
            break

        selected_mask[best_idx] = True
        selected_indices.append(best_idx)
        selected_max_kernels.append(best_sim)
        print(
            f"FPS [{len(selected_indices)}/{target_k}] structure {best_idx + 1}/{n_cand}: "
            f"max_kernel={best_sim:.4f} -> SELECTED"
        )

        step_sim = np.power(cand_arr @ cand_arr[best_idx], zeta)
        np.maximum(max_sim, step_sim, out=max_sim)

    return {
        "selected_indices": selected_indices,
        "selected_max_kernels": selected_max_kernels,
        "stopped_early": stopped_early,
        "evaluated": n_cand,
    }


def write_soap_summary(path: str | Path, summary: dict[str, Any]) -> Path:
    """Write human-readable soap_summary.txt report with LF line endings."""
    kernels = [float(v) for v in summary.get("selected_max_kernels", []) if v is not None]
    if kernels:
        k_arr = np.asarray(kernels, dtype=np.float64)
        k_min = f"{float(np.min(k_arr)):.6f}"
        k_med = f"{float(np.median(k_arr)):.6f}"
        k_max = f"{float(np.max(k_arr)):.6f}"
    else:
        k_min = k_med = k_max = "N/A"

    lines = [
        "=============================================================",
        "              LEYLA soap_filter - EXECUTION SUMMARY          ",
        "=============================================================",
        f"Selection mode         : {summary.get('selection_mode', 'threshold')}",
        f"Cold-start             : {summary.get('cold_start', False)}",
        f"n_jobs                 : {summary.get('n_jobs', 1)}",
        f"Box size mode          : {summary.get('box_size_mode', 'fixed_3x3')}",
        f"Threshold / zeta       : {summary.get('threshold')} / {summary.get('zeta')}",
        f"Initial train count    : {summary.get('initial_train_count', 0)}",
        f"Resumed pool count     : {summary.get('resumed_pool_count', 0)}",
        f"Candidates evaluated   : {summary.get('evaluated', 0)}",
        f"Structures selected    : {summary.get('selected_count', 0)}",
        f"Selected max_kernel min: {k_min}",
        f"Selected max_kernel med: {k_med}",
        f"Selected max_kernel max: {k_max}",
        f"Elapsed time (s)       : {summary.get('elapsed_seconds', 0.0):.3f}",
    ]
    if summary.get("selection_mode") == "fps":
        lines.extend(
            [
                f"FPS target_n_structures: {summary.get('target_n_structures')}",
                f"FPS respect_threshold  : {summary.get('respect_threshold')}",
                f"FPS stopped_early      : {summary.get('stopped_early', False)}",
            ]
        )
    return write_text_lf(path, "\n".join(lines) + "\n")
