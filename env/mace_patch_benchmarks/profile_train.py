#!/usr/bin/env python3
"""Systematic float64 training profiler for MACE across 3 regimes and backends.

Runs realistic MACE micro-training (ScaleShiftMACE, hidden_irreps="128x0e + 128x1o",
num_interactions=2, correlation=3, float64, WeightedEnergyForcesStressLoss,
Adam/AMSGrad + EMA + grad clipping) across:
  - regime_A_small_dense (bs=16)
  - regime_B_medium_var  (bs=8)
  - regime_C_large_cell  (bs=4)

Compares side-by-side:
  - e3nn       (standard backend)
  - cueq       (enable_cueq=True, default training conv_fusion=False)
  - cueq_fused (enable_cueq=True, conv_fusion=True)

For each (regime, backend), runs:
  1. Clean timing & peak VRAM pass (5 warmup + 15 active steps, zero mid-step syncs,
     zero profiler stack overhead) using CUDA Events + wall-clock timers.
  2. torch.profiler pass (5 warmup + 15 active steps, CPU + CUDA, record_shapes=True,
     with_stack=True) with zero manual syncs inside the step.

Writes a compact, readable report to audit_bench/profile_report.txt.
"""

from __future__ import annotations

import argparse
import gc
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from common import (
    AUDIT_DIR,
    DATA_DIR,
    DEFAULT_SEED,
    REGIMES,
    build_mace_model,
    build_training_components,
    get_device,
    get_env_banner,
    is_cueq_available,
    load_regime_atomic_data,
    make_dataloader,
    set_deterministic,
)

DEFAULT_REPORT_PATH = AUDIT_DIR / "profile_report.txt"
MAX_GRAD_NORM = 10.0

# Sync / host-device transfer / dynamic-shape patterns to flag automatically
HIGH_SEV_SYNC_KEYWORDS = (
    "cudastreamsynchronize",
    "cudadevicesynchronize",
    "cudaeventsynchronize",
    "custreamsynchronize",
    "aten::item",
    "aten::_local_scalar_dense",
    "aten::tolist",
    "aten::nonzero",
    "aten::unique",
    "aten::_unique",
    "aten::masked_select",
)
TRANSFER_KEYWORDS = (
    "aten::to",
    "aten::_to_copy",
    "aten::copy_",
    "cudamemcpy",
)


@dataclass
class TimingResult:
    regime: str
    backend: str
    batch_size: int
    n_warmup: int
    n_active: int
    total_step_ms: float
    dataloader_cpu_ms: float
    collate_only_ms: float
    h2d_gpu_ms: float
    forward_gpu_ms: float
    backward_gpu_ms: float
    opt_ema_gpu_ms: float
    cpu_gap_ms: float
    peak_vram_mb: float
    error: Optional[str] = None


@dataclass
class OpEntry:
    name: str
    count: int
    self_cuda_ms: float
    total_cuda_ms: float
    self_cpu_ms: float
    total_cpu_ms: float
    stack: str


@dataclass
class SyncAnomaly:
    severity: str  # "HIGH" or "INFO"
    op_name: str
    count: int
    calls_per_step: float
    self_cpu_ms: float
    total_cpu_ms: float
    self_cuda_ms: float
    stack: str
    note: str


def _get_self_cuda_us(evt) -> float:
    """Compatibility helper for PyTorch 2.4+ (self_device_time_total) & older."""
    val = getattr(evt, "self_device_time_total", None)
    if val is not None:
        return float(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(getattr(evt, "self_cuda_time_total", 0.0))


def _get_total_cuda_us(evt) -> float:
    val = getattr(evt, "device_time_total", None)
    if val is not None:
        return float(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(getattr(evt, "cuda_time_total", 0.0))


def _shorten_path(frame: str) -> str:
    """Compact long cluster paths into readable package-relative locations."""
    s = frame.strip()
    markers = [
        "/venv_mace_opt/MACE/mace/",
        "/site-packages/",
        "/audit_bench/",
    ]
    for marker in markers:
        idx = s.find(marker)
        if idx != -1:
            prefix = "audit_bench/" if marker == "/audit_bench/" else ""
            return prefix + s[idx + len(marker) :]
    # Fallback: keep last 2 path components
    if "/" in s:
        parts = s.split("/")
        return "/".join(parts[-2:])
    return s


def _format_short_stack(stack: Sequence[str], max_frames: int = 3) -> str:
    """Format a concise Python call stack prioritizing MACE/e3nn/cuEq/audit frames."""
    if not stack:
        return "<no-python-stack>"

    cleaned: List[str] = []
    for raw in stack:
        frame = _shorten_path(str(raw))
        if not frame or frame.startswith("<"):
            continue
        cleaned.append(frame)

    if not cleaned:
        return "<cpp/cuda-internal>"

    # Prioritize domain frames over torch/nn/modules/module.py dispatch boilerplate
    priority = [
        f
        for f in cleaned
        if any(
            tok in f
            for tok in (
                "mace/",
                "cuequivariance",
                "e3nn/",
                "torch_ema/",
                "audit_bench/",
                "torch/optim/",
                "clip_grad",
            )
        )
        and "module.py" not in f
    ]
    chosen = priority[:max_frames] if priority else cleaned[:max_frames]
    return " <- ".join(chosen)


def _infinite_loader(loader) -> Iterator:
    """Cycle through a DataLoader across epochs without exhausting."""
    while True:
        for batch in loader:
            yield batch


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run_clean_timing_pass(
    regime_name: str,
    dataset,
    avg_num_neighbors: float,
    batch_size: int,
    backend: str,
    device: torch.device,
    n_warmup: int,
    n_active: int,
    num_workers: int,
    seed: int,
) -> TimingResult:
    """Measure clean step/phase timings and peak VRAM with zero profiler overhead."""
    set_deterministic(seed)
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=num_workers,
        seed=seed,
    )
    data_iter = _infinite_loader(loader)
    model = build_mace_model(
        avg_num_neighbors=avg_num_neighbors,
        device=device,
        backend=backend,
        seed=seed,
    )
    loss_fn, optimizer, ema = build_training_components(model, device=device)
    model.train()

    use_cuda = device.type == "cuda"

    # Warmup steps
    for _ in range(n_warmup):
        batch = next(data_iter)
        batch = batch.to(device, non_blocking=use_cuda)
        batch_dict = batch.to_dict()
        optimizer.zero_grad(set_to_none=True)
        output = model(
            batch_dict,
            training=True,
            compute_force=True,
            compute_virials=False,
            compute_stress=True,
        )
        loss = loss_fn(pred=output, ref=batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        optimizer.step()
        ema.update()

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # Pre-allocate CUDA events for all active steps (recording events does not sync!)
    events = (
        [
            (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(n_active)
        ]
        if use_cuda
        else []
    )
    collate_times_ms: List[float] = []
    prep_cpu_times_ms: List[float] = []
    cpu_fwd_times_ms: List[float] = []
    cpu_bwd_times_ms: List[float] = []
    cpu_opt_times_ms: List[float] = []

    t_total_start = time.perf_counter()
    for step_idx in range(n_active):
        t0 = time.perf_counter()
        batch = next(data_iter)
        t_after_dl = time.perf_counter()

        if use_cuda:
            ev_h2d, ev_fwd, ev_bwd, ev_opt, ev_end = events[step_idx]
            ev_h2d.record()

        batch = batch.to(device, non_blocking=use_cuda)
        batch_dict = batch.to_dict()
        optimizer.zero_grad(set_to_none=True)
        t_after_prep = time.perf_counter()

        if use_cuda:
            ev_fwd.record()
        output = model(
            batch_dict,
            training=True,
            compute_force=True,
            compute_virials=False,
            compute_stress=True,
        )
        loss = loss_fn(pred=output, ref=batch)
        if use_cuda:
            ev_bwd.record()
        else:
            t_after_fwd = time.perf_counter()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        if use_cuda:
            ev_opt.record()
        else:
            t_after_bwd = time.perf_counter()

        optimizer.step()
        ema.update()
        if use_cuda:
            ev_end.record()
        else:
            t_after_opt = time.perf_counter()
            cpu_fwd_times_ms.append((t_after_fwd - t_after_prep) * 1000.0)
            cpu_bwd_times_ms.append((t_after_bwd - t_after_fwd) * 1000.0)
            cpu_opt_times_ms.append((t_after_opt - t_after_bwd) * 1000.0)

        collate_times_ms.append((t_after_dl - t0) * 1000.0)
        prep_cpu_times_ms.append((t_after_prep - t0) * 1000.0)

    if use_cuda:
        torch.cuda.synchronize()
    t_total_end = time.perf_counter()

    total_step_ms = (t_total_end - t_total_start) * 1000.0 / n_active
    dataloader_cpu_ms = sum(prep_cpu_times_ms) / n_active
    collate_only_ms = sum(collate_times_ms) / n_active

    if use_cuda:
        h2d_gpu_ms = (
            sum(ev[0].elapsed_time(ev[1]) for ev in events) / n_active
        )
        forward_gpu_ms = (
            sum(ev[1].elapsed_time(ev[2]) for ev in events) / n_active
        )
        backward_gpu_ms = (
            sum(ev[2].elapsed_time(ev[3]) for ev in events) / n_active
        )
        opt_ema_gpu_ms = (
            sum(ev[3].elapsed_time(ev[4]) for ev in events) / n_active
        )
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        h2d_gpu_ms = 0.0
        forward_gpu_ms = sum(cpu_fwd_times_ms) / n_active
        backward_gpu_ms = sum(cpu_bwd_times_ms) / n_active
        opt_ema_gpu_ms = sum(cpu_opt_times_ms) / n_active
        peak_vram_mb = 0.0

    gpu_active_sum = h2d_gpu_ms + forward_gpu_ms + backward_gpu_ms + opt_ema_gpu_ms
    cpu_gap_ms = total_step_ms - gpu_active_sum

    del model, loss_fn, optimizer, ema, loader, data_iter
    _cleanup_cuda()

    return TimingResult(
        regime=regime_name,
        backend=backend,
        batch_size=batch_size,
        n_warmup=n_warmup,
        n_active=n_active,
        total_step_ms=total_step_ms,
        dataloader_cpu_ms=dataloader_cpu_ms,
        collate_only_ms=collate_only_ms,
        h2d_gpu_ms=h2d_gpu_ms,
        forward_gpu_ms=forward_gpu_ms,
        backward_gpu_ms=backward_gpu_ms,
        opt_ema_gpu_ms=opt_ema_gpu_ms,
        cpu_gap_ms=cpu_gap_ms,
        peak_vram_mb=peak_vram_mb,
    )


def _extract_profiler_analysis(
    prof: profile,
    n_active: int,
    top_k: int = 15,
) -> Tuple[List[OpEntry], List[OpEntry], List[SyncAnomaly]]:
    """Extract Top-K CUDA/CPU ops (with short Python stacks) and sync anomalies."""
    # Map each operator name to its dominant Python call stack
    stacked_avgs = prof.key_averages(group_by_stack_n=6)
    best_stack_by_cuda: Dict[str, Tuple[float, str]] = {}
    best_stack_by_cpu: Dict[str, Tuple[float, str]] = {}

    for evt in stacked_avgs:
        key = evt.key
        if key.startswith("phase::") or key.startswith("ProfilerStep"):
            continue
        stack_str = _format_short_stack(getattr(evt, "stack", []) or [])
        scuda = _get_self_cuda_us(evt)
        scpu = float(evt.self_cpu_time_total)

        prev_c = best_stack_by_cuda.get(key)
        if prev_c is None or scuda > prev_c[0]:
            best_stack_by_cuda[key] = (scuda, stack_str)
        prev_p = best_stack_by_cpu.get(key)
        if prev_p is None or scpu > prev_p[0]:
            best_stack_by_cpu[key] = (scpu, stack_str)

    # Op-level summary for Top-15 CUDA and Top-15 CPU
    flat_avgs = [
        evt
        for evt in prof.key_averages()
        if not evt.key.startswith("phase::")
        and not evt.key.startswith("ProfilerStep")
    ]

    cuda_sorted = sorted(flat_avgs, key=_get_self_cuda_us, reverse=True)[:top_k]
    cpu_sorted = sorted(
        flat_avgs, key=lambda e: float(e.self_cpu_time_total), reverse=True
    )[:top_k]

    top_cuda = [
        OpEntry(
            name=e.key,
            count=int(e.count),
            self_cuda_ms=_get_self_cuda_us(e) / 1000.0,
            total_cuda_ms=_get_total_cuda_us(e) / 1000.0,
            self_cpu_ms=float(e.self_cpu_time_total) / 1000.0,
            total_cpu_ms=float(e.cpu_time_total) / 1000.0,
            stack=best_stack_by_cuda.get(e.key, (0.0, "<n/a>"))[1],
        )
        for e in cuda_sorted
    ]
    top_cpu = [
        OpEntry(
            name=e.key,
            count=int(e.count),
            self_cuda_ms=_get_self_cuda_us(e) / 1000.0,
            total_cuda_ms=_get_total_cuda_us(e) / 1000.0,
            self_cpu_ms=float(e.self_cpu_time_total) / 1000.0,
            total_cpu_ms=float(e.cpu_time_total) / 1000.0,
            stack=best_stack_by_cpu.get(e.key, (0.0, "<n/a>"))[1],
        )
        for e in cpu_sorted
    ]

    # Automatic CPU-GPU synchronization / transfer anomaly detection
    anomalies: List[SyncAnomaly] = []
    for evt in stacked_avgs:
        key_l = evt.key.lower()
        is_high_sync = any(kw in key_l for kw in HIGH_SEV_SYNC_KEYWORDS)
        is_transfer = any(kw in key_l for kw in TRANSFER_KEYWORDS)
        if not (is_high_sync or is_transfer):
            continue

        raw_stack = getattr(evt, "stack", []) or []
        stack_str = _format_short_stack(raw_stack, max_frames=3)
        full_stack_l = " ".join(str(x).lower() for x in raw_stack)

        # Check whether an aten::to / copy_ is the expected batch.to(device) H2D transfer
        is_expected_batch_h2d = (
            is_transfer
            and not is_high_sync
            and (
                "torch_geometric/data.py" in full_stack_l
                or "torch_geometric/batch.py" in full_stack_l
                or ("profile_train.py" in full_stack_l and "mace/modules/" not in full_stack_l)
            )
        )
        # Skip negligible internal copies (<0.05 ms total CPU over all 15 steps) unless high-sev sync
        total_cpu_ms = float(evt.cpu_time_total) / 1000.0
        self_cpu_ms = float(evt.self_cpu_time_total) / 1000.0
        self_cuda_ms = _get_self_cuda_us(evt) / 1000.0
        if not is_high_sync and total_cpu_ms < 0.05 and int(evt.count) < n_active:
            continue

        if is_high_sync:
            severity = "HIGH"
            note = "Explicit sync / scalar D2H readback / dynamic-shape implicit sync"
        elif is_expected_batch_h2d:
            severity = "INFO"
            note = "Expected batch H2D transfer (batch.to(device))"
        else:
            severity = "HIGH"
            note = "In-step aten::to / copy_ / memcpy inside model/loss/optimizer"

        anomalies.append(
            SyncAnomaly(
                severity=severity,
                op_name=evt.key,
                count=int(evt.count),
                calls_per_step=float(evt.count) / float(n_active),
                self_cpu_ms=self_cpu_ms,
                total_cpu_ms=total_cpu_ms,
                self_cuda_ms=self_cuda_ms,
                stack=stack_str,
                note=note,
            )
        )

    # Sort anomalies: HIGH first, then by total_cpu_ms descending
    anomalies.sort(
        key=lambda a: (0 if a.severity == "HIGH" else 1, -a.total_cpu_ms, -a.count)
    )
    return top_cuda, top_cpu, anomalies


def run_profiler_pass(
    dataset,
    avg_num_neighbors: float,
    batch_size: int,
    backend: str,
    device: torch.device,
    n_warmup: int,
    n_active: int,
    num_workers: int,
    seed: int,
) -> Tuple[List[OpEntry], List[OpEntry], List[SyncAnomaly]]:
    """Run torch.profiler (CPU+CUDA, record_shapes=True, with_stack=True) without manual syncs."""
    set_deterministic(seed)
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=num_workers,
        seed=seed,
    )
    data_iter = _infinite_loader(loader)
    model = build_mace_model(
        avg_num_neighbors=avg_num_neighbors,
        device=device,
        backend=backend,
        seed=seed,
    )
    loss_fn, optimizer, ema = build_training_components(model, device=device)
    model.train()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    prof_sched = schedule(wait=0, warmup=n_warmup, active=n_active, repeat=1)
    total_steps = n_warmup + n_active

    with profile(
        activities=activities,
        schedule=prof_sched,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        for _ in range(total_steps):
            with record_function("phase::dataloader_h2d"):
                batch = next(data_iter)
                batch = batch.to(device, non_blocking=(device.type == "cuda"))
                batch_dict = batch.to_dict()
                optimizer.zero_grad(set_to_none=True)

            with record_function("phase::forward_loss"):
                output = model(
                    batch_dict,
                    training=True,
                    compute_force=True,
                    compute_virials=False,
                    compute_stress=True,
                )
                loss = loss_fn(pred=output, ref=batch)

            with record_function("phase::backward_clip"):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=MAX_GRAD_NORM
                )

            with record_function("phase::optimizer_ema"):
                optimizer.step()
                ema.update()

            prof.step()

    top_cuda, top_cpu, anomalies = _extract_profiler_analysis(
        prof, n_active=n_active, top_k=15
    )

    del prof, model, loss_fn, optimizer, ema, loader, data_iter
    _cleanup_cuda()
    return top_cuda, top_cpu, anomalies


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 3] + "..."


def _format_op_table(
    title: str,
    entries: List[OpEntry],
    primary: str,
) -> List[str]:
    lines: List[str] = [title]
    total_primary = sum(
        (e.self_cuda_ms if primary == "cuda" else e.self_cpu_ms) for e in entries
    )
    hdr = (
        f"{'#':>2s} | {'Operator':42s} | {'Calls':>6s} | "
        f"{'SelfCUDA(ms)':>12s} | {'TotCUDA(ms)':>11s} | "
        f"{'SelfCPU(ms)':>11s} | {'TotCPU(ms)':>10s} | Python Stack (short)"
    )
    sep = "-" * min(len(hdr) + 32, 165)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for idx, e in enumerate(entries, start=1):
        lines.append(
            f"{idx:2d} | {_truncate(e.name, 42):42s} | {e.count:6d} | "
            f"{e.self_cuda_ms:12.3f} | {e.total_cuda_ms:11.3f} | "
            f"{e.self_cpu_ms:11.3f} | {e.total_cpu_ms:10.3f} | {_truncate(e.stack, 72)}"
        )
    lines.append(sep)
    lines.append(
        f"   (Sum of Top-{len(entries)} self_{primary}_time over 15 active steps: {total_primary:.3f} ms)"
    )
    return lines


def build_report(
    regime_stats: Dict[str, Dict[str, float]],
    timings: List[TimingResult],
    profiler_ops: Dict[Tuple[str, str], Tuple[List[OpEntry], List[OpEntry]]],
    sync_anomalies: Dict[Tuple[str, str], List[SyncAnomaly]],
    n_warmup: int,
    n_active: int,
) -> str:
    lines: List[str] = []
    lines.append("=" * 128)
    lines.append("MACE FLOAT64 SYSTEMATIC PERFORMANCE AUDIT REPORT (PHASE 1 — BASELINE PROFILING)")
    lines.append("=" * 128)
    lines.append(get_env_banner())
    lines.append(
        "Model: ScaleShiftMACE | hidden_irreps='128x0e + 128x1o' | num_interactions=2 | "
        "correlation=3 | r_max=6.0 | dtype=float64"
    )
    lines.append(
        f"Training step: WeightedEnergyForcesStressLoss (E+F+S) | Adam(amsgrad=True) | "
        f"EMA(0.99) | grad_clip={MAX_GRAD_NORM} | warmup={n_warmup} + active={n_active} steps"
    )
    lines.append("")
    lines.append("DATASET REGIMES:")
    for rname, st in regime_stats.items():
        lines.append(
            f"  - {rname:22s}: configs={int(st['n_configs']):3d}, "
            f"atoms={int(st['min_atoms']):3d}-{int(st['max_atoms']):3d} (avg {st['avg_atoms']:5.1f}), "
            f"edges/cfg={st['avg_edges']:7.1f} (avg_nbr={st['avg_num_neighbors']:5.1f}), "
            f"batch_size={int(st['batch_size'])}"
        )

    # ------------------------------------------------------------------
    # SECTION A: Summary timing table
    # ------------------------------------------------------------------
    lines.append("")
    lines.append("=" * 128)
    lines.append("SECTION A — PER-STEP TIMING BREAKDOWN (ms/step) AND PEAK VRAM (CLEAN PASS, NO PROFILER OVERHEAD)")
    lines.append("=" * 128)
    hdr = (
        f"{'Regime':22s} | {'Backend':10s} | {'BS':>2s} | {'Total':>8s} | "
        f"{'DL+Prep':>8s} | {'Collate':>7s} | {'H2D_GPU':>7s} | "
        f"{'Fwd+Loss':>8s} | {'Bwd+Clip':>8s} | {'Opt+EMA':>7s} | "
        f"{'CPU_Gap':>7s} | {'VRAM(MB)':>8s} | {'Speedup':>7s}"
    )
    sep = "-" * len(hdr)
    lines.append(hdr)
    lines.append(sep)

    ref_totals: Dict[str, Tuple[str, float]] = {}
    for t in timings:
        if t.error is not None:
            continue
        if t.backend == "e3nn":
            ref_totals[t.regime] = ("e3nn", t.total_step_ms)
        elif t.regime not in ref_totals:
            ref_totals[t.regime] = (t.backend, t.total_step_ms)

    for t in timings:
        if t.error is not None:
            lines.append(
                f"{t.regime:22s} | {t.backend:10s} | {t.batch_size:2d} | ERROR: {t.error}"
            )
            continue
        ref_entry = ref_totals.get(t.regime)
        ref_ms = ref_entry[1] if ref_entry is not None else None
        speedup_str = (
            f"{ref_ms / t.total_step_ms:6.2f}x"
            if (ref_ms is not None and t.total_step_ms > 0)
            else "   N/A "
        )
        lines.append(
            f"{t.regime:22s} | {t.backend:10s} | {t.batch_size:2d} | "
            f"{t.total_step_ms:8.2f} | {t.dataloader_cpu_ms:8.2f} | "
            f"{t.collate_only_ms:7.2f} | {t.h2d_gpu_ms:7.2f} | "
            f"{t.forward_gpu_ms:8.2f} | {t.backward_gpu_ms:8.2f} | "
            f"{t.opt_ema_gpu_ms:7.2f} | {t.cpu_gap_ms:7.2f} | "
            f"{t.peak_vram_mb:8.1f} | {speedup_str:>7s}"
        )
    lines.append(sep)
    lines.append(
        "Notes: Total = uninterrupted wall-clock ms/step across 15 steps; "
        "DL+Prep = CPU wall-clock (DataLoader + batch.to + to_dict + zero_grad); "
        "Fwd+Loss / Bwd+Clip / Opt+EMA = CUDA Event GPU times; "
        "CPU_Gap = Total - (H2D_GPU + Fwd+Loss + Bwd+Clip + Opt+EMA) (positive => CPU/launch/sync overhead)."
    )

    # ------------------------------------------------------------------
    # SECTION B: Top 15 CUDA & Top 15 CPU operators for Regime B and C
    # ------------------------------------------------------------------
    lines.append("")
    lines.append("=" * 128)
    lines.append(
        f"SECTION B — TOP 15 OPERATORS BY self_cuda_time_total AND self_cpu_time_total "
        f"(REGIME B & REGIME C, {n_active} PROFILED STEPS)"
    )
    lines.append("=" * 128)
    for target_regime in ("regime_B_medium_var", "regime_C_large_cell"):
        for (reg, backend), (top_cuda, top_cpu) in profiler_ops.items():
            if reg != target_regime:
                continue
            lines.append("")
            lines.append(f">>> {reg} | backend={backend}")
            lines.extend(
                _format_op_table(
                    f"  [Top 15 by self_cuda_time_total] ({reg}, {backend})",
                    top_cuda,
                    primary="cuda",
                )
            )
            lines.append("")
            lines.extend(
                _format_op_table(
                    f"  [Top 15 by self_cpu_time_total] ({reg}, {backend})",
                    top_cpu,
                    primary="cpu",
                )
            )

    # ------------------------------------------------------------------
    # SECTION C: Automatic CPU-GPU Synchronization & Transfer Anomalies
    # ------------------------------------------------------------------
    lines.append("")
    lines.append("=" * 128)
    lines.append(
        f"SECTION C — AUTOMATIC CPU-GPU SYNCHRONIZATION & TRANSFER ANOMALY DETECTION "
        f"({n_active} PROFILED STEPS)"
    )
    lines.append("=" * 128)
    for (reg, backend), anoms in sync_anomalies.items():
        high_anoms = [a for a in anoms if a.severity == "HIGH"]
        info_anoms = [a for a in anoms if a.severity == "INFO"]
        lines.append("")
        lines.append(
            f">>> {reg} | backend={backend} | "
            f"HIGH_ALERTS={len(high_anoms)} | INFO_TRANSFERS={len(info_anoms)}"
        )
        if not anoms:
            lines.append("  No synchronization or transfer ops detected.")
            continue
        ahdr = (
            f"  {'Sev':4s} | {'Operator':28s} | {'Calls':>5s} | {'/step':>5s} | "
            f"{'SelfCPU':>8s} | {'TotCPU':>8s} | {'SelfCUDA':>8s} | Python Stack / Note"
        )
        asep = "  " + "-" * (len(ahdr) + 34)
        lines.append(asep)
        lines.append(ahdr)
        lines.append(asep)
        for a in anoms[:25]:
            lines.append(
                f"  {a.severity:4s} | {_truncate(a.op_name, 28):28s} | {a.count:5d} | "
                f"{a.calls_per_step:5.1f} | {a.self_cpu_ms:8.3f} | "
                f"{a.total_cpu_ms:8.3f} | {a.self_cuda_ms:8.3f} | "
                f"{_truncate(a.stack, 64)}"
            )
        if len(anoms) > 25:
            lines.append(f"  ... ({len(anoms) - 25} additional lower-impact entries omitted)")
        lines.append(asep)

    lines.append("")
    lines.append("=" * 128)
    lines.append("END OF REPORT")
    lines.append("=" * 128)
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile realistic MACE float64 training across 3 regimes and backends."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing synthetic .extxyz datasets.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for the text report (default: audit_bench/profile_report.txt).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=list(REGIMES.keys()),
        choices=list(REGIMES.keys()),
        help="Regimes to profile (default: all 3).",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=None,
        choices=["e3nn", "cueq", "cueq_fused"],
        help="Backends to compare (default: e3nn, cueq, and cueq_fused if available).",
    )
    parser.add_argument(
        "--warmup",
        "--warmup-steps",
        dest="warmup_steps",
        type=int,
        default=10,
        help="Number of warmup steps (default: 10).",
    )
    parser.add_argument(
        "--active-steps",
        type=int,
        default=15,
        help="Number of profiled/timed steps (default: 15).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader num_workers (default: 0, matching MACE default).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda' or 'cpu').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_deterministic(args.seed)
    device = get_device(args.device)
    cueq_ok, cueq_msg = is_cueq_available()

    if args.backends is not None:
        backends = args.backends
    else:
        backends = ["e3nn"]
        if cueq_ok:
            backends.append("cueq")
            if device.type == "cuda":
                backends.append("cueq_fused")
        else:
            print(f"[WARN] cuEquivariance unavailable ({cueq_msg}); profiling e3nn only.")

    print("=" * 100)
    print("MACE FLOAT64 TRAINING PROFILER")
    print("=" * 100)
    print(get_env_banner())
    print(
        f"Regimes: {args.regimes} | Backends: {backends} | "
        f"Steps: {args.warmup_steps} warmup + {args.active_steps} active | "
        f"num_workers={args.num_workers}"
    )
    print("-" * 100)

    regime_stats: Dict[str, Dict[str, float]] = {}
    timings: List[TimingResult] = []
    profiler_ops: Dict[Tuple[str, str], Tuple[List[OpEntry], List[OpEntry]]] = {}
    sync_anomalies: Dict[Tuple[str, str], List[SyncAnomaly]] = {}

    for regime_name in args.regimes:
        spec = REGIMES[regime_name]
        print(f"\n[LOAD] {regime_name} ({spec.description})...")
        dataset, stats = load_regime_atomic_data(regime_name, data_dir=args.data_dir)
        regime_stats[regime_name] = stats
        print(
            f"       Loaded {int(stats['n_configs'])} graphs | "
            f"avg_atoms={stats['avg_atoms']:.1f} | avg_edges={stats['avg_edges']:.1f} | "
            f"avg_nbr={stats['avg_num_neighbors']:.1f} | bs={spec.batch_size}"
        )

        for backend in backends:
            print(
                f"  [RUN] {regime_name} | backend={backend:10s} | "
                f"Pass 1 (clean timing) + Pass 2 (torch.profiler)..."
            )
            try:
                t_res = run_clean_timing_pass(
                    regime_name=regime_name,
                    dataset=dataset,
                    avg_num_neighbors=stats["avg_num_neighbors"],
                    batch_size=spec.batch_size,
                    backend=backend,
                    device=device,
                    n_warmup=args.warmup_steps,
                    n_active=args.active_steps,
                    num_workers=args.num_workers,
                    seed=args.seed,
                )
                timings.append(t_res)
                print(
                    f"        Clean timing: total={t_res.total_step_ms:.2f} ms/step | "
                    f"DL+Prep={t_res.dataloader_cpu_ms:.2f} | Fwd={t_res.forward_gpu_ms:.2f} | "
                    f"Bwd={t_res.backward_gpu_ms:.2f} | Opt+EMA={t_res.opt_ema_gpu_ms:.2f} | "
                    f"VRAM={t_res.peak_vram_mb:.1f} MB"
                )

                top_cuda, top_cpu, anoms = run_profiler_pass(
                    dataset=dataset,
                    avg_num_neighbors=stats["avg_num_neighbors"],
                    batch_size=spec.batch_size,
                    backend=backend,
                    device=device,
                    n_warmup=args.warmup_steps,
                    n_active=args.active_steps,
                    num_workers=args.num_workers,
                    seed=args.seed,
                )
                profiler_ops[(regime_name, backend)] = (top_cuda, top_cpu)
                sync_anomalies[(regime_name, backend)] = anoms
                n_high = sum(1 for a in anoms if a.severity == "HIGH")
                print(
                    f"        Profiler done: top_cuda[0]={top_cuda[0].name if top_cuda else 'N/A'} | "
                    f"HIGH sync alerts={n_high}"
                )
            except Exception as exc:  # pylint: disable=broad-except
                print(f"        [ERROR] {regime_name}/{backend} failed: {exc}")
                timings.append(
                    TimingResult(
                        regime=regime_name,
                        backend=backend,
                        batch_size=spec.batch_size,
                        n_warmup=args.warmup_steps,
                        n_active=args.active_steps,
                        total_step_ms=float("nan"),
                        dataloader_cpu_ms=float("nan"),
                        collate_only_ms=float("nan"),
                        h2d_gpu_ms=float("nan"),
                        forward_gpu_ms=float("nan"),
                        backward_gpu_ms=float("nan"),
                        opt_ema_gpu_ms=float("nan"),
                        cpu_gap_ms=float("nan"),
                        peak_vram_mb=float("nan"),
                        error=str(exc),
                    )
                )
                _cleanup_cuda()

    report_text = build_report(
        regime_stats=regime_stats,
        timings=timings,
        profiler_ops=profiler_ops,
        sync_anomalies=sync_anomalies,
        n_warmup=args.warmup_steps,
        n_active=args.active_steps,
    )
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(report_text, encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"[SAVED] Full profiling report written to: {args.report_path}")
    print("=" * 100)
    # Print Section A directly to stdout for quick inspection in SLURM log
    sec_a_start = report_text.find("SECTION A")
    sec_b_start = report_text.find("SECTION B")
    if sec_a_start != -1 and sec_b_start != -1:
        print(report_text[sec_a_start:sec_b_start].rstrip())


if __name__ == "__main__":
    main()
