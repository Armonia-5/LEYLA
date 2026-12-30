#!/usr/bin/env python3
"""Phase 1.5 Diagnostic Drilldown for MACE float64 Audit (read-only on MACE).

Investigates 3 specific findings from Phase 1 (profile_report.txt):
  1. Solve the `cueq_fused` paradox (Pass 1 = 2086 ms/step vs Pass 2 Top-15 CUDA = 1088 ms / 15 steps):
     - Step-by-step (steps 1..20) wall-clock & CUDA Event timings on `regime_B_medium_var`
       (variable shapes, Run 1 cold vs Run 2 repeat) and on a fixed-shape micro-test
       (same batch repeated 20 times) for both `cueq` and `cueq_fused`.
     - Wall-clock measurement during Pass 2 (profiled) of `cueq_fused` + full `torch.profiler`
       inspection on both a cold unseen shape and steady-state steps to pinpoint any
       autotuning / kernel compilation / slow CUDA kernel.
  2. Pinpoint exact Python `file:line` culprits inside `cueq` (`regime_C_large_cell`,
     5 warmup + 5 profiled steps) via BOTH `key_averages(group_by_stack_n=8)` AND
     PyTorch 2.x event-tree (`cpu_parent` + backward->forward `sequence_nr`) stack
     reconstruction:
     (a) 48 calls/step of `aten::item` / `aten::_local_scalar_dense` and 41 `cudaStreamSynchronize`/step.
     (b) 15 calls/step of `aten::_index_put_impl_`, `aten::scatter_add_`, `aten::gather`.
     (c) 392 `aten::mul`, 197 `aten::add_`, 161 `aten::bmm` per step grouped by MACE module/site.
  3. `torch.compile` / `torch._dynamo.explain` baseline on `cueq` (`regime_A_small_dense`
     and `regime_B_medium_var`) listing exact graph count, graph breaks, and reasons in float64.

Saves full report to `audit_bench/drilldown_report.txt`.
"""

from __future__ import annotations

import argparse
import gc
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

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
from mace.tools import torch_geometric

DEFAULT_REPORT_PATH = AUDIT_DIR / "drilldown_report.txt"
MAX_GRAD_NORM = 10.0

DOMAIN_TOKENS = (
    "mace/",
    "e3nn/",
    "cuequivariance",
    "torch_ema/",
    "audit_bench/",
    "torch/optim/",
    "clip_grad",
)


def _get_self_cuda_us(evt: Any) -> float:
    val = getattr(evt, "self_device_time_total", None)
    if val is not None:
        return float(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(getattr(evt, "self_cuda_time_total", 0.0))


def _get_total_cuda_us(evt: Any) -> float:
    val = getattr(evt, "device_time_total", None)
    if val is not None:
        return float(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(getattr(evt, "cuda_time_total", 0.0))


def _shorten_path(frame: str) -> str:
    s = frame.strip()
    for marker in (
        "/venv_mace_opt/MACE/mace/",
        "/site-packages/",
        "/audit_bench/",
    ):
        idx = s.find(marker)
        if idx != -1:
            prefix = "audit_bench/" if marker == "/audit_bench/" else ""
            return prefix + s[idx + len(marker) :]
    if "/" in s:
        parts = s.split("/")
        return "/".join(parts[-2:])
    return s


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 3] + "..."


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _infinite_loader(loader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def _clone_batch(batch: torch_geometric.batch.Batch) -> torch_geometric.batch.Batch:
    return batch.clone()


# ==============================================================================
# PyTorch 2.x Event-Tree Python Stack Reconstruction
# ==============================================================================
def _is_python_frame_event(evt: Any) -> bool:
    if getattr(evt, "is_python_function", False):
        return True
    name = getattr(evt, "name", "") or ""
    return ".py(" in name


def _collect_parent_chain(evt: Any, max_depth: int = 40) -> Tuple[str, List[str], Optional[str]]:
    """Walk evt.cpu_parent up the tree.

    Returns:
      (phase_tag, python_frames_innermost_first, bwd_node_name)
    """
    phase = "<unknown>"
    py_frames: List[str] = []
    bwd_node: Optional[str] = None
    cur = getattr(evt, "cpu_parent", None)
    depth = 0
    while cur is not None and depth < max_depth:
        name = str(getattr(cur, "name", ""))
        if name.startswith("phase::") and phase == "<unknown>":
            phase = name
        elif name.startswith("autograd::engine::evaluate_function:") and bwd_node is None:
            bwd_node = name.replace("autograd::engine::evaluate_function:", "").strip()
        elif _is_python_frame_event(cur):
            short = _shorten_path(name)
            if short and not short.startswith("<"):
                py_frames.append(short)
        cur = getattr(cur, "cpu_parent", None)
        depth += 1
    return phase, py_frames, bwd_node


def _find_bw_parent(evt: Any) -> Optional[Any]:
    cur = evt
    for _ in range(40):
        if cur is None:
            return None
        if getattr(cur, "scope", 0) == 1:  # RecordScope::BACKWARD_FUNCTION
            return cur
        cur = getattr(cur, "cpu_parent", None)
    return None


def _filter_domain_frames(frames: Sequence[str], max_frames: int = 5) -> List[str]:
    """Filter frames to highlight MACE/e3nn/cuEq/EMA/optim/audit call sites."""
    domain = [
        f
        for f in frames
        if any(tok in f for tok in DOMAIN_TOKENS)
        and "nn/modules/module.py" not in f
        and "profiler/profiler.py" not in f
    ]
    if domain:
        return domain[:max_frames]
    non_boiler = [
        f
        for f in frames
        if "nn/modules/module.py" not in f
        and "profiler/profiler.py" not in f
        and "<built-in" not in f
    ]
    return non_boiler[:max_frames] if non_boiler else list(frames[:max_frames])


def build_event_stack_index(events: Sequence[Any]) -> Dict[int, Tuple[str, str]]:
    """Build exact (phase, formatted_python_stack) for every FunctionEvent in prof.events().

    In PyTorch 2.x Kineto profiler with `with_stack=True`, eager Python frames are
    recorded as `is_python_function` parent events in `evt.cpu_parent` rather than
    in `evt.stack`. For backward events running on the C++ autograd thread, we map
    `(bw_parent.sequence_nr, bw_parent.fwd_thread)` back to the forward op's Python stack.
    """
    fwd_stack_by_seq: Dict[Tuple[int, int], List[str]] = {}
    for evt in events:
        if _is_python_frame_event(evt):
            continue
        if _find_bw_parent(evt) is not None:
            continue
        seq = getattr(evt, "sequence_nr", -1)
        thr = getattr(evt, "thread", -1)
        if seq is None or seq < 0:
            continue
        key = (int(seq), int(thr))
        if key in fwd_stack_by_seq:
            continue
        # Combine evt.stack (JIT) + parent chain (eager)
        _, pframes, _ = _collect_parent_chain(evt)
        jit_frames = [_shorten_path(s) for s in (getattr(evt, "stack", None) or []) if s]
        combined = pframes if pframes else jit_frames
        if combined:
            fwd_stack_by_seq[key] = combined

    result: Dict[int, Tuple[str, str]] = {}
    for evt in events:
        phase, pframes, bwd_node = _collect_parent_chain(evt)
        jit_frames = [_shorten_path(s) for s in (getattr(evt, "stack", None) or []) if s]
        frames = pframes if pframes else jit_frames

        bwp = _find_bw_parent(evt)
        if bwp is not None:
            bwd_label = bwd_node or str(getattr(bwp, "name", "Backward")).replace(
                "autograd::engine::evaluate_function:", ""
            ).strip()
            fwd_thr = getattr(bwp, "fwd_thread", None)
            seq = getattr(bwp, "sequence_nr", -1)
            fwd_frames: List[str] = []
            if fwd_thr is not None and seq is not None and seq >= 0:
                fwd_frames = fwd_stack_by_seq.get((int(seq), int(fwd_thr)), [])
            if fwd_frames:
                chosen = _filter_domain_frames(fwd_frames, max_frames=4)
                stack_str = f"[BWD:{bwd_label}] <- " + " <- ".join(chosen)
            elif frames:
                chosen = _filter_domain_frames(frames, max_frames=4)
                stack_str = f"[BWD:{bwd_label}] <- " + " <- ".join(chosen)
            else:
                stack_str = f"[BWD:{bwd_label}] <no-fwd-stack>"
            if phase == "<unknown>":
                phase = "phase::autograd_bwd"
        else:
            if frames:
                chosen = _filter_domain_frames(frames, max_frames=5)
                stack_str = " <- ".join(chosen)
            else:
                stack_str = "<no-python-stack>"

        result[id(evt)] = (phase, stack_str)
    return result


# ==============================================================================
# TASK 1: Solve the `cueq_fused` Mystery
# ==============================================================================
@dataclass
class StepRecord:
    step: int
    n_nodes: int
    n_edges: int
    wall_ms: float
    dl_cpu_ms: float
    fwd_gpu_ms: float
    bwd_gpu_ms: float
    opt_gpu_ms: float
    vram_mb: float


def _run_step_by_step(
    batches: List[torch_geometric.batch.Batch],
    avg_num_neighbors: float,
    backend: str,
    device: torch.device,
    seed: int,
    reuse_model: Optional[Tuple[Any, Any, Any, Any]] = None,
) -> Tuple[List[StepRecord], Tuple[Any, Any, Any, Any]]:
    """Run step-by-step timing with per-step sync to capture exact wall + CUDA Event per step."""
    if reuse_model is None:
        set_deterministic(seed)
        model = build_mace_model(
            avg_num_neighbors=avg_num_neighbors,
            device=device,
            backend=backend,
            seed=seed,
        )
        loss_fn, optimizer, ema = build_training_components(model, device=device)
    else:
        model, loss_fn, optimizer, ema = reuse_model

    model.train()
    use_cuda = device.type == "cuda"
    records: List[StepRecord] = []

    for idx, cpu_batch in enumerate(batches, start=1):
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        batch = cpu_batch.clone().to(device)
        batch_dict = batch.to_dict()
        optimizer.zero_grad(set_to_none=True)
        n_nodes = int(batch.positions.shape[0])
        n_edges = int(batch.edge_index.shape[1])
        t_after_prep = time.perf_counter()

        ev_fwd = torch.cuda.Event(enable_timing=True) if use_cuda else None
        ev_bwd = torch.cuda.Event(enable_timing=True) if use_cuda else None
        ev_opt = torch.cuda.Event(enable_timing=True) if use_cuda else None
        ev_end = torch.cuda.Event(enable_timing=True) if use_cuda else None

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

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        if use_cuda:
            ev_opt.record()

        optimizer.step()
        ema.update()
        if use_cuda:
            ev_end.record()
            torch.cuda.synchronize()

        t_end = time.perf_counter()
        wall_ms = (t_end - t0) * 1000.0
        dl_ms = (t_after_prep - t0) * 1000.0
        fwd_ms = ev_fwd.elapsed_time(ev_bwd) if use_cuda else 0.0
        bwd_ms = ev_bwd.elapsed_time(ev_opt) if use_cuda else 0.0
        opt_ms = ev_opt.elapsed_time(ev_end) if use_cuda else 0.0
        vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if use_cuda else 0.0
        )
        records.append(
            StepRecord(
                step=idx,
                n_nodes=n_nodes,
                n_edges=n_edges,
                wall_ms=wall_ms,
                dl_cpu_ms=dl_ms,
                fwd_gpu_ms=fwd_ms,
                bwd_gpu_ms=bwd_ms,
                opt_gpu_ms=opt_ms,
                vram_mb=vram_mb,
            )
        )

    return records, (model, loss_fn, optimizer, ema)


def _format_step_table(title: str, records: List[StepRecord]) -> List[str]:
    lines = [title]
    hdr = (
        f"  {'Step':>4s} | {'Nodes':>5s} | {'Edges':>6s} | {'Wall(ms)':>9s} | "
        f"{'Prep(ms)':>8s} | {'Fwd(ms)':>8s} | {'Bwd(ms)':>8s} | "
        f"{'Opt(ms)':>7s} | {'GPU_Sum':>8s} | {'Gap(ms)':>8s} | {'VRAM(MB)':>8s}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for r in records:
        gsum = r.fwd_gpu_ms + r.bwd_gpu_ms + r.opt_gpu_ms
        gap = r.wall_ms - gsum
        lines.append(
            f"  {r.step:4d} | {r.n_nodes:5d} | {r.n_edges:6d} | {r.wall_ms:9.2f} | "
            f"{r.dl_cpu_ms:8.2f} | {r.fwd_gpu_ms:8.2f} | {r.bwd_gpu_ms:8.2f} | "
            f"{r.opt_gpu_ms:7.2f} | {gsum:8.2f} | {gap:8.2f} | {r.vram_mb:8.1f}"
        )
    lines.append(sep)
    w_all = [r.wall_ms for r in records]
    w_tail = [r.wall_ms for r in records[5:]] if len(records) > 5 else w_all
    lines.append(
        f"  Summary: step1={w_all[0]:.2f} ms | mean(1..{len(w_all)})={sum(w_all)/len(w_all):.2f} ms | "
        f"mean(6..{len(w_all)})={sum(w_tail)/len(w_tail):.2f} ms | "
        f"min={min(w_tail):.2f} ms | max={max(w_tail):.2f} ms"
    )
    return lines


def _inspect_cueq_autotune_info() -> List[str]:
    """Read-only introspection of cuequivariance_ops_torch caching/autotuning config."""
    lines: List[str] = ["  [cuEquivariance Introspection (read-only)]"]
    try:
        import os
        import cuequivariance as cue
        import cuequivariance_torch as cuet
        import cuequivariance_ops_torch as cueops

        lines.append(f"  - cuequivariance.__version__           = {getattr(cue, '__version__', '?')}")
        lines.append(f"  - cuequivariance_torch.__version__     = {getattr(cuet, '__version__', '?')}")
        lines.append(f"  - cuequivariance_ops_torch.__version__ = {getattr(cueops, '__version__', '?')}")
        env_hits = {k: v for k, v in os.environ.items() if "CUEQ" in k.upper() or "AUTO" in k.upper()}
        lines.append(f"  - Relevant env vars: {env_hits if env_hits else '(none set)'}")

        # Inspect segmented_polynomial / autotune modules if exposed
        sub_attrs = [a for a in dir(cueops) if "tune" in a.lower() or "cache" in a.lower() or "poly" in a.lower()]
        lines.append(f"  - cuequivariance_ops_torch attrs (tune/cache/poly): {sub_attrs[:20]}")
        try:
            from cuequivariance_ops_torch import segmented_polynomials as sp_mod

            sp_attrs = [a for a in dir(sp_mod) if not a.startswith("__")]
            lines.append(f"  - segmented_polynomials attrs: {sp_attrs[:25]}")
        except Exception:
            pass
    except Exception as exc:
        lines.append(f"  - Introspection failed: {exc}")
    return lines


def run_task1_cueq_fused_mystery(
    data_dir: Path,
    device: torch.device,
    seed: int,
) -> List[str]:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append("TASK 1 — SOLVING THE `cueq_fused` MYSTERY (2086 ms/step in Pass 1 vs 1088 ms/15 steps in Pass 2)")
    lines.append("=" * 124)
    lines.extend(_inspect_cueq_autotune_info())
    lines.append("")

    dataset_b, stats_b = load_regime_atomic_data("regime_B_medium_var", data_dir=data_dir)
    avg_nbr_b = stats_b["avg_num_neighbors"]
    bs_b = REGIMES["regime_B_medium_var"].batch_size

    # Materialize deterministic 20 variable-shape batches on CPU
    set_deterministic(seed)
    loader_b = make_dataloader(
        dataset_b,
        batch_size=bs_b,
        shuffle=True,
        drop_last=True,
        pin_memory=False,
        num_workers=0,
        seed=seed,
    )
    it_b = _infinite_loader(loader_b)
    var_batches_20 = [next(it_b) for _ in range(20)]

    # Build a distinct unseen fixed batch (different slice of configs -> unique (nodes, edges)!)
    fixed_batch_base = torch_geometric.batch.Batch.from_data_list(dataset_b[110 : 110 + bs_b])
    fixed_batches_20 = [fixed_batch_base for _ in range(20)]

    # Distinct unseen batch for single-step cold profiler capture
    cold_unseen_batch = torch_geometric.batch.Batch.from_data_list(dataset_b[130 : 130 + bs_b])

    # 1A-i: Variable shapes, cueq (unfused)
    print("[TASK 1A] Running step-by-step variable-shape (regime_B) for cueq...")
    rec_var_cueq, bundle = _run_step_by_step(var_batches_20, avg_nbr_b, "cueq", device, seed)
    del bundle
    _cleanup_cuda()
    lines.extend(_format_step_table("[1A-1] Variable shapes (regime_B_medium_var, bs=8) — backend=cueq (steps 1..20)", rec_var_cueq))
    lines.append("")

    # 1A-ii: Variable shapes, cueq_fused Run 1 (COLD — first time seeing these 20 shapes!)
    print("[TASK 1A] Running step-by-step variable-shape (regime_B) for cueq_fused (Run 1 COLD)...")
    rec_var_fused_r1, bundle_fused = _run_step_by_step(
        var_batches_20, avg_nbr_b, "cueq_fused", device, seed
    )
    lines.extend(
        _format_step_table(
            "[1A-2] Variable shapes (regime_B_medium_var, bs=8) — backend=cueq_fused RUN 1 (COLD, steps 1..20)",
            rec_var_fused_r1,
        )
    )
    lines.append("")

    # 1A-iii: Variable shapes, cueq_fused Run 2 (SAME 20 batches repeated in same process -> tests autotune cache!)
    print("[TASK 1A] Running step-by-step variable-shape (regime_B) for cueq_fused (Run 2 REPEAT)...")
    rec_var_fused_r2, bundle_fused = _run_step_by_step(
        var_batches_20, avg_nbr_b, "cueq_fused", device, seed, reuse_model=bundle_fused
    )
    del bundle_fused
    _cleanup_cuda()
    lines.extend(
        _format_step_table(
            "[1A-3] Variable shapes (regime_B_medium_var, bs=8) — backend=cueq_fused RUN 2 (REPEAT SAME 20 BATCHES)",
            rec_var_fused_r2,
        )
    )
    lines.append("")

    # 1B-i: Fixed shape (same batch repeated 20 times), cueq
    print("[TASK 1B] Running step-by-step fixed-shape micro-test for cueq...")
    rec_fix_cueq, bundle = _run_step_by_step(fixed_batches_20, avg_nbr_b, "cueq", device, seed)
    del bundle
    _cleanup_cuda()
    lines.extend(
        _format_step_table(
            f"[1B-1] Fixed shape (nodes={fixed_batch_base.positions.shape[0]}, "
            f"edges={fixed_batch_base.edge_index.shape[1]}, repeated 20x) — backend=cueq",
            rec_fix_cueq,
        )
    )
    lines.append("")

    # 1B-ii: Fixed shape (unseen shape repeated 20 times), cueq_fused
    print("[TASK 1B] Running step-by-step fixed-shape micro-test for cueq_fused...")
    rec_fix_fused, bundle = _run_step_by_step(
        fixed_batches_20, avg_nbr_b, "cueq_fused", device, seed
    )
    del bundle
    _cleanup_cuda()
    lines.extend(
        _format_step_table(
            f"[1B-2] Fixed shape (UNSEEN shape nodes={fixed_batch_base.positions.shape[0]}, "
            f"edges={fixed_batch_base.edge_index.shape[1]}, repeated 20x) — backend=cueq_fused",
            rec_fix_fused,
        )
    )
    lines.append("")

    # 1C-i: Profile 1 step of a BRAND-NEW UNSEEN shape with cueq_fused (to catch autotuning / JIT / kernel inside profiler!)
    print("[TASK 1C-1] Profiling 1 COLD unseen-shape step on cueq_fused...")
    set_deterministic(seed)
    model_cold = build_mace_model(avg_nbr_b, device=device, backend="cueq_fused", seed=seed)
    loss_cold, opt_cold, ema_cold = build_training_components(model_cold, device=device)
    model_cold.train()
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if device.type == "cuda" else [ProfilerActivity.CPU]

    torch.cuda.synchronize()
    t_c0 = time.perf_counter()
    with profile(activities=activities, record_shapes=True, with_stack=True) as prof_cold:
        with record_function("phase::dataloader_h2d"):
            b_gpu = cold_unseen_batch.clone().to(device)
            b_dict = b_gpu.to_dict()
            opt_cold.zero_grad(set_to_none=True)
        with record_function("phase::forward_loss"):
            out = model_cold(
                b_dict, training=True, compute_force=True, compute_virials=False, compute_stress=True
            )
            loss = loss_cold(pred=out, ref=b_gpu)
        with record_function("phase::backward_clip"):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_cold.parameters(), max_norm=MAX_GRAD_NORM)
        with record_function("phase::optimizer_ema"):
            opt_cold.step()
            ema_cold.update()
    torch.cuda.synchronize()
    t_c1 = time.perf_counter()
    cold_wall_ms = (t_c1 - t_c0) * 1000.0

    cold_events = prof_cold.events()
    cold_stack_idx = build_event_stack_index(cold_events)
    cold_total_cuda_ms = sum(_get_self_cuda_us(e) for e in prof_cold.key_averages() if not e.key.startswith("phase::")) / 1000.0
    lines.append(
        f"[1C-1] COLD UNSEEN-SHAPE 1-STEP PROFILE (cueq_fused, nodes={cold_unseen_batch.positions.shape[0]}, "
        f"edges={cold_unseen_batch.edge_index.shape[1]})"
    )
    lines.append(
        f"  Real wall-clock (with profiler): {cold_wall_ms:.2f} ms | "
        f"Sum(all self_cuda_time): {cold_total_cuda_ms:.2f} ms"
    )
    lines.extend(_format_tree_op_top(cold_events, cold_stack_idx, n_steps=1, sort_by="cuda", top_k=15,
                                     title="  Cold step — Top 15 by self_cuda_time_total (event-tree attributed):"))
    lines.extend(_format_tree_op_top(cold_events, cold_stack_idx, n_steps=1, sort_by="cpu", top_k=15,
                                     title="  Cold step — Top 15 by self_cpu_time_total (event-tree attributed):"))
    # Also report Top 12 Python function frames by cpu_time_total on the cold step (catches autotuning/JIT!)
    py_agg: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for ev in cold_events:
        if _is_python_frame_event(ev):
            nm = _shorten_path(str(getattr(ev, "name", "")))
            if any(tok in nm for tok in ("cuequivariance", "mace/", "e3nn/", "audit_bench/")):
                r = py_agg[nm]
                r[0] += 1.0
                r[1] += float(getattr(ev, "self_cpu_time_total", 0.0)) / 1000.0
                r[2] += float(getattr(ev, "cpu_time_total", 0.0)) / 1000.0
    if py_agg:
        lines.append("  Cold step — Top 12 domain Python functions by total CPU time (catches autotuning/JIT):")
        for rk, (fn, vals) in enumerate(sorted(py_agg.items(), key=lambda kv: -kv[1][2])[:12], start=1):
            lines.append(
                f"    {rk:2d}. calls={int(vals[0]):4d} | self={vals[1]:8.2f} ms | "
                f"total={vals[2]:8.2f} ms | {fn}"
            )
    del prof_cold, model_cold, loss_cold, opt_cold, ema_cold
    _cleanup_cuda()
    lines.append("")

    # 1C-ii: Pass 2 profiled run (5 warmup + 15 active on var_batches_20) measuring REAL wall-clock during active window!
    print("[TASK 1C-2] Running Pass 2 profiled window (5 warmup + 15 active) on cueq_fused with real wall-clock...")
    set_deterministic(seed)
    model_p2 = build_mace_model(avg_nbr_b, device=device, backend="cueq_fused", seed=seed)
    loss_p2, opt_p2, ema_p2 = build_training_components(model_p2, device=device)
    model_p2.train()

    prof_sched = schedule(wait=0, warmup=5, active=15, repeat=1)
    active_step_walls: List[float] = []

    with profile(
        activities=activities,
        schedule=prof_sched,
        record_shapes=True,
        with_stack=True,
    ) as prof_p2:
        for s_idx, cpu_b in enumerate(var_batches_20):
            ts0 = time.perf_counter()
            with record_function("phase::dataloader_h2d"):
                b_gpu = cpu_b.clone().to(device)
                b_dict = b_gpu.to_dict()
                opt_p2.zero_grad(set_to_none=True)
            with record_function("phase::forward_loss"):
                out = model_p2(
                    b_dict, training=True, compute_force=True, compute_virials=False, compute_stress=True
                )
                loss = loss_p2(pred=out, ref=b_gpu)
            with record_function("phase::backward_clip"):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_p2.parameters(), max_norm=MAX_GRAD_NORM)
            with record_function("phase::optimizer_ema"):
                opt_p2.step()
                ema_p2.update()
            prof_p2.step()
            ts1 = time.perf_counter()
            if s_idx >= 5:
                active_step_walls.append((ts1 - ts0) * 1000.0)

    p2_wall_mean = sum(active_step_walls) / len(active_step_walls)
    p2_events = prof_p2.events()
    p2_stack_idx = build_event_stack_index(p2_events)
    p2_flat = [
        e for e in prof_p2.key_averages()
        if not e.key.startswith("phase::") and not e.key.startswith("ProfilerStep")
    ]
    # Note: CUDA kernels vs ATen ops double-count if summed naively; separate CUDA kernel events!
    p2_cuda_kernel_ms = sum(
        _get_self_cuda_us(e) for e in p2_flat if e.device_type == torch.autograd.DeviceType.CUDA
    ) / 1000.0
    p2_cpu_op_cuda_ms = sum(
        _get_self_cuda_us(e) for e in p2_flat if e.device_type == torch.autograd.DeviceType.CPU
    ) / 1000.0

    lines.append("[1C-2] PASS 2 PROFILED RUN (cueq_fused, regime_B, 5 warmup + 15 active — same shapes as Run 1)")
    lines.append(
        f"  Real wall-clock during 15 active profiled steps: mean={p2_wall_mean:.2f} ms/step "
        f"(total={sum(active_step_walls):.2f} ms, min={min(active_step_walls):.2f}, max={max(active_step_walls):.2f})"
    )
    lines.append(
        f"  Profiler GPU kernel sum (CUDA events, 15 steps): {p2_cuda_kernel_ms:.2f} ms ({p2_cuda_kernel_ms/15.0:.2f} ms/step)"
    )
    lines.append(
        f"  Profiler ATen self_cuda sum (CPU events, 15 steps): {p2_cpu_op_cuda_ms:.2f} ms ({p2_cpu_op_cuda_ms/15.0:.2f} ms/step)"
    )
    lines.extend(
        _format_tree_op_top(
            p2_events,
            p2_stack_idx,
            n_steps=15,
            sort_by="cuda",
            top_k=15,
            title="  Pass 2 (cueq_fused) — Top 15 by self_cuda_time_total (event-tree attributed):",
        )
    )
    del prof_p2, model_p2, loss_p2, opt_p2, ema_p2
    _cleanup_cuda()
    return lines


def _format_tree_op_top(
    events: Sequence[Any],
    stack_idx: Dict[int, Tuple[str, str]],
    n_steps: int,
    sort_by: str,
    top_k: int,
    title: str,
) -> List[str]:
    """Aggregate raw FunctionEvents by (op_name, phase, python_stack) and format Top-K."""
    agg: Dict[Tuple[str, str, str], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    # [count, self_cuda_us, self_cpu_us, total_cpu_us]
    for evt in events:
        if _is_python_frame_event(evt):
            continue
        name = str(getattr(evt, "name", ""))
        if name.startswith("phase::") or name.startswith("ProfilerStep") or name.startswith("nn.Module:"):
            continue
        phase, stack = stack_idx.get(id(evt), ("<unknown>", "<no-python-stack>"))
        rec = agg[(name, phase, stack)]
        rec[0] += 1.0
        rec[1] += _get_self_cuda_us(evt)
        rec[2] += float(getattr(evt, "self_cpu_time_total", 0.0))
        rec[3] += float(getattr(evt, "cpu_time_total", 0.0))

    metric_idx = 1 if sort_by == "cuda" else 2
    items = sorted(agg.items(), key=lambda kv: kv[1][metric_idx], reverse=True)[:top_k]

    lines = [title]
    hdr = (
        f"  {'#':>2s} | {'Operator':34s} | {'Calls':>5s} | {'/stp':>5s} | "
        f"{'SelfCUDA':>9s} | {'SelfCPU':>8s} | {'TotCPU':>8s} | {'Phase':18s} | Python Stack"
    )
    sep = "  " + "-" * (len(hdr) + 34)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for rank, ((name, phase, stack), vals) in enumerate(items, start=1):
        cnt, scuda_us, scpu_us, tcpu_us = vals
        lines.append(
            f"  {rank:2d} | {_truncate(name, 34):34s} | {int(cnt):5d} | {cnt/n_steps:5.1f} | "
            f"{scuda_us/1000.0:9.3f} | {scpu_us/1000.0:8.3f} | {tcpu_us/1000.0:8.3f} | "
            f"{_truncate(phase.replace('phase::', ''), 18):18s} | {_truncate(stack, 80)}"
        )
    lines.append(sep)
    return lines


# ==============================================================================
# TASK 2: Pinpoint Exact `file:line` Culprits Inside `cueq` (Regime C)
# ==============================================================================
def _group_target_ops_by_stack(
    events: Sequence[Any],
    stack_idx: Dict[int, Tuple[str, str]],
    target_names: Sequence[str],
    n_steps: int,
    top_k: int = 20,
    include_shapes: bool = False,
) -> List[str]:
    """Group matching events by (op, phase, python_stack[, shape]) using the event tree."""
    target_set = set(target_names)
    agg: Dict[Tuple[str, ...], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    total_calls = 0

    for evt in events:
        if _is_python_frame_event(evt):
            continue
        name = str(getattr(evt, "name", ""))
        if name not in target_set:
            continue
        total_calls += 1
        phase, stack = stack_idx.get(id(evt), ("<unknown>", "<no-python-stack>"))
        if include_shapes:
            raw_shapes = getattr(evt, "input_shapes", None) or []
            shape_str = str(raw_shapes[:3]) if raw_shapes else "[]"
            key = (name, phase, shape_str, stack)
        else:
            key = (name, phase, stack)
        rec = agg[key]
        rec[0] += 1.0
        rec[1] += _get_self_cuda_us(evt)
        rec[2] += float(getattr(evt, "self_cpu_time_total", 0.0))
        rec[3] += float(getattr(evt, "cpu_time_total", 0.0))

    items = sorted(agg.items(), key=lambda kv: (-kv[1][1], -kv[1][3], -kv[1][0]))
    lines: List[str] = [
        f"  Total matched events over {n_steps} active steps: {total_calls} "
        f"({total_calls / n_steps:.1f} calls/step) across {len(items)} distinct call sites"
    ]
    if include_shapes:
        hdr = (
            f"  {'#':>2s} | {'Operator':24s} | {'Calls':>5s} | {'/stp':>5s} | "
            f"{'SelfCUDA':>9s} | {'TotCPU':>8s} | {'Phase':15s} | {'Shapes':24s} | Python Stack (file:line)"
        )
    else:
        hdr = (
            f"  {'#':>2s} | {'Operator':26s} | {'Calls':>5s} | {'/stp':>5s} | "
            f"{'SelfCUDA':>9s} | {'SelfCPU':>8s} | {'TotCPU':>8s} | {'Phase':15s} | Python Stack (file:line)"
        )
    sep = "  " + "-" * (len(hdr) + 38)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for rank, (key, vals) in enumerate(items[:top_k], start=1):
        cnt, scuda_us, scpu_us, tcpu_us = vals
        if include_shapes:
            op_name, phase, shape_str, stack = key
            lines.append(
                f"  {rank:2d} | {_truncate(op_name, 24):24s} | {int(cnt):5d} | {cnt/n_steps:5.1f} | "
                f"{scuda_us/1000.0:9.3f} | {tcpu_us/1000.0:8.3f} | "
                f"{_truncate(phase.replace('phase::', ''), 15):15s} | "
                f"{_truncate(shape_str, 24):24s} | {stack}"
            )
        else:
            op_name, phase, stack = key
            lines.append(
                f"  {rank:2d} | {_truncate(op_name, 26):26s} | {int(cnt):5d} | {cnt/n_steps:5.1f} | "
                f"{scuda_us/1000.0:9.3f} | {scpu_us/1000.0:8.3f} | {tcpu_us/1000.0:8.3f} | "
                f"{_truncate(phase.replace('phase::', ''), 15):15s} | {stack}"
            )
    if len(items) > top_k:
        rem_calls = sum(int(v[0]) for _, v in items[top_k:])
        rem_cuda = sum(v[1] for _, v in items[top_k:]) / 1000.0
        lines.append(
            f"  ... ({len(items) - top_k} lower-ranked call sites omitted: "
            f"{rem_calls} calls, {rem_cuda:.3f} ms SelfCUDA)"
        )
    lines.append(sep)
    return lines


def _summarize_microkernels_by_module(
    events: Sequence[Any],
    stack_idx: Dict[int, Tuple[str, str]],
    target_names: Sequence[str],
    n_steps: int,
) -> List[str]:
    """Summarize aten::mul / aten::add_ / aten::bmm grouped by top MACE/domain file."""
    target_set = set(target_names)
    # bucket -> [mul_calls, add_calls, bmm_calls, total_self_cuda_ms, total_self_cpu_ms]
    buckets: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])

    for evt in events:
        if _is_python_frame_event(evt):
            continue
        name = str(getattr(evt, "name", ""))
        if name not in target_set:
            continue
        phase, stack = stack_idx.get(id(evt), ("<unknown>", "<no-python-stack>"))
        # Pick the primary file/module label from the stack
        first_frame = stack.split(" <- ")[0]
        if first_frame.startswith("[BWD:") and " <- " in stack:
            # Attribute backward micro-kernels to the forward file:func + [BWD]
            parts = stack.split(" <- ")
            file_part = parts[1].split(":")[0] if len(parts) > 1 else parts[0]
            bucket = f"{file_part} [BWD]"
        else:
            bucket = first_frame.split(":")[0] if ":" in first_frame else first_frame
        b = buckets[bucket]
        if name == "aten::mul":
            b[0] += 1.0
        elif name == "aten::add_":
            b[1] += 1.0
        elif name == "aten::bmm":
            b[2] += 1.0
        b[3] += _get_self_cuda_us(evt) / 1000.0
        b[4] += float(getattr(evt, "self_cpu_time_total", 0.0)) / 1000.0

    items = sorted(buckets.items(), key=lambda kv: -(kv[1][0] + kv[1][1] + kv[1][2]))
    lines = ["  [Module / File Rollup of aten::mul + aten::add_ + aten::bmm (per step)]"]
    hdr = (
        f"  {'Source File / Line (Fwd or Bwd)':56s} | {'mul/s':>6s} | {'add_/s':>6s} | "
        f"{'bmm/s':>6s} | {'Sum/s':>6s} | {'SelfCUDA(ms)':>12s} | {'SelfCPU(ms)':>11s}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for bucket, vals in items[:25]:
        mul_s, add_s, bmm_s = vals[0] / n_steps, vals[1] / n_steps, vals[2] / n_steps
        lines.append(
            f"  {_truncate(bucket, 56):56s} | {mul_s:6.1f} | {add_s:6.1f} | "
            f"{bmm_s:6.1f} | {mul_s+add_s+bmm_s:6.1f} | {vals[3]:12.3f} | {vals[4]:11.3f}"
        )
    lines.append(sep)
    return lines


def run_task2_cueq_culprits(
    data_dir: Path,
    device: torch.device,
    seed: int,
    n_warmup: int = 5,
    n_active: int = 5,
) -> List[str]:
    print("[TASK 2] Profiling cueq on regime_C_large_cell (5 warmup + 5 active) for exact file:line culprits...")
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append(
        f"TASK 2 — EXACT PYTHON CALL-SITE ATTRIBUTION INSIDE `cueq` "
        f"(regime_C_large_cell, {n_warmup} warmup + {n_active} profiled steps)"
    )
    lines.append("=" * 124)

    dataset_c, stats_c = load_regime_atomic_data("regime_C_large_cell", data_dir=data_dir)
    bs_c = REGIMES["regime_C_large_cell"].batch_size
    avg_nbr_c = stats_c["avg_num_neighbors"]

    set_deterministic(seed)
    loader_c = make_dataloader(
        dataset_c,
        batch_size=bs_c,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=0,
        seed=seed,
    )
    data_iter = _infinite_loader(loader_c)
    model = build_mace_model(avg_nbr_c, device=device, backend="cueq", seed=seed)
    loss_fn, optimizer, ema = build_training_components(model, device=device)
    model.train()

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if device.type == "cuda" else [ProfilerActivity.CPU]
    prof_sched = schedule(wait=0, warmup=n_warmup, active=n_active, repeat=1)

    with profile(
        activities=activities,
        schedule=prof_sched,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        for _ in range(n_warmup + n_active):
            with record_function("phase::dataloader_h2d"):
                batch = next(data_iter)
                batch = batch.to(device)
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)

            with record_function("phase::optimizer_ema"):
                optimizer.step()
                ema.update()

            prof.step()

    raw_events = prof.events()
    stack_idx = build_event_stack_index(raw_events)

    # Diagnostic sanity check: how many events have non-empty stacks from key_averages(group_by_stack_n=8) vs event tree?
    ka_stack = prof.key_averages(group_by_stack_n=8)
    n_ka_with_stack = sum(1 for e in ka_stack if getattr(e, "stack", None))
    n_tree_py_frames = sum(1 for e in raw_events if _is_python_frame_event(e))
    lines.append(
        f"Profiler tree stats: total_events={len(raw_events)} | "
        f"python_frame_events={n_tree_py_frames} | "
        f"key_averages(group_by_stack_n=8)_with_native_stack={n_ka_with_stack}/{len(ka_stack)}"
    )
    lines.append(
        "(PyTorch 2.14 eager Python tracer emits Python frames as `cpu_parent` tree nodes rather than "
        "`kineto_event.stack()`; below uses full `cpu_parent` + backward->forward `sequence_nr` attribution.)"
    )
    lines.append("")

    # (2a) aten::item / aten::_local_scalar_dense / cudaStreamSynchronize
    lines.append("-" * 124)
    lines.append("TASK 2(a) — `aten::item`, `aten::_local_scalar_dense`, AND `cudaStreamSynchronize` CALL SITES")
    lines.append("-" * 124)
    lines.extend(
        _group_target_ops_by_stack(
            raw_events,
            stack_idx,
            target_names=("aten::item", "aten::_local_scalar_dense"),
            n_steps=n_active,
            top_k=25,
            include_shapes=False,
        )
    )
    lines.append("")
    lines.append("  [cudaStreamSynchronize call sites (including parent ATen op + Python stack)]")
    # For cudaStreamSynchronize, also capture immediate non-python ATen parent!
    sync_agg: Dict[Tuple[str, str, str], List[float]] = defaultdict(lambda: [0.0, 0.0])
    total_syncs = 0
    for evt in raw_events:
        if str(getattr(evt, "name", "")) != "cudaStreamSynchronize":
            continue
        total_syncs += 1
        phase, stack = stack_idx.get(id(evt), ("<unknown>", "<no-python-stack>"))
        # Walk up to find immediate ATen / C++ op parent
        aten_parent = "<direct>"
        cur = getattr(evt, "cpu_parent", None)
        for _ in range(15):
            if cur is None:
                break
            cname = str(getattr(cur, "name", ""))
            if not _is_python_frame_event(cur) and not cname.startswith("phase::") and cname != "cudaStreamSynchronize":
                aten_parent = cname
                break
            cur = getattr(cur, "cpu_parent", None)
        rec = sync_agg[(phase, aten_parent, stack)]
        rec[0] += 1.0
        rec[1] += float(getattr(evt, "self_cpu_time_total", 0.0)) / 1000.0

    sync_items = sorted(sync_agg.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
    lines.append(
        f"  Total cudaStreamSynchronize over {n_active} steps: {total_syncs} ({total_syncs/n_active:.1f} calls/step)"
    )
    shdr = f"  {'#':>2s} | {'Calls':>5s} | {'/stp':>5s} | {'SelfCPU(ms)':>11s} | {'Phase':15s} | {'Parent Op':26s} | Python Stack"
    ssep = "  " + "-" * (len(shdr) + 34)
    lines.append(ssep)
    lines.append(shdr)
    lines.append(ssep)
    for rank, ((phase, parent_op, stack), (cnt, scpu_ms)) in enumerate(sync_items[:25], start=1):
        lines.append(
            f"  {rank:2d} | {int(cnt):5d} | {cnt/n_active:5.1f} | {scpu_ms:11.3f} | "
            f"{_truncate(phase.replace('phase::', ''), 15):15s} | {_truncate(parent_op, 26):26s} | {stack}"
        )
    lines.append(ssep)
    lines.append("")

    # (2b) aten::_index_put_impl_, aten::scatter_add_, aten::gather
    lines.append("-" * 124)
    lines.append("TASK 2(b) — `aten::_index_put_impl_`, `aten::scatter_add_`, AND `aten::gather` CALL SITES (+ SHAPES)")
    lines.append("-" * 124)
    lines.extend(
        _group_target_ops_by_stack(
            raw_events,
            stack_idx,
            target_names=("aten::_index_put_impl_", "aten::scatter_add_", "aten::gather"),
            n_steps=n_active,
            top_k=30,
            include_shapes=True,
        )
    )
    lines.append("")

    # (2c) aten::mul, aten::add_, aten::bmm
    lines.append("-" * 124)
    lines.append("TASK 2(c) — `aten::mul`, `aten::add_`, AND `aten::bmm` MICRO-KERNEL LAUNCH HOTSPOTS")
    lines.append("-" * 124)
    lines.extend(
        _summarize_microkernels_by_module(
            raw_events,
            stack_idx,
            target_names=("aten::mul", "aten::add_", "aten::bmm"),
            n_steps=n_active,
        )
    )
    lines.append("")
    lines.append("  [Top 20 individual call sites for `aten::mul`]")
    lines.extend(
        _group_target_ops_by_stack(
            raw_events, stack_idx, target_names=("aten::mul",), n_steps=n_active, top_k=20
        )
    )
    lines.append("")
    lines.append("  [Top 15 individual call sites for `aten::add_`]")
    lines.extend(
        _group_target_ops_by_stack(
            raw_events, stack_idx, target_names=("aten::add_",), n_steps=n_active, top_k=15
        )
    )
    lines.append("")
    lines.append("  [Top 15 individual call sites for `aten::bmm`]")
    lines.extend(
        _group_target_ops_by_stack(
            raw_events, stack_idx, target_names=("aten::bmm",), n_steps=n_active, top_k=15
        )
    )

    del prof, model, loss_fn, optimizer, ema, loader_c, data_iter
    _cleanup_cuda()
    return lines


# ==============================================================================
# TASK 3: `torch.compile` / `torch._dynamo.explain` Baseline on `cueq`
# ==============================================================================
def _format_dynamo_explanation(label: str, exp: Any) -> List[str]:
    lines = [f"  [{label}]"]
    lines.append(
        f"  graphs={exp.graph_count} | graph_breaks={exp.graph_break_count} | "
        f"ops={exp.op_count} | out_guards={len(exp.out_guards)}"
    )
    reasons = getattr(exp, "break_reasons", []) or []
    if not reasons:
        lines.append("  -> ZERO graph breaks!")
        return lines
    for idx, br in enumerate(reasons, start=1):
        reason_text = str(getattr(br, "reason", br)).strip().replace("\n", " | ")
        user_stack = getattr(br, "user_stack", None) or []
        stack_frames = []
        for fr in user_stack[:5]:
            fname = _shorten_path(str(getattr(fr, "filename", "")))
            lineno = getattr(fr, "lineno", "?")
            func = getattr(fr, "name", "?")
            stack_frames.append(f"{fname}:{lineno}({func})")
        stack_str = " <- ".join(stack_frames) if stack_frames else "<no-user-stack>"
        lines.append(f"  Break #{idx:2d}: {_truncate(reason_text, 140)}")
        lines.append(f"            at {stack_str}")
    return lines


def run_task3_torch_compile_explain(
    data_dir: Path,
    device: torch.device,
    seed: int,
) -> List[str]:
    print("[TASK 3] Running torch._dynamo.explain and quick torch.compile baseline on cueq...")
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append("TASK 3 — `torch._dynamo.explain` & `torch.compile(dynamic=True)` BASELINE ON `cueq` (float64)")
    lines.append("=" * 124)

    for regime_name in ("regime_A_small_dense", "regime_B_medium_var"):
        dataset, stats = load_regime_atomic_data(regime_name, data_dir=data_dir)
        bs = REGIMES[regime_name].batch_size
        avg_nbr = stats["avg_num_neighbors"]
        batch_cpu = torch_geometric.batch.Batch.from_data_list(dataset[:bs])

        lines.append("")
        lines.append(
            f">>> {regime_name} (bs={bs}, nodes={batch_cpu.positions.shape[0]}, "
            f"edges={batch_cpu.edge_index.shape[1]}) | backend=cueq"
        )

        # 3a: Energy-only forward (isolates core GNN breaks from autograd.grad force/stress breaks)
        torch._dynamo.reset()
        set_deterministic(seed)
        model = build_mace_model(avg_nbr, device=device, backend="cueq", seed=seed)
        model.train()

        def fwd_energy_only(d):
            return model(
                d,
                training=True,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )

        try:
            b_gpu = batch_cpu.clone().to(device)
            exp_e = torch._dynamo.explain(fwd_energy_only)(b_gpu.to_dict())
            lines.extend(_format_dynamo_explanation("Energy-only forward (compute_force=False, compute_stress=False)", exp_e))
        except Exception as exc:
            lines.append(f"  [Energy-only forward] torch._dynamo.explain FAILED: {type(exc).__name__}: {exc}")

        # 3b: Full training forward (energy + forces + stress, matching real training!)
        torch._dynamo.reset()
        set_deterministic(seed)
        model = build_mace_model(avg_nbr, device=device, backend="cueq", seed=seed)
        model.train()

        def fwd_full_train(d):
            return model(
                d,
                training=True,
                compute_force=True,
                compute_virials=False,
                compute_stress=True,
            )

        try:
            b_gpu = batch_cpu.clone().to(device)
            exp_full = torch._dynamo.explain(fwd_full_train)(b_gpu.to_dict())
            lines.extend(_format_dynamo_explanation("Full training forward (energy + forces + stress)", exp_full))
        except Exception as exc:
            lines.append(f"  [Full training forward] torch._dynamo.explain FAILED: {type(exc).__name__}: {exc}")

        del model
        _cleanup_cuda()

    # 3c: Quick end-to-end smoke timing of torch.compile(model, dynamic=True) on regime_A (3 warmup + 5 active)
    lines.append("")
    lines.append(">>> Quick `torch.compile(model, dynamic=True)` end-to-end training smoke test (regime_A, cueq)")
    torch._dynamo.reset()
    dataset_a, stats_a = load_regime_atomic_data("regime_A_small_dense", data_dir=data_dir)
    bs_a = REGIMES["regime_A_small_dense"].batch_size
    set_deterministic(seed)
    loader_a = make_dataloader(
        dataset_a, batch_size=bs_a, shuffle=True, drop_last=True, pin_memory=True, num_workers=0, seed=seed
    )
    it_a = _infinite_loader(loader_a)
    model_c = build_mace_model(stats_a["avg_num_neighbors"], device=device, backend="cueq", seed=seed)
    loss_fn, optimizer, ema = build_training_components(model_c, device=device)
    model_c.train()
    try:
        compiled_model = torch.compile(model_c, dynamic=True)
        step_times: List[float] = []
        for s in range(8):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            b = next(it_a).to(device)
            bd = b.to_dict()
            optimizer.zero_grad(set_to_none=True)
            out = compiled_model(
                bd, training=True, compute_force=True, compute_virials=False, compute_stress=True
            )
            loss = loss_fn(pred=out, ref=b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_c.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()
            ema.update()
            torch.cuda.synchronize()
            step_times.append((time.perf_counter() - t0) * 1000.0)
        lines.append(
            f"  Step times (ms): step1(compile)={step_times[0]:.1f} | "
            f"step2={step_times[1]:.1f} | step3={step_times[2]:.1f} | "
            f"steps4..8={[round(x, 2) for x in step_times[3:]]} | "
            f"mean(4..8)={sum(step_times[3:])/5.0:.2f} ms/step"
        )
    except Exception as exc:
        lines.append(f"  `torch.compile(model, dynamic=True)` FAILED: {type(exc).__name__}: {exc}")
    finally:
        torch._dynamo.reset()
        del model_c, loss_fn, optimizer, ema, loader_a, it_a
        _cleanup_cuda()

    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1.5 diagnostic drilldown for MACE float64 audit."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_deterministic(args.seed)
    device = get_device(args.device)

    cueq_ok, cueq_msg = is_cueq_available()
    if not cueq_ok:
        raise RuntimeError(f"cuEquivariance is required for Phase 1.5 drilldown: {cueq_msg}")

    t_start = time.perf_counter()
    report_lines: List[str] = [
        "=" * 124,
        "MACE FLOAT64 PERFORMANCE AUDIT — PHASE 1.5 DIAGNOSTIC DRILLDOWN REPORT",
        "=" * 124,
        get_env_banner(),
        "",
    ]

    report_lines.extend(run_task1_cueq_fused_mystery(args.data_dir, device, args.seed))
    report_lines.append("")
    report_lines.extend(run_task2_cueq_culprits(args.data_dir, device, args.seed, n_warmup=5, n_active=5))
    report_lines.append("")
    report_lines.extend(run_task3_torch_compile_explain(args.data_dir, device, args.seed))
    report_lines.append("")
    report_lines.append("=" * 124)
    report_lines.append(f"END OF PHASE 1.5 DRILLDOWN REPORT (total runtime: {time.perf_counter() - t_start:.1f}s)")
    report_lines.append("=" * 124)

    text = "\n".join(report_lines) + "\n"
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(text, encoding="utf-8")
    print(f"\n[SAVED] Phase 1.5 drilldown report written to: {args.report_path}")


if __name__ == "__main__":
    main()
