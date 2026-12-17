#!/usr/bin/env python3
"""Sprint 2B Targeted Probe Suite (read-only on MACE, strict float64).

Runs two controlled experiments and saves results to `audit_bench/probe_2b_report.txt`:

Experiment 1 — Unlocking `cueq_fused` (`conv_fusion=True`) via `CUEQUIVARIANCE_OPS_U1D_ALGOS`:
  - Uses clean subprocesses sharing `CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR=audit_bench/.nvrtc_cache`.
  - (1a) Discovery: captures exact CUDA kernels selected by default autotuner on A100 float64,
         then probes single algorithm IDs `0..7` on 3 steps (S1 cold, S1 cached, S2 unseen)
         to identify valid IDs and see which eliminate unseen-shape re-autotuning.
  - (1b) Full 10-step variable-shape benchmark (`regime_B_medium_var`, 10 distinct `(Nodes, Edges)`):
         compares `cueq` baseline vs Top 3 candidate `CUEQUIVARIANCE_OPS_U1D_ALGOS=<id>` on
         step-by-step wall-clock (steps 1..10), steady-state ms/step, peak VRAM, and strict
         float64 numerical parity (`<= 1e-10`) on energy, forces, stress, loss, and param grads.

Experiment 2 — Replacing `method="naive"` in `wrapper_ops.py` (`cuet.Linear` & `cuet.FCTP`):
  - (2a) Isolated micro-benchmark of `cuet.Linear` and `cuet.FullyConnectedTensorProduct`
         across candidate methods (`naive`, `fused_tp`, `uniform_1d`, `indexed_linear`) in
         explicit float64 (including double-backward), verifying `state_dict` identity,
         numerical parity (`<= 1e-10`), GPU latency, and `cudaLaunchKernel` count.
  - (2b) Full `ScaleShiftMACE(cueq)` end-to-end swap (in-memory, zero edits to MACE repo)
         on `regime_B_medium_var` (steps 1..10 unseen shapes for autotune check + steady-state)
         and `regime_C_large_cell`, verifying 100% `state_dict` identity (5-sp + 2-head 89-sp),
         float64 parity (`<= 1e-10`), ms/step, VRAM, and `cudaLaunchKernel` reduction.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.profiler import ProfilerActivity, profile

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
from e3nn import o3
from mace.tools import torch_geometric

import cuequivariance as cue
import cuequivariance_torch as cuet
from mace.tools.cg import O3_e3nn

DEFAULT_REPORT_PATH = AUDIT_DIR / "probe_2b_report.txt"
NVRTC_CACHE_DIR = AUDIT_DIR / ".nvrtc_cache"
MAX_GRAD_NORM = 10.0
PARITY_TOL = 1e-10


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _get_self_cuda_us(evt: Any) -> float:
    val = getattr(evt, "self_device_time_total", None)
    if val is not None:
        return float(val)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(getattr(evt, "self_cuda_time_total", 0.0))


def _state_dict_spec(model: torch.nn.Module) -> List[Tuple[str, Tuple[int, ...], str]]:
    return [(k, tuple(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]


def _collect_distinct_batches(
    dataset: List[Any],
    batch_size: int,
    n_batches: int,
    seed: int,
) -> List[torch_geometric.batch.Batch]:
    """Collect n_batches deterministic batches with strictly distinct (num_nodes, num_edges)."""
    set_deterministic(seed)
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=False,
        num_workers=0,
        seed=seed,
    )
    batches: List[torch_geometric.batch.Batch] = []
    seen_shapes = set()
    for _epoch in range(5):
        for b in loader:
            shp = (int(b.positions.shape[0]), int(b.edge_index.shape[1]))
            if shp not in seen_shapes:
                seen_shapes.add(shp)
                batches.append(b)
                if len(batches) >= n_batches:
                    return batches
    return batches


def _run_one_train_step_snapshot(
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    cpu_batch: torch_geometric.batch.Batch,
    device: torch.device,
) -> Dict[str, Any]:
    """Run 1 forward+backward step (E+F+S) and return float64 CPU snapshot."""
    model.train()
    model.zero_grad(set_to_none=True)
    b = cpu_batch.clone().to(device)
    bd = b.to_dict()
    out = model(
        bd,
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=True,
    )
    loss = loss_fn(pred=out, ref=b)
    loss.backward()
    grads = {
        name: (p.grad.detach().cpu().to(torch.float64).clone() if p.grad is not None else None)
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    return {
        "energy": out["energy"].detach().cpu().to(torch.float64).clone(),
        "forces": out["forces"].detach().cpu().to(torch.float64).clone(),
        "stress": out["stress"].detach().cpu().to(torch.float64).clone(),
        "loss": loss.detach().cpu().to(torch.float64).clone(),
        "param_grads": grads,
    }


def _compare_snapshots(
    curr: Dict[str, Any],
    ref: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute max_abs_diff for energy, forces, stress, loss, and matching param_grads."""
    diffs: Dict[str, Any] = {}
    for k in ("energy", "forces", "stress", "loss"):
        diffs[k] = float(torch.max(torch.abs(curr[k] - ref[k])).item())

    cg = curr["param_grads"]
    rg = ref["param_grads"]
    shared = sorted(set(cg.keys()) & set(rg.keys()))
    max_gd = 0.0
    worst = "<none>"
    compared = 0
    for k in shared:
        if cg[k] is None or rg[k] is None:
            continue
        if cg[k].shape != rg[k].shape:
            continue
        d = float(torch.max(torch.abs(cg[k] - rg[k])).item())
        compared += 1
        if d > max_gd:
            max_gd = d
            worst = k
    diffs["param_grads"] = max_gd
    diffs["grads_compared"] = compared
    diffs["worst_param"] = worst
    diffs["passed"] = all(
        diffs[k] <= PARITY_TOL for k in ("energy", "forces", "stress", "loss", "param_grads")
    )
    return diffs


def _step_timed(
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: Any,
    cpu_batch: torch_geometric.batch.Batch,
    device: torch.device,
) -> Dict[str, float]:
    """Execute 1 full training step with synchronized wall-clock and CUDA Event breakdown."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    b = cpu_batch.clone().to(device, non_blocking=True)
    bd = b.to_dict()
    optimizer.zero_grad(set_to_none=True)

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    ev3 = torch.cuda.Event(enable_timing=True)

    ev0.record()
    out = model(
        bd,
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=True,
    )
    loss = loss_fn(pred=out, ref=b)
    ev1.record()

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
    ev2.record()

    optimizer.step()
    ema.update()
    ev3.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    return {
        "nodes": int(b.positions.shape[0]),
        "edges": int(b.edge_index.shape[1]),
        "wall_ms": (t1 - t0) * 1000.0,
        "fwd_ms": float(ev0.elapsed_time(ev1)),
        "bwd_ms": float(ev1.elapsed_time(ev2)),
        "opt_ms": float(ev2.elapsed_time(ev3)),
        "vram_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
    }


# ==============================================================================
# EXPERIMENT 1 WORKERS (run in clean child processes for env-var isolation)
# ==============================================================================
def _worker_exp1_discover(args: argparse.Namespace) -> None:
    """Discover default kernels on 2 steps OR probe a single U1D_ALGOS value on 3 steps."""
    set_deterministic(args.seed)
    device = get_device(args.device)
    dataset, stats = load_regime_atomic_data("regime_B_medium_var", data_dir=args.data_dir)
    bs = REGIMES["regime_B_medium_var"].batch_size
    batches = _collect_distinct_batches(dataset, bs, n_batches=3, seed=args.seed)

    model = build_mace_model(
        avg_num_neighbors=stats["avg_num_neighbors"],
        device=device,
        backend="cueq_fused",
        seed=args.seed,
    )
    loss_fn, optimizer, ema = build_training_components(model, device=device)

    result: Dict[str, Any] = {
        "algo_env": os.environ.get("CUEQUIVARIANCE_OPS_U1D_ALGOS", "<unset>"),
        "ok": False,
        "error": None,
        "steps": [],
        "selected_u1d_kernels": [],
    }
    try:
        # 3-step probe: Step 1 = S1 cold, Step 2 = S1 cached, Step 3 = S2 unseen!
        seq = [batches[0], batches[0], batches[1]]
        for idx, b in enumerate(seq, start=1):
            st = _step_timed(model, loss_fn, optimizer, ema, b, device)
            st["step"] = idx
            st["tag"] = ["S1_cold", "S1_cached", "S2_unseen"][idx - 1]
            result["steps"].append(st)

        # Profile 1 cached step on S1 to read the exact CUDA kernel names chosen by libcue_ops.so
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _step_timed(model, loss_fn, optimizer, ema, batches[0], device)
        kernels = []
        for evt in prof.key_averages():
            if "segmented_polynomial" in evt.key:
                kernels.append(
                    {
                        "name": evt.key,
                        "calls": int(evt.count),
                        "self_cuda_ms": round(_get_self_cuda_us(evt) / 1000.0, 3),
                    }
                )
        kernels.sort(key=lambda x: -x["self_cuda_ms"])
        result["selected_u1d_kernels"] = kernels[:10]
        result["ok"] = True
    except Exception as exc:  # pylint: disable=broad-except
        result["error"] = f"{type(exc).__name__}: {exc}"

    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


def _worker_exp1_bench(args: argparse.Namespace) -> None:
    """Run 10 distinct variable-shape steps on regime_B + float64 parity snapshot."""
    set_deterministic(args.seed)
    device = get_device(args.device)
    dataset, stats = load_regime_atomic_data("regime_B_medium_var", data_dir=args.data_dir)
    bs = REGIMES["regime_B_medium_var"].batch_size
    batches = _collect_distinct_batches(dataset, bs, n_batches=10, seed=args.seed)

    result: Dict[str, Any] = {
        "backend": args.backend,
        "algo_env": os.environ.get("CUEQUIVARIANCE_OPS_U1D_ALGOS", "<unset>"),
        "ok": False,
        "error": None,
        "steps": [],
        "parity": None,
    }
    try:
        # 1. Parity snapshot on fresh model (identical initial weights, batch 0)
        model_par = build_mace_model(
            avg_num_neighbors=stats["avg_num_neighbors"],
            device=device,
            backend=args.backend,
            seed=args.seed,
        )
        loss_par, _, _ = build_training_components(model_par, device=device)
        snap = _run_one_train_step_snapshot(model_par, loss_par, batches[0], device)

        if args.save_ref_pt:
            torch.save(snap, args.save_ref_pt)
        if args.ref_pt:
            ref_snap = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
            result["parity"] = _compare_snapshots(snap, ref_snap)

        del model_par, loss_par
        _cleanup_cuda()

        # 2. 10 consecutive steps on 10 strictly distinct unseen shapes!
        # Note: batches[0] was touched in parity check; to measure 10 truly unseen shapes in
        # the timed loop, use batches 1..10 (shift by 1 from a 11-batch collection)!
        batches_11 = _collect_distinct_batches(dataset, bs, n_batches=11, seed=args.seed)
        timed_batches = batches_11[1:11]

        model = build_mace_model(
            avg_num_neighbors=stats["avg_num_neighbors"],
            device=device,
            backend=args.backend,
            seed=args.seed,
        )
        loss_fn, optimizer, ema = build_training_components(model, device=device)
        for idx, b in enumerate(timed_batches, start=1):
            st = _step_timed(model, loss_fn, optimizer, ema, b, device)
            st["step"] = idx
            result["steps"].append(st)

        result["ok"] = True
    except Exception as exc:  # pylint: disable=broad-except
        result["error"] = f"{type(exc).__name__}: {exc}"

    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


# ==============================================================================
# EXPERIMENT 2: Replacing `method="naive"` in cuet.Linear & cuet.FCTP
# ==============================================================================
def _clone_linear_with_method(
    src: cuet.Linear,
    method: str,
    device: torch.device,
) -> cuet.Linear:
    """Create a drop-in replacement cuet.Linear with exact same layout & weights."""
    new_mod = cuet.Linear(
        src.irreps_in,
        src.irreps_out,
        layout_in=src.transpose_in.source,
        layout_out=src.transpose_out.target,
        shared_weights=src.shared_weights,
        internal_weights=src.internal_weights,
        weight_classes=src.weight_classes,
        device=device,
        dtype=torch.float64,
        math_dtype=torch.float64,
        method=method,
    ).to(device=device, dtype=torch.float64)
    if src.weight is not None:
        with torch.no_grad():
            new_mod.weight.copy_(src.weight)
    return new_mod


def _clone_fctp_with_method(
    src: cuet.FullyConnectedTensorProduct,
    method: str,
    device: torch.device,
) -> cuet.FullyConnectedTensorProduct:
    """Create a drop-in replacement cuet.FCTP with exact same layout & weights."""
    new_mod = cuet.FullyConnectedTensorProduct(
        src.irreps_in1,
        src.irreps_in2,
        src.irreps_out,
        layout_in1=src.transpose_in1.source,
        layout_in2=src.transpose_in2.source,
        layout_out=src.transpose_out.target,
        shared_weights=src.shared_weights,
        internal_weights=src.internal_weights,
        device=device,
        dtype=torch.float64,
        math_dtype=torch.float64,
        method=method,
    ).to(device=device, dtype=torch.float64)
    if src.weight is not None:
        with torch.no_grad():
            new_mod.weight.copy_(src.weight)
    return new_mod


def _swap_model_methods(
    base_model: torch.nn.Module,
    linear_method: str,
    fctp_method: str,
    device: torch.device,
) -> Tuple[torch.nn.Module, int, int]:
    """In-memory swap of cuet.Linear and cuet.FCTP methods on a deepcopied MACE model."""
    model = deepcopy(base_model)
    n_lin = 0
    n_fctp = 0

    def _recurse(module: torch.nn.Module) -> None:
        nonlocal n_lin, n_fctp
        for name, child in list(module.named_children()):
            if isinstance(child, cuet.Linear):
                setattr(module, name, _clone_linear_with_method(child, linear_method, device))
                n_lin += 1
            elif isinstance(child, cuet.FullyConnectedTensorProduct):
                setattr(module, name, _clone_fctp_with_method(child, fctp_method, device))
                n_fctp += 1
            else:
                _recurse(child)

    _recurse(model)
    model = model.to(device=device, dtype=torch.float64)
    return model, n_lin, n_fctp


def _isolated_layer_probe(device: torch.device, seed: int) -> Tuple[List[str], Dict[str, List[str]]]:
    """Micro-benchmark cuet.Linear and cuet.FCTP across candidate methods in float64 + double-bwd."""
    lines: List[str] = []
    lines.append("[2A] ISOLATED MICRO-BENCHMARK OF `cuet.Linear` AND `cuet.FullyConnectedTensorProduct` (float64 + double-bwd)")
    N = 1400
    methods_to_test = ["naive", "fused_tp", "uniform_1d", "indexed_linear"]

    ir_hidden = cue.Irreps(O3_e3nn, "128x0e + 128x1o")
    ir_inter = cue.Irreps(O3_e3nn, "128x0e + 128x1o + 128x2e + 128x3o")
    ir_attr = cue.Irreps(O3_e3nn, "5x0e")

    test_cases = [
        ("Linear(inter->inter, N=1400)", "linear", (ir_inter, ir_inter)),
        ("Linear(hidden->hidden, N=1400)", "linear", (ir_hidden, ir_hidden)),
        ("FCTP(hidden x 5x0e -> hidden, N=1400)", "fctp", (ir_hidden, ir_attr, ir_hidden)),
    ]

    working_methods: Dict[str, List[str]] = {"linear": [], "fctp": []}

    for case_label, kind, irreps_tuple in test_cases:
        lines.append("")
        lines.append(f"  >>> {case_label}")
        hdr = (
            f"  {'Method':14s} | {'ActualImpl':32s} | {'SD_OK':5s} | {'OutDiff':9s} | "
            f"{'Grad1Diff':9s} | {'Grad2Diff':9s} | {'ms/iter':8s} | {'Launches':8s} | Status"
        )
        sep = "  " + "-" * (len(hdr) - 2)
        lines.append(sep)
        lines.append(hdr)
        lines.append(sep)

        set_deterministic(seed)
        if kind == "linear":
            ir_in, ir_out = irreps_tuple
            x_base = torch.randn(N, ir_in.dim, device=device, dtype=torch.float64)
            ref_mod = cuet.Linear(
                ir_in, ir_out, layout=cue.ir_mul, shared_weights=True, internal_weights=True,
                device=device, dtype=torch.float64, math_dtype=torch.float64, method="naive",
            )
        else:
            ir_in1, ir_in2, ir_out = irreps_tuple
            x_base = torch.randn(N, ir_in1.dim, device=device, dtype=torch.float64)
            y_base = torch.randn(N, ir_in2.dim, device=device, dtype=torch.float64)
            ref_mod = cuet.FullyConnectedTensorProduct(
                ir_in1, ir_in2, ir_out, layout=cue.ir_mul, shared_weights=True, internal_weights=True,
                device=device, dtype=torch.float64, math_dtype=torch.float64, method="naive",
            )

        ref_sd_spec = _state_dict_spec(ref_mod)
        v_probe = torch.randn(N, ir_out.dim, device=device, dtype=torch.float64)
        w_probe = torch.randn_like(x_base)

        def _eval_with_double_bwd(mod: torch.nn.Module) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mod.zero_grad(set_to_none=True)
            x = x_base.detach().clone().requires_grad_(True)
            if kind == "linear":
                out = mod(x)
            else:
                out = mod(x, y_base)
            # 1st backward (analogous to forces = -dE/dr with create_graph=True)
            g1 = torch.autograd.grad((out * v_probe).sum(), x, create_graph=True)[0]
            # 2nd backward (analogous to loss.backward() through forces)
            loss2 = (g1 * w_probe).sum() + out.pow(2).mean()
            loss2.backward()
            return out.detach(), g1.detach(), mod.weight.grad.detach().clone()

        ref_out, ref_g1, ref_gw = _eval_with_double_bwd(ref_mod)

        for method in methods_to_test:
            try:
                if kind == "linear":
                    mod = _clone_linear_with_method(ref_mod, method, device)
                else:
                    mod = _clone_fctp_with_method(ref_mod, method, device)

                actual_impl = type(getattr(mod.f, "m", mod.f)).__name__
                sd_ok = _state_dict_spec(mod) == ref_sd_spec

                out, g1, gw = _eval_with_double_bwd(mod)
                d_out = float(torch.max(torch.abs(out - ref_out)).item())
                d_g1 = float(torch.max(torch.abs(g1 - ref_g1)).item())
                d_gw = float(torch.max(torch.abs(gw - ref_gw)).item())
                par_ok = max(d_out, d_g1, d_gw) <= PARITY_TOL

                # Warmup + timed 30 iterations (fwd + 1st bwd + 2nd bwd)
                for _ in range(5):
                    _eval_with_double_bwd(mod)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(30):
                    _eval_with_double_bwd(mod)
                torch.cuda.synchronize()
                ms_iter = (time.perf_counter() - t0) * 1000.0 / 30.0

                # Count cudaLaunchKernel for 1 iteration
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    _eval_with_double_bwd(mod)
                launches = sum(
                    int(e.count)
                    for e in prof.key_averages()
                    if e.key in ("cudaLaunchKernel", "cuLaunchKernel")
                )

                status = "PASS" if (sd_ok and par_ok) else "FAIL_PARITY"
                if status == "PASS" and method not in working_methods[kind]:
                    working_methods[kind].append(method)
                lines.append(
                    f"  {method:14s} | {actual_impl[:32]:32s} | {'OK' if sd_ok else 'NO':5s} | "
                    f"{d_out:9.2e} | {d_g1:9.2e} | {d_gw:9.2e} | {ms_iter:8.3f} | {launches:8d} | {status}"
                )
            except Exception as exc:  # pylint: disable=broad-except
                err_short = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:44]
                lines.append(
                    f"  {method:14s} | {'<unsupported>':32s} | {'--':5s} | "
                    f"{'--':>9s} | {'--':>9s} | {'--':>9s} | {'--':>8s} | {'--':>8s} | {err_short}"
                )
        lines.append(sep)
        _cleanup_cuda()

    return lines, working_methods


def _worker_exp2(args: argparse.Namespace) -> None:
    """Run full Experiment 2 (isolated layers + full ScaleShiftMACE on Regime B and C)."""
    set_deterministic(args.seed)
    device = get_device(args.device)
    lines: List[str] = []

    iso_lines, working = _isolated_layer_probe(device, args.seed)
    lines.extend(iso_lines)
    lines.append("")
    lines.append(f"  Working float64+double-bwd methods: linear={working['linear']}, fctp={working['fctp']}")
    lines.append("")

    # Build candidate (linear_method, fctp_method) pairs to test end-to-end on ScaleShiftMACE
    candidates: List[Tuple[str, str]] = [("naive", "naive")]
    for m_lin in working["linear"]:
        if m_lin != "naive":
            candidates.append((m_lin, "naive"))
    for m_fctp in working["fctp"]:
        if m_fctp != "naive":
            candidates.append(("naive", m_fctp))
    # Combined best non-naive pairs
    for m_lin in [m for m in working["linear"] if m != "naive"]:
        for m_fctp in [m for m in working["fctp"] if m != "naive"]:
            pair = (m_lin, m_fctp)
            if pair not in candidates:
                candidates.append(pair)

    lines.append("[2B] END-TO-END `ScaleShiftMACE(cueq)` SWAP ON REGIME B (STEPS 1..10 UNSEEN SHAPES) & REGIME C")
    lines.append(f"  Candidate (linear_method, fctp_method) pairs: {candidates}")

    for regime_name in ("regime_B_medium_var", "regime_C_large_cell"):
        dataset, stats = load_regime_atomic_data(regime_name, data_dir=args.data_dir)
        bs = REGIMES[regime_name].batch_size
        batches_11 = _collect_distinct_batches(dataset, bs, n_batches=11, seed=args.seed)
        parity_batch = batches_11[0]
        timed_batches = batches_11[1:11]

        base_model = build_mace_model(
            avg_num_neighbors=stats["avg_num_neighbors"],
            device=device,
            backend="cueq",
            seed=args.seed,
        )
        base_sd_spec = _state_dict_spec(base_model)
        base_loss_fn, _, _ = build_training_components(base_model, device=device)
        ref_snap = _run_one_train_step_snapshot(base_model, base_loss_fn, parity_batch, device)

        lines.append("")
        lines.append(f"  >>> {regime_name} (bs={bs}, avg_nbr={stats['avg_num_neighbors']:.1f})")
        hdr = (
            f"  {'(Lin, FCTP)':24s} | {'SD_OK':5s} | {'ParOK':5s} | {'MaxGradD':9s} | "
            f"{'Step1(ms)':9s} | {'Mean2-10':8s} | {'Min(ms)':7s} | {'Max2-10':8s} | "
            f"{'VRAM(MB)':8s} | {'Launches/s':10s}"
        )
        sep = "  " + "-" * (len(hdr) - 2)
        lines.append(sep)
        lines.append(hdr)
        lines.append(sep)

        step_logs: Dict[str, List[float]] = {}

        for lin_m, fctp_m in candidates:
            label = f"({lin_m}, {fctp_m})"
            try:
                if lin_m == "naive" and fctp_m == "naive":
                    cand_model = deepcopy(base_model).to(device=device, dtype=torch.float64)
                else:
                    cand_model, _, _ = _swap_model_methods(base_model, lin_m, fctp_m, device)

                sd_ok = _state_dict_spec(cand_model) == base_sd_spec
                # Verify strict load_state_dict roundtrip!
                cand_model.load_state_dict(base_model.state_dict(), strict=True)

                cand_loss_fn, _, _ = build_training_components(cand_model, device=device)
                snap = _run_one_train_step_snapshot(cand_model, cand_loss_fn, parity_batch, device)
                par = _compare_snapshots(snap, ref_snap)

                # Fresh optimizer/EMA for 10 unseen-shape steps
                loss_fn, optimizer, ema = build_training_components(cand_model, device=device)
                step_recs = [
                    _step_timed(cand_model, loss_fn, optimizer, ema, b, device)
                    for b in timed_batches
                ]
                walls = [r["wall_ms"] for r in step_recs]
                step_logs[label] = walls
                vram_peak = max(r["vram_mb"] for r in step_recs)

                # Count kernel launches per step over 3 steps
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for b in timed_batches[:3]:
                        _step_timed(cand_model, loss_fn, optimizer, ema, b, device)
                launches_per_step = sum(
                    int(e.count)
                    for e in prof.key_averages()
                    if e.key in ("cudaLaunchKernel", "cuLaunchKernel")
                ) / 3.0

                mean_tail = sum(walls[1:]) / len(walls[1:])
                lines.append(
                    f"  {label:24s} | {'OK' if sd_ok else 'NO':5s} | "
                    f"{'PASS' if par['passed'] else 'FAIL':5s} | {par['param_grads']:9.2e} | "
                    f"{walls[0]:9.2f} | {mean_tail:8.2f} | {min(walls[1:]):7.2f} | "
                    f"{max(walls[1:]):8.2f} | {vram_peak:8.1f} | {launches_per_step:10.1f}"
                )
                del cand_model, loss_fn, optimizer, ema
                _cleanup_cuda()
            except Exception as exc:  # pylint: disable=broad-except
                err_s = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:64]
                lines.append(f"  {label:24s} | ERROR: {err_s}")
                _cleanup_cuda()
        lines.append(sep)
        if regime_name == "regime_B_medium_var":
            lines.append("  Step-by-step wall-clock (ms) on 10 unseen variable shapes (regime_B):")
            for label, walls in step_logs.items():
                w_str = ", ".join(f"{w:.1f}" for w in walls)
                lines.append(f"    {label:24s}: [{w_str}]")

        del base_model
        _cleanup_cuda()

    Path(args.out_json).write_text(json.dumps({"lines": lines}, indent=2), encoding="utf-8")


# ==============================================================================
# ORCHESTRATOR (spawns clean subprocesses for Experiment 1 & Experiment 2)
# ==============================================================================
def _spawn_worker(
    worker_name: str,
    extra_args: List[str],
    env_overrides: Dict[str, Optional[str]],
    timeout_s: int = 240,
) -> Tuple[int, str, str]:
    env = os.environ.copy()
    env["CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR"] = str(NVRTC_CACHE_DIR)
    env["CUEQUIVARIANCE_OPS_PARALLEL_COMPILE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v

    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", worker_name] + extra_args
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_orchestrator(args: argparse.Namespace) -> None:
    NVRTC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    report: List[str] = [
        "=" * 124,
        "MACE FLOAT64 PERFORMANCE AUDIT — SPRINT 2B TARGETED PROBE REPORT",
        "=" * 124,
        get_env_banner(),
        f"NVRTC cache dir: {NVRTC_CACHE_DIR}",
        "",
    ]

    with tempfile.TemporaryDirectory(prefix="mace_probe2b_") as tmpdir:
        tmp = Path(tmpdir)

        # ==================================================================
        # EXPERIMENT 1
        # ==================================================================
        report.append("=" * 124)
        report.append("EXPERIMENT 1 — UNLOCKING `cueq_fused` (conv_fusion=True) VIA `CUEQUIVARIANCE_OPS_U1D_ALGOS`")
        report.append("=" * 124)

        # 1a: Default autotuner discovery + sweep over algo IDs 0..7
        print("[EXP 1A] Running default cueq_fused discovery (populates NVRTC cache & identifies winning kernels)...")
        def_json = tmp / "exp1a_default.json"
        rc, out, err = _spawn_worker(
            "exp1_discover",
            ["--data-dir", str(args.data_dir), "--seed", str(args.seed), "--out-json", str(def_json)],
            env_overrides={"CUEQUIVARIANCE_OPS_U1D_ALGOS": None},
            timeout_s=240,
        )
        def_res = json.loads(def_json.read_text()) if def_json.exists() else {"ok": False, "error": err[-300:]}
        report.append("[1A-1] Default autotuner (`CUEQUIVARIANCE_OPS_U1D_ALGOS` unset) on 3 steps (S1_cold, S1_cached, S2_unseen):")
        if def_res.get("ok"):
            for st in def_res["steps"]:
                report.append(
                    f"  Step {st['step']} ({st['tag']:9s}) | nodes={st['nodes']:4d} edges={st['edges']:5d} | "
                    f"wall={st['wall_ms']:8.2f} ms (fwd={st['fwd_ms']:.2f}, bwd={st['bwd_ms']:.2f}, opt={st['opt_ms']:.2f}) | "
                    f"VRAM={st['vram_mb']:.1f} MB"
                )
            report.append("  Kernels chosen by default autotuner on cached S1 step:")
            for k in def_res.get("selected_u1d_kernels", []):
                report.append(f"    - {k['name']:58s} | calls={k['calls']:2d} | self_cuda={k['self_cuda_ms']:.3f} ms")
        else:
            report.append(f"  ERROR (rc={rc}): {def_res.get('error')}")
        report.append("")

        # Sweep candidate single IDs 0..7
        report.append("[1A-2] Sweep of `CUEQUIVARIANCE_OPS_U1D_ALGOS=<id>` for id in 0..7 (3-step probe: S1_cold, S1_cached, S2_unseen):")
        hdr = (
            f"  {'AlgoID':6s} | {'Status':10s} | {'S1_cold(ms)':11s} | {'S1_cached':9s} | "
            f"{'S2_unseen':9s} | {'VRAM(MB)':8s} | Top selected kernel / error"
        )
        sep = "  " + "-" * (len(hdr) + 28)
        report.append(sep)
        report.append(hdr)
        report.append(sep)

        valid_algos: List[Tuple[str, float, float]] = []  # (algo_id, s2_unseen_ms, s1_cached_ms)
        for algo_id in [str(i) for i in range(8)]:
            print(f"[EXP 1A] Probing CUEQUIVARIANCE_OPS_U1D_ALGOS={algo_id}...")
            aj = tmp / f"exp1a_algo_{algo_id}.json"
            rc, _out, err = _spawn_worker(
                "exp1_discover",
                ["--data-dir", str(args.data_dir), "--seed", str(args.seed), "--out-json", str(aj)],
                env_overrides={"CUEQUIVARIANCE_OPS_U1D_ALGOS": algo_id},
                timeout_s=180,
            )
            if aj.exists():
                ares = json.loads(aj.read_text())
            else:
                # C++ exception / abort
                err_line = (err.strip().splitlines()[-1] if err.strip() else f"exit code {rc}")
                ares = {"ok": False, "error": err_line}

            if ares.get("ok") and len(ares["steps"]) == 3:
                s1_c, s1_h, s2_u = ares["steps"]
                top_k = ares["selected_u1d_kernels"][0]["name"] if ares.get("selected_u1d_kernels") else "<none>"
                report.append(
                    f"  {algo_id:6s} | {'OK':10s} | {s1_c['wall_ms']:11.2f} | {s1_h['wall_ms']:9.2f} | "
                    f"{s2_u['wall_ms']:9.2f} | {s1_h['vram_mb']:8.1f} | {top_k[:52]}"
                )
                valid_algos.append((algo_id, float(s2_u["wall_ms"]), float(s1_h["wall_ms"])))
            else:
                err_txt = str(ares.get("error", f"rc={rc}")).replace("\n", " ")[:60]
                report.append(
                    f"  {algo_id:6s} | {'FAIL':10s} | {'--':>11s} | {'--':>9s} | "
                    f"{'--':>9s} | {'--':>8s} | {err_txt}"
                )
        report.append(sep)
        report.append("")

        # 1b: Full 10-step unseen-shape benchmark + parity for `cueq` baseline and Top 3 valid algos
        valid_algos.sort(key=lambda x: (x[1], x[2]))
        top_algos = [a[0] for a in valid_algos[:3]]
        report.append(
            f"[1B] 10-STEP ALL-UNSEEN-SHAPES BENCHMARK & FLOAT64 PARITY (`regime_B_medium_var`, bs=8) — "
            f"cueq baseline vs top algo IDs {top_algos}"
        )

        ref_pt = tmp / "ref_cueq_snap.pt"
        cueq_json = tmp / "exp1b_cueq.json"
        print("[EXP 1B] Running cueq baseline (10 unseen shapes + reference parity snapshot)...")
        rc, _o, err = _spawn_worker(
            "exp1_bench",
            [
                "--data-dir", str(args.data_dir),
                "--seed", str(args.seed),
                "--backend", "cueq",
                "--save-ref-pt", str(ref_pt),
                "--out-json", str(cueq_json),
            ],
            env_overrides={"CUEQUIVARIANCE_OPS_U1D_ALGOS": None},
            timeout_s=240,
        )
        cueq_res = json.loads(cueq_json.read_text()) if cueq_json.exists() else {"ok": False, "error": err[-300:]}

        bench_rows: List[Tuple[str, Dict[str, Any]]] = [("cueq (baseline)", cueq_res)]
        for algo_id in top_algos:
            print(f"[EXP 1B] Running cueq_fused with CUEQUIVARIANCE_OPS_U1D_ALGOS={algo_id} (10 unseen shapes + parity)...")
            bj = tmp / f"exp1b_fused_{algo_id}.json"
            rc, _o, err = _spawn_worker(
                "exp1_bench",
                [
                    "--data-dir", str(args.data_dir),
                    "--seed", str(args.seed),
                    "--backend", "cueq_fused",
                    "--ref-pt", str(ref_pt),
                    "--out-json", str(bj),
                ],
                env_overrides={"CUEQUIVARIANCE_OPS_U1D_ALGOS": algo_id},
                timeout_s=240,
            )
            bres = json.loads(bj.read_text()) if bj.exists() else {"ok": False, "error": err[-300:]}
            bench_rows.append((f"cueq_fused (U1D={algo_id})", bres))

        bhdr = (
            f"  {'Config':24s} | {'Mean1-10':8s} | {'Mean2-10':8s} | {'Min2-10':7s} | {'Max2-10':8s} | "
            f"{'PeakVRAM':8s} | {'ParOK':5s} | {'dE':8s} | {'dF':8s} | {'dS':8s} | {'dGrad':8s}"
        )
        bsep = "  " + "-" * (len(bhdr) - 2)
        report.append(bsep)
        report.append(bhdr)
        report.append(bsep)
        for label, r in bench_rows:
            if not r.get("ok"):
                report.append(f"  {label:24s} | ERROR: {r.get('error')}")
                continue
            ws = [s["wall_ms"] for s in r["steps"]]
            vram = max(s["vram_mb"] for s in r["steps"])
            par = r.get("parity")
            if par is None:
                p_str = f"{'REF':5s} | {'--':>8s} | {'--':>8s} | {'--':>8s} | {'--':>8s}"
            else:
                p_str = (
                    f"{'PASS' if par['passed'] else 'FAIL':5s} | {par['energy']:8.1e} | "
                    f"{par['forces']:8.1e} | {par['stress']:8.1e} | {par['param_grads']:8.1e}"
                )
            report.append(
                f"  {label:24s} | {sum(ws)/len(ws):8.2f} | {sum(ws[1:])/len(ws[1:]):8.2f} | "
                f"{min(ws[1:]):7.2f} | {max(ws[1:]):8.2f} | {vram:8.1f} | {p_str}"
            )
        report.append(bsep)
        report.append("  Step-by-step wall-clock (ms) across the 10 unseen variable shapes:")
        for label, r in bench_rows:
            if r.get("ok"):
                ws_str = ", ".join(f"{s['wall_ms']:.1f}" for s in r["steps"])
                report.append(f"    {label:24s}: [{ws_str}]")
        report.append("")

        # ==================================================================
        # EXPERIMENT 2
        # ==================================================================
        report.append("=" * 124)
        report.append("EXPERIMENT 2 — REPLACING `method='naive'` IN `cuet.Linear` AND `cuet.FullyConnectedTensorProduct`")
        report.append("=" * 124)
        print("[EXP 2] Running Experiment 2 (isolated layers + full ScaleShiftMACE on Regime B & C)...")
        exp2_json = tmp / "exp2.json"
        rc, _o, err = _spawn_worker(
            "exp2",
            ["--data-dir", str(args.data_dir), "--seed", str(args.seed), "--out-json", str(exp2_json)],
            env_overrides={"CUEQUIVARIANCE_OPS_U1D_ALGOS": None},
            timeout_s=300,
        )
        if exp2_json.exists():
            e2 = json.loads(exp2_json.read_text())
            report.extend(e2.get("lines", []))
        else:
            report.append(f"  EXPERIMENT 2 FAILED (rc={rc}): {err[-500:]}")

    report.append("")
    report.append("=" * 124)
    report.append(f"END OF SPRINT 2B PROBE REPORT (total runtime: {time.perf_counter() - t_start:.1f}s)")
    report.append("=" * 124)

    text = "\n".join(report) + "\n"
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(text, encoding="utf-8")
    print(f"\n[SAVED] Sprint 2B probe report written to: {args.report_path}")
    print(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sprint 2B targeted probe suite.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None)
    # Internal worker dispatch flags
    parser.add_argument("--worker", type=str, default=None, choices=["exp1_discover", "exp1_bench", "exp2"])
    parser.add_argument("--backend", type=str, default="cueq_fused")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--ref-pt", type=str, default="")
    parser.add_argument("--save-ref-pt", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cueq_ok, cueq_msg = is_cueq_available()
    if not cueq_ok:
        raise RuntimeError(f"cuEquivariance required for Sprint 2B probe: {cueq_msg}")

    if args.worker == "exp1_discover":
        _worker_exp1_discover(args)
    elif args.worker == "exp1_bench":
        _worker_exp1_bench(args)
    elif args.worker == "exp2":
        _worker_exp2(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
