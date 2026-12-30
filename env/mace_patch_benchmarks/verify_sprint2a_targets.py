#!/usr/bin/env python3
"""Targeted verification of Sprint 2A optimizations on `cueq` (regime_C_large_cell).

Uses PyTorch 2.x event-tree stack reconstruction (from drilldown_phase15.py) to verify:
  1. `mace/modules/loss.py` (`mean_squared_error_forces`): 0 `cudaStreamSynchronize`
     and 0 `aten::item` / `aten::_local_scalar_dense`.
  2. `mace/tools/torch_geometric/data.py` (`to`): 0 `cudaStreamSynchronize`.
  3. `mace/modules/utils.py` (`get_symmetric_displacement`): 0 `aten::_index_put_impl_`
     and NOT present in Top-15 CUDA operators by `self_cuda_time_total`.

Exits with code != 0 if any target check fails.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from common import (
    DATA_DIR,
    DEFAULT_SEED,
    REGIMES,
    build_mace_model,
    build_training_components,
    get_device,
    load_regime_atomic_data,
    make_dataloader,
    set_deterministic,
)
from drilldown_phase15 import (
    _get_self_cuda_us,
    _infinite_loader,
    _is_python_frame_event,
    build_event_stack_index,
)

MAX_GRAD_NORM = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Sprint 2A sync-elimination & displacement optimization targets."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--regime", type=str, default="regime_C_large_cell")
    parser.add_argument("--backend", type=str, default="cueq")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--active-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--append-report",
        type=Path,
        default=None,
        help="Optional report file to append the Sprint 2A target verification summary to.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_deterministic(args.seed)
    device = get_device(args.device)
    spec = REGIMES[args.regime]
    dataset, stats = load_regime_atomic_data(args.regime, data_dir=args.data_dir)
    loader = make_dataloader(
        dataset,
        batch_size=spec.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=0,
        seed=args.seed,
    )
    data_iter = _infinite_loader(loader)
    model = build_mace_model(
        avg_num_neighbors=stats["avg_num_neighbors"],
        device=device,
        backend=args.backend,
        seed=args.seed,
    )
    loss_fn, optimizer, ema = build_training_components(model, device=device)
    model.train()

    use_cuda = device.type == "cuda"
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if use_cuda else [ProfilerActivity.CPU]
    prof_sched = schedule(wait=0, warmup=args.warmup_steps, active=args.active_steps, repeat=1)

    with profile(
        activities=activities,
        schedule=prof_sched,
        record_shapes=True,
        with_stack=True,
    ) as prof:
        for _ in range(args.warmup_steps + args.active_steps):
            with record_function("phase::dataloader_h2d"):
                batch = next(data_iter)
                batch = batch.to(device, non_blocking=use_cuda)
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

    events = prof.events()
    stack_idx = build_event_stack_index(events)

    loss_syncs = 0
    loss_items = 0
    data_to_syncs = 0
    total_syncs = 0
    disp_index_put_calls = 0
    disp_total_cuda_ms = 0.0

    # Aggregate ATen/CUDA ops by (op_name, stack) for Top-15 CUDA check
    cuda_by_site: Dict[Tuple[str, str], float] = defaultdict(float)

    for evt in events:
        if _is_python_frame_event(evt):
            continue
        name = str(getattr(evt, "name", ""))
        if name.startswith("phase::") or name.startswith("ProfilerStep") or name.startswith("nn.Module:"):
            continue
        phase, stack = stack_idx.get(id(evt), ("<unknown>", "<no-python-stack>"))
        scuda_ms = _get_self_cuda_us(evt) / 1000.0
        if scuda_ms > 0.0:
            cuda_by_site[(name, stack)] += scuda_ms

        if name == "cudaStreamSynchronize":
            total_syncs += 1
            if "mace/modules/loss.py" in stack:
                loss_syncs += 1
            if "torch_geometric/data.py" in stack:
                data_to_syncs += 1
        elif name in ("aten::item", "aten::_local_scalar_dense"):
            if "mace/modules/loss.py" in stack:
                loss_items += 1
        elif name == "aten::_index_put_impl_" and "get_symmetric_displacement" in stack:
            disp_index_put_calls += 1

        if "get_symmetric_displacement" in stack:
            disp_total_cuda_ms += scuda_ms

    top15_cuda = sorted(cuda_by_site.items(), key=lambda kv: -kv[1])[:15]
    disp_in_top15 = any("get_symmetric_displacement" in stack for (_, stack), _ in top15_cuda)

    checks = [
        (
            "loss_py_zero_syncs",
            loss_syncs == 0,
            f"cudaStreamSynchronize in mace/modules/loss.py = {loss_syncs} (expected 0)",
        ),
        (
            "loss_py_zero_aten_item",
            loss_items == 0,
            f"aten::item / _local_scalar_dense in mace/modules/loss.py = {loss_items} (expected 0)",
        ),
        (
            "data_to_zero_syncs",
            data_to_syncs == 0,
            f"cudaStreamSynchronize in torch_geometric/data.py:to = {data_to_syncs} (expected 0; total step syncs={total_syncs})",
        ),
        (
            "disp_zero_index_put",
            disp_index_put_calls == 0,
            f"aten::_index_put_impl_ in get_symmetric_displacement = {disp_index_put_calls} (expected 0)",
        ),
        (
            "disp_not_in_top15_cuda",
            not disp_in_top15,
            f"get_symmetric_displacement in Top-15 CUDA = {disp_in_top15} "
            f"(total self_cuda={disp_total_cuda_ms:.3f} ms over {args.active_steps} steps)",
        ),
    ]

    lines = [
        "",
        "=" * 124,
        f"SPRINT 2A TARGETED VERIFICATION ({args.regime} | backend={args.backend} | {args.active_steps} active steps)",
        "=" * 124,
        f"{'CHECK':28s} | {'STATUS':6s} | DETAILS",
        "-" * 124,
    ]
    all_ok = True
    for cname, ok, detail in checks:
        if not ok:
            all_ok = False
        lines.append(f"{cname:28s} | {'PASS' if ok else 'FAIL':6s} | {detail}")
    lines.append("-" * 124)
    lines.append("Top-15 CUDA op sites (event-tree attributed):")
    for rank, ((op_name, stack), ms) in enumerate(top15_cuda, start=1):
        lines.append(f"  {rank:2d}. {ms:8.3f} ms | {op_name:36s} | {stack[:72]}")
    lines.append("=" * 124)
    lines.append(f"OVERALL SPRINT 2A TARGET CHECK: {'PASS' if all_ok else 'FAIL'}")
    lines.append("=" * 124)

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.append_report is not None:
        with args.append_report.open("a", encoding="utf-8") as fh:
            fh.write(summary)
        print(f"[APPENDED] Sprint 2A verification appended to: {args.append_report}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
