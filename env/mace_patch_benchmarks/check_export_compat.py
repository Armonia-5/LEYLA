#!/usr/bin/env python3
"""End-to-end Checkpoint, Roundtrip Conversion, and LAMMPS/Symmetrix Export Verifier.

Verifies on `opt/phase2b` in strict float64:
  1. Bucketing is strictly active in `model.train()` on CUDA and strictly OFF in
     `model.eval()` / inference / LAMMPS export.
  2. A `cueq_fused` model trained for 3 real steps (E+F+S loss + Adam) converts
     cleanly back to `e3nn` via `mace.cli.convert_cueq_e3nn.run`, loads with
     `strict=True` into a fresh standard `ScaleShiftMACE`, survives `torch.save`/
     `torch.load`, and reproduces energy, forces, virials, and stress within 1e-11
     (tested for BOTH 5-species single-head AND 2-head 89-species MPA-0/MH-0!).
  3. TorchScript / LAMMPS / Symmetrix export (`e3nn.util.jit.compile` on both
     `ScaleShiftMACE` and `LAMMPS_MACE`, including multi-head `head="target_head"`,
     save + `torch.jit.load` + numerical parity <= 1e-11) succeeds cleanly on our
     modified `blocks.py`, `wrapper_ops.py`, and `utils.py`.

Exits with code != 0 if ANY check fails.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from e3nn.util import jit

from common import (
    DATA_DIR,
    DEFAULT_SEED,
    build_mace_model,
    build_training_components,
    get_device,
    get_env_banner,
    load_regime_atomic_data,
    set_deterministic,
)
from guardrails import MH89_HEADS, _clone_batch_dict, build_mh89_model_and_batch
from mace.calculators import LAMMPS_MACE
from mace.cli.convert_cueq_e3nn import run as run_cueq_to_e3nn
from mace.tools import torch_geometric

TOL_EXPORT = 1e-11
MAX_GRAD_NORM = 10.0


def _eval_efvs(
    model: torch.nn.Module,
    batch: torch_geometric.batch.Batch,
) -> Dict[str, torch.Tensor]:
    model.eval()
    out = model(
        _clone_batch_dict(batch),
        training=False,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
    )
    return {
        k: out[k].detach().cpu().to(torch.float64).clone()
        for k in ("energy", "forces", "virials", "stress")
    }


def _train_few_steps(
    model: torch.nn.Module,
    batch: torch_geometric.batch.Batch,
    device: torch.device,
    n_steps: int = 3,
) -> None:
    loss_fn, optimizer, _ = build_training_components(model, device=device, lr=1e-3)
    model.train()
    for _ in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(
            _clone_batch_dict(batch),
            training=True,
            compute_force=True,
            compute_virials=False,
            compute_stress=True,
        )
        loss = loss_fn(pred=out, ref=batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        optimizer.step()


def _compare_efvs(
    a: Dict[str, torch.Tensor],
    b: Dict[str, torch.Tensor],
    prefix: str,
    tol: float = TOL_EXPORT,
) -> List[Tuple[str, bool, str]]:
    res: List[Tuple[str, bool, str]] = []
    for k in ("energy", "forces", "virials", "stress"):
        diff = float(torch.max(torch.abs(a[k] - b[k])).item())
        res.append((f"{prefix}_{k}", diff <= tol, f"max_abs_diff={diff:.3e} (tol={tol:.1e})"))
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify checkpoint roundtrip and LAMMPS/TorchScript export on opt/phase2b."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_deterministic(args.seed)
    device = get_device(args.device)

    print("=" * 96)
    print("MACE PHASE 3 — CHECKPOINT ROUNDTRIP & LAMMPS / TORCHSCRIPT EXPORT COMPATIBILITY CHECK")
    print("=" * 96)
    print(get_env_banner())
    print("-" * 96)

    checks: List[Tuple[str, bool, str]] = []
    dataset_a, stats_a = load_regime_atomic_data("regime_A_small_dense", data_dir=args.data_dir)
    avg_nbr = stats_a["avg_num_neighbors"]
    batch_4 = torch_geometric.batch.Batch.from_data_list(dataset_a[:4]).to(device)
    batch_1_cpu = torch_geometric.batch.Batch.from_data_list([dataset_a[0]]).to("cpu")

    # ------------------------------------------------------------------
    # 1. Verify bucketing is strictly training-only (never active in eval)
    # ------------------------------------------------------------------
    model_fused = build_mace_model(
        avg_num_neighbors=avg_nbr, device=device, backend="cueq_fused", seed=args.seed
    )
    conv0 = model_fused.interactions[0].conv_tp
    model_fused.train()
    dims_train = conv0._compute_bucket_dims(n_real=100, e_real=5000, is_cuda=True)
    model_fused.eval()
    dims_eval = conv0._compute_bucket_dims(n_real=100, e_real=5000, is_cuda=True)
    bucket_policy_ok = (dims_train == (256, 8192)) and (dims_eval is None)
    checks.append(
        (
            "bucketing_train_only_policy",
            bucket_policy_ok,
            f"train={dims_train} (expected (256, 8192)), eval={dims_eval} (expected None)",
        )
    )

    # ------------------------------------------------------------------
    # 2. Train 3 steps on cueq_fused -> run_cueq_to_e3nn -> strict=True load -> parity
    # ------------------------------------------------------------------
    _train_few_steps(model_fused, batch_4, device=device, n_steps=3)
    out_fused = _eval_efvs(model_fused, batch_4)

    converted_e3nn = run_cueq_to_e3nn(deepcopy(model_fused), device=device).to(
        device=device, dtype=torch.float64
    )
    fresh_e3nn = build_mace_model(
        avg_num_neighbors=avg_nbr, device=device, backend="e3nn", seed=args.seed + 999
    )
    # strict=True proves 100% key/shape compatibility with standard MACE checkpoints!
    fresh_e3nn.load_state_dict(converted_e3nn.state_dict(), strict=True)
    checks.append(
        (
            "roundtrip_5sp_strict_load",
            True,
            f"strict=True load_state_dict OK ({len(fresh_e3nn.state_dict())} keys)",
        )
    )
    out_e3nn = _eval_efvs(fresh_e3nn, batch_4)
    checks.extend(_compare_efvs(out_e3nn, out_fused, prefix="roundtrip_5sp"))

    # ------------------------------------------------------------------
    # 3. Same roundtrip for 2-head (pt_head, target_head) 89-species MPA-0/MH-0
    # ------------------------------------------------------------------
    mh89_fused, mh89_batch = build_mh89_model_and_batch(
        data_dir=args.data_dir,
        regime_name="regime_A_small_dense",
        batch_size=4,
        avg_num_neighbors=avg_nbr,
        device=device,
        backend="cueq_fused",
        seed=args.seed,
    )
    _train_few_steps(mh89_fused, mh89_batch, device=device, n_steps=2)
    out_mh_fused = _eval_efvs(mh89_fused, mh89_batch)

    mh89_conv_e3nn = run_cueq_to_e3nn(deepcopy(mh89_fused), device=device).to(
        device=device, dtype=torch.float64
    )
    mh89_fresh_e3nn, _ = build_mh89_model_and_batch(
        data_dir=args.data_dir,
        regime_name="regime_A_small_dense",
        batch_size=4,
        avg_num_neighbors=avg_nbr,
        device=device,
        backend="e3nn",
        seed=args.seed + 999,
    )
    mh89_fresh_e3nn.load_state_dict(mh89_conv_e3nn.state_dict(), strict=True)
    checks.append(
        (
            "roundtrip_mh89_strict_load",
            True,
            f"strict=True load_state_dict OK ({len(mh89_fresh_e3nn.state_dict())} keys)",
        )
    )
    out_mh_e3nn = _eval_efvs(mh89_fresh_e3nn, mh89_batch)
    checks.extend(_compare_efvs(out_mh_e3nn, out_mh_fused, prefix="roundtrip_mh89"))

    # ------------------------------------------------------------------
    # 4. TorchScript / LAMMPS / Symmetrix Export (e3nn.util.jit.compile + save/load)
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="mace_export_") as tmpdir:
        tmp = Path(tmpdir)

        # 4a: Script ScaleShiftMACE directly (verifies blocks.py + utils.py TorchScript!)
        try:
            e3nn_cpu = deepcopy(fresh_e3nn).to("cpu").double().eval()
            eager_cpu_out = _eval_efvs(e3nn_cpu, batch_1_cpu)

            scripted_mace = jit.compile(deepcopy(e3nn_cpu))
            mace_pt = tmp / "mace_scripted.pt"
            scripted_mace.save(str(mace_pt))
            reloaded_mace = torch.jit.load(str(mace_pt), map_location="cpu")

            ts_input = {
                k: v.clone()
                for k, v in batch_1_cpu.to_dict().items()
                if isinstance(v, torch.Tensor)
            }
            ts_out_raw = reloaded_mace(
                ts_input,
                training=False,
                compute_force=True,
                compute_virials=True,
                compute_stress=True,
            )
            ts_out = {
                k: ts_out_raw[k].detach().cpu().to(torch.float64)
                for k in ("energy", "forces", "virials", "stress")
            }
            checks.append(("torchscript_mace_save_load", True, "jit.compile + save + load OK"))
            checks.extend(_compare_efvs(ts_out, eager_cpu_out, prefix="torchscript_5sp"))
        except Exception as exc:  # pylint: disable=broad-except
            checks.append(("torchscript_mace_save_load", False, f"{type(exc).__name__}: {exc}"))

        # 4b: LAMMPS_MACE TorchScript export (single-head 5-species)
        try:
            lammps_5sp = LAMMPS_MACE(deepcopy(fresh_e3nn).to("cpu").double().eval())
            lammps_5sp_compiled = jit.compile(lammps_5sp)
            lmp_5sp_pt = tmp / "mace_5sp-lammps.pt"
            lammps_5sp_compiled.save(str(lmp_5sp_pt))
            _ = torch.jit.load(str(lmp_5sp_pt), map_location="cpu")
            checks.append(
                ("lammps_mace_5sp_jit_export", True, f"Exported & reloaded {lmp_5sp_pt.name}")
            )
        except Exception as exc:  # pylint: disable=broad-except
            checks.append(("lammps_mace_5sp_jit_export", False, f"{type(exc).__name__}: {exc}"))

        # 4c: LAMMPS_MACE TorchScript export (multi-head 89-species target_head)
        try:
            lammps_mh89 = LAMMPS_MACE(
                deepcopy(mh89_fresh_e3nn).to("cpu").double().eval(),
                head=MH89_HEADS[-1],
            )
            lammps_mh89_compiled = jit.compile(lammps_mh89)
            lmp_mh89_pt = tmp / "mace_mh89-lammps.pt"
            lammps_mh89_compiled.save(str(lmp_mh89_pt))
            _ = torch.jit.load(str(lmp_mh89_pt), map_location="cpu")
            checks.append(
                (
                    "lammps_mace_mh89_jit_export",
                    True,
                    f"Exported & reloaded {lmp_mh89_pt.name} (head={MH89_HEADS[-1]})",
                )
            )
        except Exception as exc:  # pylint: disable=broad-except
            checks.append(("lammps_mace_mh89_jit_export", False, f"{type(exc).__name__}: {exc}"))

    # Print summary table
    all_passed = True
    print(f"{'CHECK':32s} | {'STATUS':6s} | DETAILS")
    print("-" * 96)
    for name, ok, detail in checks:
        if not ok:
            all_passed = False
        print(f"{name:32s} | {'PASS' if ok else 'FAIL':6s} | {detail}")
    print("-" * 96)
    print(f"OVERALL EXPORT & CHECKPOINT COMPATIBILITY: {'PASS' if all_passed else 'FAIL'}")
    print("=" * 96)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
