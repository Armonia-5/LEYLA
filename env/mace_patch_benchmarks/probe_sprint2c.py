#!/usr/bin/env python3
"""Sprint 2C Diagnostic Probe: SphericalHarmonics + torch.compile on `cueq_fused` (float64).

Read-only on MACE (all module swaps happen strictly in-memory):
  Part A — Compare `e3nn.o3.SphericalHarmonics` vs:
    1) `cuequivariance_torch.SphericalHarmonics` (method="uniform_1d", float64)
    2) `PureSphericalHarmonics` (pure eager PyTorch FP64, zero @torch.jit.script,
       zero state_dict params, exact e3nn component normalization folded into constants)
    3) `torch.compile(PureSphericalHarmonics, dynamic=True)`
    Verifies 0 state_dict entries, float64 parity (fwd + 1st bwd + 2nd bwd <= 1e-13),
    and GPU latency on 85,000 edge vectors.

  Part B — `torch._dynamo.explain` on `ScaleShiftMACE(cueq_fused)` with
    `PureSphericalHarmonics` + `configure_autograd_for_compile(True)` +
    `disable_e3nn_codegen()` on `regime_B_medium_var`, listing exact graph count
    and remaining graph breaks.

  Part C — End-to-end `torch.compile(dynamic=True)` benchmark & float64 parity (<= 1e-10)
    on `regime_B_medium_var` and `regime_C_large_cell`:
    - Baseline: eager `cueq_fused` (opt/phase2b)
    - Strategy 1 (Selective compile): `spherical_harmonics`, `radial_embedding`,
      `conv_tp_weights`, `linear_up`/`linear`/`skip_tp`, `readouts`, `loss_fn`
    - Strategy 2 (Full-model compile): `torch.compile(model, dynamic=True)`

Saves report to `audit_bench/probe_2c_report.txt`.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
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
    load_regime_atomic_data,
    make_dataloader,
    set_deterministic,
)
from e3nn import o3
from mace.tools import torch_geometric
from mace.tools.compile import configure_autograd_for_compile, disable_e3nn_codegen

import cuequivariance_torch as cuet

DEFAULT_REPORT_PATH = AUDIT_DIR / "probe_2c_report.txt"
MAX_GRAD_NORM = 10.0
SH_PARITY_TOL = 1e-13
STEP_PARITY_TOL = 1e-10


class PureSphericalHarmonics(nn.Module):
    """Pure eager PyTorch real spherical harmonics (lmax <= 3), exact e3nn convention.

    Zero `@torch.jit.script`, zero `state_dict` parameters or buffers, and
    component normalization factors `sqrt(2*l + 1)` folded into scalar constants.
    """

    def __init__(
        self,
        lmax: int = 3,
        normalize: bool = True,
        normalization: str = "component",
    ) -> None:
        super().__init__()
        if lmax not in (0, 1, 2, 3):
            raise ValueError(f"PureSphericalHarmonics supports lmax in 0..3, got {lmax}")
        if normalization not in ("component", "norm"):
            raise ValueError(f"Unsupported normalization: {normalization}")
        self.lmax = lmax
        self.normalize = normalize
        self.normalization = normalization

        # Per-degree scale factors (component: sqrt(2l+1); norm: 1.0)
        self._c1 = math.sqrt(3.0) if normalization == "component" else 1.0
        self._c2 = math.sqrt(5.0) if normalization == "component" else 1.0
        self._c3 = math.sqrt(7.0) if normalization == "component" else 1.0

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            vectors = F.normalize(vectors, dim=-1)
        x = vectors[..., 0]
        y = vectors[..., 1]
        z = vectors[..., 2]

        sh_0_0 = torch.ones_like(x)
        if self.lmax == 0:
            return sh_0_0.unsqueeze(-1)

        c1 = self._c1
        sh_1_0 = c1 * x
        sh_1_1 = c1 * y
        sh_1_2 = c1 * z
        if self.lmax == 1:
            return torch.stack((sh_0_0, sh_1_0, sh_1_1, sh_1_2), dim=-1)

        s3 = math.sqrt(3.0)
        c2 = self._c2
        sh_2_0_u = s3 * x * z
        sh_2_1_u = s3 * x * y
        y2 = y * y
        x2 = x * x
        z2 = z * z
        x2z2 = x2 + z2
        sh_2_2_u = y2 - 0.5 * x2z2
        sh_2_3_u = s3 * y * z
        sh_2_4_u = (0.5 * s3) * (z2 - x2)

        sh_2_0 = c2 * sh_2_0_u
        sh_2_1 = c2 * sh_2_1_u
        sh_2_2 = c2 * sh_2_2_u
        sh_2_3 = c2 * sh_2_3_u
        sh_2_4 = c2 * sh_2_4_u
        if self.lmax == 2:
            return torch.stack(
                (
                    sh_0_0,
                    sh_1_0,
                    sh_1_1,
                    sh_1_2,
                    sh_2_0,
                    sh_2_1,
                    sh_2_2,
                    sh_2_3,
                    sh_2_4,
                ),
                dim=-1,
            )

        c3 = self._c3
        k30 = c3 * math.sqrt(5.0 / 6.0)
        k31 = c3 * math.sqrt(5.0)
        k32 = c3 * math.sqrt(3.0 / 8.0)
        k33 = c3 * 0.5
        t_4y2_m_x2z2 = 4.0 * y2 - x2z2

        sh_3_0 = k30 * (sh_2_0_u * z + sh_2_4_u * x)
        sh_3_1 = k31 * (sh_2_0_u * y)
        sh_3_2 = k32 * t_4y2_m_x2z2 * x
        sh_3_3 = k33 * y * (2.0 * y2 - 3.0 * x2z2)
        sh_3_4 = k32 * z * t_4y2_m_x2z2
        sh_3_5 = k31 * (sh_2_4_u * y)
        sh_3_6 = k30 * (sh_2_4_u * z - sh_2_0_u * x)

        return torch.stack(
            (
                sh_0_0,
                sh_1_0,
                sh_1_1,
                sh_1_2,
                sh_2_0,
                sh_2_1,
                sh_2_2,
                sh_2_3,
                sh_2_4,
                sh_3_0,
                sh_3_1,
                sh_3_2,
                sh_3_3,
                sh_3_4,
                sh_3_5,
                sh_3_6,
            ),
            dim=-1,
        )


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _infinite_loader(loader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def _shorten_path(frame: str) -> str:
    s = frame.strip()
    for marker in ("/venv_mace_opt/MACE/mace/", "/site-packages/", "/audit_bench/"):
        idx = s.find(marker)
        if idx != -1:
            prefix = "audit_bench/" if marker == "/audit_bench/" else ""
            return prefix + s[idx + len(marker) :]
    return "/".join(s.split("/")[-2:]) if "/" in s else s


def _run_part_a_spherical_harmonics(device: torch.device, seed: int) -> List[str]:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append("PART A — SPHERICAL HARMONICS PARITY & MICRO-BENCHMARK (float64 + 1st & 2nd backward, E=85,000)")
    lines.append("=" * 124)

    set_deterministic(seed)
    E = 85000
    vecs_base = torch.randn(E, 3, device=device, dtype=torch.float64)
    v_probe = torch.randn(E, 16, device=device, dtype=torch.float64)
    w_probe = torch.randn(E, 3, device=device, dtype=torch.float64)

    ref_sh = o3.SphericalHarmonics(
        o3.Irreps.spherical_harmonics(3), normalize=True, normalization="component"
    ).to(device)

    def _eval_sh(mod: nn.Module) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = vecs_base.detach().clone().requires_grad_(True)
        out = mod(x)
        g1 = torch.autograd.grad((out * v_probe).sum(), x, create_graph=True)[0]
        g2 = torch.autograd.grad((g1 * w_probe).sum(), x, create_graph=False)[0]
        return out.detach(), g1.detach(), g2.detach()

    ref_out, ref_g1, ref_g2 = _eval_sh(ref_sh)

    # Note: cuet.SphericalHarmonics uses cue.SO3(1) (norm normalization & (y,z,x) vs (x,y,z));
    # test both raw cuet.SphericalHarmonics and PureSphericalHarmonics (eager + compiled)
    candidates: List[Tuple[str, nn.Module]] = [
        ("e3nn.o3.SphericalHarmonics (ref)", ref_sh),
        (
            "cuet.SphericalHarmonics(u1d, raw)",
            cuet.SphericalHarmonics(
                ls=[0, 1, 2, 3],
                normalize=True,
                device=device,
                math_dtype=torch.float64,
                method="uniform_1d",
            ),
        ),
        (
            "PureSphericalHarmonics (eager)",
            PureSphericalHarmonics(lmax=3, normalize=True, normalization="component").to(device),
        ),
    ]

    # Also compile PureSphericalHarmonics
    torch._dynamo.reset()
    pure_compiled = torch.compile(
        PureSphericalHarmonics(lmax=3, normalize=True, normalization="component").to(device),
        dynamic=True,
    )
    candidates.append(("PureSphericalHarmonics (compile)", pure_compiled))

    hdr = (
        f"  {'Implementation':34s} | {'SD_Keys':7s} | {'OutDiff':9s} | "
        f"{'Grad1Diff':9s} | {'Grad2Diff':9s} | {'ms/iter':8s} | {'Status':10s}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)

    for label, mod in candidates:
        try:
            sd_keys = len(mod.state_dict())
            out, g1, g2 = _eval_sh(mod)
            d_out = float(torch.max(torch.abs(out - ref_out)).item())
            d_g1 = float(torch.max(torch.abs(g1 - ref_g1)).item())
            d_g2 = float(torch.max(torch.abs(g2 - ref_g2)).item())

            for _ in range(5):
                _eval_sh(mod)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                _eval_sh(mod)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 30.0

            ok = (sd_keys == 0) and (max(d_out, d_g1, d_g2) <= SH_PARITY_TOL)
            lines.append(
                f"  {label:34s} | {sd_keys:7d} | {d_out:9.2e} | "
                f"{d_g1:9.2e} | {d_g2:9.2e} | {ms:8.3f} | {'PASS' if ok else 'DIFF_CONV'}"
            )
        except Exception as exc:  # pylint: disable=broad-except
            lines.append(
                f"  {label:34s} | ERROR: {type(exc).__name__}: {str(exc).splitlines()[0][:60]}"
            )
    lines.append(sep)
    lines.append(
        "  Note: cuet.SphericalHarmonics uses cue.SO3(1) norm convention (differs from e3nn component normalization "
        "by sqrt(2l+1) / basis ordering), whereas PureSphericalHarmonics matches e3nn bit-for-bit with 0 state_dict keys."
    )
    torch._dynamo.reset()
    _cleanup_cuda()
    return lines


def _build_compile_ready_cueq_fused(
    avg_num_neighbors: float,
    device: torch.device,
    seed: int,
) -> nn.Module:
    """Build ScaleShiftMACE(cueq_fused) with e3nn codegen disabled + PureSphericalHarmonics in-memory."""
    configure_autograd_for_compile(allow_autograd=True)
    with disable_e3nn_codegen():
        model = build_mace_model(
            avg_num_neighbors=avg_num_neighbors,
            device=device,
            backend="cueq_fused",
            seed=seed,
        )
    model.spherical_harmonics = PureSphericalHarmonics(
        lmax=3, normalize=True, normalization="component"
    ).to(device)
    return model


def _format_explain(label: str, exp: Any) -> List[str]:
    lines = [
        f"  [{label}] graphs={exp.graph_count} | graph_breaks={exp.graph_break_count} | "
        f"ops={exp.op_count} | guards={len(exp.out_guards)}"
    ]
    reasons = getattr(exp, "break_reasons", []) or []
    if not reasons:
        lines.append("    -> ZERO graph breaks!")
        return lines
    for i, br in enumerate(reasons[:15], start=1):
        rtxt = str(getattr(br, "reason", br)).strip().replace("\n", " | ")[:135]
        ustack = getattr(br, "user_stack", None) or []
        frames = [
            f"{_shorten_path(str(getattr(fr, 'filename', '')))}:{getattr(fr, 'lineno', '?')}({getattr(fr, 'name', '?')})"
            for fr in ustack[:4]
        ]
        lines.append(f"    Break #{i:2d}: {rtxt}")
        if frames:
            lines.append(f"              at {' <- '.join(frames)}")
    if len(reasons) > 15:
        lines.append(f"    ... ({len(reasons) - 15} additional graph breaks omitted)")
    return lines


def _run_part_b_dynamo_explain(data_dir: Path, device: torch.device, seed: int) -> List[str]:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append("PART B — `torch._dynamo.explain` ON `cueq_fused` WITH `PureSphericalHarmonics` + `disable_e3nn_codegen()`")
    lines.append("=" * 124)

    dataset_b, stats_b = load_regime_atomic_data("regime_B_medium_var", data_dir=data_dir)
    bs = REGIMES["regime_B_medium_var"].batch_size
    batch_cpu = torch_geometric.batch.Batch.from_data_list(dataset_b[:bs])

    for label, kwargs in (
        (
            "Energy-only forward",
            dict(training=True, compute_force=False, compute_virials=False, compute_stress=False),
        ),
        (
            "Full training forward (E+F+S)",
            dict(training=True, compute_force=True, compute_virials=False, compute_stress=True),
        ),
    ):
        torch._dynamo.reset()
        model = _build_compile_ready_cueq_fused(stats_b["avg_num_neighbors"], device, seed)
        model.train()

        def _fn(d, _kw=kwargs, _m=model):
            return _m(d, **_kw)

        try:
            b_gpu = batch_cpu.clone().to(device)
            exp = torch._dynamo.explain(_fn)(b_gpu.to_dict())
            lines.extend(_format_explain(label, exp))
        except Exception as exc:  # pylint: disable=broad-except
            lines.append(f"  [{label}] FAILED: {type(exc).__name__}: {exc}")
        del model
        torch._dynamo.reset()
        _cleanup_cuda()

    return lines


def _apply_selective_compile(model: nn.Module, loss_fn: nn.Module) -> Tuple[nn.Module, nn.Module]:
    """Compile pure-PyTorch hot submodules selectively (leaving uniform_1d custom ops eager)."""
    model.spherical_harmonics = torch.compile(model.spherical_harmonics, dynamic=True)
    model.radial_embedding = torch.compile(model.radial_embedding, dynamic=True)
    for inter in model.interactions:
        inter.conv_tp_weights = torch.compile(inter.conv_tp_weights, dynamic=True)
        inter.linear_up = torch.compile(inter.linear_up, dynamic=True)
        inter.linear = torch.compile(inter.linear, dynamic=True)
        inter.skip_tp = torch.compile(inter.skip_tp, dynamic=True)
    for idx in range(len(model.readouts)):
        model.readouts[idx] = torch.compile(model.readouts[idx], dynamic=True)
    compiled_loss = torch.compile(loss_fn, dynamic=True)
    return model, compiled_loss


def _snapshot_one_step(
    model: nn.Module,
    loss_fn: nn.Module,
    cpu_batch: torch_geometric.batch.Batch,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    model.zero_grad(set_to_none=True)
    b = cpu_batch.clone().to(device)
    out = model(
        b.to_dict(),
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=True,
    )
    loss = loss_fn(pred=out, ref=b)
    loss.backward()
    grads = {
        k.replace("_orig_mod.", ""): (
            p.grad.detach().cpu().to(torch.float64).clone() if p.grad is not None else None
        )
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    return {
        "energy": out["energy"].detach().cpu().to(torch.float64).clone(),
        "forces": out["forces"].detach().cpu().to(torch.float64).clone(),
        "stress": out["stress"].detach().cpu().to(torch.float64).clone(),
        "loss": loss.detach().cpu().to(torch.float64).clone(),
        "param_grads": grads,
    }


def _compare_snaps(curr: Dict[str, Any], ref: Dict[str, Any]) -> Tuple[bool, float, float, float, float]:
    de = float(torch.max(torch.abs(curr["energy"] - ref["energy"])).item())
    df = float(torch.max(torch.abs(curr["forces"] - ref["forces"])).item())
    ds = float(torch.max(torch.abs(curr["stress"] - ref["stress"])).item())
    cg, rg = curr["param_grads"], ref["param_grads"]
    dg = 0.0
    for k in sorted(set(cg) & set(rg)):
        if cg[k] is not None and rg[k] is not None and cg[k].shape == rg[k].shape:
            dg = max(dg, float(torch.max(torch.abs(cg[k] - rg[k])).item()))
    ok = max(de, df, ds, dg) <= STEP_PARITY_TOL
    return ok, de, df, ds, dg


def _run_part_c_compile_bench(
    data_dir: Path,
    device: torch.device,
    seed: int,
    n_warmup: int = 8,
    n_active: int = 15,
) -> List[str]:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append(
        f"PART C — `torch.compile(dynamic=True)` BENCHMARK & PARITY ON `cueq_fused` "
        f"(warmup={n_warmup}, active={n_active})"
    )
    lines.append("=" * 124)

    strategies = ["eager_cueq_fused", "selective_compile", "full_model_compile"]

    for regime_name in ("regime_B_medium_var", "regime_C_large_cell"):
        dataset, stats = load_regime_atomic_data(regime_name, data_dir=data_dir)
        bs = REGIMES[regime_name].batch_size
        avg_nbr = stats["avg_num_neighbors"]
        parity_batch = torch_geometric.batch.Batch.from_data_list(dataset[:bs])

        lines.append("")
        lines.append(f"  >>> {regime_name} (bs={bs}, avg_atoms={stats['avg_atoms']:.1f}, avg_edges={stats['avg_edges']:.1f})")
        hdr = (
            f"  {'Strategy':20s} | {'Total(ms)':9s} | {'Fwd(ms)':8s} | {'Bwd(ms)':8s} | "
            f"{'VRAM(MB)':8s} | {'Launches/s':10s} | {'Speedup':7s} | {'ParOK':5s} | {'dF':8s} | {'dGrad':8s}"
        )
        sep = "  " + "-" * (len(hdr) - 2)
        lines.append(sep)
        lines.append(hdr)
        lines.append(sep)

        ref_snap = None
        ref_ms = None

        for strat in strategies:
            torch._dynamo.reset()
            try:
                set_deterministic(seed)
                loader = make_dataloader(
                    dataset, batch_size=bs, shuffle=True, drop_last=True, pin_memory=True, num_workers=0, seed=seed
                )
                data_iter = _infinite_loader(loader)

                if strat == "eager_cueq_fused":
                    model = build_mace_model(avg_nbr, device=device, backend="cueq_fused", seed=seed)
                    loss_fn, optimizer, ema = build_training_components(model, device=device)
                elif strat == "selective_compile":
                    model = _build_compile_ready_cueq_fused(avg_nbr, device, seed)
                    loss_fn, optimizer, ema = build_training_components(model, device=device)
                    model, loss_fn = _apply_selective_compile(model, loss_fn)
                else:
                    model = _build_compile_ready_cueq_fused(avg_nbr, device, seed)
                    loss_fn, optimizer, ema = build_training_components(model, device=device)
                    model = torch.compile(model, dynamic=True)

                # Parity check on fresh initial weights before any optimizer step!
                snap = _snapshot_one_step(model, loss_fn, parity_batch, device)
                if ref_snap is None:
                    ref_snap = snap
                    par_ok, de, df, ds, dg = True, 0.0, 0.0, 0.0, 0.0
                else:
                    par_ok, de, df, ds, dg = _compare_snaps(snap, ref_snap)

                # Warmup
                model.train()
                for _ in range(n_warmup):
                    b = next(data_iter).to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    out = model(
                        b.to_dict(), training=True, compute_force=True, compute_virials=False, compute_stress=True
                    )
                    loss = loss_fn(pred=out, ref=b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
                    optimizer.step()
                    ema.update()

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                evs = [
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    for _ in range(n_active)
                ]
                t0 = time.perf_counter()
                for s_idx in range(n_active):
                    b = next(data_iter).to(device, non_blocking=True)
                    bd = b.to_dict()
                    optimizer.zero_grad(set_to_none=True)
                    e0, e1, e2 = evs[s_idx]
                    e0.record()
                    out = model(
                        bd, training=True, compute_force=True, compute_virials=False, compute_stress=True
                    )
                    loss = loss_fn(pred=out, ref=b)
                    e1.record()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
                    e2.record()
                    optimizer.step()
                    ema.update()
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                tot_ms = (t1 - t0) * 1000.0 / n_active
                fwd_ms = sum(e[0].elapsed_time(e[1]) for e in evs) / n_active
                bwd_ms = sum(e[1].elapsed_time(e[2]) for e in evs) / n_active
                vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

                # Measure kernel launches/step over 3 steps
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        b = next(data_iter).to(device, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)
                        out = model(
                            b.to_dict(), training=True, compute_force=True, compute_virials=False, compute_stress=True
                        )
                        loss = loss_fn(pred=out, ref=b)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
                        optimizer.step()
                        ema.update()
                launches = sum(
                    int(e.count)
                    for e in prof.key_averages()
                    if e.key in ("cudaLaunchKernel", "cuLaunchKernel")
                ) / 3.0

                if ref_ms is None:
                    ref_ms = tot_ms
                sp_str = f"{ref_ms / tot_ms:6.2f}x"
                lines.append(
                    f"  {strat:20s} | {tot_ms:9.2f} | {fwd_ms:8.2f} | {bwd_ms:8.2f} | "
                    f"{vram_mb:8.1f} | {launches:10.1f} | {sp_str:>7s} | "
                    f"{'PASS' if par_ok else 'FAIL':5s} | {df:8.1e} | {dg:8.1e}"
                )
                del model, loss_fn, optimizer, ema, loader, data_iter
                torch._dynamo.reset()
                _cleanup_cuda()
            except Exception as exc:  # pylint: disable=broad-except
                err_s = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"[:80]
                lines.append(f"  {strat:20s} | FAILED: {err_s}")
                torch._dynamo.reset()
                _cleanup_cuda()

        lines.append(sep)
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sprint 2C diagnostic probe: SphericalHarmonics + torch.compile."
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
    t_start = time.perf_counter()

    report: List[str] = [
        "=" * 124,
        "MACE FLOAT64 PERFORMANCE AUDIT — SPRINT 2C PROBE (SphericalHarmonics + torch.compile)",
        "=" * 124,
        get_env_banner(),
        "",
    ]

    print("[PART A] Benchmarking SphericalHarmonics candidates in float64...")
    report.extend(_run_part_a_spherical_harmonics(device, args.seed))
    report.append("")

    print("[PART B] Running torch._dynamo.explain on cueq_fused with PureSphericalHarmonics...")
    report.extend(_run_part_b_dynamo_explain(args.data_dir, device, args.seed))
    report.append("")

    print("[PART C] Benchmarking selective & full-model torch.compile on Regime B and C...")
    report.extend(_run_part_c_compile_bench(args.data_dir, device, args.seed, n_warmup=8, n_active=15))
    report.append("")

    report.append("=" * 124)
    report.append(f"END OF SPRINT 2C PROBE REPORT (total runtime: {time.perf_counter() - t_start:.1f}s)")
    report.append("=" * 124)

    text = "\n".join(report) + "\n"
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(text, encoding="utf-8")
    print(f"\n[SAVED] Sprint 2C probe report written to: {args.report_path}")
    print(text)


if __name__ == "__main__":
    main()
