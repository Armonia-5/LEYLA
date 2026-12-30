#!/usr/bin/env python3
"""Physics and numerical guardrail suite in float64 for MACE performance auditing.

Verifies:
  1. Deterministic baseline (save / compare) of energy, forces, virials, stress,
     loss, state_dict schema, and parameter gradients after 1 backward step
     (5-species single-head ScaleShiftMACE).
  2. Multi-head 89-species guardrail (MPA-0 / MH-0 / Symmetrix compatibility):
     ScaleShiftMACE with heads=["pt_head", "target_head"] and Z=1..89 in float64:
       (a) Exact identity of all state_dict keys, shapes, and dtypes.
       (b) Numerical parity of energy (<= 1e-11), forces / stress / virials /
           loss / parameter gradients after 1 backward step (<= 1e-10).
  3. SO(3) rotational equivariance (energy <= 1e-10, forces <= 1e-9, stress/virials <= 1e-9).
  4. Analytical vs central finite-difference forces (-dE/dr) on a subset of atoms
     covering all 5 chemical species (<= 1e-6).

Returns exit code != 0 if ANY check fails.
"""

from __future__ import annotations

import argparse
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from common import (
    AUDIT_DIR,
    DATA_DIR,
    DEFAULT_SEED,
    R_MAX,
    SPECIES,
    build_mace_model,
    build_training_components,
    get_device,
    get_env_banner,
    load_regime_atomic_data,
    set_deterministic,
)
from e3nn import o3
from mace import data, modules
from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq
from mace.data import KeySpecification
from mace.data.utils import load_from_xyz
from mace.tools import AtomicNumberTable, torch_geometric

DEFAULT_BASELINE_PATH = AUDIT_DIR / "baseline_fp64.pt"
DEFAULT_MH89_BASELINE_PATH = AUDIT_DIR / "baseline_mh89_fp64.pt"

MH89_HEADS: List[str] = ["pt_head", "target_head"]
MH89_SPECIES: List[int] = list(range(1, 90))  # Z = 1..89 (MPA-0 / MH-0)

# Guardrail tolerances (float64)
TOL_SO3_ENERGY = 1e-10
TOL_SO3_FORCES = 1e-9
TOL_SO3_STRESS = 1e-9
TOL_FD_FORCES = 1e-6

TOL_BASE_ENERGY = 1e-10
TOL_BASE_FORCES = 1e-9
TOL_BASE_VIRIALS = 1e-9
TOL_BASE_STRESS = 1e-9
TOL_BASE_GRADS = 1e-8

# Stricter tolerances for Multi-Head 89-species (MPA-0 / MH-0 / Symmetrix)
TOL_MH89_ENERGY = 1e-11
TOL_MH89_FORCES = 1e-10
TOL_MH89_VIRIALS = 1e-10
TOL_MH89_STRESS = 1e-10
TOL_MH89_GRADS = 1e-10


def _clone_batch_dict(batch: torch_geometric.batch.Batch) -> Dict[str, torch.Tensor]:
    """Return a fresh dict with cloned tensors (prepare_graph mutates data in-place)."""
    raw = batch.to_dict()
    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in raw.items()}


def _extract_state_dict_spec(model: torch.nn.Module) -> List[Tuple[str, Tuple[int, ...], str]]:
    """Return exact ordered (key, shape, dtype_str) signature of model.state_dict()."""
    return [
        (k, tuple(v.shape), str(v.dtype))
        for k, v in model.state_dict().items()
    ]


def _compare_state_dict_spec(
    curr_spec: List[Tuple[str, Tuple[int, ...], str]],
    ref_spec: List[Tuple[str, Tuple[int, ...], str]],
    label: str,
) -> Tuple[str, bool, str]:
    if curr_spec == ref_spec:
        return (
            label,
            True,
            f"Exact match: {len(curr_spec)} keys, all shapes & dtypes identical",
        )
    curr_map = {k: (sh, dt) for k, sh, dt in curr_spec}
    ref_map = {k: (sh, dt) for k, sh, dt in ref_spec}
    missing = sorted(set(ref_map) - set(curr_map))
    extra = sorted(set(curr_map) - set(ref_map))
    mismatched = [
        f"{k}({curr_map[k]} vs {ref_map[k]})"
        for k in sorted(set(curr_map) & set(ref_map))
        if curr_map[k] != ref_map[k]
    ]
    order_diff = (not missing and not extra and not mismatched)
    detail = (
        f"missing={len(missing)}, extra={len(extra)}, shape/dtype_mismatch={len(mismatched)}, "
        f"order_diff={order_diff}"
    )
    if missing:
        detail += f" | missing[:3]={missing[:3]}"
    if extra:
        detail += f" | extra[:3]={extra[:3]}"
    if mismatched:
        detail += f" | mismatch[:3]={mismatched[:3]}"
    return (label, False, detail)


def build_mh89_model_and_batch(
    data_dir: Path,
    regime_name: str,
    batch_size: int,
    avg_num_neighbors: float,
    device: torch.device,
    backend: str,
    seed: int,
) -> Tuple[torch.nn.Module, torch_geometric.batch.Batch]:
    """Build a 2-head (pt_head, target_head) 89-species ScaleShiftMACE + mixed-head batch."""
    set_deterministic(seed + 77)
    rng = np.random.default_rng(seed + 77)
    # Atomic energies shape: [n_heads, n_elements] = (2, 89)
    atomic_energies = rng.uniform(-10.0, -0.5, size=(len(MH89_HEADS), len(MH89_SPECIES))).astype(
        np.float64
    )

    model = modules.ScaleShiftMACE(
        r_max=R_MAX,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=2,
        num_elements=len(MH89_SPECIES),
        hidden_irreps=o3.Irreps("128x0e + 128x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=atomic_energies,
        avg_num_neighbors=float(avg_num_neighbors),
        atomic_numbers=MH89_SPECIES,
        correlation=3,
        gate=modules.gate_dict["silu"],
        pair_repulsion=False,
        apply_cutoff=True,
        use_reduced_cg=True,
        radial_MLP=[64, 64, 64],
        radial_type="bessel",
        atomic_inter_scale=[1.0, 1.0],
        atomic_inter_shift=[0.0, 0.0],
        heads=MH89_HEADS,
    ).to(device=device, dtype=torch.float64)

    if backend in ("cueq", "cueq_fused"):
        model = run_e3nn_to_cueq(
            deepcopy(model),
            device=device,
            conv_fusion=(backend == "cueq_fused"),
        ).to(device=device, dtype=torch.float64)

    # Load configs and map into 89-species table with alternating pt_head / target_head
    xyz_path = Path(data_dir) / f"{regime_name}.extxyz"
    key_spec = KeySpecification.from_defaults()
    _, configs = load_from_xyz(
        file_path=str(xyz_path),
        key_specification=key_spec,
        head_name="pt_head",
        extract_atomic_energies=False,
    )
    z_table_89 = AtomicNumberTable(MH89_SPECIES)
    selected_graphs = []
    for i, cfg in enumerate(configs[:batch_size]):
        cfg_copy = deepcopy(cfg)
        cfg_copy.head = MH89_HEADS[i % len(MH89_HEADS)]
        selected_graphs.append(
            data.AtomicData.from_config(
                cfg_copy,
                z_table=z_table_89,
                cutoff=R_MAX,
                heads=MH89_HEADS,
            )
        )
    batch = torch_geometric.batch.Batch.from_data_list(selected_graphs).to(device)
    return model, batch


def _rodrigues_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Construct an exact proper rotation matrix R in SO(3) (det(R) = +1)."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    k_mat = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    rot = (
        np.eye(3, dtype=np.float64)
        + math.sin(angle_rad) * k_mat
        + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)
    )
    assert abs(np.linalg.det(rot) - 1.0) < 1e-14
    assert np.max(np.abs(rot.T @ rot - np.eye(3))) < 1e-14
    return rot


def _rotate_batch_dict(
    batch_dict: Dict[str, torch.Tensor],
    rot_t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Rigidly rotate positions, cell, and shifts by R in SO(3) (row-vector convention)."""
    rotated = {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in batch_dict.items()
    }
    rot_T = rot_t.transpose(0, 1)
    rotated["positions"] = rotated["positions"] @ rot_T
    rotated["shifts"] = rotated["shifts"] @ rot_T
    cell = rotated["cell"]
    if cell.ndim == 2:
        rotated["cell"] = cell @ rot_T
    else:
        rotated["cell"] = torch.matmul(cell, rot_T)
    return rotated


def run_forward_backward_snapshot(
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    batch: torch_geometric.batch.Batch,
) -> Dict[str, object]:
    """Execute 1 deterministic forward + backward step and collect outputs & grads."""
    model.train()
    model.zero_grad(set_to_none=True)

    batch_dict = _clone_batch_dict(batch)
    output = model(
        batch_dict,
        training=True,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
    )
    loss = loss_fn(pred=output, ref=batch)
    loss.backward()

    param_grads: Dict[str, Optional[torch.Tensor]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        param_grads[name] = (
            param.grad.detach().cpu().to(torch.float64).clone()
            if param.grad is not None
            else None
        )

    return {
        "energy": output["energy"].detach().cpu().to(torch.float64).clone(),
        "forces": output["forces"].detach().cpu().to(torch.float64).clone(),
        "virials": output["virials"].detach().cpu().to(torch.float64).clone(),
        "stress": output["stress"].detach().cpu().to(torch.float64).clone(),
        "loss": loss.detach().cpu().to(torch.float64).clone(),
        "param_grads": param_grads,
    }


def check_finiteness(snapshot: Dict[str, object]) -> Tuple[bool, str]:
    """Ensure no NaN or Inf exists in outputs or parameter gradients."""
    for key in ("energy", "forces", "virials", "stress", "loss"):
        t = snapshot[key]
        assert isinstance(t, torch.Tensor)
        if not torch.isfinite(t).all():
            return False, f"Non-finite values in output '{key}'"
    grads = snapshot["param_grads"]
    assert isinstance(grads, dict)
    non_none = 0
    for name, g in grads.items():
        if g is None:
            continue
        non_none += 1
        if not torch.isfinite(g).all():
            return False, f"Non-finite values in gradient '{name}'"
    if non_none == 0:
        return False, "No parameter received a gradient"
    return True, f"All outputs finite; {non_none}/{len(grads)} params have finite grads"


def compare_snapshots(
    curr: Dict[str, object],
    ref: Dict[str, object],
    same_backend: bool = True,
    prefix: str = "baseline_",
    tol_energy: float = TOL_BASE_ENERGY,
    tol_forces: float = TOL_BASE_FORCES,
    tol_virials: float = TOL_BASE_VIRIALS,
    tol_stress: float = TOL_BASE_STRESS,
    tol_grads: float = TOL_BASE_GRADS,
) -> List[Tuple[str, bool, str]]:
    """Compare two forward+backward snapshots within float64 tolerances."""
    results: List[Tuple[str, bool, str]] = []
    checks = [
        (f"{prefix}energy", "energy", tol_energy),
        (f"{prefix}forces", "forces", tol_forces),
        (f"{prefix}virials", "virials", tol_virials),
        (f"{prefix}stress", "stress", tol_stress),
        (f"{prefix}loss", "loss", tol_forces),
    ]
    for label, key, tol in checks:
        c_t = curr[key]
        r_t = ref[key]
        assert isinstance(c_t, torch.Tensor) and isinstance(r_t, torch.Tensor)
        diff = float(torch.max(torch.abs(c_t - r_t)).item())
        ok = diff <= tol
        results.append((label, ok, f"max_abs_diff={diff:.3e} (tol={tol:.1e})"))

    c_grads = curr["param_grads"]
    r_grads = ref["param_grads"]
    assert isinstance(c_grads, dict) and isinstance(r_grads, dict)

    shared_keys = sorted(set(c_grads.keys()) & set(r_grads.keys()))
    missing_keys = sorted(set(r_grads.keys()) - set(c_grads.keys()))
    extra_keys = sorted(set(c_grads.keys()) - set(r_grads.keys()))

    max_grad_diff = 0.0
    worst_param = "<none>"
    compared = 0
    shape_mismatch: List[str] = []

    for k in shared_keys:
        cg, rg = c_grads[k], r_grads[k]
        if cg is None and rg is None:
            continue
        if (cg is None) != (rg is None):
            results.append(
                (
                    f"{prefix}param_grads",
                    False,
                    f"Grad presence mismatch on '{k}': curr={cg is not None}, ref={rg is not None}",
                )
            )
            return results
        assert cg is not None and rg is not None
        if cg.shape != rg.shape:
            shape_mismatch.append(f"{k}({tuple(cg.shape)} vs {tuple(rg.shape)})")
            continue
        d = float(torch.max(torch.abs(cg - rg)).item())
        compared += 1
        if d > max_grad_diff:
            max_grad_diff = d
            worst_param = k

    if same_backend and (missing_keys or extra_keys or shape_mismatch):
        results.append(
            (
                f"{prefix}param_grads",
                False,
                f"Param structure changed: missing={len(missing_keys)}, "
                f"extra={len(extra_keys)}, shape_mismatch={len(shape_mismatch)}",
            )
        )
    else:
        ok = compared > 0 and max_grad_diff <= tol_grads
        detail = (
            f"max_abs_diff={max_grad_diff:.3e} (tol={tol_grads:.1e}) "
            f"over {compared} params [worst={worst_param}]"
        )
        if not same_backend and (missing_keys or shape_mismatch):
            detail += (
                f" (cross-backend: {len(missing_keys)} remapped, "
                f"{len(shape_mismatch)} reshaped)"
            )
        results.append((f"{prefix}param_grads", ok, detail))

    return results


def check_so3_equivariance(
    model: torch.nn.Module,
    batch: torch_geometric.batch.Batch,
    device: torch.device,
) -> List[Tuple[str, bool, str]]:
    """Verify SO(3) invariance of energy and equivariance of forces, stress, virials."""
    model.eval()
    base_dict = _clone_batch_dict(batch)
    base_out = model(
        base_dict,
        training=False,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
    )
    e_ref = base_out["energy"].detach()
    f_ref = base_out["forces"].detach()
    s_ref = base_out["stress"].detach()
    v_ref = base_out["virials"].detach()

    test_rotations = [
        _rodrigues_rotation(np.array([1.0, 2.0, 3.0]), 0.73),
        _rodrigues_rotation(np.array([-2.0, 0.5, 1.5]), 2.11),
        _rodrigues_rotation(np.array([0.3, -1.7, -0.9]), 1.49),
    ]

    max_e_err = 0.0
    max_f_err = 0.0
    max_s_err = 0.0
    max_v_err = 0.0

    for rot_np in test_rotations:
        rot_t = torch.tensor(rot_np, dtype=torch.float64, device=device)
        rot_dict = _rotate_batch_dict(_clone_batch_dict(batch), rot_t)
        rot_out = model(
            rot_dict,
            training=False,
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
        )

        e_rot = rot_out["energy"].detach()
        f_rot = rot_out["forces"].detach()
        s_rot = rot_out["stress"].detach()
        v_rot = rot_out["virials"].detach()

        f_expected = f_ref @ rot_t.transpose(0, 1)
        s_expected = torch.einsum("ij,bjk,lk->bil", rot_t, s_ref, rot_t)
        v_expected = torch.einsum("ij,bjk,lk->bil", rot_t, v_ref, rot_t)

        max_e_err = max(max_e_err, float(torch.max(torch.abs(e_rot - e_ref)).item()))
        max_f_err = max(
            max_f_err, float(torch.max(torch.abs(f_rot - f_expected)).item())
        )
        max_s_err = max(
            max_s_err, float(torch.max(torch.abs(s_rot - s_expected)).item())
        )
        max_v_err = max(
            max_v_err, float(torch.max(torch.abs(v_rot - v_expected)).item())
        )

    return [
        (
            "so3_energy_invariance",
            max_e_err <= TOL_SO3_ENERGY,
            f"max_abs_err={max_e_err:.3e} across {len(test_rotations)} rotations (tol={TOL_SO3_ENERGY:.1e})",
        ),
        (
            "so3_force_equivariance",
            max_f_err <= TOL_SO3_FORCES,
            f"max_abs_err={max_f_err:.3e} across {len(test_rotations)} rotations (tol={TOL_SO3_FORCES:.1e})",
        ),
        (
            "so3_stress_equivariance",
            max_s_err <= TOL_SO3_STRESS,
            f"max_abs_err={max_s_err:.3e} across {len(test_rotations)} rotations (tol={TOL_SO3_STRESS:.1e})",
        ),
        (
            "so3_virials_equivariance",
            max_v_err <= TOL_SO3_STRESS,
            f"max_abs_err={max_v_err:.3e} across {len(test_rotations)} rotations (tol={TOL_SO3_STRESS:.1e})",
        ),
    ]


def _select_representative_atoms(
    single_batch: torch_geometric.batch.Batch,
    n_atoms_target: int = 6,
) -> List[int]:
    """Select a deterministic subset of atoms covering all species present."""
    node_attrs = single_batch["node_attrs"].detach().cpu().numpy()
    species_idx = np.argmax(node_attrs, axis=1)
    selected: List[int] = []
    for sp in range(len(SPECIES)):
        matches = np.where(species_idx == sp)[0]
        if len(matches) > 0:
            selected.append(int(matches[0]))
    idx = 0
    n_total = len(species_idx)
    while len(selected) < min(n_atoms_target, n_total) and idx < n_total:
        if idx not in selected:
            selected.append(idx)
        idx += 1
    return sorted(selected)


def check_finite_difference_forces(
    model: torch.nn.Module,
    single_batch: torch_geometric.batch.Batch,
    eps: float = 1e-6,
    n_atoms_subset: int = 6,
) -> Tuple[str, bool, str]:
    """Verify analytical forces (-dE/dr) against central finite differences."""
    model.eval()
    anal_dict = _clone_batch_dict(single_batch)
    anal_out = model(
        anal_dict,
        training=False,
        compute_force=True,
        compute_virials=False,
        compute_stress=False,
    )
    f_anal = anal_out["forces"].detach().cpu().numpy()

    atom_indices = _select_representative_atoms(single_batch, n_atoms_target=n_atoms_subset)
    base_positions = single_batch["positions"].detach().clone()

    max_abs_err = 0.0
    max_rel_err = 0.0
    worst_loc = ""

    for atom_idx in atom_indices:
        for axis in range(3):
            d_plus = _clone_batch_dict(single_batch)
            pos_plus = base_positions.clone()
            pos_plus[atom_idx, axis] += eps
            d_plus["positions"] = pos_plus
            e_plus = float(
                model(
                    d_plus,
                    training=False,
                    compute_force=False,
                    compute_virials=False,
                    compute_stress=False,
                )["energy"]
                .detach()
                .sum()
                .item()
            )

            d_minus = _clone_batch_dict(single_batch)
            pos_minus = base_positions.clone()
            pos_minus[atom_idx, axis] -= eps
            d_minus["positions"] = pos_minus
            e_minus = float(
                model(
                    d_minus,
                    training=False,
                    compute_force=False,
                    compute_virials=False,
                    compute_stress=False,
                )["energy"]
                .detach()
                .sum()
                .item()
            )

            f_fd = -(e_plus - e_minus) / (2.0 * eps)
            f_an = float(f_anal[atom_idx, axis])
            abs_err = abs(f_an - f_fd)
            rel_err = abs_err / max(abs(f_an), 1.0)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
                max_rel_err = rel_err
                worst_loc = f"atom={atom_idx},axis={axis}"

    ok = max_abs_err <= TOL_FD_FORCES
    return (
        "finite_diff_forces",
        ok,
        f"max_abs_err={max_abs_err:.3e} (rel={max_rel_err:.3e}, eps={eps:.1e}, "
        f"n_atoms={len(atom_indices)}, worst={worst_loc}, tol={TOL_FD_FORCES:.1e})",
    )


def _same_schema_family(backend_a: Optional[str], backend_b: Optional[str]) -> bool:
    if backend_a == backend_b:
        return True
    return {backend_a, backend_b} == {"cueq", "cueq_fused"}


def check_cueq_fused_bucketing_regime_b(
    data_dir: Path,
    device: torch.device,
    seed: int,
) -> List[Tuple[str, bool, str]]:
    """Verify bucketed cueq_fused vs unpadded cueq on 2 variable-shape regime_B batches."""
    results: List[Tuple[str, bool, str]] = []
    dataset_b, stats_b = load_regime_atomic_data("regime_B_medium_var", data_dir=data_dir)
    avg_nbr_b = stats_b["avg_num_neighbors"]
    bs = 8
    batch0 = torch_geometric.batch.Batch.from_data_list(dataset_b[:bs]).to(device)
    batch1 = torch_geometric.batch.Batch.from_data_list(dataset_b[bs : 2 * bs]).to(device)

    model_ref = build_mace_model(
        avg_num_neighbors=avg_nbr_b, device=device, backend="cueq", seed=seed
    )
    model_fused = build_mace_model(
        avg_num_neighbors=avg_nbr_b, device=device, backend="cueq_fused", seed=seed
    )
    loss_ref, _, _ = build_training_components(model_ref, device=device)
    loss_fused, _, _ = build_training_components(model_fused, device=device)

    # Confirm bucketing wrapper is active and check padding geometry
    conv0 = model_fused.interactions[0].conv_tp
    nb = int(getattr(conv0, "node_bucket", 0))
    eb = int(getattr(conv0, "edge_bucket", 0))
    shp0 = (int(batch0.positions.shape[0]), int(batch0.edge_index.shape[1]))
    shp1 = (int(batch1.positions.shape[0]), int(batch1.edge_index.shape[1]))
    pad_ok = (
        nb > 0
        and eb > 0
        and shp0 != shp1
        and (shp0[1] % eb != 0)
        and (shp1[1] % eb != 0)
    )
    results.append(
        (
            "fused_bucket_active_regimeB",
            pad_ok,
            f"node_bucket={nb}, edge_bucket={eb}, batch0={shp0}, batch1={shp1}",
        )
    )
    results.append(
        _compare_state_dict_spec(
            _extract_state_dict_spec(model_fused),
            _extract_state_dict_spec(model_ref),
            "fused_vs_cueq_state_dict",
        )
    )

    for b_idx, batch in enumerate((batch0, batch1)):
        snap_ref = run_forward_backward_snapshot(model_ref, loss_ref, batch)
        snap_fused = run_forward_backward_snapshot(model_fused, loss_fused, batch)
        results.extend(
            compare_snapshots(
                snap_fused,
                snap_ref,
                same_backend=True,
                prefix=f"fused_regB_b{b_idx}_",
                tol_energy=1e-10,
                tol_forces=1e-10,
                tol_virials=1e-10,
                tol_stress=1e-10,
                tol_grads=1e-10,
            )
        )

    del model_ref, model_fused, batch0, batch1
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Float64 physics & numerical guardrails for MACE audit."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--regime", type=str, default="regime_A_small_dense")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--backend",
        type=str,
        default="e3nn",
        choices=["e3nn", "cueq", "cueq_fused"],
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument(
        "--mh89-baseline-path",
        type=Path,
        default=DEFAULT_MH89_BASELINE_PATH,
        help="Path to save/load 2-head 89-species baseline snapshot (.pt).",
    )
    parser.add_argument(
        "--skip-mh89",
        action="store_true",
        help="Skip the 2-head 89-species MPA-0/MH-0 guardrail check.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--create-baseline",
        action="store_true",
        help="Run all checks, verify repeatability, and save baseline snapshots.",
    )
    mode_group.add_argument(
        "--check-baseline",
        action="store_true",
        help="Compare current model outputs, state_dict, & grads against saved baselines.",
    )
    parser.add_argument("--fd-atoms", type=int, default=6)
    parser.add_argument("--fd-eps", type=float, default=1e-6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_deterministic(args.seed)
    device = get_device(args.device)

    print("=" * 96)
    print("MACE FLOAT64 GUARDRAIL SUITE (SINGLE-HEAD 5-SPECIES + MULTI-HEAD 89-SPECIES MPA-0/MH-0)")
    print("=" * 96)
    print(get_env_banner())
    print(
        f"Config: backend={args.backend} | regime={args.regime} | "
        f"test_batch_size={args.batch_size} | seed={args.seed} | device={device}"
    )
    print("-" * 96)

    dataset, stats = load_regime_atomic_data(args.regime, data_dir=args.data_dir)
    test_graphs = dataset[: args.batch_size]
    test_batch = torch_geometric.batch.Batch.from_data_list(test_graphs).to(device)
    single_batch = torch_geometric.batch.Batch.from_data_list([dataset[0]]).to(device)

    avg_nbr = stats["avg_num_neighbors"]
    model = build_mace_model(
        avg_num_neighbors=avg_nbr,
        device=device,
        backend=args.backend,
        seed=args.seed,
    )
    loss_fn, _, _ = build_training_components(model, device=device)
    sd_spec = _extract_state_dict_spec(model)

    checks: List[Tuple[str, bool, str]] = []

    # ------------------------------------------------------------------
    # 1. Single-head 5-species deterministic forward + backward snapshot
    # ------------------------------------------------------------------
    snapshot = run_forward_backward_snapshot(model, loss_fn, test_batch)
    fin_ok, fin_msg = check_finiteness(snapshot)
    checks.append(("finiteness_outputs_grads", fin_ok, fin_msg))

    if args.create_baseline:
        model_repeat = build_mace_model(
            avg_num_neighbors=avg_nbr,
            device=device,
            backend=args.backend,
            seed=args.seed,
        )
        loss_fn_repeat, _, _ = build_training_components(model_repeat, device=device)
        snapshot_repeat = run_forward_backward_snapshot(
            model_repeat, loss_fn_repeat, test_batch
        )
        checks.extend(
            compare_snapshots(
                snapshot_repeat, snapshot, same_backend=True, prefix="repeatability_"
            )
        )
    elif args.check_baseline or args.baseline_path.exists():
        if not args.baseline_path.exists():
            checks.append(
                ("baseline_load", False, f"Baseline file not found: {args.baseline_path}")
            )
        else:
            ref_payload = torch.load(
                str(args.baseline_path), map_location="cpu", weights_only=False
            )
            ref_meta = ref_payload.get("metadata", {})
            same_backend = _same_schema_family(ref_meta.get("backend"), args.backend)
            if same_backend and "state_dict_spec" in ref_payload:
                checks.append(
                    _compare_state_dict_spec(
                        sd_spec, ref_payload["state_dict_spec"], "baseline_state_dict"
                    )
                )
            checks.extend(
                compare_snapshots(
                    snapshot, ref_payload["snapshot"], same_backend=same_backend
                )
            )
    else:
        print(
            "[WARN] No --create-baseline / --check-baseline specified and no baseline file found; "
            "running physics checks only."
        )

    # ------------------------------------------------------------------
    # 2. Multi-head 89-species (pt_head, target_head) MPA-0 / MH-0 check
    # ------------------------------------------------------------------
    mh89_snapshot = None
    mh89_sd_spec = None
    if not args.skip_mh89:
        mh89_model, mh89_batch = build_mh89_model_and_batch(
            data_dir=args.data_dir,
            regime_name=args.regime,
            batch_size=args.batch_size,
            avg_num_neighbors=avg_nbr,
            device=device,
            backend=args.backend,
            seed=args.seed,
        )
        mh89_loss_fn, _, _ = build_training_components(mh89_model, device=device)
        mh89_sd_spec = _extract_state_dict_spec(mh89_model)
        mh89_snapshot = run_forward_backward_snapshot(mh89_model, mh89_loss_fn, mh89_batch)
        mh_fin_ok, mh_fin_msg = check_finiteness(mh89_snapshot)
        checks.append(("mh89_finiteness_outputs_grads", mh_fin_ok, mh_fin_msg))

        if args.create_baseline:
            mh89_model_rep, mh89_batch_rep = build_mh89_model_and_batch(
                data_dir=args.data_dir,
                regime_name=args.regime,
                batch_size=args.batch_size,
                avg_num_neighbors=avg_nbr,
                device=device,
                backend=args.backend,
                seed=args.seed,
            )
            mh89_loss_rep, _, _ = build_training_components(mh89_model_rep, device=device)
            mh89_snap_rep = run_forward_backward_snapshot(
                mh89_model_rep, mh89_loss_rep, mh89_batch_rep
            )
            checks.append(
                _compare_state_dict_spec(
                    _extract_state_dict_spec(mh89_model_rep),
                    mh89_sd_spec,
                    "mh89_state_dict_repeat",
                )
            )
            checks.extend(
                compare_snapshots(
                    mh89_snap_rep,
                    mh89_snapshot,
                    same_backend=True,
                    prefix="mh89_repeat_",
                    tol_energy=TOL_MH89_ENERGY,
                    tol_forces=TOL_MH89_FORCES,
                    tol_virials=TOL_MH89_VIRIALS,
                    tol_stress=TOL_MH89_STRESS,
                    tol_grads=TOL_MH89_GRADS,
                )
            )
        elif args.check_baseline or args.mh89_baseline_path.exists():
            if not args.mh89_baseline_path.exists():
                checks.append(
                    (
                        "mh89_baseline_load",
                        False,
                        f"Multi-head 89-species baseline not found: {args.mh89_baseline_path}",
                    )
                )
            else:
                mh_ref = torch.load(
                    str(args.mh89_baseline_path), map_location="cpu", weights_only=False
                )
                mh_same_backend = _same_schema_family(
                    mh_ref.get("metadata", {}).get("backend"), args.backend
                )
                if mh_same_backend:
                    checks.append(
                        _compare_state_dict_spec(
                            mh89_sd_spec,
                            mh_ref["state_dict_spec"],
                            "mh89_state_dict_schema",
                        )
                    )
                # Note: cross-backend cueq_fused vs unpadded cueq uses 1e-10 energy tol
                # (1e-13 floating-point associativity on total energy over ~160 atoms)
                mh_e_tol = (
                    TOL_MH89_ENERGY
                    if mh_ref.get("metadata", {}).get("backend") == args.backend
                    else 1e-10
                )
                checks.extend(
                    compare_snapshots(
                        mh89_snapshot,
                        mh_ref["snapshot"],
                        same_backend=mh_same_backend,
                        prefix="mh89_",
                        tol_energy=mh_e_tol,
                        tol_forces=TOL_MH89_FORCES,
                        tol_virials=TOL_MH89_VIRIALS,
                        tol_stress=TOL_MH89_STRESS,
                        tol_grads=TOL_MH89_GRADS,
                    )
                )
        del mh89_model, mh89_batch

    # ------------------------------------------------------------------
    # 2b. Dedicated cueq_fused bucketing check on 2 variable-shape regime_B batches
    # ------------------------------------------------------------------
    if args.backend == "cueq_fused":
        checks.extend(
            check_cueq_fused_bucketing_regime_b(
                data_dir=args.data_dir,
                device=device,
                seed=args.seed,
            )
        )

    # ------------------------------------------------------------------
    # 3. SO(3) rotational equivariance & 4. Finite-difference forces
    # ------------------------------------------------------------------
    model_phys = build_mace_model(
        avg_num_neighbors=avg_nbr,
        device=device,
        backend=args.backend,
        seed=args.seed,
    )
    checks.extend(check_so3_equivariance(model_phys, test_batch, device=device))
    checks.append(
        check_finite_difference_forces(
            model_phys,
            single_batch,
            eps=args.fd_eps,
            n_atoms_subset=args.fd_atoms,
        )
    )

    # Print summary table
    all_passed = True
    print(f"{'CHECK':34s} | {'STATUS':6s} | DETAILS")
    print("-" * 96)
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"{name:34s} | {status:6s} | {detail}")
    print("-" * 96)

    if args.create_baseline:
        if all_passed:
            args.baseline_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "metadata": {
                    "seed": args.seed,
                    "backend": args.backend,
                    "regime": args.regime,
                    "batch_size": args.batch_size,
                    "avg_num_neighbors": avg_nbr,
                    "device": str(device),
                    "torch_version": torch.__version__,
                },
                "state_dict_spec": sd_spec,
                "snapshot": snapshot,
            }
            torch.save(payload, str(args.baseline_path))
            print(f"[SAVED] Deterministic fp64 baseline written to: {args.baseline_path}")

            if not args.skip_mh89 and mh89_snapshot is not None:
                args.mh89_baseline_path.parent.mkdir(parents=True, exist_ok=True)
                mh_payload = {
                    "metadata": {
                        "seed": args.seed,
                        "backend": args.backend,
                        "regime": args.regime,
                        "batch_size": args.batch_size,
                        "avg_num_neighbors": avg_nbr,
                        "heads": MH89_HEADS,
                        "num_species": len(MH89_SPECIES),
                        "device": str(device),
                        "torch_version": torch.__version__,
                    },
                    "state_dict_spec": mh89_sd_spec,
                    "snapshot": mh89_snapshot,
                }
                torch.save(mh_payload, str(args.mh89_baseline_path))
                print(
                    f"[SAVED] Multi-head 89-species fp64 baseline written to: "
                    f"{args.mh89_baseline_path}"
                )
        else:
            print("[ERROR] Baselines NOT saved because one or more guardrail checks failed.")

    print(f"OVERALL GUARDRAILS RESULT: {'PASS' if all_passed else 'FAIL'}")
    print("=" * 96)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
