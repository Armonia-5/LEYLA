#!/usr/bin/env python3
"""Generate 3 realistic synthetic 3D periodic .extxyz datasets for MACE fp64 auditing.

Regimes (5 chemical species [1, 6, 8, 13, 14] = H, C, O, Al, Si, r_max=6.0 A):
  - regime_A_small_dense: 200 configs, ~40 atoms, high neighbor density, batch_size=16
  - regime_B_medium_var:  200 configs, 80-180 variable atoms, batch_size=8
  - regime_C_large_cell:  100 configs, ~350 atoms, graph & memory stress, batch_size=4

Reference energy, forces (-dE/dr), and stress ((1/V) dE/depsilon) are computed
analytically from a smooth C^2 shifted-cutoff Morse pair potential so targets
are physically consistent (zero net force, symmetric stress, finite smooth
magnitudes).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import ase
import ase.io
from ase.neighborlist import primitive_neighbor_list
import numpy as np

from common import ATOMIC_ENERGIES, DATA_DIR, R_MAX, REGIMES, SPECIES, RegimeSpec

# Species-dependent pair potential parameters (smooth, physically reasonable scales)
# Indexed by atomic number Z in [1, 6, 8, 13, 14]
_COVALENT_RADII: Dict[int, float] = {
    1: 0.72,
    6: 0.96,
    8: 0.90,
    13: 1.24,
    14: 1.18,
}
_WELL_DEPTH: Dict[int, float] = {
    1: 0.08,
    6: 0.14,
    8: 0.12,
    13: 0.16,
    14: 0.18,
}
_SPECIES_PROBS = np.array([0.15, 0.15, 0.40, 0.15, 0.15], dtype=np.float64)

# Potential cutoff strictly inside MACE's r_max=6.0 A
_POT_RCUT = 5.5
_MORSE_ALPHA = 1.35


def _pair_param_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute dense lookup tables indexed by atomic number up to max(SPECIES)."""
    max_z = max(SPECIES) + 1
    r0_table = np.ones((max_z, max_z), dtype=np.float64) * 2.0
    de_table = np.ones((max_z, max_z), dtype=np.float64) * 0.10
    e0_table = np.zeros(max_z, dtype=np.float64)
    for zi in SPECIES:
        e0_table[zi] = ATOMIC_ENERGIES[zi]
        for zj in SPECIES:
            r0_table[zi, zj] = _COVALENT_RADII[zi] + _COVALENT_RADII[zj]
            de_table[zi, zj] = math.sqrt(_WELL_DEPTH[zi] * _WELL_DEPTH[zj])
    return r0_table, de_table, e0_table


_R0_TABLE, _DE_TABLE, _E0_TABLE = _pair_param_tables()


def _build_periodic_structure(
    rng: np.random.Generator,
    n_atoms: int,
    density: float,
) -> ase.Atoms:
    """Generate a non-overlapping 3D periodic triclinic structure with all 5 species."""
    volume_base = n_atoms / density
    length_base = volume_base ** (1.0 / 3.0)

    # Mild symmetric cell strain to exercise general triclinic cells
    eps = np.zeros((3, 3), dtype=np.float64)
    diag = rng.uniform(-0.04, 0.04, size=3)
    off = rng.uniform(-0.025, 0.025, size=3)
    eps[0, 0], eps[1, 1], eps[2, 2] = diag
    eps[0, 1] = eps[1, 0] = off[0]
    eps[0, 2] = eps[2, 0] = off[1]
    eps[1, 2] = eps[2, 1] = off[2]
    cell = length_base * (np.eye(3, dtype=np.float64) + eps)

    # Build a 3D regular grid with >= n_atoms sites and subsample
    n_side = int(math.ceil(n_atoms ** (1.0 / 3.0)))
    grid_1d = (np.arange(n_side, dtype=np.float64) + 0.5) / n_side
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    frac_sites = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    chosen = rng.choice(frac_sites.shape[0], size=n_atoms, replace=False)
    frac_pos = frac_sites[chosen]

    # Convert to Cartesian and apply bounded jitter to guarantee safe min distance
    cart_pos = frac_pos @ cell
    spacing = length_base / n_side
    max_disp = 0.20 * spacing
    raw_disp = rng.normal(0.0, 1.0, size=(n_atoms, 3))
    norms = np.linalg.norm(raw_disp, axis=1, keepdims=True) + 1e-12
    radii = rng.uniform(0.0, max_disp, size=(n_atoms, 1))
    cart_pos = cart_pos + (raw_disp / norms) * radii

    # Ensure every configuration contains all 5 chemical species
    if n_atoms >= len(SPECIES):
        rest = rng.choice(SPECIES, size=n_atoms - len(SPECIES), p=_SPECIES_PROBS)
        numbers = np.concatenate([np.array(SPECIES, dtype=np.int64), rest])
    else:
        numbers = rng.choice(SPECIES, size=n_atoms, p=_SPECIES_PROBS)
    rng.shuffle(numbers)

    atoms = ase.Atoms(
        numbers=numbers,
        positions=cart_pos,
        cell=cell,
        pbc=(True, True, True),
    )
    atoms.wrap()
    return atoms


def _evaluate_reference_ef_stress(
    atoms: ase.Atoms,
) -> Tuple[float, np.ndarray, np.ndarray, int]:
    """Compute analytical energy, forces (-dE/dr), and stress ((1/V) dE/depsilon).

    Uses a C^2 smooth Morse pair potential:
      V(r) = D_e * ((1 - exp(-alpha * (r - r0)))^2 - 1) * (1 - (r / r_c)^2)^3
    Also returns the number of directed edges within MACE's r_max=6.0 A.
    """
    positions = atoms.get_positions()
    cell = np.array(atoms.get_cell(), dtype=np.float64)
    pbc = atoms.get_pbc()
    numbers = atoms.get_atomic_numbers()
    n_atoms = len(atoms)
    volume = abs(float(np.linalg.det(cell)))

    # Directed neighbor list up to R_MAX=6.0 so we also count MACE graph edges
    i_idx, j_idx, d_vec = primitive_neighbor_list(
        "ijD", pbc, cell, positions, cutoff=R_MAX
    )
    n_mace_edges = int(len(i_idx))

    energy = float(np.sum(_E0_TABLE[numbers]))
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    stress = np.zeros((3, 3), dtype=np.float64)

    if n_mace_edges == 0:
        return energy, forces, stress, 0

    dists = np.linalg.norm(d_vec, axis=1)
    mask = (dists > 1e-8) & (dists < _POT_RCUT)
    if not np.any(mask):
        return energy, forces, stress, n_mace_edges

    ii = i_idx[mask]
    jj = j_idx[mask]
    rij_vec = d_vec[mask]  # r_j - r_i + shift
    r = dists[mask]

    zi = numbers[ii]
    zj = numbers[jj]
    r0 = _R0_TABLE[zi, zj]
    de = _DE_TABLE[zi, zj]

    # Morse term and derivative
    exp_term = np.exp(-_MORSE_ALPHA * (r - r0))
    one_minus = 1.0 - exp_term
    morse = de * (one_minus * one_minus - 1.0)
    dmorse_dr = 2.0 * de * _MORSE_ALPHA * one_minus * exp_term

    # Smooth C^2 polynomial cutoff f_cut(r) = (1 - (r/r_c)^2)^3
    s = r / _POT_RCUT
    om_s2 = 1.0 - s * s
    f_cut = om_s2 * om_s2 * om_s2
    df_cut_dr = -6.0 * (s / _POT_RCUT) * (om_s2 * om_s2)

    v_pair = morse * f_cut
    dv_dr = dmorse_dr * f_cut + morse * df_cut_dr

    # Each undirected pair appears twice in directed edge list
    energy += 0.5 * float(np.sum(v_pair))

    # F_i = -dE/dr_i = sum_{j in N(i)} (dV/dr / r) * (r_j - r_i + shift)
    coeff = dv_dr / r  # [n_edges]
    edge_forces = coeff[:, None] * rij_vec
    np.add.at(forces, ii, edge_forces)

    # Stress (ASE / MACE convention): sigma_ab = (1 / (2V)) * sum (dV/dr / r) D_a D_b
    virial_like = np.einsum("e,ea,eb->ab", coeff, rij_vec, rij_vec)
    stress = 0.5 * virial_like / volume
    stress = 0.5 * (stress + stress.T)

    return energy, forces, stress, n_mace_edges


def generate_regime(
    spec: RegimeSpec,
    out_dir: Path,
    seed: int,
    skip_existing: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / spec.filename
    if skip_existing and out_path.exists():
        print(f"[SKIP] {spec.name}: {out_path} already exists.")
        return out_path

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    atoms_list: List[ase.Atoms] = []
    atom_counts: List[int] = []
    edge_counts: List[int] = []

    for idx in range(spec.n_configs):
        n_atoms = int(rng.integers(spec.n_atoms_min, spec.n_atoms_max + 1))
        density = float(rng.uniform(spec.density_min, spec.density_max))
        atoms = _build_periodic_structure(rng, n_atoms=n_atoms, density=density)
        energy, forces, stress, n_edges = _evaluate_reference_ef_stress(atoms)

        atoms.info["REF_energy"] = float(energy)
        atoms.info["REF_stress"] = stress.astype(np.float64)
        atoms.info["config_type"] = spec.name
        atoms.info["config_id"] = idx
        atoms.arrays["REF_forces"] = forces.astype(np.float64)

        atoms_list.append(atoms)
        atom_counts.append(n_atoms)
        edge_counts.append(n_edges)

    ase.io.write(str(out_path), atoms_list, format="extxyz")
    elapsed = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    avg_atoms = float(np.mean(atom_counts))
    avg_edges = float(np.mean(edge_counts))
    avg_nbr = float(np.mean([e / n for e, n in zip(edge_counts, atom_counts)]))

    print(
        f"[OK] {spec.name:22s} | configs={spec.n_configs:3d} | "
        f"atoms={min(atom_counts):3d}-{max(atom_counts):3d} (avg {avg_atoms:5.1f}) | "
        f"edges/cfg={avg_edges:7.1f} (nbr/atom={avg_nbr:5.1f}) | "
        f"bs={spec.batch_size:2d} | {size_mb:5.2f} MB | {elapsed:5.2f}s"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic .extxyz datasets for MACE float64 audit."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_DIR,
        help="Output directory for .extxyz datasets (default: audit_bench/data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Base random seed for deterministic dataset generation.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip regimes whose .extxyz file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Generating synthetic MACE audit datasets in: {args.out_dir}")
    print(f"Species: {SPECIES} | PBC: 3D | r_max: {R_MAX} A | dtype: float64")
    print("-" * 100)
    for idx, spec in enumerate(REGIMES.values()):
        generate_regime(
            spec=spec,
            out_dir=args.out_dir,
            seed=args.seed + 1000 * idx,
            skip_existing=args.skip_existing,
        )
    print("-" * 100)
    print("Dataset generation complete.")


if __name__ == "__main__":
    main()
