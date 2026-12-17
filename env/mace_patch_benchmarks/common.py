"""Shared utilities, model factory, and regime definitions for MACE fp64 audit."""

from __future__ import annotations

import os
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# PyTorch >= 2.6 weights_only=True default requires allowlisting `slice` before
# importing e3nn (which unpickles cached Clebsch-Gordan / constant tables).
torch.serialization.add_safe_globals([slice])

import mace  # noqa: F401, E402
from mace import data, modules  # noqa: E402
from mace.cli.convert_e3nn_cueq import run as run_e3nn_to_cueq  # noqa: E402
from mace.data import KeySpecification  # noqa: E402
from mace.data.utils import load_from_xyz  # noqa: E402
from mace.modules.loss import WeightedEnergyForcesStressLoss  # noqa: E402
from mace.tools import AtomicNumberTable, torch_geometric  # noqa: E402
from e3nn import o3  # noqa: E402
from torch_ema import ExponentialMovingAverage  # noqa: E402

AUDIT_DIR = Path(__file__).resolve().parent
DATA_DIR = AUDIT_DIR / "data"

SPECIES: List[int] = [1, 6, 8, 13, 14]  # H, C, O, Al, Si
R_MAX: float = 6.0
DEFAULT_SEED: int = 42

# Representative isolated-atom baseline energies (eV) for [H, C, O, Al, Si]
ATOMIC_ENERGIES: Dict[int, float] = {
    1: -3.39,
    6: -1.32,
    8: -4.91,
    13: -0.25,
    14: -0.84,
}


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    filename: str
    n_configs: int
    n_atoms_min: int
    n_atoms_max: int
    density_min: float  # atoms / Angstrom^3
    density_max: float  # atoms / Angstrom^3
    batch_size: int
    description: str


REGIMES: Dict[str, RegimeSpec] = {
    "regime_A_small_dense": RegimeSpec(
        name="regime_A_small_dense",
        filename="regime_A_small_dense.extxyz",
        n_configs=200,
        n_atoms_min=38,
        n_atoms_max=42,
        density_min=0.088,
        density_max=0.102,
        batch_size=16,
        description="200 configs, ~40 atoms, high neighbor density, batch_size=16",
    ),
    "regime_B_medium_var": RegimeSpec(
        name="regime_B_medium_var",
        filename="regime_B_medium_var.extxyz",
        n_configs=200,
        n_atoms_min=80,
        n_atoms_max=180,
        density_min=0.068,
        density_max=0.082,
        batch_size=8,
        description="200 configs, 80-180 variable atoms, batch_size=8",
    ),
    "regime_C_large_cell": RegimeSpec(
        name="regime_C_large_cell",
        filename="regime_C_large_cell.extxyz",
        n_configs=100,
        n_atoms_min=340,
        n_atoms_max=360,
        density_min=0.062,
        density_max=0.074,
        batch_size=4,
        description="100 configs, ~350 atoms, graph/VRAM stress, batch_size=4",
    ),
}


def set_deterministic(seed: int = DEFAULT_SEED) -> None:
    """Enforce float64 precision and deterministic RNG states."""
    torch.set_default_dtype(torch.float64)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def is_cueq_available() -> Tuple[bool, str]:
    """Check whether cuequivariance and its CUDA ops are importable."""
    try:
        import cuequivariance as cue
        import cuequivariance_torch as _cuet  # noqa: F401
        import cuequivariance_ops_torch as _cueops  # noqa: F401

        return True, f"cuequivariance {cue.__version__} (ops CUDA OK)"
    except Exception as exc:  # pylint: disable=broad-except
        return False, f"unavailable ({exc})"


def get_z_table() -> AtomicNumberTable:
    return AtomicNumberTable(SPECIES)


def load_regime_atomic_data(
    regime_name: str,
    data_dir: Path = DATA_DIR,
    r_max: float = R_MAX,
) -> Tuple[List[data.AtomicData], Dict[str, float]]:
    """Load an .extxyz regime file and convert to MACE AtomicData graphs."""
    spec = REGIMES[regime_name]
    xyz_path = Path(data_dir) / spec.filename
    if not xyz_path.exists():
        raise FileNotFoundError(
            f"Dataset missing: {xyz_path}. Run generate_synthetic_data.py first."
        )

    torch.set_default_dtype(torch.float64)
    key_spec = KeySpecification.from_defaults()
    _, configs = load_from_xyz(
        file_path=str(xyz_path),
        key_specification=key_spec,
        head_name="Default",
        extract_atomic_energies=False,
    )
    z_table = get_z_table()
    atomic_data_list = [
        data.AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max)
        for cfg in configs
    ]

    atom_counts = [int(ad.positions.shape[0]) for ad in atomic_data_list]
    edge_counts = [int(ad.edge_index.shape[1]) for ad in atomic_data_list]
    avg_neighbors = float(
        np.mean([e / max(n, 1) for e, n in zip(edge_counts, atom_counts)])
    )
    stats = {
        "n_configs": float(len(atomic_data_list)),
        "min_atoms": float(min(atom_counts)),
        "max_atoms": float(max(atom_counts)),
        "avg_atoms": float(np.mean(atom_counts)),
        "avg_edges": float(np.mean(edge_counts)),
        "avg_num_neighbors": avg_neighbors,
        "batch_size": float(spec.batch_size),
    }
    return atomic_data_list, stats


def make_dataloader(
    dataset: List[data.AtomicData],
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = True,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
) -> torch_geometric.dataloader.DataLoader:
    """Create a realistic MACE DataLoader matching run_train.py defaults."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch_geometric.dataloader.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=pin_memory and torch.cuda.is_available(),
        num_workers=num_workers,
        generator=gen,
    )


def build_mace_model(
    avg_num_neighbors: float,
    device: torch.device,
    backend: str = "e3nn",
    seed: int = DEFAULT_SEED,
) -> torch.nn.Module:
    """Construct a standard float64 ScaleShiftMACE model on the requested backend.

    Backends:
      - ``e3nn``: standard e3nn implementation
      - ``cueq``: ``enable_cueq=True`` with MACE's default training policy
        (``conv_fusion=False``)
      - ``cueq_fused``: ``enable_cueq=True`` with ``conv_fusion=True``
    """
    if backend not in ("e3nn", "cueq", "cueq_fused"):
        raise ValueError(f"Unsupported backend: {backend!r}")

    set_deterministic(seed)
    atomic_energies_arr = np.array(
        [ATOMIC_ENERGIES[z] for z in SPECIES], dtype=np.float64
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
        num_elements=len(SPECIES),
        hidden_irreps=o3.Irreps("128x0e + 128x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=atomic_energies_arr,
        avg_num_neighbors=float(avg_num_neighbors),
        atomic_numbers=SPECIES,
        correlation=3,
        gate=modules.gate_dict["silu"],
        pair_repulsion=False,
        apply_cutoff=True,
        use_reduced_cg=True,
        radial_MLP=[64, 64, 64],
        radial_type="bessel",
        atomic_inter_scale=1.0,
        atomic_inter_shift=0.0,
        heads=["Default"],
    )
    model = model.to(device=device, dtype=torch.float64)

    if backend in ("cueq", "cueq_fused"):
        conv_fusion = backend == "cueq_fused"
        model = run_e3nn_to_cueq(
            deepcopy(model),
            device=device,
            conv_fusion=conv_fusion,
        )
        model = model.to(device=device, dtype=torch.float64)

    # Sanity check: ensure float64 throughout
    for name, p in model.named_parameters():
        if p.is_floating_point() and p.dtype != torch.float64:
            raise RuntimeError(
                f"Parameter {name} has dtype {p.dtype}, expected torch.float64"
            )

    return model


def build_training_components(
    model: torch.nn.Module,
    device: torch.device,
    lr: float = 1e-2,
    weight_decay: float = 5e-7,
    ema_decay: float = 0.99,
) -> Tuple[torch.nn.Module, torch.optim.Optimizer, ExponentialMovingAverage]:
    """Build MACE's standard loss (E+F+S), Adam(amsgrad=True), and EMA."""
    torch.set_default_dtype(torch.float64)
    loss_fn = WeightedEnergyForcesStressLoss(
        energy_weight=1.0,
        forces_weight=100.0,
        stress_weight=10.0,
    ).to(device=device, dtype=torch.float64)

    # Mirror MACE's parameter grouping from mace/tools/scripts_utils.py
    decay_interactions: Dict[str, torch.nn.Parameter] = {}
    no_decay_interactions: Dict[str, torch.nn.Parameter] = {}
    for name, param in model.interactions.named_parameters():
        if not param.requires_grad:
            continue
        if "linear.weight" in name or "skip_tp_full.weight" in name:
            decay_interactions[name] = param
        else:
            no_decay_interactions[name] = param

    param_groups = [
        {
            "name": "embedding",
            "params": [p for p in model.node_embedding.parameters() if p.requires_grad],
            "weight_decay": 0.0,
        },
        {
            "name": "interactions_decay",
            "params": list(decay_interactions.values()),
            "weight_decay": weight_decay,
        },
        {
            "name": "interactions_no_decay",
            "params": list(no_decay_interactions.values()),
            "weight_decay": 0.0,
        },
        {
            "name": "products",
            "params": [p for p in model.products.parameters() if p.requires_grad],
            "weight_decay": weight_decay,
        },
        {
            "name": "readouts",
            "params": [p for p in model.readouts.parameters() if p.requires_grad],
            "weight_decay": 0.0,
        },
    ]

    claimed = {id(p) for g in param_groups for p in g["params"]}
    extra = [p for p in model.parameters() if p.requires_grad and id(p) not in claimed]
    if extra:
        param_groups.append(
            {"name": "other", "params": extra, "weight_decay": 0.0}
        )

    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    optimizer = torch.optim.Adam(
        param_groups,
        lr=lr,
        amsgrad=True,
        betas=(0.9, 0.999),
    )
    ema = ExponentialMovingAverage(model.parameters(), decay=ema_decay)
    return loss_fn, optimizer, ema


def get_device(requested: Optional[str] = None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_env_banner() -> str:
    """Return a concise environment summary string."""
    import mace

    cueq_ok, cueq_msg = is_cueq_available()
    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    )
    cuda_ver = torch.version.cuda or "N/A"
    return (
        f"PyTorch: {torch.__version__} | CUDA: {cuda_ver} | Device: {gpu_name}\n"
        f"MACE: {mace.__version__} ({mace.__file__})\n"
        f"cuEquivariance: {cueq_msg} | Default dtype: {torch.get_default_dtype()}\n"
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')} | "
        f"SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK', 'unset')}"
    )
