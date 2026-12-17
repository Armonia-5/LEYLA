"""Worker script for multi-GPU / multi-node MACE committee uncertainty evaluation."""

from __future__ import annotations

import argparse
import glob
import inspect
import os
import re
import shutil
from copy import copy
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from leyla.blocks.mace_uncertainty.analysis import (
    compute_stride_chunks,
    write_uncertainty_outputs,
)
from leyla.core.config import load_config
from leyla.core.utils import count_xyz_frames, log


def _concat_files(src_files: Sequence[str | Path], dst_file: str | Path) -> None:
    """Concatenate files in binary mode (portable replacement for `cat`)."""
    with open(dst_file, "wb") as outfile:
        for src in src_files:
            with open(src, "rb") as infile:
                shutil.copyfileobj(infile, outfile)


def _supports_kwarg(callable_obj: Any, name: str) -> bool:
    """Return True if callable_obj (class or function) accepts keyword `name` or **kwargs."""
    try:
        target = callable_obj.__init__ if inspect.isclass(callable_obj) else callable_obj
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False

    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def create_mace_calculator(
    calc_cls: Any,
    model_paths: Sequence[str] | str,
    device: str,
    model_type: str = "MACE",
    default_dtype: str = "float64",
    enable_cueq: bool = False,
) -> Any:
    """Instantiate MACECalculator safely with default_dtype and optional enable_cueq fallback."""
    kwargs: dict[str, Any] = {
        "model_paths": model_paths,
        "device": device,
        "model_type": model_type,
    }
    if _supports_kwarg(calc_cls, "default_dtype"):
        kwargs["default_dtype"] = default_dtype

    cueq_added = False
    if enable_cueq:
        if _supports_kwarg(calc_cls, "enable_cueq"):
            kwargs["enable_cueq"] = True
            cueq_added = True
        else:
            log(
                "Installed MACECalculator does not accept 'enable_cueq'; continuing without cuEquivariance.",
                "WARNING",
            )

    try:
        return calc_cls(**kwargs)
    except TypeError as exc:
        if cueq_added:
            log(
                f"MACECalculator rejected enable_cueq=True ({exc}); falling back without cuEquivariance.",
                "WARNING",
            )
            kwargs.pop("enable_cueq", None)
            return calc_cls(**kwargs)
        raise


def process_chunk(
    device_str: str,
    raw_start: int,
    raw_stop: int,
    args: argparse.Namespace,
    tag: int | str,
    read_fn: Any = None,
    write_fn: Any = None,
    calc_cls: Any = None,
):
    """Evaluate MACE committee force uncertainty on raw slice [raw_start:raw_stop:stride]."""
    if read_fn is None or write_fn is None:
        from ase.io import read as ase_read, write as ase_write

        read_fn = read_fn or ase_read
        write_fn = write_fn or ase_write
    if calc_cls is None:
        from mace.calculators import MACECalculator

        calc_cls = MACECalculator

    from tqdm import tqdm

    loaded = read_fn(args.file, index=f"{raw_start}:{raw_stop}:{args.stride}")
    traj_chunk = loaded if isinstance(loaded, list) else [loaded]

    calc = create_mace_calculator(
        calc_cls=calc_cls,
        model_paths=args.model,
        device=device_str,
        model_type=args.type,
        default_dtype=getattr(args, "default_dtype", "float64"),
        enable_cueq=bool(getattr(args, "enable_cueq", False)),
    )

    uncertainties: list[float] = []
    traj_above_thresh = []

    tmp_out = f"tmp_out_rank{tag}.xyz"
    tmp_thresh = f"tmp_thresh_rank{tag}.xyz"
    tmp_unc = f"tmp_unc_rank{tag}.npy"

    show_pbar = str(tag) == "0"
    iterator = tqdm(traj_chunk, desc=f"GPU/Rank {tag}") if show_pbar else traj_chunk

    for local_i, atoms in enumerate(iterator):
        atoms.info["orig_frame_index"] = int(raw_start + local_i * args.stride)
        calc.calculate(atoms)
        atoms.calc = copy(calc)

        if calc.num_models > 1:
            fstd = calc.results["forces_comm"].std(axis=0)
            var = np.amax(fstd, axis=1, keepdims=True)
            atoms.set_array("force_std_comp_max", var.flatten())

            frame_max_unc = float(var.max())
            atoms.info["uncertainty"] = frame_max_unc
            uncertainties.append(frame_max_unc)

            if args.threshold <= frame_max_unc <= args.threshold_max:
                traj_above_thresh.append(atoms)

    write_fn(tmp_out, traj_chunk)
    if len(traj_above_thresh) > 0:
        write_fn(tmp_thresh, traj_above_thresh)

    np.save(tmp_unc, np.array(uncertainties, dtype=np.float64))
    return uncertainties


def merge_and_plot(num_chunks: int | None, args: argparse.Namespace) -> None:
    """Merge temporary worker outputs and delegate statistics/CDF/plotting to analysis.py."""
    print("\nINFO      | Checking and merging temporary files...")

    unc_files = glob.glob("tmp_unc_rank*.npy")

    if not unc_files and os.path.exists(args.outfile):
        print(
            f"INFO      | Main output file '{args.outfile}' already exists and no temp files found. Skipping merge."
        )
        return

    ranks: list[int] = []
    for fname in unc_files:
        match = re.search(r"tmp_unc_rank(\d+)\.npy", fname)
        if match:
            ranks.append(int(match.group(1)))

    if not ranks:
        if num_chunks is not None and num_chunks > 0:
            ranks = list(range(num_chunks))
        else:
            print("WARNING   | No temporary files found to merge.")
            return

    ranks.sort()

    tmp_out_files = [f"tmp_out_rank{i}.xyz" for i in ranks if os.path.exists(f"tmp_out_rank{i}.xyz")]
    tmp_thresh_files = [
        f"tmp_thresh_rank{i}.xyz" for i in ranks if os.path.exists(f"tmp_thresh_rank{i}.xyz")
    ]
    tmp_unc_files = [f"tmp_unc_rank{i}.npy" for i in ranks if os.path.exists(f"tmp_unc_rank{i}.npy")]

    if os.path.exists(args.outfile):
        os.remove(args.outfile)
    if os.path.exists(args.out_thresh):
        os.remove(args.out_thresh)

    if tmp_out_files:
        _concat_files(tmp_out_files, args.outfile)
        print(f"INFO      | Written unified trajectory: {args.outfile}")

    if tmp_thresh_files:
        _concat_files(tmp_thresh_files, args.out_thresh)
        print(f"INFO      | Written unified threshold trajectory: {args.out_thresh}")
    else:
        print(
            f"INFO      | 0 frames within window [{args.threshold}, {args.threshold_max}] eV/Å. "
            f"File {args.out_thresh} not created."
        )

    all_uncertainties: list[float] = []
    for fname in tmp_unc_files:
        all_uncertainties.extend(np.load(fname))

    all_temp_files = tmp_out_files + tmp_thresh_files + tmp_unc_files
    for fname in set(all_temp_files):
        if os.path.exists(fname):
            os.remove(fname)

    if len(all_uncertainties) > 0:
        write_uncertainty_outputs(
            uncertainties=all_uncertainties,
            threshold=args.threshold,
            threshold_max=args.threshold_max,
            stride=args.stride,
            out_data=args.out_data,
            out_raw=args.out_raw,
            out_cdf=getattr(args, "out_cdf", None),
            summary_file=getattr(args, "summary_file", None),
            plotfile=args.plotfile,
            cdf_plotfile=getattr(args, "cdf_plotfile", None),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MACE Committee Uncertainty Evaluation Multi-GPU/Multi-Node"
    )
    parser.add_argument("--config", help="Path to YAML config file")
    parser.add_argument("-m", "--model", type=str, nargs="+", help="Model paths")
    parser.add_argument("-t", "--type", type=str, default="MACE")
    parser.add_argument("-f", "--file", type=str, default="traj.xyz")
    parser.add_argument("-o", "--outfile", type=str, default="traj-std.xyz")
    parser.add_argument("--out_thresh", type=str, default="traj-above-thresh.xyz")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.06)
    parser.add_argument("--threshold_max", type=float, default=float("inf"))
    parser.add_argument("--enable_cueq", action="store_true", help="Enable cuEquivariance acceleration")
    parser.add_argument(
        "--default_dtype",
        type=str,
        default="float64",
        choices=("float64", "float32"),
        help="Floating point precision for MACECalculator",
    )
    parser.add_argument("--plotfile", type=str, default="uncertainty_hist.png")
    parser.add_argument("--cdf_plotfile", type=str, default="uncertainty_cdf.png")
    parser.add_argument("--out_data", type=str, default=None)
    parser.add_argument("--out_raw", type=str, default=None)
    parser.add_argument("--out_cdf", type=str, default="uncertainty_cdf.dat")
    parser.add_argument("--summary_file", type=str, default="mace_uncertainty_summary.txt")
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--merge_only", action="store_true", help="Perform only the merge step")
    return parser


def main(argv: list[str] | None = None) -> None:
    import torch
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)

    args = build_parser().parse_args(argv)

    if args.config:
        cfg = load_config(args.config)
        m_cfg = cfg["blocks"]["mace_uncertainty"]
        args.model = m_cfg["models"]
        args.type = m_cfg.get("model_type", "MACE")
        args.file = m_cfg["input_file"]
        args.outfile = m_cfg["output_file"]
        args.out_thresh = m_cfg["out_thresh"]
        args.stride = int(m_cfg.get("stride", 1))
        args.threshold = float(m_cfg.get("threshold", 0.06))
        args.threshold_max = float(m_cfg.get("threshold_max", float("inf")))
        args.enable_cueq = bool(m_cfg.get("enable_cueq", False))
        args.default_dtype = str(m_cfg.get("default_dtype", "float64"))
        args.plotfile = m_cfg.get("plotfile", "uncertainty_histogram.png")
        args.cdf_plotfile = m_cfg.get("cdf_plotfile", "uncertainty_cdf.png")
        args.out_data = m_cfg.get("out_data", None)
        args.out_raw = m_cfg.get("out_raw", None)
        args.out_cdf = m_cfg.get("out_cdf", "uncertainty_cdf.dat")
        args.summary_file = m_cfg.get("summary_file", "mace_uncertainty_summary.txt")
        if m_cfg.get("num_gpus") is not None:
            args.num_gpus = m_cfg["num_gpus"]

    slurm_tasks = int(os.environ.get("SLURM_NTASKS", "1"))
    slurm_rank = int(os.environ.get("SLURM_PROCID", "0"))

    if args.merge_only:
        num_chunks = (
            slurm_tasks
            if slurm_tasks > 1
            else (args.num_gpus or (torch.cuda.device_count() if torch.cuda.is_available() else 1))
        )
        merge_and_plot(num_chunks, args)
        return

    if slurm_rank == 0:
        print(f"INFO      | Counting frames (streaming) in {args.file}...")

    total_raw_frames = count_xyz_frames(args.file)
    total_eval_frames = len(range(0, total_raw_frames, args.stride)) if total_raw_frames > 0 else 0

    # Mode 1: Multi-Task SLURM (srun with SLURM_NTASKS > 1)
    if slurm_tasks > 1:
        chunks = compute_stride_chunks(total_raw_frames, args.stride, slurm_tasks)

        if slurm_rank == 0:
            print(f"INFO      | Running in Slurm Distributed Mode across {slurm_tasks} tasks.")
            print(f"INFO      | Total raw frames: {total_raw_frames} | Stride: {args.stride} | To evaluate: {total_eval_frames}")

        if slurm_rank < len(chunks):
            _, raw_start, raw_stop = chunks[slurm_rank]
            n_local = len(range(raw_start, raw_stop, args.stride))
            print(
                f"[Rank {slurm_rank}] Assigned raw slice [{raw_start}:{raw_stop}:{args.stride}] "
                f"(Total: {n_local})"
            )
            local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
            if torch.cuda.is_available():
                device_str = f"cuda:{local_rank}" if local_rank < torch.cuda.device_count() else "cuda:0"
            else:
                device_str = "cpu"
            process_chunk(device_str, raw_start, raw_stop, args, tag=slurm_rank)
        else:
            print(f"[Rank {slurm_rank}] Assigned raw slice: empty (0 frames)")

    # Mode 2: Single SLURM task -> Local Multiprocessing if N_GPU > 1, else single GPU/CPU
    else:
        n_gpus = (
            args.num_gpus
            if args.num_gpus
            else (torch.cuda.device_count() if torch.cuda.is_available() else 1)
        )

        if n_gpus > 1:
            chunks = compute_stride_chunks(total_raw_frames, args.stride, n_gpus)
            print(f"INFO      | Running in Local Multi-GPU Mode on 1 node with {n_gpus} GPUs.")
            print(f"INFO      | Total raw frames: {total_raw_frames} | Stride: {args.stride} | To evaluate: {total_eval_frames}")

            with mp.Pool(processes=n_gpus) as pool:
                results = []
                for rank_i, raw_start, raw_stop in chunks:
                    n_local = len(range(raw_start, raw_stop, args.stride))
                    print(
                        f"[GPU {rank_i}] Assigned raw slice [{raw_start}:{raw_stop}:{args.stride}] "
                        f"(Total: {n_local})"
                    )
                    res = pool.apply_async(
                        process_chunk, (f"cuda:{rank_i}", raw_start, raw_stop, args, rank_i)
                    )
                    results.append(res)

                for res in results:
                    res.get()

            merge_and_plot(len(chunks) or 1, args)
        else:
            print("INFO      | Running on 1 single GPU / CPU Process.")
            print(f"INFO      | Total raw frames: {total_raw_frames} | Stride: {args.stride} | To evaluate: {total_eval_frames}")
            device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
            if total_raw_frames > 0:
                process_chunk(device_str, 0, total_raw_frames, args, tag=0)
            merge_and_plot(1, args)


if __name__ == "__main__":
    main()
