"""Deferred CP2K REFTRAJ chunk-preparation worker (`cp2k_prep`) for end-to-end SLURM chaining."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from leyla.blocks.cp2k_reftraj.chunking import read_xyz_frames_with_metadata, write_chunks_and_manifest
from leyla.core.config import load_config
from leyla.core.utils import find_file, log


def run_cp2k_prep(
    cfg: dict[str, Any],
    root_dir: str | Path,
    work_dir: str | Path,
    *,
    traj_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read freshly produced XYZ trajectory and split/prepare fixed N chunks for reftraj jobs."""
    r_dir = Path(root_dir).resolve()
    w_dir = Path(work_dir).resolve()
    blocks_cfg = cfg.get("blocks", {})
    blk_cfg = blocks_cfg.get("cp2k_reftraj", {})

    if traj_path is not None:
        t_src = Path(traj_path)
    else:
        fill_cfg = blocks_cfg.get("colvar_fill", {})
        if bool(fill_cfg.get("enabled", False)):
            f_dir = str(fill_cfg.get("dirname") or "03B_COLVAR_FILL")
            f_out = str(fill_cfg.get("out_combined_xyz") or "combined_for_cp2k.xyz")
            t_src = r_dir / f_dir / f_out
        else:
            s_cfg = blocks_cfg.get("soap_filter", {})
            s_dir = str(s_cfg.get("dirname") or "03_SOAP")
            s_out = str(s_cfg.get("output_file") or "selected_with_soap_final.extxyz")
            t_src = r_dir / s_dir / s_out

    if not t_src.is_file():
        raise FileNotFoundError(f"Trajectory file for cp2k_prep not found: {t_src}")

    inp_name = str(blk_cfg["inp_file"])
    inp_src = find_file(inp_name, r_dir, w_dir)
    if not inp_src.is_file():
        raise FileNotFoundError(f"CP2K input template not found for cp2k_prep: {inp_src}")
    inp_content = inp_src.read_text(encoding="utf-8")

    aux_files: list[Path] = []
    for coord_key in ("coord_dat", "coord_xyz"):
        cfile = blk_cfg.get(coord_key)
        if cfile:
            fpath = find_file(str(cfile), r_dir, w_dir)
            if fpath.is_file():
                aux_files.append(fpath)

    frames = read_xyz_frames_with_metadata(t_src)
    n_chunks = int(blk_cfg.get("n_chunks", 1))
    manifest = write_chunks_and_manifest(
        frames=frames,
        work_dir=w_dir,
        traj_filename=str(blk_cfg["traj_file"]),
        inp_filename=inp_name,
        inp_template_content=inp_content,
        n_chunks=n_chunks,
        max_frames_per_chunk=None,
        reorder_by_orig_frame_index=bool(blk_cfg.get("reorder_by_orig_frame_index", False)),
        aux_files=aux_files,
        fixed_n_chunks=True,
    )
    log(
        f"cp2k_prep split {manifest['total_frames']} frame(s) across {manifest['n_chunks']} chunk(s)."
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LEYLA Step 4 Deferred Chunk Preparation")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--root", default=".", help="Simulation root directory")
    parser.add_argument("--work-dir", default=".", help="04_REFTRAJ working directory")
    parser.add_argument("--traj", default=None, help="Explicit upstream XYZ trajectory path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_cp2k_prep(cfg=cfg, root_dir=args.root, work_dir=args.work_dir, traj_path=args.traj)


if __name__ == "__main__":
    main()
