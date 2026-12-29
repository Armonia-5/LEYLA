"""Block 5 implementation: CP2K outputs conversion to labeled ASE extxyz."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.cp2k_reftraj.chunking import load_chunk_status, load_chunks_manifest
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, log, natural_sort_key, safe_symlink


def is_needed_cp2k_file(
    filename: str,
    cp2k_output_name: str = "output",
    files_to_keep: set[str] | None = None,
) -> bool:
    """Return True if a CP2K directory file is required for cp2k_to_ase conversion/NPT."""
    if filename == "leyla_config.yaml":
        return False
    if filename in ("chunks_manifest.json", "chunk_status.json", "skipped_frames.txt"):
        return True
    if filename.endswith(".ener"):
        return True
    if filename.endswith("-pos-1.xyz"):
        return True
    if "forces" in filename and filename.endswith(".xyz"):
        return True
    if filename.endswith(".stress"):
        return True
    if filename == cp2k_output_name:
        return True
    if filename.endswith(".inp"):
        return True
    if files_to_keep and filename in files_to_keep:
        return True
    return False


def validate_chunks_completeness(
    cp2k_dir: Path,
    allow_partial_chunks: bool = False,
) -> list[str]:
    """Verify every chunk in a multi-chunk chunks_manifest.json is COMPLETED."""
    manifest = load_chunks_manifest(cp2k_dir)
    if not manifest:
        return []
    chunks = manifest.get("chunks", [])
    if len(chunks) <= 1:
        return []

    incomplete: list[str] = []
    for ch in chunks:
        chunk_id = str(ch["chunk_id"])
        rel_dir = str(ch.get("rel_dir", chunk_id))
        c_dir = cp2k_dir if rel_dir == "." else (cp2k_dir / rel_dir)
        status_info = load_chunk_status(c_dir)
        st = str((status_info or {}).get("status", "UNKNOWN")).upper()
        if st != "COMPLETED":
            incomplete.append(f"{chunk_id} (status={st})")

    if incomplete:
        msg = (
            f"Incomplete cp2k_reftraj chunk(s) detected in '{cp2k_dir}': "
            f"{', '.join(incomplete)}."
        )
        if not allow_partial_chunks:
            raise RuntimeError(
                f"{msg} Set blocks.cp2k_to_ase.allow_partial_chunks: true to force partial merge."
            )
        log(f"[WARNING] {msg} Proceeding due to allow_partial_chunks=true.", "WARNING")
    return incomplete


def stage_cp2k_directory_selective(
    src_dir: Path,
    dst_dir: Path,
    cp2k_output_name: str = "output",
    files_to_keep: Iterable[str] = (),
) -> list[Path]:
    """Selectively link only essential CP2K files from src_dir (including chunk_* and run_*) into dst_dir."""
    keep_set = set(files_to_keep)
    ensure_dir(dst_dir)
    staged: list[Path] = []

    def _link_dir_files(s_dir: Path, d_dir: Path) -> None:
        ensure_dir(d_dir)
        for entry in sorted(os.listdir(s_dir)):
            src_file = s_dir / entry
            if src_file.is_file() and is_needed_cp2k_file(
                entry, cp2k_output_name=cp2k_output_name, files_to_keep=keep_set
            ):
                dst_file = d_dir / entry
                safe_symlink(src_file, dst_file)
                staged.append(dst_file)

    _link_dir_files(src_dir, dst_dir)

    run_dirs = sorted(
        [d for d in os.listdir(src_dir) if (src_dir / d).is_dir() and d.startswith("run_")],
        key=natural_sort_key,
    )
    for run_name in run_dirs:
        _link_dir_files(src_dir / run_name, dst_dir / run_name)

    chunk_dirs = sorted(
        [d for d in os.listdir(src_dir) if (src_dir / d).is_dir() and d.startswith("chunk_")],
        key=natural_sort_key,
    )
    for chunk_name in chunk_dirs:
        c_src = src_dir / chunk_name
        c_dst = dst_dir / chunk_name
        _link_dir_files(c_src, c_dst)
        sub_runs = sorted(
            [d for d in os.listdir(c_src) if (c_src / d).is_dir() and d.startswith("run_")],
            key=natural_sort_key,
        )
        for run_name in sub_runs:
            _link_dir_files(c_src / run_name, c_dst / run_name)

    return staged


class Cp2kToAseBlock(BaseBlock):
    """Converts CP2K REFTRAJ outputs (including multi-chunk and run_* restarts) into labeled extxyz."""

    name = "cp2k_to_ase"
    category = "main"
    description = "Convert CP2K REFTRAJ outputs (natural-sorted run_*) to REF_energy/REF_forces extxyz"
    requires = ("cp2k_outputs",)
    produces = ("labeled_extxyz",)
    default_dirname = "05_XYZ_TO_ASE"

    def _resolve_cp2k_dir(self, ctx: BlockContext) -> Path:
        reftraj_dirname = (
            ctx.config.get("blocks", {})
            .get("cp2k_reftraj", {})
            .get("dirname", "04_REFTRAJ")
        )
        fallback = ctx.root_dir / reftraj_dirname
        return self.resolve_input(ctx, "cp2k_outputs", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        cp2k_dir = self._resolve_cp2k_dir(ctx)
        return [] if cp2k_dir.exists() else [cp2k_dir]

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 5: XYZ TO ASE / CONVERSION ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        cp2k_dir = self._resolve_cp2k_dir(ctx)
        cp2k_output_name = str(blk_cfg.get("cp2k_output_name", "output"))
        files_to_keep = blk_cfg.get("files_to_keep", [])
        allow_partial = bool(blk_cfg.get("allow_partial_chunks", False))

        if cp2k_dir.exists():
            try:
                validate_chunks_completeness(cp2k_dir, allow_partial_chunks=allow_partial)
            except RuntimeError as exc:
                if ctx.dry_run:
                    log(f"[DRY-RUN] [WARNING] {exc}", "WARNING")
                else:
                    raise

            stage_cp2k_directory_selective(
                src_dir=cp2k_dir,
                dst_dir=work_dir,
                cp2k_output_name=cp2k_output_name,
                files_to_keep=files_to_keep,
            )
        elif ctx.dry_run:
            log(f"[DRY-RUN] [WARNING] CP2K output directory not found: {cp2k_dir}", "WARNING")
        else:
            raise FileNotFoundError(f"CP2K output directory not found: {cp2k_dir}")

        # Ensure leyla_config.yaml is a local file (never write through a symlink)
        cfg_dst = work_dir / "leyla_config.yaml"
        if cfg_dst.is_symlink():
            cfg_dst.unlink()
        self.write_normalized_config_snapshot(ctx, work_dir)

        script_name = "conversion_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            body = f"{python_bin} -m leyla.blocks.cp2k_to_ase.worker --config leyla_config.yaml"
            script_content = render_slurm_script(
                slurm_cfg,
                body,
                extra_env={"OMP_NUM_THREADS": "$SLURM_CPUS_PER_TASK"},
            )
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(
            script_name,
            work_dir,
            dry_run=ctx.dry_run,
            dependency=ctx.slurm_dependency,
        )
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 5 - Conversion"}, dry_run=ctx.dry_run)

        final_output = blk_cfg.get("final_output_name", "all_data_active_learning.extxyz")
        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"labeled_extxyz": work_dir / final_output},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            jobs_completed=not ctx.dry_run,
        )
