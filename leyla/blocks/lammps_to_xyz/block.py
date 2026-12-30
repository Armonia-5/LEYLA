"""Block 1 implementation: LAMMPS trajectory to extended XYZ conversion."""

from __future__ import annotations

from pathlib import Path

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, stage_file


class LammpsToXyzBlock(BaseBlock):
    """Converts raw LAMMPS trajectories into extended XYZ files with sorted atom IDs."""

    name = "lammps_to_xyz"
    category = "main"
    description = "Convert LAMMPS .lammpstrj trajectory to extended XYZ with ID sorting"
    requires = ("raw_lammps",)
    produces = ("traj_xyz",)
    default_dirname = "01_LAMMPS_TO_XYZ"

    def _resolve_raw_input(self, ctx: BlockContext) -> Path:
        blk_cfg = self.get_block_config(ctx)
        input_name = blk_cfg.get("input_file", "all_0.lammpstrj")
        fallback = find_file(input_name, ctx.root_dir, ctx.src_dir)
        return self.resolve_input(ctx, "raw_lammps", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        raw_path = self._resolve_raw_input(ctx)
        return [] if raw_path.exists() else [raw_path]

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 1: LAMMPS TO XYZ ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        input_name = blk_cfg.get("input_file", "all_0.lammpstrj")
        output_name = blk_cfg.get("output_file", "traj.xyz")
        raw_src = self._resolve_raw_input(ctx)

        if raw_src.exists():
            stage_file(raw_src, work_dir / input_name)
        elif ctx.dry_run:
            log(f"[DRY-RUN] [WARNING] Input file not found: {raw_src}", "WARNING")
        else:
            raise FileNotFoundError(f"Input LAMMPS trajectory not found: {raw_src}")

        self.write_normalized_config_snapshot(ctx, work_dir)

        script_name = "lammps_to_xyz_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            body = f"{python_bin} -m leyla.blocks.lammps_to_xyz.worker --config leyla_config.yaml"
            script_content = render_slurm_script(slurm_cfg, body)
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 1 - LAMMPS to XYZ"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"traj_xyz": work_dir / output_name},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            jobs_completed=not ctx.dry_run,
        )
