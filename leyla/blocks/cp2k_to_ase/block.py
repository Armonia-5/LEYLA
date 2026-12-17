"""Block 5 implementation: CP2K outputs conversion to labeled ASE extxyz."""

from __future__ import annotations

import os
from pathlib import Path

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, log, stage_file


class Cp2kToAseBlock(BaseBlock):
    """Converts CP2K REFTRAJ outputs (including run_* restarts) into labeled extxyz."""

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
        if cp2k_dir.exists():
            for item in os.listdir(cp2k_dir):
                stage_file(cp2k_dir / item, work_dir / item)
        elif ctx.dry_run:
            log(f"[DRY-RUN] [WARNING] CP2K output directory not found: {cp2k_dir}", "WARNING")
        else:
            raise FileNotFoundError(f"CP2K output directory not found: {cp2k_dir}")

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

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 5 - Conversion"}, dry_run=ctx.dry_run)

        final_output = blk_cfg.get("final_output_name", "all_data_active_learning.extxyz")
        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"labeled_extxyz": work_dir / final_output},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
        )
