"""Block 3 implementation: SOAP structural novelty filtering."""

from __future__ import annotations

from pathlib import Path

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, stage_file


class SoapFilterBlock(BaseBlock):
    """Selects structurally unique configurations via DScribe SOAP kernel similarity."""

    name = "soap_filter"
    category = "main"
    description = "Filter structurally novel frames using DScribe SOAP kernel"
    requires = ("traj_xyz",)
    produces = ("traj_xyz",)
    default_dirname = "03_SOAP"

    def _resolve_new_data_input(self, ctx: BlockContext) -> Path:
        blk_cfg = self.get_block_config(ctx)
        new_file = blk_cfg.get("new_data_file", "traj-above-thresh.xyz")
        prev_dirname = (
            ctx.config.get("blocks", {})
            .get("mace_uncertainty", {})
            .get("dirname", "02_MACE_CALCULATOR")
        )
        fallback = ctx.root_dir / prev_dirname / new_file
        return self.resolve_input(ctx, "traj_xyz", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        missing: list[Path] = []
        new_src = self._resolve_new_data_input(ctx)
        if not new_src.exists():
            missing.append(new_src)

        blk_cfg = self.get_block_config(ctx)
        train_file = blk_cfg.get("training_data_file")
        new_file = blk_cfg.get("new_data_file")
        if train_file and train_file != new_file:
            train_src = find_file(train_file, ctx.root_dir, ctx.src_dir)
            if not train_src.exists():
                missing.append(train_src)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 3: SOAP FILTERING ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        train_file = blk_cfg["training_data_file"]
        new_file = blk_cfg["new_data_file"]
        output_file = blk_cfg["output_file"]

        new_src = self._resolve_new_data_input(ctx)
        if new_src.exists():
            stage_file(new_src, work_dir / new_file)
        elif ctx.dry_run:
            log(f"[DRY-RUN] [WARNING] New trajectory not found: {new_src}", "WARNING")
        else:
            raise FileNotFoundError(f"New trajectory for SOAP filtering not found: {new_src}")

        # Cold-start when training_data_file == new_data_file; otherwise stage historical dataset
        if train_file != new_file:
            train_src = find_file(train_file, ctx.root_dir, ctx.src_dir)
            if train_src.exists():
                stage_file(train_src, work_dir / train_file)
            elif ctx.dry_run:
                log(
                    f"[DRY-RUN] [WARNING] Historical training dataset not found: {train_src}",
                    "WARNING",
                )
            else:
                raise FileNotFoundError(f"Historical training dataset not found: {train_src}")

        self.write_normalized_config_snapshot(ctx, work_dir)

        script_name = "soap_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            n_jobs_cfg = blk_cfg.get("n_jobs", "auto")
            cpus_per_task = int(slurm_cfg.get("cpus_per_task") or 1)
            use_omp_one = (
                (str(n_jobs_cfg).strip().lower() == "auto" and cpus_per_task > 1)
                or n_jobs_cfg == -1
                or (isinstance(n_jobs_cfg, int) and not isinstance(n_jobs_cfg, bool) and n_jobs_cfg > 1)
            )
            omp_threads = "1" if use_omp_one else "$SLURM_CPUS_PER_TASK"
            body = f"{python_bin} -m leyla.blocks.soap_filter.worker --config leyla_config.yaml"
            script_content = render_slurm_script(
                slurm_cfg,
                body,
                extra_env={"OMP_NUM_THREADS": omp_threads},
            )
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 3 - SOAP Filtering"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"traj_xyz": work_dir / output_file},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            jobs_completed=not ctx.dry_run,
        )
