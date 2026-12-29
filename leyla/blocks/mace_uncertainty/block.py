"""Block 2 implementation: MACE committee uncertainty evaluation."""

from __future__ import annotations

from pathlib import Path

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, stage_file, to_posix_path


class MaceUncertaintyBlock(BaseBlock):
    """Evaluates MACE committee force uncertainty and filters frames in [threshold, threshold_max]."""

    name = "mace_uncertainty"
    category = "main"
    description = "Compute MACE committee force uncertainty and filter configurations"
    requires = ("traj_xyz",)
    produces = ("traj_xyz",)
    default_dirname = "02_MACE_CALCULATOR"

    def _resolve_traj_input(self, ctx: BlockContext) -> Path:
        blk_cfg = self.get_block_config(ctx)
        input_name = blk_cfg.get("input_file", "traj.xyz")
        prev_dirname = (
            ctx.config.get("blocks", {})
            .get("lammps_to_xyz", {})
            .get("dirname", "01_LAMMPS_TO_XYZ")
        )
        fallback = ctx.root_dir / prev_dirname / input_name
        return self.resolve_input(ctx, "traj_xyz", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        missing: list[Path] = []
        traj_src = self._resolve_traj_input(ctx)
        if not traj_src.exists():
            missing.append(traj_src)
        blk_cfg = self.get_block_config(ctx)
        for model_file in blk_cfg.get("models", []):
            mpath = find_file(model_file, ctx.root_dir, ctx.src_dir)
            if not mpath.exists():
                missing.append(mpath)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 2: MACE CALCULATOR ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        input_name = blk_cfg.get("input_file", "traj.xyz")
        out_thresh = blk_cfg.get("out_thresh", "traj-above-thresh.xyz")
        traj_src = self._resolve_traj_input(ctx)

        if traj_src.exists():
            stage_file(traj_src, work_dir / input_name)
        elif ctx.dry_run:
            log(f"[DRY-RUN] [WARNING] Input trajectory not found: {traj_src}", "WARNING")
        else:
            raise FileNotFoundError(f"Input trajectory not found: {traj_src}")

        for model_file in blk_cfg.get("models", []):
            model_src = find_file(model_file, ctx.root_dir, ctx.src_dir)
            if model_src.exists():
                stage_file(model_src, work_dir / Path(model_file).name)
            elif ctx.dry_run:
                log(f"[DRY-RUN] [WARNING] Model file not found: {model_src}", "WARNING")
            else:
                raise FileNotFoundError(f"MACE model file not found: {model_src}")

        self.write_normalized_config_snapshot(ctx, work_dir)

        script_name = "mace_calculator_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            ntasks = int(slurm_cfg.get("ntasks", 1))
            extra_env: dict[str, str] = {}
            pre_cmds = ""
            if blk_cfg.get("enable_cueq"):
                nvrtc_cache = to_posix_path(slurm_cfg["nvrtc_cache_dir"])
                extra_env["CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR"] = f'"{nvrtc_cache}"'
                extra_env["CUEQUIVARIANCE_OPS_PARALLEL_COMPILE"] = "1"
                pre_cmds = 'mkdir -p "$CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR"\n\n'

            if ntasks > 1:
                body = (
                    f"{pre_cmds}"
                    "# 1. Calculation phase distributed on multi-GPU\n"
                    f"srun {python_bin} -m leyla.blocks.mace_uncertainty.worker --config leyla_config.yaml\n\n"
                    "# 2. Merge phase\n"
                    f"{python_bin} -m leyla.blocks.mace_uncertainty.worker --config leyla_config.yaml --merge_only"
                )
            else:
                body = (
                    f"{pre_cmds}"
                    f"{python_bin} -m leyla.blocks.mace_uncertainty.worker --config leyla_config.yaml"
                )
            script_content = render_slurm_script(slurm_cfg, body, extra_env=extra_env or None)
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 2 - MACE Calculator"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"traj_xyz": work_dir / out_thresh},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            jobs_completed=not ctx.dry_run,
        )
