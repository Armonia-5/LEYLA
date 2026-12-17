"""Block 4 implementation: CP2K REFTRAJ evaluation with two-level resilience."""

from __future__ import annotations

import re
from pathlib import Path

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_module_loads, render_sbatch_headers, write_slurm_script
from leyla.core.utils import (
    count_xyz_frames,
    ensure_dir,
    find_file,
    log,
    stage_file,
    write_text_lf,
)

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "reftraj.sh.tpl"


class Cp2kReftrajBlock(BaseBlock):
    """Runs CP2K REFTRAJ over selected XYZ frames with SCF crash and timeout auto-resume."""

    name = "cp2k_reftraj"
    category = "main"
    description = "Run CP2K REFTRAJ energy/force calculations with crash/timeout auto-resume"
    requires = ("traj_xyz",)
    produces = ("cp2k_outputs",)
    default_dirname = "04_REFTRAJ"

    def _resolve_traj_input(self, ctx: BlockContext) -> Path:
        soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
        soap_dirname = soap_cfg.get("dirname", "03_SOAP")
        soap_output = soap_cfg.get("output_file", "selected_with_soap_final.extxyz")
        fallback = ctx.root_dir / soap_dirname / soap_output
        return self.resolve_input(ctx, "traj_xyz", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        missing: list[Path] = []
        traj_src = self._resolve_traj_input(ctx)
        if not traj_src.exists():
            missing.append(traj_src)
        blk_cfg = self.get_block_config(ctx)
        inp_src = find_file(blk_cfg["inp_file"], ctx.root_dir, ctx.src_dir)
        if not inp_src.exists():
            missing.append(inp_src)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 4: CP2K REFTRAJ ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        traj_src = self._resolve_traj_input(ctx)
        target_traj = work_dir / blk_cfg["traj_file"]

        num_frames: int | None = None
        if traj_src.exists():
            stage_file(traj_src, target_traj)
            num_frames = count_xyz_frames(target_traj)
            log(f"Selected structures found in XYZ file: {num_frames}")
            if num_frames == 0 and not ctx.dry_run:
                raise ValueError("No structures found in XYZ file for cp2k_reftraj!")
        elif ctx.dry_run:
            log(
                f"[DRY-RUN] [WARNING] Trajectory not found yet ({traj_src}); "
                "skipping frame count injection.",
                "WARNING",
            )
        else:
            raise FileNotFoundError(f"Trajectory file for cp2k_reftraj not found: {traj_src}")

        inp_name = blk_cfg["inp_file"]
        inp_src = find_file(inp_name, ctx.root_dir, ctx.src_dir)
        inp_dst = work_dir / inp_name
        if not inp_src.exists():
            raise FileNotFoundError(f"CP2K input template not found: {inp_src}")

        with open(inp_src, "r", encoding="utf-8") as handle:
            inp_content = handle.read()

        if num_frames is not None:
            if "{{LAST_SNAPSHOT}}" in inp_content:
                inp_content = inp_content.replace("{{LAST_SNAPSHOT}}", str(num_frames))
            else:
                inp_content = re.sub(
                    r"LAST_SNAPSHOT\s+\d+",
                    f"LAST_SNAPSHOT {num_frames}",
                    inp_content,
                )

        write_text_lf(inp_dst, inp_content)

        for coord_key in ("coord_dat", "coord_xyz"):
            cfile = blk_cfg.get(coord_key)
            if cfile:
                fpath = find_file(cfile, ctx.root_dir, ctx.src_dir)
                if fpath.exists():
                    stage_file(fpath, work_dir / Path(cfile).name)

        self.write_normalized_config_snapshot(ctx, work_dir)

        script_name = "reftraj_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            template_text = _TEMPLATE_PATH.read_text(encoding="utf-8")
            combined_modules = list(slurm_cfg.get("modules", []))
            for mod in blk_cfg.get("modules", []):
                if mod and mod not in combined_modules:
                    combined_modules.append(mod)

            script_content = (
                template_text.replace("{{SBATCH_HEADERS}}", render_sbatch_headers(slurm_cfg))
                .replace("{{MODULE_LOADS}}", render_module_loads(combined_modules))
                .replace("{{INP_FILE}}", inp_name)
                .replace("{{TRAJ_FILE}}", blk_cfg["traj_file"])
                .replace("{{COORD_DAT}}", str(blk_cfg.get("coord_dat") or ""))
                .replace("{{COORD_XYZ}}", str(blk_cfg.get("coord_xyz") or ""))
                .replace("{{CP2K_BIN}}", str(blk_cfg.get("cp2k_bin", "cp2k.popt")))
            )
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 4 - CP2K Reftraj"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"cp2k_outputs": work_dir},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            metadata={"num_frames": num_frames},
        )
