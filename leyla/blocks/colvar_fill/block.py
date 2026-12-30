"""Block 3B implementation: optional CV-space hole enrichment between soap_filter and cp2k_reftraj."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.colvar_fill.worker import run_colvar_fill
from leyla.core.colvar import parse_colvar_file
from leyla.core.slurm import render_module_loads, render_sbatch_headers, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, to_posix_path

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "colvar_fill.sh.tpl"


class ColvarFillBlock(BaseBlock):
    """Fills empty CV grid cells prior to CP2K when `blocks.colvar_fill.enabled` is true."""

    name = "colvar_fill"
    category = "main"
    description = "Enrich SOAP selection with empty-cell CV frames before CP2K REFTRAJ (optional)"
    requires = ("traj_xyz",)
    produces = ("traj_xyz",)
    default_dirname = "03B_COLVAR_FILL"

    def is_enabled(self, ctx: BlockContext) -> bool:
        return bool(self.get_block_config(ctx).get("enabled", False))

    def _resolve_colvar_path(self, ctx: BlockContext, blk_cfg: dict[str, Any]) -> Path:
        raw_cf = str(blk_cfg.get("colvar_file", "COLVAR"))
        return find_file(raw_cf, ctx.root_dir, ctx.src_dir)

    def _resolve_soap_input(self, ctx: BlockContext) -> Path:
        soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
        soap_dir = str(soap_cfg.get("dirname") or "03_SOAP")
        soap_out = str(soap_cfg.get("output_file") or "selected_with_soap_final.extxyz")
        return self.resolve_input(ctx, "traj_xyz", ctx.root_dir / soap_dir / soap_out)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        if not self.is_enabled(ctx):
            return []
        missing: list[Path] = []
        blk_cfg = self.get_block_config(ctx)
        colvar_path = self._resolve_colvar_path(ctx, blk_cfg)
        if not colvar_path.is_file():
            missing.append(colvar_path)
        soap_src = self._resolve_soap_input(ctx)
        if not soap_src.exists():
            missing.append(soap_src)
        return missing

    def _render_slurm_script(
        self,
        *,
        ctx: BlockContext,
        slurm_cfg: dict[str, Any],
        work_dir: Path,
        cfg_snapshot: Path,
    ) -> Path:
        script_path = work_dir / "colvar_fill_myjob.sh"
        if self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            return script_path

        env_activate = str(slurm_cfg.get("env_activate", "")).strip()
        env_line = f'source "{env_activate}"' if env_activate else ""
        content = (
            _TEMPLATE_PATH.read_text(encoding="utf-8")
            .replace("{{SBATCH_HEADERS}}", render_sbatch_headers(slurm_cfg))
            .replace("{{MODULE_LOADS}}", render_module_loads(slurm_cfg.get("modules", [])))
            .replace("{{ENV_ACTIVATE_LINE}}", env_line)
            .replace("{{PYTHON_BIN}}", str(slurm_cfg.get("python_bin", "python3")))
            .replace("{{CONFIG_FILE}}", to_posix_path(cfg_snapshot))
            .replace("{{ROOT_DIR}}", to_posix_path(ctx.root_dir))
            .replace("{{WORK_DIR}}", to_posix_path(work_dir))
        )
        return write_slurm_script(script_path, content)

    def run(self, ctx: BlockContext) -> BlockResult:
        blk_cfg = self.get_block_config(ctx)
        if not bool(blk_cfg.get("enabled", False)):
            log("colvar_fill.enabled is false; skipping Step 3B without creating directory.")
            return BlockResult(
                block_name=self.name,
                work_dir=ctx.work_dir,
                artifacts={},
                submitted_jobs=[],
                dry_run=ctx.dry_run,
                metadata={"enabled": False, "skipped": True},
            )

        log("=== STARTING STEP 3B: COLVAR FILL ===")
        colvar_path = self._resolve_colvar_path(ctx, blk_cfg)
        if not colvar_path.is_file():
            raise FileNotFoundError(
                f"colvar_fill.enabled=true requires an existing COLVAR file, but '{colvar_path}' was not found."
            )
        # Fail-fast validation that COLVAR has readable numeric rows matching stride
        parse_colvar_file(colvar_path, stride=int(blk_cfg.get("colvar_stride", 1)))

        work_dir = ensure_dir(ctx.work_dir)
        out_combined = work_dir / str(blk_cfg.get("out_combined_xyz", "combined_for_cp2k.xyz"))
        soap_src = self._resolve_soap_input(ctx)

        use_slurm = bool(ctx.slurm_dependency) or (not soap_src.exists())

        if not use_slurm:
            if ctx.dry_run:
                log(
                    f"[DRY-RUN] {self.name} runs synchronously in-process: "
                    f"soap='{to_posix_path(soap_src)}' -> '{to_posix_path(out_combined)}'."
                )
                return BlockResult(
                    block_name=self.name,
                    work_dir=work_dir,
                    artifacts={"traj_xyz": out_combined},
                    submitted_jobs=[],
                    dry_run=True,
                    metadata={"enabled": True, "synchronous": True},
                )

            self.write_normalized_config_snapshot(ctx, work_dir)
            res = run_colvar_fill(
                cfg=ctx.config,
                root_dir=ctx.root_dir,
                work_dir=work_dir,
                colvar_file=colvar_path,
                soap_xyz=soap_src,
            )
            return BlockResult(
                block_name=self.name,
                work_dir=work_dir,
                artifacts={
                    "traj_xyz": out_combined,
                    "colvar_added_xyz": Path(res["added_xyz"]),
                    "colvar_fill_report": work_dir / "colvar_fill_results.json",
                },
                submitted_jobs=[],
                dry_run=False,
                metadata=res,
            )

        # Queued SLURM mini-job mode (chained behind soap_filter)
        slurm_cfg = self.get_slurm_config(ctx)
        cfg_snapshot = self.write_normalized_config_snapshot(ctx, work_dir)
        script_path = self._render_slurm_script(
            ctx=ctx,
            slurm_cfg=slurm_cfg,
            work_dir=work_dir,
            cfg_snapshot=cfg_snapshot,
        )
        job_id = ctx.slurm_runner.submit_job(
            script_path.name,
            work_dir,
            dry_run=ctx.dry_run,
            dependency=ctx.slurm_dependency,
        )
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 3B - COLVAR Fill"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={
                "traj_xyz": out_combined,
                "colvar_fill_report": work_dir / "colvar_fill_results.json",
            },
            submitted_jobs=[{"job_id": job_id, "script": script_path.name}],
            dry_run=ctx.dry_run,
            metadata={"enabled": True, "synchronous": False},
            jobs_completed=not ctx.dry_run,
        )
