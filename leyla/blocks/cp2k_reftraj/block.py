"""Block 4 implementation: CP2K REFTRAJ evaluation with parallel chunking and two-level resilience."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.cp2k_reftraj.chunking import (
    load_chunk_status,
    load_chunks_manifest,
    read_xyz_frames_with_metadata,
    write_chunks_and_manifest,
)
from leyla.core.slurm import render_module_loads, render_sbatch_headers, write_slurm_script
from leyla.core.utils import (
    ensure_dir,
    find_file,
    log,
    stage_file,
    to_posix_path,
    write_text_lf,
)

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "reftraj.sh.tpl"
_PREP_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "cp2k_prep.sh.tpl"


class Cp2kReftrajBlock(BaseBlock):
    """Runs CP2K REFTRAJ over selected XYZ frames with parallel chunking and auto-resume."""

    name = "cp2k_reftraj"
    category = "main"
    description = "Run CP2K REFTRAJ energy/force calculations with parallel chunking and auto-resume"
    requires = ("traj_xyz",)
    produces = ("cp2k_outputs",)
    default_dirname = "04_REFTRAJ"

    def _resolve_traj_input(self, ctx: BlockContext) -> Path:
        blk_cfg = self.get_block_config(ctx)
        explicit_input_traj = blk_cfg.get("input_traj")
        if explicit_input_traj and str(explicit_input_traj).strip():
            fallback = find_file(str(explicit_input_traj).strip(), ctx.root_dir, ctx.src_dir)
            return self.resolve_input(ctx, "traj_xyz", fallback)
        fill_cfg = ctx.config.get("blocks", {}).get("colvar_fill", {})
        if bool(fill_cfg.get("enabled", False)):
            fill_dir = str(fill_cfg.get("dirname") or "03B_COLVAR_FILL")
            fill_out = str(fill_cfg.get("out_combined_xyz") or "combined_for_cp2k.xyz")
            fallback = ctx.root_dir / fill_dir / fill_out
        else:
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

    def _render_chunk_script(
        self,
        *,
        ctx: BlockContext,
        blk_cfg: dict[str, Any],
        slurm_cfg: dict[str, Any],
        chunk_dir: Path,
        chunk_id: str,
        multi_chunk: bool,
    ) -> str:
        script_name = "reftraj_myjob.sh"
        script_path = chunk_dir / script_name
        if self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            return script_name

        eff_slurm = copy.deepcopy(slurm_cfg)
        auto_resubmit = bool(blk_cfg.get("auto_resubmit_on_timeout", False))
        walltime_sig = int(blk_cfg.get("walltime_signal_sec", 300))
        max_resubmits = int(blk_cfg.get("max_walltime_resubmits", 3))
        if auto_resubmit:
            eff_slurm["signal"] = f"B:TERM@{walltime_sig}"

        job_name_override = None
        if multi_chunk:
            base_name = str(eff_slurm.get("job_name") or "reftraj")
            job_name_override = f"{base_name}_{chunk_id}"

        template_text = _TEMPLATE_PATH.read_text(encoding="utf-8")
        combined_modules = list(eff_slurm.get("modules", []))
        for mod in blk_cfg.get("modules", []):
            if mod and mod not in combined_modules:
                combined_modules.append(mod)

        script_content = (
            template_text.replace(
                "{{SBATCH_HEADERS}}",
                render_sbatch_headers(eff_slurm, job_name_override=job_name_override),
            )
            .replace("{{MODULE_LOADS}}", render_module_loads(combined_modules))
            .replace("{{INP_FILE}}", str(blk_cfg["inp_file"]))
            .replace("{{TRAJ_FILE}}", str(blk_cfg["traj_file"]))
            .replace("{{COORD_DAT}}", str(blk_cfg.get("coord_dat") or ""))
            .replace("{{COORD_XYZ}}", str(blk_cfg.get("coord_xyz") or ""))
            .replace("{{CP2K_BIN}}", str(blk_cfg.get("cp2k_bin", "cp2k.popt")))
            .replace("{{CHUNK_ID}}", chunk_id)
            .replace("{{AUTO_RESUBMIT}}", "1" if auto_resubmit else "0")
            .replace("{{MAX_WALLTIME_RESUBMITS}}", str(max_resubmits))
            .replace("{{JOB_SCRIPT}}", script_name)
        )
        write_slurm_script(script_path, script_content)
        return script_name

    def _render_prep_script(
        self,
        *,
        ctx: BlockContext,
        slurm_cfg: dict[str, Any],
        work_dir: Path,
        cfg_snapshot: Path,
        traj_src: Path,
    ) -> str:
        prep_slurm = copy.deepcopy(slurm_cfg)
        prep_slurm["ntasks"] = 1
        prep_slurm["cpus_per_task"] = min(4, int(prep_slurm.get("cpus_per_task", 4) or 4))
        prep_slurm["time"] = "00:15:00"
        prep_slurm["job_name"] = "cp2k_prep"
        prep_slurm["output"] = "cp2k_prep.out"
        prep_slurm["error"] = "cp2k_prep.err"
        prep_slurm.pop("signal", None)

        env_activate = str(prep_slurm.get("env_activate", "")).strip()
        env_line = f'source "{env_activate}"' if env_activate else ""
        content = (
            _PREP_TEMPLATE_PATH.read_text(encoding="utf-8")
            .replace("{{SBATCH_HEADERS}}", render_sbatch_headers(prep_slurm))
            .replace("{{MODULE_LOADS}}", render_module_loads(prep_slurm.get("modules", [])))
            .replace("{{ENV_ACTIVATE_LINE}}", env_line)
            .replace("{{PYTHON_BIN}}", str(prep_slurm.get("python_bin", "python3")))
            .replace("{{CONFIG_FILE}}", to_posix_path(cfg_snapshot))
            .replace("{{ROOT_DIR}}", to_posix_path(ctx.root_dir))
            .replace("{{WORK_DIR}}", to_posix_path(work_dir))
            .replace("{{TRAJ_SRC}}", to_posix_path(traj_src))
        )
        script_name = "cp2k_prep_myjob.sh"
        write_slurm_script(work_dir / script_name, content)
        return script_name

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 4: CP2K REFTRAJ ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        inp_name = str(blk_cfg["inp_file"])
        traj_name = str(blk_cfg["traj_file"])
        inp_src = find_file(inp_name, ctx.root_dir, ctx.src_dir)
        if not inp_src.exists():
            raise FileNotFoundError(f"CP2K input template not found: {inp_src}")
        inp_content = inp_src.read_text(encoding="utf-8")

        aux_files: list[Path] = []
        for coord_key in ("coord_dat", "coord_xyz"):
            cfile = blk_cfg.get(coord_key)
            if cfile:
                fpath = find_file(cfile, ctx.root_dir, ctx.src_dir)
                if fpath.exists():
                    aux_files.append(fpath)

        traj_src = self._resolve_traj_input(ctx)
        num_frames: int | None = None
        existing_manifest = load_chunks_manifest(work_dir)
        cfg_snapshot = self.write_normalized_config_snapshot(ctx, work_dir)
        stage_file(inp_src, work_dir / inp_name)
        for aux_path in aux_files:
            stage_file(aux_path, work_dir / aux_path.name)

        use_deferred_prep = (
            existing_manifest is None
            and bool(ctx.slurm_dependency)
            and (not ctx.dry_run or not traj_src.exists())
        )

        if use_deferred_prep:
            if blk_cfg.get("max_frames_per_chunk") is not None:
                raise ValueError(
                    "Cannot use blocks.cp2k_reftraj.max_frames_per_chunk in deferred chaining behind "
                    "a queued SLURM job because the total frame count is unknown at submission time. "
                    "Set a fixed integer blocks.cp2k_reftraj.n_chunks (e.g., n_chunks: 4) or stop at '--to colvar_fill'."
                )
            n_chunks_fixed = max(1, int(blk_cfg.get("n_chunks", 1)))
            prep_script = self._render_prep_script(
                ctx=ctx,
                slurm_cfg=slurm_cfg,
                work_dir=work_dir,
                cfg_snapshot=cfg_snapshot,
                traj_src=traj_src,
            )
            prep_job_id = ctx.slurm_runner.submit_job(
                prep_script,
                work_dir,
                dry_run=ctx.dry_run,
                dependency=ctx.slurm_dependency,
            )
            prep_dep = f"afterok:{prep_job_id}"
            multi_chunk = n_chunks_fixed > 1
            submitted_jobs: list[dict[str, str]] = []
            pending_job_map: dict[str, str] = {prep_job_id: "Step 4 - CP2K Prep"}

            for idx in range(n_chunks_fixed):
                if n_chunks_fixed == 1:
                    chunk_id = "root"
                    rel_dir = "."
                    chunk_dir = work_dir
                else:
                    chunk_id = f"chunk_{idx:03d}"
                    rel_dir = chunk_id
                    chunk_dir = ensure_dir(work_dir / rel_dir)

                script_name = self._render_chunk_script(
                    ctx=ctx,
                    blk_cfg=blk_cfg,
                    slurm_cfg=slurm_cfg,
                    chunk_dir=chunk_dir,
                    chunk_id=chunk_id,
                    multi_chunk=multi_chunk,
                )
                job_id = ctx.slurm_runner.submit_job(
                    script_name,
                    chunk_dir,
                    dry_run=ctx.dry_run,
                    dependency=prep_dep,
                )
                script_rel = script_name if rel_dir == "." else f"{rel_dir}/{script_name}"
                submitted_jobs.append(
                    {"job_id": job_id, "script": script_rel, "chunk_id": chunk_id}
                )
                pending_job_map[job_id] = (
                    f"Step 4 - CP2K Reftraj ({chunk_id})"
                    if multi_chunk
                    else "Step 4 - CP2K Reftraj"
                )

            ctx.slurm_runner.wait_for_jobs(pending_job_map, dry_run=ctx.dry_run)
            return BlockResult(
                block_name=self.name,
                work_dir=work_dir,
                artifacts={"cp2k_outputs": work_dir},
                submitted_jobs=submitted_jobs,
                dry_run=ctx.dry_run,
                metadata={
                    "deferred_prep": True,
                    "prep_job_id": prep_job_id,
                    "n_chunks": n_chunks_fixed,
                    "num_frames": None,
                },
                jobs_completed=not ctx.dry_run,
            )

        if existing_manifest is not None:
            manifest = existing_manifest
            num_frames = int(manifest.get("total_frames", 0))
            log(
                f"Existing chunks_manifest.json found ({manifest.get('n_chunks', 1)} chunk(s), "
                f"{num_frames} frames); checking completion state."
            )
        elif traj_src.exists():
            frames = read_xyz_frames_with_metadata(traj_src)
            num_frames = len(frames)
            log(f"Selected structures found in XYZ file: {num_frames}")
            if num_frames == 0 and not ctx.dry_run:
                raise ValueError("No structures found in XYZ file for cp2k_reftraj!")
            manifest = write_chunks_and_manifest(
                frames=frames,
                work_dir=work_dir,
                traj_filename=traj_name,
                inp_filename=inp_name,
                inp_template_content=inp_content,
                n_chunks=int(blk_cfg.get("n_chunks", 1)),
                max_frames_per_chunk=blk_cfg.get("max_frames_per_chunk"),
                reorder_by_orig_frame_index=bool(blk_cfg.get("reorder_by_orig_frame_index", False)),
                aux_files=aux_files,
            )
        elif ctx.dry_run:
            log(
                f"[DRY-RUN] [WARNING] Trajectory not found yet ({traj_src}); "
                "skipping frame count injection.",
                "WARNING",
            )
            write_text_lf(work_dir / inp_name, inp_content)
            for aux_path in aux_files:
                stage_file(aux_path, work_dir / aux_path.name)
            manifest = {
                "n_chunks": 1,
                "chunks": [{"chunk_id": "root", "rel_dir": ".", "n_frames": 0}],
            }
        else:
            raise FileNotFoundError(f"Trajectory file for cp2k_reftraj not found: {traj_src}")

        chunks = manifest.get("chunks", [])
        n_chunks_eff = len(chunks)
        multi_chunk = n_chunks_eff > 1
        submitted_jobs: list[dict[str, str]] = []
        pending_job_map: dict[str, str] = {}
        skipped_completed: list[str] = []

        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])
            rel_dir = str(chunk.get("rel_dir", "."))
            chunk_dir = work_dir if rel_dir == "." else (work_dir / rel_dir)
            ensure_dir(chunk_dir)

            status_info = load_chunk_status(chunk_dir)
            if (
                status_info is not None
                and str(status_info.get("status", "")).upper() == "COMPLETED"
            ):
                log(f"Skipping already completed chunk '{chunk_id}' ({chunk_dir}).")
                skipped_completed.append(chunk_id)
                continue

            script_name = self._render_chunk_script(
                ctx=ctx,
                blk_cfg=blk_cfg,
                slurm_cfg=slurm_cfg,
                chunk_dir=chunk_dir,
                chunk_id=chunk_id,
                multi_chunk=multi_chunk,
            )
            job_id = ctx.slurm_runner.submit_job(
                script_name,
                chunk_dir,
                dry_run=ctx.dry_run,
                dependency=ctx.slurm_dependency,
            )
            script_rel = script_name if rel_dir == "." else f"{rel_dir}/{script_name}"
            submitted_jobs.append(
                {
                    "job_id": job_id,
                    "script": script_rel,
                    "chunk_id": chunk_id,
                }
            )
            pending_job_map[job_id] = (
                f"Step 4 - CP2K Reftraj ({chunk_id})"
                if multi_chunk
                else "Step 4 - CP2K Reftraj"
            )

        ctx.slurm_runner.wait_for_jobs(pending_job_map, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"cp2k_outputs": work_dir},
            submitted_jobs=submitted_jobs,
            dry_run=ctx.dry_run,
            metadata={
                "num_frames": num_frames,
                "n_chunks": n_chunks_eff,
                "skipped_completed_chunks": skipped_completed,
            },
            jobs_completed=not ctx.dry_run,
        )
