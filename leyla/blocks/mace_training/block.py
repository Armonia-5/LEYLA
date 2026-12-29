"""Block 6 implementation: unified multi-seed MACE training orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.slurm import render_module_loads, render_sbatch_headers, write_slurm_script
from leyla.core.utils import (
    ensure_dir,
    find_file,
    log,
    safe_symlink,
    stage_file,
    to_posix_path,
)

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "training.sh.tpl"


def prepare_training_dataset(
    new_labeled_file: Path,
    final_train_file: Path,
    training_data_file: str,
    new_data_file: str,
    root_dir: Path,
    src_dir: Path,
    dry_run: bool = False,
) -> None:
    """Prepare final train_file via direct copy (cold-start) or historical + new merge (AL)."""
    if training_data_file != new_data_file:
        log(
            "Difference detected between training_data_file and new_data_file. "
            "Merging historical dataset with new data..."
        )
        historical_file = find_file(training_data_file, root_dir, src_dir)
        if not historical_file.exists():
            if dry_run:
                log(
                    f"[DRY-RUN] [WARNING] Historical dataset not found: {historical_file}",
                    "WARNING",
                )
                return
            raise FileNotFoundError(f"Historical dataset not found: {historical_file}")

        if not new_labeled_file.exists():
            if dry_run:
                log(
                    f"[DRY-RUN] [WARNING] Newly labeled dataset not found: {new_labeled_file}",
                    "WARNING",
                )
                return
            raise FileNotFoundError(f"Newly labeled dataset not found: {new_labeled_file}")

        with open(historical_file, "r", encoding="utf-8") as f1:
            hist_content = f1.read()
        with open(new_labeled_file, "r", encoding="utf-8") as f2:
            new_content = f2.read()

        with open(final_train_file, "w", encoding="utf-8", newline="\n") as outfile:
            outfile.write(hist_content)
            if hist_content and not hist_content.endswith("\n") and new_content:
                outfile.write("\n")
            outfile.write(new_content)
    else:
        if new_labeled_file.exists():
            stage_file(new_labeled_file, final_train_file)
        elif dry_run:
            log(
                f"[DRY-RUN] [WARNING] Labeled dataset not found: {new_labeled_file}",
                "WARNING",
            )
        else:
            raise FileNotFoundError(f"Labeled dataset not found: {new_labeled_file}")


def build_mace_args(run: dict[str, Any], common: dict[str, Any]) -> str:
    """Build MACE CLI arguments string preserving V1 formatting and flag semantics."""
    lines = [
        f'    --name="{run["name"]}"',
        f'    --seed={run["seed"]}',
    ]
    for key, val in common.items():
        if key == "max_num_epochs":
            continue
        if isinstance(val, bool):
            if val:
                lines.append(f"    --{key}")
        else:
            lines.append(f'    --{key}="{val}"')
    return "\n".join(lines)


def _has_restart_latest_in_mace_args(common: dict[str, Any]) -> bool:
    val = common.get("restart_latest")
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return False


def _build_phase1_auto_resume_block(
    block_cfg: dict[str, Any],
    already_in_mace_args: bool,
) -> str:
    # Respect explicit restart_latest: false in blocks.mace_training
    explicit_setting = block_cfg.get("restart_latest", True)
    if explicit_setting is False or str(explicit_setting).strip().lower() == "false":
        return "PHASE1_EXTRA_ARGS=()"
    if already_in_mace_args:
        return "PHASE1_EXTRA_ARGS=()"
    return (
        "PHASE1_EXTRA_ARGS=()\n"
        'if [ -d "checkpoints" ] && [ -n "$(ls -A checkpoints 2>/dev/null)" ]; then\n'
        '    echo "Existing checkpoints detected — enabling --restart_latest for Phase 1."\n'
        "    PHASE1_EXTRA_ARGS+=(--restart_latest)\n"
        "fi"
    )


class MaceTrainingBlock(BaseBlock):
    """Launches parallel MACE fine-tuning jobs across any configured number of seeds."""

    name = "mace_training"
    category = "main"
    description = "Run parallel multi-seed MACE fine-tuning with two-phase stop/restart loop"
    requires = ("labeled_extxyz",)
    produces = ("trained_models",)
    default_dirname = "06_MACE_TRAINING"

    def _resolve_labeled_input(self, ctx: BlockContext) -> Path:
        convert_cfg = ctx.config.get("blocks", {}).get("cp2k_to_ase", {})
        convert_dirname = convert_cfg.get("dirname", "05_XYZ_TO_ASE")
        final_output_name = convert_cfg.get(
            "final_output_name", "all_data_active_learning.extxyz"
        )
        fallback = ctx.root_dir / convert_dirname / final_output_name
        return self.resolve_input(ctx, "labeled_extxyz", fallback)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        missing: list[Path] = []
        labeled_src = self._resolve_labeled_input(ctx)
        if not labeled_src.exists():
            missing.append(labeled_src)

        blk_cfg = self.get_block_config(ctx)
        common = blk_cfg.get("common_args", {})
        for key in ("foundation_model", "pt_train_file"):
            fname = common.get(key)
            if fname:
                fpath = find_file(fname, ctx.root_dir, ctx.src_dir)
                if not fpath.exists():
                    missing.append(fpath)

        soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
        train_data = soap_cfg.get("training_data_file")
        new_data = soap_cfg.get("new_data_file")
        if train_data and new_data and train_data != new_data:
            hist_path = find_file(train_data, ctx.root_dir, ctx.src_dir)
            if not hist_path.exists():
                missing.append(hist_path)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 6: MACE FINE-TUNING ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        common = blk_cfg["common_args"]
        work_dir = ensure_dir(ctx.work_dir)

        soap_cfg = ctx.config.get("blocks", {}).get("soap_filter", {})
        training_data_file = soap_cfg.get("training_data_file", common["train_file"])
        new_data_file = soap_cfg.get("new_data_file", training_data_file)

        labeled_src = self._resolve_labeled_input(ctx)
        final_train_file = work_dir / common["train_file"]
        prepare_training_dataset(
            new_labeled_file=labeled_src,
            final_train_file=final_train_file,
            training_data_file=training_data_file,
            new_data_file=new_data_file,
            root_dir=ctx.root_dir,
            src_dir=ctx.src_dir,
            dry_run=ctx.dry_run,
        )

        for key in ("foundation_model", "pt_train_file"):
            fname = common[key]
            src_path = find_file(fname, ctx.root_dir, ctx.src_dir)
            if src_path.exists():
                stage_file(src_path, work_dir / Path(fname).name)
            elif ctx.dry_run:
                log(f"[DRY-RUN] [WARNING] Common MACE file not found: {src_path}", "WARNING")
            else:
                raise FileNotFoundError(f"Common MACE file not found: {src_path}")

        template_override = blk_cfg.get("template_file")
        if template_override:
            tpl_candidate = find_file(template_override, ctx.root_dir, ctx.src_dir)
            if not tpl_candidate.exists():
                raise FileNotFoundError(f"Template file not found: {tpl_candidate}")
            template_content = tpl_candidate.read_text(encoding="utf-8")
        else:
            template_content = _TEMPLATE_PATH.read_text(encoding="utf-8")

        already_restart_in_args = _has_restart_latest_in_mace_args(common)
        phase1_auto_resume = _build_phase1_auto_resume_block(blk_cfg, already_restart_in_args)
        phase2_restart_arg = "" if already_restart_in_args else " \\\n    --restart_latest"
        phase2_restart_desc = "" if already_restart_in_args else " --restart_latest"

        env_activate = to_posix_path(slurm_cfg["env_activate"])
        python_bin = to_posix_path(slurm_cfg["python_bin"])
        mace_script = to_posix_path(slurm_cfg["mace_script"])
        nvrtc_cache_dir = to_posix_path(slurm_cfg["nvrtc_cache_dir"])
        slurm_output = slurm_cfg.get("output", "lammps.out")
        slurm_error = slurm_cfg.get("error", "lammps.err")
        max_num_epochs = str(common.get("max_num_epochs", 1100))

        active_jobs: dict[str, str] = {}
        submitted_jobs: list[dict[str, str]] = []
        run_dirs: list[Path] = []

        for run in blk_cfg["runs"]:
            seed = run["seed"]
            run_id = run["id"]
            run_dir = ensure_dir(work_dir / f"run_seed_{seed}")
            run_dirs.append(run_dir)

            for fname in (common["train_file"], common["pt_train_file"], common["foundation_model"]):
                src = work_dir / Path(fname).name
                dst = run_dir / Path(fname).name
                if src.exists():
                    safe_symlink(src, dst)

            job_filename = f"training_{run_id}_myjob.sh"
            script_path = run_dir / job_filename
            if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
                job_name_tpl = str(slurm_cfg.get("job_name", f"ft_seed_{seed}"))
                job_name = job_name_tpl.replace("{{SEED}}", str(seed)).replace("{{RUN_ID}}", str(run_id))
                headers = render_sbatch_headers(slurm_cfg, job_name_override=job_name)
                module_loads = render_module_loads(slurm_cfg.get("modules"))
                mace_args_str = build_mace_args(run, common)

                job_str = (
                    template_content.replace("{{SBATCH_HEADERS}}", headers)
                    .replace("{{MODULE_LOADS}}", module_loads)
                    .replace("{{ENV_ACTIVATE_LINE}}", f"source {env_activate}")
                    .replace("{{NVRTC_CACHE_DIR}}", nvrtc_cache_dir)
                    .replace("{{JOB_NAME}}", job_name)
                    .replace("{{ENV_PATH}}", to_posix_path(Path(env_activate).parent))
                    .replace("{{MACE_ARGS}}", mace_args_str.rstrip())
                    .replace("{{SEED}}", str(seed))
                    .replace("{{PYTHON_BIN}}", python_bin)
                    .replace("{{MACE_SCRIPT}}", mace_script)
                    .replace("{{MAX_NUM_EPOCHS}}", max_num_epochs)
                    .replace("{{PHASE1_AUTO_RESUME_BLOCK}}", phase1_auto_resume)
                    .replace("{{PHASE2_RESTART_ARG}}", phase2_restart_arg)
                    .replace("{{PHASE2_RESTART_DESC}}", phase2_restart_desc)
                    .replace("{{SLURM_OUTPUT}}", slurm_output)
                    .replace("{{SLURM_ERROR}}", slurm_error)
                )
                write_slurm_script(script_path, job_str)

            job_id = ctx.slurm_runner.submit_job(job_filename, run_dir, dry_run=ctx.dry_run)
            active_jobs[job_id] = f"Step 6 - MACE Training Seed {seed}"
            submitted_jobs.append({"job_id": job_id, "script": f"run_seed_{seed}/{job_filename}"})

        ctx.slurm_runner.wait_for_jobs(active_jobs, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"trained_models": work_dir},
            submitted_jobs=submitted_jobs,
            dry_run=ctx.dry_run,
            metadata={"run_dirs": [str(p) for p in run_dirs]},
            jobs_completed=not ctx.dry_run,
        )
