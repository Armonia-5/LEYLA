"""Block 7 implementation: MACE metrics evaluation and winning model selection."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
import re
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.utils import ensure_dir, log, stage_file, write_text_lf

FALLBACK_LOG_FILENAME = "mace_training.log"

_VALID_DEFAULT_PATTERN = re.compile(
    r"\|\s*valid_Default\s*\|\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\|"
)


def parse_valid_default_metrics(log_content: str) -> tuple[float, float]:
    """Parse the final `valid_Default` RMSE_E and RMSE_F values from a MACE training log."""
    matches = _VALID_DEFAULT_PATTERN.findall(log_content)
    if not matches:
        raise ValueError("Unable to find valid_Default validation table in log content.")
    rmse_e = float(matches[-1][0])
    rmse_f = float(matches[-1][1])
    return rmse_e, rmse_f


def evaluate_and_select_model(
    runs: list[dict[str, Any]],
    training_dir: Path,
    model_dir: Path,
    log_filename: str = "lammps.out",
    summary_filename: str = "model_selection_summary.txt",
    foundation_model: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Evaluate all seed logs, rank by normalized relative RMSE mean, and export winning .model."""
    ensure_dir(model_dir)
    results: list[dict[str, Any]] = []
    skipped_seeds: list[dict[str, Any]] = []

    for run in runs:
        seed = run["seed"]
        run_dir = training_dir / f"run_seed_{seed}"
        primary_log = run_dir / log_filename
        fallback_log = run_dir / FALLBACK_LOG_FILENAME

        parsed_metrics: tuple[float, float] | None = None
        source_log_name: str | None = None
        primary_reason = ""

        if primary_log.exists():
            content = primary_log.read_text(encoding="utf-8", errors="replace")
            try:
                parsed_metrics = parse_valid_default_metrics(content)
                source_log_name = log_filename
            except ValueError:
                primary_reason = f"no valid Error-table in '{log_filename}'"
        else:
            primary_reason = f"missing '{log_filename}'"

        if parsed_metrics is None and fallback_log != primary_log and fallback_log.exists():
            fb_content = fallback_log.read_text(encoding="utf-8", errors="replace")
            try:
                parsed_metrics = parse_valid_default_metrics(fb_content)
                source_log_name = FALLBACK_LOG_FILENAME
                log(
                    f"Seed {seed}: {primary_reason}; "
                    f"metrics loaded via fallback from '{FALLBACK_LOG_FILENAME}'.",
                    "WARNING",
                )
            except ValueError:
                pass

        if parsed_metrics is None:
            log(
                f"Seed {seed}: skipped because no valid 'valid_Default' Error-table "
                f"was found in '{primary_log}'"
                + (
                    f" or fallback '{fallback_log}'."
                    if fallback_log != primary_log
                    else "."
                ),
                "WARNING",
            )
            skipped_seeds.append(
                {
                    "run_id": run["id"],
                    "name": run["name"],
                    "seed": seed,
                    "dir": run_dir,
                    "reason": primary_reason or "no valid Error-table found",
                }
            )
            continue

        rmse_e, rmse_f = parsed_metrics
        results.append(
            {
                "run_id": run["id"],
                "name": run["name"],
                "seed": seed,
                "dir": run_dir,
                "rmse_e": rmse_e,
                "rmse_f": rmse_f,
                "source_log": source_log_name,
            }
        )

    if not results:
        if dry_run:
            log(
                "[DRY-RUN] No seed training logs with valid 'valid_Default' "
                "Error-table present yet; skipping metric calculation.",
                "WARNING",
            )
            return None
        raise ValueError(
            f"Zero valid seeds found in '{training_dir}': no 'valid_Default' Error-table "
            f"available in '{log_filename}' or fallback '{FALLBACK_LOG_FILENAME}'."
        )

    max_rmse_e = max(r["rmse_e"] for r in results)
    max_rmse_f = max(r["rmse_f"] for r in results)

    for r in results:
        r["perc_e"] = (r["rmse_e"] / max_rmse_e) * 100.0 if max_rmse_e > 0 else 0.0
        r["perc_f"] = (r["rmse_f"] / max_rmse_f) * 100.0 if max_rmse_f > 0 else 0.0
        r["mean_perc"] = (r["perc_e"] + r["perc_f"]) / 2.0

    results.sort(key=lambda x: x["mean_perc"])
    winner = results[0]

    log(f"WINNER: Seed {winner['seed']} with Average Percentage = {winner['mean_perc']:.2f}%")

    if dry_run:
        log(f"[DRY-RUN] Would copy winning .model from {winner['dir']} to {model_dir}")
        return {"winner": winner, "results": results, "skipped_seeds": skipped_seeds}

    excluded_names: set[str] = set()
    excluded_targets: set[Path] = set()
    if foundation_model:
        fm_raw = str(foundation_model).strip()
        if fm_raw:
            fm_path = Path(fm_raw)
            excluded_names.add(fm_path.name)
            for candidate in (
                fm_path if fm_path.is_absolute() else (training_dir.parent / fm_path),
                training_dir / fm_path.name,
            ):
                try:
                    excluded_targets.add(candidate.resolve())
                except OSError:
                    pass

    model_copied = False
    for fname in sorted(os.listdir(winner["dir"])):
        if not fname.endswith(".model"):
            continue
        src_model = winner["dir"] / fname
        skip_foundation = False
        if fname in excluded_names:
            skip_foundation = True
        elif src_model.is_symlink():
            try:
                link_target = os.readlink(src_model)
                if Path(link_target).name in excluded_names:
                    skip_foundation = True
            except OSError:
                pass
        if not skip_foundation and excluded_targets:
            try:
                if src_model.resolve() in excluded_targets:
                    skip_foundation = True
            except OSError:
                pass
        if skip_foundation:
            log(f"Skipping foundation model when copying to MODEL/: {src_model.name}")
            continue

        dst_model = model_dir / fname
        stage_file(src_model, dst_model)
        log(f"Winning model saved in: {dst_model}")
        model_copied = True

    if not model_copied:
        log("No trained .model file found in winner folder!", "WARNING")

    summary_lines = [
        "=====================================================",
        "        LEYLA STEP 7 - MODEL SELECTION SUMMARY       ",
        "=====================================================",
        "",
        f"Processing date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"{'RUN ID':<8}{'SEED':<8}{'RMSE E (meV)':<16}{'RMSE F (meV)':<16}"
        f"{'PERC E (%)':<12}{'PERC F (%)':<12}{'SCORE (%)':<12}",
        "-" * 84,
    ]
    for r in sorted(results, key=lambda x: x["run_id"]):
        flag = " <-- BEST" if r["run_id"] == winner["run_id"] else ""
        summary_lines.append(
            f"{r['run_id']:<8}{r['seed']:<8}{r['rmse_e']:<16.2f}{r['rmse_f']:<16.2f}"
            f"{r['perc_e']:<12.2f}{r['perc_f']:<12.2f}{r['mean_perc']:<12.2f}{flag}"
        )

    if skipped_seeds:
        summary_lines.append("")
        summary_lines.append(
            "Skipped seeds (missing valid Error-table): "
            + ", ".join(str(s["seed"]) for s in skipped_seeds)
        )

    summary_path = model_dir / summary_filename
    write_text_lf(summary_path, "\n".join(summary_lines) + "\n")
    log(f"Summary report saved in: {summary_path}")

    return {
        "winner": winner,
        "results": results,
        "skipped_seeds": skipped_seeds,
        "summary_path": summary_path,
    }


class ModelSelectionBlock(BaseBlock):
    """Parses validation RMSE metrics from MACE training logs and exports the winning model."""

    name = "model_selection"
    category = "main"
    description = "Evaluate multi-seed MACE validation RMSEs and select the winning model"
    requires = ("trained_models",)
    produces = ("selected_model",)
    default_dirname = "MODEL"

    def _resolve_training_dir(self, ctx: BlockContext) -> Path:
        train_dirname = (
            ctx.config.get("blocks", {})
            .get("mace_training", {})
            .get("dirname", "06_MACE_TRAINING")
        )
        fallback = ctx.root_dir / train_dirname
        return self.resolve_input(ctx, "trained_models", fallback)

    def _resolve_log_filename(self, ctx: BlockContext) -> str:
        blk_cfg = self.get_block_config(ctx)
        configured = blk_cfg.get("log_file")
        if configured and str(configured).strip().lower() != "auto":
            return str(configured)
        train_slurm = ctx.config.get("blocks", {}).get("mace_training", {}).get("slurm", {})
        return str(train_slurm.get("output", "lammps.out"))

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        missing: list[Path] = []
        training_dir = self._resolve_training_dir(ctx)
        if not training_dir.exists():
            return [training_dir]

        log_filename = self._resolve_log_filename(ctx)
        runs = ctx.config.get("blocks", {}).get("mace_training", {}).get("runs", [])
        if not runs:
            return []

        found_any = False
        for run in runs:
            run_dir = training_dir / f"run_seed_{run['seed']}"
            primary_log = run_dir / log_filename
            fallback_log = run_dir / FALLBACK_LOG_FILENAME
            if primary_log.exists() or fallback_log.exists():
                found_any = True
            else:
                missing.append(primary_log)
        return [] if found_any else missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 7: METRICS EVALUATION AND MODEL SELECTION ===")
        blk_cfg = self.get_block_config(ctx)
        model_dir = ensure_dir(ctx.work_dir)
        training_dir = self._resolve_training_dir(ctx)
        log_filename = self._resolve_log_filename(ctx)
        summary_filename = str(blk_cfg.get("summary_file", "model_selection_summary.txt"))
        mt_cfg = ctx.config.get("blocks", {}).get("mace_training", {})
        runs = mt_cfg.get("runs", [])
        foundation_model = (
            mt_cfg.get("common_args", {}).get("foundation_model")
            if isinstance(mt_cfg.get("common_args"), dict)
            else None
        )

        outcome = evaluate_and_select_model(
            runs=runs,
            training_dir=training_dir,
            model_dir=model_dir,
            log_filename=log_filename,
            summary_filename=summary_filename,
            foundation_model=foundation_model,
            dry_run=ctx.dry_run,
        )

        return BlockResult(
            block_name=self.name,
            work_dir=model_dir,
            artifacts={"selected_model": model_dir},
            submitted_jobs=[],
            dry_run=ctx.dry_run,
            metadata=outcome or {},
        )
