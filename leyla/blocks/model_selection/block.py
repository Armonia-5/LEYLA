"""Block 7 implementation: MACE metrics evaluation and winning model selection."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
import re
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.core.utils import ensure_dir, log, stage_file, write_text_lf

_VALID_DEFAULT_PATTERN = re.compile(
    r"\|\s*valid_Default\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)\s*\|"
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
    dry_run: bool = False,
) -> dict[str, Any] | None:
    """Evaluate all seed logs, rank by normalized relative RMSE mean, and export winning .model."""
    ensure_dir(model_dir)
    results: list[dict[str, Any]] = []

    for run in runs:
        run_dir = training_dir / f"run_seed_{run['seed']}"
        log_file = run_dir / log_filename
        if not log_file.exists():
            if dry_run:
                log(
                    f"[DRY-RUN] [WARNING] Training log '{log_file}' not present yet; "
                    "skipping metric calculation.",
                    "WARNING",
                )
                return None
            raise FileNotFoundError(f"Output log file not found: {log_file}")

        content = log_file.read_text(encoding="utf-8")
        try:
            rmse_e, rmse_f = parse_valid_default_metrics(content)
        except ValueError as exc:
            raise ValueError(f"{exc} (file: {log_file})") from exc

        results.append(
            {
                "run_id": run["id"],
                "name": run["name"],
                "seed": run["seed"],
                "dir": run_dir,
                "rmse_e": rmse_e,
                "rmse_f": rmse_f,
            }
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
        return {"winner": winner, "results": results}

    model_copied = False
    for fname in sorted(os.listdir(winner["dir"])):
        if fname.endswith(".model"):
            src_model = winner["dir"] / fname
            dst_model = model_dir / fname
            stage_file(src_model, dst_model)
            log(f"Winning model saved in: {dst_model}")
            model_copied = True

    if not model_copied:
        log("WARNING: No .model file found in winner folder!", "WARNING")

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

    summary_path = model_dir / summary_filename
    write_text_lf(summary_path, "\n".join(summary_lines) + "\n")
    log(f"Summary report saved in: {summary_path}")

    return {"winner": winner, "results": results, "summary_path": summary_path}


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
        for run in runs:
            log_path = training_dir / f"run_seed_{run['seed']}" / log_filename
            if not log_path.exists():
                missing.append(log_path)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 7: METRICS EVALUATION AND MODEL SELECTION ===")
        blk_cfg = self.get_block_config(ctx)
        model_dir = ensure_dir(ctx.work_dir)
        training_dir = self._resolve_training_dir(ctx)
        log_filename = self._resolve_log_filename(ctx)
        summary_filename = str(blk_cfg.get("summary_file", "model_selection_summary.txt"))
        runs = ctx.config.get("blocks", {}).get("mace_training", {}).get("runs", [])

        outcome = evaluate_and_select_model(
            runs=runs,
            training_dir=training_dir,
            model_dir=model_dir,
            log_filename=log_filename,
            summary_filename=summary_filename,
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
