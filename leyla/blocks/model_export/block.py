"""Step 8 implementation: export MACE models to LAMMPS TorchScript (.pt) and Symmetrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.model_export.worker import (
    resolve_atomic_numbers,
    resolve_turbomace_head,
    sanitize_label,
)
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, to_posix_path, write_text_lf


class ModelExportBlock(BaseBlock):
    """Exports the selected (or explicit) MACE .model checkpoint(s) for LAMMPS and Symmetrix MD."""

    name = "model_export"
    category = "main"
    description = (
        "Export MACE model(s) to LAMMPS TorchScript (.pt), Symmetrix (.json), "
        "and/or TurboMACE (.tmace)"
    )
    requires = ("selected_model",)
    produces = ("exported_models",)
    default_dirname = "08_MODEL_EXPORT"

    def _resolve_model_auto(self, ctx: BlockContext) -> Path:
        for source_map in (ctx.inputs, ctx.produced_artifacts):
            if "selected_model" in source_map:
                candidate = Path(source_map["selected_model"])
                if candidate.is_file():
                    return candidate
                if candidate.is_dir():
                    found = sorted(p for p in candidate.glob("*.model") if p.is_file())
                    if found:
                        return found[0]
                if ctx.dry_run:
                    return candidate

        model_sel_dir_name = (
            ctx.config.get("blocks", {}).get("model_selection", {}).get("dirname", "MODEL")
        )
        model_dir = ctx.root_dir / model_sel_dir_name
        if model_dir.exists():
            candidates = sorted(p for p in model_dir.glob("*.model") if p.is_file())
            if candidates:
                return candidates[0]

        if ctx.dry_run:
            placeholder = model_dir / "selected_model.model"
            log(
                f"[DRY-RUN] [WARNING] No selected .model file found in {model_dir}; "
                f"using placeholder path {placeholder}.",
                "WARNING",
            )
            return placeholder
        raise FileNotFoundError(
            f"Automatic model resolution failed: no *.model found in {model_dir}. "
            "Run model_selection first or set blocks.model_export.models[].path explicitly."
        )

    def _resolve_models_list(self, ctx: BlockContext) -> list[dict[str, Any]]:
        blk_cfg = self.get_block_config(ctx)
        raw_models = blk_cfg.get("models", [])
        if not raw_models:
            raise ValueError("blocks.model_export.models must contain at least one model entry.")

        resolved_models: list[dict[str, Any]] = []
        seen_labels: set[str] = set()
        for entry in raw_models:
            raw_label = str(entry["label"])
            safe_label = sanitize_label(raw_label)
            if safe_label in seen_labels:
                raise ValueError(
                    f"Duplicate sanitized model label '{safe_label}' in blocks.model_export.models."
                )
            seen_labels.add(safe_label)

            raw_path = str(entry["path"]).strip()
            if raw_path.lower() == "auto":
                model_path = self._resolve_model_auto(ctx)
            else:
                model_path = find_file(raw_path, ctx.root_dir, ctx.src_dir)
                if not model_path.exists():
                    if ctx.dry_run:
                        log(
                            f"[DRY-RUN] [WARNING] Model file for '{safe_label}' not found: {model_path}",
                            "WARNING",
                        )
                    else:
                        raise FileNotFoundError(
                            f"Model file for '{safe_label}' not found: {model_path}"
                        )

            resolved_models.append(
                {
                    "label": raw_label,
                    "sanitized_label": safe_label,
                    "path": to_posix_path(model_path),
                    "head": entry.get("head"),
                }
            )
        return resolved_models

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        blk_cfg = self.get_block_config(ctx)
        missing: list[Path] = []
        model_sel_dir = ctx.root_dir / (
            ctx.config.get("blocks", {}).get("model_selection", {}).get("dirname", "MODEL")
        )
        for entry in blk_cfg.get("models", []):
            raw_path = str(entry.get("path", "")).strip()
            if raw_path.lower() == "auto":
                has_upstream = False
                for source_map in (ctx.inputs, ctx.produced_artifacts):
                    if "selected_model" in source_map and Path(source_map["selected_model"]).exists():
                        has_upstream = True
                        break
                if not has_upstream and model_sel_dir.exists():
                    if any(p.is_file() for p in model_sel_dir.glob("*.model")):
                        has_upstream = True
                if not has_upstream:
                    missing.append(model_sel_dir / "*.model")
            elif raw_path:
                mpath = find_file(raw_path, ctx.root_dir, ctx.src_dir)
                if not mpath.exists():
                    missing.append(mpath)
        return missing

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING STEP 8: MODEL EXPORT ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        formats = [str(f).strip() for f in blk_cfg.get("formats", [])]
        lammps_cfg = dict(blk_cfg.get("lammps_pt", {}))
        sym_cfg = dict(blk_cfg.get("symmetrix", {}))
        tm_cfg = dict(blk_cfg.get("turbomace", {}))

        if "symmetrix" in formats:
            atomic_numbers = resolve_atomic_numbers(ctx.config)
            sym_cfg["atomic_numbers"] = atomic_numbers

        if "turbomace" in formats:
            tm_cfg["resolved_head"] = resolve_turbomace_head(ctx.config, tm_cfg)
            if tm_cfg.get("filter_elements", True):
                try:
                    tm_cfg["atomic_numbers"] = resolve_atomic_numbers(ctx.config)
                except ValueError as exc:
                    log(
                        f"[WARNING] [model_export/turbomace] {exc} "
                        "Skipping element filtering for TurboMACE export.",
                        "WARNING",
                    )
                    tm_cfg["atomic_numbers"] = None
            else:
                tm_cfg["atomic_numbers"] = None

        models_manifest = self._resolve_models_list(ctx)
        manifest = {
            "work_dir": to_posix_path(work_dir),
            "formats": formats,
            "models": models_manifest,
            "lammps_pt": lammps_cfg,
            "symmetrix": sym_cfg,
            "turbomace": tm_cfg,
            "summary_file": str(blk_cfg.get("summary_file", "model_export_summary.txt")),
        }
        manifest_path = work_dir / "model_export_manifest.json"
        write_text_lf(manifest_path, json.dumps(manifest, indent=2) + "\n")

        script_name = "model_export_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            body_lines: list[str] = []
            if "turbomace" in formats:
                body_lines.extend(
                    [
                        "# Ensure libstdc++.so.6 from the loaded GCC satisfies GLIBCXX_3.4.29 for TurboMACE on Leonardo",
                        "if command -v g++ >/dev/null 2>&1; then",
                        '    _LEYLA_LIBSTDCPP="$(g++ -print-file-name=libstdc++.so.6)"',
                        '    if [ -f "$_LEYLA_LIBSTDCPP" ]; then',
                        '        export LD_PRELOAD="${_LEYLA_LIBSTDCPP}${LD_PRELOAD:+:$LD_PRELOAD}"',
                        "    fi",
                        "fi",
                        "",
                    ]
                )
            body_lines.append(
                f"{python_bin} -m leyla.blocks.model_export.worker "
                f"--manifest {to_posix_path(manifest_path)}"
            )
            script_content = render_slurm_script(slurm_cfg, "\n".join(body_lines))
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Step 8 - Model Export"}, dry_run=ctx.dry_run)

        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"exported_models": work_dir},
            submitted_jobs=[{"job_id": job_id, "script": script_name}],
            dry_run=ctx.dry_run,
            metadata={
                "formats": formats,
                "models": [m["sanitized_label"] for m in models_manifest],
                "atomic_numbers": sym_cfg.get("atomic_numbers"),
            },
            jobs_completed=not ctx.dry_run,
        )
