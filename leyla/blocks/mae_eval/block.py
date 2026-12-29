"""Transversal block implementation: MAE/RMSE evaluation and QBC calibration."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import yaml

from leyla.blocks.base import BaseBlock, BlockContext, BlockResult
from leyla.blocks.cp2k_reftraj.block import Cp2kReftrajBlock
from leyla.blocks.cp2k_to_ase.block import Cp2kToAseBlock
from leyla.blocks.mae_eval.analysis import sample_disjoint_xyz, sanitize_label
from leyla.core.slurm import render_slurm_script, write_slurm_script
from leyla.core.utils import ensure_dir, find_file, log, to_posix_path, write_text_lf


_TRAJ_FILE_NAME_RE = re.compile(r"(?im)^\s*TRAJ_FILE_NAME\s+([^\s#!]+)")


def _extract_traj_file_name(inp_path: Path) -> str | None:
    """Extract TRAJ_FILE_NAME from a CP2K .inp file if present."""
    text = inp_path.read_text(encoding="utf-8")
    match = _TRAJ_FILE_NAME_RE.search(text)
    if not match:
        return None
    raw = match.group(1).strip().strip("'\"")
    return raw or None


class MaeEvalBlock(BaseBlock):
    """Evaluates MACE models (selected or external/foundation) on held-out test sets."""

    name = "mae_eval"
    category = "transversal"
    description = (
        "Evaluate MACE models on held-out test sets (MAE/RMSE, worst frames, conditional QBC)"
    )
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ("mae_report",)
    default_dirname = "MAE_EVAL"

    def _resolve_model_auto(self, ctx: BlockContext) -> Path:
        for source_map in (ctx.inputs, ctx.produced_artifacts):
            if "selected_model" in source_map:
                return Path(source_map["selected_model"])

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
            "Run model_selection first or set blocks.mae_eval.models[].path explicitly."
        )

    def _resolve_models_list(self, ctx: BlockContext, work_dir: Path) -> list[dict[str, Any]]:
        blk_cfg = self.get_block_config(ctx)
        eval_args = blk_cfg.get("eval_args", {})
        global_eval_energy = bool(eval_args.get("eval_energy", True))
        raw_models = blk_cfg.get("models", [])
        if not raw_models:
            raise ValueError("blocks.mae_eval.models must contain at least one model entry.")

        resolved_models: list[dict[str, Any]] = []
        seen_labels: set[str] = set()
        for entry in raw_models:
            raw_label = str(entry["label"])
            clean_label = sanitize_label(raw_label)
            if clean_label in seen_labels:
                raise ValueError(
                    f"Duplicate sanitized model label '{clean_label}' in blocks.mae_eval.models."
                )
            seen_labels.add(clean_label)

            raw_path = str(entry["path"]).strip()
            if raw_path.lower() == "auto":
                model_path = self._resolve_model_auto(ctx)
            else:
                model_path = find_file(raw_path, ctx.root_dir, ctx.src_dir)
                if not model_path.exists():
                    if ctx.dry_run:
                        log(
                            f"[DRY-RUN] [WARNING] Model file for '{clean_label}' not found: {model_path}",
                            "WARNING",
                        )
                    else:
                        raise FileNotFoundError(
                            f"Model file for '{clean_label}' not found: {model_path}"
                        )

            model_dir = ensure_dir(work_dir / clean_label)
            eval_xyz = model_dir / "eval.extxyz"
            resolved_models.append(
                {
                    "label": raw_label,
                    "sanitized_label": clean_label,
                    "path": to_posix_path(model_path),
                    "head": entry.get("head"),
                    "eval_energy": bool(entry.get("eval_energy", global_eval_energy)),
                    "model_dir": to_posix_path(model_dir),
                    "eval_xyz": to_posix_path(eval_xyz),
                }
            )
        return resolved_models

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        blk_cfg = self.get_block_config(ctx)
        ts_cfg = blk_cfg.get("test_set", {})
        mode = str(ts_cfg.get("mode", "existing")).strip()
        missing: list[Path] = []

        if mode == "existing":
            if "labeled_extxyz" in ctx.inputs:
                existing_p = Path(ctx.inputs["labeled_extxyz"])
            else:
                existing_p = find_file(
                    str(ts_cfg.get("existing_path", "05_XYZ_TO_ASE/all_data_active_learning.extxyz")),
                    ctx.root_dir,
                    ctx.src_dir,
                )
            if not existing_p.exists():
                missing.append(existing_p)
        else:
            src_traj = find_file(
                str(ts_cfg.get("source_traj", "01_LAMMPS_TO_XYZ/traj.xyz")),
                ctx.root_dir,
                ctx.src_dir,
            )
            if not src_traj.exists():
                missing.append(src_traj)
            inp_name = str(ts_cfg.get("cp2k_inp", "intermediate_reftraj.inp"))
            inp_path = find_file(inp_name, ctx.root_dir, ctx.src_dir)
            if not inp_path.exists():
                missing.append(inp_path)

        for entry in blk_cfg.get("models", []):
            raw_path = str(entry.get("path", "")).strip()
            if raw_path and raw_path.lower() != "auto":
                mpath = find_file(raw_path, ctx.root_dir, ctx.src_dir)
                if not mpath.exists():
                    missing.append(mpath)
        return missing

    def _run_generate_test_set(
        self,
        ctx: BlockContext,
        work_dir: Path,
        ts_cfg: dict[str, Any],
    ) -> tuple[Path, list[dict[str, str]], dict[str, Any]]:
        src_traj = find_file(
            str(ts_cfg.get("source_traj", "01_LAMMPS_TO_XYZ/traj.xyz")),
            ctx.root_dir,
            ctx.src_dir,
        )
        exclude_paths = [
            find_file(str(item), ctx.root_dir, ctx.src_dir)
            for item in ts_cfg.get("exclude_files", [])
        ]
        sampled_xyz = work_dir / "sampled_test_set.xyz"
        sample_meta: dict[str, Any] = {}

        if src_traj.exists():
            sample_meta = sample_disjoint_xyz(
                source_traj=src_traj,
                output_xyz=sampled_xyz,
                n_structures=int(ts_cfg.get("n_structures", 50)),
                exclude_files=exclude_paths,
                seed=int(ts_cfg.get("seed", 42)),
            )
            log(
                f"[mae_eval] Sampled {sample_meta['sampled_count']} disjoint test structures "
                f"(excluded={sample_meta['excluded_count']}, available={sample_meta['available_count']})."
            )
        elif ctx.dry_run:
            log(
                f"[DRY-RUN] [WARNING] source_traj not found yet ({src_traj}); "
                "proceeding with sub-block script generation.",
                "WARNING",
            )
        else:
            raise FileNotFoundError(
                f"source_traj for generate_test_set not found: {src_traj}"
            )

        submitted_jobs: list[dict[str, str]] = []

        # Reuse Cp2kReftrajBlock programmatically inside MAE_EVAL/01_test_reftraj
        reftraj_cfg = copy.deepcopy(ctx.config)
        reftraj_blocks = reftraj_cfg.setdefault("blocks", {})
        cp2k_ref_blk = reftraj_blocks.setdefault("cp2k_reftraj", {})
        inp_name = str(
            ts_cfg.get("cp2k_inp", cp2k_ref_blk.get("inp_file", "intermediate_reftraj.inp"))
        )
        cp2k_ref_blk["inp_file"] = inp_name
        inp_src = find_file(inp_name, ctx.root_dir, ctx.src_dir)
        inp_traj_name = _extract_traj_file_name(inp_src) if inp_src.exists() else None
        if inp_traj_name:
            cp2k_ref_blk["traj_file"] = inp_traj_name
        else:
            cp2k_ref_blk.setdefault("traj_file", "sampled_test_set.xyz")
        cp2k_ref_blk.setdefault("slurm", {"profile": "cpu_dcgp"})
        reftraj_cfg_path = work_dir / "_reftraj_subconfig.yaml"
        write_text_lf(reftraj_cfg_path, yaml.safe_dump(reftraj_cfg, sort_keys=False))

        reftraj_ctx = BlockContext(
            config=reftraj_cfg,
            root_dir=ctx.root_dir,
            work_dir=work_dir / "01_test_reftraj",
            config_path=reftraj_cfg_path,
            src_dir=ctx.src_dir,
            inputs={"traj_xyz": sampled_xyz},
            produced_artifacts=dict(ctx.produced_artifacts),
            dry_run=ctx.dry_run,
            slurm_runner=ctx.slurm_runner,
        )
        reftraj_res = Cp2kReftrajBlock().run(reftraj_ctx)
        submitted_jobs.extend(reftraj_res.submitted_jobs)

        # Reuse Cp2kToAseBlock programmatically inside MAE_EVAL/02_test_cp2k_to_ase
        conv_cfg = copy.deepcopy(ctx.config)
        conv_blocks = conv_cfg.setdefault("blocks", {})
        conv_blk = conv_blocks.setdefault("cp2k_to_ase", {})
        conv_blk.setdefault("cp2k_output_name", "output")
        conv_blk["final_output_name"] = "test_set_labeled.extxyz"
        conv_blk.setdefault("files_to_keep", [])
        conv_blk["outlier_filter"] = copy.deepcopy(ts_cfg.get("outlier_filter", {"enabled": False}))
        conv_blk.setdefault("slurm", {"profile": "cpu_dcgp"})
        conv_cfg_path = work_dir / "_cp2k_to_ase_subconfig.yaml"
        write_text_lf(conv_cfg_path, yaml.safe_dump(conv_cfg, sort_keys=False))

        conv_ctx = BlockContext(
            config=conv_cfg,
            root_dir=ctx.root_dir,
            work_dir=work_dir / "02_test_cp2k_to_ase",
            config_path=conv_cfg_path,
            src_dir=ctx.src_dir,
            inputs={"cp2k_outputs": reftraj_res.artifacts["cp2k_outputs"]},
            produced_artifacts={**ctx.produced_artifacts, **reftraj_res.artifacts},
            dry_run=ctx.dry_run,
            slurm_runner=ctx.slurm_runner,
        )
        conv_res = Cp2kToAseBlock().run(conv_ctx)
        submitted_jobs.extend(conv_res.submitted_jobs)

        return conv_res.artifacts["labeled_extxyz"], submitted_jobs, sample_meta

    def run(self, ctx: BlockContext) -> BlockResult:
        log("=== STARTING TRANSVERSAL BLOCK: MAE_EVAL ===")
        blk_cfg = self.get_block_config(ctx)
        slurm_cfg = self.get_slurm_config(ctx)
        work_dir = ensure_dir(ctx.work_dir)

        ts_cfg = blk_cfg.get("test_set", {})
        mode = str(ts_cfg.get("mode", "existing")).strip()
        eval_args = blk_cfg.get("eval_args", {})
        analysis_cfg = blk_cfg.get("analysis", {})

        submitted_jobs: list[dict[str, str]] = []
        sample_meta: dict[str, Any] = {}

        if mode == "existing":
            if "labeled_extxyz" in ctx.inputs:
                test_set_path = Path(ctx.inputs["labeled_extxyz"])
            else:
                test_set_path = find_file(
                    str(ts_cfg.get("existing_path", "05_XYZ_TO_ASE/all_data_active_learning.extxyz")),
                    ctx.root_dir,
                    ctx.src_dir,
                )
            if not test_set_path.exists():
                if ctx.dry_run:
                    log(
                        f"[DRY-RUN] [WARNING] Existing test_set not found yet ({test_set_path}); "
                        "generating mae_eval script anyway.",
                        "WARNING",
                    )
                else:
                    raise FileNotFoundError(
                        f"Existing test_set extxyz not found: {test_set_path}"
                    )
        elif mode == "generate_test_set":
            test_set_path, sub_jobs, sample_meta = self._run_generate_test_set(
                ctx, work_dir, ts_cfg
            )
            submitted_jobs.extend(sub_jobs)
        else:
            raise ValueError(f"Unsupported blocks.mae_eval.test_set.mode='{mode}'")

        models_manifest = self._resolve_models_list(ctx, work_dir)
        manifest = {
            "work_dir": to_posix_path(work_dir),
            "test_set_mode": mode,
            "test_set": to_posix_path(test_set_path),
            "python_bin": slurm_cfg["python_bin"],
            "eval_script": slurm_cfg["mace_eval_script"],
            "eval_args": eval_args,
            "analysis": analysis_cfg,
            "models": models_manifest,
        }
        manifest_path = work_dir / "mae_eval_manifest.json"
        write_text_lf(manifest_path, json.dumps(manifest, indent=2) + "\n")

        script_name = "mae_eval_myjob.sh"
        script_path = work_dir / script_name
        if not self.stage_custom_job_script_if_configured(ctx, slurm_cfg, script_path):
            python_bin = slurm_cfg["python_bin"]
            body = (
                f"{python_bin} -m leyla.blocks.mae_eval.worker "
                f"--manifest {to_posix_path(manifest_path)}"
            )
            extra_env = None
            if bool(eval_args.get("enable_cueq", False)):
                extra_env = {
                    "CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR": slurm_cfg["nvrtc_cache_dir"],
                    "CUEQUIVARIANCE_OPS_PARALLEL_COMPILE": "1",
                }
            script_content = render_slurm_script(slurm_cfg, body, extra_env=extra_env)
            write_slurm_script(script_path, script_content)

        job_id = ctx.slurm_runner.submit_job(script_name, work_dir, dry_run=ctx.dry_run)
        ctx.slurm_runner.wait_for_jobs({job_id: "Transversal - MAE Eval"}, dry_run=ctx.dry_run)
        submitted_jobs.append({"job_id": job_id, "script": script_name})

        summary_file = str(analysis_cfg.get("summary_file", "errors_summary.txt"))
        return BlockResult(
            block_name=self.name,
            work_dir=work_dir,
            artifacts={"mae_report": work_dir / summary_file},
            submitted_jobs=submitted_jobs,
            dry_run=ctx.dry_run,
            metadata={
                "test_set_mode": mode,
                "test_set": to_posix_path(test_set_path),
                "models": [m["sanitized_label"] for m in models_manifest],
                "sample_meta": sample_meta,
            },
            jobs_completed=not ctx.dry_run,
        )
