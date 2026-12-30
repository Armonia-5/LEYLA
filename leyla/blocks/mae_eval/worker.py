"""Standalone worker for mae_eval: runs MACE eval_configs and statistical analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from leyla.blocks.mae_eval.analysis import run_mae_analysis
from leyla.core.utils import ensure_dir, log, to_posix_path, write_text_lf


def build_eval_command(
    python_bin: str,
    eval_script: str,
    configs: str | Path,
    model: str | Path,
    output: str | Path,
    *,
    default_dtype: str = "float64",
    device: str = "cuda",
    batch_size: int = 10,
    enable_cueq: bool = False,
    compute_stress: bool = False,
    head: str | None = None,
) -> list[str]:
    """Construct the MACE eval_configs.py CLI invocation, omitting empty optional flags."""
    cmd = [
        str(python_bin),
        to_posix_path(eval_script),
        "--configs",
        to_posix_path(configs),
        "--model",
        to_posix_path(model),
        "--output",
        to_posix_path(output),
        "--default_dtype",
        str(default_dtype),
        "--device",
        str(device),
        "--batch_size",
        str(int(batch_size)),
    ]
    if enable_cueq:
        cmd.append("--enable_cueq")
    if compute_stress:
        cmd.append("--compute_stress")
    if head is not None and str(head).strip():
        cmd.extend(["--head", str(head).strip()])
    return cmd


def run_worker_from_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Execute eval_configs.py for every configured model and aggregate MAE/RMSE/QBC reports."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"mae_eval manifest not found: {mpath}")

    with open(mpath, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    work_dir = ensure_dir(manifest["work_dir"])
    test_set = Path(manifest["test_set"])
    if not test_set.exists():
        raise FileNotFoundError(f"Test set extxyz not found for mae_eval: {test_set}")

    python_bin = str(manifest["python_bin"])
    eval_script = str(manifest["eval_script"])
    eval_args = manifest.get("eval_args", {})
    analysis_cfg = manifest.get("analysis", {})
    global_eval_energy = bool(eval_args.get("eval_energy", True))

    model_entries_for_analysis: list[dict[str, Any]] = []
    for entry in manifest["models"]:
        label = str(entry["label"])
        model_path = Path(entry["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file for '{label}' not found: {model_path}")

        model_dir = ensure_dir(entry["model_dir"])
        eval_xyz = Path(entry["eval_xyz"])
        cmd = build_eval_command(
            python_bin=python_bin,
            eval_script=eval_script,
            configs=test_set,
            model=model_path,
            output=eval_xyz,
            default_dtype=str(eval_args.get("default_dtype", "float64")),
            device=str(eval_args.get("device", "cuda")),
            batch_size=int(eval_args.get("batch_size", 10)),
            enable_cueq=bool(eval_args.get("enable_cueq", False)),
            compute_stress=bool(eval_args.get("compute_stress", False)),
            head=entry.get("head"),
        )
        log(f"[mae_eval] Evaluating model '{label}': {' '.join(cmd)}")
        subprocess.run(cmd, cwd=work_dir, check=True)

        model_entries_for_analysis.append(
            {
                "label": label,
                "model_dir": str(model_dir),
                "eval_xyz": str(eval_xyz),
                "eval_energy": bool(entry.get("eval_energy", global_eval_energy)),
            }
        )

    results = run_mae_analysis(
        model_eval_entries=model_entries_for_analysis,
        work_dir=work_dir,
        analysis_cfg=analysis_cfg,
        global_eval_energy=global_eval_energy,
    )
    results_json = work_dir / "mae_eval_results.json"
    write_text_lf(results_json, json.dumps(results, indent=2) + "\n")
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for python -m leyla.blocks.mae_eval.worker."""
    parser = argparse.ArgumentParser(description="LEYLA mae_eval worker")
    parser.add_argument(
        "--manifest",
        default="mae_eval_manifest.json",
        help="Path to mae_eval_manifest.json",
    )
    args = parser.parse_args(argv)
    run_worker_from_manifest(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
