"""Standalone worker for model_export: converts MACE .model files to LAMMPS .pt and Symmetrix."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from leyla.blocks.cp2k_to_ase.outlier_filter import SYMBOL_TO_Z
from leyla.core.utils import ensure_dir, log, to_posix_path, write_text_lf


def sanitize_label(label: str) -> str:
    """Return a filesystem-safe model label."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(label).strip()).strip("_")
    return cleaned or "model"


def _validate_z_list(raw_items: Sequence[Any], source_name: str) -> list[int]:
    if not raw_items:
        raise ValueError(f"{source_name} must contain at least one atomic number.")
    result: list[int] = []
    for item in raw_items:
        if isinstance(item, bool) or not isinstance(item, int) or not (1 <= item <= 118):
            raise ValueError(
                f"Invalid atomic number {item!r} in {source_name} (expected integer in 1..118)."
            )
        result.append(int(item))
    return result


def resolve_atomic_numbers(cfg: dict[str, Any]) -> list[int]:
    """Resolve ordered atomic numbers for Symmetrix export from config, MACE common_args, or system."""
    sym_cfg = (
        cfg.get("blocks", {})
        .get("model_export", {})
        .get("symmetrix", {})
    )
    raw_an = sym_cfg.get("atomic_numbers", "auto")

    if raw_an is not None and not (isinstance(raw_an, str) and raw_an.strip().lower() == "auto"):
        if isinstance(raw_an, str):
            try:
                parsed = ast.literal_eval(raw_an.strip())
            except (ValueError, SyntaxError) as exc:
                raise ValueError(
                    f"Unable to parse blocks.model_export.symmetrix.atomic_numbers={raw_an!r}: {exc}"
                ) from exc
        else:
            parsed = raw_an
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(
                f"blocks.model_export.symmetrix.atomic_numbers must be 'auto' or a list of ints, got {raw_an!r}."
            )
        return _validate_z_list(parsed, "blocks.model_export.symmetrix.atomic_numbers")

    # 1) Prefer blocks.mace_training.common_args.atomic_numbers
    mace_an = (
        cfg.get("blocks", {})
        .get("mace_training", {})
        .get("common_args", {})
        .get("atomic_numbers")
    )
    if mace_an is not None:
        parsed_mace = mace_an
        if isinstance(mace_an, str):
            try:
                parsed_mace = ast.literal_eval(mace_an.strip())
            except (ValueError, SyntaxError) as exc:
                raise ValueError(
                    f"Unable to parse blocks.mace_training.common_args.atomic_numbers={mace_an!r}: {exc}"
                ) from exc
        if not isinstance(parsed_mace, (list, tuple)):
            raise ValueError(
                "blocks.mace_training.common_args.atomic_numbers must evaluate to a list of ints."
            )
        return _validate_z_list(parsed_mace, "blocks.mace_training.common_args.atomic_numbers")

    # 2) Fallback: derive sorted unique Z values from system.xyz_elements
    xyz_elements = cfg.get("system", {}).get("xyz_elements")
    if isinstance(xyz_elements, (list, tuple)) and xyz_elements:
        z_set: set[int] = set()
        for elem in xyz_elements:
            sym = str(elem).strip()
            if sym not in SYMBOL_TO_Z:
                raise ValueError(
                    f"Unknown chemical symbol '{sym}' in system.xyz_elements while resolving atomic_numbers."
                )
            z_set.add(SYMBOL_TO_Z[sym])
        return sorted(z_set)

    raise ValueError(
        "Cannot resolve atomic_numbers for Symmetrix export: set "
        "blocks.model_export.symmetrix.atomic_numbers, "
        "blocks.mace_training.common_args.atomic_numbers, or system.xyz_elements."
    )


def build_symmetrix_command(
    executable: str,
    model_path: str | Path,
    atomic_numbers: Sequence[int],
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct the symmetrix_extract_mace CLI invocation."""
    z_list = _validate_z_list(list(atomic_numbers), "atomic_numbers")
    cmd = [
        str(executable),
        "--model",
        to_posix_path(model_path),
        "--atomic-numbers",
        *(str(z) for z in z_list),
    ]
    for arg in extra_args:
        arg_str = str(arg).strip()
        if arg_str:
            cmd.append(arg_str)
    return cmd


def _has_cueq_modules(model: Any) -> bool:
    """Return True if a PyTorch/MACE model appears to contain cuEquivariance submodules."""
    modules_fn = getattr(model, "modules", None)
    if not callable(modules_fn):
        return False
    for mod in modules_fn():
        mod_type = type(mod)
        fqn = f"{getattr(mod_type, '__module__', '')}.{getattr(mod_type, '__name__', '')}".lower()
        if "cueq" in fqn or "cuequivariance" in fqn:
            return True
    return False


def export_lammps_pt(
    model_path: str | Path,
    output_pt: str | Path,
    *,
    head: str | None = None,
    convert_cueq_to_e3nn: bool = True,
    dtype: str = "float64",
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Convert a trained/foundation MACE .model checkpoint to a LAMMPS TorchScript .pt archive."""
    import torch
    from e3nn.util import jit
    from mace.calculators import LAMMPS_MACE

    src_model = Path(model_path)
    dst_pt = Path(output_pt)
    if not src_model.exists():
        raise FileNotFoundError(f"MACE model file not found for LAMMPS export: {src_model}")

    model = torch.load(str(src_model), map_location="cpu", weights_only=False)

    converted_cueq = False
    if convert_cueq_to_e3nn and _has_cueq_modules(model):
        from mace.cli.convert_cueq_e3nn import run as run_cueq_to_e3nn

        cuda_mod = getattr(torch, "cuda", None)
        has_cuda = bool(
            cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )
        conv_device = "cuda" if has_cuda else "cpu"
        try:
            model = run_cueq_to_e3nn(model, device=conv_device)
        except Exception:  # pylint: disable=broad-except
            if conv_device != "cpu":
                model = run_cueq_to_e3nn(model, device="cpu")
            else:
                raise
        converted_cueq = True

    model = model.to("cpu")
    dtype_clean = str(dtype).strip()
    if dtype_clean == "float64":
        model = model.double()
    elif dtype_clean == "float32":
        model = model.float()
    else:
        raise ValueError(f"Unsupported dtype='{dtype_clean}' (expected 'float64' or 'float32').")
    model.eval()

    heads = getattr(model, "heads", None)
    head_str = str(head).strip() if head is not None else ""
    if head_str and heads is not None and len(heads) > 1:
        wrapped = LAMMPS_MACE(model, head=head_str)
        head_used = head_str
    else:
        wrapped = LAMMPS_MACE(model)
        head_used = None

    compiled = jit.compile(wrapped)
    ensure_dir(dst_pt.parent)
    compiled.save(str(dst_pt))

    if verify_reload:
        _ = torch.jit.load(str(dst_pt), map_location="cpu")

    size_mb = (dst_pt.stat().st_size / (1024.0 * 1024.0)) if dst_pt.exists() else 0.0
    return {
        "format": "lammps_pt",
        "output_file": to_posix_path(dst_pt),
        "produced_files": [to_posix_path(dst_pt)],
        "size_mb": round(size_mb, 4),
        "status": "OK",
        "detail": (
            f"dtype={dtype_clean}, cueq_to_e3nn={converted_cueq}, "
            f"head={head_used}, verify_reload={verify_reload}"
        ),
    }


def export_symmetrix(
    model_path: str | Path,
    work_dir: str | Path,
    *,
    executable: str = "symmetrix_extract_mace",
    atomic_numbers: Sequence[int],
    extra_args: Sequence[str] = (),
    label: str | None = None,
) -> dict[str, Any]:
    """Run symmetrix_extract_mace inside a dedicated output directory and return metadata."""
    src_model = Path(model_path)
    base_dir = Path(work_dir)
    if label is not None and str(label).strip():
        out_dir = ensure_dir(base_dir / "symmetrix" / sanitize_label(label))
    else:
        out_dir = ensure_dir(base_dir)
    if not src_model.exists():
        raise FileNotFoundError(f"MACE model file not found for Symmetrix export: {src_model}")

    before = {
        p.name: p.stat().st_mtime_ns
        for p in out_dir.iterdir()
        if p.is_file()
    }
    cmd = build_symmetrix_command(executable, src_model, atomic_numbers, extra_args=extra_args)
    log(f"[model_export] Running Symmetrix export: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"symmetrix_extract_mace failed (returncode={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    after_files = sorted(
        p
        for p in out_dir.iterdir()
        if p.is_file()
        and (p.name not in before or p.stat().st_mtime_ns != before[p.name])
    )
    json_files = [p for p in after_files if p.suffix == ".json"]
    if json_files:
        primary_out = to_posix_path(json_files[0])
    elif after_files:
        primary_out = to_posix_path(after_files[0])
    else:
        primary_out = to_posix_path(out_dir)

    total_bytes = sum(p.stat().st_size for p in after_files if p.exists())
    size_mb = total_bytes / (1024.0 * 1024.0)
    return {
        "format": "symmetrix",
        "output_file": primary_out,
        "produced_files": [to_posix_path(p) for p in after_files],
        "size_mb": round(size_mb, 4),
        "status": "OK",
        "detail": f"cmd={' '.join(cmd)}",
    }


def _format_summary(records: list[dict[str, Any]]) -> str:
    header = f"{'Label':<22} {'Format':<12} {'Status':<8} {'Size [MB]':>10}  {'Output':<42} {'Detail'}"
    sep = "-" * max(len(header), 110)
    lines = [
        "# LEYLA Step 8 model_export Summary",
        sep,
        header,
        sep,
    ]
    for rec in records:
        size_str = f"{rec['size_mb']:.3f}" if rec.get("size_mb") is not None else "0.000"
        lines.append(
            f"{rec['label']:<22} {rec['format']:<12} {rec['status']:<8} "
            f"{size_str:>10}  {rec.get('output_file', '-'):<42} {rec.get('detail', '')}"
        )
    lines.append(sep)
    return "\n".join(lines) + "\n"


def run_worker_from_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Execute requested model exports from model_export_manifest.json and write summary."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"model_export manifest not found: {mpath}")

    with open(mpath, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    work_dir = ensure_dir(manifest["work_dir"])
    formats = [str(f) for f in manifest.get("formats", [])]
    lammps_cfg = manifest.get("lammps_pt", {})
    sym_cfg = manifest.get("symmetrix", {})
    summary_name = str(manifest.get("summary_file", "model_export_summary.txt"))

    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for entry in manifest["models"]:
        label = str(entry["label"])
        safe_label = str(entry.get("sanitized_label") or sanitize_label(label))
        model_path = Path(entry["path"])
        head = entry.get("head")

        if "lammps_pt" in formats:
            out_pt = work_dir / f"{safe_label}-lammps.pt"
            try:
                res = export_lammps_pt(
                    model_path=model_path,
                    output_pt=out_pt,
                    head=head,
                    convert_cueq_to_e3nn=bool(lammps_cfg.get("convert_cueq_to_e3nn", True)),
                    dtype=str(lammps_cfg.get("dtype", "float64")),
                    verify_reload=bool(lammps_cfg.get("verify_reload", True)),
                )
                records.append({"label": label, "sanitized_label": safe_label, **res})
            except Exception as exc:  # pylint: disable=broad-except
                err_msg = f"[{label} / lammps_pt] {type(exc).__name__}: {exc}"
                errors.append(err_msg)
                records.append(
                    {
                        "label": label,
                        "sanitized_label": safe_label,
                        "format": "lammps_pt",
                        "output_file": to_posix_path(out_pt),
                        "produced_files": [],
                        "size_mb": 0.0,
                        "status": "FAILED",
                        "detail": str(exc),
                    }
                )

        if "symmetrix" in formats:
            try:
                res = export_symmetrix(
                    model_path=model_path,
                    work_dir=work_dir,
                    executable=str(sym_cfg.get("executable", "symmetrix_extract_mace")),
                    atomic_numbers=sym_cfg.get("atomic_numbers", []),
                    extra_args=sym_cfg.get("extra_args", []),
                    label=safe_label,
                )
                records.append({"label": label, "sanitized_label": safe_label, **res})
            except Exception as exc:  # pylint: disable=broad-except
                err_msg = f"[{label} / symmetrix] {type(exc).__name__}: {exc}"
                errors.append(err_msg)
                records.append(
                    {
                        "label": label,
                        "sanitized_label": safe_label,
                        "format": "symmetrix",
                        "output_file": "-",
                        "produced_files": [],
                        "size_mb": 0.0,
                        "status": "FAILED",
                        "detail": str(exc),
                    }
                )

    summary_text = _format_summary(records)
    summary_path = work_dir / summary_name
    write_text_lf(summary_path, summary_text)
    log(f"Saved model_export summary to {summary_path}")

    payload = {
        "work_dir": to_posix_path(work_dir),
        "summary_file": to_posix_path(summary_path),
        "exports": records,
        "errors": errors,
    }
    write_text_lf(work_dir / "model_export_results.json", json.dumps(payload, indent=2) + "\n")

    if errors:
        raise RuntimeError("Model export failed:\n" + "\n".join(errors))
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for python -m leyla.blocks.model_export.worker."""
    parser = argparse.ArgumentParser(description="LEYLA model_export worker")
    parser.add_argument(
        "--manifest",
        default="model_export_manifest.json",
        help="Path to model_export_manifest.json",
    )
    args = parser.parse_args(argv)
    run_worker_from_manifest(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
