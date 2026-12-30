"""Standalone worker for model_export: converts MACE .model files to LAMMPS .pt and Symmetrix."""

from __future__ import annotations

import argparse
import ast
import importlib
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


_ALLOWED_TURBOMACE_OPS = frozenset(
    {
        "embed",
        "radial",
        "zbl",
        "conv",
        "linear",
        "elem_linear",
        "symcon",
        "add",
        "edge_sum",
        "node_div",
        "act",
        "energy",
    }
)


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return False


def resolve_turbomace_head(cfg: dict[str, Any], tm_cfg: dict[str, Any] | None = None) -> str | None:
    """Resolve TurboMACE head selection from turbomace config or mace_training multi-head settings."""
    if tm_cfg is None:
        tm_cfg = cfg.get("blocks", {}).get("model_export", {}).get("turbomace", {})

    raw_head = tm_cfg.get("head")
    if raw_head is False:
        return None
    if isinstance(raw_head, str):
        cleaned = raw_head.strip()
        return cleaned or None
    if raw_head is not None:
        raise ValueError(
            f"blocks.model_export.turbomace.head={raw_head!r} must be null, false, or a string."
        )

    mt_cfg = cfg.get("blocks", {}).get("mace_training", {})
    common_args = mt_cfg.get("common_args", {}) if isinstance(mt_cfg.get("common_args"), dict) else {}
    mh_flag = (
        mt_cfg.get("multiheads_finetuning")
        if "multiheads_finetuning" in mt_cfg
        else common_args.get("multiheads_finetuning", False)
    )
    if _is_truthy_flag(mh_flag):
        inherited_head = mt_cfg.get("head") or common_args.get("head") or "Default"
        return str(inherited_head).strip() or "Default"
    return None


def build_turbomace_command(
    export_bin: str,
    model_path: str | Path,
    output_path: str | Path,
    *,
    head: str | None = None,
    filter_elements: bool = True,
    atomic_numbers: Sequence[int] | None = None,
    merge_symcon: str | None = None,
    factor_symcon: bool = False,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct the fallback turbomace-export CLI invocation."""
    cmd = [
        str(export_bin),
        to_posix_path(model_path),
        "-o",
        to_posix_path(output_path),
    ]
    if head:
        cmd.extend(["--head", str(head)])
    if filter_elements and atomic_numbers:
        z_list = _validate_z_list(list(atomic_numbers), "atomic_numbers")
        cmd.extend(["--elements", *(str(z) for z in z_list)])
    if merge_symcon:
        cmd.extend(["--merge-symcon", str(merge_symcon)])
    if factor_symcon:
        cmd.append("--factor-symcon")
    for arg in extra_args:
        arg_str = str(arg).strip()
        if arg_str:
            cmd.append(arg_str)
    return cmd


def _resolve_turbomace_pass(
    module_candidates: tuple[str, ...],
    func_name: str,
) -> Any | None:
    """Resolve an optional TurboMACE optimization/filter pass across versions."""
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except (ModuleNotFoundError, ImportError):
            continue
        fn = getattr(mod, func_name, None)
        if callable(fn):
            return fn
    return None


def export_turbomace_model(
    model_path: str | Path,
    output_path: str | Path,
    *,
    head: str | bool | None = None,
    filter_elements: bool = True,
    atomic_numbers: Sequence[int] | None = None,
    merge_symcon: str | None = None,
    factor_symcon: bool = False,
    extra_args: Sequence[str] = (),
    export_bin: str = "turbomace-export",
) -> dict[str, Any]:
    """Export a MACE .model checkpoint to TurboMACE (.tmace) using the Python API workaround."""
    src_model = Path(model_path)
    dst_path = Path(output_path)
    if not src_model.exists():
        raise FileNotFoundError(f"MACE model file not found for TurboMACE export: {src_model}")

    if head is False or head is None:
        head_str: str | None = None
    else:
        head_str = str(head).strip() or None

    merge_mode = str(merge_symcon).strip() if merge_symcon is not None else None
    if merge_mode is not None and merge_mode not in ("exact", "fp64"):
        raise ValueError(
            f"Unsupported merge_symcon={merge_mode!r} (expected None, 'exact', or 'fp64')."
        )

    elements: list[int] | None = None
    if filter_elements:
        if atomic_numbers:
            elements = _validate_z_list(list(atomic_numbers), "atomic_numbers")
        else:
            log(
                "[model_export/turbomace] filter_elements=true but atomic_numbers "
                "could not be resolved; skipping element restriction.",
                "WARNING",
            )
    else:
        log("[INFO] [model_export/turbomace] filter_elements=false; keeping all model elements.")

    clean_extra = [str(a).strip() for a in extra_args if str(a).strip()]
    if clean_extra:
        if head_str is not None and elements is not None:
            raise ValueError(
                "Cannot use turbomace.extra_args CLI fallback for multi-head export with "
                "filter_elements=true because turbomace-export fails on mace_export.py "
                "(prog.meta['heads'] stays multi-head). Clear turbomace.extra_args to use "
                "the Python API workaround."
            )
        ensure_dir(dst_path.parent)
        cmd = build_turbomace_command(
            export_bin,
            src_model,
            dst_path,
            head=head_str,
            filter_elements=filter_elements,
            atomic_numbers=elements,
            merge_symcon=merge_mode,
            factor_symcon=bool(factor_symcon),
            extra_args=clean_extra,
        )
        log(f"[model_export] Running TurboMACE CLI fallback: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{export_bin} failed (returncode={proc.returncode}): {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if not dst_path.exists() or dst_path.stat().st_size == 0:
            raise RuntimeError(
                f"TurboMACE CLI reported success but output file is missing or empty: {dst_path}"
            )
        size_mb = dst_path.stat().st_size / (1024.0 * 1024.0)
        return {
            "format": "turbomace",
            "output_file": to_posix_path(dst_path),
            "produced_files": [to_posix_path(dst_path)],
            "size_mb": round(size_mb, 4),
            "status": "OK",
            "detail": f"cli=True, cmd={' '.join(cmd)}",
            "metadata": {
                "head": head_str,
                "elements": elements,
                "ops": None,
                "tensors": None,
                "merge_symcon": merge_mode,
                "factor_symcon": bool(factor_symcon),
                "turbomace_version": None,
                "applied_passes": [],
                "skipped_passes": [],
                "mode": "cli",
            },
        }

    # Python API path (lazy imports keep worker importable without turbomace installed)
    import turbomace as _tm_pkg
    from turbomace.export.checkpoint import export_model_file

    tm_version = str(getattr(_tm_pkg, "__version__", "unknown"))

    if head_str is not None:
        prog = export_model_file(str(src_model), head=head_str)
        if not isinstance(getattr(prog, "meta", None), dict):
            raise RuntimeError(
                f"TurboMACE export safety check failed: prog.meta is not a dict "
                f"(got {type(getattr(prog, 'meta', None)).__name__})."
            )
        if prog.meta.get("program_heads"):
            raise RuntimeError(
                f"TurboMACE export safety check failed for head='{head_str}': "
                f"prog.meta['program_heads'] is non-empty ({prog.meta.get('program_heads')!r})."
            )
        if prog.meta.get("head") != head_str:
            raise RuntimeError(
                f"TurboMACE export safety check failed: expected prog.meta['head']=={head_str!r}, "
                f"got {prog.meta.get('head')!r}."
            )
        extra_ops = sorted({op.op for op in prog.ops if op.op not in _ALLOWED_TURBOMACE_OPS})
        if extra_ops:
            log(
                f"[model_export/turbomace] Unexpected ops in exported program "
                f"for head='{head_str}': {extra_ops}",
                "WARNING",
            )
        # Workaround for mace_export.py (lines 282/996): prog.meta["heads"] stays multi-head
        # and blocks restrict_elements unless collapsed to the selected head.
        prog.meta["heads"] = [prog.meta["head"]]
    else:
        prog = export_model_file(str(src_model))

    # Apply optional passes in exact turbomace cli.py order (dual-version safe:
    # PyPI turbomace 0.1.1 lacks _symcon, _moments, and _single_element).
    applied_passes: list[str] = []
    skipped_passes: list[str] = []

    if merge_mode is not None:
        _tm_merge_symcon = _resolve_turbomace_pass(
            ("turbomace.export._symcon", "turbomace.export"),
            "merge_symcon",
        )
        if _tm_merge_symcon is not None:
            prog = _tm_merge_symcon(prog, mode=merge_mode)
            applied_passes.append(f"merge_symcon({merge_mode})")
        else:
            skipped_passes.append(f"merge_symcon({merge_mode})")
            log(
                f"[model_export/turbomace] Optional pass 'merge_symcon(mode={merge_mode})' "
                f"is not available in turbomace {tm_version}; skipping.",
                "WARNING",
            )

    if factor_symcon:
        _tm_factor_symcon = _resolve_turbomace_pass(
            ("turbomace.export._moments", "turbomace.export"),
            "factor_symcon",
        )
        if _tm_factor_symcon is not None:
            prog = _tm_factor_symcon(prog)
            applied_passes.append("factor_symcon")
        else:
            skipped_passes.append("factor_symcon")
            log(
                f"[model_export/turbomace] Optional pass 'factor_symcon' "
                f"is not available in turbomace {tm_version}; skipping.",
                "WARNING",
            )

    if elements is not None:
        _tm_restrict_elements = _resolve_turbomace_pass(
            ("turbomace.export._single_element", "turbomace.export"),
            "restrict_elements",
        )
        if _tm_restrict_elements is not None:
            prog = _tm_restrict_elements(prog, elements)
            applied_passes.append("restrict_elements")
        else:
            skipped_passes.append("restrict_elements")
            log(
                f"[model_export/turbomace] Optional pass 'restrict_elements' "
                f"is not available in turbomace {tm_version}; skipping element filtering "
                "and saving all model elements.",
                "WARNING",
            )

    ensure_dir(dst_path.parent)
    prog.save(str(dst_path))

    if not dst_path.exists() or dst_path.stat().st_size == 0:
        raise RuntimeError(
            f"TurboMACE export did not produce a non-empty output file: {dst_path}"
        )

    n_ops = len(getattr(prog, "ops", ()))
    n_tensors = len(getattr(prog, "tensors", ()))
    meta_dict = getattr(prog, "meta", {})
    out_elements = meta_dict.get("atomic_numbers") if isinstance(meta_dict, dict) else None
    size_mb = dst_path.stat().st_size / (1024.0 * 1024.0)

    log(
        f"[model_export/turbomace] Saved '{to_posix_path(dst_path)}' "
        f"(turbomace={tm_version}, head={head_str}, ops={n_ops}, tensors={n_tensors}, "
        f"atomic_numbers={out_elements}, applied={applied_passes}, skipped={skipped_passes})"
    )

    detail_parts = [
        f"turbomace={tm_version}",
        f"head={head_str}",
        f"ops={n_ops}",
        f"tensors={n_tensors}",
        f"elements={out_elements}",
        f"merge_symcon={merge_mode}",
        f"factor_symcon={bool(factor_symcon)}",
    ]
    if skipped_passes:
        detail_parts.append(f"skipped_passes={skipped_passes}")

    return {
        "format": "turbomace",
        "output_file": to_posix_path(dst_path),
        "produced_files": [to_posix_path(dst_path)],
        "size_mb": round(size_mb, 4),
        "status": "OK",
        "detail": ", ".join(detail_parts),
        "metadata": {
            "head": head_str,
            "elements": out_elements,
            "ops": n_ops,
            "tensors": n_tensors,
            "merge_symcon": merge_mode,
            "factor_symcon": bool(factor_symcon),
            "turbomace_version": tm_version,
            "applied_passes": applied_passes,
            "skipped_passes": skipped_passes,
            "mode": "python_api",
        },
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
    tm_cfg = manifest.get("turbomace", {})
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

        if "turbomace" in formats:
            tm_suffix = str(tm_cfg.get("output_suffix", ".tmace"))
            out_tmace = work_dir / f"{safe_label}{tm_suffix}"
            if "resolved_head" in tm_cfg:
                tm_head = tm_cfg.get("resolved_head")
            elif tm_cfg.get("head") is not None:
                tm_head = tm_cfg.get("head")
            else:
                tm_head = head
            try:
                res = export_turbomace_model(
                    model_path=model_path,
                    output_path=out_tmace,
                    head=tm_head,
                    filter_elements=bool(tm_cfg.get("filter_elements", True)),
                    atomic_numbers=tm_cfg.get("atomic_numbers"),
                    merge_symcon=tm_cfg.get("merge_symcon"),
                    factor_symcon=bool(tm_cfg.get("factor_symcon", False)),
                    extra_args=tm_cfg.get("extra_args", []),
                    export_bin=str(tm_cfg.get("export_bin", "turbomace-export")),
                )
                records.append({"label": label, "sanitized_label": safe_label, **res})
            except Exception as exc:  # pylint: disable=broad-except
                err_msg = f"[{label} / turbomace] {type(exc).__name__}: {exc}"
                errors.append(err_msg)
                records.append(
                    {
                        "label": label,
                        "sanitized_label": safe_label,
                        "format": "turbomace",
                        "output_file": to_posix_path(out_tmace),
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
