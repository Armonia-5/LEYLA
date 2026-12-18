"""Safe, whitelist-bounded $SCRATCH file cleaner (`leyla clean`) with downstream gates and audit log."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import shutil
from typing import Any, Sequence

from leyla.core.registry import get_default_registry
from leyla.core.state import _parse_model_selection_summary, record_clean_event, utc_now_iso
from leyla.core.utils import to_posix_path

CLEAN_REPORT_FILENAME = "leyla_clean_report.txt"
VALID_PROFILES: tuple[str, ...] = ("safe", "deep")

CLEAN_GROUP_ORDER: tuple[str, ...] = (
    "cp2k_wfn",
    "mae_wfn",
    "ase_links",
    "tmp_files",
    "mace_ckpt",
    "cp2k_raw",
    "mace_nonbest",
)

CLEAN_GROUP_SPECS: dict[str, dict[str, Any]] = {
    "cp2k_wfn": {
        "block": "cp2k_reftraj",
        "default_safe": True,
        "default_deep": True,
        "gate": "step5_dataset",
        "gate_desc": "Step 5 final extxyz exists & non-empty",
        "target_desc": "*-RESTART.wfn*, *.wfn.bak-*, *-1.restart*, *.bak-* in 04_REFTRAJ",
    },
    "mae_wfn": {
        "block": "mae_eval",
        "default_safe": True,
        "default_deep": True,
        "gate": "mae_done",
        "gate_desc": "MAE_EVAL test_set_labeled.extxyz or mae_eval_results.json exists",
        "target_desc": "*-RESTART.wfn*, *.wfn.bak-*, *-1.restart*, *.bak-* in MAE_EVAL/01_test_reftraj",
    },
    "ase_links": {
        "block": "cp2k_to_ase",
        "default_safe": True,
        "default_deep": True,
        "gate": "step5_dataset",
        "gate_desc": "Step 5 final extxyz exists & non-empty",
        "target_desc": "Staging symlinks inside 05_XYZ_TO_ASE (unlinks link only)",
    },
    "tmp_files": {
        "block": "all_blocks",
        "default_safe": True,
        "default_deep": True,
        "gate": "none",
        "gate_desc": "None",
        "target_desc": "*.tmp.* inside LEYLA block folders",
    },
    "mace_ckpt": {
        "block": "mace_training",
        "default_safe": False,
        "default_deep": True,
        "gate": "model_selected",
        "gate_desc": "MODEL/*.model exists",
        "target_desc": "checkpoints/ dirs and *_epoch-*.pt in 06_MACE_TRAINING",
    },
    "cp2k_raw": {
        "block": "cp2k_reftraj",
        "default_safe": False,
        "default_deep": True,
        "gate": "step5_dataset",
        "gate_desc": "Step 5 final extxyz exists & non-empty",
        "target_desc": "*-pos-1.xyz, *-frc-1.xyz, *-forces-1.xyz, output in 04_REFTRAJ",
    },
    "mace_nonbest": {
        "block": "mace_training",
        "default_safe": False,
        "default_deep": False,
        "gate": "model_selected",
        "gate_desc": "MODEL/*.model exists",
        "target_desc": "Non-winning seed *.model files in 06_MACE_TRAINING (opt-in)",
    },
}

_HARD_PROTECTED_EXACT_NAMES = frozenset(
    {
        "leyla_config.yaml",
        "leyla_state.json",
        CLEAN_REPORT_FILENAME,
        "errors_summary.txt",
        "chunks_manifest.json",
        "chunk_status.json",
        "skipped_frames.txt",
        "colvar_viz_results.json",
        "colvar_viz_summary.txt",
        "replot_colvar.py",
        "colvar_fill_results.json",
        "colvar_fill_summary.txt",
        "new_frames_soap.extxyz",
        "new_frames_colvar.extxyz",
        "new_frames_refine.extxyz",
        "cp2k_to_ase_source_summary.txt",
        "candidates_for_cp2k.xyz",
        "colvar_refine.mapping.txt",
        "colvar_refine_summary.txt",
        "colvar_refine_results.json",
    }
)
_HARD_PROTECTED_SUFFIXES: tuple[str, ...] = (
    ".inp",
    "_summary.txt",
    "_results.json",
    "_manifest.json",
)
_WFN_RESTART_PATTERNS: tuple[str, ...] = (
    "*-RESTART.wfn*",
    "*.wfn.bak-*",
    "*-1.restart*",
    "*.bak-*",
)
_CP2K_RAW_PATTERNS: tuple[str, ...] = (
    "*-pos-1.xyz",
    "*-frc-1.xyz",
    "*-forces-1.xyz",
)


def _format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def _is_within_dir(candidate: Path, base_dir: Path) -> bool:
    """Lexical boundary check without resolving external symlink targets."""
    cand_abs = os.path.abspath(str(candidate))
    base_abs = os.path.abspath(str(base_dir))
    try:
        return os.path.commonpath([cand_abs, base_abs]) == base_abs
    except ValueError:
        return False


def _resolve_block_dirs(cfg: dict[str, Any], root_dir: Path) -> dict[str, Path]:
    """Return strict whitelist map {block_name: block_path} inside root_dir."""
    registry = get_default_registry()
    blocks_cfg = cfg.get("blocks", {})
    result: dict[str, Path] = {}
    for blk in registry.list_blocks():
        blk_cfg = blocks_cfg.get(blk.name, {})
        dirname = str(blk_cfg.get("dirname") or blk.default_dirname)
        candidate = root_dir / dirname
        if _is_within_dir(candidate, root_dir):
            result[blk.name] = candidate
    return result


def is_hard_protected(
    path: Path,
    root_dir: Path,
    block_dirs: dict[str, Path],
    cfg: dict[str, Any],
) -> bool:
    """Return True if `path` is permanently protected against deletion under any flag."""
    name = path.name
    if name in _HARD_PROTECTED_EXACT_NAMES:
        return True
    if any(name.endswith(sfx) for sfx in _HARD_PROTECTED_SUFFIXES):
        return True

    # Never touch anything inside MODEL/ or 08_MODEL_EXPORT/
    for protected_blk in ("model_selection", "model_export"):
        p_dir = block_dirs.get(protected_blk)
        if p_dir is not None and _is_within_dir(path, p_dir):
            return True

    # Protect final dataset inside 05_XYZ_TO_ASE/
    ase_dir = block_dirs.get("cp2k_to_ase")
    if ase_dir is not None and path.parent == ase_dir:
        final_name = str(
            cfg.get("blocks", {})
            .get("cp2k_to_ase", {})
            .get("final_output_name", "all_data_active_learning.extxyz")
        )
        if name in (final_name, "all_data.extxyz"):
            return True

    # Protect 03B_COLVAR_FILL combined/added datasets, mappings, and reports
    fill_dir = block_dirs.get("colvar_fill")
    if fill_dir is not None and _is_within_dir(path, fill_dir):
        if ".tmp." in name:
            return False
        fill_cfg = cfg.get("blocks", {}).get("colvar_fill", {})
        comb_name = str(fill_cfg.get("out_combined_xyz", "combined_for_cp2k.xyz"))
        add_name = str(fill_cfg.get("out_added_xyz", "colvar_added.xyz"))
        add_stem = Path(add_name).stem
        if name in (
            comb_name,
            add_name,
            f"{add_stem}.pdb",
            "colvar_fill.mapping.txt",
            "colvar_fill_summary.txt",
            "colvar_fill_results.json",
        ):
            return True

    # Protect COLVAR_VIZ plots, .dat tables, replot_colvar.py, reports, and stratified test sets
    cv_dir = block_dirs.get("colvar_viz")
    if cv_dir is not None and _is_within_dir(path, cv_dir):
        if ".tmp." in name:
            return False
        if name.endswith(".png") or name.endswith(".dat") or name.startswith("cv_stratified_test."):
            return True
        st_name = str(
            cfg.get("blocks", {})
            .get("colvar_viz", {})
            .get("stratified_test", {})
            .get("out_filename", "cv_stratified_test.xyz")
        )
        st_stem = Path(st_name).stem
        if name in (st_name, f"{st_stem}.mapping.txt", f"{st_stem}.pdb"):
            return True

    # Protect REFINEMENTS/ round configs, candidates, reports, datasets, MODEL/, and 08_MODEL_EXPORT/
    ref_dir = block_dirs.get("colvar_refine")
    if ref_dir is not None and _is_within_dir(path, ref_dir):
        if ".tmp." in name:
            return False
        if name in (
            "leyla_config.yaml",
            "candidates_for_cp2k.xyz",
            "candidates_for_cp2k.pdb",
            "colvar_refine.mapping.txt",
            "colvar_refine_summary.txt",
            "colvar_refine_results.json",
        ):
            return True
        ms_dirname = str(cfg.get("blocks", {}).get("model_selection", {}).get("dirname") or "MODEL")
        me_dirname = str(cfg.get("blocks", {}).get("model_export", {}).get("dirname") or "08_MODEL_EXPORT")
        ase_dirname = str(cfg.get("blocks", {}).get("cp2k_to_ase", {}).get("dirname") or "05_XYZ_TO_ASE")
        final_name = str(
            cfg.get("blocks", {})
            .get("cp2k_to_ase", {})
            .get("final_output_name", "all_data_active_learning.extxyz")
        )
        rel_str = os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(ref_dir)))
        rel_parts = () if rel_str == "." else Path(rel_str).parts
        if len(rel_parts) >= 2 and rel_parts[1] in (ms_dirname, me_dirname):
            return True
        if len(rel_parts) == 3 and rel_parts[1] == ase_dirname and rel_parts[2] in (final_name, "all_data.extxyz"):
            return True

    return False


def _safe_lstat_size(path: Path) -> int:
    """Return st_size via os.lstat without following symlinks; 0 on OSError."""
    try:
        return int(os.lstat(path).st_size)
    except OSError:
        return 0


def _safe_file_nonempty(path: Path | None) -> bool:
    """Return True if path exists as a non-empty regular file without raising OSError."""
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _dir_size_bytes(dpath: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) recursively without following symlinks."""
    files = 0
    total = 0
    for cur_root, dirnames, filenames in os.walk(dpath, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(cur_root) / d).is_symlink()]
        for fn in filenames:
            fp = Path(cur_root) / fn
            if not fp.is_symlink():
                files += 1
                total += _safe_lstat_size(fp)
    return files, total


def _evaluate_gates(
    cfg: dict[str, Any],
    block_dirs: dict[str, Path],
) -> dict[str, dict[str, Any]]:
    """Evaluate downstream completion gates without altering disk state."""
    ase_dir = block_dirs.get("cp2k_to_ase")
    final_name = str(
        cfg.get("blocks", {})
        .get("cp2k_to_ase", {})
        .get("final_output_name", "all_data_active_learning.extxyz")
    )
    ase_final = (ase_dir / final_name) if ase_dir is not None else None
    step5_ok = _safe_file_nonempty(ase_final)

    mae_dir = block_dirs.get("mae_eval")
    mae_ok = False
    if mae_dir is not None and mae_dir.is_dir():
        test_lbl = mae_dir / "02_test_cp2k_to_ase" / "test_set_labeled.extxyz"
        res_json = mae_dir / "mae_eval_results.json"
        mae_ok = _safe_file_nonempty(test_lbl) or res_json.is_file()

    model_dir = block_dirs.get("model_selection")
    model_ok = bool(
        model_dir is not None
        and model_dir.is_dir()
        and any(p.is_file() for p in model_dir.glob("*.model"))
    )

    return {
        "none": {"passed": True, "reason": "No gate required"},
        "step5_dataset": {
            "passed": step5_ok,
            "reason": (
                f"Verified {to_posix_path(ase_final)}"
                if step5_ok and ase_final is not None
                else f"Missing/empty Step 5 dataset: {to_posix_path(ase_final) if ase_final else final_name}"
            ),
        },
        "mae_done": {
            "passed": mae_ok,
            "reason": (
                "Verified MAE_EVAL labeled test set / results"
                if mae_ok
                else "Missing MAE_EVAL test_set_labeled.extxyz and mae_eval_results.json"
            ),
        },
        "model_selected": {
            "passed": model_ok,
            "reason": (
                f"Verified selected .model in {to_posix_path(model_dir)}"
                if model_ok and model_dir is not None
                else f"Missing winning *.model in {to_posix_path(model_dir) if model_dir else 'MODEL'}"
            ),
        },
    }


def _scan_wfn_in_dir(
    target_dir: Path | None,
    root_dir: Path,
    block_dirs: dict[str, Path],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if target_dir is None or not target_dir.is_dir() or target_dir.is_symlink():
        return []
    items: list[dict[str, Any]] = []
    for cur_root, dirnames, filenames in os.walk(target_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(cur_root) / d).is_symlink())
        for fn in sorted(filenames):
            fp = Path(cur_root) / fn
            if fp.is_symlink() or is_hard_protected(fp, root_dir, block_dirs, cfg):
                continue
            if any(fnmatch.fnmatch(fn, pat) for pat in _WFN_RESTART_PATTERNS):
                items.append(
                    {"path": fp, "kind": "file", "file_count": 1, "bytes": _safe_lstat_size(fp)}
                )
    return items


def _scan_group_items(
    code: str,
    cfg: dict[str, Any],
    root_dir: Path,
    block_dirs: dict[str, Path],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if code == "cp2k_wfn":
        return _scan_wfn_in_dir(block_dirs.get("cp2k_reftraj"), root_dir, block_dirs, cfg)

    if code == "mae_wfn":
        mae_dir = block_dirs.get("mae_eval")
        sub = (mae_dir / "01_test_reftraj") if mae_dir is not None else None
        return _scan_wfn_in_dir(sub, root_dir, block_dirs, cfg)

    if code == "ase_links":
        ase_dir = block_dirs.get("cp2k_to_ase")
        if ase_dir is None or not ase_dir.is_dir() or ase_dir.is_symlink():
            return []
        for cur_root, dirnames, filenames in os.walk(ase_dir, followlinks=False):
            kept_dirs: list[str] = []
            for dn in sorted(dirnames):
                dp = Path(cur_root) / dn
                if dp.is_symlink():
                    if not is_hard_protected(dp, root_dir, block_dirs, cfg):
                        items.append({"path": dp, "kind": "symlink", "file_count": 1, "bytes": 0})
                else:
                    kept_dirs.append(dn)
            dirnames[:] = kept_dirs
            for fn in sorted(filenames):
                fp = Path(cur_root) / fn
                if fp.is_symlink() and not is_hard_protected(fp, root_dir, block_dirs, cfg):
                    items.append({"path": fp, "kind": "symlink", "file_count": 1, "bytes": 0})
        return items

    if code == "tmp_files":
        for blk_dir in sorted(block_dirs.values()):
            if not blk_dir.is_dir() or blk_dir.is_symlink():
                continue
            for cur_root, dirnames, filenames in os.walk(blk_dir, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if not (Path(cur_root) / d).is_symlink())
                for fn in sorted(filenames):
                    fp = Path(cur_root) / fn
                    if fp.is_symlink() or is_hard_protected(fp, root_dir, block_dirs, cfg):
                        continue
                    if ".tmp." in fn:
                        items.append(
                            {"path": fp, "kind": "file", "file_count": 1, "bytes": _safe_lstat_size(fp)}
                        )
        return items

    if code == "mace_ckpt":
        train_dir = block_dirs.get("mace_training")
        if train_dir is None or not train_dir.is_dir() or train_dir.is_symlink():
            return []
        for cur_root, dirnames, filenames in os.walk(train_dir, followlinks=False):
            kept_dirs: list[str] = []
            for dn in sorted(dirnames):
                dp = Path(cur_root) / dn
                if dp.is_symlink():
                    continue
                if dn == "checkpoints" and not is_hard_protected(dp, root_dir, block_dirs, cfg):
                    cnt, sz = _dir_size_bytes(dp)
                    items.append({"path": dp, "kind": "dir", "file_count": max(1, cnt), "bytes": sz})
                else:
                    kept_dirs.append(dn)
            dirnames[:] = kept_dirs
            for fn in sorted(filenames):
                fp = Path(cur_root) / fn
                if fp.is_symlink() or is_hard_protected(fp, root_dir, block_dirs, cfg):
                    continue
                if fnmatch.fnmatch(fn, "*_epoch-*.pt"):
                    items.append(
                        {"path": fp, "kind": "file", "file_count": 1, "bytes": _safe_lstat_size(fp)}
                    )
        return items

    if code == "cp2k_raw":
        ref_dir = block_dirs.get("cp2k_reftraj")
        if ref_dir is None or not ref_dir.is_dir() or ref_dir.is_symlink():
            return []
        for cur_root, dirnames, filenames in os.walk(ref_dir, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not (Path(cur_root) / d).is_symlink())
            for fn in sorted(filenames):
                fp = Path(cur_root) / fn
                if fp.is_symlink() or is_hard_protected(fp, root_dir, block_dirs, cfg):
                    continue
                if fn == "output" or any(fnmatch.fnmatch(fn, pat) for pat in _CP2K_RAW_PATTERNS):
                    items.append(
                        {"path": fp, "kind": "file", "file_count": 1, "bytes": _safe_lstat_size(fp)}
                    )
        return items

    if code == "mace_nonbest":
        train_dir = block_dirs.get("mace_training")
        model_dir = block_dirs.get("model_selection")
        if train_dir is None or not train_dir.is_dir() or train_dir.is_symlink():
            return []

        winner_names: set[str] = set()
        if model_dir is not None and model_dir.is_dir():
            winner_names = {p.name for p in model_dir.glob("*.model") if p.is_file()}
        summary_name = str(
            cfg.get("blocks", {})
            .get("model_selection", {})
            .get("summary_file", "model_selection_summary.txt")
        )
        summary_meta = (
            _parse_model_selection_summary(model_dir / summary_name)
            if model_dir is not None
            else {}
        )
        best_seed = summary_meta.get("best_seed")
        best_run_id = summary_meta.get("best_run_id")

        # Fail closed unless we know which model/seed won
        if not winner_names and best_seed is None:
            return []

        protected_seed_dirs: set[Path] = set()
        if best_seed is not None:
            protected_seed_dirs.add(train_dir / f"run_seed_{best_seed}")
        if best_run_id is not None:
            protected_seed_dirs.add(train_dir / f"run_{best_run_id}")

        for cur_root, dirnames, filenames in os.walk(train_dir, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not (Path(cur_root) / d).is_symlink())
            for fn in sorted(filenames):
                if not fn.endswith(".model"):
                    continue
                fp = Path(cur_root) / fn
                if fp.is_symlink() or is_hard_protected(fp, root_dir, block_dirs, cfg):
                    continue
                if fn in winner_names:
                    continue
                if any(_is_within_dir(fp, sdir) for sdir in protected_seed_dirs):
                    continue
                items.append(
                    {"path": fp, "kind": "file", "file_count": 1, "bytes": _safe_lstat_size(fp)}
                )
        return items

    return items


def validate_clean_options(
    profile: str = "safe",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> None:
    """Validate clean profile and group codes, raising ValueError with valid choices."""
    if profile not in VALID_PROFILES:
        raise ValueError(
            f"Unknown clean profile '{profile}'. Valid profiles: {', '.join(VALID_PROFILES)}"
        )
    valid_codes = set(CLEAN_GROUP_ORDER)
    for flag_name, codes in (("--include", include), ("--exclude", exclude)):
        unknown = [c for c in codes if c not in valid_codes]
        if unknown:
            raise ValueError(
                f"Unknown clean group code(s) for {flag_name}: {', '.join(unknown)}. "
                f"Valid codes: {', '.join(CLEAN_GROUP_ORDER)}"
            )


def build_clean_plan(
    cfg: dict[str, Any],
    root_dir: str | Path,
    *,
    profile: str = "safe",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    ignore_gates: bool = False,
) -> dict[str, Any]:
    """Compute a read-only cleanup plan across whitelisted LEYLA block directories."""
    validate_clean_options(profile=profile, include=include, exclude=exclude)

    r_dir = Path(root_dir).resolve()
    block_dirs = _resolve_block_dirs(cfg, r_dir)
    gates = _evaluate_gates(cfg, block_dirs)
    include_set = set(include)
    exclude_set = set(exclude)

    groups_out: list[dict[str, Any]] = []
    tot_del_files = 0
    tot_del_bytes = 0
    tot_keep_files = 0
    tot_keep_bytes = 0
    tot_blk_files = 0
    tot_blk_bytes = 0

    for code in CLEAN_GROUP_ORDER:
        spec = CLEAN_GROUP_SPECS[code]
        default_del = spec["default_safe"] if profile == "safe" else spec["default_deep"]
        if code in exclude_set:
            wanted = False
        elif code in include_set:
            wanted = True
        else:
            wanted = bool(default_del)

        gate_info = gates[spec["gate"]]
        gate_passed = bool(gate_info["passed"])

        if not wanted:
            action = "KEEP"
        elif gate_passed or ignore_gates:
            action = "DELETE"
        else:
            action = "BLOCKED_BY_GATE"

        raw_items = _scan_group_items(code, cfg, r_dir, block_dirs)
        file_count = sum(int(it["file_count"]) for it in raw_items)
        total_bytes = sum(int(it["bytes"]) for it in raw_items)

        if action == "DELETE":
            tot_del_files += file_count
            tot_del_bytes += total_bytes
        elif action == "BLOCKED_BY_GATE":
            tot_blk_files += file_count
            tot_blk_bytes += total_bytes
        else:
            tot_keep_files += file_count
            tot_keep_bytes += total_bytes

        groups_out.append(
            {
                "code": code,
                "action": action,
                "block": spec["block"],
                "target_desc": spec["target_desc"],
                "gate": spec["gate"],
                "gate_passed": gate_passed,
                "gate_reason": gate_info["reason"],
                "file_count": file_count,
                "bytes": total_bytes,
                "size_human": _format_bytes(total_bytes),
                "paths": [to_posix_path(it["path"]) for it in raw_items],
                "_items": raw_items,
            }
        )

    return {
        "root_dir": to_posix_path(r_dir),
        "profile": profile,
        "include": list(include),
        "exclude": list(exclude),
        "ignore_gates": bool(ignore_gates),
        "apply": False,
        "whitelisted_dirs": {k: to_posix_path(v) for k, v in block_dirs.items()},
        "groups": groups_out,
        "totals": {
            "delete_files": tot_del_files,
            "delete_bytes": tot_del_bytes,
            "delete_human": _format_bytes(tot_del_bytes),
            "keep_files": tot_keep_files,
            "keep_bytes": tot_keep_bytes,
            "blocked_files": tot_blk_files,
            "blocked_bytes": tot_blk_bytes,
        },
    }


def _append_audit_report(
    root_dir: Path,
    *,
    profile: str,
    include: Sequence[str],
    exclude: Sequence[str],
    ignore_gates: bool,
    executed_groups: list[dict[str, Any]],
    files_deleted: int,
    bytes_freed: int,
) -> Path:
    report_path = root_dir / CLEAN_REPORT_FILENAME
    now = utc_now_iso()
    lines = [
        f"[{now}] leyla clean --apply",
        f"  profile={profile} include={list(include)} exclude={list(exclude)} ignore_gates={ignore_gates}",
    ]
    for grp in executed_groups:
        lines.append(
            f"  - {grp['code']:<14} block={grp['block']:<16} deleted={grp['deleted_files']} "
            f"freed={_format_bytes(grp['freed_bytes'])}"
        )
    lines.append(f"  TOTAL DELETED: {files_deleted} file(s), FREED: {_format_bytes(bytes_freed)}")
    lines.append("-" * 72)
    payload = "\n".join(lines) + "\n"
    with open(report_path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    return report_path


def _strip_internal(plan: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(plan)
    cleaned["groups"] = [
        {k: v for k, v in g.items() if k != "_items"}
        for g in plan.get("groups", [])
    ]
    return cleaned


def execute_clean_plan(
    cfg: dict[str, Any],
    root_dir: str | Path,
    *,
    profile: str = "safe",
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    ignore_gates: bool = False,
    apply: bool = False,
) -> dict[str, Any]:
    """Build and optionally execute a safe cleanup plan over LEYLA block directories."""
    plan = build_clean_plan(
        cfg,
        root_dir,
        profile=profile,
        include=include,
        exclude=exclude,
        ignore_gates=ignore_gates,
    )
    r_dir = Path(root_dir).resolve()
    block_dirs = _resolve_block_dirs(cfg, r_dir)

    if not apply:
        return _strip_internal(plan)

    total_deleted = 0
    total_freed = 0
    executed_codes: list[str] = []
    executed_groups: list[dict[str, Any]] = []

    for grp in plan["groups"]:
        if grp["action"] != "DELETE":
            continue
        grp_deleted = 0
        grp_freed = 0
        for item in grp.get("_items", []):
            target = Path(item["path"])
            kind = item["kind"]
            if not _is_within_dir(target, r_dir):
                continue
            if is_hard_protected(target, r_dir, block_dirs, cfg):
                continue
            if kind == "symlink":
                if os.path.lexists(target) and target.is_symlink():
                    os.unlink(target)
                    grp_deleted += int(item["file_count"])
                    grp_freed += int(item["bytes"])
            elif kind == "dir":
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                    grp_deleted += int(item["file_count"])
                    grp_freed += int(item["bytes"])
            else:
                if target.is_file() and not target.is_symlink():
                    os.unlink(target)
                    grp_deleted += int(item["file_count"])
                    grp_freed += int(item["bytes"])

        if grp_deleted > 0:
            executed_codes.append(grp["code"])
            executed_groups.append(
                {
                    "code": grp["code"],
                    "block": grp["block"],
                    "deleted_files": grp_deleted,
                    "freed_bytes": grp_freed,
                }
            )
            total_deleted += grp_deleted
            total_freed += grp_freed

    audit_written = False
    state_updated = False
    if total_deleted > 0:
        _append_audit_report(
            r_dir,
            profile=profile,
            include=include,
            exclude=exclude,
            ignore_gates=ignore_gates,
            executed_groups=executed_groups,
            files_deleted=total_deleted,
            bytes_freed=total_freed,
        )
        audit_written = True
        state_updated = record_clean_event(
            r_dir,
            profile=profile,
            codes=executed_codes,
            files_deleted=total_deleted,
            bytes_freed=total_freed,
        )

    out = _strip_internal(plan)
    out["apply"] = True
    out["executed_codes"] = executed_codes
    out["files_deleted"] = total_deleted
    out["bytes_freed"] = total_freed
    out["freed_human"] = _format_bytes(total_freed)
    out["audit_report_written"] = audit_written
    out["state_updated"] = state_updated
    return out


def format_clean_report(report: dict[str, Any]) -> str:
    """Format a build_clean_plan / execute_clean_plan report into a compact readable table."""
    mode = "APPLY" if report.get("apply") else "DRY-RUN (no files deleted)"
    lines = [
        "==========================================================================================",
        f"LEYLA SAFE SCRATCH CLEAN | Mode: {mode} | Profile: {report['profile']} | Ignore gates: {report['ignore_gates']}",
        f"Root: {report['root_dir']}",
        "=" * 90,
        f"{'Code':<14}{'Action':<17}{'Block':<16}{'Files':>7}  {'Size':>10}  {'Gate'}",
        "-" * 90,
    ]
    for grp in report.get("groups", []):
        gate_txt = "PASS" if grp["gate_passed"] else "FAIL"
        lines.append(
            f"{grp['code']:<14}{grp['action']:<17}{grp['block']:<16}"
            f"{grp['file_count']:>7d}  {grp['size_human']:>10}  {gate_txt}"
        )
    lines.append("-" * 90)
    tot = report["totals"]
    lines.append(
        f"Delete candidates : {tot['delete_files']} file(s) ({tot['delete_human']}) | "
        f"Blocked by gate : {tot['blocked_files']} file(s)"
    )
    if report.get("apply"):
        lines.append(
            f"Executed          : {report.get('files_deleted', 0)} file(s) deleted, "
            f"{report.get('freed_human', '0 B')} freed."
        )
    else:
        lines.append("Re-run with `--apply` to execute DELETE groups above.")
    lines.append("==========================================================================================")
    return "\n".join(lines)
