"""Read-only pre-flight validation (`leyla check`) for configuration, chemistry, and inputs."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import yaml

from leyla.blocks.cp2k_to_ase.outlier_filter import Z_TO_SYMBOL, parse_e0s
from leyla.blocks.model_export.worker import resolve_atomic_numbers
from leyla.core.colvar import parse_colvar_file
from leyla.core.config import ConfigError, load_config
from leyla.core.registry import ContractValidationError, get_default_registry
from leyla.core.utils import to_posix_path

_KIND_RE = re.compile(r"^\s*&KIND\s+([A-Za-z][a-z]?)\b", re.IGNORECASE | re.MULTILINE)
_PROJECT_RE = re.compile(r"^\s*PROJECT\s+(\S+)", re.IGNORECASE | re.MULTILINE)
_FIRST_SNAP_RE = re.compile(r"^\s*FIRST_SNAPSHOT\s+(\d+)", re.IGNORECASE | re.MULTILINE)
_LAST_SNAP_RE = re.compile(
    r"^\s*LAST_SNAPSHOT\s+(\d+|\{\{LAST_SNAPSHOT\}\})", re.IGNORECASE | re.MULTILINE
)
_TRAJ_FILE_RE = re.compile(r"^\s*TRAJ_FILE_NAME\s+(\S+)", re.IGNORECASE | re.MULTILINE)


@dataclass
class CheckIssue:
    """Single pre-flight check finding."""

    severity: str  # "ERROR" or "WARNING"
    category: str
    message: str
    block: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "block": self.block,
            "message": self.message,
        }


@dataclass
class CheckReport:
    """Aggregated read-only pre-flight report."""

    config_path: Path
    root_dir: Path
    blocks: list[str]
    issues: list[CheckIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[CheckIssue]:
        return [i for i in self.issues if i.severity == "ERROR"]

    @property
    def warnings(self) -> list[CheckIssue]:
        return [i for i in self.issues if i.severity == "WARNING"]

    def exit_code(self, strict: bool = False) -> int:
        if self.errors:
            return 1
        if strict and self.warnings:
            return 1
        return 0

    def to_dict(self, strict: bool = False) -> dict[str, Any]:
        return {
            "config_path": to_posix_path(self.config_path),
            "root_dir": to_posix_path(self.root_dir),
            "blocks": self.blocks,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "exit_code": self.exit_code(strict=strict),
            "issues": [i.to_dict() for i in self.issues],
        }


def _parse_atomic_numbers_to_symbols(raw_atomic: Any) -> set[str]:
    if raw_atomic is None:
        return set()
    data = raw_atomic
    if isinstance(raw_atomic, str):
        data = ast.literal_eval(raw_atomic.strip())
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"atomic_numbers must be a list or list string, got {type(data).__name__}.")
    symbols: set[str] = set()
    for z_raw in data:
        z = int(z_raw)
        if z not in Z_TO_SYMBOL:
            raise ValueError(f"Unknown atomic number {z} in atomic_numbers.")
        symbols.add(Z_TO_SYMBOL[z])
    return symbols


def _find_in_root_or_block(filename: str, root_dir: Path, block_dir: Path) -> Path | None:
    candidate = Path(filename)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    for base in (root_dir, block_dir):
        p = base / candidate
        if p.exists():
            return p
    return None


def _compare_element_sets(
    issues: list[CheckIssue],
    expected_set: set[str],
    target_set: set[str],
    target_label: str,
    block_name: str,
) -> None:
    missing = sorted(expected_set - target_set)
    extra = sorted(target_set - expected_set)
    if missing:
        issues.append(
            CheckIssue(
                severity="ERROR",
                category="chemistry",
                block=block_name,
                message=(
                    f"Element(s) {missing} from system.xyz_elements are missing in {target_label}."
                ),
            )
        )
    if extra:
        issues.append(
            CheckIssue(
                severity="WARNING",
                category="chemistry",
                block=block_name,
                message=(
                    f"Extra element(s) {extra} found in {target_label} not listed in system.xyz_elements."
                ),
            )
        )


def run_preflight_checks(
    config_path: str | Path,
    root_dir: str | Path,
    block_names: list[str] | None = None,
    from_block: str | None = None,
    to_block: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> CheckReport:
    """Run all read-only pre-flight checks and return a structured CheckReport."""
    cfg_path = Path(config_path).resolve()
    r_dir = Path(root_dir).resolve()
    registry = get_default_registry()
    issues: list[CheckIssue] = []

    # 1. Resolve target sequence and load/validate config
    resolved_blocks: list[str] = list(block_names or [])
    try:
        if block_names:
            resolved_blocks = list(block_names)
        elif start is not None or end is not None:
            start_idx = start if start is not None else 1
            end_idx = end if end is not None else len(registry.main_pipeline_names())
            resolved_blocks = registry.resolve_legacy_range(start_idx, end_idx)
        else:
            resolved_blocks = registry.resolve_range(from_block, to_block)
        registry.validate_sequence(resolved_blocks)
    except ContractValidationError as exc:
        issues.append(
            CheckIssue(severity="ERROR", category="contracts", message=str(exc))
        )

    try:
        cfg = load_config(cfg_path)
    except (FileNotFoundError, ConfigError, yaml.YAMLError, ValueError) as exc:
        issues.append(
            CheckIssue(severity="ERROR", category="config", message=f"Config load/validation failed: {exc}")
        )
        return CheckReport(
            config_path=cfg_path,
            root_dir=r_dir,
            blocks=resolved_blocks,
            issues=issues,
        )

    blocks_cfg = cfg.get("blocks", {})
    sys_cfg = cfg.get("system", {})
    xyz_elements = list(sys_cfg.get("xyz_elements") or [])
    sys_elem_set = set(xyz_elements)

    # Check 4c: NVRTC cache dir warning if inside $HOME
    nvrtc_dir = str(cfg.get("cluster", {}).get("nvrtc_cache_dir", ""))
    if any(tok in nvrtc_dir for tok in ("${HOME}", "$HOME", "~", "/home/")):
        issues.append(
            CheckIssue(
                severity="WARNING",
                category="cluster",
                message=(
                    f"cluster.nvrtc_cache_dir='{nvrtc_dir}' points inside $HOME; "
                    "on Leonardo consider moving it to $SCRATCH if $HOME quota is tight."
                ),
            )
        )

    # Check 2 (part A): soap_filter species & centers sanity
    if "soap_filter" in resolved_blocks and "soap_filter" in blocks_cfg:
        soap_cfg = blocks_cfg["soap_filter"]
        soap_dir = r_dir / soap_cfg.get("dirname", "03_SOAP")
        if sys_elem_set and "species" in soap_cfg:
            _compare_element_sets(
                issues,
                sys_elem_set,
                set(soap_cfg["species"]),
                "blocks.soap_filter.species",
                "soap_filter",
            )

        expected_n = sys_cfg.get("expected_n_atoms")
        centers = soap_cfg.get("centers")
        if expected_n is not None and centers is not None:
            bad_centers = [c for c in centers if not isinstance(c, int) or c < 0 or c >= int(expected_n)]
            if bad_centers:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="parameters",
                        block="soap_filter",
                        message=(
                            f"blocks.soap_filter.centers contains out-of-range indices {bad_centers} "
                            f"for expected_n_atoms={expected_n} (valid: 0..{int(expected_n) - 1})."
                        ),
                    )
                )

        # Check 5: training_data_file when not cold-start
        train_file = soap_cfg.get("training_data_file")
        new_file = soap_cfg.get("new_data_file")
        if train_file and new_file and train_file != new_file:
            if _find_in_root_or_block(str(train_file), r_dir, soap_dir) is None:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="inputs",
                        block="soap_filter",
                        message=(
                            f"Historical training_data_file '{train_file}' not found in "
                            f"{to_posix_path(r_dir)} or {to_posix_path(soap_dir)}."
                        ),
                    )
                )

    # Check 3B: colvar_fill when enabled
    fill_cfg = blocks_cfg.get("colvar_fill", {})
    fill_enabled = bool(fill_cfg.get("enabled", False))
    if "colvar_fill" in resolved_blocks and fill_enabled:
        fill_dir = r_dir / str(fill_cfg.get("dirname") or "03B_COLVAR_FILL")
        cf_name = str(fill_cfg.get("colvar_file", "COLVAR"))
        found_cf = _find_in_root_or_block(cf_name, r_dir, fill_dir)
        if found_cf is None:
            issues.append(
                CheckIssue(
                    severity="ERROR",
                    category="inputs",
                    block="colvar_fill",
                    message=(
                        f"colvar_fill.enabled=true requires COLVAR file '{cf_name}' in "
                        f"{to_posix_path(r_dir)} or {to_posix_path(fill_dir)}."
                    ),
                )
            )
        else:
            try:
                parse_colvar_file(found_cf, stride=int(fill_cfg.get("colvar_stride", 1)))
            except (OSError, ValueError) as exc:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="inputs",
                        block="colvar_fill",
                        message=f"Invalid/empty COLVAR file for colvar_fill: {exc}",
                    )
                )

    # Check 3 & Check 2 (CP2K &KIND): cp2k_reftraj .inp integrity
    if "cp2k_reftraj" in resolved_blocks and "cp2k_reftraj" in blocks_cfg:
        ref_cfg = blocks_cfg["cp2k_reftraj"]
        ref_dir = r_dir / ref_cfg.get("dirname", "04_REFTRAJ")
        if ref_cfg.get("max_frames_per_chunk") is not None:
            c_idx = resolved_blocks.index("cp2k_reftraj")
            if "soap_filter" in resolved_blocks[:c_idx] or (
                "colvar_fill" in resolved_blocks[:c_idx] and fill_enabled
            ):
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="parameters",
                        block="cp2k_reftraj",
                        message=(
                            "blocks.cp2k_reftraj.max_frames_per_chunk cannot be used when chaining after "
                            "soap_filter/colvar_fill. Use a fixed integer blocks.cp2k_reftraj.n_chunks instead."
                        ),
                    )
                )
        inp_name = ref_cfg.get("inp_file", "intermediate_reftraj.inp")
        inp_path = _find_in_root_or_block(str(inp_name), r_dir, ref_dir)
        if inp_path is None:
            issues.append(
                CheckIssue(
                    severity="ERROR",
                    category="cp2k_inp",
                    block="cp2k_reftraj",
                    message=(
                        f"CP2K input file '{inp_name}' not found in "
                        f"{to_posix_path(r_dir)} or {to_posix_path(ref_dir)}."
                    ),
                )
            )
        else:
            inp_text = inp_path.read_text(encoding="utf-8")
            if not _PROJECT_RE.search(inp_text):
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="cp2k_inp",
                        block="cp2k_reftraj",
                        message=f"Missing PROJECT directive in '{to_posix_path(inp_path)}'.",
                    )
                )
            if not _FIRST_SNAP_RE.search(inp_text):
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="cp2k_inp",
                        block="cp2k_reftraj",
                        message=f"Missing FIRST_SNAPSHOT directive in '{to_posix_path(inp_path)}'.",
                    )
                )
            if not _LAST_SNAP_RE.search(inp_text):
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="cp2k_inp",
                        block="cp2k_reftraj",
                        message=f"Missing LAST_SNAPSHOT directive in '{to_posix_path(inp_path)}'.",
                    )
                )
            traj_match = _TRAJ_FILE_RE.search(inp_text)
            cfg_traj = str(ref_cfg.get("traj_file", ""))
            if traj_match and cfg_traj and traj_match.group(1).strip("'\"") != cfg_traj:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="cp2k_inp",
                        block="cp2k_reftraj",
                        message=(
                            f"TRAJ_FILE_NAME='{traj_match.group(1)}' in '{inp_path.name}' "
                            f"does not match blocks.cp2k_reftraj.traj_file='{cfg_traj}'."
                        ),
                    )
                )

            kind_elems = set(_KIND_RE.findall(inp_text))
            if sys_elem_set and kind_elems:
                _compare_element_sets(
                    issues,
                    sys_elem_set,
                    kind_elems,
                    f"&KIND blocks in {inp_path.name}",
                    "cp2k_reftraj",
                )

    # Check 2 & 5: lammps_to_xyz external input
    if "lammps_to_xyz" in resolved_blocks and "lammps_to_xyz" in blocks_cfg:
        lmp_cfg = blocks_cfg["lammps_to_xyz"]
        lmp_dir = r_dir / lmp_cfg.get("dirname", "01_LAMMPS_TO_XYZ")
        in_file = lmp_cfg.get("input_file")
        if in_file and _find_in_root_or_block(str(in_file), r_dir, lmp_dir) is None:
            issues.append(
                CheckIssue(
                    severity="ERROR",
                    category="inputs",
                    block="lammps_to_xyz",
                    message=(
                        f"LAMMPS trajectory '{in_file}' not found in "
                        f"{to_posix_path(r_dir)} or {to_posix_path(lmp_dir)}."
                    ),
                )
            )

    # Check 5: mace_uncertainty models
    if "mace_uncertainty" in resolved_blocks and "mace_uncertainty" in blocks_cfg:
        munc_cfg = blocks_cfg["mace_uncertainty"]
        munc_dir = r_dir / munc_cfg.get("dirname", "02_MACE_CALCULATOR")
        for mfile in munc_cfg.get("models", []):
            if _find_in_root_or_block(str(mfile), r_dir, munc_dir) is None:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="inputs",
                        block="mace_uncertainty",
                        message=(
                            f"Committee model '{mfile}' not found in "
                            f"{to_posix_path(r_dir)} or {to_posix_path(munc_dir)}."
                        ),
                    )
                )

    # Check 2 (E0s) when cp2k_to_ase formation_energy_per_atom is enabled without mace_training
    need_e0s_for_filter = False
    if "cp2k_to_ase" in resolved_blocks and "cp2k_to_ase" in blocks_cfg:
        of_cfg = blocks_cfg["cp2k_to_ase"].get("outlier_filter", {})
        if of_cfg.get("enabled") and of_cfg.get("energy_mode") == "formation_energy_per_atom":
            need_e0s_for_filter = True
            if str(of_cfg.get("e0s_source", "auto")).strip().lower() != "auto":
                try:
                    e0_map = parse_e0s(of_cfg["e0s_source"])
                    e0_syms = {Z_TO_SYMBOL[z] for z in e0_map if z in Z_TO_SYMBOL}
                    if sys_elem_set:
                        _compare_element_sets(
                            issues,
                            sys_elem_set,
                            e0_syms,
                            "blocks.cp2k_to_ase.outlier_filter.e0s_source",
                            "cp2k_to_ase",
                        )
                except ValueError as exc:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="chemistry",
                            block="cp2k_to_ase",
                            message=str(exc),
                        )
                    )
                need_e0s_for_filter = False

    # Check 2, 4, 5: mace_training
    mace_in_seq = "mace_training" in resolved_blocks
    if (mace_in_seq or need_e0s_for_filter) and "mace_training" in blocks_cfg:
        mt_cfg = blocks_cfg["mace_training"]
        mt_dir = r_dir / mt_cfg.get("dirname", "06_MACE_TRAINING")
        common = mt_cfg.get("common_args", {})

        if mace_in_seq and sys_elem_set and "atomic_numbers" in common:
            try:
                at_syms = _parse_atomic_numbers_to_symbols(common["atomic_numbers"])
                _compare_element_sets(
                    issues,
                    sys_elem_set,
                    at_syms,
                    "blocks.mace_training.common_args.atomic_numbers",
                    "mace_training",
                )
            except ValueError as exc:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="chemistry",
                        block="mace_training",
                        message=str(exc),
                    )
                )

        if sys_elem_set and "E0s" in common:
            try:
                e0_map = parse_e0s(common["E0s"])
                e0_syms = {Z_TO_SYMBOL[z] for z in e0_map if z in Z_TO_SYMBOL}
                _compare_element_sets(
                    issues,
                    sys_elem_set,
                    e0_syms,
                    "blocks.mace_training.common_args.E0s",
                    "mace_training",
                )
            except ValueError as exc:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="chemistry",
                        block="mace_training",
                        message=str(exc),
                    )
                )

        if mace_in_seq:
            # Check duplicate id / name / seed in runs
            runs = mt_cfg.get("runs", [])
            seen_ids: set[Any] = set()
            seen_names: set[str] = set()
            seen_seeds: set[Any] = set()
            for run in runs:
                rid, rname, rseed = run.get("id"), run.get("name"), run.get("seed")
                if rid in seen_ids:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="parameters",
                            block="mace_training",
                            message=f"Duplicate run id '{rid}' in blocks.mace_training.runs.",
                        )
                    )
                seen_ids.add(rid)
                if rname in seen_names:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="parameters",
                            block="mace_training",
                            message=f"Duplicate run name '{rname}' in blocks.mace_training.runs.",
                        )
                    )
                seen_names.add(rname)
                if rseed in seen_seeds:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="parameters",
                            block="mace_training",
                            message=f"Duplicate seed '{rseed}' in blocks.mace_training.runs.",
                        )
                    )
                seen_seeds.add(rseed)

            # Check external MACE files
            for key in ("foundation_model", "pt_train_file"):
                fname = common.get(key)
                if fname and _find_in_root_or_block(str(fname), r_dir, mt_dir) is None:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="inputs",
                            block="mace_training",
                            message=(
                                f"Required MACE file '{key}={fname}' not found in "
                                f"{to_posix_path(r_dir)} or {to_posix_path(mt_dir)}."
                            ),
                        )
                    )

    # Check Step 8: model_export formats, explicit model paths, and Symmetrix atomic_numbers
    if "model_export" in resolved_blocks and "model_export" in blocks_cfg:
        me_cfg = blocks_cfg["model_export"]
        me_dir = r_dir / me_cfg.get("dirname", "08_MODEL_EXPORT")
        formats = [str(f).strip() for f in me_cfg.get("formats", [])]
        valid_formats = {"lammps_pt", "symmetrix", "turbomace"}
        if not formats or any(f not in valid_formats for f in formats):
            issues.append(
                CheckIssue(
                    severity="ERROR",
                    category="parameters",
                    block="model_export",
                    message=(
                        f"blocks.model_export.formats={formats!r} must be non-empty "
                        "and contain only 'lammps_pt', 'symmetrix', and/or 'turbomace'."
                    ),
                )
            )

        for entry in me_cfg.get("models", []):
            raw_path = str(entry.get("path", "")).strip()
            if raw_path and raw_path.lower() != "auto":
                if _find_in_root_or_block(raw_path, r_dir, me_dir) is None:
                    issues.append(
                        CheckIssue(
                            severity="ERROR",
                            category="inputs",
                            block="model_export",
                            message=(
                                f"Explicit model file '{raw_path}' for label '{entry.get('label')}' "
                                f"not found in {to_posix_path(r_dir)} or {to_posix_path(me_dir)}."
                            ),
                        )
                    )

        if "symmetrix" in formats:
            try:
                resolve_atomic_numbers(cfg)
            except ValueError as exc:
                issues.append(
                    CheckIssue(
                        severity="ERROR",
                        category="chemistry",
                        block="model_export",
                        message=str(exc),
                    )
                )

        if "turbomace" in formats:
            tm_cfg = me_cfg.get("turbomace", {})
            export_bin = str(tm_cfg.get("export_bin", "turbomace-export")).strip()
            raw_py = str(cfg.get("cluster", {}).get("python_bin", "auto")).strip()
            py_bin = sys.executable if raw_py.lower() == "auto" else raw_py

            tm_available = False
            try:
                if Path(py_bin).resolve() == Path(sys.executable).resolve():
                    tm_available = importlib.util.find_spec("turbomace") is not None
            except OSError:
                pass
            if not tm_available and export_bin:
                bin_candidate = Path(py_bin).parent / export_bin
                if bin_candidate.is_file() or Path(export_bin).is_file() or shutil.which(export_bin):
                    tm_available = True

            if not tm_available:
                issues.append(
                    CheckIssue(
                        severity="WARNING",
                        category="environment",
                        block="model_export",
                        message=(
                            f"TurboMACE export requested, but neither Python package 'turbomace' "
                            f"nor executable '{export_bin}' was found for python_bin='{py_bin}'. "
                            "Install via 'pip install \"turbomace[export,cuda12]\"'."
                        ),
                    )
                )

    return CheckReport(
        config_path=cfg_path,
        root_dir=r_dir,
        blocks=resolved_blocks,
        issues=issues,
    )


def format_check_report(report: CheckReport, strict: bool = False) -> str:
    """Format a CheckReport for human-readable CLI output."""
    lines = [
        "========================================================================",
        "LEYLA PRE-FLIGHT CHECK",
        "========================================================================",
        f"Config : {to_posix_path(report.config_path)}",
        f"Root   : {to_posix_path(report.root_dir)}",
        f"Blocks : {' -> '.join(report.blocks)}",
        "-" * 72,
    ]
    if not report.issues:
        lines.append("[OK] All pre-flight checks passed with 0 errors and 0 warnings.")
    else:
        for issue in report.issues:
            blk = f"[{issue.block}] " if issue.block else ""
            lines.append(f"[{issue.severity}] {blk}{issue.message}")
    lines.append("-" * 72)
    status = "PASS" if report.exit_code(strict=strict) == 0 else "FAIL"
    lines.append(
        f"Result : {status} ({len(report.errors)} error(s), {len(report.warnings)} warning(s))"
    )
    lines.append("========================================================================")
    return "\n".join(lines)
