"""Worker script for natural-ordered CP2K -> ASE conversion, metadata reattachment, and merging."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from leyla.blocks.cp2k_reftraj.chunking import load_chunks_manifest
from leyla.blocks.cp2k_to_ase.block import validate_chunks_completeness
from leyla.blocks.cp2k_to_ase.outlier_filter import _resolve_reference_dataset_path, run_outlier_filter
from leyla.core.colvar import parse_xyz_comment_kv
from leyla.core.config import load_config
from leyla.core.utils import natural_sort_key, write_text_lf

_FIRST_SNAP_RE = re.compile(r"^\s*FIRST_SNAPSHOT\s+(\d+)", re.IGNORECASE | re.MULTILINE)


def extract_project_name(dir_path: str | Path, inp_file: str | None = None) -> str | None:
    """Extract CP2K PROJECT name dynamically from the configured .inp file (or any *.inp)."""
    dpath = Path(dir_path)
    candidates: list[Path] = []
    if inp_file:
        candidates.append(dpath / inp_file)
    candidates.append(dpath / "intermediate_reftraj.inp")
    candidates.extend(sorted(dpath.glob("*.inp")))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        with open(candidate, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped.upper().startswith("PROJECT"):
                    parts = stripped.split()
                    if len(parts) >= 2:
                        return parts[1]
    return None


def extract_first_snapshot(dir_path: str | Path, inp_file: str | None = None) -> int:
    """Extract integer FIRST_SNAPSHOT from dir_path's .inp file (default 1)."""
    dpath = Path(dir_path)
    candidates: list[Path] = []
    if inp_file:
        candidates.append(dpath / inp_file)
    candidates.append(dpath / "intermediate_reftraj.inp")
    candidates.extend(sorted(dpath.glob("*.inp")))

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        text = candidate.read_text(encoding="utf-8", errors="replace")
        match = _FIRST_SNAP_RE.search(text)
        if match:
            return int(match.group(1))
    return 1


def count_ener_steps(dir_path: str | Path, inp_file: str | None = None) -> int:
    """Count completed energy rows in dir_path's *-1.ener file (treats empty/#-only header as 0)."""
    dpath = Path(dir_path)
    proj = extract_project_name(dpath, inp_file=inp_file)
    if proj:
        ener_path = dpath / f"{proj}-1.ener"
    else:
        eners = sorted(dpath.glob("*-1.ener"))
        ener_path = eners[0] if eners else (dpath / "missing.ener")

    if not ener_path.is_file():
        return 0
    lines = [
        ln for ln in ener_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
    ]
    if not lines:
        return 0
    if lines[0].lstrip().startswith("#"):
        return max(0, len(lines) - 1)
    return len(lines)


def check_cp2k_outputs(
    dir_path: str | Path,
    inp_file: str | None = None,
) -> tuple[bool, str | None]:
    """Verify that energy (.ener), position (-pos-1.xyz), and force files all exist in dir_path."""
    dpath = Path(dir_path)
    project_name = extract_project_name(dpath, inp_file=inp_file)

    if project_name:
        ener_file = dpath / f"{project_name}-1.ener"
        pos_file = dpath / f"{project_name}-pos-1.xyz"
        frc_file_1 = dpath / f"{project_name}-forces-frc-1.xyz"
        frc_file_2 = dpath / f"{project_name}-forces-1.xyz"
        has_frc = frc_file_1.exists() or frc_file_2.exists()
        ok = ener_file.exists() and pos_file.exists() and has_frc
        return ok, project_name

    # Fallback scan by extension when no .inp PROJECT header is available
    entries = os.listdir(dpath)
    ener_files = [f for f in entries if f.endswith(".ener")]
    pos_files = [f for f in entries if f.endswith("-pos-1.xyz")]
    frc_files = [f for f in entries if "forces" in f]
    ok = bool(ener_files and pos_files and frc_files)
    return ok, None


def rename_extxyz_properties(filepath: str | Path) -> None:
    """Rename extxyz header keys (`forces`->`REF_forces`, `energy`->`REF_energy`, `stress`->`REF_stress`, `virial`->`REF_virial`)."""
    fpath = Path(filepath)
    temp_filepath = fpath.with_name(fpath.name + ".tmp")
    with open(fpath, "r", encoding="utf-8") as infile, open(
        temp_filepath, "w", encoding="utf-8", newline="\n"
    ) as outfile:
        while True:
            n_line = infile.readline()
            if not n_line:
                break
            outfile.write(n_line)
            n_str = n_line.strip()
            if not n_str.isdigit():
                continue
            n_atoms = int(n_str)
            header = infile.readline()
            if not header:
                break
            new_header = re.sub(r"(?<![A-Za-z0-9_])forces(?=[=:])", "REF_forces", header)
            new_header = re.sub(r"(?<![A-Za-z0-9_])energy(?=[=:])", "REF_energy", new_header)
            new_header = re.sub(r"(?<![A-Za-z0-9_])stress(?=[=:])", "REF_stress", new_header)
            new_header = re.sub(r"(?<![A-Za-z0-9_])virial(?=[=:])", "REF_virial", new_header)
            outfile.write(new_header)
            for _ in range(n_atoms):
                atom_line = infile.readline()
                if not atom_line:
                    break
                outfile.write(atom_line)
    os.replace(temp_filepath, fpath)


def _upsert_extxyz_header_kv(header: str, key: str, value: str) -> str:
    stripped = header.rstrip("\r\n")
    pattern = re.compile(rf'(?<!\S){re.escape(key)}=(?:"[^"]*"|\'[^\']*\'|\S+)')
    replacement = f"{key}={value}"
    if pattern.search(stripped):
        return pattern.sub(replacement, stripped, count=1) + "\n"
    return (f"{stripped} {replacement}".strip()) + "\n"


def attach_frame_metadata_to_extxyz(
    extxyz_path: str | Path,
    first_snapshot: int,
    chunk_frames_by_snap: dict[int, dict[str, Any]],
) -> int:
    """Reattach exact orig_frame_index & uncertainty onto converted extxyz headers by local_snap."""
    fpath = Path(extxyz_path)
    if not fpath.is_file() or not chunk_frames_by_snap:
        return 0

    temp_path = fpath.with_name(fpath.name + ".meta.tmp")
    frame_idx = 0
    with open(fpath, "r", encoding="utf-8") as infile, open(
        temp_path, "w", encoding="utf-8", newline="\n"
    ) as outfile:
        while True:
            n_line = infile.readline()
            if not n_line:
                break
            outfile.write(n_line)
            n_str = n_line.strip()
            if not n_str.isdigit():
                continue
            n_atoms = int(n_str)
            header = infile.readline()
            if not header:
                break

            local_snap = int(first_snapshot) + frame_idx
            meta = chunk_frames_by_snap.get(local_snap)
            new_header = header
            if meta is not None:
                if meta.get("orig_frame_index") is not None:
                    new_header = _upsert_extxyz_header_kv(
                        new_header, "orig_frame_index", str(int(meta["orig_frame_index"]))
                    )
                if meta.get("uncertainty") is not None:
                    new_header = _upsert_extxyz_header_kv(
                        new_header, "uncertainty", f"{float(meta['uncertainty']):.8g}"
                    )
                if meta.get("selection_source") is not None:
                    new_header = _upsert_extxyz_header_kv(
                        new_header, "selection_source", str(meta["selection_source"])
                    )
                if meta.get("cv_space_id") is not None:
                    new_header = _upsert_extxyz_header_kv(
                        new_header, "cv_space_id", str(meta["cv_space_id"])
                    )
                for cv_key, cv_val in sorted((meta.get("cv_values") or {}).items()):
                    new_header = _upsert_extxyz_header_kv(
                        new_header, str(cv_key), f"{float(cv_val):.8f}"
                    )
            outfile.write(new_header)
            for _ in range(n_atoms):
                atom_line = infile.readline()
                if not atom_line:
                    break
                outfile.write(atom_line)
            frame_idx += 1

    os.replace(temp_path, fpath)
    return frame_idx


def _cleanup_directory(
    dpath: Path,
    files_to_keep: set[str],
    extra_keep: set[str],
    cp2k_output_name: str = "output",
) -> None:
    """Remove unnecessary local auxiliary files while never modifying symlinks or CP2K outputs."""
    for item in os.listdir(dpath):
        full_path = dpath / item
        if full_path.is_symlink():
            continue
        if full_path.is_file():
            is_cp2k_data = (
                item.endswith(".ener")
                or item.endswith(".xyz")
                or item.endswith(".stress")
                or item.endswith(".inp")
                or item == cp2k_output_name
                or item == "output"
                or item.startswith("cp2k.")
                or item in ("chunks_manifest.json", "chunk_status.json", "skipped_frames.txt")
            )
            if item not in files_to_keep and item not in extra_keep and not is_cp2k_data:
                try:
                    os.remove(full_path)
                except Exception as exc:
                    print(f"    Warning: Unable to remove {item}: {exc}")


def _stream_frames_by_source(extxyz_path: Path) -> list[tuple[str | None, list[str]]]:
    if not extxyz_path.is_file():
        return []
    frames: list[tuple[str | None, list[str]]] = []
    with open(extxyz_path, "r", encoding="utf-8", errors="replace") as handle:
        while True:
            n_line = handle.readline()
            if not n_line:
                break
            n_str = n_line.strip()
            if not n_str or not n_str.isdigit():
                continue
            n_atoms = int(n_str)
            header = handle.readline().rstrip("\r\n")
            atoms = [handle.readline().rstrip("\r\n") for _ in range(n_atoms)]
            kv = parse_xyz_comment_kv(header)
            src = str(kv["selection_source"]) if kv.get("selection_source") is not None else None
            frames.append((src, [n_str, header, *atoms]))
    return frames


def _resolve_fallback_reference_dataset(cfg: dict[str, Any], work_dir: Path) -> Path | None:
    """Find an existing fallback reference dataset from mace_training.train_file or soap_filter.training_data_file."""
    blocks = cfg.get("blocks", {})
    candidates: list[Any] = [
        blocks.get("mace_training", {}).get("common_args", {}).get("train_file"),
        blocks.get("soap_filter", {}).get("training_data_file"),
    ]
    roots = [work_dir.parent, work_dir]
    for raw in candidates:
        if not raw or not str(raw).strip():
            continue
        p = Path(str(raw).strip())
        if p.is_absolute() and p.is_file():
            return p
        for r in roots:
            cand = r / p
            if cand.is_file():
                return cand.resolve()
    return None


def _append_reference_dataset_atomically(
    final_output_path: Path,
    ref_path: Path,
) -> None:
    """Write `ref_path + final_output_path` atomically (LF) without modifying `ref_path`."""
    ref_text = ref_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    new_text = final_output_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    if ref_text and not ref_text.endswith("\n"):
        ref_text += "\n"
    if new_text and not new_text.endswith("\n"):
        new_text += "\n"
    tmp_path = final_output_path.with_name(final_output_path.name + ".merged_ref.tmp")
    write_text_lf(tmp_path, ref_text + new_text)
    tmp_path.replace(final_output_path)


def _write_source_split_outputs(
    *,
    final_output_path: Path,
    work_dir: Path,
    outlier_filter_cfg: dict[str, Any] | None,
) -> None:
    """When COLVAR-selected frames exist, write source-split extxyz files and source stats."""
    surviving = _stream_frames_by_source(final_output_path)
    rejected_name = str(
        (outlier_filter_cfg or {}).get("rejected_file", "rejected_outliers.extxyz")
    )
    rejected = _stream_frames_by_source(work_dir / rejected_name)

    has_colvar = any(src == "colvar" for src, _ in surviving) or any(
        src == "colvar" for src, _ in rejected
    )
    has_refine = any(src == "colvar_refine" for src, _ in surviving) or any(
        src == "colvar_refine" for src, _ in rejected
    )
    if not has_colvar and not has_refine:
        return

    soap_lines: list[str] = []
    colvar_lines: list[str] = []
    refine_lines: list[str] = []
    surv_soap = 0
    surv_colvar = 0
    surv_refine = 0
    for src, flines in surviving:
        if src == "colvar":
            colvar_lines.extend(flines)
            surv_colvar += 1
        elif src == "colvar_refine":
            refine_lines.extend(flines)
            surv_refine += 1
        elif src == "soap":
            soap_lines.extend(flines)
            surv_soap += 1

    rej_soap = sum(1 for src, _ in rejected if src == "soap")
    rej_colvar = sum(1 for src, _ in rejected if src == "colvar")
    rej_refine = sum(1 for src, _ in rejected if src == "colvar_refine")

    if has_colvar:
        write_text_lf(
            work_dir / "new_frames_soap.extxyz",
            "\n".join(soap_lines) + ("\n" if soap_lines else ""),
        )
        write_text_lf(
            work_dir / "new_frames_colvar.extxyz",
            "\n".join(colvar_lines) + ("\n" if colvar_lines else ""),
        )
    if has_refine:
        write_text_lf(
            work_dir / "new_frames_refine.extxyz",
            "\n".join(refine_lines) + ("\n" if refine_lines else ""),
        )

    lines = ["", "Source breakdown (selection_source):"]
    if has_colvar:
        lines.append(f"  soap   -> surviving={surv_soap}, rejected_outliers={rej_soap}")
        lines.append(f"  colvar -> surviving={surv_colvar}, rejected_outliers={rej_colvar}")
    if has_refine:
        lines.append(f"  colvar_refine -> surviving={surv_refine}, rejected_outliers={rej_refine}")
    lines.append("")
    breakdown_block = "\n".join(lines)
    if outlier_filter_cfg and outlier_filter_cfg.get("enabled"):
        summary_name = str(outlier_filter_cfg.get("summary_file", "outlier_filter_summary.txt"))
        summary_path = work_dir / summary_name
        if summary_path.is_file():
            existing = summary_path.read_text(encoding="utf-8", errors="replace").rstrip("\r\n")
            write_text_lf(summary_path, existing + breakdown_block)
            return

    write_text_lf(
        work_dir / "cp2k_to_ase_source_summary.txt",
        "LEYLA cp2k_to_ase - SOURCE SUMMARY\n" + breakdown_block.lstrip("\n"),
    )


def _collect_conversion_targets(
    wdir: Path,
    manifest: dict[str, Any] | None,
) -> list[tuple[str, Path, dict[int, dict[str, Any]] | None]]:
    """Build ordered list of (display_rel, dir_path, chunk_frames_by_snap)."""
    if manifest is None:
        run_dirs = sorted(
            [d for d in os.listdir(wdir) if (wdir / d).is_dir() and d.startswith("run_")],
            key=natural_sort_key,
        )
        all_dirs = ["."] + run_dirs
        return [
            (rel, wdir if rel == "." else (wdir / rel), None)
            for rel in all_dirs
        ]

    targets: list[tuple[str, Path, dict[int, dict[str, Any]] | None]] = []
    for ch in manifest.get("chunks", []):
        rel_chunk = str(ch.get("rel_dir", "."))
        c_dir = wdir if rel_chunk == "." else (wdir / rel_chunk)
        if not c_dir.is_dir():
            continue
        frames_by_snap = {
            int(f["local_snap"]): f
            for f in ch.get("frames", [])
            if "local_snap" in f
        }
        targets.append((rel_chunk, c_dir, frames_by_snap))
        sub_runs = sorted(
            [d for d in os.listdir(c_dir) if (c_dir / d).is_dir() and d.startswith("run_")],
            key=natural_sort_key,
        )
        for r_name in sub_runs:
            r_rel = r_name if rel_chunk == "." else f"{rel_chunk}/{r_name}"
            targets.append((r_rel, c_dir / r_name, frames_by_snap))
    return targets


def process_cp2k_directories(
    work_dir: str | Path,
    final_output_name: str,
    files_to_keep: Iterable[str],
    cp2k_output_name: str = "output",
    inp_file: str | None = None,
    config_filename: str = "leyla_config.yaml",
    converter: Callable[[Path, str], Path] | None = None,
    outlier_filter_cfg: dict[str, Any] | None = None,
    fallback_e0s: Any = None,
    allow_partial_chunks: bool = False,
    root_dir: str | Path | None = None,
    fallback_reference_file: str | Path | None = None,
) -> Path:
    """Convert root/chunk_* and run_* CP2K subdirectories in order, attach metadata, and merge."""
    wdir = Path(work_dir)
    keep_set = set(files_to_keep)
    extra_keep = {
        os.path.basename(__file__),
        "conversion.py",
        config_filename,
        final_output_name,
    }
    if inp_file:
        extra_keep.add(inp_file)

    manifest = load_chunks_manifest(wdir)
    if manifest is not None:
        validate_chunks_completeness(wdir, allow_partial_chunks=allow_partial_chunks)

    if converter is None:
        from leyla.blocks.cp2k_to_ase.conversion import convert_cp2k_dir

        def _default_converter(dpath: Path, out_name: str) -> Path:
            return convert_cp2k_dir(dpath, cp2k_output_name=out_name, output_extxyz="all_data.extxyz")

        converter = _default_converter

    targets = _collect_conversion_targets(wdir, manifest)
    print(f"Detected directories in the correct order: {[t[0] for t in targets]}")
    print("---------------------------------------------------")

    valid_converted_count = 0

    for rel_dir, dpath, frames_by_snap in targets:
        print(f">>> Processing directory: {rel_dir}")

        has_all_outputs, _ = check_cp2k_outputs(dpath, inp_file=inp_file)
        ener_steps = count_ener_steps(dpath, inp_file=inp_file)
        if not has_all_outputs or ener_steps == 0:
            print(
                f"    [WARNING] Simulation incomplete, empty (steps={ener_steps}), or missing output files "
                f"(energy, positions, or forces) in '{rel_dir}'. Directory skipped."
            )
            continue

        print("    Cleaning up unnecessary files...")
        _cleanup_directory(dpath, keep_set, extra_keep, cp2k_output_name=cp2k_output_name)

        print("    Executing conversion script...")
        try:
            extxyz_path = Path(converter(dpath, cp2k_output_name))
        except Exception as exc:
            print(f"    Error during conversion in {rel_dir}: {exc}. Directory skipped.")
            continue

        if extxyz_path.exists():
            print("    Updating keys to REF_forces and REF_energy...")
            rename_extxyz_properties(extxyz_path)
            if frames_by_snap:
                first_snap = extract_first_snapshot(dpath, inp_file=inp_file)
                attached = attach_frame_metadata_to_extxyz(extxyz_path, first_snap, frames_by_snap)
                print(
                    f"    Reattached orig_frame_index/uncertainty metadata "
                    f"(first_snapshot={first_snap}, frames={attached})."
                )
            valid_converted_count += 1
        else:
            print(f"    Warning: {extxyz_path} not found in {rel_dir}")

        print("    Done.")

    print("---------------------------------------------------")

    if valid_converted_count == 0:
        raise RuntimeError(
            "CRITICAL ERROR: No CP2K simulation converged in any directory! "
            "Unable to generate output file for Active Learning."
        )

    print(f"Total directories successfully converted: {valid_converted_count}/{len(targets)}")

    final_output_path = wdir / final_output_name
    print(f"Merging all_data.extxyz files into {final_output_name}...")
    if final_output_path.exists():
        os.remove(final_output_path)

    with open(final_output_path, "wb") as outfile:
        for _, dpath, _ in targets:
            extxyz_path = dpath / "all_data.extxyz"
            if extxyz_path.exists():
                with open(extxyz_path, "rb") as infile:
                    shutil.copyfileobj(infile, outfile)

    print(f"Merging completed. The final merged file is: {final_output_name}")

    print("---------------------------------------------------")
    print("Deleting remaining 'CP' directories...")
    for rel_dir, dpath, _ in targets:
        cp_path = dpath / "CP"
        if cp_path.exists() and cp_path.is_dir():
            try:
                shutil.rmtree(cp_path)
                print(f"    Removed CP directory from: {rel_dir}")
            except Exception as exc:
                print(f"    Error removing {cp_path}: {exc}")

    print("---------------------------------------------------")
    resolved_ref_path: Path | None = None
    if outlier_filter_cfg and outlier_filter_cfg.get("enabled"):
        print("Running optional outlier filter on merged dataset...")
        filter_res = run_outlier_filter(
            extxyz_path=final_output_path,
            work_dir=wdir,
            filter_cfg=outlier_filter_cfg,
            fallback_e0s=fallback_e0s,
            root_dir=root_dir,
            fallback_reference_file=fallback_reference_file,
        )
        resolved_ref_path = filter_res.get("reference_dataset_file")
        print("---------------------------------------------------")

    _write_source_split_outputs(
        final_output_path=final_output_path,
        work_dir=wdir,
        outlier_filter_cfg=outlier_filter_cfg,
    )

    if outlier_filter_cfg and outlier_filter_cfg.get("append_reference_after_filter"):
        ref_to_append = resolved_ref_path
        if ref_to_append is None:
            ref_to_append = _resolve_reference_dataset_path(
                outlier_filter_cfg.get("reference_dataset_file"),
                fallback_reference_file,
                root_dir=Path(root_dir) if root_dir is not None else None,
                work_dir=wdir,
            )
        _append_reference_dataset_atomically(final_output_path, Path(ref_to_append))
        print(
            f"Unified dataset written (reference_pool + surviving new frames) -> {final_output_name}"
        )

    print("Process completed successfully!")
    return final_output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Step 05 - Data Conversion & Post-Processing")
    parser.add_argument(
        "--config",
        type=str,
        default="leyla_config.yaml",
        help="Path to the YAML configuration file",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    blk_cfg = cfg["blocks"]["cp2k_to_ase"]
    reftraj_cfg = cfg["blocks"].get("cp2k_reftraj", {})
    inp_file = blk_cfg.get("inp_file") or reftraj_cfg.get("inp_file")
    fallback_e0s = (
        cfg.get("blocks", {})
        .get("mace_training", {})
        .get("common_args", {})
        .get("E0s")
    )

    work_dir = Path(".").resolve()
    fallback_ref = _resolve_fallback_reference_dataset(cfg, work_dir)
    process_cp2k_directories(
        work_dir=work_dir,
        final_output_name=blk_cfg["final_output_name"],
        files_to_keep=blk_cfg.get("files_to_keep", []),
        cp2k_output_name=blk_cfg.get("cp2k_output_name", "output"),
        inp_file=inp_file,
        config_filename=os.path.basename(args.config),
        outlier_filter_cfg=blk_cfg.get("outlier_filter"),
        fallback_e0s=fallback_e0s,
        allow_partial_chunks=bool(blk_cfg.get("allow_partial_chunks", False)),
        root_dir=work_dir.parent,
        fallback_reference_file=fallback_ref,
    )


if __name__ == "__main__":
    main()
