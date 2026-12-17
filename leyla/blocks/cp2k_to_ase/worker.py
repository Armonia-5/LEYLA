"""Worker script for natural-ordered CP2K -> ASE conversion, property renaming, and merging."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from leyla.blocks.cp2k_to_ase.outlier_filter import run_outlier_filter
from leyla.core.config import load_config
from leyla.core.utils import natural_sort_key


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
                or item == cp2k_output_name
                or item == "output"
                or item.startswith("cp2k.")
            )
            if item not in files_to_keep and item not in extra_keep and not is_cp2k_data:
                try:
                    os.remove(full_path)
                except Exception as exc:
                    print(f"    Warning: Unable to remove {item}: {exc}")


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
) -> Path:
    """Convert root and run_* CP2K subdirectories in natural order and merge into final_output_name."""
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

    if converter is None:
        from leyla.blocks.cp2k_to_ase.conversion import convert_cp2k_dir

        def _default_converter(dpath: Path, out_name: str) -> Path:
            return convert_cp2k_dir(dpath, cp2k_output_name=out_name, output_extxyz="all_data.extxyz")

        converter = _default_converter

    run_dirs = sorted(
        [d for d in os.listdir(wdir) if (wdir / d).is_dir() and d.startswith("run_")],
        key=natural_sort_key,
    )
    all_dirs = ["."] + run_dirs
    print(f"Detected directories in the correct order: {all_dirs}")
    print("---------------------------------------------------")

    valid_converted_count = 0

    for rel_dir in all_dirs:
        dpath = wdir if rel_dir == "." else (wdir / rel_dir)
        print(f">>> Processing directory: {rel_dir}")

        has_all_outputs, _ = check_cp2k_outputs(dpath, inp_file=inp_file)
        if not has_all_outputs:
            print(
                f"    [WARNING] Simulation incomplete or missing output files "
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

    print(f"Total directories successfully converted: {valid_converted_count}/{len(all_dirs)}")

    final_output_path = wdir / final_output_name
    print(f"Merging all_data.extxyz files into {final_output_name}...")
    if final_output_path.exists():
        os.remove(final_output_path)

    with open(final_output_path, "wb") as outfile:
        for rel_dir in all_dirs:
            dpath = wdir if rel_dir == "." else (wdir / rel_dir)
            extxyz_path = dpath / "all_data.extxyz"
            if extxyz_path.exists():
                with open(extxyz_path, "rb") as infile:
                    shutil.copyfileobj(infile, outfile)

    print(f"Merging completed. The final merged file is: {final_output_name}")

    print("---------------------------------------------------")
    print("Deleting remaining 'CP' directories...")
    for rel_dir in all_dirs:
        dpath = wdir if rel_dir == "." else (wdir / rel_dir)
        cp_path = dpath / "CP"
        if cp_path.exists() and cp_path.is_dir():
            try:
                shutil.rmtree(cp_path)
                print(f"    Removed CP directory from: {rel_dir}")
            except Exception as exc:
                print(f"    Error removing {cp_path}: {exc}")

    print("---------------------------------------------------")
    if outlier_filter_cfg and outlier_filter_cfg.get("enabled"):
        print("Running optional outlier filter on merged dataset...")
        run_outlier_filter(
            extxyz_path=final_output_path,
            work_dir=wdir,
            filter_cfg=outlier_filter_cfg,
            fallback_e0s=fallback_e0s,
        )
        print("---------------------------------------------------")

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

    process_cp2k_directories(
        work_dir=".",
        final_output_name=blk_cfg["final_output_name"],
        files_to_keep=blk_cfg.get("files_to_keep", []),
        cp2k_output_name=blk_cfg.get("cp2k_output_name", "output"),
        inp_file=inp_file,
        config_filename=os.path.basename(args.config),
        outlier_filter_cfg=blk_cfg.get("outlier_filter"),
        fallback_e0s=fallback_e0s,
    )


if __name__ == "__main__":
    main()
