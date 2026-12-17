"""Shared utilities for logging, file staging, XYZ frame counting, and POSIX formatting."""

from __future__ import annotations

import os
import re
import shutil
from datetime import datetime
from pathlib import Path


def print_banner() -> None:
    """Print the canonical LEYLA ASCII banner."""
    banner = r"""
                                  ██╗      ███████╗██╗   ██╗██╗       █████╗ 
                                  ██║      ██╔════╝╚██╗ ██╔╝██║      ██╔══██╗
                                  ██║      █████╗   ╚████╔╝ ██║      ███████║
                                  ██║      ██╔══╝    ╚██╔╝  ██║      ██╔══██╗
                                  ███████╗ ███████╗   ██║   ███████╗ ██║  ██║
                                  ╚══════╝ ╚══════╝   ╚═╝   ╚══════╝ ╚═╝  ╚═╝
                  ***********************************************************************************
                  *                                     LEYLA:                                      *
                  * LEYLA: data-Labelling Engine, energy-Yielding, and active-Learning Automation   *
                  *                                                                                 *
                  *                                Alessandro Morittu                               *
                  *                                     Linkedin                                    *
                  *             https://www.linkedin.com/in/alessandro-morittu-57758b3a6            *
                  *                                      GitHub                                     *
                  *                     https://github.com/Armonia-5/LEYLA.git                      *
                  ***********************************************************************************
"""
    print(banner)


def log(msg: str, level: str = "INFO") -> None:
    """Print a timestamped log line."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] [{level}] {msg}", flush=True)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory non-destructively (exist_ok=True) and return it as Path."""
    p = Path(path)
    os.makedirs(p, exist_ok=True)
    return p


def to_posix_path(path: str | Path) -> str:
    """Convert any local path representation to POSIX forward-slash format."""
    return str(path).replace("\\", "/")


def write_text_lf(path: str | Path, content: str) -> Path:
    """Write UTF-8 text forcing LF (\\n) line endings across Windows and Linux."""
    p = Path(path)
    ensure_dir(p.parent)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    with open(p, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(normalized)
    return p


def find_file(
    filename: str | Path,
    primary_dir: str | Path,
    fallback_dir: str | Path | None = None,
) -> Path:
    """Search for a file in primary_dir first, then fallback_dir; return Path."""
    candidate = Path(filename)
    if candidate.is_absolute() and candidate.exists():
        return candidate

    primary_path = Path(primary_dir) / candidate
    if primary_path.exists():
        return primary_path

    if fallback_dir is not None:
        fallback_path = Path(fallback_dir) / candidate
        if fallback_path.exists():
            return fallback_path

    return primary_path


def stage_file(src: str | Path, dst: str | Path) -> Path:
    """Copy a file or directory non-destructively without deleting existing target trees."""
    src_path = Path(src)
    dst_path = Path(dst)

    if not src_path.exists():
        raise FileNotFoundError(f"Source path not found: {src_path}")

    if dst_path.exists():
        try:
            if src_path.resolve() == dst_path.resolve():
                return dst_path
        except OSError:
            pass

    if src_path.is_dir():
        ensure_dir(dst_path)
        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
    else:
        ensure_dir(dst_path.parent)
        shutil.copy2(src_path, dst_path)

    return dst_path


def safe_symlink(src: str | Path, dst: str | Path) -> Path:
    """Create a symlink if dst does not already exist; fall back to copy only on Windows permission errors."""
    src_abs = Path(src).resolve()
    dst_path = Path(dst)

    if os.path.lexists(dst_path):
        return dst_path

    ensure_dir(dst_path.parent)
    try:
        os.symlink(src_abs, dst_path)
    except OSError as exc:
        if os.name == "nt":
            log(
                f"Symlink privilege unavailable on Windows for '{dst_path.name}' ({exc}); falling back to copy.",
                "WARNING",
            )
            shutil.copy2(src_abs, dst_path)
        else:
            raise
    return dst_path


def count_xyz_frames(xyz_file: str | Path) -> int:
    """Count the exact number of structures/frames in an XYZ/extxyz file."""
    frames = 0
    with open(xyz_file, "r", encoding="utf-8") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            line_str = line.strip()
            if line_str.isdigit():
                num_atoms = int(line_str)
                for _ in range(num_atoms + 1):
                    handle.readline()
                frames += 1
    return frames


def natural_sort_key(text: str) -> list[int | str]:
    """Return a sort key for natural numeric ordering (e.g., run_2 before run_10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]
