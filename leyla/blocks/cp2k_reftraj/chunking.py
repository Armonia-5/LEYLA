"""Pure Python trajectory chunking, snapshot injection, and metadata manifest helpers."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from leyla.core.utils import ensure_dir, stage_file, write_text_lf

_COMMENT_KV_RE = re.compile(r'([A-Za-z0-9_.-]+)=("([^"]*)"|\'([^\']*)\'|(\S+))')
_INT_RE = re.compile(r"^[-+]?\d+$")
_FLOAT_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?$")


def _parse_comment_metadata(comment: str) -> dict[str, Any]:
    kv: dict[str, Any] = {}
    for match in _COMMENT_KV_RE.finditer(comment):
        key = match.group(1)
        if match.group(3) is not None:
            kv[key] = match.group(3)
        elif match.group(4) is not None:
            kv[key] = match.group(4)
        else:
            raw = match.group(5)
            if _INT_RE.match(raw):
                kv[key] = int(raw)
            elif _FLOAT_RE.match(raw):
                kv[key] = float(raw.replace("D", "E").replace("d", "e"))
            else:
                kv[key] = raw
    return kv


def read_xyz_frames_with_metadata(path: str | Path) -> list[dict[str, Any]]:
    """Stream an XYZ/extxyz file and extract orig_frame_index and uncertainty metadata per frame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {file_path}")

    frames: list[dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            stripped = header.strip()
            if not stripped:
                continue
            try:
                n_atoms = int(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Expected integer atom count in {file_path}, got {stripped!r}"
                ) from exc
            comment_line = handle.readline()
            if not comment_line:
                raise ValueError(f"Truncated XYZ comment line in {file_path}")
            comment_clean = comment_line.rstrip("\r\n")
            raw_lines = [str(n_atoms), comment_clean]
            for _ in range(n_atoms):
                atom_line = handle.readline()
                if not atom_line:
                    raise ValueError(
                        f"Truncated atom block in {file_path} (expected {n_atoms} atoms)"
                    )
                raw_lines.append(atom_line.rstrip("\r\n"))

            kv = _parse_comment_metadata(comment_clean)
            orig_raw = kv.get("orig_frame_index")
            orig_frame_index = int(orig_raw) if isinstance(orig_raw, int) else None

            uncertainty: float | None = None
            for ukey in ("uncertainty", "max_std", "std", "mace_std"):
                if ukey in kv and isinstance(kv[ukey], (int, float)):
                    uncertainty = float(kv[ukey])
                    break

            sel_source = str(kv["selection_source"]) if kv.get("selection_source") is not None else None
            cv_space_id = str(kv["cv_space_id"]) if kv.get("cv_space_id") is not None else None
            cv_values = {
                k: float(v)
                for k, v in kv.items()
                if k.startswith("cv_")
                and k[3:].isdigit()
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            }

            frames.append(
                {
                    "n_atoms": n_atoms,
                    "comment": comment_clean,
                    "raw_lines": raw_lines,
                    "orig_frame_index": orig_frame_index,
                    "uncertainty": uncertainty,
                    "selection_source": sel_source,
                    "cv_space_id": cv_space_id,
                    "cv_values": cv_values,
                }
            )
    return frames


def compute_effective_n_chunks(
    total_frames: int,
    n_chunks: int = 1,
    max_frames_per_chunk: int | None = None,
) -> int:
    """Compute effective chunk count (max_frames_per_chunk overrides n_chunks; capped at total_frames)."""
    if total_frames <= 0:
        return 1
    if max_frames_per_chunk is not None:
        raw_m = math.ceil(total_frames / int(max_frames_per_chunk))
    else:
        raw_m = int(n_chunks)
    return max(1, min(raw_m, total_frames))


def split_contiguous_slices(
    total_frames: int,
    n_chunks: int,
    *,
    allow_empty: bool = False,
) -> list[tuple[int, int]]:
    """Split [0, total_frames) into n_chunks contiguous balanced [start, end) slices."""
    if allow_empty:
        m_eff = max(1, int(n_chunks))
        if total_frames <= 0:
            return [(0, 0) for _ in range(m_eff)]
    else:
        if total_frames <= 0:
            return [(0, 0)]
        m_eff = max(1, min(int(n_chunks), total_frames))

    base, rem = divmod(total_frames, m_eff)
    slices: list[tuple[int, int]] = []
    start = 0
    for idx in range(m_eff):
        size = base + (1 if idx < rem else 0)
        end = start + size
        slices.append((start, end))
        start = end
    return slices


def reorder_frames_by_orig_index(
    frames: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Sort frames by ascending orig_frame_index (keeping frames without it at the end)."""
    has_orig = [f for f in frames if f.get("orig_frame_index") is not None]
    if not has_orig:
        return list(frames), False
    without_orig = [f for f in frames if f.get("orig_frame_index") is None]
    sorted_has = sorted(has_orig, key=lambda f: int(f["orig_frame_index"]))
    combined = sorted_has + without_orig
    reordered = combined != frames
    return combined, reordered


def inject_snapshots_into_inp(
    inp_content: str,
    first_snapshot: int,
    last_snapshot: int,
) -> str:
    """Update FIRST_SNAPSHOT and LAST_SNAPSHOT directives inside a CP2K REFTRAJ .inp string."""
    updated = inp_content
    if re.search(r"(?im)^[ \t]*FIRST_SNAPSHOT\b.*$", updated):
        updated = re.sub(
            r"(?im)^([ \t]*)FIRST_SNAPSHOT\s+.*$",
            rf"\g<1>FIRST_SNAPSHOT {int(first_snapshot)}",
            updated,
        )
    if "{{LAST_SNAPSHOT}}" in updated:
        updated = updated.replace("{{LAST_SNAPSHOT}}", str(int(last_snapshot)))
    else:
        updated = re.sub(
            r"(?im)\bLAST_SNAPSHOT\s+\d+",
            f"LAST_SNAPSHOT {int(last_snapshot)}",
            updated,
        )
    return updated


def load_chunks_manifest(reftraj_dir: str | Path) -> dict[str, Any] | None:
    """Load chunks_manifest.json from reftraj_dir if present."""
    manifest_path = Path(reftraj_dir) / "chunks_manifest.json"
    if not manifest_path.is_file():
        return None
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_chunk_status(chunk_dir: str | Path) -> dict[str, Any] | None:
    """Load chunk_status.json from a single chunk directory if present and valid."""
    status_path = Path(chunk_dir) / "chunk_status.json"
    if not status_path.is_file():
        return None
    try:
        with open(status_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_chunks_and_manifest(
    frames: list[dict[str, Any]],
    work_dir: str | Path,
    traj_filename: str,
    inp_filename: str,
    inp_template_content: str,
    *,
    n_chunks: int = 1,
    max_frames_per_chunk: int | None = None,
    reorder_by_orig_frame_index: bool = False,
    aux_files: Iterable[Path] = (),
    fixed_n_chunks: bool = False,
) -> dict[str, Any]:
    """Create chunk trajectories/inputs and write 04_REFTRAJ/chunks_manifest.json."""
    root = ensure_dir(work_dir)
    if not frames:
        raise ValueError("No structures found in XYZ file for cp2k_reftraj!")

    if reorder_by_orig_frame_index:
        ordered_frames, reordered = reorder_frames_by_orig_index(frames)
    else:
        ordered_frames, reordered = list(frames), False

    total_frames = len(ordered_frames)
    if fixed_n_chunks:
        m_eff = max(1, int(n_chunks))
        slices = split_contiguous_slices(total_frames, m_eff, allow_empty=True)
    else:
        m_eff = compute_effective_n_chunks(
            total_frames,
            n_chunks=n_chunks,
            max_frames_per_chunk=max_frames_per_chunk,
        )
        slices = split_contiguous_slices(total_frames, m_eff)
    aux_list = [Path(p) for p in aux_files if p and Path(p).exists()]

    manifest_chunks: list[dict[str, Any]] = []
    for idx, (start, end) in enumerate(slices):
        sub_frames = ordered_frames[start:end]
        n_sub = len(sub_frames)
        if m_eff == 1:
            chunk_id = "root"
            rel_dir = "."
            chunk_dir = root
        else:
            chunk_id = f"chunk_{idx:03d}"
            rel_dir = chunk_id
            chunk_dir = ensure_dir(root / rel_dir)

        existing_status = load_chunk_status(chunk_dir)
        is_completed = (
            existing_status is not None
            and str(existing_status.get("status", "")).upper() == "COMPLETED"
        )

        if n_sub == 0:
            if not is_completed:
                write_text_lf(chunk_dir / traj_filename, "")
                write_text_lf(
                    chunk_dir / "chunk_status.json",
                    json.dumps(
                        {
                            "chunk_id": chunk_id,
                            "status": "COMPLETED",
                            "empty_chunk": True,
                            "max_done_snap": 0,
                            "last_snapshot": 0,
                            "skipped_count": 0,
                            "resubmit_count": 0,
                        },
                        indent=2,
                    )
                    + "\n",
                )
        elif not is_completed:
            xyz_lines: list[str] = []
            for fr in sub_frames:
                xyz_lines.extend(fr["raw_lines"])
            write_text_lf(chunk_dir / traj_filename, "\n".join(xyz_lines) + "\n")

            inp_rendered = inject_snapshots_into_inp(
                inp_template_content,
                first_snapshot=1,
                last_snapshot=n_sub,
            )
            write_text_lf(chunk_dir / inp_filename, inp_rendered)

            for aux_path in aux_list:
                stage_file(aux_path, chunk_dir / aux_path.name)

        frame_records = []
        for local_idx, fr in enumerate(sub_frames, start=1):
            rec_item: dict[str, Any] = {
                "local_snap": local_idx,
                "orig_frame_index": fr.get("orig_frame_index"),
                "uncertainty": fr.get("uncertainty"),
            }
            if fr.get("selection_source") is not None:
                rec_item["selection_source"] = fr["selection_source"]
            if fr.get("cv_space_id") is not None:
                rec_item["cv_space_id"] = fr["cv_space_id"]
            if fr.get("cv_values"):
                rec_item["cv_values"] = fr["cv_values"]
            frame_records.append(rec_item)

        manifest_chunks.append(
            {
                "chunk_id": chunk_id,
                "rel_dir": rel_dir,
                "n_frames": n_sub,
                "first_snapshot": 1,
                "last_snapshot": n_sub,
                "frames": frame_records,
            }
        )

    manifest = {
        "version": 1,
        "n_chunks": m_eff,
        "total_frames": total_frames,
        "reordered": reordered,
        "traj_file": traj_filename,
        "inp_file": inp_filename,
        "chunks": manifest_chunks,
    }
    write_text_lf(root / "chunks_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest
