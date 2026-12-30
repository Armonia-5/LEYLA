"""HPC-safe provenance state (`leyla_state.json`), config drift detection, and Frame Funnel."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence

from leyla.core.monitor import inspect_cp2k_reftraj, inspect_mace_training
from leyla.core.registry import MAIN_PIPELINE_ORDER, get_default_registry
from leyla.core.utils import count_xyz_frames, log, to_posix_path

STATE_FILENAME = "leyla_state.json"
SCHEMA_VERSION = 1

_REJECTED_FRAMES_RE = re.compile(r"^\s*Rejected frames\s*:\s*(\d+)", re.IGNORECASE | re.MULTILINE)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_file_sha256(path: str | Path) -> str | None:
    """Compute SHA-256 hex digest of a file using streaming 64 KiB reads."""
    fpath = Path(path)
    if not fpath.is_file():
        return None
    digest = hashlib.sha256()
    with open(fpath, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def count_xyz_frames_streaming(path: str | Path) -> int:
    """Count structures in an XYZ/extxyz file in O(1) memory."""
    fpath = Path(path)
    if not fpath.is_file():
        return 0
    return count_xyz_frames(fpath)


def _relative_posix(path: Path, root_dir: Path) -> str:
    try:
        return to_posix_path(path.resolve().relative_to(root_dir.resolve()))
    except ValueError:
        return to_posix_path(path)


def _normalize_project_meta(cfg: dict[str, Any]) -> dict[str, str]:
    raw = cfg.get("project")
    if not isinstance(raw, dict):
        return {"name": "", "generation": "", "notes": ""}
    return {
        "name": "" if raw.get("name") is None else str(raw.get("name")),
        "generation": "" if raw.get("generation") is None else str(raw.get("generation")),
        "notes": "" if raw.get("notes") is None else str(raw.get("notes")),
    }


def load_state(root_dir: str | Path) -> dict[str, Any] | None:
    """Read `<root_dir>/leyla_state.json` safely, warning and returning None if empty/corrupted."""
    state_path = Path(root_dir) / STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        raw_text = state_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            log(f"Ignoring empty {STATE_FILENAME} at '{state_path}'.", "WARNING")
            return None
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            log(f"Ignoring malformed {STATE_FILENAME} at '{state_path}' (expected JSON object).", "WARNING")
            return None
        return data
    except (OSError, json.JSONDecodeError) as exc:
        log(f"Ignoring corrupted {STATE_FILENAME} at '{state_path}' ({exc}); falling back cleanly.", "WARNING")
        return None


def save_state_atomic(root_dir: str | Path, state: dict[str, Any]) -> Path:
    """Atomically write `<root_dir>/leyla_state.json` with LF line endings via os.replace."""
    r_dir = Path(root_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    target = r_dir / STATE_FILENAME
    tmp_path = r_dir / f"{STATE_FILENAME}.tmp.{os.getpid()}"
    payload = json.dumps(state, indent=2) + "\n"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
    os.replace(tmp_path, target)
    return target


def _parse_model_selection_summary(summary_path: Path) -> dict[str, Any]:
    if not summary_path.is_file():
        return {}
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if "<-- BEST" in line:
            parts = line.split()
            if len(parts) >= 7:
                try:
                    return {
                        "best_run_id": int(parts[0]),
                        "best_seed": int(parts[1]),
                        "rmse_e_mev": float(parts[2]),
                        "rmse_f_mev": float(parts[3]),
                        "score_pct": float(parts[6]),
                    }
                except ValueError:
                    return {}
    return {}


def inspect_block_on_disk(
    block_name: str,
    cfg: dict[str, Any],
    root_dir: str | Path,
) -> dict[str, Any]:
    """Read-only inspection of on-disk artifacts and lightweight metrics for one block."""
    r_dir = Path(root_dir).resolve()
    blocks_cfg = cfg.get("blocks", {})
    blk_cfg = blocks_cfg.get(block_name, {})

    registry = get_default_registry()
    default_dir = registry.get(block_name).default_dirname if registry.has(block_name) else block_name
    dirname = str(blk_cfg.get("dirname") or default_dir)
    work_dir = r_dir / dirname
    rel_work_dir = dirname

    if block_name == "lammps_to_xyz":
        out_name = str(blk_cfg.get("output_file", "traj.xyz"))
        out_path = work_dir / out_name
        frames = count_xyz_frames_streaming(out_path)
        return {
            "status": "DONE" if frames > 0 else "NOT_RUN",
            "work_dir": rel_work_dir,
            "metrics": {"frames": frames, "output_file": out_name if out_path.is_file() else None},
        }

    if block_name == "mace_uncertainty":
        thresh_name = str(blk_cfg.get("out_thresh", "traj-above-thresh.xyz"))
        std_name = str(blk_cfg.get("output_file", "traj-std.xyz"))
        thresh_path = work_dir / thresh_name
        std_path = work_dir / std_name
        selected = count_xyz_frames_streaming(thresh_path)
        evaluated = count_xyz_frames_streaming(std_path)
        done = thresh_path.is_file() or std_path.is_file()
        return {
            "status": "DONE" if done else "NOT_RUN",
            "work_dir": rel_work_dir,
            "metrics": {"frames": selected, "evaluated_frames": evaluated},
        }

    if block_name == "soap_filter":
        out_name = str(blk_cfg.get("output_file", "selected_with_soap_final.extxyz"))
        out_path = work_dir / out_name
        frames = count_xyz_frames_streaming(out_path)
        return {
            "status": "DONE" if out_path.is_file() else "NOT_RUN",
            "work_dir": rel_work_dir,
            "metrics": {"frames": frames, "output_file": out_name if out_path.is_file() else None},
        }

    if block_name == "colvar_fill":
        if not bool(blk_cfg.get("enabled", False)):
            res_path = work_dir / "colvar_fill_results.json"
            if not res_path.is_file():
                return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        res_path = work_dir / "colvar_fill_results.json"
        if not res_path.is_file():
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        try:
            payload = json.loads(res_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        return {
            "status": "DONE",
            "work_dir": rel_work_dir,
            "metrics": {
                "soap_frames": int(payload.get("soap_frames", 0)),
                "added_frames": int(payload.get("added_frames", 0)),
                "total_frames": int(payload.get("total_combined_frames", 0)),
                "cv_space_id": payload.get("cv_space_id"),
            },
        }

    if block_name == "cp2k_reftraj":
        snap = inspect_cp2k_reftraj(cfg, r_dir, squeue_jobs=None)
        if not snap.get("configured"):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        raw_status = str(snap.get("status", "NOT_STARTED")).upper()
        status_map = {
            "DONE": "DONE",
            "COMPLETED": "DONE",
            "RUNNING": "RUNNING",
            "RESUBMITTED": "RUNNING",
            "TIMED_OUT_PARTIAL": "PARTIAL",
            "FAILED_FATAL": "FAILED",
            "NOT_STARTED": "NOT_RUN",
        }
        return {
            "status": status_map.get(raw_status, "NOT_RUN"),
            "work_dir": rel_work_dir,
            "metrics": {
                "done_snaps": int(snap.get("max_done_snap") or 0),
                "total_snaps": snap.get("total_snaps"),
                "skipped": int(snap.get("skipped_count") or 0),
                "restarts": int(snap.get("restart_count") or 0),
                "n_chunks": int(snap.get("n_chunks") or 1),
                "chunk_mode": snap.get("chunk_mode", "single"),
            },
        }

    if block_name == "cp2k_to_ase":
        out_name = str(blk_cfg.get("final_output_name", "all_data_active_learning.extxyz"))
        out_path = work_dir / out_name
        frames = count_xyz_frames_streaming(out_path)
        of_cfg = blk_cfg.get("outlier_filter", {})
        outliers_rejected = 0
        summary_path = work_dir / str(of_cfg.get("summary_file", "outlier_filter_summary.txt"))
        rejected_path = work_dir / str(of_cfg.get("rejected_file", "rejected_outliers.extxyz"))
        if summary_path.is_file():
            m = _REJECTED_FRAMES_RE.search(summary_path.read_text(encoding="utf-8", errors="replace"))
            if m:
                outliers_rejected = int(m.group(1))
        elif rejected_path.is_file():
            outliers_rejected = count_xyz_frames_streaming(rejected_path)
        return {
            "status": "DONE" if out_path.is_file() else "NOT_RUN",
            "work_dir": rel_work_dir,
            "metrics": {"frames": frames, "outliers_rejected": outliers_rejected},
        }

    if block_name == "mace_training":
        snap = inspect_mace_training(cfg, r_dir, squeue_jobs=None)
        if not snap.get("configured"):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        runs = snap.get("runs", [])
        n_runs = len(runs)
        done_runs = sum(1 for r in runs if r.get("status") == "DONE")
        active_runs = sum(1 for r in runs if r.get("status") in ("RUNNING_P1", "PHASE2"))
        if n_runs > 0 and done_runs == n_runs:
            status = "DONE"
        elif active_runs > 0:
            status = "RUNNING"
        elif done_runs > 0:
            status = "PARTIAL"
        else:
            status = "NOT_RUN"
        return {
            "status": status,
            "work_dir": rel_work_dir,
            "metrics": {"n_runs": n_runs, "done_runs": done_runs, "running_runs": active_runs},
        }

    if block_name == "model_selection":
        summary_name = str(blk_cfg.get("summary_file", "model_selection_summary.txt"))
        summary_path = work_dir / summary_name
        model_files = (
            sorted(p.name for p in work_dir.glob("*.model") if p.is_file())
            if work_dir.is_dir()
            else []
        )
        metrics: dict[str, Any] = _parse_model_selection_summary(summary_path)
        if model_files:
            metrics["winner_model"] = model_files[0]
        done = bool(model_files or summary_path.is_file())
        return {
            "status": "DONE" if done else "NOT_RUN",
            "work_dir": rel_work_dir,
            "metrics": metrics,
        }

    if block_name == "model_export":
        results_path = work_dir / "model_export_results.json"
        if not results_path.is_file():
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        exports = payload.get("exports", [])
        errors = payload.get("errors", [])
        ok_files = [
            Path(str(e["output_file"])).name
            for e in exports
            if e.get("status") == "OK" and e.get("output_file")
        ]
        if errors and not ok_files:
            st = "FAILED"
        elif errors:
            st = "PARTIAL"
        elif ok_files:
            st = "DONE"
        else:
            st = "NOT_RUN"
        return {
            "status": st,
            "work_dir": rel_work_dir,
            "metrics": {
                "exported_count": len(ok_files),
                "exported_files": ok_files,
                "error_count": len(errors),
            },
        }

    if block_name == "mae_eval":
        results_path = work_dir / "mae_eval_results.json"
        if not results_path.is_file():
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        models = payload.get("models", [])
        return {
            "status": "DONE",
            "work_dir": rel_work_dir,
            "metrics": {
                "n_models": len(models),
                "labels": [str(m.get("label")) for m in models if m.get("label")],
                "summary_file": payload.get("summary_file"),
            },
        }

    if block_name == "colvar_viz":
        results_path = work_dir / "colvar_viz_results.json"
        if not results_path.is_file():
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        strat = payload.get("stratified_test", {})
        counts = payload.get("counts", {})
        return {
            "status": "DONE",
            "work_dir": rel_work_dir,
            "metrics": {
                "n_plots": int(payload.get("n_plots", len(payload.get("plot_files", [])))),
                "n_colvar_rows": int(counts.get("colvar_sampled_rows", 0)),
                "cv_labels": list(payload.get("cv_labels", [])),
                "stratified_test_count": int(strat.get("n_selected", 0)) if strat.get("enabled") else 0,
            },
        }

    if block_name == "colvar_refine":
        rounds, _ = inspect_refinement_rounds(cfg, r_dir)
        if not rounds:
            return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}
        total_cand = sum(int(r.get("n_candidates", 0)) for r in rounds)
        done_rounds = sum(1 for r in rounds if r.get("status") == "DONE")
        return {
            "status": "DONE" if done_rounds == len(rounds) else "PARTIAL",
            "work_dir": rel_work_dir,
            "metrics": {
                "n_rounds": len(rounds),
                "done_rounds": done_rounds,
                "total_candidates": total_cand,
            },
        }

    return {"status": "NOT_RUN", "work_dir": rel_work_dir, "metrics": {}}


def inspect_refinement_rounds(
    cfg: dict[str, Any],
    root_dir: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Scan `REFINEMENTS/round_XX/` workspaces and determine the latest exported model."""
    import re

    r_dir = Path(root_dir).resolve()
    blocks = cfg.get("blocks", {})
    ref_dirname = str(blocks.get("colvar_refine", {}).get("dirname") or "REFINEMENTS")
    ref_root = r_dir / ref_dirname
    ase_dirname = str(blocks.get("cp2k_to_ase", {}).get("dirname") or "05_XYZ_TO_ASE")
    final_name = str(blocks.get("cp2k_to_ase", {}).get("final_output_name") or "all_data_active_learning.extxyz")
    ms_dirname = str(blocks.get("model_selection", {}).get("dirname") or "MODEL")
    me_dirname = str(blocks.get("model_export", {}).get("dirname") or "08_MODEL_EXPORT")
    reftraj_dirname = str(blocks.get("cp2k_reftraj", {}).get("dirname") or "04_REFTRAJ")
    train_dirname = str(blocks.get("mace_training", {}).get("dirname") or "06_MACE_TRAINING")

    round_re = re.compile(r"^round_(\d+)$")
    round_dirs: list[tuple[int, Path]] = []
    if ref_root.is_dir():
        for entry in ref_root.iterdir():
            if entry.is_dir():
                m = round_re.match(entry.name)
                if m:
                    round_dirs.append((int(m.group(1)), entry))
    round_dirs.sort(key=lambda pair: pair[0])

    rounds: list[dict[str, Any]] = []
    latest_export: dict[str, Any] | None = None

    for _, rd in round_dirs:
        n_cand = 0
        res_json = rd / "colvar_refine_results.json"
        if res_json.is_file():
            try:
                payload = json.loads(res_json.read_text(encoding="utf-8"))
                n_cand = int(payload.get("n_selected", 0))
            except (OSError, json.JSONDecodeError, ValueError):
                n_cand = 0
        if n_cand == 0:
            cand_xyz = rd / "candidates_for_cp2k.xyz"
            if cand_xyz.is_file():
                n_cand = count_xyz_frames_streaming(cand_xyz)

        ds_path = rd / ase_dirname / final_name
        ds_frames = count_xyz_frames_streaming(ds_path) if ds_path.is_file() else 0

        ms_dir = rd / ms_dirname
        winner_model: str | None = None
        if ms_dir.is_dir():
            ms_summary = _parse_model_selection_summary(ms_dir / "model_selection_summary.txt")
            if ms_summary.get("winner_model"):
                winner_model = str(ms_summary["winner_model"])
            else:
                models = sorted(p.name for p in ms_dir.glob("*.model"))
                if models:
                    winner_model = models[0]

        exp_dir = rd / me_dirname
        exp_files: list[str] = []
        if exp_dir.is_dir():
            exp_files = sorted(
                p.name
                for p in exp_dir.iterdir()
                if p.is_file() and (p.suffix in (".pt", ".json") and p.name != "export_manifest.json")
            )

        if exp_files or winner_model:
            r_status = "DONE"
        elif any((rd / d).is_dir() for d in (reftraj_dirname, ase_dirname, train_dirname)):
            r_status = "PARTIAL"
        else:
            r_status = "PREPARED"

        rounds.append(
            {
                "round_name": rd.name,
                "round_dir": to_posix_path(rd),
                "status": r_status,
                "n_candidates": n_cand,
                "dataset_frames": ds_frames,
                "winner_model": winner_model,
                "exported_files": exp_files,
            }
        )
        if exp_files:
            latest_export = {
                "source": rd.name,
                "dir": to_posix_path(exp_dir),
                "files": exp_files,
            }

    if latest_export is None:
        root_exp_dir = r_dir / me_dirname
        if root_exp_dir.is_dir():
            root_exp_files = sorted(
                p.name
                for p in root_exp_dir.iterdir()
                if p.is_file() and (p.suffix in (".pt", ".json") and p.name != "export_manifest.json")
            )
            if root_exp_files:
                latest_export = {
                    "source": "root",
                    "dir": to_posix_path(root_exp_dir),
                    "files": root_exp_files,
                }

    return rounds, latest_export


def record_block_execution(
    root_dir: str | Path,
    *,
    config: dict[str, Any],
    config_path: str | Path,
    block_name: str,
    work_dir: str | Path,
    status: str,
    job_ids: Sequence[str] = (),
    invocation_id: str | None = None,
    invocation_blocks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Atomically record a live block execution (orchestrator login-node single-writer)."""
    r_dir = Path(root_dir).resolve()
    cfg_path = Path(config_path)
    now = utc_now_iso()
    cfg_sha = compute_file_sha256(cfg_path) or ""

    state = load_state(r_dir) or {
        "schema_version": SCHEMA_VERSION,
        "created_at": now,
        "updated_at": now,
        "project": _normalize_project_meta(config),
        "config_file": _relative_posix(cfg_path, r_dir),
        "config_sha256": cfg_sha,
        "blocks": {},
        "history": [],
    }

    state["schema_version"] = SCHEMA_VERSION
    state.setdefault("created_at", now)
    state["updated_at"] = now
    state["project"] = _normalize_project_meta(config)
    state["config_file"] = _relative_posix(cfg_path, r_dir)
    state["config_sha256"] = cfg_sha
    blocks_map = state.setdefault("blocks", {})
    history = state.setdefault("history", [])

    disk_info = inspect_block_on_disk(block_name, config, r_dir)
    clean_jobs = [str(j) for j in job_ids if j]

    blocks_map[block_name] = {
        "status": status,
        "job_ids": clean_jobs,
        "last_run_at": now,
        "config_sha256": cfg_sha,
        "work_dir": _relative_posix(Path(work_dir), r_dir),
        "metrics": disk_info.get("metrics", {}),
    }

    if invocation_id:
        existing_hist = next(
            (h for h in history if isinstance(h, dict) and h.get("invocation_id") == invocation_id),
            None,
        )
        if existing_hist is not None:
            if block_name not in existing_hist["blocks"]:
                existing_hist["blocks"].append(block_name)
            for jid in clean_jobs:
                if jid not in existing_hist["job_ids"]:
                    existing_hist["job_ids"].append(jid)
            existing_hist["timestamp"] = now
            existing_hist["config_sha256"] = cfg_sha
        else:
            history.append(
                {
                    "invocation_id": invocation_id,
                    "timestamp": now,
                    "blocks": [block_name],
                    "job_ids": list(clean_jobs),
                    "config_sha256": cfg_sha,
                }
            )
    else:
        history.append(
            {
                "timestamp": now,
                "blocks": [block_name],
                "job_ids": list(clean_jobs),
                "config_sha256": cfg_sha,
            }
        )

    save_state_atomic(r_dir, state)
    return state


def _tracked_block_order(cfg: dict[str, Any]) -> list[str]:
    registry = get_default_registry()
    order = list(MAIN_PIPELINE_ORDER)
    for extra in ("mae_eval", "colvar_viz", "colvar_refine"):
        if registry.has(extra) and extra not in order:
            order.append(extra)
    return order


def build_frame_funnel(blocks_report: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Assemble the compact Frame Funnel summary across executed pipeline stages."""
    parts: list[str] = []
    steps: list[dict[str, Any]] = []

    b1 = blocks_report.get("lammps_to_xyz", {})
    if b1.get("status") not in (None, "NOT_RUN"):
        fr = int(b1.get("metrics", {}).get("frames", 0))
        parts.append(f"LAMMPS: {fr}")
        steps.append({"block": "lammps_to_xyz", "label": "LAMMPS", "count": fr})

    b2 = blocks_report.get("mace_uncertainty", {})
    if b2.get("status") not in (None, "NOT_RUN"):
        fr = int(b2.get("metrics", {}).get("frames", 0))
        parts.append(f"Uncertainty: {fr}")
        steps.append({"block": "mace_uncertainty", "label": "Uncertainty", "count": fr})

    b3 = blocks_report.get("soap_filter", {})
    if b3.get("status") not in (None, "NOT_RUN"):
        fr = int(b3.get("metrics", {}).get("frames", 0))
        parts.append(f"SOAP: {fr}")
        steps.append({"block": "soap_filter", "label": "SOAP", "count": fr})

    b3b = blocks_report.get("colvar_fill", {})
    if b3b.get("status") not in (None, "NOT_RUN"):
        m3b = b3b.get("metrics", {})
        added = int(m3b.get("added_frames", 0))
        tot = int(m3b.get("total_frames", 0))
        parts.append(f"ColvarFill: +{added} ({tot})")
        steps.append({"block": "colvar_fill", "label": "ColvarFill", "added": added, "count": tot})

    b4 = blocks_report.get("cp2k_reftraj", {})
    if b4.get("status") not in (None, "NOT_RUN"):
        m4 = b4.get("metrics", {})
        done = int(m4.get("done_snaps", 0))
        sk = int(m4.get("skipped", 0))
        s_txt = f"CP2K: {done}" + (f" ({sk} skipped)" if sk > 0 else "")
        parts.append(s_txt)
        steps.append({"block": "cp2k_reftraj", "label": "CP2K", "count": done, "skipped": sk})

    b5 = blocks_report.get("cp2k_to_ase", {})
    if b5.get("status") not in (None, "NOT_RUN"):
        m5 = b5.get("metrics", {})
        fr = int(m5.get("frames", 0))
        outl = int(m5.get("outliers_rejected", 0))
        a_txt = f"ASE: {fr}" + (f" ({outl} outliers)" if outl > 0 else "")
        parts.append(a_txt)
        steps.append({"block": "cp2k_to_ase", "label": "ASE", "count": fr, "outliers_rejected": outl})

    b6 = blocks_report.get("mace_training", {})
    if b6.get("status") not in (None, "NOT_RUN"):
        m6 = b6.get("metrics", {})
        done_r = int(m6.get("done_runs", 0))
        tot_r = int(m6.get("n_runs", 0))
        parts.append(f"Train: {done_r}/{tot_r} seeds")
        steps.append({"block": "mace_training", "label": "Train", "done_runs": done_r, "n_runs": tot_r})

    b7 = blocks_report.get("model_selection", {})
    if b7.get("status") not in (None, "NOT_RUN"):
        m7 = b7.get("metrics", {})
        if m7.get("best_seed") is not None:
            best_lbl = f"seed_{m7['best_seed']}"
        elif m7.get("winner_model"):
            best_lbl = str(m7["winner_model"])
        else:
            best_lbl = "selected"
        parts.append(f"Best: {best_lbl}")
        steps.append({"block": "model_selection", "label": "Best", "value": best_lbl})

    b8 = blocks_report.get("model_export", {})
    if b8.get("status") not in (None, "NOT_RUN"):
        cnt = int(b8.get("metrics", {}).get("exported_count", 0))
        parts.append(f"Export: {cnt} file(s)")
        steps.append({"block": "model_export", "label": "Export", "count": cnt})

    return {
        "steps": steps,
        "text": " -> ".join(parts) if parts else "(no artifacts found on disk yet)",
    }


def _merge_status(persisted_status: str | None, disk_status: str) -> str:
    if disk_status != "NOT_RUN":
        return disk_status
    if persisted_status and persisted_status != "NOT_RUN":
        return persisted_status
    return "NOT_RUN"


def collect_status_report(
    cfg: dict[str, Any],
    root_dir: str | Path,
    config_path: str | Path,
    *,
    sync: bool = False,
) -> dict[str, Any]:
    """Collect provenance state, live disk metrics, config drift, and Frame Funnel."""
    r_dir = Path(root_dir).resolve()
    cfg_path = Path(config_path)
    now = utc_now_iso()
    current_sha = compute_file_sha256(cfg_path) or ""
    persisted = load_state(r_dir)
    project_meta = _normalize_project_meta(cfg)
    if (
        persisted
        and not any(project_meta.values())
        and isinstance(persisted.get("project"), dict)
    ):
        project_meta = _normalize_project_meta({"project": persisted["project"]})

    persisted_sha = (persisted or {}).get("config_sha256")
    global_drift = bool(persisted_sha and current_sha and persisted_sha != current_sha)

    persisted_blocks = (persisted or {}).get("blocks", {})
    order = _tracked_block_order(cfg)

    blocks_report: dict[str, dict[str, Any]] = {}
    drifted_blocks: list[str] = []

    for bname in order:
        disk_info = inspect_block_on_disk(bname, cfg, r_dir)
        p_entry = persisted_blocks.get(bname, {}) if isinstance(persisted_blocks, dict) else {}
        eff_status = _merge_status(p_entry.get("status"), disk_info["status"])
        p_sha = p_entry.get("config_sha256")
        b_drift = bool(p_sha and current_sha and p_sha != current_sha)
        if b_drift:
            drifted_blocks.append(bname)
        blocks_report[bname] = {
            "status": eff_status,
            "job_ids": list(p_entry.get("job_ids", [])),
            "last_run_at": p_entry.get("last_run_at"),
            "config_sha256": p_sha,
            "config_drift": b_drift,
            "work_dir": p_entry.get("work_dir") or disk_info["work_dir"],
            "metrics": disk_info["metrics"],
        }

    funnel = build_frame_funnel(blocks_report)
    refinements, latest_exported_model = inspect_refinement_rounds(cfg, r_dir)
    state_path = r_dir / STATE_FILENAME

    if sync:
        new_state = dict(persisted) if persisted else {
            "schema_version": SCHEMA_VERSION,
            "created_at": now,
            "history": [],
        }
        new_state["schema_version"] = SCHEMA_VERSION
        new_state.setdefault("created_at", now)
        new_state["updated_at"] = now
        new_state["project"] = project_meta
        new_state["config_file"] = _relative_posix(cfg_path, r_dir)
        new_state["config_sha256"] = current_sha
        new_blocks: dict[str, Any] = {}
        for bname, binfo in blocks_report.items():
            prev = persisted_blocks.get(bname, {}) if isinstance(persisted_blocks, dict) else {}
            if binfo["status"] != "NOT_RUN" or prev:
                new_blocks[bname] = {
                    "status": binfo["status"],
                    "job_ids": list(binfo["job_ids"]),
                    "last_run_at": binfo["last_run_at"] or (now if binfo["status"] != "NOT_RUN" else None),
                    "config_sha256": binfo["config_sha256"] or current_sha,
                    "work_dir": binfo["work_dir"],
                    "metrics": binfo["metrics"],
                }
        new_state["blocks"] = new_blocks
        save_state_atomic(r_dir, new_state)
        persisted = new_state
        global_drift = False
        drifted_blocks = []

    return {
        "schema_version": SCHEMA_VERSION,
        "root_dir": to_posix_path(r_dir),
        "state_file": to_posix_path(state_path),
        "state_exists": state_path.is_file(),
        "synced": sync,
        "project": project_meta,
        "config_file": _relative_posix(cfg_path, r_dir),
        "current_config_sha256": current_sha,
        "recorded_config_sha256": persisted_sha,
        "config_drift": {
            "detected": global_drift or bool(drifted_blocks),
            "global": global_drift,
            "blocks": drifted_blocks,
        },
        "blocks": blocks_report,
        "frame_funnel": funnel,
        "refinements": refinements,
        "latest_exported_model": latest_exported_model,
        "history": list((persisted or {}).get("history", [])),
    }


def _format_block_metrics(block_name: str, metrics: dict[str, Any]) -> str:
    if not metrics:
        return "-"
    if block_name == "lammps_to_xyz":
        return f"frames={metrics.get('frames', 0)}" if metrics.get("frames") else "-"
    if block_name == "mace_uncertainty":
        if not metrics.get("frames") and not metrics.get("evaluated_frames"):
            return "-"
        return f"selected={metrics.get('frames', 0)} eval={metrics.get('evaluated_frames', 0)}"
    if block_name == "soap_filter":
        return f"frames={metrics.get('frames', 0)}" if metrics.get("output_file") else "-"
    if block_name == "colvar_fill":
        tot = metrics.get("total_frames", 0)
        added = metrics.get("added_frames", 0)
        return f"+{added} -> total={tot}" if tot or added else "-"
    if block_name == "cp2k_reftraj":
        tot = metrics.get("total_snaps")
        done = metrics.get("done_snaps", 0)
        if done == 0 and tot is None:
            return "-"
        tot_s = str(tot) if tot is not None else "?"
        sk = metrics.get("skipped", 0)
        nc = metrics.get("n_chunks", 1)
        extra = f", skipped={sk}" if sk else ""
        if nc > 1:
            extra += f", chunks={nc}"
        return f"snaps={done}/{tot_s}{extra}"
    if block_name == "cp2k_to_ase":
        fr = metrics.get("frames", 0)
        outl = metrics.get("outliers_rejected", 0)
        if fr == 0 and outl == 0:
            return "-"
        return f"frames={fr}" + (f", outliers={outl}" if outl else "")
    if block_name == "mace_training":
        if metrics.get("done_runs", 0) == 0 and metrics.get("running_runs", 0) == 0:
            return f"runs={metrics.get('n_runs', 0)}" if metrics.get("n_runs") else "-"
        return (
            f"done={metrics.get('done_runs', 0)}/{metrics.get('n_runs', 0)} "
            f"(active={metrics.get('running_runs', 0)})"
        )
    if block_name == "model_selection":
        if metrics.get("best_seed") is not None:
            return f"seed_{metrics['best_seed']} (score={metrics.get('score_pct', 0.0):.2f}%)"
        if metrics.get("winner_model"):
            return str(metrics["winner_model"])
        return "-"
    if block_name == "model_export":
        cnt = metrics.get("exported_count", 0)
        files = metrics.get("exported_files", [])
        return f"{cnt} file(s): {', '.join(files)}" if cnt else "-"
    if block_name == "mae_eval":
        cnt = metrics.get("n_models", 0)
        return f"models={cnt}" if cnt else "-"
    if block_name == "colvar_viz":
        n_plots = metrics.get("n_plots", 0)
        n_rows = metrics.get("n_colvar_rows", 0)
        n_st = metrics.get("stratified_test_count", 0)
        if not n_plots and not n_rows:
            return "-"
        txt = f"plots={n_plots}, rows={n_rows}"
        if n_st:
            txt += f", test={n_st}"
        return txt
    if block_name == "colvar_refine":
        n_r = metrics.get("n_rounds", 0)
        if not n_r:
            return "-"
        return f"rounds={n_r} (done={metrics.get('done_rounds', 0)}), candidates={metrics.get('total_candidates', 0)}"
    return "-"


def format_status_report(report: dict[str, Any]) -> str:
    """Format collect_status_report() output into a compact human-readable table + Frame Funnel."""
    proj = report.get("project", {})
    lines = [
        "==========================================================================================",
        f"LEYLA RUN STATUS | Root: {report['root_dir']}",
        f"Config: {report['config_file']} (state: {'present' if report['state_exists'] else 'absent'})",
    ]
    if proj.get("name"):
        lines.append(f"Project    : {proj['name']}")
    if proj.get("generation"):
        lines.append(f"Generation : {proj['generation']}")
    if proj.get("notes"):
        lines.append(f"Notes      : {proj['notes']}")

    drift = report.get("config_drift", {})
    if drift.get("detected"):
        lines.append(
            "[WARNING] CONFIG DRIFT DETECTED: current YAML SHA-256 differs from recorded state "
            f"(affected blocks: {', '.join(drift.get('blocks', [])) or 'global'})."
        )

    lines.append("=" * 90)
    lines.append(
        f"{'Step/Block':<22}{'Status':<10}{'Job IDs':<18}{'Last Run (UTC)':<22}{'Key Metrics'}"
    )
    lines.append("-" * 90)

    registry = get_default_registry()
    main_names = list(MAIN_PIPELINE_ORDER)
    for bname, binfo in report.get("blocks", {}).items():
        if bname in main_names:
            prefix = f"{main_names.index(bname) + 1}. {bname}"
        else:
            cat = registry.get(bname).category if registry.has(bname) else "extra"
            prefix = f"*. {bname}" if cat == "transversal" else bname
        jobs_s = ",".join(binfo.get("job_ids", [])) or "-"
        if len(jobs_s) > 16:
            jobs_s = jobs_s[:13] + "..."
        last_run = binfo.get("last_run_at") or "-"
        metrics_s = _format_block_metrics(bname, binfo.get("metrics", {}))
        lines.append(
            f"{prefix:<22}{binfo['status']:<10}{jobs_s:<18}{last_run:<22}{metrics_s}"
        )

    lines.append("-" * 90)
    lines.append(f"Frame Funnel: {report['frame_funnel']['text']}")

    refinements = report.get("refinements", [])
    if refinements:
        lines.append("-" * 90)
        lines.append("Refinement Rounds:")
        for rnd in refinements:
            exp_s = ", ".join(rnd.get("exported_files", [])) if rnd.get("exported_files") else "-"
            win_s = rnd.get("winner_model") or "-"
            ds_s = str(rnd.get("dataset_frames", 0)) if rnd.get("dataset_frames") else "-"
            lines.append(
                f"  {rnd['round_name']:<10} [{rnd['status']:<8}] "
                f"candidates={rnd['n_candidates']:<4} dataset={ds_s:<6} "
                f"winner={win_s} exported={exp_s}"
            )

    latest_exp = report.get("latest_exported_model")
    if latest_exp:
        lines.append(
            f"Latest Exported Model: [{latest_exp['source']}] "
            f"{', '.join(latest_exp['files'])} ({latest_exp['dir']})"
        )

    lines.append("==========================================================================================")
    return "\n".join(lines)


def record_clean_event(
    root_dir: str | Path,
    *,
    profile: str,
    codes: Sequence[str],
    files_deleted: int,
    bytes_freed: int,
) -> bool:
    """Append a clean_history audit entry into existing leyla_state.json (no-op if absent)."""
    state = load_state(root_dir)
    if state is None:
        return False

    now = utc_now_iso()
    state["updated_at"] = now
    clean_history = state.setdefault("clean_history", [])
    clean_history.append(
        {
            "timestamp": now,
            "profile": str(profile),
            "codes": [str(c) for c in codes],
            "files_deleted": int(files_deleted),
            "bytes_freed": int(bytes_freed),
        }
    )
    save_state_atomic(root_dir, state)
    return True
