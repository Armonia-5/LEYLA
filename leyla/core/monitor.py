"""Read-only live/offline progress monitor (`leyla monitor`) for MACE training and CP2K REFTRAJ."""

from __future__ import annotations

from datetime import datetime
import getpass
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from leyla.blocks.cp2k_reftraj.chunking import load_chunk_status, load_chunks_manifest
from leyla.blocks.cp2k_to_ase.worker import extract_project_name
from leyla.core.utils import natural_sort_key, to_posix_path

_MACE_EPOCH_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)\s+INFO:\s+(Initial|Epoch\s+(\d+)):\s+head:\s+([^,]+),(.*)$"
)
_VALID_DEFAULT_RE = re.compile(r"\|\s*valid_Default\s*\|\s*([\d\.]+)\s*\|\s*([\d\.]+)\s*\|")
_FIRST_SNAP_RE = re.compile(r"^\s*FIRST_SNAPSHOT\s+(\d+)", re.IGNORECASE | re.MULTILINE)
_LAST_SNAP_RE = re.compile(r"^\s*LAST_SNAPSHOT\s+(\d+)", re.IGNORECASE | re.MULTILINE)
_SLURM_FAILURE_PREFIXES = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY")
_ERR_CRASH_RE = re.compile(
    r"(Segmentation fault|Traceback|OutOfMemoryError|CUDA error)", re.IGNORECASE
)
_NUM_RE = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def _valid_head_regex(head: str) -> re.Pattern[str]:
    esc = re.escape(head)
    return re.compile(
        rf"\|\s*valid_{esc}\s*\|\s*([\d\.eE+\-]+)\s*\|\s*([\d\.eE+\-]+)\s*\|(?:\s*([\d\.eE+\-]+)\s*\|)?"
    )


def _is_slurm_failure_state(state: str | None) -> bool:
    if not state:
        return False
    upper = state.strip().upper()
    return any(upper.startswith(prefix) for prefix in _SLURM_FAILURE_PREFIXES)


def format_duration(seconds: float | None) -> str:
    """Format seconds into compact human-readable duration (e.g., 45s, 12m 30s, 2h 15m)."""
    if seconds is None or seconds < 0:
        return "-"
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def query_squeue_jobs(enabled: bool = True) -> dict[str, dict[str, str]]:
    """Query `squeue -u $USER` safely; return {} silently if unavailable or disabled."""
    if not enabled:
        return {}
    user = os.environ.get("USER") or os.environ.get("USERNAME") or getpass.getuser()
    try:
        res = subprocess.run(
            ["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%M"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return {}

    if res.returncode != 0:
        return {}

    jobs: dict[str, dict[str, str]] = {}
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 4:
            jid, jname, state, elapsed = parts[:4]
            jobs[jname] = {"job_id": jid, "job_name": jname, "state": state, "elapsed": elapsed}
    return jobs


def _extract_metrics_snippet(rest: str) -> str:
    pairs: list[str] = []

    m_loss = re.search(r"\bloss\s*=\s*([^\s,]+)", rest)
    if m_loss:
        pairs.append(f"loss={m_loss.group(1).strip()}")

    m_e = re.search(
        rf"\bRMSE_E(?:_per_atom)?\s*=\s*{_NUM_RE}(?:\s*(meV(?:\s*/\s*atom)?))?",
        rest,
    )
    if m_e:
        pairs.append(f"RMSE_E={m_e.group(1).strip()} meV/atom")

    m_f = re.search(
        rf"\bRMSE_F\s*=\s*{_NUM_RE}(?:\s*(meV\s*/\s*(?:A|Å)))?",
        rest,
    )
    if m_f:
        pairs.append(f"RMSE_F={m_f.group(1).strip()} meV/A")

    m_s = re.search(
        rf"\bRMSE_(?:S|stress)\s*=\s*{_NUM_RE}(?:\s*((?:meV|eV|GPa|MPa|kbar|bar|Ry|Ha)(?:\s*/\s*(?:A\^?3|Å\^?3|bohr\^?3))?))?",
        rest,
        re.IGNORECASE,
    )
    if m_s:
        unit = re.sub(r"\s*/\s*", "/", m_s.group(2).strip()) if m_s.group(2) else ""
        if unit:
            pairs.append(f"RMSE_S={m_s.group(1).strip()} {unit}")
        else:
            pairs.append(f"RMSE_S={m_s.group(1).strip()}")

    if pairs:
        return ", ".join(pairs)
    cleaned = rest.strip()
    return cleaned[:48] + ("..." if len(cleaned) > 48 else "") if cleaned else "-"


def parse_mace_training_log(log_path: str | Path, head: str = "Default") -> dict[str, Any]:
    """Parse MACE training log using the validated `parse_mace_time_V2.py` line format."""
    lpath = Path(log_path)
    if not lpath.is_file():
        return {
            "exists": False,
            "entries": [],
            "current_epoch": None,
            "elapsed_sec": None,
            "avg_dt_steady": None,
            "stopping_triggered": False,
            "last_metrics": "-",
        }

    entries: list[dict[str, Any]] = []
    stopping_triggered = False
    first_ts: datetime | None = None
    prev_ts: datetime | None = None

    with open(lpath, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "Stopping optimization" in line:
                stopping_triggered = True
            match = _MACE_EPOCH_RE.match(line.rstrip("\r\n"))
            if not match:
                continue

            ts = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S.%f")
            label = match.group(2)
            epoch_num = int(match.group(3)) if match.group(3) is not None else None
            row_head = match.group(4).strip()
            rest = match.group(5)

            if row_head != head:
                continue

            if first_ts is None:
                first_ts = ts
            delta_t = (ts - prev_ts).total_seconds() if prev_ts is not None else None
            cum_t = (ts - first_ts).total_seconds()
            prev_ts = ts

            entries.append(
                {
                    "timestamp": match.group(1),
                    "label": label,
                    "epoch": epoch_num,
                    "head": row_head,
                    "delta_t_sec": delta_t,
                    "cumulative_t_sec": cum_t,
                    "metrics": _extract_metrics_snippet(rest),
                }
            )

    # Steady-state speed: exclude Epoch 0 warm-up whenever later epochs exist
    steady_deltas = [
        e["delta_t_sec"]
        for e in entries
        if e["delta_t_sec"] is not None and e["epoch"] is not None and e["epoch"] > 0
    ]
    if steady_deltas:
        avg_dt_steady = sum(steady_deltas) / len(steady_deltas)
    else:
        ep0_deltas = [
            e["delta_t_sec"]
            for e in entries
            if e["delta_t_sec"] is not None and e["epoch"] == 0
        ]
        avg_dt_steady = (sum(ep0_deltas) / len(ep0_deltas)) if ep0_deltas else None

    epoch_entries = [e for e in entries if e["epoch"] is not None]
    current_epoch = epoch_entries[-1]["epoch"] if epoch_entries else None
    elapsed_sec = entries[-1]["cumulative_t_sec"] if entries else None
    last_metrics = entries[-1]["metrics"] if entries else "-"

    return {
        "exists": True,
        "entries": entries,
        "current_epoch": current_epoch,
        "elapsed_sec": elapsed_sec,
        "avg_dt_steady": avg_dt_steady,
        "stopping_triggered": stopping_triggered,
        "last_metrics": last_metrics,
    }


def inspect_mace_training(
    cfg: dict[str, Any],
    root_dir: str | Path,
    head: str = "Default",
    squeue_jobs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Inspect all configured MACE training seed folders."""
    r_dir = Path(root_dir)
    mt_cfg = cfg.get("blocks", {}).get("mace_training", {})
    if not mt_cfg:
        return {"configured": False, "runs": []}

    train_root = r_dir / mt_cfg.get("dirname", "06_MACE_TRAINING")
    max_epochs = int(mt_cfg.get("common_args", {}).get("max_num_epochs", 1100))
    slurm_out_name = str(mt_cfg.get("slurm", {}).get("output", "lammps.out"))
    slurm_err_name = str(mt_cfg.get("slurm", {}).get("error", "lammps.err"))
    job_name_tpl = str(mt_cfg.get("slurm", {}).get("job_name", "ft_seed_{{SEED}}"))
    valid_head_re = _valid_head_regex(head)

    runs_status: list[dict[str, Any]] = []
    for run in mt_cfg.get("runs", []):
        seed = run["seed"]
        run_id = run["id"]
        run_dir = train_root / f"run_seed_{seed}"
        if not run_dir.exists():
            alt_dir = train_root / f"run_{run_id}"
            if alt_dir.exists():
                run_dir = alt_dir

        log_path = run_dir / "mace_training.log"
        slurm_out_path = run_dir / slurm_out_name
        slurm_err_path = run_dir / slurm_err_name
        if not slurm_err_path.is_file() and slurm_err_name != "lammps.err":
            fallback_err = run_dir / "lammps.err"
            if fallback_err.is_file():
                slurm_err_path = fallback_err

        parsed = parse_mace_training_log(log_path, head=head)
        last_metrics = parsed["last_metrics"]

        slurm_done = False
        slurm_phase2 = False
        valid_head_matches: list[re.Match[str]] = []
        if slurm_out_path.is_file():
            slurm_text = slurm_out_path.read_text(encoding="utf-8", errors="replace")
            valid_head_matches = list(valid_head_re.finditer(slurm_text))
            if valid_head_matches or "Job completed successfully!" in slurm_text:
                slurm_done = True
            if "Starting final phase" in slurm_text:
                slurm_phase2 = True
            if last_metrics == "-" and valid_head_matches:
                vm = valid_head_matches[-1]
                vparts = [f"RMSE_E={vm.group(1)} meV/atom", f"RMSE_F={vm.group(2)} meV/A"]
                if vm.group(3):
                    vparts.append(f"RMSE_S={vm.group(3)}")
                last_metrics = ", ".join(vparts)

        err_has_crash = False
        if slurm_err_path.is_file():
            err_text = slurm_err_path.read_text(encoding="utf-8", errors="replace")
            err_has_crash = bool(_ERR_CRASH_RE.search(err_text))

        job_name = job_name_tpl.replace("{{SEED}}", str(seed)).replace("{{RUN_ID}}", str(run_id))
        sq_info = (squeue_jobs or {}).get(job_name)
        sq_state = sq_info["state"] if sq_info else None

        has_completed_epochs_or_metrics = (
            parsed["current_epoch"] is not None
            or parsed["last_metrics"] != "-"
            or bool(valid_head_matches)
        )

        if _is_slurm_failure_state(sq_state):
            status = "FAILED"
        elif err_has_crash and not has_completed_epochs_or_metrics:
            status = "FAILED"
        elif slurm_done:
            status = "DONE"
        elif not run_dir.exists() or (not parsed["exists"] and not slurm_phase2):
            status = "NOT_STARTED"
        elif parsed["stopping_triggered"] or slurm_phase2:
            status = "PHASE2"
        else:
            status = "RUNNING_P1"

        eta_max_sec: float | None = None
        if status == "DONE":
            eta_max_sec = 0.0
        elif status == "RUNNING_P1" and parsed["avg_dt_steady"] is not None and parsed["current_epoch"] is not None:
            remaining = max(0, max_epochs - parsed["current_epoch"])
            eta_max_sec = remaining * parsed["avg_dt_steady"]

        runs_status.append(
            {
                "id": run_id,
                "seed": seed,
                "name": run["name"],
                "run_dir": to_posix_path(run_dir),
                "status": status,
                "squeue_state": sq_state,
                "current_epoch": parsed["current_epoch"],
                "max_num_epochs": max_epochs,
                "avg_dt_steady_sec": parsed["avg_dt_steady"],
                "elapsed_sec": parsed["elapsed_sec"],
                "eta_max_sec": eta_max_sec,
                "last_metrics": last_metrics,
            }
        )

    return {
        "configured": True,
        "head": head,
        "max_num_epochs": max_epochs,
        "train_root": to_posix_path(train_root),
        "runs": runs_status,
    }


def _count_ener_steps(ener_path: Path) -> int:
    if not ener_path.is_file():
        return 0
    with open(ener_path, "r", encoding="utf-8", errors="replace") as handle:
        lines = sum(1 for _ in handle)
    return max(0, lines - 1)


def _count_skipped_frames(unit_dir: Path) -> int:
    skipped_path = unit_dir / "skipped_frames.txt"
    if not skipped_path.is_file():
        return 0
    with open(skipped_path, "r", encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def _inspect_reftraj_unit(
    unit_dir: Path,
    inp_name: str,
    cp2k_out_name: str,
    expected_total: int | None = None,
    squeue_state: str | None = None,
) -> dict[str, Any]:
    run_dirs = (
        sorted(
            [d for d in os.listdir(unit_dir) if (unit_dir / d).is_dir() and d.startswith("run_")],
            key=natural_sort_key,
        )
        if unit_dir.is_dir()
        else []
    )
    all_dirs = [unit_dir] + [unit_dir / d for d in run_dirs]

    root_inp = unit_dir / inp_name
    total_snaps: int | None = expected_total
    if root_inp.is_file():
        m_last = _LAST_SNAP_RE.search(root_inp.read_text(encoding="utf-8", errors="replace"))
        if m_last:
            total_snaps = int(m_last.group(1))

    max_done_snap = 0
    total_completed_steps = 0
    ener_mtimes: list[float] = []

    if unit_dir.is_dir():
        for dpath in all_dirs:
            proj = extract_project_name(dpath, inp_file=inp_name)
            inp_candidate = dpath / inp_name
            if not inp_candidate.is_file():
                inps = sorted(dpath.glob("*.inp"))
                inp_candidate = inps[0] if inps else inp_candidate

            first_snap = 1
            if inp_candidate.is_file():
                m_first = _FIRST_SNAP_RE.search(
                    inp_candidate.read_text(encoding="utf-8", errors="replace")
                )
                if m_first:
                    first_snap = int(m_first.group(1))

            if proj:
                ener_path = dpath / f"{proj}-1.ener"
            else:
                eners = sorted(dpath.glob("*-1.ener"))
                ener_path = eners[0] if eners else (dpath / "missing.ener")

            steps = _count_ener_steps(ener_path)
            if steps > 0:
                total_completed_steps += steps
                last_in_dir = first_snap + steps - 1
                if last_in_dir > max_done_snap:
                    max_done_snap = last_in_dir
                ener_mtimes.append(ener_path.stat().st_mtime)

    status_info = load_chunk_status(unit_dir) if unit_dir.is_dir() else None
    skipped_count = _count_skipped_frames(unit_dir)
    if status_info and status_info.get("skipped_count") is not None:
        skipped_count = max(skipped_count, int(status_info["skipped_count"]))
    if status_info and status_info.get("max_done_snap") is not None:
        max_done_snap = max(max_done_snap, int(status_info["max_done_snap"]))
    if total_snaps is None and status_info and status_info.get("last_snapshot"):
        total_snaps = int(status_info["last_snapshot"])

    if total_snaps is not None and total_snaps > 0:
        percent_done = min(100.0, (max_done_snap / total_snaps) * 100.0)
    else:
        percent_done = 0.0

    cp2k_out = unit_dir / cp2k_out_name
    completed_marker = False
    if cp2k_out.is_file():
        txt = cp2k_out.read_text(encoding="utf-8", errors="replace")
        if "Automation script completed successfully." in txt:
            completed_marker = True

    if status_info and status_info.get("status"):
        raw_status = str(status_info["status"]).upper()
    elif total_snaps is not None and max_done_snap >= total_snaps:
        raw_status = "COMPLETED"
    elif completed_marker and max_done_snap > 0:
        raw_status = "COMPLETED"
    elif max_done_snap > 0 or (unit_dir / "output").exists():
        raw_status = "RUNNING"
    else:
        raw_status = "NOT_STARTED"

    sec_per_snap: float | None = None
    eta_sec: float | None = None
    if len(ener_mtimes) >= 2 and total_completed_steps > 0:
        span = max(ener_mtimes) - min(ener_mtimes)
        if span > 0:
            sec_per_snap = span / total_completed_steps
            if raw_status == "RUNNING" and total_snaps is not None:
                eta_sec = max(0, total_snaps - max_done_snap) * sec_per_snap
    elif raw_status in ("COMPLETED", "DONE"):
        eta_sec = 0.0

    return {
        "raw_status": raw_status,
        "squeue_state": squeue_state,
        "max_done_snap": max_done_snap,
        "total_snaps": total_snaps,
        "percent_done": percent_done,
        "restart_count": len(run_dirs),
        "skipped_count": skipped_count,
        "sec_per_snap": sec_per_snap,
        "eta_sec": eta_sec,
    }


def inspect_cp2k_reftraj(
    cfg: dict[str, Any],
    root_dir: str | Path,
    squeue_jobs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Inspect CP2K REFTRAJ (single-chunk or parallel chunk_*) directories."""
    r_dir = Path(root_dir)
    ref_cfg = cfg.get("blocks", {}).get("cp2k_reftraj", {})
    if not ref_cfg:
        return {"configured": False}

    ref_dir = r_dir / ref_cfg.get("dirname", "04_REFTRAJ")
    inp_name = ref_cfg.get("inp_file", "intermediate_reftraj.inp")
    cp2k_out_name = str(ref_cfg.get("slurm", {}).get("output", "cp2k.out"))
    base_job_name = str(ref_cfg.get("slurm", {}).get("job_name", "reftraj"))
    sq_info = (squeue_jobs or {}).get(base_job_name)

    if not ref_dir.exists():
        return {
            "configured": True,
            "chunk_mode": "single",
            "n_chunks": 1,
            "chunks": [],
            "reftraj_dir": to_posix_path(ref_dir),
            "status": "NOT_STARTED",
            "squeue_state": sq_info["state"] if sq_info else None,
            "max_done_snap": 0,
            "total_snaps": None,
            "percent_done": 0.0,
            "restart_count": 0,
            "skipped_count": 0,
            "sec_per_snap": None,
            "eta_sec": None,
        }

    manifest = load_chunks_manifest(ref_dir)
    manifest_chunks = (manifest or {}).get("chunks", [])
    disk_chunk_dirs = sorted(
        [d for d in os.listdir(ref_dir) if (ref_dir / d).is_dir() and d.startswith("chunk_")],
        key=natural_sort_key,
    )

    is_multi = (len(manifest_chunks) > 1) or bool(disk_chunk_dirs)
    if not is_multi:
        unit = _inspect_reftraj_unit(
            ref_dir,
            inp_name=inp_name,
            cp2k_out_name=cp2k_out_name,
            squeue_state=sq_info["state"] if sq_info else None,
        )
        single_status = "DONE" if unit["raw_status"] == "COMPLETED" else unit["raw_status"]
        return {
            "configured": True,
            "chunk_mode": "single",
            "n_chunks": 1,
            "chunks": [],
            "reftraj_dir": to_posix_path(ref_dir),
            "status": single_status,
            "squeue_state": unit["squeue_state"],
            "max_done_snap": unit["max_done_snap"],
            "total_snaps": unit["total_snaps"],
            "percent_done": unit["percent_done"],
            "restart_count": unit["restart_count"],
            "skipped_count": unit["skipped_count"],
            "sec_per_snap": unit["sec_per_snap"],
            "eta_sec": unit["eta_sec"],
        }

    # Multi-chunk inspection
    chunk_specs: list[tuple[str, Path, int | None]] = []
    if len(manifest_chunks) > 1:
        for ch in manifest_chunks:
            cid = str(ch["chunk_id"])
            rel = str(ch.get("rel_dir", cid))
            exp_tot = int(ch["n_frames"]) if ch.get("n_frames") is not None else None
            chunk_specs.append((cid, ref_dir / rel, exp_tot))
    else:
        for cname in disk_chunk_dirs:
            chunk_specs.append((cname, ref_dir / cname, None))

    chunk_rows: list[dict[str, Any]] = []
    total_done = 0
    total_snaps_sum = 0
    has_unknown_total = False
    total_restarts = 0
    total_skipped = 0
    statuses: list[str] = []

    for cid, cdir, exp_tot in chunk_specs:
        c_sq = (squeue_jobs or {}).get(f"{base_job_name}_{cid}")
        unit = _inspect_reftraj_unit(
            cdir,
            inp_name=inp_name,
            cp2k_out_name=cp2k_out_name,
            expected_total=exp_tot,
            squeue_state=c_sq["state"] if c_sq else None,
        )
        total_done += int(unit["max_done_snap"])
        if unit["total_snaps"] is not None:
            total_snaps_sum += int(unit["total_snaps"])
        else:
            has_unknown_total = True
        total_restarts += int(unit["restart_count"])
        total_skipped += int(unit["skipped_count"])
        statuses.append(unit["raw_status"])
        chunk_rows.append(
            {
                "chunk_id": cid,
                "rel_dir": cid,
                "status": unit["raw_status"],
                "squeue_state": unit["squeue_state"],
                "done_snaps": unit["max_done_snap"],
                "total_snaps": unit["total_snaps"],
                "percent_done": unit["percent_done"],
                "restart_count": unit["restart_count"],
                "skipped_count": unit["skipped_count"],
            }
        )

    eff_total = None if has_unknown_total else total_snaps_sum
    agg_pct = min(100.0, (total_done / eff_total) * 100.0) if eff_total else 0.0
    if statuses and all(s == "COMPLETED" for s in statuses):
        agg_status = "DONE"
    elif any(s == "FAILED_FATAL" for s in statuses):
        agg_status = "FAILED_FATAL"
    elif any(s == "RUNNING" or s == "RESUBMITTED" for s in statuses):
        agg_status = "RUNNING"
    elif any(s == "TIMED_OUT_PARTIAL" for s in statuses):
        agg_status = "TIMED_OUT_PARTIAL"
    elif any(s == "COMPLETED" for s in statuses):
        agg_status = "RUNNING"
    else:
        agg_status = "NOT_STARTED"

    return {
        "configured": True,
        "chunk_mode": "multi",
        "n_chunks": len(chunk_rows),
        "chunks": chunk_rows,
        "reftraj_dir": to_posix_path(ref_dir),
        "status": agg_status,
        "squeue_state": None,
        "max_done_snap": total_done,
        "total_snaps": eff_total,
        "percent_done": agg_pct,
        "restart_count": total_restarts,
        "skipped_count": total_skipped,
        "sec_per_snap": None,
        "eta_sec": None,
    }


def collect_monitor_snapshot(
    cfg: dict[str, Any],
    root_dir: str | Path,
    only: str = "all",
    head: str = "Default",
    use_squeue: bool = True,
) -> dict[str, Any]:
    """Collect a read-only monitoring snapshot for MACE training and/or CP2K REFTRAJ."""
    squeue_jobs = query_squeue_jobs(enabled=use_squeue)
    snapshot: dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root_dir": to_posix_path(Path(root_dir).resolve()),
        "only": only,
        "squeue_active": bool(squeue_jobs),
    }
    if only in ("all", "training"):
        snapshot["mace_training"] = inspect_mace_training(
            cfg, root_dir, head=head, squeue_jobs=squeue_jobs
        )
    if only in ("all", "reftraj"):
        snapshot["cp2k_reftraj"] = inspect_cp2k_reftraj(
            cfg, root_dir, squeue_jobs=squeue_jobs
        )
    return snapshot


def format_monitor_report(snapshot: dict[str, Any]) -> str:
    """Format monitor snapshot into a compact readable terminal report."""
    lines = [
        "==========================================================================================",
        f"LEYLA MONITOR ({snapshot['timestamp']}) | Root: {snapshot['root_dir']}",
        "==========================================================================================",
    ]

    mt = snapshot.get("mace_training")
    if mt and mt.get("configured"):
        lines.append(f"[MACE TRAINING] head={mt['head']} | max_num_epochs={mt['max_num_epochs']}")
        headers = [
            "Seed/Run",
            "Status",
            "Epoch",
            "s/ep (ep>0)",
            "Elapsed",
            "ETA (max)",
            "Last Metrics",
        ]
        rows: list[list[str]] = []
        for r in mt["runs"]:
            seed_lbl = f"seed_{r['seed']} (#{r['id']})"
            status_lbl = r["status"] + (f" ({r['squeue_state']})" if r["squeue_state"] else "")
            ep_lbl = str(r["current_epoch"]) if r["current_epoch"] is not None else "-"
            dt_lbl = f"{r['avg_dt_steady_sec']:.2f}s" if r["avg_dt_steady_sec"] is not None else "-"
            el_lbl = format_duration(r["elapsed_sec"])
            eta_lbl = format_duration(r["eta_max_sec"])
            rows.append([seed_lbl, status_lbl, ep_lbl, dt_lbl, el_lbl, eta_lbl, str(r["last_metrics"])])

        col_widths = [
            max([len(headers[i]), *[len(row[i]) for row in rows]]) for i in range(6)
        ]
        sep = "  "
        header_line = sep.join(f"{headers[i]:<{col_widths[i]}}" for i in range(6)) + sep + headers[6]
        rule_len = max(90, len(header_line))
        lines.append(header_line)
        lines.append("-" * rule_len)
        for row in rows:
            lines.append(sep.join(f"{row[i]:<{col_widths[i]}}" for i in range(6)) + sep + row[6])
        lines.append("")

    ref = snapshot.get("cp2k_reftraj")
    if ref and ref.get("configured"):
        if ref.get("chunk_mode") == "multi" and ref.get("chunks"):
            lines.append(
                f"[CP2K REFTRAJ] chunks={ref['n_chunks']} | overall={ref['status']}"
            )
            ch_headers = ["Chunk", "Status", "Done/Total", "%", "Restarts", "Skipped"]
            ch_rows: list[list[str]] = []
            for ch in ref["chunks"]:
                c_tot = str(ch["total_snaps"]) if ch["total_snaps"] is not None else "?"
                c_st = ch["status"] + (f" ({ch['squeue_state']})" if ch["squeue_state"] else "")
                c_prog = f"{ch['done_snaps']}/{c_tot}"
                ch_rows.append(
                    [
                        str(ch["chunk_id"]),
                        c_st,
                        c_prog,
                        f"{ch['percent_done']:.1f}%",
                        str(ch["restart_count"]),
                        str(ch["skipped_count"]),
                    ]
                )
            tot_lbl = str(ref["total_snaps"]) if ref["total_snaps"] is not None else "?"
            tot_prog = f"{ref['max_done_snap']}/{tot_lbl}"
            tot_row = [
                "TOTAL",
                str(ref["status"]),
                tot_prog,
                f"{ref['percent_done']:.1f}%",
                str(ref["restart_count"]),
                str(ref["skipped_count"]),
            ]
            all_ch_rows = ch_rows + [tot_row]
            ch_widths = [
                max([len(ch_headers[i]), *[len(r[i]) for r in all_ch_rows]]) for i in range(6)
            ]
            sep = "  "
            ch_header_line = sep.join(
                f"{ch_headers[i]:<{ch_widths[i]}}" if i < 3 else f"{ch_headers[i]:>{ch_widths[i]}}"
                for i in range(6)
            )
            ch_rule_len = max(78, len(ch_header_line))
            lines.append(ch_header_line)
            lines.append("-" * ch_rule_len)
            for r in ch_rows:
                lines.append(
                    sep.join(
                        f"{r[i]:<{ch_widths[i]}}" if i < 3 else f"{r[i]:>{ch_widths[i]}}"
                        for i in range(6)
                    )
                )
            lines.append("-" * ch_rule_len)
            lines.append(
                sep.join(
                    f"{tot_row[i]:<{ch_widths[i]}}" if i < 3 else f"{tot_row[i]:>{ch_widths[i]}}"
                    for i in range(6)
                )
            )
            lines.append("")
        else:
            tot_lbl = str(ref["total_snaps"]) if ref["total_snaps"] is not None else "?"
            status_lbl = ref["status"] + (f" ({ref['squeue_state']})" if ref["squeue_state"] else "")
            rate_lbl = f"{ref['sec_per_snap']:.2f} s/snap" if ref["sec_per_snap"] is not None else "-"
            eta_lbl = format_duration(ref["eta_sec"])
            skipped_str = (
                f" | Skipped: {ref['skipped_count']}" if ref.get("skipped_count") else ""
            )
            lines.append("[CP2K REFTRAJ]")
            lines.append(
                f"  Status: {status_lbl} | Progress: {ref['max_done_snap']}/{tot_lbl} "
                f"({ref['percent_done']:.1f}%) | Restarts (run_*): {ref['restart_count']}"
                f"{skipped_str} | Speed: {rate_lbl} | ETA: {eta_lbl}"
            )
            lines.append("")

    lines.append("==========================================================================================")
    return "\n".join(lines)
