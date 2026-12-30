"""Centralized SLURM script rendering, job submission, sacct polling, and dry-run support."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from leyla.core.utils import log, to_posix_path, write_text_lf

FAILED_SLURM_STATES = frozenset(
    {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}
)


def render_sbatch_headers(
    slurm_cfg: dict[str, Any],
    job_name_override: str | None = None,
) -> str:
    """Render #SBATCH directives from a resolved SLURM configuration dictionary."""
    lines: list[str] = []

    if slurm_cfg.get("nodes") is not None:
        lines.append(f"#SBATCH -N {slurm_cfg['nodes']}")
    if slurm_cfg.get("ntasks") is not None:
        lines.append(f"#SBATCH --ntasks={slurm_cfg['ntasks']}")
    if slurm_cfg.get("ntasks_per_node") is not None:
        lines.append(f"#SBATCH --ntasks-per-node={slurm_cfg['ntasks_per_node']}")
    if slurm_cfg.get("cpus_per_task") is not None:
        lines.append(f"#SBATCH --cpus-per-task={slurm_cfg['cpus_per_task']}")
    if slurm_cfg.get("gres"):
        lines.append(f"#SBATCH --gres={slurm_cfg['gres']}")
    if slurm_cfg.get("mem"):
        lines.append(f"#SBATCH --mem={slurm_cfg['mem']}")
    if slurm_cfg.get("time"):
        lines.append(f"#SBATCH --time={slurm_cfg['time']}")
    if slurm_cfg.get("error"):
        lines.append(f"#SBATCH --error={to_posix_path(slurm_cfg['error'])}")
    if slurm_cfg.get("output"):
        lines.append(f"#SBATCH --output={to_posix_path(slurm_cfg['output'])}")
    if slurm_cfg.get("account"):
        lines.append(f"#SBATCH --account={slurm_cfg['account']}")
    if slurm_cfg.get("partition"):
        lines.append(f"#SBATCH --partition={slurm_cfg['partition']}")
    if slurm_cfg.get("qos"):
        lines.append(f"#SBATCH --qos={slurm_cfg['qos']}")

    job_name = job_name_override or slurm_cfg.get("job_name")
    if job_name:
        lines.append(f"#SBATCH --job-name={job_name}")

    if slurm_cfg.get("mail_user"):
        lines.append(f"#SBATCH --mail-user={slurm_cfg['mail_user']}")
    if slurm_cfg.get("mail_type"):
        lines.append(f"#SBATCH --mail-type={slurm_cfg['mail_type']}")
    if slurm_cfg.get("signal"):
        lines.append(f"#SBATCH --signal={slurm_cfg['signal']}")

    return "\n".join(lines)


def render_module_loads(modules: list[str] | tuple[str, ...] | None) -> str:
    """Render `module load <name>` statements."""
    if not modules:
        return ""
    return "\n".join(f"module load {mod}" for mod in modules if mod)


def render_slurm_script(
    slurm_cfg: dict[str, Any],
    body: str,
    extra_env: dict[str, str] | None = None,
    job_name_override: str | None = None,
) -> str:
    """Render a complete SLURM bash script with LF line endings and POSIX paths."""
    sections: list[str] = ["#!/bin/bash"]

    headers = render_sbatch_headers(slurm_cfg, job_name_override=job_name_override)
    if headers:
        sections.append(headers)

    mod_block = render_module_loads(slurm_cfg.get("modules"))
    if mod_block:
        sections.append("")
        sections.append(mod_block)

    env_activate = slurm_cfg.get("env_activate")
    if env_activate:
        sections.append("")
        sections.append(f"source {to_posix_path(env_activate)}")

    env_vars: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    if extra_env:
        env_vars.update(extra_env)

    sections.append("")
    for k, v in env_vars.items():
        sections.append(f"export {k}={v}")

    sections.append("")
    sections.append(body.rstrip("\r\n"))
    return "\n".join(sections) + "\n"


def write_slurm_script(path: str | Path, content: str) -> Path:
    """Write a SLURM script with strict LF line endings and executable permissions on POSIX."""
    out_path = write_text_lf(path, content)
    if os.name != "nt":
        try:
            os.chmod(out_path, 0o755)
        except OSError:
            pass
    return out_path


class SlurmRunner:
    """Handles SLURM submission and sacct polling with first-class dry-run support."""

    def submit_job(
        self,
        job_file: str | Path,
        work_dir: str | Path,
        dry_run: bool = False,
        dependency: str | None = None,
    ) -> str:
        """Submit a SLURM script via sbatch (or log and return synthetic ID in dry-run)."""
        job_name = Path(job_file).name
        work_path = Path(work_dir)
        dep_flag = f"--dependency={dependency} " if dependency else ""

        if dry_run:
            log(
                f"[DRY-RUN] Would submit: sbatch {dep_flag}{job_name} "
                f"(cwd={to_posix_path(work_path)})"
            )
            return f"DRYRUN:{work_path.name}/{job_name}"

        cmd = ["sbatch"]
        if dependency:
            cmd.append(f"--dependency={dependency}")
        cmd.append(job_name)

        log(f"Submitting job '{job_name}' in folder {work_path} ({' '.join(cmd)})...")
        try:
            res = subprocess.run(
                cmd,
                cwd=str(work_path),
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Error submitting SLURM job '{job_name}':\n{exc.stderr}") from exc

        match = re.search(r"Submitted batch job (\d+)", res.stdout)
        if not match:
            raise RuntimeError(f"Unable to extract Job ID from sbatch output: {res.stdout}")

        job_id = match.group(1)
        log(f"Job submitted with ID: {job_id}")
        return job_id

    def get_job_status(self, job_id: str) -> str:
        """Query the current state of a SLURM job via sacct."""
        try:
            res = subprocess.run(
                ["sacct", "-j", str(job_id), "--format=State", "-n"],
                capture_output=True,
                text=True,
            )
            lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
            if not lines:
                return "RUNNING"
            return lines[0].split()[0]
        except Exception as exc:
            log(f"Error checking status for Job {job_id}: {exc}", "WARNING")
            return "RUNNING"

    def wait_for_jobs(
        self,
        job_dict: dict[str, str],
        poll_interval: int = 30,
        dry_run: bool = False,
    ) -> None:
        """Poll SLURM jobs until all complete; raise RuntimeError if any job fails."""
        if not job_dict:
            return

        if dry_run:
            log(f"[DRY-RUN] Skipping sacct wait for {len(job_dict)} simulated job(s).")
            return

        pending_jobs = dict(job_dict)
        log(f"Starting monitoring of {len(pending_jobs)} SLURM jobs...")

        while pending_jobs:
            time.sleep(poll_interval)
            completed_this_cycle: list[str] = []

            for job_id, info in pending_jobs.items():
                status = self.get_job_status(job_id)
                if status == "COMPLETED":
                    log(f"Job {job_id} ({info}) COMPLETED successfully!")
                    completed_this_cycle.append(job_id)
                elif status in FAILED_SLURM_STATES:
                    raise RuntimeError(
                        f"CRASH DETECTED: Job {job_id} ({info}) terminated with status '{status}'. "
                        "Interrupting pipeline!"
                    )

            for job_id in completed_this_cycle:
                del pending_jobs[job_id]

        log("All monitored jobs completed successfully!")
