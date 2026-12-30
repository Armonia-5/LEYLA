"""Pipeline orchestrator executing validated sequences of LEYLA blocks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import uuid

from leyla.blocks.base import BlockContext, BlockResult, format_artifact_summary
from leyla.core.registry import BlockRegistry
from leyla.core.slurm import SlurmRunner
from leyla.core.state import record_block_execution
from leyla.core.utils import log, to_posix_path


def format_afterok_dependency(job_ids: Sequence[str]) -> str | None:
    """Format an SLURM --dependency=afterok:<id0>:<id1>... expression from job IDs."""
    valid = [str(jid).strip() for jid in job_ids if jid is not None and str(jid).strip()]
    if not valid:
        return None
    return "afterok:" + ":".join(valid)


class PipelineOrchestrator:
    """Validates block contracts, checks upstream inputs, and runs blocks in sequence."""

    def __init__(
        self,
        registry: BlockRegistry,
        config: dict[str, Any],
        root_dir: str | Path,
        config_path: str | Path,
        src_dir: str | Path | None = None,
        dry_run: bool = False,
        slurm_runner: SlurmRunner | None = None,
    ) -> None:
        self.registry = registry
        self.config = config
        self.root_dir = Path(root_dir).resolve()
        self.config_path = Path(config_path).resolve()
        self.src_dir = (
            Path(src_dir).resolve()
            if src_dir is not None
            else Path(__file__).resolve().parents[2]
        )
        self.dry_run = dry_run
        self.slurm_runner = slurm_runner or SlurmRunner()

    def _resolve_work_dir(
        self,
        block_name: str,
        default_dirname: str,
        work_dirs: dict[str, Path] | None = None,
    ) -> Path:
        if work_dirs and block_name in work_dirs:
            return Path(work_dirs[block_name])
        block_cfg = self.config.get("blocks", {}).get(block_name, {})
        dirname = block_cfg.get("dirname") or default_dirname
        return self.root_dir / dirname

    def run(
        self,
        block_names: list[str],
        initial_inputs: dict[str, Path] | None = None,
        work_dirs: dict[str, Path] | None = None,
    ) -> list[BlockResult]:
        """Validate contracts and run all blocks in `block_names` sequentially."""
        # 1. Validate inter-block contracts BEFORE creating any folder or submitting any job
        self.registry.validate_sequence(block_names)

        # Fail-fast pre-flight checks before launching any upstream SLURM job
        fill_cfg = self.config.get("blocks", {}).get("colvar_fill", {})
        fill_enabled = bool(fill_cfg.get("enabled", False))
        if "colvar_fill" in block_names and fill_enabled:
            from leyla.core.colvar import parse_colvar_file
            from leyla.core.utils import find_file

            cf_path = find_file(str(fill_cfg.get("colvar_file", "COLVAR")), self.root_dir, self.src_dir)
            if not cf_path.is_file():
                raise FileNotFoundError(
                    f"colvar_fill.enabled=true requires an existing COLVAR file, but '{cf_path}' was not found."
                )
            parse_colvar_file(cf_path, stride=int(fill_cfg.get("colvar_stride", 1)))

        if "cp2k_reftraj" in block_names:
            ref_cfg = self.config.get("blocks", {}).get("cp2k_reftraj", {})
            if ref_cfg.get("max_frames_per_chunk") is not None:
                c_idx = block_names.index("cp2k_reftraj")
                has_upstream_async = (
                    "soap_filter" in block_names[:c_idx]
                    or ("colvar_fill" in block_names[:c_idx] and fill_enabled)
                )
                if has_upstream_async and not self.dry_run:
                    raise ValueError(
                        "Cannot use blocks.cp2k_reftraj.max_frames_per_chunk when chaining after "
                        "soap_filter/colvar_fill. Use a fixed blocks.cp2k_reftraj.n_chunks instead."
                    )

        # 2. Check upstream disk inputs for the entry block when starting mid-pipeline or at step 1
        first_block = self.registry.get(block_names[0])
        first_work_dir = self._resolve_work_dir(
            first_block.name, first_block.default_dirname, work_dirs
        )
        first_ctx = BlockContext(
            config=self.config,
            root_dir=self.root_dir,
            work_dir=first_work_dir,
            config_path=self.config_path,
            src_dir=self.src_dir,
            inputs=dict(initial_inputs or {}),
            produced_artifacts=dict(initial_inputs or {}),
            dry_run=self.dry_run,
            slurm_runner=self.slurm_runner,
        )
        missing_inputs = first_block.check_upstream_inputs(first_ctx)
        if missing_inputs:
            missing_desc = ", ".join(to_posix_path(p) for p in missing_inputs)
            if self.dry_run:
                log(
                    f"[DRY-RUN] [WARNING] Missing upstream input(s) for '{first_block.name}': {missing_desc}",
                    "WARNING",
                )
            else:
                raise FileNotFoundError(
                    f"Missing upstream input(s) for starting block '{first_block.name}': {missing_desc}"
                )

        # 3. Execute blocks sequentially, propagating produced artifacts & multi-job dependencies
        produced: dict[str, Path] = dict(initial_inputs or {})
        results: list[BlockResult] = []
        prev_job_ids: list[str] = []
        invocation_id = uuid.uuid4().hex[:12]

        for idx, name in enumerate(block_names):
            if name == "colvar_fill" and not fill_enabled:
                log("Skipping optional block 'colvar_fill' (blocks.colvar_fill.enabled is false).")
                continue

            block = self.registry.get(name)
            work_dir = self._resolve_work_dir(block.name, block.default_dirname, work_dirs)
            dep_str = format_afterok_dependency(prev_job_ids)
            ctx = BlockContext(
                config=self.config,
                root_dir=self.root_dir,
                work_dir=work_dir,
                config_path=self.config_path,
                src_dir=self.src_dir,
                inputs=dict(initial_inputs or {}) if idx == 0 else {},
                produced_artifacts=dict(produced),
                dry_run=self.dry_run,
                slurm_runner=self.slurm_runner,
                slurm_dependency=dep_str,
            )

            try:
                result = block.run(ctx)
            except Exception:
                if not self.dry_run:
                    record_block_execution(
                        self.root_dir,
                        config=self.config,
                        config_path=self.config_path,
                        block_name=block.name,
                        work_dir=work_dir,
                        status="FAILED",
                        job_ids=(),
                        invocation_id=invocation_id,
                    )
                raise

            results.append(result)
            produced.update(result.artifacts)
            # In LIVE mode, jobs already awaited by wait_for_jobs() must NOT be passed
            # as --dependency=afterok:... to the next block (slurmctld purges finished jobs
            # after MinJobAge). In --dry-run, keep synthetic DRYRUN IDs for DAG preview.
            if self.dry_run or not result.jobs_completed:
                prev_job_ids = result.job_ids
            else:
                prev_job_ids = []

            if not self.dry_run:
                recorded_status = "SUBMITTED" if result.job_ids else "DONE"
                record_block_execution(
                    self.root_dir,
                    config=self.config,
                    config_path=self.config_path,
                    block_name=block.name,
                    work_dir=work_dir,
                    status=recorded_status,
                    job_ids=result.job_ids,
                    invocation_id=invocation_id,
                )

        if self.dry_run:
            self._print_dry_run_summary(results)

        return results

    def _print_dry_run_summary(self, results: list[BlockResult]) -> None:
        print("\n" + "=" * 72)
        print("LEYLA DRY-RUN SUMMARY (no sbatch / sacct calls executed)")
        print("=" * 72)
        for res in results:
            jobs_str = (
                ", ".join(f"{j['script']} -> {j['job_id']}" for j in res.submitted_jobs)
                if res.submitted_jobs
                else "in-process (no SLURM job)"
            )
            art_str = format_artifact_summary(res.artifacts)
            print(f"- Block      : {res.block_name}")
            print(f"  Work dir   : {to_posix_path(res.work_dir)}")
            print(f"  SLURM jobs : {jobs_str}")
            print(f"  Artifacts  : {art_str}")
        print("=" * 72 + "\n")
