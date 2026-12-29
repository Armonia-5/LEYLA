"""Base block interface and explicit execution context for LEYLA pipeline blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from leyla.core.config import get_block_config, resolve_slurm_config
from leyla.core.slurm import SlurmRunner
from leyla.core.utils import find_file, stage_file, to_posix_path


@dataclass
class BlockContext:
    """Explicit runtime context passed to a block's run() method."""

    config: dict[str, Any]
    root_dir: Path
    work_dir: Path
    config_path: Path
    src_dir: Path
    inputs: dict[str, Path] = field(default_factory=dict)
    produced_artifacts: dict[str, Path] = field(default_factory=dict)
    dry_run: bool = False
    slurm_runner: SlurmRunner = field(default_factory=SlurmRunner)
    slurm_dependency: str | None = None


@dataclass
class BlockResult:
    """Structured result returned by every block execution."""

    block_name: str
    work_dir: Path
    artifacts: dict[str, Path]
    submitted_jobs: list[dict[str, str]]
    dry_run: bool
    metadata: dict[str, Any] = field(default_factory=dict)
    jobs_completed: bool = False

    @property
    def job_ids(self) -> list[str]:
        """Return ordered non-empty SLURM job IDs submitted by this block."""
        return [
            str(entry["job_id"])
            for entry in self.submitted_jobs
            if entry.get("job_id")
        ]


class BaseBlock(ABC):
    """Abstract base class for all main and transversal LEYLA pipeline blocks."""

    name: str = ""
    category: str = "main"  # "main" or "transversal"
    description: str = ""
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    default_dirname: str = ""

    def get_block_config(self, ctx: BlockContext) -> dict[str, Any]:
        """Return this block's YAML configuration dictionary."""
        return get_block_config(ctx.config, self.name)

    def get_slurm_config(self, ctx: BlockContext) -> dict[str, Any]:
        """Return the resolved SLURM configuration for this block."""
        return resolve_slurm_config(ctx.config, self.name)

    def resolve_input(
        self,
        ctx: BlockContext,
        artifact_type: str,
        fallback_path: Path,
    ) -> Path:
        """Resolve an input artifact from explicit ctx.inputs, upstream produced_artifacts, or fallback."""
        if artifact_type in ctx.inputs:
            return Path(ctx.inputs[artifact_type])
        if artifact_type in ctx.produced_artifacts:
            return Path(ctx.produced_artifacts[artifact_type])
        return Path(fallback_path)

    def check_upstream_inputs(self, ctx: BlockContext) -> list[Path]:
        """Return missing required input paths on disk when starting from this block."""
        return []

    def stage_custom_job_script_if_configured(
        self,
        ctx: BlockContext,
        slurm_cfg: dict[str, Any],
        dst_script_path: Path,
    ) -> bool:
        """Copy a user-provided custom_job_script if configured; return True if used."""
        custom_script = slurm_cfg.get("custom_job_script")
        if not custom_script:
            return False
        src_script = find_file(custom_script, ctx.root_dir, ctx.src_dir)
        stage_file(src_script, dst_script_path)
        return True

    def write_normalized_config_snapshot(self, ctx: BlockContext, dst_dir: Path) -> Path:
        """Stage the active config file into the block's working directory."""
        dst_cfg = Path(dst_dir) / "leyla_config.yaml"
        stage_file(ctx.config_path, dst_cfg)
        return dst_cfg

    @abstractmethod
    def run(self, ctx: BlockContext) -> BlockResult:
        """Execute (or dry-run) the block in ctx.work_dir and return a BlockResult."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} name={self.name!r} category={self.category!r} "
            f"requires={self.requires} produces={self.produces}>"
        )


def format_artifact_summary(artifacts: dict[str, Path]) -> str:
    """Format produced artifact paths using POSIX slashes for readable logs."""
    return ", ".join(f"{k}={to_posix_path(v)}" for k, v in artifacts.items())
