"""CLI entry point (`leyla`) for listing blocks and running validated pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from leyla import __version__
from leyla.core.checker import format_check_report, run_preflight_checks
from leyla.core.cleaner import execute_clean_plan, format_clean_report
from leyla.core.config import ConfigError, load_config
from leyla.core.monitor import collect_monitor_snapshot, format_monitor_report
from leyla.core.orchestrator import PipelineOrchestrator
from leyla.core.registry import ContractValidationError, get_default_registry
from leyla.core.state import collect_status_report, format_status_report
from leyla.core.utils import find_file, log, print_banner, to_posix_path


def _add_selector_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--from",
        dest="from_block",
        type=str,
        default=None,
        help="Starting block name in the main pipeline",
    )
    parser.add_argument(
        "--to",
        dest="to_block",
        type=str,
        default=None,
        help="Ending block name in the main pipeline",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        type=str,
        default=None,
        help="Explicit ordered list of block names to execute",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        choices=range(1, 9),
        help="Legacy 1-based starting step (1-8)",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        choices=range(1, 9),
        help="Legacy 1-based ending step (1-8)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="leyla_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Working root directory where step folders are created (default: current directory)",
    )


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    _add_selector_arguments(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate contracts/configs and render inputs & SLURM scripts without submitting jobs",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leyla",
        description="LEYLA V2: Modular Active-Learning Pipeline Orchestrator",
    )
    parser.add_argument("--version", action="version", version=f"leyla {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "list",
        help="List all registered main and transversal blocks with I/O contracts",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Validate contracts and run a contiguous range or explicit list of blocks",
    )
    _add_run_arguments(run_parser)

    check_parser = subparsers.add_parser(
        "check",
        help="Run fast read-only pre-flight validation on config, chemistry, and inputs",
    )
    _add_selector_arguments(check_parser)
    check_parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as errors (exit code 1)",
    )
    check_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )

    monitor_parser = subparsers.add_parser(
        "monitor",
        help="Monitor live/offline progress and ETA of MACE training and CP2K REFTRAJ",
    )
    monitor_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (auto-discovers project root up to 3 parent levels when omitted)",
    )
    monitor_parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Working root directory containing step folders (default: current directory)",
    )
    monitor_parser.add_argument(
        "--only",
        choices=("all", "training", "reftraj"),
        default="all",
        help="Which section(s) to monitor",
    )
    monitor_parser.add_argument(
        "--head",
        type=str,
        default="Default",
        help="MACE head name to monitor in mace_training.log (default: Default)",
    )
    monitor_parser.add_argument(
        "--watch",
        type=float,
        default=None,
        help="Refresh interval in seconds (runs until Ctrl+C)",
    )
    monitor_parser.add_argument(
        "--no-squeue",
        action="store_true",
        help="Disable calling squeue (pure log inspection)",
    )
    monitor_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )

    status_parser = subparsers.add_parser(
        "status",
        help="Inspect provenance state (leyla_state.json), config drift, and Frame Funnel",
    )
    status_parser.add_argument(
        "--config",
        type=str,
        default="leyla_config.yaml",
        help="Path to YAML configuration file",
    )
    status_parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Working root directory containing step folders (default: current directory)",
    )
    status_parser.add_argument(
        "--sync",
        action="store_true",
        help="Consolidate on-disk artifacts/metrics atomically into leyla_state.json",
    )
    status_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )

    clean_parser = subparsers.add_parser(
        "clean",
        help="Safely clean regenerable heavy $SCRATCH intermediates (dry-run by default)",
    )
    clean_parser.add_argument(
        "--config",
        type=str,
        default="leyla_config.yaml",
        help="Path to YAML configuration file",
    )
    clean_parser.add_argument(
        "--root",
        type=str,
        default=".",
        help="Working root directory containing step folders (default: current directory)",
    )
    clean_parser.add_argument(
        "--profile",
        choices=("safe", "deep"),
        default="safe",
        help="Cleanup profile preset (default: safe)",
    )
    clean_parser.add_argument(
        "--include",
        nargs="+",
        default=[],
        help="Promote specific group code(s) to DELETE",
    )
    clean_parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        help="Force specific group code(s) to KEEP (overrides --profile/--include)",
    )
    clean_parser.add_argument(
        "--ignore-gates",
        action="store_true",
        help="Allow deleting gated groups even if downstream validation artifacts are absent",
    )
    clean_mode = clean_parser.add_mutually_exclusive_group()
    clean_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deletions without removing anything (default behavior)",
    )
    clean_mode.add_argument(
        "--apply",
        action="store_true",
        help="Execute deletions (without --apply, runs strictly as read-only dry-run)",
    )
    clean_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )

    return parser


def handle_list() -> int:
    registry = get_default_registry()
    main_blocks = registry.list_blocks(category="main")
    transversal_blocks = registry.list_blocks(category="transversal")

    print("MAIN PIPELINE BLOCKS:")
    for idx, blk in enumerate(main_blocks, start=1):
        req = ", ".join(blk.requires) if blk.requires else "-"
        prod = ", ".join(blk.produces) if blk.produces else "-"
        print(
            f"  {idx}. {blk.name:<18} [{blk.default_dirname:<18}] "
            f"in=({req}) -> out=({prod})"
        )
        print(f"     {blk.description}")

    print("\nTRANSVERSAL BLOCKS:")
    if not transversal_blocks:
        print("  (none registered in v2.0.0-alpha.1)")
    else:
        for blk in transversal_blocks:
            req = ", ".join(blk.requires) if blk.requires else "-"
            prod = ", ".join(blk.produces) if blk.produces else "-"
            print(f"  - {blk.name:<18} [{blk.default_dirname:<18}] in=({req}) -> out=({prod})")
            print(f"    {blk.description}")
    return 0


def handle_run(args: argparse.Namespace) -> int:
    print_banner()
    registry = get_default_registry()

    root_dir = Path(args.root).resolve()
    src_dir = Path(__file__).resolve().parents[1]
    config_path = find_file(args.config, root_dir, src_dir)

    if not config_path.exists():
        log(f"Configuration file '{config_path}' not found!", "ERROR")
        return 1

    try:
        cfg = load_config(config_path)
    except (ConfigError, FileNotFoundError) as exc:
        log(str(exc), "ERROR")
        return 1

    try:
        if args.blocks:
            if args.from_block or args.to_block or args.start is not None or args.end is not None:
                log("Cannot combine --blocks with --from/--to or --start/--end.", "ERROR")
                return 2
            block_names = list(args.blocks)
        elif args.start is not None or args.end is not None:
            if args.from_block or args.to_block:
                log("Cannot combine --start/--end with --from/--to.", "ERROR")
                return 2
            start_idx = args.start if args.start is not None else 1
            end_idx = args.end if args.end is not None else len(registry.main_pipeline_names())
            block_names = registry.resolve_legacy_range(start_idx, end_idx)
        else:
            block_names = registry.resolve_range(args.from_block, args.to_block)

        log(
            f"Starting LEYLA Orchestrator ({'DRY-RUN' if args.dry_run else 'LIVE'}) "
            f"for blocks: {' -> '.join(block_names)}"
        )

        orchestrator = PipelineOrchestrator(
            registry=registry,
            config=cfg,
            root_dir=root_dir,
            config_path=config_path,
            src_dir=src_dir,
            dry_run=args.dry_run,
        )
        orchestrator.run(block_names)
    except (ContractValidationError, ConfigError, FileNotFoundError, ValueError, RuntimeError) as exc:
        log(str(exc), "ERROR")
        return 1

    log("=== LEYLA PIPELINE EXECUTION COMPLETED SUCCESSFULLY ===")
    return 0


def handle_check(args: argparse.Namespace) -> int:
    if args.blocks and (
        args.from_block or args.to_block or args.start is not None or args.end is not None
    ):
        log("Cannot combine --blocks with --from/--to or --start/--end.", "ERROR")
        return 2
    if (args.start is not None or args.end is not None) and (args.from_block or args.to_block):
        log("Cannot combine --start/--end with --from/--to.", "ERROR")
        return 2

    root_dir = Path(args.root).resolve()
    src_dir = Path(__file__).resolve().parents[1]
    config_path = find_file(args.config, root_dir, src_dir)

    report = run_preflight_checks(
        config_path=config_path,
        root_dir=root_dir,
        block_names=list(args.blocks) if args.blocks else None,
        from_block=args.from_block,
        to_block=args.to_block,
        start=args.start,
        end=args.end,
    )
    if args.json:
        print(json.dumps(report.to_dict(strict=args.strict), indent=2))
    else:
        print(format_check_report(report, strict=args.strict))
    return report.exit_code(strict=args.strict)


def discover_project_root(start_dir: Path, max_levels: int = 3) -> Path | None:
    """Walk up to `max_levels` parent directories to find a LEYLA project root."""
    if (start_dir / "leyla_state.json").is_file():
        return None
    for ancestor in list(start_dir.parents)[:max_levels]:
        if (ancestor / "leyla_state.json").is_file() and (ancestor / "leyla_config.yaml").is_file():
            return ancestor
    return None


def handle_monitor(args: argparse.Namespace) -> int:
    root_dir = Path(args.root).resolve()
    src_dir = Path(__file__).resolve().parents[1]
    if args.config is None:
        discovered = discover_project_root(root_dir, max_levels=3)
        if discovered is not None:
            root_dir = discovered
            config_path = discovered / "leyla_config.yaml"
            info_msg = f"[INFO] Detected LEYLA project root at {to_posix_path(discovered)}"
            print(info_msg, file=sys.stderr if args.json else sys.stdout)
        else:
            config_path = find_file("leyla_config.yaml", root_dir, src_dir)
    else:
        config_path = find_file(args.config, root_dir, src_dir)

    if not config_path.exists():
        log(f"Configuration file '{config_path}' not found!", "ERROR")
        return 1

    try:
        cfg = load_config(config_path)
    except (ConfigError, FileNotFoundError) as exc:
        log(str(exc), "ERROR")
        return 1

    use_squeue = not bool(args.no_squeue)
    try:
        while True:
            snapshot = collect_monitor_snapshot(
                cfg=cfg,
                root_dir=root_dir,
                only=args.only,
                head=args.head,
                use_squeue=use_squeue,
            )
            if args.json:
                print(json.dumps(snapshot, indent=2))
            else:
                print(format_monitor_report(snapshot))

            if args.watch is None or args.watch <= 0:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nMonitor stopped by user.")
    return 0


def handle_status(args: argparse.Namespace) -> int:
    root_dir = Path(args.root).resolve()
    src_dir = Path(__file__).resolve().parents[1]
    config_path = find_file(args.config, root_dir, src_dir)

    if not config_path.exists():
        log(f"Configuration file '{config_path}' not found!", "ERROR")
        return 1

    try:
        cfg = load_config(config_path)
    except (ConfigError, FileNotFoundError) as exc:
        log(str(exc), "ERROR")
        return 1

    report = collect_status_report(
        cfg=cfg,
        root_dir=root_dir,
        config_path=config_path,
        sync=bool(args.sync),
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_status_report(report))
    return 0


def handle_clean(args: argparse.Namespace) -> int:
    root_dir = Path(args.root).resolve()
    src_dir = Path(__file__).resolve().parents[1]
    config_path = find_file(args.config, root_dir, src_dir)

    if not config_path.exists():
        log(f"Configuration file '{config_path}' not found!", "ERROR")
        return 1

    try:
        cfg = load_config(config_path)
        report = execute_clean_plan(
            cfg=cfg,
            root_dir=root_dir,
            profile=args.profile,
            include=list(args.include or []),
            exclude=list(args.exclude or []),
            ignore_gates=bool(args.ignore_gates),
            apply=bool(args.apply),
        )
    except ValueError as exc:
        log(str(exc), "ERROR")
        return 2
    except (ConfigError, FileNotFoundError) as exc:
        log(str(exc), "ERROR")
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_clean_report(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Backward compatibility: `leyla --start 1 --end 6 --config ...` without `run` subcommand
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help", "--version"):
        raw_argv = ["run"] + raw_argv

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "list":
        return handle_list()
    if args.command == "run":
        return handle_run(args)
    if args.command == "check":
        return handle_check(args)
    if args.command == "monitor":
        return handle_monitor(args)
    if args.command == "status":
        return handle_status(args)
    if args.command == "clean":
        return handle_clean(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
