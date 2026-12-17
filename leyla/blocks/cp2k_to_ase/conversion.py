"""dpdata/ASE conversion helper for a single CP2K REFTRAJ directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from leyla.core.config import load_config


def convert_cp2k_dir(
    work_dir: str | Path = ".",
    cp2k_output_name: str = "output",
    output_extxyz: str = "all_data.extxyz",
) -> Path:
    """Convert CP2K AIMD output in `work_dir` via dpdata (cp2k/aimd_output -> deepmd/npy -> extxyz)."""
    import dpdata
    from ase.io import write

    wdir = Path(work_dir)
    cp_dir = wdir / "CP"
    out_path = wdir / output_extxyz

    data = dpdata.LabeledSystem(
        str(wdir), cp2k_output_name=cp2k_output_name, fmt="cp2k/aimd_output"
    )
    data.to_deepmd_npy(str(cp_dir))

    data_cp = dpdata.LabeledSystem(str(cp_dir), fmt="deepmd/npy")
    listall = data_cp.to_ase_structure()
    write(str(out_path), listall, format="extxyz")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert one CP2K directory to all_data.extxyz")
    parser.add_argument("--config", default=None, help="Optional path to leyla_config.yaml")
    parser.add_argument("--dir", default=".", help="CP2K directory path")
    parser.add_argument("--cp2k-output-name", default=None, help="CP2K output filename")
    args = parser.parse_args(argv)

    cp2k_output_name = args.cp2k_output_name or "output"
    if args.config:
        cfg = load_config(args.config)
        cp2k_output_name = (
            cfg.get("blocks", {})
            .get("cp2k_to_ase", {})
            .get("cp2k_output_name", cp2k_output_name)
        )
    elif Path("leyla_config.yaml").exists():
        cfg = load_config("leyla_config.yaml")
        cp2k_output_name = (
            cfg.get("blocks", {})
            .get("cp2k_to_ase", {})
            .get("cp2k_output_name", cp2k_output_name)
        )
    elif Path("../leyla_config.yaml").exists():
        cfg = load_config("../leyla_config.yaml")
        cp2k_output_name = (
            cfg.get("blocks", {})
            .get("cp2k_to_ase", {})
            .get("cp2k_output_name", cp2k_output_name)
        )

    convert_cp2k_dir(args.dir, cp2k_output_name=cp2k_output_name)


if __name__ == "__main__":
    main()
