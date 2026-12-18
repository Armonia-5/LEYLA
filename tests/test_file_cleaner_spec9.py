"""Offline tests for Spec 9: safe whitelist-bounded $SCRATCH cleaner (`leyla clean`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from leyla.cli import main as cli_main
from leyla.core.cleaner import (
    CLEAN_REPORT_FILENAME,
    build_clean_plan,
    execute_clean_plan,
    validate_clean_options,
)
from leyla.core.config import load_config
from leyla.core.state import STATE_FILENAME, load_state, save_state_atomic


def _seed_workspace(tmp_path: Path, make_v2_config) -> tuple[Path, dict]:
    cfg_path, cfg = make_v2_config(
        runs=[
            {"id": 1, "name": "seed_11", "seed": 11},
            {"id": 2, "name": "seed_22", "seed": 22},
        ]
    )
    loaded = load_config(cfg_path)

    # External unrelated user folder (MUST NEVER be scanned or touched)
    ext_dir = tmp_path / "my_md_simulation"
    ext_dir.mkdir()
    (ext_dir / "test.wfn.bak-1").write_bytes(b"USER_DATA" * 100)

    # 04_REFTRAJ (including nested chunk_000/run_2)
    ref_dir = tmp_path / "04_REFTRAJ"
    c0_r2 = ref_dir / "chunk_000" / "run_2"
    c0_r2.mkdir(parents=True)
    (ref_dir / "custom_reftraj.inp").write_text("&GLOBAL\n&END GLOBAL\n", encoding="utf-8")
    (ref_dir / "chunks_manifest.json").write_text('{"n_chunks": 1}\n', encoding="utf-8")
    (ref_dir / "chunk_status.json").write_text('{"status": "COMPLETED"}\n', encoding="utf-8")
    (ref_dir / "skipped_frames.txt").write_text("2\tSCF\n", encoding="utf-8")
    (ref_dir / "cha_MD-RESTART.wfn").write_bytes(b"WFN" * 200)
    (c0_r2 / "cha_MD-RESTART.wfn.bak-1").write_bytes(b"WFN_BAK" * 200)
    (c0_r2 / "cha_MD-1.restart.bak-1").write_bytes(b"RST" * 100)
    (c0_r2 / "cha_MD-pos-1.xyz").write_bytes(b"POS" * 100)
    (c0_r2 / "cha_MD-forces-frc-1.xyz").write_bytes(b"FRC" * 100)
    (c0_r2 / "output").write_bytes(b"OUT" * 50)
    (ref_dir / "scratch.tmp.123").write_bytes(b"TMP" * 20)

    # 05_XYZ_TO_ASE (final dataset present by default in base helper)
    ase_dir = tmp_path / "05_XYZ_TO_ASE"
    ase_dir.mkdir(parents=True)
    (ase_dir / "all_data_active_learning.extxyz").write_text(
        "1\nProperties=species:S:1:pos:R:3\nSi 0 0 0\n", encoding="utf-8"
    )
    (ase_dir / "outlier_filter_summary.txt").write_text("summary\n", encoding="utf-8")

    # 06_MACE_TRAINING + MODEL + 08_MODEL_EXPORT
    train_dir = tmp_path / "06_MACE_TRAINING"
    for seed in (11, 22):
        sdir = train_dir / f"run_seed_{seed}"
        ckpt = sdir / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "model_epoch-5.pt").write_bytes(b"CKPT" * 100)
        (sdir / f"seed_{seed}_epoch-10.pt").write_bytes(b"EPT" * 50)
        (sdir / f"model_seed_{seed}.model").write_bytes(b"MOD" * 50)

    model_dir = tmp_path / "MODEL"
    model_dir.mkdir()
    (model_dir / "model_seed_11.model").write_bytes(b"WINNER" * 50)
    (model_dir / "model_selection_summary.txt").write_text(
        "1       11      1.00            10.00           0.00        0.00        0.00         <-- BEST\n",
        encoding="utf-8",
    )

    exp_dir = tmp_path / "08_MODEL_EXPORT"
    exp_dir.mkdir()
    (exp_dir / "best-lammps.pt").write_bytes(b"PT" * 100)
    (exp_dir / "model_export_summary.txt").write_text("OK\n", encoding="utf-8")
    (exp_dir / "model_export_results.json").write_text("{}\n", encoding="utf-8")
    (exp_dir / "model_export_manifest.json").write_text("{}\n", encoding="utf-8")

    # MAE_EVAL
    mae_ref = tmp_path / "MAE_EVAL" / "01_test_reftraj"
    mae_ase = tmp_path / "MAE_EVAL" / "02_test_cp2k_to_ase"
    mae_ref.mkdir(parents=True)
    mae_ase.mkdir(parents=True)
    (mae_ref / "test-RESTART.wfn").write_bytes(b"MWFN" * 100)
    (mae_ase / "test_set_labeled.extxyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    (tmp_path / "MAE_EVAL" / "errors_summary.txt").write_text("MAE\n", encoding="utf-8")

    return cfg_path, loaded


def test_dry_run_default_whitelist_and_hard_protection(tmp_path: Path, make_v2_config) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)

    # 1) Default `leyla clean` (dry-run) NEVER deletes anything or writes report
    rc_dry = cli_main(["clean", "--config", str(cfg_path), "--root", str(tmp_path)])
    assert rc_dry == 0
    assert (tmp_path / "04_REFTRAJ" / "cha_MD-RESTART.wfn").exists()
    assert (tmp_path / "04_REFTRAJ" / "scratch.tmp.123").exists()
    assert not (tmp_path / CLEAN_REPORT_FILENAME).exists()

    # 2) Aggressive --profile deep --ignore-gates --apply NEVER touches my_md_simulation or hard-protected files
    rc_deep = cli_main(
        [
            "clean",
            "--config",
            str(cfg_path),
            "--root",
            str(tmp_path),
            "--profile",
            "deep",
            "--ignore-gates",
            "--apply",
        ]
    )
    assert rc_deep == 0

    # Deletable targets WERE removed
    assert not (tmp_path / "04_REFTRAJ" / "cha_MD-RESTART.wfn").exists()
    assert not (tmp_path / "04_REFTRAJ" / "chunk_000" / "run_2" / "cha_MD-RESTART.wfn.bak-1").exists()
    assert not (tmp_path / "04_REFTRAJ" / "chunk_000" / "run_2" / "cha_MD-pos-1.xyz").exists()
    assert not (tmp_path / "06_MACE_TRAINING" / "run_seed_11" / "checkpoints").exists()
    assert not (tmp_path / "06_MACE_TRAINING" / "run_seed_22" / "seed_22_epoch-10.pt").exists()

    # External user dir & hard-protected files remained 100% untouched
    assert (tmp_path / "my_md_simulation" / "test.wfn.bak-1").exists()
    assert cfg_path.exists()
    assert (tmp_path / "04_REFTRAJ" / "custom_reftraj.inp").exists()
    assert (tmp_path / "04_REFTRAJ" / "chunks_manifest.json").exists()
    assert (tmp_path / "04_REFTRAJ" / "chunk_status.json").exists()
    assert (tmp_path / "04_REFTRAJ" / "skipped_frames.txt").exists()
    assert (tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").exists()
    assert (tmp_path / "05_XYZ_TO_ASE" / "outlier_filter_summary.txt").exists()
    assert (tmp_path / "MODEL" / "model_seed_11.model").exists()
    assert (tmp_path / "MODEL" / "model_selection_summary.txt").exists()
    assert (tmp_path / "08_MODEL_EXPORT" / "best-lammps.pt").exists()
    assert (tmp_path / "08_MODEL_EXPORT" / "model_export_summary.txt").exists()
    assert (tmp_path / "MAE_EVAL" / "errors_summary.txt").exists()


def test_downstream_gates_blocked_vs_unlocked_and_ignore_gates(tmp_path: Path, make_v2_config) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)

    # Remove Step 5 dataset & MODEL/*.model -> cp2k_wfn & mace_ckpt MUST be BLOCKED_BY_GATE
    (tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").unlink()
    (tmp_path / "MODEL" / "model_seed_11.model").unlink()

    res_blocked = execute_clean_plan(cfg, tmp_path, profile="deep", apply=True)
    by_code = {g["code"]: g for g in res_blocked["groups"]}
    assert by_code["cp2k_wfn"]["action"] == "BLOCKED_BY_GATE"
    assert by_code["cp2k_raw"]["action"] == "BLOCKED_BY_GATE"
    assert by_code["mace_ckpt"]["action"] == "BLOCKED_BY_GATE"
    assert (tmp_path / "04_REFTRAJ" / "cha_MD-RESTART.wfn").exists()
    assert (tmp_path / "06_MACE_TRAINING" / "run_seed_11" / "checkpoints").exists()

    # Restore gates -> unlock automatically
    (tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").write_text("1\n\nSi 0 0 0\n", encoding="utf-8")
    plan_unlocked = build_clean_plan(cfg, tmp_path, profile="safe")
    by_u = {g["code"]: g for g in plan_unlocked["groups"]}
    assert by_u["cp2k_wfn"]["action"] == "DELETE"

    # --ignore-gates unblocks mace_ckpt even when MODEL/*.model is still missing
    plan_ig = build_clean_plan(cfg, tmp_path, profile="deep", ignore_gates=True)
    by_ig = {g["code"]: g for g in plan_ig["groups"]}
    assert by_ig["mace_ckpt"]["action"] == "DELETE"


def test_profiles_include_exclude_and_invalid_codes(tmp_path: Path, make_v2_config) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)

    # safe profile keeps mace_ckpt and cp2k_raw
    plan_safe = {g["code"]: g for g in build_clean_plan(cfg, tmp_path, profile="safe")["groups"]}
    assert plan_safe["cp2k_wfn"]["action"] == "DELETE"
    assert plan_safe["mace_ckpt"]["action"] == "KEEP"
    assert plan_safe["cp2k_raw"]["action"] == "KEEP"
    assert plan_safe["mace_nonbest"]["action"] == "KEEP"

    # deep profile marks mace_ckpt & cp2k_raw DELETE, --exclude cp2k_raw keeps it
    plan_ex = {
        g["code"]: g
        for g in build_clean_plan(cfg, tmp_path, profile="deep", exclude=["cp2k_raw"])["groups"]
    }
    assert plan_ex["mace_ckpt"]["action"] == "DELETE"
    assert plan_ex["cp2k_raw"]["action"] == "KEEP"

    # --include mace_nonbest --apply deletes only seed 22 model, preserving winning seed 11 & MODEL/
    res_nb = execute_clean_plan(
        cfg,
        tmp_path,
        profile="safe",
        include=["mace_nonbest"],
        exclude=["cp2k_wfn", "mae_wfn", "ase_links", "tmp_files"],
        apply=True,
    )
    assert res_nb["executed_codes"] == ["mace_nonbest"]
    assert not (tmp_path / "06_MACE_TRAINING" / "run_seed_22" / "model_seed_22.model").exists()
    assert (tmp_path / "06_MACE_TRAINING" / "run_seed_11" / "model_seed_11.model").exists()
    assert (tmp_path / "MODEL" / "model_seed_11.model").exists()

    # Unknown group codes raise ValueError / return CLI exit code 2
    with pytest.raises(ValueError, match="Valid codes"):
        validate_clean_options(include=["bad_code"])
    rc_bad = cli_main(["clean", "--config", str(cfg_path), "--root", str(tmp_path), "--exclude", "nope"])
    assert rc_bad == 2


def test_symlink_safety_for_ase_links(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)
    target_ener = tmp_path / "04_REFTRAJ" / "cha_MD-1.ener"
    target_ener.write_text("# Step PotE\n0 -10.0\n", encoding="utf-8")
    link_ener = tmp_path / "05_XYZ_TO_ASE" / "cha_MD-1.ener"

    symlink_created = False
    try:
        os.symlink(target_ener.resolve(), link_ener)
        symlink_created = True
    except OSError:
        # On Windows without Developer Mode, simulate Path.is_symlink & os.unlink cleanly
        link_ener.write_text("simulated_symlink", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == link_ener else orig_is_symlink(self),
        )

    res = execute_clean_plan(
        cfg,
        tmp_path,
        profile="safe",
        exclude=["cp2k_wfn", "mae_wfn", "tmp_files"],
        apply=True,
    )
    assert res["executed_codes"] == ["ase_links"]
    assert not os.path.lexists(link_ener)
    assert target_ener.exists()
    assert target_ener.read_text(encoding="utf-8") == "# Step PotE\n0 -10.0\n"
    if symlink_created:
        assert not (tmp_path / "05_XYZ_TO_ASE" / "all_data_active_learning.extxyz").is_symlink()


def test_audit_log_state_clean_history_and_json_output(
    tmp_path: Path, make_v2_config, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)
    save_state_atomic(
        tmp_path,
        {
            "schema_version": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "project": {"name": "CLEAN_TEST", "generation": "Gen1", "notes": ""},
            "config_file": cfg_path.name,
            "config_sha256": "abc",
            "blocks": {},
            "history": [],
        },
    )

    # 1) --json dry-run outputs valid JSON and leaves state untouched
    rc_dry = cli_main(["clean", "--config", str(cfg_path), "--root", str(tmp_path), "--json"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["apply"] is False
    assert dry_payload["totals"]["delete_files"] > 0
    assert not (tmp_path / CLEAN_REPORT_FILENAME).exists()

    # 2) --apply --json writes LF leyla_clean_report.txt and clean_history in leyla_state.json
    rc_apply = cli_main(
        ["clean", "--config", str(cfg_path), "--root", str(tmp_path), "--apply", "--json"]
    )
    assert rc_apply == 0
    app_payload = json.loads(capsys.readouterr().out)
    assert app_payload["apply"] is True
    assert app_payload["audit_report_written"] is True
    assert app_payload["state_updated"] is True

    report_path = tmp_path / CLEAN_REPORT_FILENAME
    assert report_path.is_file()
    report_bytes = report_path.read_bytes()
    assert b"\r\n" not in report_bytes
    assert "TOTAL DELETED:" in report_bytes.decode("utf-8")

    st = load_state(tmp_path)
    assert st is not None
    assert len(st["clean_history"]) == 1
    ev = st["clean_history"][0]
    assert ev["profile"] == "safe"
    assert ev["files_deleted"] == app_payload["files_deleted"]
    assert ev["bytes_freed"] == app_payload["bytes_freed"]
    assert "cp2k_wfn" in ev["codes"]


def test_broken_symlinks_and_dry_run_flag(
    tmp_path: Path, make_v2_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _seed_workspace(tmp_path, make_v2_config)

    dangling_ase = tmp_path / "05_XYZ_TO_ASE" / "dangling_pos.xyz"
    dangling_wfn = tmp_path / "04_REFTRAJ" / "bad-1.wfn.bak-1"
    missing_target = tmp_path / "does_not_exist_target.xyz"

    for link_path in (dangling_ase, dangling_wfn):
        try:
            os.symlink(missing_target, link_path)
        except OSError:
            link_path.write_text("simulated_dangling_symlink", encoding="utf-8")

    # Simulate broken symlink semantics safely even if Windows lacked symlink privileges:
    # `is_symlink()` is True and `stat()` fails with FileNotFoundError if ever followed.
    dangling_paths = {dangling_ase, dangling_wfn}
    orig_is_symlink = Path.is_symlink
    orig_stat = Path.stat

    def _patched_is_symlink(self: Path) -> bool:
        if self in dangling_paths:
            return True
        return orig_is_symlink(self)

    def _patched_stat(self: Path, *args, **kwargs):
        if self in dangling_paths:
            raise FileNotFoundError(f"Broken symlink target missing: {self}")
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_symlink", _patched_is_symlink)
    monkeypatch.setattr(Path, "stat", _patched_stat)

    # 1) Explicit --dry-run succeeds, computes 0 bytes for ase_links without stat() errors, deletes nothing
    rc_dry = cli_main(
        ["clean", "--config", str(cfg_path), "--root", str(tmp_path), "--dry-run"]
    )
    assert rc_dry == 0
    assert os.path.lexists(dangling_ase)
    assert not (tmp_path / CLEAN_REPORT_FILENAME).exists()

    plan = build_clean_plan(cfg, tmp_path, profile="safe")
    by_code = {g["code"]: g for g in plan["groups"]}
    assert by_code["ase_links"]["file_count"] == 1
    assert by_code["ase_links"]["bytes"] == 0
    assert str(dangling_wfn).replace("\\", "/") not in by_code["cp2k_wfn"]["paths"]

    # 2) --dry-run and --apply are mutually exclusive
    with pytest.raises(SystemExit) as exc_info:
        cli_main(
            ["clean", "--config", str(cfg_path), "--root", str(tmp_path), "--dry-run", "--apply"]
        )
    assert exc_info.value.code != 0

    # 3) Applying unlinks the broken symlink in 05_XYZ_TO_ASE cleanly
    res = execute_clean_plan(
        cfg,
        tmp_path,
        profile="safe",
        exclude=["cp2k_wfn", "mae_wfn", "tmp_files"],
        apply=True,
    )
    assert res["executed_codes"] == ["ase_links"]
    assert res["bytes_freed"] == 0
    assert not os.path.lexists(dangling_ase)

