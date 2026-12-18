"""Offline tests for Spec 6: Step 8 model_export (LAMMPS .pt & Symmetrix), checker, and dry-run."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from leyla.blocks.model_export.worker import (
    build_symmetrix_command,
    export_lammps_pt,
    resolve_atomic_numbers,
    run_worker_from_manifest,
)
from leyla.cli import main as cli_main
from leyla.core.checker import run_preflight_checks
from leyla.core.config import ConfigError, normalize_config, validate_config
from leyla.core.registry import (
    MAIN_PIPELINE_ORDER,
    ContractValidationError,
    get_default_registry,
)


def test_registry_step8_contracts_and_standalone_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = get_default_registry()
    assert len(MAIN_PIPELINE_ORDER) == 9
    assert MAIN_PIPELINE_ORDER[-1] == "model_export"
    assert reg.get("model_export").category == "main"
    assert reg.resolve_legacy_range(1, 8)[-1] == "model_export"
    assert reg.resolve_range("model_selection", "model_export") == [
        "model_selection",
        "model_export",
    ]
    reg.validate_sequence(["model_export"])

    with pytest.raises(ContractValidationError) as exc_info:
        reg.validate_sequence(["mace_training", "model_export"])
    assert "selected_model" in str(exc_info.value)

    # Standalone CLI `leyla run --blocks model_export --dry-run` works without steps 1..7
    explicit_model = tmp_path / "external_mace.model"
    explicit_model.write_text("dummy", encoding="utf-8")
    cfg_path = tmp_path / "standalone_export.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "system": {"xyz_elements": ["Si", "O", "H"]},
                "blocks": {
                    "model_export": {
                        "models": [{"path": "external_mace.model", "label": "ext_m", "head": None}]
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
        newline="\n",
    )

    monkeypatch.setattr(
        "leyla.core.slurm.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sbatch must not run in dry-run")),
    )
    rc = cli_main(
        [
            "run",
            "--blocks",
            "model_export",
            "--config",
            str(cfg_path),
            "--root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (tmp_path / "08_MODEL_EXPORT" / "model_export_manifest.json").exists()
    assert (tmp_path / "08_MODEL_EXPORT" / "model_export_myjob.sh").exists()
    assert not (tmp_path / "MODEL").exists()


def test_resolve_atomic_numbers_and_build_symmetrix_command() -> None:
    # 1) "auto" from mace_training.common_args.atomic_numbers (string list)
    cfg_mace_str = {
        "system": {"xyz_elements": ["Si", "O"]},
        "blocks": {
            "mace_training": {"common_args": {"atomic_numbers": "[1, 6, 8, 13, 14]"}},
            "model_export": {"symmetrix": {"atomic_numbers": "auto"}},
        },
    }
    assert resolve_atomic_numbers(cfg_mace_str) == [1, 6, 8, 13, 14]

    # 2) "auto" fallback from system.xyz_elements sorted by Z
    cfg_sys = {
        "system": {"xyz_elements": ["Si", "O", "Al", "H", "C"]},
        "blocks": {"model_export": {"symmetrix": {"atomic_numbers": "auto"}}},
    }
    assert resolve_atomic_numbers(cfg_sys) == [1, 6, 8, 13, 14]

    # 3) Explicit override ignores mace_training / system
    cfg_explicit = {
        "system": {"xyz_elements": ["Si", "O"]},
        "blocks": {"model_export": {"symmetrix": {"atomic_numbers": [8, 14]}}},
    }
    assert resolve_atomic_numbers(cfg_explicit) == [8, 14]

    # 4) Unresolvable raises ValueError
    with pytest.raises(ValueError, match="Cannot resolve atomic_numbers"):
        resolve_atomic_numbers({"blocks": {"model_export": {"symmetrix": {"atomic_numbers": "auto"}}}})

    # 5) Symmetrix command builder with and without extra_args
    cmd_basic = build_symmetrix_command(
        "symmetrix_extract_mace", Path("MODEL/best.model"), [1, 6, 8, 13, 14]
    )
    assert cmd_basic == [
        "symmetrix_extract_mace",
        "--model",
        "MODEL/best.model",
        "--atomic-numbers",
        "1",
        "6",
        "8",
        "13",
        "14",
    ]
    cmd_extra = build_symmetrix_command(
        "/opt/sym/symmetrix_extract_mace",
        "best.model",
        [8, 14],
        extra_args=["--r-max-scale", "1.0"],
    )
    assert cmd_extra[-2:] == ["--r-max-scale", "1.0"]


def _install_fake_torch_stack(monkeypatch: pytest.MonkeyPatch, state_log: dict) -> None:
    class _FakeCueqLayer:
        pass

    _FakeCueqLayer.__module__ = "cuequivariance_torch.layers"

    class _FakeModel:
        def __init__(self, heads=None, has_cueq: bool = False):
            self.heads = heads
            self._has_cueq = has_cueq
            self.dtype_applied = None
            self.device = None
            self.eval_called = False

        def modules(self):
            return [_FakeCueqLayer()] if self._has_cueq else [self]

        def to(self, device: str):
            self.device = device
            return self

        def double(self):
            self.dtype_applied = "float64"
            return self

        def float(self):
            self.dtype_applied = "float32"
            return self

        def eval(self):
            self.eval_called = True
            return self

    class _FakeCompiled:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def save(self, out_path: str) -> None:
            Path(out_path).write_bytes(b"FAKE_TORCHSCRIPT_PT" * 100)
            state_log["saved_paths"].append(out_path)

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda path, map_location="cpu", weights_only=False: _FakeModel(
        heads=state_log["heads"], has_cueq=state_log["has_cueq"]
    )
    fake_cuda_mod = types.ModuleType("torch.cuda")
    fake_cuda_mod.is_available = lambda: bool(state_log.get("cuda_available", False))
    fake_torch.cuda = fake_cuda_mod
    fake_jit_mod = types.ModuleType("torch.jit")
    fake_jit_mod.load = lambda path, map_location="cpu": state_log["reloaded"].append(path) or "OK"
    fake_torch.jit = fake_jit_mod

    fake_e3nn = types.ModuleType("e3nn")
    fake_e3nn_util = types.ModuleType("e3nn.util")
    fake_e3nn_jit = types.ModuleType("e3nn.util.jit")
    fake_e3nn_jit.compile = lambda wrapped: (
        state_log["compiled"].append(wrapped) or _FakeCompiled(wrapped)
    )
    fake_e3nn_util.jit = fake_e3nn_jit
    fake_e3nn.util = fake_e3nn_util

    def _fake_lammps_mace(model, **kwargs):
        state_log["lammps_kwargs"].append({"model": model, "kwargs": kwargs})
        return SimpleNamespace(model=model, kwargs=kwargs)

    def _fake_convert_cueq(model, device="cpu"):
        state_log["cueq_conversions"] += 1
        state_log.setdefault("cueq_devices", []).append(device)
        if state_log.get("fail_cuda_cueq") and device == "cuda":
            raise RuntimeError("Simulated CUDA conversion error")
        return _FakeModel(heads=model.heads, has_cueq=False)

    fake_mace = types.ModuleType("mace")
    fake_mace_calc = types.ModuleType("mace.calculators")
    fake_mace_calc.LAMMPS_MACE = _fake_lammps_mace
    fake_mace_cli = types.ModuleType("mace.cli")
    fake_mace_conv = types.ModuleType("mace.cli.convert_cueq_e3nn")
    fake_mace_conv.run = _fake_convert_cueq
    fake_mace_cli.convert_cueq_e3nn = fake_mace_conv
    fake_mace.calculators = fake_mace_calc
    fake_mace.cli = fake_mace_cli

    for mod_name, mod_obj in {
        "torch": fake_torch,
        "torch.jit": fake_jit_mod,
        "e3nn": fake_e3nn,
        "e3nn.util": fake_e3nn_util,
        "e3nn.util.jit": fake_e3nn_jit,
        "mace": fake_mace,
        "mace.calculators": fake_mace_calc,
        "mace.cli": fake_mace_cli,
        "mace.cli.convert_cueq_e3nn": fake_mace_conv,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)


def test_worker_mock_lammps_pt_and_symmetrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_file = tmp_path / "winner.model"
    model_file.write_bytes(b"MODEL")

    state_log: dict = {
        "heads": ["pt_head", "Default"],
        "has_cueq": True,
        "cuda_available": True,
        "fail_cuda_cueq": False,
        "cueq_conversions": 0,
        "cueq_devices": [],
        "lammps_kwargs": [],
        "compiled": [],
        "saved_paths": [],
        "reloaded": [],
    }
    _install_fake_torch_stack(monkeypatch, state_log)

    # Multi-head + cuEq model on CUDA runs run_cueq_to_e3nn(cuda) then .to("cpu") before LAMMPS_MACE
    res_mh = export_lammps_pt(
        model_file,
        tmp_path / "out_mh" / "best-lammps.pt",
        head="Default",
        convert_cueq_to_e3nn=True,
        dtype="float64",
        verify_reload=True,
    )
    assert res_mh["status"] == "OK"
    assert state_log["cueq_conversions"] == 1
    assert state_log["cueq_devices"] == ["cuda"]
    assert state_log["lammps_kwargs"][0]["kwargs"] == {"head": "Default"}
    assert state_log["lammps_kwargs"][0]["model"].device == "cpu"
    assert state_log["lammps_kwargs"][0]["model"].dtype_applied == "float64"
    assert state_log["lammps_kwargs"][0]["model"].eval_called is True
    assert len(state_log["reloaded"]) == 1

    # CUDA conversion failure falls back cleanly to cpu
    state_log["fail_cuda_cueq"] = True
    res_fb = export_lammps_pt(
        model_file,
        tmp_path / "out_fb" / "fb-lammps.pt",
        head="Default",
        convert_cueq_to_e3nn=True,
        dtype="float64",
        verify_reload=False,
    )
    assert res_fb["status"] == "OK"
    assert state_log["cueq_devices"][-2:] == ["cuda", "cpu"]
    state_log["fail_cuda_cueq"] = False
    state_log["cuda_available"] = False

    # Single-head / head=None skips --head arg on LAMMPS_MACE
    state_log["heads"] = None
    state_log["has_cueq"] = False
    res_sh = export_lammps_pt(
        model_file,
        tmp_path / "out_sh" / "single-lammps.pt",
        head="Default",
        convert_cueq_to_e3nn=True,
        dtype="float32",
        verify_reload=False,
    )
    assert res_sh["status"] == "OK"
    assert state_log["lammps_kwargs"][-1]["kwargs"] == {}
    assert state_log["lammps_kwargs"][-1]["model"].dtype_applied == "float32"

    # Full manifest run with two models sharing the same basename ("best.model") -> zero Symmetrix overwrite
    dir_a = tmp_path / "seed_a"
    dir_b = tmp_path / "seed_b"
    dir_a.mkdir()
    dir_b.mkdir()
    model_a = dir_a / "best.model"
    model_b = dir_b / "best.model"
    model_a.write_bytes(b"MODEL_A")
    model_b.write_bytes(b"MODEL_B")

    work_dir = tmp_path / "08_MODEL_EXPORT"
    work_dir.mkdir()
    manifest_path = work_dir / "model_export_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "work_dir": work_dir.as_posix(),
                "formats": ["lammps_pt", "symmetrix"],
                "models": [
                    {
                        "label": "model_a",
                        "sanitized_label": "model_a",
                        "path": model_a.as_posix(),
                        "head": None,
                    },
                    {
                        "label": "model_b",
                        "sanitized_label": "model_b",
                        "path": model_b.as_posix(),
                        "head": None,
                    },
                ],
                "lammps_pt": {
                    "convert_cueq_to_e3nn": True,
                    "dtype": "float64",
                    "verify_reload": True,
                },
                "symmetrix": {
                    "executable": "symmetrix_extract_mace",
                    "atomic_numbers": [1, 8, 14],
                    "extra_args": [],
                },
                "summary_file": "model_export_summary.txt",
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    sym_calls: list[tuple[list[str], Path]] = []

    def _fake_sym_run(cmd, cwd=None, capture_output=True, text=True, check=False):
        sym_calls.append((list(cmd), Path(cwd)))
        src_arg = cmd[cmd.index("--model") + 1]
        (Path(cwd) / "best.json").write_text(
            json.dumps({"model": src_arg}) + "\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="exported ok", stderr="")

    monkeypatch.setattr("leyla.blocks.model_export.worker.subprocess.run", _fake_sym_run)
    worker_out = run_worker_from_manifest(manifest_path)

    assert len(sym_calls) == 2
    assert "--atomic-numbers" in sym_calls[0][0]
    sym_a = work_dir / "symmetrix" / "model_a" / "best.json"
    sym_b = work_dir / "symmetrix" / "model_b" / "best.json"
    assert sym_a.exists() and sym_b.exists()
    assert json.loads(sym_a.read_text(encoding="utf-8"))["model"].endswith("seed_a/best.model")
    assert json.loads(sym_b.read_text(encoding="utf-8"))["model"].endswith("seed_b/best.model")
    summary_bytes = Path(worker_out["summary_file"]).read_bytes()
    assert b"\r\n" not in summary_bytes
    summary_text = summary_bytes.decode("utf-8")
    assert "lammps_pt" in summary_text
    assert "symmetrix" in summary_text
    assert "symmetrix/model_a/best.json" in summary_text
    assert "symmetrix/model_b/best.json" in summary_text
    assert "OK" in summary_text
    assert (work_dir / "model_export_results.json").exists()


def test_config_validation_and_leyla_check_model_export(tmp_path: Path, make_v2_config) -> None:
    # 1) Config validation catches invalid formats / dtype / atomic_numbers
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"model_export": {"formats": []}}}))
    with pytest.raises(ConfigError):
        validate_config(normalize_config({"blocks": {"model_export": {"formats": ["onnx"]}}}))
    with pytest.raises(ConfigError):
        validate_config(
            normalize_config({"blocks": {"model_export": {"lammps_pt": {"dtype": "int8"}}}})
        )
    with pytest.raises(ConfigError):
        validate_config(
            normalize_config(
                {"blocks": {"model_export": {"symmetrix": {"atomic_numbers": [0]}}}}
            )
        )

    # 2) leyla check catches missing explicit .model and unresolvable atomic_numbers
    cfg_path, cfg = make_v2_config()
    cfg["blocks"]["model_export"] = {
        "dirname": "08_MODEL_EXPORT",
        "formats": ["lammps_pt", "symmetrix"],
        "models": [{"path": "missing_explicit.model", "label": "bad", "head": None}],
        "symmetrix": {"executable": "symmetrix_extract_mace", "atomic_numbers": "auto", "extra_args": []},
    }
    cfg.pop("system", None)
    cfg["blocks"]["mace_training"]["common_args"].pop("atomic_numbers", None)
    bad_cfg_path = tmp_path / "bad_export.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n")

    report = run_preflight_checks(
        config_path=bad_cfg_path,
        root_dir=tmp_path,
        block_names=["model_export"],
    )
    err_msgs = "\n".join(i.message for i in report.errors)
    assert "missing_explicit.model" in err_msgs
    assert "atomic_numbers" in err_msgs

    # 3) Valid standalone config passes leyla check
    good_model = tmp_path / "good.model"
    good_model.write_text("ok", encoding="utf-8")
    good_cfg = {
        "system": {"xyz_elements": ["Si", "O"]},
        "blocks": {
            "model_export": {
                "formats": ["lammps_pt", "symmetrix"],
                "models": [{"path": "good.model", "label": "good", "head": None}],
            }
        },
    }
    good_cfg_path = tmp_path / "good_export.yaml"
    good_cfg_path.write_text(yaml.safe_dump(good_cfg, sort_keys=False), encoding="utf-8", newline="\n")
    ok_report = run_preflight_checks(
        config_path=good_cfg_path,
        root_dir=tmp_path,
        block_names=["model_export"],
    )
    assert len(ok_report.errors) == 0


def test_model_export_dry_run_renders_manifest_and_slurm_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "MODEL"
    model_dir.mkdir(parents=True)
    (model_dir / "winner_seed_121.model").write_text("dummy", encoding="utf-8")

    cfg_path = tmp_path / "export_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "system": {"xyz_elements": ["Si", "O", "Al", "H", "C"]},
                "blocks": {"model_export": {}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
        newline="\n",
    )

    monkeypatch.setattr(
        "leyla.core.slurm.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sbatch must not run in dry-run")),
    )

    rc = cli_main(
        [
            "run",
            "--from",
            "model_export",
            "--to",
            "model_export",
            "--config",
            str(cfg_path),
            "--root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0

    out_dir = tmp_path / "08_MODEL_EXPORT"
    manifest = json.loads((out_dir / "model_export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["formats"] == ["lammps_pt", "symmetrix"]
    assert manifest["symmetrix"]["atomic_numbers"] == [1, 6, 8, 13, 14]
    assert manifest["models"][0]["path"].endswith("MODEL/winner_seed_121.model")

    sh_bytes = (out_dir / "model_export_myjob.sh").read_bytes()
    assert b"\r\n" not in sh_bytes
    sh_text = sh_bytes.decode("utf-8")
    assert "#SBATCH --partition=boost_usr_prod" in sh_text
    assert "#SBATCH --qos=boost_qos_dbg" in sh_text
    assert "#SBATCH --gres=gpu:1" in sh_text
    assert "-m leyla.blocks.model_export.worker --manifest" in sh_text
