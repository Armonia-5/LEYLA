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
    build_turbomace_command,
    export_lammps_pt,
    export_turbomace_model,
    resolve_atomic_numbers,
    resolve_turbomace_head,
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
    assert "LD_PRELOAD" not in sh_text


def _install_fake_turbomace(monkeypatch: pytest.MonkeyPatch, state: dict) -> None:
    class _FakeOp:
        def __init__(self, op: str) -> None:
            self.op = op

    class _FakeProg:
        def __init__(self, meta: dict, ops: list[_FakeOp], tensors: list[str]) -> None:
            self.meta = dict(meta)
            self.ops = list(ops)
            self.tensors = list(tensors)

        def save(self, path: str) -> None:
            state["calls"].append(("save", path, list(self.meta.get("heads", []))))
            Path(path).write_bytes(b"FAKE_TMACE_BINARY" * 16)

    def _fake_export_model_file(path: str, head: str | None = None):
        state["calls"].append(("export_model_file", path, head))
        if head is not None:
            meta = {
                "head": state.get("meta_head", head),
                "heads": list(state.get("initial_heads", ["pt_head", head])),
                "program_heads": state.get("program_heads"),
                "atomic_numbers": [1, 6, 8, 13, 14, 26, 29],
            }
        else:
            meta = {
                "head": None,
                "heads": ["Default"],
                "program_heads": None,
                "atomic_numbers": [1, 6, 8, 13, 14, 26, 29],
            }
        op_names = state.get("ops", ["embed", "conv", "symcon", "energy"])
        return _FakeProg(meta=meta, ops=[_FakeOp(n) for n in op_names], tensors=["w0", "w1", "w2"])

    def _fake_merge_symcon(prog, mode="exact"):
        state["calls"].append(("merge_symcon", mode, list(prog.meta.get("heads", []))))
        return prog

    def _fake_factor_symcon(prog):
        state["calls"].append(("factor_symcon", list(prog.meta.get("heads", []))))
        return prog

    def _fake_restrict_elements(prog, elements):
        state["calls"].append(("restrict_elements", list(elements), list(prog.meta.get("heads", []))))
        if len(prog.meta.get("heads", [])) > 1:
            raise RuntimeError("mace_export.py bug: heads is still multi-head!")
        prog.meta["atomic_numbers"] = list(elements)
        return prog

    tm_pkg = types.ModuleType("turbomace")
    tm_export = types.ModuleType("turbomace.export")
    tm_ckpt = types.ModuleType("turbomace.export.checkpoint")
    tm_symcon = types.ModuleType("turbomace.export._symcon")
    tm_moments = types.ModuleType("turbomace.export._moments")
    tm_single = types.ModuleType("turbomace.export._single_element")

    tm_ckpt.export_model_file = _fake_export_model_file  # type: ignore[attr-defined]
    tm_symcon.merge_symcon = _fake_merge_symcon  # type: ignore[attr-defined]
    tm_moments.factor_symcon = _fake_factor_symcon  # type: ignore[attr-defined]
    tm_single.restrict_elements = _fake_restrict_elements  # type: ignore[attr-defined]

    tm_export.checkpoint = tm_ckpt  # type: ignore[attr-defined]
    tm_export._symcon = tm_symcon  # type: ignore[attr-defined]
    tm_export._moments = tm_moments  # type: ignore[attr-defined]
    tm_export._single_element = tm_single  # type: ignore[attr-defined]
    tm_pkg.export = tm_export  # type: ignore[attr-defined]

    for mod_name, mod_obj in {
        "turbomace": tm_pkg,
        "turbomace.export": tm_export,
        "turbomace.export.checkpoint": tm_ckpt,
        "turbomace.export._symcon": tm_symcon,
        "turbomace.export._moments": tm_moments,
        "turbomace.export._single_element": tm_single,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)


def test_turbomace_multihead_workaround_checks_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model_file = tmp_path / "ft_mh.model"
    model_file.write_bytes(b"MODEL")

    # 1) Happy path: workaround collapses prog.meta["heads"] -> ["Default"],
    #    runs merge_symcon -> factor_symcon -> restrict_elements -> save in exact order
    state: dict = {"calls": [], "ops": ["embed", "conv", "symcon", "energy"]}
    _install_fake_turbomace(monkeypatch, state)
    out_mh = tmp_path / "out" / "ft_mh.tmace"
    res = export_turbomace_model(
        model_file,
        out_mh,
        head="Default",
        filter_elements=True,
        atomic_numbers=[1, 6, 8, 13, 14],
        merge_symcon="exact",
        factor_symcon=True,
    )
    assert res["status"] == "OK"
    assert out_mh.exists() and out_mh.stat().st_size > 0
    assert [c[0] for c in state["calls"]] == [
        "export_model_file",
        "merge_symcon",
        "factor_symcon",
        "restrict_elements",
        "save",
    ]
    # Workaround applied BEFORE merge_symcon/factor_symcon/restrict_elements
    assert state["calls"][1][2] == ["Default"]
    assert state["calls"][2][1] == ["Default"]
    assert state["calls"][3][2] == ["Default"]
    assert res["metadata"]["elements"] == [1, 6, 8, 13, 14]
    assert res["metadata"]["ops"] == 4
    assert res["metadata"]["tensors"] == 3
    assert res["metadata"]["merge_symcon"] == "exact"
    assert res["metadata"]["factor_symcon"] is True

    # 2) Unexpected op emits WARNING without aborting
    state["calls"].clear()
    state["ops"] = ["embed", "custom_mystery_op", "energy"]
    export_turbomace_model(
        model_file,
        tmp_path / "out" / "warn_ops.tmace",
        head="Default",
        filter_elements=False,
    )
    out_txt = capsys.readouterr().out
    assert "WARNING" in out_txt and "custom_mystery_op" in out_txt
    state["ops"] = ["embed", "conv", "symcon", "energy"]

    # 3) Safety check: non-empty program_heads raises RuntimeError
    state["program_heads"] = ["pt_head", "Default"]
    with pytest.raises(RuntimeError, match="program_heads"):
        export_turbomace_model(model_file, tmp_path / "out" / "bad1.tmace", head="Default")
    state["program_heads"] = None

    # 4) Safety check: mismatched prog.meta["head"] raises RuntimeError
    state["meta_head"] = "pt_head"
    with pytest.raises(RuntimeError, match="expected prog.meta"):
        export_turbomace_model(model_file, tmp_path / "out" / "bad2.tmace", head="Default")
    state.pop("meta_head", None)

    # 5) extra_args + multi-head + filter_elements raises clear ValueError
    with pytest.raises(ValueError, match="Cannot use turbomace.extra_args"):
        export_turbomace_model(
            model_file,
            tmp_path / "out" / "bad3.tmace",
            head="Default",
            filter_elements=True,
            atomic_numbers=[8, 14],
            extra_args=["--fp32"],
        )


def test_turbomace_single_head_resolution_and_cli_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "foundation.model"
    model_file.write_bytes(b"FOUNDATION")

    # Head resolution rules
    cfg_mh = {"blocks": {"mace_training": {"common_args": {"multiheads_finetuning": "True"}}}}
    assert resolve_turbomace_head(cfg_mh, {"head": None}) == "Default"
    assert resolve_turbomace_head(cfg_mh, {"head": ""}) is None
    assert resolve_turbomace_head(cfg_mh, {"head": False}) is None
    assert resolve_turbomace_head(cfg_mh, {"head": "custom_head"}) == "custom_head"
    cfg_sh = {"blocks": {"mace_training": {"common_args": {"multiheads_finetuning": "False"}}}}
    assert resolve_turbomace_head(cfg_sh, {"head": None}) is None

    # Single-head Python API with and without filter_elements
    state: dict = {"calls": []}
    _install_fake_turbomace(monkeypatch, state)
    res_filt = export_turbomace_model(
        model_file,
        tmp_path / "sh_filt.tmace",
        head=None,
        filter_elements=True,
        atomic_numbers=[8, 14],
    )
    assert res_filt["metadata"]["elements"] == [8, 14]
    assert [c[0] for c in state["calls"]] == ["export_model_file", "restrict_elements", "save"]
    assert state["calls"][0][2] is None

    state["calls"].clear()
    res_nofilt = export_turbomace_model(
        model_file,
        tmp_path / "sh_all.tmace",
        head=None,
        filter_elements=False,
        atomic_numbers=[8, 14],
    )
    assert [c[0] for c in state["calls"]] == ["export_model_file", "save"]
    assert res_nofilt["metadata"]["elements"] == [1, 6, 8, 13, 14, 26, 29]

    # Single-head CLI fallback when extra_args is set
    cmd = build_turbomace_command(
        "turbomace-export",
        model_file,
        tmp_path / "sh_cli.tmace",
        filter_elements=True,
        atomic_numbers=[8, 14],
        merge_symcon="fp64",
        factor_symcon=True,
        extra_args=["--fp32"],
    )
    assert "--elements" in cmd and "--merge-symcon" in cmd and "--factor-symcon" in cmd
    assert "--fp32" in cmd

    def _fake_cli_run(c, capture_output=True, text=True, check=False):
        out_p = Path(c[c.index("-o") + 1])
        out_p.write_bytes(b"CLI_TMACE")
        return subprocess.CompletedProcess(c, 0, stdout="ok", stderr="")

    monkeypatch.setattr("leyla.blocks.model_export.worker.subprocess.run", _fake_cli_run)
    res_cli = export_turbomace_model(
        model_file,
        tmp_path / "sh_cli.tmace",
        head=None,
        filter_elements=True,
        atomic_numbers=[8, 14],
        extra_args=["--fp32"],
    )
    assert res_cli["status"] == "OK"
    assert res_cli["metadata"]["mode"] == "cli"


def test_turbomace_config_check_dry_run_ld_preload_and_three_format_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Config validation accepts turbomace and rejects invalid merge_symcon / head=True
    ok_cfg = normalize_config({"blocks": {"model_export": {"formats": ["turbomace"]}}})
    validate_config(ok_cfg)
    with pytest.raises(ConfigError, match="merge_symcon"):
        validate_config(
            normalize_config(
                {
                    "blocks": {
                        "model_export": {
                            "formats": ["turbomace"],
                            "turbomace": {"merge_symcon": "invalid_mode"},
                        }
                    }
                }
            )
        )
    with pytest.raises(ConfigError, match="turbomace.head"):
        validate_config(
            normalize_config(
                {
                    "blocks": {
                        "model_export": {
                            "formats": ["turbomace"],
                            "turbomace": {"head": True},
                        }
                    }
                }
            )
        )

    # 2) leyla check warns when turbomace is unavailable, passes cleanly when export_bin exists in python_bin dir
    model_dir = tmp_path / "MODEL"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "best.model"
    model_path.write_bytes(b"MODEL")

    cfg_path = tmp_path / "tmace_cfg.yaml"
    base_cfg = {
        "system": {"xyz_elements": ["Si", "O", "H"]},
        "cluster": {"nvrtc_cache_dir": "/scratch/cache"},
        "blocks": {
            "mace_training": {
                "common_args": {
                    "multiheads_finetuning": "True",
                    "atomic_numbers": "[1, 8, 14]",
                }
            },
            "model_export": {
                "formats": ["lammps_pt", "symmetrix", "turbomace"],
                "models": [{"path": "MODEL/best.model", "label": "best", "head": "Default"}],
                "turbomace": {
                    "output_suffix": ".tmace",
                    "head": None,
                    "filter_elements": True,
                    "merge_symcon": "exact",
                    "factor_symcon": True,
                },
            },
        },
    }
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8", newline="\n")

    fake_bin_dir = tmp_path / "fake_venv" / "bin"
    fake_bin_dir.mkdir(parents=True)
    fake_py = fake_bin_dir / "python"
    fake_py.write_text("", encoding="utf-8")
    base_cfg["cluster"]["python_bin"] = fake_py.as_posix()
    cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8", newline="\n")

    monkeypatch.setattr("leyla.core.checker.shutil.which", lambda _name: None)
    rep_warn = run_preflight_checks(config_path=cfg_path, root_dir=tmp_path, block_names=["model_export"])
    assert any("turbomace" in w.message.lower() for w in rep_warn.warnings)

    (fake_bin_dir / "turbomace-export").write_text("", encoding="utf-8")
    rep_ok = run_preflight_checks(config_path=cfg_path, root_dir=tmp_path, block_names=["model_export"])
    assert not any("turbomace" in w.message.lower() for w in rep_ok.warnings)

    # 3) Dry-run injects LD_PRELOAD in SLURM script and writes 3-format manifest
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
    out_dir = tmp_path / "08_MODEL_EXPORT"
    sh_text = (out_dir / "model_export_myjob.sh").read_text(encoding="utf-8")
    assert "LD_PRELOAD" in sh_text
    assert "_LEYLA_LIBSTDCPP=" in sh_text
    assert "libstdc++.so.6" in sh_text

    manifest_path = out_dir / "model_export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["formats"] == ["lammps_pt", "symmetrix", "turbomace"]
    assert manifest["turbomace"]["resolved_head"] == "Default"
    assert manifest["turbomace"]["atomic_numbers"] == [1, 8, 14]

    # 4) Worker executes all 3 formats (lammps_pt + symmetrix + turbomace) into results & summary
    torch_state: dict = {
        "heads": ["pt_head", "Default"],
        "has_cueq": False,
        "cuda_available": False,
        "cueq_conversions": 0,
        "lammps_kwargs": [],
        "compiled": [],
        "saved_paths": [],
        "reloaded": [],
    }
    _install_fake_torch_stack(monkeypatch, torch_state)
    tm_state: dict = {"calls": []}
    _install_fake_turbomace(monkeypatch, tm_state)

    def _fake_sym(cmd, cwd=None, capture_output=True, text=True, check=False):
        (Path(cwd) / "best.json").write_text("{}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("leyla.blocks.model_export.worker.subprocess.run", _fake_sym)
    worker_out = run_worker_from_manifest(manifest_path)

    fmts = [rec["format"] for rec in worker_out["exports"]]
    assert fmts == ["lammps_pt", "symmetrix", "turbomace"]
    assert all(rec["status"] == "OK" for rec in worker_out["exports"])
    assert (out_dir / "best.tmace").exists()
    summary_text = Path(worker_out["summary_file"]).read_text(encoding="utf-8")
    assert "turbomace" in summary_text
    assert "best.tmace" in summary_text


def test_turbomace_011_dual_version_skips_missing_optional_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model_file = tmp_path / "ft_011.model"
    model_file.write_bytes(b"MODEL")

    class _FakeOp:
        def __init__(self, op: str) -> None:
            self.op = op

    class _FakeProg:
        def __init__(self, head: str) -> None:
            self.meta = {"head": head, "heads": ["pt_head", head], "program_heads": None, "atomic_numbers": [1, 6, 8, 14]}
            self.ops = [_FakeOp("embed"), _FakeOp("conv"), _FakeOp("energy")]
            self.tensors = ["t0", "t1"]

        def save(self, out_path: str) -> None:
            Path(out_path).write_bytes(b"TMACE_011_BYTES")

    # Simulate PyPI turbomace 0.1.1 (no _symcon, _moments, _single_element)
    tm_pkg = types.ModuleType("turbomace")
    tm_pkg.__version__ = "0.1.1"  # type: ignore[attr-defined]
    tm_export = types.ModuleType("turbomace.export")
    tm_ckpt = types.ModuleType("turbomace.export.checkpoint")
    tm_ckpt.export_model_file = lambda _p, head=None: _FakeProg(head or "Default")  # type: ignore[attr-defined]
    tm_export.checkpoint = tm_ckpt  # type: ignore[attr-defined]
    tm_pkg.export = tm_export  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "turbomace", tm_pkg)
    monkeypatch.setitem(sys.modules, "turbomace.export", tm_export)
    monkeypatch.setitem(sys.modules, "turbomace.export.checkpoint", tm_ckpt)
    for absent_mod in (
        "turbomace.export._symcon",
        "turbomace.export._moments",
        "turbomace.export._single_element",
    ):
        monkeypatch.setitem(sys.modules, absent_mod, None)  # triggers ModuleNotFoundError on import

    work_dir = tmp_path / "08_EXPORT_011"
    work_dir.mkdir()
    manifest_path = work_dir / "model_export_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "work_dir": work_dir.as_posix(),
                "formats": ["turbomace"],
                "models": [
                    {
                        "label": "seed8",
                        "sanitized_label": "seed8",
                        "path": model_file.as_posix(),
                        "head": "Default",
                    }
                ],
                "turbomace": {
                    "output_suffix": ".tmace",
                    "head": "Default",
                    "filter_elements": True,
                    "atomic_numbers": [1, 8, 14],
                    "merge_symcon": "exact",
                    "factor_symcon": True,
                    "extra_args": [],
                },
                "summary_file": "model_export_summary.txt",
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    out = run_worker_from_manifest(manifest_path)
    stdout = capsys.readouterr().out

    assert out["errors"] == []
    assert (work_dir / "seed8.tmace").exists()
    rec = out["exports"][0]
    assert rec["status"] == "OK"
    assert rec["metadata"]["turbomace_version"] == "0.1.1"
    assert rec["metadata"]["applied_passes"] == []
    assert rec["metadata"]["skipped_passes"] == [
        "merge_symcon(exact)",
        "factor_symcon",
        "restrict_elements",
    ]
    assert "0.1.1" in stdout
    assert "merge_symcon" in stdout and "factor_symcon" in stdout and "restrict_elements" in stdout
    assert "[WARNING] [WARNING]" not in stdout

    results_json = json.loads((work_dir / "model_export_results.json").read_text(encoding="utf-8"))
    assert results_json["exports"][0]["metadata"]["skipped_passes"] == rec["metadata"]["skipped_passes"]
    summary_txt = Path(out["summary_file"]).read_text(encoding="utf-8")
    assert "skipped_passes=" in summary_txt
