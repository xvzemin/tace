import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf


def test_training_help_without_config(monkeypatch, tmp_path, capsys):
    from tace.scripts.train import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tace-train", "--help"])
    main()
    assert "-cn tace.yaml" in capsys.readouterr().out


def test_hea25_training_recipe():
    from hydra import compose, initialize_config_dir

    path = Path(__file__).resolve().parents[1] / "examples/train/TACE/tace.yaml"
    with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
        cfg = compose(config_name=path.name)
    script = path.parents[2] / "data" / "download_hae25.py"
    target = runpy.run_path(str(script))["DATA_DIR"] / "HEA25.extxyz"
    assert Path(cfg.dataset.sources.default.train).expanduser() == target
    assert cfg.model.config.product_basis.type == "nl_cgtp"


@pytest.mark.parametrize(
    "optimizer", ["torch.optim.Adam", "tace.training.optimizer.HybridMuonOptimizer"]
)
def test_training_policy(monkeypatch, optimizer):
    from tace.execution.training import policy
    from tace.models.adapter import TensorModel

    cfg = {
        "optimizer": {"_target_": optimizer},
        "loss": {
            "_target_": "tace.training.loss.NormalLoss",
            "loss_property": ["energy", "forces", "stress"],
            "loss_function_name": [
                "mae_per_atom_energy",
                "l2mae_forces",
                "mae_voigt_stress",
            ],
        },
        "trainer": {
            "strategy": {"_target_": "tace.lightning.strategy.SimpleDDPStrategy"},
            "inference_mode": False,
        },
    }
    head = torch.nn.Module()
    head.target_property = cfg["loss"]["loss_property"]
    model = TensorModel(head)
    monkeypatch.setattr(policy, "use_cuda", lambda cfg: True)
    monkeypatch.setattr(policy, "resolve_backend", lambda: "cuda")
    monkeypatch.setattr(policy, "supports_compilation", lambda model: True)
    monkeypatch.setattr(
        "tace.execution.compile.joint.supports_joint_runtime", lambda: True
    )
    assert policy.training_mode(cfg, model) == "native"
    head.representation = torch.nn.Module()
    head.representation.interactions = torch.nn.ModuleList()
    head.representation.products = torch.nn.ModuleList()
    match = Mock(return_value=("cgtp", ""))
    monkeypatch.setattr(policy, "release_schedule", match)
    monkeypatch.delenv("TACE_EXECUTION", raising=False)
    assert policy.training_mode(cfg, model) == "capture"
    match.assert_called_once_with(model, task="joint_training")
    for force_loss in ("l2mae_forces", "l2mae_free_forces", "mae_forces"):
        ef = dict(
            cfg["loss"],
            loss_property=["energy", "forces"],
            loss_function_name=["mae_per_atom_energy", force_loss],
        )
        assert policy.capture_supported(dict(cfg, loss=ef), "auto") == (
            force_loss != "mae_forces"
        )
    for requested, expected in (
        ("auto", "capture"),
        ("fused", "capture"),
        ("compile", "compile"),
        ("eager", "native"),
    ):
        monkeypatch.setenv("TACE_EXECUTION", requested)
        assert policy.training_mode(cfg, model) == expected
    monkeypatch.delenv("TACE_EXECUTION")
    cfg["trainer"]["strategy"] = "auto"
    assert policy.training_mode(cfg, model) == "capture"
    cfg["trainer"]["strategy"] = "ddp"
    assert policy.training_mode(cfg, model) == "regional"
    cfg["trainer"]["strategy"] = "auto"
    match.return_value = (None, "")
    assert policy.training_mode(cfg, model) == "compile"
    with monkeypatch.context() as env:
        env.setenv("TACE_EXECUTION", "fused")
        with pytest.raises(ValueError, match="TACE_EXECUTION=fused"):
            policy.training_mode(cfg, model)
    match.return_value = ("cgtp", "")
    assert (
        policy.training_mode(dict(cfg, finetune_from_model="base.pt"), model)
        == "native"
    )
    assert policy.training_mode(dict(cfg, finetune={"type": "full"}), model) == "native"
    restored = TensorModel(head)
    restored.finetune_config = {"rules": [{"target": "*", "type": "full"}]}
    match.return_value = ("tace_7m", "")
    assert (
        policy.training_mode(dict(cfg, finetune_from_model="base.pt"), restored)
        == "regional"
    )
    match.return_value = ("cgtp", "")
    restored.finetune_config = {}
    assert (
        policy.training_mode(dict(cfg, resume_from_model="last.ckpt"), restored)
        == "native"
    )
    assert (
        policy.training_mode(dict(cfg, resume_from_model="last.ckpt"), model)
        == "capture"
    )
    cfg["trainer"]["accumulate_grad_batches"] = 2
    assert policy.training_mode(cfg, model) == "regional"
    cfg["trainer"]["accumulate_grad_batches"] = 1
    monkeypatch.setenv("TACE_EXECUTION", "eager")
    assert policy.training_mode(cfg, model) == "native"
    monkeypatch.delenv("TACE_EXECUTION")
    cfg["trainer"]["strategy"] = "fsdp"
    assert policy.training_mode(cfg, model) == "native"


def test_console_wraps_to_terminal_width(monkeypatch):
    import io
    import logging

    from tqdm.utils import disp_len

    from tace.utils.logger import TerminalHandler

    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    handler = TerminalHandler(stream)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    message = "Training: " + "多头" * 20 + "\n" + "/some/long/path" * 6
    record = logging.LogRecord("training", logging.INFO, "", 1, message, (), None)
    for width in (36, 72):
        monkeypatch.setenv("COLUMNS", str(width))
        lines = handler.format(record).splitlines()
        assert all(disp_len(line) < width for line in lines)
        assert "".join(line.strip() for line in lines).replace(" ", "") == (
            "[INFO]" + "".join(message.split())
        )
    monkeypatch.setattr(stream, "isatty", lambda: False)
    assert handler.format(record) == "[INFO] " + message


def test_backend_log(monkeypatch, caplog):
    from tace.execution.training.policy import log_training_backend
    from tace.lightning.model import LightningWrapperModel
    from tace.utils.env import RUNTIME_ENV

    strategy = SimpleNamespace(root_device=torch.device("cpu"))
    trainer = SimpleNamespace(
        strategy=strategy, world_size=1, is_global_zero=True, sanity_checking=True
    )
    rep = SimpleNamespace(interactions=[torch.nn.Identity()], products=[])
    model = SimpleNamespace(readout_fn=SimpleNamespace(representation=rep))
    module = SimpleNamespace(
        model=model,
        trainer=trainer,
        cfg={"dtype": {"matmul": "ieee"}},
        validation_execution=None,
    )
    with caplog.at_level("INFO"):
        log_training_backend(module)
        LightningWrapperModel.on_validation_epoch_start(module)
        assert "Validation execution:" not in caplog.text
        trainer.sanity_checking = False
        for _ in range(2):
            LightningWrapperModel.on_validation_epoch_start(module)
    assert caplog.text.count("Validation execution: eager") == 1
    assert all(caplog.text.count(f"{key}=") == 1 for key in RUNTIME_ENV)
    for field in (
        "device=cpu",
        "EQX=torch",
        "Host interactions by layer: Identity",
        "TACE_EXECUTION=auto",
        "Training execution: eager",
        "TACE_USE_TF32=0",
        "workspace=auto",
        "TACE_USE_CUE=0",
    ):
        assert field in caplog.text
    caplog.clear()
    trainer.is_global_zero = False
    with caplog.at_level("INFO"):
        log_training_backend(module)
    assert not caplog.records


@pytest.mark.parametrize("mode", ["native", "regional", "capture"])
def test_training_entry(monkeypatch, mode):
    from tace.execution.training import policy
    from tace.lightning import trainer
    from tace.scripts import train

    cfg = OmegaConf.create({"trainer": {"accelerator": "cpu"}, "dataset": {}})
    model = object()
    monkeypatch.setattr(train, "build", lambda cfg: (cfg, [], [], [], model, None))
    select = Mock(return_value=mode)
    monkeypatch.setattr(policy, "training_mode", select)
    ordinary, captured, builder = Mock(), Mock(), Mock()
    monkeypatch.setattr(trainer, "LightningWrapperModel", ordinary)
    monkeypatch.setattr("tace.lightning.capture.CapturedTrainingModule", captured)
    monkeypatch.setattr(trainer, "build_trainer", builder)
    monkeypatch.setattr(trainer, "log_parameters", lambda model: None)
    train.main.__wrapped__(cfg)
    select.assert_called_once_with(cfg, model)
    assert builder.call_args.kwargs["execution"] == mode
    selected = captured if mode == "capture" else ordinary
    builder.return_value.fit.assert_called_once_with(
        selected.return_value, datamodule=None, ckpt_path=None
    )


@pytest.mark.parametrize(
    "flag,value", [("TACE_EXECUTION", "eager"), ("TACE_USE_EQX", "0")]
)
def test_explicit_opt_out(monkeypatch, flag, value):
    from tace.execution.training.policy import use_cuda

    monkeypatch.setenv(flag, value)
    assert not use_cuda({})
