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


@pytest.mark.parametrize("recipe", ["TACE/tace.yaml", "TACE-LES/tace-les.yaml"])
def test_recipe_uses_bundled_training_data(recipe):
    from hydra import compose, initialize_config_dir

    path = Path(__file__).resolve().parents[1] / "examples" / "train" / recipe
    with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
        cfg = compose(config_name=path.name)
    assert (path.parent / cfg.dataset.train_file).is_file()


@pytest.mark.parametrize(
    "optimizer", ["torch.optim.Adam", "tace.utils.optimizer.HybridMuonOptimizer"]
)
def test_training_policy(monkeypatch, optimizer):
    from tace.execution.training import policy
    from tace.models.adapter import TensorModel

    cfg = {
        "optimizer": {"_target_": optimizer},
        "loss": {
            "_target_": "tace.utils.loss.NormalLoss",
            "loss_property": ["energy", "forces", "stress"],
            "loss_function_name": [
                "mae_energy_per_atom",
                "l2mae_forces",
                "mae_voigt_stress",
            ],
        },
        "trainer": {
            "strategy": {"_target_": "tace.utils.strategy.SimpleDDPStrategy"},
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
    monkeypatch.delenv("TACE_USE_COMPILE", raising=False)
    assert policy.training_mode(cfg, model) == "capture"
    match.assert_called_once_with(model, task="joint_training")
    cfg["trainer"]["strategy"] = "auto"
    assert policy.training_mode(cfg, model) == "capture"
    cfg["trainer"]["strategy"] = "ddp"
    assert policy.training_mode(cfg, model) == "regional"
    cfg["trainer"]["strategy"] = "auto"
    match.return_value = (None, "")
    assert policy.training_mode(cfg, model) == "compile"
    match.return_value = ("cgtp", "")
    assert (
        policy.training_mode(dict(cfg, finetune_from_model="base.pt"), model)
        == "native"
    )
    assert policy.training_mode(dict(cfg, finetune={"type": "full"}), model) == "native"
    restored = TensorModel(head)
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
    monkeypatch.setenv("TACE_USE_COMPILE", "0")
    assert policy.training_mode(cfg, model) == "regional"
    cfg["trainer"]["strategy"] = "fsdp"
    assert policy.training_mode(cfg, model) == "native"


def test_backend_log(monkeypatch, caplog):
    from tace.execution.training.policy import log_training_backend
    from tace.utils.env import ACCELERATION_ENV

    for flag in ACCELERATION_ENV.values():
        monkeypatch.delenv(flag, raising=False)
    strategy = SimpleNamespace(root_device=torch.device("cpu"))
    trainer = SimpleNamespace(strategy=strategy, world_size=1)
    rep = SimpleNamespace(interactions=[torch.nn.Identity()], products=[])
    model = SimpleNamespace(readout_fn=SimpleNamespace(representation=rep))
    with caplog.at_level("DEBUG"):
        log_training_backend(model, trainer)
    for field in (
        "device=cpu",
        "EQX=torch",
        "Host interactions by layer: Identity",
        "TACE_USE_OPTIMIZE=auto",
        "TACE_USE_CUE=0",
    ):
        assert field in caplog.text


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
    cfg.fast_schedule = "invalid"
    with pytest.raises(ValueError, match="fast_schedule"):
        train.main.__wrapped__(cfg)


@pytest.mark.parametrize("flag", ["TACE_USE_OPTIMIZE", "TACE_USE_EQX"])
def test_explicit_opt_out(monkeypatch, flag):
    from tace.execution.training.policy import use_cuda

    monkeypatch.setenv(flag, "0")
    assert not use_cuda({})
