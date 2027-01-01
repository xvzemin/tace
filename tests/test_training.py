"""Lightning training, graph replay and EMA state."""

from copy import deepcopy
from unittest.mock import Mock, call

import pytest
import torch


def test_tace_execution_replay_loader_capacity():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch.utils.data import BatchSampler

    from tace.dataset.dataloader import EpochDataLoader, GraphDataLoader
    from tace.lightning.datamodule import GraphDataModule
    from tace.lightning.execution import ExecutionCallback

    dm = GraphDataModule.__new__(GraphDataModule)
    trainer = SimpleNamespace(datamodule=dm, train_dataloader=None)
    cb = ExecutionCallback(replay_bucket=(8, 100))
    step = Mock(capacity=cb.replay_bucket)
    cb._step = (None, step)

    def check(loader, expected):
        before = step.capacity
        step.clear.reset_mock()
        trainer.train_dataloader = loader
        cb.on_train_epoch_start(trainer, None)
        assert step.capacity == expected
        assert step.clear.call_count == int(before != expected)

    for cls in (GraphDataLoader, EpochDataLoader):
        check(cls(range(5), batch_size=3), (8, 100, 3))
        check(cls(range(5), batch_size=3), (8, 100, 3))
        check(cls(range(5), batch_size=2), (8, 100, 2))
    loader = GraphDataLoader(range(5), batch_size=3)
    loader.collate_fn = list
    check(loader, (8, 100))
    for loader in (
        None,
        GraphDataLoader(range(5), batch_size=1),
        GraphDataLoader(range(5), batch_size=9),
        GraphDataLoader(range(5), batch_size=3, drop_last=True),
        GraphDataLoader(range(5), batch_sampler=BatchSampler(range(5), 3, False)),
        GraphDataLoader(range(5), batch_size=3, exclude_keys=["forces"]),
    ):
        check(loader, (8, 100))
    trainer.datamodule = None
    check(GraphDataLoader(range(5), batch_size=3), (8, 100))
    for cap in ((8, 100, 4), ((8, 100, 4), (12, 125, 5))):
        cb = ExecutionCallback(replay_bucket=cap)
        cb._step = None, step
        step.capacity = cap
        trainer.datamodule = dm
        check(GraphDataLoader(range(5), batch_size=3), cap)


def test_lightning_training_routes(tmp_path, monkeypatch):
    """The automatic plan and an explicit provider never install two callbacks."""
    import pickle

    from tace.lightning.execution import ExecutionCallback
    from tace.lightning.strategy import SimpleDDPStrategy
    from tace.lightning.trainer import build_trainer

    cfg = {
        "callbacks": {
            "save": {"_target_": "lightning.pytorch.callbacks.ModelCheckpoint"}
        },
        "trainer": {
            "_target_": "lightning.Trainer",
            "accelerator": "cpu",
            "devices": 1,
            "default_root_dir": str(tmp_path),
        },
        "resume_from_model": "previous.ckpt",
    }

    def providers(**kwargs):
        return [
            cb
            for cb in build_trainer(cfg, **kwargs).callbacks
            if isinstance(cb, ExecutionCallback)
        ]

    cfg["dataset"] = {
        "sources": {"single": {"train": "train.xyz", "valid": "valid.xyz"}}
    }
    assert build_trainer(cfg).num_sanity_val_steps == 2
    silent = dict(cfg, trainer=dict(cfg["trainer"], enable_progress_bar=False))
    assert build_trainer(silent).progress_bar_callback is None
    assert isinstance(
        build_trainer(silent, execution="capture").strategy, SimpleDDPStrategy
    )
    assert "strategy" not in silent["trainer"]
    for requested, no_valid, expected in (
        (0, False, 0),
        (3, False, 3),
        (3, True, 0),
    ):
        configured = {
            **cfg,
            "trainer": {**cfg["trainer"], "num_sanity_val_steps": requested},
            "dataset": {
                "sources": {"x": {"train": "a", "valid": None if no_valid else "b"}}
            },
        }
        assert build_trainer(configured).num_sanity_val_steps == expected

    monkeypatch.setenv("TACE_USE_EQX", "1")
    monkeypatch.setenv("TACE_EXECUTION", "compile")
    assert not providers()
    monkeypatch.setenv("TACE_EXECUTION", "eager")
    assert not providers()
    (automatic,) = providers(execution="regional")
    assert automatic.backend is None and automatic.training_package is None
    cfg["callbacks"]["explicit"] = automatic
    assert providers(execution="regional") == [automatic]
    cb = {
        "_target_": "tace.lightning.execution.ExecutionCallback",
        "backend": "torch",
        "training_package": "local.pt2",
    }
    cfg["callbacks"]["explicit"] = cb
    from tace.scripts import train as entry

    monkeypatch.setattr(entry, "build", lambda *_: pytest.fail("started building data"))
    misplaced = dict(cfg, trainer={**cfg["trainer"], "callbacks": [cb]})
    with pytest.raises(ValueError, match="top-level callbacks"):
        entry.main.__wrapped__(misplaced)
    for key, value in (
        ("training_package", "joint.pt2"),
        ("replay_bucket", [24, 700]),
    ):
        missing_target = dict(cfg, callbacks={"integration": {key: value}})
        with pytest.raises(ValueError, match=f"{key} requires _target_"):
            entry.main.__wrapped__(missing_target)
    with pytest.raises(ValueError, match="either replay_bucket or training_package"):
        ExecutionCallback(training_package="train.pt2", replay_bucket=[24, 700])
    for bad in (
        (0, 4),
        (2, -1),
        [4],
        (True, 10),
        (24, 0, 0),
        (24, 0, True),
        (2, 1, 1, 1),
        [],
        [[8, 20], [24, 700, 4]],
        [[8, 20, 1], [24, 700, False]],
        "24",
    ):
        with pytest.raises(ValueError, match="replay_bucket"):
            ExecutionCallback(replay_bucket=bad)
    for capacity in ((24, 0), (24, 0, 4), ((8, 20, 1), (24, 700, 4))):
        cfg["callbacks"]["explicit"] = {
            "_target_": cb["_target_"],
            "replay_bucket": list(capacity),
        }
        (bucket_callback,) = providers(execution="regional")
        assert bucket_callback.replay_bucket == capacity
    crossing = [[40, 80, 2], [4, 90, 2], [40, 80, 2]]
    assert ExecutionCallback(replay_bucket=crossing).replay_bucket == (
        (4, 90, 2),
        (40, 80, 2),
    )
    cfg["callbacks"]["explicit"] = cb
    (configured,) = providers(execution="regional")
    # A DDP-spawn worker receives the settings, not a parent's runner/fit state.
    restored = pickle.loads(pickle.dumps(configured))
    assert (restored.backend, restored.training_package, restored._step) == (
        "torch",
        "local.pt2",
        None,
    )
    cfg["callbacks"]["other"] = dict(
        cb, _target_="tace.lightning.execution.ExecutionCallback"
    )
    with pytest.raises(ValueError, match="at most one"):
        providers(execution="regional")

    del cfg["callbacks"]["other"]
    with pytest.raises(ValueError, match="incompatible with capture"):
        providers(execution="capture")
    del cfg["callbacks"]["explicit"]
    assert not providers(execution="capture")


@pytest.mark.parametrize("keep_programs", [False, True])
def test_oam_validation_capture_lifetime(monkeypatch, keep_programs):
    from types import SimpleNamespace
    from weakref import ref

    from tace.lightning.capture import CapturedTrainingModule, GradientWorkspace

    model = torch.nn.Linear(3, 2)
    module = CapturedTrainingModule(
        {
            "model": {"config": {}},
            "misc": {},
            "loss": {
                "_target_": "tace.training.loss.normal.NormalLoss",
                "loss_property": ["energy"],
                "loss_function_name": ["mse_per_atom_energy"],
                "loss_property_weights": [1.0],
            },
        },
        model,
        ["energy"],
        [],
        {},
        capture_limit=2,
    )
    object.__setattr__(module, "canonical_model", model)
    module.training_loss = module.loss_fn
    calls = []
    stream_device = torch.device("cuda:2")
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    module.workspace = GradientWorkspace(model.parameters())
    allocation = ref(module.workspace.buffers[0])
    model.weight.grad = module.workspace.views[0]
    external = torch.zeros_like(model.bias)
    model.bias.grad = external
    adapter = model.adapter = SimpleNamespace(
        _compiled_cache={"evaluation": "independent"}
    )
    cases = {
        key: SimpleNamespace(artifact_info={"status": status})
        for key, status in (
            ("old", "saved"),
            ("one", "hit"),
            ("two", "saved"),
            ("fallback", "unsupported"),
        )
    }
    programs = module._training_programs()
    programs.update(cases)
    module.captured_training = SimpleNamespace(
        stream=SimpleNamespace(device=stream_device), programs=programs
    )
    if keep_programs:
        module.release_training_capture(keep_programs=True)
    else:
        module.release_training_capture()
    assert calls == [stream_device, "empty"]
    assert model.weight.grad is None and model.bias.grad is external
    assert module.workspace is module.captured_training is None and allocation() is None
    if keep_programs:
        assert module._training_programs() is programs
        assert list(programs) == ["one", "two"]
        assert all(programs[k] is cases[k] for k in programs)
        # Neither a different adapter nor changed trainability can reuse these runners.
        model.adapter = SimpleNamespace(_compiled_cache={})
        assert not module._training_programs()
        model.adapter = adapter
        assert module._training_programs() is programs
        model.bias.requires_grad_(False)
        assert not module._training_programs()
        module.release_training_capture()  # drop plans even with no active graph
    assert adapter._compiled_cache == {"evaluation": "independent"}


def test_training_retains_unmatched_model_without_copying(monkeypatch):
    from tace.execution import planner
    from tace.lightning.execution import ExecutionCallback

    source = torch.nn.Linear(1, 1)
    wrapper = torch.nn.Module()
    wrapper.model = source
    monkeypatch.setattr(
        planner, "shared_parameter_copy", lambda *_: pytest.fail("no-op copied model")
    )
    for provider, scope in (
        ("eqx_torch", "representation"),
        ("eqx_cuda", "representation"),
        ("cueq", "representation"),
        (None, "representation"),
        ("eqx_torch", "readout_fn"),
    ):
        report = planner.ExecutionPlan(
            "training",
            "torch",
            "regional",
            (
                planner.Region(
                    "products.0",
                    "native",
                    "host",
                    provenance="host_selected",
                    provider=provider,
                    scope=scope,
                ),
            ),
        )
        monkeypatch.setattr(planner, "plan", lambda *a, **kw: report)
        assert not ExecutionCallback()._install(wrapper, source)
        assert not ExecutionCallback(training_package="joint.pt2")._install(
            wrapper, source
        )
        assert wrapper.model is source


@pytest.mark.parametrize(
    "package, replace_weights, expected",
    [(None, False, [False]), (None, True, [False, True]), ("joint.pt2", False, [True])],
)
def test_training_prefers_checkpoint_compatible_whole_plan(
    monkeypatch, package, replace_weights, expected
):
    from copy import copy, deepcopy
    from types import SimpleNamespace

    from tace.execution import planner
    from tace.lightning.execution import ExecutionCallback

    source = torch.nn.Linear(3, 2)
    source.readout_fn = torch.nn.Module()
    source.readout_fn.representation = torch.nn.Module()
    source.readout_fn.representation.interactions = torch.nn.ModuleList(
        [torch.nn.Identity()]
    )
    wrapper = torch.nn.Module()
    wrapper.model = source
    attempts = []

    def plan(model, *, backend, task, regional_only):
        assert model is source and task == "training"
        attempts.append(regional_only)
        return planner.ExecutionPlan(
            task,
            "torch",
            "regional" if regional_only else "whole",
            (planner.Region("interactions.0", "torch", "test", lower=copy),),
        )

    def whole(model):
        assert model is source
        return deepcopy(model) if replace_weights else copy(model)

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(
        planner.released, "program", lambda name: SimpleNamespace(optimize=whole)
    )
    assert ExecutionCallback(training_package=package)._install(wrapper, source)
    assert attempts == expected
    assert wrapper.model is not source and wrapper.model.weight is source.weight


def test_packaged_training_loss_preserves_accumulation_and_unused_parameters(
    monkeypatch,
):
    from tace.execution.compile import training as aoti
    from tace.lightning.execution import _packaged_loss

    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    objective = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    params = {
        "model.weight": model.weight,
        "model.bias": model.bias,
        "loss_fn.weight": objective.weight,
    }
    validations = []

    def run(data, parameters, buffers):
        assert parameters is params
        data = data["label"]
        return (
            {},
            data.sum(),
            {
                name: None if name == "model.bias" else torch.full_like(p, data.item())
                for name, p in params.items()
            },
        )

    monkeypatch.setattr(aoti, "load_training", lambda *args, **kw: run)
    monkeypatch.setattr(aoti, "training_inputs", lambda m, o, data: (data, params, {}))
    monkeypatch.setattr(aoti, "training_batch", lambda m, o, data: data)
    monkeypatch.setattr(
        aoti, "validate_training_model", lambda *args: validations.append(args)
    )
    compute = _packaged_loss("train.pt2", model, objective, torch.device("cpu"))
    for value in (1.0, 5.0):
        _, loss = compute(
            {"label": torch.tensor(value, dtype=torch.float64)}, objective
        )
        (loss / 2).backward()
    assert len(validations) == 1 and validations[0][:3] == (run, model, objective)
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 3))
    torch.testing.assert_close(
        objective.weight.grad, torch.full_like(objective.weight, 3)
    )
    assert model.bias.grad is None
    with pytest.raises(ValueError, match="original loss module"):
        compute({"label": torch.tensor(1.0)}, torch.nn.Identity())
    with pytest.raises(ValueError, match="batch tensor fields"):
        compute({"label": torch.tensor(1.0), "new_input": torch.zeros(2)}, objective)
    objective.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="Trainable parameters changed"):
        compute({"label": torch.tensor(1.0)}, objective)


def test_packaged_fit_owns_only_its_instance_loss(monkeypatch):
    from types import SimpleNamespace

    from tace.lightning import execution

    model = torch.nn.Linear(1, 1)
    other = torch.nn.Linear(1, 1)
    wrapper = SimpleNamespace(model=model, loss_fn=object(), device=torch.device("cpu"))
    callback = execution.ExecutionCallback(training_package="test.pt2")

    def step(data, loss_fn):
        return data, loss_fn

    loader = Mock(return_value=step)
    monkeypatch.setattr(execution, "_packaged_loss", loader)
    model.forward_loss = object()
    with pytest.raises(ValueError, match="existing model.forward_loss"):
        callback.on_fit_start(None, wrapper)
    loader.assert_not_called()
    del model.forward_loss
    original_keys = tuple(model.state_dict())
    callback.on_fit_start(None, wrapper)
    assert model.forward_loss(3, wrapper.loss_fn) == (3, wrapper.loss_fn)
    assert tuple(model.state_dict()) == original_keys and not hasattr(
        other, "forward_loss"
    )
    wrapper.model = other  # Another exception handler already restored its model.
    callback.on_exception(None, wrapper, RuntimeError("interrupted"))
    assert not hasattr(model, "forward_loss")
    # Fit-time rebindings by other user callbacks do not belong to this hook.
    wrapper.model = model
    callback.on_fit_start(None, wrapper)
    replacement = object()
    model.forward_loss = replacement
    callback.teardown(None, wrapper, "fit")
    assert model.forward_loss is replacement


def test_tace_execution_auto_replay_eligibility_and_fit_ownership(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.plugins.precision import Precision
    from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy

    from tace.execution.training.replay_loss import OnlineTrainingLoss
    from tace.lightning.execution import ExecutionCallback

    model = torch.nn.Linear(2, 1, dtype=torch.float32)
    source = torch.nn.Linear(2, 1, dtype=torch.float32)
    source.weight, source.bias = model.weight, model.bias
    objective = torch.nn.Identity()
    wrapper = SimpleNamespace(model=model, loss_fn=objective)
    trainer = SimpleNamespace(
        strategy=SingleDeviceStrategy(device="cuda"),
        train_dataloader=SimpleNamespace(batch_size=16),
        optimizers=[torch.optim.AdamW(model.parameters())],
        precision_plugin=Precision(),
        accumulate_grad_batches=1,
        num_training_batches=256,
        val_check_batch=256,
        enable_validation=True,
        max_steps=-1,
        global_step=0,
        fast_dev_run=False,
        fit_loop=Mock(),
    )
    trainer.fit_loop.epoch_loop.batch_progress.current.completed = 0
    first, second = Mock(), Mock()
    admit = Mock(side_effect=(first, second))
    monkeypatch.setattr(OnlineTrainingLoss, "try_create", admit)

    def start(callback):
        callback._source = source
        wrapper.model = model
        callback.on_train_epoch_start(trainer, wrapper)

    for options in (
        {"replay_bucket": None},
        {"backend": "torch"},
        {"training_package": "model.pt2"},
    ):
        start(ExecutionCallback(**options))
    for key, value in (
        ("num_training_batches", 8),
        ("num_training_batches", None),
        ("num_training_batches", float("nan")),
        ("val_check_batch", 8),
        ("val_check_batch", None),
        ("val_check_batch", 0),
        ("val_check_batch", "00:05:00"),
        ("max_steps", 8),
        ("accumulate_grad_batches", 2),
        ("strategy", DDPStrategy()),
        ("optimizers", []),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(trainer, key, value)
            start(ExecutionCallback())
    with monkeypatch.context() as patch:
        patch.setattr(torch.distributed, "is_initialized", lambda: True)
        start(ExecutionCallback())
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "val_check_batch", 64)
        patch.setattr(
            trainer.fit_loop.epoch_loop.batch_progress.current, "completed", 60
        )
        start(ExecutionCallback())
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "num_training_batches", float("inf"))
        patch.setattr(trainer, "val_check_batch", float("inf"))
        start(ExecutionCallback())
    replacement = object()
    model.forward_loss = replacement
    start(ExecutionCallback())
    assert model.forward_loss is replacement
    del model.forward_loss
    admit.assert_not_called()

    callback = ExecutionCallback()
    start(callback)
    assert model.forward_loss is first and not hasattr(source, "forward_loss")
    callback.on_train_epoch_start(trainer, wrapper)
    admit.assert_called_once_with(
        model, trainer.optimizers[0], objective, ddp=False, batch_size=16
    )
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "max_steps", 64)
        patch.setattr(trainer, "global_step", 48)
        assert first.allow_capture(16)
        assert not first.allow_capture(128)
        patch.setattr(trainer, "global_step", 49)
        assert not first.allow_capture(16)
    callback.on_validation_start(trainer, wrapper)
    first.clear.assert_called_once()
    assert model.forward_loss is first
    first.clear.reset_mock()
    callback.on_exception(trainer, wrapper, RuntimeError("interrupted"))
    first.clear.assert_called_once()
    assert wrapper.model is source and not hasattr(model, "forward_loss")

    start(callback)
    assert model.forward_loss is second
    model.forward_loss = replacement
    callback.teardown(trainer, wrapper, "fit")
    second.clear.assert_called_once()
    assert model.forward_loss is replacement and wrapper.model is source


def test_tace_execution_replay_across_validation(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.callbacks import Callback

    from tace.dataset.dataloader import GraphDataLoader
    from tace.execution.training.replay_loss import (
        OnlineTrainingLoss,
        _loss_signature,
    )
    from tace.lightning.callbacks import EMACallback
    from tace.lightning.datamodule import GraphDataModule
    from tace.lightning.execution import ExecutionCallback
    from tace.training.loss.normal import NormalLoss

    callback = ExecutionCallback()
    wrapper = torch.nn.Module()
    model = wrapper.model = torch.nn.Linear(2, 1)
    objective = wrapper.loss_fn = NormalLoss(
        ["energy", "forces", "stress"],
        ["mse_per_atom_energy", "mse_forces", "mse_stress"],
        [1.0] * 3,
    )
    optimizer = torch.optim.AdamW(model.parameters())
    step = OnlineTrainingLoss(
        model, optimizer, objective, _loss_signature(objective), "regional_cgtp", None
    )
    callback._step, callback._source = (model, step), model
    model.forward_loss = step
    step.clear, step.can_retain = Mock(), Mock(return_value=True)
    step.can_resume = Mock(
        side_effect=lambda m, opt, loss: m.training and loss is objective
    )
    batch = dict(positions=torch.zeros(4, 3), edge_index=torch.zeros(2, 8), ptr=[0, 4])
    trainer = SimpleNamespace(
        datamodule=GraphDataModule.__new__(GraphDataModule),
        val_dataloaders=GraphDataLoader([batch]),
        num_val_batches=[1],
        reload_dataloaders_every_n_epochs=0,
        callbacks=[callback],
        should_stop=False,
        max_epochs=3,
        current_epoch=0,
        max_steps=-1,
        global_step=0,
        optimizers=[optimizer],
        strategy=SimpleNamespace(root_device=torch.device("cuda:0")),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 1024)

    def validate(data=batch):
        model.eval()
        callback.on_validation_start(trainer, wrapper)
        callback.on_validation_batch_start(trainer, wrapper, data, 0)
        callback.on_validation_end(trainer, wrapper)
        model.train()

    validate()
    step.clear.assert_called_once()  # First complete validation measures its footprint.
    step.clear.reset_mock()
    step.policy.choose((40, 900, 8))
    assert step.policy.pending and step.policy.probe is not None
    validate()
    assert not step.policy.pending and step.policy.probe is None
    step.can_resume.assert_not_called()
    callback.on_train_batch_start(trainer, wrapper, batch, 0)
    step.can_resume.assert_called_once_with(model, optimizer, objective)
    step.clear.assert_not_called()

    validate()
    replacement = wrapper.loss_fn = deepcopy(objective)
    callback.on_train_batch_start(trainer, wrapper, batch, 0)
    step.can_resume.assert_called_with(model, optimizer, replacement)
    step.clear.assert_called_once()
    wrapper.loss_fn = objective
    step.clear.reset_mock()
    validate({**batch, "edge_index": torch.zeros(2, 9)})
    step.clear.assert_called_once()  # The previously measured shape no longer covers it.
    step.clear.reset_mock()
    step.can_retain.side_effect = (True, False)
    validate()  # Another consumer can claim memory after validation starts.
    step.clear.assert_called_once()
    step.can_retain.side_effect = None

    class CustomValidation(Callback):
        def on_validation_epoch_start(self, trainer, pl_module):
            pass

    ema = EMACallback(device="cpu")
    ema.initialize(wrapper)
    initial = model.weight.detach().clone()
    ema.ema.shadow_params[0].zero_()
    for other in (ema, CustomValidation()):
        step.clear.reset_mock()
        trainer.callbacks = [other, callback]
        if other is ema:
            ema.on_validation_start(trainer, wrapper)
            torch.testing.assert_close(model.weight, torch.zeros_like(initial))
        validate()
        step.clear.assert_called_once()
        if other is ema:
            ema.on_validation_end(trainer, wrapper)
            torch.testing.assert_close(model.weight, initial)

    explicit = ExecutionCallback(replay_bucket=(4, 8))
    explicit._step = model, step
    step.clear.reset_mock()
    explicit.on_validation_start(trainer, wrapper)
    step.clear.assert_called_once()


def test_tace_execution_native_ema_validation_retention(monkeypatch):
    from types import SimpleNamespace

    from tace.dataset.dataloader import GraphDataLoader
    from tace.execution.training.replay_loss import OnlineTrainingLoss
    from tace.lightning.callbacks import EMACallback
    from tace.lightning.datamodule import GraphDataModule
    from tace.lightning.execution import (
        ExecutionCallback,
        _profile_validation,
    )

    plan, ema = ExecutionCallback(), EMACallback()
    module = torch.nn.Module()
    module.device = torch.device("cpu")
    model = module.model = torch.nn.Linear(2, 1)
    objective = module.loss_fn = torch.nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters())
    step = OnlineTrainingLoss(
        model, opt, objective, (("energy", "forces", "stress"),), "regional_cgtp", None
    )
    plan._source, plan._step, model.forward_loss = model, (model, step), step
    step.clear, step.can_retain, step.can_resume = (
        Mock(),
        Mock(return_value=True),
        Mock(return_value=True),
    )
    batch = dict(positions=torch.zeros(4, 3), edge_index=torch.zeros(2, 8), ptr=[0, 4])
    trainer = SimpleNamespace(
        datamodule=GraphDataModule.__new__(GraphDataModule),
        val_dataloaders=GraphDataLoader([batch]),
        reload_dataloaders_every_n_epochs=0,
        num_val_batches=[1],
        callbacks=[plan, ema],
        should_stop=False,
        max_epochs=3,
        current_epoch=0,
        max_steps=-1,
        global_step=0,
        optimizers=[opt],
        strategy=SimpleNamespace(root_device=module.device),
        sanity_checking=True,
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 1024)
    initial = model.weight.detach().clone()
    address = model.weight.data_ptr()
    size = sum(p.numel() * p.element_size() for p in model.parameters())

    def start():
        model.eval()
        plan.on_validation_start(trainer, module)
        ema.on_validation_start(trainer, module)
        plan.on_validation_batch_start(trainer, module, batch, 0)
        plan.on_validation_end(trainer, module)

    def restore():
        ema.on_validation_end(trainer, module)
        torch.testing.assert_close(model.weight, initial)
        assert model.weight.data_ptr() == address
        model.train()
        plan.on_train_batch_start(trainer, module, batch, 0)

    start()  # Sanity can qualify one complete pass, even with an unbound native EMA.
    restore()
    step.clear.assert_called_once()
    assert plan._validation_profile.ema is ema
    step.clear.reset_mock()
    trainer.sanity_checking = False
    ema.ema.shadow_params[0].zero_()
    start()
    assert not torch.count_nonzero(model.weight)
    assert step.can_retain.call_args_list[-2:] == [
        call(1024, extra_bytes=size),
        call(1024),
    ]
    restore()
    step.can_resume.assert_called_once_with(model, opt, objective)
    step.clear.assert_not_called()

    start()
    plan.on_train_batch_start(
        trainer, module, batch, 0
    )  # An unfinished swap cannot resume.
    step.clear.assert_called_once()
    restore()
    step.clear.reset_mock()
    trainer.current_epoch = 2
    start()
    restore()
    step.clear.assert_called_once()  # Final validation never keeps graphs.

    class OtherEMA(EMACallback):
        pass

    for callbacks in (
        [ema, plan],
        [plan, ema, ema],
        [plan, OtherEMA()],
        [plan, EMACallback(device="cpu")],
    ):
        trainer.callbacks = callbacks
        assert _profile_validation(trainer, plan, module) is None
    trainer.callbacks = [plan, ema]
    for owner, key, invalid in (
        (ema, "pending_state", {}),
        (ema, "owner", lambda: None),
        (ema.ema, "_params_refs", []),
        (ema.ema, "shadow_params", [p.double() for p in ema.ema.shadow_params]),
        (ema.ema, "copy_to", lambda: None),
    ):
        with monkeypatch.context() as change:
            change.setattr(owner, key, invalid)
            assert _profile_validation(trainer, plan, module) is None


def test_tace_execution_ddp_auto_admission(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.plugins.precision import Precision
    from lightning.pytorch.strategies import DDPStrategy
    from torch.nn.parallel import DistributedDataParallel

    from tace.execution.training.replay_loss import OnlineTrainingLoss
    from tace.lightning import execution

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    objective = SimpleNamespace(loss_property=("energy", "forces", "stress"))
    wrapped = SimpleNamespace(model=model, loss_fn=objective)
    strategy = DDPStrategy(parallel_devices=[torch.device("cuda:0")])
    ddp = DistributedDataParallel.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.module = wrapped
    ddp.process_group = torch.distributed.group.WORLD
    ddp._comm_hooks = []
    ddp.parameters_to_ignore = set()
    ddp.static_graph = ddp.find_unused_parameters = False
    ddp.broadcast_buffers = True
    ddp.require_backward_grad_sync = ddp.require_forward_param_sync = True
    ddp._join_config = SimpleNamespace(enable=False)
    strategy.model = ddp
    trainer = SimpleNamespace(
        strategy=strategy,
        optimizers=[optimizer],
        precision_plugin=Precision(),
        accumulate_grad_batches=1,
        num_training_batches=64,
        train_dataloader=SimpleNamespace(batch_size=8),
        num_val_batches=[4],
        val_check_batch=64,
        enable_validation=True,
        max_steps=-1,
        fast_dev_run=False,
        global_step=0,
        fit_loop=Mock(),
    )
    trainer.fit_loop.epoch_loop.batch_progress.current.completed = 0
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    admit = Mock(return_value=Mock())
    monkeypatch.setattr(OnlineTrainingLoss, "try_create", admit)
    agree = execution._agree_ddp_replay
    peer = []

    def reduce(vote, op):
        assert op == dist.ReduceOp.MIN
        if peer:
            other = vote.new_tensor(peer)
            vote.copy_(vote.minimum(torch.stack((other, -other))))

    reduce = Mock(side_effect=reduce)
    monkeypatch.setattr(dist, "all_reduce", reduce)

    def cpu_vote(trainer, objective, step, remaining):
        cpu_trainer = SimpleNamespace(**vars(trainer))
        cpu_trainer.strategy = SimpleNamespace(root_device="cpu")
        return agree(cpu_trainer, objective, step, remaining)

    monkeypatch.setattr(execution, "_agree_ddp_replay", cpu_vote)

    def run(expected_admit, expected_install, expected_votes=1):
        callback = execution.ExecutionCallback()
        callback._defer_auto_ddp = True
        callback._source = torch.nn.Identity()
        admit.reset_mock()
        reduce.reset_mock()
        callback.on_train_epoch_start(trainer, wrapped)
        callback.on_train_epoch_start(trainer, wrapped)
        assert reduce.call_count == expected_votes
        if expected_admit:
            admit.assert_called_once_with(
                model, optimizer, objective, ddp=True, batch_size=8
            )
        else:
            admit.assert_not_called()
        assert hasattr(model, "forward_loss") == expected_install
        if expected_install:
            assert model.forward_loss is admit.return_value
            del model.forward_loss

    run(True, True)
    with monkeypatch.context() as patch:
        # A sanity-validation forward does not disable DDP training sync.
        patch.setattr(ddp, "require_forward_param_sync", False)
        run(True, True)
        patch.setattr(ddp, "require_backward_grad_sync", False)
        run(False, False)
    for remote in (
        [0, 64, 64, 4, 64],
        [1, 64, 64, 4, 64],
        [2, 63, 64, 4, 64],
        [2, 64, 60, 4, 64],
        [2, 64, 64, 3, 64],
        [2, 64, 64, 4, 63],
    ):
        peer[:] = remote
        run(True, False)
    peer.clear()
    for owner, key, value in (
        (ddp, "static_graph", True),
        (ddp, "find_unused_parameters", True),
        (ddp, "_comm_hooks", [object()]),
        (ddp, "broadcast_buffers", False),
        (ddp, "require_backward_grad_sync", False),
        (ddp, "parameters_to_ignore", {"weight"}),
        (ddp._join_config, "enable", True),
        (strategy, "_ddp_comm_hook", object()),
        (trainer, "accumulate_grad_batches", 2),
        (trainer, "max_steps", 8),
        (trainer, "fast_dev_run", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, value)
            run(False, False)
    with monkeypatch.context() as patch:
        patch.setattr(ddp, "process_group", object())
        run(False, False, expected_votes=0)


@pytest.mark.parametrize("use_num_updates", [False, True])
@pytest.mark.parametrize("shadow_dtype", [None, torch.float32, torch.float64])
def test_ema_update_mixed_precision(use_num_updates, shadow_dtype):
    from tace.training.ema import ExponentialMovingAverage

    parameters = [
        torch.nn.Parameter(
            torch.linspace(-1.7, 1.9, 12, dtype=dtype).reshape(3, 4).T,
            requires_grad=requires_grad,
        )
        for dtype in (torch.float32, torch.float64)
        for requires_grad in (True, False)
    ]
    parameters.extend(
        [torch.nn.Parameter(torch.tensor(0.7)), torch.nn.Parameter(torch.empty(0))]
    )
    ema = ExponentialMovingAverage(parameters, 0.999, use_num_updates)
    ema.to(dtype=shadow_dtype)
    expected = [value.clone() for value in ema.shadow_params]
    shadow_refs = list(ema.state_dict()["shadow_params"])
    for step in range(1, 9):
        decay = min(0.999, (1 + step) / (10 + step)) if use_num_updates else 0.999
        with torch.no_grad():
            for reference, parameter in zip(expected, parameters):
                parameter.add_(step * 0.037)
                # Reference the previous per-parameter implementation, including
                # intermediate rounding when shadow and model dtypes differ.
                delta = reference - parameter
                delta.mul_(1 - decay)
                reference.sub_(delta)
        ema.update(iter(parameters) if step % 2 else None)
        for actual, reference, original in zip(
            ema.shadow_params, expected, shadow_refs
        ):
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            assert actual is original
            assert not actual.requires_grad
        assert all(parameter.grad is None for parameter in parameters)
    assert ema.num_updates == (8 if use_num_updates else None)
    assert [parameter.requires_grad for parameter in parameters[:4]] == [
        True,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("use_num_updates", [False, True])
def test_ema_checkpoint_resume_and_restore(tmp_path, use_num_updates):
    from tace.training.ema import ExponentialMovingAverage

    parameters = [
        torch.nn.Parameter(torch.tensor([0.2, -0.7], dtype=torch.float32)),
        torch.nn.Parameter(
            torch.tensor([1.1, -0.3], dtype=torch.float64), requires_grad=False
        ),
    ]
    ema = ExponentialMovingAverage(parameters, 0.95, use_num_updates)
    with torch.no_grad():
        for parameter in parameters:
            parameter.add_(0.13)
    ema.update()
    ema.store()
    path = tmp_path / "ema.pt"
    torch.save(ema.state_dict(), path)
    restored_parameters = [
        torch.nn.Parameter(parameter.detach().clone(), parameter.requires_grad)
        for parameter in parameters
    ]
    restored = ExponentialMovingAverage(restored_parameters, 0.1)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.decay == ema.decay
    assert restored.num_updates == ema.num_updates
    for actual, expected in zip(restored.collected_params, ema.collected_params):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.data_ptr() != expected.data_ptr()
    for _ in range(3):
        with torch.no_grad():
            for original, resumed in zip(parameters, restored_parameters):
                original.mul_(0.73)
                resumed.mul_(0.73)
        ema.update()
        restored.update()
    for actual, expected in zip(restored.shadow_params, ema.shadow_params):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.data_ptr() != expected.data_ptr()
    originals = [parameter.detach().clone() for parameter in restored_parameters]
    with pytest.raises(RuntimeError, match="validation failed"):
        with restored.average_parameters():
            for parameter, shadow in zip(restored_parameters, restored.shadow_params):
                torch.testing.assert_close(parameter, shadow, atol=0, rtol=0)
            raise RuntimeError("validation failed")
    for parameter, original in zip(restored_parameters, originals):
        torch.testing.assert_close(parameter, original, atol=0, rtol=0)


@pytest.mark.parametrize(
    "accelerator",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_ema_callback_training_and_standalone_evaluation(tmp_path, accelerator):
    import lightning as L
    from torch.utils.data import DataLoader

    from tace.lightning.callbacks import EMACallback

    class Model(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.ones_(self.model.weight)

        def training_step(self, batch, batch_idx):
            return self.model(batch).square().mean()

        def validation_step(self, batch, batch_idx):
            self.log("weight", self.model(batch).mean())

        test_step = validation_step

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    def trainer(callback, epochs=1):
        return L.Trainer(
            accelerator=accelerator,
            devices=1,
            callbacks=[callback],
            max_epochs=epochs,
            accumulate_grad_batches=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )

    data = DataLoader(torch.ones(4, 1), batch_size=1)
    model, callback = (
        Model(),
        EMACallback(decay=0.5, use_num_updates=False, device="cpu"),
    )
    fit = trainer(callback)
    fit.fit(model, train_dataloaders=data)
    # Two optimizer steps: raw weights 1 -> .8 -> .64, EMA 1 -> .9 -> .77.
    assert fit.global_step == 2
    assert model.model.weight.item() == pytest.approx(0.64)
    assert callback.ema.shadow_params[0].item() == pytest.approx(0.77)
    path = tmp_path / "ema.ckpt"
    fit.save_checkpoint(path)

    fresh = Model()
    eval_ema = EMACallback(device="cpu")
    evaluation = trainer(eval_ema)
    for evaluate in (evaluation.validate, evaluation.test):
        result = evaluate(fresh, dataloaders=data, ckpt_path=path, verbose=False)
        assert result[0]["weight"] == pytest.approx(0.77)
        assert fresh.model.weight.item() == pytest.approx(0.64)
        assert eval_ema.ema.collected_params is None

    resume_ema = EMACallback(device="cpu")
    resumed = trainer(resume_ema, epochs=2)
    resumed.fit(fresh, train_dataloaders=data, ckpt_path=path)
    expected = (0.77 + 0.64 * 0.8) * 0.5
    expected = (expected + 0.64 * 0.8**2) * 0.5
    assert resume_ema.ema.shadow_params[0].item() == pytest.approx(expected)

    weights = torch.load(path, weights_only=False)
    del weights["ema_state_dict"]
    raw = tmp_path / "raw.ckpt"
    torch.save(weights, raw)
    result = evaluation.test(fresh, dataloaders=data, ckpt_path=raw, verbose=False)
    assert result[0]["weight"] == pytest.approx(0.64)
