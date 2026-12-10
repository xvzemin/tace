import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize("recipe", ["TACE/tace.yaml", "TACE-LES/tace-les.yaml"])
def test_recipe_uses_bundled_training_data(recipe):
    from hydra import compose, initialize_config_dir

    path = Path(__file__).resolve().parents[1] / "examples" / "train" / recipe
    with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
        cfg = compose(config_name=path.name)
    assert (path.parent / cfg.dataset.train_file).is_file()


@pytest.fixture
def xl_training_recipe():
    from atomfuse.models.tace.tace_oam_xl_v2.contract import ARCHITECTURE

    cfg = OmegaConf.create(
        {
            "model": {"config": {"_target_": "tace.models.SphericalTACE"}},
            "optimizer": {"_target_": "tace.utils.optimizer.HybridMuonOptimizer"},
            "loss": {
                "_target_": "tace.utils.loss.NormalLoss",
                "loss_property": ["energy", "forces", "stress"],
                "loss_function_name": [
                    "mae_energy_per_atom",
                    "l2mae_forces",
                    "mae_voigt_stress",
                ],
            },
            "misc": {"env": {}},
            "trainer": {
                "strategy": {"_target_": "tace.utils.strategy.SimpleDDPStrategy"},
                "inference_mode": False,
            },
        }
    )
    for path, value in ARCHITECTURE.items():
        OmegaConf.update(cfg.model.config, path, value, force_add=True)
    return cfg


@pytest.mark.parametrize("first_pre_norm", [None, False, True])
def test_fast_train_automatic_contract(xl_training_recipe, monkeypatch, first_pre_norm):
    from tace.scripts import train_fast, train_oamv2

    for name in train_oamv2.EXECUTION:
        monkeypatch.delenv(name, raising=False)
    cfg = xl_training_recipe
    if first_pre_norm is None:
        del cfg.model.config.layer_norm.use_first_pre_norm
    else:
        cfg.model.config.layer_norm.use_first_pre_norm = first_pre_norm
    original = OmegaConf.to_container(cfg)
    assert train_fast.select_schedule(cfg) == "oam_v2"
    assert OmegaConf.to_container(cfg) == original
    layered = OmegaConf.create(original)
    layered.model.config.product_basis.type = ["nl_cgtp"] * 10
    assert train_fast.select_schedule(layered) == "oam_v2"
    glu = OmegaConf.create(original)
    OmegaConf.update(glu, "model.config.readout_emlp.type", "glu", force_add=True)
    assert train_fast.select_schedule(glu) == "oam_v2"
    del glu.model.config.readout_emlp.type
    assert train_fast.select_schedule(glu) == "oam_v2"
    unnormalized = OmegaConf.create(original)
    del unnormalized.model.config.layer_norm
    assert train_fast.select_schedule(unnormalized) == "oam_v2"
    unnormalized.model.config.sigma_reparam = True
    assert train_fast.select_schedule(unnormalized) == "oam_v2"
    les = OmegaConf.create(original)
    OmegaConf.update(les, "model.config.long_range.les.enable", True, force_add=True)
    assert train_fast.select_schedule(les) == "oam_v2"
    OmegaConf.update(
        les,
        "model.config.long_range.les.les_arguments.compute_bec",
        True,
        force_add=True,
    )
    assert train_fast.select_schedule(les) == "atomfuse"
    for key, value in (
        ("model.config.product_basis.correlation", 2),
        ("model.config.product_basis.type", "cgtp"),
        ("model.config.product_basis.type", "tace"),
        ("model.config.product_basis.type", ["nl_cgtp"] * 9),
        ("model.config.product_basis.type", ["nl_cgtp"] * 9 + ["mace"]),
        ("model.config.product_basis.use_reduced_path", False),
        ("model.config.product_basis.num_hidden_channel", 0),
        ("model.config.atomic_basis.num_hidden_channel", 0),
        ("model.config.atomic_basis.type", "uu_o2"),
        ("model.config.atomic_basis.type", "uv_o2"),
        ("model.config.num_layers", 0),
        ("model.config.num_channel", 0),
        ("model.config.sigma_reparam", "true"),
        ("model.config.radial_basis.radial_basis", "j0"),
        ("model.config.radial_basis.bias", 0),
        ("model.config.resnet.use_first_resnet", 1),
        ("model.config.layer_norm.use_first_pre_norm", "false"),
        ("model.config.layer_norm.use_first_pre_norm", 0),
        ("model.config.dropout.stochastic_depth", 0.1),
        ("optimizer._target_", "torch.optim.AdamW"),
        ("loss.loss_function_name.1", "mse_forces"),
        ("loss.loss_property.2", "direct_hessian"),
        ("trainer.devices", [0]),
        ("trainer.accumulate_grad_batches", 2),
        ("trainer.precision", "bf16-mixed"),
        ("dtype.matmul", "ieee"),
        (
            "callbacks.custom._target_",
            "tace.utils.callbacks.AtomFuseTrainingCallback",
        ),
        ("resume_from_model", "another.ckpt"),
        ("fast_schedule", "atomfuse"),
    ):
        changed = OmegaConf.create(original)
        OmegaConf.update(changed, key, value)
        assert train_fast.select_schedule(changed) == "atomfuse", key
    for name in train_fast.FIXED_ENVIRONMENT:
        monkeypatch.setenv(name, "0")
        cfg.misc.env[name] = "0"
    assert train_fast.select_schedule(cfg) == "oam_v2"


@pytest.mark.parametrize(
    "merge_type", [None, "add", "scaled_add", "layerscale", "rezero"]
)
@pytest.mark.parametrize("resnet_type", ["BB", "AB", "BAB"])
@pytest.mark.parametrize("first_resnet", [False, True])
def test_fast_train_residual_merge(
    xl_training_recipe, merge_type, resnet_type, first_resnet
):
    from tace.scripts.train_fast import select_schedule

    xl_training_recipe.model.config.resnet.type = resnet_type
    xl_training_recipe.model.config.resnet.use_first_resnet = first_resnet
    xl_training_recipe.model.config.resnet.merge_type = merge_type
    assert select_schedule(xl_training_recipe) == "oam_v2"
    if resnet_type == "BB":
        del xl_training_recipe.model.config.resnet.type
        assert select_schedule(xl_training_recipe) == "oam_v2"
    xl_training_recipe.model.config.resnet.merge_type = "unknown"
    assert select_schedule(xl_training_recipe) == "atomfuse"


@pytest.mark.parametrize(
    "layers,channels,interaction_channels,product_channels,bias,readout,"
    "edge_embedding,distance_transform,mlp_norm",
    [
        (10, 128, 64, 256, True, [512], "linear", "Attenuation", None),
        (8, 256, None, None, False, [1024], "linear", "Attenuation", None),
        (2, 256, 128, 256, True, [1024], "linear", "Attenuation", None),
        (6, 512, 64, 256, True, [2048], "identity", None, "layer_norm"),
        (
            3,
            192,
            [32, None, 96],
            [None, 384, 64],
            False,
            [512],
            "linear",
            "Attenuation",
            None,
        ),
    ],
)
@pytest.mark.parametrize("first_resnet", [None, False, True])
@pytest.mark.parametrize("first_pre_norm", [None, False, True])
@pytest.mark.parametrize(
    "pre_norm,final_norm",
    [
        ("merge_rms_norm", "merge_rms_norm"),
        (None, "merge_rms_norm"),
        ("merge_rms_norm", None),
        (None, None),
    ],
)
def test_fast_train_current_architecture(
    xl_training_recipe,
    monkeypatch,
    layers,
    channels,
    interaction_channels,
    product_channels,
    bias,
    readout,
    edge_embedding,
    distance_transform,
    mlp_norm,
    first_resnet,
    first_pre_norm,
    pre_norm,
    final_norm,
):
    from tace.scripts import train_fast, train_oamv2

    for name in train_oamv2.EXECUTION:
        monkeypatch.delenv(name, raising=False)
    cfg = xl_training_recipe
    updates = {
        "num_layers": layers,
        "num_channel": channels,
        "edge_embedding.type": edge_embedding,
        "edge_update.type": "element2",
        "radial_basis.radial_basis": "j0",
        "radial_basis.distance_transform": distance_transform,
        "radial_basis.mlp_norm": mlp_norm,
        "radial_basis.bias": bias,
        "atomic_basis.num_hidden_channel": interaction_channels,
        "atomic_basis.nonlinear": None,
        "product_basis.num_hidden_channel": product_channels,
        "product_basis.correlation": 2,
        "product_basis.use_reduced_path": False,
        "resnet.use_first_resnet": first_resnet,
        "layer_norm.pre_norm_type": pre_norm,
        "layer_norm.final_norm_type": final_norm,
        "layer_norm.use_first_pre_norm": first_pre_norm,
        "layer_norm.eps": 0.1,
        "readout_emlp.hidden": readout,
        "short_range.zbl.cutoff_fn": "c3taylor",
        "short_range.zbl.screening": [
            0.23,
            0.88534,
            0.18175,
            0.50986,
            0.28022,
            0.028171,
            3.1998,
            0.94229,
            0.4029,
            0.20162,
        ],
        "special.covalent_radii.type": "pyykko",
        "special.covalent_radii.scale": 1.1,
    }
    for path, value in updates.items():
        OmegaConf.update(cfg.model.config, path, value, force_add=True)
    if first_resnet is None:
        del cfg.model.config.resnet.use_first_resnet
    if first_pre_norm is None:
        del cfg.model.config.layer_norm.use_first_pre_norm
    original = OmegaConf.to_container(cfg)
    assert train_fast.select_schedule(cfg) == "oam_v2"
    assert OmegaConf.to_container(cfg) == original
    for key, value in (
        ("num_layers", 0),
        ("num_layers", -1),
        ("num_layers", True),
        ("num_layers", 2.5),
        ("num_channel", 0),
        ("num_channel", -1),
        ("num_channel", True),
        ("num_channel", 64.5),
        ("atomic_basis.num_hidden_channel", 0),
        ("atomic_basis.num_hidden_channel", -1),
        ("atomic_basis.num_hidden_channel", True),
        ("atomic_basis.num_hidden_channel", 64.5),
        ("atomic_basis.num_hidden_channel", [64] * (layers - 1)),
        ("atomic_basis.num_hidden_channel", [None] * (layers - 1) + [0]),
        ("product_basis.num_hidden_channel", 0),
        ("product_basis.num_hidden_channel", -1),
        ("product_basis.num_hidden_channel", True),
        ("product_basis.num_hidden_channel", 64.5),
        ("product_basis.num_hidden_channel", [256] * (layers + 1)),
        ("product_basis.num_hidden_channel", [None] * (layers - 1) + [0]),
        ("edge_embedding.type", "nonlinear"),
        ("radial_basis.distance_transform", "Agnesi"),
        ("radial_basis.mlp_norm", "unknown"),
        ("radial_basis.bias", "false"),
        ("radial_basis.bias", 1),
        ("resnet.use_first_resnet", "false"),
        ("resnet.use_first_resnet", 0),
        ("layer_norm.pre_norm_type", "unknown"),
        ("layer_norm.pre_norm_type", False),
        ("layer_norm.final_norm_type", "unknown"),
        ("layer_norm.final_norm_type", False),
        ("layer_norm.use_first_pre_norm", "false"),
        ("layer_norm.use_first_pre_norm", 0),
        ("readout_emlp.hidden", [0]),
    ):
        invalid = OmegaConf.create(original)
        OmegaConf.update(invalid.model.config, key, value)
        assert train_fast.select_schedule(invalid) == "atomfuse"


@pytest.mark.parametrize("preserve_existing", [False, True])
@pytest.mark.parametrize("memory_first", [None, "1"])
def test_oam_radial_execution_default(monkeypatch, preserve_existing, memory_first):
    from tace.scripts.train_oamv2 import EXECUTION, configure_environment

    monkeypatch.setattr(os, "environ", dict(os.environ))
    for name in (
        *EXECUTION,
        "TACE_MEMORY_FIRST",
        "PATH",
        "WANDB_MODE",
        "PYTORCH_ALLOC_CONF",
    ):
        monkeypatch.delenv(name, raising=False)
    if memory_first is not None:
        monkeypatch.setenv("TACE_MEMORY_FIRST", memory_first)
    configure_environment(preserve_existing=preserve_existing)
    assert os.environ["TACE_MEMORY_FIRST"] == (memory_first or "0")


@pytest.mark.parametrize("conserve_charge", [False, True])
def test_fast_train_resume_uses_checkpoint_metadata(
    xl_training_recipe, tmp_path, monkeypatch, conserve_charge
):
    from types import SimpleNamespace

    import torch

    from tace.lightning.oamv2 import OAMLightningModule
    from tace.scripts import train_fast, train_oamv2
    from tace.utils.optimizer import HybridMuonOptimizer

    for key in train_oamv2.EXECUTION:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = xl_training_recipe
    if conserve_charge:
        OmegaConf.update(
            cfg.model.config,
            "long_range.les",
            {"enable": True, "les_arguments": {"use_charge_conservation": True}},
            force_add=True,
        )
    layers = cfg.model.config.num_layers
    saved = OmegaConf.to_container(cfg, resolve=True)
    saved["dtype"] = {"model": "float32", "matmul": "tf32", "autocast": None}
    table = torch.nn.Parameter(torch.eye(2))
    bias = torch.nn.Parameter(torch.ones(2))
    optimizer = HybridMuonOptimizer(
        [{"params": [table], "use_muon": True}, {"params": [bias], "use_muon": False}]
    )
    (table.sum() + bias.sum()).backward()
    optimizer.step()
    state = {}
    for i in range(layers):
        key = f"model.readout_fn.representation.interactions.{i}.linear_up"
        state[f"{key}.linear.output_mask"] = torch.ones(2)
        state[f"{key}.weight.0"] = table.detach().clone()
    checkpoint = {
        "state_dict": state,
        "global_step": 1,
        "loops": {"fit_loop": {}},
        "hyper_parameters": {
            "cfg": saved,
            "target_property": ["energy", "forces", "stress"],
            "embedding_property": ["total_charge"] if conserve_charge else [],
        },
        "optimizer_states": [optimizer.state_dict()],
    }
    OAMLightningModule.on_save_checkpoint(
        SimpleNamespace(canonical_model=None, capture_limit=256), checkpoint
    )
    path = tmp_path / "resume.ckpt"
    cfg.resume_from_model = path.name
    load = torch.load

    def metadata(file, **kwargs):
        assert kwargs == dict(mmap=True, map_location="meta", weights_only=True)
        return load(file, **kwargs)

    monkeypatch.setattr(torch, "load", metadata)

    def schedule():
        torch.save(checkpoint, path)
        return train_fast.select_schedule(cfg)

    assert schedule() == "oam_v2"
    for container, key, value in [
        (checkpoint, "oam_execution", {}),
        (checkpoint, "optimizer_states", []),
        (checkpoint["hyper_parameters"], "embedding_property", ["external_field"]),
        (saved["model"]["config"], "lmax", 6),
        (saved["model"]["config"]["radial_basis"], "radial_basis", "gaussian"),
        (saved["model"]["config"], "cutoff", 7.0),
        (saved["loss"], "loss_function_name", ["mse_energy"]),
        (saved["optimizer"], "_target_", "torch.optim.AdamW"),
        (saved["dtype"], "model", "float64"),
        (
            state,
            "model.readout_fn.representation.interactions.0.linear_up.weight",
            table.flatten(),
        ),
        (
            state,
            "model.readout_fn.representation.interactions.2.linear_up.weight.0",
            table.flatten(),
        ),
        (checkpoint["optimizer_states"][0], "state", {}),
    ]:
        with monkeypatch.context() as patch:
            patch.setitem(container, key, value)
            assert schedule() == "atomfuse", key
    path.write_bytes(b"not a checkpoint")
    assert train_fast.select_schedule(cfg) == "atomfuse"
    with monkeypatch.context() as patch:
        patch.setattr(
            torch,
            "load",
            lambda *a, **kw: pytest.fail("explicit schedules must not probe the file"),
        )
        for selected in ("atomfuse", "oam_v2"):
            cfg.fast_schedule = selected
            assert train_fast.select_schedule(cfg) == selected


def test_training_entry_policies(monkeypatch):
    from tace.scripts import train, train_fast, train_oamv2
    from tace.utils.env import acceleration_enabled

    cfg = OmegaConf.create({"trainer": {"accumulate_grad_batches": 2}})
    monkeypatch.delenv("TACE_USE_EQX", raising=False)
    building, fitting = [], []

    def build(cfg):
        building.append(acceleration_enabled("eqx", kernel="product"))
        return cfg, [], [], [], object(), None

    monkeypatch.setattr(train, "build", build)
    fit = Mock(
        side_effect=lambda **kw: fitting.append(
            acceleration_enabled("eqx", kernel="product")
        )
    )
    monkeypatch.setattr(train, "train", fit)
    monkeypatch.setattr("atomfuse.registry.require_cuda", Mock())
    monkeypatch.setattr(
        train_oamv2, "configure_environment", Mock(side_effect=AssertionError)
    )
    train.main.__wrapped__(cfg)
    train_fast.launch(cfg)
    assert [c.kwargs["fast"] for c in fit.call_args_list] == [False, True]
    assert building == [True, True] and fitting == [True, True]
    assert all(
        c.kwargs["module_type"] is train.LightningWrapperModel
        for c in fit.call_args_list
    )
    assert cfg.trainer.accumulate_grad_batches == 2
    cfg.fast_schedule = "oam_v2"
    with pytest.raises(ValueError, match="tace-fast-train"):
        train.main.__wrapped__(cfg)
    cfg.fast_schedule = "typo"
    with pytest.raises(ValueError, match="fast_schedule"):
        train_fast.launch(cfg)


def test_fast_train_without_cuda(monkeypatch, tmp_path, capsys):
    from tace.scripts import train_fast, train_oamv2

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(
        train_oamv2, "configure_environment", Mock(side_effect=AssertionError)
    )
    for schedule in ("atomfuse", "oam_v2"):
        with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
            train_fast.launch(OmegaConf.create({"fast_schedule": schedule}))
    # Inspecting config outside the source tree never checks for the backend.
    monkeypatch.setattr(
        "atomfuse.registry.require_cuda",
        Mock(side_effect=AssertionError),
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny.yaml").write_text("example: 42\n")
    monkeypatch.setattr(sys, "argv", ["tace-fast-train", "-cn", "tiny", "--cfg", "job"])
    train_fast.main()
    assert "example: 42" in capsys.readouterr().out


def test_fast_train_sweep_does_not_mix_process_policies(monkeypatch):
    from tace.scripts import train_fast

    jobs = [
        OmegaConf.create({"fast_schedule": s}) for s in ("oam_v2", "oam_v2", "atomfuse")
    ]
    monkeypatch.setattr(
        train_fast, "training_cli", lambda task: lambda: [task(cfg) for cfg in jobs]
    )
    launch = Mock()
    monkeypatch.setattr(train_fast, "launch", launch)
    with pytest.raises(ValueError, match="separate processes"):
        train_fast.main()
    assert [call.args[0] for call in launch.call_args_list] == jobs[:2]


@pytest.mark.parametrize("schedule", ["auto", "oam_v2"])
def test_fast_train_hydra_specialization(tmp_path, schedule, xl_training_recipe):
    # Select the compiler policy before importing Inductor in a fresh process.
    xl_training_recipe.width = 4
    OmegaConf.save(xl_training_recipe, tmp_path / "base.yaml")
    (tmp_path / "recipe.yaml").write_text(
        "defaults: [base, _self_]\nchannels: ${mul:${width},2}\n"
    )
    script = """
import os, sys
from types import ModuleType
from unittest.mock import patch
from tace.scripts import train_fast
import torch
assert not torch.cuda.is_initialized()
assert not {'equivariantx','atomfuse','e3nn','lightning','torch._inductor.config'} & sys.modules.keys()
def fit(cfg, module_type, *, fast):
    import torch._inductor.config as inductor
    assert fast and module_type.__name__ == 'OAMLightningModule'
    assert cfg.channels == 12 and cfg.trainer.accelerator == 'cuda' and cfg.trainer.devices == 'auto'
    assert os.environ['TACE_MATMUL_PRECISION'] == 'tf32'
    assert inductor.compile_threads == 12
    print('captured OAM-v2')
stub = ModuleType('tace.scripts.train')
stub.train_from_config = fit
sys.modules[stub.__name__] = stub
with patch('atomfuse.registry.require_cuda'), patch('torch.cuda.set_device') as select:
    train_fast.main()
    select.assert_called_once_with(0)
"""
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        CUDA_VISIBLE_DEVICES="",
        LOCAL_RANK="0",
    )
    from tace.scripts.train_oamv2 import EXECUTION

    for name in EXECUTION:
        env.pop(name, None)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            "-cn",
            "recipe.yaml",
            "width=6",
            *(["+fast_schedule=oam_v2"] if schedule == "oam_v2" else []),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "captured OAM-v2" in result.stdout


@pytest.mark.parametrize("schedule", ["atomfuse", "oam_v2"])
def test_fast_train_fixes_acceleration_flags(monkeypatch, xl_training_recipe, schedule):
    from tace.scripts import train, train_fast, train_oamv2

    monkeypatch.setattr(os, "environ", dict(os.environ))
    cfg = xl_training_recipe
    cfg.fast_schedule = schedule
    for key in train_fast.FIXED_ENVIRONMENT:
        monkeypatch.setenv(key, "0")
        cfg.misc.env[key] = "0"
    before = OmegaConf.to_container(cfg)
    monkeypatch.setattr("atomfuse.registry.require_cuda", Mock())
    seen = []

    def run(selected, **kwargs):
        assert all(os.environ[key] == "1" for key in train_fast.FIXED_ENVIRONMENT)
        assert all(
            selected.misc.env[key] == "1" for key in train_fast.FIXED_ENVIRONMENT
        )
        seen.append(selected)

    monkeypatch.setattr(train, "train_from_config", run)
    monkeypatch.setattr(train_oamv2, "launch", run)
    train_fast.launch(cfg)
    assert len(seen) == 1
    assert OmegaConf.to_container(cfg) == before


def test_explicit_oam_rejects_invalid_architecture_before_data(
    monkeypatch, xl_training_recipe
):
    from tace.scripts import train, train_oamv2

    cfg = xl_training_recipe
    cfg.model.config.num_layers = 0
    monkeypatch.setattr(train, "train_from_config", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="Unsupported OAM-v2 architecture: num_layers"):
        train_oamv2.launch(cfg)
