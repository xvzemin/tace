################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Model loading, precision conversion, and element and representation transfer."""

import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from ase import Atoms
from e3nn import o3
from torch_geometric.data import Batch

from equivariantx import o2
from tace.dataset.graph import from_atoms
from tace.dataset.quantity import KeySpecification
from tace.foundations import resolve_model_path, tace_foundations
from tace.interface.ase import TACEAseCalc
from tace.lightning import convert_cgtp, create_model, export_tace, load_tace
from tace.lightning.lit_model import LightningWrapperModel, _load_model_state_dict
from tace.models.adapter import TensorModel
from tace.models.blocks import ScaleShift
from tace.models.linear import switch_e3nn_weight_layout
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
from tace.models.spherical.tace import SphericalTACE
from tace.scripts.export_elements import select_elements
from tace.utils.precision import configure_model_precision, torch_default_dtype

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assert_model_precision(model, dtype):
    geometry = {
        id(child)
        for module in model.modules()
        if getattr(module, "geometry_precision", False)
        for child in module.modules()
    }
    for module in model.modules():
        for _, parameter in module.named_parameters(recurse=False):
            assert parameter.dtype == (
                torch.float64 if id(module) in geometry else dtype
            )
        for name, buffer in module.named_buffers(recurse=False):
            if not buffer.is_floating_point():
                continue
            physical = id(module) in geometry or name in getattr(
                module, "float64_buffers", ()
            )
            assert buffer.dtype == (torch.float64 if physical else dtype)


def test_model_config_class_names():
    from importlib import import_module

    from tace.lightning.torch_model import select_wrapper

    for old, new, old_cls, new_cls in (
        ("_e3nn", "spherical", "e3nnTACE", "SphericalTACE"),
        ("_cart", "cartesian", "cartTACE", "CartesianTACE"),
    ):
        package = import_module(f"tace.models.{new}")
        model_cls = getattr(package, new_cls)
        for prefix in ("tace.models", f"tace.models.{old}", f"tace.models.{old}.tace"):
            assert select_wrapper(f"{prefix}.{old_cls}") is model_cls
    assert not any(
        name.startswith(("tace.models._e3nn", "tace.models._cart"))
        for name in sys.modules
    )


@pytest.mark.parametrize("basis", ["spherical", "cartesian"])
@pytest.mark.parametrize("compiled", [False, True])
def test_model_target_aliases(tmp_path, monkeypatch, double_precision, basis, compiled):
    from tace import models
    from tace.lightning import convert_basis

    reference = make_model("cgtp")
    if basis == "cartesian":
        reference = convert_basis(reference)
    expected = evaluate(reference)
    cls_name = "SphericalTACE" if basis == "spherical" else "CartesianTACE"
    old_package = "_e3nn" if basis == "spherical" else "_cart"
    old_name = "e3nnTACE" if basis == "spherical" else "cartTACE"
    canonical = f"tace.models.{cls_name}"
    assert reference.readout_fn.model_config["_target_"] == canonical
    path = tmp_path / "model.pt"
    export_tace(reference, str(path))
    saved = torch.load(path, weights_only=False)
    names = [f"tace.models.{old_package}.tace.{old_name}"]
    if basis == "spherical":
        names.append(None)
    monkeypatch.setenv("TACE_USE_COMPILE", str(int(compiled)))
    saved["cfg"]["compile_backend"] = "aot_eager"
    for name in names:
        if name is None:
            saved["cfg"].pop("_target_", None)
        else:
            saved["cfg"]["_target_"] = name
        torch.save(saved, path)
        restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
        assert type(restored) is (
            models.CompileTensorModel if compiled else models.TensorModel
        )
        assert type(restored.readout_fn) is getattr(models, cls_name)
        assert restored.readout_fn.compile_backend == "aot_eager"
        assert restored.readout_fn.model_config["compile_backend"] == "aot_eager"
        assert restored.readout_fn.model_config["_target_"] == canonical
        assert (
            restored.readout_fn.model_config["atomic_basis"]
            == reference.readout_fn.model_config["atomic_basis"]
        )
        assert (
            dict(restored.named_parameters()).keys()
            == dict(reference.named_parameters()).keys()
        )
        actual = evaluate(restored)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(
                actual[key], expected[key], atol=1e-10, rtol=1e-10
            )


@pytest.mark.parametrize(
    "interaction",
    [
        "cgtp",
        "co3",
        "o2_cgtp",
        "uv_o2",
        "uu_o2",
        "so2",
        "hessian",
        "hessian_o2",
        "tensor_readouts",
        "uv_o2_mag",
        "uv_o2_mag_non_soc",
        "w6j_mag",
        "bilinear",
        "moe",
        "correlation3",
        "nl_cgtp",
        "matrix",
        "normalization",
        "soft_cap_rms_norm",
    ],
)
@pytest.mark.parametrize("fused", [False, True])
def test_native_cartesian_model(
    double_precision, monkeypatch, tmp_path, interaction, fused
):
    from tace.lightning import convert_basis

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        cutoff=4.0,
        max_neighbors=None,
        num_layers=2,
        num_channel=3,
        Lmax=2,
        lmax=3,
        mmax=1,
        parity=True,
        statistics=[
            dict(atomic_numbers=[1], avg_num_neighbors=2.0, atomic_energy={1: 0.0})
        ],
        target_property=["energy", "forces", "stress", "virials"],
    )
    config["atomic_basis"].update(type=interaction, edge_nonlinear="gate")
    if interaction in (
        "matrix",
        "normalization",
        "soft_cap_rms_norm",
        "nl_cgtp",
    ):
        config["atomic_basis"]["type"] = "cgtp"
    if interaction == "nl_cgtp":
        config["product_basis"].update(type="nl_cgtp", correlation=3)
        config["resnet"]["type"] = "BAB"
        config["layer_norm"]["pre_norm_type"] = "const_norm"
    if interaction == "normalization":
        config["layer_norm"].update(
            pre_norm_type="merge_layer_norm",
            final_norm_type="merge_rms_norm",
            use_first_pre_norm=True,
        )
    if interaction == "soft_cap_rms_norm":
        config["layer_norm"].update(
            pre_norm_type="soft_cap_rms_norm",
            final_norm_type="soft_cap_rms_norm",
            use_first_pre_norm=True,
        )
    if interaction in ("bilinear", "moe", "correlation3"):
        config["atomic_basis"]["type"] = "cgtp"
        if interaction == "correlation3":
            config["product_basis"]["correlation"] = 3
        else:
            config["product_basis"]["nonlinear"] = "bilinear_gate"
        if interaction == "moe":
            config["product_basis"].update(
                num_expert=2, num_channel_per_expert=2, use_shared_expert=True
            )
    if "mag" in interaction:
        config["atomic_basis"]["type"] = (
            "w6j_mag" if interaction == "w6j_mag" else "uv_o2_mag"
        )
        config["fidelity"]["magnetic_scale"] = 3.0
        config["angular_basis"].update(
            magnetic_Lmax=1, use_spin_orbit_coupling=interaction != "uv_o2_mag_non_soc"
        )
        config["target_property"].append("noncollinear_magnetic_forces")
    if interaction == "so2":
        config["atomic_basis"]["type"] = ["cgtp", "so2"]
        config["parity"] = False
        config["lmax"] = config["Lmax"]
        config["atomic_basis"]["num_head"] = 1
        config["resnet"]["linear_type"] = "identity"
    if interaction in ("hessian", "hessian_o2"):
        config["atomic_basis"]["type"] = "cgtp"
        config["target_property"].append("direct_hessian")
        if interaction == "hessian_o2":
            config["special"]["direct_hessian"]["interaction_type"] = "o2"
    if interaction == "tensor_readouts":
        config["atomic_basis"]["type"] = "cgtp"
        config["target_property"].extend(
            [
                "direct_forces",
                "direct_dipole",
                "direct_polarizability",
                "direct_virials",
                "direct_stress",
            ]
        )
        config["fidelity"] = [{"name": "first"}, {"name": "second"}]
        config["statistics"] *= 2
    if interaction == "uu_o2":
        config["atomic_basis"].update(edge_nonlinear=None)
    config["radial_basis"]["hidden"] = [4]
    config["radial_basis"]["apply_cutoff"] = False
    config["scale_shift"]["enable"] = False
    reference = TensorModel(SphericalTACE(**config)).to(DEVICE).train()
    if interaction == "matrix":
        switch_e3nn_weight_layout(reference, "matrix")
    if fused:
        monkeypatch.setenv("TACE_USE_EQX", "1")
    module = convert_basis(reference)
    if interaction == "nl_cgtp":
        from tace.models.cartesian.prod import NonlinearIctdACE

        assert all(
            isinstance(block, NonlinearIctdACE)
            for block in module.readout_fn.representation.products
        )
        assert (
            module.readout_fn.model_config["product_basis"]["type"] == "nonlinear_ictd"
        )
    if fused:
        for block in module.readout_fn.representation.interactions:
            assert block.use_eqx
            if hasattr(block.rejector, "eqx_tp"):
                if interaction in (
                    "uv_o2",
                    "uu_o2",
                    "uv_o2_mag",
                    "uv_o2_mag_non_soc",
                ):
                    assert block.rejector.eqx_tp is None
                    assert block.rejector.local_frame_in.method == "direct"
                    assert not hasattr(block.rejector, "to_spherical")
                else:
                    assert block.rejector.eqx_tp is not None
    data = dict(
        positions=torch.randn(3, 3, device=DEVICE),
        node_type=torch.zeros(3, dtype=torch.long, device=DEVICE),
        edge_index=torch.tensor(
            [[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]], device=DEVICE
        ),
        edge_shifts=torch.zeros(6, 3, device=DEVICE),
        lattice=torch.eye(3, device=DEVICE)[None] * 8,
        batch=torch.zeros(3, dtype=torch.long, device=DEVICE),
        ptr=torch.tensor([0, 3], device=DEVICE),
        fidelity_idx=torch.zeros(1, dtype=torch.long, device=DEVICE),
    )
    if interaction == "tensor_readouts":
        data["charges"] = torch.zeros(3, device=DEVICE)
        data["fidelity_idx"].fill_(1)
    if "mag" in interaction:
        data["initial_noncollinear_magmoms"] = torch.randn(3, 3, device=DEVICE) * 0.2
    parameters = dict(reference.named_parameters())
    assert parameters.keys() == dict(module.named_parameters()).keys()
    expected = reference({k: v.clone() for k, v in data.items()})
    actual = module({k: v.clone() for k, v in data.items()})
    for key in config["target_property"]:
        torch.testing.assert_close(actual[key], expected[key], atol=2e-10, rtol=2e-10)
    for model, output in ((reference, expected), (module, actual)):
        sum(output[key].square().sum() for key in config["target_property"]).backward()
    for name, parameter in module.named_parameters():
        if parameters[name].grad is not None:
            torch.testing.assert_close(
                parameter.grad, parameters[name].grad, atol=2e-9, rtol=2e-9
            )
    path = tmp_path / "cartesian.pt"
    export_tace(module, str(path))
    restored = load_tace(str(path), device=DEVICE, dtype="float64")
    spherical = convert_basis(module, "spherical")
    for model in (restored, spherical):
        output = model({k: v.clone() for k, v in data.items()})
        for key in config["target_property"]:
            torch.testing.assert_close(
                output[key], expected[key], atol=2e-10, rtol=2e-10
            )


@pytest.fixture(params=[torch.float32, torch.float64], ids=["fp32", "fp64"])
def precision_model(request, monkeypatch):
    monkeypatch.setenv("TACE_USE_TF32", "0")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2,
        num_channel=2,
        Lmax=2,
        lmax=2,
        mmax=2,
        cutoff=4.0,
        max_neighbors=None,
        fidelity=[{"name": "first"}, {"name": "second"}],
        target_property=["energy", "forces", "stress"],
    )
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"].update(scale_type=None, all_atoms=True)
    config["short_range"]["zbl"]["enable"] = True
    statistics = [
        dict(
            atomic_numbers=[1, 14],
            atomic_energy={1: -0.1, 14: -0.8},
            avg_num_neighbors=2.0,
        )
        for _ in range(2)
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch_default_dtype(request.param):
        model = create_model(config, statistics, ["energy", "forces", "stress"], [])
    configure_model_precision(model, request.param, device=device).eval()
    # Saved physical state deliberately differs from the construction metadata.
    with torch.no_grad():
        model.readout_fn.atomic_energy_layer.atomic_energy.copy_(
            torch.tensor([[-0.3, -0.86888875], [-0.5, -1.23456789]])
        )
        model.readout_fn.scale_shift.scale.fill_(1.25)
        model.readout_fn.scale_shift.shift.fill_(-0.125)
        model.readout_fn.representation.radial_basis.radial_fn.bessel_weights.mul_(1.1)
    return model


def model_batch(model):
    structures = [
        Atoms("Si2", positions=[[0, 0, 0], [2.35, 0.13, -0.17]]),
        Atoms("HSi", positions=[[0, 0, 0], [1.7, 0.2, 0.3]], cell=[6] * 3, pbc=True),
    ]
    for index, atoms in enumerate(structures):
        atoms.info["fidelity_idx"] = index
    graphs = [
        from_atoms(
            model.get_torch_element(),
            atoms,
            model.get_cutoff(),
            max_neighbors=None,
            keyspec=KeySpecification(info_keys={"fidelity_idx": "fidelity_idx"}),
            target_property=model.get_target_property(),
            embedding_property=[],
            training=False,
            neighborlist_backend="ase",
        )
        for atoms in structures
    ]
    return Batch.from_data_list(graphs).to(next(model.parameters()).device).to_dict()


def save_checkpoint(model, path):
    torch.save(
        {
            "state_dict": {
                "model." + key: value for key, value in model.state_dict().items()
            },
            "hyper_parameters": {
                "cfg": {
                    "model": {"config": model.readout_fn.model_config},
                    "loss": {"loss_property": model.get_target_property()},
                    "dtype": {
                        "model": str(model.get_model_dtype()).split(".")[-1],
                        "autocast": None,
                        "matmul": "ieee",
                    },
                },
                "statistics": model.readout_fn.statistics,
            },
        },
        path,
    )


@pytest.mark.parametrize("method", ["spline", "sample"])
def test_frozen_conv_weights_roundtrip(precision_model, tmp_path, method):
    from tace.models.conv_weights import prepare_conv_weights

    model = precision_model
    data = model_batch(model)
    reference = model(dict(data))
    prepare_conv_weights(model, method)
    predicted = model(dict(data))
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(predicted[key], reference[key], atol=5e-5, rtol=3e-4)
    filename = tmp_path / "frozen.pt"
    export_tace(model, str(filename))
    restored = load_tace(filename, device=next(model.parameters()).device)
    for key, value in restored(dict(data)).items():
        if key in ("energy", "forces", "stress"):
            torch.testing.assert_close(value, predicted[key])
    with pytest.raises(ValueError, match="original"):
        load_tace(filename, conv_weights=method)
    with pytest.raises(RuntimeError, match="inference"):
        restored.train()(dict(data))


def test_conv_weights_yaml(tmp_path):
    from tace.models.conv_weights import conv_weights_options

    examples = Path(__file__).resolve().parents[1] / "example" / "eval"
    for method in ("spline", "sample"):
        settings = conv_weights_options(examples / f"conv_weights_{method}.yaml")
        validation = settings.pop("validate", None)
        assert settings == conv_weights_options(method)
        if validation:
            assert validation["structures"].is_file()
    path = tmp_path / "radial.yaml"
    path.write_text(
        "type: sample\nvalidate: {structures: val.xyz, force_mae: 0.0001}\n"
    )
    options = conv_weights_options(path)
    assert options["num_channels"] == 7
    assert options["validate"]["structures"] == tmp_path / "val.xyz"
    for invalid in (
        {"type": "spline", "num_channels": 2},
        {"type": "sample", "segments_per_angstrom": 0},
        {"type": "sample", "validate": {"structures": "val.xyz"}},
    ):
        with pytest.raises(ValueError):
            conv_weights_options(invalid)


def test_conv_weights_validation_rejects_export(tmp_path, double_precision):
    from ase.io import write

    from tace.models.conv_weights import prepare_conv_weights

    torch.manual_seed(42)
    model = make_model()
    atoms = Atoms(
        "HCO",
        positions=[[0.1, 0, 0], [1.24, 0.31, 0], [0.24, 1.37, -0.1]],
        cell=[9] * 3,
        pbc=True,
    )
    path = tmp_path / "validation.xyz"
    write(path, atoms, format="extxyz")
    with pytest.raises(ValueError, match="validation failed"):
        prepare_conv_weights(
            model,
            {
                "type": "spline",
                "segments_per_angstrom": 0.125,
                "validate": {"structures": path, "force_max": 0.0},
            },
        )
    assert not any(hasattr(m, "conv_weights") for m in model.modules())


def test_conv_weights_degree_radial(double_precision):
    from tace.models.conv_weights import prepare_conv_weights

    torch.manual_seed(51)
    model = make_model(
        edge_embedding="element2",
        radial={"radial_basis": "jn", "num_radial_basis": [3, 2]},
    )
    native = evaluate(model)
    prepare_conv_weights(model, "sample")
    result = evaluate(model)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(result[key], native[key], atol=5e-5, rtol=3e-4)


def test_foundation_replay_loader_capacity():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch.utils.data import BatchSampler
    from torch_geometric.loader import DataLoader

    from tace.dataset.dataloader import EpochDataLoader
    from tace.dataset.datamodule import GraphDataModule
    from tace.lightning.foundation import FoundationTrainingCallback

    dm = GraphDataModule.__new__(GraphDataModule)
    trainer = SimpleNamespace(datamodule=dm, train_dataloader=None)
    cb = FoundationTrainingCallback(replay_bucket=(8, 100))
    step = Mock(capacity=cb.replay_bucket)
    cb._step = (None, step)

    def check(loader, expected):
        before = step.capacity
        step.clear.reset_mock()
        trainer.train_dataloader = loader
        cb.on_train_epoch_start(trainer, None)
        assert step.capacity == expected
        assert step.clear.call_count == int(before != expected)

    for cls in (DataLoader, EpochDataLoader):
        check(cls(range(5), batch_size=3), (8, 100, 3))
        check(cls(range(5), batch_size=3), (8, 100, 3))
        check(cls(range(5), batch_size=2), (8, 100, 2))
    loader = DataLoader(range(5), batch_size=3)
    loader.collate_fn = list
    check(loader, (8, 100))
    for loader in (
        None,
        DataLoader(range(5), batch_size=1),
        DataLoader(range(5), batch_size=9),
        DataLoader(range(5), batch_size=3, drop_last=True),
        DataLoader(range(5), batch_sampler=BatchSampler(range(5), 3, False)),
        DataLoader(range(5), batch_size=3, exclude_keys=["forces"]),
    ):
        check(loader, (8, 100))
    trainer.datamodule = None
    check(DataLoader(range(5), batch_size=3), (8, 100))
    for cap in ((8, 100, 4), ((8, 100, 4), (12, 125, 5))):
        cb = FoundationTrainingCallback(replay_bucket=cap)
        cb._step = None, step
        step.capacity = cap
        trainer.datamodule = dm
        check(DataLoader(range(5), batch_size=3), cap)


def test_lightning_training_routes(tmp_path, monkeypatch):
    """Execution is chosen by the entry point, not host flags or a checkpoint."""
    import pickle

    from tace.lightning.foundation import FoundationTrainingCallback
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
            if isinstance(cb, FoundationTrainingCallback)
        ]

    assert build_trainer(cfg).num_sanity_val_steps == 2
    for requested, no_valid, fast, expected in (
        (0, False, True, 0),
        (3, False, False, 3),
        (3, True, True, 0),
    ):
        configured = {
            **cfg,
            "trainer": {**cfg["trainer"], "num_sanity_val_steps": requested},
            "dataset": {"no_valid_set": no_valid},
        }
        assert build_trainer(configured, fast=fast).num_sanity_val_steps == expected

    monkeypatch.setenv("TACE_USE_EQX", "1")
    monkeypatch.setenv("TACE_USE_COMPILE", "1")
    assert not providers()
    monkeypatch.setenv("TACE_USE_COMPILE", "0")
    (automatic,) = providers(fast=True)
    assert automatic.backend is None and automatic.training_package is None
    cfg["callbacks"]["explicit"] = automatic
    with pytest.raises(ValueError, match="tace-fast-train"):
        providers()
    assert providers(fast=True) == [automatic]
    cb = {
        "_target_": "tace.utils.callbacks.FoundationTrainingCallback",
        "backend": "torch",
        "training_package": "local.pt2",
    }
    cfg["callbacks"]["explicit"] = cb
    with pytest.raises(ValueError, match="tace-fast-train"):
        providers()
    from tace.scripts import train as entry

    monkeypatch.setattr(entry, "build", lambda *_: pytest.fail("started building data"))
    with pytest.raises(ValueError, match="tace-fast-train"):
        entry.train_from_config(cfg)
    misplaced = dict(cfg, trainer={**cfg["trainer"], "callbacks": [cb]})
    for fast in (False, True):
        with pytest.raises(ValueError, match="top-level callbacks"):
            entry.train_from_config(misplaced, fast=fast)
        for key, value in (
            ("training_package", "joint.pt2"),
            ("replay_bucket", [24, 700]),
        ):
            missing_target = dict(cfg, callbacks={"integration": {key: value}})
            with pytest.raises(ValueError, match=f"{key} requires _target_"):
                entry.train_from_config(missing_target, fast=fast)
    with pytest.raises(ValueError, match="either replay_bucket or training_package"):
        FoundationTrainingCallback(
            training_package="train.pt2", replay_bucket=[24, 700]
        )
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
            FoundationTrainingCallback(replay_bucket=bad)
    for capacity in ((24, 0), (24, 0, 4), ((8, 20, 1), (24, 700, 4))):
        cfg["callbacks"]["explicit"] = {
            "_target_": cb["_target_"],
            "replay_bucket": list(capacity),
        }
        (bucket_callback,) = providers(fast=True)
        assert bucket_callback.replay_bucket == capacity
    crossing = [[40, 80, 2], [4, 90, 2], [40, 80, 2]]
    assert FoundationTrainingCallback(replay_bucket=crossing).replay_bucket == (
        (4, 90, 2),
        (40, 80, 2),
    )
    cfg["callbacks"]["explicit"] = cb
    (configured,) = providers(fast=True)
    # A DDP-spawn worker receives the settings, not a parent's runner/fit state.
    restored = pickle.loads(pickle.dumps(configured))
    assert (restored.backend, restored.training_package, restored._step) == (
        "torch",
        "local.pt2",
        None,
    )
    cfg["callbacks"]["other"] = dict(
        cb, _target_="tace.lightning.foundation.FoundationTrainingCallback"
    )
    with pytest.raises(ValueError, match="at most one"):
        providers(fast=True)
    from tace.lightning.oamv2 import OAMLightningModule

    del cfg["callbacks"]["other"]
    with pytest.raises(ValueError, match="specialized fast schedule"):
        providers(fast=True, module_type=OAMLightningModule)
    del cfg["callbacks"]["explicit"]
    assert not providers(fast=True, module_type=OAMLightningModule)


@pytest.mark.parametrize("keep_programs", [False, True])
def test_oam_validation_capture_lifetime(monkeypatch, keep_programs):
    from types import SimpleNamespace
    from weakref import ref

    from tace.lightning.oamv2 import GradientWorkspace, OAMLightningModule

    model = torch.nn.Linear(3, 2)
    module = OAMLightningModule(
        {
            "misc": {},
            "loss": {
                "_target_": "tace.utils.loss.normal.NormalLoss",
                "loss_property": ["energy"],
                "loss_function_name": ["mse_energy_per_atom"],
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


def test_fast_training_requires_a_plan_or_training_package(monkeypatch):
    from equivariantx_foundation.models.tace import planner
    from tace.lightning.foundation import FoundationTrainingCallback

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
        with pytest.raises(ValueError, match="Use tace-train"):
            FoundationTrainingCallback()._install(wrapper, source)
        assert not FoundationTrainingCallback(training_package="joint.pt2")._install(
            wrapper, source
        )
        assert wrapper.model is source


@pytest.mark.parametrize(
    "package, replace_weights, expected",
    [(None, False, [False]), (None, True, [False, True]), ("joint.pt2", False, [True])],
)
def test_fast_training_prefers_checkpoint_compatible_whole_plan(
    monkeypatch, package, replace_weights, expected
):
    from copy import copy, deepcopy
    from types import SimpleNamespace

    from equivariantx_foundation.models.tace import planner
    from tace.lightning.foundation import FoundationTrainingCallback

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
        planner, "import_module", lambda name, package: SimpleNamespace(optimize=whole)
    )
    assert FoundationTrainingCallback(training_package=package)._install(
        wrapper, source
    )
    assert attempts == expected
    assert wrapper.model is not source and wrapper.model.weight is source.weight


def test_packaged_training_loss_preserves_accumulation_and_unused_parameters(
    monkeypatch,
):
    from equivariantx_foundation.targets import aoti
    from tace.lightning.foundation import _packaged_loss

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

    from tace.lightning import foundation

    model = torch.nn.Linear(1, 1)
    other = torch.nn.Linear(1, 1)
    wrapper = SimpleNamespace(model=model, loss_fn=object(), device=torch.device("cpu"))
    callback = foundation.FoundationTrainingCallback(training_package="test.pt2")

    def step(data, loss_fn):
        return data, loss_fn

    loader = Mock(return_value=step)
    monkeypatch.setattr(foundation, "_packaged_loss", loader)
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


def test_foundation_auto_replay_eligibility_and_fit_ownership(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.plugins.precision import Precision
    from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy

    from equivariantx_foundation.models.tace.replay_loss import OnlineTrainingLoss
    from tace.lightning.foundation import FoundationTrainingCallback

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
        start(FoundationTrainingCallback(**options))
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
            start(FoundationTrainingCallback())
    with monkeypatch.context() as patch:
        patch.setattr(torch.distributed, "is_initialized", lambda: True)
        start(FoundationTrainingCallback())
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "val_check_batch", 64)
        patch.setattr(
            trainer.fit_loop.epoch_loop.batch_progress.current, "completed", 60
        )
        start(FoundationTrainingCallback())
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "num_training_batches", float("inf"))
        patch.setattr(trainer, "val_check_batch", float("inf"))
        start(FoundationTrainingCallback())
    replacement = object()
    model.forward_loss = replacement
    start(FoundationTrainingCallback())
    assert model.forward_loss is replacement
    del model.forward_loss
    admit.assert_not_called()

    callback = FoundationTrainingCallback()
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


def test_foundation_replay_across_validation(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.callbacks import Callback
    from torch_geometric.loader import DataLoader

    from equivariantx_foundation.models.tace.replay_loss import (
        OnlineTrainingLoss,
        _loss_signature,
    )
    from tace.dataset.datamodule import GraphDataModule
    from tace.lightning.foundation import FoundationTrainingCallback
    from tace.utils.callbacks import EMACallback
    from tace.utils.loss.normal import NormalLoss

    callback = FoundationTrainingCallback()
    wrapper = torch.nn.Module()
    model = wrapper.model = torch.nn.Linear(2, 1)
    objective = wrapper.loss_fn = NormalLoss(
        ["energy", "forces", "stress"],
        ["mse_energy_per_atom", "mse_forces", "mse_stress"],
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
        val_dataloaders=DataLoader([batch]),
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

    explicit = FoundationTrainingCallback(replay_bucket=(4, 8))
    explicit._step = model, step
    step.clear.reset_mock()
    explicit.on_validation_start(trainer, wrapper)
    step.clear.assert_called_once()


def test_foundation_native_ema_validation_retention(monkeypatch):
    from types import SimpleNamespace

    from torch_geometric.loader import DataLoader

    from equivariantx_foundation.models.tace.replay_loss import OnlineTrainingLoss
    from tace.dataset.datamodule import GraphDataModule
    from tace.lightning.foundation import (
        FoundationTrainingCallback,
        _profile_validation,
    )
    from tace.utils.callbacks import EMACallback

    plan, ema = FoundationTrainingCallback(), EMACallback()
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
        val_dataloaders=DataLoader([batch]),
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


def test_foundation_ddp_auto_admission(monkeypatch):
    from types import SimpleNamespace

    from lightning.pytorch.plugins.precision import Precision
    from lightning.pytorch.strategies import DDPStrategy
    from torch.nn.parallel import DistributedDataParallel

    from equivariantx_foundation.models.tace.replay_loss import OnlineTrainingLoss
    from tace.lightning import foundation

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
    agree = foundation._agree_ddp_replay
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

    monkeypatch.setattr(foundation, "_agree_ddp_replay", cpu_vote)

    def run(expected_admit, expected_install, expected_votes=1):
        callback = foundation.FoundationTrainingCallback()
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


def test_foundation_callback_ordinary_fit_and_native_load(precision_model, tmp_path):
    """Exercise real E/F/S training, EMA evaluation and native checkpoint loading."""
    import lightning as L
    from torch.utils.data import DataLoader

    from tace.utils.callbacks import EMACallback, FoundationTrainingCallback

    model = precision_model.train()
    device = next(model.parameters()).device
    props = model.get_target_property()
    cfg = dict(
        model={"config": model.readout_fn.model_config},
        dtype=dict(
            model=str(model.get_model_dtype()).split(".")[-1],
            autocast=None,
            matmul="ieee",
        ),
        misc={},
        optimizer={"_target_": "torch.optim.AdamW", "lr": 1e-4},
        loss={
            "_target_": "tace.utils.loss.uncertainty.UncertaintyLoss",
            "loss_property": props,
            "loss_function_name": ["mse_energy_per_atom", "mse_forces", "mse_stress"],
            "loss_property_weights": [0.2, 1.5, 0.3],
        },
    )
    wrapped = LightningWrapperModel(cfg, model, props, [], model.readout_fn.statistics)
    ema = EMACallback(decay=0.5, use_num_updates=False)
    path = tmp_path / "regional.ckpt"
    names = list(dict(model.named_parameters()))

    class Audit(L.Callback):
        def on_fit_start(self, trainer, mod):
            assert (
                mod.model is not model
                and mod.model.readout_fn.representation._foundation_regional
            )
            assert all(
                a is b
                for a, b in zip(model.parameters(), mod.model.parameters(), strict=True)
            )
            assert {
                id(p)
                for group in trainer.optimizers[0].param_groups
                for p in group["params"]
            } == {id(p) for p in mod.parameters() if p.requires_grad}

        def on_train_epoch_end(self, trainer, mod):
            trainer.save_checkpoint(path)

    trainer = L.Trainer(
        accelerator=device.type,
        devices=1,
        max_epochs=1,
        inference_mode=False,
        callbacks=[FoundationTrainingCallback(), ema, Audit()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=1,
        default_root_dir=tmp_path,
    )
    from tace.models.compile import CompileTensorModel
    from tace.utils.strategy import SimpleDDPStrategy

    if device.type == "cpu":
        with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
            FoundationTrainingCallback().setup(trainer, wrapped, "fit")
        return
    simple = Mock(
        strategy=SimpleDDPStrategy(parallel_devices=[device]),
        precision_plugin=trainer.precision_plugin,
    )
    deferred = FoundationTrainingCallback()
    with pytest.raises(ValueError, match="single-device CUDA"):
        FoundationTrainingCallback(replay_bucket=[24, 700]).setup(
            simple, wrapped, "fit"
        )
    from lightning.pytorch.strategies import DDPStrategy

    gpu = [torch.device("cuda:0"), torch.device("cuda:1")]
    ddp = Mock(
        strategy=DDPStrategy(parallel_devices=gpu),
        precision_plugin=trainer.precision_plugin,
    )
    replay = FoundationTrainingCallback(replay_bucket=[24, 700])
    replay.setup(ddp, wrapped, "fit")
    assert replay._source is None and wrapped.model is model
    with pytest.raises(ValueError, match="default DDP reducer"):
        replay.on_fit_start(ddp, wrapped)
    for option in (
        {"init_sync": False},
        {"static_graph": True},
        {"ddp_comm_hook": lambda *_: None},
    ):
        ddp.strategy = DDPStrategy(parallel_devices=gpu, **option)
        with pytest.raises(ValueError, match="standard DDP synchronization"):
            replay.setup(ddp, wrapped, "fit")
    deferred.setup(simple, wrapped, "fit")
    assert not deferred._load_hooks and wrapped.model is model
    deferred.on_fit_start(simple, wrapped)
    assert wrapped.model is not model and deferred._source is model
    deferred.teardown(simple, wrapped, "fit")
    assert wrapped.model is model

    with pytest.raises(ValueError, match="backend must be"):
        FoundationTrainingCallback("typo").setup(trainer, wrapped, "fit")
    with pytest.raises(ValueError, match="without AMP"):
        FoundationTrainingCallback().setup(
            Mock(strategy=trainer.strategy, precision_plugin=object()), wrapped, "fit"
        )
    wrapped.model = CompileTensorModel(model.readout_fn)
    with pytest.raises(ValueError, match="not XL-v2 or compile"):
        FoundationTrainingCallback().setup(trainer, wrapped, "fit")
    wrapped.model = model
    batch = {
        k: v.cpu() if torch.is_tensor(v) else v for k, v in model_batch(model).items()
    }
    batch.update(
        energy=torch.tensor([0.4, -0.6], dtype=torch.float64),
        forces=0.1 * batch["positions"],
        stress=0.03 * batch["lattice"],
        entropy=torch.ones(2),
        energy_weight=torch.tensor([0.9, 0.7]),
        forces_weight=torch.tensor([1.0, 0.4]),
        stress_weight=torch.tensor([0.0, 1.0]),
    )
    data = DataLoader([batch, batch], batch_size=None)
    trainer.fit(wrapped, train_dataloaders=data, val_dataloaders=data)
    assert trainer.global_step == 2 and wrapped.model is model
    raw = load_tace(path, device="cpu", use_ema=False)
    averaged = load_tace(path, device="cpu", use_ema=True)
    assert list(raw.state_dict()) == list(model.state_dict())
    assert list(dict(raw.named_parameters())) == names
    for k, v in raw.state_dict().items():
        torch.testing.assert_close(v, model.state_dict()[k].cpu(), atol=0, rtol=0)
    for p, v in zip(averaged.parameters(), ema.ema.shadow_params, strict=True):
        torch.testing.assert_close(p, v.cpu(), atol=0, rtol=0)
    if model.get_model_dtype() == torch.float32:

        class Stop(L.Callback):
            def on_train_start(self, trainer, mod):
                assert mod.model is not model
                raise RuntimeError("intentional interrupted fit")

        callback = FoundationTrainingCallback()
        interrupted = L.Trainer(
            accelerator=device.type,
            devices=1,
            max_epochs=1,
            callbacks=[callback, Stop()],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        with pytest.raises(RuntimeError, match="intentional interrupted fit"):
            interrupted.fit(wrapped, train_dataloaders=data)
        assert (
            wrapped.model is model
            and callback._source is None
            and not callback._load_hooks
        )


@pytest.mark.parametrize("all_atoms", [None, False, True])
def test_scale_shift_additivity(caplog, all_atoms):
    assert DEFAULT_MODEL_CONFIG["scale_shift"]["all_atoms"] is False
    options = {} if all_atoms is None else {"all_atoms": all_atoms}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = ScaleShift([1], [{1: 2.0}], [{1: 0.5}], **options).to(device)
    energy = torch.full((2,), 3.0, device=device, dtype=torch.float64)
    node_type = torch.zeros(2, device=device, dtype=torch.long)
    edges = torch.empty(2, 0, dtype=torch.long, device=device)
    fidelity = torch.zeros(2, dtype=torch.long, device=device)
    together = layer(
        energy,
        node_type,
        torch.tensor([0, 2], device=device),
        edges,
        torch.tensor([0, 0], device=device),
        fidelity,
    )
    separate = layer(
        energy,
        node_type,
        torch.tensor([0, 1, 2], device=device),
        edges,
        torch.tensor([0, 1], device=device),
        fidelity,
    )
    torch.testing.assert_close(together, torch.full_like(energy, 6.5))
    torch.testing.assert_close(
        separate, together if all_atoms is True else torch.zeros_like(energy)
    )
    # A periodic image edge keeps a one-atom graph out of the exception.
    with_image = layer(
        energy[:1],
        node_type[:1],
        torch.tensor([0, 1], device=device),
        torch.zeros((2, 1), dtype=torch.long, device=device),
        node_type[:1],
        fidelity[:1],
    )
    torch.testing.assert_close(with_image, together[:1])
    messages = [
        record.message
        for record in caplog.records
        if "scale_shift.all_atoms=False is a legacy option" in record.message
    ]
    assert not messages


@pytest.mark.parametrize("format", ["pt", "ckpt"])
@pytest.mark.parametrize("all_atoms", [None, False, True])
def test_saved_scale_shift_default(
    precision_model, tmp_path, caplog, format, all_atoms
):
    config = precision_model.readout_fn.model_config["scale_shift"]
    if all_atoms is None:
        config.pop("all_atoms")
    else:
        config["all_atoms"] = all_atoms
    path = tmp_path / f"model.{format}"
    if format == "ckpt":
        save_checkpoint(precision_model, path)
    else:
        export_tace(precision_model, str(path))
    caplog.clear()
    model = load_tace(path, device=next(precision_model.parameters()).device)
    assert model.readout_fn.scale_shift.all_atoms is (all_atoms is True)
    messages = [
        record.message
        for record in caplog.records
        if "scale_shift.all_atoms=False is a legacy option" in record.message
    ]
    assert len(messages) == int(all_atoms is not True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("format", ["pt", "pth", "ckpt", "module"])
def test_model_precision_roundtrip(precision_model, tmp_path, dtype, format):
    source = precision_model
    device = next(source.parameters()).device
    if format == "module":
        path = deepcopy(source)
    elif format == "ckpt":
        path = tmp_path / "model.ckpt"
        save_checkpoint(source, path)
    else:
        path = tmp_path / "model.pt"
        export_tace(source, str(path))
        path = path.rename(tmp_path / ("model." + format))

    default_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    torch.set_default_dtype(default_dtype)
    loaded = load_tace(path, device=device, dtype=dtype).eval()
    assert torch.get_default_dtype() == default_dtype
    assert loaded.get_model_dtype() == dtype
    assert_model_precision(loaded, dtype)
    for name, value in loaded.state_dict().items():
        if name.rsplit(".", 1)[-1].startswith(("_w3j_", "U_matrix_")):
            continue
        torch.testing.assert_close(
            value, source.state_dict()[name].to(value), atol=0, rtol=0
        )

    reference = configure_model_precision(deepcopy(source), dtype)
    expected = reference(model_batch(reference))
    actual = loaded(model_batch(loaded))
    for key in ("energy", "forces", "stress"):
        assert actual[key].dtype == torch.float64
        assert torch.isfinite(actual[key]).all()
        torch.testing.assert_close(actual[key], expected[key], atol=5e-6, rtol=5e-6)


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_checkpoint_precision(precision_model, tmp_path, dtype):
    path = tmp_path / "model.ckpt"
    save_checkpoint(precision_model, path)
    device = next(precision_model.parameters()).device
    default_dtype = torch.get_default_dtype()
    loaded = LightningWrapperModel.load_from_checkpoint(
        path, map_location=device, dtype=dtype
    )
    expected_dtype = dtype or precision_model.get_model_dtype()
    assert loaded.get_model_dtype() == expected_dtype
    assert torch.get_default_dtype() == default_dtype
    assert_model_precision(loaded, expected_dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_loaded_force_training(precision_model, tmp_path, dtype):
    path = tmp_path / "model.pt"
    export_tace(precision_model, str(path))
    loaded = load_tace(
        path, device=next(precision_model.parameters()).device, dtype=dtype
    ).train()
    output = loaded(model_batch(loaded))
    loss = sum(output[key].square().mean() for key in ("energy", "forces", "stress"))
    loss.backward()
    gradients = [p.grad for p in loaded.parameters() if p.grad is not None]
    assert gradients
    assert all(g.dtype == dtype and torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)


def test_precision_conversion_rebuilds_only_angular_constants():

    def module(dtype):
        with torch_default_dtype(dtype):
            model = o3.FullyConnectedTensorProduct("1o", "1o", "2e")
            model.register_buffer("atomic_energy", torch.tensor([-0.8]))
            model.register_buffer("U_matrix_2", torch.tensor([2.0**-0.5]))
        return model

    original = module(torch.float32)
    original.atomic_energy.fill_(-0.86888875)
    expected = module(torch.float64)
    model = module(torch.float64)
    state = original.state_dict()
    _load_model_state_dict(model, state, strict=True, rebuild_constants=True)
    torch.testing.assert_close(
        model.atomic_energy, original.atomic_energy.double(), atol=0, rtol=0
    )
    torch.testing.assert_close(model.weight, original.weight.double(), atol=0, rtol=0)
    constants = [
        name
        for name in state
        if name.rsplit(".", 1)[-1].startswith(("_w3j_", "U_matrix_"))
    ]
    assert len(constants) >= 2
    for name in constants:
        actual = model.state_dict()[name]
        torch.testing.assert_close(actual, expected.state_dict()[name], atol=0, rtol=0)
        assert not torch.equal(actual, state[name].double())
        assert state[name].dtype == torch.float32

    del state["atomic_energy"]
    with pytest.raises(RuntimeError, match="Missing key"):
        _load_model_state_dict(model, state, strict=True, rebuild_constants=True)


def test_ase_mixed_precision_calculators(precision_model, tmp_path):
    path = tmp_path / "model.pt"
    export_tace(precision_model, str(path))
    device = next(precision_model.parameters()).device
    calculators = [
        TACEAseCalc(path, device=device, dtype=dtype, neighborlist_backend="ase")
        for dtype in ("float32", "float64")
    ]
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2.3500001234567, 0.13, -0.17]])
    results = []
    for index, calculator in enumerate(calculators + calculators[::-1]):
        default_dtype = torch.float32 if index < 2 else torch.float64
        torch.set_default_dtype(default_dtype)
        calculator.reset()
        atoms.calc = calculator
        results.append((atoms.get_potential_energy(), atoms.get_forces()))
        assert torch.get_default_dtype() == default_dtype
    for actual, expected in zip(results, results[::-1]):
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
    for a, b in zip(results[0], results[1]):
        np.testing.assert_allclose(a, b, atol=5e-6, rtol=5e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_graph_precision_independent_of_network(dtype):
    from tace.dataset.element import TorchElement

    torch.set_default_dtype(torch.float64 if dtype == torch.float32 else torch.float32)
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2.3500001234567, 0.1, -0.2]])
    graph = from_atoms(
        TorchElement([14]),
        atoms,
        4.0,
        max_neighbors=None,
        keyspec=KeySpecification(info_keys={"fidelity_idx": "fidelity_idx"}),
        target_property=["energy", "forces", "stress"],
        embedding_property=[],
        training=True,
        neighborlist_backend="ase",
    )
    assert all(
        value.dtype == torch.float64
        for _, value in graph
        if torch.is_tensor(value) and value.is_floating_point()
    )
    assert graph.edge_index.dtype == graph.atomic_numbers.dtype == torch.int64
    assert graph.pbc.dtype == torch.bool
    torch.testing.assert_close(
        graph.positions,
        torch.tensor(atoms.positions, dtype=torch.float64),
        atol=0,
        rtol=0,
    )


def make_model(
    interaction="cgtp",
    matrix=False,
    *,
    mlp_type="mlp_v1",
    node_embedding="linear",
    edge_embedding=None,
    edge_update="element2",
    node_update="identity",
    scatter_norm=None,
    radial=None,
    short_range=None,
):
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2,
        num_channel=4,
        Lmax=1,
        lmax=1,
        mmax=1,
        cutoff=4.0,
        max_neighbors=None,
        mlp_type=mlp_type,
        target_property=["energy", "forces", "stress"],
    )
    config["atomic_basis"].update(type=["cgtp", interaction], num_head=1)
    if interaction in ("mace", "nl_cgtp", "nonlinear_ictd"):
        config["atomic_basis"]["type"] = "cgtp"
        config["product_basis"].update(type=interaction, correlation=3)
    if interaction == "nonlinear_ictd":
        config["_target_"] = "tace.models.CartesianTACE"
        config["product_basis"]["type"] = [interaction] * config["num_layers"]
    config["edge_update"]["type"] = edge_update
    config["node_update"]["type"] = node_update
    config["node_embedding"]["type"] = node_embedding
    config["radial_basis"]["hidden"] = [4]
    config["radial_basis"]["apply_cutoff"] = False
    if radial is not None:
        config["radial_basis"].update(radial)
    if short_range is not None:
        config["short_range"].update(short_range)
    if scatter_norm is not None:
        config["atomic_basis"]["scatter_norm"] = scatter_norm
    if edge_embedding is not None:
        config["edge_embedding"]["type"] = edge_embedding
        config["edge_update"]["type"] = "identity"
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"].update(
        scale_type="rms_forces",
        shift_type="mean_energy_per_atom",
        scale_trainable=True,
        shift_trainable=True,
    )
    config["fidelity"] = [{"name": "a"}, {"name": "b"}]
    if interaction == "so2":
        config["product_basis"].update(num_expert=2, num_channel_per_expert=2)
    elif interaction == "uv_o2_mag":
        config["parity"] = True
        config["angular_basis"]["magnetic_Lmax"] = 1
        config["fidelity"][0]["magnetic_scale"] = {1: 2.0, 6: 3.0, 8: 4.0}
        config["fidelity"][1]["magnetic_scale"] = {1: 3.0, 6: 4.0, 8: 5.0}
    statistics = [
        {
            "atomic_numbers": [1, 6, 8],
            "atomic_energy": {1: -1.0, 6: -2.0, 8: -3.0},
            "avg_num_neighbors": 2.0,
            "rms_forces": {1: 1.0 + fidelity, 6: 1.5, 8: 2.0 + fidelity},
            "mean_energy_per_atom": {1: 0.3, 6: 0.4, 8: 0.5 + fidelity},
        }
        for fidelity in range(2)
    ]
    model = create_model(config, statistics, ["energy", "forces", "stress"], [])
    if matrix:
        switch_e3nn_weight_layout(model, "matrix")
    return configure_model_precision(model, torch.float64, device=DEVICE).eval()


@pytest.mark.parametrize(
    "basis,interaction,embedding,interpolate",
    [
        ("spb", "cgtp", None, False),
        ("spb", "cgtp", "element2", True),
        ("spb", "co3", "element", False),
        ("spb", "o2_cgtp", "element2", False),
        ("spb", "nonlinear_ictd", "element2", False),
        ("ejn", "cgtp", "element2", False),
        ("j0", "cgtp", "element2", False),
        ("jn", "cgtp", "element2", False),
        ("jn", "co3", "element", False),
        ("jn", "o2_cgtp", "element2", False),
        ("jn", "nonlinear_ictd", "element2", False),
    ],
)
def test_spectral_radial_convolution(
    basis, interaction, embedding, interpolate, double_precision, monkeypatch
):
    radial = dict(
        radial_basis=basis,
        use_interpolation=interpolate,
        trainable=basis == "jn" and interaction in ("cgtp", "o2_cgtp"),
    )
    if basis == "spb":
        pytest.importorskip("physical_basis")
    if basis not in ("spb", "ejn"):
        radial["max_eigenvalue"] = 3.0
    else:
        radial["num_radial_basis"] = [2, 1]
    model = make_model(
        interaction, edge_embedding=embedding, mlp_type="mlp_v2", radial=radial
    ).train()
    embed = model.readout_fn.representation.edge_embedding
    with torch.no_grad():
        for name in getattr(embed, "table_names", ()):
            getattr(embed, name).weight.normal_(std=0.1)
    keys = ("energy", "forces", "stress")

    def run(m):
        y = evaluate(m)
        p = [
            v
            for name, v in m.named_parameters()
            if "edge_info." in name
            or "representation.edge_embedding." in name
            or name.endswith("radial_fn.zeros")
        ]
        assert p
        return [y[k] for k in keys], torch.autograd.grad(y["forces"].square().sum(), p)

    ref = run(model)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    for mode in ("0", "1"):
        monkeypatch.setenv("TACE_MEMORY_FIRST", mode)
        other = make_model(
            interaction, edge_embedding=embedding, mlp_type="mlp_v2", radial=radial
        ).train()
        other.load_state_dict(model.state_dict())
        torch.testing.assert_close(run(other), ref, rtol=1e-8, atol=1e-9)


def test_spb_legacy_spectral_cutoff(double_precision, tmp_path):
    pytest.importorskip("physical_basis")
    model = make_model(radial={"radial_basis": "spb", "max_eigenvalue": 36.0})
    expected = evaluate(model)
    model.readout_fn.model_config["radial_basis"].update(
        radial_basis="physical_basis", max_eigenvalue=None
    )
    path = tmp_path / "legacy.pt"
    export_tace(model, str(path))
    restored = load_tace(path, device=DEVICE, dtype=torch.float64)
    assert restored.readout_fn.representation.radial_basis.widths == (3, 2)
    actual = evaluate(restored)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], expected[key])


def test_ejn_export_elements(double_precision):
    model = make_model(radial=dict(radial_basis="ejn", max_eigenvalue=40))
    basis = model.readout_fn.representation.radial_basis.radial_fn
    # A saved eigenfunction may have either sign.
    basis.coefficients[0].neg_()
    basis.lengthscale[2].add_(0.05)
    selected = select_elements(model, [1, 8, 14, 16])
    expected, actual = evaluate(model), evaluate(selected)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], expected[key])
    new_basis = selected.readout_fn.representation.radial_basis.radial_fn
    torch.testing.assert_close(
        new_basis.coefficients, basis.coefficients, rtol=0, atol=0
    )
    torch.testing.assert_close(new_basis.lengthscale[1], basis.lengthscale[2])


def evaluate(model, fidelity=0, numbers=(1, 1, 8)):
    return model(
        {
            "positions": torch.tensor(
                [[0.0, 0.1, 0.0], [1.0, 0.0, 0.2], [0.1, 1.0, 0.0]],
                device=DEVICE,
            ),
            "atomic_numbers": torch.tensor(numbers, device=DEVICE),
            "edge_index": torch.tensor(
                [[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device=DEVICE
            ),
            "edge_shifts": torch.zeros(6, 3, device=DEVICE),
            "lattice": torch.eye(3, device=DEVICE).unsqueeze(0) * 10.0,
            "batch": torch.zeros(3, dtype=torch.long, device=DEVICE),
            "ptr": torch.tensor([0, 3], device=DEVICE),
            "fidelity_idx": torch.tensor([fidelity], device=DEVICE),
            "initial_noncollinear_magmoms": torch.tensor(
                [[0.1, 0.2, 0.3], [0.3, -0.1, 0.2], [-0.1, 0.1, 0.2]],
                device=DEVICE,
            ),
        }
    )


@pytest.mark.parametrize("interaction", ["cgtp", "o2_cgtp", "co3", "nonlinear_ictd"])
@pytest.mark.parametrize("embedding", ["element", "element2"])
def test_element_edge_convolution(
    interaction, embedding, double_precision, monkeypatch
):
    torch.manual_seed(19)
    reference = make_model(interaction, edge_embedding="identity").train()
    torch.manual_seed(19)
    model = make_model(interaction, edge_embedding=embedding).train()
    embed = model.readout_fn.representation.edge_embedding
    tables = tuple(getattr(embed, name).weight for name in embed.table_names)
    keys = ("energy", "forces", "stress")
    initial, baseline = evaluate(model), evaluate(reference)
    for key in keys:
        torch.testing.assert_close(initial[key], baseline[key], rtol=0, atol=0)
    with torch.no_grad():
        for table in tables:
            table.normal_(std=0.2)
    expected = evaluate(model)
    assert not torch.equal(initial["energy"], expected["energy"])

    def gradient(output):
        loss = sum(output[key].square().sum() for key in keys)
        return torch.autograd.grad(loss, tables)

    grad = gradient(expected)
    assert all(g.abs().max() > 0 for g in grad)
    selected = select_elements(model, [1, 8])
    for name, table in zip(embed.table_names, tables):
        torch.testing.assert_close(
            getattr(selected.readout_fn.representation.edge_embedding, name).weight,
            table[[0, 2]],
        )
    monkeypatch.setenv("TACE_USE_EQX", "1")
    for memory_first in ("0", "1"):
        monkeypatch.setenv("TACE_MEMORY_FIRST", memory_first)
        actual = evaluate(model)
        for key in keys:
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-9, atol=1e-10
            )
        torch.testing.assert_close(gradient(actual), grad, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("embedding", ["element", "element2"])
def test_cutoff_element_weights(embedding, double_precision, monkeypatch):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    torch.manual_seed(26)
    model = make_model(edge_embedding=embedding, scatter_norm="cutoff")
    rep = model.readout_fn.representation
    with torch.no_grad():
        for table in rep.edge_embedding.parameters():
            table.normal_()
    expected = {}

    def reference(layer, args, kwargs):
        features, index, cutoff = args[4], args[6], args[7]
        target = index[1]
        others = (target[:, None] == target) & ~torch.eye(
            target.numel(), device=target.device, dtype=torch.bool
        )
        amplitude = cutoff / (1 + others.to(cutoff) @ cutoff.square()).sqrt()
        tables, (src, dst) = kwargs["element"]
        a, b = tables if isinstance(tables, tuple) else (tables, tables)
        expected[layer.rejector] = amplitude * (
            layer.edge_info(features) + 0.5 * (a[src] + b[dst])
        )
        torch.testing.assert_close(kwargs["message_cutoff"], amplitude)
        if layer is rep.interactions[-1]:
            kwargs["message_cutoff"] = None  # Standalone interaction path.

    def check(conv, args):
        torch.testing.assert_close(args[2], expected.pop(conv))

    for layer in rep.interactions:
        layer.register_forward_pre_hook(reference, with_kwargs=True)
        layer.rejector.register_forward_pre_hook(check)
    evaluate(model)
    assert not expected


@pytest.mark.parametrize(
    "interaction,embedding,norm,pre_cutoff,basis",
    [
        ("cgtp", "element2", "cutoff", False, "j0"),
        ("co3", "element", "density", False, "jn"),
        ("o2_cgtp", "identity", "avg_num_neighbors", True, "j0"),
        ("nonlinear_ictd", "element2", "cutoff", False, "j0"),
    ],
)
def test_attenuation_final_weights(
    interaction, embedding, norm, pre_cutoff, basis, double_precision, monkeypatch
):
    from tace.models.radial import AttenuationTransform
    from tace.models.spherical.inter import O2CgtpInteraction

    monkeypatch.setenv("TACE_USE_EQX", "0")
    options = dict(edge_embedding=embedding, scatter_norm=norm, mlp_type="mlp_v2")
    radial = dict(radial_basis=basis, apply_cutoff=pre_cutoff, bias=True)
    reference = make_model(interaction, radial=radial, **options).train()
    rep = reference.readout_fn.representation
    with torch.no_grad():
        for table in rep.edge_embedding.parameters():
            table.normal_(std=0.3)
        for layer in rep.interactions:
            for name, param in layer.edge_info.named_parameters():
                if name.endswith("bias"):
                    param.fill_(0.2)
    attenuation = AttenuationTransform().to(DEVICE)
    factors = []

    def geometry(module, args):
        data, graph = args
        factors[:] = [
            attenuation(
                graph.edge_length,
                graph.node_type,
                data["edge_index"],
                module.atomic_numbers,
            )
        ]

    def multiply_weights(slot):
        def multiply(module, args):
            values = list(args)
            values[slot] = values[slot] * factors[0]
            return tuple(values)

        return multiply

    rep.register_forward_pre_hook(geometry)
    for layer in rep.interactions:
        slot = 1 if isinstance(layer, O2CgtpInteraction) else 2
        layer.rejector.register_forward_pre_hook(multiply_weights(slot))

    def result(model, exponents):
        out = evaluate(model)
        params = [
            v
            for k, v in model.named_parameters()
            if "edge_info." in k or "representation.edge_embedding." in k
        ]
        grads = torch.autograd.grad(out["forces"].square().sum(), [exponents, *params])
        assert torch.all(grads[0] != 0)
        return [out[k] for k in ("energy", "forces", "stress")], grads

    expected = result(reference, attenuation.raw_exponents)
    for enabled, memory_first in [("0", "0"), ("1", "0"), ("1", "1")]:
        monkeypatch.setenv("TACE_USE_EQX", enabled)
        monkeypatch.setenv("TACE_MEMORY_FIRST", memory_first)
        actual = make_model(
            interaction,
            radial=dict(radial, distance_transform="Attenuation"),
            **options,
        ).train()
        missing, extra = actual.load_state_dict(reference.state_dict(), strict=False)
        assert (
            not extra
            and len(missing) == 2
            and all(".distance_transform." in k for k in missing)
        )
        transform = actual.readout_fn.representation.radial_basis.distance_transform
        rows = []
        transform.register_forward_pre_hook(
            lambda module, args: rows.append(args[0].size(0))
        )
        torch.testing.assert_close(
            result(actual, transform.raw_exponents), expected, rtol=1e-8, atol=1e-10
        )
        assert rows == [3 if actual.uses_reciprocal_weights() else 6]


@pytest.mark.parametrize(
    "interaction", ["uv_o2", "uu_o2", "so2", "uv_o2_mag", "w6j_mag"]
)
def test_attenuation_requires_cgtp(interaction, double_precision):
    with pytest.raises(RuntimeError) as error:
        make_model(interaction, radial={"distance_transform": "Attenuation"})
    assert isinstance(error.value.__cause__, ValueError)
    assert f"layer 2 uses '{interaction}'" in str(error.value.__cause__)


@pytest.mark.parametrize("product", ["nl_cgtp", "nonlinear_ictd"])
def test_nonlinear_product_loading(tmp_path, double_precision, product):
    model = make_model(product).train()
    expected = evaluate(model)
    (expected["energy"].square().sum() + expected["forces"].square().sum()).backward()
    for block in model.readout_fn.representation.products:
        assert all(p.grad is not None for p in block.linear_up.parameters())
    path = tmp_path / "model.pt"
    export_tace(model, str(path))
    restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
    actual = evaluate(restored)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "interaction",
    [
        "cgtp",
        "so2",
        "uv_o2",
        "uv_o2_mag",
        "mace",
        "nl_cgtp",
        "nonlinear_ictd",
    ],
)
@pytest.mark.parametrize("elements", [["O", "H"], [14, 8, 6, 1], ["H", "O", "Si"]])
def test_select_elements(interaction, elements, tmp_path, double_precision):
    model = make_model(interaction)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    selected = select_elements(model, elements)
    path = tmp_path / "selected.pt"
    export_tace(selected, str(path))
    restored = load_tace(path, device=DEVICE).eval()
    assert restored.get_atomic_numbers() == selected.get_atomic_numbers()
    assert restored.readout_fn.num_fidelities == 2
    for fidelity in range(2):
        expected = evaluate(model, fidelity)
        actual = evaluate(restored, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(
                actual[key], expected[key], atol=1e-10, rtol=1e-10
            )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "apply_cutoff, norm, mlp",
    [(False, None, "mlp_v1"), (True, "identity", "mlp_v1"), (False, None, "mlp_v2")],
)
def test_node2_charge_spin_smooth_floor_pipeline(
    apply_cutoff, norm, mlp, double_precision
):
    from tace.models.compile.wrapper import CompileTensorModel
    from tace.models.utils import charge_spin_state

    model = make_model(
        mlp_type=mlp,
        edge_update="node2",
        node_update="coordination_charge_spin",
        node_embedding="linear_periodic_table_charge_spin",
        short_range={"two_body_energy": {"enable": True}},
        radial=dict(
            radial_basis="j0",
            num_radial_basis=5,
            distance_transform="SmoothFloor",
            apply_cutoff=apply_cutoff,
            mlp_norm=norm,
        ),
    ).train()
    rep = model.readout_fn.representation
    head = model.readout_fn.pair_energy
    assert head.projection.out_features == 10
    data = evaluate(lambda data: data)
    device = data["positions"].device
    data.update(
        total_charge=torch.tensor([1.0], device=device),
        total_spin=torch.tensor([2.0], device=device),
    )
    with torch.no_grad():
        rep.node_embedding.state_proj.weight.normal_()
    types = torch.tensor([0, 0, 2], device=device)
    state = charge_spin_state(data, torch.float64)
    h0 = rep.node_embedding(types) + rep.node_embedding.state_proj(state)[data["batch"]]
    updates, inputs, basis_values, pair_inputs = [], [], [], []
    handles = [
        m.register_forward_hook(lambda m, args, y: updates.append(y))
        for m in rep.node_updates
    ]
    handles.extend(
        m.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
        for m in rep.products
    )
    handles += [
        rep.radial_basis.radial_fn.register_forward_hook(
            lambda m, args, y: basis_values.append(y)
        ),
        head.register_forward_pre_hook(lambda m, args: pair_inputs.append(args[-1])),
        rep.interactions[0].register_forward_pre_hook(
            lambda m, args: torch.testing.assert_close(args[0], h0)
        ),
    ]
    try:
        result = model(data)
    finally:
        for handle in handles:
            handle.remove()
    assert len(updates) == len(inputs) == 2
    for update, product, after_update, before_product in zip(
        rep.node_updates, rep.products, updates, inputs
    ):
        assert product.linear_up.irreps_in == update.irreps_out
        assert product.irreps_in.dim == update.irreps.dim + 6
        torch.testing.assert_close(after_update, before_product)
        pos = update.context_offset + 2
        torch.testing.assert_close(
            before_product[:, pos : pos + 4], state[data["batch"]]
        )
    assert len(basis_values) == len(pair_inputs) == 1
    torch.testing.assert_close(pair_inputs[0], basis_values[0])
    assert torch.isfinite(result["stress"]).all()
    loss = result["forces"].square().sum() + result["energy"].sum()
    weights = [rep.node_embedding.state_proj.weight]
    for edge, inter, product in zip(rep.edge_updates, rep.interactions, rep.products):
        has_norm = any(
            isinstance(m, torch.nn.LayerNorm) for m in inter.edge_info.modules()
        )
        assert has_norm == (norm is None)
        weights.extend(
            (
                edge.norm.weight,
                edge.source_linear.weight,
                edge.target_linear.weight,
                *product.linear_up.parameters(),
            )
        )
    for grad in torch.autograd.grad(loss, weights):
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
    compiled = CompileTensorModel(model.readout_fn)
    assert set(compiled.graph_state_keys()) == {"total_charge", "total_spin"}
    if norm == "identity":
        from tace.models.compile.aot import (
            graph_aoti_input_keys,
            synthetic_graph_sample,
        )
        from tace.models.compile.compile import trace_to_fx
        from tace.models.compile.wrapper import FlatTorchModel

        compiled.eval()
        sample = synthetic_graph_sample(compiled)
        keys = graph_aoti_input_keys(compiled)
        flat = FlatTorchModel(compiled, keys, compiled._output_keys())
        inputs = tuple(sample[k] for k in keys)
        traced = trace_to_fx(flat, inputs)
        sample["total_charge"].copy_(sample["total_charge"].new_tensor([1.0, -1.0]))
        sample["total_spin"].copy_(sample["total_spin"].new_tensor([2.0, 0.0]))
        for k, y in zip(compiled._output_keys(), traced(*inputs)):
            torch.testing.assert_close(y, model.eval()(dict(sample))[k])


@pytest.mark.parametrize("method", ["spline", "sample"])
def test_node2_cached_radial_keeps_live_node_state(method, double_precision):
    from tace.models.conv_weights import prepare_conv_weights

    model = make_model(
        edge_update="node2",
        node_update="coordination_charge_spin",
        radial=dict(
            radial_basis="gaussian",
            num_radial_basis=8,
            distance_transform="SmoothFloor",
        ),
    ).eval()
    data = evaluate(lambda data: data)
    data["total_spin"] = data["positions"].new_zeros(1)
    variants = [
        dict(data, total_charge=data["positions"].new_tensor([q])) for q in (0.0, 2.0)
    ]
    outputs = [model(dict(x)) for x in variants]
    prepare_conv_weights(model, dict(type=method, segments_per_angstrom=64))
    heads = [m.conv_weights for m in model.readout_fn.representation.interactions]
    assert all(head.scope == "features" and head.pairing == "shared" for head in heads)
    assert not torch.allclose(outputs[0]["energy"], outputs[1]["energy"])
    for x, expected in zip(variants, outputs):
        actual = model(dict(x))
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], expected[key], rtol=2e-4, atol=5e-5)


def test_charge_spin_graph_fields_and_reciprocal_basis(double_precision):
    from tace.dataset.quantity import get_embedding_property

    model = make_model(
        node_update="coordination_charge_spin",
        edge_embedding="identity",
        radial=dict(distance_transform="SmoothFloor", num_radial_basis=5),
        short_range={"two_body_energy": {"enable": True}},
    ).eval()
    cfg = model.readout_fn.model_config
    model.readout_fn.scale_shift.all_atoms = True
    fields = get_embedding_property(
        {"model": {"config": cfg}, "loss": {"loss_property": ["energy"]}}
    )
    assert {"total_charge", "total_spin"} <= set(fields)
    frames = [Atoms("H"), Atoms("HO", positions=[[0, 0, 0], [0.75, 0, 0]])]
    frames[1].info.update(total_charge=-1.0, total_spin=2.0)
    graphs = [
        from_atoms(
            model.get_torch_element(),
            atoms,
            model.get_cutoff(),
            None,
            KeySpecification.from_defaults(),
            ["energy"],
            fields,
            training=False,
            neighborlist_backend="ase",
        )
        for atoms in frames
    ]

    def run(graphs):
        data = Batch.from_data_list(graphs).to(DEVICE).to_dict()
        actual = model(data)
        return data, actual

    data, together = run(graphs)
    torch.testing.assert_close(
        data["total_charge"], data["positions"].new_tensor([0.0, -1.0])
    )
    torch.testing.assert_close(
        data["total_spin"], data["positions"].new_tensor([0.0, 2.0])
    )
    apart = [run([g])[1] for g in graphs]
    for key in ("energy", "forces"):
        torch.testing.assert_close(
            together[key], torch.cat([out[key] for out in apart])
        )


def test_periodic_table_embedding_element_export(tmp_path, double_precision):
    model = make_model(node_embedding="linear_periodic_table_charge_spin")
    expected = evaluate(model)
    selected = select_elements(model, [1, 8])
    path = tmp_path / "periodic-table.pt"
    export_tace(selected, str(path))
    actual = evaluate(load_tace(path, device=DEVICE, dtype=torch.float64).eval())
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize(
    "embedding,radial",
    [
        ("linear", {"radial_basis": "j0", "max_eigenvalue": 14}),
        (
            "linear_periodic_table_charge_spin",
            {"radial_basis": "gaussian", "num_radial_basis": 1, "gaussian_width": 1.5},
        ),
        ("linear", {"radial_basis": "j2", "num_radial_basis": 4, "trainable": True}),
    ],
)
def test_two_body_energy_readout(embedding, radial, tmp_path, double_precision):
    short_range = {"zbl": {"enable": True}}
    reference = make_model(
        node_embedding=embedding, short_range=short_range, radial=radial
    ).eval()
    model = make_model(
        node_embedding=embedding,
        short_range={**short_range, "two_body_energy": {"enable": True}},
        radial=radial,
    ).eval()
    missing, unexpected = model.load_state_dict(reference.state_dict(), strict=False)
    assert missing == ["readout_fn.pair_energy.projection.weight"] and not unexpected
    keys = ("energy", "forces", "stress")
    baseline = [evaluate(reference, f) for f in (0, 1)]
    active = [evaluate(model, f) for f in (0, 1)]
    for k in keys:
        delta = active[0][k] - baseline[0][k]
        assert delta.abs().max() > 0
        torch.testing.assert_close(delta, active[1][k] - baseline[1][k])
    selected = select_elements(model, [1, 8])
    path = tmp_path / "pair.pt"
    export_tace(selected, str(path))
    restored = evaluate(load_tace(path, device=DEVICE, dtype=torch.float64).eval())
    for k in keys:
        torch.testing.assert_close(restored[k], active[0][k])
    head = model.readout_fn.pair_energy
    rep = model.readout_fn.representation
    node = rep.node_embedding
    assert head.projection.out_features == 2 * rep.radial_basis.num_basis
    pair_outputs, radial_outputs, pair_inputs = [], [], []
    with (
        head.register_forward_hook(lambda m, a, out: pair_outputs.append(out)),
        rep.radial_basis.radial_fn.register_forward_hook(
            lambda m, a, out: radial_outputs.append(out)
        ),
        head.register_forward_pre_hook(lambda m, a: pair_inputs.append(a[-1])),
    ):
        pred = evaluate(model.train())
    assert len(radial_outputs) == len(pair_inputs) == 1
    assert pair_inputs[0] is radial_outputs[0]
    energy = pair_outputs[0].sum()
    if radial.get("trainable"):
        (frequency,) = rep.radial_basis.radial_fn.parameters()
        (grad,) = torch.autograd.grad(energy, frequency, retain_graph=True)
        assert grad.isfinite().all() and grad.abs().sum() > 0
    if embedding == "linear_periodic_table_charge_spin":
        assert head.projection.in_features == 64
        chemistry, hidden = torch.autograd.grad(
            energy,
            (node.prior_proj.weight, node.linear.weight),
            allow_unused=True,
            retain_graph=True,
        )
        assert chemistry.abs().sum() > 0 and hidden is None
    else:
        assert (
            torch.autograd.grad(energy, node.embedding.weight, retain_graph=True)[0]
            .abs()
            .sum()
            > 0
        )
    loss = pred["forces"].square().sum() + pred["stress"].square().sum()
    grad = torch.autograd.grad(loss, head.projection.weight)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0


@pytest.mark.parametrize(
    "basis,count", [("jn", [4]), ("spb", None), ("ejn", None), ("j0", [4])]
)
def test_two_body_energy_requires_shared_basis(basis, count):
    from tace.models.spherical.default import check_model_config

    with pytest.raises(
        ValueError, match=r"short_range\.two_body_energy requires one shared"
    ):
        check_model_config(
            {
                "short_range": {"two_body_energy": {"enable": True}},
                "lmax": 0,
                "radial_basis": {"radial_basis": basis, "num_radial_basis": count},
            }
        )


@pytest.mark.parametrize(
    "mode,embedding,cartesian",
    [
        ("periodic_ewald", "linear", False),
        ("spme_qeq_dipole_bj", "linear_periodic_table_charge_spin", True),
    ],
)
def test_hyff_energy_readout(mode, embedding, cartesian, tmp_path, double_precision):
    pytest.importorskip("hyff.models.hyff_next")
    from tace.models import CartesianTACE
    from tace.models.compile.wrapper import CompileTensorModel

    config = deepcopy(make_model(node_embedding=embedding).readout_fn.model_config)
    config["target_property"] = ["energy", "forces", "stress", "charges"]
    config["long_range"] = {
        "hyff": {"enable": True, "hyff_arguments": {"long_range_mode": mode}}
    }
    cls = CartesianTACE if cartesian else SphericalTACE
    model = TensorModel(cls(**config)).to(DEVICE)
    node = model.readout_fn.representation.node_embedding
    head = model.readout_fn.hyff
    assert (
        head.physical_lr.lr_mlp[0].in_features == 4 + node.embedding.embedding_dim + 2
    )
    assert "total_charge" in model.get_embedding_property()
    pos = torch.tensor(
        [[0.1, 0.0, 0.0], [0.9, 0.2, 0.0], [0.2, 1.1, 0.1]], device=DEVICE
    )
    src, dst = torch.where(~torch.eye(3, device=DEVICE, dtype=torch.bool))
    data = dict(
        positions=pos,
        node_type=src.new_tensor([0, 1, 2]),
        lattice=torch.eye(3, device=DEVICE)[None] * 7,
        edge_index=torch.stack((src, dst)),
        edge_shifts=pos.new_zeros(6, 3),
        batch=src.new_zeros(3),
        ptr=src.new_tensor([0, 3]),
        total_charge=pos.new_tensor([1.0]),
        pbc=src.new_ones(1, 3).bool(),
    )
    out = model(data)
    q, E = out["hyff_latent_charges"], out["hyff_energy"]
    torch.testing.assert_close(q.sum(), data["total_charge"][0])
    torch.testing.assert_close(out["charges"].sum(), data["total_charge"][0])
    assert not torch.allclose(q, out["charges"])
    torch.testing.assert_close(out["energy"], out["node_energy"].sum() + E)
    loss = out["forces"].square().sum() + out["stress"].square().sum()
    grad = torch.autograd.grad(loss, head.physical_lr.lr_mlp[-1].weight)[0]
    assert grad.isfinite().all() and grad.abs().max() > 0
    with pytest.raises(ValueError, match="HyFF"):
        CompileTensorModel(model.readout_fn)
    # Rotate the cell together with the atoms. Spherical and Cartesian 1o
    # descriptors both enter the upstream dipole head in physical xyz order.
    R = o3.rand_matrix().to(pos)
    rotated = model({**data, "positions": pos @ R, "lattice": data["lattice"] @ R})
    torch.testing.assert_close(rotated["hyff_energy"], E, atol=2e-8, rtol=2e-8)
    if cartesian:
        torch.testing.assert_close(
            rotated["hyff_latent_dipoles"],
            out["hyff_latent_dipoles"] @ R,
            atol=2e-8,
            rtol=2e-8,
        )
    path = tmp_path / "long-range.pt"
    export_tace(model, str(path))
    restored = load_tace(path, device=DEVICE, dtype="float64")(data)
    for key in (
        "energy",
        "forces",
        "stress",
        "charges",
        "hyff_energy",
        "hyff_latent_charges",
    ):
        torch.testing.assert_close(restored[key], out[key])
    if not cartesian:
        from equivariantx_foundation.models.tace.planner import release_schedule

        assert release_schedule(model)[0] is None
        with torch.no_grad():
            head.physical_lr.sigma_logit.copy_(torch.arange(9, device=DEVICE) / 10)
        selected = select_elements(model, [1, 6])
        smaller = {**data, "node_type": src.new_tensor([0, 1, 0])}
        before, after = model(smaller), selected(smaller)
        torch.testing.assert_close(before["hyff_energy"], after["hyff_energy"])
        torch.testing.assert_close(before["forces"], after["forces"])


def test_new_element_initialization(double_precision):
    model = make_model()
    torch.manual_seed(12)
    selected = select_elements(model, [8, 14])
    torch.manual_seed(12)
    initialized = create_model(
        deepcopy(selected.readout_fn.model_config),
        selected.readout_fn.statistics,
        selected.get_target_property(),
        selected.get_embedding_property(),
    ).to(device=DEVICE, dtype=torch.float64)
    for name, module in selected.named_modules():
        original = dict(initialized.named_modules())[name]
        if (
            name.endswith("node_embedding.embedding")
            or name.endswith("source_embedding")
            or name.endswith("target_embedding")
        ):
            torch.testing.assert_close(
                module.weight.reshape(2, -1)[1],
                original.weight.reshape(2, -1)[1],
                atol=0,
                rtol=0,
            )
        elif hasattr(module, "num_elements") and hasattr(module, "weight"):
            torch.testing.assert_close(
                module.weight[1], original.weight[1], atol=0, rtol=0
            )
    assert torch.equal(
        selected.readout_fn.atomic_energy_layer.atomic_energy[:, 1],
        torch.zeros(2, device=DEVICE),
    )
    assert torch.equal(
        selected.readout_fn.scale_shift.scale[:, 1], torch.ones(2, device=DEVICE)
    )
    assert torch.equal(
        selected.readout_fn.scale_shift.shift[:, 1], torch.zeros(2, device=DEVICE)
    )
    for value in evaluate(selected, numbers=(8, 14, 8)).values():
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all()


@pytest.mark.parametrize("elements", [[1, 8], [1, 6, 8, 14]])
def test_mlp_v2_element_export_roundtrip(elements, tmp_path, double_precision):
    model = make_model(mlp_type="mlp_v2")
    selected = select_elements(model, elements)
    path = tmp_path / "selected.pt"
    export_tace(selected, str(path))
    restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
    for fidelity in range(2):
        expected = evaluate(model, fidelity)
        actual = evaluate(restored, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(
                actual[key], expected[key], atol=1e-10, rtol=1e-10
            )


def test_legacy_model_defaults(tmp_path, double_precision):
    model = make_model()
    path = tmp_path / "legacy.pt"
    export_tace(model, str(path))
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["cfg"]["mlp_type"]
    del checkpoint["cfg"]["radial_basis"]["mlp_norm"]
    del checkpoint["cfg"]["atomic_basis"]["bias"]
    del checkpoint["cfg"]["product_basis"]["bias"]
    torch.save(checkpoint, path)
    restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    for fidelity in range(2):
        actual, expected = evaluate(restored, fidelity), evaluate(model, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


@pytest.mark.parametrize(
    "variant,interaction_bias,product_bias",
    [
        ("nl_cgtp", False, True),
        ("nonlinear_ictd", True, False),
        ("uv_o2_mag", False, True),
        ("so2", False, False),
    ],
)
def test_interaction_product_bias(
    variant, interaction_bias, product_bias, double_precision
):
    reference = make_model(variant)
    cfg = deepcopy(reference.readout_fn.model_config)
    cfg["atomic_basis"]["bias"] = interaction_bias
    cfg["product_basis"]["bias"] = product_bias
    model = create_model(cfg, cfg["statistics"], cfg["target_property"], [])
    model = configure_model_precision(model, torch.float64, device=DEVICE).eval()
    rep = model.readout_fn.representation
    for layer in rep.interactions:
        for linear in (layer.linear_up, layer.linear_down, layer.linear_nonlinearity):
            if not isinstance(linear, torch.nn.Identity):
                assert (linear.bias is not None) == interaction_bias
    for block in rep.products:
        assert (block.linear.bias is not None) == product_bias
    if variant in ("so2", "uv_o2_mag"):
        for linear in rep.interactions[-1].rejector.modules():
            if isinstance(linear, o2.Linear):
                assert bool(linear.bias_numel) == interaction_bias

    # A bias-free model must equal the same model with those offsets set to zero.
    original = dict(reference.named_parameters())
    kept = dict(model.named_parameters())
    removed = original.keys() - kept.keys()
    assert all(
        name.startswith(
            (
                "readout_fn.representation.interactions.",
                "readout_fn.representation.products.",
            )
        )
        and name.endswith(".bias")
        for name in removed
    )
    for name, enabled in (
        ("interactions", interaction_bias),
        ("products", product_bias),
    ):
        assert any(f".{name}." in key for key in removed) == (not enabled)
    with torch.no_grad():
        for name, param in kept.items():
            param.copy_(original[name])
        for name in removed:
            original[name].zero_()
    expected, actual = evaluate(reference), evaluate(model)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], expected[key])


def test_matrix_weights(double_precision):
    model = make_model(matrix=True)
    selected = select_elements(model, [1, 8])
    actual = evaluate(selected)
    for key, value in evaluate(model).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[key], value, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("elements", [[], ["Unknown"], [0], [119], [1, "H"]])
def test_invalid_elements(elements, double_precision):
    with pytest.raises(ValueError):
        select_elements(make_model(), elements)


def test_export_elements_cli(tmp_path, monkeypatch, double_precision, capsys):
    from tace.scripts.export_elements import main

    path, output = tmp_path / "original.pt", tmp_path / "selected.pt"
    monkeypatch.setitem(
        DEFAULT_MODEL_CONFIG["layer_norm"], "final_norm_type", "merge_rms_norm"
    )
    model = make_model()
    norm = model.readout_fn.representation.final_norm
    norm.block_weights = tuple(0.5 * w for w in norm.default_block_weights)
    export_tace(model, str(path))
    monkeypatch.setattr(
        "sys.argv",
        [
            "tace-export-elements",
            "-m",
            str(path),
            "-e",
            "8",
            "H",
            "Si",
            "-o",
            str(output),
        ],
    )
    main()
    restored = load_tace(output, device="cpu")
    assert restored.get_atomic_numbers() == [1, 8, 14]
    assert (
        restored.readout_fn.representation.final_norm.block_weights
        == norm.block_weights
    )
    assert "New elements initialized (training required): Si" in capsys.readouterr().out
    original = output.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main()
    assert output.read_bytes() == original


@pytest.mark.parametrize("field", ["atomic_energy", "scale", "shift"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_update_statistics_roundtrip(tmp_path, double_precision, field, dtype):
    from tace.scripts.update import update_statistics

    model = load_tace(make_model(), device=DEVICE, dtype=dtype).eval()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    before = [evaluate(model, fidelity) for fidelity in range(2)]
    layer = "atomic_energy_layer" if field == "atomic_energy" else "scale_shift"
    table = getattr(getattr(model.readout_fn, layer), field)
    values = {"O": table[1, 2].item() + 0.5, "1": table[1, 0].item() + 0.125}
    update_statistics(model, {1: {field: values}}, [field])
    expected = original[f"readout_fn.{layer}.{field}"].clone()
    expected[1, 2] += 0.5
    expected[1, 0] += 0.125
    torch.testing.assert_close(table, expected, atol=0, rtol=0)
    path = tmp_path / "updated.pt"
    export_tace(model, str(path))
    restored = load_tace(path, device=DEVICE).eval()
    assert restored.get_model_dtype() == dtype
    assert restored.readout_fn.statistics[1][field] == dict(
        zip(model.get_atomic_numbers(), expected[1].tolist())
    )
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(
            value,
            expected if name == f"readout_fn.{layer}.{field}" else original[name],
            atol=0,
            rtol=0,
        )
    # Metadata must also construct the updated table before state loading.
    rebuilt = create_model(
        restored.readout_fn.model_config,
        restored.readout_fn.statistics,
        restored.get_target_property(),
        restored.get_embedding_property(),
    )
    torch.testing.assert_close(
        getattr(getattr(rebuilt.readout_fn, layer), field),
        expected.cpu(),
        atol=0,
        rtol=0,
    )
    for fidelity in range(2):
        actual, reference = evaluate(restored, fidelity), evaluate(model, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)
            if fidelity == 0 or (field == "atomic_energy" and key != "energy"):
                torch.testing.assert_close(
                    actual[key], before[fidelity][key], atol=0, rtol=0
                )
        if field == "atomic_energy":
            torch.testing.assert_close(
                actual["energy"] - before[fidelity]["energy"],
                torch.full_like(actual["energy"], 0.75 if fidelity else 0.0),
                atol=1e-12,
                rtol=0,
            )


def test_update_statistics_validation(double_precision):
    from tace.scripts.update import update_statistics

    model = make_model()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    for updates in (
        {},
        {2: {"atomic_energy": {1: 0.0}}},
        {0: {"atomic_energy": {"Si": 0.0}}},
        {0: {"atomic_energy": {"H": 0.0, 1: 1.0}}},
        {0: {"atomic_energy": {1: float("nan")}}},
        {0: {"atomic_energy": {}}},
        {0: {"atomic_energy": [1.0]}},
        {0: []},
    ):
        with pytest.raises(ValueError):
            update_statistics(model, updates)
    # Invalid later fields must not leave earlier tables partially updated.
    with pytest.raises(ValueError):
        update_statistics(
            model,
            {0: {"atomic_energy": {1: 42.0}, "shift": {999: 0.0}}},
            ["atomic_energy", "shift"],
        )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)


def test_update_statistics_cli(foundation_model, tmp_path, monkeypatch):
    from tace.scripts.update import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "statistics_0.yaml").write_text("atomic_energy:\n  H: -1.23456789\n")
    monkeypatch.setattr(sys, "argv", ["tace-update", "-m", "TACE-OAM-L"])
    main()
    restored = load_tace(tmp_path / "new_statistics.pt", device="cpu")
    assert restored.readout_fn.atomic_energy_layer.atomic_energy.item() == -1.23456789
    assert restored.readout_fn.statistics[0]["atomic_energy"] == {1: -1.23456789}
    foundation_model[1].assert_called_once()


def test_average_models_roundtrip(foundation_model, tmp_path, monkeypatch):
    from tace.scripts.average import average_models, main

    source, _ = foundation_model
    model = load_tace(source, device="cpu")
    original = {name: value.clone() for name, value in model.named_parameters()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.25)
    second = tmp_path / "second.pt"
    export_tace(model, str(second))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tace-average", "-m", str(source), str(second)])
    main()
    restored = load_tace(tmp_path / "average_model-state.pt", device="cpu")
    for name, value in restored.named_parameters():
        torch.testing.assert_close(value, original[name] + 0.125)
    other = select_elements(model, [1, 8])
    export_tace(other, str(second))
    with pytest.raises(ValueError, match="matching"):
        average_models([source, second])


@pytest.mark.parametrize(
    "parity,node_embedding",
    [(False, "linear"), (True, "linear"), (True, "linear_periodic_table_charge_spin")],
)
@pytest.mark.parametrize("fused", [False, True])
def test_cartesian_conversion(
    double_precision, monkeypatch, tmp_path, parity, node_embedding, fused
):
    from tace.models.spherical.inter import O3IctdInteraction

    for name in ("TACE_USE_OEQ", "TACE_USE_CUE", "TACE_USE_EQX"):
        monkeypatch.setenv(name, "0")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        cutoff=4.0,
        max_neighbors=None,
        num_layers=2,
        num_channel=3,
        Lmax=2,
        lmax=3,
        parity=parity,
        statistics=[
            dict(atomic_numbers=[1], avg_num_neighbors=2.0, atomic_energy={1: 0.0})
        ],
        target_property=["energy", "forces", "stress", "virials"],
    )
    config["node_embedding"]["type"] = node_embedding
    config["atomic_basis"]["type"] = "cgtp"
    config["readout_emlp"].update(use_one_body_magmoms=False, hidden=[2])
    config["radial_basis"]["hidden"] = [4]
    config["scale_shift"]["enable"] = False
    reference = TensorModel(SphericalTACE(**config)).to(DEVICE).train()
    module = convert_cgtp(reference, implementation="co3")
    parameters = dict(reference.named_parameters())
    assert parameters.keys() == dict(module.named_parameters()).keys()
    for name, p in module.named_parameters():
        torch.testing.assert_close(p, parameters[name], rtol=0, atol=0)
    representation = module.readout_fn.representation
    assert all(
        isinstance(block, O3IctdInteraction) for block in representation.interactions
    )
    assert representation.co3_angular_basis is not None
    assert not representation.use_o3_angular_basis
    for original, converted in zip(
        reference.readout_fn.representation.products, representation.products
    ):
        assert type(original) is type(converted)
    assert representation.o3_angular_basis is None
    data = dict(
        positions=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.3, 0.2],
                [0.4, 1.1, -0.2],
                [0.2, 0.1, 0.3],
                [0.7, -0.3, 1.1],
            ],
            device=DEVICE,
        ),
        node_type=torch.zeros(5, dtype=torch.long, device=DEVICE),
        edge_index=torch.tensor(
            [[0, 1, 0, 2, 1, 2, 3, 4], [1, 0, 2, 0, 2, 1, 4, 3]], device=DEVICE
        ),
        edge_shifts=torch.zeros(8, 3, device=DEVICE),
        lattice=torch.eye(3, device=DEVICE).repeat(2, 1, 1) * 8,
        batch=torch.tensor([0, 0, 0, 1, 1], device=DEVICE),
        ptr=torch.tensor([0, 3, 5], device=DEVICE),
        fidelity_idx=torch.zeros(2, dtype=torch.long, device=DEVICE),
    )
    expected = reference({k: v.clone() for k, v in data.items()})
    if fused:
        monkeypatch.setenv("TACE_USE_EQX", "1")

        def no_edge_harmonics(*args):
            raise AssertionError(
                "The fused convolution evaluates harmonics in registers."
            )

        monkeypatch.setattr(
            representation.co3_angular_basis, "forward", no_edge_harmonics
        )
    actual = module({k: v.clone() for k, v in data.items()})
    for key in ("energy", "forces", "stress", "virials"):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-10, rtol=2e-10)
    for model, output in ((reference, expected), (module, actual)):
        sum(
            output[key].square().sum() for key in ("energy", "forces", "stress")
        ).backward()
    for name, p in module.named_parameters():
        if parameters[name].grad is not None:
            torch.testing.assert_close(
                p.grad, parameters[name].grad, atol=2e-9, rtol=2e-9
            )
    module.eval()
    export_tace(module, str(tmp_path / "co3.pt"))
    restored = load_tace(tmp_path / "co3.pt", device=DEVICE, dtype=torch.float64).eval()
    spherical = convert_cgtp(module, "o3").eval()
    for model in (restored, spherical):
        output = model({k: v.clone() for k, v in data.items()})
        for key in ("energy", "forces", "stress", "virials"):
            torch.testing.assert_close(
                output[key], expected[key], atol=2e-10, rtol=2e-10
            )


@pytest.fixture
def foundation_model(tmp_path, monkeypatch, double_precision):
    import tace.foundations.download_link as downloads
    from tace.lightning import create_model, export_tace

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=1, num_channel=2, Lmax=1, lmax=1, cutoff=4.0, max_neighbors=None
    )
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"]["enable"] = False
    statistics = [
        {
            "atomic_numbers": [1],
            "atomic_energy": {1: 0.0},
            "avg_num_neighbors": 2.0,
        }
    ]
    model = create_model(config, statistics, ["energy", "forces"], [])
    path = tmp_path / "download.pt"
    export_tace(model, str(path))
    cache = tmp_path / "cache"
    cache.mkdir()
    download = Mock(return_value=str(path))
    monkeypatch.setattr(downloads, "CACHE_DIR", cache)
    monkeypatch.setattr(downloads, "hf_hub_download", download)
    return path, download


@pytest.mark.parametrize("name", ["TACE-OAM-7M", "TECE-OAM-RRA-1.0"])
def test_foundation_name_resolution(foundation_model, name):
    source, download = foundation_model
    assert name in tace_foundations
    assert "unknown" not in tace_foundations
    download.assert_not_called()
    path = resolve_model_path(name)
    assert path.name == name + ".pt"
    assert path.read_bytes() == source.read_bytes()
    assert resolve_model_path(Path(name)) == path
    assert resolve_model_path(path) == path
    download.assert_called_once_with(
        repo_id="xvzemin/tace-foundations",
        filename=name + ".pt",
        revision="main",
        cache_dir=path.parent,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_load_foundation_matches_file(foundation_model, dtype):
    from tace.lightning import load_tace

    source, download = foundation_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = load_tace(source, device=device, dtype=dtype).eval()
    module = load_tace("TACE-OAM-7M", device=device, dtype=dtype).eval()
    assert module.get_model_dtype() == dtype
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(module.state_dict()[name], value, atol=0, rtol=0)
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0.2, 0]], cell=[6, 6, 6])
    graph = from_atoms(
        reference.get_torch_element(),
        atoms,
        reference.get_cutoff(),
        max_neighbors=None,
        keyspec=KeySpecification(info_keys={"fidelity_idx": "fidelity_idx"}),
        target_property=["energy", "forces"],
        embedding_property=[],
        training=False,
        neighborlist_backend="ase",
    )
    data = Batch.from_data_list([graph]).to(device).to_dict()
    results = [model(deepcopy(data)) for model in (reference, module)]
    for key in ("energy", "forces"):
        torch.testing.assert_close(results[0][key], results[1][key])
    assert load_tace(module, device=device, target_property=["energy"]) is module
    assert module.get_target_property() == ["energy"]
    download.assert_called_once()


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".PT", ".ckpt", ".pt2"])
def test_local_model_dispatch(foundation_model, tmp_path, monkeypatch, suffix):
    import tace.models.compile as compile_model
    from tace.lightning import load_tace
    from tace.lightning.lit_model import LightningWrapperModel

    source, download = foundation_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = load_tace(source, device=device)
    path = tmp_path / ("TACE-OAM-7M" + suffix)
    checkpoint = Mock(return_value=reference)
    aoti = Mock(return_value=reference)
    monkeypatch.setattr(LightningWrapperModel, "load_from_checkpoint", checkpoint)
    monkeypatch.setattr(compile_model, "load_aotinductor", aoti)
    if suffix.lower() in (".pt", ".pth"):
        path.write_bytes(source.read_bytes())
    module = load_tace(path, device=device, use_ema=False)
    assert module.get_model_dtype() == reference.get_model_dtype()
    assert checkpoint.call_count == (suffix == ".ckpt")
    assert aoti.call_count == (suffix == ".pt2")
    if suffix == ".ckpt":
        checkpoint.assert_called_once_with(
            path, map_location=device, strict=True, use_ema=False, dtype=None
        )
    elif suffix == ".pt2":
        aoti.assert_called_once_with(path, device)
    download.assert_not_called()


def test_unknown_model_does_not_download(foundation_model, tmp_path):
    from tace.lightning import load_tace

    _, download = foundation_model
    for name in ("unknown", "model.bin", str(tmp_path / "TACE-OAM-7M")):
        with pytest.raises(ValueError, match="registered foundation model"):
            load_tace(name)
    with pytest.raises(FileNotFoundError):
        load_tace(tmp_path / "TACE-OAM-7M.pt")
    download.assert_not_called()


@pytest.mark.parametrize(
    "script,output",
    [
        ("export_train", "-state.pt"),
        ("export_eval", "-state_dict.pt"),
        ("convert_cgtp", "-converted.pt"),
    ],
)
def test_foundation_cli_exports(
    foundation_model, monkeypatch, tmp_path, script, output
):
    import importlib

    name = "TECE-OAM-RRA-1.0"
    module = importlib.import_module("tace.scripts." + script)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [script, "-m", name, "--device", device])
    module.main()
    assert (tmp_path / (name + output)).is_file()
    foundation_model[1].assert_called_once()


def test_foundation_ase_and_finetune(foundation_model):
    from ase import Atoms

    from tace.interface.ase import TACEAseCalc
    from tace.lightning.lit_model import finetune

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for model in (foundation_model[0], "TACE-OAM-7M"):
        atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0.2, 0]], cell=[6, 6, 6])
        atoms.calc = TACEAseCalc(
            model, device=device, dtype="float64", neighborlist_backend="ase"
        )
        results.append((atoms.get_potential_energy(), atoms.get_forces()))
    for actual, expected in zip(*results):
        torch.testing.assert_close(
            torch.as_tensor(actual), torch.as_tensor(expected), atol=1e-12, rtol=1e-12
        )
    model = finetune(
        {"finetune_from_model": "TACE-OAM-7M", "trainer": {"precision": 64}}
    )
    assert model.training
    assert model.get_model_dtype() == torch.float64
    foundation_model[1].assert_called_once()


@pytest.mark.parametrize(
    "arguments,dtype,device",
    [
        ([], None, "cpu"),
        (["--dtype", "float32"], "float32", "cpu"),
        (["--dtype", "float64", "--device", "cuda:0"], "float64", "cuda:0"),
    ],
)
def test_convert_cgtp_script_arguments(monkeypatch, tmp_path, arguments, dtype, device):
    from tace.scripts import convert_cgtp as script

    path = tmp_path / "model.pth"
    load, convert, export = Mock(), Mock(), Mock()
    monkeypatch.setattr(script, "load_tace", load)
    monkeypatch.setattr(script, "convert_cgtp", convert)
    monkeypatch.setattr(script, "export_tace", export)
    monkeypatch.setattr(sys, "argv", ["tace-convert-cgtp", "-m", str(path), *arguments])
    script.main()
    load.assert_called_once_with(str(path), device=device, dtype=dtype)
    convert.assert_called_once_with(load.return_value)
    export.assert_called_once_with(
        convert.return_value, str(tmp_path / "model-converted.pt")
    )

    output = tmp_path / "model-converted.pt"
    output.write_bytes(b"existing model")
    with pytest.raises(SystemExit) as error:
        script.main()
    assert error.value.code == 2
    assert output.read_bytes() == b"existing model"
    assert load.call_count == export.call_count == 1


@pytest.mark.parametrize(
    ("interaction", "node_embedding", "Lmax", "lmax"),
    [
        ("o2_cgtp", "linear", 2, 2),
        (["cgtp", "o2_cgtp"], "linear", 2, 2),
        ("o2_cgtp", "linear_periodic_table_charge_spin", 2, 2),
        ("o2_cgtp", "linear", 4, 2),
        ("o2_cgtp", "linear", 1, 3),
    ],
)
def test_o2_cgtp_model_matches_energy_forces_stress_and_training(
    double_precision,
    monkeypatch,
    tmp_path,
    interaction,
    node_embedding,
    Lmax,
    lmax,
):
    from tace.models.adapter import TensorModel
    from tace.models.spherical.tace import SphericalTACE

    for name in ("TACE_USE_OEQ", "TACE_USE_CUE", "TACE_USE_EQX"):
        monkeypatch.setenv(name, "0")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        cutoff=4.0,
        max_neighbors=None,
        num_layers=2,
        num_channel=3,
        Lmax=Lmax,
        lmax=lmax,
        mmax=0,
        parity=True,
        statistics=[
            dict(atomic_numbers=[1], avg_num_neighbors=2.0, atomic_energy={1: 0.0})
        ],
        target_property=["energy", "forces", "stress", "virials"],
    )
    config["node_embedding"]["type"] = node_embedding
    config["atomic_basis"]["type"] = "cgtp"
    config["readout_emlp"]["use_one_body_magmoms"] = False
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["hidden"] = [2]
    config["scale_shift"]["enable"] = False
    reference = TensorModel(SphericalTACE(**deepcopy(config))).train()
    for update in reference.readout_fn.representation.edge_updates:

        def gather_inputs(*args, forward=update.forward, **kwargs):
            features = forward(*args, **kwargs)
            if isinstance(features, tuple):
                return torch.cat(
                    [x if index is None else x[index] for x, index in features], -1
                )
            return features

        monkeypatch.setattr(update, "forward", gather_inputs)
    config["atomic_basis"]["type"] = interaction
    module = TensorModel(SphericalTACE(**config)).train()
    reference_parameters = dict(reference.named_parameters())
    assert reference_parameters.keys() == dict(module.named_parameters()).keys()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(reference_parameters[name])
    representation = module.readout_fn.representation
    if representation.use_local_frame:
        assert representation.o2_angular_basis.mmax == max(Lmax, lmax)
    else:
        assert representation.o2_angular_basis is None
    if interaction == "o2_cgtp":
        assert not representation.use_o3_angular_basis
        assert not representation.use_local_frame

        def no_alignment(*args):
            raise AssertionError("o2_cgtp should not construct an alignment frame")

        monkeypatch.setattr(o2.WignerD, "forward", no_alignment)

        assert representation.o3_angular_basis is None

    data = dict(
        positions=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.3, 0.2],
                [0.4, 1.1, -0.2],
                [0.2, 0.1, 0.3],
                [0.7, -0.3, 1.1],
            ]
        ),
        node_type=torch.zeros(5, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 0, 2, 1, 2, 3, 4], [1, 0, 2, 0, 2, 1, 4, 3]]),
        edge_shifts=torch.zeros(8, 3),
        lattice=torch.eye(3).repeat(2, 1, 1) * 8,
        batch=torch.tensor([0, 0, 0, 1, 1]),
        ptr=torch.tensor([0, 3, 5]),
        fidelity_idx=torch.zeros(2, dtype=torch.long),
    )
    expected = reference({key: value.clone() for key, value in data.items()})
    actual = module({key: value.clone() for key, value in data.items()})
    for key in ("energy", "forces", "stress", "virials"):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-9, rtol=2e-8)

    for model, output in ((reference, expected), (module, actual)):
        sum(
            output[key].square().sum() for key in ("energy", "forces", "stress")
        ).backward()
    for name, parameter in module.named_parameters():
        expected_grad = reference_parameters[name].grad
        if expected_grad is not None:
            torch.testing.assert_close(
                parameter.grad, expected_grad, atol=2e-8, rtol=2e-7
            )

    if isinstance(interaction, list):
        from tace.lightning import convert_cgtp

        converted = convert_cgtp(module)
        assert converted.readout_fn.model_config["atomic_basis"]["type"] == [
            "o2_cgtp",
            "cgtp",
        ]
        output = converted({key: value.clone() for key, value in data.items()})
        for key in ("energy", "forces", "stress", "virials"):
            torch.testing.assert_close(output[key], expected[key], atol=2e-9, rtol=2e-8)

    if interaction == "o2_cgtp" and node_embedding == "linear" and Lmax == lmax == 2:
        from tace.models.compile.compile import trace_to_fx
        from tace.models.compile.wrapper import (
            CompileTensorModel,
            FlatTorchModel,
        )

        compiled_model = CompileTensorModel(module.readout_fn).eval()
        input_keys = compiled_model._input_keys(data)
        output_keys = compiled_model._output_keys()
        flat_model = FlatTorchModel(compiled_model, input_keys, output_keys)
        inputs = tuple(data[key] for key in input_keys)
        traced = trace_to_fx(flat_model, inputs)
        for key, output in zip(output_keys, traced(*inputs)):
            torch.testing.assert_close(output, actual[key], atol=2e-9, rtol=2e-8)

    if interaction == "o2_cgtp" and node_embedding == "linear" and Lmax == lmax == 2:
        from tace.lightning import convert_cgtp, export_tace, load_tace

        reference.eval()
        next(reference.parameters()).requires_grad_(False)
        reference.retain_graph = True
        converted = convert_cgtp(reference)
        assert not converted.training
        assert converted.retain_graph
        assert reference.readout_fn.model_config["atomic_basis"]["type"] == "cgtp"
        for (name, parameter), (other_name, other) in zip(
            reference.named_parameters(), converted.named_parameters()
        ):
            assert name == other_name
            assert parameter.requires_grad == other.requires_grad
            assert parameter.data_ptr() != other.data_ptr()
            torch.testing.assert_close(parameter, other, atol=0, rtol=0)
        restored = convert_cgtp(converted)
        path = str(tmp_path / "o2_cgtp.pt")
        export_tace(converted, path)
        reloaded = load_tace(path, device="cpu").eval()
        assert reloaded.readout_fn.model_config["atomic_basis"]["type"] == [
            "o2_cgtp",
            "o2_cgtp",
        ]
        for model in (converted, restored, reloaded):
            output = model({key: value.clone() for key, value in data.items()})
            for key in ("energy", "forces", "stress", "virials"):
                torch.testing.assert_close(
                    output[key], expected[key], atol=2e-9, rtol=2e-8
                )
        with pytest.raises(ValueError, match="implementation"):
            convert_cgtp(reference, "o2_linear")
        with pytest.raises(TypeError, match="eager"):
            convert_cgtp(torch.nn.Identity())

        from tace.scripts.convert_cgtp import main

        path = tmp_path / "cli.pt"
        export_tace(reference, str(path))
        source_bytes = path.read_bytes()
        for kind in ("o2_cgtp", "cgtp"):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "tace-convert-cgtp",
                    "-m",
                    str(path),
                    "--dtype",
                    "float64",
                    "--device",
                    "cpu",
                ],
            )
            main()
            path = path.with_name(f"{path.stem}-converted.pt")
            converted = load_tace(path, device="cpu")
            assert converted.readout_fn.model_config["atomic_basis"]["type"] == [
                kind,
                kind,
            ]
            assert converted.get_model_dtype() == torch.float64
            for name, parameter in converted.named_parameters():
                torch.testing.assert_close(
                    parameter, reference_parameters[name], atol=0, rtol=0
                )
            output = converted({key: value.clone() for key, value in data.items()})
            for key in ("energy", "forces", "stress", "virials"):
                torch.testing.assert_close(
                    output[key], expected[key], atol=2e-9, rtol=2e-8
                )
        assert (tmp_path / "cli.pt").read_bytes() == source_bytes

    data["edge_index"] = torch.empty(2, 0, dtype=torch.long)
    data["edge_shifts"] = torch.empty(0, 3)
    expected = reference({key: value.clone() for key, value in data.items()})
    actual = module({key: value.clone() for key, value in data.items()})
    for key in ("energy", "forces", "stress", "virials"):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-9, rtol=2e-8)


@pytest.mark.parametrize("use_num_updates", [False, True])
@pytest.mark.parametrize("shadow_dtype", [None, torch.float32, torch.float64])
def test_ema_update_mixed_precision(use_num_updates, shadow_dtype):
    from tace.utils.ema import ExponentialMovingAverage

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
    from tace.utils.ema import ExponentialMovingAverage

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

    from tace.utils.callbacks import EMACallback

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
