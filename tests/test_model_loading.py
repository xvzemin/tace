import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ase import Atoms
from e3nn import o3

from equivariantx import o2
from tace import export_tace, load_tace
from tace.checkpoint import convert_cgtp, create_model
from tace.checkpoint.foundations import resolve_model_path, tace_foundations
from tace.checkpoint.io import _load_model_state_dict, load_checkpoint
from tace.dataset.graph import GraphBatch, from_atoms
from tace.dataset.quantity import KeySpecification
from tace.interface.ase import TACEAseCalc
from tace.lightning.model import LightningWrapperModel
from tace.models.adapter import TensorModel
from tace.models.blocks import ScaleShift
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
from tace.models.spherical.tace import SphericalTACE
from tace.scripts.export_elements import select_elements
from tace.utils.precision import configure_model_precision, torch_default_dtype
from tests.testing import make_model, radial_schedule

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assert_same_prediction(actual, expected, key, dtype):
    # CUDA force and stress adjoints use atomic reductions in the model precision.
    tolerance = 4 * torch.finfo(dtype).eps if actual.is_cuda and key != "energy" else 0
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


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


@pytest.mark.parametrize("basis", ["spherical", "cartesian"])
@pytest.mark.parametrize("compiled", [False, True])
def test_model_target(tmp_path, monkeypatch, double_precision, basis, compiled):
    from tace import models
    from tace.checkpoint import convert_basis

    reference = make_model("cgtp")
    if basis == "cartesian":
        reference = convert_basis(reference)
    expected = evaluate(reference)
    cls_name = "SphericalTACE" if basis == "spherical" else "CartesianTACE"
    canonical = f"tace.models.{cls_name}"
    assert reference.readout_fn.model_config["_target_"] == canonical
    path = tmp_path / "model.pt"
    export_tace(reference, path.with_suffix(""))
    saved = torch.load(path, weights_only=False)
    if basis == "spherical":
        saved["cfg"].pop("_target_")
    monkeypatch.setenv("TACE_EXECUTION", "compile" if compiled else "eager")
    saved["cfg"]["compile_backend"] = "aot_eager"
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
        torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=1e-10)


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
        "tensor_glu_readouts",
        "uv_o2_mag",
        "uv_o2_mag_non_soc",
        "w6j_cgtp",
        "bilinear",
        "correlation3",
        "nl_cgtp",
        "normalization",
    ],
)
@pytest.mark.parametrize("fused", [False, True])
def test_native_cartesian_model(
    double_precision, monkeypatch, tmp_path, interaction, fused
):
    from tace.checkpoint import convert_basis

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        cutoff=4.0,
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
        "normalization",
        "nl_cgtp",
    ):
        config["atomic_basis"]["type"] = "cgtp"
    if interaction == "nl_cgtp":
        config["product_basis"].update(
            type="nl_cgtp" if fused else ["nl_cgtp"] * 2,
            correlation=3,
            num_hidden_channel=[4, 2],
        )
        config["resnet"]["type"] = "BAB"
    if interaction in (
        "nl_cgtp",
        "uv_o2",
        "uu_o2",
        "uv_o2_mag",
        "w6j_cgtp",
        "so2",
        "co3",
        "o2_cgtp",
        "correlation3",
    ):
        config["atomic_basis"]["num_hidden_channel"] = [2, 4]
    if interaction == "correlation3":
        config["product_basis"]["num_hidden_channel"] = 2
    if interaction == "normalization":
        config["layer_norm"].update(
            pre_norm_type="merge_layer_norm",
            final_norm_type="merge_rms_norm",
            eps=0.125,
            use_first_pre_norm=True,
        )
    if interaction in ("bilinear", "correlation3"):
        config["atomic_basis"]["type"] = "cgtp"
        if interaction == "correlation3":
            config["product_basis"]["correlation"] = 3
        else:
            config["product_basis"]["nonlinear"] = "bilinear_gate"
    if "mag" in interaction:
        config["atomic_basis"]["type"] = "uv_o2_mag"
        config["fidelity"]["magnetic_scale"] = 3.0
        config["angular_basis"].update(
            magnetic_Lmax=1, use_spin_orbit_coupling=interaction != "uv_o2_mag_non_soc"
        )
        config["target_property"].append("noncollinear_magnetic_forces")
    if interaction == "so2":
        config["parity"] = False
        config["lmax"] = config["Lmax"]
        config["atomic_basis"].update(type=["cgtp", "so2"], num_head=1)
        config["resnet"]["linear_type"] = "identity"
    if interaction in ("hessian", "hessian_o2"):
        config["atomic_basis"]["type"] = "cgtp"
        config["target_property"].append("direct_hessian")
        if interaction == "hessian_o2":
            config["special"]["direct_hessian"]["interaction_type"] = "o2"
    if interaction in ("tensor_readouts", "tensor_glu_readouts"):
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
        if interaction == "tensor_glu_readouts":
            config["readout_emlp"].update(type="glu", hidden=[4, 3])
    if interaction == "uu_o2":
        config["atomic_basis"].update(edge_nonlinear=None)
    config["radial_basis"]["hidden"] = [4]
    config["radial_basis"]["apply_cutoff"] = False
    config["scale_shift"]["enable"] = False
    reference = TensorModel(SphericalTACE(**config)).to(DEVICE).train()
    if fused:
        monkeypatch.setenv("TACE_USE_EQX", "1")
    module = convert_basis(reference)
    if interaction == "nl_cgtp":
        from tace.models.cartesian.product import NonlinearIctdACE

        rep = reference.readout_fn.representation
        for block, width in zip(rep.interactions, (2, 4)):
            assert all(mul == width for mul, _ in block.linear_up.irreps_out)
            assert all(mul == width for mul, _ in block.rejector.irreps_out)
            assert all(mul == 3 for mul, _ in block.irreps_out)
        assert [p.num_hidden_channel for p in rep.products] == [4, 2]
        assert all(
            isinstance(block, NonlinearIctdACE)
            for block in module.readout_fn.representation.products
        )
        assert module.readout_fn.model_config["product_basis"]["type"] == (
            "nonlinear_ictd" if fused else ["nonlinear_ictd"] * 2
        )
    if fused:
        for block in module.readout_fn.representation.interactions:
            if interaction == "w6j_cgtp":
                from equivariantx import co3

                assert isinstance(block.rejector.source_product, co3.TensorProduct)
                assert isinstance(block.rejector.target_product, co3.TensorProduct)
            else:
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
    if interaction in ("tensor_readouts", "tensor_glu_readouts"):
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
    export_tace(module, path)
    restored = load_tace(str(path), device=DEVICE, dtype="float64")
    spherical = convert_basis(module, "spherical")
    if interaction == "nl_cgtp":
        expected_type = "nl_cgtp" if fused else ["nl_cgtp"] * 2
        assert (
            spherical.readout_fn.model_config["product_basis"]["type"] == expected_type
        )
        assert (
            reference.readout_fn.model_config["product_basis"]["type"] == expected_type
        )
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
        fidelity=[{"name": "first"}, {"name": "second"}],
        target_property=["energy", "forces", "stress"],
    )
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["hidden"] = [4]
    config["scale_shift"].update(scale_type=None, all_atoms=True)
    config["short_range"]["zbl"]["enable"] = True
    config["short_range"]["attenuation"]["enable"] = True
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
            keyspec=KeySpecification(),
            target_property=model.get_target_property(),
            embedding_property=[],
            training=False,
            neighborlist_backend="ase",
        )
        for atoms in structures
    ]
    return GraphBatch.from_graphs(graphs).to(next(model.parameters()).device).copy()


def save_checkpoint(model, path):
    torch.save(
        {
            "state_dict": {
                "model." + key: value for key, value in model.state_dict().items()
            },
            "hyper_parameters": {
                "cfg": {
                    "model": {"config": model.readout_fn.model_config},
                    "loss": {
                        "terms": [
                            {"type": f"mse_{p}"} for p in model.get_target_property()
                        ]
                    },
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


@pytest.mark.parametrize("suffix", [".pt", ".ckpt"])
def test_saved_model_options(precision_model, tmp_path, suffix):
    path = tmp_path / ("model" + suffix)
    save = save_checkpoint if suffix == ".ckpt" else export_tace
    cfg = precision_model.readout_fn.model_config
    cfg["obsolete"] = {"key": True}
    cfg["atomic_basis"]["obsolete"] = True
    cfg["fidelity"][1]["obsolete"] = True
    del cfg["edge_update"], cfg["target_property"], cfg["embedding_property"]
    save(precision_model, str(path))
    device = next(precision_model.parameters()).device
    loaded = load_tace(path, device=device).eval()
    restored = loaded.readout_fn.model_config
    assert "obsolete" not in restored
    assert "obsolete" not in restored["atomic_basis"]
    assert "obsolete" not in restored["fidelity"][1]
    assert restored["edge_update"] == DEFAULT_MODEL_CONFIG["edge_update"]
    assert restored["fidelity"][1]["name"] == "second"
    data = model_batch(precision_model)
    actual, expected = loaded(dict(data)), precision_model(dict(data))
    for key in ("energy", "forces", "stress"):
        assert_same_prediction(
            actual[key], expected[key], key, loaded.get_model_dtype()
        )
    cfg["atomic_basis"]["num_hidden_channel"] = 0
    save(precision_model, str(path))
    with pytest.raises(RuntimeError, match="atomic_basis.num_hidden_channel"):
        load_tace(path, device=device)


def test_expert_product_requires_saved_weights(monkeypatch, tmp_path):
    from tace.models.spherical.tece_rra import BilinearACE, BilinearMoEACE

    cfg = make_model("so2").readout_fn.model_config
    args = (cfg, cfg["statistics"], cfg["target_property"], [])
    shared = {
        "readout_fn.representation.products.0.shared_coefs.0.weight": torch.empty(0)
    }
    with pytest.raises(RuntimeError, match="TECE-RRA architecture"):
        create_model(*args, state_dict=shared)
    monkeypatch.setattr(BilinearMoEACE, "matches_stack", lambda *args: True)
    fresh = create_model(*args)
    assert type(fresh.readout_fn.representation.products[0]) is BilinearACE
    expert = create_model(*args, state_dict=shared)
    path = tmp_path / "renamed.pt"
    export_tace(expert, path)
    loaded = load_tace(path, device="cpu")
    assert type(loaded.readout_fn.representation.products[0]) is BilinearMoEACE
    assert "_tece_rra" not in loaded.readout_fn.model_config


@pytest.mark.parametrize("native_eqx", [False, True])
def test_tace_execution_callback_ordinary_fit_and_native_load(
    precision_model, tmp_path, monkeypatch, native_eqx
):
    """Exercise real E/F/S training, EMA evaluation and native checkpoint loading."""
    import lightning as L
    from torch.utils.data import DataLoader

    from tace.lightning.callbacks import EMACallback
    from tace.lightning.execution import ExecutionCallback

    monkeypatch.setenv("TACE_USE_EQX", str(int(native_eqx)))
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
            "_target_": "tace.training.loss.UncertaintyLoss",
            "terms": [
                {"type": "mse_per_atom_energy", "weight": 0.2},
                {"type": "mse_forces", "weight": 1.5},
                {"type": "mse_stress", "weight": 0.3},
            ],
        },
    )
    wrapped = LightningWrapperModel(cfg, model, props, [], model.readout_fn.statistics)
    ema = EMACallback(decay=0.5, use_num_updates=False)
    path = tmp_path / "regional.ckpt"
    names = list(dict(model.named_parameters()))

    class Audit(L.Callback):
        def on_fit_start(self, trainer, mod):
            if native_eqx:
                assert mod.model is model
            else:
                assert mod.model is not model
                assert mod.model.readout_fn.representation._tace_execution_regional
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
        callbacks=[ExecutionCallback(), ema, Audit()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=1,
        default_root_dir=tmp_path,
    )
    from tace.execution.compile import CompileTensorModel
    from tace.lightning.strategy import SimpleDDPStrategy

    if device.type == "cpu":
        with pytest.raises(RuntimeError, match="requires an NVIDIA CUDA device"):
            ExecutionCallback().setup(trainer, wrapped, "fit")
        return
    simple = Mock(
        strategy=SimpleDDPStrategy(parallel_devices=[device]),
        precision_plugin=trainer.precision_plugin,
    )
    deferred = ExecutionCallback()
    with pytest.raises(ValueError, match="single-device CUDA"):
        ExecutionCallback(replay_bucket=[24, 700]).setup(simple, wrapped, "fit")
    from lightning.pytorch.strategies import DDPStrategy

    gpu = [torch.device("cuda:0"), torch.device("cuda:1")]
    ddp = Mock(
        strategy=DDPStrategy(parallel_devices=gpu),
        precision_plugin=trainer.precision_plugin,
    )
    replay = ExecutionCallback(replay_bucket=[24, 700])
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
    if native_eqx:
        assert wrapped.model is model and deferred._source is None
    else:
        assert wrapped.model is not model and deferred._source is model
    deferred.teardown(simple, wrapped, "fit")
    assert wrapped.model is model

    with pytest.raises(ValueError, match="backend must be"):
        ExecutionCallback("typo").setup(trainer, wrapped, "fit")
    with pytest.raises(ValueError, match="without AMP"):
        ExecutionCallback().setup(
            Mock(strategy=trainer.strategy, precision_plugin=object()), wrapped, "fit"
        )
    wrapped.model = CompileTensorModel(model.readout_fn)
    with pytest.raises(ValueError, match="requires an eager LightningWrapperModel"):
        ExecutionCallback().setup(trainer, wrapped, "fit")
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
                assert (mod.model is model) == native_eqx
                raise RuntimeError("intentional interrupted fit")

        callback = ExecutionCallback()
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
        export_tace(precision_model, path)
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
@pytest.mark.parametrize("format", ["pt", "ckpt", "module"])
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
        export_tace(source, path)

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
    loaded = load_checkpoint(path, map_location=device, dtype=dtype)
    expected_dtype = dtype or precision_model.get_model_dtype()
    assert loaded.get_model_dtype() == expected_dtype
    assert torch.get_default_dtype() == default_dtype
    assert_model_precision(loaded, expected_dtype)


def test_checkpoint_ema_weight_layout(precision_model, tmp_path):
    from tace.training.ema import ExponentialMovingAverage

    model = precision_model
    ema = ExponentialMovingAverage(model.parameters(), decay=0.99)
    for index, value in enumerate(ema.shadow_params):
        value.add_(0.001 * (index + 1))
    expected = dict(zip(dict(model.named_parameters()), ema.shadow_params, strict=True))
    path = tmp_path / "model.ckpt"
    save_checkpoint(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["ema_state_dict"] = ema.state_dict()
    torch.save(checkpoint, path)
    device = next(model.parameters()).device

    loaded = load_tace(path, device=device, use_ema=True)
    assert loaded.readout_fn.model_config["node_embedding"]["type"] == "element"
    actual = dict(loaded.named_parameters())
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)
    buffers = dict(loaded.named_buffers())
    for name, value in model.named_buffers():
        torch.testing.assert_close(buffers[name], value, rtol=0, atol=0, msg=name)

    with torch.no_grad():
        for name, value in model.named_parameters():
            value.copy_(expected[name])
    reference = model(model_batch(model))
    output = loaded(model_batch(loaded))
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(output[key], reference[key])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_loaded_force_training(precision_model, tmp_path, dtype):
    path = tmp_path / "model.pt"
    export_tace(precision_model, path)
    loaded = load_tace(
        path, device=next(precision_model.parameters()).device, dtype=dtype
    ).train()
    output = loaded(model_batch(loaded))
    loss = sum(output[key].square().mean() for key in ("energy", "forces", "stress"))
    loss.backward()
    assert_model_precision(loaded, dtype)
    for parameter in loaded.parameters():
        if parameter.grad is not None:
            assert parameter.grad.dtype == parameter.dtype
            assert torch.isfinite(parameter.grad).all()
    exponents = loaded.readout_fn.representation.attenuation.raw_exponents
    assert exponents.grad is not None and torch.all(exponents.grad != 0)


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
    export_tace(precision_model, path)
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
    for index, (energy, forces) in enumerate(results[:2]):
        reference_energy, reference_forces = results[-1 - index]
        assert energy == reference_energy
        # CUDA FP32 force adjoints accumulate in parallel.
        atol = 1e-11 if device.type == "cuda" and index == 0 else 0
        np.testing.assert_allclose(forces, reference_forces, atol=atol, rtol=0)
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
        keyspec=KeySpecification(),
        target_property=["energy", "forces", "stress"],
        embedding_property=[],
        training=True,
        neighborlist_backend="ase",
    )
    assert all(
        value.dtype == torch.float64
        for value in graph.values()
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
        ("jn", "w6j_cgtp", "element2", False),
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
        radial_schedule(monkeypatch, mode == "1")
        other = make_model(
            interaction, edge_embedding=embedding, mlp_type="mlp_v2", radial=radial
        ).train()
        other.load_state_dict(model.state_dict())
        torch.testing.assert_close(run(other), ref, rtol=1e-8, atol=1e-9)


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


def test_fidelity_elements(monkeypatch, double_precision):
    monkeypatch.setitem(globals(), "DEVICE", torch.device("cpu"))
    monkeypatch.delenv("TACE_ALLOW_UNSUPPORTED_ELEMENTS", raising=False)
    config = deepcopy(make_model().readout_fn.model_config)
    config["fidelity"][1].update(atomic_numbers=[1, 6], atomic_energy={1: -4, 6: -5})
    model = TensorModel(SphericalTACE(**config)).eval()
    head = model.readout_fn
    assert head.atomic_energy_layer.atomic_energy[1].tolist() == [-4, -5, 0]
    assert head.scale_shift.scale[1].tolist() == [2, 1.5, 1]
    assert head.scale_shift.shift[1].tolist() == [0.3, 0.4, 0]
    assert torch.isfinite(evaluate(model, fidelity=0)["energy"]).all()
    selected = select_elements(model, [1, 8])
    assert selected.readout_fn.fidelity[1]["atomic_numbers"] == [1]
    assert selected.readout_fn.element_mask[1].tolist() == [True, False]
    with pytest.raises(RuntimeError, match="selected fidelity"):
        evaluate(model, fidelity=1)
    monkeypatch.setenv("TACE_ALLOW_UNSUPPORTED_ELEMENTS", "1")
    assert torch.isfinite(evaluate(model, fidelity=1)["energy"]).all()
    with pytest.raises(RuntimeError, match="selected fidelity"):
        evaluate(model.train(), fidelity=1)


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


@pytest.mark.parametrize(
    "interaction", ["cgtp", "o2_cgtp", "w6j_cgtp", "co3", "nonlinear_ictd"]
)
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
        radial_schedule(monkeypatch, memory_first == "1")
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
    "interaction,embedding,norm,pre_cutoff,basis,transform",
    [
        ("cgtp", "element2", "cutoff", False, "j0", "Agnesi"),
        ("co3", "element", "density", False, "jn", None),
        ("o2_cgtp", "identity", "avg_num_neighbors", True, "j0", "Soft"),
        ("nonlinear_ictd", "element2", "cutoff", False, "j0", None),
    ],
)
def test_attenuation_final_weights(
    interaction,
    embedding,
    norm,
    pre_cutoff,
    basis,
    transform,
    double_precision,
    monkeypatch,
):
    from tace.models.short_range import Attenuation
    from tace.models.spherical.interaction import O2CgtpInteraction

    monkeypatch.setenv("TACE_USE_EQX", "0")
    options = dict(edge_embedding=embedding, scatter_norm=norm, mlp_type="mlp_v2")
    radial = dict(
        radial_basis=basis,
        apply_cutoff=pre_cutoff,
        bias=True,
        distance_transform=transform,
    )
    reference = make_model(interaction, radial=radial, **options).train()
    rep = reference.readout_fn.representation
    with torch.no_grad():
        for table in rep.edge_embedding.parameters():
            table.normal_(std=0.3)
        for layer in rep.interactions:
            for name, param in layer.edge_info.named_parameters():
                if name.endswith("bias"):
                    param.fill_(0.2)
    attenuation = Attenuation().to(DEVICE)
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
        radial_schedule(monkeypatch, memory_first == "1")
        actual = make_model(
            interaction,
            radial=radial,
            short_range={"attenuation": {"enable": True}},
            **options,
        ).train()
        missing, extra = actual.load_state_dict(reference.state_dict(), strict=False)
        assert (
            not extra
            and len(missing) == 2
            and all(".attenuation." in k for k in missing)
        )
        actual_attenuation = actual.readout_fn.representation.attenuation
        rows = []
        actual_attenuation.register_forward_pre_hook(
            lambda module, args: rows.append(args[0].size(0))
        )
        torch.testing.assert_close(
            result(actual, actual_attenuation.raw_exponents),
            expected,
            rtol=1e-8,
            atol=1e-10,
        )
        assert rows == [3 if actual.uses_reciprocal_weights() else 6]


@pytest.mark.parametrize("interaction", ["uv_o2", "uu_o2", "so2", "uv_o2_mag"])
def test_attenuation_requires_cgtp(interaction, double_precision):
    with pytest.raises(RuntimeError) as error:
        make_model(interaction, short_range={"attenuation": {"enable": True}})
    assert isinstance(error.value.__cause__, ValueError)
    assert f"layer 2 uses '{interaction}'" in str(error.value.__cause__)


@pytest.mark.parametrize(
    "product",
    [
        "nl_cgtp",
        "nonlinear_ictd",
        "asymmetric_contraction",
        "symmetric_contraction",
        "mtp",
        "nl_mtp",
        "gtp",
        "nl_gtp",
    ],
)
@pytest.mark.parametrize("readout_type", ["mlp", "glu"])
def test_nonlinear_product_loading(tmp_path, double_precision, product, readout_type):
    model = make_model(product, readout={"type": readout_type}).train()
    expected = evaluate(model)
    (expected["energy"].square().sum() + expected["forces"].square().sum()).backward()
    for block in model.readout_fn.representation.products:
        assert all(p.grad is not None for p in block.linear_up.parameters())
    path = tmp_path / "model.pt"
    export_tace(model, path)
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
        "tace",
        "mtp",
        "nonlinear_ictd",
    ],
)
@pytest.mark.parametrize("elements", [["O", "H"], [14, 8, 6, 1], ["H", "O", "Si"]])
def test_select_elements(interaction, elements, tmp_path, double_precision):
    model = make_model(interaction)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    selected = select_elements(model, elements)
    path = tmp_path / "selected.pt"
    export_tace(selected, path)
    restored = load_tace(path, device=DEVICE).eval()
    if interaction in ("mace", "tace"):
        expected_type = (
            "symmetric_contraction"
            if interaction == "mace"
            else "asymmetric_contraction"
        )
        assert (
            restored.readout_fn.model_config["product_basis"]["type"] == expected_type
        )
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
    "embedding",
    [
        "periodic_table",
        "element_charge_spin",
        "periodic_table_charge_spin",
    ],
)
def test_node_embedding_element_export(embedding, tmp_path, double_precision):
    model = make_model(node_embedding=embedding)
    selected = select_elements(model, ["H", "O"])
    path = tmp_path / "selected.pt"
    export_tace(selected, path)
    restored = load_tace(path, device=DEVICE, strict=True).eval()
    for fidelity in range(2):
        expected, actual = evaluate(model, fidelity), evaluate(restored, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], expected[key])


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
            name.endswith("node_embedding.element")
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
            weights = module.weight
            targets = original.weight
            if not isinstance(weights, torch.nn.ParameterList):
                weights, targets = (weights,), (targets,)
            for weight, target in zip(weights, targets):
                torch.testing.assert_close(weight[1], target[1], atol=0, rtol=0)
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
    export_tace(selected, path)
    restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
    for fidelity in range(2):
        expected = evaluate(model, fidelity)
        actual = evaluate(restored, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(
                actual[key], expected[key], atol=1e-10, rtol=1e-10
            )


def test_foundation_model_defaults(tmp_path, double_precision):
    model = make_model()
    path = tmp_path / "legacy.pt"
    export_tace(model, path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["cfg"]["max_neighbors"] = 16
    del checkpoint["cfg"]["mlp_type"]
    del checkpoint["cfg"]["radial_basis"]["mlp_norm"]
    del checkpoint["cfg"]["atomic_basis"]["bias"]
    del checkpoint["cfg"]["product_basis"]["bias"]
    del checkpoint["cfg"]["readout_emlp"]["type"]
    torch.save(checkpoint, path)
    restored = load_tace(path, device=DEVICE, dtype=torch.float64).eval()
    assert "max_neighbors" not in restored.readout_fn.model_config
    assert restored.state_dict().keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    for fidelity in range(2):
        actual, expected = evaluate(restored, fidelity), evaluate(model, fidelity)
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


@pytest.mark.parametrize(
    "variant,interaction_bias,product_bias",
    [
        ("tace", False, True),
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
    export_tace(model, path)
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
    export_tace(model, path)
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
            assert_same_prediction(actual[key], reference[key], key, dtype)
            if fidelity == 0 or (field == "atomic_energy" and key != "energy"):
                assert_same_prediction(actual[key], before[fidelity][key], key, dtype)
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
    (tmp_path / "statistics.yaml").write_text(
        "PBE:\n  atomic_energy:\n    H: -1.23456789\n"
    )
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


@pytest.mark.parametrize("parity", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_cartesian_conversion(double_precision, monkeypatch, tmp_path, parity, fused):
    from tace.models.spherical.interaction import O3IctdInteraction

    for name in ("TACE_USE_OEQ", "TACE_USE_CUE", "TACE_USE_EQX"):
        monkeypatch.setenv(name, "0")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        cutoff=4.0,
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
    assert representation.o3_angular_basis is None
    for original, converted in zip(
        reference.readout_fn.representation.products, representation.products
    ):
        assert type(original) is type(converted)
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
    import tace.checkpoint.foundations as downloads
    from tace import export_tace
    from tace.checkpoint import create_model

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(num_layers=1, num_channel=2, Lmax=1, lmax=1, cutoff=4.0)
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
    export_tace(model, path)
    cache = tmp_path / "cache"
    download = Mock(return_value=str(path))
    monkeypatch.setattr(downloads, "CACHE_DIR", cache)
    monkeypatch.setattr(downloads, "hf_hub_download", download)
    return path, download


@pytest.mark.parametrize("name", tace_foundations.list_models())
def test_foundation_name_resolution(foundation_model, name):
    from concurrent.futures import ThreadPoolExecutor

    source, download = foundation_model
    assert name in tace_foundations
    assert "unknown" not in tace_foundations
    download.assert_not_called()
    with ThreadPoolExecutor(2) as pool:
        path, other = pool.map(resolve_model_path, [name, name])
    assert path == other
    filename = name.replace("OMat24-L", "OMAT24-L") + ".pt"
    assert path.name == filename
    assert path.read_bytes() == source.read_bytes()
    assert resolve_model_path(Path(name)) == path
    assert resolve_model_path(path) == path
    download.assert_called_once_with(
        repo_id="xvzemin/tace-foundations",
        filename=filename,
        revision="main",
        cache_dir=path.parent,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_load_foundation_matches_file(foundation_model, dtype):
    from tace import load_tace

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
        keyspec=KeySpecification(),
        target_property=["energy", "forces"],
        embedding_property=[],
        training=False,
        neighborlist_backend="ase",
    )
    data = GraphBatch.from_graphs([graph]).to(device).copy()
    results = [model(deepcopy(data)) for model in (reference, module)]
    for key in ("energy", "forces"):
        torch.testing.assert_close(results[0][key], results[1][key])
    assert load_tace(module, device=device, target_property=["energy"]) is module
    assert module.get_target_property() == ["energy"]
    download.assert_called_once()


@pytest.mark.parametrize("suffix", [".pt", ".PT", ".ckpt", ".pt2"])
def test_local_model_dispatch(foundation_model, tmp_path, monkeypatch, suffix):
    import tace.execution.compile as compile_model
    from tace import load_tace

    source, download = foundation_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = load_tace(source, device=device)
    path = tmp_path / ("TACE-OAM-7M" + suffix)
    checkpoint = Mock(return_value=reference)
    aoti = Mock(return_value=reference)
    monkeypatch.setattr("tace.checkpoint.io.load_checkpoint", checkpoint)
    monkeypatch.setattr(compile_model, "load_aotinductor", aoti)
    if suffix.lower() == ".pt":
        path.write_bytes(source.read_bytes())
    expected_dtype = reference.get_model_dtype()
    overrides = {}
    if suffix == ".pt2":
        monkeypatch.setenv("TACE_USE_TF32", "0")
        overrides = dict(
            matmul="tf32",
            dtype="float64" if expected_dtype == torch.float32 else "float32",
        )
    module = load_tace(path, device=device, use_ema=False, **overrides)
    assert module.get_model_dtype() == expected_dtype
    assert checkpoint.call_count == (suffix == ".ckpt")
    assert aoti.call_count == (suffix == ".pt2")
    if suffix == ".ckpt":
        checkpoint.assert_called_once_with(
            path,
            map_location=device,
            strict=True,
            use_ema=False,
            dtype=None,
            execution="auto",
        )
    elif suffix == ".pt2":
        aoti.assert_called_once_with(path, device)
    download.assert_not_called()


def test_full_model_keeps_exported_precision(foundation_model, tmp_path, monkeypatch):
    from tace.scripts import export_eval

    path = tmp_path / "full.pt"
    source, _ = foundation_model
    monkeypatch.setenv("TACE_USE_TF32", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tace-export-eval",
            "-m",
            str(source),
            "--backend",
            "full_model",
            "--dtype",
            "float32",
            "-o",
            str(path),
        ],
    )
    export_eval.main()
    monkeypatch.setenv("TACE_USE_TF32", "0")
    model = load_tace(path, dtype=torch.float64, matmul="tf32")
    assert model.get_model_dtype() == torch.float32
    assert model.export_tf32
    assert load_tace(model, dtype="float64", matmul="tf32") is model


def test_unknown_model_does_not_download(foundation_model, tmp_path):
    from tace import load_tace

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


def test_finetune_preview_and_training(foundation_model, monkeypatch, capsys, caplog):
    from tace.scripts import finetune as cli
    from tace.training.finetune import finetune, load_finetune_config
    from tace.utils.logger import log_parameters

    path, _ = foundation_model
    monkeypatch.chdir(path.parent)
    args = ["tace-finetune", "-m", str(path)]
    config = path.parent / "finetune_config.yaml"
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    preview = capsys.readouterr().out
    assert "type: full" in preview
    assert "Trainable parameters:" in preview
    assert not config.exists()

    monkeypatch.setattr(sys, "argv", [*args, "--type", "lora"])
    cli.main()
    assert "type: lora" in config.read_text(encoding="utf-8")
    assert "Trainable parameters:" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", args)
    config.write_text("type: lora\nrank: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        cli.main()
    config.write_text("type: lora\nrank: 1\n", encoding="utf-8")
    cli.main()
    preview = capsys.readouterr().out
    assert "rank: 1" in preview
    plan, _ = load_finetune_config(path.parent)
    model = finetune({"finetune_from_model": str(path), "finetune": plan})
    with caplog.at_level("INFO"):
        log_parameters(model)
    report = caplog.messages[-1].split("\n", 1)[1]
    assert "representation.interactions.0" in report
    assert "Trainable parameters:" in report
    assert report in preview


def test_mixed_finetune_freeze_and_merge(precision_model, tmp_path):
    from equivariantx.nn import DoRAFT, LoRAFT
    from tace.training.finetune import apply_finetune, merge_finetune

    model = precision_model
    sample = model_batch(model)
    original = {k: p.detach().clone() for k, p in model.named_parameters()}
    before = model(dict(sample))
    config = {
        "rules": [
            {"target": "interaction", "type": "freeze", "layers": [0]},
            {"target": "product", "type": "freeze", "parameters": ["*.magnitude"]},
            {"target": "interaction", "type": "lora", "rank": 1},
            {"target": "product", "type": "dora", "rank": 1},
            {"target": "readout", "type": "full"},
        ]
    }
    apply_finetune(model, config)
    rep = model.readout_fn.representation
    assert not any(p.requires_grad for p in rep.interactions[0].parameters())
    assert not any(isinstance(m, LoRAFT) for m in rep.interactions[0].modules())
    assert any(type(m) is LoRAFT for m in rep.interactions[1].modules())
    adapters = [m for m in rep.products.modules() if isinstance(m, DoRAFT)]
    assert adapters and all(not m.magnitude.requires_grad for m in adapters)
    assert all(p.requires_grad for p in model.readout_fn.energy_readouts.parameters())
    out = model.train()(dict(sample))
    for key in model.get_target_property():
        torch.testing.assert_close(out[key], before[key], atol=2e-5, rtol=2e-5)
    params = [p for p in model.parameters() if p.requires_grad]
    loss = sum(out[key].square().mean() for key in model.get_target_property())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    torch.optim.AdamW(params, lr=1e-3).step()
    path = tmp_path / "mixed.pt"
    export_tace(model, path)
    restored = load_tace(path, device=DEVICE, strict=True)
    assert restored.finetune_config == config
    apply_finetune(restored, config)
    expected = model.eval()(dict(sample))
    merged = merge_finetune(restored).eval()
    actual = merged(dict(sample))
    assert set(dict(merged.named_parameters())) == set(original)
    for name, value in merged.named_parameters():
        if ".interactions.0." in name:
            assert torch.equal(value, original[name])
    for key in model.get_target_property():
        torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5)


def test_foundation_ase_and_finetune(foundation_model):
    from ase import Atoms

    from tace.interface.ase import TACEAseCalc
    from tace.training.finetune import finetune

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
        {"finetune_from_model": "TACE-OAM-7M", "dtype": {"model": "float64"}}
    )
    assert model.training
    assert model.get_model_dtype() == torch.float64
    assert model.finetune_config == {"rules": [{"target": "*", "type": "full"}]}
    assert not any("ft_adapters" in name for name, _ in model.named_parameters())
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

    path = tmp_path / "model.pt"
    load, convert, export = Mock(), Mock(), Mock()
    monkeypatch.setattr(script, "load_tace", load)
    monkeypatch.setattr(script, "convert_cgtp", convert)
    monkeypatch.setattr(script, "export_tace", export)
    monkeypatch.setattr(sys, "argv", ["tace-convert-cgtp", "-m", str(path), *arguments])
    script.main()
    load.assert_called_once_with(
        str(path), device=device, dtype=dtype, execution="eager"
    )
    convert.assert_called_once_with(load.return_value, "auto")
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
    ("interaction", "Lmax", "lmax"),
    [
        ("o2_cgtp", 2, 2),
        ("w6j_cgtp", 2, 2),
        (["cgtp", "w6j_cgtp"], 2, 3),
        (["cgtp", "o2_cgtp"], 2, 2),
        ("o2_cgtp", 4, 2),
        ("o2_cgtp", 1, 3),
    ],
)
def test_equivalent_cgtp_model_matches_energy_forces_stress_and_training(
    double_precision,
    monkeypatch,
    tmp_path,
    interaction,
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
    if isinstance(interaction, str) and interaction in ("o2_cgtp", "w6j_cgtp"):
        assert not representation.use_o3_angular_basis
        assert not representation.use_local_frame

        def no_alignment(*args):
            raise AssertionError("CGTP should not construct an alignment frame")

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
    if interaction == "w6j_cgtp":
        # A pair of periodic self images and a wrapped atom in the second graph.
        data["lattice"] *= 0.4
        data["edge_index"] = torch.cat(
            (data["edge_index"], torch.tensor([[0, 0], [0, 0]])), dim=1
        )
        data["edge_shifts"] = torch.cat(
            (data["edge_shifts"], torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))
        )
        data["positions"][4] += data["lattice"][1, 1]
        data["edge_shifts"][6:8, 1] = torch.tensor([-1.0, 1.0])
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
        from tace.checkpoint import convert_cgtp

        converted = convert_cgtp(module)
        assert converted.readout_fn.model_config["atomic_basis"]["type"] == [
            "o2_cgtp",
            "cgtp",
        ]
        output = converted({key: value.clone() for key, value in data.items()})
        for key in ("energy", "forces", "stress", "virials"):
            torch.testing.assert_close(output[key], expected[key], atol=2e-9, rtol=2e-8)

    if isinstance(interaction, str) and Lmax == lmax == 2:
        from tace.execution.compile.compile import trace_to_fx
        from tace.execution.compile.wrapper import (
            CompileTensorModel,
            FlatTorchModel,
        )

        compiled_model = CompileTensorModel(module.readout_fn).eval()
        prepared = compiled_model.prepare_property_data(data)
        input_keys = compiled_model._input_keys(prepared)
        output_keys = compiled_model._output_keys()
        flat_model = FlatTorchModel(compiled_model, input_keys, output_keys)
        inputs = tuple(prepared[key] for key in input_keys)
        traced = trace_to_fx(flat_model, inputs)
        for key, output in zip(output_keys, traced(*inputs)):
            torch.testing.assert_close(output, actual[key], atol=2e-9, rtol=2e-8)

    if isinstance(interaction, str) and Lmax == lmax == 2:
        from tace import export_tace, load_tace
        from tace.checkpoint import convert_cgtp

        implementation = "w6j_cgtp" if interaction == "w6j_cgtp" else "auto"

        reference.eval()
        next(reference.parameters()).requires_grad_(False)
        reference.retain_graph = True
        converted = convert_cgtp(reference, implementation)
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
        path = str(tmp_path / f"{interaction}.pt")
        export_tace(converted, path)
        reloaded = load_tace(path, device="cpu").eval()
        assert reloaded.readout_fn.model_config["atomic_basis"]["type"] == [
            interaction,
            interaction,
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
        export_tace(reference, path)
        source_bytes = path.read_bytes()
        for kind in (interaction, "cgtp"):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "tace-convert-cgtp",
                    "--implementation",
                    implementation if kind == interaction else "auto",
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


@pytest.mark.parametrize("cutoff", [None, "c2taylor", "c3taylor"])
def test_zbl_physical_prior_model_roundtrip(cutoff, tmp_path, double_precision):
    from tace.models.physical_prior import get_covalent_radii
    from tace.models.spherical.tace import SphericalTACE

    base = make_model(short_range={"attenuation": {"enable": True}})
    config = deepcopy(base.readout_fn.model_config)
    config["special"]["covalent_radii"] = {"type": "pyykko", "scale": 1.1}
    config["short_range"]["zbl"] = dict(
        enable=True,
        trainable=True,
        cutoff_fn=cutoff,
        type="lammps",
    )
    model = TensorModel(SphericalTACE(**config)).to(DEVICE).train()
    head = model.readout_fn
    expected = torch.from_numpy(get_covalent_radii("pyykko", 1.1)).to(DEVICE)
    torch.testing.assert_close(head.zbl.covalent_radii, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        head.representation.attenuation.covalent_radii,
        expected,
        rtol=0,
        atol=0,
    )
    assert head.zbl.a_exp.item() == 0.23
    assert head.zbl.a_prefactor.item() == 0.88534
    assert head.zbl.taylor_order == (0 if cutoff is None else int(cutoff[1]))
    assert not tuple(head.atomic_energy_layer.parameters())
    assert set(head.atomic_energy_layer.state_dict()) == {"atomic_energy"}
    output = evaluate(model)
    loss = sum(output[key].square().sum() for key in ("energy", "forces", "stress"))
    gradients = torch.autograd.grad(loss, tuple(head.zbl.parameters()))
    assert all(g.isfinite().all() for g in gradients)
    path = tmp_path / "prior.pt"
    export_tace(model.eval(), str(path))
    restored = load_tace(path, device=DEVICE, dtype=torch.float64)
    torch.testing.assert_close(
        restored.readout_fn.zbl.decay_rates, head.zbl.decay_rates
    )
    actual = evaluate(restored)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[key], output[key], rtol=1e-10, atol=1e-10)
