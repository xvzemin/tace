"""Learned multipole transport, derivatives and integration with TACE."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from tace.dataset.element import build_element_lookup
from tace.dataset.graph import from_atoms
from tace.dataset.multipole_graph import MultipoleCollater, multipole_graph, pad_levels
from tace.dataset.quantity import KeySpecification
from tace.lightning import create_model, export_tace, load_tace
from tace.models.multipole_tree import multipole_tree
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG

TARGETS = ["energy", "forces", "stress"]


def model_config(**options):
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2, num_channel=4, Lmax=2, lmax=2, cutoff=3.5, target_property=TARGETS
    )
    config["scale_shift"]["enable"] = False
    config["radial_basis"].update(hidden=[4], num_radial_basis=3)
    config["long_range"]["nemora"].update(enable=True, num_channel=4)
    config["long_range"]["nemora"].update(options)
    return config


def make_model(config):
    stats = [dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=3.0)]
    return create_model(config, stats, TARGETS, [])


def structures():
    rng = np.random.default_rng(105)
    cell = np.array([[13, 0, 0], [1, 12, 0], [0, 0.3, 11]])
    return [
        Atoms("H40", positions=rng.random((40, 3)) @ cell, cell=cell, pbc=True),
        Atoms("H5", positions=rng.normal(size=(5, 3)), cell=cell, pbc=False),
        Atoms("H", cell=cell),
    ]


def inputs(frames):
    return Batch.from_data_list(
        [
            from_atoms(
                build_element_lookup([1]),
                atoms,
                3.5,
                None,
                KeySpecification.from_defaults(),
                TARGETS,
                [],
                training=False,
                neighborlist_backend="ase",
            )
            for atoms in frames
        ]
    ).to_dict()


@pytest.mark.parametrize("cartesian", [False, True])
def test_nemora_full_model(cartesian, tmp_path, double_precision):
    config = model_config(layers=[0, 1])
    if cartesian:
        config["_target_"] = "tace.models.CartesianTACE"
    model = make_model(config)
    frames = structures()
    batch = inputs(frames)
    out = model(dict(batch))
    for key in TARGETS:
        assert torch.isfinite(out[key]).all()
    assert out["nemora_energy"].abs().max() > 0
    assert out["nemora_energy"][-1] == 0
    loss = sum(out[key].square().mean() for key in TARGETS)
    loss.backward()
    for name, p in model.readout_fn.representation.nemora.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    model.eval()
    for i, atoms in enumerate(frames):
        single = model(inputs([atoms]))
        for key in TARGETS:
            selection = batch["batch"] == i if key == "forces" else slice(i, i + 1)
            torch.testing.assert_close(
                single[key], out[key][selection], atol=1e-8, rtol=1e-7
            )
    path = tmp_path / "nemora.pt"
    export_tace(model, str(path))
    loaded = load_tace(path, device="cpu", dtype="float64").eval()
    restored = loaded(dict(batch))
    for key in TARGETS:
        torch.testing.assert_close(restored[key], out[key], atol=1e-8, rtol=1e-7)


def test_tree_directed_partition(double_precision):
    positions = torch.cat((torch.randn(95, 3) * 5, torch.randn(20, 3) + 50))
    tree = multipole_tree(
        positions,
        torch.zeros(len(positions), dtype=torch.long),
        torch.zeros(1, 3, 3),
        None,
        3.0,
    )
    assert len(tree.parents) >= 2
    ancestors = torch.zeros(len(positions), len(tree.batch), dtype=torch.long)
    ancestors[torch.arange(len(positions)), tree.leaves] = 1
    end = len(tree.batch)
    for i in reversed(range(len(tree.parents))):
        parent = tree.parents[i]
        start = end - len(parent)
        base = start - (len(tree.parents[i - 1]) if i else len(tree.cells))
        ancestors.index_add_(1, parent + base, ancestors[:, start:end].clone())
        end = start
    leaf = tree.leaves[:, None] == tree.leaves
    source, target = tree.edges
    pairs = ancestors[:, source] @ ancestors[:, target].T
    assert torch.equal(pairs, (~leaf).long())


@pytest.mark.parametrize("periodic", [False, True])
def test_tree_invariance_and_derivatives(periodic, double_precision):
    model = make_model(model_config()).eval()
    atoms = structures()[0]
    atoms.pbc = periodic
    original = model(inputs([atoms]))
    rotation = np.linalg.qr(np.random.default_rng(33).normal(size=(3, 3)))[0]
    for transform in (rotation, -rotation):
        transformed = atoms[::-1]
        transformed.positions[:] = transformed.positions @ transform + [3.7, 4.0, 1.0]
        transformed.cell = atoms.cell.array @ transform
        transformed.positions[:] = transformed.get_positions(wrap=True)
        result = model(inputs([transformed]))
        torch.testing.assert_close(
            result["energy"], original["energy"], atol=1e-9, rtol=1e-7
        )
        torch.testing.assert_close(
            result["forces"].flip(0),
            original["forces"] @ torch.from_numpy(transform),
            atol=1e-8,
            rtol=1e-7,
        )

    step = 1e-5

    def energy(dx, strain):
        cell = atoms.copy()
        cell.positions[5, 2] += dx
        cell.set_cell(
            cell.cell.array @ np.diag([1 + strain, 1.0, 1.0]), scale_atoms=True
        )
        return model(inputs([cell]))["energy"].item()

    force = (energy(-step, 0) - energy(step, 0)) / (2 * step)
    assert original["forces"][5, 2].item() == pytest.approx(force, abs=1e-7)
    if periodic:
        stress = (energy(0, step) - energy(0, -step)) / (2 * step * atoms.get_volume())
        assert original["stress"][0, 0, 0].item() == pytest.approx(stress, abs=1e-8)


def test_periodic_degeneracy_and_skew_images(double_precision):
    from ase.build import bulk

    crystal = bulk("Fe", cubic=True) * 3
    crystal.numbers[:] = 1
    shifted = crystal[::-1]
    shifted.translate([0.237, -3.2, 1.34])
    shifted.positions[:] = shifted.get_positions(wrap=True)
    model = make_model(model_config()).eval()
    out = model(inputs([crystal, shifted]))
    torch.testing.assert_close(out["energy"][0], out["energy"][1])
    torch.testing.assert_close(out["stress"][0], out["stress"][1])
    torch.testing.assert_close(
        out["forces"], torch.zeros_like(out["forces"]), atol=1e-9, rtol=0
    )

    cell = torch.tensor([[12.0, 0.0, 0.0], [10.0, 5.0, 0.0], [-2.0, 0.0, 11.0]])
    points = torch.rand(42, 3) @ cell
    tree = multipole_tree(
        points, torch.zeros(42, dtype=torch.long), cell[None], None, 2.0
    )
    source, target = tree.edges
    delta = tree.centers[source] - tree.centers[target]
    axis = torch.arange(-4, 5, dtype=points.dtype)
    images = torch.cartesian_prod(axis, axis, axis) @ cell
    expected = (delta[:, None] - images).norm(dim=2).amin(1)
    torch.testing.assert_close(tree.vectors.norm(dim=1), expected)

    # A long orthorhombic cell and a skew cell share no image candidates.
    cells = torch.stack((cell, torch.diag(torch.tensor([5.0, 5.0, 5000.0]))))
    graph = torch.arange(2).repeat_interleave(len(points))
    mixed = multipole_tree(torch.cat((points, points)), graph, cells, None, 2.0)
    first = mixed.batch[mixed.edges[0]] == 0
    torch.testing.assert_close(mixed.vectors[first], tree.vectors)


def test_separated_fragments(double_precision):
    model = make_model(model_config()).eval()
    fragments = Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [18, 0, 0], [19, 0, 0]])
    batch = inputs([fragments])
    assert batch["edge_index"].size(1) == 4
    out = model(batch)
    force = out["forces"][:2].sum(0)
    assert force[0].abs() > 1e-12
    torch.testing.assert_close(force, -out["forces"][2:].sum(0))
    layer = model.readout_fn.representation.nemora["0"]
    model.train()
    model(inputs([fragments]))["energy"].sum().backward()
    for op in (layer.p2m, layer.m2m, layer.m2l, layer.l2l, layer.l2p):
        assert op.path_weight.grad.norm() > 0
    atoms = Atoms("H2", positions=[[0, 0, 0], [20, 0, 0]])
    disconnected = inputs([atoms])
    assert not disconnected["edge_index"].numel()
    result = model.eval()(disconnected)
    assert result["forces"][0, 0].abs() > 1e-12
    torch.testing.assert_close(result["forces"][0], -result["forces"][1])


def test_nemora_contract():
    from tace.execution.compile.wrapper import CompileTensorModel
    from tace.models.spherical.default import check_model_config

    for layers in ([], [0, 0], [-1], [2]):
        with pytest.raises(ValueError, match="nemora.layers"):
            check_model_config(model_config(layers=layers))
    config = model_config()
    config["long_range"]["les"]["enable"] = True
    with pytest.raises(ValueError, match="either"):
        check_model_config(config)
    model = make_model(model_config(Lmax=0, correlation=1))
    CompileTensorModel._validate_compile_properties(model.readout_fn)
    with pytest.raises(ValueError, match="ML-IAP"):
        model._set_lammps_mliap(True)
    with pytest.raises(ValueError, match="short-range edges"):
        model.reset_target_property(["energy", "edge_forces"])
    with pytest.raises(ValueError, match="fully periodic"):
        multipole_tree(
            torch.zeros(1, 3),
            torch.zeros(1, dtype=torch.long),
            torch.eye(3)[None],
            torch.tensor([[True, True, False]]),
            3.0,
        )


def test_nemora_dynamic_topology(double_precision):
    from tace.execution.compile.wrapper import FlatTorchModel, as_compile_tensor_model
    from tace.execution.training.buckets import (
        UnsupportedReplayBatch,
        pack_multipole_graph,
    )

    model = make_model(model_config()).train()
    frames = structures()
    batch = inputs(frames)
    sample = Batch(**batch)
    tables = MultipoleCollater(lambda _: sample)(frames).to_dict()
    assert all(
        not v.is_floating_point() for k, v in tables.items() if k.startswith("fmm_")
    )
    pad_levels(tables, 3)
    adapter = as_compile_tensor_model(model)
    prepared = model.prepare_property_data(tables)
    keys = adapter._input_keys(prepared)
    assert "fmm_atoms" in keys and "fmm_level_2" in keys
    with pytest.raises(ValueError, match="exported depth"):
        pad_levels(dict(tables), 1)

    def evaluate(data):
        result = model(data)
        loss = sum(result[key].square().mean() for key in TARGETS)
        return [result[key] for key in TARGETS], torch.autograd.grad(
            loss, tuple(model.parameters())
        )

    reference = evaluate(batch)
    flat = FlatTorchModel(adapter, keys, TARGETS)
    compiled_inputs = [prepared[k].clone() for k in keys]
    torch.testing.assert_close(
        list(flat(*compiled_inputs)), reference[0], atol=1e-9, rtol=1e-7
    )
    torch.testing.assert_close(evaluate(tables), reference, atol=1e-9, rtol=1e-7)
    packed = inputs(frames + [frames[-1]])
    pack_multipole_graph(batch, packed)
    out = model(packed)
    for key, ref in zip(TARGETS, reference[0]):
        torch.testing.assert_close(out[key][: len(ref)], ref, atol=1e-9, rtol=1e-7)
    with pytest.raises(UnsupportedReplayBatch):
        pack_multipole_graph(batch, dict(packed), template={})
    small = inputs([frames[-1]])
    tree = multipole_graph(
        small["positions"], small["batch"], small["lattice"], small["pbc"], 3
    )
    assert tree["fmm_pairs"].shape == (2, 5)
    torch.testing.assert_close(
        evaluate(dict(small, **tree)), evaluate(small), atol=1e-9, rtol=1e-7
    )
