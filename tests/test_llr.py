"""Latent long-range interactions, multipole transport and derivatives."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from tace.dataset.element import build_element_lookup
from tace.dataset.graph import from_atoms
from tace.dataset.quantity import KeySpecification
from tace.lightning import create_model, export_tace, load_tace
from tace.models.multipole import (
    LatentLongRange,
    MultipoleCollater,
    MultipoleInteraction,
    multipole_graph,
    multipole_tree,
    reciprocal_contract,
)
from tace.models.radial import (
    C2PolynomialCutoff,
    C3PolynomialCutoff,
    CosineCutoff,
    MollifierCutoff,
)
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG

TARGETS = ["energy", "forces", "stress"]


def model_config(**options):
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=2, num_channel=4, Lmax=2, lmax=2, cutoff=3.5, target_property=TARGETS
    )
    config["scale_shift"]["enable"] = False
    config["radial_basis"].update(hidden=[4], num_radial_basis=3)
    config["long_range"]["llr"].update(enable=True, num_channel=4)
    config["long_range"]["llr"].update(options)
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


@pytest.mark.parametrize("powers", [[1], [6], [1, 6]])
def test_llr_full_model(powers, tmp_path, double_precision):
    config = model_config(layers=[0, 1], powers=powers)
    model = make_model(config)
    frames = structures()
    batch = inputs(frames)
    out = model(dict(batch))
    for key in TARGETS:
        assert torch.isfinite(out[key]).all()
    assert out["llr_energy"].abs().max() > 0
    assert out["llr_energy"][-1] == 0
    loss = sum(out[key].square().mean() for key in TARGETS)
    loss.backward()
    for name, p in model.readout_fn.representation.llr.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    model.eval()
    for i, atoms in enumerate(frames):
        single = model(inputs([atoms]))
        for key in TARGETS:
            selection = batch["batch"] == i if key == "forces" else slice(i, i + 1)
            torch.testing.assert_close(
                single[key], out[key][selection], atol=1e-8, rtol=1e-7
            )
    path = tmp_path / "llr.pt"
    export_tace(model, str(path))
    loaded = load_tace(path, device="cpu", dtype="float64").eval()
    restored = loaded(dict(batch))
    for key in TARGETS:
        torch.testing.assert_close(restored[key], out[key], atol=1e-8, rtol=1e-7)


def test_support_partition(double_precision):
    positions = torch.cat((torch.randn(95, 3) * 5, torch.randn(20, 3) + 50))
    tree = multipole_tree(
        positions,
        torch.zeros(len(positions), dtype=torch.long),
        torch.zeros(1, 3, 3),
        None,
        3.0,
    )
    node, leaf_cluster = tree.node_leaf_cluster_edge_index
    total = torch.zeros(len(positions)).index_add(
        0, node, tree.node_leaf_cluster_edge_weight
    )
    torch.testing.assert_close(total, torch.ones_like(total))
    assert (node != leaf_cluster).any() and (
        tree.node_leaf_cluster_edge_weight >= 0
    ).all()
    assert tree.node_leaf_cluster_edge_vector.norm(dim=1).max() <= 1.5
    torch.testing.assert_close(
        tree.node_leaf_cluster_edge_vector, positions[node] - positions[leaf_cluster]
    )


@pytest.mark.parametrize(
    "name, radius, envelope, distance",
    [
        (None, None, C3PolynomialCutoff(1.75, 4), 1.0),
        ("c3poly", None, C3PolynomialCutoff(1.75, 4), 1.0),
        ("c2poly", 1.5, C2PolynomialCutoff(1.5, 4), 1.0),
        ("mollifier", 3.5, MollifierCutoff(3.5), 2.0),
        ("cosine", 5.0, CosineCutoff(5.0), 4.0),
    ],
)
def test_cluster_cutoff(name, radius, envelope, distance, double_precision):
    config = model_config(cutoff_fn=name, cluster_cutoff=radius)
    config["radial_basis"].update(cutoff_fn="c3poly", polynomial_cutoff=4)
    llr = make_model(config).readout_fn.representation.llr
    assert llr.cluster_cutoff == float(envelope.cutoff)
    pair = Atoms("H2", positions=[[0, 0, 0], [distance, 0, 0]], cell=[12] * 3, pbc=True)
    data = inputs([pair])
    data["positions"].requires_grad_()
    data.update(llr.graph(data))
    tree = llr.tree(data, data["lattice"])
    node, cluster = tree.node_leaf_cluster_edge_index
    weight = tree.node_leaf_cluster_edge_weight[node != cluster]
    raw = envelope(torch.tensor(distance))
    torch.testing.assert_close(weight, (raw / (1 + raw)).expand(2))
    grad = torch.autograd.grad(weight.sum(), data["positions"], create_graph=True)[0]
    assert torch.isfinite(
        torch.autograd.grad(grad.square().sum(), data["positions"])[0]
    ).all()
    assert tree.leaf_cluster_leaf_cluster_edge_index.size(1) == (
        2 if distance < 3.5 else 0
    )
    assert torch.equal(data["fmm_modes"], multipole_graph(data, 3.5)["fmm_modes"])


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("powers", [[1], [1, 6, 8]])
def test_tree_invariance_and_derivatives(periodic, powers, double_precision):
    model = make_model(model_config(powers=powers)).eval()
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
    source, target = tree.leaf_cluster_leaf_cluster_edge_index
    delta = points[source] - points[target]
    axis = torch.arange(-4, 5, dtype=points.dtype)
    images = torch.cartesian_prod(axis, axis, axis) @ cell
    expected = (delta[:, None] - images).norm(dim=2).amin(1)
    torch.testing.assert_close(
        tree.leaf_cluster_leaf_cluster_edge_vector.norm(dim=1), expected
    )

    # A long orthorhombic cell and a skew cell share no image candidates.
    cells = torch.stack((cell, torch.diag(torch.tensor([5.0, 5.0, 5000.0]))))
    graph = torch.arange(2).repeat_interleave(len(points))
    mixed = multipole_tree(torch.cat((points, points)), graph, cells, None, 2.0)
    leaf_cluster_index, root_cluster_index = mixed.leaf_cluster_root_cluster_edge_index
    torch.testing.assert_close(root_cluster_index, mixed.node_batch[leaf_cluster_index])
    source_leaf_cluster, target_leaf_cluster = (
        mixed.leaf_cluster_leaf_cluster_edge_index
    )
    torch.testing.assert_close(
        root_cluster_index[source_leaf_cluster], root_cluster_index[target_leaf_cluster]
    )
    first = root_cluster_index[source_leaf_cluster] == 0
    torch.testing.assert_close(
        mixed.leaf_cluster_leaf_cluster_edge_vector[first],
        tree.leaf_cluster_leaf_cluster_edge_vector,
    )


def test_periodic_cell_representations(double_precision):
    model = make_model(model_config(powers=[6, 1, 8])).eval()
    frame = Atoms(
        "H3",
        positions=[[0.1, 0.7, 0.1], [2.6, 1.1, 2.0], [4.6, 5.5, 0.9]],
        cell=[[7.1, 0.1, 0.0], [0.0, 6.9, 0.2], [-0.7, 0.4, 8.0]],
        pbc=True,
    )
    other = frame.copy()
    other.set_cell(np.array([[1, 2, 0], [0, 1, 0], [0, 0, -1]]) @ frame.cell.array)
    other.wrap()
    frames = [frame, other, frame.repeat((2, 2, 1))]
    output = model(inputs(frames))
    for key in ("energy", "stress"):
        values = output[key]
        torch.testing.assert_close(values[1], values[0], atol=1e-10, rtol=1e-9)
        ratio = 4 if key == "energy" else 1
        torch.testing.assert_close(values[2], values[0] * ratio, atol=1e-10, rtol=1e-9)
    for key in ("forces", "llr_energy"):
        values = output[key].reshape(6, 3, -1)
        torch.testing.assert_close(
            values, values[:1].expand_as(values), atol=1e-10, rtol=1e-9
        )


def test_multipole_width_and_solid_harmonics(double_precision):
    from e3nn import o3

    from equivariantx.o3 import IrregularSolidHarmonics, RegularSolidHarmonics

    config = model_config(num_channel=None, Lmax=None)
    config["atomic_basis"]["num_hidden_channel"] = 6
    rep = make_model(config).readout_fn.representation
    layer = rep.llr["0"]
    assert layer.irreps.lmax == rep.interactions[0].Lmax == 2
    assert layer.irreps[0].mul == rep.interactions[0].num_hidden_channel == 6
    assert layer.linear_up.irreps_out == layer.linear_down.irreps_in == layer.irreps
    u = torch.randn(11, 3)
    u[0] = 0
    inv = torch.rsqrt(1 + u.square().sum(1, keepdim=True))
    degrees = list(range(5))
    regular = RegularSolidHarmonics(degrees)(u * inv)
    irregular = IrregularSolidHarmonics(degrees, softening=1.0)(u)
    for degree in degrees:
        block = slice(degree**2, (degree + 1) ** 2)
        ref = o3.spherical_harmonics(degree, u * inv, normalize=False)
        torch.testing.assert_close(regular[:, block], ref)
        torch.testing.assert_close(irregular[:, block], ref * inv.pow(degree + 1))


def test_support_derivatives(double_precision):
    # Support boundary, short-range handoff, image tie and reciprocal shell.
    from e3nn import o3

    torch.manual_seed(42)
    layer = LatentLongRange(o3.Irreps("3x0e"), 4.0, 3, 2, 2, 1, powers=[1, 6, 8])
    h = torch.randn(3, 3)

    def derivatives(distance, length, dx):
        x = torch.tensor(dx, requires_grad=True)
        pos = torch.tensor([[0.0, 0.0, 0.0], [distance, 0.0, 0.0], [0.9, 1.2, 0.3]])
        pos = pos + torch.tensor([[0.0], [1.0], [0.0]]) * x
        cell = torch.diag(
            torch.stack((length + x, x.new_tensor(9.0), x.new_tensor(10.0)))
        )
        tree = multipole_tree(
            pos,
            torch.zeros(3, dtype=torch.long),
            cell[None],
            None,
            4.0,
            cluster_cutoff=2.5,
        )
        update, energy = layer(h, tree)
        value = energy.sum() + update.sum()
        (grad,) = torch.autograd.grad(value, x, create_graph=True)
        (second,) = torch.autograd.grad(grad, x)
        return torch.stack((value, grad, second)).detach()

    for r, length in ((0.0, 7.0), (2.5, 7.0), (4.0, 9.0), (3.0, 6.0), (1.3, 8.0)):
        center = derivatives(r, length, 0.0)
        for step in (-1e-7, 1e-7):
            torch.testing.assert_close(
                derivatives(r, length, step), center, atol=2e-6, rtol=2e-5
            )


def test_separated_fragments(double_precision):
    model = make_model(model_config()).eval()
    fragments = Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [18, 0, 0], [19, 0, 0]])
    batch = inputs([fragments])
    assert batch["edge_index"].size(1) == 4
    out = model(batch)
    force = out["forces"][:2].sum(0)
    assert force[0].abs() > 1e-12
    torch.testing.assert_close(force, -out["forces"][2:].sum(0))
    layer = model.readout_fn.representation.llr["0"]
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

    # No direct edge or zero-mode average can encode this periodic separation.
    atoms.set_cell([31, 13, 14])
    atoms.pbc = True
    atoms.positions[1, 0] = 8.0
    periodic = inputs([atoms])
    assert not periodic["edge_index"].numel()
    force = model(periodic)["forces"]
    assert force[0, 0].abs() > 1e-12
    torch.testing.assert_close(force[0], -force[1])


def test_inverse_power_tail(double_precision):
    distances = [448.0, 896.0]
    batch = inputs([Atoms("H2", positions=[[0, 0, 0], [d, 0, 0]]) for d in distances])
    for power in (6, 8):
        torch.manual_seed(42)
        model = make_model(model_config(powers=[power])).eval()
        out = model(dict(batch))
        energy = out["llr_energy"].view(2, 2).sum(1)
        force = out["forces"][1::2, 0]
        for value, exponent in ((energy, power), (force, power + 1)):
            slope = (value[0] / value[1]).abs().log2()
            assert slope.item() == pytest.approx(exponent, abs=0.01)


def test_inverse_power_mode_filters(double_precision):
    from e3nn import o3

    layer = LatentLongRange(o3.Irreps("2x0e"), 4, 2, 0, 1, 1, powers=[6, 1, 8])
    tree = multipole_tree(
        torch.zeros(1, 3),
        torch.zeros(1, dtype=torch.long),
        torch.eye(3)[None] * 12,
        None,
        4.0,
    )
    x = torch.logspace(-6, 0, 301)
    window = (1 - x).pow(4)
    w6, w1, w8 = layer.mode_filters(tree._replace(mode_square=x, mode_cutoff=window))
    # Independent incomplete-gamma recurrence for J_p / J_1.
    r2 = (torch.pi * x).sqrt() * torch.special.erfcx(x.sqrt())
    r4 = 2 * x * (1 - r2)
    r6 = 2 * x * (1 - r4) / 3
    r8 = 2 * x * (1 - r6) / 5
    assert torch.equal(w1, window)
    for w, r in ((w6, r6), (w8, r8)):
        torch.testing.assert_close(w, window * r, atol=2e-9, rtol=0)


def test_llr_contract():
    from tace.execution.compile.wrapper import CompileTensorModel
    from tace.models.spherical.default import check_model_config

    for layers in ([], [0, 0], [-1], [2]):
        with pytest.raises(ValueError, match="llr.layers"):
            check_model_config(model_config(layers=layers))
    for radius in (0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="llr.cluster_cutoff"):
            check_model_config(model_config(cluster_cutoff=radius))
    with pytest.raises(ValueError, match="llr.cutoff_fn"):
        check_model_config(model_config(cutoff_fn="invalid"))
    for powers in (
        [],
        [0],
        [True],
        [6, 6.0],
        [-1],
        [float("nan")],
        [float("inf")],
        "6",
    ):
        with pytest.raises(ValueError, match="llr.powers"):
            check_model_config(model_config(powers=powers))
    config = model_config()
    config["_target_"] = "tace.models.CartesianTACE"
    with pytest.raises(RuntimeError, match="LLR requires spherical"):
        make_model(config)
    config = model_config()
    config["long_range"]["les"]["enable"] = True
    with pytest.raises(ValueError, match="either"):
        check_model_config(config)
    config = model_config(Lmax=0, correlation=1)
    del config["long_range"]["llr"]["cutoff_fn"]
    config["radial_basis"]["cutoff_fn"] = "cosine"
    model = make_model(config)
    assert model.readout_fn.representation.llr.cutoff_fn == "cosine"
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reciprocal_transport_derivatives(dtype):
    torch.manual_seed(17)
    x = torch.randn(23, 321, device="cuda", dtype=dtype, requires_grad=True)
    phase = torch.randn(137, 2, device="cuda", dtype=dtype, requires_grad=True)
    edges = torch.randint(0, 19, (137, 2), device="cuda").T
    i, j = edges

    def derivatives(fused):
        if fused:
            modes = reciprocal_contract(x, phase, edges, 21, 1)
            out = reciprocal_contract(modes, phase, edges, x.size(0), 0)
        else:
            modes = x.new_zeros(21, 2, x.size(1)).index_add(
                0, j, x[i, None] * phase[:, :, None]
            )
            out = torch.zeros_like(x).index_add(
                0, i, (modes[j] * phase[:, :, None]).sum(1)
            )
        grad = torch.autograd.grad(out.square().mean(), (x, phase), create_graph=True)
        second = torch.autograd.grad(sum(g.sum() for g in grad), (x, phase))
        return modes, out, *grad, *second

    for actual, expected in zip(derivatives(True), derivatives(False)):
        tolerance = 2e-6 if dtype == torch.float32 else 1e-12
        assert (actual - expected).norm() <= tolerance * expected.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gated_multipole_pairs(double_precision):
    from e3nn import o3

    irreps = o3.Irreps("32x0e+32x1o+32x2e")
    layer = MultipoleInteraction(irreps, far=True).cuda()
    nodes = torch.randn(4, irreps.dim, device="cuda", requires_grad=True)
    edges = torch.tensor([[0, 2, 1, 2, 3], [2, 0, 2, 1, 2]], device="cuda")
    rows = torch.tensor([0, 2, 4], device="cuda")
    inverse = torch.tensor([0, 0, 1, 1, 2], device="cuda")
    positions = torch.randn(4, 3, device="cuda", requires_grad=True)
    direction = torch.randn_like(positions)

    def evaluate(backend, *pairs, limit=None):
        layer.conv.backend = backend
        vec = positions[edges[0]] - positions[edges[1]]
        cutoff = (-vec.square().sum(1)).exp()
        common = None
        if limit is not None:
            geometry = layer.geometry(nodes, vec, 4.0, rows if pairs else None, 0)
            common = geometry, layer.conv.harmonics(geometry[0]), limit
        result = layer(nodes, edges, vec, 4.0, 4, cutoff, *pairs, shared=common)
        grad = torch.autograd.grad(result.square().sum(), positions, create_graph=True)[
            0
        ]
        mixed = torch.autograd.grad(grad, (nodes, *layer.parameters()), direction)
        return result, grad, mixed

    reference = evaluate("torch")
    for actual in (
        evaluate("cuda", rows, inverse),
        evaluate("cuda", rows, inverse, limit=3),
        evaluate("cuda", limit=4),
        evaluate("cuda", limit=0),
    ):
        torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-10)


def test_llr_dynamic_topology(double_precision):
    from tace.execution.compile.wrapper import FlatTorchModel, as_compile_tensor_model
    from tace.execution.training.buckets import (
        UnsupportedReplayBatch,
        pack_multipole_graph,
    )

    model = make_model(
        model_config(powers=[1, 6], cluster_cutoff=3.0, cutoff_fn="cosine")
    ).train()
    llr = model.readout_fn.representation.llr
    frames = structures()
    batch = inputs(frames)
    sample = Batch(**batch)
    tables = MultipoleCollater(lambda _: sample, 3.5, 3.0)(frames).to_dict()
    rows, inverse = tables["fmm_m2l_rows"], tables["fmm_m2l_inverse"]
    n, e = len(batch["positions"]), batch["edge_index"].size(1)
    assert rows.numel() == e // 2 + n
    torch.testing.assert_close(rows[inverse[-n:]], torch.arange(e, e + n))
    assert all(
        not v.is_floating_point() for k, v in tables.items() if k.startswith("fmm_")
    )
    adapter = as_compile_tensor_model(model)
    prepared = model.prepare_property_data(tables)
    keys = adapter._input_keys(prepared)
    assert {
        "fmm_node_shifts",
        "fmm_modes",
        "fmm_leaf_cluster_mode_edges",
        "fmm_node_leaf_cluster_edges",
    } <= set(keys)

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
    pack_multipole_graph(batch, packed, llr=llr)
    out = model(packed)
    for key, ref in zip(TARGETS, reference[0]):
        torch.testing.assert_close(out[key][: len(ref)], ref, atol=1e-9, rtol=1e-7)
    with pytest.raises(UnsupportedReplayBatch):
        pack_multipole_graph(batch, dict(packed), template={}, llr=llr)
    small = inputs([frames[-1]])
    tree = llr.graph(small)
    assert tree["fmm_node_leaf_cluster_edges"].shape == (2, 6)
    torch.testing.assert_close(
        evaluate(dict(small, **tree)), evaluate(small), atol=1e-9, rtol=1e-7
    )
