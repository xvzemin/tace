from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from e3nn import o3

from equivariantx import o2
from equivariantx.nn import LoRAFT, MergeLayerNorm, MergeRmsNorm
from tace import export_tace, load_tace
from tace.checkpoint import create_model
from tace.models.adapter import TensorModel
from tace.models.layer_norm import TorchLayerNorm, TorchRmsNorm
from tace.models.linear import (
    ElementEmbedding,
    e3nnElementLinear,
    e3nnLinear,
    e3nnMoEElementLinear,
    mlpLinear,
)
from tace.models.merge import Add, LayerScale, ReZero, ScaledAdd, get_merge_layer
from tace.models.mlp import MLP, MLPV2
from tace.models.spherical import readout
from tace.models.spherical.base import EdgeInteraction, NodeEmbedding
from tace.models.spherical.default import DEFAULT_MODEL_CONFIG, check_model_config
from tace.models.spherical.edge import Element2EdgeUpdate, ElementEdgeEmbedding
from tace.models.spherical.fused import UvO2TensorProduct
from tace.models.spherical.node import (
    NODE_EMBEDDING,
    ElementNodeEmbedding,
    PeriodicTableNodeEmbedding,
)
from tace.models.spherical.readout import EdgeReadout
from tace.models.spherical.representation import PairRepresentation
from tace.models.spherical.scatter_norm import (
    AvgNumNeighborsScatterNorm,
    CutoffScatterNorm,
    DensityScatterNorm,
    IdentityScatterNorm,
    NoCutoffDensityScatterNorm,
    get_scatter_norm_layer,
)
from tace.utils.env import EQX_KERNELS
from tace.utils.precision import torch_default_dtype
from tace.utils.torch_scatter import scatter_mean, scatter_sum
from tests.testing import radial_schedule

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pytestmark = pytest.mark.usefixtures("double_precision")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_directed_pair_product_eqx(monkeypatch, device):
    """One edge per periodic image, with independent directions and mixed gradients."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("TACE_USE_OEQ", "0")
    monkeypatch.setitem(EQX_KERNELS, "conv", True)
    radial = dict(DEFAULT_MODEL_CONFIG["radial_basis"], hidden=[8], bias=True)
    args = (
        "4x0e+4x1o+4x2e",
        o3.Irreps.spherical_harmonics(2),
        "4x0e+4x1e+4x2e",
        4,
        [1, 8],
        4.0,
        radial,
    )
    monkeypatch.setenv("TACE_USE_EQX", "0")
    reference = PairRepresentation(*args).double().to(device)
    monkeypatch.setenv("TACE_USE_EQX", "1")
    scheduled = PairRepresentation(*args).double().to(device)
    scheduled.load_state_dict(reference.state_dict(), strict=True)
    assert tuple(dict(reference.named_parameters())) == tuple(
        dict(scheduled.named_parameters())
    )
    x = torch.randn(3, reference.irreps_in.dim, dtype=torch.float64, device=device)
    positions = x.new_tensor([[0.2, 0.1, 0.0], [1.3, 0.4, 0.2], [0.1, 1.5, 0.2]])
    cell = x.new_tensor([[[2.9, 0.1, 0.0], [0.2, 3.0, 0.3], [0.0, 0.1, 3.0]]])
    edges = torch.tensor([[1, 0, 2, 1, 0, 2], [0, 1, 0, 0, 1, 1]], device=device)
    shifts = x.new_tensor(
        [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [-1, 0, 0], [0, 0, 0]]
    )
    types = torch.tensor([0, 1, 1], device=device)
    probe = x.new_empty(edges.size(1), reference.irreps_out.dim).normal_()
    direction = torch.randn_like(positions)

    def values(rep):
        feat, pos, box = [v.detach().requires_grad_() for v in (x, positions, cell)]
        y = rep(feat, types, pos, edges, shifts, box, types * 0)
        inputs = (feat, pos, box, *rep.parameters())
        grad = torch.autograd.grad((y * probe).sum(), inputs, create_graph=True)
        mixed = torch.autograd.grad(
            (grad[1] * direction).sum(), inputs, allow_unused=True
        )
        return (y, *grad, *mixed)

    rejector = scheduled.interactions[0].rejector
    hits = []
    hook = rejector.contraction.register_forward_hook(lambda *args: hits.append(1))
    expected, actual = values(reference), values(scheduled)
    assert hits == ([1] if device == "cuda" else [])
    for a, b in zip(expected, actual, strict=True):
        if a is None or b is None:
            assert a is b
        else:
            torch.testing.assert_close(a, b, atol=2e-8, rtol=2e-7)
    # The same contraction handles a zero-length edge axis without specializing
    # a size branch while exporting a dynamic Hessian graph.
    for rep in (reference, scheduled):
        y = rep(x, types, positions, edges[:, :0], shifts[:0], cell, types * 0)
        assert y.shape == (0, rep.irreps_out.dim)
    assert hits == ([1, 1] if device == "cuda" else [])
    hook.remove()
    if device == "cuda":
        three = torch.randn(3, rejector.irreps_in1.dim, device=device)
        sh = three.new_empty(3, rejector.irreps_in2.dim).normal_()
        weights = three.new_empty(3, rejector.weight_numel).normal_()
        rows = torch.export.Dim("directed_edges", min=2, max=16)
        captured = torch.export.export(
            rejector,
            (three, sh, weights),
            dynamic_shapes=({0: rows},) * 3,
            strict=False,
        )
        # At this boundary the e3nn CG tables are still mutable graph inputs.
        # The exported row program itself, with fixed tables, must stay native.
        row = (
            rejector.to_channels_last(three),
            sh,
            weights,
            weights.new_empty(0, rejector.weight_numel),
            None,
        )
        native = torch.export.export(rejector.contraction, row, strict=False)
        assert torch.ops.eqx.o3_contraction.default in {
            node.target for node in native.graph.nodes
        }
        other = tuple(v.repeat(2, 1) for v in (three, sh, weights))
        torch.testing.assert_close(
            captured.module()(*other), reference.interactions[0].rejector(*other)
        )


@pytest.mark.parametrize("dim", [1, 3, 5])
def test_multihead_readout_mask(dim):
    heads, channels = 3, 4
    ids = torch.tensor([0, -1, 0, 1], device=DEVICE)
    x = torch.randn(heads * channels * dim, len(ids), device=DEVICE).T.requires_grad_()
    reference = torch.stack(
        [
            torch.cat(
                [
                    block if h == int(i) % heads else 0 * block
                    for h, block in enumerate(row.chunk(heads))
                ]
            )
            for row, i in zip(x, ids)
        ]
    )
    actual = readout.mh_mask(x, ids, heads)
    torch.testing.assert_close(actual, reference)
    for derivative in range(2):
        (actual,) = torch.autograd.grad(
            actual.square().sum(), x, create_graph=not derivative
        )
        (reference,) = torch.autograd.grad(
            reference.square().sum(), x, create_graph=not derivative
        )
        torch.testing.assert_close(actual, reference)
    assert readout.mh_mask(x[:0], ids[:0], heads).shape == x[:0].shape


def test_element_edge_path_lookup():
    # Reordered blocks, different multiplicities, and two distinct output copies.
    def conv(node, angular, output, paths):
        a, b, c = map(o3.Irreps, (node, angular, output))
        return SimpleNamespace(
            irreps_in1=a,
            irreps_in2=b,
            irreps_out=c,
            instructions=[(i, j, k, "uvu", True) for i, j, k in paths],
            weight_numel=sum(a[i].mul * b[j].mul for i, j, _ in paths),
        )

    first = conv("2x0e", "0e + 1o", "2x0e + 2x1o", [(0, 0, 0), (0, 1, 1)])
    second = conv(
        "1o + 3x0e",
        "1o + 0e",
        "1o + 3x1o + 0e + 3x0e",
        [(0, 1, 0), (1, 0, 1), (0, 0, 2), (1, 1, 3)],
    )
    third = conv("1o", "1o", "1e + 1e", [(0, 0, 0), (0, 0, 1)])
    module = ElementEdgeEmbedding(3, 4, 2)
    module.build_paths([first, second, third])
    table = module.embedding.weight
    assert table.shape == (3, 10)
    assert list(module.state_dict()) == ["embedding.weight"]
    assert torch.count_nonzero(table) == 0
    with torch.no_grad():
        table.copy_(torch.arange(table.numel()).reshape_as(table))
    a, b = (module.layer_weights(i) for i in range(2))
    torch.testing.assert_close(a, b[:, [5, 6, 1, 2]])
    assert torch.cat((b[0], module.layer_weights(2)[0])).unique().numel() == 10
    (a[1, 2] + 2 * b[1, 1] + b[1, 0]).backward()
    grad = table.grad[1]
    assert grad[int(a[0, 2])] == 3
    assert grad[int(b[0, 0])] == 1
    assert table.grad.count_nonzero() == 2


@pytest.mark.parametrize("mlp_type", ["mlp_v1", "mlp_v2"])
@pytest.mark.parametrize("norm", [None, "identity", "layer_norm", "rms_norm"])
def test_radial_mlp_configuration(mlp_type, norm):
    from tace.models.spherical.default import DEFAULT_MODEL_CONFIG
    from tace.models.spherical.tace import SphericalTACE

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=1,
        num_channel=2,
        Lmax=1,
        lmax=1,
        mmax=1,
        cutoff=4.0,
        statistics=[
            dict(
                atomic_numbers=[1, 8],
                avg_num_neighbors=2.0,
                atomic_energy={1: 0.0, 8: 0.0},
            )
        ],
    )
    config["edge_update"]["type"] = "element2"
    config["mlp_type"] = mlp_type
    config["radial_basis"].update(
        mlp_norm=norm,
        hidden=[4],
        apply_cutoff=False,
    )
    config["atomic_basis"]["scatter_norm"] = "density"
    config["scale_shift"]["enable"] = False
    representation = SphericalTACE(**config).to(DEVICE).representation
    network = representation.interactions[0].edge_info
    expected_norm = norm or ("layer_norm" if mlp_type == "mlp_v1" else None)
    assert type(network) is MLP[mlp_type]
    assert any(isinstance(m, TorchLayerNorm) for m in network.mlp) == (
        expected_norm == "layer_norm"
    )
    assert any(isinstance(m, TorchRmsNorm) for m in network.mlp) == (
        expected_norm == "rms_norm"
    )
    density = representation.interactions[0].scatter_norm.edge_density
    assert type(density) is MLP[mlp_type]
    assert any(isinstance(m, TorchLayerNorm) for m in density.mlp)


@pytest.mark.parametrize("mlp_type", ["mlp_v1", "mlp_v2"])
def test_magnetic_mlp_configuration(mlp_type):
    from tace.models.spherical.tace import SphericalTACE

    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(
        num_layers=1,
        num_channel=2,
        Lmax=1,
        lmax=1,
        mmax=1,
        cutoff=4.0,
        statistics=[
            dict(
                atomic_numbers=[26],
                avg_num_neighbors=2.0,
                atomic_energy={26: 0.0},
            )
        ],
    )
    config["fidelity"]["magnetic_scale"] = 2.0
    config["atomic_basis"].update(type="uv_o2_mag")
    config["angular_basis"].update(magnetic_Lmax=1, use_spin_orbit_coupling=False)
    config["mlp_type"] = mlp_type
    config["radial_basis"]["hidden"] = [4]
    config["readout_emlp"]["use_one_body_magmoms"] = False
    config["scale_shift"]["enable"] = False
    interaction = SphericalTACE(**config).to(DEVICE).representation.interactions[0]
    networks = [interaction.source_magnetic_info, interaction.target_magnetic_info]
    for network in networks:
        assert type(network) is MLP[mlp_type]
        assert not any(
            isinstance(layer, (TorchLayerNorm, TorchRmsNorm)) for layer in network.mlp
        )
    inputs = tuple(
        torch.randn(3, network.dims[0], device=DEVICE, requires_grad=True)
        for network in networks
    )
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]], device=DEVICE)
    weights = interaction._magnetic_weights(inputs, edges)
    assert weights.shape == (3, interaction.magnetic_linear.weight_numel)
    parameters = tuple(
        parameter for network in networks for parameter in network.parameters()
    )
    gradients = torch.autograd.grad(weights.square().sum(), (*inputs, *parameters))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize("mlp_norm", ["unknown", "none"])
def test_radial_mlp_configuration_errors(mlp_norm):
    with pytest.raises(ValueError, match="mlp_norm"):
        check_model_config({"radial_basis": {"mlp_norm": mlp_norm}})


@pytest.mark.parametrize("mlp_type", ["unknown", "mlp", "v1", "v2", None])
def test_unknown_model_mlp_type(mlp_type):
    from tace.models.spherical.default import check_model_config

    with pytest.raises(ValueError, match="mlp_type"):
        check_model_config({"mlp_type": mlp_type})


def test_invalid_zbl_type():
    with pytest.raises(ValueError, match="short_range.zbl.type"):
        check_model_config({"short_range": {"zbl": {"type": "unknown"}}})


def test_model_config_defaults():
    from tace.models.spherical.default import check_model_config

    assert set(MLP) == {"mlp_v1", "mlp_v2"}
    assert DEFAULT_MODEL_CONFIG["mlp_type"] == "mlp_v1"
    assert "mlp_type" not in DEFAULT_MODEL_CONFIG["radial_basis"]
    config = check_model_config(
        {
            "statistics": [
                dict(
                    atomic_numbers=[1],
                    avg_num_neighbors=2.0,
                    atomic_energy={1: 0.0},
                )
            ]
        }
    )
    assert config["mlp_type"] == "mlp_v1"
    assert config["product_basis"]["num_hidden_channel"] == [None, None]
    assert config["fidelity"] == [DEFAULT_MODEL_CONFIG["fidelity"]]
    assert config["radial_basis"]["apply_cutoff"] is True
    assert config["short_range"]["zbl"]["type"] is None
    components = [0, "1o", 2]
    deeper = check_model_config(
        {
            "statistics": config["statistics"],
            "num_layers": 3,
            "product_basis": {
                "return_components": components,
            },
        }
    )
    assert deeper["product_basis"]["correlation"] == [2, 2, 2]
    assert deeper["product_basis"]["num_hidden_channel"] == [None, None, None]
    assert deeper["product_basis"]["return_components"] == ["0e", "1o", "2e"]
    assert components == [0, "1o", 2]
    assert DEFAULT_MODEL_CONFIG["product_basis"]["correlation"] == 2


@pytest.mark.parametrize(
    "normalization", [{}, {"layer_norm": True}, {"rms_norm": True}]
)
def test_mlp_v2_second_moment(normalization):
    model = MLPV2([256] * 5, **normalization).to(DEVICE)
    x = torch.randn(4096, 256, device=DEVICE)
    with torch.no_grad():
        for layer in model.mlp:
            x = layer(x)
            if isinstance(layer, mlpLinear):
                assert layer.alpha == 256**-0.5
                assert 0.7 < x.square().mean().item() < 1.3


def test_mlp_v2_activation_scaled_once():
    plain = MLPV2([8, 16, 4], act="silu").to(DEVICE)
    scaled = MLPV2([8, 16, 4], act="scaled_silu").to(DEVICE)
    scaled.load_state_dict(plain.state_dict())
    x = torch.randn(12, 8, device=DEVICE, requires_grad=True)
    torch.testing.assert_close(plain(x), scaled(x), atol=0, rtol=0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        MLPV2([8, 4], layer_norm=True, rms_norm=True)


@pytest.mark.parametrize("num_elements", [4, 80])
def test_embedding_second_moment(num_elements):
    model = ElementNodeEmbedding(num_elements, 1024).to(DEVICE)
    assert isinstance(model, NodeEmbedding)
    indices = torch.arange(num_elements, device=DEVICE)
    output = model(indices)
    assert 0.9 < output.square().mean().item() < 1.1
    torch.testing.assert_close(output, model.element.weight, atol=0, rtol=0)
    output.sum().backward()
    torch.testing.assert_close(
        model.element.weight.grad, torch.ones_like(model.element.weight)
    )


def test_periodic_table_embedding():
    # Na, Li, Mg, He, Fe, Ce, Th, Yb, Lu, No, Lr and Og in vocabulary order.
    numbers = [11, 3, 12, 2, 26, 58, 90, 70, 71, 102, 103, 118]
    embedding = PeriodicTableNodeEmbedding(numbers, 16, 2).to(DEVICE)
    types = torch.tensor([*range(len(numbers)), 0], device=DEVICE)
    groups = torch.tensor([0, 0, 1, 31, 21, 3, 3, 15, 16, 15, 16, 31, 0], device=DEVICE)
    periods = torch.tensor([2, 1, 2, 0, 3, 5, 6, 5, 5, 6, 6, 6, 2], device=DEVICE)
    blocks = torch.tensor([0, 0, 0, 0, 2, 3, 3, 3, 2, 3, 2, 1, 0], device=DEVICE)
    heads = (torch.arange(len(types), device=DEVICE) < 5).long()
    periodic = torch.cat(
        [
            embedding.group(groups),
            embedding.period(periods),
            embedding.block(blocks),
        ],
        dim=-1,
    )
    expected = (
        torch.nn.functional.one_hot(types, len(numbers)).to(DTYPE)
        @ embedding.element.weight
        + torch.nn.functional.one_hot(heads, 2).to(DTYPE) @ embedding.fidelity.weight
        + torch.nn.functional.silu(embedding.linear(periodic))
    )
    actual = embedding(types, heads)
    torch.testing.assert_close(actual, expected)
    parameters = tuple(embedding.parameters())
    for grad, ref in zip(
        torch.autograd.grad(actual.square().sum(), parameters),
        torch.autograd.grad(expected.square().sum(), parameters),
    ):
        torch.testing.assert_close(grad, ref)


@pytest.mark.parametrize("name", ["element", "periodic_table"])
@pytest.mark.parametrize("heads", [1, 2])
def test_charge_spin_embedding(name, heads):
    elements = 2 if name == "element" else [1, 8]
    model = NODE_EMBEDDING[name + "_charge_spin"](elements, 8, heads).to(DEVICE)
    types = torch.tensor([0, 1, 0, 0, 1], device=DEVICE)
    batch = torch.tensor([0, 0, 1, 2, 3], device=DEVICE)
    fidelity = batch % heads
    charge = torch.tensor([-99.999999, 99.5, 0.0, -0.5], device=DEVICE)
    spin = torch.tensor([2.5, 99.999999, 0.0, 1.0], device=DEVICE)
    nodes = model.lookup(types)
    if heads == 1:
        assert model.fidelity is None
    else:
        nodes = nodes + model.fidelity(fidelity)
    state = model.charge.weight[[0, 200, 100, 99]] + model.spin.weight[[3, 100, 0, 1]]
    actual = model(types, fidelity, batch=batch, total_charge=charge, total_spin=spin)
    torch.testing.assert_close(actual, nodes + torch.nn.functional.silu(state)[batch])
    torch.testing.assert_close(
        model(types, fidelity), nodes + torch.nn.functional.silu(state[2])
    )
    actual.square().sum().backward()
    for table, rows in (
        (model.charge, [0, 99, 100, 200]),
        (model.spin, [0, 1, 3, 100]),
    ):
        assert table.weight.grad.abs().sum(1).nonzero().flatten().tolist() == rows


@pytest.mark.parametrize(
    "key, value",
    [
        ("total_charge", -100.5),
        ("total_charge", 101),
        ("total_spin", 100.5),
        ("total_spin", -1),
    ],
)
def test_charge_spin_rejects_invalid_inputs(key, value):
    model = NODE_EMBEDDING["element_charge_spin"](2, 8)
    with pytest.raises(RuntimeError, match=key):
        model(torch.tensor([0, 1]), **{key: torch.tensor([value])})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_foundation_node_embedding(dtype):
    model = ElementNodeEmbedding(7, 5).to(device=DEVICE, dtype=dtype)
    legacy = e3nnLinear("7x0e", "5x0e", bias=False).to(
        device=DEVICE, dtype=torch.float32
    )
    from tests.testing import legacy_linear_state_dict

    saved = legacy_linear_state_dict(legacy)
    state = {"elem_emb1." + k: v.clone() for k, v in saved.items()}
    original = {k: v.clone() for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    indices = torch.tensor([6, 0, 2, 2, 4], device=DEVICE)
    attrs = torch.nn.functional.one_hot(indices, 7).to(dtype=dtype)
    expected = legacy.to(dtype=dtype)(attrs)
    actual = model(indices)
    torch.testing.assert_close(actual, expected)
    assert state.keys() == original.keys()
    for key in state:
        torch.testing.assert_close(state[key], original[key], atol=0, rtol=0)
    model.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(model.element(indices), actual, atol=0, rtol=0)


@pytest.mark.parametrize("lora", [False, True])
def test_element_embedding(lora, monkeypatch):
    module = ElementEmbedding(3, 4, bias=True).to(DEVICE)
    reference = e3nnLinear("3x0e", "4x0e", bias=True).to(DEVICE)
    if lora:
        module.add_adapter(LoRAFT, rank=2)
        module.requires_grad_(True)
        reference.add_adapter(LoRAFT, rank=2)
        reference.requires_grad_(True)
        with torch.no_grad():
            module.ft_adapters[0].B.normal_()
    reference.load_state_dict(module.state_dict())
    types = torch.tensor([2, 0, 1, 2], device=DEVICE)
    attrs = torch.nn.functional.one_hot(types, 3).to(dtype=DTYPE)
    output, expected = module(types), reference(attrs)
    torch.testing.assert_close(output, expected)
    actual_grad = torch.autograd.grad(output.square().sum(), tuple(module.parameters()))
    expected_grad = torch.autograd.grad(
        expected.square().sum(), tuple(reference.parameters())
    )
    for actual, target in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, target)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_foundation_edge_embedding(bias, dtype):

    module = Element2EdgeUpdate(0, 2, 7, 4, 5, 4, bias=bias).to(DEVICE, dtype)
    legacy = torch.nn.ModuleDict(
        {
            name: ElementEmbedding(7, 5, bias=bias)
            for name in ("source_embedding", "target_embedding")
        }
    ).to(DEVICE, torch.float32)
    if bias:
        with torch.no_grad():
            for embedding in legacy.values():
                embedding.bias.normal_()
    from tests.testing import legacy_linear_state_dict

    saved = legacy_linear_state_dict(legacy)
    state = {key: value.clone() for key, value in saved.items()}
    original = {key: value.clone() for key, value in state.items()}
    module.load_state_dict(state, strict=True)
    legacy.to(dtype=dtype)
    indices = torch.tensor([6, 0, 2, 2, 4], device=DEVICE)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 4, 2]], device=DEVICE)
    radial = torch.randn(4, 4, device=DEVICE, dtype=dtype)
    partitions = module(None, indices, radial, edges, None)
    assert partitions[0][0] is radial
    for name, (actual, index), expected_index in zip(
        ("target_embedding", "source_embedding"), partitions[1:], edges.flip(0)
    ):
        embedding = getattr(module, name)
        assert type(embedding) is torch.nn.Embedding
        torch.testing.assert_close(index, expected_index)
        expected = legacy[name](indices)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        gradient = torch.autograd.grad(actual.square().sum(), embedding.weight)[0]
        legacy_weight = legacy[name].weight[0]
        legacy_gradient = torch.autograd.grad(expected.square().sum(), legacy_weight)[0]
        torch.testing.assert_close(
            gradient * 7**-0.5, legacy_gradient.reshape_as(gradient)
        )
    assert state.keys() == original.keys()
    for key in state:
        torch.testing.assert_close(state[key], original[key], atol=0, rtol=0)
    saved = {key: value.clone() for key, value in module.state_dict().items()}
    assert set(saved) == {"source_embedding.weight", "target_embedding.weight"}
    module.load_state_dict(saved, strict=True)
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, saved[key], atol=0, rtol=0)


@pytest.mark.parametrize(
    "cls,irrep",
    [
        (readout.ScalarReadout, "0e"),
        (readout.ElementScalarReadout, "0e"),
        (readout.TensorReadout, "1o"),
        (readout.ElementTensorReadout, "1o"),
    ],
)
@pytest.mark.parametrize("readout_type", ["mlp", "glu"])
def test_readout_head_initialization_and_loading(monkeypatch, cls, irrep, readout_type):
    kwargs = dict(
        layer=0,
        num_layers=1,
        hidden_channel=[128, 128],
        bias=True,
        num_elements=3,
        num_fidelities=4,
        parity=True,
        irreps_in="128x0e+128x1o",
        irreps_out=f"1x{irrep}",
        readout_type=readout_type,
    )
    model = cls(**kwargs).to(DEVICE)
    for index, linear in enumerate(model.linear2):
        weights = linear.weight
        if isinstance(weights, torch.nn.ParameterList):
            weights = torch.cat([w.flatten() for w in weights])
        expected = 1 if index == 0 else 4
        assert abs(weights.square().mean().item() / expected - 1) < 0.15

    # Arbitrary saved parameters must not be rescaled at load time.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.3)
    restored = cls(**kwargs).to(DEVICE)
    restored.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(4, 512, device=DEVICE, requires_grad=True)
    fidelity = torch.arange(4, device=DEVICE)
    types = fidelity % 3
    outputs = [module(x, fidelity, types) for module in (model, restored)]
    torch.testing.assert_close(*outputs, atol=0, rtol=0)
    gradients = [torch.autograd.grad(y.square().sum(), x)[0] for y in outputs]
    torch.testing.assert_close(*gradients, atol=0, rtol=0)


@pytest.mark.parametrize(
    "cls,irrep",
    [
        (readout.ScalarReadout, "0e"),
        (readout.ScalarReadout, "0o"),
        (readout.ElementScalarReadout, "0e"),
        (readout.TensorReadout, "1o"),
        (readout.TensorReadout, "2e"),
        (readout.ElementTensorReadout, "1o"),
    ],
)
@pytest.mark.parametrize("hidden", [[], [3], [3, 4]])
@pytest.mark.parametrize("num_heads", [1, 2])
@pytest.mark.parametrize("storage", ["spherical", "cartesian"])
def test_glu_readout_formula_and_equivariance(cls, irrep, hidden, num_heads, storage):
    head = cls(
        0,
        1,
        hidden,
        False,
        3,
        num_heads,
        True,
        "3x0e+2x0o+2x1o+2x2e",
        irrep,
        "glu",
    )
    if storage == "cartesian":
        from tace.models.cartesian.layers import cartesian_modules

        head = cartesian_modules(head)
    head = head.to(DEVICE)
    assert not hasattr(head, "acts")
    assert "type=glu, gate_act=silu" in head.extra_repr()
    assert head.linear2[-1].irreps_out == head.irreps_out
    x = torch.randn(3, head.irreps_in.dim, device=DEVICE, requires_grad=True)
    types = torch.tensor([1, 0, 2], device=DEVICE)
    fidelity = types % num_heads
    mask = torch.nn.functional.one_hot(fidelity, num_heads).to(x)

    def select_head(value):
        return (value.unflatten(-1, (num_heads, -1)) * mask.unsqueeze(-1)).flatten(-2)

    expected = x
    for index, (linear, irreps) in enumerate(zip(head.linear2, head.irreps_hidden)):
        projected = head._apply_linear(linear, expected, types)
        gate = projected[:, irreps.dim :]
        gate = gate * gate.sigmoid()
        values = projected[:, : irreps.dim].unflatten(-1, (irreps.num_irreps, -1))
        expected = select_head((values * gate.unsqueeze(-1)).flatten(-2))
        if not irreps[0].ir.is_scalar() and index < len(hidden) - 1:
            expected = torch.cat((expected, select_head(gate)), dim=-1)
    expected = head._apply_linear(head.linear2[-1], expected, types)
    actual = head(x, fidelity, types)
    assert actual.abs().max() > 0
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for output in (actual, expected):
        gradient = torch.autograd.grad(output.sin().sum(), x, create_graph=True)[0]
        hessian = torch.autograd.grad(gradient.square().sum(), x)[0]
        if output is actual:
            reference = gradient, hessian
        else:
            torch.testing.assert_close(
                (gradient, hessian), reference, atol=1e-10, rtol=1e-10
            )
    for matrix in (o3.rand_matrix(), -torch.eye(3)):
        rotated = head(
            x @ head.irreps_in.D_from_matrix(matrix).to(x).T, fidelity, types
        )
        torch.testing.assert_close(
            rotated,
            actual @ head.irreps_out.D_from_matrix(matrix).to(x).T,
            atol=1e-8,
            rtol=1e-8,
        )
    assert head(x[:0], fidelity[:0], types[:0]).shape == (0, head.irreps_out.dim)


def test_readout_type_defaults_and_validation():
    config = dict(
        statistics=[
            dict(atomic_numbers=[1], avg_num_neighbors=2.0, atomic_energy={1: 0.0})
        ]
    )
    assert check_model_config(config)["readout_emlp"]["type"] == "mlp"
    assert (
        check_model_config(dict(config, readout_emlp={"type": "glu"}))["readout_emlp"][
            "type"
        ]
        == "glu"
    )
    with pytest.raises(ValueError, match="readout_emlp.type"):
        check_model_config({"readout_emlp": {"type": "gluu"}})
    args = (0, 1, [3, 4], False, 1, 1, True, "4x0e", "0e")
    torch.manual_seed(54)
    default = readout.ScalarReadout(*args)
    torch.manual_seed(54)
    explicit = readout.ScalarReadout(*args, readout_type="mlp")
    torch.testing.assert_close(
        default.state_dict(), explicit.state_dict(), atol=0, rtol=0
    )
    x = torch.randn(3, 4)
    expected = x
    for linear, activation in zip(default.linear2, default.acts):
        expected = activation(linear(expected))
    expected = default.linear2[-1](expected)
    torch.testing.assert_close(default(x), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("interaction_type", ["cgtp", "o2"])
@pytest.mark.parametrize("mlp_type", ["mlp_v1", "mlp_v2"])
@pytest.mark.parametrize("norm", [None, "identity", "layer_norm", "rms_norm"])
def test_edge_representation_readout(dtype, interaction_type, mlp_type, norm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    irreps = o3.Irreps("2x0e+2x0o+2x1o+2x1e+2x2e+2x3o")
    radial = deepcopy(DEFAULT_MODEL_CONFIG["radial_basis"])
    radial.update(hidden=[4], mlp_norm=norm)
    with torch_default_dtype(dtype):
        descriptor = PairRepresentation(
            irreps,
            o3.Irreps.spherical_harmonics(3),
            irreps,
            2,
            [1, 8],
            4.0,
            radial,
            interaction_type=interaction_type,
            mlp_type=mlp_type,
        ).to(device=device, dtype=dtype)
        readouts = torch.nn.ModuleList(
            EdgeReadout(descriptor.irreps_out, irreps, output)
            for output in ("0e+0o", "2x1o", "0e+1e+2e")
        ).to(device=device, dtype=dtype)

    assert descriptor.num_layers == len(descriptor.interactions) == 1
    for head in readouts:
        assert head.nonlinearity.irreps_scalars == irreps.filter(lmax=0)
        assert all(ir.l > 0 for _, ir in head.nonlinearity.irreps_gated)
    interaction = descriptor.interactions[0]
    assert isinstance(interaction, EdgeInteraction)
    assert type(interaction.edge_info) is MLP[mlp_type]
    assert not hasattr(interaction, "angular_basis")
    assert not hasattr(interaction, "wigner")
    layers = interaction.edge_info.mlp
    assert any(isinstance(layer, TorchLayerNorm) for layer in layers) == (
        norm in (None, "layer_norm")
    )
    assert any(isinstance(layer, TorchRmsNorm) for layer in layers) == (
        norm == "rms_norm"
    )
    x = torch.randn(3, irreps.dim, dtype=dtype, device=device, requires_grad=True)
    positions = torch.randn(3, 3, dtype=dtype, device=device, requires_grad=True)
    attrs = torch.tensor([0, 1, 0], device=x.device)
    edge_index = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], device=device)
    shifts = x.new_zeros((4, 3))
    lattice = x.new_zeros((1, 3, 3))
    batch = torch.zeros(3, dtype=torch.long, device=device)
    features = descriptor(x, attrs, positions, edge_index, shifts, lattice, batch)
    assert features.shape == (4, descriptor.irreps_out.dim)
    if interaction_type == "o2":
        assert isinstance(interaction.linear_up, e3nnLinear)
        assert interaction.linear_up.irreps_in == irreps
        assert isinstance(interaction.rejector, UvO2TensorProduct)
        linear_up = interaction.rejector.linear_up
        gate = interaction.rejector.gate
        linear_down = interaction.rejector.linear_down
        assert isinstance(linear_up, o2.Linear)
        assert isinstance(gate, o2.Gate)
        assert isinstance(linear_down, o2.Linear)
        assert linear_up.irreps_out == gate.irreps_in
        assert linear_down.irreps_in == gate.irreps_out
        assert not torch.allclose(
            descriptor(2 * x, attrs, positions, edge_index, shifts, lattice, batch),
            2 * features,
        )
    if interaction_type == "cgtp":
        source, target = edge_index
        vectors = positions[target] - positions[source]
        edge_feats, cutoff = descriptor.radial_basis(
            vectors.norm(dim=-1, keepdim=True),
            attrs,
            edge_index,
            torch.tensor(descriptor.atomic_numbers, dtype=torch.int64, device=device),
        )
        attributes = torch.nn.functional.one_hot(
            attrs, len(descriptor.atomic_numbers)
        ).to(dtype)
        weights = interaction.edge_info(
            torch.cat(
                (edge_feats.to(dtype), attributes[source], attributes[target]), dim=-1
            )
        )
        expected = interaction.rejector(
            interaction.linear_up(torch.cat((x[source], x[target]), dim=-1)),
            o3.spherical_harmonics(
                interaction.irreps_sh,
                vectors,
                normalize=True,
                normalization="component",
            ),
            weights * cutoff.to(dtype),
        )
        torch.testing.assert_close(features, expected)
    torch.testing.assert_close(
        descriptor(x, attrs, positions + 1, edge_index, shifts, lattice, batch),
        features,
    )
    outputs = [readout(features) for readout in readouts]

    atol = 2e-5 if dtype == torch.float32 else 1e-8
    for sign in (1, -1):
        rotation = sign * o3.rand_matrix(dtype=torch.float64)
        with torch_default_dtype(torch.float64):
            d_in = irreps.D_from_matrix(rotation).to(device=device, dtype=dtype)
            d_out = [
                readout.irreps_out.D_from_matrix(rotation).to(
                    device=device, dtype=dtype
                )
                for readout in readouts
            ]
        transformed = descriptor(
            x @ d_in.T,
            attrs,
            positions @ rotation.to(device=device, dtype=dtype).T,
            edge_index,
            shifts,
            lattice,
            batch,
        )
        for head, output, d in zip(readouts, outputs, d_out):
            torch.testing.assert_close(
                head(transformed), output @ d.T, atol=atol, rtol=atol
            )

    first = torch.autograd.grad(
        sum(output.square().sum() for output in outputs),
        (x, positions),
        create_graph=True,
    )
    second = torch.autograd.grad(
        sum(grad.square().sum() for grad in first),
        (x, positions, *descriptor.parameters(), *readouts.parameters()),
    )
    assert all(torch.isfinite(grad).all() for grad in first + second)

    empty = descriptor(
        x, attrs, positions, edge_index[:, :0], shifts[:0], lattice, batch
    )
    for head in readouts:
        assert head(empty).shape == (0, head.irreps_out.dim)
        torch.testing.assert_close(
            head(torch.zeros_like(features)), torch.zeros_like(head(features))
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uv_o2_tensor_product(dtype):
    with torch_default_dtype(dtype):
        product = UvO2TensorProduct(
            "2x0e+3x0o+2x1o+1x1e+2x2e",
            "2x0e+1x0o+3x1o+2x1e+1x3o",
        ).to(device=DEVICE, dtype=dtype)
        wigner = o2.WignerD(3, 3, method="recursive").to(device=DEVICE, dtype=dtype)
    x = torch.randn(4, product.irreps_in.dim, device=DEVICE, dtype=dtype)
    vectors = torch.randn(4, 3, device=DEVICE, dtype=dtype)
    weights = torch.randn(4, product.weight_numel, device=DEVICE, dtype=dtype)
    packed = wigner.forward_packed(vectors)
    dense, _ = wigner(vectors)
    expected = product(x, packed, weights)
    torch.testing.assert_close(product(x, dense, weights), expected)
    torch.testing.assert_close(
        product(x, packed, torch.zeros_like(weights)), torch.zeros_like(expected)
    )
    assert product(x[:0], packed[:0], weights[:0]).shape == (0, product.irreps_out.dim)
    with pytest.raises(ValueError, match="radial weights"):
        product(x, packed, weights[:, :-1])


@pytest.mark.parametrize("interaction_type", ["cgtp", "o2"])
def test_pair_representation_bases(interaction_type):
    irreps = o3.Irreps("2x0e+2x1o+2x2e")
    radial = deepcopy(DEFAULT_MODEL_CONFIG["radial_basis"])
    radial["hidden"] = [4]
    descriptor = PairRepresentation(
        irreps,
        o3.Irreps.spherical_harmonics(2),
        irreps,
        2,
        [1, 8],
        4.0,
        radial,
        interaction_type=interaction_type,
        mlp_type="mlp_v2",
    ).to(DEVICE)
    assert descriptor.num_layers == len(descriptor.interactions) == 1
    assert descriptor.atomic_numbers == [1, 8]
    assert "atomic_numbers" not in dict(descriptor.named_buffers())
    assert "atomic_numbers" not in descriptor.state_dict()
    x = torch.randn(3, irreps.dim, device=DEVICE, requires_grad=True)
    positions = torch.randn(3, 3, device=DEVICE, requires_grad=True)
    attrs = torch.tensor([0, 1, 0], device=x.device)
    edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], device=DEVICE)
    shifts = x.new_tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    lattice = torch.eye(3, device=DEVICE).unsqueeze(0).requires_grad_()
    batch = torch.zeros(3, dtype=torch.long, device=DEVICE)
    calls = []
    linear_inputs = []
    hooks = [
        layer.register_forward_hook(
            lambda module, inputs, output: calls.append((inputs, output))
        )
        for layer in descriptor.interactions
    ]
    hooks.append(
        descriptor.interactions[0].linear_up.register_forward_pre_hook(
            lambda module, inputs: linear_inputs.append(inputs[0])
        )
    )
    angular_basis = (
        descriptor.o3_angular_basis
        if interaction_type == "cgtp"
        else descriptor.o2_angular_basis
    )
    method = "forward" if interaction_type == "cgtp" else "forward_packed"
    with (
        patch.object(
            angular_basis, method, wraps=getattr(angular_basis, method)
        ) as angular,
        patch.object(
            descriptor.radial_basis, "forward", wraps=descriptor.radial_basis.forward
        ) as radial_call,
    ):
        output = descriptor(x, attrs, positions, edges, shifts, lattice, batch)
    for hook in hooks:
        hook.remove()
    assert angular.call_count == radial_call.call_count == 1
    vectors = positions[edges[1]] - positions[edges[0]] + shifts @ lattice[0]
    torch.testing.assert_close(angular.call_args.args[0], vectors)
    torch.testing.assert_close(
        radial_call.call_args.args[0], vectors.norm(dim=-1, keepdim=True)
    )
    atomic_numbers = radial_call.call_args.args[3]
    assert atomic_numbers.dtype == torch.int64
    assert atomic_numbers.device == vectors.device
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0][0], x)
    torch.testing.assert_close(calls[0][0][1], edges)
    assert len(linear_inputs) == 1
    torch.testing.assert_close(
        linear_inputs[0],
        x if interaction_type == "o2" else torch.cat((x[edges[0]], x[edges[1]]), -1),
    )
    assert output.shape == (4, descriptor.irreps_out.dim)
    first = torch.autograd.grad(
        output.square().sum(), (x, positions, lattice), create_graph=True
    )
    second = torch.autograd.grad(
        sum(g.square().sum() for g in first),
        (x, positions, lattice, *descriptor.parameters()),
    )
    assert all(torch.isfinite(g).all() for g in first + second)
    assert descriptor(
        x, attrs, positions, edges[:, :0], shifts[:0], lattice, batch
    ).shape == (
        0,
        descriptor.irreps_out.dim,
    )


def test_scatter_reductions():
    src = torch.tensor([[2.0, 4.0, 9.0]], device=DEVICE, requires_grad=True)
    index = torch.tensor([0, 0, 2], device=DEVICE)
    total = scatter_sum(src, index)
    torch.testing.assert_close(total, src.new_tensor([[6, 0, 9]]))

    mean = scatter_mean(src, index, dim_size=4)
    torch.testing.assert_close(mean, src.new_tensor([[3, 0, 9, 0]]))
    mean.sum().backward()
    torch.testing.assert_close(src.grad, src.new_tensor([[0.5, 0.5, 1]]))
    out = index.new_zeros(3)
    assert scatter_mean(index.new_tensor([-1, -2, 4]), index, out=out) is out
    torch.testing.assert_close(out, index.new_tensor([-2, 0, 4]))


@pytest.mark.parametrize(
    "key",
    [
        None,
        "identity",
        "avg_num_neighbors",
        "sqrt_avg_num_neighbors",
        "density",
        "no_cutoff_density",
    ],
)
@pytest.mark.parametrize("shape", [(4, 4, 7), (2, 4, 7), (4, 4, 0), (0, 0, 0)])
@pytest.mark.parametrize("use_cutoff", [False, True])
def test_scatter_norm_values_and_derivatives(
    double_precision, caplog, key, shape, use_cutoff
):
    nlocal, num_nodes, num_edges = shape
    module = get_scatter_norm_layer(
        key, 9.0, 4, radial_bias=True, radial_layer_norm=True
    ).to(DEVICE)
    node_feats = torch.randn(nlocal, 3, device=DEVICE, requires_grad=True)
    edge_feats = torch.randn(num_edges, 4, device=DEVICE, requires_grad=True)
    edge_index = (
        torch.randint(num_nodes, (2, num_edges), device=DEVICE)
        if num_nodes
        else torch.empty(2, 0, dtype=torch.long, device=DEVICE)
    )
    cutoff = torch.rand(num_edges, 1, device=DEVICE, requires_grad=True)
    edge_cutoff = cutoff if use_cutoff else None
    if isinstance(module, DensityScatterNorm):
        with torch.no_grad():
            module.alpha.fill_(1.7)
            module.beta.fill_(0.3)
        density = torch.tanh(module.edge_density(edge_feats) ** 2)
        if use_cutoff and key == "density":
            density = density * cutoff
        density = density.new_zeros(num_nodes, 1).index_add(0, edge_index[1], density)
        expected = node_feats / (density[:nlocal] * module.beta + module.alpha)
    elif key == "avg_num_neighbors":
        expected = node_feats / 9.0
    elif key == "sqrt_avg_num_neighbors":
        expected = node_feats / 3.0
    else:
        expected = node_feats
    actual = module(node_feats, edge_feats, edge_index, edge_cutoff, num_nodes)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    inputs = (node_feats, edge_feats, cutoff, *module.parameters())
    values = [actual.square().sum(), expected.square().sum()]
    for _ in range(2):
        gradients = [
            torch.autograd.grad(
                value, inputs, create_graph=True, retain_graph=True, allow_unused=True
            )
            for value in values
        ]
        for first, second in zip(*gradients):
            assert (first is None) == (second is None)
            if first is not None:
                torch.testing.assert_close(first, second, atol=1e-11, rtol=1e-11)
        values = [
            sum(g.square().sum() for g in grads if g is not None) for grads in gradients
        ]
    messages = [
        record.message
        for record in caplog.records
        if "scatter_norm='no_cutoff_density' is a legacy option" in record.message
    ]
    assert not messages


@pytest.mark.parametrize("key", ["density", "no_cutoff_density"])
def test_density_accepts_indexed_features(double_precision, key):
    module = get_scatter_norm_layer(key, 4.0, 7, radial_layer_norm=True).to(DEVICE)
    with torch.no_grad():
        module.beta.fill_(0.3)
    nodes = torch.randn(4, 2, device=DEVICE)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=DEVICE)
    radial = torch.randn(4, 3, device=DEVICE)
    indexed = ((radial, None), (nodes, edges[0]), (nodes, edges[1]))
    dense = torch.cat((radial, nodes[edges[0]], nodes[edges[1]]), dim=-1)
    cutoff = torch.rand(4, 1, device=DEVICE)
    torch.testing.assert_close(
        module(nodes, indexed, edges, cutoff, 4),
        module(nodes, dense, edges, cutoff, 4),
    )
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(
        compiled(nodes, indexed, edges, cutoff, 4),
        module(nodes, indexed, edges, cutoff, 4),
    )


def cutoff_reference(cutoff, target):
    others = (target[:, None] == target[None, :]) & ~torch.eye(
        len(target), device=target.device, dtype=torch.bool
    )
    return cutoff / (1 + others.to(cutoff) @ cutoff.square()).sqrt()


def test_cutoff_scatter_norm():
    norm = get_scatter_norm_layer("cutoff", 9.0, 4)
    target = torch.tensor([2, 0, 2, 3, 2, 0], device=DEVICE)
    c = torch.tensor([[0.8], [1.0], [0.0], [0.02], [0.6], [1.0]], device=DEVICE)
    c.requires_grad_()
    weights = norm.edge_weights(c, target, 5)
    torch.testing.assert_close(weights, cutoff_reference(c, target))
    torch.testing.assert_close(weights[3], c[3], rtol=0, atol=0)
    assert weights[2].item() == 0
    assert norm.edge_weights(c[:0], target[:0], 0).shape == (0, 1)

    def fn(cutoff):
        return norm.edge_weights(cutoff, target, 5)

    assert torch.autograd.gradcheck(fn, (c,))
    assert torch.autograd.gradgradcheck(fn, (c,))
    with pytest.raises(ValueError, match="requires radial_basis.apply_cutoff=false"):
        check_model_config({"atomic_basis": {"scatter_norm": "cutoff"}})


@pytest.fixture
def small_model():
    def build(key, interaction="cgtp", *, num_layers=2, lmax=1, **sections):
        config = deepcopy(DEFAULT_MODEL_CONFIG)
        config.update(
            num_layers=num_layers,
            num_channel=2,
            Lmax=1,
            lmax=lmax,
            mmax=1,
            cutoff=4.0,
        )
        config["atomic_basis"].update(
            type=interaction,
            scatter_norm=key,
            num_head=1,
        )
        config["edge_update"]["type"] = "element2"
        config["radial_basis"].update(hidden=[4], bias=True, apply_cutoff=False)
        config["readout_emlp"]["hidden"] = [4]
        config["scale_shift"]["enable"] = False
        for section, options in sections.items():
            config[section].update(options)
        statistics = [
            {"atomic_numbers": [1], "atomic_energy": {1: 0.0}, "avg_num_neighbors": 2.0}
        ]
        return create_model(config, statistics, ["energy", "forces"], []).to(DEVICE)

    return build


@pytest.fixture
def isolated_and_connected_atoms():
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.1, 0.0], [0.0, 3.5, 0.2], [8.0, 0.0, 0.0]],
        device=DEVICE,
    )
    return dict(
        positions=positions,
        node_type=torch.zeros(4, dtype=torch.long, device=DEVICE),
        edge_index=torch.tensor(
            [[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]], device=DEVICE
        ),
        edge_shifts=torch.zeros(6, 3, device=DEVICE),
        lattice=torch.eye(3, device=DEVICE).unsqueeze(0) * 12,
        batch=torch.zeros(4, dtype=torch.long, device=DEVICE),
        ptr=torch.tensor([0, 4], device=DEVICE),
        fidelity_idx=torch.zeros(1, dtype=torch.long, device=DEVICE),
    )


@pytest.mark.parametrize("interaction", ["cgtp", "uv_o2"])
def test_cutoff_scatter_norm_force_training(
    small_model, isolated_and_connected_atoms, monkeypatch, interaction
):
    def weight_messages(_, args):
        cutoff = cutoff_reference(args[7], args[6][1])
        return (*args[:7], cutoff, *args[8:])

    results = []
    for key in ("identity", "cutoff"):
        monkeypatch.setenv(
            "TACE_USE_EQX", str(int(key == "cutoff" and DEVICE.type == "cuda"))
        )
        model = small_model(key, interaction).train()
        layers = model.readout_fn.representation.interactions
        if key == "identity":
            state = model.state_dict()
            for layer in layers:
                layer.register_forward_pre_hook(weight_messages)
        else:
            model.load_state_dict(state)
        out = model({k: v.clone() for k, v in isolated_and_connected_atoms.items()})
        gradient = torch.autograd.grad(
            out["forces"].square().sum(), next(layers[0].edge_info.parameters())
        )[0]
        results.append((out["energy"], out["forces"], gradient))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-10)


@pytest.mark.parametrize("kind", ["cutoff", "density", "no_cutoff_density"])
def test_rank_local_scatter_normalization(small_model, monkeypatch, kind):
    monkeypatch.setenv("TACE_USE_EQX", "0")
    model = small_model(kind, num_layers=1)
    model.lmp = True
    rep = model.readout_fn.representation
    norm = rep.interactions[0].scatter_norm
    if isinstance(norm, DensityScatterNorm):
        with torch.no_grad():
            norm.beta.fill_(0.3)
    index = torch.tensor([[3, 4, 0, 4], [1, 0, 1, 0]], device=DEVICE)
    data = dict(
        node_type=index.new_zeros(5),
        batch=index.new_zeros(3),
        edge_index=index,
        edge_vector=torch.randn(4, 3, device=DEVICE),
        natoms=(3, 2),
        lmp_data=object(),
    )
    graph = model.prepare_graph(data)
    fn = norm.edge_weights if kind == "cutoff" else norm.forward

    def evaluate(padded):
        def observed(*args, **kwargs):
            assert (
                args[-1] == 3
            )  # includes the isolated owner, not the two send-only ghosts
            return fn(*args[:-1], 5 if padded else args[-1], **kwargs)

        context = (
            patch.object(CutoffScatterNorm, "edge_weights", staticmethod(observed))
            if kind == "cutoff"
            else patch.object(norm, "forward", observed)
        )
        with context:
            y = rep(data, graph)["descriptors"][-1]
            (first,) = torch.autograd.grad(
                y.square().sum(), graph.edge_vector, create_graph=True
            )
            (second,) = torch.autograd.grad(
                first.square().sum(), graph.edge_vector, retain_graph=True
            )
        return y, first, second

    torch.testing.assert_close(evaluate(False), evaluate(True))


@pytest.mark.parametrize("eps", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_norm_eps(eps):
    with pytest.raises(ValueError, match="layer_norm.eps"):
        check_model_config({"layer_norm": {"eps": eps}})


@pytest.mark.parametrize(
    "merge_type", [None, "add", "scaled_add", "layerscale", "rezero"]
)
def test_residual_merge_symmetry_and_derivatives(merge_type):
    irreps = o3.Irreps("2x0e+3x1o+1x0e+2x2e")
    merge = get_merge_layer(merge_type, irreps, num_residuals=4).double()
    update = irreps.randn(2, -1, requires_grad=True)
    shortcut = torch.randn_like(update, requires_grad=True)
    if isinstance(merge, LayerScale):
        assert merge.weight.numel() == 8
        torch.testing.assert_close(merge.weight, torch.full_like(merge.weight, 0.1))
        with torch.no_grad():
            merge.weight.copy_(torch.linspace(-0.4, 0.7, 8))
    elif isinstance(merge, ReZero):
        torch.testing.assert_close(merge(update, shortcut), shortcut, rtol=0, atol=0)
        update_grad, alpha_grad = torch.autograd.grad(
            merge(update, shortcut).sum(), (update, merge.alpha)
        )
        assert update_grad.count_nonzero() == 0
        torch.testing.assert_close(alpha_grad, update.sum())
        with torch.no_grad():
            merge.alpha.fill_(0.3)
    elif isinstance(merge, ScaledAdd):
        torch.testing.assert_close(merge(update, shortcut), shortcut + update / 2)
    else:
        torch.testing.assert_close(
            merge(update, shortcut), shortcut + update, rtol=0, atol=0
        )
    assert merge(update, None) is update
    for sign in (1, -1):
        rotation = irreps.D_from_matrix(sign * o3.rand_matrix())
        torch.testing.assert_close(
            merge(update @ rotation.T, shortcut @ rotation.T),
            merge(update, shortcut) @ rotation.T,
        )
    parameters = dict(merge.named_parameters())

    def evaluate(x, skip, *weights):
        return torch.func.functional_call(
            merge, dict(zip(parameters, weights)), (x, skip)
        )

    inputs = (update, shortcut, *parameters.values())
    assert torch.autograd.gradcheck(evaluate, inputs)
    assert torch.autograd.gradgradcheck(evaluate, inputs)
    if isinstance(merge, LayerScale):
        from tace.models.cartesian.layers import cartesian_modules

        weight = merge.weight
        cartesian_modules(merge)
        assert merge.weight is weight
        assert merge.expand_index.numel() == merge.irreps.dim
        x = torch.randn(2, merge.irreps.dim)
        torch.testing.assert_close(
            merge(x, torch.zeros_like(x)),
            x
            * weight.repeat_interleave(
                torch.tensor([ir.dim for mul, ir in merge.irreps for _ in range(mul)])
            ),
        )


@pytest.mark.parametrize("merge_type", [False, "unknown", [], 1])
def test_invalid_residual_merge(merge_type):
    with pytest.raises(ValueError, match="resnet.merge_type"):
        check_model_config({"resnet": {"merge_type": merge_type}})


def test_residual_merge_without_shortcuts(small_model):
    model = small_model("cutoff", num_layers=1, resnet=dict(merge_type="scaled_add"))
    rep = model.readout_fn.representation
    assert rep.num_residuals == 0
    assert isinstance(rep.products[0].merge, Add)
    assert not hasattr(rep.interactions[0], "merge")


@pytest.mark.parametrize(
    "merge_type", [None, "add", "scaled_add", "layerscale", "rezero"]
)
@pytest.mark.parametrize(
    "kind,first", [("BB", False), ("AB", True), ("BAB", False), ("BAB", True)]
)
def test_model_residual_merge(
    small_model, isolated_and_connected_atoms, merge_type, kind, first, tmp_path
):
    from tace.training.parameters import get_optimizer_param_groups

    model = small_model(
        "cutoff",
        num_layers=2,
        resnet=dict(type=kind, use_first_resnet=first, merge_type=merge_type),
    ).train()
    rep = model.readout_fn.representation
    expected_count = (2 if first else 1) * (2 if kind == "BAB" else 1)
    assert rep.num_residuals == expected_count
    active = []
    for index, (inter, product) in enumerate(zip(rep.interactions, rep.products)):
        if first or index:
            active.append(product.merge)
            if kind == "BAB":
                active.append(inter.merge)
        else:
            assert isinstance(product.merge, Add)
            assert not hasattr(inter, "merge")
    assert len(active) == expected_count
    for merge in active:
        assert merge.num_residuals == expected_count
        if merge_type == "scaled_add":
            assert merge.scale == pytest.approx(expected_count**-0.5)
    groups = get_optimizer_param_groups(model, 0.01, use_muon=True)
    for merge in active:
        for param in merge.parameters():
            group = next(g for g in groups if any(p is param for p in g["params"]))
            assert not group["use_muon"] and group["weight_decay"] == 0
    output = model({k: v.clone() for k, v in isolated_and_connected_atoms.items()})
    loss = sum(
        value.square().sum()
        for key, value in output.items()
        if key in ("energy", "forces")
    )
    loss.backward()
    for merge in active:
        for param in merge.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
    if merge_type in (None, "add"):
        assert not any(".merge." in key for key in model.state_dict())
        reference = small_model(
            "cutoff", num_layers=2, resnet=dict(type=kind, use_first_resnet=first)
        )
        reference.load_state_dict(model.state_dict(), strict=True)
        expected = reference(
            {k: v.clone() for k, v in isolated_and_connected_atoms.items()}
        )
        for key in ("energy", "forces"):
            torch.testing.assert_close(output[key], expected[key], rtol=0, atol=0)
    elif kind == "BAB" and first:
        with torch.no_grad():
            for merge in active:
                for param in merge.parameters():
                    param.add_(0.07)
        path = tmp_path / "model.pt"
        export_tace(model, str(path))
        restored = load_tace(path, device=DEVICE, dtype=DTYPE, strict=True).train()
        assert restored.readout_fn.model_config["resnet"]["merge_type"] == merge_type
        reference, actual = (
            module({k: v.clone() for k, v in isolated_and_connected_atoms.items()})
            for module in (model, restored)
        )
        for key in ("energy", "forces"):
            torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)


def test_layer_norm_response_gradients():
    norm = TorchLayerNorm((2, 3), dtype=DTYPE)
    readout = torch.nn.Sequential(norm)
    readout.target_property = ["energy", "forces", "direct_hessian"]
    model = TensorModel(readout)
    x = torch.randn(2, 3, dtype=DTYPE, requires_grad=True)

    def response(x):
        energy = norm(x).sin().sum()
        return torch.autograd.grad(energy, x, create_graph=True)[0]

    assert not norm.requires_third_derivatives
    for target in ("conservative_polarizability", "born_effective_charges"):
        model.reset_target_property(["energy", "polarization", target])
        assert norm.requires_third_derivatives
    assert torch.autograd.gradgradcheck(response, (x,), fast_mode=True)
    model.reset_target_property(["energy", "forces"])
    assert not norm.requires_third_derivatives


@pytest.mark.parametrize("eps", [None, 0.125])
def test_model_norm_eps(small_model, isolated_and_connected_atoms, eps):
    config = dict(
        pre_norm_type="merge_layer_norm",
        use_first_pre_norm=True,
        final_norm_type="merge_rms_norm",
        eps=eps,
    )
    model = small_model(
        "cutoff",
        num_layers=2,
        resnet=dict(type="BAB"),
        layer_norm=config,
        radial_basis=dict(mlp_norm="rms_norm"),
    )
    rep = model.readout_fn.representation
    norms = [n for inter in rep.interactions for n in (inter.norm1, inter.norm2)]
    for norm in (*norms, rep.final_norm):
        default = type(norm)(norm.irreps).eps
        assert norm.eps == (default if eps is None else eps)
    radial_norms = [
        n
        for n in rep.interactions[0].edge_info.modules()
        if isinstance(n, TorchRmsNorm)
    ]
    assert radial_norms and all(n.eps == torch.nn.RMSNorm(1).eps for n in radial_norms)
    out = model(isolated_and_connected_atoms)
    assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all()


@pytest.mark.parametrize(
    "key, norm_class",
    [
        (None, IdentityScatterNorm),
        ("avg_num_neighbors", AvgNumNeighborsScatterNorm),
        ("density", DensityScatterNorm),
        ("no_cutoff_density", NoCutoffDensityScatterNorm),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_legacy_scatter_norm_loading(
    tmp_path, caplog, small_model, key, norm_class, dtype
):
    torch.set_default_dtype(dtype)
    reference = small_model(key).eval()
    messages = [
        record.message
        for record in caplog.records
        if "is a legacy option" in record.message
    ]
    assert len(messages) == int(key == "no_cutoff_density")
    for layer in reference.readout_fn.representation.interactions:
        if isinstance(layer.scatter_norm, DensityScatterNorm):
            with torch.no_grad():
                layer.scatter_norm.beta.fill_(0.3)
    path = tmp_path / "model.pt"
    export_tace(reference, str(path))
    checkpoint = torch.load(path, weights_only=False)
    # Density parameters previously belonged directly to the interaction.
    checkpoint["state_dict"] = {
        name.replace(".scatter_norm.", "."): value
        for name, value in checkpoint["state_dict"].items()
    }
    torch.save(checkpoint, path)

    caplog.clear()
    loaded = load_tace(path, device=DEVICE, dtype=dtype, strict=True).eval()
    messages = [
        record.message
        for record in caplog.records
        if "is a legacy option" in record.message
    ]
    assert len(messages) == int(key == "no_cutoff_density")
    expected = reference.state_dict()
    assert loaded.state_dict().keys() == expected.keys()
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, expected[name], atol=0, rtol=0)
    for layer in loaded.readout_fn.representation.interactions:
        assert type(layer.scatter_norm) is norm_class
        assert not hasattr(layer, "alpha") and not hasattr(layer, "edge_density")

    data = dict(
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]], device=DEVICE),
        node_type=torch.zeros(2, dtype=torch.long, device=DEVICE),
        edge_index=torch.tensor([[0, 1], [1, 0]], device=DEVICE),
        edge_shifts=torch.zeros(2, 3, device=DEVICE),
        lattice=torch.eye(3, device=DEVICE).unsqueeze(0) * 8,
        batch=torch.zeros(2, dtype=torch.long, device=DEVICE),
        ptr=torch.tensor([0, 2], device=DEVICE),
        fidelity_idx=torch.zeros(1, dtype=torch.long, device=DEVICE),
    )
    outputs = [
        model({k: v.clone() for k, v in data.items()}) for model in (reference, loaded)
    ]
    for name in ("energy", "forces"):
        torch.testing.assert_close(outputs[0][name], outputs[1][name])


def test_unknown_scatter_norm(small_model):
    with pytest.raises(RuntimeError) as exc:
        small_model("unknown")
    assert "Unknown scatter normalization" in str(exc.value.__cause__)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("hidden", [[], [7]])
@pytest.mark.parametrize("num_edges", [0, 8])
@pytest.mark.parametrize("use_eqx", [False, True])
@pytest.mark.parametrize("memory_first", [None, "0", "1"])
def test_element2_projects_nodes_before_gather(
    bias, lora, hidden, num_edges, use_eqx, memory_first, monkeypatch
):
    from equivariantx.ops.common.radial import materialize
    from tace.models.mlp import MLP, convolution_radial

    if use_eqx and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setenv("TACE_USE_EQX", str(int(use_eqx)))
    radial_schedule(monkeypatch, memory_first == "1")
    device = DEVICE if use_eqx else torch.device("cpu")
    module = Element2EdgeUpdate(
        layer=0,
        num_layers=2,
        num_elements=3,
        num_radial_basis=4,
        num_channel=4,
        edge_embedding_channel=6,
        bias=bias,
    ).to(device=device, dtype=DTYPE)
    mlp = MLP["mlp_v1"]([14, *hidden, 3], bias=bias).to(device=device, dtype=DTYPE)
    if lora:
        mlp.mlp[0].add_adapter(LoRAFT, rank=2)
        mlp.mlp[0].requires_grad_(True)
        with torch.no_grad():
            mlp.mlp[0].ft_adapters[0].B.normal_()
    with torch.no_grad():
        for name, parameter in (*module.named_parameters(), *mlp.named_parameters()):
            if name.endswith("bias"):
                parameter.normal_()
    attrs = torch.randint(3, (5,), device=device)
    edges = torch.randint(5, (2, num_edges), device=device)
    feats = torch.randn(num_edges, 6, dtype=DTYPE, device=device, requires_grad=True)
    source = module.source_embedding.weight[attrs[edges[0]]]
    target = module.target_embedding.weight[attrs[edges[1]]]
    expected = mlp(torch.cat((feats, target, source), -1))
    sizes = []
    hook = module.source_embedding.register_forward_pre_hook(
        lambda module, inputs: sizes.append(inputs[0].size(0))
    )
    radial, layers = convolution_radial(mlp, module(None, attrs, feats, edges, None))
    assert len(layers) == (len(mlp.mlp) if memory_first == "1" else 1)
    actual = layers(materialize(radial, edges))
    hook.remove()
    assert sizes == [attrs.size(0)]
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    inputs = (feats, *module.parameters(), *mlp.parameters())
    for _ in range(2):
        seed = torch.randn_like(actual)
        gradients = [
            torch.autograd.grad(
                (y * seed).sum(),
                inputs,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )
            for y in (actual, expected)
        ]
        actual, expected = [
            torch.cat(
                [
                    (torch.zeros_like(x) if g is None else g).reshape(-1)
                    for x, g in zip(inputs, values)
                ]
            )
            for values in gradients
        ]
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


def test_model_config_keeps_declared_options_and_element_maps():
    stats = {"atomic_numbers": [1], "avg_num_neighbors": 2.0, "atomic_energy": {1: 0.0}}
    config = {
        "statistics": [stats],
        "obsolete": True,
        "atomic_basis": {"num_hidden_channel": 16, "obsolete": True},
        "node_update": {"obsolete": True},
        "long_range": {"obsolete": True},
        "fidelity": [{"magnetic_scale": {1: 2.0}, "obsolete": True}],
        "short_range": {"zbl": {"trainable": True, "obsolete": True}},
    }
    checked = check_model_config(config)
    assert "obsolete" not in checked
    assert checked["node_update"] == {}
    assert checked["long_range"] == {}
    assert checked["atomic_basis"]["num_hidden_channel"] == [16, 16]
    assert "obsolete" not in checked["atomic_basis"]
    assert "obsolete" not in checked["fidelity"][0]
    assert checked["magnetic_scale"] == [{1: 2.0}]
    zbl = checked["short_range"]["zbl"]
    assert zbl["trainable"] and "obsolete" not in zbl
    assert config["node_update"] == {"obsolete": True}


@pytest.mark.parametrize("section", ["atomic_basis", "product_basis"])
def test_unknown_gate_is_not_silently_enabled(section):
    with pytest.raises(ValueError, match=f"{section}.nonlinear"):
        check_model_config({section: {"nonlinear": "gat"}})


@pytest.mark.parametrize("cls", [MergeRmsNorm, MergeLayerNorm])
def test_merge_norm_loads_legacy_state(cls):
    from tace.models.layer_norm import get_normalization_layer

    name = "merge_layer_norm" if cls is MergeLayerNorm else "merge_rms_norm"
    norm = get_normalization_layer(name, "3x0e + 3x1o + 3x2e").to(DEVICE)
    x = torch.randn(7, 9, 3, device=DEVICE)
    index = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2], device=DEVICE)
    weights = torch.randn(3, 3, device=DEVICE)
    # Serialized coefficients were rounded at FP32 even for later FP64 evaluation.
    balance = torch.tensor([1 / 3, 1 / 9, 1 / 15], dtype=torch.float32, device=DEVICE)[
        index
    ][None, :]
    state = dict(
        expand_index=index, balance_degree_weight=balance, affine_weight=weights
    )
    centered = x
    if cls is MergeLayerNorm:
        state["affine_bias"] = torch.randn(3, device=DEVICE)
        centered = torch.cat([x[:, :1] - x[:, :1].mean(-1, keepdim=True), x[:, 1:]], 1)
    norm.load_state_dict(state, strict=True)
    var = centered.square().mean(-1) @ balance.to(x).T
    expected = centered * (var + norm.eps).rsqrt().unsqueeze(-1) * weights[index]
    if cls is MergeLayerNorm:
        expected[:, 0] += state["affine_bias"]
    torch.testing.assert_close(norm(x), expected, atol=1e-12, rtol=1e-12)
    restored = get_normalization_layer(name, norm.irreps).to(DEVICE)
    restored.load_state_dict(norm.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), norm(x), atol=0, rtol=0)
    assert not list(restored.buffers())
    assert not {"expand_index", "balance_degree_weight"}.intersection(
        restored.state_dict()
    )


@pytest.mark.parametrize("kind", ["torch", "mlp", "o3", "element", "moe"])
def test_sigma_reparam_linear(kind):
    from tace.models.linear import torchLinear
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        fold_sigma_reparam,
        update_sigma_reparam,
    )
    from tace.training.parameters import (
        get_parameter_roles,
        get_weight_decay_exclusions,
    )

    torch.manual_seed(71)
    options = dict(bias=True)
    if kind == "torch":
        layer, width = torchLinear(5, 4), 5
    elif kind == "mlp":
        layer, width = mlpLinear(5, 4, alpha=0.3, bias=True), 5
    else:
        irreps_in, irreps_out = "2x0e+2x0e+4x1o", "4x0e+2x0e+2x1o"
        cls = {
            "o3": e3nnLinear,
            "element": e3nnElementLinear,
            "moe": e3nnMoEElementLinear,
        }[kind]
        if kind != "o3":
            options["num_elements"] = 2
        if kind == "moe":
            options["num_experts"] = 2
        layer = cls(irreps_in, irreps_out, **options)
        width = layer.irreps_in.dim
    layer = layer.double().cpu()
    inputs = torch.randn(4, width, requires_grad=True)
    types = torch.tensor([0, 1, 1, 0])
    args = (inputs, types) if kind in ("element", "moe") else (inputs,)
    restored = deepcopy(layer)
    expected = layer(*args)
    identities = {name: id(parameter) for name, parameter in layer.named_parameters()}
    enable_sigma_reparam(layer)
    assert not torch.allclose(layer(*args), expected)
    gamma = [p for name, p in layer.named_parameters() if name.endswith(".gamma")]
    assert gamma
    for parameter in gamma:
        torch.testing.assert_close(
            parameter, torch.ones_like(parameter), rtol=0, atol=0
        )
    parameters = dict(layer.named_parameters())
    assert all(
        id(parameters[name]) == identity for name, identity in identities.items()
    )
    before = {name: value.clone() for name, value in layer.named_buffers()}
    derivative = torch.autograd.grad(
        layer(*args).sin().sum(), inputs, create_graph=True
    )[0]
    derivative.square().sum().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
        for p in gamma
    )
    roles = get_parameter_roles(layer)
    excluded = get_weight_decay_exclusions(layer)
    for name in parameters:
        if name.endswith(".gamma"):
            assert roles[name] == "adam" and name in excluded
    for name, value in layer.named_buffers():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    optimizer = torch.optim.SGD(layer.parameters(), lr=1e-3)
    optimizer.step()
    update_sigma_reparam(layer)
    enable_sigma_reparam(restored)
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(*args), layer(*args), rtol=0, atol=0)
    expected = layer(*args)
    folded = fold_sigma_reparam(deepcopy(layer))
    torch.testing.assert_close(folded(*args), expected, atol=1e-10, rtol=1e-10)
    gradients = [
        torch.autograd.grad(value.sin().sum(), inputs)[0]
        for value in (expected, folded(*args))
    ]
    torch.testing.assert_close(*gradients, atol=1e-10, rtol=1e-10)
    assert not any("sigma_reparam" in name for name in folded.state_dict())


@pytest.mark.parametrize("use_alllayer", [False, True])
@pytest.mark.parametrize("readout_type", ["mlp", "glu"])
def test_sigma_reparam_product_branches_and_readouts(
    monkeypatch, use_alllayer, readout_type
):
    from tace.models.sigma_reparam import enable_sigma_reparam
    from tace.training.parameters import get_parameter_roles

    monkeypatch.setenv("TACE_USE_EQX", "1")
    config = deepcopy(DEFAULT_MODEL_CONFIG)
    config.update(cutoff=4.0, num_layers=2, num_channel=4, Lmax=1, lmax=1, mmax=1)
    config["product_basis"].update(type="nl_cgtp", correlation=2)
    config["readout_emlp"].update(
        type=readout_type, hidden=[8], use_alllayer=use_alllayer
    )
    config["scale_shift"]["enable"] = False
    targets = ["energy", "forces", "stress"]
    config["target_property"] = targets
    stats = [dict(atomic_numbers=[1], atomic_energy={1: 0.0}, avg_num_neighbors=2.0)]
    model = create_model(config, stats, targets, [])
    heads = model.readout_fn.energy_readouts
    state = deepcopy(heads.state_dict())
    inputs = [torch.randn(3, head.irreps_in.dim) for head in heads]
    expected = [head(x) for head, x in zip(heads, inputs)]
    enable_sigma_reparam(model)
    assert not any(hasattr(layer, "sigma_reparam") for layer in heads.modules())
    assert state.keys() == heads.state_dict().keys()
    for name, value in heads.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
    for head, x, value in zip(heads, inputs, expected):
        torch.testing.assert_close(head(x), value, atol=0, rtol=0)

    for product in model.readout_fn.representation.products:
        up, gate = product.linear_up, product.linear_gate
        assert up.sigma_reparam is not gate.sigma_reparam
        for layer in (up, gate):
            roles = get_parameter_roles(layer)
            for name in dict(layer.named_parameters()):
                if name.startswith("weight."):
                    assert roles[name] == "matrix"
                elif name.endswith(".gamma") or name == "bias":
                    assert roles[name] == "adam"
        x = torch.randn(3, product.irreps_in.dim)
        factors, scalars = up(x), gate(x)
        with torch.no_grad():
            gate.sigma_reparam.blocks[0].gamma.mul_(2)
        torch.testing.assert_close(up(x), factors, atol=0, rtol=0)
        torch.testing.assert_close(gate(x), 2 * scalars, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sigma_step_replay_and_weight_swap():
    from unittest.mock import Mock

    from tace.models.linear import torchLinear
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        spectral_step,
        update_sigma_reparam,
    )
    from tace.training.optimizer.hybrid_muon import ShardedMuon

    model = enable_sigma_reparam(torchLinear(9, 16).cuda())
    reference = deepcopy(model)
    optimizer = Mock(spec=ShardedMuon)
    with torch.no_grad():
        for step in range(6):
            if step == 3:
                model.weight = torch.nn.Parameter(model.weight.clone())
            model.weight.normal_()
            reference.weight.copy_(model.weight)
            spectral_step(model, optimizer)
            update_sigma_reparam(reference)
            torch.testing.assert_close(model.sigma_reparam.u, reference.sigma_reparam.u)
            torch.testing.assert_close(model.sigma_reparam.v, reference.sigma_reparam.v)
            if step in (1, 2, 4, 5):
                assert optimizer._spectral_step[1] is not None


def test_sigma_reparam_optimizer_and_ema():
    from tace.lightning.callbacks import EMACallback
    from tace.lightning.model import LightningWrapperModel
    from tace.models.linear import torchLinear
    from tace.models.sigma_reparam import enable_sigma_reparam

    class Wrapper(torch.nn.Module):
        configure_optimizers = LightningWrapperModel.configure_optimizers
        update_spectral_state = LightningWrapperModel.update_spectral_state

    wrapper = Wrapper()
    wrapper.model = enable_sigma_reparam(torchLinear(3, 4).double())
    wrapper.device = torch.device("cpu")
    wrapper.cfg = {"optimizer": {"_target_": "torch.optim.AdamW", "lr": 0.01}}
    optimizer = wrapper.configure_optimizers()["optimizer"]
    callback = EMACallback(decay=0.9, use_num_updates=False)
    trainer = SimpleNamespace(global_step=0)
    callback.on_train_start(trainer, wrapper)
    old_vector = wrapper.model.sigma_reparam.v.clone()
    wrapper.model(torch.randn(5, 3)).square().sum().backward()
    optimizer.step()
    assert not torch.equal(wrapper.model.sigma_reparam.v, old_vector)
    trainer.global_step = 1
    callback.on_train_batch_end(trainer, wrapper, None, None, 0)
    state = deepcopy(wrapper.model.state_dict())
    callback.on_validation_start(trainer, wrapper)
    assert not torch.equal(wrapper.model.weight, state["weight"])
    callback.on_validation_end(trainer, wrapper)
    for name, value in wrapper.model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("num_nodes", [0, 7])
def test_shared_linear(internal, num_nodes, double_precision):
    import copy

    actual = e3nnLinear(
        "2x0e+0e+3x1o+2x5o",
        "3x0e+0e+2x1o+5o",
        bias=True,
        internal_weights=internal,
    ).to(DEVICE)
    from equivariantx.nn.linear import flat_weights

    reference = copy.deepcopy(actual)
    old = o3.Linear(
        actual.irreps_in,
        actual.irreps_out,
        internal_weights=False,
        shared_weights=internal,
    ).to(DEVICE)
    reference.linear.forward = lambda features, weight: old(
        features, flat_weights(weight, actual.weight_shapes, features)
    )
    x = torch.randn(num_nodes, actual.irreps_in.dim, device=DEVICE, requires_grad=True)
    weight = (
        None
        if internal
        else torch.randn(
            num_nodes, actual.weight_numel, device=DEVICE, requires_grad=True
        )
    )
    values = [module(x, weight) for module in (actual, reference)]
    torch.testing.assert_close(*values, atol=1e-12, rtol=1e-12)
    inputs = [
        (x, *module.parameters()) if internal else (x, weight, *module.parameters())
        for module in (actual, reference)
    ]
    for _ in range(3):
        derivatives = [
            torch.autograd.grad(y.sin().sum(), args, create_graph=True)
            for y, args in zip(values, inputs)
        ]
        for a, b in zip(*derivatives):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        values = [torch.cat([g.flatten() for g in grads]) for grads in derivatives]


@pytest.mark.parametrize("experts", [1, 2])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cartesian", [False, True])
def test_tace_indexed_linear(monkeypatch, experts, lora, dtype, device, cartesian):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.set_default_dtype(dtype)
    cls = e3nnElementLinear if experts == 1 else e3nnMoEElementLinear
    module = cls(
        "4x0e+2x0e+4x1o+2x1e",
        "6x0e+4x1o+2x1o+2x2o+2x0e",
        num_elements=3,
        bias=[True, False, False, False, False],
        **({} if experts == 1 else {"num_experts": experts}),
    )
    if cartesian:
        from tace.models.cartesian.layers import cartesian_modules

        module = cartesian_modules(module)
    module = module.to(device)
    assert module.eqx_linear.bias_indices == module.torch_linear.bias_indices == (0,)
    assert module.bias.numel() == 3 * 6
    assert module.torch_linear.backend == "torch"
    assert not module.torch_linear.expand_weights
    from equivariantx.ops.config import DEFAULT_BACKEND

    assert module.eqx_linear.backend == DEFAULT_BACKEND
    if lora:
        module.add_adapter(LoRAFT, rank=2)
        module.requires_grad_(True)
        with torch.no_grad():
            for adapter in module.ft_adapters:
                adapter.B.normal_()
    with torch.no_grad():
        module.bias.normal_()
    x = torch.randn(5, module.irreps_in.dim, device=device, requires_grad=True)
    types = torch.tensor([2, 0, 1, 2, 1], device=device)
    outputs, derivatives = [], []
    inputs = (x, *module.parameters())
    for env, enabled in ((None, True), ("0", True), ("1", False), ("1", True)):
        if env is None:
            monkeypatch.delenv("TACE_USE_EQX", raising=False)
        else:
            monkeypatch.setenv("TACE_USE_EQX", env)
        monkeypatch.setitem(EQX_KERNELS, "linear", enabled)
        with (
            patch.object(
                module.torch_linear, "forward", wraps=module.torch_linear.forward
            ) as torch_forward,
            patch.object(
                module.eqx_linear, "forward", wraps=module.eqx_linear.forward
            ) as cuda_forward,
        ):
            output = module(x, types)
            use_cuda = device == "cuda" and env != "0" and enabled
            assert output.dtype == dtype
            assert cuda_forward.call_count == int(use_cuda)
            assert torch_forward.call_count == int(not use_cuda)
        first = torch.autograd.grad(output.square().mean(), x, create_graph=True)[0]
        derivatives.append(
            torch.autograd.grad(
                output.square().mean() + first.square().mean(),
                inputs,
                allow_unused=True,
            )
        )
        outputs.append(output)
    tol = 3e-4 if dtype == torch.float32 else 1e-10
    for output, gradients in zip(outputs[1:], derivatives[1:]):
        torch.testing.assert_close(output, outputs[0], atol=tol, rtol=tol)
        for actual, expected in zip(gradients, derivatives[0]):
            if expected is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    if device == "cuda" and dtype == torch.float64 and lora:
        torch.compiler.reset()
        compiled = torch.compile(
            module, backend="aot_eager", fullgraph=True, dynamic=True
        )
        output = compiled(x, types)
        torch.testing.assert_close(output, outputs[-1], atol=tol, rtol=tol)
        torch.testing.assert_close(
            torch.autograd.grad(output.square().mean(), x)[0],
            torch.autograd.grad(module(x, types).square().mean(), x)[0],
            atol=tol,
            rtol=tol,
        )


@pytest.mark.parametrize("kind", [e3nnLinear, e3nnElementLinear, e3nnMoEElementLinear])
def test_linear_layout_loads_legacy_state(kind):
    from tests.testing import legacy_linear_state_dict

    kwargs = {}
    if kind is not e3nnLinear:
        kwargs["num_elements"] = 3
    if kind is e3nnMoEElementLinear:
        kwargs["num_experts"] = 2
    original = kind("4x0e+4x1o", "6x0e+6x1o", **kwargs)
    restored = kind("4x0e+4x1o", "6x0e+6x1o", **kwargs)
    identities = [id(p) for p in restored.parameters()]
    restored.load_state_dict(legacy_linear_state_dict(original), strict=True)
    assert identities == [id(p) for p in restored.parameters()]
    assert isinstance(restored.weight, torch.nn.ParameterList)
    name = kind.__name__.removeprefix("e3nn")
    assert repr(restored) == f"{name}(4x0e+4x1o -> 6x0e+6x1o, bias=True)"
    inputs = torch.randn(5, original.irreps_in.dim)
    args = (inputs,) if kind is e3nnLinear else (inputs, torch.tensor([0, 1, 2, 0, 1]))
    torch.testing.assert_close(restored(*args), original(*args), rtol=0, atol=0)
    restored.load_state_dict(original.state_dict(), strict=True)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, original.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "elements,experts", [(True, False), (False, True), (False, False), (True, True)]
)
def test_moe_dora_sharing_and_sigma(elements, experts):
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        fold_sigma_reparam,
        update_sigma_reparam,
    )
    from tace.training.finetune import apply_finetune
    from tace.training.parameters import get_optimizer_param_groups

    layer = e3nnMoEElementLinear(
        "8x0e+8x1o", "8x0e+8x1o", num_elements=3, num_experts=2
    )
    enable_sigma_reparam(layer)
    apply_finetune(
        layer,
        {
            "rules": [
                {
                    "type": "dora",
                    "rank": 2,
                    "element_aware": elements,
                    "expert_aware": experts,
                },
                {"type": "freeze", "parameters": ["weight.1"]},
            ]
        },
    )
    adapter, skipped = layer.ft_adapters
    assert skipped is None
    assert adapter.A.shape == (3 if elements else 1, 2 if experts else 1, 4, 2)
    assert adapter.magnitude.shape == (3, 2, 4)
    groups = get_optimizer_param_groups(layer, 0.1, use_muon=True)
    by_id = {id(p): g for g in groups for p in g["params"]}
    assert all(not g["use_muon"] for g in by_id.values())
    assert by_id[id(adapter.A)]["weight_decay"] == 0.1
    assert by_id[id(adapter.magnitude)]["weight_decay"] == 0.0
    with torch.no_grad():
        adapter.B.normal_()
    update_sigma_reparam(layer)
    args = torch.randn(6, 32), torch.arange(6) % 3
    expected = layer(*args)
    torch.testing.assert_close(fold_sigma_reparam(deepcopy(layer))(*args), expected)


def test_finetune_rules_and_freeze_only():
    from tace.models.sigma_reparam import enable_sigma_reparam, update_sigma_reparam
    from tace.training.finetune import apply_finetune, merge_finetune

    model = torch.nn.Sequential(mlpLinear(8, 6), mlpLinear(6, 4))
    apply_finetune(model, {"type": "freeze", "target": "0"})
    assert not model[0].weight.requires_grad and model[1].weight.requires_grad
    merge_finetune(model)
    for config in (
        {"rules": [{"type": "full"}, {"type": "lora", "target": "0"}]},
        {"type": "freeze", "parameters": ["unknown"]},
        {"type": "freeze", "target": ""},
        {"type": "freeze"},
        {"type": "dora", "rank": 0},
        {"type": "full", "target": "missing"},
    ):
        with pytest.raises(ValueError):
            apply_finetune(model, config)
        assert all(p.requires_grad for p in model.parameters())
        assert set(model.state_dict()) == {"0.weight", "1.weight"}
    enable_sigma_reparam(model)
    apply_finetune(model, {"type": "freeze", "target": "0"})
    state = deepcopy(model[0].state_dict())
    update_sigma_reparam(model)
    torch.testing.assert_close(state, model[0].state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_instruction_matrices_muon_and_sigma(device):
    from copy import deepcopy

    from equivariantx import o3 as eqo3
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        fold_sigma_reparam,
        update_sigma_reparam,
    )
    from tace.training.optimizer import HybridMuonOptimizer
    from tace.training.parameters import get_optimizer_param_groups, get_parameter_roles

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tp = eqo3.TensorProduct(
        "2x0e+3x1o",
        "4x0e+3x0e",
        "5x0e+3x1o",
        [(0, 0, 0, "uvw", True), (1, 1, 1, "uuu", True)],
        backend="cuda" if device == "cuda" else "torch",
        layout="ir_mul",
    ).to(device=device, dtype=torch.float64)
    enable_sigma_reparam(tp)
    roles = get_parameter_roles(tp)
    assert roles["weight.0"] == "matrix" and roles["weight.1"] == "adam"
    assert roles["sigma_reparam.0.gamma"] == "adam"
    assert tp.weight[0].shape == (8, 5) and tp.weight[1].shape == (3,)
    groups = get_optimizer_param_groups(tp, 0.0, use_muon=True)
    optim = HybridMuonOptimizer(
        groups, lr=0.01, muon_mode="slice", flash_muon=False, magma_muon=False
    )
    x, y = [
        torch.randn(6, r.dim, device=device, dtype=torch.float64)
        for r in (tp.irreps_in1, tp.irreps_in2)
    ]
    tp(x, y).square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in tp.parameters()
    )
    optim.step()
    assert "momentum_buffer" in optim.state[tp.weight[0]]
    assert "momentum_buffer" not in optim.state[tp.weight[1]]
    update_sigma_reparam(tp)
    frozen = fold_sigma_reparam(deepcopy(tp))
    torch.testing.assert_close(frozen(x, y), tp(x, y))


@pytest.mark.parametrize("kind", ["features", "elements", "experts"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_effective_matrix_axes(kind, device):
    from copy import deepcopy

    from equivariantx import o3 as eqo3
    from tace.models.sigma_reparam import (
        enable_sigma_reparam,
        fold_sigma_reparam,
        update_sigma_reparam,
    )
    from tace.training.optimizer import HybridMuonOptimizer
    from tace.training.parameters import get_optimizer_param_groups

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    a, b = "4x0e+4x1o", "6x0e+6x1o"
    kw = dict(device=device, dtype=torch.float64)
    if kind == "features":
        layer = eqo3.Linear(
            a, b, f_in=2, f_out=3, backend=device if device == "cuda" else "torch"
        ).to(**kw)
        args = (torch.randn(5, 2, 16, **kw),)
        shape = (8, 18)
        torch.testing.assert_close(
            layer(*args), layer(*args, weight=list(layer.weight_views()))
        )
        torch.testing.assert_close(
            layer(*args), layer(*args, weight=layer.get_weights())
        )
    else:
        cls = e3nnElementLinear if kind == "elements" else e3nnMoEElementLinear
        layer = cls(
            a, b, num_elements=3, **({"num_experts": 2} if kind == "experts" else {})
        ).to(**kw)
        args = (torch.randn(5, 16, **kw), torch.arange(5, device=device) % 3)
        shape = (3, 4, 6) if kind == "elements" else (3, 2, 2, 3)
    assert tuple(layer.weight[0].shape) == shape
    enable_sigma_reparam(layer)
    assert layer.sigma_reparam.blocks[0].gamma.shape == shape[:-2]
    opt = HybridMuonOptimizer(
        get_optimizer_param_groups(layer, 0.0, use_muon=True),
        lr=0.01,
        flash_muon=False,
        magma_muon=False,
    )
    layer(*args).square().mean().backward()
    if kind != "features":
        index = (1,) if kind == "elements" else (1, 0)
        matrix = layer.weight[0]
        initial = matrix[index].detach().clone()
        single = torch.nn.Parameter(initial.clone())
        single.grad = matrix.grad[index].clone()
        reference = HybridMuonOptimizer(
            [{"params": [single], "use_muon": True, "weight_decay": 0.0}],
            lr=0.01,
            flash_muon=False,
            magma_muon=False,
        )
        reference.step()
    opt.step()
    assert opt.state[layer.weight[0]]["momentum_buffer"].shape == shape
    if kind != "features":
        torch.testing.assert_close(matrix[index] - initial, single - initial)
    update_sigma_reparam(layer)
    torch.testing.assert_close(fold_sigma_reparam(deepcopy(layer))(*args), layer(*args))


def test_stochastic_depth_drops_whole_graphs():
    from tace.models.spherical.residual import GraphDropPath

    with pytest.raises(ValueError, match="stochastic_depth"):
        GraphDropPath(1.0)
    layer = GraphDropPath(0.5)
    x = torch.ones(4, 2)
    batch = torch.tensor([0, 0, 1, 1])
    output = layer(x, batch)
    assert torch.equal(output[::2], output[1::2])
    assert ((output == 0) | (output == 2)).all()
    assert layer(x[:0], batch[:0]).shape == (0, 2)
    assert layer.eval()(x, batch) is x
