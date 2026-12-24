"""Test Wigner-6j convolutions with edge and pair weights."""

import pytest
import torch

import equivariantx as eqx


@pytest.mark.parametrize("edges", [0, 7])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("shared", [False, True])
def test_wigner6j_convolution(edges, backend, shared, double_precision):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = eqx.o3.Wigner6jTensorProductConv(
        "2x1o",
        "1o",
        "1e",
        "2x1e",
        "2x0e+2x1e+2x2e",
        [(0, 0, 0, "uvu", True)],
        [(0, 0, i, "uvu", True) for i in range(3)],
        internal_weights=False,
        shared_weights=shared,
        backend=backend,
    ).to(device)
    inputs = [
        torch.randn(*shape, device=device, requires_grad=True)
        for shape in (
            (4, 6),
            (edges, 3),
            (4, 3),
            (2,) if shared else (edges, 2),
            (6,) if shared else (edges, 6),
        )
    ]
    x1, x2, x3, w1, w2 = inputs
    index = torch.randint(3, (2, edges), device=device)
    expected = module.forward_reference(x1, x2, x3, index, w1, w2)
    expected_grad = torch.autograd.grad(expected.square().sum(), inputs)
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True, dynamic=True)
    for evaluate in (module, compiled):
        actual = evaluate(x1, x2, x3, index, w1, w2)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        actual_grad = torch.autograd.grad(actual.square().sum(), inputs)
        for a, b in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    exported = torch.export.export(module, (x1, x2, x3, index, w1, w2))
    torch.testing.assert_close(
        exported.module()(x1, x2, x3, index, w1, w2),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize("second", ["pair", "directed", "shared"])
def test_pair_weights(second, device, double_precision):
    layer = eqx.o3.Wigner6jTensorProductConv(
        "2x1o",
        "1o",
        "1e",
        "2x1e",
        "2x0e+2x1e+2x2e",
        [(0, 0, 0, "uvu", True)],
        [(0, 0, i, "uvu", True) for i in range(3)],
        internal_weights=False,
        shared_weights=False,
        recouple=True,
        backend="cuda" if device == "cuda" else "torch",
    ).to(device)
    edge_index = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], device=device)
    pairs = eqx.utils.undirected_edge_pairs(edge_index, num_nodes=3)
    second_rows = {"pair": 2, "directed": 4, "shared": 1}[second]
    inputs = tuple(
        torch.randn(*shape, device=device, requires_grad=True)
        for shape in ((3, 6), (4, 3), (3, 3), (2, 2), (second_rows, 6))
    )
    x, y, z, a, b = inputs
    maps = pairs if second == "pair" else (pairs, None)
    result = layer(x, y, z, edge_index, a, b, edge_pairs=maps)
    expected = layer.forward_reference(
        x, y, z, edge_index, pairs.expand(a), pairs.expand(b) if second == "pair" else b
    )
    for _ in range(2):
        torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-10)
        directions = tuple(torch.randn_like(x) for x in inputs)

        def derivative(value):
            grads = torch.autograd.grad(value.sin().mean(), inputs, create_graph=True)
            return sum((g * v).sum() for g, v in zip(grads, directions))

        result, expected = derivative(result), derivative(expected)
    torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("cartesian", [False, True])
@pytest.mark.parametrize("layout", ["ir_mul", "mul_ir"])
def test_solid_harmonic_conv_matches_all_paths(
    cartesian, layout, device, double_precision
):
    from e3nn import o3

    from equivariantx.o3.paths import generate_paths

    inputs = o3.Irreps("2x0e+3x1o+2x1o+2x2e")
    harmonics = eqx.o3.harmonic_irreps(2)
    paths, outputs = generate_paths(o3.Irreps("0e+1e+1o+2e+2o"), inputs, harmonics)
    ref = o3.TensorProduct(
        inputs, harmonics, outputs, paths, shared_weights=False, internal_weights=False
    ).to(device)
    conv = eqx.o3.SolidHarmonicConv(
        inputs, outputs, 2, paths, cartesian=cartesian, layout=layout
    ).to(device)
    assert conv.weight_numel == ref.weight_numel
    conv.float().double()
    index = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 2]], device=device)
    source, target = index
    features = torch.randn(2, inputs.dim, device=device, requires_grad=True)
    weights = torch.randn(4, ref.weight_numel, device=device, requires_grad=True)
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.2, -0.4, 0.6]], device=device, requires_grad=True
    )
    y = torch.tensor(
        [[0.9, 0.3, 0.1], [0.0, 0.7, 0.3], [0.0, 0.0, 0.0]],
        device=device,
        requires_grad=True,
    )
    vector = x[source] + y[target]
    angular = o3.spherical_harmonics(
        harmonics, vector, normalize=True, normalization="component"
    )
    edges = ref(features[source], angular, weights)
    expected = edges.new_zeros(3, outputs.dim).index_add(0, target, edges)
    if cartesian:
        solid = eqx.co3.CartesianHarmonics(harmonics, False, "component").to(device)
        node = eqx.co3.ChangeOfBasis(inputs).to(device)(features)
        expected = eqx.co3.ChangeOfBasis(outputs).to(device)(expected)
    else:
        solid = eqx.o3.RegularSolidHarmonics(harmonics, "component").to(device)
        node = features
    if layout == "ir_mul":
        space = eqx.co3 if cartesian else eqx.o3
        node = space.TransposeIrrepsLayout(conv.irreps_in1).to(device)(node)
        expected = space.TransposeIrrepsLayout(conv.irreps_out).to(device)(expected)
    actual = conv(
        node, solid(x), solid(y), weights, vector.norm(dim=-1, keepdim=True), index
    )
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    args = features, weights, x, y
    probe = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, args, probe, retain_graph=True)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, probe), reference, atol=2e-11, rtol=2e-11
    )
