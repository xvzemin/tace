"""Check the angular constructions used only by the runnable examples."""

import pytest
import torch
from e3nn import o3

from equivariantx import co3
from equivariantx.examples.operators import (
    BinaryProduct,
    Interaction,
    hidden_irreps,
    instructions,
)
from equivariantx.o3.paths import generate_paths


@pytest.mark.parametrize("method", ["ictp", "ictd"])
def test_cartesian_interaction_keeps_paths_until_linear_down(method, double_precision):
    hidden = hidden_irreps(2, 2)
    edge = o3.Irreps.spherical_harmonics(2)
    paths, out = generate_paths(hidden, hidden, edge)
    layer = Interaction(method, hidden, "torch", path_spec=(paths, out))
    assert len(paths) == len(out) == 30
    assert layer.down.weight_numel == 30 * 2 * 2
    assert layer.conv.tp.project == (method == "ictp")
    assert isinstance(layer.down.projection, co3.Projector) == (method == "ictd")

    encode = co3.ChangeOfBasis(hidden, backend="torch")
    x = torch.randn(4, hidden.dim, requires_grad=True)
    vectors = torch.randn(5, 3, requires_grad=True)
    radial = torch.randn(5, 8, requires_grad=True)
    index = torch.tensor([[0, 1, 1, 3, 0], [2, 2, 0, 1, 3]])
    actual = layer(encode(x), vectors, index, radial)

    up = o3.Linear(hidden, hidden, internal_weights=False, shared_weights=True)
    down = o3.Linear(
        out.simplify(), hidden, internal_weights=False, shared_weights=True
    )
    tp = o3.TensorProduct(
        hidden, edge, out, paths, internal_weights=False, shared_weights=False
    )
    messages = tp(
        up(x, layer.up.get_weights())[index[0]],
        layer.harmonics(vectors),
        layer.radial(radial),
    )
    aggregated = x.new_zeros(4, out.dim).index_add(0, index[1], messages)
    expected = encode(down(aggregated, layer.down.get_weights()))
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    seed = torch.randn_like(expected)
    inputs = (x, vectors, radial)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, seed),
        torch.autograd.grad(expected, inputs, seed),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize("channels_right", [1, 2])
def test_arbitrary_tensor_reconstructions(channels_right, double_precision):
    hidden = hidden_irreps(2, 2)
    angular = o3.Irreps(
        [(channels_right, ir) for _, ir in o3.Irreps.spherical_harmonics(2)]
    )
    mode = "uvu" if channels_right == 1 else "uuu"
    reference = o3.TensorProduct(
        hidden,
        angular,
        hidden,
        instructions(hidden, angular, hidden, mode),
        internal_weights=False,
        shared_weights=False,
    )
    x, y, w = (
        torch.randn(3, dim, requires_grad=True)
        for dim in (hidden.dim, angular.dim, reference.weight_numel)
    )
    expected = reference(x, y, w)
    seed = torch.randn_like(expected)
    derivatives = torch.autograd.grad(expected, (x, y, w), seed)
    for method in ("o2_cgtp", "w6j_cgtp"):
        op = BinaryProduct(
            method, hidden, angular, hidden, mode, "torch", external=True
        )
        actual = op.output(op(op.left(x), op.right(y), w))
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for grad, ref in zip(torch.autograd.grad(actual, (x, y, w), seed), derivatives):
            torch.testing.assert_close(grad, ref, atol=1e-10, rtol=1e-10)


def test_planar_node_product_has_no_preferred_axis(double_precision):
    from equivariantx.examples.tetris import PlanarNodeProduct

    irreps = hidden_irreps(2, 3)
    product = PlanarNodeProduct(irreps, 3, "torch")
    x, y = torch.randn(2, 4, irreps.dim)
    expected = product(x, y)
    proper = o3.rand_matrix()
    for transform in (proper, -proper):
        d = irreps.D_from_matrix(transform)
        torch.testing.assert_close(
            product(x @ d.T, y @ d.T), expected @ d.T, atol=5e-10, rtol=5e-10
        )


def test_mirror_class_requires_an_odd_signal():
    from equivariantx.examples.tetris import classify, dataset

    _, targets = dataset("cpu")
    torch.testing.assert_close(classify(targets, targets), torch.arange(8))
    assert classify(torch.zeros_like(targets[:1]), targets).item() == -1


@pytest.mark.parametrize("method", ["o2_cgtp", "o2_linear"])
def test_source_o2_interaction(method, double_precision):
    hidden = hidden_irreps(2, 2)
    op = Interaction(method, hidden, "torch")
    if method == "o2_linear":
        from equivariantx.utils.metadata import parse_metadata

        assert len(op.conv.linears) == 1 and not op.conv.gates
        packed_width = sum((2 * l + 1) ** 2 for l in range(hidden.lmax + 1))
        for dims in ((packed_width, 1, True, False), (0, 0, False, True)):
            program = op.conv.convolution_program(*dims)
            nodes, outputs = parse_metadata(program)
            assert all(
                data != (0, "target") for code, _, _, data in nodes if code == "input"
            )
            assert outputs[0][2] == "target"
    x = torch.randn(4, hidden.dim, requires_grad=True)
    v, radial = torch.randn(3, 3), torch.randn(3, 8)
    index = torch.tensor([[2, 3, 3], [0, 0, 1]])
    y = op(x, v, index, radial)
    assert not torch.autograd.grad(y.square().sum(), x)[0][:2].count_nonzero()
    for rotation in (o3.rand_matrix(), -o3.rand_matrix()):
        d = hidden.D_from_matrix(rotation)
        torch.testing.assert_close(
            op(x @ d.T, v @ rotation.T, index, radial), y @ d.T, atol=1e-9, rtol=1e-9
        )
