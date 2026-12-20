"""Test indexed spherical O(3) linear maps and their derivatives."""

import pytest
import torch
from e3nn import o3

from equivariantx import o3 as eqx_o3


@pytest.mark.parametrize(
    "irreps_in,irreps_out", [("", "2x0e"), ("2x1o", "3x0e"), ("0x0e+2x1o", "0x1o+0e")]
)
def test_indexed_linear_disconnected(irreps_in, irreps_out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    linear = eqx_o3.Linear(
        irreps_in, irreps_out, internal_weights=False, shared_weights=False
    )
    module = eqx_o3.ElementLinear(linear, backend="cuda")
    x = torch.randn(3, linear.irreps_in.dim, device=device, requires_grad=True)
    w = torch.randn(2, linear.weight_numel, device=device, requires_grad=True)
    y = module(x, w, torch.tensor([0, 1, 0], device=device))
    assert y.shape == (3, linear.irreps_out.dim)
    assert not y.count_nonzero()
    torch.testing.assert_close(
        module(
            x, tuple(linear.weight_views(w)), torch.tensor([0, 1, 0], device=device)
        ),
        y,
    )
    for gradient in torch.autograd.grad(y.sum(), (x, w)):
        assert not gradient.count_nonzero()


@pytest.mark.parametrize("mode", ["single", "pair"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("num_experts", [1, 2])
@pytest.mark.parametrize("num_nodes", [0, 5, 35])
@pytest.mark.parametrize("expand_weights", [False, True])
def test_indexed_linear_derivatives(
    mode, device, num_experts, num_nodes, expand_weights, double_precision
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    linear = o3.Linear(
        "2x0e+0e+2x1o+1e",
        "3x0e+2x1o+1o+2o",
        internal_weights=False,
        shared_weights=False,
    )
    cls = eqx_o3.ElementLinear if num_experts == 1 else eqx_o3.MoEElementLinear
    kwargs = {"element_mode": mode}
    if num_experts != 1:
        kwargs["num_experts"] = num_experts
    module = cls(linear, backend="cuda", **kwargs)
    reference = cls(linear, backend="torch", **kwargs)
    assert reference.backend == "torch"
    assert not reference.expand_weights
    reference.expand_weights = expand_weights
    x = torch.randn(module.irreps_in.dim, num_nodes, device=device).T.requires_grad_()
    shape = (
        (3, linear.weight_numel)
        if num_experts == 1
        else (3, num_experts, linear.weight_numel)
    )
    if mode == "pair":
        shape = (3, 2, *shape[1:])
    weight = torch.randn(*shape, device=device, requires_grad=True)
    types = (torch.arange(2 * num_nodes, device=device) % 3)[::2]
    target = torch.arange(num_nodes, device=device) % 2 if mode == "pair" else None
    actual, expected = (
        module(x, weight, types, target),
        reference(x, weight, types, target),
    )
    if num_experts == 1 and num_nodes:
        selected = weight[types, target] if mode == "pair" else weight[types]
        torch.testing.assert_close(actual, linear(x, selected), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for _ in range(3):
        seed = torch.randn_like(actual)
        gradients = [
            torch.autograd.grad((y.sin() * seed).sum(), (x, weight), create_graph=True)
            for y in (actual, expected)
        ]
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        actual, expected = [
            torch.cat([g.flatten() for g in grads]) for grads in gradients
        ]
    assert not module.state_dict()


@pytest.mark.parametrize("mode", ["single", "pair"])
@pytest.mark.parametrize("experts", [1, 2])
def test_indexed_linear_capture(mode, experts, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    linear = o3.Linear(
        "2x0e+2x1o", "3x0e+2x1o", internal_weights=False, shared_weights=False
    )
    module = eqx_o3.MoEElementLinear(linear, experts, backend="cuda", element_mode=mode)
    shape = (
        (2, 3, experts, linear.weight_numel)
        if mode == "pair"
        else (2, experts, linear.weight_numel)
    )
    x = torch.randn(7, module.irreps_in.dim, device="cuda", requires_grad=True)
    weight = torch.randn(*shape, device="cuda", requires_grad=True)
    types = torch.arange(7, device="cuda") % 2
    target = torch.arange(7, device="cuda") % 3 if mode == "pair" else None

    def evaluate():
        y = module(x, weight, types, target)
        first = torch.autograd.grad(y.sin().sum(), (x, weight), create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), (x, weight))
        return y, *first, *second

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = evaluate()
    with torch.no_grad():
        x.normal_()
        weight.normal_()
        types.random_(2)
        if target is not None:
            target.random_(3)
    graph.replay()
    for a, b in zip(actual, evaluate()):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("weight_layout", ["list", "flat"])
@pytest.mark.parametrize("normalization", ["element", "path"])
@pytest.mark.parametrize("features", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_linear_e3nn(weight_layout, normalization, features, shared, double_precision):
    options = dict(
        biases=[True, False, True, False],
        instructions=[(0, 0), (1, 0), (2, 1), (1, 2), (0, 0)],
        path_normalization=normalization,
        internal_weights=shared,
        shared_weights=shared,
        **({"f_in": 2, "f_out": 3} if features else {}),
    )
    a, b = "2x0e+1x0e+3x1o", "3x0e+2x1o+1x0e+2x2e"
    reference = o3.Linear(a, b, _optimize_einsums=False, **options)
    actual = eqx_o3.Linear(a, b, weight_layout=weight_layout, **options)
    actual.load_state_dict(reference.state_dict(), strict=True)
    from equivariantx.nn.linear import weight_matrices

    for count in (0, 4):
        x = torch.randn(
            count,
            *((2,) if features else ()),
            reference.irreps_in.dim,
            requires_grad=True,
        )
        w = (
            reference.weight
            if shared
            else torch.randn(
                count,
                *((2, 3) if features else ()),
                reference.weight_numel,
                requires_grad=True,
            )
        )
        bias = (
            reference.bias
            if shared
            else torch.randn(
                *((3,) if features else ()), reference.bias_numel, requires_grad=True
            )
        )
        expected = reference(x, w, bias)
        for external in (w, weight_matrices(w, actual.weight_shapes)):
            output = actual(x, external, bias)
            torch.testing.assert_close(output, expected, atol=2e-12, rtol=2e-12)
            for left, right in zip(
                torch.autograd.grad(
                    output.sin().sum(), (x, w, bias), create_graph=True
                ),
                torch.autograd.grad(
                    expected.sin().sum(), (x, w, bias), create_graph=True
                ),
            ):
                torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-11)
        if shared:
            torch.testing.assert_close(actual(x), expected, atol=2e-12, rtol=2e-12)
    other = eqx_o3.Linear(
        a, b, weight_layout="flat" if weight_layout == "list" else "list", **options
    )
    other.load_state_dict(actual.state_dict(), strict=True)
    if shared:
        torch.testing.assert_close(other(x), actual(x), atol=0, rtol=0)


@pytest.mark.parametrize(
    "irreps_in,irreps_out",
    [("", ""), ("", "2x0e"), ("2x1o", "2x0e"), ("0x0e+2x1o", "2x0e+0x1o")],
)
@pytest.mark.parametrize("internal", [False, True])
def test_linear_disconnected(irreps_in, irreps_out, internal, double_precision):
    linear = eqx_o3.Linear(irreps_in, irreps_out, internal_weights=internal)
    flat = eqx_o3.Linear(
        irreps_in, irreps_out, internal_weights=internal, weight_layout="flat"
    )
    flat.load_state_dict(linear.state_dict(), strict=True)
    linear.load_state_dict(flat.state_dict(), strict=True)
    x = torch.randn(3, linear.irreps_in.dim, requires_grad=True)
    output = linear(x)
    assert output.shape == (3, linear.irreps_out.dim)
    assert not output.count_nonzero()
    for gradient in torch.autograd.grad(output.sum(), (x, *linear.parameters())):
        assert not gradient.count_nonzero()


def test_linear_equivariance(double_precision):
    layer = eqx_o3.Linear("2x0e+3x0o+2x1e+2x1o", "3x0e+2x0o+4x1e+1x1o", biases=True)
    x = torch.randn(5, layer.irreps_in.dim)
    for parity in (1, -1):
        rotation = parity * o3.rand_matrix()
        torch.testing.assert_close(
            layer(x @ layer.irreps_in.D_from_matrix(rotation).T),
            layer(x) @ layer.irreps_out.D_from_matrix(rotation).T,
        )
    if not hasattr(o3.Irrep("0e"), "t"):
        return
    layer = eqx_o3.Linear(
        "2x0ee+3x0eo+2x1oe+2x1oo", "3x0ee+2x0eo+4x1oe+1x1oo", biases=True
    )
    before = torch.cat(
        [torch.full((entry.dim,), entry.ir.t) for entry in layer.irreps_in]
    )
    after = torch.cat(
        [torch.full((entry.dim,), entry.ir.t) for entry in layer.irreps_out]
    )
    torch.testing.assert_close(layer(x * before), layer(x) * after)
