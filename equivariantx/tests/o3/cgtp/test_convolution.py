"""Test sparse spherical Clebsch–Gordan convolution and path weights."""

import os

import pytest
import torch
from e3nn import o3

import equivariantx as eqx
from equivariantx import o2
from equivariantx.ops import config
from equivariantx.tests.o2.aligned.test_convolution import (
    test_streaming_projected_tiles as check_streaming_projected_tiles,
)
from equivariantx.tests.utils.convolution import (
    assert_native_autograd,
    layout,
    reference,
    tensor_product,
)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("num_nodes", [0, 1, 4])
def test_bipartite_direct_weights_and_attributes(backend, num_nodes, double_precision):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = "cuda" if backend == "cuda" else "cpu"
    tp = tensor_product().to(device)
    conv = eqx.o3.O3TensorProductConv(tp, backend=backend).to(device)
    assert "-> 6x1o+2x2e," in repr(conv)
    assert str(conv.irreps_out) == "3x1o+3x1o+2x2e"
    # Two different periodic images share a halo source and receiver; owner 3
    # has no neighbors. Halo source 6 must still receive both adjoints.
    edges = torch.tensor([[6, 4, 6, 1, 6, 0], [2, 0, 2, 0, 1, 2]], device=device)
    edges = edges[:, edges[1] < num_nodes].contiguous()
    vector = torch.randn(edges.size(1), 3, device=device, requires_grad=True)
    x = torch.randn(7, tp.irreps_in1.dim, device=device, requires_grad=True)
    attrs = layout(
        o3.spherical_harmonics(tp.irreps_in2, vector, True, "component"), tp.irreps_in2
    )
    w = torch.randn(edges.size(1), tp.weight_numel, device=device, requires_grad=True)
    projection = w.new_empty(0, tp.weight_numel)
    actual = conv(x, attrs, w, projection, edges, num_nodes=num_nodes)
    expected = reference(tp, x, attrs, w, projection, edges)[:num_nodes]
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    for _ in range(2 if num_nodes else 1):
        seed = torch.randn_like(actual)
        gradients = [
            torch.autograd.grad(
                (v.sin() * seed).sum(), (x, vector, w), create_graph=True
            )
            for v in (actual, expected)
        ]
        torch.testing.assert_close(*gradients, atol=1e-9, rtol=1e-9)
        actual, expected = [torch.cat([g.flatten() for g in gs]) for gs in gradients]


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_projection_workspace_validation(invalid):
    tp = tensor_product()
    with pytest.raises(ValueError, match="projection_workspace_bytes"):
        eqx.o3.O3TensorProductConv(tp, projection_workspace_bytes=invalid)
    conv = eqx.o3.O3TensorProductConv(tp)
    with pytest.raises(ValueError, match="projection_workspace_bytes"):
        conv(None, None, None, None, None, projection_workspace_bytes=invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection workspace")
def test_projection_workspace_per_call(monkeypatch, double_precision):
    from equivariantx.ops.common.cuda.o3 import convolution as kernel

    # Make the uncapped provider use the wide-primal GEMM shortcut. Capped
    # calls must instead tile both that projection and its mixed adjoints.
    monkeypatch.setattr(config, "RADIAL_PROJECT_MIN_WIDTH", 1)
    tp = tensor_product().cuda()
    layer = eqx.o3.O3TensorProductConv(
        tp, backend="cuda", projection_workspace_bytes=256
    ).cuda()
    default = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    index = torch.randint(5, (2, 27), device="cuda")
    values = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (5, tp.irreps_in1.dim),
            (27, tp.irreps_in2.dim),
            (27, 5),
            (5, tp.weight_numel),
        )
    )
    budget_log = []
    project = kernel.project

    def observe(*args, **kwargs):
        budget_log.append(kwargs["workspace_bytes"])
        return project(*args, **kwargs)

    monkeypatch.setattr(kernel, "project", observe)
    a = layer(*values, index)
    b = layer(*values, index, projection_workspace_bytes=512)
    c = default(*values, index)
    assert budget_log == [256, 512]
    # Reverse in a different order while all three forward graphs are live.
    for y, budget in ((b, 512), (c, None), (a, 256)):
        expected = reference(tp, *values, index)
        torch.testing.assert_close(y, expected, atol=1e-10, rtol=1e-10)
        budget_log.clear()
        g, ref_g = [
            torch.autograd.grad(t.square().mean(), values[1], create_graph=True)[0]
            for t in (y, expected)
        ]
        torch.testing.assert_close(g, ref_g, atol=1e-10, rtol=1e-10)
        assert set(budget_log) == ({budget} if budget is not None else set())
        budget_log.clear()
        second = [torch.autograd.grad(t.square().mean(), values) for t in (g, ref_g)]
        torch.testing.assert_close(*second, atol=1e-10, rtol=1e-10)
        assert set(budget_log) == ({budget} if budget is not None else set())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Torch GPU contraction")
@pytest.mark.parametrize("mode", ["last", "full"])
def test_shared_angular_matrices_preserve_paths(mode, double_precision):
    tp = o3.TensorProduct(
        "16x1o+16x1o+2x1o+16x0e",
        "1o+2x1o+0e",
        "16x0e+16x1e+16x2e+16x0e+2x0e+16x1o",
        [
            (0, 0, 0, "uvu", True),
            (0, 0, 1, "uvu", False),
            (0, 0, 2, "uvu", True),
            (1, 0, 0, "uvu", True),
            (0, 0, 3, "uvu", True),
            (0, 1, 0, "uvu", True),
            (2, 0, 4, "uvu", True),
            (0, 2, 5, "uvu", True),
            (3, 0, 5, "uvu", True),
        ],
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="torch", radial_mode=mode).cuda()
    assert len(conv.angular_groups) == 4
    index = torch.tensor([[0, 2, 1, 0], [1, 1, 0, 2]], device="cuda")
    arguments = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in [
            (5, tp.irreps_in1.dim),
            (4, tp.irreps_in2.dim),
            (4, 4),
            (4, tp.weight_numel),
        ]
    )
    actual = conv(*arguments, index)
    expected = reference(tp, *arguments, index)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    for _ in range(3):
        direction = torch.randn_like(actual) / actual.numel() ** 0.5
        grads = [
            torch.autograd.grad(
                (value.sin() * direction).sum(), arguments, create_graph=True
            )
            for value in (actual, expected)
        ]
        torch.testing.assert_close(*grads, atol=1e-10, rtol=1e-10)
        actual, expected = [
            torch.cat([g.flatten() for g in values]) for values in grads
        ]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_path_weights(device, double_precision, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    tp = o3.TensorProduct(
        "16x0e+16x1o",
        "0e+1o",
        "16x2e+16x1o+16x0e",
        [(1, 1, 2, "uvu", True), (0, 1, 1, "uvu", True), (1, 1, 0, "uvu", True)],
        shared_weights=False,
        internal_weights=False,
    ).to(device)
    op = eqx.o3.O3TensorProductConv(tp, backend="torch").to(device)
    assert op.packed_angles is not None
    assert not any(name.startswith("packed_") for name in op.state_dict())
    idx = torch.tensor([[0, 1, 2, 1], [2, 2, 1, 0]], device=device)
    x, a, r, p = (
        torch.randn(*shape, device=device, requires_grad=True)
        for shape in [
            (3, tp.irreps_in1.dim),
            (1, tp.irreps_in2.dim),
            (4, 5),
            (5, tp.weight_numel),
        ]
    )
    actual = op(x, a, r, p, idx)
    expected = reference(tp, x, a.expand(4, -1), r, p, idx)
    monkeypatch.setattr(config, "TORCH_EDGE_TILE_BYTES", 1)
    torch.testing.assert_close(op(x, a, r, p, idx), expected)
    for order in range(3):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
        if order < 2:
            seed = torch.randn_like(actual) / actual.numel() ** 0.5
            actual, expected = (
                torch.cat(
                    [
                        g.flatten()
                        for g in torch.autograd.grad(
                            (y.sin() * seed).sum(),
                            (x, a, r, p),
                            create_graph=True,
                        )
                    ]
                )
                for y in (actual, expected)
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU angular matrices")
def test_high_degree_angular_matrix(double_precision, monkeypatch):
    monkeypatch.setattr(config, "TORCH_CG_ANGULAR_WIDTH_RATIO", 24)
    tp = o3.TensorProduct(
        "16x6e",
        "6e",
        "16x0e+16x2e+16x4e+16x6e",
        [(0, 0, i, "uvu", True) for i in range(4)],
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    layer = eqx.o3.O3TensorProductConv(tp, backend="torch").cuda()
    assert len(layer.angular_groups) == 1
    edges = torch.tensor([[0, 2, 1], [1, 1, 0]], device="cuda")
    args = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (3, tp.irreps_in1.dim),
            (3, tp.irreps_in2.dim),
            (3, 5),
            (5, tp.weight_numel),
        )
    )
    actual, expected = layer(*args, edges), reference(tp, *args, edges)
    for _ in range(2):
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
        v = torch.randn_like(actual) / actual.numel() ** 0.5
        actual, expected = [
            torch.cat(
                [
                    g.flatten()
                    for g in torch.autograd.grad(
                        (y.sin() * v).sum(), args, create_graph=True
                    )
                ]
            )
            for y in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("rows", [0, 1, 9])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("copies", [2, 4])
def test_o3_rowwise_tensor_product(rows, shared, copies, device, double_precision):
    tp = o3.TensorProduct(
        "+".join(["3x1o"] * copies + ["2x0e"]),
        "2x1o+0e",
        "3x0e+3x1e+3x2e+2x1o",
        [(i, 0, k, "uvu", k != 1) for i in range(copies) for k in range(3)]
        + [(copies, 0, 3, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
    ).to(device)
    conv = eqx.o3.O3TensorProductConv(tp, batch_paths=True, backend="cuda").to(device)
    inputs = [
        torch.randn(*shape, device=device, requires_grad=True)
        for shape in (
            (rows, tp.irreps_in1.dim),
            (1 if shared else rows, tp.irreps_in2.dim),
            (1 if shared else rows, tp.weight_numel),
        )
    ]
    projection = inputs[0].new_empty(0, tp.weight_numel)
    actual = conv(*inputs, projection, None)
    expected = conv.reference(*inputs, projection, None, rows)
    reference = layout(
        tp(
            layout(inputs[0], tp.irreps_in1, inverse=True),
            layout(inputs[1], tp.irreps_in2, inverse=True),
            inputs[2],
        ),
        tp.irreps_out,
    )
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for _ in range(3):
        seed = torch.randn_like(actual)
        gradients = [
            torch.autograd.grad((value.sin() * seed).sum(), inputs, create_graph=True)
            for value in (actual, expected)
        ]
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
        actual, expected = [torch.cat([g.flatten() for g in gs]) for gs in gradients]


@pytest.mark.parametrize("implementation", ["o3", "o2"])
def test_partitioned_paths(monkeypatch, double_precision, implementation):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if implementation == "o3":
        from equivariantx.ops.common.cuda.o3 import convolution
    else:
        from equivariantx.ops.common.cuda.o2_o3 import convolution

    monkeypatch.setattr(convolution, "SOURCE_SIZE_LIMIT", 0)
    convolution.execution_plan.cache_clear()
    try:
        if implementation == "o3":
            test_o3_rowwise_tensor_product(9, False, 4, "cuda", double_precision)
        else:
            check_streaming_projected_tiles(monkeypatch, 1, 35)
    finally:
        convolution.execution_plan.cache_clear()


@pytest.mark.parametrize("edges", [0, 4])
@pytest.mark.parametrize(
    "algorithm",
    [
        "o3",
        "cartesian",
        "generator",
        "recurrence",
        "cg",
        "wigner",
        "uu_wigner",
        "uu_transverse",
    ],
)
@pytest.mark.parametrize("ordinary", [False, True])
def test_torch_scalar_direction_gradient(
    algorithm, edges, ordinary, double_precision, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from equivariantx import co3

    monkeypatch.setattr(config, "TORCH_REFERENCE", ordinary)

    args = ("2x0e", "0e", "2x0e", [(0, 0, 0, "uvu", True)])
    options = dict(internal_weights=False, shared_weights=False)
    if algorithm.startswith("uu"):
        frame = o2.LocalFrame("2x0e")
        linear = o2.UuLinear(frame.irreps_out, frame.irreps_out, 2)
        module = eqx.o2.UuO2TensorProductConv(frame, linear, frame, backend="torch")
    elif algorithm == "o3":
        module = eqx.o3.O3TensorProductConv(
            o3.TensorProduct(*args, **options), backend="torch"
        )
    elif algorithm == "cartesian":
        module = eqx.co3.CartesianTensorProductConv(
            co3.TensorProduct(*args, **options), backend="torch"
        )
    else:
        module = eqx.o2.O2O3TensorProductConv(
            o2.O3TensorProduct(*args, **options), backend="torch", method=algorithm
        )
    module = module.cuda()
    x = torch.randn(3, 2, device="cuda", requires_grad=True)
    vectors = torch.randn(edges, 3, device="cuda", requires_grad=True)
    radial = torch.randn(edges, 3, device="cuda", requires_grad=True)
    projection = torch.randn(3, module.weight_numel, device="cuda", requires_grad=True)
    amplitude = torch.randn(edges, 1, device="cuda", requires_grad=True)
    index = torch.randint(3, (2, edges), device="cuda")
    if algorithm in ("o3", "cartesian"):
        actual = module(
            x, None, radial, projection, index, vectors=vectors, amplitudes=amplitude
        )
    else:
        evaluate = module.forward_wigner if algorithm == "uu_wigner" else module
        actual = evaluate(
            x, radial, projection, None, amplitude, index, 3, vectors=vectors
        )
    if ordinary:
        assert_native_autograd(actual)
    grads = torch.autograd.grad(
        actual.square().sum(), (x, radial, projection, vectors, amplitude)
    )
    torch.testing.assert_close(grads[3], torch.zeros_like(vectors))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("normalization", ["integral", "component", "norm"])
@pytest.mark.parametrize("shared,direct", [(False, False), (True, True)])
def test_o3_cartesian_derivatives(
    device, normalization, shared, direct, double_precision
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tp = o3.TensorProduct(
        "3x1o+3x2e",
        "2x1o+2e",
        "3x1o+3x2e+3x3o",
        [
            (0, 0, 1, "uvu", True),
            (1, 0, 0, "uvu", True),
            (1, 0, 2, "uvu", True),
            (1, 1, 1, "uvu", False),
        ],
        internal_weights=False,
        shared_weights=False,
    ).to(device)
    conv = eqx.o3.O3TensorProductConv(
        tp, normalization=normalization, backend="cuda"
    ).to(device)
    reference = eqx.o3.O3TensorProductConv(
        tp, normalization=normalization, backend="torch"
    ).to(device)
    edges = torch.randint(4, (2, 9), device=device)
    x = torch.randn(4, tp.irreps_in1.dim, device=device, requires_grad=True)
    vectors = torch.randn(9, 3, device=device, requires_grad=True)
    amplitudes = torch.randn(1 if shared else 9, 3, device=device, requires_grad=True)
    radial = torch.randn(
        1 if shared else 9,
        tp.weight_numel if direct else 4,
        device=device,
        requires_grad=True,
    )
    projection = torch.randn(
        0 if direct else 4, tp.weight_numel, device=device, requires_grad=True
    )
    inputs = x, vectors, amplitudes, radial, projection
    actual = conv(
        x, None, radial, projection, edges, vectors=vectors, amplitudes=amplitudes
    )
    expected = reference(
        x, None, radial, projection, edges, vectors=vectors, amplitudes=amplitudes
    )
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    for _ in range(3):
        seed = torch.randn_like(actual) / max(1, actual.numel()) ** 0.5
        a = torch.autograd.grad((actual.sin() * seed).sum(), inputs, create_graph=True)
        b = torch.autograd.grad(
            (expected.sin() * seed).sum(), inputs, create_graph=True
        )
        for value, target in zip(a, b):
            torch.testing.assert_close(value, target, atol=3e-9, rtol=3e-9)
        actual, expected = (
            torch.cat([value.flatten() for value in values]) for values in (a, b)
        )


@pytest.mark.parametrize("implementation", ["o3", "o2"])
@pytest.mark.parametrize("channels", [3, 64])
def test_reverse_edge_convolution(implementation, channels, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(105)
    args = (
        f"{channels}x1o",
        "1o+3o",
        f"{channels}x0e+{channels}x2e+{channels}x4e",
        [
            (0, 0, 0, "uvu", True),
            (0, 1, 1, "uvu", True),
            (0, 1, 2, "uvu", True),
        ],
    )
    options = dict(internal_weights=False, shared_weights=False)
    tp = o3.TensorProduct(*args, **options).cuda()
    reference = eqx.o3.O3TensorProductConv(tp, backend="torch").cuda()
    module = (
        eqx.o3.O3TensorProductConv(tp, backend="cuda")
        if implementation == "o3"
        else eqx.o2.O2O3TensorProductConv(
            o2.O3TensorProduct(*args, **options), backend="cuda"
        )
    ).cuda()
    # Repeated endpoints with distinct images, a self-image, duplicates and
    # one unmatched edge. Every directed edge has independent radial weights.
    pairs = torch.tensor([[0, 0, 1, 2], [1, 1, 2, 2]], device="cuda")
    edges = torch.cat(
        (pairs, pairs.flip(0), pairs[:, :1], pairs.flip(0)[:, :1], pairs[:, 2:3]),
        dim=1,
    )
    r = torch.randn(4, 3, device="cuda")
    vectors = torch.cat((r, -r, r[:1], -r[:1], r[2:3] * 2)).requires_grad_()
    x = torch.randn(3, tp.irreps_in1.dim, device="cuda", requires_grad=True)
    amplitudes = torch.randn(11, 2, device="cuda", requires_grad=True)
    radial = torch.randn(11, 4, device="cuda", requires_grad=True)
    projection = torch.randn(4, tp.weight_numel, device="cuda", requires_grad=True)
    inputs = x, vectors, amplitudes, radial, projection
    expected = reference(
        x, None, radial, projection, edges, vectors=vectors, amplitudes=amplitudes
    )
    if implementation == "o3":
        actual = module(
            x, None, radial, projection, edges, vectors=vectors, amplitudes=amplitudes
        )
    else:
        frame = o2.WignerD(4, 4, method="recursive").cuda()
        actual = module(
            x,
            radial,
            projection,
            frame.forward_packed(vectors.detach()),
            amplitudes,
            edges,
            3,
            vectors=vectors,
        )
    for _ in range(3):
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
        seed = torch.randn_like(actual) / max(1, actual.numel()) ** 0.5
        actual, expected = [
            torch.cat(
                [
                    g.flatten()
                    for g in torch.autograd.grad(
                        (value.sin() * seed).sum(), inputs, create_graph=True
                    )
                ]
            )
            for value in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize(
    "implementation,symmetric_inputs",
    [("o3", False), ("co3", False), ("co3", True), ("compact", True)],
)
def test_o3_cartesian_compile_and_empty_graph(
    double_precision, implementation, symmetric_inputs
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from equivariantx import co3

    torch._dynamo.reset()

    cartesian = implementation != "o3"
    tp_cls = co3.TensorProduct if cartesian else o3.TensorProduct
    conv_cls = (
        eqx.co3.CartesianTensorProductConv if cartesian else eqx.o3.O3TensorProductConv
    )
    tp = tp_cls(
        "2x2e" if cartesian else "2x1o",
        "2e" if cartesian else "1o",
        "2x0e+2x2e",
        [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
        **({"project": False} if implementation == "compact" else {}),
    ).cuda()
    kwargs = {"symmetric_inputs": symmetric_inputs} if cartesian else {}
    if implementation == "compact":
        kwargs.update(input_basis="spherical", compact_output=True)
    conv = conv_cls(tp, normalize=False, **kwargs).cuda()
    reference = conv_cls(tp, normalize=False, backend="torch", **kwargs).cuda()
    if implementation == "compact":
        from equivariantx.co3.conv.linear import Linear

        linear = Linear(tp.irreps_out, tp.irreps_out, conv.harmonic_output_index).cuda()
    else:
        linear = torch.nn.Identity()

    def operation(x, radial, projection, edges, vectors, amplitudes):
        return linear(
            conv(
                x,
                None,
                radial,
                projection,
                edges,
                vectors=vectors,
                amplitudes=amplitudes,
            )
        )

    compiled = torch.compile(
        operation, backend="aot_eager", fullgraph=True, dynamic=True
    )
    for nodes, edges_count in ((3, 1), (3, 7), (3, 0), (0, 0)):
        edges = torch.randint(max(1, nodes), (2, edges_count), device="cuda")
        input_dim = (
            tp.irreps_in1.spherical().dim
            if implementation == "compact"
            else tp.irreps_in1.dim
        )
        x = torch.randn(nodes, input_dim, device="cuda", requires_grad=True)
        vectors = torch.randn(edges_count, 3, device="cuda", requires_grad=True)
        radial = torch.randn(edges_count, 2, device="cuda", requires_grad=True)
        projection = torch.randn(2, tp.weight_numel, device="cuda", requires_grad=True)
        amplitudes = torch.randn(edges_count, 1, device="cuda", requires_grad=True)
        inputs = x, vectors, radial, projection, amplitudes
        actual = compiled(x, radial, projection, edges, vectors, amplitudes)
        expected = linear(
            reference(
                x,
                None,
                radial,
                projection,
                edges,
                vectors=vectors,
                amplitudes=amplitudes,
            )
        )
        torch.testing.assert_close(actual, expected, atol=3e-12, rtol=3e-12)
        a = torch.autograd.grad(actual.square().sum(), inputs)
        b = torch.autograd.grad(expected.square().sum(), inputs)
        for value, target in zip(a, b):
            torch.testing.assert_close(value, target, atol=3e-11, rtol=3e-11)


@pytest.mark.parametrize(
    "device,backend,ordinary",
    [
        ("cpu", "torch", False),
        ("cpu", "torch", True),
        ("cuda", "torch", False),
        ("cuda", "torch", True),
        ("cuda", "cuda", False),
    ],
)
@pytest.mark.parametrize(
    "shared,direct,merge,unweighted",
    [
        (False, False, False, False),
        (True, False, True, False),
        (False, True, True, True),
    ],
)
def test_values_and_recursive_derivatives(
    device,
    backend,
    ordinary,
    shared,
    direct,
    merge,
    unweighted,
    double_precision,
    monkeypatch,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setattr(config, "TORCH_REFERENCE", ordinary)
    tp = tensor_product(merge=merge, unweighted=unweighted).to(device)
    conv = eqx.o3.O3TensorProductConv(tp, backend=backend).to(device)
    edges = torch.randint(5, (2, 19), device=device)
    x = torch.randn(5, tp.irreps_in1.dim, device=device, requires_grad=True)
    attrs = torch.randn(
        1 if shared else 19, tp.irreps_in2.dim, device=device, requires_grad=True
    )
    radial = torch.randn(
        1 if shared else 19,
        tp.weight_numel if direct else 4,
        device=device,
        requires_grad=True,
    )
    projection = torch.randn(
        0 if direct else 4, tp.weight_numel, device=device, requires_grad=True
    )
    inputs = (x, attrs, radial) if direct else (x, attrs, radial, projection)
    actual = conv(x, attrs, radial, projection, edges)
    expected = reference(tp, x, attrs, radial, projection, edges)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    if ordinary:
        assert_native_autograd(actual)
    for _ in range(3):
        seed = torch.randn_like(actual) / actual.numel() ** 0.5
        a = torch.autograd.grad((actual.sin() * seed).sum(), inputs, create_graph=True)
        b = torch.autograd.grad(
            (expected.sin() * seed).sum(), inputs, create_graph=True
        )
        for value, target in zip(a, b):
            torch.testing.assert_close(value, target, atol=2e-10, rtol=2e-10)
        actual, expected = (
            torch.cat([value.flatten() for value in values]) for values in (a, b)
        )
        if ordinary:
            assert_native_autograd(actual)


@pytest.mark.parametrize("channels", [1, 32, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_degrees_and_channels(channels, dtype, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.set_default_dtype(dtype)
    tp = o3.TensorProduct(
        f"{channels}x3o",
        "2e",
        f"{channels}x3o+{channels}x5o",
        [(0, 0, 0, "uvu", True), (0, 0, 1, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    edges = torch.randint(7, (2, 33), device="cuda")
    # Noncontiguous operands are accepted without changing their derivatives.
    x = torch.randn(tp.irreps_in1.dim, 7, device="cuda").T.requires_grad_()
    attrs = torch.randn(tp.irreps_in2.dim, 33, device="cuda").T.requires_grad_()
    radial = torch.randn(8, 33, device="cuda").T.requires_grad_()
    projection = torch.randn(tp.weight_numel, 8, device="cuda").T.requires_grad_()
    args = x, attrs, radial, projection
    actual, expected = conv(*args, edges), reference(tp, *args, edges)
    tolerance = 2e-4 if dtype == torch.float32 else 2e-11
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    a = torch.autograd.grad(actual.square().mean(), args)
    b = torch.autograd.grad(expected.square().mean(), args)
    for value, target in zip(a, b):
        torch.testing.assert_close(value, target, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA radial projection")
@pytest.mark.parametrize("channels,width", [(64, 64), (128, 128), (256, 64)])
def test_projected_path_tiles(channels, width, monkeypatch, request):
    from equivariantx.o3.paths import generate_paths
    from equivariantx.ops.common.cuda.o3 import convolution

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM 120")
    if torch.are_deterministic_algorithms_enabled():
        pytest.skip("Requires atomic reductions")
    previous = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(previous))
    torch.set_float32_matmul_precision("high")
    if (
        not torch.backends.cuda.matmul.allow_tf32
        or os.getenv("NVIDIA_TF32_OVERRIDE") == "0"
    ):
        pytest.skip("TF32 disabled by driver")

    attrs = o3.Irreps.spherical_harmonics(2)
    features = o3.Irreps([(channels, ir) for _, ir in attrs])
    instructions, out = generate_paths(attrs, features, attrs)
    tp = o3.TensorProduct(
        features, attrs, out, instructions, internal_weights=False, shared_weights=False
    )
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda").float().cuda()
    # Exercise both a partial edge tile and the unpaired eleventh path.
    edges = torch.randint(1023, (2, 32769), device="cuda")
    args = tuple(
        torch.randn(*shape, device="cuda", dtype=torch.float32).requires_grad_()
        for shape in (
            (1024, features.dim),
            (32769, attrs.dim),
            (32769, width),
            (width, tp.weight_numel),
        )
    )
    expected = conv(
        *args, edges, projection_workspace_bytes=convolution.WORKSPACE_BYTES
    )
    with torch.no_grad(), monkeypatch.context() as patch:
        patch.setattr(convolution, "project", lambda *a, **kw: pytest.fail("unfused"))
        torch.testing.assert_close(conv(*args, edges), expected, rtol=2e-5, atol=1e-4)
        x, y, h, w = args
        bias = torch.randn_like(w[0])
        z = torch.zeros_like(expected)
        call = ((4,), (x, h, w, y, z), (z,), False)
        assert convolution.try_projection(conv.kernel_metadata, *edges, call, bias=bias)
        ref = conv(x, y, torch.addmm(bias, h, w), w[:0], edges)
        torch.testing.assert_close(z, ref, rtol=2e-5, atol=1e-4)
    actual = conv(*args, edges)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-4)
    seed = torch.randn_like(actual) / 32
    grads = [
        torch.autograd.grad(y, args, seed, create_graph=True)
        for y in (actual, expected)
    ]
    torch.testing.assert_close(*grads, rtol=2e-5, atol=1e-4)
    vectors = tuple(torch.randn_like(x) / 8 for x in args)
    second = [torch.autograd.grad(g, args, vectors) for g in grads]
    torch.testing.assert_close(*second, rtol=2e-5, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA segmented CGTP")
@pytest.mark.parametrize("channels,paths", [(32, 2), (64, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_segmented_paths_keep_periodic_edges_and_empty_nodes(channels, paths, dtype):
    from equivariantx.ops.common.cuda.o3.segmented import (
        contract_segments,
        incoming_segments,
    )

    tp = o3.TensorProduct(
        f"{channels}x1o",
        "1o",
        [(channels, "0e"), (channels, "2e")] * (paths // 2),
        [(0, 0, i, "uvu", True) for i in range(paths)],
        internal_weights=False,
        shared_weights=False,
    ).to(device="cuda", dtype=dtype)
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    index = torch.tensor([[1, 0, 1, 1, 0, 0], [0, 1, 0, 0, 1, 1]], device="cuda")
    rows = torch.tensor([0, 1, 2, 2, 0, 3], device="cuda")
    x = torch.randn(3, 3 * channels, device="cuda", dtype=dtype)
    y = x.new_empty(6, 3).normal_()
    w = x.new_empty(4, tp.weight_numel).normal_()
    expected = conv(x, y, w[rows], w.new_empty(0, tp.weight_numel), index)
    for split, images in ((0, 0), (2, 0), (0, 3)):
        segments = incoming_segments(*index, len(x), split=split, min_images=images)
        result = torch.full_like(expected, 0.0 if split or images else torch.nan)
        contract_segments(
            conv.kernel_metadata, index[0], x, y, w, result, rows, *segments
        )
        tolerance = 2e-5 if dtype == torch.float32 else 2e-12
        torch.testing.assert_close(result, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("edge_count", [35, 1031])
def test_cuda_unequal_channels(edge_count, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(17)
    irreps = o3.Irreps("3x0e + 33x1o + 65x2e")
    harmonics = o3.Irreps("0e + 1o + 2e")
    outputs, instructions = [], []
    for i, (mul, ir1) in enumerate(irreps):
        for j, (_, ir2) in enumerate(harmonics):
            for ir in ir1 * ir2:
                if ir.l <= 2:
                    instructions.append((i, j, len(outputs), "uvu", True))
                    outputs.append((mul, ir))
    tp = o3.TensorProduct(
        irreps,
        harmonics,
        outputs,
        instructions,
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    module = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    edges = torch.randint(7, (2, edge_count), device="cuda")
    inputs = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (7, irreps.dim),
            (edge_count, harmonics.dim),
            (edge_count, 3),
            (3, tp.weight_numel),
        )
    )
    actual, expected = module(*inputs, edges), reference(tp, *inputs, edges)
    for _ in range(3):
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
        seed = torch.randn_like(actual) / actual.numel() ** 0.5
        actual, expected = (
            torch.cat(
                [
                    value.flatten()
                    for value in torch.autograd.grad(
                        (value.sin() * seed).sum(), inputs, create_graph=True
                    )
                ]
            )
            for value in (actual, expected)
        )
    torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)


def test_cuda_requested_gradients(monkeypatch, double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from equivariantx.ops.common.cuda.runtime import runtime

    tp = tensor_product().cuda()
    module = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    edges = torch.randint(4, (2, 13), device="cuda")
    inputs = tuple(
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (4, tp.irreps_in1.dim),
            (13, tp.irreps_in2.dim),
            (13, 3),
            (3, tp.weight_numel),
        )
    )
    masks = []
    query = runtime().gradient_mask

    def record(offset, count):
        mask = query(offset, count)
        masks.append(mask)
        return mask

    monkeypatch.setattr(runtime(), "gradient_mask", record)
    actual, expected = module(*inputs, edges), reference(tp, *inputs, edges)
    actual = torch.autograd.grad(actual.sin().sum(), inputs[0], create_graph=True)[0]
    expected = torch.autograd.grad(expected.sin().sum(), inputs[0], create_graph=True)[
        0
    ]
    assert masks[0] == [True, False, False, False, False]
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    # Pruning an unrequested first adjoint must preserve mixed derivatives.
    actual = torch.autograd.grad(actual.square().sum(), inputs)
    expected = torch.autograd.grad(expected.square().sum(), inputs)
    for value, target in zip(actual, expected):
        torch.testing.assert_close(value, target, atol=2e-9, rtol=2e-9)


def test_empty_and_unsupported(double_precision):
    tp = tensor_product()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda")
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        inputs = [
            torch.randn(shape, device=device, requires_grad=True)
            for shape in (
                (0, tp.irreps_in1.dim),
                (0, tp.irreps_in2.dim),
                (0, 3),
                (3, tp.weight_numel),
            )
        ]
        result = conv.to(device)(
            *inputs, torch.empty(2, 0, dtype=torch.long, device=device)
        )
        assert result.shape == (0, tp.irreps_out.dim)
        for value in torch.autograd.grad(result.sum(), inputs):
            assert not value.count_nonzero()
    with pytest.raises(ValueError, match="backend"):
        eqx.o3.O3TensorProductConv(tp, backend="triton")
    with pytest.raises(NotImplementedError, match="uvu"):
        eqx.o3.O3TensorProductConv(
            o3.FullyConnectedTensorProduct("0e", "0e", "0e"), backend="cuda"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_full_radial_replay_reads_new_graph_and_weights(monkeypatch, double_precision):
    from collections import OrderedDict

    from equivariantx.ops.common.cuda import graph

    monkeypatch.setenv("EQX_USE_CUDA_GRAPH", "1")
    monkeypatch.setattr(graph, "MIN_EDGES", 1)
    monkeypatch.setattr(graph, "_GRAPHS", OrderedDict())
    monkeypatch.setattr(graph, "_CANDIDATES", OrderedDict())
    tp = tensor_product().cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda", radial_mode="full").cuda()
    network = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.SiLU()).cuda()
    x, attrs, basis, weight = (
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (5, tp.irreps_in1.dim),
            (23, tp.irreps_in2.dim),
            (23, 3),
            (8, tp.weight_numel),
        )
    )
    index = torch.empty(2, 23, dtype=torch.long, device="cuda")
    variables = (x, attrs, basis, weight, *network.parameters())

    def derivatives(y):
        energy = y.square().mean()
        forces = torch.autograd.grad(energy, (attrs, basis), create_graph=True)
        grads = torch.autograd.grad(
            energy + sum(f.square().mean() for f in forces), variables
        )
        return y, *forces, *grads

    for i in range(5):
        with torch.no_grad():
            index.random_(5)
            for value in variables:
                value.uniform_(-1, 1)
        actual = derivatives(
            conv(x, attrs, basis, weight, index, radial_network=network)
        )
        expected = derivatives(reference(tp, x, attrs, network(basis), weight, index))
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
        if i == 3:
            held = actual[0].detach()
            snapshot = held.clone()
    assert any(key[0] == "edge_program" for key in graph._GRAPHS)
    torch.testing.assert_close(held, snapshot, rtol=0, atol=0)


def test_compile_and_cuda_graph(double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tp = tensor_product().cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    compiled = torch.compile(conv, backend="aot_eager", fullgraph=True, dynamic=True)
    for count in (17, 23, 0):
        args = [
            torch.randn(shape, device="cuda", requires_grad=True)
            for shape in (
                (5, tp.irreps_in1.dim),
                (count, tp.irreps_in2.dim),
                (count, 4),
                (4, tp.weight_numel),
            )
        ]
        edges = torch.randint(5, (2, count), device="cuda")
        actual, expected = compiled(*args, edges), conv(*args, edges)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(
            torch.autograd.grad(actual.square().sum(), args),
            torch.autograd.grad(expected.square().sum(), args),
        ):
            torch.testing.assert_close(a, b)

    args = [
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (5, tp.irreps_in1.dim),
            (17, tp.irreps_in2.dim),
            (17, 4),
            (4, tp.weight_numel),
        )
    ]
    edges = torch.randint(5, (2, 17), device="cuda")

    def evaluate():
        output = conv(*args, edges)
        gradient = torch.autograd.grad(output.square().sum(), args, create_graph=True)
        second = torch.autograd.grad(
            sum(value.square().sum() for value in gradient), args
        )
        return output, *gradient, *second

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
        for value in args:
            value.normal_()
        edges.random_(5)
    graph.replay()
    for a, b in zip(actual, evaluate()):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-10)


@pytest.mark.parametrize("channels", [3, 65])
@pytest.mark.parametrize("radial_channels", [5, 1024])
@pytest.mark.parametrize(
    "shared_attrs,shared_radial",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_o3_chunked_shared_gradients(
    monkeypatch,
    channels,
    shared_attrs,
    shared_radial,
    radial_channels,
    double_precision,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    import equivariantx.ops.common.cuda.o3.convolution as cuda

    # Two grouped chunks and a one-edge tail exercise private and broadcast
    # gradients without mistaking the tail for a shared operand.
    monkeypatch.setattr(cuda, "CHUNK_SIZE", 1025)
    tp = tensor_product(channels, merge=True, unweighted=True).cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda").cuda()
    edges = torch.randint(257, (2, 2051), device="cuda")
    inputs = [
        torch.randn(shape, device="cuda", requires_grad=True)
        for shape in (
            (257, tp.irreps_in1.dim),
            (1 if shared_attrs else 2051, tp.irreps_in2.dim),
            (1 if shared_radial else 2051, radial_channels),
            (radial_channels, tp.weight_numel),
        )
    ]
    with torch.no_grad():
        inputs[-1].div_(radial_channels**0.5)
    actual = conv(*inputs, edges)
    expected = reference(tp, *inputs, edges)
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-11)
    for _ in range(2):
        seed = torch.randn_like(actual) / actual.numel() ** 0.5
        gradients = [
            torch.autograd.grad((value.sin() * seed).sum(), inputs, create_graph=True)
            for value in (actual, expected)
        ]
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=2e-9, rtol=2e-10)
        actual, expected = (
            torch.cat([g.flatten() for g in values]) for values in gradients
        )


def test_o3_weight_adjoint_reuses_angular_contractions(double_precision):
    from equivariantx.ops.common.cuda.o3.codegen import angular_source

    tp = tensor_product()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda")
    for path in conv.paths:
        values = angular_source(
            path,
            tuple(range(5)),
            (
                tp.irreps_in1.dim,
                tp.weight_numel,
                0,
                tp.irreps_in2.dim,
                tp.irreps_out.dim,
            ),
            (False,) * 5,
            {0, 1, 3},
            {},
            [],
        )
        assert all(role != 4 for _, role, _ in values)
        assert all((v, 1, 0) in values for v in range(path[4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_convolution_with_reused_index_storage(double_precision):
    from equivariantx.ops.common.o3 import contraction

    tp = o3.TensorProduct(
        "32x0e",
        "0e",
        "32x0e",
        [(0, 0, 0, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda")
    target = torch.arange(4096, device="cuda")
    source = torch.zeros_like(target)
    x = torch.ones(1, 32, device="cuda")
    operands = [
        x,
        x.expand(4096, 32),
        x.new_empty(0, 32),
        x.new_ones(4096, 1),
        x.expand(4096, 32),
    ]
    program = "(((0,1,2,3,4),False,((4,0),)),)"
    for count in (4096, 2):
        # A compiled producer can rewrite the storage without a version bump.
        torch.from_dlpack(target).remainder_(count)
        actual = contraction(conv.kernel_metadata, program, source, target, operands)[0]
        expected = x.new_zeros(4096, 32)
        expected[:count] = 4096 // count
        torch.testing.assert_close(actual, expected)


def test_o3_mixed_node_adjoint_destination(double_precision):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from equivariantx.ops.common.o3 import contraction

    tp = o3.TensorProduct(
        "3x0e",
        "0e",
        "3x0e",
        [(0, 0, 0, "uvu", True)],
        internal_weights=False,
        shared_weights=False,
    ).cuda()
    conv = eqx.o3.O3TensorProductConv(tp, backend="cuda")
    target = torch.arange(257, device="cuda").repeat_interleave(8)
    source = torch.randint(257, target.shape, device="cuda")
    edges = torch.stack((source, target))
    x = torch.randn(257, 3, device="cuda", requires_grad=True)
    attrs = torch.randn(target.numel(), 1, device="cuda")
    weights = torch.randn(target.numel(), 3, device="cuda")
    projection = x.new_empty(0, 3)
    cotangent = torch.randn_like(x)
    expected = reference(tp, x, attrs, weights, projection, edges)
    expected = expected + torch.autograd.grad((expected * cotangent).sum(), x)[0]
    program = repr((((0, 1, 2, 3, 4), False, ((0, 0), (4, 0))),))
    for _ in range(3):
        actual = contraction(
            conv.kernel_metadata,
            program,
            source,
            target,
            [x, weights, projection, attrs, cotangent],
        )[0]
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("background_loading", [False, True])
@pytest.mark.parametrize("dense", [False, True])
def test_row_product_cuda_graph(
    monkeypatch, double_precision, background_loading, dense
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from equivariantx.ops.common.cuda import graph
    from equivariantx.ops.common.cuda.edge import padding_layout
    from equivariantx.ops.common.edge import evaluate
    from equivariantx.ops.common.torch.edge import evaluate_torch
    from equivariantx.utils.program import Program

    worker = None
    pinned = []
    if background_loading:
        from concurrent.futures import ThreadPoolExecutor

        worker = ThreadPoolExecutor(max_workers=1)
        worker.submit(torch.empty, 1, pin_memory=True).result(timeout=15)
        capture_begin = torch.cuda.CUDAGraph.capture_begin

        def begin_with_loading(self, *args, **kwargs):
            capture_begin(self, *args, **kwargs)
            pinned.append(
                worker.submit(
                    torch.empty, 1 << 20, dtype=torch.uint8, pin_memory=True
                ).result(timeout=15)
            )

        monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", begin_with_loading)

    monkeypatch.delenv("EQX_USE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(graph, "MIN_ROWS", 1)
    monkeypatch.setattr(graph, "ROW_BUCKET", 8)
    program = Program()
    x = program.input(0, "edge", 2)
    w = program.input(1, "shared", 4)
    bias = program.input(2, "shared", 2)
    projected = (
        program.matmul(x, w, 1, 2, 2)
        if dense
        else program.binary("mul", x, program.slice(w, 0, 2))
    )
    hidden = program.unary("silu", program.binary("add", projected, bias))
    value = program.product(
        (hidden, hidden, program.constant(2, 0)),
        (1, (2, 2, 2), (((0, 0, 0), 1.0), ((1, 1, 1), 0.7))),
        2,
    )
    metadata = repr((tuple(program.nodes), ((value, 0, "edge"),)))
    # A sum of biased primals is not safe to pad; adjoints with zero seeds are.
    unsafe = repr((tuple(program.nodes), ((value, 0, "shared"),)))
    assert padding_layout(unsafe) is None
    assert padding_layout(metadata) is not None
    from equivariantx.ops.common.cuda.execution import uses_matrix_products

    assert uses_matrix_products(metadata)
    assert graph.enabled("product") and not graph.enabled("o3")
    graph._GRAPHS.clear()
    try:
        previous = None
        for rows in (5, 7, 5, 9, 5, 0, 129, 137, 129):
            inputs = [
                (torch.randn(shape, device="cuda") * 0.2).requires_grad_()
                for shape in ((rows, 2), (1, 4), (1, 2))
            ]
            index = torch.arange(rows, device="cuda")
            actual = evaluate(metadata, inputs, index, index, rows)[0]
            expected = evaluate_torch(metadata, inputs, index, index, rows)[0]
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
            if rows:
                for order in range(3):
                    # Exercise nonconsecutive output slots on the first adjoint.
                    active = (inputs[0], inputs[2]) if order == 0 else inputs
                    gradients = [
                        torch.autograd.grad(y.sin().sum(), active, create_graph=True)
                        for y in (actual, expected)
                    ]
                    actual, expected = [
                        torch.cat([g.flatten() for g in grads]) for grads in gradients
                    ]
                    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
                captured = {key: entry[0] for key, entry in graph._GRAPHS.items()}
                assert captured
                if rows in (5, 7, 137) and previous is not None:
                    assert captured == previous
                previous = captured
        # Explicit opt-out keeps the ordinary CUDA implementation available.
        monkeypatch.setenv("EQX_USE_CUDA_GRAPH", "0")
        assert not graph.enabled("product")
    finally:
        graph._GRAPHS.clear()
        if worker is not None:
            worker.shutdown()
