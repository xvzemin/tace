"""Uuu symmetric contractions with and without channel mixing."""

import pytest
import torch
from e3nn import o3

from equivariantx.o3 import (
    GeneralizedContraction,
    UuuFullyConnectedSymmetricContraction,
    UuuSymmetricContraction,
)
from equivariantx.ops import config
from equivariantx.tests.utils.contraction import (
    check_cpu_dynamic_coefficients,
    check_parent_aoti,
    check_parent_provider,
)


@pytest.mark.parametrize("space", ["o3", "co3"])
@pytest.mark.parametrize("backend", ["cuda", "torch"])
def test_shared_quartic_product(space, device, double_precision, backend):
    import equivariantx as eqx
    from equivariantx import co3

    ns = o3 if space == "o3" else co3
    layer = (
        eqx.o3.UuuFullyConnectedSymmetricContraction
        if space == "o3"
        else eqx.co3.IctdUuuFullyConnectedSymmetricContraction
    )
    options = dict(internal_weights=False, shared_weights=False)
    kwargs = {"backend": "torch"} if space == "co3" else {}
    ir = ns.Irreps("32x0e+32x1o+32x2e")
    tp = ns.TensorProduct(
        ir,
        ir,
        ir,
        [
            (0, 0, 0, "uuu", False),
            (1, 1, 0, "uuu", False),
            (0, 1, 1, "uuu", False),
            (1, 0, 1, "uuu", False),
            (1, 1, 2, "uuu", False),
            (0, 2, 2, "uuu", False),
        ],
        **options,
        **kwargs,
    )
    linears = [ns.Linear(ir, "3x0e+4x2e", **options, **kwargs) for _ in range(4)]
    op = layer([tp] * 3, linears, backend=backend).to(device)
    assert op.shared_powers is not None and not op.state_dict()
    x = torch.randn(3, ir.dim, device=device, requires_grad=True)
    elements = 7 if x.device.type == "cpu" else 2
    ws = tuple(
        torch.randn(elements, linear.weight_numel, device=device, requires_grad=True)
        for linear in linears
    )
    z = torch.tensor([elements - 1, 0, elements - 1], device=device)
    assert op.shared_powers.fits(x, elements)
    actual = op.shared_powers(x, ws, z)
    if x.is_cuda and backend == "cuda":
        args = (x.detach(), tuple(w.detach() for w in ws), z)
        exported = torch.export.export(op, args, strict=True)
        assert "eqx.generalized_cg" not in exported.graph_module.code
        torch.testing.assert_close(
            exported.module()(*args), actual.detach(), rtol=2e-10, atol=2e-10
        )
    op.use_shared_powers = False
    if space == "co3" and x.device.type == "cpu" and backend == "cuda":
        # The ordinary CUDA contraction projects the terminal coefficient output.
        # Use physical STF inputs for the independent Cartesian CPU reference.
        x_stf = co3.Projector(ir, backend="torch")(x)
        actual, expected = op.shared_powers(x_stf, ws, z), op(x_stf, ws, z)
    else:
        expected = op(x, ws, z)
    for order in range(3):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
        if order < 2:
            seed = torch.randn_like(expected) / expected.numel() ** 0.5
            actual, expected = [
                torch.cat(
                    [
                        g.flatten()
                        for g in torch.autograd.grad(
                            (v.sin() * seed).sum(),
                            (x, *ws),
                            create_graph=True,
                            retain_graph=True,
                        )
                    ]
                )
                for v in (actual, expected)
            ]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_generalized_ordered_factors(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    backend = "cuda" if device == "cuda" else "torch"
    op = GeneralizedContraction("2x1o", [[(0, 0, "1e")]], backend=backend).to(
        device=device, dtype=torch.float64
    )
    x, y = (
        torch.randn(3, 6, device=device, dtype=torch.float64, requires_grad=True)
        for _ in range(2)
    )
    cross = (
        torch.linalg.cross(x.reshape(3, 2, 3), y.reshape(3, 2, 3)).flatten(1) / 2**0.5
    )
    z = op(x, y)[-1]
    torch.testing.assert_close(z, cross)
    torch.testing.assert_close(op(y, x)[-1], -z)
    torch.testing.assert_close(op(x, x)[-1], torch.zeros_like(z))
    assert torch.autograd.gradgradcheck(
        lambda a, b: op(a, b)[-1], (x, y), fast_mode=True
    )
    tangent = torch.func.jvp(lambda a: op(a, y)[-1], (x,), (y,))[1]
    torch.testing.assert_close(tangent, torch.zeros_like(z))


def test_horner_missing_order(device, double_precision):
    from equivariantx.o3.generalized import HornerContraction

    rows = [((1,), 0, 0, 1.0), ((1, 0, 1), 1, 0, -0.5)]
    op = HornerContraction(rows, 2, 1, 2).to(device)
    x = torch.randn(3, 4, 35, 2, device=device).transpose(-1, -2)
    w = torch.randn(4, 2, device=device)

    def actual(x, w):
        return op(x.unbind(), w)[:, 0]

    def expected(x, w):
        return x[0, :, 1] * (w[:, :1] - 0.5 * w[:, 1:] * x[1, :, 0] * x[2, :, 1])

    torch.testing.assert_close(actual(x, w), expected(x, w))
    tangent = torch.randn_like(x), torch.randn_like(w)
    torch.testing.assert_close(
        torch.func.jvp(actual, (x, w), tangent),
        torch.func.jvp(expected, (x, w), tangent),
    )


def test_generalized_explicit_empty_order():
    op = GeneralizedContraction("2x1o", [[], []], backend="torch").double()
    x = torch.randn(3, 6, requires_grad=True, dtype=torch.float64)
    *_, empty = op(x, x, x)
    assert empty.shape == (3, 0)
    torch.testing.assert_close(
        torch.autograd.grad(empty.sum(), x)[0], torch.zeros_like(x)
    )


def test_generalized_path_time_parity():
    try:
        spin = o3.Irrep("1eo")
    except ValueError:
        pytest.skip("Time-reversal irreps are unavailable.")
    inp = o3.Irreps([(2, spin)])
    from equivariantx.o3 import asymmetric_contraction_paths

    targets = o3.Irreps("0ee+1ee+1eo")
    paths = asymmetric_contraction_paths(inp, [targets])
    assert tuple(path.ir_out for path in paths[0]) == (o3.Irrep("0ee"), o3.Irrep("1ee"))
    with pytest.raises(ValueError, match="Invalid degree"):
        GeneralizedContraction(inp, [[(0, 0, "1eo")]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU GEMM schedule")
@pytest.mark.parametrize("layout", ["ir_mul", "mul_ir"])
@pytest.mark.parametrize("elements,scalar", [(4, False), (89, False), (89, True)])
def test_shared_monomials_preserve_independent_coefficients(
    layout, elements, scalar, monkeypatch
):
    torch.compiler.reset()
    if elements == 89:
        monkeypatch.setattr(config, "SYMMETRIC_MONOMIAL_WORKSPACE", 1)
    paths = 12 if scalar else 8
    entries = [
        (
            (j, (p + j + 1) % 4, (p + 2 * j) % 4)[: 1 + (p + j) % 3],
            p,
            out,
            (p + out + 1) / 11,
        )
        for p in range(paths)
        for j in range(4)
        for out in (j, (j + 1) % 4)
    ]
    if scalar:
        entries = [(indices, p, 0, value) for indices, p, _, value in entries]
    layer = (
        UuuSymmetricContraction.from_entries(
            "16x0e+16x1o",
            "16x0e" if scalar else "16x0e+16x1e",
            entries,
            paths,
            backend="torch",
            layout=layout,
        )
        .double()
        .cuda()
    )
    assert layer.monomial_count > 0
    types = torch.tensor([elements - 1, 0, elements - 1, 1], device="cuda")
    x = torch.randn(4, 16, 4, device="cuda", dtype=torch.float64, requires_grad=True)
    w = torch.randn(
        elements, paths, 16, device="cuda", dtype=torch.float64, requires_grad=True
    )
    actual = layer(x, w, types)
    compiled = torch.compile(layer, fullgraph=True, backend="aot_eager", dynamic=True)
    for n in (4, 2, 0):
        torch.testing.assert_close(compiled(x[:n], w, types[:n]), actual[:n])
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    expected = layer(x, w, types)
    for _ in range(4):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
        v = torch.randn_like(actual) / actual.numel() ** 0.5
        actual, expected = [
            torch.cat(
                [
                    g.flatten()
                    for g in torch.autograd.grad(
                        (y.sin() * v).sum(), (x, w), create_graph=True
                    )
                ]
            )
            for y in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Torch polynomial schedule"
)
@pytest.mark.parametrize("space", ["o3", "co3"])
@pytest.mark.parametrize("elements", [3, 9])
def test_channel_polynomial_derivatives(space, elements, monkeypatch, double_precision):
    import equivariantx as eqx
    from equivariantx import co3

    namespace = o3 if space == "o3" else co3
    cls = (
        eqx.o3.UuuFullyConnectedSymmetricContraction
        if space == "o3"
        else eqx.co3.IctdUuuFullyConnectedSymmetricContraction
    )
    ir = namespace.Irreps("32x0e + 32x1o + 32x2e")
    options = dict(internal_weights=False, shared_weights=False)
    descriptor = {} if space == "o3" else {"backend": "torch"}
    tp = namespace.TensorProduct(
        ir,
        ir,
        ir,
        [
            (0, 0, 0, "uuu", False),
            (1, 1, 0, "uuu", False),
            (1, 0, 1, "uuu", False),
            (1, 1, 2, "uuu", False),
            (0, 2, 2, "uuu", False),
        ],
        **options,
        **descriptor,
    )
    linears = [
        namespace.Linear(ir, "3x0e + 5x2e", **options, **descriptor) for _ in range(3)
    ]
    module = cls([tp, tp], linears, backend="torch").cuda().float().double()
    assert module.channel_polynomial is not None and not module.state_dict()
    monkeypatch.setattr(config, "ACE_POLYNOMIAL_WORKSPACE", 128)
    weights = tuple(
        (torch.randn(elements, 2 * lin.weight_numel, device="cuda") * 0.05)[
            :, ::2
        ].requires_grad_()
        for lin in linears
    )
    raw = torch.randn(5, 2 * ir.dim, device="cuda") * 0.2
    x = raw[:, ::2].requires_grad_()
    types = torch.tensor([elements - 1, 0, 1, elements - 1, 2], device="cuda")

    def call(x, *tables):
        return module(x, tables, types)

    actual = call(x, *weights)
    with monkeypatch.context() as ordinary:
        ordinary.setattr(config, "TORCH_REFERENCE", True)
        expected = call(x, *weights)
    for _ in range(4):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
        vector = torch.randn_like(expected) / expected.numel() ** 0.5
        actual, expected = [
            torch.cat(
                [
                    d.flatten()
                    for d in torch.autograd.grad(
                        (v.sin() * vector).sum(), (x, *weights), create_graph=True
                    )
                ]
            )
            for v in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)
    tangents = tuple(torch.randn_like(v) * 0.1 for v in (x, *weights))
    tangent = torch.func.jvp(call, (x, *weights), tangents)
    with monkeypatch.context() as ordinary:
        ordinary.setattr(config, "TORCH_REFERENCE", True)
        reference = torch.func.jvp(call, (x, *weights), tangents)
    torch.testing.assert_close(tangent, reference, rtol=2e-10, atol=2e-10)
    assert module(x[:0], weights, types[:0]).shape == (0, module.output_dim)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Compare native and Torch providers"
)
def test_coefficient_map_splits_a_product_multiplicity(double_precision):
    irreps = o3.Irreps("32x0e+32x1o")
    options = {"internal_weights": False, "shared_weights": False}
    product = o3.TensorProduct(
        irreps,
        irreps,
        "32x0e",
        [(0, 0, 0, "uuu", False), (1, 1, 0, "uuu", False)],
        **options,
    ).cuda()
    linears = [
        o3.Linear(irreps, "5x0e", **options).cuda(),
        o3.Linear("7x0e+25x0e", "5x0e", instructions=[(1, 0)], **options).cuda(),
    ]
    x = torch.randn(9, irreps.dim, device="cuda", requires_grad=True)
    types = torch.arange(9, device="cuda") % 3
    tables = tuple(
        torch.randn(3, lin.weight_numel, device="cuda", requires_grad=True)
        for lin in linears
    )
    expected = linears[0](x, tables[0][types]) + linears[1](
        product(x, x), tables[1][types]
    )
    expected_grad = torch.autograd.grad(expected.square().sum(), (x, *tables))
    for backend in ("cuda", "torch"):
        layer = UuuFullyConnectedSymmetricContraction(
            [product], linears, backend=backend
        ).cuda()
        assert layer.channel_polynomial is None
        out = layer(x, tables, types)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(
            torch.autograd.grad(out.square().sum(), (x, *tables)), expected_grad
        )


def test_compiler_visible_derivatives(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    module, x, weight, types = contraction()
    monkeypatch.setattr(config, "TORCH_RECOMPUTE", True)

    def joint(x, weight, types):
        energy = module(x, weight, types).square().sum()
        force = -torch.autograd.grad(energy, x, create_graph=True)[0]
        gradient = torch.autograd.grad(force.square().sum(), weight)[0]
        return energy, force, gradient

    graph = make_fx(joint)(x, weight, types)
    assert all(not str(node.target).startswith("eqx.") for node in graph.graph.nodes)
    compiled = torch.compile(graph, fullgraph=True, backend="inductor")
    torch.testing.assert_close(
        compiled(x, weight, types), joint(x, weight, types), atol=1e-8, rtol=1e-8
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_unsupported_precision(dtype):
    module, x, weight, types = contraction()
    with pytest.raises(TypeError, match="float32 or float64"):
        module.to(dtype)(x.to(dtype), weight.to(dtype), types)


@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("compiler", [None, "aot_eager"])
def test_gradcheck_and_transforms(monkeypatch, backend, compiler):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(config, "TORCH_RECOMPUTE", True)
    module, x, weight, types = contraction("cuda" if backend == "cuda" else "cpu")
    module.backend = backend

    def function(x, weight):
        return module(x, weight, types)

    assert torch.autograd.gradcheck(function, (x, weight), fast_mode=True)
    assert torch.autograd.gradgradcheck(function, (x, weight), fast_mode=True)
    directions = (torch.randn_like(x), torch.randn_like(weight))

    def jvp(x, weight):
        return torch.func.jvp(function, (x, weight), directions)

    torch.compiler.reset()
    run = torch.compile(jvp, backend=compiler, fullgraph=True) if compiler else jvp
    actual = run(x, weight)
    batched = torch.vmap(function)(
        torch.stack((x, x * 0.3)), torch.stack((weight, weight * 0.7))
    )
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    module.backend = "torch"
    torch.testing.assert_close(
        actual, torch.func.jvp(function, (x, weight), directions)
    )
    torch.testing.assert_close(
        batched,
        torch.vmap(function)(
            torch.stack((x, x * 0.3)), torch.stack((weight, weight * 0.7))
        ),
    )


def test_functional_constants_do_not_escape():
    from equivariantx.ops.common.torch.symmetric import polynomial_indices

    polynomial_indices.cache_clear()
    module, x, weight, types = contraction()

    def gradient(x, weight):
        return torch.func.grad(
            lambda x, weight: module(x, weight, types).sin().sum(), argnums=(0, 1)
        )(x, weight)

    directions = torch.randn_like(x), torch.randn_like(weight)
    for scale in (1.0, 0.7, 1.0):
        values = x * scale, weight * scale
        actual, _ = torch.func.jvp(gradient, values, directions)
        expected = torch.autograd.grad(module(*values, types).sin().sum(), values)
        torch.testing.assert_close(actual, expected)
    polynomial_indices.cache_clear()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_and_four_derivatives(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module, x, weight, types = contraction(device)
    monkeypatch.setattr(config, "TORCH_RECOMPUTE", True)
    results = []
    for reference in (False, True):
        monkeypatch.setattr(config, "TORCH_REFERENCE", reference)
        results.append(module(x, weight, types))
    actual, expected = results
    for _ in range(4):
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        actual, expected = [
            torch.cat(
                [
                    value.flatten()
                    for value in torch.autograd.grad(
                        result.sin().sum(), (x, weight), create_graph=True
                    )
                ]
            )
            / 10
            for result in (actual, expected)
        ]
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)


def contraction(device="cpu"):
    entries = [
        ((0,), 0, 0, 0.3),
        ((1, 1), 1, 0, 0.7),
        ((0, 1, 2), 2, 0, -0.2),
        ((2, 0, 1), 2, 0, 0.1),
        ((0, 0, 2, 2), 3, 0, 0.5),
    ]
    module = UuuSymmetricContraction.from_entries("2x1o", "2x0e", entries, 4).to(
        device, torch.float64
    )
    x = torch.randn(3, 2, 3, device=device, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(
        2, 4, 2, device=device, dtype=torch.float64, requires_grad=True
    )
    types = torch.tensor([1, 0, 1], device=device)
    return module, x, weight, types


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_uuu_symmetric_contraction(device, dtype, backend):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(9)
    coupling = torch.randn(3, 4, 4, 4, 2, dtype=torch.float64)
    first = torch.randn(1, 4, 1, dtype=torch.float64)
    module = UuuSymmetricContraction(
        "3x0e+3x1o",
        "3x0e+3x1o",
        [(0, 1, first), (1, 3, coupling)],
        backend=backend,
    ).to(device, dtype)
    x = torch.randn(4, 3, 4, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(
        2, module.num_paths, 3, device=device, dtype=dtype, requires_grad=True
    )
    assert module.num_paths == 3
    node_type = torch.tensor([0, 1, 1, 0], device=device)
    expected = torch.cat(
        (
            torch.einsum(
                "ak,nkc,nca->nc",
                first[0].to(device, dtype),
                weight[node_type, :1],
                x,
            ),
            torch.einsum(
                "mabck,nku,nua,nub,nuc->num",
                coupling.to(device, dtype),
                weight[node_type, 1:],
                x,
                x,
                x,
            ).flatten(1),
        ),
        dim=1,
    )
    actual = module(x, weight, node_type)
    atol, rtol = (1e-9, 1e-9) if dtype == torch.float64 else (3e-4, 1e-4)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    for _ in range(3):
        vector = torch.randn_like(actual)
        actual = torch.cat(
            [
                g.flatten()
                for g in torch.autograd.grad(
                    (actual * vector).sum(), (x, weight), create_graph=True
                )
            ]
        )
        expected = torch.cat(
            [
                g.flatten()
                for g in torch.autograd.grad(
                    (expected * vector).sum(), (x, weight), create_graph=True
                )
            ]
        )
        torch.testing.assert_close(actual, expected, atol=atol * 10, rtol=rtol * 10)
    torch.compiler.reset()
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True, dynamic=True)
    for nodes in (2, 0):
        a = x[:nodes].detach().requires_grad_()
        torch.testing.assert_close(
            compiled(a, weight, node_type[:nodes]),
            module(a, weight, node_type[:nodes]),
            atol=atol,
            rtol=rtol,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("nodes", [0, 5, 65])
def test_symmetric_shared_polynomials(dtype, nodes, wigner_3j):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cg = wigner_3j(2, 4, 4, dtype=torch.float64) * 5**0.5
    entries = []
    for output, left, right in cg.nonzero().tolist():
        value = cg[output, left, right].item()
        for path, scalar_factors, scale in (
            (0, 0, 1),
            (1, 1, 1),
            (2, 1, -0.75),
            (3, 2, 1),
        ):
            entries.append(
                (
                    (0,) * scalar_factors + (left + 1, right + 1),
                    path,
                    output,
                    scale * value,
                )
            )
    module = UuuSymmetricContraction.from_entries(
        "3x0e+3x4e", "3x2e", entries, 4, backend="cuda"
    ).to("cuda", dtype)
    x = (torch.randn(nodes, 3, 20, device="cuda", dtype=dtype) * 0.2)[
        ..., ::2
    ].requires_grad_()
    weights = torch.randn(3, 4, 3, device="cuda", dtype=dtype, requires_grad=True)
    species = torch.arange(nodes, device="cuda", dtype=torch.int32) % 3
    actual = module(x, weights, species)
    module.backend = "torch"
    expected = module(x, weights, species)
    tolerance = 2e-10 if dtype == torch.float64 else 5e-4
    for order in range(5):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        if order == 4 or (not nodes and order == 1):
            break
        direction = torch.randn_like(actual)
        actual, expected = [
            torch.cat(
                [
                    part.flatten()
                    for part in torch.autograd.grad(
                        (value * direction).sum(), (x, weights), create_graph=True
                    )
                ]
            )
            for value in (actual, expected)
        ]


@pytest.mark.parametrize("space", ["o3", "co3"])
def test_cpu_dynamic_coefficients(space, monkeypatch):
    check_cpu_dynamic_coefficients(space, "uuu_fully_connected", monkeypatch)


def test_cpu_bounded_coefficients(monkeypatch):
    check_cpu_dynamic_coefficients(
        "co3", "uuu_fully_connected", monkeypatch, dynamic=False
    )


@pytest.mark.parametrize("shared_weights", [False, True])
def test_force_gradient_aoti(shared_weights, tmp_path, double_precision, monkeypatch):
    check_parent_aoti(
        "o3",
        "uuu_fully_connected",
        tmp_path,
        monkeypatch,
        shared_weights=shared_weights,
    )


@pytest.mark.parametrize("device,nodes", [("cpu", 0), ("cpu", 7), ("cuda", 7)])
@pytest.mark.parametrize("reference", [False, True])
def test_shared_descriptors(device, nodes, reference, double_precision, monkeypatch):
    check_parent_provider(
        "o3",
        "uuu_fully_connected",
        device,
        nodes,
        "torch",
        reference,
        monkeypatch,
        shared_weights=True,
    )


@pytest.mark.parametrize("device,nodes", [("cpu", 0), ("cpu", 7), ("cuda", 7)])
@pytest.mark.parametrize("child_backend", ["torch", "cuda"])
@pytest.mark.parametrize("reference", [False, True])
def test_parent_provider(
    device, nodes, child_backend, reference, double_precision, monkeypatch
):
    check_parent_provider(
        "o3",
        "uuu_fully_connected",
        device,
        nodes,
        child_backend,
        reference,
        monkeypatch,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Packed CUDA GEMMs")
@pytest.mark.parametrize(
    "space,project", [("o3", False), ("co3", False), ("co3", True)]
)
def test_packed_coefficient_maps(space, project, monkeypatch, double_precision):
    from torch.fx.experimental.proxy_tensor import make_fx

    from equivariantx import co3
    from equivariantx.co3 import IctdUuuFullyConnectedSymmetricContraction
    from equivariantx.ops import config

    namespace = o3 if space == "o3" else co3
    contraction = (
        UuuFullyConnectedSymmetricContraction
        if space == "o3"
        else IctdUuuFullyConnectedSymmetricContraction
    )
    irreps = namespace.Irreps("128x0e+128x2e")
    product = namespace.TensorProduct(
        irreps,
        irreps,
        irreps,
        [(0, 0, 0, "uuu", False), (1, 0, 1, "uuu", False)],
        internal_weights=False,
        shared_weights=False,
    )
    options = {} if space == "o3" else {"project": project}
    linears = [
        namespace.Linear(
            irreps, irreps, internal_weights=False, shared_weights=False, **options
        )
        for _ in range(2)
    ]
    module = contraction([product], linears).cuda()
    inputs = (
        (torch.randn(512, irreps.dim, device="cuda") / 3).requires_grad_(),
        *(
            torch.randn(4, linear.weight_numel, device="cuda", requires_grad=True)
            for linear in linears
        ),
    )
    types = torch.arange(512, device="cuda") % 4

    def joint(x, *weights):
        energy = module(x, weights, types).square().mean()
        force = -torch.autograd.grad(energy, x, create_graph=True)[0]
        loss = energy + force.square().sum()
        return energy, force, *torch.autograd.grad(loss, weights)

    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    expected = joint(*inputs)
    monkeypatch.setattr(config, "TORCH_REFERENCE", False)
    graph = make_fx(joint)(*inputs)
    torch.testing.assert_close(graph(*inputs), expected, atol=2e-10, rtol=2e-10)
    compiled = torch.compile(graph, fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), expected, atol=2e-10, rtol=2e-10)
    assert not module.state_dict()


def test_native_cuda_graph_ace(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    import equivariantx.ops.common.cuda.graph as cuda_graph

    tp = o3.TensorProduct(
        "2x0e",
        "2x0e",
        "2x0e",
        [(0, 0, 0, "uuu", False)],
        internal_weights=False,
        shared_weights=False,
    )
    linears = [
        o3.Linear("2x0e", "3x0e", internal_weights=False, shared_weights=False)
        for _ in range(3)
    ]
    module = (
        UuuFullyConnectedSymmetricContraction([tp, tp], linears, backend="cuda")
        .cuda()
        .double()
    )
    cuda_graph._GRAPHS.clear()
    try:
        for seed in (2, 3):
            torch.manual_seed(seed)
            types = torch.randint(2, (7,), device="cuda")
            inputs = [
                torch.randn(
                    7, 2, device="cuda", dtype=torch.float64, requires_grad=True
                )
            ]
            inputs += [
                torch.randn(
                    2, 6, device="cuda", dtype=torch.float64, requires_grad=True
                )
                for _ in linears
            ]
            results = []
            for enabled in (False, True):
                monkeypatch.setenv("EQX_USE_CUDA_GRAPH", str(int(enabled)))
                value = module(inputs[0], inputs[1:], types)
                result = [value]
                for _ in range(3):
                    grads = torch.autograd.grad(
                        value.sin().sum(), inputs, create_graph=True
                    )
                    result.extend(grads)
                    value = torch.cat([g.flatten() for g in grads]) / 10
                results.append(result)
            for a, b in zip(*results):
                torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
        assert cuda_graph._GRAPHS
    finally:
        cuda_graph._GRAPHS.clear()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("num_nodes", [0, 3, 9])
@pytest.mark.parametrize("channels_in,channels_out,degree", [(2, 2, 1), (33, 17, 5)])
def test_uuu_fully_connected_contraction(
    device, num_nodes, channels_in, channels_out, degree
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    irreps = o3.Irreps([(channels_in, (0, 1)), (channels_in, (degree, (-1) ** degree))])
    tp = o3.TensorProduct(
        irreps,
        irreps,
        irreps[:1] + irreps[:1] + irreps[1:] + irreps[1:],
        [
            (0, 0, 0, "uuu", False),
            (1, 1, 1, "uuu", False),
            (0, 1, 2, "uuu", False),
            (1, 0, 3, "uuu", False),
        ],
        internal_weights=False,
        shared_weights=False,
    )
    irreps_out = o3.Irreps([(channels_out, ir) for _, ir in irreps])
    linears = [
        o3.Linear(inp, irreps_out, internal_weights=False, shared_weights=False)
        for inp in (irreps, tp.irreps_out.simplify())
    ]
    module = UuuFullyConnectedSymmetricContraction(
        [tp], linears, backend="cuda" if device == "cuda" else "torch"
    ).to(device=device, dtype=torch.float64)
    x = torch.randn(num_nodes, 2 * irreps.dim, device=device, dtype=torch.float64)[
        :, ::2
    ].requires_grad_()
    types = (torch.arange(num_nodes * 2, device=device) % 3)[::2]
    weights = [
        torch.randn(
            3,
            linear.weight_numel,
            device=device,
            dtype=torch.float64,
            requires_grad=True,
        )
        for linear in linears
    ]
    actual = module(x, weights, types)
    expected = linears[0](x, weights[0][types]) + linears[1](
        tp(x, x), weights[1][types]
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    # Requesting only feature gradients must retain their parameter dependence.
    gradients = [
        torch.autograd.grad(value.sin().sum(), x, create_graph=True, retain_graph=True)[
            0
        ]
        for value in (actual, expected)
    ]
    torch.testing.assert_close(*gradients, atol=1e-10, rtol=1e-10)
    mixed = [
        torch.autograd.grad(value.square().sum(), weights, retain_graph=True)
        for value in gradients
    ]
    for a, b in zip(*mixed):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
    losses = [y.square().sum() for y in (actual, expected)]
    for _ in range(3):
        gradients = [
            torch.autograd.grad(loss, (x, *weights), create_graph=True)
            for loss in losses
        ]
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-10)
        losses = [sum(g.square().sum() for g in values) / 100 for values in gradients]
    assert not module.state_dict()
    if device == "cuda" and num_nodes:
        compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(
            compiled(x, weights, types), expected, atol=1e-12, rtol=1e-12
        )
