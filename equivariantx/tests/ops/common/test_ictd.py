"""Cartesian decomposition, derivatives and compiled execution in two and three dimensions."""

import os
import subprocess
import sys
from importlib import import_module
from unittest.mock import patch

import pytest
import torch
from e3nn import o3
from torch.fx.experimental.proxy_tensor import make_fx

from equivariantx import co2, co3, o2
from equivariantx import o3 as eqx_o3
from equivariantx.ops import config
from equivariantx.ops.compiler import compile_and_package
from equivariantx.tests.utils.testing import check_method_precision, package_script

SPACES = {2: o2, 3: eqx_o3}


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_preserves_cuda_provider(d, device, monkeypatch, double_precision):
    kernel = import_module(f"equivariantx.ops.cuda.o{d}.ictd")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module, reference = (
        SPACES[d].ICTD(3, backend="cuda").to(device),
        SPACES[d].ICTD(3).to(device),
    )
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    for count in (3, 0):
        x = torch.randn(count, d**3, device=device)
        for name, args in (("forward", (x,)), ("inverse", (x,)), ("project", (x, 0))):
            with patch.object(kernel, name, wraps=getattr(kernel, name)) as selected:
                actual = getattr(module, name)(*args)
            assert selected.call_count == (device == "cuda")
            torch.testing.assert_close(actual, getattr(reference, name)(*args))
    assert module.backend == "cuda" and config.TORCH_REFERENCE is True


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_method_precision(d, device, double_precision):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = SPACES[d].ICTD(2, device=device)
    features = torch.randn(3, d**2, device=device)
    check_method_precision(
        module,
        [
            ("inverse", (module(features),), {}),
            ("project", (features, 0), {}),
        ],
    )


@pytest.mark.parametrize(
    "d,rank", [(d, rank) for d in (2, 3) for rank in range(5)] + [(2, 9), (3, 6)]
)
def test_basis(rank, d, double_precision, device):
    module = SPACES[d].ICTD(rank, device=device)
    matrix = module.change_of_basis
    identity = torch.eye(d**rank, device=device)
    torch.testing.assert_close(matrix.T @ matrix, identity, atol=3e-14, rtol=3e-14)
    torch.testing.assert_close(matrix @ matrix.T, identity, atol=3e-14, rtol=3e-14)
    assert module.irreps_out.dim == module.dim == d**rank
    assert len(module.paths) == len(module.irreps_out)
    assert all(len(path) == rank + 1 for path in module.paths)
    basis = co3.path_matrix(rank) if d == 3 else co2.path_matrix(rank)
    torch.testing.assert_close(
        module.path_matrix(0), basis.to(device), atol=3e-15, rtol=3e-15
    )
    x = torch.randn(2, d**rank, 3, device=device).transpose(-1, -2)
    h = module(x)
    torch.testing.assert_close(module.inverse(h), x, atol=3e-14, rtol=3e-14)
    assert module(x[:0]).shape == x[:0].shape
    assert module.inverse(h[:0]).shape == h[:0].shape
    assert not tuple(module.parameters())


@pytest.mark.parametrize("d", [2, 3])
def test_projectors(d, double_precision, device):
    module = SPACES[d].ICTD(3, device=device)
    x = torch.randn(5, d**3, device=device)
    projections = [module.project(x, i) for i in range(len(module.paths))]
    torch.testing.assert_close(sum(projections), x, atol=3e-14, rtol=3e-14)
    for i, projected in enumerate(projections):
        torch.testing.assert_close(module.project(projected, i), projected)
        for j in range(i):
            torch.testing.assert_close(
                module.project(projected, j), torch.zeros_like(x), atol=3e-14, rtol=0
            )
    assert module.project(x[:0], 0).shape == x[:0].shape


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("rank", range(5))
@pytest.mark.parametrize("reflected", [False, True])
def test_equivariance(rank, d, reflected, double_precision, device):
    module = SPACES[d].ICTD(rank, device=device)
    if d == 3:
        rotation = o3.rand_matrix(device=device) * (-1 if reflected else 1)
        output_rotation = module.irreps_out.D_from_matrix(rotation.cpu()).to(device)
    else:
        angle = torch.rand((), device=device)
        rotation = o2.Irrep("1m").D_from_angle(angle, reflected)
        output_rotation = module.irreps_out.D_from_angle(angle, reflected)
    cartesian_rotation = torch.ones(1, 1, device=device)
    for _ in range(rank):
        cartesian_rotation = torch.kron(cartesian_rotation, rotation.contiguous())
    x = torch.randn(3, d**rank, device=device)
    torch.testing.assert_close(
        module(x @ cartesian_rotation.T),
        module(x) @ output_rotation.T,
        atol=3e-12,
        rtol=3e-12,
    )


@pytest.mark.parametrize("d", [2, 3])
def test_precision_and_derivatives(d, device):
    module = SPACES[d].ICTD(3, dtype=torch.float32, device=device).double()
    reference = SPACES[d].ICTD(3, dtype=torch.float64, device=device)
    torch.testing.assert_close(
        module.change_of_basis, reference.change_of_basis, atol=0, rtol=0
    )
    x = torch.randn(2, d**3, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: module(x).sin(), (x,), fast_mode=True)
    assert torch.autograd.gradgradcheck(lambda x: module(x).sin(), (x,), fast_mode=True)
    compiled = torch.compile(module, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), module(x))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("rank", [-1, 1.5])
def test_invalid_rank(rank, d):
    with pytest.raises(ValueError):
        SPACES[d].ICTD(rank)
    with pytest.raises(ValueError):
        list(SPACES[d].path_matrices(rank))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_sparse_backend(d, backend, device, monkeypatch, double_precision):
    """Check sparse state, derivatives and forward-mode transforms."""
    monkeypatch.setattr(config, "ICTD_DENSE_MAX_WIDTH", 0)
    module = SPACES[d].ICTD(4, backend=backend, dtype=torch.float64, device=device)
    oracle = SPACES[d].ICTD(4, dtype=torch.float64, device=device)
    matrix = oracle.change_of_basis
    assert module._buffers["change_of_basis"] is None
    x = (torch.randn(2, 3, 2 * d**4, dtype=torch.float64, device=device) * 0.1)[
        ..., ::2
    ].requires_grad_()
    actual, expected = module(x), x @ matrix
    for _ in range(5):
        torch.testing.assert_close(actual, expected, atol=3e-10, rtol=3e-10)
        actual, expected = [
            torch.autograd.grad(y.sin().sum(), x, create_graph=True)[0] * 0.01
            for y in (actual, expected)
        ]
    values = module(x)
    torch.testing.assert_close(module.inverse(values), x, atol=3e-12, rtol=3e-12)
    module.project(x, 0)
    assert module._buffers["change_of_basis"] is None
    contiguous = x.detach().contiguous().requires_grad_()
    actual, expected = module(contiguous), contiguous @ matrix
    for _ in range(5):
        torch.testing.assert_close(actual, expected, atol=3e-10, rtol=3e-10)
        actual, expected = [
            torch.autograd.grad(y.sin().sum(), contiguous, create_graph=True)[0] * 0.01
            for y in (actual, expected)
        ]
    tangent = torch.randn_like(x)
    torch.testing.assert_close(
        torch.func.jvp(module, (x,), (tangent,)),
        torch.func.jvp(lambda x: x @ matrix, (x,), (tangent,)),
        atol=3e-11,
        rtol=3e-11,
    )
    torch.testing.assert_close(torch.vmap(module)(x), module(x))
    with torch.autograd.forward_ad.dual_level():
        value = torch.autograd.forward_ad.make_dual(x, tangent)
        for operation, reference in (
            (module, lambda x: x @ matrix),
            (module.inverse, lambda x: x @ matrix.T),
            (
                lambda x: module.project(x, 0),
                lambda x: (
                    (x @ matrix[:, module.slices[0]]) @ matrix[:, module.slices[0]].T
                ),
            ),
        ):
            actual = torch.autograd.forward_ad.unpack_dual(operation(value))
            expected = torch.autograd.forward_ad.unpack_dual(reference(value))
            assert actual.tangent is not None
            torch.testing.assert_close(actual, expected, atol=3e-11, rtol=3e-11)
    assert not module.state_dict()


def ictd_training_problem(d, rank, backend, device, dtype=torch.float64):
    """Build a nonlinear complete/inverse/project chain and its force loss."""
    module = SPACES[d].ICTD(rank, backend=backend, dtype=dtype, device=device)
    x = (torch.randn(2, 2, d**rank, device=device, dtype=dtype) * 0.1).requires_grad_()
    w = (torch.randn(2, 1, device=device, dtype=dtype) * 0.1).requires_grad_()

    def operation(x, w):
        value = module.inverse(module(x * w).sin())
        value = module.project(value, 0) + value * 0.1
        energy = 1 + value.sin().sum()
        force = -torch.autograd.grad(energy, x, create_graph=True)[0]
        loss = force.square().sum() + energy.square()
        return loss, force, torch.autograd.grad(loss, w)[0]

    return module, (x, w), operation


@pytest.mark.parametrize("d", [2, 3])
def test_lazy_compile(d, device, monkeypatch):
    """Compile the first dense reference call without preloading its basis."""
    module = SPACES[d].ICTD(3, backend="torch", dtype=torch.float64, device=device)
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    assert module._buffers["change_of_basis"] is None
    compiled = torch.compile(module, backend="eager", fullgraph=True, dynamic=True)
    for count in (2, 5, 0):
        x = torch.randn(count, 2, d**3, dtype=torch.float64, device=device)
        torch.testing.assert_close(compiled(x), module(x))
    assert module._buffers["change_of_basis"] is not None

    fresh = SPACES[d].ICTD(3, backend="torch", dtype=torch.float64, device=device)
    x = torch.randn(2, d**3, dtype=torch.float64, device=device)
    traced = make_fx(fresh)(x)
    # Basis construction must be lifted as a constant on the very first call.
    assert sum(n.op == "call_function" for n in traced.graph.nodes) < 5
    torch.testing.assert_close(traced(x), fresh(x))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_path_cache(d, backend, device, monkeypatch):
    """One-path maps stay rectangular and regain FP64 constants after casting."""

    monkeypatch.setattr(config, "ICTD_DENSE_MAX_WIDTH", 1024)
    module = SPACES[d].ICTD(4, backend=backend, dtype=torch.float32, device=device)
    oracle = SPACES[d].ICTD(4, dtype=torch.float64, device=device)
    x = torch.randn(2, 3, d**4, dtype=torch.float32, device=device) * 0.1
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        traced = make_fx(lambda value: module.project(value, -1))(x)
        assert module._buffers["change_of_basis"] is None
        assert (
            sum(getattr(module, name) is not None for name in module.path_cache_names)
            == 1
        )
        assert sum(n.op == "call_function" for n in traced.graph.nodes) < 15
        matrix = oracle.path_matrix(-1)
        expected = (x.double() @ matrix) @ matrix.T
        torch.testing.assert_close(traced(x).double(), expected, atol=1e-6, rtol=1e-6)
        module.double()
        from equivariantx.ops.common.ictd import path_basis

        torch.testing.assert_close(
            path_basis(module, -1), matrix, atol=3e-14, rtol=3e-14
        )
        compiled = torch.compile(module.project, backend="eager", fullgraph=True)
        torch.testing.assert_close(
            compiled(x.double(), -1), expected, atol=3e-13, rtol=3e-13
        )
    finally:
        torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Native sparse chains require CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_aoti(d, dtype, monkeypatch, tmp_path):
    """Load an exported force-loss chain and update its weights."""

    monkeypatch.setattr(config, "ICTD_INLINE", False)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _, (x, w), run = ictd_training_problem(d, 3, "cuda", "cuda", dtype)
        _, _, reference = ictd_training_problem(d, 3, "torch", "cuda", torch.float64)
        graph = make_fx(run)(x, w)
        graph.graph.eliminate_dead_code()
        graph.recompile()
        exported = torch.export.export(graph, (x.detach(), w.detach()), strict=True)
        package = tmp_path / "ictd.pt2"
        compile_and_package(exported, package_path=str(package))
        records = []
        monkeypatch.setattr(config, "TORCH_REFERENCE", True)
        for _ in range(3):
            expected = reference(x.double(), w.double())
            records.append(
                dict(
                    inputs=(x.detach().cpu(), w.detach().cpu()),
                    outputs=tuple(v.detach().cpu() for v in expected),
                )
            )
            w = (w - 0.01 * expected[-1].to(w)).detach().requires_grad_()
        data = tmp_path / "records.pt"
        torch.save(records, data)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                package_script("""
import sys
import torch
run=torch._inductor.aoti_load_package(sys.argv[1])
for row in torch.load(sys.argv[2],weights_only=True):
    with torch.no_grad():actual=run(*(v.cuda() for v in row['inputs']))
    torch.testing.assert_close(tuple(v.double().cpu() for v in actual),row['outputs'],atol=float(sys.argv[3]),rtol=float(sys.argv[3]))
assert 'equivariantx' in sys.modules
"""),
                str(package),
                str(data),
                "3e-5" if dtype == torch.float32 else "3e-9",
            ],
            cwd=tmp_path,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        torch.set_float32_matmul_precision(precision)


def test_rank_two_decomposition(device, double_precision):
    for d in (2, 3):
        module = SPACES[d].ICTD(2, device=device)
        x = torch.randn(4, d, d, device=device)
        transpose = x.transpose(-1, -2)
        trace = x.diagonal(dim1=-2, dim2=-1).sum(-1)
        isotropic = trace[:, None, None] * torch.eye(d, device=device) / d
        expected = {
            "stf": (x + transpose) / 2 - isotropic,
            "antisymmetric": (x - transpose) / 2,
            "scalar": isotropic,
        }
        for index, path in enumerate(module.paths):
            ir = path[-1]
            order = ir.l if d == 3 else ir.m
            kind = (
                "stf"
                if order == 2
                else "scalar"
                if order == 0 and ir.p == 1
                else "antisymmetric"
            )
            torch.testing.assert_close(
                module.project(x.flatten(-2), index).reshape_as(x),
                expected[kind],
                atol=2e-14,
                rtol=2e-14,
            )
    assert o2.ICTD(2).irreps_out == o2.Irreps("1x2m+1x0e+1x0o")
    assert eqx_o3.ICTD(2).irreps_out == o3.Irreps("1x2e+1x1e+1x0e")


@pytest.mark.parametrize("d", [2, 3])
def test_joint_inductor(d, monkeypatch, device):
    monkeypatch.setattr(config, "TORCH_ICTD", True)
    monkeypatch.setattr(config, "TORCH_ICTD_ADJOINT", True)
    monkeypatch.setattr(config, "ICTD_DENSE_MAX_WIDTH", 0)
    _, (x, w), run = ictd_training_problem(d, 3, "torch", device)
    graph = make_fx(run)(x, w)
    graph.graph.eliminate_dead_code()
    graph.recompile()
    compiled = torch.compile(graph, fullgraph=True)
    monkeypatch.setattr(config, "TORCH_REFERENCE", True)
    for _ in range(3):
        actual = compiled(x.detach(), w.detach())
        expected = run(x, w)
        torch.testing.assert_close(actual, expected, atol=3e-10, rtol=3e-10)
        w = (w - 0.01 * expected[-1]).detach().requires_grad_()


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Native sparse chains require CUDA"
)
def test_native_dynamic(d, monkeypatch):
    monkeypatch.setattr(config, "ICTD_INLINE", False)
    module = SPACES[d].ICTD(3, backend="cuda", dtype=torch.float64, device="cuda")
    compiled = torch.compile(module, fullgraph=True, dynamic=True)
    matrix = module.change_of_basis
    for count in (3, 7, 0):
        x = torch.randn(count, 2, d**3, device="cuda", dtype=torch.float64) * 0.1
        torch.testing.assert_close(compiled(x), x @ matrix, atol=3e-11, rtol=3e-11)
