"""Test spherical O(3) tensor-product paths, symmetry and normalization."""

import math
from itertools import product

import pytest
import torch
from e3nn import o3

from equivariantx import co3
from equivariantx import o3 as eqx_o3

IRREPS = "0e+0o+1e+1o+2e+2o"


@pytest.mark.skipif(
    not hasattr(o3.Irrep("0e"), "t"), reason="Requires time-reversal e3nn"
)
@pytest.mark.parametrize("kind", ["gaunt", "matrix"])
def test_tensor_product_time_reversal(kind, device, double_precision):
    irreps = o3.Irreps("2x0ee+2x0eo+2x1ee+2x1eo+2x1oe+2x1oo+2x2ee+2x2eo")
    cls = eqx_o3.GauntTensorProduct if kind == "gaunt" else eqx_o3.MatrixTensorProduct
    tp = cls(irreps, irreps, irreps, internal_weights=False).to(device)
    signs = torch.tensor(
        [ir.t for mul, ir in irreps for _ in range(mul * ir.dim)], device=device
    )
    x, y = [
        torch.randn(3, irreps.dim, device=device, requires_grad=True) for _ in range(2)
    ]
    w = torch.randn(tp.weight_numel, device=device, requires_grad=True)
    actual, expected = tp(x * signs, y * signs, w), tp(x, y, w) * signs
    if kind == "gaunt":
        reference = cls(
            irreps, irreps, irreps, method="coefficients", internal_weights=False
        ).to(device)
        torch.testing.assert_close(
            tp(x, y, w), reference(x, y, w), atol=2e-12, rtol=2e-12
        )
    rotation = irreps.D_from_matrix(-o3.rand_matrix(dtype=x.dtype)).to(device)
    torch.testing.assert_close(
        tp(x @ rotation.T, y @ rotation.T, w),
        tp(x, y, w) @ rotation.T,
        atol=2e-11,
        rtol=2e-11,
    )
    for _ in range(3):
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
        probe = torch.randn_like(actual)
        gradients = [
            torch.autograd.grad((z.sin() * probe).sum(), (x, y, w), create_graph=True)
            for z in (actual, expected)
        ]
        actual, expected = [torch.cat([g.flatten() for g in gs]) for gs in gradients]


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_product_equivariance(cls, device, dtype, double_precision):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = cls(IRREPS, IRREPS, IRREPS, shared_weights=False).to(
        device=device, dtype=dtype
    )
    x = torch.randn(3, module.irreps_in1.dim, device=device, dtype=dtype)
    y = torch.randn_like(x)
    weight = torch.randn(3, module.weight_numel, device=device, dtype=dtype)
    for matrix in (o3.rand_matrix(), -torch.eye(3), -o3.rand_matrix()):
        rotation = module.irreps_in1.D_from_matrix(matrix).to(
            device=device, dtype=dtype
        )
        actual = module(x @ rotation.T, y @ rotation.T, weight)
        expected = module(x, y, weight) @ rotation.T
        tolerance = 2e-5 if dtype == torch.float32 else 2e-12
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def test_antisymmetric_coupling(double_precision):
    x, y = torch.randn(2, 7, 3)
    matrix = eqx_o3.MatrixTensorProduct("1o", "1o", "1e")
    weight = torch.ones(matrix.weight_numel)
    result = matrix(x, y, weight)
    assert result.norm() > 0.1
    torch.testing.assert_close(result, -matrix(y, x, weight), atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(
        matrix(x, x, weight), torch.zeros_like(result), atol=1e-13, rtol=0
    )
    for method in ("quadrature", "coefficients"):
        gaunt = eqx_o3.GauntTensorProduct("1o", "1o", "1e", method=method)
        assert not gaunt(x, y).count_nonzero()
        assert not gaunt.output_mask.count_nonzero()


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
@pytest.mark.parametrize("normalization", ["component", "norm"])
def test_product_variance_normalization(cls, normalization, double_precision):
    module = cls(IRREPS, IRREPS, IRREPS, irrep_normalization=normalization)
    features = torch.eye(module.irreps_in1.dim)
    if normalization == "norm":
        scale = torch.cat(
            [torch.full((ir.dim,), math.sqrt(ir.dim)) for _, ir in module.irreps_in1]
        )
        features = features / scale
    coefficients = module(
        features[:, None], features[None], torch.ones(module.weight_numel)
    )
    variances = coefficients.square().sum((0, 1))
    expected = torch.ones_like(variances)
    if normalization == "norm":
        expected /= scale.square()
    torch.testing.assert_close(variances, expected, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
def test_regroup_and_broadcast(cls, double_precision):
    module = cls("1o+2x0e+1o", "0e+1o", "0e+2x1o+0e", shared_weights=False)
    reference = cls("2x0e+2x1o", "0e+1o", "2x0e+2x1o", shared_weights=False)
    x = torch.randn(3, 1, 8)
    y = torch.randn(1, 2, 4)
    weight = torch.randn(3, 2, module.weight_numel)
    packed = torch.cat((x[..., 3:5], x[..., :3], x[..., 5:]), -1)
    expected = reference(packed, y, weight)
    expected = torch.cat((expected[..., :1], expected[..., 2:], expected[..., 1:2]), -1)
    torch.testing.assert_close(module(x, y, weight), expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gradcheck_and_gradgradcheck(cls, device, double_precision):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = cls("0e+1o", "0o+1e", "0o+1e+2o", shared_weights=False).to(device)
    inputs = (
        torch.randn(2, 4, device=device, requires_grad=True),
        torch.randn(2, 4, device=device, requires_grad=True),
        torch.randn(2, module.weight_numel, device=device, requires_grad=True),
    )
    assert torch.autograd.gradcheck(module, inputs, fast_mode=True)
    assert torch.autograd.gradgradcheck(module, inputs, fast_mode=True)


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
def test_precision_state_and_empty_batch(cls, double_precision):
    args = ("0e+1o+3o", "0e+1o", "0e+1o+2e+3o")
    module = cls(*args)
    torch.set_default_dtype(torch.float32)
    restored = cls(*args).double()
    torch.set_default_dtype(torch.float64)
    restored.load_state_dict(module.state_dict())
    for name, value in module.named_buffers():
        torch.testing.assert_close(
            value, dict(restored.named_buffers())[name], atol=0, rtol=0
        )
    x = torch.randn(2, module.irreps_in1.dim)
    y = torch.randn(2, module.irreps_in2.dim)
    torch.testing.assert_close(restored(x, y), module(x, y), atol=0, rtol=0)
    empty = module(x[:0], y[:0])
    assert empty.shape == (0, module.irreps_out.dim)
    assert torch.autograd.grad(empty.sum(), module.weight)[0].count_nonzero() == 0


@pytest.mark.parametrize("degree", [5, 6])
def test_high_degree_products(degree, double_precision):
    irreps = f"0e+{degree}e+{degree}o"
    gaunt = eqx_o3.GauntTensorProduct(irreps, irreps, irreps)
    reference = eqx_o3.GauntTensorProduct(irreps, irreps, irreps, method="coefficients")
    reference.load_state_dict(gaunt.state_dict())
    x, y = torch.randn(2, 3, gaunt.irreps_in1.dim)
    torch.testing.assert_close(gaunt(x, y), reference(x, y), atol=2e-12, rtol=2e-12)
    matrix = eqx_o3.MatrixTensorProduct(irreps, irreps, irreps)
    rotation = matrix.irreps_in1.D_from_matrix(-o3.rand_matrix())
    torch.testing.assert_close(
        matrix(x @ rotation.T, y @ rotation.T),
        matrix(x, y) @ rotation.T,
        atol=2e-11,
        rtol=2e-11,
    )


@pytest.mark.parametrize("cls", (eqx_o3.GauntTensorProduct, eqx_o3.MatrixTensorProduct))
def test_invalid_layout_and_weights(cls):
    with pytest.raises(ValueError, match="uniform"):
        cls("2x0e+1o", "0e", "2x0e")
    with pytest.raises(ValueError, match="multiplicities"):
        cls("2x0e", "3x0e", "3x0e")
    with pytest.raises(ValueError, match="shared"):
        cls("0e", "0e", "0e", internal_weights=True, shared_weights=False)
    module = cls("0e", "0e", "0e", internal_weights=False)
    with pytest.raises(ValueError, match="External weights"):
        module(torch.ones(1), torch.ones(1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_wigner_3j_mixed_bases(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    degrees = (2, 3, 2)
    symbol = o3.wigner_3j(*degrees, dtype=dtype, device=device)
    assert torch.equal(eqx_o3.wigner_3j(*degrees, dtype=dtype, device=device), symbol)
    assert co3.wigner_3j is eqx_o3.wigner_3j
    q = [co3.path_matrix(l) for l in degrees]
    a, b, c = [p.to(symbol) for p in q]
    x, y = (torch.randn(7, 2 * l + 1, dtype=dtype, device=device) for l in degrees[:2])
    expected = torch.einsum("bi,bj,ijk->bk", x, y, symbol)
    for selected in product((False, True), repeat=3):
        paths = tuple(p if use else None for p, use in zip(q, selected))
        tensor = eqx_o3.wigner_3j(*degrees, paths=paths, dtype=dtype, device=device)
        assert tensor.is_contiguous()
        assert tensor.shape == tuple(
            3**l if use else 2 * l + 1 for l, use in zip(degrees, selected)
        )
        value = torch.einsum(
            "bi,bj,ijk->bk",
            x @ a.T if selected[0] else x,
            y @ b.T if selected[1] else y,
            tensor,
        )
        torch.testing.assert_close(value, expected @ c.T if selected[2] else expected)
        # Unit covariance in the independent output coordinates, not in all 3**l entries.
        projector = (
            c @ c.T if selected[2] else torch.eye(c.size(1), dtype=dtype, device=device)
        )
        flat = tensor.flatten(0, 1)
        torch.testing.assert_close((2 * degrees[2] + 1) * flat.T @ flat, projector)


@pytest.mark.parametrize("lout", [1, 2])
def test_wigner_3j_cartesian_normalization(lout, double_precision):
    degrees = (2, 2, lout)
    weights = co3.wigner_3j(*degrees, paths=tuple(co3.path_matrix(l) for l in degrees))
    x, y = (torch.randn(8, 5) @ co3.path_matrix(2).T for _ in range(2))
    expected = (2 * lout + 1) ** 0.5 * torch.einsum("bi,bj,ijk->bk", x, y, weights)
    for cls in (co3.ictd.TensorProduct, co3.ictp.TensorProduct):
        tp = cls("2e", "2e", f"{lout}e", [(0, 0, 0, "uuu", False)], backend="torch")
        torch.testing.assert_close(tp(x, y), expected, rtol=1e-13, atol=1e-13)


def test_wigner_3j_repeated_irrep_paths(double_precision):
    decomp = eqx_o3.ICTD(3)
    indices = [i for i, path in enumerate(decomp.paths) if path[-1].l == 1]
    paths = [decomp.path_matrix(i) for i in indices]
    assert len(paths) == 3 and decomp._buffers["change_of_basis"] is None
    x, y = torch.randn(4, 27), torch.randn(4, 3)
    expected = decomp(x)
    for i, q in zip(indices, paths):
        c = eqx_o3.wigner_3j(1, 1, 0, paths=(q, None, None))
        torch.testing.assert_close(
            torch.einsum("bi,bj,ij->b", x, y, c[..., 0]),
            (expected[:, decomp.slices[i]] * y).sum(-1) / 3**0.5,
        )
    with pytest.raises(ValueError, match="one entry"):
        eqx_o3.wigner_3j(1, 1, 0, paths=(q, None))
    with pytest.raises(ValueError, match=r"paths\[2\]"):
        eqx_o3.wigner_3j(1, 1, 0, paths=(None, None, q))
    with pytest.raises(TypeError, match=r"paths\[0\]"):
        eqx_o3.wigner_3j(1, 1, 0, paths=(q.to(torch.complex128), None, None))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_wigner_6j_scalar(dtype, device):
    assert co3.wigner_6j is eqx_o3.wigner_6j
    value = eqx_o3.wigner_6j(1, 2, 2, 2, 1, 0, dtype=dtype, device=device)
    torch.testing.assert_close(
        value, torch.tensor(-1 / math.sqrt(15), dtype=dtype, device=device)
    )
    assert co3.wigner_6j(1, 2, 4, 2, 1, 0).item() == 0
    with pytest.raises(ValueError, match="non-negative"):
        eqx_o3.wigner_6j(-1, 2, 2, 2, 1, 0)
