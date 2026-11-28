"""Spherical Bessel values, radial derivatives and normalization."""

import math

import numpy as np
import pytest
import torch
from scipy.special import spherical_jn

from equivariantx.nn import SphericalBesselBasis, spherical_bessel_jn
from equivariantx.nn.bessel import compute_jn_zeros

pytestmark = pytest.mark.usefixtures("double_precision")


def reference_derivative(n, x, derivative):
    if derivative == 0:
        return spherical_jn(n, np.abs(x)) * np.where(x < 0, (-1) ** n, 1)
    if n == 0:
        return -reference_derivative(1, x, derivative - 1)
    return (
        n * reference_derivative(n - 1, x, derivative - 1)
        - (n + 1) * reference_derivative(n + 1, x, derivative - 1)
    ) / (2 * n + 1)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 9, 10, 16, 32, 64, 128])
def test_spherical_bessel_values_and_derivatives(n):
    boundaries = [
        boundary
        for derivative in range(4)
        for boundary in (
            min(max(n + derivative, 1), math.sqrt(8 * n + 12)),
            max(n + derivative, 1),
        )
    ]
    positive = torch.cat(
        (
            torch.logspace(-12, math.log10(max(100, 3 * n)), 180),
            torch.tensor(boundaries)[:, None]
            .mul(torch.tensor([1 - 1e-8, 1.0, 1 + 1e-8]))
            .flatten(),
            # Include zeros of j0, used to normalize the old downward recurrence.
            torch.arange(1, 10) * math.pi,
        )
    )
    x = torch.cat((-positive, torch.zeros(1), positive)).requires_grad_()
    value = spherical_bessel_jn(n, x)
    for derivative in range(4):
        expected = torch.from_numpy(
            reference_derivative(n, x.detach().numpy(), derivative)
        )
        torch.testing.assert_close(value, expected, atol=2e-13, rtol=2e-11)
        if derivative == 0:
            mask = (x.abs() <= max(n, 1)) & (expected.abs() > 1e-250)
            torch.testing.assert_close(value[mask], expected[mask], atol=0, rtol=2e-11)
        if derivative < 3:
            value = torch.autograd.grad(value.sum(), x, create_graph=True)[0]


@pytest.mark.parametrize("n", [0, 1, 5, 10, 64, 128])
def test_spherical_bessel_zeros_and_normalization(n):
    roots = compute_jn_zeros(n, 5)
    assert roots.shape == (5,)
    assert roots[0] > n
    assert np.all(np.diff(roots) > 3.0)
    np.testing.assert_allclose(spherical_jn(n, roots), 0.0, atol=3e-15)
    if n == 0:
        np.testing.assert_array_equal(roots, np.arange(1, 6) * math.pi)
    if n == 1:
        np.testing.assert_allclose(
            roots[:3], [4.493409457909064, 7.725251836937707, 10.904121659428899]
        )
    # Interlacing checks that the first roots were not skipped.
    next_roots = compute_jn_zeros(n + 1, 4)
    assert np.all(roots[:-1] < next_roots)
    assert np.all(next_roots < roots[1:])

    basis = SphericalBesselBasis(cutoff=5.0, order=n, num_basis=5)
    points, weights = np.polynomial.legendre.leggauss(256)
    r = torch.tensor((points + 1) * 2.5).unsqueeze(-1)
    values = basis(r)
    integral = values.T @ (values * r.square() * torch.tensor(weights * 2.5)[:, None])
    torch.testing.assert_close(integral, torch.eye(5), atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        basis(torch.tensor([[5.0]])), torch.zeros(1, 5), atol=2e-13, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("trainable", [False, True])
def test_spherical_bessel_basis_layout_and_state(dtype, trainable):
    basis = SphericalBesselBasis(
        order=[2, 0, 10], num_basis=[3, 2, 1], trainable=trainable
    ).to(dtype)
    r = torch.tensor([[0.0], [1e-10], [0.2], [3.0]], dtype=dtype, requires_grad=True)
    value = basis(r)
    argument = (
        basis.zeros.double().numpy(force=True)
        * r.double().numpy(force=True)
        / basis.cutoff.item()
    )
    expected = np.concatenate(
        [
            spherical_jn(n, x)
            for n, x in zip(basis.order, np.split(argument, [3, 5], axis=-1))
        ],
        axis=-1,
    )
    roots = [compute_jn_zeros(n, k) for n, k in zip(basis.order, basis.widths)]
    norm = np.concatenate(
        [
            np.sqrt(2.0 / 6**3) / np.abs(spherical_jn(n + 1, z))
            for n, z in zip(basis.order, roots)
        ]
    )
    expected *= norm
    torch.testing.assert_close(value, torch.tensor(expected, dtype=dtype))
    assert value.shape == (4, 6) and value.dtype == dtype
    torch.testing.assert_close(basis(r[0]), value[0])
    torch.testing.assert_close(basis(r[None]), value[None])
    assert basis(torch.empty(0, 1, dtype=dtype)).shape == (0, 6)
    assert set(basis.state_dict()) == (
        {"zeros", "cutoff"} if trainable else {"zeros", "normalizer", "cutoff"}
    )
    clone = SphericalBesselBasis(
        order=[2, 0, 10], num_basis=[3, 2, 1], trainable=trainable
    ).to(dtype)
    clone.load_state_dict(basis.state_dict(), strict=True)
    torch.testing.assert_close(value, clone(r), atol=0, rtol=0)
    first = torch.autograd.grad(value.sum(), r, create_graph=True)[0]
    parameters = (r, basis.zeros) if trainable else (r,)
    for derivative in torch.autograd.grad(first.square().sum(), parameters):
        assert torch.isfinite(derivative).all()


def test_spherical_bessel_trainable_gradients():
    basis = SphericalBesselBasis(order=[0, 1, 12], num_basis=[1, 1, 1], trainable=True)
    r = torch.tensor([[0.0], [0.2], [3.7]], requires_grad=True)

    def evaluate(r, zeros):
        return torch.func.functional_call(basis, {"zeros": zeros}, (r,))

    assert torch.autograd.gradcheck(evaluate, (r, basis.zeros))
    assert torch.autograd.gradgradcheck(evaluate, (r, basis.zeros))
    # Trainable frequencies may pass through zero or change sign.
    with torch.no_grad():
        basis.zeros.copy_(torch.tensor([[0.0, -2.0, -12.0]]))
    assert torch.autograd.gradcheck(evaluate, (r, basis.zeros))
    assert torch.autograd.gradgradcheck(evaluate, (r, basis.zeros))


@pytest.mark.parametrize("n", [0, 1, 3, 12])
def test_spherical_bessel_differentiation(n):
    x = torch.tensor([0.0, 0.01, 1.0, 4.0, 12.0, 30.0], requires_grad=True)
    value = spherical_bessel_jn(n, x)
    for derivative in range(1, 7):
        value = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
        expected = torch.from_numpy(
            reference_derivative(n, x.detach().numpy(), derivative)
        )
        torch.testing.assert_close(value, expected, atol=2e-13, rtol=2e-11)
    tangent = torch.linspace(0.1, 1.0, x.numel())
    _, actual = torch.func.jvp(lambda x: spherical_bessel_jn(n, x), (x,), (tangent,))
    expected = (
        torch.from_numpy(reference_derivative(n, x.detach().numpy(), 1)) * tangent
    )
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-11)
    torch.testing.assert_close(
        torch.vmap(lambda x: spherical_bessel_jn(n, x))(x), spherical_bessel_jn(n, x)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": -1},
        {"order": []},
        {"num_basis": 0},
        {"num_basis": []},
        {"order": [0, 1], "num_basis": [3]},
        {"cutoff": 0.0},
        {"cutoff": float("inf")},
    ],
)
def test_spherical_bessel_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SphericalBesselBasis(**kwargs)


@pytest.mark.parametrize("n", [0, 1, 5, 9, 12, 32])
def test_normalization_at_learned_frequencies(n, device):
    c = 4.5
    limit = min(max(n, 1), math.sqrt(8 * n + 12))
    z = [0.0, 1e-8, limit * (1.0 - 1e-7), limit, limit * (1.0 + 1e-7), -2.4, 23.7]
    basis = SphericalBesselBasis(c, n, len(z), trainable=True).to(device)
    with torch.no_grad():
        basis.zeros.copy_(torch.tensor(z, device=device))
    points, weights = np.polynomial.legendre.leggauss(96)
    r = torch.tensor((points + 1) * c / 2, device=device)[:, None].requires_grad_()
    measure = (
        r.detach().square() * torch.tensor(weights * c / 2, device=device)[:, None]
    )
    value = basis(r)
    norm = (value.square() * measure).sum(0)
    torch.testing.assert_close(norm, torch.ones_like(norm), rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(
        torch.autograd.grad(norm.sum(), basis.zeros, retain_graph=True)[0],
        torch.zeros_like(basis.zeros),
        rtol=0,
        atol=2e-12,
    )
    torch.testing.assert_close(
        value[:, :1], math.sqrt(2 * n + 3) / c**1.5 * (r / c).pow(n)
    )
    raw = torch.tensor(
        spherical_jn(n, r.detach().cpu().numpy() * np.abs(z[2:]) / c), device=device
    )
    torch.testing.assert_close(
        value[:, 2:],
        raw / (measure * raw.square()).sum(0).sqrt(),
        rtol=2e-11,
        atol=2e-13,
    )
    probe = torch.linspace(-0.8, 1.3, len(z), device=device)
    gradient = (value * probe).sum()
    for d in (1, 2):
        (gradient,) = torch.autograd.grad(gradient.sum(), r, create_graph=True)
        torch.testing.assert_close(
            gradient,
            (basis(r, derivative=d) * probe).sum(-1, keepdim=True),
            rtol=1e-10,
            atol=2e-11,
        )
