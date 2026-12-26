"""Exact harmonic coefficients and their expression programs."""

import pytest
import torch
from e3nn import o3

from equivariantx.ops.common.torch.edge import evaluate_torch
from equivariantx.utils.harmonics import harmonic_program
from equivariantx.utils.program import Program


@pytest.mark.parametrize("power", [1.0, 2.5, 6.0])
def test_inverse_power_expansion(power, double_precision, device):
    from equivariantx import o3 as eqx

    d = torch.tensor([[0.13, -0.08, 0.17]], device=device)
    r = torch.tensor([[1.2, 0.91, 1.3]], device=device)
    reg = eqx.RegularMultipoleBasis(4, traces=power != 1)
    irr = eqx.IrregularMultipoleBasis(4, power)
    assert reg.orders == irr.orders
    parts = (reg(d) * irr(r)).split([2 * l + 1 for l, s in reg.orders], -1)
    # Independent Taylor expansion of |R - t d|^-p at t = 0.
    t = d.new_zeros((), requires_grad=True)
    derivative = (r - t * d).square().sum().pow(-power / 2)
    for n in range(5):
        actual = sum(
            a * part.sum()
            for a, part, (l, s) in zip(irr.coefficients, parts, reg.orders, strict=True)
            if l + 2 * s == n
        )
        torch.testing.assert_close(actual, derivative, atol=1e-13, rtol=1e-11)
        derivative = torch.autograd.grad(derivative, t, create_graph=True)[0] / (n + 1)

    x = torch.cat((d * 0, d, r)).requires_grad_()
    smoothed = eqx.IrregularMultipoleBasis(4, power, alpha=0.8)(x)
    force = torch.autograd.grad(smoothed.sum(), x, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(force.sum(), x)[0]).all()


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 7])
@pytest.mark.parametrize("normalization", ["norm", "component", "integral"])
def test_harmonic_program(degree, normalization, double_precision):
    vectors = torch.cat(
        (torch.eye(3), -torch.eye(3), torch.zeros(1, 3), torch.randn(2, 3) / 2)
    )
    vectors.requires_grad_()
    program = Program()
    output = harmonic_program(
        program, program.input(0, "edge", 3), degree, normalization
    )
    metadata = repr((tuple(program.nodes), ((output, 0, "edge"),)))
    index = torch.arange(len(vectors))
    actual = evaluate_torch(metadata, [vectors], index, index, len(vectors))[0]
    expected = o3.spherical_harmonics(
        degree, vectors, normalize=False, normalization=normalization
    )
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    if not degree:
        return
    direction = torch.randn_like(vectors) / 4
    a, b = actual.sin().sum(), expected.sin().sum()
    for _ in range(4):
        ga, gb = [
            torch.autograd.grad(value, vectors, create_graph=True)[0]
            for value in (a, b)
        ]
        torch.testing.assert_close(ga, gb, atol=2e-9, rtol=2e-9)
        a, b = (ga * direction).sum(), (gb * direction).sum()


@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
def test_real_harmonics(normalization, double_precision, device):
    from equivariantx import o3 as eqx

    degrees = [3, 1, 1, 0, 6]
    x = torch.randn(2, 7, 6, device=device)[..., ::2]
    x[0, 0] = 0
    x.requires_grad_()
    for cls, normalize in (
        (eqx.SphericalHarmonics, True),
        (eqx.RegularSolidHarmonics, False),
    ):
        layer = cls(degrees, normalization=normalization)
        expected = o3.spherical_harmonics(degrees, x, normalize, normalization)
        torch.testing.assert_close(layer(x), expected)
        torch.testing.assert_close(
            layer(-x), o3.spherical_harmonics(degrees, -x, normalize, normalization)
        )
        assert layer(x[:0]).shape == (0, 7, 27)
        assert not layer.state_dict()
    other = eqx.RegularSolidHarmonics(degrees, normalization, layout="ir_mul")
    expected = expected[..., 7:13].unflatten(-1, (2, 3)).transpose(-1, -2).flatten(-2)
    torch.testing.assert_close(other(x)[..., 7:13], expected)


def test_solid_harmonics_derivatives(double_precision, device):
    from equivariantx import o3 as eqx

    x = torch.randn(6, 3, device=device)
    x[0] = 0
    x.requires_grad_()
    degrees = [0, 1, 2, 3]
    regular = eqx.RegularSolidHarmonics(degrees)(x)
    source = o3.spherical_harmonics(degrees, x, False)
    torch.testing.assert_close(regular, source)
    for a in (0.0, 1.0):
        vectors = x if a else x[1:]
        layer = eqx.IrregularSolidHarmonics(degrees, softening=a)
        r2 = vectors.square().sum(-1, keepdim=True) + a * a
        expected = torch.cat(
            [
                o3.spherical_harmonics(l, vectors, False) / r2.pow(l + 0.5)
                for l in degrees
            ],
            -1,
        )
        actual = layer(vectors)
        torch.testing.assert_close(actual, expected)
        actual = torch.cat((regular, actual))
        expected = torch.cat((source, expected))
        for _ in range(3):
            direction = torch.randn_like(actual)
            actual, expected = [
                torch.autograd.grad((y * direction).sum(), x, create_graph=True)[0]
                for y in (actual, expected)
            ]
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
