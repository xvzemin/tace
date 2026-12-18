"""Exact harmonic coefficients and their expression programs."""

import pytest
import torch
from e3nn import o3

from equivariantx.ops.common.torch.edge import evaluate_torch
from equivariantx.utils.harmonics import harmonic_program
from equivariantx.utils.program import Program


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


@pytest.mark.parametrize("power, s", [(1, 0), (6, 0), (6, 1), (8.5, 2)])
def test_multipole_basis_derivatives(double_precision, device, power, s):
    from equivariantx import o3 as eqx

    x = torch.randn(6, 3, device=device)
    x[0] = 0
    x.requires_grad_()
    degrees = [0, 1, 2, 3]
    regular = eqx.RegularMultipoleBasis(degrees, trace_order=s)(x)
    source = o3.spherical_harmonics(degrees, x, False)
    if s:
        source = source * x.square().sum(-1, keepdim=True).pow(s)
    torch.testing.assert_close(regular, source)
    for a in (0.0, 1.0):
        vectors = x if a else x[1:]
        layer = eqx.IrregularMultipoleBasis(
            degrees, softening=a, power=power, trace_order=s
        )
        r2 = vectors.square().sum(-1, keepdim=True) + a * a
        expected = torch.cat(
            [
                o3.spherical_harmonics(l, vectors, False) / r2.pow(l + power / 2 + s)
                for l in degrees
            ],
            -1,
        )
        actual = layer(vectors)
        if power == 1:
            assert torch.equal(regular, eqx.RegularSolidHarmonics(degrees)(x))
            assert torch.equal(
                actual, eqx.IrregularSolidHarmonics(degrees, softening=a)(vectors)
            )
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
