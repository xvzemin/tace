################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Spherical Bessel values, derivatives and radial normalization."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch
from ase.data import covalent_radii

from equivariantx.nn import SphericalBesselBasis
from equivariantx.nn.bessel import compute_jn_zeros
from tace.models.blocks import TwoBodyEnergy
from tace.models.radial import (
    AgnesiTransform,
    AttenuationTransform,
    C2PolynomialCutoff,
    C3PolynomialCutoff,
    CosineCutoff,
    GaussianBasis,
    MollifierCutoff,
    RadialBasis,
    SmoothFloorTransform,
    SoftTransform,
    ZBLBasis,
    j0SphericalBesselBasis,
    jnSphericalBesselBasis,
)

pytestmark = pytest.mark.usefixtures("double_precision")


@pytest.mark.parametrize(
    "name,cls",
    [
        (None, None),
        ("Agnesi", AgnesiTransform),
        ("Soft", SoftTransform),
        ("Attenuation", AttenuationTransform),
    ],
)
def test_distance_transform_target(name, cls):
    basis = RadialBasis(distance_transform=name, apply_cutoff=False)
    r = torch.tensor([[0.3], [1.4]])
    types, z = torch.tensor([0, 1]), torch.tensor([6, 8])
    index = torch.tensor([[0, 1], [1, 0]])
    if cls is None:
        assert basis.distance_transform is None
        transformed = r
    else:
        assert isinstance(basis.distance_transform, cls)
        transformed = cls()(r, types, index, z)
    modes, cutoff = basis(r, types, index, z)
    basis_input = transformed if name in ("Agnesi", "Soft") else r
    torch.testing.assert_close(modes, basis.radial_fn(basis_input, types, index))
    torch.testing.assert_close(cutoff, basis.cutoff_fn(r))
    zero_order = RadialBasis(
        radial_basis="jn", lmax=0, distance_transform=name, apply_cutoff=False
    )
    torch.testing.assert_close(
        zero_order(r, types, index, z), (modes, cutoff), rtol=0, atol=0
    )
    scale = basis.conv_weight_scale(cutoff, r, types, index, z, r.dtype)
    expected_scale = cutoff * transformed if name == "Attenuation" else cutoff
    torch.testing.assert_close(scale, expected_scale)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_attenuation_transform(dtype):
    module = AttenuationTransform().to(dtype)
    z, types = torch.tensor([6, 8]), torch.tensor([0, 1])
    t = torch.tensor([0, 1e-20, 0.5, 1, 2, 1e4], dtype=dtype)
    edges = torch.arange(t.numel())[None, :].remainder(2)
    edges = torch.cat((edges, 1 - edges))
    r = (t * module.covalent_radii[z].sum()).unsqueeze(-1).requires_grad_()
    for raw in ([-15.2013, 3.2139], [3.2139, -15.2013], [0.0, 0.0]):
        with torch.no_grad():
            module.raw_exponents.copy_(torch.tensor(raw, dtype=dtype))
        out = module(r, types, edges, z)
        p, q = 1 + torch.nn.functional.softplus(module.raw_exponents, beta=0.5)
        a = 2 * (2 * p * q - p - q) / (p.square() + p + q.square() + q)
        expected = a / (a + t[1:].pow(-p) + t[1:].pow(-q))
        torch.testing.assert_close(out[1:, 0], expected)
        torch.testing.assert_close(module(r, types, edges.flip(0), z), out)
        first = torch.autograd.grad(
            out.sum(), (r, module.raw_exponents), create_graph=True
        )
        second = torch.autograd.grad(
            sum(x.sum() for x in first), (r, module.raw_exponents)
        )
        assert out[0] == 0 and first[0][0] == 0
        assert all(x.isfinite().all() for x in (*first, *second))
    assert module(r[:0], types, edges[:, :0], z).shape == (0, 1)
    if dtype == torch.float64:

        def attenuate(distance, raw):
            return torch.func.functional_call(
                module, {"raw_exponents": raw}, (distance, types, edges[:, 2:5], z)
            )

        inputs = (r[2:5], module.raw_exponents)
        assert torch.autograd.gradcheck(attenuate, inputs)
        assert torch.autograd.gradgradcheck(attenuate, inputs)


@pytest.mark.parametrize("interpolate", [False, True])
def test_space_physical_basis(interpolate):
    PhysicalBasis = pytest.importorskip("physical_basis").PhysicalBasis

    from tace.models.physical_basis import SpacePhysicalBasis

    module = SpacePhysicalBasis(6.0, 3, use_interpolation=interpolate)
    assert module.widths == (8, 7, 6, 6)
    z, edges = torch.tensor([6, 8]), torch.tensor([[0, 1, 0], [1, 0, 1]])
    r = torch.tensor([1.4, 1.4, 20.0], requires_grad=True)
    y = module(r, z, edges)
    scale = (6**3 / 3) ** 0.5
    official = PhysicalBasis()
    modes = [(n, l) for l, width in enumerate(module.widths) for n in range(width)]
    x = np.array([1.4 / 1.094])
    expected = np.array([official.compute(n, l, x)[0] for n, l in modes]) * scale
    slope = (
        sum(official.compute_derivative(n, l, x)[0] for n, l in modes) * scale / 1.094
    )
    np.testing.assert_allclose(
        y[0].detach(), expected, atol=2e-7 if interpolate else 1e-12, rtol=0
    )
    torch.testing.assert_close(y[0], y[1])
    other = SpacePhysicalBasis(6.0, 3, use_interpolation=not interpolate)
    other.load_state_dict(module.state_dict(), strict=True)
    torch.testing.assert_close(other(r, z, edges), y, rtol=0, atol=2e-7)
    if interpolate:
        legacy = {
            "lengthscale": module.lengthscale,
            "coefficients": module.spline_table,
        }
        module.load_state_dict(legacy, strict=True)
        torch.testing.assert_close(module(r, z, edges), y, rtol=0, atol=0)
    assert not y[2].count_nonzero()
    grad = torch.autograd.grad(y.sum(), r, create_graph=True)[0]
    assert grad[0].item() == pytest.approx(
        slope, abs=2e-5 if interpolate else 1e-12, rel=0
    )
    assert torch.autograd.grad(grad.sum(), r)[0].isfinite().all()
    assert SpacePhysicalBasis(4.0, 0, [3])(r, z, edges).shape == (3, 3)


def test_ejn_space_reference():
    from tace.models.physical_basis import (
        ExpWeightedjnSphericalBesselBasis,
        SpacePhysicalBasis,
        radial_spectrum,
    )

    official = pytest.importorskip("physical_basis").PhysicalBasis()
    x = np.linspace(0, 10, 1001)
    for degree, n in enumerate((8, 7, 6, 6)):
        eigen, rows = radial_spectrum(10.0, degree)
        reference = official.eigenvectors[degree, :, :n].T
        signs = np.sign((reference * rows[:n]).sum(axis=1))
        rows = rows[:n] * signs[:, None]
        np.testing.assert_allclose(
            eigen[:n], official.E_ln[degree, :n], atol=2e-7, rtol=0
        )
        np.testing.assert_allclose(rows, reference, atol=5e-8, rtol=0)
        w = np.pi / 10 * (np.arange(rows.shape[1]) + (1 if degree else 0.5))
        phase = x[:, None] * w
        fn = np.sin(phase) if degree else np.cos(phase)
        df = (np.cos(phase) if degree else -np.sin(phase)) * w
        np.testing.assert_allclose(fn @ rows.T, fn @ reference.T, atol=2e-6, rtol=0)
        np.testing.assert_allclose(df @ rows.T, df @ reference.T, atol=5e-5, rtol=0)

    numbers = torch.tensor([1, 6, 8])
    ejn = ExpWeightedjnSphericalBesselBasis(10.0, 3, numbers.tolist())
    spb = SpacePhysicalBasis(10.0, 3)
    assert ejn.widths == spb.widths == (8, 7, 6, 6)
    r = torch.linspace(0.01, 12.0, 241)
    i = torch.arange(len(r))
    edges = torch.stack((i % 3, i // 3 % 3))
    signs = (spb.coefficients * ejn.coefficients).sum(-1).sign()
    torch.testing.assert_close(
        ejn(r, torch.arange(3), edges) * signs,
        spb(r, numbers, edges),
        atol=4e-5,
        rtol=0,
    )


def test_ejn_boundary_spectrum_and_checkpoint(monkeypatch):
    import sys

    from scipy.special import roots_legendre

    monkeypatch.setitem(sys.modules, "physical_basis", None)
    basis = RadialBasis(cutoff=6.0, radial_basis="ejn", lmax=2, atomic_numbers=[1, 14])
    module = basis.radial_fn
    assert (
        basis.widths
        == RadialBasis(
            cutoff=6.0, radial_basis="ejn", lmax=2, max_eigenvalue=185
        ).widths
    )
    assert basis.widths[0] == 8
    assert module.coefficients.shape == (sum(basis.widths), 200)
    # Independently integrate the Rayleigh quotient in the scaled coordinate.
    t, wt = roots_legendre(700)
    x, wt = (1 + t) * 3, wt * 3
    for degree, offset in enumerate((0, *np.cumsum(basis.widths)[:-1])):
        w = module.frequencies[int(degree > 0)].numpy()
        c = module.coefficients[offset].numpy()
        phase = x[:, None] * w
        y = (np.sin(phase) if degree else np.cos(phase)) @ c
        slope = ((np.cos(phase) if degree else -np.sin(phase)) * w) @ c
        mass = wt @ (x**2 * y**2)
        energy = (wt * np.exp(x)) @ (x**2 * slope**2 + degree * (degree + 1) * y**2)
        assert energy / mass == pytest.approx(
            module.eigenvalues[offset].item(), rel=3e-6
        )
        assert abs((np.sin(w * 6) if degree else np.cos(w * 6)) @ c) < 1e-11

    # H-H, Si-Si, H-Si and Si-H evaluated at the same scaled distance.
    r0 = torch.tensor([0.534, 1.654, 1.094, 1.094])
    r = torch.cat((1.5 * r0, torch.tensor([3.20, 3.21, 5.99]))).requires_grad_()
    types = torch.tensor([0, 1])
    edges = torch.tensor([[0, 1, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0, 1]])
    saved = {k: v.clone() for k, v in module.state_dict().items()}
    expected = module(r, types, edges)
    torch.testing.assert_close(expected[:4], expected[0].expand_as(expected[:4]))
    assert expected[4].count_nonzero() and not expected[5].count_nonzero()
    assert expected[6].count_nonzero()
    slope = torch.autograd.grad(expected.sum(), r, create_graph=True)[0]
    torch.testing.assert_close(slope[:4] * r0, (slope[0] * r0[0]).expand(4))
    assert torch.autograd.grad(slope.sum(), r)[0].isfinite().all()
    module.coefficients.zero_()
    assert not module(r, types, edges).count_nonzero()
    module.load_state_dict(saved, strict=True)
    torch.testing.assert_close(module(r, types, edges), expected, rtol=0, atol=0)
    with pytest.raises(ImportError, match="tace\\[spb\\]"):
        RadialBasis(radial_basis="spb")


def test_ejn_shared_spectral_threshold():
    options = dict(radial_basis="ejn", cutoff=6.0, lmax=3, max_eigenvalue=284)
    shared = RadialBasis(**options)
    local = RadialBasis(**options, atomic_numbers=[1, 6, 8])
    assert local.widths == shared.widths == (10, 9, 8, 8)
    values = local.radial_fn.eigenvalues
    torch.testing.assert_close(values, shared.radial_fn.eigenvalues)
    assert 0 < values.min() and values.max() <= 284
    z = torch.tensor([1, 6, 8])
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    args = (torch.tensor([[1.3], [1.4], [1.5]]), torch.arange(3), edges, z)
    torch.testing.assert_close(local(*args), shared(*args), rtol=0, atol=0)
    tenth = values[9].item()
    for limit, count in [(tenth, 10), (math.nextafter(tenth, 0.0), 9)]:
        assert RadialBasis(**{**options, "max_eigenvalue": limit}).widths[0] == count


@pytest.mark.parametrize(
    "cutoff_cls",
    [CosineCutoff, MollifierCutoff, C2PolynomialCutoff, C3PolynomialCutoff],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("column", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cutoff_boundary_and_shape(cutoff_cls, dtype, column, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module = cutoff_cls(6.0).to(device=device, dtype=dtype)
    cutoff = module.cutoff
    below = torch.nextafter(cutoff, torch.zeros_like(cutoff))
    above = torch.nextafter(cutoff, 2 * cutoff)
    r = torch.stack([cutoff * 0, cutoff / 2, below, cutoff, above, cutoff * 2])
    if column:
        r = r[:, None]
    r.requires_grad_()
    value = module(r)
    assert value.shape == r.shape and value.dtype == dtype
    torch.testing.assert_close(value.flatten()[0], value.new_tensor(1.0))
    assert torch.isfinite(value).all()
    assert bool((value >= 0).all())
    for order in range(7):
        assert torch.isfinite(value).all(), order
        assert torch.equal(value[r >= cutoff], torch.zeros_like(value[r >= cutoff]))
        if order < 6:
            value = torch.autograd.grad(value.sum(), r, create_graph=True)[0]
    empty = torch.empty((0, 1) if column else (0,), device=device, dtype=dtype)
    assert module(empty).shape == empty.shape


@pytest.mark.parametrize(
    "cutoff_cls",
    [CosineCutoff, MollifierCutoff, C2PolynomialCutoff, C3PolynomialCutoff],
)
def test_cutoff_broadcast_and_derivatives(cutoff_cls):
    module = cutoff_cls(6.0)
    cutoff = torch.tensor([[2.0], [3.0], [6.0]], requires_grad=True)
    r = torch.tensor([[0.3], [2.0], [5.7]], requires_grad=True)
    actual = module(r, cutoff)
    assert actual.shape == r.shape
    expected = torch.stack([module(r[i], cutoff[i]) for i in range(3)])
    torch.testing.assert_close(actual, expected)
    assert torch.autograd.gradcheck(module, (r, cutoff))
    assert torch.autograd.gradgradcheck(module, (r, cutoff))
    _, tangent = torch.func.jvp(
        module, (r, cutoff), (torch.ones_like(r), torch.zeros_like(cutoff))
    )
    expected_tangent = torch.autograd.grad(actual.sum(), r)[0]
    torch.testing.assert_close(tangent, expected_tangent)


@pytest.mark.parametrize("cutoff_cls", [C2PolynomialCutoff, C3PolynomialCutoff])
@pytest.mark.parametrize("p", [1, 2, 5, 6, 50])
def test_polynomial_cutoff_legacy_agreement(cutoff_cls, p):
    module = cutoff_cls(6.0, p)
    r = torch.linspace(0.01, 5.7, 19, requires_grad=True)
    actual = module(r)
    expected = module.legacy_forward(r)
    torch.testing.assert_close(actual, module.calculate_envelope(r, module.cutoff, p))
    for order in range(4):
        torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
        if order < 3:
            actual = torch.autograd.grad(actual.sum(), r, create_graph=True)[0]
            expected = torch.autograd.grad(expected.sum(), r, create_graph=True)[0]


@pytest.mark.parametrize(
    "cutoff_cls,order", [(C2PolynomialCutoff, 3), (C3PolynomialCutoff, 4)]
)
@pytest.mark.parametrize("p", [5, 6, 50])
def test_polynomial_cutoff_near_boundary(cutoff_cls, order, p):
    module = cutoff_cls(6.0, p)
    r = torch.tensor([6.0 - 1e-3, 6.0 - 1e-6, 6.0 - 1e-8])
    with localcontext() as context:
        context.prec = 80
        expected = []
        for distance in r.tolist():
            x = Decimal.from_float(distance) / 6
            polynomial = sum(
                Decimal(math.comb(k + order - 1, order - 1)) * x**k for k in range(p)
            )
            expected.append(float((1 - x) ** order * polynomial))
    actual = module(r)
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=2e-13, atol=0)
    assert bool((actual > 0).all())


def test_two_body_energy():
    basis = GaussianBasis(cutoff=6.0, num_basis=7)
    pair = TwoBodyEnergy(64, 6.0, basis.num_basis)
    table = torch.randn(2, 64, requires_grad=True)
    types = torch.tensor([0, 1, 0])
    edges = torch.tensor([[0, 1], [1, 0]])
    r = torch.tensor([2.3, 2.3])
    assert pair.projection.bias is None
    assert pair.projection.weight.detach().std().item() == pytest.approx(
        0.05 / math.sqrt(table.shape[1]), rel=0.08
    )
    u, v = (table @ pair.projection.weight.T).chunk(2, dim=-1)
    gaussian = (-0.5 * (r[0] - torch.arange(7)).square()).exp()
    expected = 0.5 * ((u[0] * v[1] + v[0] * u[1]) * gaussian).sum()
    radial = basis(r[:, None])
    atomic = pair(r, table, edges, types, radial)
    for grad in torch.autograd.grad(atomic.sum(), (table, pair.projection.weight)):
        assert grad.isfinite().all() and grad.abs().sum() > 0
    torch.testing.assert_close(atomic[:2], (expected / 2).expand(2))
    assert atomic[2] == 0
    torch.testing.assert_close(pair(r, table, edges.flip(0), types, radial), atomic)
    isolated = pair(r[:0], table, edges[:, :0], types[:1], radial[:0]).sum()
    assert isolated.item() == 0
    assert not torch.autograd.grad(isolated, pair.projection.weight)[0].count_nonzero()
    # A periodic atom with its two opposite images is not an isolated atom.
    torch.testing.assert_close(
        pair(r, table, torch.zeros_like(edges), types[:1], radial).sum(),
        pair(r, table, edges, types[[0, 2]], radial).sum(),
    )
    dist = torch.tensor([0.75, 5.75], requires_grad=True)

    def energy(x, s):
        return pair(x, s, edges, types, basis(x[:, None]))

    assert torch.autograd.gradcheck(energy, (dist, table), fast_mode=True)
    assert torch.autograd.gradgradcheck(energy, (dist, table), fast_mode=True)


@pytest.mark.parametrize("cutoff", [1.0, 6.0])
def test_two_body_energy_boundaries(cutoff):
    pair = TwoBodyEnergy(1, cutoff, num_radial_basis=1)
    with torch.no_grad():
        pair.projection.weight.fill_(1)
    width = min(1.0, cutoff / 2)
    r = torch.tensor(
        [0.0, 0.55 * width, cutoff - 1e-8 * width, cutoff, cutoff + 0.01],
        requires_grad=True,
    )
    nodes = torch.arange(len(r))
    edges = torch.stack((nodes, nodes))
    value = pair(r, r.new_ones(1, 1), edges, torch.zeros_like(nodes), 1 + r[:, None])
    torch.testing.assert_close(value[:2], (1 + r[:2]) / 2)
    assert value[2] > 0
    assert not value[3:].count_nonzero()
    for _ in range(3):
        value = torch.autograd.grad(value.sum(), r, create_graph=True)[0]
        assert not value[3:].count_nonzero()
        assert value[2].abs() < 1e-3


@pytest.mark.parametrize("cutoff_name", ["cosine", "mollifier", "c2poly", "c3poly"])
@pytest.mark.parametrize("trainable", [False, True])
def test_zbl_cutoff_boundary(cutoff_name, trainable):
    module = ZBLBasis(cutoff_name, trainable=trainable)
    cutoff = 2 * module.covalent_radii[1]
    # Edges can be outside the element-dependent ZBL cutoff while still being
    # inside the model's graph cutoff.
    r = (cutoff + torch.tensor([0.0, 1e-8, 0.01])).requires_grad_()
    edges = torch.arange(6).reshape(3, 2)
    edge_index = torch.stack((edges.flatten(), edges.flip(1).flatten()))
    energy = module(
        r.repeat_interleave(2)[:, None],
        torch.zeros(6, dtype=torch.long),
        edge_index,
        torch.tensor([1]),
    ).sum()
    assert float(energy.detach()) == 0.0
    for order in range(6):
        energy = torch.autograd.grad(energy.sum(), r, create_graph=True)[0]
        assert torch.equal(energy, torch.zeros_like(energy)), order


@pytest.mark.parametrize(
    "name,envelope",
    [
        ("cosine", CosineCutoff),
        ("mollifier", MollifierCutoff),
        ("c2poly", C2PolynomialCutoff),
        ("c3poly", C3PolynomialCutoff),
    ],
)
def test_zbl_screening(name, envelope):
    fixed = ZBLBasis(name, p=3)
    assert not tuple(fixed.parameters())
    shapes = {
        "c": (4,),
        "p": (),
        "covalent_radii": covalent_radii.shape,
        "a_exp": (),
        "a_prefactor": (),
    }
    assert {k: v.shape for k, v in fixed.state_dict().items()} == shapes

    module = ZBLBasis(name, trainable=True, p=3)
    assert {k: v.shape for k, v in module.state_dict().items()} == shapes
    parameters = dict(module.named_parameters())
    initial = {
        "a_prefactor": 0.4543,
        "a_exp": 0.300,
    }
    assert parameters.keys() == initial.keys()
    for key, value in initial.items():
        torch.testing.assert_close(parameters[key], torch.tensor(value), rtol=0, atol=0)
        torch.testing.assert_close(parameters[key], getattr(fixed, key), rtol=0, atol=0)
        assert key in dict(fixed.named_buffers())
        assert key not in dict(module.named_buffers())
    r = torch.tensor([0.65, 1.25], requires_grad=True)
    atoms = torch.tensor([8, 14])
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    node_type = torch.tensor([0, 1, 0, 1])
    inputs = (node_type, edge_index, atoms)
    initial_energy = [
        m(r.repeat_interleave(2)[:, None], *inputs) for m in (fixed, module)
    ]
    torch.testing.assert_close(*initial_energy, rtol=0, atol=0)
    initial_force = [-torch.autograd.grad(e.sum(), r)[0] for e in initial_energy]
    torch.testing.assert_close(*initial_force, rtol=0, atol=0)

    with torch.no_grad():
        module.a_exp.add_(0.02)
        module.a_prefactor.mul_(0.95)
    observed = module(r.repeat_interleave(2)[:, None], *inputs)
    reference = {k: v.detach().clone().requires_grad_() for k, v in parameters.items()}
    a = reference["a_prefactor"] * 0.529 / atoms.double().pow(reference["a_exp"]).sum()
    rates = r.new_tensor([3.2, 0.9423, 0.4028, 0.2016])
    phi = (module.c * (-r[:, None] / a * rates).exp()).sum(-1)
    cutoff = module.covalent_radii[atoms].sum()
    fn = (
        envelope(cutoff.item(), 3)
        if name in ("c2poly", "c3poly")
        else envelope(cutoff.item())
    )
    pair = 14.3996 * 8 * 14 / r * phi * fn(r)
    expected = 0.5 * pair.repeat_interleave(2)
    torch.testing.assert_close(observed, expected)
    force = -torch.autograd.grad(observed.sum(), r, create_graph=True)[0]
    force_ref = -torch.autograd.grad(expected.sum(), r, create_graph=True)[0]
    torch.testing.assert_close(force, force_ref)
    gradients = torch.autograd.grad(force.square().sum(), tuple(parameters.values()))
    torch.testing.assert_close(
        gradients,
        torch.autograd.grad(force_ref.square().sum(), tuple(reference.values())),
    )
    assert all(torch.all(g.isfinite() & (g != 0)) for g in gradients)


@pytest.mark.parametrize("name", ["c2poly", "c3poly"])
def test_zbl_functional_capture(name):
    from torch.fx.experimental.proxy_tensor import make_fx

    module = ZBLBasis(name, trainable=True)
    node_type = torch.tensor([0, 1, 0])
    edges = torch.tensor([[0, 1], [1, 0]])
    atoms = torch.tensor([8, 14])
    r = torch.tensor([0.65, 0.65], requires_grad=True)
    expected = module(r[:, None], node_type, edges, atoms)
    torch.testing.assert_close(module(r, node_type, edges, atoms), expected)
    assert expected[2] == 0
    empty = module(r[:0], node_type, edges[:, :0], atoms)
    torch.testing.assert_close(empty, torch.zeros(3))
    state = {**dict(module.named_parameters()), **dict(module.named_buffers())}

    def evaluate(distance, *values):
        energy = torch.func.functional_call(
            module, dict(zip(state, values)), (distance, node_type, edges, atoms)
        )
        force = -torch.autograd.grad(energy.sum(), distance, create_graph=True)[0]
        gradients = torch.autograd.grad(force.square().sum(), values[:2])
        return energy, force, *gradients

    captured = make_fx(evaluate, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
        r, *state.values()
    )
    with torch.no_grad():
        module.a_exp.add_(0.02)
        module.a_prefactor.mul_(0.95)
    for distance in (r, r + 0.1):
        torch.testing.assert_close(
            captured(distance, *state.values()), evaluate(distance, *state.values())
        )


@pytest.mark.parametrize(
    "cutoff_cls",
    [CosineCutoff, MollifierCutoff, C2PolynomialCutoff, C3PolynomialCutoff],
)
def test_cutoff_compilation(cutoff_cls):
    module = cutoff_cls(6.0)
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True, dynamic=True)
    for count in (4, 7, 0):
        r = torch.linspace(0.0, 6.01, count).unsqueeze(-1).requires_grad_()
        actual = compiled(r)
        expected = module(r)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), r)[0],
            torch.autograd.grad(expected.sum(), r)[0],
        )


@pytest.mark.parametrize("cutoff_cls", [C2PolynomialCutoff, C3PolynomialCutoff])
@pytest.mark.parametrize("p", [2, 5, 50])
def test_polynomial_cutoff_functional_capture(cutoff_cls, p):
    from torch.fx.experimental.proxy_tensor import make_fx

    module = cutoff_cls(6.0, p)

    def evaluate(r, cutoff):
        return torch.func.functional_call(module, {"cutoff": cutoff}, (r,))

    r = torch.linspace(0.1, 6.01, 8)
    captured = make_fx(evaluate, tracing_mode="symbolic")(r, module.cutoff)
    for cutoff in (module.cutoff, module.cutoff + 1):
        torch.testing.assert_close(captured(r, cutoff), module(r, cutoff))


@pytest.mark.parametrize("cutoff_cls", [C2PolynomialCutoff, C3PolynomialCutoff])
def test_polynomial_cutoff_cuda_graph(cutoff_cls):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module = cutoff_cls(6.0).cuda()
    r = torch.tensor([0.0, 2.0, 5.99999999, 6.0, 6.1], device="cuda")
    expected = module(r)
    capture = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(capture):
        actual = module(r)
    capture.replay()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("name", ["j0", "j1", "j3", "j12", "jn"])
def test_spherical_bessel_compilation(name):
    torch.compiler.reset()
    basis = RadialBasis(
        radial_basis=name,
        lmax=2,
        num_basis=[3, 2, 1] if name == "jn" else 4,
        trainable=name == "jn",
    )
    compiled = torch.compile(basis, backend="aot_eager", fullgraph=True, dynamic=True)
    for size in (4, 7, 0):
        r = torch.linspace(0, 5.9, size).unsqueeze(-1).requires_grad_()
        args = (r, torch.empty(0), torch.empty(2, 0, dtype=torch.long), torch.empty(0))
        actual, _ = compiled(*args)
        expected, _ = basis(*args)
        torch.testing.assert_close(actual, expected)
        inputs = (r, *basis.parameters())
        actual_grad = torch.autograd.grad(actual.sum(), inputs)
        expected_grad = torch.autograd.grad(expected.sum(), inputs)
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("name", ["j0", "bessel", "j1", "j3", "j12"])
def test_spherical_bessel_selection(name):
    basis = RadialBasis(
        radial_basis=name,
        num_basis=4,
        apply_cutoff=False,
        trainable=name in ("j0", "bessel"),
    )
    if name in ("j0", "bessel"):
        assert isinstance(basis.radial_fn, j0SphericalBesselBasis)
        assert not tuple(basis.radial_fn.parameters())
        assert set(basis.radial_fn.state_dict()) == {
            "cutoff",
            "prefactor",
            "bessel_weights",
        }
        reference = j0SphericalBesselBasis(num_basis=4)
    else:
        assert isinstance(basis.radial_fn, jnSphericalBesselBasis)
        reference = jnSphericalBesselBasis(order=int(name[1:]), num_basis=4)
        assert basis.radial_fn.order == (int(name[1:]),)
    r = torch.tensor([[0.0], [0.1], [2.0], [5.9]], requires_grad=True)
    actual, _ = basis(r, None, None, None)
    expected = reference(r, None, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.shape == (4, 4)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), r)[0],
        torch.autograd.grad(expected.sum(), r)[0],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("counts", [[3], [4, 3, 2, 1]])
def test_degree_bessel_basis(counts):
    cutoff = 6.0
    basis = RadialBasis(
        radial_basis="jn",
        lmax=len(counts) - 1,
        num_basis=counts,
        cutoff=cutoff,
        apply_cutoff=False,
    )
    r = torch.tensor([[0.0], [1e-8], [1.23], [5.999], [cutoff]], requires_grad=True)
    actual, _ = basis(r, None, None, None)
    assert basis.widths == tuple(counts)
    assert actual.shape == (len(r), sum(counts))
    reference = [
        SphericalBesselBasis(cutoff, n, width) for n, width in enumerate(counts)
    ]
    for d in range(3):
        value = actual if d == 0 else basis.radial_fn(r, derivative=d)
        expected = torch.cat([fn(r, derivative=d) for fn in reference], -1)
        torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("counts", [2, [], [1], [1, 2, 3], [1, 0], [True, 1], [1.5, 2]])
def test_degree_bessel_counts(counts):
    with pytest.raises(ValueError, match="num_radial_basis"):
        RadialBasis(radial_basis="jn", lmax=1, num_basis=counts)


@pytest.mark.parametrize(
    "p,lo,hi,coefficients",
    [
        (4, 0.55, 0.95, (20, -45, 36, -10)),
        (5, 0.55, 0.95, (35, -84, 70, -20)),
        (7, 0.3, 1.2, (84, -216, 189, -56)),
    ],
)
def test_smooth_floor_transform(p, lo, hi, coefficients):
    transform = SmoothFloorTransform(p, r_min=lo, r_max=hi)
    r = torch.linspace(lo, hi, 65, dtype=torch.float64, requires_grad=True)
    t = (r - lo) / (hi - lo)
    a, b, c, d = coefficients
    expected = lo + (hi - lo) * t.pow(p) * (a + t * (b + t * (c + t * d)))
    actual = transform(r)
    torch.testing.assert_close(actual, expected)
    for order in range(1, 4):
        actual = torch.autograd.grad(actual.sum(), r, create_graph=True)[0]
        expected = torch.autograd.grad(expected.sum(), r, create_graph=True)[0]
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-10)
        torch.testing.assert_close(actual[[0, -1]], r.new_tensor([0, order == 1]))
    outside = r.new_tensor([0, lo / 2, hi + 1])
    torch.testing.assert_close(transform(outside), outside.clamp_min(lo))


def test_smooth_floor_shared_power_and_raw_cutoff():
    r = torch.tensor([0.0, 0.55, 0.75, 0.95, 1.2, 4.0], dtype=torch.float64)
    ids = torch.zeros(1, dtype=torch.long)
    edges = ids.expand(2, r.numel())
    for basis, p, midpoint in (("j0", 4, 0.68125), ("gaussian", 5, 0.65)):
        module = RadialBasis(
            4.0,
            6,
            radial_basis=basis,
            distance_transform="SmoothFloor",
            cutoff_fn="c3poly",
            polynomial_cutoff=p,
            apply_cutoff=False,
        ).double()
        s = r.new_tensor([0.55, 0.55, midpoint, 0.95, 1.2, 4.0])
        phi, env = module(r[:, None], ids, edges, ids)
        torch.testing.assert_close(phi, module.radial_fn(s[:, None], ids, edges))
        torch.testing.assert_close(env, C3PolynomialCutoff(4.0, p)(r[:, None]))
        assert env[0] != env[1]
    for basis, count in (("jn", None), ("spb", None), ("ejn", None), ("j0", [3, 2])):
        with pytest.raises(ValueError, match="SmoothFloor requires one shared"):
            RadialBasis(
                radial_basis=basis, num_basis=count, distance_transform="SmoothFloor"
            )
    for invalid in (3, 4.5, True):
        with pytest.raises(ValueError, match="integer polynomial_cutoff >= 4"):
            RadialBasis(distance_transform="SmoothFloor", polynomial_cutoff=invalid)
    for lo, hi in ((0.8, 0.8), (-0.1, 1.0), (0.3, math.inf)):
        with pytest.raises(ValueError, match="r_min < r_max"):
            SmoothFloorTransform(r_min=lo, r_max=hi)
    with pytest.raises(ValueError, match="Unknown distance_transform"):
        RadialBasis(distance_transform="SmoothFlor")


def test_radial_spectral_defaults():
    def basis(name, cutoff, limit=None):
        return RadialBasis(
            cutoff=cutoff, radial_basis=name, lmax=3, max_eigenvalue=limit
        )

    for cutoff, limit, widths in (
        (4.76, 28, (8, 7, 7, 6)),
        (6, 18, (8, 7, 7, 6)),
        (12, 5, (8, 8, 7, 7)),
        (20, 2, (9, 8, 8, 7)),
    ):
        assert basis("jn", cutoff).widths == basis("jn", cutoff, limit).widths == widths
        assert [basis(f"j{i}", cutoff).num_basis for i in range(4)] == list(widths)
        assert basis("bessel", cutoff).num_basis == widths[0]

    threshold = (8 * math.pi / 6) ** 2
    for cutoff, widths in ((5, (6, 6, 5, 5)), (6, (8, 7, 7, 6)), (8, (10, 10, 9, 9))):
        explicit = basis("jn", cutoff, threshold).widths
        assert explicit == widths
        assert basis("j0", cutoff, threshold).num_basis == explicit[0]
    gaussian = basis("gaussian", 6)
    assert gaussian.num_basis == 8
    for fn in (GaussianBasis(cutoff=6, num_basis=8), gaussian.radial_fn):
        assert fn(torch.tensor([[6 / 7]]))[0, 0].item() == pytest.approx(math.exp(-0.5))
    single = RadialBasis(cutoff=6, radial_basis="gaussian", num_basis=1).radial_fn
    torch.testing.assert_close(
        single(torch.tensor([[0.0], [6.0]])), torch.tensor([[1.0], [math.exp(-0.5)]])
    )

    # Include a mode exactly at the threshold, but not below it.
    for name, limit, n in [
        ("j0", threshold, 8),
        ("j2", (compute_jn_zeros(2, 3)[-1] / 6) ** 2, 3),
    ]:
        for value, expected in [(limit, n), (math.nextafter(limit, 0.0), n - 1)]:
            selected = RadialBasis(cutoff=6, radial_basis=name, max_eigenvalue=value)
            assert selected.num_basis == expected


def test_space_spectral_threshold():
    data = pytest.importorskip("physical_basis").PhysicalBasis()
    limit = data.return_eigenvalue(7, 0)
    for R in (5.0, 8.0):
        default = RadialBasis(R, radial_basis="spb", lmax=3).widths
        assert (
            default
            == RadialBasis(R, radial_basis="spb", lmax=3, max_eigenvalue=178).widths
        )
        assert default == (8, 7, 6, 6)
        assert RadialBasis(
            R, radial_basis="spb", lmax=3, max_eigenvalue=36.0
        ).widths == (3, 2, 1, 1)
    for value, n in ((limit, 8), (math.nextafter(limit, 0.0), 7)):
        assert RadialBasis(radial_basis="spb", max_eigenvalue=value).num_basis == n


@pytest.mark.parametrize(
    "name,counts,limit,match",
    [
        ("j0", 8, 20.0, "only one"),
        ("jn", [2, 1], 20.0, "only one"),
        ("spb", [2, 1], 36.0, "only one"),
        ("j0", None, float("nan"), "finite positive"),
        ("jn", None, True, "finite positive"),
        ("spb", None, 0, "finite positive"),
        ("jn", None, 0.4, "empty"),
        ("ejn", None, 0.4, "empty"),
        ("gaussian", None, 20, "eigenvalue"),
    ],
)
def test_radial_spectral_errors(name, counts, limit, match):
    with pytest.raises(ValueError, match=match):
        RadialBasis(
            radial_basis=name,
            lmax=1,
            num_basis=counts,
            max_eigenvalue=limit,
            atomic_numbers=[1],
        )


@pytest.mark.parametrize("name", ["j-1", "j1.5", "jx"])
def test_spherical_bessel_invalid_name(name):
    with pytest.raises(ValueError, match="Unknown radial_basis"):
        RadialBasis(radial_basis=name)


@pytest.mark.parametrize("version", ["mlp_v1", "mlp_v2"])
@pytest.mark.parametrize("hidden", [[], [4, 4]])
def test_batch_mlp_matches_independent_paths(version, hidden, double_precision):
    from types import SimpleNamespace

    from e3nn import o3

    from tace.models.mlp import BATCH_MLP

    product = SimpleNamespace(
        irreps_in1=o3.Irreps("2x0e"),
        irreps_in2=o3.Irreps("0e+1o+2e"),
        instructions=[(0, l, i, "uvu", True) for i, l in enumerate([1, 0, 1, 2])],
        weight_numel=8,
    )
    net = BATCH_MLP[version].from_product(
        product, [2, 1, 1], hidden, context_features=2, bias=True, rms_norm=True
    )
    x = torch.randn(5, 4, requires_grad=True)
    context = torch.randn(3, 2, requires_grad=True)
    ids = torch.tensor([1, 0, 1, 2, 0])
    actual = net(((x, None), (context, ids)))
    a, b, c = [
        m(torch.cat((v, context[ids]), 1))
        for m, v in zip(net.branches, x.split([2, 1, 1], 1))
    ]
    expected = torch.cat((b[:, :2], a, b[:, 2:], c), 1)
    inputs = (x, context, *net.parameters())

    def derivatives(y):
        grads = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
        return grads, torch.autograd.grad(grads[0].sum(), inputs, allow_unused=True)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(derivatives(actual), derivatives(expected))
