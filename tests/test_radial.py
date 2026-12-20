"""Radial bases, covalent radii and cutoff derivatives."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch
from ase.data import covalent_radii

from equivariantx.nn import SphericalBesselBasis
from equivariantx.nn.bessel import compute_jn_zeros
from tace.models.physical_prior import get_covalent_radii
from tace.models.radial import (
    AgnesiTransform,
    C2PolynomialCutoff,
    C3PolynomialCutoff,
    CosineCutoff,
    MollifierCutoff,
    RadialBasis,
    SoftTransform,
    j0SphericalBesselBasis,
    jnSphericalBesselBasis,
)
from tace.models.short_range import Attenuation, NLHBasis, ZBLBasis

pytestmark = pytest.mark.usefixtures("double_precision")


def test_nlh_pairs():
    module = NLHBasis(
        [26, 6, 8, 1, 94], cutoff=6.0, covalent_radii={"type": "pyykko", "scale": 1.1}
    )
    assert not list(module.parameters())
    torch.testing.assert_close(module.pairs, module.pairs.transpose(0, 1))
    types = torch.tensor([0, 0, 1, 2, 3, 3, 4, 2])
    indices = torch.arange(len(types))
    edges = torch.stack([indices, indices ^ 1])
    r = torch.tensor([1.4, 0.9, 0.42, 1.7], requires_grad=True)
    # DeePMD-kit v3.2.1 InnerPotential("nlh"), Fe–Fe, C–O, H–H and Pu–O.
    energy = torch.tensor(
        [4.871521743005453, 5.075371188838095, 0.769952732291648, 2.7414453319545657]
    )
    force = torch.tensor(
        [29.21630493106323, 43.075451319792585, 12.898861407589479, 15.733371816305734]
    )
    actual = module(r.repeat_interleave(2), types, edges)
    torch.testing.assert_close(
        actual, energy.repeat_interleave(2) / 2, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        -torch.autograd.grad(actual.sum(), r)[0], force, atol=1e-12, rtol=1e-12
    )
    assert not module(torch.empty(0, 1), types[:1], edges[:, :0]).any()


def test_nlh_coverage():
    for z in (0, 119):
        with pytest.raises(ValueError, match="atomic numbers"):
            NLHBasis([z], cutoff=6.0)
    config = {"type": "pyykko", "scale": 1.1}
    with pytest.raises(ValueError, match="5.104"):
        NLHBasis([55], cutoff=5.0, covalent_radii=config)
    module = NLHBasis(range(1, 119), cutoff=6.0, covalent_radii=config)
    src, dst = torch.triu_indices(118, 118)
    nodes = torch.arange(118)
    radii = module.pairs[src, dst, 0]
    distances = (
        radii[:, None] * torch.tensor([1e-7, 0.25, 0.9, 1.0, 1.01])
    ).requires_grad_()
    edges = torch.stack([src, dst]).repeat_interleave(distances.size(1), dim=1)
    energy = module(distances.flatten(), nodes, edges)
    force = -torch.autograd.grad(energy.sum(), distances)[0]
    assert torch.isfinite(force).all() and (force[:, :3] > 0).all()
    assert not force[:, 3:].any()


def test_nlh_cutoff():
    module = NLHBasis([6], cutoff=6.0)
    r = torch.tensor([2 * covalent_radii[6], 2.0], requires_grad=True)
    nodes = torch.zeros(2, dtype=torch.long)
    energy = module(r, nodes, torch.tensor([[0, 1], [1, 0]]))
    assert not energy.any()
    for _ in range(3):
        energy = torch.autograd.grad(energy.sum(), r, create_graph=True)[0]
        assert not energy.any()


def test_ase_radius_defaults():
    from tace.dataset.element import ATOMIC_COVALENT_RADII

    np.testing.assert_array_equal(get_covalent_radii(), covalent_radii)
    np.testing.assert_array_equal(ATOMIC_COVALENT_RADII, covalent_radii)


def test_pyykko_radius_indices_and_scaling():
    radii = get_covalent_radii("pyykko")
    assert radii.shape == (119,)
    np.testing.assert_array_equal(
        radii[[1, 2, 3, 6, 8, 26, 118]], [0.32, 0.46, 1.33, 0.75, 0.63, 1.16, 1.57]
    )
    np.testing.assert_allclose(
        get_covalent_radii("pyykko", 1.1), radii * 1.1, rtol=0, atol=1e-15
    )
    np.testing.assert_array_equal(
        get_covalent_radii("pyykko", 1.234567)[1:4], [0.3951, 0.5679, 1.6420]
    )
    radii[:] = 0
    assert get_covalent_radii("pyykko")[2] == 0.46


@pytest.mark.parametrize(
    "options",
    [
        {"type": "unknown"},
        {"type": None},
        {"scale": 0},
        {"scale": -1},
        {"scale": True},
        {"scale": float("inf")},
    ],
)
def test_invalid_radius_selection(options):
    with pytest.raises(ValueError, match="covalent_radii"):
        get_covalent_radii(**options)


@pytest.mark.parametrize(
    "name,cls",
    [
        (None, None),
        ("Agnesi", AgnesiTransform),
        ("Soft", SoftTransform),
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
    torch.testing.assert_close(modes, basis.radial_fn(transformed, types, index))
    torch.testing.assert_close(cutoff, basis.cutoff_fn(r))
    zero_order = RadialBasis(
        radial_basis="jn", lmax=0, distance_transform=name, apply_cutoff=False
    )
    torch.testing.assert_close(
        zero_order(r, types, index, z), (modes, cutoff), rtol=0, atol=0
    )


def test_invalid_distance_transform():
    with pytest.raises(ValueError, match="distance_transform"):
        RadialBasis(distance_transform="Attenuation")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_short_range_attenuation(dtype):
    module = Attenuation().to(dtype)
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


@pytest.mark.parametrize(
    "cutoff_cls,order", [(C2PolynomialCutoff, 3), (C3PolynomialCutoff, 4)]
)
@pytest.mark.parametrize("p", [1, 2, 5, 6, 50])
def test_polynomial_cutoff_derivatives(cutoff_cls, order, p):
    module = cutoff_cls(6.0, p)
    r = torch.linspace(0.01, 5.7, 19, requires_grad=True)
    x = r / module.cutoff
    coefficient = -p * math.comb(p + order - 1, order - 1) / module.cutoff
    expected = coefficient * x.pow(p - 1) * (1 - x).pow(order - 1)
    actual = torch.autograd.grad(module(r).sum(), r, create_graph=True)[0]
    for derivative in range(1, 4):
        torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
        if derivative < 3:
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


@pytest.mark.parametrize(
    "cutoff_name", ["cosine", "mollifier", "c2poly", "c3poly", "c2taylor", "c3taylor"]
)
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
@pytest.mark.parametrize("preset", [None, "lammps"])
def test_zbl_screening(name, envelope, preset):
    fixed = ZBLBasis(name, p=3, type=preset)
    assert not tuple(fixed.parameters())
    shapes = {
        "c": (4,),
        "p": (),
        "covalent_radii": covalent_radii.shape,
        "a_exp": (),
        "a_prefactor": (),
    }
    assert {k: v.shape for k, v in fixed.state_dict().items()} == shapes

    module = ZBLBasis(name, trainable=True, p=3, type=preset)
    assert {k: v.shape for k, v in module.state_dict().items()} == shapes
    parameters = dict(module.named_parameters())
    initial = {
        "a_prefactor": 0.4543 if preset is None else 0.88534,
        "a_exp": 0.300 if preset is None else 0.23,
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
    rates = r.new_tensor(
        [3.2, 0.9423, 0.4028, 0.2016]
        if preset is None
        else [3.1998, 0.94229, 0.4029, 0.20162]
    )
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


@pytest.mark.parametrize("name", ["c2poly", "c3poly", "c2taylor", "c3taylor"])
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
    assert basis("gaussian", 6).num_basis == 8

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


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize(
    "elements", [(1, 1), (2, 2), (3, 3), (6, 6), (8, 8), (26, 26), (1, 8), (3, 8)]
)
def test_zbl_taylor_values_and_mixed_derivatives(order, elements):
    module = ZBLBasis(
        f"c{order}taylor",
        trainable=True,
        type="lammps",
        covalent_radii={"type": "pyykko", "scale": 1.1},
    )
    numbers = torch.tensor(elements)
    cutoff = module.covalent_radii[numbers].sum()
    distance = (cutoff * torch.tensor([0.1, 0.35, 0.7])).requires_grad_()
    indices = torch.arange(2 * len(distance))
    edges = torch.stack((indices, indices ^ 1))
    actual = (
        module(distance.repeat_interleave(2), indices % 2, edges, numbers)
        .reshape(-1, 2)
        .sum(-1)
    )
    a = module.a_prefactor * 0.529 / numbers.double().pow(module.a_exp).sum()
    rates = distance.new_tensor([3.1998, 0.94229, 0.4029, 0.20162]) / a

    def uncut(r):
        return (
            14.3996
            * elements[0]
            * elements[1]
            * (module.c * (-r[..., None] * rates).exp()).sum(-1)
            / r
        )

    endpoint = cutoff.detach().requires_grad_()
    derivative = uncut(endpoint)
    expected = uncut(distance) - derivative
    for k in range(1, order + 1):
        derivative = torch.autograd.grad(derivative, endpoint, create_graph=True)[0]
        expected = expected - derivative * (distance - endpoint) ** k / math.factorial(
            k
        )
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=1e-10)
    assert (actual > 0).all()
    actual_force = -torch.autograd.grad(actual.sum(), distance, create_graph=True)[0]
    expected_force = -torch.autograd.grad(expected.sum(), distance, create_graph=True)[
        0
    ]
    torch.testing.assert_close(actual_force, expected_force, rtol=2e-11, atol=1e-9)
    assert (actual_force > 0).all()
    torch.testing.assert_close(
        torch.autograd.grad(actual_force.square().sum(), tuple(module.parameters())),
        torch.autograd.grad(expected_force.square().sum(), tuple(module.parameters())),
        rtol=2e-10,
        atol=1e-7,
    )


@pytest.mark.parametrize("order", [2, 3])
def test_zbl_taylor_near_cutoff(order):
    module = ZBLBasis(
        f"c{order}taylor",
        type="lammps",
    )
    cutoff = 2 * module.covalent_radii[2]
    distance = cutoff * (1 - torch.tensor([1e-3, 1e-5, 1e-8, 1e-10]))
    screening = module.a_prefactor * 0.529 / (2 * torch.tensor(2.0).pow(module.a_exp))
    rates = torch.tensor([3.1998, 0.94229, 0.4029, 0.20162]) / screening
    actual = module.taylor_potential(distance[:, None], cutoff, screening).squeeze(-1)
    expected = []
    with localcontext() as ctx:
        ctx.prec = 85
        R = Decimal.from_float(float(cutoff))
        for r_value in distance.tolist():
            r = Decimal.from_float(r_value)
            total = Decimal(0)
            for weight, rate in zip(module.c.tolist(), rates.tolist()):
                c, k = Decimal.from_float(weight), Decimal.from_float(rate)
                value = (-k * r).exp() / r
                for j in range(order + 1):
                    series = sum((k * R) ** i / math.factorial(i) for i in range(j + 1))
                    derivative = (
                        (-1) ** j
                        * math.factorial(j)
                        * (-k * R).exp()
                        * series
                        / R ** (j + 1)
                    )
                    value -= derivative * (r - R) ** j / math.factorial(j)
                total += c * value
            expected.append(float(total))
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=2e-12, atol=0)
    assert (actual > 0).all()


@pytest.mark.parametrize("name", ["c2taylor", "c3taylor"])
@pytest.mark.parametrize("trainable", [False, True])
def test_zbl_screening_initialization(name, trainable):
    module = ZBLBasis(
        name,
        trainable=trainable,
        type="lammps",
    )
    assert module.a_exp.item() == 0.23
    assert module.a_prefactor.item() == 0.88534
    torch.testing.assert_close(
        module.c, torch.tensor([0.18175, 0.50986, 0.28022, 0.028171]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        module.decay_rates,
        torch.tensor([3.1998, 0.94229, 0.4029, 0.20162]),
        rtol=0,
        atol=0,
    )
    assert tuple(dict(module.named_parameters())) == (
        ("a_exp", "a_prefactor") if trainable else ()
    )


@pytest.mark.parametrize("preset", ["custom", "dpa4.5", True, [0.2]])
def test_zbl_invalid_type(preset):
    with pytest.raises(ValueError, match="zbl.type"):
        ZBLBasis("c2taylor", type=preset)


@pytest.mark.parametrize("transform", ["Agnesi", "Soft"])
def test_shared_covalent_radii_in_transforms(transform):
    from tace.models.physical_prior import get_covalent_radii

    config = {"type": "pyykko", "scale": 1.2}
    radial = RadialBasis(distance_transform=transform, covalent_radii=config)
    zbl = ZBLBasis("c2taylor", covalent_radii=config)
    expected = torch.from_numpy(get_covalent_radii(**config))
    torch.testing.assert_close(
        radial.distance_transform.covalent_radii, expected, rtol=0, atol=0
    )
    torch.testing.assert_close(zbl.covalent_radii, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        Attenuation(config).covalent_radii, expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("basis", ["spb", "ejn"])
def test_physical_basis_covalent_radii(basis):
    from tace.models.physical_prior import get_covalent_radii

    if basis == "spb":
        pytest.importorskip("physical_basis")
    config = {"type": "pyykko", "scale": 1.2}
    radial = RadialBasis(
        radial_basis=basis,
        lmax=0,
        num_basis=[2],
        atomic_numbers=[1, 2],
        covalent_radii=config,
    )
    expected = 0.7 * get_covalent_radii(**config)
    if basis == "ejn":
        expected = expected[[1, 2]]
    torch.testing.assert_close(
        radial.radial_fn.lengthscale, torch.from_numpy(expected), rtol=0, atol=0
    )
