################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import pytest
import torch

from tace.models.les import (
    COULOMB_FACTOR,
    NORM_FACTOR,
    SELF_FACTOR,
    LatentMultipoleEwald,
    gaussian_radial,
)

DTYPE = torch.float64


def moments(n=3, device="cpu"):
    r = torch.randn(n, 3, dtype=DTYPE, device=device).requires_grad_()
    q = (0.1 * torch.randn(n, dtype=DTYPE, device=device)).requires_grad_()
    mu = (0.1 * torch.randn(n, 3, dtype=DTYPE, device=device)).requires_grad_()
    raw = torch.randn(n, 3, 3, dtype=DTYPE, device=device)
    quad = (raw + raw.mT) * 0.02
    quad = (
        quad
        - quad.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
        * torch.eye(3, device=device)
        / 3
    )
    return r, q, mu, quad.requires_grad_()


def dense_periodic(r, cell, q, mu, quad, sigma=1.0, dl=2.0, bound=8):
    """Independent full +/- reciprocal grid, without packing or half-space weights."""
    integers = torch.cartesian_prod(
        *[torch.arange(-bound, bound + 1, device=r.device)] * 3
    )
    k = 2 * math.pi * integers.to(DTYPE) @ torch.linalg.inv(cell).T
    k2 = k.square().sum(-1)
    keep = (k2 > 0) & (k2 < (2 * math.pi / dl) ** 2)
    k, k2 = k[keep], k2[keep]
    phase = r @ k.T
    amplitude = q[:, None] - 0.5 * torch.einsum("ka,nab,kb->nk", k, quad, k)
    sf = ((amplitude + 1j * (mu @ k.T)) * torch.exp(1j * phase)).sum(0)
    energy = (
        NORM_FACTOR
        / cell.det().abs()
        * (torch.exp(-0.5 * sigma**2 * k2) / k2 * sf.abs().square()).sum()
    )
    return energy - SELF_FACTOR * (
        q.square().sum() / sigma
        + mu.square().sum() / (3 * sigma**3)
        + quad.square().sum() / (10 * sigma**5)
    )


@pytest.mark.parametrize("responses", [False, True])
def test_periodic_energy_force_stress_and_training_gradients(responses):
    r, q, mu, quad = moments()
    cell = torch.tensor(
        [[4.3, 0, 0], [0.2, 4.7, 0], [0.3, -0.1, 5.1]], dtype=DTYPE, requires_grad=True
    )
    kappa = torch.rand(3, dtype=DTYPE, requires_grad=True) * 0.01
    raw = torch.randn(3, 3, 3, dtype=DTYPE)
    alpha = (raw @ raw.mT * 0.001).requires_grad_()
    expected = dense_periodic(r, cell, q, mu, quad)
    kwargs = dict(latent_dipoles=mu, latent_quads=quad)
    inputs = (r, cell, q, mu, quad)
    if responses:
        phi, minus_field = torch.autograd.grad(
            expected, (q, mu), create_graph=True, retain_graph=True
        )
        expected = (
            expected
            - 0.5 * (kappa * phi.square()).sum()
            - 0.5 * torch.einsum("na,nab,nb->", minus_field, alpha, minus_field)
        )
        kwargs.update(latent_kappas=kappa, latent_alphas=alpha)
        inputs += (kappa, alpha)
    actual = LatentMultipoleEwald()(r, cell[None], q, **kwargs)["E_lr"].sum()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    grads = [
        torch.autograd.grad(e, inputs, create_graph=True, retain_graph=True)
        for e in (actual, expected)
    ]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    # Force/stress supervision differentiates these geometric gradients again.
    losses = [values[0].square().sum() + values[1].square().sum() for values in grads]
    updates = [
        torch.autograd.grad(loss, inputs[2:], retain_graph=True) for loss in losses
    ]
    for a, b in zip(*updates):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


def test_isolated_multipoles_match_cartesian_derivatives():
    r, q, mu, quad = moments(2)
    x = r[1] - r[0]

    def kernel(x):
        d = x.norm()
        return torch.erf(d / math.sqrt(2)) / d

    derivative = kernel
    tensors = [kernel(x)]
    for _ in range(4):
        derivative = torch.func.jacrev(derivative)
        tensors.append(derivative(x))
    energy = q.prod() * tensors[0] + torch.einsum(
        "a,a->", q[0] * mu[1] - q[1] * mu[0], tensors[1]
    )
    energy = energy + torch.einsum(
        "ab,ab->",
        0.5 * (q[0] * quad[1] + q[1] * quad[0]) - torch.outer(mu[0], mu[1]),
        tensors[2],
    )
    energy = (
        energy
        + 0.5 * torch.einsum("a,bc,abc->", mu[1], quad[0], tensors[3])
        - 0.5 * torch.einsum("a,bc,abc->", mu[0], quad[1], tensors[3])
    )
    energy = energy + 0.25 * torch.einsum("ab,cd,abcd->", quad[0], quad[1], tensors[4])
    expected = energy * COULOMB_FACTOR
    kwargs = dict(latent_dipoles=mu, latent_quads=quad)
    solver = LatentMultipoleEwald()
    actual = solver(r, torch.zeros(1, 3, 3, dtype=DTYPE), q, **kwargs)["E_lr"].sum()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    phi, minus_field = torch.autograd.grad(expected, (q, mu), create_graph=True)
    kappa, alpha = q.new_full(q.shape, 0.01), q.new_full(q.shape, 0.02)
    expected = (
        expected
        - 0.5 * (kappa * phi.square()).sum()
        - 0.5 * (alpha[:, None] * minus_field.square()).sum()
    )
    actual = solver(
        r,
        torch.zeros(1, 3, 3, dtype=DTYPE),
        q,
        **kwargs,
        latent_kappas=kappa,
        latent_alphas=alpha,
    )["E_lr"].sum()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    for a, b in zip(
        torch.autograd.grad(actual, (r, q, mu), retain_graph=True),
        torch.autograd.grad(expected, (r, q, mu)),
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mixed_batches_and_interleaved_atoms(periodic, dtype):
    r, q, mu, quad = [v.detach().to(dtype) for v in moments(6)]
    cells = torch.tensor(
        [
            [[4.3, 0, 0], [0.2, 4.7, 0], [0.3, -0.1, 5.1]],
            [[5.3, 0, 0], [-0.2, 4.8, 0], [0.1, 0.2, 4.2]],
            [[0, 0, 0]] * 3,
        ],
        dtype=dtype,
    )
    batch = torch.tensor([1, 0, 1, 0, 2, 0])
    pbc = torch.tensor([[periodic] * 3, [True] * 3, [False] * 3])
    field = torch.randn(3, 3, dtype=dtype) * 0.01
    kappa, alpha = q.new_full(q.shape, 0.01), q.new_full(q.shape, 0.02)
    solver = LatentMultipoleEwald()
    all_out = solver(
        r,
        cells,
        q,
        batch,
        pbc=pbc,
        latent_dipoles=mu,
        latent_quads=quad,
        latent_kappas=kappa,
        latent_alphas=alpha,
        e_ext=field,
    )
    assert all_out["latent_charges"].shape == (6,)
    assert all_out["latent_dipoles"].shape == (6, 3)
    for g in range(3):
        mask = batch == g
        out = solver(
            r[mask],
            cells[g : g + 1],
            q[mask],
            pbc=pbc[g : g + 1],
            latent_dipoles=mu[mask],
            latent_quads=quad[mask],
            latent_kappas=kappa[mask],
            latent_alphas=alpha[mask],
            e_ext=field[g],
        )
        torch.testing.assert_close(
            out["E_lr"][0], all_out["E_lr"][g], atol=1e-12, rtol=1e-11
        )
        for key in ["latent_charges", "latent_dipoles"]:
            torch.testing.assert_close(
                out[key], all_out[key][mask], atol=1e-12, rtol=1e-11
            )


@pytest.mark.parametrize("periodic", [True, False])
def test_rotations_and_translations(periodic):
    r, q, mu, quad = moments()
    cell = torch.diag(torch.tensor([4.3, 4.7, 5.1], dtype=DTYPE))[None]
    rotation = torch.linalg.qr(torch.randn(3, 3, dtype=DTYPE)).Q
    pbc = torch.full((1, 3), periodic, dtype=torch.bool)
    solver = LatentMultipoleEwald()
    a = solver(r, cell, q, latent_dipoles=mu, latent_quads=quad, pbc=pbc)["E_lr"]
    b = solver(
        r @ rotation + 17,
        cell @ rotation,
        q,
        latent_dipoles=mu @ rotation,
        latent_quads=rotation.T @ quad @ rotation,
        pbc=pbc,
    )["E_lr"]
    torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    if periodic:
        shifts = (
            torch.tensor([[1, -3, 7], [10, 0, -20], [0, 1, -1]], dtype=DTYPE) @ cell[0]
        )
        b = solver(r + shifts, cell, q, latent_dipoles=mu, latent_quads=quad, pbc=pbc)[
            "E_lr"
        ]
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("distance", [0.0, 1e-9, 0.1, 1.999, 2.001, 6.0])
def test_gaussian_kernel_higher_derivatives(distance):
    r2 = torch.tensor(distance**2, dtype=DTYPE, requires_grad=True)
    values = gaussian_radial(r2, 1.0)
    for m in range(4):
        derivative = torch.autograd.grad(
            values[m], r2, create_graph=True, retain_graph=True
        )[0]
        torch.testing.assert_close(2 * derivative, values[m + 1], atol=2e-12, rtol=1e-9)


def test_isolated_atom_and_external_field():
    r = torch.zeros(1, 3, dtype=DTYPE, requires_grad=True)
    cell = torch.zeros(1, 3, 3, dtype=DTYPE)
    q = torch.tensor([0.4], dtype=DTYPE, requires_grad=True)
    mu = torch.tensor([[0.1, 0.2, 0.3]], dtype=DTYPE, requires_grad=True)
    solver = LatentMultipoleEwald()
    out = solver(
        r, cell, q, latent_dipoles=mu, latent_alphas=torch.ones(1, dtype=DTYPE)
    )
    torch.testing.assert_close(out["E_lr"], torch.zeros(1, dtype=DTYPE))
    grad = torch.autograd.grad(out["E_lr"].sum(), r, create_graph=True)[0]
    torch.testing.assert_close(grad, torch.zeros_like(r))
    field = torch.tensor([0.2, -0.1, 0.3], dtype=DTYPE, requires_grad=True)
    alpha = torch.tensor([0.5], dtype=DTYPE)
    out = solver(r, cell, q, latent_dipoles=mu, latent_alphas=alpha, e_ext=field)
    torch.testing.assert_close(
        out["E_lr"][0], -(mu[0] * field).sum() - 0.5 * alpha[0] * field.square().sum()
    )
    torch.testing.assert_close(
        -torch.autograd.grad(out["E_lr"].sum(), field)[0], out["latent_dipoles"][0]
    )


def test_bec_keeps_position_dependent_readout_and_interleaving():
    r = torch.randn(4, 3, dtype=DTYPE, requires_grad=True)
    batch = torch.tensor([1, 0, 1, 0])
    q = r.square().sum(-1) * 0.01
    mu = r * 0.03
    cell = torch.zeros(2, 3, 3, dtype=DTYPE)
    solver = LatentMultipoleEwald(compute_bec=True, remove_mean=False)
    out = solver(r, cell, q, batch, latent_dipoles=mu)
    assert out["BEC"].shape == (4, 2, 3, 3)
    P = (q[:, None] * r + mu).sum(0)
    expected = torch.stack(
        [torch.autograd.grad(v, r, retain_graph=True)[0] for v in P], 1
    )
    torch.testing.assert_close(out["BEC"].sum(1), expected)


def test_cell_and_parameter_gradcheck():
    r, q, mu, quad = moments(2)
    cell = torch.diag(torch.tensor([4.3, 4.7, 5.1], dtype=DTYPE)).requires_grad_()
    solver = LatentMultipoleEwald()

    def energy(r, cell, q, mu):
        return solver(r, cell[None], q, latent_dipoles=mu, latent_quads=quad)["E_lr"]

    assert torch.autograd.gradcheck(energy, (r, cell, q, mu), fast_mode=True)
    assert torch.autograd.gradgradcheck(energy, (r, cell, q, mu), fast_mode=True)


def test_invalid_shapes_and_boundaries():
    solver = LatentMultipoleEwald()
    r, q, _, _ = moments(2)
    cell = torch.eye(3, dtype=DTYPE)[None]
    with pytest.raises(ValueError, match="latent_charges"):
        solver(r, cell, q[:, None])
    with pytest.raises(ValueError, match="partial PBC"):
        solver(r, cell, q, pbc=torch.tensor([[True, False, True]]))
    with pytest.raises(ValueError, match="nonsingular"):
        solver(r, cell * 0, q, pbc=torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(TypeError, match="FP32 and FP64"):
        solver(r.half(), cell, q)
    with pytest.raises(ValueError, match="sigma"):
        LatentMultipoleEwald(sigma=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_energy_and_gradient_agree_with_cpu():
    r, q, mu, quad = moments()
    cell = torch.diag(torch.tensor([4.3, 4.7, 5.1], dtype=DTYPE))[None]
    solver = LatentMultipoleEwald()
    out = solver(r, cell, q, latent_dipoles=mu, latent_quads=quad)["E_lr"]
    inputs = tuple(v.detach().cuda().requires_grad_() for v in (r, q, mu, quad))
    gpu = solver(
        inputs[0],
        cell.cuda(),
        inputs[1],
        latent_dipoles=inputs[2],
        latent_quads=inputs[3],
    )["E_lr"]
    torch.testing.assert_close(out, gpu.cpu(), atol=1e-11, rtol=1e-10)
    for a, b in zip(
        torch.autograd.grad(out.sum(), (r, q, mu, quad)),
        torch.autograd.grad(gpu.sum(), inputs),
    ):
        torch.testing.assert_close(a, b.cpu(), atol=1e-10, rtol=1e-9)


def test_large_cell_has_no_fixed_integer_grid_limit():
    r, q, mu, quad = moments(2)
    cell = torch.diag(torch.tensor([32.7, 3.3, 3.7], dtype=DTYPE))
    result = LatentMultipoleEwald()(
        r, cell[None], q, latent_dipoles=mu, latent_quads=quad
    )
    expected = dense_periodic(r, cell, q, mu, quad, bound=18)
    torch.testing.assert_close(result["E_lr"][0], expected, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("periodic", [False, True])
def test_analytic_self_energy(periodic):
    r, q, mu, quad = moments(2)
    cell = torch.diag(torch.tensor([4.3, 4.7, 5.1], dtype=DTYPE))[None]
    pbc = torch.full((1, 3), periodic, dtype=torch.bool)
    energies = [
        LatentMultipoleEwald(remove_self_interaction=remove)(
            r, cell, q, latent_dipoles=mu, latent_quads=quad, pbc=pbc
        )["E_lr"]
        for remove in [False, True]
    ]
    expected = SELF_FACTOR * (
        q.square().sum() + mu.square().sum() / 3 + quad.square().sum() / 10
    )
    torch.testing.assert_close(energies[0][0] - energies[1][0], expected)


def test_coincident_atoms_have_finite_higher_derivatives():
    _, q, mu, quad = moments(2)
    r = torch.zeros(2, 3, dtype=DTYPE, requires_grad=True)
    cell = torch.zeros(1, 3, 3, dtype=DTYPE)
    value = LatentMultipoleEwald()(r, cell, q, latent_dipoles=mu, latent_quads=quad)[
        "E_lr"
    ].sum()
    for _ in range(4):
        (derivative,) = torch.autograd.grad(
            value, r, create_graph=True, retain_graph=True
        )
        assert torch.isfinite(derivative).all()
        value = derivative.square().sum()


def test_periodic_bec_for_constant_charges_in_triclinic_cell():
    r = torch.randn(4, 3, dtype=DTYPE, requires_grad=True)
    q = torch.tensor([0.2, -0.3, 0.4, -0.1], dtype=DTYPE)
    batch = torch.tensor([1, 0, 1, 0])
    cell = torch.tensor(
        [
            [[4.3, 0, 0], [0.2, 4.7, 0], [0.3, -0.1, 5.1]],
            [[5.1, 0, 0], [0.3, 4.6, 0], [-0.2, 0.1, 4.1]],
        ],
        dtype=DTYPE,
    )
    result = LatentMultipoleEwald(compute_bec=True, remove_mean=False)(
        r, cell, q, batch
    )
    expected = q[:, None, None] * torch.eye(3, dtype=DTYPE)
    torch.testing.assert_close(result["BEC"], expected, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("specified", [False, True])
def test_charge_conservation_in_mixed_batches(dtype, responses, specified):
    torch.manual_seed(37)
    r, q, mu, quad = [value.detach().to(dtype) for value in moments(6)]
    cells = torch.diag(torch.tensor([4.3, 4.7, 5.1], dtype=dtype)).repeat(3, 1, 1)
    cells[2] = 0
    batch = torch.tensor([1, 0, 1, 0, 2, 0])
    pbc = torch.tensor([[True] * 3, [False] * 3, [False] * 3])
    target = q.new_tensor([1.0, -0.5, 0.2]) if specified else None
    kwargs = dict(latent_dipoles=mu, latent_quads=quad)
    if responses:
        kwargs.update(latent_kappas=q.new_tensor([0.01, 0.0, 0.03, 0.04, 0.05, 0.02]))
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    result = solver(r, cells, q, batch, pbc=pbc, total_charge=target, **kwargs)
    expected = torch.zeros(3, dtype=DTYPE) if target is None else target.double()
    actual = torch.zeros_like(expected).index_add(0, batch, result["latent_charges"])
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-13)
    # Changing a batch's composition must not change a structure's charges/energy.
    for g in range(3):
        mask = batch == g
        single = solver(
            r[mask],
            cells[g : g + 1],
            q[mask],
            pbc=pbc[g : g + 1],
            total_charge=None if target is None else target[g : g + 1],
            **{key: value[mask] for key, value in kwargs.items()},
        )
        torch.testing.assert_close(single["E_lr"][0], result["E_lr"][g])
        torch.testing.assert_close(
            single["latent_charges"], result["latent_charges"][mask]
        )
    free = LatentMultipoleEwald()
    without_target = free(r, cells, q, batch, pbc=pbc, **kwargs)
    ignored_target = free(r, cells, q, batch, pbc=pbc, total_charge=expected, **kwargs)
    for name in ("E_lr", "latent_charges"):
        torch.testing.assert_close(
            without_target[name], ignored_target[name], atol=0, rtol=0
        )


def test_constrained_charge_response_matches_lagrange_solve_and_gradients():
    torch.manual_seed(71)
    r, raw_q, mu, quad = moments()
    cell = torch.tensor(
        [[4.3, 0, 0], [0.2, 4.7, 0], [0.3, -0.1, 5.1]], dtype=DTYPE, requires_grad=True
    )
    total = torch.tensor([0.7], dtype=DTYPE, requires_grad=True)
    kappa = torch.tensor([0.01, 0.03, 0.04], dtype=DTYPE, requires_grad=True)
    q = raw_q + (total - raw_q.sum()) / len(raw_q)
    energy = dense_periodic(r, cell, q, mu, quad)
    (potential,) = torch.autograd.grad(energy, q, create_graph=True)
    n = len(q)
    ones = torch.ones(n, 1, dtype=DTYPE)
    matrix = torch.cat(
        (
            torch.cat((torch.diag(kappa.reciprocal()), ones), 1),
            torch.cat((ones.T, torch.zeros(1, 1, dtype=DTYPE)), 1),
        ),
        0,
    )
    induced = torch.linalg.solve(matrix, torch.cat((-potential, q.new_zeros(1))))[:n]
    expected = energy + (potential * induced + 0.5 * induced.square() / kappa).sum()
    result = LatentMultipoleEwald(use_charge_conservation=True)(
        r,
        cell[None],
        raw_q,
        total_charge=total,
        latent_dipoles=mu,
        latent_quads=quad,
        latent_kappas=kappa,
    )
    actual = result["E_lr"].sum()
    torch.testing.assert_close(
        result["latent_charges"], q + induced, atol=1e-12, rtol=1e-11
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-11)
    inputs = (r, cell, raw_q, mu, quad, kappa, total)
    grads = [
        torch.autograd.grad(e, inputs, create_graph=True, retain_graph=True)
        for e in (actual, expected)
    ]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)
    losses = [values[0].square().sum() + values[1].square().sum() for values in grads]
    updates = [
        torch.autograd.grad(loss, inputs[2:], retain_graph=True) for loss in losses
    ]
    for a, b in zip(*updates):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-8)


def test_conserved_response_zero_hardness_and_invalid_inputs():
    r, q, _, _ = moments(2)
    cell = torch.eye(3, dtype=DTYPE)[None] * 4.3
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    reference = solver(r, cell, q)
    zeros = solver(r, cell, q, latent_kappas=torch.zeros_like(q))
    torch.testing.assert_close(zeros["E_lr"], reference["E_lr"], atol=0, rtol=0)
    torch.testing.assert_close(
        zeros["latent_charges"], reference["latent_charges"], atol=0, rtol=0
    )
    with pytest.raises(ValueError, match="nonnegative"):
        solver(r, cell, q, latent_kappas=-torch.ones_like(q))
    with pytest.raises(ValueError, match="one finite charge"):
        solver(r, cell, q, total_charge=torch.ones(2))
    with pytest.raises(ValueError, match="one finite charge"):
        solver(r, cell, q, total_charge=torch.tensor([float("nan")]))


def test_conserved_response_external_field_derivative():
    r, q, mu, _ = moments(3)
    cell = torch.zeros(1, 3, 3, dtype=DTYPE)
    external = torch.tensor([0.02, -0.01, 0.03], dtype=DTYPE, requires_grad=True)
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    result = solver(
        r,
        cell,
        q,
        total_charge=q.new_tensor([0.5]),
        latent_dipoles=mu,
        latent_kappas=q.new_tensor([0.02, 0.0, 0.01]),
        latent_alphas=q.new_full(q.shape, 0.03),
        e_ext=external,
    )
    dipole = (result["latent_charges"][:, None] * r + result["latent_dipoles"]).sum(0)
    derivative = -torch.autograd.grad(result["E_lr"].sum(), external)[0]
    torch.testing.assert_close(derivative, dipole, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("periodic", [(True, True), (False, False), (True, False)])
def test_prepared_topology_preserves_mixed_training_gradients(periodic):
    from torch.fx.experimental.proxy_tensor import make_fx

    r, q, mu, quad = moments(5)
    cells = torch.diag_embed(
        torch.tensor([[4.3, 4.7, 5.1], [3.1, 3.7, 4.1]], dtype=DTYPE)
    ).requires_grad_()
    batch = torch.tensor([1, 0, 1, 0, 0])
    pbc = torch.tensor([[p] * 3 for p in periodic])
    kappa = q.new_full(q.shape, 0.01).requires_grad_()
    alpha = q.new_full(q.shape, 0.02).requires_grad_()
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    topology = solver.prepare(cells, batch, pbc)
    inputs = (r, cells, q, mu, quad, kappa, alpha)

    def compute(*inputs, prepared=topology):
        r, cells, q, mu, quad, kappa, alpha = inputs
        energy = solver(
            r,
            cells,
            q,
            batch,
            pbc=pbc,
            latent_dipoles=mu,
            latent_quads=quad,
            latent_kappas=kappa,
            latent_alphas=alpha,
            prepared=prepared,
        )["E_lr"]
        forces, strain = torch.autograd.grad(
            energy.sum(), (r, cells), create_graph=True
        )
        loss = energy.square().sum() + forces.square().sum() + strain.square().sum()
        gradients = torch.autograd.grad(loss, inputs)
        return energy, forces, strain, *gradients

    expected = compute(*inputs, prepared=None)
    actual = compute(*inputs)
    compiled = make_fx(compute)(*inputs)
    for values in (actual, compiled(*inputs)):
        for a, b in zip(values, expected):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_prepared_empty_modes_and_isolated_atom():
    r, q, mu, quad = moments(1)
    cell = torch.eye(3, dtype=DTYPE)[None].requires_grad_()
    batch = torch.zeros(1, dtype=torch.long)
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    for periodic in (True, False):
        pbc = torch.full((1, 3), periodic, dtype=torch.bool)
        topology = solver.prepare(cell, batch, pbc)
        assert topology["les_modes"].numel() == 0
        assert topology["les_pair_i"].numel() == 0
        expected = solver(
            r, cell, q, batch, pbc=pbc, latent_dipoles=mu, latent_quads=quad
        )["E_lr"]
        actual = solver(
            r,
            cell,
            q,
            batch,
            pbc=pbc,
            latent_dipoles=mu,
            latent_quads=quad,
            prepared=topology,
        )["E_lr"]
        torch.testing.assert_close(actual, expected)
        for a, b in zip(
            torch.autograd.grad(actual.sum(), (r, cell, q), retain_graph=True),
            torch.autograd.grad(expected.sum(), (r, cell, q)),
        ):
            torch.testing.assert_close(a, b)


def test_prepared_topology_validates_charge_before_tracing():
    solver = LatentMultipoleEwald(use_charge_conservation=True)
    cells = torch.eye(3, dtype=DTYPE).repeat(2, 1, 1) * 4.3
    batch = torch.tensor([0, 0])
    for target in (torch.tensor([float("nan"), 0.0]), torch.zeros(3)):
        with pytest.raises(ValueError, match="one finite charge"):
            solver.prepare(cells, batch, total_charge=target)
    with pytest.raises(ValueError, match="empty structure"):
        solver.prepare(cells, batch, total_charge=torch.tensor([0.0, 1.0]))
    result = solver.prepare(cells, batch, total_charge=torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(result["les_counts"], torch.tensor([2, 0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepared_ewald_compiled_mixed_gradients_capture():
    from torch.fx.experimental.proxy_tensor import make_fx

    solver = LatentMultipoleEwald(use_charge_conservation=True).cuda()
    cell = (torch.eye(3, device="cuda", dtype=DTYPE)[None] * 4.3).requires_grad_()
    batch = torch.zeros(3, device="cuda", dtype=torch.long)
    r = torch.randn(3, 3, device="cuda", dtype=DTYPE, requires_grad=True)
    q = torch.randn(3, device="cuda", dtype=DTYPE, requires_grad=True)
    kappa = torch.full((3,), 0.01, device="cuda", dtype=DTYPE, requires_grad=True)
    topology = solver.prepare(cell, batch)

    def compute(r, cell, q, kappa):
        energy = solver(r, cell, q, batch, latent_kappas=kappa, prepared=topology)[
            "E_lr"
        ]
        first = torch.autograd.grad(energy.sum(), (r, cell), create_graph=True)
        gradients = torch.autograd.grad(
            sum(x.square().sum() for x in first), (q, kappa)
        )
        return energy, *first, *gradients

    values = (r, cell, q, kappa)
    expected = compute(*values)
    traced = make_fx(compute)(*values)
    values = tuple(value.detach() for value in values)
    with torch.no_grad():
        compiled = torch._inductor.standalone_compile(
            traced,
            values,
            dynamic_shapes="from_graph",
            options={"config_patches": {"triton.cudagraphs": False}},
        )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            compiled(*values)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = compiled(*values)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
