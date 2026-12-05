################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import numpy as np
import torch

__all__ = ["LatentMultipoleEwald"]

NORM_FACTOR = 90.4756
COULOMB_FACTOR = NORM_FACTOR / (2 * math.pi)
SELF_FACTOR = NORM_FACTOR / (2 * math.pi) ** 1.5
LES_INPUTS = (
    "les_nodes",
    "les_periodic",
    "les_modes",
    "les_owner",
    "les_atom",
    "les_index",
    "les_pair_i",
    "les_pair_j",
    "les_counts",
)


def reciprocal_pairs(cell, batch, periodic, dl):
    """Select each cell's half-sphere of reciprocal modes and its atom pairs."""
    cells = cell.detach().cpu().numpy()
    groups = batch.detach().cpu().numpy()
    owners = np.flatnonzero(periodic.detach().cpu().numpy())
    bounds = np.floor(np.linalg.norm(cells[owners], axis=-1) / dl + 1e-12).astype(
        np.int64
    )
    sides = 2 * bounds + 1
    ends = sides.prod(-1).cumsum()
    starts = ends - sides.prod(-1)
    inverse = np.linalg.inv(cells[owners])
    modes, graphs = [], []
    # Bound candidate storage without a loop over individual crystals.
    for start in range(0, int(ends[-1]) if len(ends) else 0, 131072):
        flat = np.arange(start, min(start + 131072, int(ends[-1])))
        graph = np.searchsorted(ends, flat, side="right")
        local, side = flat - starts[graph], sides[graph]
        integers = np.stack(
            (
                local // (side[:, 1] * side[:, 2]),
                local // side[:, 2] % side[:, 1],
                local % side[:, 2],
            ),
            -1,
        )
        integers -= bounds[graph]
        x, y, z = integers.T
        keep = (x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z > 0))
        integers, graph = integers[keep], graph[keep]
        k = 2 * math.pi * np.einsum("ni,nji->nj", integers, inverse[graph])
        keep = np.square(k).sum(-1) <= (2 * math.pi / dl) ** 2 * (1 + 8e-15)
        modes.append(integers[keep])
        graphs.append(owners[graph[keep]])
    modes = np.concatenate(modes) if modes else np.empty((0, 3), dtype=np.int64)
    graphs = np.concatenate(graphs) if graphs else np.empty(0, dtype=np.int64)
    counts = np.bincount(groups, minlength=len(cells))
    sizes = counts[graphs]
    index = np.repeat(np.arange(len(graphs)), sizes)
    offsets = np.cumsum(sizes) - sizes
    atom_starts = np.cumsum(counts) - counts
    order = np.argsort(groups, kind="stable")
    atoms = order[atom_starts[graphs[index]] + np.arange(len(index)) - offsets[index]]
    return tuple(
        torch.as_tensor(v, device=cell.device, dtype=torch.long)
        for v in (modes, graphs, atoms, index)
    )


def isolated_pairs(batch, periodic):
    """Return unordered pairs within each nonperiodic structure."""
    groups = batch.detach().cpu().numpy()
    owners = np.flatnonzero(~periodic.detach().cpu().numpy())
    counts = np.bincount(groups, minlength=len(periodic))
    sizes = counts[owners] ** 2
    ends = sizes.cumsum()
    flat = np.arange(int(ends[-1]) if len(ends) else 0)
    graph = np.searchsorted(ends, flat, side="right")
    local = flat - (ends - sizes)[graph]
    n = counts[owners[graph]]
    first, second = local // n, local % n
    keep = first < second
    starts = (counts.cumsum() - counts)[owners[graph[keep]]]
    order = np.argsort(groups, kind="stable")
    return tuple(
        torch.as_tensor(order[v[keep] + starts], device=batch.device)
        for v in (first, second)
    )


def gaussian_radial(r2, sigma):
    """Return ``(r^-1 d/dr)^m erf(r/(sqrt(2)*sigma))/r`` for m=0,...,4."""
    t = r2 / (2 * sigma**2)
    small = t < 2
    safe_r2 = torch.where(small, 4 * sigma**2, r2)
    radius = safe_r2.sqrt()
    factor = math.sqrt(2 / math.pi) / sigma
    exponential = factor * torch.exp(-safe_r2 / (2 * sigma**2))
    exact = torch.erf(radius / (math.sqrt(2) * sigma)) / radius
    # A convergent power series removes cancellation and the removable r=0
    # singularity, including derivatives needed for force/Hessian training.
    series_t = torch.where(small, t, 0.0)
    values = []
    for m in range(5):
        if m:
            exact = (
                -(2 * m - 1) * exact
                + (-1) ** (m - 1) * exponential / sigma ** (2 * m - 2)
            ) / safe_r2
        series = torch.zeros_like(t)
        for n in reversed(range(26)):
            series = series * series_t + (-1) ** n / (
                math.factorial(n) * (2 * n + 2 * m + 1)
            )
        series = series * ((-1) ** m * factor / sigma ** (2 * m))
        values.append(torch.where(small, series, exact))
    return values


class LatentMultipoleEwald(torch.nn.Module):
    """Gaussian Ewald energy with latent multipoles and one-step polarization.

    Parameters
    ----------
    sigma : float
        Gaussian kernel width in Angstrom. Default is 1.0.
    dl : float
        Reciprocal cutoff resolution in Angstrom; ``k_cut = 2*pi/dl``.
        Default is 2.0. Each cell supplies its own reciprocal lattice.
    remove_self_interaction : bool
        Remove the analytic on-site Gaussian energy. Default is True.
    is_periodic : bool or None
        Boundary condition when ``pbc`` is absent. None infers periodicity
        from a nonzero cell; explicit ``pbc`` always specifies the boundary.
    use_charge_conservation : bool
        Constrain each structure to ``total_charge`` (zero when absent).
        Default is False. Induced charges then require nonnegative inverse
        hardness and have zero sum within each structure.
    compute_bec : bool
        Compute Born effective charges from differentiable latent moments.
    remove_mean : bool
        Subtract the per-structure mean charge only when computing BECs.
        This does not impose charge neutrality on the energy.
    epsilon_factor : float
        Permittivity used to rescale BECs by its square root. Default is 1.0.

    Examples
    --------
    >>> solver = LatentMultipoleEwald()
    >>> result = solver(torch.zeros(1, 3), torch.zeros(1, 3, 3), torch.ones(1))
    >>> result["E_lr"].tolist()
    [0.0]
    """

    geometry_precision = True

    def __init__(
        self,
        sigma=1.0,
        dl=2.0,
        remove_self_interaction=True,
        is_periodic=None,
        compute_bec=False,
        remove_mean=True,
        epsilon_factor=1.0,
        use_charge_conservation=False,
    ):
        super().__init__()
        for name, value in (
            ("sigma", sigma),
            ("dl", dl),
            ("epsilon_factor", epsilon_factor),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if is_periodic is not None and not isinstance(is_periodic, bool):
            raise TypeError("is_periodic must be bool or None")
        self.sigma, self.dl = float(sigma), float(dl)
        self.remove_self_interaction = bool(remove_self_interaction)
        self.is_periodic = is_periodic
        self.use_charge_conservation = bool(use_charge_conservation)
        self.compute_bec = bool(compute_bec)
        self.remove_mean = bool(remove_mean)
        self.epsilon_factor = float(epsilon_factor)
        self.bec_output_index = None

    def extra_repr(self):
        return (
            f"sigma={self.sigma}, dl={self.dl}, "
            f"remove_self_interaction={self.remove_self_interaction}, "
            f"is_periodic={self.is_periodic}, "
            f"use_charge_conservation={self.use_charge_conservation}"
        )

    def boundaries(self, cell, pbc):
        """Resolve full periodic or isolated boundaries without sharing cells."""
        if pbc is not None:
            if pbc.shape != (len(cell), 3) or pbc.dtype != torch.bool:
                raise ValueError("pbc must be boolean [G,3]")
            if bool((pbc.any(-1) & ~pbc.all(-1)).any()):
                raise ValueError(
                    "LES supports fully periodic or isolated structures, not partial PBC"
                )
            periodic = pbc.all(-1)
        elif self.is_periodic is None:
            periodic = cell.detach().ne(0).any(dim=(-2, -1))
        else:
            periodic = torch.full(
                (len(cell),), self.is_periodic, device=cell.device, dtype=torch.bool
            )
        volume = torch.linalg.det(cell.detach()[periodic])
        if not bool(torch.isfinite(volume).all() & volume.ne(0).all()):
            raise ValueError("Periodic LES requires finite, nonsingular cells")
        return periodic

    def prepare(self, cell, batch, pbc=None, total_charge=None):
        """Prepare discrete per-cell topology outside differentiable execution.

        Parameters
        ----------
        cell : torch.Tensor
            Lattice vectors ``(G, 3, 3)`` in angstroms.
        batch : torch.Tensor
            Int64 graph indices ``(N,)`` for real atoms.
        pbc : torch.Tensor, optional
            Periodic boundaries ``(G, 3)``.
        total_charge : torch.Tensor, optional
            Total charges ``(G,)``, checked when charge conservation is enabled.

        Returns
        -------
        dict of str to torch.Tensor
            Discrete indices and counts for the differentiable calculation.

        Examples
        --------
        >>> solver = LatentMultipoleEwald()
        >>> topology = solver.prepare(torch.eye(3)[None] * 4, torch.zeros(2, dtype=torch.long))
        >>> topology["les_counts"].tolist()
        [2]
        """
        if (
            batch.ndim != 1
            or batch.dtype != torch.long
            or bool(((batch < 0) | (batch >= len(cell))).any())
        ):
            raise ValueError("batch must contain valid int64 graph indices [N]")
        counts = torch.bincount(batch, minlength=len(cell))
        if self.use_charge_conservation and total_charge is not None:
            target = torch.as_tensor(total_charge, device=cell.device).reshape(-1)
            if target.shape != counts.shape or not bool(torch.isfinite(target).all()):
                raise ValueError(
                    "total_charge must contain one finite charge per structure"
                )
            if bool(((counts == 0) & (target != 0)).any()):
                raise ValueError(
                    "An empty structure cannot carry a nonzero total_charge"
                )
        periodic = self.boundaries(cell, pbc)
        modes, owner, atom, index = reciprocal_pairs(cell, batch, periodic, self.dl)
        first, second = isolated_pairs(batch, periodic)
        return dict(
            les_periodic=periodic,
            les_modes=modes,
            les_owner=owner,
            les_atom=atom,
            les_index=index,
            les_pair_i=first,
            les_pair_j=second,
            les_counts=counts,
        )

    def reciprocal(
        self,
        r,
        cell,
        q,
        mu,
        quad,
        batch,
        periodic,
        need_potential,
        need_field,
        prepared=None,
    ):
        """Evaluate the finite reciprocal sum, its potential and electric field."""
        modes, owner, atom, index = (
            reciprocal_pairs(cell, batch, periodic, self.dl)
            if prepared is None
            else tuple(
                prepared[key]
                for key in ("les_modes", "les_owner", "les_atom", "les_index")
            )
        )
        # Nonperiodic cells do not enter the sum and must not be inverted.
        cells = torch.where(
            periodic[:, None, None],
            cell,
            torch.eye(3, device=cell.device, dtype=cell.dtype),
        )
        a, b, c = cells.unbind(-2)
        cofactors = torch.stack(
            (
                torch.linalg.cross(b, c),
                torch.linalg.cross(c, a),
                torch.linalg.cross(a, b),
            ),
            dim=-2,
        )
        determinant = (a * cofactors[:, 0]).sum(-1)
        reciprocal = cofactors / determinant[:, None, None]
        volume = determinant.abs()
        k = 2 * math.pi * (modes.to(r.dtype)[:, :, None] * reciprocal[owner]).sum(1)
        k2 = k.square().sum(-1)
        weight = (
            2
            * NORM_FACTOR
            * torch.exp(-0.5 * self.sigma**2 * k2)
            / (k2 * volume[owner])
        )
        kp = k[index]
        phase = (r[atom] * kp).sum(-1)
        phase = phase - (phase.detach() / (2 * math.pi)).round() * (2 * math.pi)
        cosine, sine = phase.cos(), phase.sin()
        amplitude = q[atom]
        if quad is not None:
            amplitude = amplitude - 0.5 * (
                kp * (quad[atom] * kp[:, None, :]).sum(-1)
            ).sum(-1)
        real, imag = amplitude * cosine, amplitude * sine
        if mu is not None:
            uk = (mu[atom] * kp).sum(-1)
            real, imag = real - uk * sine, imag + uk * cosine
        sr = q.new_zeros(modes.shape[0]).index_add(0, index, real)
        si = q.new_zeros(modes.shape[0]).index_add(0, index, imag)
        energy = q.new_zeros(cell.shape[0]).index_add(
            0, owner, weight * (sr.square() + si.square())
        )
        potential, field = torch.zeros_like(q), torch.zeros_like(r)
        if need_potential:
            potential = potential.index_add(
                0, atom, 2 * weight[index] * (cosine * sr[index] + sine * si[index])
            )
        if need_field:
            field = field.index_add(
                0,
                atom,
                (2 * weight[index] * (sine * sr[index] - cosine * si[index]))[:, None]
                * kp,
            )
        return energy, potential, field

    def isolated(self, r, q, mu, quad, batch, periodic, prepared=None):
        """Evaluate intramolecular multipole pairs with a nonsingular kernel."""
        i, j = (
            isolated_pairs(batch, periodic)
            if prepared is None
            else (prepared["les_pair_i"], prepared["les_pair_j"])
        )
        dr = r[j] - r[i]
        b0, b1, b2, b3, b4 = gaussian_radial(dr.square().sum(-1), self.sigma)
        ui = torch.zeros_like(dr) if mu is None else mu[i]
        uj = torch.zeros_like(dr) if mu is None else mu[j]
        uir, ujr = (ui * dr).sum(-1), (uj * dr).sum(-1)
        qi_r = (
            torch.zeros_like(dr) if quad is None else (quad[i] * dr[:, None, :]).sum(-1)
        )
        qj_r = (
            torch.zeros_like(dr) if quad is None else (quad[j] * dr[:, None, :]).sum(-1)
        )
        qirr, qjrr = (qi_r * dr).sum(-1), (qj_r * dr).sum(-1)
        pair = q[i] * q[j] * b0 + (q[i] * ujr - q[j] * uir) * b1
        pair = pair + 0.5 * (q[i] * qjrr + q[j] * qirr) * b2
        pair = pair - b2 * uir * ujr - b1 * (ui * uj).sum(-1)
        pair = pair + 0.5 * b3 * (ujr * qirr - uir * qjrr)
        pair = pair + b2 * ((uj * qi_r).sum(-1) - (ui * qj_r).sum(-1))
        if quad is not None:
            pair = pair + 0.25 * b4 * qirr * qjrr + b3 * (qi_r * qj_r).sum(-1)
            pair = pair + 0.5 * b2 * (quad[i] * quad[j]).sum((-2, -1))
        phi_i = q[j] * b0 + ujr * b1 + 0.5 * qjrr * b2
        phi_j = q[i] * b0 - uir * b1 + 0.5 * qirr * b2
        field_i = (
            (q[j] * b1 + b2 * ujr + 0.5 * b3 * qjrr)[:, None] * dr
            + b1[:, None] * uj
            + b2[:, None] * qj_r
        )
        field_j = (
            (-q[i] * b1 + b2 * uir - 0.5 * b3 * qirr)[:, None] * dr
            + b1[:, None] * ui
            - b2[:, None] * qi_r
        )
        energy = q.new_zeros(periodic.shape[0]).index_add(0, batch[i], pair)
        potential = q.new_zeros(q.shape).index_add(0, i, phi_i).index_add(0, j, phi_j)
        field = torch.zeros_like(r).index_add(0, i, field_i).index_add(0, j, field_j)
        return tuple(COULOMB_FACTOR * value for value in (energy, potential, field))

    def forward(
        self,
        positions,
        cell,
        latent_charges,
        batch=None,
        *,
        pbc=None,
        total_charge=None,
        latent_dipoles=None,
        latent_quads=None,
        latent_kappas=None,
        latent_alphas=None,
        e_ext=None,
        compute_bec=None,
        prepared=None,
    ):
        """Return energy and permanent plus induced moments.

        Parameters
        ----------
        positions : torch.Tensor
            Cartesian positions ``[N,3]`` in Angstrom, FP32 or FP64.
        cell : torch.Tensor
            Row-vector cells ``[G,3,3]`` in Angstrom; zero cells are isolated.
        latent_charges : torch.Tensor
            One latent charge per atom, shape ``[N]``.
        batch : torch.Tensor or None
            Graph indices ``[N]``. Omit for a single graph.
        pbc : torch.Tensor or None
            Boolean boundary flags ``[G,3]``. Partial periodicity is unsupported.
        total_charge : torch.Tensor or None
            Target charge in e per structure, shape ``[G]``. None means zero.
            Used only when ``use_charge_conservation`` is enabled.
        latent_dipoles : torch.Tensor or None
            Cartesian permanent dipoles ``[N,3]``.
        latent_quads : torch.Tensor or None
            Symmetric traceless quadrupoles ``[N,3,3]``.
        latent_kappas : torch.Tensor or None
            Inverse hardness ``[N]`` for the one-step induced charge.
        latent_alphas : torch.Tensor or None
            Scalar ``[N]`` or symmetric Cartesian ``[N,3,3]`` polarizability.
        e_ext : torch.Tensor or None
            Uniform field ``[3]`` or per-graph fields ``[G,3]``, in eV/(e Angstrom).
            Periodic field energies use the supplied polarization branch.
        compute_bec : bool or None
            Override the constructor's BEC setting for this call.
        prepared : dict or None
            Discrete topology returned by :meth:`prepare` for these cells and atoms.
            Leave None for automatic preparation.

        Returns
        -------
        dict
            ``E_lr[G]``, total ``latent_charges[N]`` and ``latent_dipoles[N,3]``,
            input quadrupoles/polarizabilities, and optional ``BEC``. Energies
            and electrostatic arithmetic use FP64; gradients reach the inputs.

        Examples
        --------
        >>> solver = LatentMultipoleEwald()
        >>> out = solver(torch.zeros(1, 3), torch.zeros(1, 3, 3), torch.ones(1))
        >>> out["latent_charges"].shape
        torch.Size([1])
        """
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or cell.ndim != 3
            or cell.shape[1:] != (3, 3)
        ):
            raise ValueError("Expected positions[N,3] and cell[G,3,3]")
        n, g = positions.shape[0], cell.shape[0]
        for name, value, shapes in (
            ("latent_charges", latent_charges, ((n,),)),
            ("latent_dipoles", latent_dipoles, ((n, 3),)),
            ("latent_quads", latent_quads, ((n, 3, 3),)),
            ("latent_kappas", latent_kappas, ((n,),)),
            ("latent_alphas", latent_alphas, ((n,), (n, 3, 3))),
        ):
            if value is not None and value.shape not in shapes:
                raise ValueError(
                    f"{name} must have shape in {shapes}, got {tuple(value.shape)}"
                )
        values = (
            positions,
            cell,
            latent_charges,
            latent_dipoles,
            latent_quads,
            latent_kappas,
            latent_alphas,
            e_ext,
        )
        if any(
            v is not None and v.dtype not in (torch.float32, torch.float64)
            for v in values
        ):
            raise TypeError("LES supports FP32 and FP64 inputs")
        if batch is None:
            if g != 1:
                raise ValueError("batch is required for multiple structures")
            batch = torch.zeros(n, device=positions.device, dtype=torch.long)
        if (
            batch.shape != (n,)
            or batch.dtype != torch.long
            or (prepared is None and bool(((batch < 0) | (batch >= g)).any()))
        ):
            raise ValueError("batch must contain valid int64 graph indices [N]")
        r, cells, q = positions.double(), cell.double(), latent_charges.double()
        if self.use_charge_conservation:
            target = (
                q.new_zeros(g)
                if total_charge is None
                else torch.as_tensor(
                    total_charge, dtype=q.dtype, device=q.device
                ).reshape(-1)
            )
            if target.shape != (g,) or (
                prepared is None and not bool(torch.isfinite(target).all())
            ):
                raise ValueError(
                    "total_charge must contain one finite charge per structure"
                )
            counts = (
                torch.bincount(batch, minlength=g)
                if prepared is None
                else prepared["les_counts"]
            )
            if prepared is None and bool(((counts == 0) & (target != 0)).any()):
                raise ValueError(
                    "An empty structure cannot carry a nonzero total_charge"
                )
            sums = q.new_zeros(g).index_add(0, batch, q)
            q = q + ((target - sums) / counts.clamp_min(1))[batch]
        mu = None if latent_dipoles is None else latent_dipoles.double()
        quad = None if latent_quads is None else latent_quads.double()
        periodic = (
            self.boundaries(cells, pbc)
            if prepared is None
            else prepared["les_periodic"]
        )
        # Keep zero derivatives differentiable even for an isolated atom or an
        # empty reciprocal sphere.
        zero = (r.sin().sum() + cells.sin().sum() + q.sin().sum()) * 0
        energy = q.new_zeros(g) + zero
        potential, field = torch.zeros_like(q), torch.zeros_like(r)
        if (
            prepared["les_modes"].numel() > 0
            if prepared is not None
            else bool(periodic.any())
        ):
            e, phi, electric = self.reciprocal(
                r,
                cells,
                q,
                mu,
                quad,
                batch,
                periodic,
                latent_kappas is not None,
                latent_alphas is not None,
                prepared,
            )
            energy, potential, field = energy + e, potential + phi, field + electric
        if (
            prepared["les_pair_i"].numel() > 0
            if prepared is not None
            else bool((~periodic).any())
        ):
            e, phi, electric = self.isolated(r, q, mu, quad, batch, periodic, prepared)
            energy, potential, field = energy + e, potential + phi, field + electric
        # The periodic sum contains on-site energy; isolated pairs exclude it.
        sign = (
            periodic[batch].to(q.dtype) * -1
            if self.remove_self_interaction
            else (~periodic[batch]).to(q.dtype)
        )
        self_energy = q.square() * SELF_FACTOR / self.sigma
        potential = potential + sign * 2 * SELF_FACTOR / self.sigma * q
        if mu is not None:
            self_energy = self_energy + mu.square().sum(-1) * SELF_FACTOR / (
                3 * self.sigma**3
            )
            field = field - sign[:, None] * 2 * SELF_FACTOR / (3 * self.sigma**3) * mu
        if quad is not None:
            self_energy = self_energy + quad.square().sum((-2, -1)) * SELF_FACTOR / (
                10 * self.sigma**5
            )
        energy = energy.index_add(0, batch, sign * self_energy)
        if e_ext is not None:
            if e_ext.shape == (3,):
                external = e_ext.double().expand(n, 3)
            elif e_ext.shape == (g, 3):
                external = e_ext.double()[batch]
            else:
                raise ValueError("e_ext must have shape [3] or [G,3]")
            phi_ext = -(r * external).sum(-1)
            external_energy = q * phi_ext
            if mu is not None:
                external_energy = external_energy - (mu * external).sum(-1)
            energy = energy.index_add(0, batch, external_energy)
            potential, field = potential + phi_ext, field + external
        if latent_kappas is not None:
            kappa = latent_kappas.double()
            response_potential = potential
            if self.use_charge_conservation:
                if prepared is None and not bool(
                    (torch.isfinite(kappa) & (kappa >= 0)).all()
                ):
                    raise ValueError(
                        "Charge-conserving induced response requires nonnegative "
                        "latent_kappas; set make_kappa_positive=True for TACE readouts"
                    )
                weights = q.new_zeros(g).index_add(0, batch, kappa)
                weighted = q.new_zeros(g).index_add(0, batch, kappa * potential)
                reference = weighted / torch.where(weights > 0, weights, 1.0)
                response_potential = potential - reference[batch]
            induced = -kappa * response_potential
            energy = energy.index_add(0, batch, 0.5 * response_potential * induced)
            q = q + induced
        if latent_alphas is not None:
            alpha = latent_alphas.double()
            induced = (
                alpha[:, None] * field
                if alpha.ndim == 1
                else (alpha * field[:, None, :]).sum(-1)
            )
            energy = energy.index_add(0, batch, -0.5 * (field * induced).sum(-1))
            mu = induced if mu is None else mu + induced
        bec = None
        compute_bec = self.compute_bec if compute_bec is None else compute_bec
        if compute_bec:
            bec = self.born_effective_charges(q, mu, positions, cells, batch, periodic)
        return dict(
            E_lr=energy,
            latent_charges=q,
            latent_dipoles=mu,
            latent_quads=quad,
            latent_alphas=latent_alphas,
            BEC=bec,
        )

    def born_effective_charges(
        self, q, mu, positions, cell, batch, periodic, atom_index=None
    ):
        """Differentiate charge and dipole polarization with respect to positions.

        ``atom_index`` maps local moments to the original coordinate tensor, so
        the readout's position dependence is retained when selecting atoms.
        """
        if not torch.is_grad_enabled() or not positions.requires_grad:
            raise ValueError("BEC requires grad-enabled positions")
        if atom_index is None:
            atom_index = torch.arange(len(positions), device=positions.device)
        r = positions[atom_index].double()
        charges, dipoles = [], []
        for graph in range(len(cell)):
            mask = batch == graph
            idx = atom_index[mask]
            local_q, local_r = q[mask], r[mask]
            if self.remove_mean:
                local_q = local_q - local_q.mean() if len(local_q) else local_q
            if bool(periodic[graph]):
                phase = 2 * math.pi * (local_r @ torch.linalg.inv(cell[graph]))
                waves = torch.complex(phase.cos(), phase.sin())
                pol = (local_q[:, None] * waves).sum(0) / (2j * math.pi)
                rows = []
                for component in pol:
                    (real,) = torch.autograd.grad(
                        component.real + positions.sum() * 0,
                        positions,
                        create_graph=True,
                        retain_graph=True,
                    )
                    (imag,) = torch.autograd.grad(
                        component.imag + positions.sum() * 0,
                        positions,
                        create_graph=True,
                        retain_graph=True,
                    )
                    rows.append(torch.complex(real[idx], imag[idx]))
                derivative = torch.stack(rows, 1) * waves.conj()[:, :, None]
                value = cell[graph].T @ derivative.real
            else:
                pol = (local_q[:, None] * local_r).sum(0)
                rows = [
                    torch.autograd.grad(
                        component + positions.sum() * 0,
                        positions,
                        create_graph=True,
                        retain_graph=True,
                    )[0][idx]
                    for component in pol
                ]
                value = torch.stack(rows, 1)
            charges.append((mask, value))
            if mu is not None:
                rows = [
                    torch.autograd.grad(
                        component + positions.sum() * 0,
                        positions,
                        create_graph=True,
                        retain_graph=True,
                    )[0][idx]
                    for component in mu[mask].sum(0)
                ]
                dipoles.append((mask, torch.stack(rows, 1)))
        charge_bec = r.new_zeros(len(r), 3, 3)
        for mask, value in charges:
            charge_bec[mask] = value
        result = charge_bec
        if mu is not None:
            dipole_bec = torch.zeros_like(charge_bec)
            for mask, value in dipoles:
                dipole_bec[mask] = value
            result = torch.stack((charge_bec, dipole_bec), 1)
        if self.bec_output_index is not None:
            result = result[..., self.bec_output_index, :]
        return result * math.sqrt(self.epsilon_factor)
