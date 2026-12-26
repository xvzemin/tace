################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Latent inverse-power interactions between atom-centered multipoles."""

import math

import numpy as np
import torch
from e3nn import o3

from equivariantx import o3 as eqx
from tace.utils.env import eqx_backend

from ..layer_norm import get_normalization_layer
from ..linear import e3nnLinear, torchLinear
from ..long_range import isolated_pairs, periodic_mask, reciprocal_modes
from ..radial import C3PolynomialCutoff


class MultipoleTransfer(torch.nn.Module):
    """Couple matching trace orders with one weight per CG path and channel."""

    def __init__(self, irreps, orders, *, outgoing):
        super().__init__()
        width = irreps[0].mul
        moments = irreps * (1 + max(s for l, s in orders))
        angular_irreps = eqx.harmonic_irreps(max(l for l, s in orders))
        edges = o3.Irreps([angular_irreps[l] for l, s in orders])
        inputs, outputs = (moments, irreps) if outgoing else (irreps, moments)
        instructions = []
        for j, ((_, angular), (_, s)) in enumerate(zip(edges, orders, strict=True)):
            offset = s * len(irreps)
            for i, (_, source) in enumerate(irreps):
                for k, (_, target) in enumerate(irreps):
                    if target in source * angular:
                        a, b = (offset + i, k) if outgoing else (i, offset + k)
                        instructions.append((a, j, b, "uvu", True))
        tp = o3.TensorProduct(
            inputs,
            edges,
            outputs,
            instructions,
            shared_weights=False,
            internal_weights=False,
            compile_left_right=False,
        )
        self.conv = eqx.O3TensorProductConv(
            tp, backend=eqx_backend("conv"), layout="mul_ir"
        )
        self.weight = torch.nn.Parameter(torch.randn(len(instructions), width))

    def forward(self, nodes, basis, edge_index=None):
        weight = self.weight.reshape(1, -1)
        return self.conv(
            nodes,
            basis.to(nodes),
            weight,
            weight.new_empty(0, weight.size(1)),
            edge_index,
        )


class InversePowers(torch.nn.Module):
    """Evaluate the same Gaussian-smoothed inverse powers in real and Fourier space."""

    geometry_precision = True

    def __init__(self, lmax, powers):
        super().__init__()
        backend = eqx_backend("conv")
        self.bases = torch.nn.ModuleList(
            eqx.IrregularMultipoleBasis(lmax, p, alpha=1.0, backend=backend)
            for p in powers
        )
        self.orders = tuple(order for basis in self.bases for order in basis.orders)
        self.solid = eqx.RegularSolidHarmonics(
            [l for l, s in self.orders], normalization="norm", backend=backend
        )
        self.coefficients = tuple(
            c
            for basis in self.bases
            for c, (l, s) in zip(basis.coefficients, basis.orders, strict=True)
            for _ in range(2 * l + 1)
        )
        self.register_buffer(
            "scales",
            torch.tensor(self.coefficients, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "parity",
            torch.tensor([(-1) ** l for l, _ in self.orders for _ in range(2 * l + 1)]),
            persistent=False,
        )
        # Gauss-Legendre integration after the substitution t = exp(-u).
        nodes, weights = np.polynomial.legendre.leggauss(64)
        self.register_buffer(
            "nodes", torch.from_numpy((nodes + 1) / 2), persistent=False
        )
        self.register_buffer("weights", torch.from_numpy(weights / 2), persistent=False)

    def forward(self, vectors):
        """Return weighted irregular harmonics for dimensionless displacements."""
        return torch.cat([basis(vectors) for basis in self.bases], -1) * self.scales.to(
            vectors
        )

    def fourier(self, k):
        """Return the cosine and sine coefficients, including finite zero modes."""
        x = k.square().sum(-1, keepdim=True) / 4
        zero = x == 0
        safe = torch.where(zero, 1.0, x)
        span = (80 / safe).log()
        u = span * self.nodes
        gaussian = (-safe * u.exp()).exp() * self.weights * span
        # Fade the numerically negligible Fourier tail with three continuous derivatives.
        v = ((x - 36) / 13).clamp(0, 1)
        taper = (1 - v).pow(4) * (1 + 4 * v + 10 * v.square() + 20 * v.pow(3))
        solid = iter(self.solid(k).split([2 * l + 1 for l, s in self.orders], -1))
        even, odd = [], []
        for basis in self.bases:
            for l, s in basis.orders:
                a = basis.power / 2 + s
                if l == 0:
                    integral = (gaussian * ((1.5 - a) * u).exp()).sum(-1, keepdim=True)
                    # Divergent scalar modes use a uniform compensating background.
                    mean = 1 / (a - 1.5) if a > 1.5 else 0.0
                    integral = torch.where(zero, mean, integral)
                scale = (-1) ** (l // 2) * math.pi**1.5 / (2**l * math.gamma(a + l))
                value = next(solid) * integral * scale
                empty = torch.zeros_like(value)
                even.append(value if l % 2 == 0 else empty)
                odd.append(value if l % 2 else empty)
        factor = taper * self.scales.to(k)
        return torch.cat(even, -1) * factor, torch.cat(odd, -1) * factor


class LatentLongRange(torch.nn.Module):
    """Build local multipoles and exchange inverse-power fields between centers."""

    def __init__(self, irreps_in, cfg):
        super().__init__()
        options = cfg["long_range"]["llr"]
        powers = options["powers"]
        self.cluster_cutoff = options["cluster_cutoff"] or cfg["cutoff"]
        self.extra_neighbors = self.cluster_cutoff > cfg["cutoff"]
        self.cutoff = C3PolynomialCutoff(self.cluster_cutoff)
        self.cutoff.geometry_precision = True
        self.alpha = 3.0 / self.cluster_cutoff
        self.width = cfg["num_channel"]
        self.irreps = o3.Irreps(
            [(self.width, ir) for _, ir in eqx.harmonic_irreps(cfg["Lmax"])]
        )
        self.to_spherical = torch.nn.Identity()
        inputs = o3.Irreps([(self.width, "0e")]) + o3.Irreps(irreps_in)
        self.linear_up = e3nnLinear(inputs.simplify(), self.irreps, bias=False)
        self.sources = torchLinear(self.width, 2, bias=False)
        self.state = torchLinear(3, self.width, bias=False)
        self.regular = eqx.RegularMultipoleBasis(
            cfg["lmax"], traces=any(p != 1 for p in powers), backend=eqx_backend("conv")
        )
        self.kernel = InversePowers(cfg["lmax"], powers)
        self.cluster = MultipoleTransfer(
            self.irreps, self.regular.orders, outgoing=False
        )
        self.norm = get_normalization_layer(
            "merge_rms_norm", self.irreps, eps=1.0, affine=False
        )
        self.linear = e3nnLinear(self.irreps, self.irreps, bias=False)
        self.propagate = MultipoleTransfer(
            self.irreps, self.kernel.orders, outgoing=True
        )
        self.responses = torch.nn.ModuleList(
            e3nnLinear(self.irreps, self.irreps, bias=False)
            for _ in range(options["num_updates"] - 1)
        )
        self.readout = torchLinear(self.width, len(cfg["fidelity"]), bias=False)

    def prepare(self, data):
        """Select topology only. Recompute all geometric values under autograd."""
        cell, batch = data["lattice"], data["batch"]
        device = cell.device
        pbc = data.get("pbc")
        if (
            cell.is_cuda
            and not self.extra_neighbors
            and pbc is not None
            and pbc.dtype == torch.bool
            and pbc.shape == (len(cell), 3)
            and not pbc.any()
        ):
            # Enumerate only the strict lower triangles. Row j has j earlier
            # atoms in the same molecule, even when some molecules are singletons.
            groups, order = batch.sort(stable=True)
            ends = (
                torch.arange(len(batch), device=device) - data["ptr"][groups]
            ).cumsum(0)
            k = torch.arange(int(ends[-1]) if len(ends) else 0, device=device)
            j = torch.searchsorted(ends, k, right=True)
            data["llr_pair_i"] = order[j - (ends[j] - k)]
            data["llr_pair_j"] = order[j]
            data["llr_nodes"] = batch.new_empty(0)
            data["llr_modes"] = batch.new_empty(0, 3)
            data["llr_owner"] = batch.new_empty(0)
            return
        periodic = periodic_mask(cell, data.get("pbc"))
        first, second = isolated_pairs(batch, periodic)
        modes, owners = reciprocal_modes(cell, periodic, math.pi / (7 * self.alpha))
        cells = torch.where(periodic)[0]
        data["llr_pair_i"], data["llr_pair_j"] = first, second
        data["llr_nodes"] = torch.where(periodic[batch])[0]
        data["llr_modes"] = torch.cat(
            (torch.as_tensor(modes, device=device), cells.new_zeros(len(cells), 3))
        )
        data["llr_owner"] = torch.cat((torch.as_tensor(owners, device=device), cells))
        if self.extra_neighbors:
            from tace.dataset.neighbour_list import get_neighborhood_batch

            edges, shifts, _ = get_neighborhood_batch(
                data["positions"].detach(),
                data["ptr"],
                self.cluster_cutoff,
                periodic[:, None].expand(-1, 3),
                cell.detach(),
                backend="ase",
            )
            data["llr_source"], data["llr_target"] = torch.as_tensor(
                edges, device=device
            )
            data["llr_shifts"] = torch.as_tensor(shifts, device=device)

    def cluster_geometry(self, data, graph):
        """Include the center and all neighbors inside the smooth cluster support."""
        positions = data["positions"]
        if self.extra_neighbors:
            source, target = data["llr_source"], data["llr_target"]
            shift = torch.einsum(
                "ei,eij->ej",
                data["llr_shifts"].to(positions),
                data["lattice"][data["batch"][source]],
            )
            vectors = positions[source] - positions[target] - shift
        else:
            source, target = data["edge_index"]
            vectors = -graph.edge_vector
        weights = self.cutoff(torch.linalg.vector_norm(vectors, dim=-1, keepdim=True))
        n = positions.shape[0]
        centers = torch.arange(n, device=positions.device)
        index = (torch.cat((source, centers)), torch.cat((target, centers)))
        vectors = torch.cat((vectors, torch.zeros_like(positions)))
        weights = torch.cat((weights, positions.new_ones(n, 1)))
        size = positions.new_zeros(n, 1).index_add(0, index[1], weights.square())
        return index, self.regular(self.alpha * vectors) * weights, size.rsqrt()

    def reciprocal_geometry(self, data):
        """Evaluate the half-spectrum on each strained cell, including its zero mode."""
        nodes, modes, owner = data["llr_nodes"], data["llr_modes"], data["llr_owner"]
        cell = self.alpha * data["lattice"]
        # Invert only periodic cells, once per cell rather than once per mode.
        counts = torch.zeros_like(data["ptr"][:-1]).index_add(
            0, owner, torch.ones_like(owner)
        )
        cell = torch.where(
            (counts > 0)[:, None, None],
            cell,
            torch.eye(3, device=cell.device, dtype=cell.dtype),
        )
        k = (2 * math.pi) * torch.einsum(
            "kij,kj->ki", torch.linalg.inv(cell)[owner], modes.to(cell)
        )
        phase = k @ (data["positions"][nodes] * self.alpha).mT
        mask = owner[:, None] == data["batch"][nodes]
        scale = (1 + modes.ne(0).any(-1).long()) / torch.linalg.det(cell).abs()[owner]
        even, odd = self.kernel.fourier(k)
        return (
            phase.cos() * mask,
            phase.sin() * mask,
            even * scale[:, None],
            odd * scale[:, None],
            self.kernel(k.new_zeros(1, 3)),
        )

    def field(self, moments, pairs, basis, nodes, reciprocal):
        """Exchange isolated pairs directly and contract periodic structure factors."""
        if reciprocal is None or pairs[0].shape[0] > 0:
            result = self.propagate(moments, basis, pairs)
        else:
            result = moments.new_zeros(moments.shape[0], self.irreps.dim)
        if reciprocal is None:
            return result
        cosine, sine, even, odd, center = reciprocal
        local = moments[nodes]
        real = (cosine @ local.to(cosine)).to(local)
        imag = (sine @ local.to(sine)).to(local)
        fc = self.propagate(real, even) - self.propagate(imag, odd)
        fs = self.propagate(imag, even) + self.propagate(real, odd)
        values = cosine.mT @ fc.to(cosine) + sine.mT @ fs.to(sine)
        # Remove just the source at zero separation, never its lattice images.
        values = values.to(local) - self.propagate(local, center)
        return result.index_add(0, nodes, values)

    def condition(self, latent, data):
        """Balance latent charges and, for known multiplicity M, spin excess M - 1."""
        batch = data["batch"]
        spin = data["total_spin"]
        known = spin > 0
        totals = torch.stack((data["total_charge"], spin - 1), -1)
        values = self.sources(latent[:, : self.width]).to(totals)
        sums = torch.zeros_like(totals).index_add(0, batch, values)
        offset = (totals - sums) / data["ptr"].diff().clamp_min(1)[:, None]
        charge, excess = (values + offset[batch]).unbind(-1)
        flags = known[batch]
        state = torch.stack(
            (charge, torch.where(flags, excess, 0.0), flags.to(charge)), -1
        )
        scalars = latent[:, : self.width] + self.state(state.to(latent))
        return torch.cat((scalars, latent[:, self.width :]), -1)

    def forward(self, embedding, descriptor, data, graph):
        """Return one invariant long-range energy per atom in its selected head."""
        # A local descriptor can vanish when an atom has no short-range neighbors.
        base = self.linear_up(self.to_spherical(torch.cat((embedding, descriptor), -1)))
        index, regular, scale = self.cluster_geometry(data, graph)
        first, second = data["llr_pair_i"], data["llr_pair_j"]
        pairs = (torch.cat((first, second)), torch.cat((second, first)))
        positions = data["positions"]
        # Reversal changes only the parity of each solid harmonic.
        forward = self.kernel(self.alpha * (positions[second] - positions[first]))
        basis = torch.cat((forward, forward * self.kernel.parity))
        nodes = data["llr_nodes"]
        reciprocal = self.reciprocal_geometry(data) if nodes.shape[0] > 0 else None

        latent = base
        for step in range(len(self.responses) + 1):
            source = self.condition(latent, data)
            moments = self.cluster(source, regular, index) * scale.to(source)
            normalized = self.norm(moments.reshape(-1, self.irreps.dim))
            moments = self.linear(normalized).reshape_as(moments)
            field = self.field(moments, pairs, basis, nodes, reciprocal)
            if step < len(self.responses):
                latent = base + self.responses[step](self.norm(field))

        product = source * field
        scalar = sum(
            part.reshape(product.shape[0], self.width, -1).sum(-1)
            for part in product.split([mul * ir.dim for mul, ir in self.irreps], -1)
        ) / math.sqrt(self.irreps.dim / self.width)
        energy = self.readout(scalar)[graph.num_atoms_arange, graph.node_fidelity]
        return 0.5 * energy.double()
