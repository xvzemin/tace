################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Learned equivariant multipole transport on overlapping supports."""

import math

import numpy as np
import torch
from e3nn import o3

import equivariantx as eqx
from tace.utils.env import eqx_backend

from ..linear import e3nnLinear, torchLinear
from ..multipole_tree import MultipoleTree, reduce_rows
from .default import check_multipole_powers
from .symmetric_contraction import mace_couplings


def scale_blocks(features, irreps, scale):
    return torch.cat(
        [
            block * scale[:, i : i + 1]
            for i, block in enumerate(
                features.split([mul * ir.dim for mul, ir in irreps], 1)
            )
        ],
        dim=1,
    )


def block_norms(features, irreps):
    blocks = features.square().split([mul * ir.dim for mul, ir in irreps], 1)
    return (1 + torch.stack([block.mean(1) for block in blocks], 1)).sqrt()


def radial_basis(x, modes, traces=0, *, far=False):
    # Blend the even Taylor series into sinc away from its removable singularity.
    t = (x * 1e5 - 1).clamp(0, 1)
    switch = t.pow(4) * (35 + t * (-84 + t * (70 - 20 * t)))
    frequency = math.pi * modes.to(x.dtype)
    z = frequency * x.clamp_min(1e-5).sqrt()
    square = frequency.square() * x.clamp_max(2e-5)
    series = 1 + square * (
        -1 / 6 + square * (1 / 120 + square * (-1 / 5040 + square / 362880))
    )
    basis = torch.lerp(series, z.sin() / z, switch.expand_as(series))
    if not traces:
        return basis
    # Successive trace sectors have the same degree and two more radial powers.
    base = 1 - x if far else x
    return torch.cat([basis, *(base.pow(s) for s in range(1, traces + 1))], dim=1)


class MultipoleInteraction(torch.nn.Module):
    """Transport equal-width O(3) blocks along directed node or cluster edges.

    Parameters
    ----------
    irreps : e3nn.o3.Irreps
        Hidden irreps with one block per degree and equal multiplicities.
    far : bool
        Use the regularized inverse-power kernel and source-target alignment gate.
    power : float
        Leading inverse power of the far kernel.
    traces : int
        Number of additional even radial powers.
    """

    def __init__(self, irreps, *, far=False, power=1.0, traces=0):
        super().__init__()
        self.irreps = irreps
        self.far = far
        self.power = power
        self.traces = traces
        self.width = irreps[0].mul
        harmonics = eqx.o3.harmonic_irreps(irreps.lmax)
        instructions = [
            (i, j, k, "uvu", True)
            for i, (_, a) in enumerate(irreps)
            for j, (_, b) in enumerate(harmonics)
            for k, (_, c) in enumerate(irreps)
            if c in a * b
        ]
        tp = o3.TensorProduct(
            irreps,
            harmonics,
            irreps,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.conv = eqx.o3.O3TensorProductConv(
            tp,
            backend=eqx_backend("conv"),
            normalize=False,
            layout="mul_ir",
        )
        self.value = e3nnLinear(irreps, irreps, bias=False)
        self.path_weight = torch.nn.Parameter(
            torch.randn(len(instructions), self.width)
        )
        self.radial = torch.nn.Sequential(
            torchLinear(8 + traces, 64),
            torch.nn.SiLU(),
            torchLinear(64, len(instructions) * self.width),
        )
        self.gate = torch.nn.Sequential(
            torchLinear(1 + (3 if far else 1) * len(irreps), 64),
            torch.nn.SiLU(),
            torchLinear(64, len(irreps)),
        )
        if far:
            one = o3.Irreps([(1, ir) for _, ir in irreps])
            self.query = e3nnLinear(irreps, one, bias=False)
            self.key = e3nnLinear(irreps, one, bias=False)
        self.register_buffer(
            "out_blocks",
            torch.tensor([k for _, _, k, *_ in instructions]),
            persistent=False,
        )
        self.register_buffer("modes", torch.arange(1, 9), persistent=False)

    def forward(
        self,
        node_or_cluster_feats,
        edge_index,
        edge_vector,
        edge_scale,
        num_targets,
        edge_cutoff=None,
    ):
        source, target = edge_index
        u = edge_vector / edge_scale
        r2 = u.square().sum(1, keepdim=True)
        inverse = torch.rsqrt(1 + r2)
        if self.far:
            harmonic_vector, amplitude = eqx.o3.IrregularMultipoleBasis.kernel_inputs(
                u, inverse, self.power
            )
        else:
            harmonic_vector = u * inverse
        distance = r2 / (1 + r2)
        x = distance.to(node_or_cluster_feats.dtype)
        basis = radial_basis(distance, self.modes, self.traces, far=self.far).to(
            node_or_cluster_feats.dtype
        )
        radial = self.radial(basis).reshape(
            source.size(0), len(self.out_blocks), self.width
        )
        norms = block_norms(node_or_cluster_feats, self.irreps)
        invariants = [x, norms[source]]
        if self.far:
            aligned = (
                self.query(node_or_cluster_feats)[target]
                * self.key(node_or_cluster_feats)[source]
            )
            invariant = torch.stack(
                [
                    part.sum(1) / math.sqrt(2 * ir.l + 1)
                    for part, (_, ir) in zip(
                        aligned.split([ir.dim for _, ir in self.irreps], 1), self.irreps
                    )
                ],
                dim=1,
            )
            invariants.extend((norms[target], invariant))
        gate = self.gate(torch.cat(invariants, dim=1)).sigmoid()[:, self.out_blocks]
        if self.far:
            gate = gate * amplitude.to(gate.dtype)
        if edge_cutoff is not None:
            gate = gate * edge_cutoff[:, None].to(gate.dtype)
        weight = (self.path_weight * (1 + radial.tanh()) * gate[..., None]).flatten(1)
        return self.conv(
            self.value(node_or_cluster_feats),
            None,
            weight,
            weight.new_empty(0, self.conv.weight_numel),
            edge_index,
            num_nodes=num_targets,
            vectors=harmonic_vector,
        )


class KelvinResponse(torch.nn.Module):
    """Map multipoles to same-center local fields with a learned diagonal response."""

    def __init__(self, irreps, power=1.0):
        super().__init__()
        self.irreps = irreps
        self.value = e3nnLinear(irreps, irreps, bias=False)
        self.response = torch.nn.Sequential(
            torchLinear(3 + len(irreps), 64),
            torch.nn.SiLU(),
            torchLinear(64, len(irreps)),
        )
        self.register_buffer(
            "powers",
            torch.tensor([2 * ir.l + power for _, ir in irreps], dtype=torch.float64),
            persistent=False,
        )

    def forward(self, moments, radius, square):
        x = (square / (1 + square)).to(moments.dtype)
        inputs = torch.cat(
            (x, x.square(), x.pow(3), block_norms(moments, self.irreps)), dim=1
        )
        gate = self.response(inputs).sigmoid() * radius.pow(-self.powers.to(radius)).to(
            moments.dtype
        )
        return scale_blocks(self.value(moments), self.irreps, gate)


class MultipoleContraction(torch.nn.Module):
    """Form element-independent symmetric products of pooled cluster fields."""

    def __init__(self, irreps, correlation):
        super().__init__()
        angular = o3.Irreps([(1, ir) for _, ir in irreps])
        entries, counts = mace_couplings(
            angular, angular, correlation, identical_inputs=True
        )
        self.product = eqx.o3.UuuSymmetricContraction.from_entries(
            irreps, irreps, entries, sum(counts), backend=eqx_backend("product")
        )
        self.weight = torch.nn.Parameter(
            torch.cat(
                [torch.randn(1, count, irreps[0].mul) / count for count in counts],
                dim=1,
            )
        )
        self.linear = e3nnLinear(irreps, irreps, bias=False)

    def forward(self, fields):
        types = torch.zeros(fields.size(0), device=fields.device, dtype=torch.long)
        product = self.product(fields, self.weight, types)
        return fields + self.linear(product)


class NeuralMultipole(torch.nn.Module):
    """Compute a residual descriptor and atomic energy with learned FMM operators.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Post-product node representation.
    cutoff : float
        Short-range radius in angstroms.
    num_channel : int
        Channels per multipole degree.
    Lmax : int
        Largest propagated angular degree.
    correlation : int
        Maximum degree of the symmetric polynomial on each cluster.
    num_fidelities : int
        Number of energy heads.
    embedding_channels : int, optional
        Width of the initial scalar embedding used to seed the monopoles.
    powers : sequence of float, optional
        Distinct positive inverse powers. Use (1,) for Coulomb transport or
        (1, 6, 8) for joint Coulomb and dispersion transport.

    Examples
    --------
    >>> from tace.models.multipole_tree import multipole_tree
    >>> x = torch.tensor([[0., 0., 0.], [20., 0., 0.]])
    >>> tree = multipole_tree(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None, 4.)
    >>> layer = NeuralMultipole(o3.Irreps("4x0e"), 4., 4, 1, 2, 1)
    >>> delta, energy = layer(torch.ones(2, 4), tree)
    >>> delta.shape, energy.shape
    (torch.Size([2, 4]), torch.Size([2, 1]))
    """

    def __init__(
        self,
        irreps_in,
        cutoff,
        num_channel,
        Lmax,
        correlation,
        num_fidelities,
        embedding_channels=None,
        *,
        powers=(1,),
    ):
        super().__init__()
        check_multipole_powers(powers)
        self.powers = tuple(powers)
        self.cutoff = cutoff
        self.irreps_in = irreps_in
        irreps = o3.Irreps(
            [(num_channel, ir) for _, ir in eqx.o3.harmonic_irreps(Lmax)]
        )
        self.irreps = irreps
        self.linear_up = e3nnLinear(irreps_in, irreps, bias=False)
        if embedding_channels is not None:
            self.monopole = torchLinear(embedding_channels, num_channel, bias=False)

        def transfer(power=None):
            far = power is not None
            traces = power != 1 if far else any(p != 1 for p in self.powers)
            return MultipoleInteraction(
                irreps,
                far=far,
                power=power if far else 1,
                traces=Lmax // 2 if traces else 0,
            )

        self.p2m = transfer()
        self.m2m = transfer()
        self.m2l = transfer(powers[0])
        self.l2l = transfer()
        self.l2p = transfer()
        self.product = MultipoleContraction(irreps, correlation)
        self.local_kelvin = KelvinResponse(irreps, powers[0])
        self.global_kelvin = KelvinResponse(irreps, powers[0])
        self.extra_kernels = torch.nn.ModuleList(
            torch.nn.ModuleList(
                [transfer(p), KelvinResponse(irreps, p), KelvinResponse(irreps, p)]
            )
            for p in powers[1:]
        )
        self.linear_down = e3nnLinear(irreps, irreps_in, bias=False)
        self.gate = torchLinear(2 * len(irreps), len(irreps))
        self.scalar = next(
            sl for (_, ir), sl in zip(irreps_in, irreps_in.slices()) if ir.is_scalar()
        )
        self.energy = torch.nn.Sequential(
            torchLinear(self.scalar.stop - self.scalar.start, 16, bias=False),
            torch.nn.SiLU(),
            torchLinear(16, num_fidelities, bias=False),
        )
        self.image_gain = torch.nn.Parameter(torch.full((Lmax,), 0.01))
        self.register_buffer(
            "dipole_mask",
            torch.tensor([ir.l == 1 for _, ir in irreps]),
            persistent=False,
        )
        if self.powers != (1,):
            # Gaussian mixture of the inverse powers, t = exp(-y), 0 <= y <= 24.
            nodes, weights = np.polynomial.legendre.leggauss(64)
            y = torch.from_numpy(12 * (nodes + 1))
            exponents = torch.tensor(self.powers, dtype=y.dtype)
            self.register_buffer("mode_rates", y.exp(), persistent=False)
            self.register_buffer(
                "mode_logits", torch.from_numpy(weights).log() + y, persistent=False
            )
            self.register_buffer(
                "mode_ratios",
                (0.5 * y[:, None] * (1 - exponents)).exp(),
                persistent=False,
            )

    def kernels(self):
        return ((self.m2l, self.local_kelvin, self.global_kelvin), *self.extra_kernels)

    def merge_fields(self, fields):
        if len(fields) == 1:
            return fields[0]
        return sum(fields) / math.sqrt(len(fields))

    def mode_filters(self, tree):
        if self.powers == (1,):
            return (tree.mode_cutoff,)
        x = tree.mode_square[:, None].clamp_max(1)
        logits = self.mode_logits.to(x) - x * self.mode_rates.to(x)
        ratios = logits.softmax(dim=1) @ self.mode_ratios.to(x)
        return tuple(
            tree.mode_cutoff if p == 1 else tree.mode_cutoff * ratios[:, i]
            for i, p in enumerate(self.powers)
        )

    def periodic_response(self, leaf_cluster_moments, tree):
        # Each nonzero reciprocal vector represents both signs.
        leaf_cluster_index, mode_index = tree.leaf_cluster_mode_edge_index
        leaf_cluster_mode_edge_phase = tree.leaf_cluster_mode_edge_phase.to(
            leaf_cluster_moments.dtype
        )
        mode_density = reduce_rows(
            leaf_cluster_moments[leaf_cluster_index, None]
            * leaf_cluster_mode_edge_phase[:, :, None],
            mode_index,
            tree.mode_cutoff.size(0),
        )
        leaf_cluster_batch = tree.leaf_cluster_root_cluster_edge_index[1]
        # One volume factor cancels replication of the structure factors.
        volume_scale = (
            2 * self.cutoff**3 / tree.graph_volume[leaf_cluster_batch, None]
        ).to(leaf_cluster_moments.dtype)
        gain = torch.nn.functional.pad(self.image_gain, (1, 0)).to(
            leaf_cluster_moments.dtype
        )
        fields = []
        for (_, _, response), window in zip(self.kernels(), self.mode_filters(tree)):
            modes = mode_density * window[:, None, None].to(mode_density)
            field = (
                reduce_rows(
                    (modes[mode_index] * leaf_cluster_mode_edge_phase[:, :, None]).sum(
                        1
                    ),
                    leaf_cluster_index,
                    leaf_cluster_moments.size(0),
                )
                * volume_scale
            )
            fields.append(
                response(
                    field,
                    torch.ones_like(tree.leaf_cluster_radius),
                    torch.zeros_like(tree.leaf_cluster_radius),
                )
                + scale_blocks(field, self.irreps, gain[None, :])
            )
        if 1 not in self.powers:
            return self.merge_fields(fields)
        # Only the Coulomb dipole receives the surface correction.
        cutoff_volume = 4 * math.pi / 3 * self.cutoff**3
        surface_strength = cutoff_volume / (
            tree.graph_volume + tree.num_nodes_per_graph * cutoff_volume
        )
        root_cluster_moment_sum = reduce_rows(
            leaf_cluster_moments, leaf_cluster_batch, tree.num_nodes_per_graph.size(0)
        )
        root_cluster_surface_field = root_cluster_moment_sum * surface_strength[
            :, None
        ].to(leaf_cluster_moments.dtype)
        dipole = self.dipole_mask.to(leaf_cluster_moments.dtype)
        index = self.powers.index(1)
        fields[index] = (
            fields[index]
            + scale_blocks(root_cluster_surface_field, self.irreps, dipole[None, :])[
                leaf_cluster_batch
            ]
            * tree.graph_periodic[leaf_cluster_batch, None]
        )
        return self.merge_fields(fields)

    def forward(self, node_feats, tree: MultipoleTree, node_embedding=None):
        """Return an additive feature update and per-fidelity energy.

        Parameters
        ----------
        node_feats : torch.Tensor
            Node features in spherical storage, shape (N, irreps_in.dim).
        tree : MultipoleTree
            Hierarchy in the same order as the node features.
        node_embedding : torch.Tensor, optional
            Initial scalar features of shape (N, embedding_channels).

        Returns
        -------
        tuple of torch.Tensor
            Descriptor residual of the input shape and energies of shape (N, num_fidelities).
        """
        node_moments = self.linear_up(node_feats)
        if node_embedding is not None:
            node_moments = node_moments + torch.nn.functional.pad(
                self.monopole(node_embedding),
                (0, node_moments.size(1) - self.irreps[0].mul),
            )
        num_nodes = node_moments.size(0)
        num_leaf_clusters = tree.leaf_cluster_radius.size(0)
        num_root_clusters = tree.root_cluster_radius.size(0)
        leaf_cluster_index, root_cluster_index = (
            tree.leaf_cluster_root_cluster_edge_index
        )
        node_leaf_cluster_edge_scale = tree.leaf_cluster_radius[
            tree.node_leaf_cluster_edge_index[1]
        ]
        leaf_cluster_root_cluster_edge_scale = tree.root_cluster_radius[
            root_cluster_index
        ]
        cutoff = tree.leaf_cluster_radius.new_full((), self.cutoff)
        leaf_cluster_moments = self.p2m(
            node_moments,
            tree.node_leaf_cluster_edge_index,
            tree.node_leaf_cluster_edge_vector,
            node_leaf_cluster_edge_scale,
            num_leaf_clusters,
            tree.node_leaf_cluster_edge_weight,
        )
        counts = tree.num_nodes_per_graph[:, None].to(node_moments.dtype)
        root_cluster_moments = (
            self.m2m(
                leaf_cluster_moments,
                tree.leaf_cluster_root_cluster_edge_index,
                tree.leaf_cluster_root_cluster_edge_vector,
                leaf_cluster_root_cluster_edge_scale,
                num_root_clusters,
            )
            / counts
        )
        root_cluster_scale = tree.root_cluster_radius / cutoff
        kernels = self.kernels()
        root_cluster_response = self.merge_fields(
            [
                response(
                    root_cluster_moments,
                    root_cluster_scale,
                    root_cluster_scale.square() - 1,
                )
                for _, _, response in kernels
            ]
        )

        # M2L indexes leaf clusters first, followed by root clusters.
        num_clusters = num_leaf_clusters + num_root_clusters
        leaf_cluster_root_cluster_edge_scaled_distance_sq = (
            tree.leaf_cluster_root_cluster_edge_vector.square().sum(1) / cutoff.square()
        )
        leaf_cluster_root_cluster_edge_cutoff = (
            leaf_cluster_root_cluster_edge_scaled_distance_sq
            / (1 + leaf_cluster_root_cluster_edge_scaled_distance_sq)
        ).square() / tree.num_nodes_per_graph[root_cluster_index]
        cluster_cluster_edge_index = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_index,
                torch.stack(
                    (leaf_cluster_index, root_cluster_index + num_leaf_clusters)
                ),
            ),
            dim=1,
        )
        cluster_cluster_edge_vector = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_vector,
                tree.leaf_cluster_root_cluster_edge_vector,
            )
        )
        cluster_cluster_edge_cutoff = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_cutoff,
                leaf_cluster_root_cluster_edge_cutoff,
            )
        )
        cluster_moments = torch.cat((leaf_cluster_moments, root_cluster_moments))
        cluster_fields = self.merge_fields(
            [
                m2l(
                    cluster_moments,
                    cluster_cluster_edge_index,
                    cluster_cluster_edge_vector,
                    cutoff,
                    num_clusters,
                    cluster_cluster_edge_cutoff,
                )
                for m2l, _, _ in kernels
            ]
        )
        cluster_degree = reduce_rows(
            cluster_cluster_edge_cutoff.square(),
            cluster_cluster_edge_index[1],
            num_clusters,
        )
        cluster_fields = cluster_fields * torch.rsqrt(1 + cluster_degree[:, None]).to(
            node_moments.dtype
        )
        leaf_cluster_fields, root_cluster_fields = cluster_fields.split(
            (num_leaf_clusters, num_root_clusters)
        )

        root_cluster_fields = self.product(root_cluster_response + root_cluster_fields)
        root_cluster_leaf_cluster_edge_index = (
            tree.leaf_cluster_root_cluster_edge_index.flip(0)
        )
        root_cluster_leaf_cluster_edge_vector = (
            -tree.leaf_cluster_root_cluster_edge_vector
        )
        leaf_cluster_from_root_cluster = self.l2l(
            root_cluster_fields,
            root_cluster_leaf_cluster_edge_index,
            root_cluster_leaf_cluster_edge_vector,
            leaf_cluster_root_cluster_edge_scale,
            num_leaf_clusters,
        )
        leaf_cluster_scale = tree.leaf_cluster_radius / cutoff
        leaf_cluster_response = self.merge_fields(
            [
                response(
                    leaf_cluster_moments,
                    leaf_cluster_scale,
                    leaf_cluster_scale.square() - 1,
                )
                for _, response, _ in kernels
            ]
        )
        leaf_cluster_response = leaf_cluster_response * (
            1 - (cutoff / tree.leaf_cluster_radius).square()
        ).to(node_moments.dtype)
        leaf_cluster_fields = self.product(
            leaf_cluster_fields
            + leaf_cluster_from_root_cluster
            + leaf_cluster_response
            + self.periodic_response(leaf_cluster_moments, tree)
        )
        leaf_cluster_node_edge_index = tree.node_leaf_cluster_edge_index.flip(0)
        leaf_cluster_node_edge_vector = -tree.node_leaf_cluster_edge_vector
        node_response = self.l2p(
            leaf_cluster_fields,
            leaf_cluster_node_edge_index,
            leaf_cluster_node_edge_vector,
            node_leaf_cluster_edge_scale,
            num_nodes,
            tree.node_leaf_cluster_edge_weight,
        )
        node_gate = self.gate(
            torch.cat(
                (
                    block_norms(node_moments, self.irreps),
                    block_norms(node_response, self.irreps),
                ),
                1,
            )
        )
        node_update = self.linear_down(
            scale_blocks(node_response, self.irreps, node_gate.sigmoid())
        )
        node_active = (
            tree.num_nodes_per_graph[tree.node_batch] > 1
        ) | tree.graph_periodic[tree.node_batch]
        node_update = node_update * node_active[:, None]
        node_energy = self.energy(node_update[:, self.scalar])
        return node_update, node_energy
