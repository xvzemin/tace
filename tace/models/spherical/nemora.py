################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Learned equivariant multipole transport on adaptive spatial hierarchies."""

import math

import torch
from e3nn import o3

import equivariantx as eqx
from tace.utils.env import eqx_backend

from ..linear import e3nnLinear, torchLinear
from ..multipole_tree import MultipoleTree, reduce_rows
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


class MultipoleInteraction(torch.nn.Module):
    """Transport equal-width O(3) blocks along directed atom or box edges.

    Parameters
    ----------
    irreps : e3nn.o3.Irreps
        Hidden irreps with one block per degree and equal multiplicities.
    far : bool
        Use the regularized inverse-power kernel and source-target alignment gate.
    """

    def __init__(self, irreps, *, far=False):
        super().__init__()
        self.irreps = irreps
        self.far = far
        self.width = irreps[0].mul
        harmonics = o3.Irreps.spherical_harmonics(irreps.lmax)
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
            torchLinear(8, 64),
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
        self.register_buffer(
            "degrees", torch.tensor([j for _, j, *_ in instructions]), persistent=False
        )
        self.register_buffer("modes", torch.arange(1, 9), persistent=False)

    def forward(self, features, edges, vectors, scale, size, envelope=None):
        source, target = edges
        # A solid harmonic in the softened coordinate is regular at a box center.
        r2 = vectors.square().sum(1, keepdim=True) / scale.square()
        decay = torch.rsqrt(1 + r2)
        direction = vectors / scale * decay
        x = (r2 / (1 + r2)).to(features.dtype)
        z = math.pi * x.clamp_min(1e-5).sqrt() * self.modes
        z2 = (math.pi * self.modes.to(features.dtype)).square() * x
        basis = torch.where(x < 1e-5, 1 - z2 / 6 + z2.square() / 120, z.sin() / z)
        radial = self.radial(basis).reshape(
            source.size(0), len(self.degrees), self.width
        )
        norms = block_norms(features, self.irreps)
        invariants = [x, norms[source]]
        if self.far:
            aligned = self.query(features)[target] * self.key(features)[source]
            invariant = torch.stack(
                [
                    part.sum(1) / math.sqrt(part.size(1))
                    for part in aligned.split([ir.dim for _, ir in self.irreps], 1)
                ],
                dim=1,
            )
            invariants.extend((norms[target], invariant))
        gate = self.gate(torch.cat(invariants, dim=1)).sigmoid()[:, self.out_blocks]
        if self.far:
            gate = gate * (decay ** (self.degrees + 1)).to(gate.dtype)
        if envelope is not None:
            gate = gate * envelope[:, None].to(gate.dtype)
        weight = (self.path_weight * (1 + radial.tanh()) * gate[..., None]).flatten(1)
        return self.conv(
            self.value(features),
            None,
            weight,
            weight.new_empty(0, self.conv.weight_numel),
            edges,
            num_nodes=size,
            vectors=direction,
        )


class KelvinResponse(torch.nn.Module):
    """Map multipoles to same-center local fields with a learned diagonal response."""

    def __init__(self, irreps):
        super().__init__()
        self.irreps = irreps
        self.value = e3nnLinear(irreps, irreps, bias=False)
        self.response = torch.nn.Sequential(
            torchLinear(3 + len(irreps), 64),
            torch.nn.SiLU(),
            torchLinear(64, len(irreps)),
        )
        self.register_buffer(
            "powers", torch.tensor([2 * ir.l + 1 for _, ir in irreps]), persistent=False
        )

    def forward(self, moments, radius, square):
        x = (square / (1 + square)).to(moments.dtype)
        inputs = torch.cat(
            (x, x.square(), x.pow(3), block_norms(moments, self.irreps)), dim=1
        )
        gate = self.response(inputs).sigmoid() * radius.pow(-self.powers).to(
            moments.dtype
        )
        return scale_blocks(self.value(moments), self.irreps, gate)


class MultipoleContraction(torch.nn.Module):
    """Form element-independent symmetric products of pooled box fields."""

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
        return fields + self.linear(self.product(fields, self.weight, types))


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
        Maximum degree of the symmetric polynomial on each box.
    num_fidelities : int
        Number of energy heads.
    embedding_channels : int, optional
        Width of the initial scalar embedding used to seed the monopoles.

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
    ):
        super().__init__()
        self.cutoff = cutoff
        self.irreps_in = irreps_in
        irreps = o3.Irreps(
            [(num_channel, ir) for _, ir in o3.Irreps.spherical_harmonics(Lmax)]
        )
        self.irreps = irreps
        self.linear_in = e3nnLinear(irreps_in, irreps, bias=False)
        if embedding_channels is not None:
            self.monopole = torchLinear(embedding_channels, num_channel, bias=False)
        self.p2m = MultipoleInteraction(irreps)
        self.m2m = MultipoleInteraction(irreps)
        self.m2l = MultipoleInteraction(irreps, far=True)
        self.l2l = MultipoleInteraction(irreps)
        self.l2p = MultipoleInteraction(irreps)
        self.product = MultipoleContraction(irreps, correlation)
        self.local_kelvin = KelvinResponse(irreps)
        self.global_kelvin = KelvinResponse(irreps)
        self.linear_out = e3nnLinear(irreps, irreps_in, bias=False)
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
        axis = torch.arange(-1, 2)
        images = torch.cartesian_prod(axis, axis, axis)
        self.register_buffer("images", images[images.any(dim=1)], persistent=False)

    def periodic_response(self, roots, tree):
        # Finite-shell response (Eq. 30), with no monopole correction.
        cells = torch.where(
            tree.periodic[:, None, None],
            tree.cells,
            torch.eye(3, device=roots.device, dtype=tree.cells.dtype),
        )
        lengths = (self.images.to(cells) @ cells).norm(dim=-1)
        degrees = self.local_kelvin.powers[1:]
        shell = (self.cutoff / lengths[..., None]).pow(degrees).sum(1)
        a, b, c = cells.unbind(1)
        volume = (a * torch.linalg.cross(b, c)).sum(1).abs()
        dipole = 4 * math.pi * self.cutoff**3 / (3 * volume)
        gains = shell.to(roots.dtype) * self.image_gain + (degrees == 3) * dipole[
            :, None
        ].to(roots.dtype)
        gains = torch.nn.functional.pad(gains, (1, 0)) * tree.periodic[:, None]
        return scale_blocks(roots, self.irreps, gains)

    def forward(self, features, tree: MultipoleTree, embedding=None):
        """Return an additive feature update and per-fidelity energy.

        Parameters
        ----------
        features : torch.Tensor
            Node features in spherical storage, shape (N, irreps_in.dim).
        tree : MultipoleTree
            Hierarchy in the same atom order as the node features.
        embedding : torch.Tensor, optional
            Initial scalar features of shape (N, embedding_channels).

        Returns
        -------
        tuple of torch.Tensor
            Descriptor residual of the input shape and energies of shape (N, num_fidelities).
        """
        if hasattr(self, "to_spherical"):
            features = self.to_spherical(features)
        q = self.linear_in(features)
        if embedding is not None:
            q = q + torch.nn.functional.pad(
                self.monopole(embedding), (0, q.size(1) - self.irreps[0].mul)
            )
        centers, sizes = tree.centers, tree.sizes[:, None]
        leaves, parents = tree.leaves, tree.parents
        nodes = torch.arange(q.size(0), device=q.device)
        roots = tree.cells.size(0)
        batch = tree.batch[leaves]
        counts = tree.counts.to(q.dtype)[:, None].sqrt()
        vectors = tree.positions - centers[leaves]
        moments = (
            self.p2m(
                q, torch.stack((nodes, leaves)), vectors, sizes[leaves], centers.size(0)
            )
            / counts
        )

        # A shallow leaf never acquires extra transformations in a deeper batch.
        lengths = [roots] + [p.size(0) for p in parents]
        levels = list(moments.split(lengths))
        transitions = []
        start = 0
        for level, parent in enumerate(parents):
            end = start + lengths[level]
            child = torch.arange(parent.size(0), device=q.device)
            upper = parent + start
            offset = centers[end : end + parent.size(0)] - centers[upper]
            transitions.append((torch.stack((child, parent)), offset, sizes[upper]))
            start = end
        for level in reversed(range(len(parents))):
            edges, offset, scale = transitions[level]
            ratio = (
                counts[start : start + offset.size(0)]
                / counts[parents[level] + (start - lengths[level])]
            )
            levels[level] = levels[level] + self.m2m(
                levels[level + 1] * ratio, edges, offset, scale, lengths[level]
            )
            start -= lengths[level]
        moments = torch.cat(levels)

        local = self.local_kelvin(
            moments, sizes / self.cutoff, (sizes / self.cutoff).square() - 1
        )
        local = local * (tree.counts > 1)[:, None]
        if tree.edges.size(1):
            remote = self.m2l(
                moments,
                tree.edges,
                tree.vectors,
                sizes.new_full((), self.cutoff),
                centers.size(0),
                tree.envelope,
            )
            weight = reduce_rows(tree.envelope.square(), tree.edges[1], centers.size(0))
            local = local + remote / (1 + weight[:, None]).sqrt().to(q.dtype)

        fields = list(local.split(lengths))
        fields[0] = fields[0] + self.periodic_response(levels[0], tree)
        for level, field in enumerate(fields):
            if level:
                edges, offset, scale = transitions[level - 1]
                field = field + self.l2l(
                    fields[level - 1], edges.flip(0), -offset, scale, field.size(0)
                )
            fields[level] = self.product(field)

        # Evaluate leaf and global supports in one L2P convolution.
        relative = tree.positions - centers[batch]
        pooled = self.global_kelvin(
            q,
            sizes[batch] / self.cutoff,
            relative.square().sum(1, keepdim=True) / self.cutoff**2,
        )
        global_moments = reduce_rows(pooled, batch, roots) / counts[:roots]
        response = self.l2p(
            torch.cat([*fields, global_moments]),
            torch.stack(
                (torch.cat((leaves, batch + centers.size(0))), nodes.repeat(2))
            ),
            -torch.cat((vectors, relative)),
            sizes[torch.cat((leaves, batch))],
            q.size(0),
        )
        gate = self.gate(
            torch.cat(
                (block_norms(q, self.irreps), block_norms(response, self.irreps)), 1
            )
        )
        delta = self.linear_out(scale_blocks(response, self.irreps, gate.sigmoid()))
        if self.training and not parents:
            # Single-box batches may share a DDP step with deeper trees.
            delta = (
                delta
                + torch.stack(
                    [
                        p.flatten()[0]
                        for op in (self.m2m, self.m2l, self.l2l)
                        for p in op.parameters()
                    ]
                ).sum()
                * 0
            )
        active = (tree.counts[batch] > 1) | tree.periodic[batch]
        delta = delta * active[:, None]
        energy = self.energy(delta[:, self.scalar])
        if hasattr(self, "to_cartesian"):
            delta = self.to_cartesian(delta)
        return delta, energy
