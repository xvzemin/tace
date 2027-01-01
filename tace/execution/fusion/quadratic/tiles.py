################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Layerwise receiver tiles for TACE-L training and inference."""

import torch

from tace.execution.domains import receiver_tiles
from tace.execution.fusion.affine_receiver import AffineOAMReceiver
from tace.execution.fusion.quadratic.angular import edge_attributes
from tace.execution.fusion.quadratic.convolution import MessageTranspose
from tace.execution.fusion.quadratic.radial import (
    prepare_radial,
    radial_heads,
)
from tace.execution.memory import available_bytes


class ReceiverTiles(AffineOAMReceiver):
    """TACE-L affine receiver with TACE-L radial geometry and domain memory policy."""

    receiver_label = "TACE-L"
    geometry_bytes_per_edge = 1024
    tangent_embedding = None
    domain_tangent_embedding = None
    recompute_domains = False
    domain_tile_limit = 4096
    prepare_radial = staticmethod(prepare_radial)

    def __init__(self, model, tile, retain_messages=False):
        from ...released.tace_l import TaceLRepresentation

        super().__init__(model, tile, retain_messages)
        self.plan_domains = isinstance(self.rep, TaceLRepresentation)
        self.coefficient_groups = {}

    def discard_tile_plan(self):
        self.coefficient_groups.clear()

    def plan(self, types, index, num_local=None):
        tiles = []
        self.coefficient_groups = {}
        group_rows = (
            types.is_cuda
            and self.retain_messages
            and torch.version.hip is None
            and self.rep.model_dtype in (torch.float32, torch.float64)
        )
        for tile in receiver_tiles(types, index, self.tile, num_local):
            tiles.append(tile)
            local, sources = tile[0], tile[4]
            if group_rows and local.stop - local.start >= 512 and len(sources):
                from .element_grouped import grouping

                self.coefficient_groups[local.start] = grouping(
                    types[local], self.rep.num_elements
                )
        return tiles

    def edge_vjp(self, i, tile, vec, xs, message_grad, density_grad, metadata):
        weight = self.tangent_embedding
        if self.energy_domains is not None:
            weight = self.domain_tangent_embedding
            if weight is not None and self.used_domain_tile != 4096:
                weight = None
        if weight is None or vec.dtype != torch.float64:
            return super().edge_vjp(
                i, tile, vec, xs, message_grad, density_grad, metadata
            )
        from .tangent import receiver_pullback

        inter, params = self.rep.interactions[i], self.radial[i]
        conv = inter.rejector
        idx, s = tile[3:5]
        types, batch = tile[-2:]
        inputs = inter.linear_up(xs) if i else self.first[types[len(batch) :]]
        x = conv.reshape_in(inputs).contiguous()
        dx, dv = receiver_pullback(
            self.rep,
            weight,
            params,
            metadata,
            x,
            bool(i),
            vec,
            idx,
            s,
            types,
            message_grad.contiguous(),
            density_grad,
        )
        return x, dx, dv

    def shared_geometry(self, tile, vec):
        idx, z = tile[3], tile[-2]
        rep = self.rep
        length = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        basis, cutoff = rep.radial_basis(length, z, idx, rep.atomic_numbers)
        feats = rep.edge_embedding(None, z, basis.to(rep.model_dtype), idx, None)
        attr = edge_attributes(vec, length, cutoff, rep.model_dtype)
        return feats, attr

    def edge_operands(self, i, tile, vec, xs):
        idx, z, batch = tile[3], tile[-2], tile[-1]
        inter, params = self.rep.interactions[i], self.radial[i]
        x = inter.linear_up(xs) if i else self.first[z[len(batch) :]]
        if hasattr(tile, "geometry") and not (
            torch.is_grad_enabled() and self.retain_messages
        ):
            feats, attr = tile.geometry
        else:
            feats, attr = self.shared_geometry(tile, vec)
        h, density = radial_heads(params, feats, z[idx[0]], z[idx[1]])
        return inter.rejector.reshape_in(x), attr, h, density

    def update(self, i, tile, y, xc):
        z, batch = tile[-2:]
        types = z[: len(batch)]
        groups = self.coefficient_groups.get(tile[0].start)
        inter, product = self.rep.interactions[i], self.rep.products[i]
        sc = inter.resnetBB(xc, types, groups) if i else None
        return product(
            inter.linear_nonlinearity(inter.nonlinearity(y)), types, sc, batch, groups
        )

    def domain_count(self, count, available):
        """Size an initial power-of-two partition from the resident node tensors."""
        peak = self.domain_state_bytes([count] * len(self.readout_widths))
        # Leave room for halo expansion, the convolution workspace and fragmentation.
        budget = max(1, available // 4)
        required = (peak + budget - 1) // budget
        return min(count, 1 << (max(1, required) - 1).bit_length())

    def domain_tape(self, groups):
        """Choose reduced per-node convolution outputs to keep for one domain."""

        tape = [None] * len(groups)
        if self.recompute_domains or not self.plan_domains or not self.first.is_cuda:
            return tape
        stride = self.first.element_size()
        peak = self.domain_state_bytes([len(nodes) for nodes in groups])
        headroom = available_bytes(self.first.device)
        budget = max(0, int(0.75 * headroom) - peak - (2 << 30))
        for i in reversed(range(len(groups))):
            width = self.rep.interactions[i].linear_down.irreps_out.dim
            size = len(groups[i]) * (width + 1) * stride
            if size <= budget:
                # Keep the actual tile outputs, without an extra dense copy.
                tape[i] = []
                budget -= size
        if any(x is not None for x in tape) and not self.message_transposes:
            self.message_transposes = [
                MessageTranspose(i.linear_down, i.rejector.irreps_out)
                for i in self.rep.interactions
            ]
        return tape

    def domain_tile(self, groups, tape, max_degree, available):
        """Select a receiver block width for one domain's forward and reverse passes."""
        sizes = [len(g) for g in groups]
        retained = (
            sum(
                n * (inter.linear_down.irreps_out.dim + 1)
                for n, keep, inter in zip(
                    sizes, tape, self.rep.interactions, strict=True
                )
                if keep is not None
            )
            * self.first.element_size()
        )
        # Reserve live node states, the chosen tape and allocator headroom before
        # budgeting the local edge workspace against the largest receiver degree.
        budget = (
            3 * available // 4 - self.domain_state_bytes(sizes) - retained - (2 << 30)
        )
        limit = min(
            self.domain_tile_limit,
            max(sizes),
            budget // ((max(1, max_degree) << 12) * self.first.element_size()),
        )
        return 1 << (max(1024, limit).bit_length() - 1)
