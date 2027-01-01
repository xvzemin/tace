################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Joint first projection of the eight TECE radial networks."""

import torch
from torch.nn import functional as F

from equivariantx.utils.autograd import forward_ad_active
from tace.execution.fusion.matching import plain_element_lookups
from tace.execution.fusion.quadratic.radial_rows import FrozenRows
from tace.execution.released.tace_7m import (
    apply_radial_heads,
    message,
    project_radial_heads,
    radial_activations,
    radial_parameters,
    update_node,
)
from tace.models.lammps import AOTI_LAMMPS_GHOST_EXCHANGE
from tace.models.spherical.representation import NodeRepresentation


class RRARepresentation(FrozenRows, NodeRepresentation):
    """Project the alternating CG and rotary radial heads in one matrix product."""

    @staticmethod
    def supports(rep):
        if not plain_element_lookups(rep):
            return False
        return not rep.radial_basis.apply_cutoff and all(
            inter.edge_info.dims[:3] == [192, 64, 64]
            and len(inter.edge_info.mlp) == 7
            and inter.edge_info.mlp[0].bias is not None
            and all(
                hasattr(inter, key) == bool(i)
                for key in ("resnetAB", "resnetBA", "norm1", "norm2")
            )
            and (
                (i % 2 and type(inter.scatter_norm).__name__ == "IdentityScatterNorm")
                or (
                    type(inter.scatter_norm).__name__ == "DensityScatterNorm"
                    and inter.scatter_norm.edge_density.dims == [192, 64, 1]
                    and inter.scatter_norm.edge_density.mlp[0].bias is not None
                    and hasattr(inter.rejector, "eqx_tp")
                )
            )
            for i, inter in enumerate(rep.interactions)
        )

    def radial_heads(self):
        radial = []
        for i, (inter, update) in enumerate(zip(self.interactions, self.edge_updates)):
            if i % 2:
                first = inter.edge_info.mlp[0]
                w, dst, src = first.get_weight().split(64)
                radial.append(
                    (
                        w,
                        update.source_embedding.weight @ src,
                        update.target_embedding.weight @ dst,
                        first.bias,
                    )
                )
            else:
                radial.append(radial_parameters(inter, update))
        return radial

    def tangent_parameters(self, heads):
        mlps = [inter.edge_info.mlp for inter in self.interactions]
        density = [
            inter.scatter_norm.edge_density.mlp for inter in self.interactions[::2]
        ]
        norms = [
            a
            for i, d in enumerate(density)
            for a in (mlps[2 * i][1], d[1], mlps[2 * i + 1][1])
        ]
        return [
            torch.cat([v[0] for v in heads], 1),
            *(
                torch.stack(
                    [
                        torch.cat((a[j], b[j]), -1)
                        for a, b in zip(heads[::2], heads[1::2])
                    ]
                )
                for j in range(1, 4)
            ),
            torch.cat([a.weight for a in norms]),
            torch.cat([a.bias for a in norms]),
            torch.stack([m[3].get_weight() for m in mlps]),
            torch.stack([m[3].bias for m in mlps]),
            torch.stack([m[4].weight for m in mlps]),
            torch.stack([m[4].bias for m in mlps]),
            torch.stack([d[-1].get_weight() for d in density]),
            torch.stack([d[-1].bias for d in density]),
        ]

    def forward(self, data, graph):
        if (
            (not self.training and not hasattr(self, "radial_pack"))
            or self.model_dtype not in (torch.float32, torch.float64)
            or not graph.edge_vector.is_cuda
            or (graph.lmp and graph.lmp_data is not AOTI_LAMMPS_GHOST_EXCHANGE)
            or forward_ad_active()
            or "edge_pair_rows" in data
        ):
            return super().forward(data, graph)
        index, types = data["edge_index"], graph.node_type
        n = graph.lmp_natoms[0] if graph.lmp else types.shape[0]
        local_types = types[:n] if graph.lmp else types
        basis, cut = self.radial_basis(
            graph.edge_length, types, index, self.atomic_numbers
        )
        basis, cut = basis.to(self.model_dtype), cut.to(self.model_dtype)
        attrs = self.o3_angular_basis(
            graph.edge_vector / graph.edge_length.clamp_min(1e-12)
        ).to(self.model_dtype)
        matrix = self.o2_angular_basis.forward_packed(graph.edge_vector).to(
            self.model_dtype
        )
        angular = attrs * cut
        rows = (
            None
            if graph.lmp or self.training or "_bounded" in data
            else self.radial_rows(graph.edge_length, types, index)
        )
        groups = None
        if rows is not None:
            from ..mixture.frozen import grouped_radial, projected_message
            from ..mixture.tangent import distance_inputs
            from ..quadratic.element_grouped import grouping

            groups = self.species_order(local_types)
            if groups is None:
                groups = grouping(local_types, self.num_elements)
            r = graph.edge_length
            f, dt = distance_inputs(self, r, self.distance_matrix)
            geometry = grouped_radial(
                self,
                angular,
                r,
                f,
                dt,
                cut,
                types,
                index,
                rows,
                self.tangent_pack(),
            )
            heads = geometry[2]
            delta = (r - r.detach()).to(heads.dtype)
        else:
            feat = self.edge_embedding(None, types, basis, index, cut)
            src, dst = types[index[0]], types[index[1]]
            if not self.training:
                heads = apply_radial_heads(
                    feat, self.radial_pack(), src, dst, self.head_widths
                )
            else:
                heads = project_radial_heads(feat, self.radial_heads(), src, dst)
        features = F.embedding(
            types, self.interactions[0].linear_up(self.node_embedding.element.weight)
        )
        x = None
        descriptors = []
        # Use the tiled adjoint for symbolic export and for at least one full edge tile.
        from .force import EDGE_TILE

        edges = index.shape[1]
        compact = "_bounded" in data
        streamed = not isinstance(edges, int) or edges >= EDGE_TILE
        for i, (inter, product, h) in enumerate(
            zip(self.interactions, self.products, heads)
        ):
            if i:
                features = inter.linear_up(inter.norm1(x))
                if graph.lmp:
                    features = inter.handle_lammps(
                        features, graph.lmp_data, graph.lmp_natoms, i
                    )
            if i % 2:
                layers = inter.edge_info.mlp
                if rows is not None and rows[0] is rows[1]:
                    h = h + delta * geometry[4][i]
                elif rows is not None:
                    h = h.index_select(0, rows[1]) + delta * geometry[4][
                        i
                    ].index_select(0, rows[1])
                else:
                    for j in range(1, len(layers) - 1):
                        h = layers[j](h)
            if i % 2 and (
                compact
                or (streamed and getattr(inter.rejector, "save_force_primals", False))
            ):
                from .interaction import stream

                msg = stream(
                    inter.rejector,
                    features,
                    h,
                    layers[-1].get_weight(),
                    layers[-1].bias,
                    index,
                    cut,
                    matrix,
                    matrix,
                    basis,
                    retain=not compact,
                )
                msg = inter.linear_down(msg[:n] if graph.lmp else msg)
            elif i % 2:
                h = layers[-1](h)
                msg = inter._compute_messages(
                    features,
                    types,
                    basis,
                    None,
                    attrs,
                    index,
                    cut,
                    matrix,
                    matrix,
                    graph=graph,
                    projected_weights=h,
                )
                msg = inter.linear_down(msg[:n] if graph.lmp else msg)
            elif rows is not None:
                # Spend the retained-activation budget on the wider rotary branch.
                msg = projected_message(
                    inter, features, geometry, index, n, i, i // 2, save=False
                )
            else:
                hidden, den = radial_activations(inter, h)
                msg = message(inter, features, angular, hidden, den, cut, index, n)
            x = update_node(inter, product, msg, x, local_types, data["batch"], groups)
            if i == len(self.interactions) - 1 and hasattr(self, "final_norm"):
                x = self.final_norm(x)
            descriptors.append(x)
        return dict(
            descriptors=descriptors,
            magnetic_radial_basis=None,
        )
