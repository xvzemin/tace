"""Frozen radial-tangent representation for TACE-OAM-L."""

import torch

from equivariantx.utils.metadata import compact_metadata

from ..common import FrozenTensors
from .angular import edge_attributes
from .element_grouped import grouping
from .model import _OAMLRepresentation
from .projection import project
from .radial import prepare_radial
from .radial_rows import row_plan, row_project, segment_rows, topology_rows
from .tangent import embedding, message, stream_message


class RadialTangentRepresentation(_OAMLRepresentation):
    saved_edge_limit = 0
    stream_heads = False
    group_radial_rows = False
    fixed_rows = None

    def bind_topology(self, data):
        """Prepare a frozen edge order for a position and lattice replay."""
        if self.group_radial_rows:
            self.fixed_rows = topology_rows(
                data["edge_index"],
                data["edge_shifts"],
                data["node_type"],
                self.saved_edge_limit,
            )

    @torch.no_grad()
    def prepare_tables(self):
        """Freeze the initial species lift and both element-conditioned radial heads."""
        self.register_buffer(
            "species_lift",
            self.interactions[0]
            .linear_up(self.node_embedding.embedding.weight)
            .detach()
            .contiguous(),
            persistent=False,
        )
        for inter, update in zip(self.interactions, self.edge_updates, strict=True):
            p = prepare_radial(inter, update)
            inter.radial_pack = FrozenTensors(p[:10])
            inter.radial_eps = p.info_eps, p.density_eps

    def forward(self, data, graph):
        types, index = graph.node_type, data["edge_index"]
        local = graph.lmp_natoms[0] if graph.lmp else None
        local_types = types[:local]
        groups = grouping(local_types, self.num_elements)
        src, dst = index.long().contiguous()
        st, tt = types[src].contiguous(), types[dst].contiguous()
        length = graph.edge_length
        reuse_projection = self.saved_edge_limit and (
            not self.stream_heads or length.shape[0] <= self.saved_edge_limit
        )
        if length.dtype != torch.float64:
            raise ValueError("Radial-tangent OAM-L requires FP64 edge geometry.")
        rows = self.fixed_rows
        if (
            rows is None
            and self.group_radial_rows
            and self.saved_edge_limit
            and (
                reuse_projection
                or (not graph.lmp and length.size(0) <= 2 * self.saved_edge_limit)
            )
        ):
            if graph.lmp:
                rows = list(row_plan(length.detach(), st, tt, self.saved_edge_limit))
            else:
                rows = list(
                    segment_rows(
                        length.detach(),
                        st,
                        tt,
                        src,
                        dst,
                        types.size(0),
                        self.saved_edge_limit,
                    )
                )
        basis = self.radial_basis.radial_fn
        feats, fdot = embedding(
            length.detach(),
            basis.bessel_weights,
            basis.prefactor,
            self.frozen_embedding,
            self.edge_embedding.act1.acts[0].cst,
        )
        cutoff = self.radial_basis.cutoff_fn(length)
        attrs = edge_attributes(graph.edge_vector, length, cutoff, self.model_dtype)
        x = torch.nn.functional.embedding(types, self.species_lift)
        descriptors = []
        for i, (inter, product) in enumerate(zip(self.interactions, self.products)):
            residual = None
            if i:
                residual = inter.resnetBB(x, local_types, groups)
                x = inter.linear_up(x)
                x = inter.handle_lammps(x, graph.lmp_data, graph.lmp_natoms, i)
            conv = inter.rejector
            inp = conv.reshape_in(x)
            dummy = x.new_empty(1).expand(local_types.shape[0], conv.eqx_tp.output_dim)
            operands = (
                inp.contiguous(),
                attrs.contiguous(),
                length,
                feats,
                fdot,
                st,
                tt,
                src,
                dst,
                dummy,
                list(inter.radial_pack()),
                *inter.radial_eps,
                compact_metadata(conv.eqx_tp.kernel_metadata),
            )
            if i and rows is not None:
                z, d = row_project(*operands, self.saved_edge_limit, rows)[:2]
            elif i and reuse_projection:
                z, d = project(*operands, self.saved_edge_limit)[:2]
            else:
                z, d = (
                    stream_message
                    if self.stream_heads and not reuse_projection
                    else message
                )(*operands)
            norm = inter.scatter_norm
            total = d.new_zeros((local_types.shape[0], 1)).index_add(0, dst, d)
            x = inter.linear_down(conv.reshape_out(z)) / (
                total[:local] * norm.beta + norm.alpha
            )
            x = inter.linear_nonlinearity(inter.nonlinearity(x))
            x = product(x, local_types, residual, data["batch"], groups)
            descriptors.append(x)
        return {
            "descriptors": descriptors,
            "uie_feats": None,
            "noise_mask_tensor": None,
            "dens_batch_mask_tensor": None,
            "magnetic_radial_basis": None,
        }
