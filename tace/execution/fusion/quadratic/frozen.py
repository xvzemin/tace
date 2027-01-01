################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Frozen radial-tangent representation for TACE-L."""

import torch

from equivariantx import o3
from equivariantx.utils.metadata import compact_metadata
from tace.models.linear import e3nnLinear, linear_weights

from ...released.tace_l import TaceLRepresentation
from ..channel_matrix import project_down, supports_matrix
from ..common import FrozenTensors
from .angular import edge_attributes
from .element_grouped import grouping
from .projection import project
from .radial import prepare_radial
from .radial_rows import FrozenRows, row_plan, row_project, segment_rows
from .tangent import embedding, message, stream_message


@torch.no_grad()
def fold_product(product):
    """Compose the frozen output projection with both element coefficient maps."""
    linear = product.linear
    first, second = product.coefs
    if (
        type(linear) is not e3nnLinear
        or linear.irreps_in != linear.irreps_out
        or any(coef.irreps_out != linear.irreps_in for coef in product.coefs)
        or any(hasattr(coef, "sigma_reparam") for coef in product.coefs)
        or len(linear.instructions) != len(linear.irreps_in)
        or any(p.i_in != i or p.i_out != i for i, p in enumerate(linear.instructions))
        or not first.scalar_prefix
        or not second.scalar_prefix
        or linear.bias is None
        or len(linear._0e_slices) != 1
    ):
        return
    maps = [
        weight.double() * path.path_weight
        for path, weight in zip(
            linear.instructions, linear_weights(linear), strict=True
        )
    ]
    bias = (first.bias.double() + second.bias.double()).view(first.num_elements, -1)
    bias = bias @ maps[0] + linear.bias.double()
    # The compact and receiver exports may still hold the original parameters.
    for coef in product.coefs:
        coef.weight = torch.nn.ParameterList(
            torch.nn.Parameter((weight.double() @ maps[path.i_out]).to(weight), False)
            for path, weight in zip(
                coef.instructions, linear_weights(coef), strict=True
            )
        )
    first.bias = torch.nn.Parameter(bias.flatten().to(first.bias), False)
    second.bias = None
    second.set_element_maps(o3, biases=False)
    second.scalar_prefix = False
    product.linear = torch.nn.Identity()


class RadialTangentRepresentation(FrozenRows, TaceLRepresentation):
    projection_edge_limit = 0
    stream_heads = False

    def prepare_force_tables(self):
        from .element import TaceLElementLinear

        for module in tuple(self.modules()):
            if isinstance(module, TaceLElementLinear):
                module.prepare_force_tables()

    @torch.no_grad()
    def prepare_tables(self):
        """Freeze the species lift, radial heads and Product projections."""
        for product in self.products:
            fold_product(product)
        self.register_buffer(
            "species_lift",
            self.interactions[0]
            .linear_up(self.node_embedding.element.weight)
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
        compact = "_bounded" in data
        reuse_projection = (
            not compact
            and self.projection_edge_limit
            and (not self.stream_heads or length.shape[0] <= self.projection_edge_limit)
        )
        if length.dtype != torch.float64:
            raise ValueError("Radial-tangent TACE-L requires FP64 edge geometry.")
        rows = None if compact else self.fixed_rows
        if (
            not compact
            and rows is None
            and self.group_radial_rows
            and self.projection_edge_limit
            and (
                reuse_projection
                or (not graph.lmp and length.size(0) <= 2 * self.projection_edge_limit)
            )
        ):
            if not graph.lmp:
                rows = self.balanced_rows(index, types.size(0))
            if graph.lmp:
                rows = list(
                    row_plan(length.detach(), st, tt, self.projection_edge_limit)
                )
            elif rows is None:
                rows = list(
                    segment_rows(
                        length.detach(),
                        st,
                        tt,
                        src,
                        dst,
                        types.size(0),
                        self.projection_edge_limit,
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
        species = None if compact or graph.lmp else self.species_order(types)
        for i, (inter, product) in enumerate(zip(self.interactions, self.products)):
            residual = None
            if i:
                residual = inter.resnetBB(x, local_types, groups)
                x = inter.linear_up(x)
                x = inter.handle_lammps(x, graph.lmp_data, graph.lmp_natoms, i)
            conv = inter.rejector
            matrix = supports_matrix(inter, x, rows[1:] if rows is not None else None)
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
            if rows is not None and (i or not graph.lmp):
                z, d = row_project(*operands, self.projection_edge_limit, rows, matrix)[
                    :2
                ]
            elif i and reuse_projection:
                z, d = project(*operands, self.projection_edge_limit)[:2]
            else:
                z, d = (
                    stream_message
                    if compact or (self.stream_heads and not reuse_projection)
                    else message
                )(*operands)
            norm = inter.scatter_norm
            total = d.new_zeros((local_types.shape[0], 1)).index_add(0, dst, d)
            x = project_down(inter, z, matrix) / (
                total[:local] * norm.beta + norm.alpha
            )
            x = inter.linear_nonlinearity(inter.nonlinearity(x))
            x = product(x, local_types, residual, data["batch"], groups, species)
            descriptors.append(x)
        return {
            "descriptors": descriptors,
            "magnetic_radial_basis": None,
        }
