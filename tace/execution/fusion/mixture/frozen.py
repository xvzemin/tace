################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Frozen product and radial-tangent representations for TACE-7M."""

import torch

from equivariantx.utils.metadata import compact_metadata
from tace.models.spherical.tece_rra import BilinearACE

from ...released.tace_7m import SevenRepresentation
from ..channel_matrix import (
    joint_product,
    matrix_enabled,
    project_down,
    supports_matrix,
)
from ..quadratic.radial_rows import FrozenRows
from .product import angular, angular_plan, matrix_blocks
from .radial_batch import batch_radial
from .reciprocal import reciprocal_heads, reciprocal_projection
from .tangent import distance_inputs, encoded, pack, projected, tangent_message


class FrozenBilinearProduct(BilinearACE):
    """Apply the gated 7M channel-wise product and its frozen output matrices."""

    @torch.no_grad()
    def prepare(self):
        a, b = self.coefs
        left, right, output = map(matrix_blocks, (a, b, self.linear))
        bias = a.bias.double() + b.bias.double()
        self.blocks = []
        self.angular_plan = angular_plan(self.aces[0].tp)
        self.angular_dim = self.aces[0].tp.irreps_out.dim
        for i, (co, ir) in enumerate(self.irreps_out):
            j, w = output[i]
            ia, u = left[j]
            ib, v = right[j]
            dtype = self.linear.bias.dtype
            self.register_buffer(f"matrix{i}", (torch.cat((u, v)) @ w).to(dtype))
            if ir.is_scalar():
                self.register_buffer(
                    "merged_bias", (bias @ w + self.linear.bias).to(dtype)
                )
            self.blocks.append(
                (
                    a.irreps_in.slices()[ia].start,
                    b.irreps_in.slices()[ib].start,
                    u.size(0),
                    v.size(0),
                    co,
                    ir.dim,
                    ir.is_scalar(),
                )
            )
        self.matrix_blocks = tuple(
            (s, t, a, b, d) for s, t, a, b, _, d, _ in self.blocks
        )

    def forward(self, node_feats, node_type, sc, batch):
        x, base, gates = self._linear_up_features(node_feats)
        if matrix_enabled(x) and 32 <= len(x) <= 4096:
            weights = tuple(
                getattr(self, f"matrix{i}") for i in range(len(self.blocks))
            )
            output = joint_product(
                x,
                base,
                gates,
                self.angular_plan,
                self.matrix_blocks,
                weights,
                self.merged_bias,
            )
            return self.merge(output, sc)
        y = angular(x, base, gates, self.angular_plan, self.angular_dim)
        n = x.shape[0]
        blocks = []
        for i, (s, t, a, b, out, d, scalar) in enumerate(self.blocks):
            inputs = (
                torch.cat(
                    (
                        x.narrow(1, s, a * d).reshape(n, a, d),
                        y.narrow(1, t, b * d).reshape(n, b, d),
                    ),
                    1,
                )
                .transpose(1, 2)
                .reshape(n * d, a + b)
            )
            w = getattr(self, f"matrix{i}")
            z = torch.addmm(self.merged_bias, inputs, w) if scalar else inputs @ w
            blocks.append(z.reshape(n, d, out).transpose(1, 2).reshape(n, out * d))
        result = torch.cat(blocks, 1)
        return self.merge(result, sc)


class SevenDistanceTangent(SevenRepresentation):
    """Evaluate frozen 7M interactions and their first coordinate derivatives."""

    save_hidden = False

    def edge_geometry(self, vector, length, types, index):
        if length.dtype != torch.float64 or self.model_dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                "The frozen 7M distance tangent requires FP64 geometry and FP32/FP64 weights."
            )
        feat, dt = distance_inputs(self, length, getattr(self, "distance_matrix", None))
        cutoff = self.radial_basis.cutoff_fn(length).to(self.model_dtype)
        attrs = self.o3_angular_basis(vector / length.clamp_min(1e-12)).to(
            self.model_dtype
        )
        return attrs * cutoff, length, feat, dt, cutoff

    def edge_message(self, inter, edge, features, geometry, index, n, src, dst):
        return tangent_message(
            inter, edge, features, *geometry, index, n, src, dst, self.save_hidden
        )


class BatchedSeven(FrozenRows, SevenDistanceTangent):
    """Evaluate all five frozen radial heads together before message passing."""

    min_radial_edges = 98_304
    save_projection = False
    reciprocal = False
    projection_edge_limit = None

    def prepare(self):
        for layer in self.products:
            layer.__class__ = FrozenBilinearProduct
            layer.prepare()

    def radial_parameters(self):
        pars = [pack(i, e) for i, e in zip(self.interactions, self.edge_updates)]
        return [
            torch.cat([v[0] for v in pars], 1).contiguous(),
            *(torch.stack([v[i] for v in pars]).contiguous() for i in range(1, 12)),
        ]

    def edge_geometry(self, vector, length, types, index):
        y, r, f, dt, cut = super().edge_geometry(vector, length, types, index)
        p = (
            self.radial_pack()
            if hasattr(self, "radial_pack")
            else self.radial_parameters()
        )
        layer = self.interactions[0].edge_info.mlp
        if self.reciprocal:
            h, d, dh, dd, inverse = reciprocal_heads(
                f, dt, index[0], index[1], types, p, layer[1].eps, layer[4].eps
            )
            return y, r, h, d, dh, dd, cut, (inverse,)
        from ...memory import memory_first

        rows = (
            None
            if not torch.compiler.is_compiling() and memory_first()
            else self.radial_rows(r, types, index)
        )
        if rows is not None:
            return grouped_radial(self, y, r, f, dt, cut, types, index, rows, p)
        h, d, dh, dd = radial_values(self, f, dt, types, index, p)
        return y, r, h, d, dh, dd, cut, None

    def edge_message(self, inter, edge, features, geometry, index, n, src, dst):
        from ...memory import memory_first

        save = (
            self.save_projection
            and (torch.compiler.is_compiling() or not memory_first())
            and (
                self.projection_edge_limit is None
                or index.size(1) <= self.projection_edge_limit
            )
        )
        return projected_message(
            inter, features, geometry, index, n, inter.layer, inter.layer, save
        )


def radial_values(rep, f, dt, types, index, params):
    layer = rep.interactions[0].edge_info.mlp
    return batch_radial(
        f,
        dt,
        types[index[0]].long(),
        types[index[1]].long(),
        params,
        layer[1].eps,
        layer[4].eps,
    )


def grouped_radial(rep, y, r, f, dt, cut, types, index, rows, params):
    reps, inverse = rows[:2]
    if reps is inverse:
        values = radial_values(rep, f, dt, types, index, params)
        # One radial row per edge. No gather or inverse map is needed.
        return y, r, *values, cut, (None, *rows[2:])
    h, d, dh, dd = radial_values(
        rep,
        f[reps],
        dt[reps],
        types,
        index[:, reps],
        params,
    )
    return (
        y,
        r,
        h,
        d.index_select(1, inverse),
        dh,
        dd.index_select(1, inverse),
        cut,
        rows[1:],
    )


def projected_message(inter, features, geometry, index, n, i, j, save=True):
    y, r, h, d, dh, dd, cut, rows = geometry
    d = d[j] + (r - r.detach()).to(d.dtype) * dd[j]
    c = inter.rejector
    x = c.reshape_in(features).contiguous()
    w = inter.edge_info.mlp[-1]
    weight = w.get_weight().contiguous()
    bias = w.bias.contiguous()
    args = (
        x,
        y.contiguous(),
        r,
        h[i],
        dh[i],
        index[0].long().contiguous(),
        index[1].long().contiguous(),
        x.new_empty(1).expand(n, c.eqx_tp.output_dim),
        weight,
        bias,
        compact_metadata(c.eqx_tp.kernel_metadata),
    )
    matrix = supports_matrix(inter, x, rows)
    if rows is not None and len(rows) == 1:
        z = reciprocal_projection(*args[:-1], rows[0], args[-1])[0]
    elif rows is not None:
        # Segment plans already bound the number of distinct radial rows.
        coeff = torch.addmm(bias, h[i], weight) if save else None
        z = encoded(*args, *rows, matrix, coeff)
    else:
        z = projected(*args)[0] if save else encoded(*args)
    norm = inter.scatter_norm
    denom = d.new_zeros((n, 1)).index_add_(0, index[1], d * cut)
    return project_down(inter, z, matrix) / (norm.alpha + norm.beta * denom)
