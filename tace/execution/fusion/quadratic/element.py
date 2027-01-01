################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Species coefficient maps for the released TACE-L architecture."""

import torch

from equivariantx.nn.linear import flat_weights
from equivariantx.ops.common.linear import contract
from tace.models.linear import e3nnElementLinear, linear_weights


def _map(metadata, output_width, x, table, types, rows=None, owners=None):
    if rows is not None and not torch._C._are_functorch_transforms_active():
        from .element_grouped import grouped

        return grouped(metadata, x, table, types, rows, owners)
    table = table.unsqueeze(1)  # EQX coefficient ABI: [species, experts=1, weights]
    empty = x.new_empty((0, output_width))
    if torch._C._are_functorch_transforms_active():
        return contract(metadata, 2, types, x, table, empty, indexed=True)
    # Bind the native contraction even for tiny symbolic tracing examples.
    # The generic inliner would otherwise emit per-atom expanded matrices.
    return torch.ops.eqx.element_linear(metadata, 2, types, x, table, empty)


def transpose_table(table, blocks):
    return torch.cat(
        [
            table[:, offset : offset + ci * co]
            .reshape(table.shape[0], ci, co)
            .transpose(1, 2)
            .reshape(table.shape[0], co * ci)
            for offset, ci, co in blocks
        ],
        dim=-1,
    )


def frozen_plan(linear):
    rev = tuple(
        (sy, sw, sx, co, ci, dim, scale)
        for sx, sw, sy, ci, co, dim, scale in linear.paths
    )
    return (
        linear.metadata,
        repr(
            (
                linear.output_dim,
                linear.input_dim,
                linear.weight_numel,
                1,
                rev,
                linear.layout,
            )
        ),
        linear.input_dim,
        linear.output_dim,
        tuple((sw, ci, co) for _, sw, _, ci, co, _, _ in linear.paths),
    )


class FrozenMap(torch.autograd.Function):
    """Apply the transposed per-species matrix as a coalesced forward GEMV.

    Unlike a training VJP, the input-only transpose need not retain any primal
    feature. This matters in TACE-L: quadratic features have 16k columns.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x, table, types, plan, rows, owners, transpose):
        forward, _, _, dout, _ = plan
        return _map(forward, dout, x, table, types, rows, owners)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, table, types, ctx.plan, rows, owners, transpose = inputs
        ctx.save_for_backward(table, types, rows, owners, transpose)
        ctx.save_for_forward(table, types)

    @staticmethod
    def backward(ctx, dy):
        table, types, rows, owners, transpose = ctx.saved_tensors
        forward, reverse, din, _, blocks = ctx.plan
        if (
            transpose is None
            and rows is not None
            and not torch.is_grad_enabled()
            and not torch._C._are_functorch_transforms_active()
        ):
            from .element_grouped import grouped

            dx = grouped(forward, dy, table, types, rows, owners, transpose=True)
            return dx, None, None, None, None, None, None
        if transpose is None:
            transpose = transpose_table(table, blocks)
        if torch.is_grad_enabled():
            rows = owners = None  # use the recursive EQX derivative rule
        return (
            _map(reverse, din, dy, transpose, types, rows, owners),
            None,
            None,
            None,
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, dx, dtable, dtypes, dplan, drows, downers, dtranspose):
        table, types = ctx.saved_tensors
        forward, _, _, dout, _ = ctx.plan
        return _map(forward, dout, dx, table, types)


class TaceLElementLinear(e3nnElementLinear):
    @torch.no_grad()
    def prepare_force_tables(self):
        """Pack forward and transposed channel matrices for a frozen force export."""
        from ..common import FrozenTensors

        weight = flat_weights(linear_weights(self), self.weight_shapes, self.weight[0])
        self.force_tables = FrozenTensors(
            (weight, transpose_table(weight, self.frozen_plan[-1]))
        )

    def prepare_plan(self):
        linear = self.eqx_linear
        self.scalar_prefix = (
            self.bias is not None
            and bool(self._0e_slices)
            and (self._0e_slices[-1].stop == self.bias.numel() // self.num_elements)
        )
        self.frozen_plan = frozen_plan(linear)

    def forward(self, x, node_type, groups=None):
        trainable = any(weight.requires_grad for weight in self.weight)
        if not x.is_cuda or trainable:
            return super().forward(x, node_type)
        rows, owners = (None, None) if groups is None else groups
        weight, transpose = (
            self.force_tables()
            if hasattr(self, "force_tables")
            else (flat_weights(linear_weights(self), self.weight_shapes, x), None)
        )
        out = FrozenMap.apply(
            x, weight, node_type, self.frozen_plan, rows, owners, transpose
        )
        if self.bias is not None:
            bias = self.bias.reshape(self.num_elements, -1)[node_type]
            out = out + bias.index_select(-1, self._bias_index) * self._bias_mask
        return out
