################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Ordered contractions with shared angular maps and independent weights."""

import math
from collections import defaultdict
from itertools import accumulate

import torch
from e3nn import o3

from equivariantx.o3.generalized import CouplingBlock, spherical_rows
from equivariantx.utils.metadata import numeric_rows


class OrderedContraction(torch.nn.Module):
    """Evaluate ordered MACE paths through the requested correlation.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Angular representations, each with unit multiplicity.
    channels : int
        Number of independent feature channels.
    backend : {"torch", "cuda"}
        Execution backend. Path order and component normalization match
        the ordered MACE contraction.

    correlation : {2, 3}, optional
        Maximum product degree. Defaults to three.

    Examples
    --------
    >>> layer = OrderedContraction("0e", "0e", 2, backend="torch")
    >>> x = torch.ones(1, 1, 2)
    >>> layer((x, x, x), torch.ones(1, 3, 2)).tolist()
    [[[3.0, 3.0]]]
    """

    def __init__(self, irreps_in, irreps_out, channels, backend="cuda", correlation=3):
        super().__init__()
        if correlation not in (2, 3):
            raise ValueError("Ordered contraction supports correlation 2 or 3")
        self.correlation = correlation
        inputs, outputs = o3.Irreps(irreps_in), o3.Irreps(irreps_out)
        offsets = tuple(accumulate((ir.dim for _, ir in inputs), initial=0))
        out_offsets = tuple(accumulate((ir.dim for _, ir in outputs), initial=0))
        paths = sorted(
            [
                (ir, i, j)
                for i, (_, a) in enumerate(inputs)
                for j, (_, b) in enumerate(inputs)
                for ir in a * b
                if correlation == 3 or ir in outputs
            ],
            key=lambda p: p[0],
        )
        mid_offsets = tuple(accumulate((ir.dim for ir, _, _ in paths), initial=0))
        first = [{} for _ in range(mid_offsets[-1])]
        for m, (out, i, j) in enumerate(paths):
            for a, b, c, v in spherical_rows(inputs[i].ir.l, inputs[j].ir.l, out.l):
                first[mid_offsets[m] + c][(offsets[i] + a, offsets[j] + b)] = (
                    v * math.sqrt(out.dim)
                )
        groups = defaultdict(list)
        path = 0
        for k, (_, out) in enumerate(outputs):
            if correlation == 3:
                for m, (mid, _, _) in enumerate(paths):
                    for j, (_, right) in enumerate(inputs):
                        if out in mid * right:
                            groups[k, mid, j].append((mid_offsets[m], path))
                            path += 1
            for m, (mid, _, _) in enumerate(paths):
                if mid == out:
                    groups[k, mid, -1].append((mid_offsets[m], path))
                    path += 1
            for i, (_, ir) in enumerate(inputs):
                if ir == out:
                    groups[k, ir, -1].append((mid_offsets[-1] + offsets[i], path))
                    path += 1
        aggregate, final = [], [{} for _ in range(out_offsets[-1])]
        for (k, mid, j), entries in groups.items():
            start = len(aggregate)
            for c in range(mid.dim):
                aggregate.append({(m + c, w): 1.0 for m, w in entries})
            out = outputs[k].ir
            if j == -1:
                for c in range(mid.dim):
                    final[out_offsets[k] + c][(start + c, offsets[-1])] = 1.0
            else:
                for a, b, c, v in spherical_rows(mid.l, inputs[j].ir.l, out.l):
                    final[out_offsets[k] + c][(start + a, offsets[j] + b)] = (
                        v * math.sqrt(out.dim)
                    )
        self.first = CouplingBlock(first, (offsets[-1], offsets[-1]), 0, backend, False)
        self.aggregate = CouplingBlock(
            aggregate, (mid_offsets[-1] + offsets[-1], path), 0, backend, False
        )
        if correlation == 3:
            self.final = CouplingBlock(
                final, (len(aggregate), offsets[-1] + 1), 0, backend, False
            )
        self.channels, self.backend = channels, backend
        self.metadata = tuple(
            numeric_rows(channels, op.sizes, op.angular_rows()) for op in self.blocks()
        )

    def blocks(self):
        return (self.first, self.aggregate) + (
            (self.final,) if self.correlation == 3 else ()
        )

    def apply_block(self, index, inputs):
        op = self.blocks()[index]
        if self.backend == "torch":
            return op(inputs)
        from .recursive_kernel import recursive_product

        program = repr((((0, 1, 2), 2, 0, 0),))
        values = [v.flatten(1) for v in inputs]
        values.append(values[0].new_empty((0, op.width * self.channels)))
        return recursive_product(self.metadata[index], program, values)[0].unflatten(
            -1, (op.width, self.channels)
        )

    def forward(self, factors, weight):
        """Contract ``correlation`` factors with ``(N, paths, C)`` weights."""
        hidden = self.apply_block(0, factors[:2])
        left = torch.cat((hidden, factors[0]), dim=1)
        aggregate = self.apply_block(1, [left, weight])
        if self.correlation == 2:
            return aggregate
        right = torch.cat((factors[2], torch.ones_like(factors[2][:, :1])), dim=1)
        return self.apply_block(2, [aggregate, right])
