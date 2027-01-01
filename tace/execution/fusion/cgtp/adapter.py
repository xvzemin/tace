################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Compilation of padded CGTP training batches."""

import torch

from tace.execution.compile.wrapper import CompileTensorModel


class CgtpCompileAdapter(CompileTensorModel):
    """Keep the capacity of reciprocal radial rows stable across captures."""

    shape_padding = False

    def __init__(self, readout_fn):
        from . import registration  # noqa: F401

        super().__init__(readout_fn)
        # Overlapping reductions pins the packed product inputs until the
        # edge kernel completes. Avoid it when product matrices dominate.
        rep = readout_fn.representation
        self.parallel_matrices = not rep.stream_radial and all(
            p.num_hidden_channel < 4 * i.num_hidden_channel
            for i, p in zip(rep.interactions, rep.products)
        )

    def prepare_property_data(self, data):
        """Keep reciprocal-row capacities stable between padded training captures."""
        data = super().prepare_property_data(data)
        rows = data.get("edge_pair_rows")
        if (
            self.training
            and getattr(self.readout_fn, "oam_xl_padded_batches", False)
            and rows is not None
            and rows.numel()
        ):
            # Bind reciprocal capacity to the edge bucket. The margin covers
            # the unpaired dummy atoms; directed graphs retain all their rows.
            capacity = max(
                data["edge_index"].shape[1] // 2 + 128,
                (rows.numel() + 127) // 128 * 128,
            )
            extra = capacity - rows.numel()
            if extra:
                data["edge_pair_rows"] = torch.cat((rows, rows.new_zeros(extra)))
        return data
