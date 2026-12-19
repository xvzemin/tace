################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import NamedTuple

import torch

from equivariantx.o3 import SolidHarmonicConv
from tace.utils.env import eqx_backend
from tace.utils.precision import DATA_DTYPE, torch_default_dtype


class SolidGeometry(NamedTuple):
    source_nodes: torch.Tensor
    source_index: torch.Tensor
    source_solid: torch.Tensor
    target_solid: torch.Tensor
    distance: torch.Tensor


def solid_geometry(data, graph, harmonics):
    """Expand the two ends of each bond about a common local origin."""
    source, target = data["edge_index"]
    vector = graph.edge_vector
    count = graph.lmp_natoms[0]
    # Limit cancellation in the addition theorem by bounding the target
    # offset by the shortest incident bond. Origins carry no derivatives.
    shortest = vector.new_full((count, 1), torch.inf).scatter_reduce(
        0, target[:, None], graph.edge_length.detach(), "amin"
    )
    width = torch.exp2(shortest.clamp(1e-12, 4.0).log2().ceil())
    if graph.lmp:
        # A pair-only interface has no global positions or image labels.
        offset = vector.new_zeros((count, 3)).scatter_reduce(
            0, target[:, None].expand_as(vector), vector.detach(), "mean"
        )
        target_vector = offset.clamp(-width / 2, width / 2)
    else:
        positions = data["positions"]
        origin = (positions.detach() / width).round() * width
        target_vector = positions - origin

    if graph.lmp or graph.edge_derivatives:
        # Independent edge derivatives require distinct image coordinates.
        source_nodes = source
        source_index = torch.arange(source.size(0), device=source.device)
        source_vector = vector - target_vector[target]
    else:
        # For fixed (sender, image, origin), r_ij - (r_i - origin) is
        # independent of the receiver, including under homogeneous strain.
        keys = torch.cat((source[:, None], data["edge_shifts"], origin[target]), dim=1)
        images, source_index = torch.unique(keys, dim=0, return_inverse=True)
        rows = source.new_empty(images.size(0)).scatter_reduce(
            0,
            source_index,
            torch.arange(source.size(0), device=source.device),
            "amin",
            include_self=False,
        )
        source_nodes = source[rows]
        source_vector = vector[rows] - target_vector[target[rows]]
    return SolidGeometry(
        source_nodes,
        source_index,
        harmonics(source_vector),
        harmonics(target_vector),
        graph.edge_length,
    )


class Wigner6jConv(SolidHarmonicConv):
    """Apply the CGTP path weights to solid-harmonic node products."""

    geometry_precision = True

    def __init__(self, irreps_in, irreps_out, lmax, instructions, *, cartesian=False):
        with torch_default_dtype(DATA_DTYPE):
            super().__init__(
                irreps_in,
                irreps_out,
                lmax,
                instructions,
                backend=eqx_backend("conv"),
                cartesian=cartesian,
            )

    def forward(self, node_feats, geometry, weights, edge_index):
        messages = super().forward(
            node_feats.index_select(0, geometry.source_nodes).to(DATA_DTYPE),
            geometry.source_solid,
            geometry.target_solid,
            weights,
            geometry.distance,
            (geometry.source_index, edge_index[1]),
        )
        return messages.to(node_feats.dtype)
