################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from bisect import bisect_left

import torch
from e3nn import o3

from ..linear import torchLinear
from .base import NodeEmbedding


class LinearNodeEmbedding(NodeEmbedding):
    """Look up scalar node features by element index.

    Parameters
    ----------
    num_elements : int
        Number of elements in the vocabulary.
    num_channel : int
        Number of scalar channels per node.
    """

    def _setup(self) -> None:
        self.embedding = torch.nn.Embedding(self.num_elements, self.num_channel)
        self.irreps_out = o3.Irreps(f"{self.num_channel}x0e")

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + "embedding.weight"
        legacy = prefix + "elem_emb1."
        weight_key = legacy + "weight"
        if weight_key not in state_dict:
            weight_key += ".0"
        if key not in state_dict and weight_key in state_dict:
            # Preserve the one-hot linear normalization in the lookup table.
            weight = state_dict.pop(weight_key).to(self.embedding.weight)
            weight = weight.reshape(self.num_elements, self.num_channel)
            weight = weight * self.num_elements**-0.5
            state_dict[key] = weight
            for name in ("linear.weight", "linear.bias", "linear.output_mask"):
                state_dict.pop(legacy + name, None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, node_type: torch.Tensor, node_fidelity=None) -> torch.Tensor:
        return self.embedding(node_type)


class WanXiangNodeEmbedding(LinearNodeEmbedding):
    """Sum element and fidelity embeddings with activated periodic-table features.

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic numbers in node-type order, from 1 to 118.
    num_channel : int
        Number of scalar channels per node.
    num_fidelities : int
        Number of energy heads.
    """

    def __init__(
        self, atomic_numbers: list[int], num_channel: int, num_fidelities: int = 1
    ) -> None:
        super().__init__(len(atomic_numbers), num_channel)
        self.fidelity = torch.nn.Embedding(num_fidelities, num_channel)
        self.group = torch.nn.Embedding(32, num_channel)
        self.period = torch.nn.Embedding(7, num_channel)
        self.block = torch.nn.Embedding(4, num_channel)
        self.linear = torchLinear(3 * num_channel, num_channel)

        # Block indices follow s, p, d, f. The 32 columns run s, f, d, p.
        block_by_column = (0,) * 2 + (3,) * 14 + (2,) * 10 + (1,) * 6
        ends = (0, 2, 10, 18, 36, 54, 86, 118)
        groups, periods, blocks = [], [], []
        for z in atomic_numbers:
            if not 1 <= z <= 118:
                raise ValueError(f"Expected an atomic number from 1 to 118, got {z}.")
            period = bisect_left(ends, z)
            column = z - ends[period - 1]
            if column > 2 or z == 2:
                column = 32 - (ends[period] - z)
            groups.append(column - 1)
            periods.append(period - 1)
            # He sits above Ne but has a filled 1s shell.
            blocks.append(0 if z == 2 else block_by_column[column - 1])
        self.register_buffer(
            "group_index", torch.tensor(groups, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "period_index", torch.tensor(periods, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "block_index", torch.tensor(blocks, dtype=torch.long), persistent=False
        )

    def forward(
        self, node_type: torch.Tensor, node_fidelity: torch.Tensor
    ) -> torch.Tensor:
        """Project the periodic table once and look up the features of each node."""
        periodic = torch.cat(
            (
                self.group(self.group_index),
                self.period(self.period_index),
                self.block(self.block_index),
            ),
            dim=-1,
        )
        elements = self.embedding.weight + torch.nn.functional.silu(
            self.linear(periodic)
        )
        return elements.index_select(0, node_type) + self.fidelity(node_fidelity)


NODE_EMBEDDING = {
    "linear": LinearNodeEmbedding,
    "wx": WanXiangNodeEmbedding,
}
