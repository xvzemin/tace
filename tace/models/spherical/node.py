################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from bisect import bisect_left

import torch
from e3nn import o3

from ..linear import e3nnElementLinear
from .base import NodeEmbedding, NodeUpdate


class LinearNodeEmbedding(NodeEmbedding):
    """Look up scalar node features by element index.

    Parameters
    ----------
    num_elements : int
        Number of elements in the vocabulary.
    num_channel : int
        Number of scalar channels per node.

    Examples
    --------
    >>> import torch
    >>> from tace.models.spherical.node import LinearNodeEmbedding
    >>> LinearNodeEmbedding(3, 8)(torch.tensor([0, 2])).shape
    torch.Size([2, 8])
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

    def forward(self, node_type: torch.Tensor) -> torch.Tensor:
        return self.embedding(node_type)


class PeriodicTableNodeEmbedding(LinearNodeEmbedding):
    """Combine element, column, period and orbital block embeddings.
    See https://iupac.org/wp-content/uploads/2021/04/ChemInt_Jan2021_PP.pdf#page=3

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic numbers in node-type order, from 1 to 118.
    num_channel : int
        Number of scalar channels per node.

    Examples
    --------
    >>> import torch
    >>> from tace.models.spherical.node import PeriodicTableNodeEmbedding
    >>> embedding = PeriodicTableNodeEmbedding([3, 11, 12], 64)
    >>> embedding(torch.tensor([0, 1, 2, 0])).shape
    torch.Size([4, 64])
    """

    def __init__(self, atomic_numbers: list[int], num_channel: int) -> None:
        super().__init__(len(atomic_numbers), num_channel)
        self.group = torch.nn.Embedding(32, num_channel)
        self.period = torch.nn.Embedding(7, num_channel)
        self.block = torch.nn.Embedding(4, num_channel)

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

    def forward(self, node_type: torch.Tensor) -> torch.Tensor:
        """Look up the combined embedding for each node.

        Parameters
        ----------
        node_type : torch.Tensor
            Element indices of shape ``(num_nodes,)``.

        Returns
        -------
        torch.Tensor
            Scalar features of shape ``(num_nodes, num_channel)``.
        """
        weight = (
            self.embedding.weight
            + self.group(self.group_index)
            + self.period(self.period_index)
            + self.block(self.block_index)
        ) * 0.5
        return torch.nn.functional.embedding(node_type, weight)


class ElementNodeUpdate(NodeUpdate):
    """Apply one shared element-dependent map to both endpoints."""

    def _setup(self) -> None:
        self.out_dim = self.num_channel
        self.embedding = e3nnElementLinear(
            f"{self.num_radial_basis}x0e",
            f"{self.num_channel}x0e",
            num_elements=self.num_elements,
            bias=self.use_bias,
        )

    def forward(
        self,
        magnetic_radial_basis: torch.Tensor,
        node_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_info = self.embedding(magnetic_radial_basis, node_type)
        return node_info, node_info


NODE_EMBEDDING = {
    "linear": LinearNodeEmbedding,
    "periodic_table": PeriodicTableNodeEmbedding,
}
