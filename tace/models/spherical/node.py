################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from bisect import bisect_left

import torch
from ase.data import covalent_radii
from e3nn import o3

from ..linear import torchLinear
from .base import NodeEmbedding, NodeUpdate


class LinearNodeEmbedding(NodeEmbedding):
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


class LinearPeriodicTableChargeSpinNodeEmbedding(NodeEmbedding):
    """Embed elements by periodic-table features and a graph charge/spin state.

    The priors are the covalent radius in angstroms divided by 2.5, the atomic
    number divided by 100, its 0.23 power divided by 3, and the valence index
    divided by 18. The graph-state projection has no bias and starts at zero.

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic numbers in node-type order, each between 1 and 118.
    num_elements : int
        Length of ``atomic_numbers``.
    num_channel : int
        Number of output scalar channels. The chemical embedding has width 64.

    Examples
    --------
    >>> module = LinearPeriodicTableChargeSpinNodeEmbedding(
    ...     num_elements=2, num_channel=32, atomic_numbers=[8, 26])
    >>> module(torch.tensor([1, 0, 1])).shape
    torch.Size([3, 32])
    """

    CHEMICAL_CHANNELS = 64

    def _setup(self) -> None:
        if (
            self.atomic_numbers is None
            or not self.num_elements
            or len(self.atomic_numbers) != self.num_elements
        ):
            raise ValueError("atomic_numbers must contain one entry per element.")
        period_ends = (0, 2, 10, 18, 36, 54, 86, 118)
        categories, priors = [], []
        for z in self.atomic_numbers:
            if not 1 <= z <= 118:
                raise ValueError(f"Expected atomic number in [1, 118], got {z}.")
            period = bisect_left(period_ends, z)
            column = z - period_ends[period - 1]
            valence = column
            if column <= 2:
                group, block = (18 if z == 2 else column), 1
            elif period <= 3:
                group, block = column + 10, 2
            elif period >= 6 and column <= 17:
                group, block = period + 13, 4
            else:
                group = column - 14 if period >= 6 else column
                valence, block = group, (3 if group <= 12 else 2)
            radius = covalent_radii[z] if z <= 96 else {97: 1.66, 98: 1.68}.get(z, 1.65)
            categories.append((period, group, block))
            priors.append((radius / 2.5, z / 100, z**0.23 / 3, valence / 18))

        width = self.CHEMICAL_CHANNELS
        self.embedding = torch.nn.Embedding(self.num_elements, width)
        self.period = torch.nn.Embedding(8, width)
        self.group = torch.nn.Embedding(21, width)
        self.block = torch.nn.Embedding(5, width)
        self.prior_proj = torchLinear(4, width, normalize=False)
        self.linear = torchLinear(width, self.num_channel, normalize=False)
        self.state_proj = torchLinear(4, self.num_channel, bias=False, normalize=False)
        torch.nn.init.zeros_(self.state_proj.weight)
        for table, std in (
            (self.embedding, 0.10),
            (self.period, 0.16),
            (self.group, 0.16),
            (self.block, 0.12),
        ):
            torch.nn.init.normal_(table.weight, std=std)
        torch.nn.init.xavier_uniform_(self.prior_proj.weight)
        torch.nn.init.normal_(self.linear.weight, std=width**-0.5)
        torch.nn.init.zeros_(self.prior_proj.bias)
        torch.nn.init.zeros_(self.linear.bias)
        self.register_buffer(
            "categories", torch.tensor(categories, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "priors",
            torch.tensor(priors, dtype=torch.float32).to(self.linear.weight),
            persistent=False,
        )
        self.irreps_out = o3.Irreps(f"{self.num_channel}x0e")

    def chemical_table(self) -> torch.Tensor:
        """Return the 64 chemical scalars for each configured element."""
        period, group, block = self.categories.unbind(1)
        return (
            self.embedding.weight
            + self.period(period)
            + self.group(group)
            + self.block(block)
            + self.prior_proj(self.priors)
        )

    def forward(
        self,
        node_type: torch.Tensor,
        *,
        chemical_table: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map node-type indices to scalar node features.

        Parameters
        ----------
        node_type : torch.Tensor
            Element indices of shape ``(...,)``.
        chemical_table : torch.Tensor, optional
            Precomputed output of :meth:`chemical_table`, shape ``(num_elements, 64)``.
        state : torch.Tensor, optional
            Graph charge and spin features of shape (graphs, 4).
        batch : torch.Tensor, optional
            Graph index of each atom. May be omitted for one graph.

        Returns
        -------
        torch.Tensor
            Scalar features of shape ``(..., num_channel)``.
        """
        if chemical_table is None:
            chemical_table = self.chemical_table()
        features = torch.nn.functional.embedding(node_type, self.linear(chemical_table))
        if state is not None:
            if batch is None and state.size(0) != 1:
                raise ValueError("batch is required for multiple charge/spin states.")
            projected = self.state_proj(state)
            features = features + (projected if batch is None else projected[batch])
        return features


class IdentityNodeUpdate(NodeUpdate):
    def forward(
        self, node_feats: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        return node_feats


class CoordinationChargeSpinNodeUpdate(NodeUpdate):
    """Concatenate two coordination and four charge/spin scalars to the node features."""

    requires_coordination = True

    def _setup(self) -> None:
        scalar = o3.Irrep("0e")
        pos = next((i for i, (_, ir) in enumerate(self.irreps, 1) if ir == scalar), 0)
        prefix = self.irreps[:pos]
        self.context_offset = prefix.dim
        self.irreps_out = (
            prefix + o3.Irreps([(6, scalar)]) + self.irreps[pos:]
        ).simplify()

    @staticmethod
    def context(
        cutoff: torch.Tensor,
        target: torch.Tensor,
        state: torch.Tensor,
        batch: torch.Tensor,
        avg_num_neighbors: float,
    ) -> torch.Tensor:
        degree = cutoff.new_zeros(batch.size(0)).index_add(
            0, target, cutoff.reshape(-1)
        )
        relative = degree / avg_num_neighbors
        coord = torch.stack((relative.log1p(), relative / (1 + relative)), -1)
        return torch.cat((coord.to(state.dtype), state[batch]), dim=-1)

    def forward(self, node_feats: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        offset = self.context_offset
        return torch.cat(
            (
                node_feats[:, :offset],
                context.to(node_feats.dtype),
                node_feats[:, offset:],
            ),
            dim=-1,
        )


NODE_EMBEDDING = {
    "linear": LinearNodeEmbedding,
    "linear_periodic_table_charge_spin": LinearPeriodicTableChargeSpinNodeEmbedding,
}

NODE_UPDATE = {
    "identity": IdentityNodeUpdate,
    "coordination_charge_spin": CoordinationChargeSpinNodeUpdate,
}
