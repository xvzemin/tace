################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from bisect import bisect_left

import torch
from e3nn import o3

from ..linear import torchLinear
from .base import NodeEmbedding


def charge_spin_index(
    value: torch.Tensor, name: str, low: int, high: int
) -> torch.Tensor:
    """Round to the nearest table entry, with half-integers away from zero."""
    whole = value.trunc()
    index = whole + value.sign() * ((value - whole).abs() >= 0.5)
    torch._assert_async(
        ((index >= low) & (index <= high)).all(),
        f"{name} must be in [{low}, {high}] after rounding.",
    )
    return index.long() - low


class ElementNodeEmbedding(NodeEmbedding):
    """Look up scalar node features by element and, for multiple heads, fidelity.

    Parameters
    ----------
    num_elements : int
        Number of elements in the vocabulary.
    num_channel : int
        Number of scalar channels per node.
    num_fidelities : int
        Number of heads. A single head needs no fidelity table.
    """

    use_charge_spin = False

    def _setup(self) -> None:
        self.element = torch.nn.Embedding(self.num_elements, self.num_channel)
        if self.use_charge_spin:
            self.charge = torch.nn.Embedding(201, self.num_channel)
            self.spin = torch.nn.Embedding(101, self.num_channel)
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
        key = prefix + "element.weight"
        legacy = prefix + "elem_emb1."
        weight_key = legacy + "weight"
        if key not in state_dict and weight_key in state_dict:
            # Preserve the one-hot linear normalization in the lookup table.
            weight = state_dict.pop(weight_key).to(self.element.weight)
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

    def lookup(self, node_type: torch.Tensor) -> torch.Tensor:
        return self.element(node_type)

    def forward(
        self,
        node_type: torch.Tensor,
        node_fidelity: torch.Tensor | None = None,
        *,
        batch: torch.Tensor | None = None,
        total_charge: torch.Tensor | None = None,
        total_spin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nodes = self.lookup(node_type)
        if self.fidelity is not None:
            nodes = nodes + self.fidelity(node_fidelity)
        if not self.use_charge_spin:
            return nodes
        if total_charge is None and total_spin is None:
            batch = None  # Broadcast one default state to all nodes.
        charge = (
            total_charge.reshape(-1)
            if total_charge is not None
            else nodes.new_zeros(1, dtype=torch.float64)
        )
        spin = (
            total_spin.reshape(-1)
            if total_spin is not None
            else nodes.new_zeros(1, dtype=torch.float64)
        )
        state = self.charge(charge_spin_index(charge, "total_charge", -100, 100))
        state = state + self.spin(charge_spin_index(spin, "total_spin", 0, 100))
        state = torch.nn.functional.silu(state)
        return nodes + (state if batch is None else state.index_select(0, batch))


class PeriodicTableNodeEmbedding(ElementNodeEmbedding):
    """Add periodic-table features and, for multiple heads, a fidelity embedding.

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
        super().__init__(len(atomic_numbers), num_channel, num_fidelities)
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

    def lookup(self, node_type: torch.Tensor) -> torch.Tensor:
        """Project the periodic table once and look up the features of each node."""
        periodic = torch.cat(
            (
                self.group(self.group_index),
                self.period(self.period_index),
                self.block(self.block_index),
            ),
            dim=-1,
        )
        elements = self.element.weight + torch.nn.functional.silu(self.linear(periodic))
        return elements.index_select(0, node_type)


class ElementChargeSpinNodeEmbedding(ElementNodeEmbedding):
    """Add independent charge and multiplicity lookups to the element embedding."""

    use_charge_spin = True


class PeriodicTableChargeSpinNodeEmbedding(PeriodicTableNodeEmbedding):
    """Add independent charge and multiplicity lookups to the periodic-table embedding."""

    use_charge_spin = True


def embed_nodes(embedding, data, graph):
    """Broadcast graph state once, including ghost atoms in a single LAMMPS system."""
    fidelity = graph.node_fidelity[:1] if graph.lmp else graph.node_fidelity
    if not embedding.use_charge_spin:
        return embedding(graph.node_type, fidelity)
    return embedding(
        graph.node_type,
        fidelity,
        batch=None if graph.lmp else data["batch"],
        total_charge=data.get("total_charge"),
        total_spin=data.get("total_spin"),
    )


NODE_EMBEDDING = {
    "element": ElementNodeEmbedding,
    "linear": ElementNodeEmbedding,
    "element_charge_spin": ElementChargeSpinNodeEmbedding,
    "periodic_table": PeriodicTableNodeEmbedding,
    "periodic_table_charge_spin": PeriodicTableChargeSpinNodeEmbedding,
}
