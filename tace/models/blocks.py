################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from equivariantx.utils import element_mapping
from tace.dataset.element import element_numbers
from tace.utils.torch_scatter import scatter_sum


def format_list(obj, ndigits=4):
    if isinstance(obj, int):
        return str(obj)
    elif isinstance(obj, float):
        return f"{obj:.{ndigits}f}"
    elif isinstance(obj, (list, tuple)):
        return "[" + ", ".join(format_list(x, ndigits) for x in obj) + "]"
    else:
        return str(obj)


class AtomicEnergy(torch.nn.Module):
    """Look up element- and fidelity-dependent atomic reference energies.

    Parameters
    ----------
    atomic_energies : list of dict
        Energies keyed by chemical symbol or atomic number for each fidelity.
    atomic_numbers : list of int
        Atomic numbers in element-table order.

    Notes
    -----
    TACE/TECE constrain isolated-atom predictions by including isolated atoms
    with reference energy labels in the training data. We typically use an
    isolated-atom fraction of 1% to provide this physical prior and constrain.
    """

    float64_buffers = ("atomic_energy",)

    def __init__(
        self,
        atomic_energies: List[Dict[int | str, float]],
        atomic_numbers: List[int],
    ) -> None:
        super().__init__()
        assert atomic_energies is not None
        numbers = element_numbers(atomic_numbers)
        atomic_energy_list = []
        for atomic_energy in atomic_energies:
            atomic_energy = element_mapping(atomic_energy)
            atomic_energy_list.append(
                [float(atomic_energy.get(z, 0.0)) for z in numbers]
            )
        self.register_buffer(
            "atomic_energy",
            torch.tensor(
                atomic_energy_list,
                dtype=torch.float64,
            ),
        )

    def forward(self, node_type: torch.Tensor) -> torch.Tensor:
        return self.atomic_energy.T[node_type]

    def __repr__(self):
        s = f"{self.__class__.__name__}(\n"
        s += "  atomic_energies = {\n"

        data = self.atomic_energy.detach().cpu().numpy()

        for i in range(data.shape[0]):
            s += f"    fidelity {i}: {format_list(data[i].tolist(), 4)}\n"

        s += "  }\n"
        s += ")"
        return s


class ScaleShift(torch.nn.Module):
    """Apply element- and fidelity-dependent scales and shifts to atomic energies.

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic numbers in element-table order.
    scale_dicts : list of dict, optional
        Scales keyed by symbol or atomic number, one mapping per fidelity. Missing elements
        use a scale of one. If omitted, scaling is disabled.
    shift_dicts : list of dict, optional
        Shifts keyed by symbol or atomic number, one mapping per fidelity. Missing elements
        use a shift of zero. If omitted, shifting is disabled.
    scale_trainable : bool, default False
        Whether the scales are trainable parameters.
    shift_trainable : bool, default False
        Whether the shifts are trainable parameters.
    all_atoms : bool, default False
        Apply the affine map to every atom. If false, zero each enabled
        scale and shift for one-atom graphs without edges.
    """

    float64_buffers = ("scale", "shift")
    geometry_precision = True

    def __init__(
        self,
        atomic_numbers: List[int],
        scale_dicts: Optional[List[Dict[int | str, float]]] = None,
        shift_dicts: Optional[List[Dict[int | str, float]]] = None,
        scale_trainable: bool = False,
        shift_trainable: bool = False,
        all_atoms: bool = False,
    ):
        super().__init__()

        scale_dicts = [] if scale_dicts is None else scale_dicts
        shift_dicts = [] if shift_dicts is None else shift_dicts
        self.all_atoms = all_atoms
        self.has_scale = len(scale_dicts) > 0
        self.has_shift = len(shift_dicts) > 0
        self.num_fidelities = max(len(scale_dicts), len(shift_dicts))
        atomic_numbers = element_numbers(atomic_numbers)
        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.int64)
        )

        if self.has_scale:
            scale_list = []
            for scales in scale_dicts:
                scales = element_mapping(scales)
                scale_list.append([scales.get(z, 1.0) for z in atomic_numbers])
            scale_tensor = torch.tensor(scale_list, dtype=torch.float64)
            if scale_trainable:
                self.scale = torch.nn.Parameter(scale_tensor)
            else:
                self.register_buffer("scale", scale_tensor)

        if self.has_shift:
            shift_list = []
            for shifts in shift_dicts:
                shifts = element_mapping(shifts)
                shift_list.append([shifts.get(z, 0.0) for z in atomic_numbers])
            shift_tensor = torch.tensor(shift_list, dtype=torch.float64)
            if shift_trainable:
                self.shift = torch.nn.Parameter(shift_tensor)
            else:
                self.register_buffer("shift", shift_tensor)

    def forward(self, node_energy, node_type, ptr, edge_index, batch, node_fidelity):
        """Apply the affine map to the learned atomic energies.

        Parameters
        ----------
        node_energy : torch.Tensor
            Learned energy of each atom, shape ``(atoms,)``.
        node_type, node_fidelity : torch.Tensor
            Element-table and fidelity indices, each of shape ``(atoms,)``.
        ptr : torch.Tensor
            Atom offsets of shape ``(graphs + 1,)``.
        edge_index : torch.Tensor
            Directed source and target indices of shape ``(2, edges)``.
        batch : torch.Tensor
            Graph index of each atom, shape ``(atoms,)``.

        Returns
        -------
        torch.Tensor
            Affine-transformed energies, shape ``(atoms,)``, in float64.
        """
        node_energy = node_energy.to(torch.float64)
        if not (self.has_scale or self.has_shift):
            return node_energy

        num_graphs = ptr.numel() - 1
        num_nodes = ptr[1:] - ptr[:-1]

        if self.all_atoms:
            if self.has_scale:
                node_scale = self.scale[node_fidelity, node_type].to(torch.float64)
                node_energy = node_energy * node_scale

            if self.has_shift:
                node_shift = self.shift[node_fidelity, node_type].to(torch.float64)
                node_energy = node_energy + node_shift
        else:
            if edge_index.numel() == 0:
                num_edges = torch.zeros(
                    num_graphs, dtype=torch.int64, device=node_energy.device
                )
            else:
                edge_batch = batch[edge_index[1]]
                num_edges = scatter_sum(
                    torch.ones_like(edge_batch),
                    edge_batch,
                    dim=0,
                    dim_size=num_graphs,
                )

            isolated_mask = (num_nodes == 1) & (num_edges == 0)

            if self.has_scale:
                node_scale = self.scale[node_fidelity, node_type].to(torch.float64)
                isolated_nodes = isolated_mask[batch]
                node_scale = torch.where(
                    isolated_nodes, torch.zeros_like(node_scale), node_scale
                )
                node_energy = node_energy * node_scale

            if self.has_shift:
                node_shift = self.shift[node_fidelity, node_type].to(torch.float64)
                isolated_nodes = isolated_mask[batch]
                node_shift = torch.where(
                    isolated_nodes, torch.zeros_like(node_shift), node_shift
                )
                node_energy = node_energy + node_shift

        return node_energy

    def apply_scale(self, node_energy, node_type, node_fidelity):
        """Apply the learned-energy scale without an additive shift."""
        if not self.has_scale:
            return node_energy
        node_scale = self.scale[node_fidelity, node_type].to(torch.float64)
        return node_energy.to(torch.float64) * node_scale

    def __repr__(self):

        s = f"{self.__class__.__name__}(\n"
        s += f"  atomic_numbers = {self.atomic_numbers.tolist()}\n"

        if self.has_scale:
            s += "  scale = {\n"
            for lvl in range(self.scale.shape[0]):
                data = self.scale[lvl].detach().cpu().numpy().tolist()
                s += f"    fidelity {lvl}: {format_list(data, 4)}\n"
            s += "  }\n"
        else:
            s += "  scale = None\n"

        if self.has_shift:
            s += "  shift = {\n"
            for lvl in range(self.shift.shape[0]):
                data = self.shift[lvl].detach().cpu().numpy().tolist()
                s += f"    fidelity {lvl}: {format_list(data, 4)}\n"
            s += "  }\n"
        else:
            s += "  shift = None\n"

        s += f"all_atoms={self.all_atoms}\n"
        s += ")"
        return s

    @classmethod
    def build_from_config(
        cls,
        statistics,
        cfg: Dict,
        atomic_numbers: List[int],
        fidelities=None,
    ):
        required_keys = [
            "scale_type",
            "shift_type",
            "scale_trainable",
            "shift_trainable",
        ]
        assert all(k in cfg for k in required_keys), (
            f"Missing keys in scale_shift config: {required_keys}"
        )

        scale_key = cfg["scale_type"]
        shift_key = cfg["shift_type"]

        scale_dicts = []
        shift_dicts = []

        for index, stats in enumerate(statistics):
            scale_stat = {z: 1.0 for z in stats["atomic_numbers"]}
            shift_stat = {z: 0.0 for z in stats["atomic_numbers"]}

            if stats.get("available", True):
                if scale_key is not None:
                    assert scale_key in stats, f"{scale_key} not found in statistics"
                    scale_stat = stats[scale_key]

                if shift_key is not None:
                    assert shift_key in stats, f"{shift_key} not found in statistics"
                    shift_stat = stats[shift_key]

            numbers = fidelities[index].get("atomic_numbers") if fidelities else None
            scale_dict = element_mapping(scale_stat)
            shift_dict = element_mapping(shift_stat)
            if numbers is not None:
                numbers = element_numbers(numbers)
                scale_dict = {z: scale_dict.get(z, 1.0) for z in numbers}
                shift_dict = {z: shift_dict.get(z, 0.0) for z in numbers}
            scale_dicts.append(scale_dict)
            shift_dicts.append(shift_dict)

        return cls(
            scale_dicts=scale_dicts,
            shift_dicts=shift_dicts,
            scale_trainable=cfg["scale_trainable"],
            shift_trainable=cfg["shift_trainable"],
            all_atoms=cfg["all_atoms"],
            atomic_numbers=atomic_numbers,
        )
