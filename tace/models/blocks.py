################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from tace.utils.torch_scatter import scatter_sum

from .linear import torchLinear
from .radial import C3PolynomialCutoff


def format_list(obj, ndigits=4):
    if isinstance(obj, int):
        return str(obj)
    elif isinstance(obj, float):
        return f"{obj:.{ndigits}f}"
    elif isinstance(obj, (list, tuple)):
        return "[" + ", ".join(format_list(x, ndigits) for x in obj) + "]"
    else:
        return str(obj)


class OneBodyEnergy(torch.nn.Module):
    """Look up element- and fidelity-dependent atomic reference energies.

    Parameters
    ----------
    atomic_energies : list of dict
        Atomic-number-to-energy mapping for each fidelity.
    atomic_numbers : list of int
        Atomic numbers in element-table order.

    Examples
    --------
    >>> import torch
    >>> from tace.models.blocks import OneBodyEnergy
    >>> reference = OneBodyEnergy([{1: -0.5, 8: -2.0}], [1, 8])
    >>> reference(torch.tensor([1, 0])).shape
    torch.Size([2, 1])
    """

    float64_buffers = ("atomic_energy",)

    def __init__(
        self,
        atomic_energies: List[Dict[int, float]],
        atomic_numbers: List[int],
    ) -> None:
        super().__init__()
        assert atomic_energies is not None
        atomic_energy_list = []
        for atomic_energy in atomic_energies:
            atomic_energy = {int(z): float(value) for z, value in atomic_energy.items()}
            atomic_energy_list.append(
                [atomic_energy.get(int(z), 0.0) for z in atomic_numbers]
            )
        self.register_buffer(
            "atomic_energy",
            torch.tensor(
                atomic_energy_list,
                dtype=torch.float64,
            ),
        )

    def forward(self, node_type: torch.Tensor) -> torch.Tensor:
        # Indexing preserves reference energies regardless of matmul precision.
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


class TwoBodyEnergy(torch.nn.Module):
    """Sum symmetric pair energies from element embeddings and radial features.

    Parameters
    ----------
    in_features : int
        Number of scalar channels supplied by the node embedding.
    cutoff : float
        Interaction cutoff in angstroms.
    num_radial_basis : int
        Number of radial features shared with the convolution.

    Examples
    --------
    >>> import torch
    >>> from tace.models.blocks import TwoBodyEnergy
    >>> pair = TwoBodyEnergy(64, 6.0, num_radial_basis=8)
    >>> pair(torch.tensor([1.4, 1.4]), torch.randn(2, 64),
    ...      torch.tensor([[0, 1], [1, 0]]), torch.tensor([0, 1]),
    ...      torch.ones(2, 8)).shape
    torch.Size([2])
    """

    def __init__(self, in_features: int, cutoff: float, num_radial_basis: int) -> None:
        super().__init__()
        if in_features < 1 or num_radial_basis < 1:
            raise ValueError("TwoBodyEnergy requires positive input and radial widths.")
        if cutoff <= 0:
            raise ValueError("TwoBodyEnergy requires a positive cutoff.")
        self.cutoff = float(cutoff)
        self.switch_width = min(1.0, self.cutoff / 2)
        self.projection = torchLinear(
            in_features, 2 * num_radial_basis, bias=False, normalize=False
        )
        torch.nn.init.normal_(self.projection.weight, std=0.05 * in_features**-0.5)

    def forward(
        self,
        edge_length: torch.Tensor,
        element_features: torch.Tensor,
        edge_index: torch.Tensor,
        node_type: torch.Tensor,
        radial_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-atom energies for a directed neighbor list.

        Parameters
        ----------
        edge_length : torch.Tensor
            Distances in angstroms, shape (E,) or (E, 1).
        element_features : torch.Tensor
            Element embeddings of shape (num_elements, in_features).
        edge_index : torch.Tensor
            Source and target indices for both directions of each pair, shape (2, E).
        node_type : torch.Tensor
            Element-table indices, shape (N,).
        radial_features : torch.Tensor
            Shared basis on directed edges before the cutoff, shape (E, num_radial_basis).

        Returns
        -------
        torch.Tensor
            Atomic pair-energy contributions in eV, shape (N,).
        """
        r = edge_length.reshape(-1, 1)
        width = self.switch_width
        envelope = C3PolynomialCutoff.calculate_envelope(
            (r - (self.cutoff - width)).clamp_min(0.0), width, 4
        )
        source, target = edge_index[0], edge_index[1]
        factors = torch.nn.functional.embedding(
            node_type, self.projection(element_features)
        )
        u, v = factors.chunk(2, dim=-1)
        coefficients = u[source] * v[target] + v[source] * u[target]
        half_energy = 0.25 * (radial_features * coefficients).sum(-1) * envelope[:, 0]
        return scatter_sum(half_energy, target, dim=0, dim_size=factors.size(0))


class ScaleShift(torch.nn.Module):
    """Apply element- and fidelity-dependent scales and shifts to atomic energies.

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic numbers in element-table order.
    scale_dicts : list of dict, optional
        Atomic-number-to-scale mappings, one per fidelity. Missing elements
        use a scale of one. If omitted, scaling is disabled.
    shift_dicts : list of dict, optional
        Atomic-number-to-shift mappings, one per fidelity. Missing elements
        use a shift of zero. If omitted, shifting is disabled.
    scale_trainable : bool, default False
        Whether the scales are trainable parameters.
    shift_trainable : bool, default False
        Whether the shifts are trainable parameters.
    all_atoms : bool, default False
        Apply the affine map to every atom. If false, zero each enabled
        scale and shift for one-atom graphs without edges.

    Examples
    --------
    >>> import torch
    >>> from tace.models.blocks import ScaleShift
    >>> layer = ScaleShift([26], [{26: 2.0}], [{26: -1.0}], all_atoms=True)
    >>> index = torch.tensor([0])
    >>> edges = torch.empty((2, 0), dtype=torch.long)
    >>> layer(torch.tensor([3.0]), index, torch.tensor([0, 1]), edges, index, index).item()
    5.0
    """

    float64_buffers = ("scale", "shift")
    geometry_precision = True

    def __init__(
        self,
        atomic_numbers: List[int],
        scale_dicts: Optional[List[Dict[int, float]]] = None,
        shift_dicts: Optional[List[Dict[int, float]]] = None,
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
        atomic_numbers = [int(z) for z in atomic_numbers]
        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.int64)
        )

        if self.has_scale:
            scale_list = []
            for scales in scale_dicts:
                scale_list.append([scales.get(z, 1.0) for z in atomic_numbers])
            scale_tensor = torch.tensor(scale_list, dtype=torch.float64)
            if scale_trainable:
                self.scale = torch.nn.Parameter(scale_tensor)
            else:
                self.register_buffer("scale", scale_tensor)

        if self.has_shift:
            shift_list = []
            for shifts in shift_dicts:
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

        for stats in statistics:
            scale_stat = {z: 1.0 for z in stats["atomic_numbers"]}
            shift_stat = {z: 0.0 for z in stats["atomic_numbers"]}

            if stats.get("available", True):
                if scale_key is not None:
                    assert scale_key in stats, f"{scale_key} not found in statistics"
                    scale_stat = stats[scale_key]

                if shift_key is not None:
                    assert shift_key in stats, f"{shift_key} not found in statistics"
                    shift_stat = stats[shift_key]

            scale_dict = {int(k): float(v) for k, v in scale_stat.items()}
            shift_dict = {int(k): float(v) for k, v in shift_stat.items()}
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
