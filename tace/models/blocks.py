################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from tace.utils.torch_scatter import scatter_sum

from .linear import torchLinear
from .radial import GaussianBasis


def format_list(obj, ndigits=4):
    if isinstance(obj, int):
        return str(obj)
    elif isinstance(obj, float):
        return f"{obj:.{ndigits}f}"
    elif isinstance(obj, (list, tuple)):
        return "[" + ", ".join(format_list(x, ndigits) for x in obj) + "]"
    else:
        return str(obj)


class BodyEnergy(torch.nn.Module):
    """Atomic reference energies and optional two- and three-body energies.

    Parameters
    ----------
    atomic_energies : list of dict
        Atomic-number-to-energy mapping in eV for each fidelity.
    atomic_numbers : list of int
        Atomic numbers in element-table order.
    in_features : int, optional
        Width of the initial scalar node embedding.
    cutoff : float, optional
        Model cutoff in angstroms for the 16 fixed Gaussian centers.
    two_body, three_body : bool, default False
        Enable the pair energy or the cosine-weighted neighbor-pair energy.

    Examples
    --------
    >>> import torch
    >>> from tace.models.blocks import BodyEnergy
    >>> energy = BodyEnergy([{1: -0.5, 8: -2.0}], [1, 8])
    >>> print(energy)
    BodyEnergy(
      bodies=[1]
      atomic_energies = {
        fidelity 0: [-0.5000, -2.0000]
      }
    )
    >>> reference, pair, triplet = energy(torch.tensor([1, 0]))
    >>> reference.tolist()
    [[-2.0], [-0.5]]
    """

    float64_buffers = ("atomic_energy",)

    def __init__(
        self,
        atomic_energies: list[dict[int, float]],
        atomic_numbers: list[int],
        *,
        in_features: int | None = None,
        cutoff: float | None = None,
        two_body: bool = False,
        three_body: bool = False,
    ) -> None:
        super().__init__()
        energies = []
        for mapping in atomic_energies:
            by_number = {int(z): float(value) for z, value in mapping.items()}
            energies.append([by_number.get(int(z), 0.0) for z in atomic_numbers])
        self.register_buffer(
            "atomic_energy", torch.tensor(energies, dtype=torch.float64)
        )
        self.radial_basis = None
        self.two_body_projection = None
        self.three_body_projection = None
        if two_body or three_body:
            if in_features is None or in_features <= 0 or cutoff is None or cutoff <= 0:
                raise ValueError(
                    "Bond energies require positive in_features and cutoff."
                )
            self.radial_basis = GaussianBasis(cutoff, num_basis=16, width=1.0)
            self.radial_basis.geometry_precision = True

            out_features = 2 * self.radial_basis.num_basis
            if two_body:
                self.two_body_projection = torchLinear(
                    in_features, out_features, bias=False
                )
            if three_body:
                self.three_body_projection = torchLinear(
                    in_features, out_features, bias=False
                )

    def extra_repr(self) -> str:
        bodies = [1]
        if self.two_body_projection is not None:
            bodies.append(2)
        if self.three_body_projection is not None:
            bodies.append(3)
        energies = "\n".join(
            f"  fidelity {index}: {format_list(values)}"
            for index, values in enumerate(self.atomic_energy.tolist())
        )
        return f"bodies={bodies}\natomic_energies = {{\n{energies}\n}}"

    def compute_coefficients(
        self,
        node_embedding: torch.Tensor,
        edge_index: torch.Tensor,
        projection: torchLinear,
    ) -> torch.Tensor:
        u, v = projection(node_embedding).chunk(2, dim=-1)
        source, target = edge_index
        return 0.5 * (u[source] * v[target] + v[source] * u[target])

    def forward(
        self,
        node_type: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_length: torch.Tensor | None = None,
        node_embedding: torch.Tensor | None = None,
        envelope: torch.Tensor | None = None,
        edge_vector: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate the enabled energies before the graph reduction.

        Parameters
        ----------
        node_type : torch.Tensor
            Element-table indices of shape ``(N,)``.
        edge_index, edge_length : torch.Tensor, optional
            Directed source and receiver indices ``(2, E)`` and true bond
            lengths in angstroms, shape ``(E,)`` or ``(E, 1)``.
        node_embedding, envelope : torch.Tensor, optional
            Initial scalar node embeddings ``(N, in_features)`` and the model
            cutoff envelope evaluated at each bond length.
        edge_vector : torch.Tensor, optional
            Image-resolved bond vectors in angstroms, shape ``(E, 3)``.
            Required only for the three-body term.

        Returns
        -------
        tuple
            Reference energies ``(N, num_fidelities)``, pair and three-body
            energies ``(N,)``, in eV. Disabled terms are ``None``.
        """
        reference = self.atomic_energy.T[node_type]
        if self.radial_basis is None:
            return reference, None, None
        if (
            edge_index is None
            or edge_length is None
            or node_embedding is None
            or envelope is None
        ):
            raise ValueError(
                "Bond energies require edge_index, edge_length, node_embedding and envelope."
            )
        length = edge_length.reshape(-1, 1)
        gaussians = self.radial_basis(
            length, node_type, edge_index
        ) * envelope.reshape_as(length)
        target = edge_index[1]
        pair = triplet = None
        if self.two_body_projection is not None:
            coefficients = self.compute_coefficients(
                node_embedding, edge_index, self.two_body_projection
            )
            weight = (coefficients * gaussians).sum(dim=-1)
            pair = scatter_sum(0.5 * weight, target, dim=0, dim_size=node_type.numel())
        if self.three_body_projection is not None:
            if edge_vector is None:
                raise ValueError("Three-body energy requires edge_vector.")
            coefficients = self.compute_coefficients(
                node_embedding, edge_index, self.three_body_projection
            )
            weight = (coefficients * gaussians).sum(dim=-1)
            vector = weight[:, None] * (
                edge_vector / torch.where(length > 0, length, 1.0)
            )
            # Subtract the same vector norms to cancel single-neighbor self terms.
            moments = scatter_sum(
                torch.cat((vector, vector.square().sum(dim=-1, keepdim=True)), dim=-1),
                target,
                dim=0,
                dim_size=node_type.numel(),
            )
            triplet = 0.5 * (moments[:, :3].square().sum(dim=-1) - moments[:, 3])
        return reference, pair, triplet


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
