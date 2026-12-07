################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
from typing import Callable, Dict, List, Tuple, Union

import torch
from e3nn import o3

from equivariantx.utils import undirected_edge_pairs
from tace.dataset.quantity import DIRECT_PROPERTIES, PROPERTIES
from tace.utils.torch_scatter import scatter_sum

to_irrep = {
    "energy": ["0e"],
    "charges": ["0e"],
    "direct_forces": ["1o"],
    "direct_stress": ["0e", "2e"],
    "direct_virials": ["0e", "2e"],
    "direct_dipole": ["1o"],
    "direct_polarizability": ["0e", "2e"],
    "direct_hessian": ["0e", "1o", "2e"],
    "abs_final_collinear_magmoms": ["0e"],  # TODO, check
}


def get_target_irreps(
    target_property: List[str], parity: bool | None = None
) -> List[str]:
    """Return node targets, including physical output irreps for automatic parity."""
    target_irreps: List[str] = ["0e"]
    for p in target_property:
        target_irreps.extend(to_irrep.get(p, []))
        if parity is None and p in DIRECT_PROPERTIES:
            target_irreps.extend(
                str(ir) for _, ir in o3.Irreps(PROPERTIES[p]["irreps"])
            )
    return list(set(target_irreps))


def expand_dims_to(T: torch.Tensor, n_dim: int, dim: int = -1) -> torch.Tensor:
    while T.ndim < n_dim:
        T = T.unsqueeze(dim)
    return T


def compute_fixed_charge_dipole(
    charges: torch.Tensor,
    positions: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    mu = positions * charges.unsqueeze(-1) * 4.8032047  # e·Å to Debye
    return scatter_sum(src=mu, index=batch.unsqueeze(-1), dim=0, dim_size=num_graphs)


def compute_symmetric_displacement(
    data: Dict[str, torch.Tensor], num_graphs: int
) -> torch.Tensor:

    displacement = torch.zeros(
        (num_graphs, 3, 3),
        dtype=data["positions"].dtype,
        device=data["positions"].device,
    )
    displacement.requires_grad_(True)
    symmetric_displacement = 0.5 * (displacement + displacement.transpose(-1, -2))

    positions = data["positions"]
    positions.requires_grad_(True)
    if data["lattice"] is None:
        data["lattice"] = torch.zeros(
            num_graphs * 3,
            3,
            dtype=data["positions"].dtype,
            device=data["positions"].device,
        )

    data["positions"] = positions + torch.einsum(
        "be,bec->bc", positions, symmetric_displacement[data["batch"]]
    )

    lattice = data["lattice"]
    data["lattice"] = lattice + torch.matmul(lattice, symmetric_displacement)

    return displacement


def compute_atomic_virials_stresses(
    edge_vector: torch.Tensor,
    edge_forces: torch.Tensor,
    edge_index: torch.Tensor,
    lattice: torch.Tensor,
    batch: torch.Tensor,
    num_nodes: torch.Tensor,
    compute_atomic_virials: bool,
    compute_atomic_stresses: bool,
    pbc: Union[torch.Tensor, None] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:

    atomic_virials = None
    atomic_stresses = None

    if compute_atomic_virials or compute_atomic_stresses:
        edge_virials = torch.einsum("zi,zj->zij", edge_forces, edge_vector)
        atomic_virials_source = scatter_sum(
            edge_virials, edge_index[0], dim=0, dim_size=num_nodes
        )
        atomic_virials_target = scatter_sum(
            edge_virials, edge_index[1], dim=0, dim_size=num_nodes
        )
        atomic_virials = (atomic_virials_source + atomic_virials_target) / 2
        atomic_virials = -1 * (atomic_virials + atomic_virials.transpose(-1, -2)) / 2

        if compute_atomic_stresses:
            atomic_stresses = stress_from_virials(atomic_virials, lattice, pbc, batch)

    return atomic_virials, atomic_stresses


def compute_forces_stress_from_edge_forces(
    edge_forces: torch.Tensor,
    edge_vector: torch.Tensor,
    edge_index: torch.Tensor,
    batch: torch.Tensor,
    lattice: torch.Tensor,
    pbc: Union[torch.Tensor, None] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert edge forces to atomic forces and per-structure stress."""
    source = edge_index[0]
    target = edge_index[1]
    forces = torch.zeros(
        (batch.shape[0], 3),
        dtype=edge_forces.dtype,
        device=edge_forces.device,
    )
    forces = forces.index_add(0, source, edge_forces)
    forces = forces.index_add(0, target, -edge_forces)

    edge_virials = edge_vector.unsqueeze(-1) * edge_forces.unsqueeze(-2)
    edge_batch = batch[source]
    virials = torch.zeros(
        (lattice.shape[0], 3, 3),
        dtype=edge_virials.dtype,
        device=edge_virials.device,
    ).index_add(0, edge_batch, -edge_virials)
    virials = 0.5 * (virials + virials.transpose(-1, -2))

    stress = stress_from_virials(virials, lattice, pbc)
    return forces, stress


def stress_from_virials(
    virials: torch.Tensor,
    lattice: torch.Tensor,
    pbc: Union[torch.Tensor, None] = None,
    batch: Union[torch.Tensor, None] = None,
) -> torch.Tensor:
    """Convert virials to stress, with zero placeholders for undefined volumes.

    Parameters
    ----------
    virials : torch.Tensor
        Structure or atomic virials of shape ``(..., 3, 3)``.
    lattice : torch.Tensor
        Row-vector cells of shape ``(num_graphs, 3, 3)``.
    pbc : torch.Tensor, optional
        Periodic directions of shape ``(num_graphs, 3)``. When absent, only
        cell volumes determine validity.
    batch : torch.Tensor, optional
        Structure indices for atomic virials.
    """
    # The scalar triple product also has finite derivatives at singular cells.
    volume = (
        (lattice[:, 0] * torch.linalg.cross(lattice[:, 1], lattice[:, 2])).sum(-1).abs()
    )
    valid = torch.isfinite(volume) & (volume > 0)
    if pbc is not None:
        valid = valid & pbc.reshape(-1, 3).any(dim=-1)
    volume = torch.where(valid, volume, torch.ones_like(volume))
    if batch is not None:
        volume, valid = volume[batch], valid[batch]
    stress = -virials / volume[:, None, None]
    return torch.where(valid[:, None, None], stress, torch.zeros_like(stress))


def replace_module_recursively(
    model: torch.nn.Module,
    target_cls: type,
    factory: Callable[[torch.nn.Module], torch.nn.Module],
) -> torch.nn.Module:
    for name, child in list(model.named_children()):
        if isinstance(child, target_cls):
            model._modules[name] = factory(child)
        else:
            replace_module_recursively(child, target_cls, factory)
    return model


def repr_without(module: torch.nn.Module, *names: str) -> str:
    visible = copy.copy(module)
    visible._modules = {
        name: child for name, child in module._modules.items() if name not in names
    }
    return torch.nn.Module.__repr__(visible)


def prepare_edge_pairs(data):
    """Populate the reciprocal edge map before tracing the model."""
    if "edge_pair_rows" not in data:
        pairs = undirected_edge_pairs(
            data["edge_index"], data["edge_shifts"], num_nodes=data["positions"].size(0)
        )
        data["edge_pair_rows"], data["edge_pair_inverse"] = pairs
