################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
from typing import Callable, Dict, List, Tuple, Union

import torch
from e3nn import o3

from equivariantx.utils import undirected_edge_pairs
from tace.dataset.neighbour_list import get_neighborhood
from tace.dataset.quantity import DIRECT_PROPERTIES, PROPERTIES, hessian_pair_indices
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


def complete_charge_spin_inputs(data: dict, require_charge: bool) -> None:
    """Fill absent graph state with neutral charge and singlet spin."""
    for key in ("total_charge", "total_spin"):
        if key not in data and (key != "total_charge" or not require_charge):
            ptr = data["ptr"]
            data[key] = ptr.new_zeros(ptr.numel() - 1, dtype=torch.float64)


def charge_spin_state(
    data: dict[str, torch.Tensor], dtype: torch.dtype
) -> torch.Tensor:
    """Return [Q/N, 2S/N, Q/4, 2S/4] for each graph."""
    ptr = data["ptr"]
    count = (ptr[1:] - ptr[:-1]).to(dtype).clamp_min(1)
    zero = torch.zeros_like(count)
    charge = data.get("total_charge", zero).reshape_as(count).to(dtype)
    spin = data.get("total_spin", zero).reshape_as(count).to(dtype)
    return torch.stack((charge / count, spin / count, charge * 0.25, spin * 0.25), -1)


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


def _uniform_pair_index(num_graphs, width, device):
    nodes = torch.arange(num_graphs * width, device=device).view(num_graphs, width)
    columns = nodes[:, None, :].expand(-1, width, -1)
    return torch.stack((columns.transpose(1, 2), columns)).reshape(2, -1)


def _molecular_hessian_pairs(positions, ptr, cutoff):
    size = positions.size(0)
    graphs = ptr.numel() - 1
    width = size // graphs
    uniform = graphs == 1 or (size % graphs == 0 and bool((ptr.diff() == width).all()))
    xyz = positions.to(torch.float64)
    tile = 131072  # Two FP64 coordinate gathers per CUDA tile: 6 MiB.
    if size * size > 4 * tile and (not uniform or xyz.is_cuda):
        bounds = range(0, size + 1, width) if uniform else ptr.tolist()
        sizes = [b - a for a, b in zip(bounds, bounds[1:])]
        total = sum(n * n for n in sizes)
        if total > 4 * tile:
            pairs = torch.empty((2, total), device=ptr.device, dtype=torch.long)
            mask = torch.empty(total, device=ptr.device, dtype=torch.bool)
            offset = 0
            for start, n in zip(bounds, sizes):
                end = offset + n * n
                indices = torch.arange(start, start + n, device=ptr.device)
                block = pairs[:, offset:end].view(2, n, n)
                block[0].copy_(indices[:, None])
                block[1].copy_(indices)
                if not xyz.is_cuda:
                    x = xyz[start : start + n]
                    keep = (
                        torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
                        < cutoff
                    )
                    mask[offset:end].copy_(keep.fill_diagonal_(False).reshape(-1))
                offset = end
            if xyz.is_cuda:
                for block, keep in zip(pairs.split(tile, 1), mask.split(tile)):
                    source, target = block
                    delta = xyz.index_select(0, target).sub_(
                        xyz.index_select(0, source)
                    )
                    keep.copy_(
                        (source != target)
                        & (torch.linalg.vector_norm(delta, dim=-1) < cutoff)
                    )
            return pairs, mask.nonzero().flatten()
    if uniform:
        pairs = _uniform_pair_index(graphs, width, ptr.device)
        x = xyz.view(graphs, width, 3)
        distances = torch.cdist(
            x, x, compute_mode="donot_use_mm_for_euclid_dist"
        ).reshape(-1)
    else:
        pairs = hessian_pair_indices(ptr)
        distances = torch.linalg.vector_norm(xyz[pairs[1]] - xyz[pairs[0]], dim=-1)
    return pairs, torch.nonzero((pairs[0] != pairs[1]) & (distances < cutoff)).flatten()


def prepare_direct_hessian_inputs(data, cutoff):
    """Prepare atom pairs and periodic neighbors for a Hessian readout.

    Parameters
    ----------
    data : dict or torch_geometric.data.Batch
        Graph inputs.
    cutoff : float or torch.Tensor
        Hessian interaction cutoff in angstroms.

    Returns
    -------
    dict
        A copy with all ordered pairs, edge-to-pair indices and lattice shifts.
        Neighbor selection uses detached geometry. Periodic images of an atom
        pair share one output index; diagonal blocks use the node readout.
    """
    data = dict(data.items())
    positions = data["positions"].detach()
    ptr = data["ptr"]
    pbc = data.get("pbc")
    if pbc is None or not pbc.any():
        pair_index, rows = _molecular_hessian_pairs(positions, ptr, cutoff)
        data["direct_hessian_pair_index"] = pair_index
        data["direct_hessian_edge_pairs"] = rows
        data["direct_hessian_edge_shifts"] = positions.new_zeros((rows.numel(), 3))
        return data

    data["direct_hessian_pair_index"] = (
        _uniform_pair_index(1, positions.size(0), ptr.device)
        if ptr.numel() == 2
        else hessian_pair_indices(ptr)
    )
    positions = positions.cpu().numpy()
    lattice = data["lattice"].detach().cpu().numpy()
    ptr = ptr.tolist()
    pbc = pbc.detach().cpu().numpy()
    cutoff = float(cutoff)
    pairs, shifts = [], []
    offset = 0
    for graph, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:])):
        edge_index, edge_shifts, _, _ = get_neighborhood(
            positions[start:stop], cutoff, pbc[graph], lattice[graph]
        )
        source, target = edge_index
        keep = source != target
        count = stop - start
        pairs.append(torch.as_tensor(offset + source[keep] * count + target[keep]))
        shifts.append(torch.as_tensor(edge_shifts[keep]))
        offset += count * count
    data["direct_hessian_edge_pairs"] = torch.cat(pairs).to(data["ptr"])
    data["direct_hessian_edge_shifts"] = torch.cat(shifts).to(data["positions"])
    return data


def compute_hessians_vmap(
    forces: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    forces_flatten = forces.view(-1)
    num_elements = forces_flatten.shape[0]

    def get_vjp(v):
        return torch.autograd.grad(
            -1 * forces_flatten,
            positions,
            v,
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )

    I_N = torch.eye(num_elements).to(forces.device)
    try:
        chunk_size = 1 if num_elements < 64 else 16
        gradient = torch.vmap(get_vjp, in_dims=0, out_dims=0, chunk_size=chunk_size)(
            I_N
        )[0]
    except RuntimeError:
        gradient = compute_hessians_loop(forces, positions)
    if gradient is None:
        return torch.zeros((positions.shape[0], forces.shape[0], 3, 3))
    return gradient


def compute_hessians_loop(
    forces: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    hessian = []
    for grad_elem in forces.view(-1):
        hess_row = torch.autograd.grad(
            outputs=[-1 * grad_elem],
            inputs=[positions],
            grad_outputs=torch.ones_like(grad_elem),
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )[0]
        hess_row = hess_row.detach()  # this makes it very slow? but needs less memory
        if hess_row is None:
            hessian.append(torch.zeros_like(positions))
        else:
            hessian.append(hess_row)
    hessian = torch.stack(hessian)
    return hessian


def sample_force_components(
    n_atoms: int,
    num_samples: int,
    device: torch.device,
) -> torch.Tensor:
    k = min(num_samples, n_atoms)
    atom_idx = torch.randperm(n_atoms, device=device)[:k]
    xyz_idx = torch.randint(0, 3, (k,), device=device)
    return torch.stack([atom_idx, xyz_idx], dim=1)


def build_grad_outputs(
    samples_per_graph: List[torch.Tensor],
    ptr: torch.Tensor,
    total_atoms: int,
    device: torch.device,
) -> torch.Tensor:

    all_samples = []

    # Convert local atom indices to global (batch-fidelity_idx) indices
    for graph_id, samples in enumerate(samples_per_graph):
        offset = ptr[graph_id]
        s = samples.clone()
        s[:, 0] += offset  # local -> global atom index
        all_samples.append(s)

    all_samples = torch.cat(all_samples, dim=0)  # 1D, effective global atoms
    K_total = all_samples.shape[0]

    grad_outputs = torch.zeros(
        (K_total, total_atoms, 3),
        device=device,
        dtype=all_samples.dtype,
    )  # TODO, dtype may have bug

    grad_outputs[
        torch.arange(K_total, device=device),
        all_samples[:, 0],
        all_samples[:, 1],
    ] = 1.0

    return grad_outputs


def compute_force_jacobian(
    forces: torch.Tensor,
    positions: torch.Tensor,
    grad_outputs: torch.Tensor,
    create_graph: bool = True,
) -> torch.Tensor:
    def single_grad(go):
        return torch.autograd.grad(
            outputs=forces,
            inputs=positions,
            grad_outputs=go,
            retain_graph=True,
            create_graph=create_graph,
        )[0]

    return torch.vmap(single_grad)(grad_outputs)


def split_jacobian_per_graph(
    jac: torch.Tensor,
    samples_per_graph: List[torch.Tensor],
    ptr: torch.Tensor,
) -> List[torch.Tensor]:
    jacs_per_graph = []
    row_offset = 0

    for graph_id, samples in enumerate(samples_per_graph):
        k_g = samples.shape[0]
        start, end = ptr[graph_id], ptr[graph_id + 1]

        jac_graph = jac[row_offset : row_offset + k_g, start:end, :]
        jacs_per_graph.append(jac_graph)

        row_offset += k_g

    return jacs_per_graph


def sample_force_jacobian(
    forces: torch.Tensor,
    positions: torch.Tensor,
    ptr: torch.Tensor,
    num_samples: int = 2,
    create_graph: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:

    device = forces.device
    num_graphs = ptr.numel() - 1
    total_atoms = forces.shape[0]

    samples_per_graph = []
    for g in range(num_graphs):
        n_atoms = (ptr[g + 1] - ptr[g]).item()
        samples = sample_force_components(
            n_atoms=n_atoms,
            num_samples=num_samples,
            device=device,
        )  # [num_samples, 2]
        samples_per_graph.append(samples)

    grad_outputs = build_grad_outputs(
        samples_per_graph=samples_per_graph,
        ptr=ptr,
        total_atoms=total_atoms,
        device=device,
    )

    jac = compute_force_jacobian(
        forces=forces,
        positions=positions,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
    )

    # 4. Split back per graph
    jacs_per_graph = split_jacobian_per_graph(
        jac=jac,
        samples_per_graph=samples_per_graph,
        ptr=ptr,
    )

    return jacs_per_graph, samples_per_graph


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
